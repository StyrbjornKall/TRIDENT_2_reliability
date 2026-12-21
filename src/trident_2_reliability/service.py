"""One call for the website: query embedding in, card payload (JSON-serialisable dict) out.

    svc = ReliabilityService.load("data")                       # reliability_index_*.{parquet,npy} + reliability_lookup.json
    payload = svc.assess(query_emb, smiles=canonical_smiles, effect="MOR", taxid="8022",
                         title="Rainbow trout", subtitle="MOR · this chemical is in the training data")
    html = render_card_html(payload)                            # or json.dumps(payload) for your own front end

What the caller provides: the L2-normalisable layer-6 CLS embedding of the query from the **final model** (the one the index
was built from), the canonical SMILES (``data_io.canonical_smiles``), the effect and the species taxid. Everything else
(regime, neighbour search, score, decile, reliability, statement, decile table, reported value, exact-match error) is done here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .card import build_card_payload, endpoint_entry
from .config import ENDPOINTS
from .data_io import _WRAPPERS, l2_normalise
from .index import ReliabilityIndex
from .neighbours import mean_first_k
from .reliability import ReliabilityTables

LOOKUP_FILE = "reliability_lookup.json"

_REGIME_NOTE = {"interpolation": "this chemical is in the training data", "unseen_chemical": "new chemical (not in the training data)"}


class ReliabilityService:
    def __init__(self, index: ReliabilityIndex, tables: ReliabilityTables):
        self.index, self.tables = index, tables

    @classmethod
    def load(cls, data_dir=None, *, prefer: str | None = None, lookup_file: str = LOOKUP_FILE, warm: bool = True) -> "ReliabilityService":
        """``data_dir=None`` uses the cached artifacts of this package version, downloading them from the GitHub release the first time
        (see ``fetch_data``; the fp16 index, 320 MB). ``prefer`` ('fp16' default, or 'int8') picks the index matrix; fp16 falls back to int8 if absent.
        ``warm=True`` builds the per-endpoint search pools now (about 8 s and 0.8 GB per regime) so that queries are fast from the first one;
        ``warm=False`` builds them lazily on first use."""
        if data_dir is None:
            from .fetch import fetch_data
            data_dir, prefer = fetch_data(variant=prefer or "fp16"), prefer or "fp16"
        d = Path(data_dir)
        prefer = prefer or "fp16"
        svc = cls(ReliabilityIndex.load(d, prefer=prefer), ReliabilityTables.load(d / lookup_file))
        if warm:
            svc.index.warm()
        return svc

    def assess(self, query_emb, *, smiles: str, effect: str, taxid=None, species_group: str | None = None, endpoints=ENDPOINTS,
               regime: str | None = None, title: str | None = None, subtitle: str | None = None, exclude: int | None = None) -> dict:
        """The card payload for one query and the requested endpoints (see ``assess_batch`` for many queries at once).

        smiles: canonical SMILES (used for the regime and the exact-match lookup). effect: with or without <> (e.g. 'MOR' or '<MOR>').
        taxid: species taxid (NCBI_rank_species). Needed to recognise an exact match; also gives the species group if not passed.
        species_group: only matters for the 'group' neighbour settings; looked up from the taxid if not given.
        regime: override the automatic choice (interpolation iff the canonical SMILES is in the index).
        exclude: index row to leave out of the neighbour search (demos that query the index with their own members).

        If the exact (smiles, effect, taxid) group is in the index it takes part in the neighbour search like any other group;
        its weight is capped by the score's ``distance_floor``. Its own held-out error is also returned as ``exact_match``.
        """
        return self.assess_batch(np.asarray(query_emb, np.float32)[None], smiles=[smiles], effect=[effect], taxid=None if taxid is None else [taxid],
                                 species_group=None if species_group is None else [species_group], endpoints=endpoints,
                                 regime=None if regime is None else [regime], title=None if title is None else [title],
                                 subtitle=None if subtitle is None else [subtitle], exclude=None if exclude is None else [exclude])[0]

    def assess_batch(self, query_emb, *, smiles, effect, taxid=None, species_group=None, endpoints=ENDPOINTS, regime=None, title=None,
                     subtitle=None, exclude=None, block: int = 16) -> list[dict]:
        """Card payloads for many queries at once: a list of dicts, one per query, identical to calling ``assess`` for each.

        query_emb: (n, d) layer-6 CLS embeddings. smiles / effect / taxid / species_group / regime / title / subtitle / exclude: one value per
        query (a list of length n), or a single value that is used for all queries (taxid etc. may be None). Much faster than a loop of
        ``assess`` calls only when the search pools are cached (``load(warm=True)``, the default, does it); ``block`` is the number of queries per
        similarity matmul (16 was fastest in measurements; larger blocks get slower again).
        """
        Q = l2_normalise(np.atleast_2d(np.asarray(query_emb, np.float32)))
        n = len(Q)

        def per_query(x, name):
            if x is None or isinstance(x, (str, bytes, int, float, np.integer)):
                return [x] * n
            x = list(x)
            if len(x) != n:
                raise ValueError(f"{name} has {len(x)} entries for {n} queries")
            return x
        smiles, effect, taxid, group, regime = (per_query(smiles, "smiles"), [_WRAPPERS.sub("", str(e)) for e in per_query(effect, "effect")],
                                                per_query(taxid, "taxid"), per_query(species_group, "species_group"), per_query(regime, "regime"))
        title, subtitle, exclude = per_query(title, "title"), per_query(subtitle, "subtitle"), per_query(exclude, "exclude")
        regime = [r or self.index.regime_for(sm) for r, sm in zip(regime, smiles)]
        group = [g or (None if t is None else self.index.species_group_of(t)) for g, t in zip(group, taxid)]
        cfg, rule = self.tables.score, self.tables.rule
        if cfg.matching_species_group and any(g is None for g in group):
            raise ValueError("the lookup table was built with a species-group neighbour setting: pass species_group or a taxid that is in the index")
        rows = [None if t is None else self.index.row_of(sm, e, t) for sm, e, t in zip(smiles, effect, taxid)]

        scored = {}                                  # endpoint -> scores (n,) for the queries whose regime has a table for it
        for ep in endpoints:
            ok = np.array([self.tables.has(r, ep) and f"err_{r}_{ep}" in self.index.keys for r in regime])
            sc = np.full(n, np.nan)
            nb_idx, nb_sim = np.full((n, cfg.k), -1, np.int64), np.full((n, cfg.k), np.nan, np.float32)
            if ok.any():
                sel = np.flatnonzero(ok)
                sc[sel], _, nb_idx[sel], nb_sim[sel] = self.index.score_batch(Q[sel], ep, [regime[i] for i in sel], cfg, effects=[effect[i] for i in sel],
                                                    groups=[group[i] for i in sel], exclude=[exclude[i] for i in sel], block=block)
            scored[ep] = (ok, sc, nb_idx, nb_sim)

        out = []
        for i in range(n):
            entries = []
            for ep in endpoints:
                exact, reported, fit = self.index.exact_match(rows[i], ep, regime[i]), self.index.reported(rows[i], ep), self.index.training_fit(rows[i], ep)
                ok, sc, nb_idx, nb_sim = scored[ep]
                if not ok[i]:
                    entries.append(endpoint_entry(ep, rule=rule.to_dict(), exact_match=exact, reported=reported, reason="no_table", training_fit=fit))
                    continue
                s = sc[i]
                entries.append(endpoint_entry(ep, rule=rule.to_dict(), score=s, lookup=None if np.isnan(s) else self.tables.lookup(regime[i], ep, s),
                                              exact_match=exact, reported=reported, training_fit=fit,
                                              knn_cos_sim=mean_first_k(nb_sim[i:i + 1], cfg.k)[0], max_cos_sim=nb_sim[i, 0],
                                              neighbors_sorted=self.index.neighbour_rows(nb_idx[i], nb_sim[i], ep, regime[i])))
            sub = subtitle[i] if subtitle[i] is not None else f"{effect[i]} · {_REGIME_NOTE[regime[i]]}"
            out.append(build_card_payload(title=title[i] or smiles[i][:60], subtitle=sub, regime=regime[i], endpoints=entries,
                                          rule=rule.to_dict(), score_cfg=cfg.to_dict()))
        return out
