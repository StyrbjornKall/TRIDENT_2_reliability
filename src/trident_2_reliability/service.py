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
from .reliability import ReliabilityTables

LOOKUP_FILE = "reliability_lookup.json"

_REGIME_NOTE = {"interpolation": "this chemical is in the training data", "unseen_chemical": "new chemical (not in the training data)"}


class ReliabilityService:
    def __init__(self, index: ReliabilityIndex, tables: ReliabilityTables):
        self.index, self.tables = index, tables

    @classmethod
    def load(cls, data_dir=None, *, prefer: str | None = None, lookup_file: str = LOOKUP_FILE) -> "ReliabilityService":
        """``data_dir=None`` uses the cached artifacts of this package version, downloading them from the GitHub release the first time
        (see ``fetch_data``; the fp16 index, 320 MB). ``prefer`` ('fp16' default, or 'int8') picks the index matrix; fp16 falls back to int8 if absent."""
        if data_dir is None:
            from .fetch import fetch_data
            data_dir, prefer = fetch_data(variant=prefer or "fp16"), prefer or "fp16"
        d = Path(data_dir)
        prefer = prefer or "fp16"
        return cls(ReliabilityIndex.load(d, prefer=prefer), ReliabilityTables.load(d / lookup_file))

    def assess(self, query_emb, *, smiles: str, effect: str, taxid=None, species_group: str | None = None, endpoints=ENDPOINTS,
               regime: str | None = None, title: str | None = None, subtitle: str | None = None, exclude: int | None = None) -> dict:
        """The card payload for one query and the requested endpoints.

        smiles: canonical SMILES (used for the regime and the exact-match lookup). effect: with or without <> (e.g. 'MOR' or '<MOR>').
        taxid: species taxid (NCBI_rank_species). Needed to recognise an exact match; also gives the species group if not passed.
        species_group: only matters for the 'group' neighbour settings; looked up from the taxid if not given.
        regime: override the automatic choice (interpolation iff the canonical SMILES is in the index).
        exclude: index row to leave out of the neighbour search (demos that query the index with their own members).

        If the exact (smiles, effect, taxid) group is in the index it takes part in the neighbour search like any other group;
        its weight is capped by the score's ``distance_floor``. Its own held-out error is also returned as ``exact_match``.
        """
        effect = _WRAPPERS.sub("", str(effect))
        query_emb = l2_normalise(np.asarray(query_emb, np.float32)[None])[0]
        regime = regime or self.index.regime_for(smiles)
        group = species_group or (None if taxid is None else self.index.species_group_of(taxid))
        cfg, rule = self.tables.score, self.tables.rule
        if (cfg.matching_species_group and group is None):
            raise ValueError("the lookup table was built with a species-group neighbour setting: pass species_group or a taxid that is in the index")
        row = None if taxid is None else self.index.row_of(smiles, effect, taxid)

        entries = []
        for ep in endpoints:
            exact, reported = self.index.exact_match(row, ep, regime), self.index.reported(row, ep)
            if not self.tables.has(regime, ep) or f"err_{regime}_{ep}" not in self.index.keys:
                entries.append(endpoint_entry(ep, rule=rule.to_dict(), exact_match=exact, reported=reported, reason="no_table"))
                continue
            s = self.index.score(query_emb, ep, regime, cfg, effect=effect, group=group, exclude=exclude)["score"]
            entries.append(endpoint_entry(ep, rule=rule.to_dict(), score=s, lookup=None if np.isnan(s) else self.tables.lookup(regime, ep, s), exact_match=exact, reported=reported))
        return build_card_payload(title=title or smiles[:60], subtitle=subtitle if subtitle is not None else f"{effect} · {_REGIME_NOTE[regime]}",
                                  regime=regime, endpoints=entries, rule=rule.to_dict(), score_cfg=cfg.to_dict())
