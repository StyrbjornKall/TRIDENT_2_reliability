"""The serve-time index: the final model's CLS embedding of every training group, with the cross-validated OOF error of each.

Files (written by ``scripts/export_reliability_index.py``; the website loads them with ``ReliabilityIndex.load``):
  reliability_index_keys.parquet   one row per training group (canonical SMILES x effect x species taxid): ``species_group``,
                                   the taxonomic lineage, ``err_<regime>_<endpoint>`` (median OOF |log10 error| of the group,
                                   NaN = no measurement of that endpoint), ``n_<endpoint>`` training measurements, ``train_err_<endpoint>`` (median |log10 error| of the final model on the group's own
                                   training measurements) and, when a
                                   provenance table was supplied, ``experimental_median_<endpoint>`` / ``experimental_unit_<endpoint>``
                                   (non-proprietary sources only) and ``n_exp_<source>``.
  reliability_index_L6_fp16.npy    (n, 768) float16 L2-normalised final-model layer-6 CLS, row-aligned to the keys.
  reliability_index_L6_int8.npz    the same matrix quantised per dimension to int8 (4x smaller): ``q``, ``scale``, ``offset``.

Memory: the matrix is converted to float32 once on load (n x 768 x 4 bytes, about 0.7 GB for ~220k keys).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import ENDPOINTS, REGIMES, ScoreConfig
from .data_io import l2_normalise
from .neighbours import find_neighbours, neighbour_score, topk_cosine

KEYS_FILE = "reliability_index_keys.parquet"
FP16_FILE = "reliability_index_L6_fp16.npy"
INT8_FILE = "reliability_index_L6_int8.npz"
SMILES_COL, EFFECT_COL, TAXID_COL = "SMILES_Canonical_RDKit", "effect", "NCBI_rank_species"   # the index's own column names


def quantise_int8(X: np.ndarray):
    """Per-dimension affine int8 quantisation of the normalised matrix -> (q, scale, offset)."""
    lo, hi = X.min(0), X.max(0)
    scale = np.maximum((hi - lo) / 255.0, 1e-9).astype(np.float32)
    q = np.clip(np.round((X - lo) / scale) - 128, -128, 127).astype(np.int8)
    return q, scale, lo.astype(np.float32)


def dequantise(q: np.ndarray, scale: np.ndarray, lo: np.ndarray) -> np.ndarray:
    return (q.astype(np.float32) + 128) * scale + lo


class ReliabilityIndex:
    """Keys + embeddings. Answers: which regime is this chemical in, and what is the neighbour score of a query embedding."""

    def __init__(self, keys: pd.DataFrame, emb: np.ndarray, normalise: bool = True):
        assert len(keys) == len(emb), "keys and embeddings are not row-aligned"
        self.keys = keys.reset_index(drop=True)
        self.emb = l2_normalise(emb) if normalise else np.asarray(emb, np.float32)
        self._effect = self.keys[EFFECT_COL].astype(str).to_numpy()
        self._group = self.keys["species_group"].astype(str).to_numpy() if "species_group" in self.keys else None
        self._smiles = set(self.keys[SMILES_COL])
        self._taxid_group = None if self._group is None else dict(zip(self.keys[TAXID_COL].astype(str), self._group))
        self._pos = None
        self._pools: dict = {}

    @classmethod
    def load(cls, data_dir, prefer: str = "fp16") -> "ReliabilityIndex":
        """Load ``reliability_index_keys.parquet`` plus the fp16 matrix (``prefer='fp16'``) or the int8 copy (``'int8'``)."""
        d = Path(data_dir)
        keys = pd.read_parquet(d / KEYS_FILE)
        if prefer == "int8" or not (d / FP16_FILE).exists():
            z = np.load(d / INT8_FILE)
            X = dequantise(z["q"], z["scale"], z["offset"])
        else:
            X = np.load(d / FP16_FILE).astype(np.float32)
        return cls(keys, X)

    # ---- lookups ---------------------------------------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.keys)

    @property
    def regimes(self) -> tuple[str, ...]:
        return tuple(r for r in REGIMES if any(c.startswith(f"err_{r}_") for c in self.keys.columns))

    def regime_for(self, canonical_smiles: str) -> str:
        """``interpolation`` if the canonical SMILES is already in the index (training data), else ``unseen_chemical``."""
        return "interpolation" if canonical_smiles in self._smiles else "unseen_chemical"

    def species_group_of(self, taxid) -> str | None:
        return None if self._taxid_group is None else self._taxid_group.get(str(taxid))

    def error_column(self, regime: str, endpoint: str) -> np.ndarray:
        col = f"err_{regime}_{endpoint}"
        if col not in self.keys:
            raise KeyError(f"the index has no column {col!r}")
        return self.keys[col].to_numpy(np.float32)

    def row_of(self, canonical_smiles: str, effect: str, taxid) -> int | None:
        """Index row of an exact (canonical SMILES, effect, taxid) group, or None."""
        if self._pos is None:
            self._pos = {k: i for i, k in enumerate(zip(self.keys[SMILES_COL], self._effect, self.keys[TAXID_COL].astype(str)))}
        return self._pos.get((canonical_smiles, str(effect), str(taxid)))

    def reported(self, row: int | None, endpoint: str) -> dict | None:
        """What the training data reported for this group and endpoint (experimental median, unit, number of measurements), if available."""
        if row is None or f"n_{endpoint}" not in self.keys:
            return None
        r = self.keys.iloc[row]
        med = r.get(f"experimental_median_{endpoint}")
        ok = med is not None and np.isfinite(med)
        return dict(value_log10=float(med) if ok else None, unit=str(r.get(f"experimental_unit_{endpoint}")) if ok else None,
                    n_measurements=int(r[f"n_{endpoint}"]))

    def training_fit(self, row: int | None, endpoint: str) -> dict | None:
        """How well the FINAL model reproduces this group's own training measurements: dict(error_log10, n_measurements), or None if the exact
        group (SMILES x effect x species) is not in the training data for ``endpoint`` (or the index has no training errors). Median over the
        group's measurements, all sources. Independent of the regime."""
        col, ncol = f"train_err_{endpoint}", f"n_{endpoint}"
        if row is None or col not in self.keys or ncol not in self.keys:
            return None
        e, n = self.keys[col].iloc[row], int(self.keys[ncol].iloc[row])
        if n <= 0 or not np.isfinite(e):
            return None
        return dict(error_log10=float(e), n_measurements=n)

    def exact_match(self, row: int | None, endpoint: str, regime: str) -> dict | None:
        """The out-of-fold error of the query's own group, if that exact group (SMILES x effect x species) is in the index and has
        a measurement of ``endpoint``: dict(error_log10, n_measurements). It is the error the cross-validated model made on this group
        while it was held out."""
        col = f"err_{regime}_{endpoint}"
        if row is None or col not in self.keys:
            return None
        e = self.keys[col].iloc[row]
        if not np.isfinite(e):
            return None
        return dict(error_log10=float(e), n_measurements=int(self.keys[f"n_{endpoint}"].iloc[row]) if f"n_{endpoint}" in self.keys else None)

    # ---- neighbours and score --------------------------------------------------------------------------------------
    def neighbours(self, query_emb, endpoint: str, regime: str, cfg: ScoreConfig, *, effect=None, group=None,
                   top_k: int | None = None, exclude: int | None = None):
        """(idx, sim) of one query: pool = index rows that have an OOF error for ``endpoint`` in ``regime`` (and match effect / group per ``cfg.setting``)."""
        err = self.error_column(regime, endpoint)
        idx, sim = find_neighbours(
            np.asarray(query_emb, np.float32)[None], self.emb,
            query_effect=None if effect is None else [effect], query_species_group=None if group is None else [group],
            pool_effect=self._effect, pool_species_group=self._group,
            matching_effect=cfg.matching_effect, matching_species_group=cfg.matching_species_group,
            pool_mask=np.isfinite(err), top_k=top_k, exclude_pool_idx=None if exclude is None else np.array([exclude]))
        return idx[0], sim[0], err

    def pool(self, regime: str, endpoint: str):
        """(rows, matrix, err) of the rows that have an OOF error for ``endpoint`` in ``regime``; the contiguous matrix copy is made once and
        cached (about 0.5 GB for the biggest endpoint), which is what makes repeated scoring fast."""
        key = (regime, endpoint)
        if key not in self._pools:
            err = self.error_column(regime, endpoint)
            rows = np.flatnonzero(np.isfinite(err))
            self._pools[key] = (rows, np.ascontiguousarray(self.emb[rows]), err)
        return self._pools[key]

    def warm(self, regimes=None, endpoints=ENDPOINTS) -> None:
        """Build the cached pools up front (about 8 s and 0.8 GB per regime for the four endpoints) so that the first query is not slow."""
        for r in (regimes or self.regimes):
            for ep in endpoints:
                if f"err_{r}_{ep}" in self.keys:
                    self.pool(r, ep)

    def score_batch(self, query_emb, endpoint: str, regimes, cfg: ScoreConfig, *, effects=None, groups=None, exclude=None,
                    block: int = 16) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Difficulty scores of many queries for one endpoint -> (scores (n,), n_neighbours (n,), idx (n, k), sim (n, k)).
        ``idx`` / ``sim``: the index row and cosine similarity of each query's k nearest neighbours, closest first, padded with -1 / NaN.

        query_emb (n, d) L2-normalised; regimes: one regime per query; effects / groups: per-query labels (only used when ``cfg`` matches on them);
        exclude: optional per-query index row to leave out (-1 = none). Queries are searched in blocks of ``block`` against the cached pool:
        small blocks stay in CPU cache, much bigger ones get slower again (measured: 16 is about 4x faster per query than 256).
        """
        Q = np.ascontiguousarray(query_emb, np.float32)
        n = len(Q)
        regimes = np.asarray(regimes)
        eff = [None] * n if effects is None or not cfg.matching_effect else [str(e) for e in effects]
        grp = [None] * n if groups is None or not cfg.matching_species_group else list(groups)
        if cfg.matching_species_group and (groups is None or any(g is None for g in grp)):
            raise ValueError("matching on the species group needs a group for every query")
        if cfg.matching_effect and effects is None:
            raise ValueError("matching on the effect needs an effect for every query")
        excl = None if exclude is None else np.array([-1 if x is None else x for x in exclude], np.int64)
        scores, n_nb = np.full(n, np.nan), np.zeros(n, np.int64)
        nb_idx, nb_sim = np.full((n, cfg.k), -1, np.int64), np.full((n, cfg.k), np.nan, np.float32)
        sigs: dict = {}
        for i in range(n):
            sigs.setdefault((regimes[i], eff[i], grp[i]), []).append(i)
        for (reg, e, g), ids in sigs.items():
            rows, P, err = self.pool(reg, endpoint)
            if e is not None or g is not None:                       # restricted pool: one copy per signature, shared by its queries
                m = np.ones(len(rows), bool)
                if e is not None:
                    m &= self._effect[rows] == e
                if g is not None:
                    m &= self._group[rows] == g
                rows, P = rows[m], P[m]
            if len(rows) == 0:
                continue
            ids = np.asarray(ids)
            for s0 in range(0, len(ids), block):
                b = ids[s0:s0 + block]
                idx, sim = topk_cosine(Q[b], P, rows, cfg.k, exclude=None if excl is None else excl[b])
                scores[b] = neighbour_score(idx, sim, err, kind=cfg.kind, k=cfg.k, distance_floor=cfg.distance_floor)
                n_nb[b] = (idx >= 0).sum(1)
                nb_idx[b], nb_sim[b] = idx, sim
        return scores, n_nb, nb_idx, nb_sim

    def neighbour_rows(self, idx, sim, endpoint: str, regime: str) -> list[dict]:
        """The neighbours of one query as dicts, in the order given (closest first): smiles, species (taxid), species_group, effect, cos_sim,
        oof_error (``err_<regime>_<endpoint>``) and training_error (``train_err_<endpoint>``, the final model's own error on the group; None if absent).
        ``idx`` / ``sim``: one row of the arrays from ``score_batch``; padding (idx < 0) is dropped."""
        m = np.asarray(idx) >= 0
        idx, sim = np.asarray(idx)[m], np.asarray(sim)[m]
        k, err = self.keys, self.error_column(regime, endpoint)
        tcol = f"train_err_{endpoint}"
        terr = k[tcol].to_numpy(np.float32) if tcol in k else np.full(len(k), np.nan, np.float32)
        fin = lambda v: float(v) if np.isfinite(v) else None
        return [dict(smiles=k[SMILES_COL].iat[i], species=str(k[TAXID_COL].iat[i]), species_group=None if self._group is None else self._group[i],
                     effect=self._effect[i], cos_sim=float(c), oof_error=fin(err[i]), training_error=fin(terr[i])) for i, c in zip(idx, sim)]

    def score(self, query_emb, endpoint: str, regime: str, cfg: ScoreConfig, *, effect=None, group=None, exclude: int | None = None) -> dict:
        """Difficulty score of one query for one endpoint. ``score`` is NaN when no neighbour has a measurement of the endpoint;
        ``n_neighbours`` is how many neighbours the score used (at most ``cfg.k``)."""
        s, n, _, _ = self.score_batch(np.asarray(query_emb, np.float32)[None], endpoint, [regime], cfg, effects=None if effect is None else [effect],
                                groups=None if group is None else [group], exclude=None if exclude is None else [exclude])
        return dict(score=float(s[0]), n_neighbours=int(n[0]))

    def neighbour_table(self, query_emb, endpoint: str, regime: str, cfg: ScoreConfig, *, effect=None, group=None, top: int = 10,
                        exclude: int | None = None) -> pd.DataFrame:
        """The closest training groups with their cosine and OOF error (for a 'similar data points' view or debugging)."""
        idx, sim, err = self.neighbours(query_emb, endpoint, regime, cfg, effect=effect, group=group, top_k=max(top, cfg.k), exclude=exclude)
        m = idx >= 0
        idx, sim = idx[m][:top], sim[m][:top]
        cols = [c for c in (SMILES_COL, EFFECT_COL, TAXID_COL, "species_group") if c in self.keys]
        return self.keys.iloc[idx][cols].assign(cosine=sim, oof_error=err[idx]).reset_index(drop=True)
