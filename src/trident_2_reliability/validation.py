"""The validation side: score every out-of-fold measurement the way the website will score a new query.

For cross-validation fold *k* of a sweep (regime):
  * the **pool** is the fold model's embeddings of its training keys (``set == 'train'``), with, per endpoint, the median OOF
    error of each pool key computed from rows with ``fold != k`` only;
  * the **queries** are the fold's own validation keys (``set == 'val'``); a query's neighbours come from the pool only, in
    the embedding space of the same fold model (each fold model has its own geometry, never mix folds);
  * the score of a query for an endpoint is ``neighbour_score`` of its neighbours, which only count when they have an error
    for that endpoint;
  * every out-of-fold measurement row of the fold then carries the score of its (chemical, effect, species, endpoint) key.

The result is one table of validation rows (``regime, endpoint, fold, key_id, error, error_key, score``) that
``ReliabilityTables.fit`` turns into the lookup tables.

Known limitation (also stated in the README): a pool key's OOF error comes from a model that was trained on the query's fold,
i.e. on the query itself. At serving time the query was never in training. The effect is probably modest but it is real.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .config import ENDPOINTS, ScoreConfig
from .data_io import KEY, CLSTable, key_endpoint_error, load_cls, species_group_map
from .neighbours import find_neighbours, neighbour_score

CACHE_VERSION = 1


def score_fold(train: CLSTable, val: CLSTable, oof: pd.DataFrame, fold: int, score: ScoreConfig, *, group_of: dict | None = None,
               endpoints=ENDPOINTS) -> pd.DataFrame:
    """Validation rows of one fold (see the module docstring). ``oof`` is the sweep's full OOF table (all folds)."""
    ep_list = list(endpoints)
    assert train.meta[KEY].merge(val.meta[KEY], on=KEY).empty, "train and val keys overlap: the fold files are not out-of-fold"
    pool, held = oof[oof["fold"] != fold], oof[oof["fold"] == fold]
    err_pool = train.meta[KEY].merge(key_endpoint_error(pool, ep_list), on=KEY, how="left")[ep_list].to_numpy(np.float32)
    kq = val.meta[KEY].merge(key_endpoint_error(held, ep_list), on=KEY, how="left")
    assert len(err_pool) == len(train) and len(kq) == len(val)
    y_q = kq[ep_list].to_numpy(np.float32)

    e_tr, e_va = train.meta["effect"].to_numpy(), val.meta["effect"].to_numpy()
    g_tr = g_va = None
    if score.matching_species_group:
        assert group_of, "the 'group' / 'effect+group' neighbour settings need `group_of` (taxid -> species group)"
        g_tr = train.meta["taxid"].map(group_of).fillna("unmapped").to_numpy()
        g_va = val.meta["taxid"].map(group_of).fillna("unmapped").to_numpy()

    parts = []
    for j, ep in enumerate(ep_list):
        q = np.flatnonzero(np.isfinite(y_q[:, j]))
        if len(q) == 0:
            continue
        idx, sim = find_neighbours(
            val.emb[q], train.emb,
            query_effect=e_va[q], query_species_group=None if g_va is None else g_va[q], pool_effect=e_tr, pool_species_group=g_tr,
            matching_effect=score.matching_effect, matching_species_group=score.matching_species_group,
            pool_mask=np.isfinite(err_pool[:, j]), top_k=score.k)
        sc = neighbour_score(idx, sim, err_pool[:, j], kind=score.kind, k=score.k, distance_floor=score.distance_floor)
        parts.append(val.meta.iloc[q][KEY].assign(endpoint=ep, key_id=q, error_key=y_q[q, j], score=sc.astype(np.float32)))
    if not parts:
        return pd.DataFrame(columns=["fold", "endpoint", "key_id", "error", "error_key", "score"])
    key_scores = pd.concat(parts, ignore_index=True)

    out = held[KEY + ["endpoint", "error"]].merge(key_scores, on=KEY + ["endpoint"], how="inner")
    chk = out.groupby(["key_id", "endpoint"])["error"].median().rename("m").reset_index().merge(
        key_scores[["key_id", "endpoint", "error_key"]], on=["key_id", "endpoint"])
    assert np.allclose(chk["m"], chk["error_key"], atol=1e-4), "sample errors do not aggregate to the per-key errors"
    out["fold"] = fold
    return out[["fold", "endpoint", "key_id", "error", "error_key", "score"]]


def _as_cls(x, cls_columns, load_kwargs) -> CLSTable:
    return x if isinstance(x, CLSTable) else load_cls(x, columns=cls_columns, **(load_kwargs or {}))


def build_validation_samples(
        oof: pd.DataFrame,
        cls_source: str | Callable[[int], object],
        folds,
        score: ScoreConfig,
        *,
        regime: str,
        cls_columns: dict | None = None,
        load_kwargs: dict | None = None,
        cache_dir: str | Path | None = None,
        endpoints=ENDPOINTS,
        log=print,
) -> pd.DataFrame:
    """Validation rows of all ``folds`` of one sweep, tagged with ``regime``.

    oof: standard OOF table (``load_oof``). cls_source: a path template containing ``{fold}``, or a callable fold -> path /
    DataFrame / CLSTable. The CLS table of a fold must have a ``set`` column with 'train' and 'val' rows.
    cache_dir: if given, each fold's rows are cached as parquet; the file name carries a fingerprint of the score config and the
    inputs, so changed settings recompute. Delete the cache when you swap the CLS / OOF files for ones with identical size.
    """
    cache_dir = None if cache_dir is None else Path(cache_dir)
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
    group_of = species_group_map(oof) if score.matching_species_group else None
    parts = []
    for fold in folds:
        path = cls_source.format(fold=fold) if isinstance(cls_source, str) else cls_source(fold)
        cache = None
        if cache_dir is not None:
            stamp = dict(v=CACHE_VERSION, score=score.to_dict(), regime=regime, fold=int(fold), n_oof=int(len(oof)), sum_err=round(float(oof["error"].sum()), 2),
                         cls=[str(path), Path(path).stat().st_size, int(Path(path).stat().st_mtime)] if isinstance(path, (str, Path)) and Path(path).exists() else str(type(path)))
            cache = cache_dir / f"samples_{regime}_fold{fold}_{hashlib.sha1(json.dumps(stamp, sort_keys=True).encode()).hexdigest()[:10]}.parquet"
            if cache.exists():
                parts.append(pd.read_parquet(cache).assign(regime=regime))
                log(f"[{regime} fold {fold}] cached ({len(parts[-1]):,} validation rows)")
                continue
        cls = _as_cls(path, cls_columns, load_kwargs)
        assert "set" in cls.meta, "the CLS table needs a 'set' column ('train' / 'val')"
        train, val = cls.subset(cls.meta["set"] == "train"), cls.subset(cls.meta["set"] == "val")
        d = score_fold(train, val, oof, int(fold), score, group_of=group_of, endpoints=endpoints)
        log(f"[{regime} fold {fold}] pool {len(train):,} keys, queries {len(val):,} keys -> {len(d):,} validation rows")
        if cache is not None:
            d.to_parquet(cache, index=False)
        parts.append(d.assign(regime=regime))
    return pd.concat(parts, ignore_index=True)
