"""Cosine nearest neighbours and the neighbour-based difficulty score.

This is the module the website reuses at inference time. ``find_neighbours`` works for a single query (website) and for
large batches (validation). Pure numpy (CPU).

Score orientation: **higher score = harder = less reliable**, for every kind.
  * ``werr``  weighted mean OOF error of the k nearest neighbours, weight 1 / (1 - cosine)^2. Cosine similarities crowd
              near 1, so the weight acts on the distance and the closest neighbours dominate; the weight is
              capped at 1/distance_floor^2 so that a (near-)identical neighbour counts a lot without taking over.
  * ``err``   plain mean OOF error of the k nearest neighbours.
  * ``sim``   negative mean cosine similarity to the k nearest neighbours (no errors needed).
The error-based scores only look at neighbours that have an error for the requested endpoint (pass that as ``pool_mask``).
A query with no eligible neighbour gets ``NaN`` (reported as "No estimate").
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DIST_EPS = 1e-6  # floor on the cosine distance: an (almost) identical neighbour gets a large but finite weight


def find_neighbours(
        query_emb,
        pool_emb,
        *,
        query_effect=None,
        query_species_group=None,
        pool_effect=None,
        pool_species_group=None,
        matching_effect: bool = False,
        matching_species_group: bool = False,
        pool_mask: np.ndarray | None = None,
        top_k: int | None = None,
        exclude_pool_idx: np.ndarray | None = None,
        chunk_elems: int = 40_000_000,
):
    """Cosine-similarity neighbours of each query in the pool, sorted closest -> furthest.

    query_emb (n_q, d), pool_emb (n_pool, d): L2-normalised float32, so cosine similarity is a dot product.
    query_effect / query_species_group, pool_effect / pool_species_group: label arrays, required when the matching flag is on.
        With ``matching_effect`` / ``matching_species_group`` the pool is first restricted to points sharing the query's label.
    pool_mask: optional bool (n_pool,) extra eligibility mask (e.g. "has an error for this endpoint").
    exclude_pool_idx: optional int (n_q,): a pool row to drop for each query (leave-one-out; -1 = none).
    top_k: None -> full sorted lists (intended for single queries); int -> arrays (n_q, k), padded with -1 / NaN.
    chunk_elems: max size of one (queries x candidates) similarity block, to bound memory.

    Returns ``(idx, sim)``: with ``top_k=None`` two lists of per-query arrays, else two (n_q, k) arrays. ``idx`` indexes pool_emb rows.
    """
    query_emb = np.ascontiguousarray(query_emb, dtype=np.float32)
    pool_emb = np.ascontiguousarray(pool_emb, dtype=np.float32)
    n_q, n_pool = len(query_emb), len(pool_emb)
    base = np.ones(n_pool, bool) if pool_mask is None else np.asarray(pool_mask, bool)
    if matching_effect:
        assert query_effect is not None and pool_effect is not None, "matching_effect needs query_effect and pool_effect"
    if matching_species_group:
        assert query_species_group is not None and pool_species_group is not None, "matching_species_group needs both group arrays"
    q_eff = np.asarray(query_effect) if matching_effect else np.zeros(n_q, int)
    q_grp = np.asarray(query_species_group) if matching_species_group else np.zeros(n_q, int)
    p_eff = np.asarray(pool_effect) if matching_effect else np.zeros(n_pool, int)
    p_grp = np.asarray(pool_species_group) if matching_species_group else np.zeros(n_pool, int)
    exclude = None if exclude_pool_idx is None else np.asarray(exclude_pool_idx)

    out_idx = [None] * n_q if top_k is None else np.full((n_q, top_k), -1, dtype=np.int64)
    out_sim = [None] * n_q if top_k is None else np.full((n_q, top_k), np.nan, dtype=np.float32)

    # queries sharing (effect, group) share the same candidate pool -> one matmul block per signature
    sig = pd.DataFrame({"e": q_eff, "g": q_grp})
    for (e, g), qi in sig.groupby(["e", "g"], sort=False).indices.items():
        cand = np.flatnonzero(base & (p_eff == e) & (p_grp == g))
        if len(cand) == 0:
            if top_k is None:
                for i in qi:
                    out_idx[i], out_sim[i] = np.empty(0, np.int64), np.empty(0, np.float32)
            continue
        Pc = pool_emb[cand]
        step = max(1, chunk_elems // len(cand))
        for s in range(0, len(qi), step):
            blk = qi[s:s + step]
            k_eff = len(cand) if top_k is None else min(top_k, len(cand))
            sims = query_emb[blk] @ Pc.T
            if exclude is not None:
                sims[cand[None, :] == exclude[blk][:, None]] = -np.inf
            if top_k is None or k_eff == len(cand):
                order = np.argsort(-sims, axis=1)[:, :k_eff]
            else:
                part = np.argpartition(-sims, k_eff - 1, axis=1)[:, :k_eff]
                o = np.argsort(-np.take_along_axis(sims, part, 1), axis=1)
                order = np.take_along_axis(part, o, 1)
            vals, pos = np.take_along_axis(sims, order, 1), cand[order]
            for r, i in enumerate(blk):
                ok = np.isfinite(vals[r])                                               # drops the excluded self-match
                if top_k is None:
                    out_idx[i], out_sim[i] = pos[r][ok], vals[r][ok]
                else:
                    n = int(ok.sum())
                    out_idx[i, :n], out_sim[i, :n] = pos[r][ok], vals[r][ok]
    return out_idx, out_sim


def topk_cosine(query_emb, pool_emb, pool_rows, k: int, *, exclude=None):
    """Top-k cosine neighbours of a block of queries in an already-prepared pool (no copying of the pool).

    query_emb (b, d) and pool_emb (m, d): L2-normalised float32. pool_rows (m,): the index row of each pool row (what is returned as ``idx``).
    exclude: optional int (b,): an index row to leave out per query (-1 = none). Returns ``(idx, sim)`` as (b, k), closest first,
    padded with -1 / NaN when the pool has fewer than k eligible rows. Same result as ``find_neighbours(top_k=k)`` on this pool.
    """
    S = query_emb @ pool_emb.T
    m = S.shape[1]
    if exclude is not None and (exclude >= 0).any():
        S[pool_rows[None, :] == np.asarray(exclude)[:, None]] = -np.inf
    k_eff = min(k, m)
    if k_eff == m:
        order = np.argsort(-S, axis=1)
    else:
        part = np.argpartition(-S, k_eff - 1, axis=1)[:, :k_eff]
        order = np.take_along_axis(part, np.argsort(-np.take_along_axis(S, part, 1), axis=1), 1)
    vals = np.take_along_axis(S, order, 1)
    ok = np.isfinite(vals)                       # drops the excluded self-match (-inf sorts last)
    idx = np.where(ok, pool_rows[order], -1).astype(np.int64)
    sim = np.where(ok, vals, np.nan).astype(np.float32)
    if k_eff < k:
        idx = np.pad(idx, ((0, 0), (0, k - k_eff)), constant_values=-1)
        sim = np.pad(sim, ((0, 0), (0, k - k_eff)), constant_values=np.nan)
    return idx, sim


def mean_first_k(values: np.ndarray, k: int) -> np.ndarray:
    """Row-wise mean of the first k columns, ignoring NaN padding. NaN when a row has no value."""
    v = values[:, :k]
    n = np.isfinite(v).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, np.nansum(v, 1) / np.maximum(n, 1), np.nan)


def neighbour_score(idx: np.ndarray, sim: np.ndarray, pool_err: np.ndarray | None = None, *, kind: str = "werr", k: int = 50,
                    distance_floor: float = DIST_EPS) -> np.ndarray:
    """Difficulty score of each query from its neighbour lists (``idx``, ``sim``: (n_q, >=k), padded -1 / NaN). Returns (n_q,).

    pool_err: (n_pool,) OOF error of each pool row for the query's endpoint (NaN = none); not needed for kind='sim'.
    Queries with fewer than k eligible neighbours use the mean over the ones they have.
    distance_floor: for kind='werr', the smallest cosine distance a neighbour is given (caps its weight at 1/distance_floor^2).
    """
    idx, sim = np.asarray(idx), np.asarray(sim)
    if kind == "sim":
        return -mean_first_k(sim, k)
    assert pool_err is not None, f"kind={kind!r} needs pool_err"
    e = np.where(idx >= 0, np.asarray(pool_err)[np.maximum(idx, 0)], np.nan).astype(np.float64)
    if kind == "err":
        return mean_first_k(e, k)
    if kind == "werr":
        w = 1.0 / np.maximum(1.0 - sim.astype(np.float64), distance_floor) ** 2   # float64: weights can reach 1/distance_floor^2
        ek, wk = e[:, :k], w[:, :k]
        wk = np.where(np.isfinite(ek) & np.isfinite(wk), wk, 0.0)
        den = wk.sum(1)
        return np.where(den > 0, (wk * np.nan_to_num(ek)).sum(1) / np.maximum(den, 1e-300), np.nan)
    raise ValueError(f"unknown score kind {kind!r}")


def pad_lists(idx_list, sim_list, k: int):
    """Turn the per-query lists returned by ``find_neighbours(top_k=None)`` into padded (n_q, k) arrays."""
    n = len(idx_list)
    idx, sim = np.full((n, k), -1, np.int64), np.full((n, k), np.nan, np.float32)
    for i, (a, b) in enumerate(zip(idx_list, sim_list)):
        m = min(k, len(a))
        idx[i, :m], sim[i, :m] = a[:m], b[:m]
    return idx, sim
