"""The prediction-reliability rule and the lookup tables built from it. No fitted curves: only counts of validation errors.

Per regime x endpoint the validation scores are cut into 10 equally large groups (decile 1 = lowest score = most reliable).
For every decile we count the share of predictions within the first error tier (``RuleConfig.low_fold_change_error_threshold``, default 5x),
between the tiers, and beyond the second tier (``high_fold_change_error_threshold``, default 50x), and store the median / IQR / mean error.

The **prediction reliability** of a decile is defined on the first tier only:
  Higher    at least ``high_min_share`` (default 80%) of its predictions are within ``low_fold_change_error_threshold``
  Lower     less than ``low_max_share`` (default 50%) are
  Moderate  in between
First-crossing guard: scanning from decile 1 outwards, a decile never gets a better reliability than the one before it.
Noise can make a decile look slightly better than its predecessor (seen in EC10); the guard holds it at the worse level.
When the data are monotone the guard changes nothing; where it does, the row carries both ``reliability_raw`` and ``reliability``.

These are descriptive statements about the validation pool ("of the predictions that scored like this, X% were within 5x"),
not calibrated probabilities for a new query.
"""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ENDPOINTS, HIGH, LEVELS, LOW, NO_ESTIMATE, REGIMES, RuleConfig, ScoreConfig

SCHEMA_VERSION = 1
N_DECILES = 10


def decile_of(edges, s) -> np.ndarray:
    """Decile index 0..9 of score(s) ``s`` (0 = lowest score = most reliable). Out-of-range scores land in the first / last decile."""
    return np.clip(np.searchsorted(np.asarray(edges)[1:-1], np.atleast_1d(np.asarray(s, float)), side="right"), 0, N_DECILES - 1)


def decile_rows(score: np.ndarray, err: np.ndarray, rule: RuleConfig):
    """Counts per score decile. Edges are the deciles of the validation scores; shares are of the decile's own predictions."""
    score, err = np.asarray(score, float), np.asarray(err, float)
    edges = np.quantile(score, np.linspace(0, 1, N_DECILES + 1))
    d = decile_of(edges, score)
    rows = []
    for k in range(N_DECILES):
        e = err[d == k]
        n = int(len(e))
        nan = float("nan")
        rows.append(dict(
            decile=k + 1, score_lo=float(edges[k]), score_hi=float(edges[k + 1]), n=n,
            mae=float(e.mean()) if n else nan, median=float(np.median(e)) if n else nan,
            p25=float(np.quantile(e, 0.25)) if n else nan, p75=float(np.quantile(e, 0.75)) if n else nan,        # interquartile range of the absolute error
            within=float((e < rule.low_threshold_log10).mean()) if n else nan,
            mid=float(((e >= rule.low_threshold_log10) & (e <= rule.high_threshold_log10)).mean()) if n else nan,
            beyond=float((e > rule.high_threshold_log10).mean()) if n else nan))
    return edges, rows


def assign_reliability(rows: list[dict], rule: RuleConfig, high_min_share: float | None = None, low_max_share: float | None = None):
    """Reliability of every decile from its share within the first tier, then the first-crossing guard.

    Returns (reliability per decile before the guard, per decile after it). Optional limits override the rule's (used by ``level_sizes``).
    """
    hi = rule.high_min_share if high_min_share is None else high_min_share
    lo = rule.low_max_share if low_max_share is None else low_max_share
    raw, final, worst = [], [], 0
    for r in rows:
        k = 0 if r["within"] >= hi else (1 if r["within"] >= lo else 2)      # 0 = Higher, 1 = Moderate, 2 = Lower (an empty decile counts as Lower)
        worst = max(worst, k)
        raw.append(LEVELS[k])
        final.append(LEVELS[worst])
    return raw, final


def fit_deciles(score: np.ndarray, err: np.ndarray, rule: RuleConfig) -> dict:
    """One lookup table: the decile edges plus, per decile, the counts and the reliability (``reliability_raw`` before the guard, ``reliability`` after)."""
    edges, rows = decile_rows(score, err, rule)
    for r, raw, final in zip(rows, *assign_reliability(rows, rule)):
        r["reliability_raw"], r["reliability"] = raw, final
    return dict(edges=[float(x) for x in edges], deciles=rows)


def reliability_of(table: dict, score) -> np.ndarray:
    """Reliability of score(s): that of the decile the score falls in. A NaN score (no comparable neighbour) gets 'No estimate'."""
    s = np.atleast_1d(np.asarray(score, float))
    lv = np.array([r["reliability"] for r in table["deciles"]], dtype=object)[decile_of(table["edges"], s)]
    lv[np.isnan(s)] = NO_ESTIMATE
    return lv


class ReliabilityTables:
    """All lookup tables (one per regime x endpoint) plus the configs they were built with. Serialises to / from JSON."""

    def __init__(self, tables: dict, rule: RuleConfig, score: ScoreConfig, meta: dict | None = None):
        self.tables = {tuple(k): v for k, v in tables.items()}
        self.rule, self.score, self.meta = rule, score, dict(meta or {})

    # ---- building --------------------------------------------------------------------------------------------------
    @classmethod
    def fit(cls, samples: pd.DataFrame, rule: RuleConfig, score: ScoreConfig, meta: dict | None = None, log=print) -> "ReliabilityTables":
        """samples: validation rows with columns regime, endpoint, error, score (+ fold, key_id for ``errors='key'``). NaN scores are dropped."""
        d = _select_errors(samples, rule)
        d = d.dropna(subset=["score"])
        tables = {}
        for (regime, ep), g in d.groupby(["regime", "endpoint"]):
            if len(g) < rule.min_fit:
                log(f"skipped {regime} | {ep}: only {len(g)} validation rows (min_fit={rule.min_fit})")
                continue
            tables[(regime, ep)] = dict(**fit_deciles(g["score"].to_numpy(float), g["error"].to_numpy(float), rule), n=int(len(g)))
        for (regime, ep), t in tables.items():
            held = [r["decile"] for r in t["deciles"] if r["reliability"] != r["reliability_raw"]]
            if held:
                log(f"guard | {regime} | {ep}: decile(s) {held} held at the worse reliability of the decile before")
        return cls(tables, rule, score, meta)

    # ---- lookup ----------------------------------------------------------------------------------------------------
    def has(self, regime: str, endpoint: str) -> bool:
        return (regime, endpoint) in self.tables

    def lookup(self, regime: str, endpoint: str, score: float) -> dict | None:
        """Decile (1-based), reliability and the decile's own row for a score. None if there is no table for this regime x endpoint."""
        t = self.tables.get((regime, endpoint))
        if t is None:
            return None
        k = int(decile_of(t["edges"], score)[0])
        return dict(decile=k + 1, reliability=t["deciles"][k]["reliability"], row=t["deciles"][k], deciles=t["deciles"])

    def level_sizes(self, high_min_share: float, low_max_share: float) -> pd.DataFrame:
        """Share of the validation predictions per reliability level for other limits (pooled deciles, so sizes come in steps of ~10%)."""
        out = {}
        for key, t in self.tables.items():
            lv = np.array(assign_reliability(t["deciles"], self.rule, high_min_share, low_max_share)[1], dtype=object)
            n = np.array([d["n"] for d in t["deciles"]], float)
            out[key] = pd.Series({c: n[lv == c].sum() / n.sum() for c in LEVELS})
        return pd.DataFrame(out).T.sort_index()

    # ---- (de)serialisation -----------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return _json_safe(dict(schema_version=SCHEMA_VERSION, generated=str(date.today()), rule=self.rule.to_dict(), score=self.score.to_dict(), meta=self.meta,
                               tables={f"{r}|{e}": t for (r, e), t in self.tables.items()}))

    @classmethod
    def from_dict(cls, d: dict) -> "ReliabilityTables":
        if d.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"unsupported lookup schema_version {d.get('schema_version')!r} (this code reads {SCHEMA_VERSION})")
        tables = {tuple(k.split("|", 1)): _restore_nan(v) for k, v in d["tables"].items()}
        legacy = {"High", "Low"}
        if any(r.get("reliability") in legacy for t in tables.values() for r in t["deciles"]):
            raise ValueError("this lookup uses the old level names High/Low (now Higher/Lower): rebuild it with scripts/export_reliability_index.py")
        return cls(tables, RuleConfig.from_dict(d["rule"]), ScoreConfig.from_dict(d["score"]), d.get("meta"))

    def save(self, path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1, allow_nan=False))

    @classmethod
    def load(cls, path) -> "ReliabilityTables":
        return cls.from_dict(json.loads(Path(path).read_text()))


# ---------------------------------------------------------------------------------------------------------------------
def _json_safe(o):
    """Recursively turn numpy scalars into Python ones and non-finite floats into None (strict JSON has no NaN)."""
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, np.ndarray)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return float(o) if np.isfinite(o) else None
    if isinstance(o, np.integer):
        return int(o)
    return o


def _restore_nan(table: dict) -> dict:
    """Inverse of ``_json_safe`` for a lookup table: None -> NaN in the numeric row fields."""
    for r in table["deciles"]:
        for k in ("score_lo", "score_hi", "mae", "median", "p25", "p75", "within", "mid", "beyond"):
            if r.get(k) is None:
                r[k] = float("nan")
    return table


def _select_errors(samples: pd.DataFrame, rule: RuleConfig) -> pd.DataFrame:
    """The (regime, endpoint, error, score, fold) rows the rule counts: every measurement ('sample') or one row per key ('key')."""
    need = {"regime", "endpoint", "error", "score", "fold"}
    if rule.errors == "key":
        need |= {"error_key", "key_id"}
        d = samples.drop_duplicates(["regime", "endpoint", "fold", "key_id"])
        d = d.assign(error=d["error_key"])
    else:
        d = samples
    missing = need - set(d.columns)
    if missing:
        raise KeyError(f"validation samples lack columns {sorted(missing)}")
    return d[["regime", "endpoint", "fold", "error", "score"]]


def heldout_report(samples: pd.DataFrame, rule: RuleConfig, score: ScoreConfig | None = None, endpoints=ENDPOINTS):
    """Leave-one-fold-out check: decile edges and reliability from 9 folds, applied to the 10th.

    Returns (table, fold_check): ``table`` has per regime x endpoint x reliability the share of held-out queries, n, MAE, median and the
    observed shares within / between / beyond the tiers; ``folds_ok`` says in how many held-out folds the level keeps its promise
    (Higher: >= high_min_share within the first tier, Lower: < low_max_share, Moderate: in between).
    """
    d = _select_errors(samples, rule).dropna(subset=["score"])
    parts = []
    for (regime, ep), g in d.groupby(["regime", "endpoint"]):
        if len(g) < rule.min_fit:
            continue
        s, e, fo = g["score"].to_numpy(float), g["error"].to_numpy(float), g["fold"].to_numpy()
        lv = np.empty(len(g), dtype=object)
        for f in np.unique(fo):                                              # edges + reliability from the other folds, applied to this one
            lv[fo == f] = reliability_of(fit_deciles(s[fo != f], e[fo != f], rule), s[fo == f])
        parts.append(pd.DataFrame(dict(regime=regime, endpoint=ep, fold=fo, error=e, score=s, reliability=lv)))
    if not parts:
        return pd.DataFrame(), pd.DataFrame()
    cv = pd.concat(parts, ignore_index=True)
    g = cv.assign(within=cv.error < rule.low_threshold_log10, beyond=cv.error > rule.high_threshold_log10)
    table = g.groupby(["regime", "endpoint", "reliability"]).agg(n=("error", "size"), MAE=("error", "mean"), median=("error", "median"),
                                                                 obs_within=("within", "mean"), obs_beyond=("beyond", "mean"))
    table["obs_mid"] = 1 - table.obs_within - table.obs_beyond
    table["share_of_queries"] = table.n / table.groupby(level=[0, 1])["n"].transform("sum")
    fs = g.groupby(["regime", "endpoint", "reliability", "fold"])["within"].mean().reset_index()
    fs["ok"] = np.select([fs.reliability == HIGH, fs.reliability == LOW], [fs.within >= rule.high_min_share, fs.within < rule.low_max_share],
                         default=(fs.within >= rule.low_max_share) & (fs.within < rule.high_min_share))
    fc = fs.groupby(["regime", "endpoint", "reliability"]).agg(folds_ok=("ok", "sum"), folds=("fold", "nunique"))
    table["folds_ok"], table["folds"] = fc.folds_ok.astype(int), fc.folds.astype(int)
    order = pd.MultiIndex.from_product([list(REGIMES) + sorted(set(cv.regime) - set(REGIMES)), list(endpoints), list(LEVELS) + [NO_ESTIMATE]],
                                       names=["regime", "endpoint", "reliability"])
    table = table.reindex(order).dropna(subset=["n"])
    table[["n", "folds_ok", "folds"]] = table[["n", "folds_ok", "folds"]].astype(int)
    return table[["share_of_queries", "n", "MAE", "median", "obs_within", "obs_mid", "obs_beyond", "folds_ok", "folds"]], fs
