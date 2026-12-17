"""Build-time: generate every artifact the website needs from CLS tables and OOF errors. Used by ``scripts/export_reliability_index.py``.

Outputs (in ``out_dir``):
  reliability_lookup.json          the decile lookup tables per regime x endpoint (+ the score and rule configs they were built with)
  reliability_heldout.csv          leave-one-fold-out check of the reliability levels (see ``reliability.heldout_report``)
  reliability_index_keys.parquet   ``ReliabilityIndex`` keys, see index.py
  reliability_index_L6_fp16.npy    ``ReliabilityIndex`` embeddings
  reliability_index_L6_int8.npz    (optional) int8 copy
  reliability_manifest.json         build settings, counts, the serve-time algorithm, validation numbers, caveats

Inputs are described by a JSON config (see ``export_config.example.json``); relative paths are resolved against the config's folder.
The lookup tables need, per regime (cross-validation sweep): the OOF errors of every measurement and one CLS table per fold
(train + val rows of that fold model). The index needs the final model's CLS table and, per regime, the OOF errors plus a few more
columns of the results file (canonical SMILES, species group, lineage, ...). Producing the CLS tables themselves (running the
models) is upstream of this package.
"""
from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ENDPOINTS, REGIMES, RuleConfig, ScoreConfig
from .data_io import CLS_COLUMNS, l2_normalise, load_oof, strip_token_suffix_prefix, read_table
from .index import FP16_FILE, INT8_FILE, KEYS_FILE, dequantise, quantise_int8
from .reliability import ReliabilityTables, heldout_report
from .validation import build_validation_samples

LOOKUP_FILE, HELDOUT_FILE, MANIFEST_FILE = "reliability_lookup.json", "reliability_heldout.csv", "reliability_manifest.json"
IX_KEY = ["SMILES_Canonical_RDKit", "effect", "NCBI_rank_species"]            # the index's own key columns
LINEAGE = [f"NCBI_rank_{r}" for r in ("superkingdom", "kingdom", "phylum", "subphylum", "class", "order", "family", "genus")]

#: column names in a TRIDENT-2 results file, by role (override in the config under ``index.columns``)
RESULT_COLUMNS = dict(raw_smiles="SMILES", canonical_smiles="SMILES_Canonical_RDKit", effect="effect", taxid="NCBI_rank_species", endpoint="endpoint",
                      error="absolute_error", species_group="species_group_corrected", row_id="internal_id", uid="SK_unique_id", conc="conc", conc_unit="conc_unit")
#: provenance `database` -> count column. The three *_cleaned_v1 sets (mammalian in-vivo) originate from REACH.
DB_COLS = {"ECOTOX": "n_exp_ecotox", "REACH": "n_exp_reach", "EFSA": "n_exp_efsa", "rtecs_v3": "n_exp_rtecs", "acute_toxicity_cleaned_v1": "n_exp_reach",
           "reproductive_toxicity_cleaned_v1": "n_exp_reach", "carcinogenicity_cleaned_v1": "n_exp_reach"}
PROPRIETARY = {"rtecs_v3"}      # sources whose values must not be shown


def load_config(path) -> tuple[dict, Path]:
    p = Path(path)
    return json.loads(p.read_text()), p.resolve().parent


def _p(base: Path, x) -> Path:
    return Path(x) if os.path.isabs(str(x)) else base / str(x)


# =====================================================================================================================
# Lookup tables (from cross-validation runs)
# =====================================================================================================================
def build_lookup(cfg: dict, base: Path, *, debug=False, cache_dir=None, log=print):
    """Score all out-of-fold measurements of every regime and build the lookup tables. Returns (tables, samples, heldout)."""
    rule, score = RuleConfig.from_dict(cfg.get("rule")), ScoreConfig.from_dict(cfg.get("score"))
    cols = cfg.get("columns", {})
    parts, meta_regimes = [], {}
    for regime, rc in cfg["regimes"].items():
        oof = load_oof(_p(base, rc["oof"]), columns=cols.get("oof"))       # only rows with a true species id
        use_folds = [1] if debug else rc.get("folds") or sorted(oof["fold"].unique())
        log(f"[{regime}] {len(oof):,} OOF measurements, folds {list(use_folds)}")
        samples = build_validation_samples(oof, str(_p(base, rc["cls_fold_template"])), use_folds, score, regime=regime, cls_columns=cols.get("cls"),
                                           cache_dir=cache_dir, log=log)
        parts.append(samples)
        meta_regimes[regime] = dict(sweep=rc.get("sweep"), folds=[int(f) for f in use_folds], n_oof_measurements=int(len(oof)),
                                    n_validation_rows=samples.groupby("endpoint").size().to_dict())
    samples = pd.concat(parts, ignore_index=True)
    tables = ReliabilityTables.fit(samples, rule, score, meta=dict(regimes=meta_regimes, built=str(date.today())), log=log)
    held, _ = heldout_report(samples, rule, score)
    return tables, samples, held


# =====================================================================================================================
# Index (final model)
# =====================================================================================================================
def _read_results(source, colmap: dict, need: list[str], optional: list[str] = ()) -> pd.DataFrame:
    """A results file with the role names of ``RESULT_COLUMNS`` as column names. ``need`` must exist, ``optional`` are kept if present."""
    raw = read_table(source)
    missing = [colmap[r] for r in need if colmap[r] not in raw.columns]
    if missing:
        raise KeyError(f"results file lacks columns {missing}; map them under index.columns in the config")
    use = list(need) + [r for r in optional if colmap.get(r) in raw.columns]
    d = raw[[colmap[r] for r in use] + [c for c in LINEAGE if c in raw.columns]].rename(columns={colmap[r]: r for r in use})
    return d


def _oof_table(d: pd.DataFrame, tag: str, endpoints=ENDPOINTS) -> pd.DataFrame:
    """Per index key x endpoint: median OOF error and the number of measurements behind it."""
    g = d.groupby(IX_KEY + ["endpoint"])
    err = g["error"].median().unstack("endpoint").reindex(columns=list(endpoints))
    cnt = g.size().unstack("endpoint").reindex(columns=list(endpoints)).fillna(0).astype(int)
    return err.add_prefix(f"err_{tag}_").join(cnt.add_prefix(f"n_{tag}_"))


def _train_err_table(d: pd.DataFrame, endpoints=ENDPOINTS) -> pd.DataFrame:
    """Per index key x endpoint: median absolute error (log10) of the FINAL model on its own training measurements, ``train_err_<endpoint>``.
    Same aggregation as the OOF errors, but regime-independent. All sources are included (also those whose values are not displayed)."""
    g = d.groupby(IX_KEY + ["endpoint"])["error"].median().unstack("endpoint").reindex(columns=list(endpoints))
    return g.add_prefix("train_err_").astype("float32")


def _experimental_table(ref: pd.DataFrame, provenance, db_cols: dict, proprietary: set, endpoints=ENDPOINTS) -> pd.DataFrame:
    """Per key: experimental median per endpoint (displayable sources only) + number of experiments per source.

    ``ref`` is a results frame with ``row_id`` = position in the training data; ``provenance`` is the table made by
    ``scripts/build_training_provenance.py`` (``row``, ``SK_unique_id``, ``database``), matched on that position. Concentrations are log10 and
    unit-dependent, so the median is taken over the rows in the key x endpoint's most frequent unit, and that unit is reported next to it.
    """
    prov = read_table(provenance).set_index("row")
    assert prov.index.is_unique, "the provenance table has a row number more than once"
    ref = ref.assign(row_id=ref["row_id"].astype(int))
    assert ref["row_id"].isin(prov.index).all(), "results rows missing from the provenance table"
    p = prov.loc[ref["row_id"].to_numpy()]
    assert (p["SK_unique_id"].astype(str).to_numpy() == ref["uid"].astype(str).to_numpy()).all(), "provenance is not row-aligned to the results"
    assert p["database"].isin(db_cols).all(), f"unmapped databases: {set(p['database']) - set(db_cols)}"
    x = ref[IX_KEY + ["endpoint", "conc", "conc_unit"]].copy()
    x["database"] = p["database"].to_numpy()
    cnt = x.assign(col=x["database"].map(db_cols)).groupby(IX_KEY + ["col"]).size().unstack("col")
    cnt = cnt.reindex(columns=sorted(set(db_cols.values()))).fillna(0).astype(int)
    shown = x[~x["database"].isin(proprietary) & x["conc"].notna()]
    out = [cnt]
    for e in endpoints:
        d = shown[shown["endpoint"] == e]
        n_unit = d.groupby(IX_KEY + ["conc_unit"]).size().rename("n").reset_index()
        modal = n_unit.sort_values(IX_KEY + ["n", "conc_unit"], ascending=[True] * 3 + [False, True]).drop_duplicates(IX_KEY)
        d = d.merge(modal[IX_KEY + ["conc_unit"]], on=IX_KEY + ["conc_unit"])
        g = d.groupby(IX_KEY)
        out.append(g["conc"].median().rename(f"experimental_median_{e}").astype("float32"))
        out.append(g["conc_unit"].first().rename(f"experimental_unit_{e}"))
    return pd.concat(out, axis=1)


def build_index(cfg: dict, base: Path, *, log=print):
    """Final-model embeddings + per-regime OOF errors -> (keys DataFrame, L2-normalised float32 matrix), row-aligned."""
    ic = cfg["index"]
    colmap = {**RESULT_COLUMNS, **ic.get("columns", {})}

    cm = {**CLS_COLUMNS, **cfg.get("columns", {}).get("cls", {})}
    raw = read_table(_p(base, ic["final_cls"]))
    emb = raw[[cm["smiles"], cm["effect"], cm["taxid"], cm["embedding"]]].rename(
        columns={cm["smiles"]: "SMILES", cm["effect"]: "effect", cm["taxid"]: IX_KEY[2], cm["embedding"]: "emb"})
    emb["effect"] = strip_token_suffix_prefix(emb["effect"])
    emb[IX_KEY[2]] = emb[IX_KEY[2]].astype(str)

    ref_regime = ic.get("reference_regime", REGIMES[-1])
    need = ["raw_smiles", "canonical_smiles", "effect", "taxid", "endpoint", "error", "species_group"]
    results = {}
    for regime in ic.get("regimes", list(cfg["regimes"])):
        d = _read_results(_p(base, cfg["regimes"][regime]["oof"]), colmap, need, optional=["row_id", "uid", "conc", "conc_unit"]).dropna(subset=["taxid"])    # rows without a true species are discarded
        d["effect"] = strip_token_suffix_prefix(d["effect"])
        d["taxid"] = d["taxid"].astype(str)
        d = d[~d["taxid"].str.contains("_")]
        d["endpoint"] = d["endpoint"].astype(str)
        d["species_group"] = strip_token_suffix_prefix(d["species_group"].fillna("unmapped"))
        results[regime] = d.rename(columns={"canonical_smiles": IX_KEY[0], "taxid": IX_KEY[2]})
    ref = results[ref_regime if ref_regime in results else next(iter(results))]
    species_ids = set().union(*(set(d[IX_KEY[2]]) for d in results.values()))
    emb = emb[emb[IX_KEY[2]].isin(species_ids)].reset_index(drop=True)             # the final-model table may hold other taxa as well
    log(f"final-model CLS, species keys: {len(emb):,}")

    # raw -> canonical SMILES (the website canonicalises user input; the model always saw the canonical form)
    s2c = ref[["raw_smiles", IX_KEY[0]]].drop_duplicates("raw_smiles").set_index("raw_smiles")[IX_KEY[0]]
    emb[IX_KEY[0]] = emb["SMILES"].map(s2c)
    assert emb[IX_KEY[0]].notna().all(), "final-CLS SMILES without a canonical form in the results file"
    emb = emb.drop_duplicates(IX_KEY).reset_index(drop=True)          # raw SMILES sharing a canonical form have identical embeddings
    log(f"after keying on canonical SMILES: {len(emb):,}")

    keys = emb[IX_KEY].copy()
    g = ref
    assert g.groupby(IX_KEY[2])["species_group"].nunique().max() == 1, "a species has more than one group"
    keys["species_group"] = keys[IX_KEY[2]].map(g.drop_duplicates(IX_KEY[2]).set_index(IX_KEY[2])["species_group"])
    assert keys["species_group"].notna().all(), "index species without a group"
    lin_cols = [c for c in LINEAGE if c in ref.columns]
    if lin_cols:                                                    # taxids per rank, as the model saw them; NaN where NCBI has no such rank
        lin = g.drop_duplicates(IX_KEY[2]).set_index(IX_KEY[2])[lin_cols].astype(str)
        lin = lin.where(~lin.apply(lambda c: c.str.contains("_") | c.eq("nan")), np.nan)       # keep true taxids only: filled-in ids ('2870_c_subp') -> NaN
        keys = keys.merge(lin, left_on=IX_KEY[2], right_index=True, how="left")
    for regime, d in results.items():
        keys = keys.merge(_oof_table(d, regime), left_on=IX_KEY, right_index=True, how="left")
        have = keys[[f"err_{regime}_{e}" for e in ENDPOINTS]].notna().any(axis=1).mean()
        log(f"{regime}: OOF error attached to {have:.2%} of index keys")
    regs = list(results)
    for e in ENDPOINTS:                                             # per-key training counts do not depend on the regime (same rows): keep one n_<endpoint>
        base_n = keys[f"n_{regs[0]}_{e}"].fillna(0)
        for r in regs[1:]:
            assert (base_n == keys[f"n_{r}_{e}"].fillna(0)).all(), f"training counts differ between regimes for {e}"
        keys[f"n_{e}"] = base_n.astype(int)
    keys = keys.drop(columns=[f"n_{r}_{e}" for r in regs for e in ENDPOINTS])

    if ic.get("final_results"):
        fin = _read_results(_p(base, ic["final_results"]), colmap, need, optional=["uid"]).dropna(subset=["taxid"])
        fin["effect"] = strip_token_suffix_prefix(fin["effect"])
        fin["taxid"] = fin["taxid"].astype(str)
        fin = fin[~fin["taxid"].str.contains("_")]
        fin["endpoint"] = fin["endpoint"].astype(str)
        fin = fin.rename(columns={"canonical_smiles": IX_KEY[0], "taxid": IX_KEY[2]})
        assert len(fin) == len(ref), "the final-model results file has a different number of rows than the OOF results"
        if "uid" in fin and "uid" in ref:
            assert set(fin["uid"].astype(str)) == set(ref["uid"].astype(str)), "final-model results and OOF results hold different measurements"
        keys = keys.merge(_train_err_table(fin), left_on=IX_KEY, right_index=True, how="left")
        for e in ENDPOINTS:
            assert (keys[f"train_err_{e}"].notna() == (keys[f"n_{e}"] > 0)).all(), f"train_err_{e} is not present exactly where the group has {e} measurements"
        log("final-model training error attached:", {e: f"{keys[f'train_err_{e}'].notna().sum():,}" for e in ENDPOINTS})
    else:
        log("no final_results configured: the index carries no training errors")

    prov = ic.get("provenance")
    if prov:
        if not {"row_id", "uid", "conc", "conc_unit"} <= set(ref.columns):
            raise KeyError("the provenance table needs row_id, uid, conc and conc_unit in the results file")
        exp = _experimental_table(ref, _p(base, prov), ic.get("db_cols", DB_COLS), set(ic.get("proprietary", PROPRIETARY)))
        keys = keys.merge(exp, left_on=IX_KEY, right_index=True, how="left")
        for c in exp.columns:
            if c.startswith("n_exp_"):
                keys[c] = keys[c].fillna(0).astype(int)
        assert (keys[[c for c in keys if c.startswith("n_exp_")]].sum(axis=1) == keys[[f"n_{e}" for e in ENDPOINTS]].sum(axis=1)).all(), \
            "experiments per source do not add up to the per-endpoint training counts"
        log("experimental median present for", {e: f"{keys[f'experimental_median_{e}'].notna().mean():.1%}" for e in ENDPOINTS})
    else:
        log("no provenance table configured: the index carries no experimental values")
    X = l2_normalise(np.stack(emb["emb"].to_numpy()).astype(np.float32))
    return keys, X


def write_index(out: Path, keys: pd.DataFrame, X: np.ndarray, *, write_int8: bool = True, log=print) -> None:
    out.mkdir(parents=True, exist_ok=True)
    keys.to_parquet(out / KEYS_FILE, index=False)
    np.save(out / FP16_FILE, X.astype(np.float16))
    if write_int8:
        q, scale, lo = quantise_int8(X)
        np.savez_compressed(out / INT8_FILE, q=q, scale=scale, offset=lo)
        samp = np.random.default_rng(0).choice(len(X), min(2000, len(X)), replace=False)
        cos = (X[samp] * l2_normalise(dequantise(q, scale, lo))[samp]).sum(1)
        log(f"int8 fidelity: cosine to fp32 min {cos.min():.6f} mean {cos.mean():.6f}")


# =====================================================================================================================
def manifest(cfg: dict, tables: ReliabilityTables | None, held: pd.DataFrame | None, keys: pd.DataFrame | None) -> dict:
    rule, score = (tables.rule, tables.score) if tables else (RuleConfig.from_dict(cfg.get("rule")), ScoreConfig.from_dict(cfg.get("score")))
    m = {
        "generated": str(date.today()),
        "model": cfg.get("model", {}),
        "embedding": {"layer": 6, "name": "CLS_embeddings", "dim": None if keys is None else int(keys.attrs.get("dim", 768)), "l2_normalised": True,
                      "averaged_over": "administration route and lifestage, per chemical x species x effect"},
        "score": score.to_dict(), "rule": rule.to_dict(),
        "serve_time_algorithm": [
            "1. canonicalise the query SMILES with rdkit (stereochemistry removed), as in training",
            "2. embed the query with the final model; take the layer-6 CLS; L2-normalise",
            "3. regime = 'interpolation' if the canonical SMILES is in the index, else 'unseen_chemical'",
            f"4. cosine search the index (rows with an OOF error for the endpoint, in that regime); keep the top {score.k}"
            + ("" if score.setting == "all" else f" (pool restricted: {score.setting})"),
            {"werr": f"5. score = mean OOF error of the {score.k} neighbours weighted by 1/max(1-cosine, {score.distance_floor:g})^2 "
                     "(the floor caps the weight of an identical or near-identical neighbour, including the query's own group when it is in the index)",
             "err": f"5. score = mean OOF error of the {score.k} neighbours",
             "sim": f"5. score = negative mean cosine of the {score.k} neighbours"}[score.kind],
            "6. find the score's decile in the lookup table of that regime x endpoint",
            f"7. prediction reliability = Higher if >= {rule.high_min_share:.0%} of that decile's validation predictions were within {rule.low_fold_change_error_threshold:g}x, "
            f"Lower if < {rule.low_max_share:.0%}, else Moderate (first-crossing guard: never better than the previous decile)",
            "8. show the decile's own shares, medians and IQR (reliability_lookup.json), not a single number",
        ],
        "caveats": [
            "the statements are descriptive: they report how earlier cross-validated predictions with a similar score behaved, not a calibrated probability for this query",
            "validation rows are correlated (same chemical, species, chemical cluster), so the effective sample size is far below the row count; class boundaries are estimates",
            "train_err_<endpoint> is the final model's own error on the training measurements of the group (median, all sources incl. RTECS); it describes fit, not predictive performance",
            "a pool key's OOF error comes from a model that was trained on the query's own fold; at serving time the query was never in training (probably a modest effect, not quantified)",
            "fold models were trained on 90% of the data, the served model on 100%: the lookup describes the fold models",
            "errors are absolute errors in log10 units; 10**x converts to the fold change used in the paper",
            "no regime covers a species absent from training; the web service does not allow such a query",
            "retraining or changing the score invalidates the lookup tables: regenerate them with scripts/export_reliability_index.py",
        ],
    }
    if keys is not None:
        m["index"] = {"n_keys": int(len(keys)), "n_chemicals": int(keys[IX_KEY[0]].nunique()), "n_species": int(keys[IX_KEY[2]].nunique()),
                      "n_effects": int(keys["effect"].nunique()), "scope": "species-rank NCBI taxids only"}
    if held is not None and len(held):
        h = held.reset_index()
        m["validation_heldout"] = [dict(regime=r.regime, endpoint=r.endpoint, reliability=r.reliability, share_of_queries=round(float(r.share_of_queries), 4),
                                        n=int(r.n), obs_within=round(float(r.obs_within), 4), obs_beyond=round(float(r.obs_beyond), 4), folds_ok=f"{int(r.folds_ok)}/{int(r.folds)}")
                                   for r in h.itertuples()]
    return m


def run_export(cfg: dict, base: Path, out: Path, *, only: str = "all", debug=False, cache_dir=None, write_int8: bool = True, log=print) -> dict:
    """Run the requested parts (``only``: 'all', 'lookup' or 'index') and write the artifacts into ``out``."""
    out.mkdir(parents=True, exist_ok=True)
    tables = held = keys = None
    if only in ("all", "lookup"):
        tables, _, held = build_lookup(cfg, base, debug=debug, cache_dir=cache_dir, log=log)
        tables.save(out / LOOKUP_FILE)
        held.round(5).to_csv(out / HELDOUT_FILE)
        log(f"\nheld-out reliability check\n{held.round(3).to_string()}")
    if only in ("all", "index"):
        keys, X = build_index(cfg, base, log=log)
        keys.attrs["dim"] = int(X.shape[1])
        write_index(out, keys, X, write_int8=write_int8, log=log)
    new = manifest(cfg, tables, held, keys)
    old_path = out / MANIFEST_FILE
    if only != "all" and old_path.exists():                      # a partial run keeps the sections it did not regenerate
        try:
            old = json.loads(old_path.read_text())
            for k in ("index", "validation_heldout"):
                if k not in new and k in old:
                    new[k] = old[k]
        except (OSError, ValueError):
            pass
    old_path.write_text(json.dumps(new, indent=1))
    log(f"\nwrote to {out}")
    for f in sorted(os.listdir(out)):
        log(f"  {f:38s} {os.path.getsize(out / f) / 1e6:8.1f} MB")
    return dict(tables=tables, heldout=held, keys=keys)
