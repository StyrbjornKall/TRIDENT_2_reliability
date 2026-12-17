"""Synthetic stand-in for the TRIDENT-2 result files, in the same schemas, so the whole pipeline can be run and tested anywhere.

    python -m trident_2_reliability.synthetic --out /tmp/rk_demo
    python scripts/export_reliability_index.py --config /tmp/rk_demo/export_config.json --out /tmp/rk_demo/data

The data have a planted structure: chemicals sit in clusters in embedding space, every cluster has its own error level, so the
neighbours' OOF errors really do predict a query's error and the lookup tables come out ordered (low deciles reliable, high not).
Nothing here says anything about the real model.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ENDPOINTS

SWEEPS = {"interpolation": "synsweepA", "unseen_chemical": "synsweepB"}
EFFECTS = ["MOR", "GRO", "REP"]


def make_synthetic_dataset(out_dir, *, n_chem: int = 600, n_species: int = 30, n_folds: int = 5, dim: int = 32, seed: int = 0) -> Path:
    """Write sweep result files, per-fold CLS files, a final-model CLS file and an export config into ``out_dir``. Returns the config path."""
    rng = np.random.default_rng(seed)
    out = Path(out_dir)
    (out / "sweeps").mkdir(parents=True, exist_ok=True)
    n_clusters, n_groups = 24, 3
    cl_c = rng.normal(size=(n_clusters, dim)); sp_c = rng.normal(size=(n_groups, dim)); ef_c = rng.normal(size=(len(EFFECTS), dim))
    cl_hard = rng.lognormal(mean=-0.3, sigma=0.7, size=n_clusters)                    # error level per chemical cluster (the planted signal)
    chem_cluster = rng.integers(0, n_clusters, n_chem)
    chem_vec = cl_c[chem_cluster] * 1.0 + rng.normal(size=(n_chem, dim)) * 0.35
    chem_hard = cl_hard[chem_cluster] * rng.lognormal(0, 0.25, n_chem)
    species_ids = [str(1000 + 7 * i) for i in range(n_species)]
    sp_group = rng.integers(0, n_groups, n_species)
    group_names = ["fish", "algae", "crustaceans"]
    sp_vec = sp_c[sp_group] * 0.4 + rng.normal(size=(n_species, dim)) * 0.2

    # keys: (chemical, effect, species)
    keys = []
    for c in range(n_chem):
        for s in rng.choice(n_species, size=rng.integers(3, 8), replace=False):
            for e in rng.choice(len(EFFECTS), size=rng.integers(1, 3), replace=False):
                keys.append((c, int(e), int(s)))
    keys = pd.DataFrame(keys, columns=["c", "e", "s"])
    keys["smiles"] = [f"SYN{c:04d}" for c in keys.c]
    keys["effect"] = [f"<{EFFECTS[e]}>" for e in keys.e]
    keys["taxid"] = [species_ids[s] for s in keys.s]
    keys["group"] = [f"<{group_names[sp_group[s]]}>" for s in keys.s]
    emb = chem_vec[keys.c] + sp_vec[keys.s] + ef_c[keys.e] * 0.5 + rng.normal(size=(len(keys), dim)) * 0.1
    emb = (emb / np.linalg.norm(emb, axis=1, keepdims=True)).astype(np.float32)
    keys["kid"] = np.arange(len(keys))

    # measurement rows: every key has 1..4 measurements for 1..2 endpoints
    rows = []
    for k in keys.itertuples():
        for ep in rng.choice(len(ENDPOINTS), size=rng.integers(1, 3), replace=False, p=[0.55, 0.1, 0.2, 0.15]):
            for _ in range(rng.integers(1, 4)):
                rows.append((k.kid, ENDPOINTS[ep]))
    rows = pd.DataFrame(rows, columns=["kid", "endpoint"]).reset_index(names="internal_id")
    rows = rows.merge(keys[["kid", "c", "smiles", "effect", "taxid", "group", "s"]], on="kid")
    lineage = {t: {f"NCBI_rank_{r}": str(100 + i * 11 + j) for j, r in enumerate(("superkingdom", "kingdom", "phylum", "subphylum", "class", "order", "family", "genus"))}
               for i, t in enumerate(species_ids)}

    def sweep_frame(regime: str, seed_off: int) -> pd.DataFrame:
        r = np.random.default_rng(seed + seed_off)
        d = rows.copy()
        if regime == "interpolation":                                                   # fold by key: unseen (chemical, species) combinations
            fold_of_key = r.integers(1, n_folds + 1, len(keys)); d["foldid"] = fold_of_key[d.kid]
        else:                                                                           # fold by chemical: whole chemicals held out
            fold_of_chem = r.integers(1, n_folds + 1, n_chem); d["foldid"] = fold_of_chem[d.c]
        sd = 0.12 + 0.55 * chem_hard[d.c] * (1.0 if regime == "interpolation" else 1.4)
        d["absolute_error"] = np.abs(r.normal(0, sd)).astype(np.float32)
        d["SMILES"], d["SMILES_Canonical_RDKit"] = d.smiles, d.smiles
        d["NCBI_rank_species"] = d.taxid
        d["species_group_corrected"] = d.group
        d["conc"] = r.normal(0, 1, len(d)).astype(np.float32); d["conc_unit"] = "mg/l"; d["SK_unique_id"] = d.internal_id.astype(str)
        for col in next(iter(lineage.values())):
            d[col] = [lineage[t][col] for t in d.taxid]
        d["NCBI_rank_species"] = d.taxid
        d = d[["internal_id", "SK_unique_id", "SMILES", "SMILES_Canonical_RDKit", "effect", "endpoint", "NCBI_rank_species",
                  "species_group_corrected", "conc", "conc_unit", "absolute_error", "foldid"] + list(next(iter(lineage.values())))]
        extra = d.head(20).copy(); extra["NCBI_rank_species"] = np.nan              # rows without a true species: discarded on load
        return pd.concat([d, extra], ignore_index=True)

    cfg_regimes = {}
    for off, (regime, sweep) in enumerate(SWEEPS.items()):
        d = sweep_frame(regime, off + 1)
        d.to_pickle(out / "sweeps" / f"{sweep}_results.pkl", compression="zip")
        kf = d.merge(rows[["internal_id", "kid"]], on="internal_id").groupby("kid").foldid.first().reindex(keys.kid).to_numpy()
        for k in range(1, n_folds + 1):
            r = np.random.default_rng(seed * 100 + k + off * 17)
            noisy = emb + r.normal(size=emb.shape).astype(np.float32) * 0.03                 # each fold model has its own (slightly different) geometry
            tab = pd.DataFrame(dict(fold_id=k, set=np.where(kf == k, "val", "train"), SMILES=keys.smiles, effect=keys.effect, NCBI_rank_species=keys.taxid))
            tab["CLS_embeddings"] = list(noisy.astype(np.float16))
            tab.to_pickle(out / "sweeps" / f"{sweep}_fold_{k}_cls.pkl", compression="zip")
        cfg_regimes[regime] = dict(sweep=sweep, oof=f"sweeps/{sweep}_results.pkl", cls_fold_template=f"sweeps/{sweep}_fold_{{fold}}_cls.pkl", folds=list(range(1, n_folds + 1)))
    fin = d.copy()                                                                          # the final model has seen every measurement: it fits them much better
    fin["absolute_error"] = (fin["absolute_error"] * 0.3).astype(np.float32)
    fin.to_pickle(out / "final_results.pkl", compression="zip")
    final = pd.DataFrame(dict(fold_id=0, set="all", SMILES=keys.smiles, effect=keys.effect, NCBI_rank_species=keys.taxid))
    final["CLS_embeddings"] = list(emb.astype(np.float16))
    final = pd.concat([final, final.head(5).assign(NCBI_rank_species="9999999")], ignore_index=True)        # a taxon that is not a species in the results: dropped
    final.to_pickle(out / "final_cls.pkl", compression="zip")

    dbs = np.random.default_rng(seed + 99).choice(["ECOTOX", "REACH", "EFSA", "rtecs_v3"], size=len(rows), p=[0.5, 0.2, 0.05, 0.25])
    pd.DataFrame(dict(row=rows.internal_id.to_numpy(), SK_unique_id=rows.internal_id.astype(str).to_numpy(), database=dbs)).to_parquet(out / "provenance.parquet", index=False)

    cfg = dict(out_dir="data", score=dict(kind="werr", k=20, setting="all", distance_floor=0.005), rule=dict(low_fold_change_error_threshold=5, high_fold_change_error_threshold=50, high_min_share=0.8, low_max_share=0.5, min_fit=300),
               regimes=cfg_regimes, index=dict(final_cls="final_cls.pkl", final_results="final_results.pkl", provenance="provenance.parquet", reference_regime="unseen_chemical", write_int8=True),
               model=dict(run="synthetic", note="synthetic data, not a real model"))
    p = out / "export_config.json"
    p.write_text(json.dumps(cfg, indent=1))
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    print("config:", make_synthetic_dataset(a.out, seed=a.seed))


if __name__ == "__main__":
    main()
