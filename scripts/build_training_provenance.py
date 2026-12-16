"""Attach the source database to every training row (``inputs/training_provenance.parquet``).

The preprocessed training data has no source information beyond ``data_source``. Rows from the merged REACH / ECOTOX / EFSA
file carry ``SK_unique_id = "aqter<N>"``, N = 1-based row in that merged file
(preprocess_tox_data/scripts/step1.py::preprocess_aqter). That row gives ``database`` and ``result_id``. Rows of the other sources get ``database`` from ``data_source``. The positional join is verified: the species latin
name and the CAS number of the training row must agree with the merged file's row (``join_check_latin`` / ``join_check_cas``).

The reliability export uses ``database`` to count experiments per source and to leave out sources whose values must not be shown.
Output: one row per training row, ``row`` = position in the training data.

Usage:
  python scripts/build_training_provenance.py --metadata /path/2025-06-24_Merged_REACH_ECOTOX_EFSA.txt \\
      [--training inputs/preprocessed_tox_data_SK_2026-04-17.pkl.zip] [--out inputs/training_provenance.parquet]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parents[1]


def build(training: Path, metadata: Path) -> pd.DataFrame:
    tr = pd.read_pickle(training, compression="zip").reset_index(drop=True)
    m = pd.read_csv(metadata, sep="\t", encoding="ISO-8859-1", dtype=str, low_memory=False,
                    usecols=["latin_name", "result_id", "CAS", "database", "endpoint", "effect"])
    print(f"metadata file rows: {len(m):,}")
    out = pd.DataFrame({"row": np.arange(len(tr)), "SK_unique_id": tr.SK_unique_id, "data_source": tr.data_source})
    is_aq = tr.SK_unique_id.str.match(r"^aqter\d+$")
    idx = tr.SK_unique_id.where(is_aq).str.replace("aqter", "", regex=False).astype(float) - 1
    sel = idx.dropna().astype(int)
    mm = m.iloc[sel.values].reset_index(drop=True)
    for c in ["database", "result_id"]:
        out.loc[sel.index, c] = mm[c].values
    # verify the positional join: latin name and CAS must agree with the training row
    lat_ok = (tr.loc[sel.index, "species_latin_name"].astype(str).str.lower().str.strip().values
              == mm.latin_name.astype(str).str.lower().str.strip().values)
    cas_tr = tr.loc[sel.index, "cas"].astype(str).str.replace("-", "", regex=False).str.strip().values
    cas_m = mm.CAS.astype(str).str.replace(r"\.0$", "", regex=True).str.strip().values
    cas_ok = cas_tr == cas_m
    print(f"aqter rows: {len(sel):,}; latin_name agrees {lat_ok.mean():.4%}; CAS agrees {cas_ok.mean():.4%}")
    out.loc[sel.index, "join_check_latin"] = lat_ok
    out.loc[sel.index, "join_check_cas"] = cas_ok
    out.loc[~is_aq, "database"] = tr.loc[~is_aq, "data_source"].str.replace(r"\.(txt|csv)$", "", regex=True)
    out = out.sort_values("row").reset_index(drop=True)
    print(out.database.value_counts(dropna=False).to_string())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", required=True, type=Path, help="the metadata REACH / ECOTOX / EFSA tab-separated file")
    ap.add_argument("--training", type=Path, default=HERE / "inputs" / "preprocessed_tox_data_SK_2026-04-17.pkl.zip")
    ap.add_argument("--out", type=Path, default=HERE / "inputs" / "training_provenance.parquet")
    a = ap.parse_args()
    out = build(a.training, a.metadata)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out, index=False)
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
