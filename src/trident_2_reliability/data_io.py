"""Loading the two inputs of the whole pipeline, flexibly: out-of-fold (OOF) errors and CLS embedding tables.

Both loaders accept a file path (parquet / csv / pickle, including the zip-compressed ``*.pkl`` files this project writes)
or an already loaded DataFrame, and a ``columns`` mapping from the standard names used inside this package to the column
names of your file. The defaults match the TRIDENT-2 result files, so for those nothing needs to be configured.

Standard names inside the package
---------------------------------
OOF table : ``smiles, effect, taxid, endpoint, error, fold`` (+ optional ``row_id, species_group``)
            ``error`` is the absolute error in log10 units, ``fold`` the cross-validation fold that held the row out.
CLS table : ``CLSTable.meta`` has ``smiles, effect, taxid`` (+ optional ``set, fold``); ``CLSTable.emb`` is the
            (n, d) float32 L2-normalised embedding matrix, row-aligned to ``meta``.

The join key between the two is always ``KEY = (smiles, effect, taxid)``: one chemical x effect x species group. The
``smiles`` column must hold the same kind of string (raw or canonical) in both inputs.
"""
from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ENDPOINTS

KEY = ["smiles", "effect", "taxid"]

#: standard name -> column name in the TRIDENT-2 sweep result files (``<sweep>_val_data_epoch_70_results_no_CLS.pkl``)
OOF_COLUMNS = dict(row_id="internal_id", smiles="SMILES", effect="effect", taxid="NCBI_rank_species", endpoint="endpoint",
                   error="absolute_error", fold="foldid", species_group="species_group_corrected")
#: standard name -> column name in the TRIDENT-2 CLS files (``<sweep>_fold_<k>_epoch_70_trainval_CLS_embeddings.pkl.zip``)
CLS_COLUMNS = dict(smiles="SMILES", effect="effect", taxid="NCBI_rank_species", set="set", fold="fold_id", embedding="CLS_embeddings")


_WRAPPERS = re.compile(r"[<>\[\]]")


def strip_token_suffix_prefix(s: pd.Series) -> pd.Series:
    """Strip ``<>`` / ``[]`` wrappers ('<MOR>' -> 'MOR'). Apply on both sides of every join."""
    return s.astype(str).str.replace(_WRAPPERS, "", regex=True)


def l2_normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def read_table(source, columns: list[str] | None = None) -> pd.DataFrame:
    """DataFrame passthrough, or read a parquet / csv / (zip-compressed) pickle file."""
    if isinstance(source, pd.DataFrame):
        return source if columns is None else source[list(columns)]
    p = Path(source)
    name = p.name.lower()
    if name.endswith(".parquet"):
        return pd.read_parquet(p, columns=columns)
    if name.endswith((".csv", ".csv.gz", ".csv.zip")):
        return pd.read_csv(p, usecols=columns)
    try:                                                    # this project's pickles are zip-compressed even when named *.pkl
        d = pd.read_pickle(p, compression="zip")
    except zipfile.BadZipFile:
        d = pd.read_pickle(p)
    return d if columns is None else d[list(columns)]


def _colmap(defaults: dict, override: dict | None) -> dict:
    m = dict(defaults)
    m.update(override or {})
    return m


# ---------------------------------------------------------------------------------------------------------------------
# OOF errors
# ---------------------------------------------------------------------------------------------------------------------
def load_oof(source, columns: dict | None = None) -> pd.DataFrame:
    """Out-of-fold errors of one cross-validation sweep, one row per measurement, with the standard column names.

    Required columns: smiles, effect, taxid, endpoint, error, fold. Optional: row_id, species_group. Rows with a missing
    required value, or whose taxid is not a species id are dropped.
    """
    cm = _colmap(OOF_COLUMNS, columns)
    required = ["smiles", "effect", "taxid", "endpoint", "error", "fold"]
    optional = [c for c in ("row_id", "species_group") if cm.get(c)]
    raw = read_table(source)
    optional = [c for c in optional if cm[c] in raw.columns]
    missing = [cm[c] for c in required if cm[c] not in raw.columns]
    if missing:
        raise KeyError(f"OOF table lacks columns {missing}; pass `columns={{standard_name: your_column}}` to map them")
    d = raw[[cm[c] for c in required + optional]].rename(columns={cm[c]: c for c in required + optional})
    d = d.dropna(subset=required)
    d["taxid"] = d["taxid"].astype(str)
    d = d[~d["taxid"].str.contains("_")].copy()
    d["effect"] = strip_token_suffix_prefix(d["effect"])
    d["endpoint"] = d["endpoint"].astype(str)
    d["fold"] = d["fold"].astype(int)
    d["error"] = d["error"].astype(np.float32)
    if "species_group" in d:
        d["species_group"] = strip_token_suffix_prefix(d["species_group"].fillna("unmapped"))
    return d.reset_index(drop=True)


def key_endpoint_error(rows: pd.DataFrame, endpoints=ENDPOINTS) -> pd.DataFrame:
    """Median error per (key, endpoint). Wide: one column per endpoint (NaN = no measurement); key columns included."""
    g = rows.groupby(KEY + ["endpoint"], sort=False)["error"].median()
    return g.unstack("endpoint").reindex(columns=list(endpoints)).reset_index()


def species_group_map(oof: pd.DataFrame) -> dict:
    """taxid -> species group, from the OOF table's ``species_group`` column (one group per species is asserted)."""
    if "species_group" not in oof:
        raise KeyError("the OOF table has no species_group column; needed for the 'group' and 'effect+group' neighbour settings")
    assert oof.groupby("taxid")["species_group"].nunique().max() == 1, "a species has more than one species group"
    return oof.drop_duplicates("taxid").set_index("taxid")["species_group"].to_dict()


# ---------------------------------------------------------------------------------------------------------------------
# CLS tables
# ---------------------------------------------------------------------------------------------------------------------
@dataclass
class CLSTable:
    """CLS embeddings with their keys: ``meta`` (n rows) and ``emb`` (n, d), L2-normalised float32, row-aligned."""
    meta: pd.DataFrame
    emb: np.ndarray

    def __len__(self) -> int:
        return len(self.meta)

    def subset(self, mask) -> "CLSTable":
        mask = np.asarray(mask, bool)
        return CLSTable(self.meta[mask].reset_index(drop=True), self.emb[mask])


def load_cls(source, columns: dict | None = None, normalise: bool = True) -> CLSTable:
    """A CLS table: required columns smiles, effect, taxid, embedding; optional set ('train'/'val'/'all') and fold.

    The embedding column holds one (d,) array per row (as in the TRIDENT-2 files). Only species-rank rows are kept.
    """
    cm = _colmap(CLS_COLUMNS, columns)
    raw = read_table(source)
    required = ["smiles", "effect", "taxid", "embedding"]
    missing = [cm[c] for c in required if cm[c] not in raw.columns]
    if missing:
        raise KeyError(f"CLS table lacks columns {missing}; pass `columns={{standard_name: your_column}}` to map them")
    optional = [c for c in ("set", "fold") if cm.get(c) in raw.columns]
    d = raw[[cm[c] for c in required + optional]].rename(columns={cm[c]: c for c in required + optional})
    d["taxid"] = d["taxid"].astype(str)
    keep = ~d["taxid"].str.contains("_")
    d = d[keep].reset_index(drop=True)
    emb = np.stack(d.pop("embedding").to_numpy()).astype(np.float32)
    d["effect"] = strip_token_suffix_prefix(d["effect"])
    if "fold" in d:
        d["fold"] = d["fold"].astype(int)
    return CLSTable(d, l2_normalise(emb) if normalise else emb)


def canonical_smiles(smiles: str) -> str:
    """The training canonicalisation: RDKit canonical SMILES, stereochemistry removed; unparsable strings are returned as-is.

    Needs RDKit (an optional dependency). The model and the index only ever saw the canonical form, so canonicalise user
    input before embedding it and before calling ``ReliabilityIndex.regime_for``.
    """
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    return smiles if m is None else Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)
