import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import _helpers  # noqa: F401
from trident_2_reliability.data_io import CLSTable, key_endpoint_error, load_cls, load_oof, read_table, species_group_map, strip_token_suffix_prefix


def oof_frame():
    return pd.DataFrame(dict(internal_id=range(6), SMILES=["A", "A", "A", "B", "B", "C"], effect=["<MOR>"] * 6, NCBI_rank_species=["10", "10", "10", "20", "4479_f_g", "30"],
                             endpoint=["EC50", "EC50", "EC10", "EC50", "EC50", "EC50"], absolute_error=[0.1, 0.3, 0.2, 1.0, 5.0, np.nan],
                             foldid=[1, 1, 1, 2, 2, 2], species_group_corrected=["<fish>", "<fish>", "<fish>", None, "<algae>", "<fish>"]))


class Loaders(unittest.TestCase):
    def test_load_oof_defaults_filter_and_normalise(self):
        d = load_oof(oof_frame())
        self.assertEqual(len(d), 4)                                                   # placeholder taxid and NaN error dropped
        self.assertEqual(set(d.effect), {"MOR"}); self.assertEqual(set(d.species_group), {"fish", "unmapped"})
        self.assertEqual(d.fold.dtype, np.int64)

    def test_load_oof_custom_column_names(self):
        raw = oof_frame().rename(columns=dict(SMILES="chem", NCBI_rank_species="tax", absolute_error="err", foldid="cv"))
        d = load_oof(raw, columns=dict(smiles="chem", taxid="tax", error="err", fold="cv"))
        self.assertEqual(len(d), 4)
        with self.assertRaises(KeyError):
            load_oof(raw)

    def test_key_endpoint_error_is_a_median_per_key(self):
        k = key_endpoint_error(load_oof(oof_frame()), endpoints=["EC50", "EC10"])
        a = k[(k.smiles == "A")].iloc[0]
        self.assertAlmostEqual(a.EC50, 0.2, places=6); self.assertAlmostEqual(a.EC10, 0.2, places=6)

    def test_species_group_map(self):
        self.assertEqual(species_group_map(load_oof(oof_frame()))["10"], "fish")

    def test_read_table_formats(self):
        d = oof_frame()
        with tempfile.TemporaryDirectory() as t:
            t = Path(t)
            d.to_parquet(t / "a.parquet"); d.to_csv(t / "a.csv", index=False)
            d.to_pickle(t / "z.pkl", compression="zip"); d.to_pickle(t / "plain.pkl")
            for f in ("a.parquet", "a.csv", "z.pkl", "plain.pkl"):
                self.assertEqual(len(read_table(t / f)), len(d), f)
            self.assertEqual(list(read_table(t / "a.parquet", columns=["SMILES"]).columns), ["SMILES"])

    def test_load_cls_normalises_filters_and_aligns(self):
        rng = np.random.default_rng(0)
        raw = pd.DataFrame(dict(fold_id=1, set=["train", "val", "train"], SMILES=["A", "B", "C"], effect=["<MOR>"] * 3, NCBI_rank_species=["10", "20", "99_c_o"]))
        raw["CLS_embeddings"] = list((rng.normal(size=(3, 8)) * 5).astype(np.float16))
        t = load_cls(raw)
        self.assertIsInstance(t, CLSTable); self.assertEqual(len(t), 2)
        np.testing.assert_allclose(np.linalg.norm(t.emb, axis=1), 1.0, atol=1e-5)
        sub = t.subset(t.meta["set"] == "val"); self.assertEqual(list(sub.meta.smiles), ["B"]); self.assertEqual(sub.emb.shape, (1, 8))

    def test_norm_helpers(self):
        self.assertEqual(list(strip_token_suffix_prefix(pd.Series(["<MOR>", "[x]", "y"]))), ["MOR", "x", "y"])

    def test_canonical_smiles_if_rdkit(self):
        try:
            import rdkit  # noqa: F401
        except ImportError:
            self.skipTest("rdkit not installed")
        from trident_2_reliability.data_io import canonical_smiles
        self.assertEqual(canonical_smiles("OCC"), "CCO"); self.assertEqual(canonical_smiles("C[C@H](N)C(=O)O"), canonical_smiles("C[C@@H](N)C(=O)O"))   # stereo removed
        self.assertEqual(canonical_smiles("not a smiles"), "not a smiles")


if __name__ == "__main__":
    unittest.main()
