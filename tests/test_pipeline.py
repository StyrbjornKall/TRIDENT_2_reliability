"""End to end on synthetic data: generate -> export (lookup + index) -> serve -> card."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import _helpers  # noqa: F401
from trident_2_reliability import ReliabilityService, ReliabilityTables, render_card_html
from trident_2_reliability.config import HIGH, LOW, MODERATE, NO_ESTIMATE
from trident_2_reliability.export import load_config, run_export
from trident_2_reliability.synthetic import make_synthetic_dataset


class Pipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name)
        cfg_path = make_synthetic_dataset(cls.root, n_chem=300, n_folds=5, seed=3)
        cls.cfg, cls.base = load_config(cfg_path)
        cls.out = cls.root / "data"
        cls.res = run_export(cls.cfg, cls.base, cls.out, cache_dir=cls.root / "cache", log=lambda *a: None)
        cls.svc = ReliabilityService.load(cls.out)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_artifacts_written(self):
        names = {p.name for p in self.out.iterdir()}
        self.assertTrue({"reliability_lookup.json", "reliability_heldout.csv", "reliability_index_keys.parquet", "reliability_index_L6_fp16.npy",
                         "reliability_index_L6_int8.npz", "reliability_manifest.json"} <= names)
        json.loads((self.out / "reliability_manifest.json").read_text())

    def test_index_is_row_aligned_and_normalised(self):
        ix = self.svc.index
        self.assertEqual(len(ix.keys), len(ix.emb))
        np.testing.assert_allclose(np.linalg.norm(ix.emb, axis=1), 1.0, atol=2e-3)
        self.assertTrue({"err_interpolation_EC50", "err_unseen_chemical_EC50", "n_EC50", "species_group"} <= set(ix.keys.columns))
        self.assertEqual(ix.regimes, ("interpolation", "unseen_chemical"))
        self.assertEqual(self.svc.index.keys.NCBI_rank_species.map(type).eq(str).all(), True)

    def test_lookup_orders_reliability_in_held_out_folds(self):
        h = self.res["heldout"]
        for (regime, ep), g in h.groupby(level=[0, 1]):
            g = g.droplevel([0, 1])
            if HIGH in g.index and LOW in g.index:
                self.assertGreater(g.loc[HIGH, "obs_within"], g.loc[LOW, "obs_within"], (regime, ep))
            if HIGH in g.index:
                self.assertGreaterEqual(g.loc[HIGH, "obs_within"], self.svc.tables.rule.high_min_share - 0.08, (regime, ep))

    def test_assess_member_and_new_chemical(self):
        ix, k = self.svc.index, self.svc.index.keys.iloc[10]
        p = self.svc.assess(ix.emb[10], smiles=k.SMILES_Canonical_RDKit, effect=k.effect, taxid=k.NCBI_rank_species)
        self.assertEqual(p["regime"], "interpolation")
        self.assertTrue(all(e["reliability"] in (HIGH, MODERATE, LOW, NO_ESTIMATE) for e in p["endpoints"]))
        q = np.random.default_rng(1).normal(size=ix.emb.shape[1])
        p2 = self.svc.assess(q, smiles="NOT_IN_INDEX", effect="<MOR>", taxid=k.NCBI_rank_species)
        self.assertEqual(p2["regime"], "unseen_chemical"); self.assertIn("new chemical", p2["subtitle"])
        for pp in (p, p2):
            self.assertTrue(render_card_html(pp).startswith("<div"))

    def test_exact_group_takes_part_in_the_search_with_a_capped_weight(self):
        ix, k = self.svc.index, self.svc.index.keys.iloc[10]
        kw = dict(smiles=k.SMILES_Canonical_RDKit, effect=k.effect, taxid=k.NCBI_rank_species, endpoints=["EC50"])
        with_own = self.svc.assess(ix.emb[10], **kw)["endpoints"][0]
        without = self.svc.assess(ix.emb[10], exclude=10, **kw)["endpoints"][0]
        own = float(ix.keys.iloc[10].err_interpolation_EC50)
        if np.isfinite(own):
            self.assertAlmostEqual(with_own["exact_match"]["error_log10"], own, places=5)
            self.assertEqual(without["exact_match"], with_own["exact_match"])      # reported regardless of the exclusion
            self.assertNotAlmostEqual(with_own["score"], own, places=3)            # capped: the group does not replace the average
            self.assertNotEqual(with_own["score"], without["score"])
        else:
            self.assertIsNone(with_own["exact_match"])

    def test_non_species_rows_are_discarded(self):
        n_final = len(pd.read_pickle(self.base / "final_cls.pkl", compression="zip"))
        self.assertEqual(len(self.svc.index.keys), n_final - 5)                    # the 5 rows of a non-species taxon are dropped
        self.assertTrue(self.svc.index.keys.NCBI_rank_species.str.fullmatch(r"\d+").all())
        self.assertNotIn("9999999", set(self.svc.index.keys.NCBI_rank_species))

    def test_reported_values_come_from_shown_sources_only(self):
        ix = self.svc.index
        self.assertTrue(any(c.startswith("n_exp_") for c in ix.keys.columns))
        n_exp = ix.keys[[c for c in ix.keys if c.startswith("n_exp_")]].sum(axis=1)
        self.assertTrue((n_exp.to_numpy() == ix.keys[[f"n_{e}" for e in ("EC50", "EC10", "NOEC", "LOEC")]].sum(axis=1).to_numpy()).all())
        i = int(np.flatnonzero(ix.keys.experimental_median_EC50.notna())[0])
        k = ix.keys.iloc[i]
        r = ix.reported(i, "EC50")
        self.assertTrue(np.isfinite(r["value_log10"])); self.assertEqual(r["unit"], "mg/l"); self.assertGreaterEqual(r["n_measurements"], 1)
        only_rtecs = ix.keys[(ix.keys.n_EC50 > 0) & (ix.keys.n_exp_rtecs == ix.keys.n_EC50 + ix.keys.n_EC10 + ix.keys.n_NOEC + ix.keys.n_LOEC)]
        self.assertTrue(only_rtecs.experimental_median_EC50.isna().all())            # a group whose rows are all from a hidden source shows no value
        p = self.svc.assess(ix.emb[i], smiles=k.SMILES_Canonical_RDKit, effect=k.effect, taxid=k.NCBI_rank_species, endpoints=["EC50"])
        self.assertIn("reported: ", render_card_html(p))

    def test_training_fit_and_experimental_data_flag(self):
        ix = self.svc.index
        self.assertTrue({f"train_err_{e}" for e in ("EC50", "EC10", "NOEC", "LOEC")} <= set(ix.keys.columns))
        for e in ("EC50", "NOEC"):
            has = ix.keys[f"n_{e}"] > 0
            self.assertTrue((ix.keys[f"train_err_{e}"].notna() == has).all())
        i = int(np.flatnonzero(ix.keys.n_EC50 > 0)[0]); k = ix.keys.iloc[i]
        f = ix.training_fit(i, "EC50")
        self.assertAlmostEqual(f["error_log10"], float(k.train_err_EC50), places=5); self.assertEqual(f["n_measurements"], int(k.n_EC50))
        self.assertLess(f["error_log10"], float(k.err_unseen_chemical_EC50) + 1e-6)          # synthetic final fit is tighter than the held-out error
        self.assertIsNone(ix.training_fit(None, "EC50")); self.assertIsNone(ix.training_fit(i, "NOT_AN_ENDPOINT"))
        p = self.svc.assess(ix.emb[i], smiles=k.SMILES_Canonical_RDKit, effect=k.effect, taxid=k.NCBI_rank_species)
        en = {e["endpoint"]: e for e in p["endpoints"]}
        self.assertTrue(en["EC50"]["experimental_data"]); self.assertAlmostEqual(en["EC50"]["exact_match"]["train_error_log10"], f["error_log10"], places=5)
        for ep, e in en.items():
            self.assertEqual(e["experimental_data"], bool(k[f"n_{ep}"] > 0), ep)
        self.assertIn("Experimental data available", render_card_html(p))
        q = np.random.default_rng(5).normal(size=ix.emb.shape[1])
        p2 = self.svc.assess(q, smiles="NOT_IN_INDEX", effect=k.effect, taxid=k.NCBI_rank_species)
        self.assertFalse(any(e["experimental_data"] or e["check_source"] for e in p2["endpoints"]))
        self.assertNotIn("Experimental data available", render_card_html(p2))

    def test_new_chemical_has_no_exact_match(self):
        k = self.svc.index.keys.iloc[10]
        q = np.random.default_rng(2).normal(size=self.svc.index.emb.shape[1])
        p = self.svc.assess(q, smiles="NOT_IN_INDEX", effect=k.effect, taxid=k.NCBI_rank_species, endpoints=["EC50"])
        self.assertIsNone(p["endpoints"][0]["exact_match"])

    def test_cached_rerun_reproduces_the_tables(self):
        again = run_export(self.cfg, self.base, self.root / "data2", only="lookup", cache_dir=self.root / "cache", log=lambda *a: None)
        a, b = json.loads((self.out / "reliability_lookup.json").read_text()), json.loads((self.root / "data2" / "reliability_lookup.json").read_text())
        self.assertEqual(a["tables"], b["tables"])

    def test_rule_limits_change_without_recomputing_scores(self):
        cfg = json.loads(json.dumps(self.cfg)); cfg["rule"]["high_min_share"] = 0.95
        r = run_export(cfg, self.base, self.root / "data3", only="lookup", cache_dir=self.root / "cache", log=lambda *a: None)
        n_hi = lambda t: sum(r_["reliability"] == HIGH for tb in t.tables.values() for r_ in tb["deciles"])
        self.assertLess(n_hi(r["tables"]), n_hi(self.res["tables"]))

    def test_n_neighbours_and_neighbour_table(self):
        ix, k = self.svc.index, self.svc.index.keys.iloc[5]
        s = ix.score(ix.emb[5], "EC50", "interpolation", self.svc.tables.score, effect=k.effect, exclude=5)
        self.assertEqual(s["n_neighbours"], self.svc.tables.score.k)
        t = ix.neighbour_table(ix.emb[5], "EC50", "interpolation", self.svc.tables.score, effect=k.effect, top=5, exclude=5)
        self.assertEqual(len(t), 5); self.assertTrue((np.diff(t.cosine) <= 1e-6).all()); self.assertNotIn(5, t.index)

    def test_payload_has_knn_cos_sim_and_sorted_neighbours(self):
        ix, k = self.svc.index, self.svc.index.keys.iloc[5]
        p = self.svc.assess(ix.emb[5], smiles=k.SMILES_Canonical_RDKit, effect=k.effect, taxid=k.NCBI_rank_species, exclude=5, endpoints=["EC50"])
        e = p["endpoints"][0]
        nb = e["neighbors_sorted"]
        self.assertEqual(len(nb), self.svc.tables.score.k)
        self.assertEqual(set(nb[0]), {"smiles", "species", "species_group", "effect", "cos_sim", "oof_error", "training_error"})
        sims = [r["cos_sim"] for r in nb]
        self.assertEqual(sims, sorted(sims, reverse=True))
        self.assertAlmostEqual(e["knn_cos_sim"], float(np.mean(sims)), places=5)
        self.assertEqual(e["max_cos_sim"], sims[0])
        json.dumps(p)

    def test_int8_copy_gives_the_same_neighbours_roughly(self):
        a = self.svc.index
        b = type(a).load(self.out, prefer="int8")
        q = a.emb[7]
        ia = np.argsort(-(a.emb @ q))[:5]; ib = np.argsort(-(b.emb @ q))[:5]
        self.assertGreaterEqual(len(set(ia) & set(ib)), 4)


if __name__ == "__main__":
    unittest.main()
