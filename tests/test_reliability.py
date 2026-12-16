import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import _helpers  # noqa: F401
from trident_2_reliability.config import HIGH, LOW, MODERATE, NO_ESTIMATE, RuleConfig, ScoreConfig
from trident_2_reliability.reliability import ReliabilityTables, assign_reliability, decile_of, decile_rows, fit_deciles, heldout_report, reliability_of


def samples(n=6000, seed=0, regimes=("interpolation",), endpoints=("EC50",)):
    rng = np.random.default_rng(seed)
    parts = []
    for r in regimes:
        for e in endpoints:
            s = rng.gamma(2, 0.2, n)
            err = np.abs(rng.normal(0, 0.1 + 1.2 * s))
            parts.append(pd.DataFrame(dict(regime=r, endpoint=e, fold=rng.integers(1, 6, n), key_id=np.arange(n), error=err, error_key=err, score=s)))
    return pd.concat(parts, ignore_index=True)


class Deciles(unittest.TestCase):
    def test_shares_add_to_one_and_counts_match(self):
        d = samples()
        edges, rows = decile_rows(d.score.to_numpy(), d.error.to_numpy(), RuleConfig())
        self.assertEqual(sum(r["n"] for r in rows), len(d))
        for r in rows:
            self.assertAlmostEqual(r["within"] + r["mid"] + r["beyond"], 1.0, places=9)
            self.assertLessEqual(r["p25"], r["median"]); self.assertLessEqual(r["median"], r["p75"])
        self.assertEqual(len(edges), 11)

    def test_decile_of_edges_and_out_of_range(self):
        edges = np.linspace(0, 10, 11)
        self.assertEqual(list(decile_of(edges, [-5, 0, 0.99, 1.0, 9.99, 10, 99])), [0, 0, 0, 1, 9, 9, 9])

    def test_tiers_are_tunable(self):
        d = samples()
        a = fit_deciles(d.score.to_numpy(), d.error.to_numpy(), RuleConfig(low_fold_change_error_threshold=5))["deciles"]
        b = fit_deciles(d.score.to_numpy(), d.error.to_numpy(), RuleConfig(low_fold_change_error_threshold=2))["deciles"]
        self.assertTrue(all(y["within"] <= x["within"] for x, y in zip(a, b)))
        self.assertNotEqual([x["within"] for x in a], [x["within"] for x in b])


class Rule(unittest.TestCase):
    rule = RuleConfig(high_min_share=0.8, low_max_share=0.5)

    def test_boundaries(self):
        raw, fin = assign_reliability([dict(within=w) for w in (0.80, 0.799, 0.50, 0.499)], self.rule)
        self.assertEqual(raw, [HIGH, MODERATE, MODERATE, LOW])
        self.assertEqual(fin, raw)

    def test_first_crossing_guard_holds_recovering_decile(self):
        raw, fin = assign_reliability([dict(within=w) for w in (.95, .78, .82, .4, .6, .45)], self.rule)
        self.assertEqual(raw, [HIGH, MODERATE, HIGH, LOW, MODERATE, LOW])
        self.assertEqual(fin, [HIGH, MODERATE, MODERATE, LOW, LOW, LOW])
        order = [HIGH, MODERATE, LOW]
        self.assertTrue(all(order.index(a) <= order.index(b) for a, b in zip(fin, fin[1:])))

    def test_guard_is_a_no_op_on_monotone_data(self):
        raw, fin = assign_reliability([dict(within=w) for w in np.linspace(0.99, 0.1, 10)], self.rule)
        self.assertEqual(raw, fin)

    def test_config_validation(self):
        with self.assertRaises(ValueError):
            RuleConfig(low_fold_change_error_threshold=50, high_fold_change_error_threshold=5)
        with self.assertRaises(ValueError):
            RuleConfig(high_min_share=0.4, low_max_share=0.6)
        with self.assertRaises(ValueError):
            ScoreConfig(kind="nope")


class Tables(unittest.TestCase):
    def setUp(self):
        self.s = samples(regimes=("interpolation", "unseen_chemical"), endpoints=("EC50", "EC10"))
        self.t = ReliabilityTables.fit(self.s, RuleConfig(min_fit=100), ScoreConfig(), log=lambda *a: None)

    def test_lookup_orders_reliability_with_score(self):
        lo, hi = self.t.lookup("interpolation", "EC50", 0.0), self.t.lookup("interpolation", "EC50", 99.0)
        self.assertEqual(lo["decile"], 1); self.assertEqual(hi["decile"], 10)
        self.assertEqual(lo["reliability"], HIGH); self.assertIn(hi["reliability"], (MODERATE, LOW))
        self.assertIsNone(self.t.lookup("interpolation", "NOEC", 0.3))

    def test_reliability_of_nan_is_no_estimate(self):
        r = reliability_of(self.t.tables[("interpolation", "EC50")], [np.nan, 0.0])
        self.assertEqual(list(r), [NO_ESTIMATE, HIGH])

    def test_min_fit_skips_small_cells(self):
        t = ReliabilityTables.fit(self.s, RuleConfig(min_fit=10 ** 9), ScoreConfig(), log=lambda *a: None)
        self.assertEqual(t.tables, {})

    def test_json_roundtrip_including_an_empty_decile(self):
        key = ("interpolation", "EC50")
        self.t.tables[key]["deciles"][3].update(n=0, mae=float("nan"), median=float("nan"), p25=float("nan"), p75=float("nan"), within=float("nan"), mid=float("nan"), beyond=float("nan"))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "t.json"
            self.t.save(p)
            json.loads(p.read_text())                                          # strict JSON: no NaN literals
            back = ReliabilityTables.load(p)
        self.assertEqual(back.rule, self.t.rule); self.assertEqual(back.score, self.t.score)
        self.assertEqual(sorted(back.tables), sorted(self.t.tables))
        self.assertTrue(np.isnan(back.tables[key]["deciles"][3]["within"]))
        self.assertEqual(back.lookup(*key, 0.0)["decile"], 1)

    def test_rejects_other_schema_versions(self):
        d = self.t.to_dict(); d["schema_version"] = 99
        with self.assertRaises(ValueError):
            ReliabilityTables.from_dict(d)

    def test_level_sizes_sum_to_one(self):
        z = self.t.level_sizes(0.9, 0.6)
        np.testing.assert_allclose(z.sum(axis=1), 1.0)

    def test_key_mode_uses_one_row_per_key(self):
        s = samples(n=3000); s = pd.concat([s, s], ignore_index=True)          # every key twice
        t = ReliabilityTables.fit(s, RuleConfig(errors="key", min_fit=100), ScoreConfig(), log=lambda *a: None)
        self.assertEqual(t.tables[("interpolation", "EC50")]["n"], 3000)

    def test_heldout_report_shape_and_ints(self):
        h, fs = heldout_report(self.s, RuleConfig(min_fit=100))
        self.assertTrue({"share_of_queries", "n", "obs_within", "folds_ok", "folds"} <= set(h.columns))
        self.assertTrue(np.issubdtype(h.folds_ok.dtype, np.integer))
        np.testing.assert_allclose(h.groupby(level=[0, 1]).share_of_queries.sum(), 1.0)
        hi = h.xs(HIGH, level="reliability").obs_within; lo = h.xs(LOW, level="reliability").obs_within
        self.assertTrue((hi.values > lo.reindex(hi.index).dropna().reindex(hi.index).fillna(0).values).all())


if __name__ == "__main__":
    unittest.main()
