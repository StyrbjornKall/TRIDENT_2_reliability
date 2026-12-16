import unittest

import numpy as np

import _helpers  # noqa: F401
from trident_2_reliability.neighbours import find_neighbours, mean_first_k, neighbour_score, pad_lists


def unit(x):
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


class FindNeighbours(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.P, self.Q = unit(rng.normal(size=(300, 16))), unit(rng.normal(size=(20, 16)))
        self.eff_p = rng.integers(0, 3, 300); self.eff_q = rng.integers(0, 3, 20)

    def brute(self, q, mask, k):
        s = self.P @ q
        s = np.where(mask, s, -np.inf)
        o = np.argsort(-s)[:k]
        o = o[np.isfinite(s[o])]
        return o, s[o]

    def test_topk_matches_brute_force_(self):
        mask = np.random.default_rng(1).random(300) < 0.7
        idx, sim = find_neighbours(self.Q, self.P, pool_mask=mask, top_k=7)
        for i, q in enumerate(self.Q):
            o, s = self.brute(q, mask, 7)
            self.assertEqual(list(idx[i]), list(o))
            np.testing.assert_allclose(sim[i], s, atol=1e-6)

    def test_full_sorted_lists_and_sorted_order(self):
        idx, sim = find_neighbours(self.Q[:3], self.P, top_k=None)
        for a, s in zip(idx, sim):
            self.assertEqual(len(a), 300)
            self.assertTrue((np.diff(s) <= 1e-7).all())

    def test_matching_effect_restricts_pool(self):
        idx, _ = find_neighbours(self.Q, self.P, query_effect=self.eff_q, pool_effect=self.eff_p, matching_effect=True, top_k=5)
        for i in range(len(self.Q)):
            self.assertTrue((self.eff_p[idx[i][idx[i] >= 0]] == self.eff_q[i]).all())

    def test_exclude_and_padding(self):
        idx0, _ = find_neighbours(self.Q[:4], self.P, top_k=3)
        ex = idx0[:, 0].copy()
        idx1, _ = find_neighbours(self.Q[:4], self.P, top_k=3, exclude_pool_idx=ex)
        self.assertTrue((idx1 != ex[:, None]).all())
        mask = np.zeros(300, bool); mask[:2] = True                       # only 2 eligible rows, ask for 5
        idx, sim = find_neighbours(self.Q[:2], self.P, pool_mask=mask, top_k=5)
        self.assertTrue((idx[:, 2:] == -1).all() and np.isnan(sim[:, 2:]).all())
        li, ls = find_neighbours(self.Q[:2], self.P, pool_mask=np.zeros(300, bool), top_k=None)
        self.assertEqual([len(x) for x in li], [0, 0])

    def test_pad_lists(self):
        idx, sim = find_neighbours(self.Q[:2], self.P, pool_mask=np.arange(300) < 3, top_k=None)
        pi, ps = pad_lists(idx, sim, 5)
        self.assertTrue((pi[:, 3:] == -1).all() and np.isnan(ps[:, 3:]).all())


class Scores(unittest.TestCase):
    def test_werr_weights_close_neighbours(self):
        idx = np.array([[0, 1, 2]]); sim = np.array([[0.99, 0.90, 0.50]], np.float32); err = np.array([1.0, 2.0, 3.0], np.float32)
        w = 1 / (1 - sim[0].astype(float)) ** 2
        self.assertAlmostEqual(neighbour_score(idx, sim, err, kind="werr", k=3)[0], (w * err).sum() / w.sum(), places=6)
        self.assertAlmostEqual(neighbour_score(idx, sim, err, kind="err", k=3)[0], 2.0, places=6)
        self.assertAlmostEqual(neighbour_score(idx, sim, kind="sim", k=3)[0], -sim.mean(), places=6)
        self.assertLess(neighbour_score(idx, sim, err, kind="werr", k=3)[0], 2.0)     # dominated by the nearest (error 1.0)

    def test_nan_when_no_neighbour_and_padding_ignored(self):
        idx = np.array([[-1, -1], [0, -1]]); sim = np.array([[np.nan, np.nan], [0.9, np.nan]], np.float32); err = np.array([2.0], np.float32)
        s = neighbour_score(idx, sim, err, kind="werr", k=2)
        self.assertTrue(np.isnan(s[0])); self.assertAlmostEqual(s[1], 2.0, places=6)
        self.assertTrue(np.isnan(mean_first_k(np.array([[np.nan, np.nan]]), 2)[0]))

    def test_identical_neighbour_dominates_but_stays_finite(self):
        idx = np.array([[0, 1]]); sim = np.array([[1.0, 0.5]], np.float32); err = np.array([0.25, 3.0], np.float32)
        s = neighbour_score(idx, sim, err, kind="werr", k=2)[0]
        self.assertTrue(np.isfinite(s)); self.assertAlmostEqual(s, 0.25, places=4)


if __name__ == "__main__":
    unittest.main()
