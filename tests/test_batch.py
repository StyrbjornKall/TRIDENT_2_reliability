"""Batch scoring: same numbers as the per-query route, with cached pools, mixed regimes, exclusions and restricted pools."""
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np

import _helpers  # noqa: F401
from trident_2_reliability import ReliabilityService
from trident_2_reliability.config import ENDPOINTS, SETTINGS, ScoreConfig
from trident_2_reliability.export import load_config, run_export
from trident_2_reliability.neighbours import find_neighbours, neighbour_score, topk_cosine
from trident_2_reliability.synthetic import make_synthetic_dataset


def reference_score(ix, q, ep, regime, cfg, *, effect=None, group=None, exclude=None):
    """The original route: find_neighbours on a freshly masked pool."""
    idx, sim, err = ix.neighbours(q, ep, regime, cfg, effect=effect, group=group, top_k=cfg.k, exclude=exclude)
    return float(neighbour_score(idx[None], sim[None], err, kind=cfg.kind, k=cfg.k, distance_floor=cfg.distance_floor)[0])


def assert_payload_close(tc, a, b, path="payload"):
    """Nested dict/list equality; floats to 1e-4 relative (BLAS block shapes change float32 sums in the 7th digit); NaN == NaN."""
    if isinstance(a, dict):
        tc.assertEqual(a.keys(), b.keys(), path)
        for k in a:
            assert_payload_close(tc, a[k], b[k], f"{path}.{k}")
    elif isinstance(a, (list, tuple)):
        tc.assertEqual(len(a), len(b), path)
        for i, (x, y) in enumerate(zip(a, b)):
            assert_payload_close(tc, x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        np.testing.assert_allclose(a, b, rtol=1e-4, equal_nan=True, err_msg=path)
    else:
        tc.assertEqual(a, b, path)


class Batch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cfg, base = load_config(make_synthetic_dataset(root, n_chem=300, n_folds=5, seed=3))
        run_export(cfg, base, root / "data", cache_dir=root / "cache", log=lambda *a: None)
        cls.svc = ReliabilityService.load(root / "data")
        ix = cls.svc.index
        rng = np.random.default_rng(1)
        cls.rows = rng.choice(len(ix), 40, replace=False)
        q = ix.emb[cls.rows] + 0.1 * rng.standard_normal((40, ix.emb.shape[1])).astype(np.float32)
        cls.Q = q / np.linalg.norm(q, axis=1, keepdims=True)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_topk_matches_find_neighbours(self):
        ix = self.svc.index
        ep, reg = ENDPOINTS[0], ix.regimes[0]
        rows, P, err = ix.pool(reg, ep)
        ref_i, ref_s = find_neighbours(self.Q, ix.emb, pool_mask=np.isfinite(err), top_k=10)
        i, s = topk_cosine(self.Q, P, rows, 10)
        np.testing.assert_array_equal(i, ref_i)
        np.testing.assert_allclose(s, ref_s, atol=1e-6)

    def test_topk_pads_when_pool_smaller_than_k(self):
        ix = self.svc.index
        rows = np.arange(3)
        i, s = topk_cosine(self.Q[:2], ix.emb[rows], rows, 5)
        self.assertEqual(i.shape, (2, 5))
        self.assertTrue((i[:, 3:] == -1).all() and np.isnan(s[:, 3:]).all() and (i[:, :3] >= 0).all())

    def test_score_batch_equals_reference_for_every_block_size(self):
        ix, cfg = self.svc.index, self.svc.tables.score
        for reg in ix.regimes:
            for ep in ENDPOINTS:
                if f"err_{reg}_{ep}" not in ix.keys:
                    continue
                ref = np.array([reference_score(ix, q, ep, reg, cfg) for q in self.Q])
                for block in (1, 7, 64):
                    s, n, _, _ = ix.score_batch(self.Q, ep, [reg] * len(self.Q), cfg, block=block)
                    np.testing.assert_allclose(s, ref, rtol=1e-4, equal_nan=True)
                    self.assertTrue((n <= cfg.k).all())

    def test_exclude_leaves_out_the_given_row(self):
        ix, cfg = self.svc.index, self.svc.tables.score
        ep, reg = ENDPOINTS[0], ix.regimes[0]
        q = ix.emb[self.rows]                                           # queries are exact index members
        s_in, *_ = ix.score_batch(q, ep, [reg] * len(q), cfg)
        s_ex, *_ = ix.score_batch(q, ep, [reg] * len(q), cfg, exclude=list(self.rows))
        ref = np.array([reference_score(ix, q[i], ep, reg, cfg, exclude=int(self.rows[i])) for i in range(len(q))])
        np.testing.assert_allclose(s_ex, ref, rtol=1e-4, equal_nan=True)
        self.assertFalse(np.allclose(s_in, s_ex, equal_nan=True))

    def test_restricted_pools_match_reference(self):
        ix = self.svc.index
        ep, reg = ENDPOINTS[0], ix.regimes[0]
        effects = [ix._effect[r] for r in self.rows]
        groups = [ix._group[r] for r in self.rows]
        for setting in (s for s in SETTINGS if s != "all"):
            cfg = replace(self.svc.tables.score, setting=setting)
            ref = np.array([reference_score(ix, q, ep, reg, cfg, effect=e, group=g) for q, e, g in zip(self.Q, effects, groups)])
            s, *_ = ix.score_batch(self.Q, ep, [reg] * len(self.Q), cfg, effects=effects, groups=groups)
            np.testing.assert_allclose(s, ref, rtol=1e-4, equal_nan=True, err_msg=setting)

    def test_assess_batch_equals_per_query_assess(self):
        ix = self.svc.index
        smi = [ix.keys.iloc[r]["SMILES_Canonical_RDKit"] for r in self.rows]
        smi[::3] = [f"unseen-{i}" for i in range(len(smi[::3]))]         # mix of both regimes
        eff = [ix._effect[r] for r in self.rows]
        tax = [ix.keys.iloc[r]["NCBI_rank_species"] for r in self.rows]
        batch = self.svc.assess_batch(self.Q, smiles=smi, effect=eff, taxid=tax, block=8)
        self.assertEqual(len(batch), len(self.Q))
        self.assertEqual({p["regime"] for p in batch}, set(ix.regimes))
        for i, p in enumerate(batch):
            one = self.svc.assess(self.Q[i], smiles=smi[i], effect=eff[i], taxid=tax[i])
            assert_payload_close(self, p, one, f"query {i}")

    def test_batch_validates_lengths_and_broadcasts_scalars(self):
        with self.assertRaises(ValueError):
            self.svc.assess_batch(self.Q[:3], smiles=["a", "b"], effect="MOR")
        out = self.svc.assess_batch(self.Q[:3], smiles="CCO", effect="MOR")
        self.assertEqual(len(out), 3)

    def test_lazy_pools_give_the_same_answer(self):
        ix = self.svc.index
        cached = self.svc.assess_batch(self.Q[:4], smiles="CCO", effect="MOR")
        ix._pools.clear()
        assert_payload_close(self, cached, self.svc.assess_batch(self.Q[:4], smiles="CCO", effect="MOR"))


if __name__ == "__main__":
    unittest.main()
