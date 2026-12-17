import unittest
import numpy as np

from voice_match import DUAL_VOICE_DIMENSIONS, QUAD_BRANCH_SPECS, QUAD_VOICE_DIMENSIONS, VOICE_DIMENSIONS, cosine_scores


class DualModelMultiProbePoolingTests(unittest.TestCase):
    def test_dual_384d_multi_probe_pools_each_branch_and_fuses_scores(self):
        rng = np.random.default_rng(42)
        half = VOICE_DIMENSIONS

        # True speaker unit vectors in branch 1 (campplus-zh) and branch 2 (campplus-zh-en)
        t1 = rng.standard_normal(half)
        t1 /= np.linalg.norm(t1)
        t2 = rng.standard_normal(half)
        t2 /= np.linalg.norm(t2)

        # Impostor unit vectors
        imp1 = rng.standard_normal(half)
        imp1 /= np.linalg.norm(imp1)
        imp2 = rng.standard_normal(half)
        imp2 /= np.linalg.norm(imp2)

        def l2(vec):
            return vec / np.linalg.norm(vec)

        # 3 probes: 2 clean + 1 noisy outlier turn
        p_clean_a = l2(np.concatenate([t1 + 0.05 * rng.standard_normal(half), t2 + 0.05 * rng.standard_normal(half)]))
        p_clean_b = l2(np.concatenate([t1 + 0.05 * rng.standard_normal(half), t2 + 0.05 * rng.standard_normal(half)]))
        p_outlier = l2(np.concatenate([-t1, -t2]))

        ref_true = l2(np.concatenate([t1, t2]))
        ref_imp = l2(np.concatenate([imp1, imp2]))
        cohort = rng.standard_normal((24, DUAL_VOICE_DIMENSIONS))

        res = cosine_scores(
            {
                "version": 1,
                "probes": [p_clean_a.tolist(), p_clean_b.tolist(), p_outlier.tolist()],
                "references": [ref_true.tolist(), ref_imp.tolist()],
            },
            cohort=cohort,
            as_norm_top_k=10,
        )
        self.assertEqual(res["pooled_probe_count"], 3)
        self.assertEqual(len(res["scores"]), 2)
        self.assertEqual(len(res["as_norm_scores"]), 2)
        # True speaker must beat impostor by a wide margin despite 1 outlier turn
        self.assertGreater(res["scores"][0], 0.85)
        self.assertGreater(res["scores"][0] - res["scores"][1], 0.6)
        self.assertGreater(res["as_norm_scores"][0], res["as_norm_scores"][1] + 2.0)

    def test_quad_832d_multi_probe_pools_and_fuses_exact_100pct_weights(self):
        rng = np.random.default_rng(7)
        dims = [hi - lo for lo, hi, _ in QUAD_BRANCH_SPECS]
        self.assertEqual(sum(dims), QUAD_VOICE_DIMENSIONS)

        def unit(d):
            v = rng.standard_normal(d)
            return v / np.linalg.norm(v)

        def pack(parts):
            return np.concatenate(parts) / 2.0

        t = [unit(d) for d in dims]
        imp = [unit(d) for d in dims]

        # 3 probes: 2 clean + 1 outlier
        p1 = pack([v / np.linalg.norm(v) for v in (x + 0.04 * rng.standard_normal(x.size) for x in t)])
        p2 = pack([v / np.linalg.norm(v) for v in (x + 0.04 * rng.standard_normal(x.size) for x in t)])
        p_out = pack([-x for x in t])

        res = cosine_scores(
            {
                "version": 1,
                "probes": [p1.tolist(), p2.tolist(), p_out.tolist()],
                "references": [pack(t).tolist(), pack(imp).tolist()],
            }
        )
        self.assertEqual(res["pooled_probe_count"], 3)
        self.assertGreater(res["scores"][0], 0.90)
        self.assertGreater(res["scores"][0] - res["scores"][1], 0.70)


if __name__ == "__main__":
    unittest.main()
