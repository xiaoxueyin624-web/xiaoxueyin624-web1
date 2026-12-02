"""Hand-checkable tests of reconstructed functions, not benchmark replication."""
import unittest
from dataclasses import replace

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import gat_tdp_core as g


class CoreTests(unittest.TestCase):
    def test_count_duplicates_and_bounds(self):
        c = g.count_transitions([(0, 1, 2), (0, 1, 2), (1, 2, 0)], 2, 3)
        self.assertEqual(c.sum(), 3)
        self.assertEqual(c[0, 1, 2], 2)
        with self.assertRaises(ValueError):
            g.count_transitions([(2, 0, 0)], 2, 3)

    def test_noise_scale_all_coordinates_and_clipping(self):
        class Sampler:
            def laplace(self, location, scale, size):
                self.call = (location, scale, size)
                return np.array([[[-2., 3.], [-4., 5.]]])
        sampler = Sampler()
        c = g.count_transitions([(0, 0, 0)], 1, 2)
        released = g.release_counts(c, 2.0, sampler)
        self.assertEqual(sampler.call, (0.0, 0.5, (1, 2, 2)))
        assert_array_equal(released, [[[0., 3.], [0., 5.]]])

    def test_probability_construction_and_uniform_empty_row(self):
        c = np.array([[[3., 0.], [0., 0.]]])
        p = g.conditional_probabilities(c, eta=1.0, rho=0.2)
        assert_allclose(p, [[[0.74, 0.26], [0.5, 0.5]]])
        default = g.conditional_probabilities(c)
        self.assertTrue(np.all(default >= 0.05 / 2))
        assert_allclose(default.sum(axis=-1), 1)

    def test_signature_scaling_and_zero_fallback(self):
        c = np.array([[[2., 0.], [0., 1.]]])
        assert_allclose(g.normalized_signature(c), g.normalized_signature(17 * c))
        self.assertEqual(g.normalized_signature(c)[0, 0, 1], 0)
        assert_allclose(g.normalized_signature(np.zeros_like(c)), 0.25)

    def reference_fixture(self):
        pool = [f"r{i:02d}" for i in range(60)]
        releases = {v: np.ones((1, 5, 5)) for v in ["target", *pool]}
        m = g.ReleaseMetadata("toy", "grid", "time", "preprocessing", 1.0)
        metadata = {v: m for v in releases}
        return pool, releases, metadata

    def test_reference_exclusions_ties_and_star(self):
        pool, releases, metadata = self.reference_fixture()
        ids, mask = g.select_reference_graph(releases, "target", pool,
                                            ["target", "r00", "r01"], metadata)
        self.assertEqual(ids, ("target", "r02", "r03", "r04"))
        self.assertEqual(mask.sum(), 10)
        self.assertFalse(mask[1, 2])
        self.assertTrue(mask[0, 2] and mask[2, 0])

    def test_reference_rejects_incompatible_metadata(self):
        pool, releases, metadata = self.reference_fixture()
        metadata["r00"] = replace(metadata["r00"], batch_id="different")
        with self.assertRaises(ValueError):
            g.select_reference_graph(releases, "target", pool, ["target"], metadata)

    def test_attention_incoming_neighbors_hand_calculation(self):
        h = np.array([[2.], [4.], [6.], [8.]])
        mask = np.eye(4, dtype=bool)
        mask[0, :] = True
        mask[:, 0] = True
        values, alpha = g.gat_head(h, mask, np.ones((1, 1)), np.zeros(2))
        assert_allclose(values[:, 0], [5., 3., 4., 5.])
        assert_allclose(alpha.sum(axis=-1), 1)
        assert_array_equal(alpha[~mask], 0)

    def test_encoder_zero_mass_retains_uniform_context_pool(self):
        params = g.make_demo_parameters(2, 6, np.random.default_rng(7))
        for value in params.values():
            value.fill(0)
        params["enc_b2"][:] = np.arange(64)
        c = np.zeros((4, 2, 6, 6), dtype=np.float32)
        p = np.full_like(c, 1 / 6)
        h = g.encode_releases(c, p, params)
        assert_allclose(h, np.tile(np.arange(64), (4, 1)), atol=1e-5)

    def test_decoder_softmax_with_known_logits(self):
        params = g.make_demo_parameters(2, 6, np.random.default_rng(7))
        for value in params.values():
            value.fill(0)
        params["out_b"][0] = np.log(2)
        q = g.decode_contexts(np.zeros((4, 64), dtype=np.float32), params)
        self.assertEqual(q.shape, (4, 2, 6, 6))
        assert_allclose(q[..., 0], 2 / 7, rtol=1e-6)
        assert_allclose(q[..., 1:], 1 / 7, rtol=1e-6)

    def test_loss_matches_hand_calculation_and_selected_contexts(self):
        c = np.array([[[1., 0.], [0., 3.]]])
        y = np.array([[[1., 0.], [0., 1.]]])
        q = np.array([[[0.75, 0.25], [0.5, 0.5]]])
        D = np.array([[0., 100.], [100., 0.]])
        losses = g.teacher_loss(y, q, c, D, [(0, 0), (0, 1)])
        ce = -0.25 * np.log(0.75) - 0.75 * np.log(0.5)
        self.assertAlmostEqual(losses["cross_entropy"], ce)
        self.assertAlmostEqual(losses["geographic"], 0.4375)
        self.assertAlmostEqual(losses["total"], ce + 0.04375)
        one = g.teacher_loss(y, q, c, D, [(0, 0)])
        self.assertAlmostEqual(one["geographic"], 0.25)

    def test_hash_split_requires_explicit_serialization(self):
        c = np.ones((2, 6, 6))
        encoder = lambda t, s: f"demo-only:{t}:{s}".encode("ascii")
        fit, diagnostic = g.split_contexts(c, encoder)
        self.assertEqual((len(fit), len(diagnostic)), (9, 3))
        self.assertFalse(set(fit) & set(diagnostic))
        self.assertEqual(len(set(fit) | set(diagnostic)), 12)
        self.assertEqual((fit, diagnostic), g.split_contexts(c, encoder))

    def test_gate_selects_full_distribution_under_exact_condition(self):
        b = np.full((1, 5, 5), 0.1)
        q = np.full((1, 5, 5), 0.1)
        for s, d in enumerate([0, 1, 3, 3, 0]):
            b[0, s, d] = 0.6
        for s, d in enumerate([1, 1, 4, 0, 4]):
            q[0, s, d] = 0.6
        R, fires = g.agreement_gate(np.repeat(b[None], 4, axis=0), q)
        assert_array_equal(fires, [[True, False, False, True, False]])
        assert_allclose(R[fires], b[fires])
        assert_allclose(R[~fires], q[~fires])

    def test_gate_exact_ties_and_invalid_rows(self):
        b = np.full((1, 5, 5), 0.2)
        q = b.copy()
        q[0, 0] = [0.1, 0.6, 0.1, 0.1, 0.1]
        _, fires = g.agreement_gate(np.repeat(b[None], 4, axis=0), q)
        self.assertTrue(fires[0, 0])
        self.assertFalse(fires[0, 1])
        q[0, 0] = 0
        with self.assertRaises(ValueError):
            g.agreement_gate(np.repeat(b[None], 4, axis=0), q)

    def test_rerank_only_top_five_and_preserve_probabilities(self):
        p = np.tile([0.30, 0.25, 0.20, 0.15, 0.07, 0.03], (1, 6, 1))
        old = p.copy()
        D = np.full((6, 6), 10_000.)
        np.fill_diagonal(D, 0)
        ranks = g.geographic_rerank(p, D)
        self.assertEqual(ranks[0, 4, 0], 4)
        assert_array_equal(ranks[..., 5], 5)
        assert_array_equal(p, old)
        assert_array_equal(np.sort(ranks, axis=-1), np.tile(np.arange(6), (1, 6, 1)))
        tied = g.geographic_rerank(np.full((1, 6, 6), 1 / 6), np.zeros((6, 6)))
        assert_array_equal(tied, np.tile(np.arange(6), (1, 6, 1)))

    def test_haversine_quarter_circumference(self):
        R = 6_371_000.0
        D = g.haversine_distances([[0, 0], [0, 90]], earth_radius_m=R)
        self.assertAlmostEqual(D[0, 1], np.pi * R / 2, places=6)
        assert_allclose(D, D.T)
        assert_array_equal(np.diag(D), 0)

    def test_equal_participant_not_event_weighting(self):
        ranks = np.tile(np.arange(6), (1, 6, 1))
        D = np.ones((6, 6)) * 100
        np.fill_diagonal(D, 0)
        result = g.evaluate_equal_participant(
            {"many": ranks, "one": ranks},
            {"many": [(0, 0, 0)] * 9, "one": [(0, 0, 5)], "empty": []}, D)
        self.assertEqual(result["equal_participant_mean"]["Acc@1"], 0.5)
        self.assertEqual(result["equal_participant_mean"]["Acc@5"], 0.5)
        self.assertEqual(result["equal_participant_mean"]["MDE_m"], 50)
        self.assertAlmostEqual(result["equal_participant_mean"]["MRR"], (1 + 1 / 6) / 2)
        self.assertEqual(result["excluded_empty_participants"], ["empty"])

    def test_synthetic_pipeline_is_valid_but_untrained(self):
        from demo_synthetic import run_demo
        result = run_demo()
        self.assertEqual(result["prediction_shape"], [4, 2, 6, 6])
        self.assertLess(result["max_probability_row_error"], 1e-6)
        self.assertEqual(result["directed_edges"], 10)
        self.assertFalse(result["training_performed"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
