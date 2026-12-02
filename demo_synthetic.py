"""Executable illustration using invented data and UNTRAINED weights only."""
import json
import numpy as np
import gat_tdp_core as g


def run_demo():
    # Public seeds are used only because every transition below is synthetic.
    data_rng = np.random.default_rng(20261203)
    noise_rng = np.random.default_rng(123)
    T, G = 2, 6
    pool = [f"reference_{i:02d}" for i in range(60)]
    ids = ["synthetic_target", *pool]
    releases = {}
    for user_id in ids:
        records = [(int(data_rng.integers(T)), int(data_rng.integers(G)),
                    int(data_rng.integers(G))) for _ in range(30)]
        releases[user_id] = g.release_counts(g.count_transitions(records, T, G), 1.0, noise_rng)
    info = g.ReleaseMetadata("synthetic_batch", "synthetic_six_cells", "synthetic_two_slots",
                             "already_constructed_tuples", 1.0)
    nodes, graph = g.select_reference_graph(releases, ids[0], pool, [ids[0]],
                                           {v: info for v in ids})
    selected = np.stack([releases[v] for v in nodes])
    p = np.stack([g.conditional_probabilities(c) for c in selected]).astype(np.float32)
    params = g.make_demo_parameters(T, G, np.random.default_rng(456))
    q = g.forward(selected, p, graph, params)
    centroids = np.array([[39.9 + 0.01 * (i // 3), 116.3 + 0.01 * (i % 3)] for i in range(G)])
    D = g.haversine_distances(centroids)
    fit, diagnostic = g.split_contexts(selected[0], lambda t, s: f"synthetic:{t}:{s}".encode("ascii"))
    losses = g.teacher_loss(p[0], q[0], selected[0], D, fit)
    gated, fired = g.agreement_gate(p, q[0])
    ranks = g.geographic_rerank(gated, D)
    assert np.all(np.isfinite(list(losses.values())))
    assert np.all(np.sort(ranks, axis=-1) == np.arange(G))
    return {
        "purpose": "synthetic functional check; NOT a manuscript experiment",
        "training_performed": False,
        "prediction_shape": list(q.shape),
        "directed_edges": int(graph.sum()),
        "fit_contexts": len(fit),
        "diagnostic_contexts": len(diagnostic),
        "max_probability_row_error": float(np.max(np.abs(q.sum(axis=-1) - 1))),
        "ranking_is_permutation": True,
    }


if __name__ == "__main__":
    print(json.dumps(run_demo(), indent=2))
