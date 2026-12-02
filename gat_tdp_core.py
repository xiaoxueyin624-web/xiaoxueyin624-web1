"""GAT-TDP core reference functions reconstructed from the manuscript.

This is a NEW NumPy reference implementation, not recovered experiment code.
It does not contain fitted weights, original runs, raw taxi data, or a training
optimizer. See README.md for provenance, equation mappings, and exclusions.
The floating-point Laplace sampler below is for reference/synthetic examples;
this package is not a certified implementation of pure differential privacy.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Callable, Iterable, Mapping, Sequence

import numpy as np


def _nonnegative(value, name: str, ndim: int | None = None) -> np.ndarray:
    a = np.asarray(value)
    if a.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be numeric")
    if ndim is not None and a.ndim != ndim:
        raise ValueError(f"{name} must have {ndim} dimensions")
    if not np.all(np.isfinite(a)) or np.any(a < 0):
        raise ValueError(f"{name} must be finite and nonnegative")
    return a


def _count_tensor(value, name: str = "released_counts") -> np.ndarray:
    a = _nonnegative(value, name, 3)
    if min(a.shape) < 1 or a.shape[1] != a.shape[2]:
        raise ValueError(f"{name} must have shape (T, G, G), T,G >= 1")
    return a


def _probabilities(value, name: str) -> np.ndarray:
    a = _nonnegative(value, name)
    if a.ndim < 1 or a.shape[-1] == 0:
        raise ValueError(f"{name} must contain probability rows")
    if not np.allclose(a.sum(axis=-1), 1.0, rtol=0, atol=1e-6):
        raise ValueError(f"{name} row sums must be within 1e-6 of one")
    return a


def count_transitions(records: Iterable[tuple[int, int, int]], T: int, G: int):
    """Algorithm 1 / Eq. (1): count PREPROCESSED (time, source, destination).

    The time index denotes the supplied destination-time slice. This function
    performs no GPS cleaning, participant screening, or cohort selection.
    Clean counts are trusted-curator intermediates, not public releases.
    """
    if not isinstance(T, int) or not isinstance(G, int) or min(T, G) < 1:
        raise ValueError("T and G must be positive integers")
    counts = np.zeros((T, G, G), dtype=np.float64)
    for record in records:
        if len(record) != 3 or any(
            not isinstance(v, (int, np.integer)) for v in record
        ):
            raise ValueError("each record must contain three integer indices")
        t, s, d = record
        if not (0 <= t < T and 0 <= s < G and 0 <= d < G):
            raise ValueError("transition index outside the fixed tensor")
        counts[t, s, d] += 1
    return counts


def release_counts(clean_counts, epsilon: float, rng: np.random.Generator):
    """Algorithm 2 / Eq. (2): perturb EVERY coordinate, then clip at zero.

    Ideal calibration assumes add/remove-one constructed-transition adjacency,
    joint L1 sensitivity 1, and the manuscript's fixed-context conditions.
    This finite-precision implementation is not deployment-certified.
    Keep clean counts, realized noise, and noise-reconstructing seeds private.
    A reproducible public seed is suitable only for fully synthetic examples.
    """
    c = _count_tensor(clean_counts, "clean_counts").astype(np.float64)
    if not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")
    with np.errstate(over="ignore", divide="ignore"):
        scale = np.float64(1.0) / np.float64(epsilon)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("epsilon is outside the supported floating-point range")
    noisy = c + rng.laplace(0.0, scale, size=c.shape)
    if not np.all(np.isfinite(noisy)):
        raise FloatingPointError("nonfinite perturbed counts")
    return np.maximum(noisy, 0.0)


def conditional_probabilities(released_counts, eta: float = 1e-6, rho: float = 0.05):
    """Eqs. (4)-(5): additive smoothing, row normalization, uniform mixing."""
    c = _count_tensor(released_counts).astype(np.float64)
    if not np.isfinite(eta) or eta <= 0 or not np.isfinite(rho) or not 0 <= rho <= 1:
        raise ValueError("eta must be positive and rho must lie in [0,1]")
    G = c.shape[-1]
    p0 = (c + eta) / (c.sum(axis=-1, keepdims=True) + G * eta)
    return (1.0 - rho) * p0 + rho / G


def normalized_signature(released_counts, tau: float = 1e-12):
    """Eq. (6): global mass normalization; NO smoothing or uniform mixing."""
    c = _count_tensor(released_counts).astype(np.float64)
    if not np.isfinite(tau) or tau < 0:
        raise ValueError("tau must be finite and nonnegative")
    mass = c.sum()
    if not np.isfinite(mass):
        raise FloatingPointError("nonfinite released mass")
    return c / mass if mass > tau else np.full(c.shape, 1.0 / c.size)


@dataclass(frozen=True)
class ReleaseMetadata:
    """Explicit compatibility fields for this reference interface.

    Field serialization is newly specified here; it is not an original run
    manifest. All compared releases must share these public/context values.
    """

    batch_id: str
    grid_id: str
    time_encoding_id: str
    preprocessing_id: str
    epsilon: float


def select_reference_graph(
    releases: Mapping[str, np.ndarray],
    target_id: str,
    pool_ids: Sequence[str],
    confirmatory_ids: Iterable[str],
    metadata: Mapping[str, ReleaseMetadata],
):
    """Algorithm 3 / Eqs. (6)-(8): three references and ten directed edges.

    The manuscript's fixed pool contains exactly 60 distinct IDs. Exclude all
    confirmatory targets and the queried target. Exact distance ties are broken
    lexicographically by pseudonymous ID. mask[i,j] means j sends to i.
    """
    if len(pool_ids) != 60 or len(set(pool_ids)) != len(pool_ids):
        raise ValueError("the fixed reference pool must contain 60 distinct IDs")
    excluded = set(confirmatory_ids) | {target_id}
    candidates = [v for v in pool_ids if v not in excluded]
    if len(candidates) < 3:
        raise ValueError("at least three eligible references are required")
    ids = [target_id, *candidates]
    if any(not isinstance(v, str) for v in ids):
        raise ValueError("pseudonymous IDs must be strings")
    target = _count_tensor(releases[target_id])
    base_metadata = metadata[target_id]
    for v in ids:
        if _count_tensor(releases[v]).shape != target.shape:
            raise ValueError("release shapes differ")
        if metadata[v] != base_metadata:
            raise ValueError("incompatible release batches or fixed context")
    signature = normalized_signature(target)
    distances = {
        v: float(np.linalg.norm((signature - normalized_signature(releases[v])).ravel()))
        for v in candidates
    }
    references = sorted(candidates, key=lambda v: (distances[v], v))[:3]
    node_ids = (target_id, *references)
    mask = np.eye(4, dtype=bool)
    mask[0, 1:] = True
    mask[1:, 0] = True
    return node_ids, mask


def _relu(x):
    return np.maximum(x, 0)


def _elu(x):
    # min(x,0) prevents evaluating exp(large positive x) in the unused branch.
    return np.where(x >= 0, x, np.expm1(np.minimum(x, 0)))


def _softmax(x):
    shifted = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(shifted)
    return e / e.sum(axis=-1, keepdims=True)


def encode_releases(releases, probabilities, params: Mapping[str, np.ndarray]):
    """Eqs. (9)-(10): 41->64->64 context MLP and released-mass pooling.

    All release rows enter the encoder. Every affine matrix uses shape
    (output_features, input_features). Encoder and decoder embeddings differ.
    """
    c = _nonnegative(releases, "releases", 4)
    p = _probabilities(probabilities, "probabilities")
    if c.shape != p.shape or c.shape[0] != 4 or c.shape[2] != c.shape[3]:
        raise ValueError("expected four matching (T,G,G) release tensors")
    N, T, G, _ = c.shape
    dtype = np.asarray(params["enc_W1"]).dtype
    if dtype not in (np.dtype("float32"), np.dtype("float64")):
        raise ValueError("network weights must use float32 or float64")
    c, p = c.astype(dtype), p.astype(dtype)
    expected = {
        "enc_ET": (T, 8), "enc_ES": (G, 16), "enc_ED": (G, 16),
        "enc_W1": (64, 41), "enc_b1": (64,),
        "enc_W2": (64, 64), "enc_b2": (64,),
    }
    _check_parameters(params, expected)
    mass = c.sum(axis=-1)
    destination = np.einsum("itsd,dh->itsh", p, params["enc_ED"])
    time = np.broadcast_to(params["enc_ET"][None, :, None, :], (N, T, G, 8))
    source = np.broadcast_to(params["enc_ES"][None, None, :, :], (N, T, G, 16))
    x = np.concatenate((time, source, destination, np.log1p(mass)[..., None]), axis=-1)
    x = _relu(x @ params["enc_W1"].T + params["enc_b1"])
    x = _relu(x @ params["enc_W2"].T + params["enc_b2"])
    total = mass.sum(axis=(1, 2))
    weights = np.full((N, T, G), 1.0 / (T * G), dtype=dtype)
    positive = total > 1e-12
    weights[positive] = mass[positive] / total[positive, None, None]
    return np.einsum("its,itsh->ih", weights, x)


def _check_parameters(params, expected):
    for name, shape in expected.items():
        a = np.asarray(params[name])
        if a.shape != shape or not np.all(np.isfinite(a)):
            raise ValueError(f"{name} must be finite with shape {shape}")


def gat_head(node_features, incoming_mask, W, attention):
    """Eq. (11): original masked GAT with source/destination concatenation.

    There are no projection biases, dropout, distance weights, or edge features.
    Return aggregated representations and row-normalized attention coefficients.
    """
    h, W, a = map(np.asarray, (node_features, W, attention))
    mask = np.asarray(incoming_mask, dtype=bool)
    if h.ndim != 2 or W.ndim != 2 or h.shape[1] != W.shape[1]:
        raise ValueError("incompatible node features and projection matrix")
    if mask.shape != (len(h), len(h)) or not np.all(mask.any(axis=1)):
        raise ValueError("each receiver must have at least one incoming neighbor")
    if a.shape != (2 * W.shape[0],):
        raise ValueError("attention vector must concatenate two projected features")
    if any(not np.all(np.isfinite(v)) for v in (h, W, a)):
        raise ValueError("network parameters and features must be finite")
    z = h @ W.T
    width = z.shape[-1]
    scores = (z @ a[:width])[:, None] + (z @ a[width:])[None, :]
    scores = np.where(scores >= 0, scores, 0.2 * scores)
    alpha = _softmax(np.where(mask, scores, -np.inf))
    return alpha @ z, alpha


def graph_attention(node_features, incoming_mask, params):
    """Eqs. (11)-(12): two 32-d heads concatenate; two 64-d heads average."""
    _check_parameters(params, {
        "gat1_W": (2, 32, 64), "gat1_a": (2, 64),
        "gat2_W": (2, 64, 64), "gat2_a": (2, 128),
    })
    first = [gat_head(node_features, incoming_mask, params["gat1_W"][r],
                      params["gat1_a"][r])[0] for r in range(2)]
    h1 = np.concatenate([_elu(h) for h in first], axis=-1)
    second = [gat_head(h1, incoming_mask, params["gat2_W"][r],
                       params["gat2_a"][r])[0] for r in range(2)]
    return _elu((second[0] + second[1]) / 2)


def decode_contexts(node_features, params):
    """Eq. (13): 88->64 decoder, separate embeddings, destination softmax."""
    h = np.asarray(node_features)
    if h.shape != (4, 64):
        raise ValueError("decoder expects four 64-dimensional node representations")
    T, G = len(params["dec_ET"]), len(params["dec_ES"])
    _check_parameters(params, {
        "dec_ET": (T, 8), "dec_ES": (G, 16),
        "dec_W": (64, 88), "dec_b": (64,),
        "out_V": (G, 64), "out_b": (G,),
    })
    features = np.concatenate((
        np.broadcast_to(h[:, None, None, :], (4, T, G, 64)),
        np.broadcast_to(params["dec_ET"][None, :, None, :], (4, T, G, 8)),
        np.broadcast_to(params["dec_ES"][None, None, :, :], (4, T, G, 16)),
    ), axis=-1)
    hidden = _relu(features @ params["dec_W"].T + params["dec_b"])
    return _softmax(hidden @ params["out_V"].T + params["out_b"])


def forward(releases, probabilities, incoming_mask, params):
    """Algorithm 4: return all four nodes' Q; Q[0] is the target output."""
    h = encode_releases(releases, probabilities, params)
    return decode_contexts(graph_attention(h, incoming_mask, params), params)


def split_contexts(released_target, key_encoder: Callable[[int, int], bytes]):
    """Section 3.6: hash-sort positive-mass contexts, reserve ceil(0.2|A|).

    The paper does not state the exact byte serialization passed to SHA-256.
    The caller MUST specify it. A demo serialization must not be represented as
    the original experiment's split. Diagnostics are not for model selection.
    """
    mass = _count_tensor(released_target).sum(axis=-1)
    contexts = [tuple(map(int, ts)) for ts in np.argwhere(mass > 0)]
    if len(contexts) < 2:
        raise ValueError("fitting needs at least two positive-mass contexts")
    ordered = sorted(contexts, key=lambda ts: (sha256(key_encoder(*ts)).digest(), ts))
    n_diagnostic = int(np.ceil(0.2 * len(ordered)))
    return ordered[n_diagnostic:], ordered[:n_diagnostic]


def teacher_loss(target_probabilities, target_predictions, released_target,
                 distances_m, contexts):
    """Eqs. (14)-(17): target-only soft teacher, mass weights, CE+0.1 Geo.

    This computes the loss value only; this NumPy package does not implement
    autograd, AdamW training, checkpoint recovery, or original training runs.
    """
    y = _probabilities(target_probabilities, "target_probabilities")
    q = _probabilities(target_predictions, "target_predictions")
    c = _count_tensor(released_target)
    D = _nonnegative(distances_m, "distances_m", 2)
    if y.shape != c.shape or q.shape != c.shape or D.shape != c.shape[1:]:
        raise ValueError("teacher, prediction, release, and distance shapes disagree")
    if not np.issubdtype(q.dtype, np.floating):
        raise ValueError("predictions must use a floating-point dtype")
    if D.max() <= 0:
        raise ValueError("maximum public distance must be positive")
    B = list(contexts)
    if not B or len(set(B)) != len(B):
        raise ValueError("contexts must be a nonempty set without duplicates")
    T, G, _ = c.shape
    if any(not (0 <= t < T and 0 <= s < G) for t, s in B):
        raise ValueError("context outside tensor")
    t, s = np.asarray(B, dtype=int).T
    masses = c.sum(axis=-1)[t, s].astype(np.float64)
    if np.any(masses <= 0):
        raise ValueError("loss contexts must have positive released mass")
    weights = masses / masses.sum()
    tiny = np.finfo(q.dtype).tiny
    ce = -np.sum(weights * np.sum(y[t, s] * np.log(np.maximum(q[t, s], tiny)), axis=-1))
    geo_by_context = np.einsum("nk,kd,nd->n", q[t, s], D / D.max(), y[t, s])
    geo = float(weights @ geo_by_context)
    return {"cross_entropy": float(ce), "geographic": geo,
            "total": float(ce + 0.1 * geo)}


def agreement_gate(node_probabilities, target_predictions):
    """Algorithm 5 / Eqs. (18)-(20): select WHOLE rows, then rerank later.

    KNN-I is the unweighted mean of the target and three references. It is
    selected only when its probability argmax is the source cell and the
    network's probability argmax is not. Exact ties choose smaller cell IDs.
    """
    p = _nonnegative(node_probabilities, "node_probabilities", 4).astype(np.float64)
    q = _nonnegative(target_predictions, "target_predictions", 3).astype(np.float64)
    if p.shape[0] != 4 or p.shape[1:] != q.shape or q.shape[1] != q.shape[2]:
        raise ValueError("expected four node tensors and one target (T,G,G) tensor")
    b = p.mean(axis=0)
    _probabilities(b, "KNN-I mean")
    _probabilities(q, "network predictions")
    b = b / b.sum(axis=-1, keepdims=True)
    q = q / q.sum(axis=-1, keepdims=True)
    source = np.arange(q.shape[1])[None, :]
    fires = (b.argmax(axis=-1) == source) & (q.argmax(axis=-1) != source)
    return np.where(fires[..., None], b, q), fires


def geographic_rerank(probabilities, distances_m):
    """Algorithm 5 / Eq. (21): reorder ONLY the probability top five.

    Score = 0.7*p + 0.3/(1+D[source,destination]/1000). Ties at both stages
    choose smaller cell IDs. Probabilities and the remaining order are kept.
    """
    p = _probabilities(probabilities, "probabilities").astype(np.float64)
    D = _nonnegative(distances_m, "distances_m", 2).astype(np.float64)
    if p.ndim != 3 or p.shape[1] != p.shape[2] or D.shape != p.shape[1:]:
        raise ValueError("expected probabilities (T,G,G) and distances (G,G)")
    T, G, _ = p.shape
    if G < 5:
        raise ValueError("the manuscript's top-five rule requires at least five cells")
    rankings = np.empty((T, G, G), dtype=np.int64)
    ids = np.arange(G)
    for t in range(T):
        for s in range(G):
            initial = np.lexsort((ids, -p[t, s]))
            top = initial[:5]
            scores = 0.7 * p[t, s, top] + 0.3 / (1.0 + D[s, top] / 1000.0)
            reranked = top[np.lexsort((top, -scores))]
            rankings[t, s] = np.concatenate((reranked, initial[5:]))
    return rankings


def haversine_distances(centroids_lat_lon, earth_radius_m: float = 6_371_000.0):
    """Public centroid distances in caller-supplied grid-index order.

    The Earth-radius convention is explicit here, not recovered from original
    experiment code. Input rows contain latitude then longitude in degrees.
    """
    points = np.asarray(centroids_lat_lon, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2 or not np.all(np.isfinite(points)):
        raise ValueError("centroids must be a finite (G,2) array")
    if np.any(np.abs(points[:, 0]) > 90) or np.any(np.abs(points[:, 1]) > 180):
        raise ValueError("invalid latitude/longitude")
    if not np.isfinite(earth_radius_m) or earth_radius_m <= 0:
        raise ValueError("Earth radius must be positive")
    lat, lon = np.deg2rad(points).T
    a = np.sin((lat[:, None] - lat[None, :]) / 2) ** 2
    a += np.cos(lat[:, None]) * np.cos(lat[None, :]) * np.sin((lon[:, None] - lon[None, :]) / 2) ** 2
    return earth_radius_m * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def evaluate_equal_participant(rankings_by_id, records_by_id, distances_m):
    """Section 4.1.2: event averages per participant, then equal-user means.

    Labels are used ONLY here. Empty evaluation participants are reported and
    excluded, never assigned zero accuracy. Returned accuracies are fractions.
    """
    D = _nonnegative(distances_m, "distances_m", 2)
    per_user, excluded = {}, []
    for user_id, records in records_by_id.items():
        events = list(records)
        if not events:
            excluded.append(user_id)
            continue
        ranks = np.asarray(rankings_by_id[user_id])
        if ranks.ndim != 3 or ranks.shape[1:] != D.shape or D.shape[0] != D.shape[1]:
            raise ValueError("rankings and distances must match (T,G,G)")
        T, G, _ = ranks.shape
        if ranks.dtype.kind not in "iu" or not np.all(np.sort(ranks, axis=-1) == np.arange(G)):
            raise ValueError("every ranking row must be a permutation of cell IDs")
        values = []
        for t, s, d in events:
            if any(not isinstance(v, (int, np.integer)) for v in (t, s, d)) or not (
                0 <= t < T and 0 <= s < G and 0 <= d < G
            ):
                raise ValueError("evaluation event outside tensor")
            rank = int(np.flatnonzero(ranks[t, s] == d)[0]) + 1
            values.append((rank == 1, rank <= 5, 1.0 / rank, D[ranks[t, s, 0], d]))
        per_user[user_id] = dict(zip(("Acc@1", "Acc@5", "MRR", "MDE_m"),
                                      map(float, np.mean(values, axis=0))))
    if not per_user:
        raise ValueError("no participant has eligible evaluation events")
    mean = {k: float(np.mean([v[k] for v in per_user.values()])) for k in next(iter(per_user.values()))}
    return {"equal_participant_mean": mean, "per_participant": per_user,
            "excluded_empty_participants": excluded, "n_participants": len(per_user)}


def make_demo_parameters(T: int, G: int, rng: np.random.Generator):
    """NEW, UNTRAINED demonstration weights; not the paper's fitted weights.

    Initialization is a reference choice because original parameter initializers
    and trained checkpoints were not available. Do not use this as evidence for
    manuscript accuracy, privacy-budget trends, or independent replication.
    """
    if min(T, G) < 1:
        raise ValueError("T and G must be positive")
    shapes = {
        "enc_ET": (T, 8), "enc_ES": (G, 16), "enc_ED": (G, 16),
        "enc_W1": (64, 41), "enc_b1": (64,), "enc_W2": (64, 64), "enc_b2": (64,),
        "gat1_W": (2, 32, 64), "gat1_a": (2, 64),
        "gat2_W": (2, 64, 64), "gat2_a": (2, 128),
        "dec_ET": (T, 8), "dec_ES": (G, 16), "dec_W": (64, 88), "dec_b": (64,),
        "out_V": (G, 64), "out_b": (G,),
    }
    params = {}
    for name, shape in shapes.items():
        if name in {"enc_b1", "enc_b2", "dec_b", "out_b"}:
            params[name] = np.zeros(shape, dtype=np.float32)
        else:
            params[name] = rng.normal(0, 0.1, size=shape).astype(np.float32)
    return params
