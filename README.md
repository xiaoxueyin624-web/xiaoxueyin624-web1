# GAT-TDP core reference implementation

This package provides newly reconstructed, inspectable NumPy implementations of
the core procedures described in **GAT-TDP: Conditional Next-Cell Prediction from
Differentially Private Transition Counts** (manuscript dated 18 October 2026).

**Provenance:** this is a manuscript-based reference implementation prepared
during revision. It is not the recovered source code used to obtain the paper's
experimental results. The functions make the mathematical procedures explicit;
they do not establish reproduction of the reported prediction accuracy.

## Run the checks

Tested environment: Python 3.12.16, NumPy 2.3.5, CPU. No GPU or PyTorch is needed.

    python -m pip install -r requirements.txt
    python -m unittest -v test_core.py
    python demo_synthetic.py

The example constructs synthetic transition tuples for one target and a fixed
pool of 60 reference participants. It uses two time slots and six cells solely
to keep the illustration small. Its neural weights are random and untrained.
It checks shapes, normalization and ranking validity; it reports no benchmark
accuracy and reads no real taxi records.

## Functions and manuscript correspondence

| Function | Manuscript basis | Main behavior |
|---|---|---|
| `count_transitions` | Algorithm 1; Eq. (1) | Counts each occurrence of an already constructed transition |
| `release_counts` | Algorithm 2; Eq. (2) | Adds Laplace noise to every coordinate, then clips at zero |
| `conditional_probabilities` | Eqs. (4)-(5) | Smooths rows and mixes with a uniform distribution |
| `normalized_signature` | Eq. (6) | Normalizes total released mass, without row smoothing |
| `select_reference_graph` | Algorithm 3; Eqs. (7)-(8) | Excludes confirmatory targets, selects three references, constructs the 10-edge star |
| `encode_releases` | Eqs. (9)-(10) | Builds 41-dimensional context inputs and pools by released mass |
| `gat_head`, `graph_attention` | Eqs. (11)-(12) | Computes masked attention with two heads in each of two layers |
| `decode_contexts`, `forward` | Algorithm 4; Eq. (13) | Decodes next-cell probabilities from node, time and source representations |
| `split_contexts` | Section 3.6 | Separates fitting/diagnostic contexts using explicitly supplied hash-key bytes |
| `teacher_loss` | Eqs. (14)-(17) | Computes released-mass-weighted cross entropy plus geographic loss |
| `agreement_gate` | Algorithm 5; Eqs. (18)-(20) | Selects the full KNN-I row only when KNN-I stays and the network moves |
| `geographic_rerank` | Algorithm 5; Eq. (21) | Reorders only the five most probable destinations |
| `haversine_distances` | Sections 3.6 and 4.1.2 | Builds public centroid distances from an explicit cell ordering |
| `evaluate_equal_participant` | Section 4.1.2 | Computes per-participant metrics before equal-participant averaging |

The graph mask uses `mask[i,j] = True` for a message from node j to node i.
There are no reference-to-reference edges. The probability mean includes the
target and the same three selected references. Gating precedes geographic
reranking. Reranking changes the destination order, not probability values.

## What this package does not provide

- Original training scripts, original configuration files, fitted checkpoints,
  original release tensors, original predictions or run-level results.
- Raw-data preprocessing, participant screening, or the original cohort IDs.
- Automatic differentiation or the 80-epoch AdamW training procedure. The
  forward pass and scalar loss are supplied for inspection and verification.
- Statistical resampling, significance tests, full baseline implementations,
  Porto SMR experiments, or a reproduction of any manuscript table or figure.

The settings in `manuscript_settings.json` are transcribed from the manuscript,
not recovered configuration files. Demonstration seeds and dimensions do not
represent the original experiments.

## Explicit reference choices

The manuscript does not identify the byte serialization used by its SHA-256
context split. `split_contexts` therefore requires a caller-supplied encoder;
the synthetic example labels its serialization as synthetic. The initialization
in `make_demo_parameters` is also a new demonstration choice. The Haversine
helper exposes its Earth radius (default 6,371,000 m) and requires centroids in
the caller's documented grid-index order. Release compatibility metadata is an
explicit interface in this package, not an original experimental manifest.

## Privacy scope

The paper's ideal mechanism uses add/remove-one constructed-transition adjacency
and joint L1 sensitivity one under fixed non-private context. This does not give
user-level or whole-trajectory epsilon protection. The NumPy sampler operates
in floating point and is not a certified pure-DP deployment implementation.
Only clipped noisy counts are intended to leave the trusted curator. Clean
counts, raw records, realized noise and noise-reconstructing seeds must remain
private for real data. Public seeds in this package refer only to synthetic
examples. Repeated private releases require privacy composition.

## Verification scope

Unit tests use hand-calculated expected outputs for noise calibration and
clipping, probability construction, incoming-edge aggregation, the soft-teacher
loss, gating, top-five reranking, and equal-participant metric aggregation.
Passing these tests checks the reference functions; it does not validate the
original experiments or prove privacy of a floating-point implementation.
