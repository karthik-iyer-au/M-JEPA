# Hot-path optimisation: removing dense-adjacency and per-graph Python loops

This records a set of changes that replace dense adjacency matrix products and
per-graph Python loops with scatter/gather over the edge list. Every number
below was measured in this repository, on CPU, on real molecules; nothing is
estimated.

## What was slow, and why

A batch of 256 Tox21 molecules has 8709 atoms and 17712 directed bonds. The
batch adjacency is therefore 8709 x 8709 — **289 MB of float32 that is 0.0234%
non-zero**. Several hot paths worked on that matrix directly:

| Code | Cost |
| --- | --- |
| `GNNEncoder.forward`, `mpnn` | `adj @ h` per layer: O(N^2 * D) |
| `GNNEncoder.forward`, `gcn` | materialised `torch.diag(deg)` as an N x N matrix, then `D @ A @ D`: **O(N^3)** |
| `GNNEncoder.forward`, `gat` | built an N x N attention matrix **and** an N x N `-9e15` mask per layer |
| `utils.graph_ops._encode_graph` | `adj.clone()` of all 289 MB just to set the diagonal |
| `utils.pooling.global_mean_pool` | Python loop over graphs, two `.item()` calls each |
| `models.gnn_variants.AttnReadout.forward` | Python loop over graphs, boolean mask over all N nodes per graph |
| `data.augment._subgraph` | Python loop over edges to relabel node ids |

The adjacency is also purely structural: every builder in this repository writes
`1.0`, never a bond order. `GraphData.to_tensors` constructs it *from*
`edge_index`, and `_build_graph_view` then converts it back with `.nonzero()` —
a round trip through a quarter-gigabyte intermediate.

## What changed

* **`models/encoder.py`** — all three branches (`mpnn`, `gcn`, `gat`) now use
  `index_select` + `index_add_` over an edge list. `forward(x, adj)` still
  works and converts once; callers may instead pass keyword-only
  `edge_index`/`edge_weight` and skip the dense matrix entirely. The GCN
  normalisation is applied per edge, and the GAT attention is a segment softmax.
* **`utils/graph_ops.py`** — `_encode_graph` detects encoders that accept an
  edge list and hands them one, skipping the 289 MB clone. The new helper
  `_sparse_inputs_with_self_loops` reproduces `adj.fill_diagonal_(1.0)` exactly
  on an edge list.
* **`utils/pooling.py`** — `global_mean_pool` is a vectorised segment mean
  (`bucketize` + `index_add_`); no Python loop, no per-graph device sync.
* **`models/gnn_variants.py`** — `AttnReadout.forward` is a vectorised segment
  softmax.
* **`data/mdataset.py`** — new `GraphData.to_sparse_tensors()` returning
  `(x, edge_index)`; `to_tensors()` now builds its dense matrix from it.
* **`data/augment.py`** — `_subgraph` relabels with a lookup table.
* **`utils/scatter.py`** — the `scatter_sum` fallback uses `index_add_` rather
  than `scatter_add_` with an index tensor expanded to the full shape of the
  source (36 MB at batch 256, hidden 256). **Memory only; no speed change.**
* **`utils/indexing.py`** — the same change in `gather_nodes`'s backward, which
  runs once per DMPNN layer per step (36 MB per layer, 144 MB per step at four
  layers). `index_add_` is equally capturable in a CUDA graph: the operation
  this helper exists to avoid is `aten::_index_put_impl_`, which
  advanced-indexing backward dispatches to, not `scatter_add_`. **Memory only;
  measured 0.75 ms either way.**

## Measured effect

Best of two runs each, on an idle 4-thread CPU box, batch size 256 (8709 nodes,
17712 edges), `hidden_dim=256`, `num_layers=4`. "Full step" is the real pipeline:
collate -> `_build_graph_view` -> `_encode_graph` -> pool -> `backward`.

| Measurement | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| Full step, `gcn` | 5076.65 ms | 122.24 ms | **41.5x** |
| Full step, `gat` | 3685.11 ms | 144.74 ms | **25.5x** |
| Full step, `mpnn` | 843.40 ms | 165.74 ms | **5.1x** |
| Full step, `dmpnn` | 472.64 ms | 371.12 ms | 1.3x |
| `global_mean_pool` | 3.29 ms | 0.29 ms | 11.2x |
| `AttnReadout.forward` | 15.42 ms | 2.87 ms | 5.4x |
| `_subgraph` | 11.68 ms | 3.27 ms | 3.6x |
| `mask_subgraph` | 60.26 ms | 39.65 ms | 1.5x |
| `GraphDataset.get_batch` | 47.66 ms | 47.50 ms | unchanged |

`dmpnn` — the backbone of the published runs — gains least because it was
already message-passing over an edge list; its 1.3x comes from dropping the
289 MB clone and the pooling loop.

## Negative results

* **Assembling the block-diagonal adjacency directly was slower and was
  reverted.** Allocating the full matrix and scattering offset edge indices into
  it measured **58.4 ms against `torch.block_diag`'s 49.6 ms**: 17712 scattered
  single-element writes into a 289 MB tensor have much worse cache locality than
  contiguous block copies. Collation is dominated by touching the dense matrix
  at all, not by how it is assembled.
* **`scatter_sum` with `index_add_` is not faster on CPU** — 68.6 ms against
  68.8 ms for E=17712, H=256, and 0.75 ms against 0.75 ms for the `gather_nodes`
  backward. Both were kept only because they avoid a large temporary, with
  bitwise-identical output. The first guess — that expanding the index cost more
  than the reduction — was wrong.

## Equivalence

Each change was checked against the code it replaced before being kept.

* **Algebraic identity.** Run in float64, the sparse and dense encoder
  formulations agree to **5.7e-14 relative** across `mpnn`/`gcn`/`gat`, with and
  without isolated graphs. `AttnReadout` agrees to 8.9e-16, and its gradient to
  1.6e-15. They compute the same function.
* **Float32 agreement is accumulation order, not error.** The largest float32
  gap is 3.1e-05 on MPNN outputs of magnitude 182 (1.7e-07 relative). Against a
  float64 reference the old and new float32 paths are *equally* distant
  (3.125e-05 each), so neither is more accurate; `index_add_` accumulates in
  edge order where `matmul`/`mean` sum pairwise.
* **Bitwise where bitwise is available.** `get_batch`'s adjacency is bitwise
  identical to `torch.block_diag` over per-graph blocks at batch sizes 1, 7, 64
  and 256; the self-loop edge list rebuilds `adj.fill_diagonal_(1.0)` bitwise;
  `_subgraph` matches on 1541 index sets including duplicate, empty and full
  ones; `scatter_sum` matches bitwise, forward and backward.
* **Gradients, not just forward values,** were compared for every change.
* **Edge cases** covered: isolated graphs, empty graphs mid-batch, trailing
  empty graphs, graph-ptr without a leading zero, rows past the final pointer,
  gaps in graph ids, one node per graph, edgeless molecules.

Harnesses: `check_equiv.py`, `check_pipeline.py`, `bench_final.py` (scratch, not
committed — they import the pre-change implementations by copy).

## Test status

Full suite before and after: **7 failed, 633 passed, 9 skipped, 7 errors**,
identical failure sets. The 7 failures are all missing optional dependencies
(`pyarrow`/`fastparquet`, `seaborn`, a broken `pydantic` build) and fail the
same way on an unmodified tree.

One real regression was found and fixed during this work: making `adj` optional
meant `encoder(graph_obj)` began binding successfully, which broke
`_encode_graph_flex`'s convention probe (it calls exactly that and falls back on
`TypeError`). `GNNEncoder.forward` now raises `TypeError` for a non-tensor first
argument, restoring the previous contract. This took
`tests/experiments/test_case_study.py` from 11 failures back to 25 passed.

## Reproducibility note

`mask_subgraph`'s *node selection* was deliberately left alone. Its BFS and
sampling consume randomness, so reordering it would change which atoms are
masked and the published pretraining run would no longer reproduce. Only
`_subgraph`, which draws no randomness, was optimised.

## Remaining

* **The dense batch adjacency still exists** and is still moved to the device
  every step, although nothing in the `GNNEncoder`/`DMPNN` encode path reads it
  any more. Removing it would save the ~47 ms/step that `get_batch` spends
  building it (roughly a further 1.4x on the `mpnn` step) plus a 289 MB
  host-to-device transfer per step.

  **Deliberately not attempted.** It requires changing the
  `(x, adj, ptr, labels)` batch contract that `scripts/commands/finetune.py`,
  `_move_batch_to_device` and `_build_graph_view` rely on, and the failure mode
  is silent: hand a non-sparse encoder an absent or empty adjacency and it
  returns plausible, wrong embeddings rather than raising. With a paid
  reproduction run pending whose whole purpose is to match the published
  numbers, a 20-25% saving is not worth that risk. If it is taken later, the
  safe shape is for `_build_graph_view` to set `adj=None` (never an empty
  tensor) so `_encode_graph` rebuilds the dense form for encoders that need it.
* `explain/integrated_gradients.py` loops over `m_steps`, but each iteration is
  a full forward and backward, not a cheap Python operation. Batching the
  interpolation steps into one graph batch would help, at the cost of memory and
  a change in accumulation order; it also feeds the published IG ablation, so it
  was left alone.
* The per-graph device synchronisations removed from `global_mean_pool` and
  `AttnReadout` (two `.item()` calls per graph, and one `.max().item()`) matter
  more on GPU than the CPU timings above show. That is a mechanism argument, not
  a measurement — no CUDA device was available in this environment.
