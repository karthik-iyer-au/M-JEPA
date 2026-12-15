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

### Across all 12 Tox21 assays

Each assay selects a different subset of the 7831 Tox21 compounds (those with a
non-null label for it), sampled here by striding the whole file rather than
taking its head, so each gives a genuinely different molecular mix — 400
molecules per assay, batch size 256, `hidden_dim=256`, `num_layers=4`, idle
4-thread CPU box. "Full step" is the real pipeline: collate ->
`_build_graph_view` -> `_encode_graph` -> pool -> `backward`. Times in ms.

| Assay | nodes | `mpnn` | `gcn` | `gat` | `dmpnn` |
| --- | ---: | ---: | ---: | ---: | ---: |
| NR-AR | 9007 | 1287 → 222 (5.8x) | 6112 → 172 (35.6x) | 5422 → 193 (28.1x) | 791 → 438 (1.8x) |
| NR-AR-LBD | 9263 | 1340 → 181 (7.4x) | 6886 → 144 (47.7x) | 5952 → 137 (43.5x) | 639 → 478 (1.3x) |
| NR-AhR | 9672 | 1163 → 191 (6.1x) | 7978 → 145 (54.9x) | 6202 → 138 (45.1x) | 726 → 470 (1.5x) |
| NR-Aromatase | 9655 | 1550 → 247 (6.3x) | 7761 → 184 (42.2x) | 6957 → 144 (48.5x) | 721 → 504 (1.4x) |
| NR-ER | 8882 | 1100 → 212 (5.2x) | 6621 → 162 (40.8x) | 5448 → 143 (38.1x) | 631 → 476 (1.3x) |
| NR-ER-LBD | 8867 | 1024 → 206 (5.0x) | 5919 → 166 (35.7x) | 4829 → 197 (24.5x) | 647 → 561 (1.2x) |
| NR-PPAR-gamma | 8179 | 897 → 128 (7.0x) | 4931 → 92 (53.9x) | 4124 → 121 (34.1x) | 544 → 455 (1.2x) |
| SR-ARE | 8431 | 869 → 201 (4.3x) | 5265 → 152 (34.7x) | 4703 → 174 (27.0x) | 547 → 562 (0.97x) |
| SR-ATAD5 | 9144 | 1082 → 227 (4.8x) | 5656 → 173 (32.7x) | 4217 → 147 (28.7x) | 514 → 477 (1.1x) |
| SR-HSE | 8507 | 791 → 171 (4.6x) | 4894 → 146 (33.5x) | 3818 → 126 (30.3x) | 529 → 513 (1.0x) |
| SR-MMP | 8450 | 919 → 166 (5.5x) | 4854 → 153 (31.8x) | 3985 → 145 (27.5x) | 592 → 492 (1.2x) |
| SR-p53 | 9581 | 1539 → 203 (7.6x) | 6697 → 167 (40.0x) | 4455 → 155 (28.8x) | 544 → 532 (1.0x) |
| **12 assays, total** | | **13.6 s → 2.4 s (5.8x)** | **73.6 s → 1.9 s (39.7x)** | **60.1 s → 1.8 s (33.1x)** | **7.4 s → 6.0 s (1.2x)** |

Per-assay spread:

| Backbone | min | median | max |
| --- | ---: | ---: | ---: |
| `gcn` | 31.8x | **40.1x** | 54.9x |
| `gat` | 24.5x | **30.3x** | 48.5x |
| `mpnn` | 4.3x | **5.8x** | 7.6x |
| `dmpnn` | 0.97x | **1.20x** | 1.81x |

`dmpnn` — the backbone of the published runs — gains least because it was
already message-passing over an edge list; its gain comes from dropping the
289 MB clone and the pooling loop.

**The 0.97x for `dmpnn` on SR-ARE is measurement noise, not a regression.** The
table above is best-of-two per cell; repeating that one cell 12 times each way
gives old **median 489.2 ms (stdev 19.1)** against new **median 422.7 ms (stdev
19.2)** — i.e. 1.16x faster, with the medians 3.5 standard deviations apart.
Run-to-run spread on these measurements is around 4-5%, so single readings
within a few percent of each other should not be read as a difference either
way.

### Component measurements

Batch size 256 on NR-AR (8709 nodes, 17712 edges), best of two runs.

| Measurement | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| `global_mean_pool` | 3.29 ms | 0.29 ms | 11.2x |
| `AttnReadout.forward` | 15.42 ms | 2.87 ms | 5.4x |
| `_subgraph` | 11.68 ms | 3.14 ms | 3.7x |
| `mask_subgraph` | 60.26 ms | 39.65 ms | 1.5x |
| `GraphDataset.get_batch` | 47.66 ms | 47.50 ms | unchanged |

### ESOL (the regression half of the published results)

All 1128 molecules, batch size 256 (6438 nodes, 13042 edges, 158 MB adjacency),
median of five runs after a warm-up.

| Backbone | Before | After | Speedup |
| --- | ---: | ---: | ---: |
| `gcn` | 2299.3 ± 58 ms | 107.4 ± 10 ms | **21.4x** |
| `gat` | 2186.9 ± 105 ms | 143.1 ± 7 ms | **15.3x** |
| `mpnn` | 630.5 ± 150 ms | 134.9 ± 5 ms | **4.7x** |
| `dmpnn` | 406.9 ± 27 ms | 313.7 ± 23 ms | 1.3x |

ESOL gains less than Tox21 (21x against 40x for `gcn`) and the reason is
expected rather than surprising: its molecules are much smaller — mean 25.6
atoms against Tox21's ~35, so 6438 batch nodes against ~9000 — and the dense
cost grows as N^2 (N^3 for `gcn`) while the sparse cost grows with the edge
count. **The advantage therefore widens as batch node count rises**, which is
the direction a GPU run moves in.

Equivalence was re-checked on ESOL in full — bitwise batching at four batch
sizes, float64 encoder identity for all three branches via both `adj` and
`edge_index`, the float32 pipeline through `_encode_graph`, pooling, attentive
readout, and gradients through collate -> encode -> pool. **Worst relative
difference 2.38e-07** (float32 `gat` gradients). ESOL also covers a size regime
Tox21 does not: molecules down to 4 atoms. Harness: `check_esol.py`.

A note on how ESOL was obtained: DeepChem 2.5.0 installs cleanly but is not
importable here, because its `trans` module requires TensorFlow. Installing
TensorFlow to read a 1128-row CSV was not worth perturbing an environment a
paid reproduction run depends on, so the canonical Delaney file DeepChem itself
downloads was read directly
(`deepchemdata.s3.us-west-1.amazonaws.com/datasets/delaney-processed.csv`), and
DeepChem was uninstalled again. This changes nothing about what is tested: the
hot paths take graphs, and the graphs come from this repository's own
featuriser. The repository's own `data/moleculenet_dc.py` loader remains
unexercised, and `tests/data/test_moleculenet_dc.py` still skips.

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
* **Checked on both published datasets and on all 12 Tox21 assays, not one.**
  ESOL's results are above; the Tox21 per-assay sweep is below. Across the two
  datasets this is 12 assays plus 1128 ESOL molecules, and **no check anywhere
  exceeded 3.48e-07 relative**.
* **Checked on all 12 assays, not one.** Every check below was re-run per assay
  on 400 real molecules each (4800 molecule instances in total, spanning the
  whole file): the float64 identity for all three branches both via `adj` and
  via `edge_index`, the float32 pipeline comparison through `_encode_graph`,
  `get_batch`'s adjacency bitwise against `block_diag`, and pooling and
  attentive readout against their loops. **Worst relative difference over every
  assay and every check: 3.48e-07.** The per-assay mixes differ materially
  (largest molecule 134 to 227 atoms), and between them they include single-atom
  and edgeless species — the isolated-node case — plus aluminium compounds that
  fail RDKit sanitisation and so exercise `get_batch`'s feature-dimension
  padding path. Harness: `check_all_assays.py`.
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

Harnesses: `check_equiv.py`, `check_pipeline.py`, `check_all_assays.py`,
`check_esol.py`, `bench_final.py`, `bench_all_assays.py`, `bench_esol.py`,
`bench_dmpnn_repeat.py` (scratch, not committed — they import the pre-change
implementations by copy). The committed
equivalents are `tests/test_hot_path_equivalence.py`, which pins the same
behaviour on synthetic fixtures so it stays fast in CI.

To reproduce a before/after comparison, restore the pre-change sources with
`git checkout 82c7312~1 -- data models utils`, run the benchmark, then
`git checkout HEAD -- data models utils`. (`git stash` is not enough once the
work is committed — an early run of this comparison silently measured the new
code twice because the stash was empty, which is why the baselines here were
re-taken this way.)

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
