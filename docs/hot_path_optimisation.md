# Hot-path optimisation: removing dense-adjacency and per-graph Python loops

This records a set of changes that replace dense adjacency matrix products and
per-graph Python loops with scatter/gather over the edge list. Every number
below was measured in this repository, on CPU, on real molecules; nothing is
estimated. Timing and equivalence were checked on both published datasets (all
12 Tox21 assays and ESOL in full) and then on ten molecular and synthetic
datasets in total, so the result is attributable to the code rather than to one
molecule distribution.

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

### Across the MolSanity dataset family

Tox21 and ESOL are the two published datasets, so they are the ones that matter
for the reproduction run. To check that the result is a property of the code and
not of those two molecule distributions, the same measurement was repeated on
every dataset in MolSanity's registry that this repository's featuriser can
actually load — ten in all, spanning 1 to 930 atoms per graph and three
different node-feature widths.

Batches here are sized to a **fixed node budget of 6000**, not a fixed molecule
count, because the dense adjacency is what is being removed: at a fixed molecule
count FreeSolv (mean 18 atoms) and SIDER (mean 58) would be timed against dense
matrices differing by an order of magnitude in area, and the speedups would not
be comparable. A fixed node budget puts every dataset against roughly the same
136 MB matrix, so the per-dataset numbers differ only by molecule mix.

Median of five runs after a warm-up, 4 CPU threads, full pipeline
(collate -> `_build_graph_view` -> `_encode_graph` -> pool -> backward):

| Dataset | Mols | Nodes | Edges | `gcn` before / after | | `gat` before / after | | `mpnn` before / after | |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `BBBP` | 133 | 5974 | 12398 | 2320 / 114.4 | **20.3x** | 2212 / 112.5 | **19.7x** | 721 / 126.9 | **5.7x** |
| `BACE` | 91 | 5913 | 12298 | 1941 / 63.8 | **30.4x** | 1755 / 104.4 | **16.8x** | 390 / 111.7 | **3.5x** |
| `ClinTox` | 168 | 5953 | 12276 | 2385 / 106.2 | **22.5x** | 2308 / 116.4 | **19.8x** | 474 / 128.5 | **3.7x** |
| `SIDER` | 96 | 5988 | 12242 | 2346 / 67.3 | **34.8x** | 2177 / 60.9 | **35.8x** | 465 / 89.0 | **5.2x** |
| `Tox21` | 165 | 5979 | 12192 | 2507 / 70.0 | **35.8x** | 1875 / 61.6 | **30.4x** | 412 / 92.4 | **4.5x** |
| `Lipophilicity` | 128 | 5979 | 12598 | 2232 / 90.8 | **24.6x** | 2609 / 115.1 | **22.7x** | 481 / 140.7 | **3.4x** |
| `ESOL` | 225 | 5994 | 12178 | 2501 / 73.0 | **34.3x** | 2069 / 77.1 | **26.8x** | 511 / 129.0 | **4.0x** |
| `FreeSolv` | 342 | 5974 | 11708 | 2225 / 69.5 | **32.0x** | 2283 / 72.3 | **31.6x** | 491 / 100.9 | **4.9x** |
| `SynthMotifs` | 200 | 6000 | 11594 | 1985 / 129.7 | **15.3x** | 2043 / 155.9 | **13.1x** | 492 / 158.2 | **3.1x** |
| `MUTAG` | 188 | 3371 | 7442 | 455 / 52.5 | **8.7x** | 572 / 40.8 | **14.0x** | 166 / 75.3 | **2.2x** |

Summed over all ten: `gcn` **20.90 s -> 0.84 s (24.9x)**, `gat`
**19.90 s -> 0.92 s (21.7x)**, `mpnn` **4.60 s -> 1.15 s (4.0x)**. Per-dataset
medians 27.5x, 21.3x and 3.8x. MUTAG is the one dataset that could not reach the
node budget — it has only 188 graphs of 18 atoms, so its batch is 3371 nodes —
and it is correspondingly the weakest cell (8.7x on `gcn`), which is the same
size dependence ESOL showed: the dense cost grows as N^2 (N^3 for `gcn`) and the
sparse cost with the edge count, so the advantage is a function of batch node
count, not of chemistry. The spread among the nine datasets that do reach 6000
nodes (15.3x-35.8x on `gcn`) is wider than the underlying effect: at five
repeats the after-numbers carry a 5-10% run-to-run spread on a step of 60-160 ms,
so individual cells should be read as a range.

`dmpnn` needed more repeats to say anything at all, because its step is ~300 ms
with a 20-60 ms spread. At five repeats it ranged from 0.78x to 1.40x, including
an apparent **slowdown** on MUTAG. That did not survive checking: re-measured
with 15 repeats back-to-back in both orders, MUTAG came out 1.36x faster both
times (213 -> 156 ms and 245 -> 180 ms). The five-repeat `dmpnn` cells were
therefore discarded and the whole column re-measured at 15 repeats:

| Dataset | Before | After | Ratio |
| --- | ---: | ---: | ---: |
| `BBBP` | 345 ± 38 ms | 299 ± 27 ms | 1.16x |
| `BACE` | 302 ± 18 ms | 323 ± 33 ms | 0.94x |
| `ClinTox` | 390 ± 38 ms | 298 ± 27 ms | 1.31x |
| `SIDER` | 336 ± 24 ms | 324 ± 17 ms | 1.04x |
| `Tox21` | 417 ± 63 ms | 313 ± 19 ms | 1.33x |
| `Lipophilicity` | 320 ± 16 ms | 297 ± 19 ms | 1.08x |
| `ESOL` | 362 ± 49 ms | 338 ± 20 ms | 1.07x |
| `FreeSolv` | 407 ± 40 ms | 280 ± 12 ms | 1.45x |
| `SynthMotifs` | 372 ± 22 ms | 299 ± 25 ms | 1.24x |
| `MUTAG` | 196 ± 26 ms | 180 ± 19 ms | 1.09x |

**Honest reading of that column: `dmpnn` gains about 1.1-1.2x and most
individual cells are not separable from noise.** Summed, 3.45 s -> 2.95 s
(1.17x); per-dataset median 1.12x; on a min-of-15 basis 1.13x. Only four of ten
cells are more than 1.5 standard deviations apart, and `BACE` reads 0.94x
(-0.55 sd). This is the expected size of the effect rather than a disappointment:
`DMPNN` never used the dense adjacency in the first place, so it gains only from
`_encode_graph` no longer cloning a 136 MB matrix to set its diagonal and from
the faster pooling. The large speedups belong to the three `GNNEncoder`
branches, which did.

Equivalence was checked on all ten before any of this was timed: `get_batch`
bitwise against `block_diag` at two batch sizes, the float64 dense-vs-sparse
identity for all three branches via both `adj` and `edge_index`, the float32
pipeline through `_encode_graph` with gradients, and pooling and attentive
readout against their loops. **Worst relative difference anywhere across the ten
datasets: 5.90e-07**, on graphs from 1 to 930 nodes and node-feature widths of
2, 4 and 7. Harness: `check_molsanity_datasets.py`.

**What was and was not covered, and why.** Of MolSanity's registry:

* `MolMotif` and `CrippenLogP` are derived from BBBP, and `MolMotifHard` from
  Tox21 (`extras={"source_dataset": ...}`) — they relabel the same molecules, so
  they add no graph topology these paths have not already seen. Not run.
* `Benzene`, `FluorideCarbonyl` and `ShapeGGen` need GraphXAI, which will not
  build here. Blocked.
* `DILI` and `hERG` need PyTDC, which is not installed. Blocked.
* `MIMIC`, `eICU`, `HiRID` and `AmsterdamUMCdb` are credential-gated ICU
  datasets, out of scope under the project's data-licence rule. Blocked.
* `BA-2Motifs` downloads only as a pickle. Unpickling a downloaded file executes
  arbitrary code, so it was skipped rather than trusted; `SynthMotifs` and
  `MUTAG` already cover the synthetic and non-molecular regime. Not run.

One environment change was needed and is worth recording because a reproduction
run depends on this environment: `jinja2` 3.1.6 and `MarkupSafe` 3.0.4 were
installed into system site-packages, because `torch_geometric` 2.8.1 imports
`jinja2` on the TUDataset path used to load MUTAG. `torch` stayed at 2.11.0+cpu
throughout.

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
* **Checked on both published datasets, on all 12 Tox21 assays, and on ten
  datasets in total.** ESOL's results are above, as is the MolSanity-family
  sweep; the Tox21 per-assay sweep is below. Together that is 12 Tox21 assays,
  1128 ESOL molecules and ten datasets spanning 1 to 930 atoms per graph with
  node-feature widths of 2, 4 and 7, and **no check anywhere exceeded 5.90e-07
  relative**.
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
`check_esol.py`, `check_molsanity_datasets.py`, `bench_final.py`,
`bench_all_assays.py`, `bench_esol.py`, `bench_molsanity_datasets.py`,
`bench_dmpnn_repeat.py`, `bench_dmpnn_mutag.py`, `bench_dmpnn_family.py`
(scratch, not committed — they import the pre-change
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
