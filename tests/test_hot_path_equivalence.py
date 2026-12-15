"""Regression tests for the scatter/gather rewrites of the hot paths.

Each test pins the behaviour of the code that was replaced, so a future change
that alters the maths (rather than just the implementation) fails here. See
``docs/hot_path_optimisation.md``.

Tolerances: the sparse and dense formulations are algebraically identical (they
agree to float64 epsilon) but not bitwise equal in float32, because scatter
accumulates in edge order where matmul sums pairwise. Tests that can assert
bitwise equality do; the rest compare in float64 or against a relative bound.
"""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import torch.nn.functional as F  # noqa: E402

from data.augment import _subgraph  # noqa: E402
from data.mdataset import GraphData  # noqa: E402
from models.encoder import GNNEncoder  # noqa: E402
from models.gnn_variants import AttnReadout  # noqa: E402
from utils.graph_ops import _sparse_inputs_with_self_loops  # noqa: E402
from utils.pooling import global_mean_pool  # noqa: E402
from utils.scatter import scatter_sum  # noqa: E402


# --------------------------------------------------------------- helpers


def _dense_forward(enc: GNNEncoder, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
    """The dense implementation that ``GNNEncoder.forward`` replaced."""
    h = F.relu(enc.input_lin(x))
    if enc.gnn_type == "mpnn":
        for _ in range(enc.num_layers):
            m = enc.message_lin(torch.matmul(adj, h))
            h = F.relu(enc.update_lin(h) + m)
        return h
    if enc.gnn_type == "gcn":
        deg = torch.sum(adj, dim=1)
        d_inv_sqrt = torch.diag(torch.pow(deg + 1e-8, -0.5))
        a_norm = d_inv_sqrt @ adj @ d_inv_sqrt
        for _ in range(enc.num_layers):
            h = F.relu(enc.gcn_lin(torch.matmul(a_norm, h)))
        return h
    h = F.relu(enc.gat_lin(x))
    for _ in range(enc.num_layers):
        e = F.leaky_relu(enc.att_src(h) + enc.att_dst(h).T, negative_slope=0.2)
        attention = torch.where(adj > 0, e, -9e15 * torch.ones_like(e))
        attention = F.softmax(attention, dim=1) * adj
        h = F.relu(torch.matmul(attention, h))
    return h


def _loop_mean_pool(x: torch.Tensor, graph_ptr) -> torch.Tensor:
    """The per-graph Python loop that ``global_mean_pool`` replaced."""
    p = torch.as_tensor(graph_ptr, dtype=torch.long).view(-1)
    if p.numel() == 0:
        return x.new_zeros((0, x.size(1)))
    if int(p[0]) != 0:
        p = torch.cat([p.new_tensor([0]), p])
    out = x.new_zeros((p.numel() - 1, x.size(1)))
    for i in range(p.numel() - 1):
        s, e = int(p[i]), int(p[i + 1])
        if e > s:
            out[i] = x[s:e].mean(dim=0)
    return out


def _loop_attn_readout(ro: AttnReadout, x: torch.Tensor, seg: torch.Tensor):
    """The per-graph Python loop that ``AttnReadout.forward`` replaced."""
    score = torch.matmul(ro.gate(x), ro.query)
    out = []
    for gid in range(int(seg.max()) + 1):
        mask = seg == gid
        a = torch.softmax(score[mask], dim=0).unsqueeze(-1)
        out.append(torch.sum(a * x[mask], dim=0, keepdim=True))
    return torch.cat(out, dim=0)


def _block_diag_adj(sizes, seed=0, isolated=0):
    g = torch.Generator().manual_seed(seed)
    blocks = []
    for k, n in enumerate(sizes):
        if k < isolated:
            blocks.append(torch.zeros(n, n))
            continue
        m = torch.triu((torch.rand(n, n, generator=g) < 0.3).float(), diagonal=1)
        blocks.append(m + m.T)
    return torch.block_diag(*blocks)


# ------------------------------------------------------------- the encoder


@pytest.mark.parametrize("gnn_type", ["mpnn", "gcn", "gat"])
@pytest.mark.parametrize("isolated", [0, 2])
def test_encoder_is_algebraically_identical_to_the_dense_formulation(gnn_type, isolated):
    """In float64 the two formulations must agree to machine epsilon."""
    torch.manual_seed(11)
    adj = _block_diag_adj([7, 1, 13, 5], seed=3, isolated=isolated).double()
    x = torch.randn(adj.size(0), 6).double()
    enc = GNNEncoder(input_dim=6, hidden_dim=12, num_layers=3, gnn_type=gnn_type)
    enc = enc.double().eval()

    with torch.no_grad():
        want = _dense_forward(enc, x, adj)
        got_dense = enc(x, adj)
        edge_index, weight = GNNEncoder._coo_from_dense(adj)
        got_sparse = enc(x, edge_index=edge_index, edge_weight=weight)

    scale = max(want.abs().max().item(), 1.0)
    assert (got_dense - want).abs().max().item() <= 1e-11 * scale
    assert (got_sparse - want).abs().max().item() <= 1e-11 * scale


@pytest.mark.parametrize("gnn_type", ["mpnn", "gcn", "gat"])
def test_encoder_respects_edge_direction(gnn_type):
    """Pins the source/destination convention.

    Molecular graphs here store both directions of every bond, so a symmetric
    adjacency cannot distinguish ``adj @ h`` from ``adj.T @ h`` — swapping
    source and destination passes every symmetric test. ``forward(x, adj)`` is
    public, so the convention is pinned on a deliberately asymmetric matrix:
    ``adj[i, j]`` must contribute to output row ``i``.
    """
    torch.manual_seed(13)
    adj = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [0.0, 0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float64,
    )
    assert not torch.equal(adj, adj.T), "fixture must be asymmetric to be meaningful"
    x = torch.randn(4, 6).double()
    enc = GNNEncoder(input_dim=6, hidden_dim=12, num_layers=2, gnn_type=gnn_type)
    enc = enc.double().eval()

    with torch.no_grad():
        want = _dense_forward(enc, x, adj)
        got = enc(x, adj)
        edge_index, weight = GNNEncoder._coo_from_dense(adj)
        got_sparse = enc(x, edge_index=edge_index, edge_weight=weight)
        transposed = _dense_forward(enc, x, adj.T.contiguous())

    scale = max(want.abs().max().item(), 1.0)
    assert (got - want).abs().max().item() <= 1e-11 * scale
    assert (got_sparse - want).abs().max().item() <= 1e-11 * scale
    # the fixture must actually discriminate the two directions
    assert (transposed - want).abs().max().item() > 1e-6 * scale


@pytest.mark.parametrize("gnn_type", ["mpnn", "gcn", "gat"])
def test_encoder_gradients_match_the_dense_formulation(gnn_type):
    torch.manual_seed(5)
    adj = _block_diag_adj([9, 6], seed=7).double()
    x = torch.randn(adj.size(0), 6).double()
    enc = GNNEncoder(input_dim=6, hidden_dim=12, num_layers=2, gnn_type=gnn_type)
    enc = enc.double()

    grads = {}
    for label, fn in (("dense", _dense_forward), ("sparse", None)):
        enc.zero_grad()
        xi = x.clone().requires_grad_(True)
        (fn(enc, xi, adj) if fn else enc(xi, adj)).sum().backward()
        grads[label] = xi.grad.clone()

    scale = max(grads["dense"].abs().max().item(), 1.0)
    assert (grads["sparse"] - grads["dense"]).abs().max().item() <= 1e-11 * scale


def test_encoder_rejects_a_non_tensor_first_argument_with_type_error():
    """``adj`` is optional, so ``encoder(graph_obj)`` binds where it used to
    fail on a missing argument. Callers such as ``_encode_graph_flex`` probe an
    encoder's calling convention with exactly that call and fall back on
    TypeError, so the TypeError must survive."""
    from types import SimpleNamespace

    enc = GNNEncoder(input_dim=3, hidden_dim=4, num_layers=1)
    graph = SimpleNamespace(x=torch.randn(2, 3), edge_index=torch.zeros((2, 0), dtype=torch.long))
    with pytest.raises(TypeError):
        enc(graph)


def test_encoder_requires_adj_or_edge_index():
    enc = GNNEncoder(input_dim=3, hidden_dim=4, num_layers=1)
    with pytest.raises(ValueError):
        enc(torch.randn(2, 3))


# -------------------------------------------------------------- the pooling


@pytest.mark.parametrize(
    "ptr,n_rows",
    [
        ([0, 3, 7, 10, 11], 11),
        ([3, 7, 10], 10),            # no leading zero
        ([0, 4, 4, 9], 9),           # empty graph in the middle
        ([0, 4, 9, 9], 9),           # trailing empty graph
        ([0, 6], 6),                 # a single graph
        ([0, 3, 5], 8),              # rows past the final pointer
    ],
)
def test_global_mean_pool_matches_the_per_graph_loop(ptr, n_rows):
    torch.manual_seed(2)
    x = torch.randn(n_rows, 5, dtype=torch.float64)
    ptr_t = torch.tensor(ptr)
    got, want = global_mean_pool(x, ptr_t), _loop_mean_pool(x, ptr_t)
    assert got.shape == want.shape
    assert (got - want).abs().max().item() <= 1e-12


def test_global_mean_pool_degenerate_inputs():
    x = torch.randn(5, 3)
    assert torch.equal(global_mean_pool(x, None), x.mean(dim=0))
    assert global_mean_pool(x, torch.tensor([], dtype=torch.long)).shape == (0, 3)


def test_global_mean_pool_gradient_matches_the_loop():
    ptr = torch.tensor([0, 3, 7, 10, 11])
    xa = torch.randn(11, 5, dtype=torch.float64, requires_grad=True)
    xb = xa.detach().clone().requires_grad_(True)
    global_mean_pool(xa, ptr).sum().backward()
    _loop_mean_pool(xb, ptr).sum().backward()
    assert (xa.grad - xb.grad).abs().max().item() <= 1e-12


# ------------------------------------------------------------- attn readout


@pytest.mark.parametrize(
    "seg",
    [
        [0] * 4 + [1] * 4,
        [0, 1, 1, 1, 2, 2],
        [0] * 6,
        [0, 0, 2, 2, 2, 3],          # graph id 1 has no nodes
        [0, 1, 2, 3],                # one node per graph
    ],
)
def test_attn_readout_matches_the_per_graph_loop(seg):
    torch.manual_seed(0)
    seg_t = torch.tensor(seg)
    x = torch.randn(seg_t.numel(), 8, dtype=torch.float64)
    ro = AttnReadout(8).double().eval()
    with torch.no_grad():
        got, want = ro(x, seg_t), _loop_attn_readout(ro, x, seg_t)
    assert got.shape == want.shape
    assert (got - want).abs().max().item() <= 1e-12


def test_attn_readout_gives_an_empty_graph_a_zero_row():
    """The loop produced a zero row for a graph id with no nodes."""
    torch.manual_seed(0)
    seg = torch.tensor([0, 0, 2, 2])
    ro = AttnReadout(8).eval()
    with torch.no_grad():
        out = ro(torch.randn(4, 8), seg)
    assert out.shape == (3, 8)
    assert bool((out[1] == 0).all())


# ------------------------------------------------------------ self-loop form


def test_sparse_self_loops_rebuild_fill_diagonal():
    """The edge list must reproduce ``adj.fill_diagonal_(1.0)`` bitwise."""
    torch.manual_seed(1)
    adj = _block_diag_adj([4, 6, 3], seed=2)
    n = adj.size(0)
    edge_index = (adj > 0).nonzero(as_tuple=False).T

    ei, w = _sparse_inputs_with_self_loops(edge_index, adj, n, device=torch.device("cpu"))
    rebuilt = torch.zeros(n, n)
    rebuilt[ei[1], ei[0]] = w  # row 0 is source, row 1 destination

    want = adj.clone()
    want.fill_diagonal_(1.0)
    assert torch.equal(rebuilt, want)


def test_sparse_self_loops_overwrite_rather_than_accumulate():
    """``fill_diagonal_`` overwrites, so a pre-existing self-loop must not be
    added to the appended diagonal."""
    adj = torch.tensor([[1.0, 1.0], [1.0, 0.0]])
    edge_index = (adj > 0).nonzero(as_tuple=False).T
    ei, w = _sparse_inputs_with_self_loops(edge_index, adj, 2, device=torch.device("cpu"))
    rebuilt = torch.zeros(2, 2)
    rebuilt[ei[1], ei[0]] = w
    want = adj.clone()
    want.fill_diagonal_(1.0)
    assert torch.equal(rebuilt, want)


# ------------------------------------------------------- dataset / augment


def test_to_tensors_agrees_with_to_sparse_tensors():
    g = GraphData(
        x=np.arange(12, dtype=np.float32).reshape(4, 3),
        edge_index=np.array([[0, 1, 2], [1, 2, 3]], dtype=np.int64),
    )
    x_dense, adj = g.to_tensors()
    x_sparse, edge_index = g.to_sparse_tensors()
    rebuilt = torch.zeros_like(adj)
    rebuilt[edge_index[0], edge_index[1]] = 1.0
    assert torch.equal(x_dense, x_sparse)
    assert torch.equal(adj, rebuilt)


def test_to_sparse_tensors_handles_an_edgeless_graph():
    g = GraphData(
        x=np.zeros((3, 2), dtype=np.float32),
        edge_index=np.zeros((2, 0), dtype=np.int64),
    )
    _, edge_index = g.to_sparse_tensors()
    assert edge_index.shape == (2, 0)
    assert torch.equal(g.to_tensors()[1], torch.zeros(3, 3))


@pytest.mark.parametrize(
    "idx",
    [[], [0], [0, 1, 2, 3], [3, 1], [2, 2, 0]],  # incl. reordered and duplicated
)
def test_subgraph_matches_the_dict_relabel_loop(idx):
    g = GraphData(
        x=np.arange(8, dtype=np.float32).reshape(4, 2),
        edge_index=np.array([[0, 1, 2, 3, 1], [1, 2, 3, 0, 3]], dtype=np.int64),
    )
    got = _subgraph(g, idx)

    if idx:
        remap = {old: new for new, old in enumerate(idx)}
        mask = np.isin(g.edge_index[0], idx) & np.isin(g.edge_index[1], idx)
        want_e = g.edge_index[:, mask].copy()
        for t in range(want_e.shape[1]):
            want_e[0, t] = remap[int(want_e[0, t])]
            want_e[1, t] = remap[int(want_e[1, t])]
    else:
        want_e = np.zeros((2, 0), dtype=np.int64)

    assert np.array_equal(got.edge_index, want_e)
    assert got.edge_index.dtype == g.edge_index.dtype
    assert np.array_equal(got.x, g.x[idx] if idx else np.zeros((0, 2), dtype=np.float32))


# ------------------------------------------------------------------ scatter


@pytest.mark.parametrize("index_shape", [(12,), (3, 5), (0,)])
def test_gather_nodes_backward_matches_the_expanded_scatter_add(index_shape):
    """``gather_nodes`` mirrors ``index_select`` with a CUDA-graph-friendly
    backward. Both the forward and the gradient must stay bitwise identical."""
    from utils.indexing import gather_nodes

    torch.manual_seed(0)
    n, h = 9, 4
    index = torch.randint(0, n, index_shape)

    x = torch.randn(n, h, dtype=torch.float64, requires_grad=True)
    xr = x.detach().clone().requires_grad_(True)
    out = gather_nodes(x, index)
    ref = torch.index_select(xr, 0, index.reshape(-1))
    assert torch.equal(out.reshape(-1, h), ref)

    grad = torch.randn_like(out)
    out.backward(grad)
    ref.backward(grad.reshape(-1, h))
    assert torch.equal(x.grad, xr.grad)

    # and against the expanded scatter_add_ form it replaced
    flat = index.reshape(-1)
    grad_input = grad.reshape(flat.numel(), h)
    want = grad.new_zeros((n, h))
    if grad_input.numel():
        view = (flat.numel(), 1)
        want.scatter_add_(0, flat.view(view).expand_as(grad_input), grad_input)
    assert torch.equal(x.grad, want)


@pytest.mark.parametrize("shape", [(40, 7), (1, 3), (0, 5)])
def test_scatter_sum_matches_the_expanded_scatter_add(shape):
    e, h = shape
    torch.manual_seed(0)
    src = torch.randn(e, h, dtype=torch.float64)
    index = torch.randint(0, 6, (e,)) if e else torch.zeros(0, dtype=torch.long)

    got = scatter_sum(index, src, 6)
    want = src.new_zeros((6, h))
    if e:
        view = (e,) + (1,) * (src.dim() - 1)
        want.scatter_add_(0, index.view(view).expand_as(src), src)

    assert torch.equal(got, want)


# ------------------------------------------- dropping the dense batch adjacency


def _toy_dataset(n_graphs: int = 5):
    """A small GraphDataset with varied sizes, incl. an edgeless graph."""
    from data.mdataset import GraphDataset

    rng = np.random.default_rng(0)
    graphs = []
    for i in range(n_graphs):
        n = 3 + i
        if i == 2:  # an edgeless graph, the isolated-node case
            edges = np.zeros((2, 0), dtype=np.int64)
        else:
            src = rng.integers(0, n, size=2 * n)
            dst = rng.integers(0, n, size=2 * n)
            keep = src != dst  # self-loops are added by the encode path
            edges = np.stack([src[keep], dst[keep]]).astype(np.int64)
            edges = np.concatenate([edges, edges[::-1]], axis=1)  # both directions
        graphs.append(
            GraphData(
                x=rng.standard_normal((n, 3)).astype(np.float32),
                edge_index=edges,
            )
        )
    return GraphDataset(graphs=graphs, labels=np.zeros(n_graphs, dtype=np.float32))


def test_get_batch_without_dense_adj_returns_none_not_an_empty_tensor():
    """``None`` means "not provided"; an empty tensor means "no edges".

    Returning an empty tensor would let the encode path treat the batch as
    edgeless and silently produce embeddings for a graph with no bonds.
    """
    ds = _toy_dataset()
    idx = [0, 1, 2, 3]
    x_dense, adj, ptr_dense, lab_dense = ds.get_batch(idx)
    x_sparse, none_adj, ptr_sparse, lab_sparse = ds.get_batch(idx, dense_adj=False)

    assert none_adj is None
    assert adj is not None and adj.shape == (x_dense.size(0), x_dense.size(0))
    assert torch.equal(x_dense, x_sparse)
    assert torch.equal(ptr_dense, ptr_sparse)
    assert torch.equal(lab_dense, lab_sparse)


@pytest.mark.parametrize("gnn_type", ["mpnn", "gcn", "gat"])
def test_dropping_the_dense_adjacency_is_bitwise_identical(gnn_type):
    """The encoders see the same edge list either way, so nothing may change."""
    from training.supervised import (
        _GraphBatchCollator,
        _build_graph_view,
        _move_batch_to_device,
    )
    from utils.graph_ops import _encode_graph

    ds = _toy_dataset()
    idx = list(range(len(ds.graphs)))
    torch.manual_seed(0)
    enc = GNNEncoder(input_dim=3, hidden_dim=8, num_layers=2, gnn_type=gnn_type).eval()

    outs = []
    for dense in (True, False):
        batch = _GraphBatchCollator(ds, task_type="regression", dense_adj=dense)(idx)
        assert (batch[1] is not None) is dense
        moved = _move_batch_to_device(batch, torch.device("cpu"), False)
        view = _build_graph_view(moved[0], moved[1], moved[2], moved[4])
        with torch.no_grad():
            outs.append(_encode_graph(enc, view))

    assert torch.equal(outs[0], outs[1])


def test_collator_defaults_to_skipping_the_dense_adjacency():
    from training.supervised import _GraphBatchCollator

    ds = _toy_dataset()
    assert _GraphBatchCollator(ds, task_type="regression")(list(range(3)))[1] is None
    forced = _GraphBatchCollator(ds, task_type="regression", dense_adj=True)
    assert forced(list(range(3)))[1] is not None


def test_collator_keeps_the_dense_adjacency_for_datasets_without_the_flag():
    """A dataset whose ``get_batch`` predates the keyword must still work."""
    from training.supervised import _GraphBatchCollator

    inner = _toy_dataset()

    class LegacyDataset:
        graphs = inner.graphs
        labels = inner.labels

        def get_batch(self, indices):  # no dense_adj keyword
            return inner.get_batch(indices)

    collator = _GraphBatchCollator(LegacyDataset(), task_type="regression")
    assert collator.dense_adj is True
    assert collator(list(range(3)))[1] is not None


def test_collator_raises_when_a_batch_has_neither_representation():
    from training.supervised import _GraphBatchCollator

    inner = _toy_dataset()

    class NoEdgeIndex:
        graphs = inner.graphs
        labels = inner.labels

        def get_batch(self, indices, *, dense_adj=True):
            x, _adj, ptr, lab = inner.get_batch(indices, dense_adj=False)
            return x, None, ptr, lab, {"edge_index": None}

    with pytest.raises(ValueError, match="neither a dense adjacency nor an edge_index"):
        _GraphBatchCollator(NoEdgeIndex(), task_type="regression")(list(range(3)))


def test_build_graph_view_raises_rather_than_inventing_an_edgeless_batch():
    from training.supervised import _build_graph_view

    with pytest.raises(ValueError, match="neither a dense adjacency nor an"):
        _build_graph_view(torch.zeros(4, 3), None, torch.tensor([0, 4]), {})

    # An explicitly edgeless batch is legitimate and must still be accepted.
    view = _build_graph_view(
        torch.zeros(4, 3),
        None,
        torch.tensor([0, 4]),
        {"edge_index": torch.zeros((2, 0), dtype=torch.long)},
    )
    assert view.edge_index.shape == (2, 0)
    assert view.adj is None


def test_move_batch_to_device_passes_an_absent_adjacency_through():
    from training.supervised import _move_batch_to_device

    batch = (
        torch.zeros(4, 3),
        None,
        torch.tensor([0, 4]),
        None,
        {"edge_index": torch.zeros((2, 0), dtype=torch.long)},
    )
    moved = _move_batch_to_device(batch, torch.device("cpu"), False)
    assert moved[1] is None
