"""GNN encoder for molecular graphs.

This module defines a simple message‑passing Graph Neural Network (GNN)
encoder that processes molecular graphs represented by block‑diagonal
adjacency matrices. The encoder propagates information across the graph
for a fixed number of layers and returns node embeddings. Graph
embeddings can be obtained by pooling node embeddings using functions
from the `utils` package.
"""

from __future__ import annotations

"""GNN encoder definitions with optional torch dependency.

This module is imported by some tests simply to ensure that the file exists.
Those tests do not require a real PyTorch installation, so we guard the import
of ``torch`` and provide minimal stubs when it is unavailable.  The actual
encoder implementation still requires real PyTorch; attempting to instantiate
the classes without ``torch`` present will raise ``ModuleNotFoundError``.
"""

try:  # pragma: no cover - exercised only when torch is missing
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except Exception:  # noqa: BLE001 - broad to catch import errors
    class _MissingTorch:
        """Stub module that raises if any attribute is accessed."""

        def __getattr__(self, name: str) -> None:
            raise ModuleNotFoundError("torch is required to use GNNEncoder")

    torch = _MissingTorch()  # type: ignore[assignment]

    class _MissingNN:  # minimal namespace with Module for subclassing
        class Module:  # noqa: D401 - simple stub
            """Placeholder base class when torch is unavailable."""

        class Linear:  # pragma: no cover - used only without torch
            def __init__(self, *a, **k):  # noqa: D401
                raise ModuleNotFoundError("torch is required to use GNNEncoder")

    nn = _MissingNN()  # type: ignore[assignment]

    class _MissingF:
        def __getattr__(self, name: str) -> None:  # pragma: no cover
            raise ModuleNotFoundError("torch is required to use GNNEncoder")

    F = _MissingF()  # type: ignore[assignment]


class GNNEncoder(nn.Module):
    """A simple Graph Neural Network with configurable update rule.

    The encoder supports three types of message passing:
        - "mpnn": A custom message‑passing network where messages from
          neighbours are linearly transformed then added to the current node
          embedding.
        - "gcn": A Graph Convolution Network (GCN) that uses symmetric
          normalisation of the adjacency matrix (D^(-1/2) A D^(-1/2)).
        - "gat": A single‑head Graph Attention Network (GAT) that learns
          attention coefficients between neighbouring nodes and performs
          weighted aggregation.

    Args:
        input_dim: Dimension of input node features.
        hidden_dim: Size of the hidden and output embeddings.
        num_layers: Number of message passing layers.
        gnn_type: Type of GNN ("mpnn" or "gcn").
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 3,
        gnn_type: str = "mpnn",
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.gnn_type = gnn_type
        self.input_lin = nn.Linear(input_dim, hidden_dim)
        if gnn_type == "mpnn":
            # Separate message and update transformations for MPNN
            self.message_lin = nn.Linear(hidden_dim, hidden_dim)
            self.update_lin = nn.Linear(hidden_dim, hidden_dim)
        elif gnn_type == "gcn":
            # In GCN we apply the same weight after normalised adjacency
            self.gcn_lin = nn.Linear(hidden_dim, hidden_dim)
        elif gnn_type == "gat":
            # Graph Attention Network (GAT) parameters. We implement a simple
            # single‑head GAT. Attention coefficients are computed using two
            # linear projections on the transformed features.
            self.gat_lin = nn.Linear(input_dim, hidden_dim)
            # Learnable attention weights: one for the source node and one for the destination
            self.att_src = nn.Linear(hidden_dim, 1, bias=False)
            self.att_dst = nn.Linear(hidden_dim, 1, bias=False)
        else:
            raise ValueError(f"Unknown gnn_type: {gnn_type}")

    @staticmethod
    def _coo_from_dense(adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert a dense (or torch.sparse) adjacency to ``(edge_index, weight)``.

        ``edge_index`` follows the PyTorch Geometric convention: row 0 holds the
        source (neighbour) node, row 1 the destination (aggregating) node. A
        dense ``adj[i, j]`` contributes to output row ``i`` under
        ``adj @ h``, so ``i`` is the destination and ``j`` the source.
        """
        if adj.is_sparse:
            adj = adj.coalesce()
            ij = adj.indices()
            return torch.stack((ij[1], ij[0])), adj.values()
        ij = adj.nonzero(as_tuple=True)
        return torch.stack((ij[1], ij[0])), adj[ij]

    def forward(
        self,
        x: torch.Tensor,
        adj: torch.Tensor | None = None,
        *,
        edge_index: torch.Tensor | None = None,
        edge_weight: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute node embeddings.

        Args:
            x: Node feature tensor of shape (N_total, F).
            adj: Block‑diagonal adjacency matrix of shape (N_total, N_total).
                Optional when ``edge_index`` is supplied.
            edge_index: Optional (2, E) tensor in PyTorch Geometric order —
                row 0 source, row 1 destination. Supplying this skips building
                and scanning the dense matrix entirely.
            edge_weight: Optional (E,) bond weights matching ``edge_index``.
                Defaults to ones.

        Returns:
            Node embeddings tensor of shape (N_total, hidden_dim).

        Notes:
            Message passing is computed with scatter/gather over the edge list
            rather than dense matrix products. The dense formulation cost
            O(N^2 * D) per layer for ``mpnn``/``gat`` and O(N^3) for ``gcn``
            (it materialised an N x N degree matrix), on a block-diagonal
            adjacency that is ~0.02% non-zero at batch size 256. Outputs agree
            with the dense formulation to float32 accumulation noise, not
            bitwise, because scatter accumulates in edge order.
        """
        if not torch.is_tensor(x):
            # ``adj`` is optional so that callers can pass ``edge_index``
            # instead, which means ``encoder(graph_obj)`` now binds where it
            # used to fail on a missing argument. Callers such as
            # ``utils.graph_ops._encode_graph_flex`` probe an encoder's calling
            # convention with exactly that call and fall back on TypeError, so
            # raise TypeError rather than failing deeper with AttributeError.
            raise TypeError(
                "GNNEncoder.forward expects a node feature tensor as its first "
                f"argument, got {type(x).__name__}; pass the graph's .x and "
                "either adj or edge_index."
            )

        n = x.size(0)
        if edge_index is None:
            if adj is None:
                raise ValueError("GNNEncoder.forward requires either adj or edge_index")
            edge_index, w = self._coo_from_dense(adj)
            if edge_weight is not None:
                w = edge_weight
        else:
            w = (
                edge_weight
                if edge_weight is not None
                else x.new_ones(edge_index.size(1))
            )
        src, dst = edge_index[0], edge_index[1]
        w = w.to(dtype=x.dtype)

        def _aggregate(values: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
            """Sum ``weights[e] * values[src[e]]`` into row ``dst[e]``."""
            msg = values.index_select(0, src) * weights.unsqueeze(1)
            out = values.new_zeros((n, values.size(1)))
            return out.index_add_(0, dst, msg)

        if self.gnn_type == "mpnn":
            h = F.relu(self.input_lin(x))
            for _ in range(self.num_layers):
                m = self.message_lin(_aggregate(h, w))
                h = F.relu(self.update_lin(h) + m)
            return h

        if self.gnn_type == "gcn":
            h = F.relu(self.input_lin(x))
            # Symmetric normalisation D^{-1/2} A D^{-1/2}, applied per edge.
            # deg mirrors the dense ``adj.sum(dim=1)`` (a row sum, i.e. grouped
            # by destination). The epsilon keeps isolated nodes finite; they
            # have no incident edges, so they still aggregate to zero.
            deg = w.new_zeros(n).index_add_(0, dst, w)
            deg_inv_sqrt = torch.pow(deg + 1e-8, -0.5)
            w_norm = deg_inv_sqrt.index_select(0, dst) * w * deg_inv_sqrt.index_select(
                0, src
            )
            for _ in range(self.num_layers):
                h = F.relu(self.gcn_lin(_aggregate(h, w_norm)))
            return h

        # gat
        # The dense path masked non-edges with -9e15 before a row-wise softmax.
        # exp(-9e15 - max) underflows to exactly 0 in float32, so the dense
        # denominator equals a neighbours-only denominator and the segment
        # softmax below is the same function. Isolated nodes received a uniform
        # row that was then multiplied by an all-zero adjacency row, giving 0;
        # here nothing scatters into them, which also gives 0.
        positive = w > 0
        if not bool(positive.all()):
            src = src[positive]
            dst = dst[positive]
            w = w[positive]
        h = F.relu(self.gat_lin(x))
        for _ in range(self.num_layers):
            # Applied as an elementwise multiply and a row-sum rather than as
            # self.att_src(h). A Linear with out_features=1 is a GEMV: with a
            # single output column the only way to use more than one thread is
            # to split the reduction over the 256 input features and add the
            # partial sums, and how many partials there are depends on the
            # thread count. float32 addition is not associative, so the score
            # -- and through exp() the whole layer -- moved between runs
            # whenever the effective OpenMP thread count changed. Width-256
            # layers are GEMMs, parallelised over output columns with each dot
            # product's reduction kept serial, which is why no other layer was
            # affected. A row-sum reduces along each row independently and
            # parallelises over rows, so no reduction is ever split.
            # Measured thread-count dependence: 8.5e-08 relative before, 0
            # after. See docs/hot_path_optimisation.md.
            a_src = (h * self.att_src.weight.view(-1)).sum(-1)
            a_dst = (h * self.att_dst.weight.view(-1)).sum(-1)
            # e_ij = LeakyReLU(att_src(h)_i + att_dst(h)_j), i = destination
            e = F.leaky_relu(
                a_src.index_select(0, dst) + a_dst.index_select(0, src),
                negative_slope=0.2,
            )
            e_max = e.new_zeros(n).scatter_reduce_(
                0, dst, e, reduce="amax", include_self=False
            )
            e_exp = torch.exp(e - e_max.index_select(0, dst))
            denom = e_exp.new_zeros(n).index_add_(0, dst, e_exp)
            alpha = e_exp / denom.index_select(0, dst)
            h = F.relu(_aggregate(h, alpha * w))
        return h
