"""
Standard PyG message-passing layers wrapped with the encoder layer interface.

These wrappers let generic GNN backbones (graph transformer, GraphGPS) be used
as drop-in encoder layers, to test the GUIDED initialization on architectures
other than HetGAT. They follow the same conventions as
``BaseDependentAttentionLayer``:

- constructor signature ``(input_dim, hidden_dim, num_heads, edge_embedding_dim=None)``;
- ``forward(x, data, edge_type)`` reading connectivity from ``data[edge_type]``;
- pre-layer normalization and a residual connection (``x + update``);
- messages are aggregated at the edge *origin* from its destinations, matching
  the aggregation direction of the HetGAT attention layers.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import GPSConv, ResGatedGraphConv, TransformerConv

from ml_static.models.components.mlp import MLP
from ml_static.utils.validation import validate_edge_attribute

# number of physical edge features (scaled capacity, free-flow time)
# TODO: make edge_dim configurable (same limitation as RealAdaptiveWeights)
REAL_EDGE_DIM = 2


class _ResidualGraphLayer(nn.Module):
    """Shared pre-norm / residual / output-projection logic."""

    def __init__(self, input_dim: int, hidden_dim: int) -> None:
        super().__init__()
        if input_dim != hidden_dim:
            msg = (
                f"{type(self).__name__} uses a residual connection and requires "
                f"input_dim == hidden_dim, got {input_dim} != {hidden_dim}"
            )
            raise ValueError(msg)

        self.hidden_dim: int = hidden_dim
        self.layer_norm = nn.LayerNorm(input_dim)

        layer1 = nn.Linear(hidden_dim, hidden_dim)
        layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.lin_out = MLP([layer1, layer2], None)

    @staticmethod
    def _origin_aggregation_index(data: HeteroData, edge_type: tuple | str) -> torch.Tensor:
        """Return edge_index flipped so PyG aggregates at the edge origin."""
        validate_edge_attribute(data, edge_type, "edge_index", expected_ndim=2)
        # PyG (flow="source_to_target") aggregates at edge_index[1];
        # flipping makes the origin node receive messages from its destinations.
        return data[edge_type].edge_index.flip(0)

    def message_passing(
        self, x_norm: torch.Tensor, data: HeteroData, edge_type: tuple | str
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward(
        self, x: torch.Tensor, data: HeteroData, edge_type: tuple | str, **kwargs
    ) -> torch.Tensor:
        """Apply the wrapped convolution with pre-norm and residual connection.

        Args:
            x: Node features ``[num_nodes, input_dim]``.
            data: HeteroData object containing the graph data.
            edge_type: Edge type to propagate over.

        Returns:
            Updated node features ``[num_nodes, hidden_dim]``.
        """
        x_norm = self.layer_norm(x)
        update = self.message_passing(x_norm, data, edge_type)
        return x + self.lin_out(update)


class TransformerConvLayer(_ResidualGraphLayer):
    """Graph transformer layer (Shi et al., 2021) with physical edge features.

    Edge features are added to keys and values, as in PyG ``TransformerConv``
    with ``edge_dim``. Attention heads are concatenated to ``hidden_dim``.
    ``edge_embedding_dim`` is accepted for interface compatibility and ignored.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_heads: int,
        edge_embedding_dim: int | None = None,
    ) -> None:
        super().__init__(input_dim, hidden_dim)
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

        self.conv = TransformerConv(
            input_dim,
            hidden_dim // num_heads,
            heads=num_heads,
            concat=True,
            edge_dim=REAL_EDGE_DIM,
            root_weight=True,
        )

    def message_passing(
        self, x_norm: torch.Tensor, data: HeteroData, edge_type: tuple | str
    ) -> torch.Tensor:
        edge_index = self._origin_aggregation_index(data, edge_type)
        validate_edge_attribute(data, edge_type, "edge_features", expected_ndim=2)
        edge_features = data[edge_type].edge_features
        return self.conv(x_norm, edge_index, edge_attr=edge_features)


class RWSEEncodingLayer(nn.Module):
    """Adds the random-walk structural encoding to the node features (GraphGPS input PE).

    GraphGPS encodes RWSE with BatchNorm + Linear and concatenates it to the node
    embedding; here the encoded RWSE is added instead (same as a linear layer on the
    concatenation). Reads ``data['nodes'].rwse`` (builder ``nodes_add_rwse``).
    ``num_heads`` and ``edge_embedding_dim`` are accepted for interface compatibility.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_heads: int = 1,
        edge_embedding_dim: int | None = None,
    ) -> None:
        super().__init__()
        if input_dim != hidden_dim:
            raise ValueError("RWSEEncodingLayer requires input_dim == hidden_dim")
        from ml_static.transforms.builders import RWSE_STEPS

        self.norm = nn.BatchNorm1d(RWSE_STEPS)
        self.lin = nn.Linear(RWSE_STEPS, hidden_dim)

    def forward(
        self, x: torch.Tensor, data: HeteroData, edge_type: tuple | str, **kwargs
    ) -> torch.Tensor:
        rwse = getattr(data["nodes"], "rwse", None)
        if rwse is None:
            raise ValueError("RWSEEncodingLayer needs data['nodes'].rwse (builder nodes_add_rwse)")
        return x + self.lin(self.norm(rwse))


class GPSLayer(nn.Module):
    """GraphGPS layer (Rampasek et al., 2022): local MPNN + global attention + MLP.

    Uses PyG ``GPSConv``: h = MPNN(x) + MHA(x) over all nodes of each graph, with
    residuals, BatchNorm and a 2-layer MLP. The local MPNN is a gated graph convolution
    (``ResGatedGraphConv``, Bresson & Laurent 2017) with the physical link features in
    the gates, the PyG counterpart of the GatedGCN used by GraphGPS and by Lassen et al.
    (2025) for traffic assignment. Unlike GraphGPS's GatedGCN it does not update the
    link features layer by layer. Messages are aggregated at the edge origin, as in the
    other encoder layers.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        num_heads: int,
        edge_embedding_dim: int | None = None,
    ) -> None:
        super().__init__()
        if input_dim != hidden_dim:
            raise ValueError("GPSLayer requires input_dim == hidden_dim")
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")

        local = ResGatedGraphConv(hidden_dim, hidden_dim, edge_dim=REAL_EDGE_DIM)
        self.conv = GPSConv(hidden_dim, local, heads=num_heads, dropout=0.0, norm="batch_norm")

    def forward(
        self, x: torch.Tensor, data: HeteroData, edge_type: tuple | str, **kwargs
    ) -> torch.Tensor:
        edge_index = _ResidualGraphLayer._origin_aggregation_index(data, edge_type)
        validate_edge_attribute(data, edge_type, "edge_features", expected_ndim=2)
        edge_attr = data[edge_type].edge_features
        batch = getattr(data["nodes"], "batch", None)
        return self.conv(x, edge_index, batch=batch, edge_attr=edge_attr)
