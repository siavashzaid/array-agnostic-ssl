import pytest
import torch
from torch_geometric.data import Batch, Data

from ssc.models.mpnn_transformer import MPNNTransformerModel

NODE_IN_DIM = 6
EDGE_IN_DIM = 6


# --- Utility function to build a small random fully connected graph (no self loops) --- #
def random_graph(num_nodes, generator):
    src, dst = torch.meshgrid(torch.arange(num_nodes), torch.arange(num_nodes), indexing="ij")
    mask = src != dst
    edge_index = torch.stack([src[mask], dst[mask]])  # [2, E]
    x = torch.randn(num_nodes, NODE_IN_DIM, generator=generator)
    edge_attr = torch.randn(edge_index.size(1), EDGE_IN_DIM, generator=generator)
    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


# --- Utility function to relabel the nodes of a graph --- #
def permute_graph(data, perm):
    """
    perm[i] = j: new node i is old node j.
    Edges keep their attributes, so only the node indices in edge_index are relabeled.
    """
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.numel())  # old node j -> new index inv_perm[j]
    return Data(x=data.x[perm], edge_index=inv_perm[data.edge_index], edge_attr=data.edge_attr)


# --- Utility function to build a small model in eval mode (dropout off) --- #
def small_model(pooling_strategy):
    torch.manual_seed(0)
    model = MPNNTransformerModel(
        node_in_dim=NODE_IN_DIM,
        edge_in_dim=EDGE_IN_DIM,
        mpnn_hidden_dim=16,
        token_dim=16,
        mpnn_num_layers=2,
        attn_num_heads=2,
        attn_num_layers=2,
        head_mlp_hidden_dim=32,
        pooling_strategy=pooling_strategy,
    )
    return model.eval()


@pytest.mark.parametrize("pooling_strategy", ["mean_pooling", "cls_token"])
def test_prediction_is_invariant_to_microphone_order(pooling_strategy):
    generator = torch.Generator().manual_seed(0)
    model = small_model(pooling_strategy)
    data = random_graph(num_nodes=12, generator=generator)

    with torch.no_grad():
        loc, strength = model.forward_from_data(data)
        for _ in range(3):
            perm = torch.randperm(data.num_nodes, generator=generator)
            loc_perm, strength_perm = model.forward_from_data(permute_graph(data, perm))

            # --- floating point sums run in a different order, so allow a small tolerance ---
            assert torch.allclose(loc, loc_perm, atol=1e-5)
            assert torch.allclose(strength, strength_perm, atol=1e-5)


@pytest.mark.parametrize(
    "pooling_strategy",
    [
        pytest.param(
            "mean_pooling",
            marks=pytest.mark.xfail(strict=True, reason="mean pooling also averages over padded tokens"),
        ),
        "cls_token",
    ],
)
def test_batched_prediction_matches_single_graph(pooling_strategy):
    generator = torch.Generator().manual_seed(1)
    model = small_model(pooling_strategy)
    graphs = [random_graph(num_nodes=n, generator=generator) for n in (8, 12)]

    with torch.no_grad():
        loc_batch, strength_batch = model.forward_from_data(Batch.from_data_list(graphs))
        for i, graph in enumerate(graphs):
            loc, strength = model.forward_from_data(graph)
            assert torch.allclose(loc_batch[i], loc, atol=1e-5)
            assert torch.allclose(strength_batch[i], strength, atol=1e-5)
