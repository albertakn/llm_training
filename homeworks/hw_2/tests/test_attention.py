import copy

import pytest
import torch
from torch.distributed.tensor import DTensor

from _checks import assert_close, assert_gradient_close, assert_parameters_match, assert_weight_shard
from config import ModelConfig
from model import Transformer
from parallel import parallelize_transformer


pytestmark = pytest.mark.distributed


def test_tp_attention_forward_backward_and_shards(mesh):
    torch.manual_seed(43)
    config = ModelConfig(n_layers=1)
    reference = Transformer(config).to(mesh.device_type)
    model = parallelize_transformer(copy.deepcopy(reference), mesh)
    attention = model.blocks[0].attn
    reference_attention = reference.blocks[0].attn
    for name in ("q_proj", "k_proj", "v_proj"):
        assert_weight_shard(getattr(attention, name).weight, 0)
    assert_weight_shard(attention.out_proj.weight, 1)

    x = torch.randn(2, 10, config.d_model, device=mesh.device_type, requires_grad=True)
    local_x = x.detach().clone().requires_grad_(True)
    positions = torch.arange(11, 21, device=mesh.device_type)
    expected = reference_attention(x, positions)
    actual = attention(local_x, positions)
    actual = actual.full_tensor() if isinstance(actual, DTensor) else actual
    assert_close(actual, expected)
    expected.square().mean().backward()
    actual.square().mean().backward()
    assert_gradient_close(local_x.grad, x.grad)
    assert_parameters_match(attention, reference_attention, gradients=True)
