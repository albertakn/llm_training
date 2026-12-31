import copy

import pytest
import torch
from torch.distributed.tensor import DTensor, Replicate, Shard

from _checks import assert_close, assert_gradient_close, assert_parameters_match, assert_weight_shard
from config import ModelConfig
from model import FeedForward
from parallel import DTensorMLP


pytestmark = pytest.mark.distributed


@pytest.mark.parametrize("width,hidden,sequence", [(32, 96, 8), (64, 128, 12)])
def test_mlp_outputs_gradients_and_update(mesh, width, hidden, sequence):
    torch.manual_seed(31)
    config = ModelConfig(d_model=width, d_ff=hidden)
    initial = FeedForward(config).to(mesh.device_type)
    for placement in (Replicate(), Shard(1)):
        reference = copy.deepcopy(initial)
        model = DTensorMLP(copy.deepcopy(initial), mesh, output_layout=placement)
        for name in ("gate_proj", "up_proj"):
            assert_weight_shard(getattr(model, name).weight, 0)
        assert_weight_shard(model.down_proj.weight, 1)

        x = torch.randn(2, sequence, width, device=mesh.device_type, requires_grad=True)
        local_x = x.detach().clone().requires_grad_(True)
        distributed_x = DTensor.from_local(local_x, mesh, (Replicate(),))
        expected = reference(x)
        actual = model(distributed_x)
        assert isinstance(actual, DTensor)
        assert actual.placements == (placement,)
        assert_close(actual, expected)
        (actual.full_tensor().square().sum() / 2).backward()
        (expected.square().sum() / 2).backward()
        assert_gradient_close(local_x.grad, x.grad)
        assert_parameters_match(model, reference, gradients=True)
        torch.optim.SGD(model.parameters(), lr=0.1).step()
        torch.optim.SGD(reference.parameters(), lr=0.1).step()
        assert_parameters_match(model, reference)
