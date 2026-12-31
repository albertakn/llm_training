import copy

import pytest
import torch
import torch.nn.functional as F
from torch.distributed.tensor import DTensor, Shard, distribute_tensor
from torch.distributed.tensor.debug import CommDebugMode

from _checks import assert_close, assert_gradient_close, assert_parameters_match, assert_weight_shard
from config import ModelConfig
from model import Transformer, make_batch
from parallel import backward_loss, parallelize_transformer


pytestmark = pytest.mark.distributed


@pytest.mark.parametrize("vocab,logit_scale", [(32, 1.0), (96, 80.0)])
def test_sharded_cross_entropy_value_gradient_and_communication(mesh, vocab, logit_scale):
    torch.manual_seed(67)
    logits = (torch.randn(2, 8, vocab, device=mesh.device_type) * logit_scale).requires_grad_()
    targets = torch.arange(16, device=mesh.device_type).reshape(2, 8) * (vocab // 16)
    sharded = distribute_tensor(logits.detach().clone().requires_grad_(True), mesh, (Shard(2),))
    expected = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
    (expected * 0.37).backward()
    with CommDebugMode() as communication:
        actual = backward_loss(sharded, targets, parallel_loss=True, scale=0.37)
    assert isinstance(actual, torch.Tensor) and actual.ndim == 0
    assert not actual.requires_grad
    assert_close(actual, expected)
    assert_gradient_close(sharded.grad, logits.grad)
    gathers = {str(op): count for op, count in communication.get_comm_counts().items()
               if "all_gather" in str(op) and count}
    assert not gathers, f"Loss parallel must not gather full-vocabulary logits: {gathers}"


def test_model_head_keeps_vocabulary_sharded(mesh):
    torch.manual_seed(71)
    config = ModelConfig()
    reference = Transformer(config).to(mesh.device_type)
    model = parallelize_transformer(
        copy.deepcopy(reference), mesh, sequence_parallel=True, parallel_loss=True
    )
    tokens, targets = make_batch(config, 2, 12, device=mesh.device_type)
    logits = model(tokens)
    assert isinstance(logits, DTensor)
    assert len(logits.placements) == 1
    assert logits.placements[0].is_shard(2) or logits.placements[0].is_shard(-1)
    assert logits.shape == (2, 12, config.vocab_size)
    assert logits.to_local().shape == (2, 12, config.vocab_size // 2)
    assert_weight_shard(model.lm_head.weight, 0)
    actual = backward_loss(logits, targets, parallel_loss=True)
    expected = F.cross_entropy(reference(tokens).flatten(0, 1), targets.flatten())
    expected.backward()
    assert_close(actual, expected)
    assert_parameters_match(model, reference, gradients=True)
