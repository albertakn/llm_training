import copy

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel
from torch.distributed.tensor.debug import CommDebugMode

from _checks import assert_close, assert_gradient_close, assert_parameters_match
from config import ModelConfig
from model import Attention, Transformer, make_batch
from train import train_step
from ulysses import UlyssesAttention, heads_to_sequence, sequence_to_heads, split_sequence


pytestmark = [pytest.mark.distributed, pytest.mark.bonus]


def test_sequence_head_exchange_layout_and_backward(mesh):
    rank = dist.get_rank()
    full = torch.arange(2 * 8 * 4 * 2, device=mesh.device_type, dtype=torch.float32).reshape(2, 8, 4, 2)
    local = full[:, rank * 4:(rank + 1) * 4].clone().requires_grad_(True)
    with CommDebugMode() as communication:
        heads = sequence_to_heads(local, mesh)
        restored = heads_to_sequence(heads, mesh)
    if mesh.device_type == "cuda":
        # Gloo may implement DTensor's exchange using an all-gather fallback.
        gathers = {str(op): count for op, count in communication.get_comm_counts().items()
                   if "all_gather" in str(op) and count}
        assert not gathers, f"Ulysses must exchange shards, not gather all heads: {gathers}"
    assert heads.shape == (2, 8, 2, 2)
    torch.testing.assert_close(heads, full[:, :, rank * 2:(rank + 1) * 2])
    torch.testing.assert_close(restored, local)
    heads.square().sum().backward()
    torch.testing.assert_close(local.grad, 2 * local.detach())


def test_split_preserves_positions_and_next_token_targets(mesh):
    config = ModelConfig()
    tokens, targets = make_batch(config, 2, 12, device=mesh.device_type)
    local_tokens, local_targets, positions = split_sequence(tokens, targets, mesh)
    begin = dist.get_rank() * 6
    torch.testing.assert_close(local_tokens, tokens[:, begin:begin + 6])
    torch.testing.assert_close(local_targets, targets[:, begin:begin + 6])
    torch.testing.assert_close(positions, torch.arange(begin, begin + 6, device=mesh.device_type))
    if dist.get_rank() == 0:
        torch.testing.assert_close(local_targets[:, -1], tokens[:, 6])


def test_ulysses_attention_gradients_and_causal_dependencies(mesh):
    torch.manual_seed(97)
    config = ModelConfig()
    reference = Attention(config).to(mesh.device_type)
    model = UlyssesAttention(copy.deepcopy(reference), mesh)
    rank = dist.get_rank()
    shard = slice(rank * 6, (rank + 1) * 6)
    positions = torch.arange(12, device=mesh.device_type)
    x = torch.randn(2, 12, config.d_model, device=mesh.device_type, requires_grad=True)
    local_x = x.detach()[:, shard].clone().requires_grad_(True)
    expected = reference(x, positions)
    actual = model(local_x, positions[shard])
    assert_close(actual, expected[:, shard])
    expected.square().mean().backward()
    (actual.square().sum() / expected.numel()).backward()
    assert_gradient_close(local_x.grad, x.grad[:, shard])
    for parameter in model.parameters():
        assert parameter.grad is not None
        dist.all_reduce(parameter.grad)
    assert_parameters_match(model, reference, gradients=True)

    with torch.no_grad():
        earlier = x.detach().clone()
        earlier[:, 0] += torch.randn_like(earlier[:, 0])
        changed = model(earlier[:, shard], positions[shard])
        assert_close(changed, reference(earlier, positions)[:, shard])
        if rank == 1:
            assert not torch.allclose(changed, actual), "Later queries must see keys/values on rank 0."
        future = x.detach().clone()
        future[:, -1] += torch.randn_like(future[:, -1])
        changed = model(future[:, shard], positions[shard])
        unchanged_tokens = 6 if rank == 0 else 5
        assert_close(changed[:, :unchanged_tokens], actual[:, :unchanged_tokens])


def test_ulysses_training_matches_full_sequence(mesh):
    torch.manual_seed(101)
    config = ModelConfig()
    reference = Transformer(config).to(mesh.device_type)
    model = copy.deepcopy(reference)
    for block in model.blocks:
        block.attn = UlyssesAttention(block.attn, mesh)
    device_ids = [torch.cuda.current_device()] if mesh.device_type == "cuda" else None
    model = DistributedDataParallel(model, device_ids=device_ids)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.03, momentum=0.9)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.03, momentum=0.9)
    for step in range(3):
        tokens, targets = make_batch(config, 4, 12, step=step, device=mesh.device_type)
        reference_optimizer.zero_grad(set_to_none=True)
        expected = F.cross_entropy(reference(tokens).flatten(0, 1), targets.flatten())
        expected.backward()
        reference_optimizer.step()
        actual = train_step(
            model, optimizer, tokens, targets, mode="ulysses", mesh=mesh, accumulation_steps=2,
        )
        assert_close(actual, expected)
        assert_parameters_match(model.module, reference)
