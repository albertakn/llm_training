"""Bonus workspace: sequence-parallel attention and full-model training."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.distributed.tensor import DTensor, Shard

from model import apply_rope


def sequence_to_heads(x, mesh):
    """[B, S/2, H, Dh] -> [B, S, H/2, Dh], including a correct backward.

    Return a regular local Tensor. Use DTensor.from_local and redistribute,
    or a differentiable all-to-all. Never replicate [B, S, H, Dh] on a rank.
    """
    raise NotImplementedError("Bonus A: redistribute sequence shards into head shards")


def heads_to_sequence(x, mesh):
    """Inverse redistribution: [B, S, H/2, Dh] -> [B, S/2, H, Dh]."""
    raise NotImplementedError("Bonus A: redistribute head shards into sequence shards")


class UlyssesAttention(nn.Module):
    """Replace an Attention module while preserving its weights and names."""

    def __init__(self, attention, mesh):
        super().__init__()
        self.mesh = mesh
        self.n_heads = attention.n_heads
        self.head_dim = attention.head_dim
        self.q_proj = attention.q_proj
        self.k_proj = attention.k_proj
        self.v_proj = attention.v_proj
        self.out_proj = attention.out_proj

    def forward(self, x, positions=None):
        # Bonus A: project local tokens, apply RoPE at GLOBAL positions,
        # redistribute Q/K/V, run causal SDPA, redistribute back, project output.
        raise NotImplementedError("Bonus A: implement Ulysses attention")


def split_sequence(tokens, targets, mesh):
    """Return this rank's tokens, targets and global 1-D positions.

    Inputs contain the SAME complete batch on both ranks. Targets have already
    been shifted globally by make_batch; do not shift them again. Use equal,
    contiguous sequence shards. The returned positions have shape [S/2].
    """
    raise NotImplementedError("Bonus B: split the sequence without losing boundary targets")
