import torch
from torch import nn
from torch.nn import functional as F

from config import ModelConfig


def apply_rope(x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of head coordinates; x has shape [B, H, S, head_dim]."""
    head_dim = x.shape[-1]
    frequencies = 10000.0 ** (
        -torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / head_dim
    )
    angles = positions.to(device=x.device, dtype=torch.float32)[:, None] * frequencies
    cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Attention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.head_dim = config.d_model // config.n_heads
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)

    def forward(self, x, positions=None):
        batch, sequence, _ = x.shape
        if positions is None:
            positions = torch.arange(sequence, device=x.device)
        q = self.q_proj(x).view(batch, sequence, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, sequence, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, sequence, self.n_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, positions), apply_rope(k, positions)
        context = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        context = context.transpose(1, 2).contiguous().view(batch, sequence, -1)
        return self.out_proj(context)


class Block(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.d_model)
        self.attn = Attention(config)
        self.norm2 = nn.LayerNorm(config.d_model)
        self.mlp = FeedForward(config)

    def forward(self, x, positions):
        x = x + self.attn(self.norm1(x), positions)
        return x + self.mlp(self.norm2(x))


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        self.norm = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

    def forward(self, tokens, positions=None):
        if tokens.ndim != 2:
            raise ValueError("tokens must have shape [batch, sequence].")
        if tokens.shape[1] > self.config.max_seq_len:
            raise ValueError("The sequence exceeds max_seq_len.")
        if positions is None:
            positions = torch.arange(tokens.shape[1], device=tokens.device)
        x = self.tok_embeddings(tokens)
        for block in self.blocks:
            x = block(x, positions)
        return self.lm_head(self.norm(x))


def make_batch(config, batch_size, seq_len, *, step=0, device="cpu"):
    """Generate one logical batch; shift targets before any sequence sharding."""
    if batch_size <= 0 or not 0 < seq_len <= config.max_seq_len:
        raise ValueError("Use a positive batch size and a sequence within max_seq_len.")
    generator = torch.Generator(device="cpu").manual_seed(1729 + step)
    sequence = torch.randint(config.vocab_size, (batch_size, seq_len + 1), generator=generator)
    tokens = sequence[:, :-1].contiguous().to(device)
    targets = sequence[:, 1:].contiguous().to(device)
    return tokens, targets
