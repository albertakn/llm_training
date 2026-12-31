"""
Служебный код к семинару (Seminar_1.ipynb, Part 1).

Здесь всё, что НЕ нужно писать на семинаре:
  - NanoConfig        — гиперпараметры (одинаковые для dense и MoE моделей)
  - DenseFFN          — обычный FFN (baseline)
  - NanoLLM           — мини-LLM (pre-LN трансформер); FFN подставляется через `ffn_fn`
  - load_text_chunk, ByteData, evaluate — реальный текст (WikiText / C4), byte-level
  - count_params, plot_losses

Идея: NanoLLM(cfg) -> dense-модель, NanoLLM(cfg, ffn_fn=lambda: MoELayer(...)) -> MoE-модель.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------
# Конфиг
# ----------------------------------------------------------------------------
@dataclass
class NanoConfig:
    # --- данные (byte-level: токен = байт UTF-8, словарь 256) ---
    vocab_size: int = 256
    seq_len: int = 128       # длина контекста

    # --- модель ---
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4

    # --- MoE ---
    n_experts: int = 8
    d_expert: int = 64       # hidden-размер ОДНОГО эксперта
    top_k: int = 2

    @property
    def d_ff_dense(self) -> int:
        """Hidden dense-FFN, подобранный так, чтобы общее число параметров FFN
        совпадало с MoE (n_experts * d_expert). Роутер добавляет ~1% сверху."""
        return self.n_experts * self.d_expert


# ----------------------------------------------------------------------------
# Модель
# ----------------------------------------------------------------------------
class DenseFFN(nn.Module):
    """Обычный FFN: Linear -> GELU -> Linear. (B, S, D) -> (B, S, D)."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.up = nn.Linear(d_model, d_ff, bias=False)
        self.down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.up(x)))


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        q, k, v = self.qkv(x).view(B, S, 3, self.n_heads, D // self.n_heads).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, S, D))


class Block(nn.Module):
    """Pre-LN блок: x + Attn(LN(x)); x + FFN(LN(x)). `ffn` — любой модуль (B,S,D)->(B,S,D)."""

    def __init__(self, cfg: NanoConfig, ffn: nn.Module):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads)
        self.ffn = ffn

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class NanoLLM(nn.Module):
    """Мини-LLM. forward(idx: (B, S) long) -> logits: (B, S, vocab_size).

    ffn_fn: фабрика FFN-модуля, вызывается по разу на каждый слой.
            None -> DenseFFN(d_model, cfg.d_ff_dense).
    """

    def __init__(self, cfg: NanoConfig, ffn_fn: Optional[Callable[[], nn.Module]] = None):
        super().__init__()
        self.cfg = cfg
        if ffn_fn is None:
            ffn_fn = lambda: DenseFFN(cfg.d_model, cfg.d_ff_dense)  # noqa: E731
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.seq_len, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg, ffn_fn()) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        S = idx.size(1)
        x = self.tok(idx) + self.pos(torch.arange(S, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


# ----------------------------------------------------------------------------
# Данные
# ----------------------------------------------------------------------------
def load_text_chunk(source: str = "wikitext", n_chars: int = 8_000_000) -> str:
    """Кусок реального текста. Нужен пакет `datasets` (в Colab есть, иначе `pip install datasets`).

    source:
      "wikitext" — WikiText-2 (raw), train, ~11M символов целиком
      "c4"       — allenai/c4 (en), берём первые документы из стрима, пока не наберём n_chars
    """
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError("нужен пакет datasets: pip install datasets") from e

    if source == "wikitext":
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        return "".join(ds["text"])[:n_chars]
    if source == "c4":
        ds = load_dataset("allenai/c4", "en", split="train", streaming=True)
        parts, total = [], 0
        for ex in ds:
            parts.append(ex["text"])
            total += len(ex["text"])
            if total >= n_chars:
                break
        return "\n".join(parts)[:n_chars]
    raise ValueError(f"unknown source: {source!r} (wikitext | c4)")


class ByteData:
    """Byte-level LM-данные: токен = байт UTF-8 (словарь 256), токенизатор не нужен.

    get_batch(split, B, S) -> (x, y): x (B, S) — случайные окна, y — тот же текст, сдвинутый на 1 токен.
    """

    def __init__(self, text: str, val_frac: float = 0.05, device: str = "cpu"):
        import numpy as np

        raw = torch.from_numpy(np.frombuffer(text.encode("utf-8"), dtype=np.uint8).copy()).to(device)
        n_val = int(len(raw) * val_frac)
        self.splits = {"train": raw[:-n_val], "val": raw[-n_val:]}
        self.device = device

    def get_batch(self, split: str, batch_size: int, seq_len: int,
                  generator: Optional[torch.Generator] = None) -> tuple[torch.Tensor, torch.Tensor]:
        data = self.splits[split]
        starts = torch.randint(0, len(data) - seq_len - 1, (batch_size,), generator=generator)
        idx = (starts[:, None] + torch.arange(seq_len + 1)[None]).to(self.device)
        chunk = data[idx].long()
        return chunk[:, :-1], chunk[:, 1:]


@torch.no_grad()
def evaluate(model: nn.Module, data: ByteData, seq_len: int, batch_size: int = 64, n_batches: int = 20) -> float:
    """Средний CE на val. Окна фиксированы (seed), поэтому модели сравнимы между собой."""
    was_training = model.training
    model.eval()
    g = torch.Generator().manual_seed(0)
    total = 0.0
    for _ in range(n_batches):
        x, y = data.get_batch("val", batch_size, seq_len, generator=g)
        logits = model(x)
        total += F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1)).item()
    model.train(was_training)
    return total / n_batches


# ----------------------------------------------------------------------------
# Утилиты
# ----------------------------------------------------------------------------
def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def plot_losses(history: dict[str, list[float]], window: int = 20) -> None:
    """Рисует кривые лосса (со скользящим средним) для всех моделей в history."""
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 4))
    for name, ys in history.items():
        if len(ys) >= window:
            t = torch.tensor(ys)
            smooth = t.unfold(0, window, 1).mean(1)
            plt.plot(range(window - 1, len(ys)), smooth.tolist(), label=name)
        else:
            plt.plot(ys, label=name)
    plt.xlabel("step")
    plt.ylabel("train CE (nats/byte)")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.show()
