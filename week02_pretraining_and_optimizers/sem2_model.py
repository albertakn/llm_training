"""TinyLM — маленький GPT для семинара 2 (byte-level, pre-LN, learned pos-emb, не tied head).

В attention встроен мониторинг максимального логита q·k/√d (`attn.max_logit`, включается `set_record`),
опциональный QK-Norm (RMSNorm на q и k).
"""

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelCfg:
    vocab: int = 256
    ctx: int = 256
    d_model: int = 256
    n_layer: int = 6
    n_head: int = 4
    qk_norm: bool = False      # RMSNorm на q и k (как у DeepSeek-V4)


class Attention(nn.Module):
    def __init__(self, c: ModelCfg):
        super().__init__()
        self.n_head, self.hd = c.n_head, c.d_model // c.n_head
        self.qkv = nn.Linear(c.d_model, 3 * c.d_model, bias=False)   # строки: [q | k | v]
        self.proj = nn.Linear(c.d_model, c.d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.hd) if c.qk_norm else nn.Identity()
        self.k_norm = nn.RMSNorm(self.hd) if c.qk_norm else nn.Identity()
        self.record, self.max_logit = False, 0.0                      # мониторинг max attention-логита

    def forward(self, x):
        B, S, D = x.shape
        q, k, v = self.qkv(x).view(B, S, 3, self.n_head, self.hd).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.record:
            with torch.no_grad():
                att = (q @ k.transpose(-2, -1)).float() / math.sqrt(self.hd)
                mask = torch.ones(S, S, dtype=torch.bool, device=x.device).tril()
                self.max_logit = att.masked_fill(~mask, float("-inf")).amax().item()
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, S, D))


class Block(nn.Module):
    def __init__(self, c: ModelCfg):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(c.d_model), nn.LayerNorm(c.d_model)
        self.attn = Attention(c)
        self.up = nn.Linear(c.d_model, 4 * c.d_model, bias=False)
        self.down = nn.Linear(4 * c.d_model, c.d_model, bias=False)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.down(F.gelu(self.up(self.ln2(x))))


class TinyLM(nn.Module):
    """Tiny GPT. Параметры: tok, pos (эмбеддинги), blocks.* (2D-матрицы qkv/proj/up/down + нормы), ln_f, head."""

    def __init__(self, c: ModelCfg):
        super().__init__()
        self.cfg = c
        self.tok = nn.Embedding(c.vocab, c.d_model)
        self.pos = nn.Embedding(c.ctx, c.d_model)
        self.blocks = nn.ModuleList([Block(c) for _ in range(c.n_layer)])
        self.ln_f = nn.LayerNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab, bias=False)
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("proj.weight") or n.endswith("down.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx):
        x = self.tok(idx) + self.pos(torch.arange(idx.size(1), device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


def ce(logits, y):
    return F.cross_entropy(logits.view(-1, logits.size(-1)), y.reshape(-1))


def set_record(model, flag):
    for blk in model.blocks:
        blk.attn.record = flag


@torch.no_grad()
def evaluate(model, data, n_batches=8, batch=32):
    """(val-лосс, max |выходной логит|, max attention-логит по всем слоям/головам/батчам). Окна фиксированы."""
    was = [blk.attn.record for blk in model.blocks]
    model.eval()
    set_record(model, True)
    g = torch.Generator().manual_seed(0)
    tot, out_max, attn_max = 0.0, 0.0, 0.0
    for _ in range(n_batches):
        x, y = data.get_batch("val", batch, model.cfg.ctx, g)
        logits = model(x)
        tot += ce(logits, y).item()
        out_max = max(out_max, logits.abs().max().item())
        attn_max = max(attn_max, max(blk.attn.max_logit for blk in model.blocks))
    model.train()
    for blk, w in zip(model.blocks, was):
        blk.attn.record = w
    return tot / n_batches, out_max, attn_max


def param_report(model):
    n_all = sum(p.numel() for p in model.parameters())
    n_blocks = sum(p.numel() for n, p in model.named_parameters() if n.startswith("blocks.") and p.ndim == 2)
    print(f"параметров всего: {n_all:,}, из них 2D-матрицы блоков (кандидаты для Muon): {n_blocks:,}")


@torch.no_grad()
def sample(model, prompt, n=300, temperature=0.8, top_k=40, seed=0):
    """Генерация байт: top-k + температура. Одинаковый seed -> воспроизводимый текст."""
    dev = next(model.parameters()).device
    was = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    ids = list(prompt.encode("utf-8"))
    for _ in range(n):
        x = torch.tensor(ids[-model.cfg.ctx:], device=dev)[None]
        logits = model(x)[0, -1].float() / temperature
        kth = torch.topk(logits, top_k).values[-1]
        logits[logits < kth] = float("-inf")
        ids.append(torch.multinomial(torch.softmax(logits, -1).cpu(), 1, generator=g).item())
    model.train(was)
    return bytes(ids).decode("utf-8", errors="replace")
