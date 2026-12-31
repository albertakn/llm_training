"""
Служебный код к Part 2 семинара: обучаем dense-LM (~124M, GPT-2 small) на разных миксах доменов
при одинаковом бюджете токенов и собираем таблицу (доли доменов -> val-лосс на каждом домене),
которую потом фитит Data Mixing Law.

Содержимое:
  - GPTConfig, GPT        — dense-модель (по умолчанию 12 слоёв, d=768, ctx=512, tied embeddings, ~124M)
  - DEFAULT_DOMAINS       — 4 домена: web (C4), wiki (Wikipedia), code (Python), math (OpenWebMath)
  - DEFAULT_MIXES         — 8 миксов (равномерный, по одному доминирующему домену, три "парных")
  - prepare_domains       — стримит датасеты, токенизирует GPT-2 BPE, кэширует токены на диск (uint16)
  - train_run             — одно обучение на заданном миксе; возвращает историю и финальные лоссы
  - plot_run / plot_summary / results_to_df — графики и итоговая таблица

Токенизатор: GPT-2 BPE (пакет `tokenizers`), конец документа — <|endoftext|> (id 50256).
Нужны пакеты: torch, numpy, datasets, tokenizers (в Colab всё есть, кроме, возможно, datasets).
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EOS_ID = 50256


# ----------------------------------------------------------------------------
# Модель: GPT-2 small-подобная dense-LM
# ----------------------------------------------------------------------------
@dataclass
class GPTConfig:
    vocab_size: int = 50304   # 50257 BPE-токенов, дополнено до кратного 64 (быстрее матмул)
    ctx: int = 512
    n_layer: int = 12
    n_head: int = 12
    d_model: int = 768        # 12 слоёв x d=768 => ~124M параметров (с tied embeddings)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, S, D = x.shape
        q, k, v = self.qkv(x).view(B, S, 3, self.n_head, D // self.n_head).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).reshape(B, S, D))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.up = nn.Linear(cfg.d_model, 4 * cfg.d_model, bias=False)
        self.down = nn.Linear(4 * cfg.d_model, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.gelu(self.up(x)))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.mlp = MLP(cfg)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    """forward(idx: (B, S) long, targets: (B, S) | None) -> (logits, loss)."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.ctx, cfg.d_model)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok.weight  # weight tying

        self.apply(self._init)
        for name, p in self.named_parameters():  # GPT-2: масштаб residual-проекций
            if name.endswith("proj.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * cfg.n_layer))

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())  # tied-веса считаются один раз

    def forward(self, idx: torch.Tensor, targets: Optional[torch.Tensor] = None):
        S = idx.size(1)
        x = self.tok(idx) + self.pos(torch.arange(S, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss


# ----------------------------------------------------------------------------
# Домены и миксы
# ----------------------------------------------------------------------------
DEFAULT_DOMAINS = {
    "web":  dict(path="allenai/c4",                   name="en",           field="text"),
    "wiki": dict(path="wikimedia/wikipedia",          name="20231101.en",  field="text"),
    "code": dict(path="codeparrot/codeparrot-clean",  name=None,           field="content"),
    "math": dict(path="open-web-math/open-web-math",  name=None,           field="text"),
}

# порядок долей: web, wiki, code, math
DEFAULT_MIXES = [
    dict(web=0.25, wiki=0.25, code=0.25, math=0.25),
    dict(web=0.55, wiki=0.15, code=0.15, math=0.15),
    dict(web=0.15, wiki=0.55, code=0.15, math=0.15),
    dict(web=0.15, wiki=0.15, code=0.55, math=0.15),
    dict(web=0.15, wiki=0.15, code=0.15, math=0.55),
    dict(web=0.40, wiki=0.40, code=0.10, math=0.10),
    dict(web=0.10, wiki=0.10, code=0.40, math=0.40),
    dict(web=0.40, wiki=0.10, code=0.10, math=0.40),
]


def mix_label(mix: dict[str, float]) -> str:
    return " ".join(f"{d}={r:.2f}" for d, r in mix.items())


def required_train_tokens(mixes: list[dict[str, float]], tokens_per_run: int, margin: float = 1.1) -> dict[str, int]:
    """Сколько train-токенов нужно из каждого домена, чтобы самый "тяжёлый" микс не повторял данные."""
    doms = mixes[0].keys()
    return {d: int(max(m[d] for m in mixes) * tokens_per_run * margin) for d in doms}


# ----------------------------------------------------------------------------
# Данные: стрим -> токенизация -> кэш на диск
# ----------------------------------------------------------------------------
def _stream_tokens(spec: dict, n_tokens: int, tokenizer, batch_docs: int = 256) -> np.ndarray:
    from datasets import load_dataset

    ds = load_dataset(spec["path"], spec.get("name"), split="train", streaming=True)
    chunks, total, buf = [], 0, []

    def flush() -> int:
        n = 0
        for enc in tokenizer.encode_batch(buf, add_special_tokens=False):
            arr = np.asarray(enc.ids + [EOS_ID], dtype=np.uint16)
            chunks.append(arr)
            n += len(arr)
        buf.clear()
        return n

    for ex in ds:
        text = ex[spec["field"]]
        if text:
            buf.append(text)
        if len(buf) >= batch_docs:
            total += flush()
            if total >= n_tokens:
                break
    if buf and total < n_tokens:
        total += flush()
    return np.concatenate(chunks)[:n_tokens]


def prepare_domains(specs: dict[str, dict], n_train: dict[str, int], n_val: int = 1_000_000,
                    cache_dir: str = "mix_cache", tokenizer_name: str = "gpt2",
                    verbose: bool = True) -> dict[str, dict[str, np.ndarray]]:
    """Возвращает {domain: {"train": uint16[...], "val": uint16[...]}}.

    train и val — соседние непересекающиеся куски одного стрима (val — хвост). Токены кэшируются
    в `cache_dir/<domain>_<n_total>.npy`, повторный вызов с теми же размерами не качает данные.
    """
    os.makedirs(cache_dir, exist_ok=True)
    tokenizer = None
    out = {}
    for dom, spec in specs.items():
        n_total = n_train[dom] + n_val
        path = os.path.join(cache_dir, f"{dom}_{n_total}.npy")
        if os.path.exists(path):
            arr = np.load(path)
            if verbose:
                print(f"[{dom}] из кэша: {len(arr):,} токенов")
        else:
            if tokenizer is None:
                from tokenizers import Tokenizer

                tokenizer = Tokenizer.from_pretrained(tokenizer_name)
            t0 = time.time()
            arr = _stream_tokens(spec, n_total, tokenizer)
            np.save(path, arr)
            if verbose:
                print(f"[{dom}] скачано и токенизировано: {len(arr):,} токенов за {time.time() - t0:.0f}s")
        assert len(arr) >= n_total, f"{dom}: получили {len(arr)} токенов из {n_total} — датасет закончился?"
        out[dom] = {"train": arr[: n_train[dom]], "val": arr[n_train[dom]: n_total]}
    return out


class MixedSampler:
    """Каждая последовательность батча независимо выбирает домен по долям mix, затем случайное окно из его train."""

    def __init__(self, pools: dict, mix: dict[str, float], ctx: int, seed: int = 0):
        self.doms = [d for d in mix if mix[d] > 0]
        p = np.array([mix[d] for d in self.doms], dtype=np.float64)
        self.p = p / p.sum()
        self.data = {d: pools[d]["train"] for d in self.doms}
        self.ctx = ctx
        self.rng = np.random.default_rng(seed)

    def get(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor]:
        choice = self.rng.choice(len(self.doms), size=batch_size, p=self.p)
        out = np.empty((batch_size, self.ctx + 1), dtype=np.int64)
        for b, c in enumerate(choice):
            arr = self.data[self.doms[c]]
            s = int(self.rng.integers(0, len(arr) - self.ctx - 1))
            out[b] = arr[s: s + self.ctx + 1]
        t = torch.from_numpy(out)
        return t[:, :-1], t[:, 1:]


@torch.no_grad()
def evaluate_domains(model: GPT, pools: dict, ctx: int, n_seqs: int = 64, micro_batch: int = 16,
                     device: str = "cpu", amp: Optional[torch.dtype] = None) -> dict[str, float]:
    """Val-лосс на каждом домене. Окна — первые n_seqs непересекающихся окон val-части, одинаковые для всех запусков."""
    dev_type = "cuda" if device.startswith("cuda") else "cpu"
    was_training = model.training
    model.eval()
    res = {}
    for dom, p in pools.items():
        val = p["val"]
        n = min(n_seqs, (len(val) - 1) // ctx)
        w = np.stack([val[i * ctx: i * ctx + ctx + 1] for i in range(n)]).astype(np.int64)
        total = 0.0
        for i in range(0, n, micro_batch):
            t = torch.from_numpy(w[i: i + micro_batch]).to(device)
            with torch.autocast(device_type=dev_type, dtype=amp, enabled=amp is not None):
                _, loss = model(t[:, :-1], t[:, 1:])
            total += loss.item() * len(t)
        res[dom] = total / n
    model.train(was_training)
    return res


# ----------------------------------------------------------------------------
# Обучение одного запуска
# ----------------------------------------------------------------------------
def _lr_at(step: int, steps: int, lr: float, warmup: int, min_ratio: float = 0.1) -> float:
    if step < warmup:
        return lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, steps - warmup)
    return lr * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))


def train_run(mix: dict[str, float], pools: dict, *, tokens_per_run: int,
              model_cfg: Optional[GPTConfig] = None, batch_size: int = 32, micro_batch: int = 16,
              lr: float = 4e-4, warmup_frac: float = 0.05, weight_decay: float = 0.1,
              eval_every: Optional[int] = None, eval_seqs: int = 64, seed: int = 0,
              device: Optional[str] = None, compile_model: bool = False, verbose: bool = True) -> dict:
    """Обучает GPT с нуля на смеси `mix` ровно `tokens_per_run` токенов (одинаковый бюджет у всех миксов).

    Модель и порядок сэмплирования стартуют с одного seed, поэтому запуски отличаются только долями доменов.
    Возвращает dict: mix, steps, n_params, train_loss[step], eval_steps, val{domain: [..]}, final_val{domain}, time_s.
    """
    cfg = model_cfg or GPTConfig()
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    assert set(mix) == set(pools), f"домены микса {set(mix)} != домены данных {set(pools)}"
    assert abs(sum(mix.values()) - 1) < 1e-6, "доли должны суммироваться в 1"
    assert batch_size % micro_batch == 0
    accum = batch_size // micro_batch

    steps = max(1, tokens_per_run // (batch_size * cfg.ctx))
    eval_every = eval_every or max(1, steps // 10)

    use_cuda = device.startswith("cuda")
    amp = None
    if use_cuda:
        amp = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp == torch.float16))

    torch.manual_seed(seed)
    model = GPT(cfg).to(device)
    n_params = model.num_params()
    fwd = torch.compile(model) if compile_model else model

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), fused=use_cuda,
    )
    sampler = MixedSampler(pools, mix, cfg.ctx, seed=seed)
    warmup = max(1, int(warmup_frac * steps))

    res = dict(mix=dict(mix), steps=steps, n_params=n_params, tokens=steps * batch_size * cfg.ctx,
               train_loss=[], eval_steps=[], val={d: [] for d in pools}, final_val={}, time_s=0.0)
    if verbose:
        print(f"[{mix_label(mix)}] params={n_params / 1e6:.1f}M, steps={steps}, tokens={res['tokens'] / 1e6:.1f}M")

    t0 = time.time()
    model.train()
    for step in range(steps):
        for g in opt.param_groups:
            g["lr"] = _lr_at(step, steps, lr, warmup)

        step_loss = 0.0
        for _ in range(accum):
            x, y = sampler.get(micro_batch)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda" if use_cuda else "cpu", dtype=amp, enabled=amp is not None):
                _, loss = fwd(x, y)
            scaler.scale(loss / accum).backward()
            step_loss += loss.item() / accum

        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        res["train_loss"].append(step_loss)

        if (step + 1) % eval_every == 0 or step + 1 == steps:
            v = evaluate_domains(model, pools, cfg.ctx, eval_seqs, micro_batch, device, amp)
            res["eval_steps"].append(step + 1)
            for d, val in v.items():
                res["val"][d].append(val)
            if verbose:
                print(f"  step {step + 1:5d}/{steps} | train {step_loss:.3f} | val " +
                      " ".join(f"{d}={x:.3f}" for d, x in v.items()))

    res["final_val"] = {d: vals[-1] for d, vals in res["val"].items()}
    res["time_s"] = time.time() - t0
    del model, opt, fwd
    if use_cuda:
        torch.cuda.empty_cache()
    return res


# ----------------------------------------------------------------------------
# Графики и таблица
# ----------------------------------------------------------------------------
def plot_run(res: dict, window: Optional[int] = None) -> None:
    """Два графика одного запуска: train-лосс по шагам (сырой + сглаженный) и val-лосс по доменам."""
    import matplotlib.pyplot as plt

    tl = np.asarray(res["train_loss"])
    window = window or max(1, len(tl) // 25)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))

    ax = axes[0]
    ax.plot(tl, alpha=0.3, lw=0.8, label="train (сырой)")
    if window > 1 and len(tl) >= window:
        sm = np.convolve(tl, np.ones(window) / window, mode="valid")
        ax.plot(np.arange(window - 1, len(tl)), sm, lw=1.8, label=f"скользящее среднее ({window})")
    ax.set_xlabel("шаг")
    ax.set_ylabel("train CE (nats/token)")
    ax.set_title("train loss")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    for d, vals in res["val"].items():
        ax.plot(res["eval_steps"], vals, marker="o", ms=3, label=f"{d} (r={res['mix'][d]:.2f})")
    ax.set_xlabel("шаг")
    ax.set_ylabel("val CE")
    ax.set_title("val loss по доменам")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle(f"{mix_label(res['mix'])}   |   {res['n_params'] / 1e6:.0f}M params, "
                 f"{res['tokens'] / 1e6:.0f}M tokens, {res['time_s'] / 60:.1f} min", fontsize=10)
    fig.tight_layout()
    plt.show()


def results_to_df(results: list[dict]):
    """Таблица в формате, который читает фит закона: r_<domain>, loss_<domain>."""
    import pandas as pd

    doms = list(results[0]["mix"])
    rows = []
    for r in results:
        row = {f"r_{d}": r["mix"][d] for d in doms}
        row.update({f"loss_{d}": r["final_val"][d] for d in doms})
        rows.append(row)
    return pd.DataFrame(rows)


def plot_summary(results: list[dict]) -> None:
    """Финальные val-лоссы всех запусков: группы по домену, столбцы — миксы."""
    import matplotlib.pyplot as plt

    doms = list(results[0]["mix"])
    n = len(results)
    width = 0.8 / n
    fig, ax = plt.subplots(figsize=(1.6 * len(doms) + 0.45 * n, 4))
    for k, r in enumerate(results):
        vals = [r["final_val"][d] for d in doms]
        ax.bar(np.arange(len(doms)) + k * width, vals, width, label=f"#{k}: {mix_label(r['mix'])}")
    ax.set_xticks(np.arange(len(doms)) + 0.4 - width / 2, [f"loss {d}" for d in doms])
    ax.set_ylabel("final val CE")
    ax.grid(alpha=0.3, axis="y")
    ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    plt.show()
