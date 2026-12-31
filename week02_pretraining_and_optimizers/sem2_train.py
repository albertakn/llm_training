"""Харнесс семинара 2: одновременное обучение AdamW и Muon, графики, профайлинг.

Muon, split_params, newton_schulz и qk_clip студенты пишут в ноутбуке и передают сюда через `configure(...)`:

    configure(data=data, Muon=Muon, split_params=split_params, newton_schulz=newton_schulz)
    configure(qk_clip=qk_clip)
    configure(variants={"muon_qkv": MuonQKV})        # любые подклассы Muon: имя -> класс

Имя оптимизатора в `run_pair(names=(...))`: "adamw", "muon" или ключ из `variants`.
Параметры эксперимента лежат в словаре BASE; любой из них можно переопределить в вызове: run_pair(lr=1e-2, warmup=0).
"""

import math
import time

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from sem2_data import DEVICE as device
from sem2_model import ModelCfg, TinyLM, ce, evaluate, set_record

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

_ctx = dict(data=None, Muon=None, split_params=None, newton_schulz=None, qk_clip=None, variants={})


def configure(**kw):
    unknown = set(kw) - set(_ctx)
    assert not unknown, f"неизвестные ключи: {unknown}"
    if "variants" in kw:                                   # реестр подклассов Muon накапливается
        _ctx["variants"] = {**_ctx["variants"], **kw.pop("variants")}
    _ctx.update(kw)


def need(key):
    assert _ctx[key] is not None, f"сначала вызовите configure({key}=...)"
    return _ctx[key]


# probe_steps: шаги (с нуля), на которых записываем веса и градиент матриц одного слоя;
# probe_layer: номер слоя (None = средний, n_layer // 2); cfg_kw: аргументы ModelCfg (чтобы уменьшить модель).
BASE = dict(steps=600, batch=32, lr=3e-3, warmup=60, wd=0.1, beta2=0.95, clip=1.0,
            qk_norm=False, qk_clip_tau=None, seed=0,
            probe_steps=(), probe_layer=None, cfg_kw={})

NAMES = {"adamw": "AdamW", "muon": "Muon", "muon_qkv": "Muon (q, k, v раздельно)"}
_PALETTE = ["tab:green", "tab:red", "tab:purple", "tab:brown"]
_COLORS = {"adamw": "tab:blue", "muon": "tab:orange"}


def display_name(name):
    return NAMES.get(name, name)


def color_of(name):
    if name not in _COLORS:
        _COLORS[name] = _PALETTE[len(_COLORS) % len(_PALETTE)]
    return _COLORS[name]


# ----------------------------------------------------------------------------
# Оптимизаторы
# ----------------------------------------------------------------------------
class MultiOpt:
    """Несколько оптимизаторов как один (Muon для матриц + AdamW для остального)."""

    def __init__(self, opts):
        self.opts = opts
        for o in opts:
            for g in o.param_groups:
                g["base_lr"] = g["lr"]

    def zero_grad(self):
        for o in self.opts:
            o.zero_grad(set_to_none=True)

    def step(self):
        for o in self.opts:
            o.step()

    def set_lr(self, factor):
        for o in self.opts:
            for g in o.param_groups:
                g["lr"] = g["base_lr"] * factor

    def state_bytes(self):
        return sum(t.numel() * t.element_size() for o in self.opts for s in o.state.values()
                   for t in s.values() if torch.is_tensor(t))


def adam_groups(params, wd):
    """weight decay только на 2D-тензоры (матрицы, эмбеддинги), не на нормы."""
    params = list(params)
    groups = [{"params": [p for p in params if p.ndim >= 2], "weight_decay": wd},
              {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}]
    return [g for g in groups if g["params"]]


def make_optimizer(name, model, lr, wd, beta2=0.95):
    if name == "adamw":
        return MultiOpt([torch.optim.AdamW(adam_groups(model.parameters(), wd), lr=lr, betas=(0.9, beta2))])
    if name == "muon" or name in _ctx["variants"]:
        cls = _ctx["variants"].get(name) or need("Muon")
        hidden, other = need("split_params")(model)
        return MultiOpt([cls(hidden, lr=lr, weight_decay=wd),
                         torch.optim.AdamW(adam_groups(other, wd), lr=lr, betas=(0.9, beta2))])
    raise ValueError(name)


def lr_factor(step, warmup, steps, min_ratio=0.1):
    """Линейный warmup (если warmup > 0) + cosine до min_ratio от пикового LR."""
    if warmup > 0 and step < warmup:
        return (step + 1) / warmup
    prog = (step - warmup) / max(1, steps - warmup)
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog))


def count_spikes(loss, win=20, factor=1.25):
    """Число "спайков": лосс стал > factor * медианы предыдущих win шагов (подряд идущие считаются за один)."""
    l, n, inside = np.asarray(loss, dtype=float), 0, False
    for t in range(win, len(l)):
        bad = np.isfinite(l[t]) and l[t] > factor * np.nanmedian(l[t - win:t])
        n += int(bad and not inside)
        inside = bad
    return n


def sync():
    if device == "cuda":
        torch.cuda.synchronize()


# ----------------------------------------------------------------------------
# Пробинг: веса и градиент матриц одного слоя вокруг шага оптимизатора
# ----------------------------------------------------------------------------
def _probe_mats(model, layer):
    blk = model.blocks[layer]
    return {"qkv": blk.attn.qkv.weight, "proj": blk.attn.proj.weight, "up": blk.up.weight, "down": blk.down.weight}


def _probe_pre(model, layer):
    """Перед opt.step(): веса и градиент (уже после clip_grad_norm_), копии."""
    return {k: dict(W0=p.detach().clone(), G=p.grad.detach().clone(), p=p) for k, p in _probe_mats(model, layer).items()}


def _probe_post(pre, opt, wd):
    lr = opt.opts[0].param_groups[0]["lr"]               # lr * lr_factor(step)
    return {k: dict(W0=r["W0"].cpu(), G=r["G"].cpu(), W1=r["p"].detach().cpu().clone(), lr=lr, wd=wd)
            for k, r in pre.items()}


# ----------------------------------------------------------------------------
# Обучение
# ----------------------------------------------------------------------------
def run_pair(names=("adamw", "muon"), eval_every=25, verbose=True, **overrides):
    """Обучает модели с нуля ОДНОВРЕМЕННО: одна инициализация, одни и те же батчи. Параметры — BASE + overrides.

    Возвращает hist[name] = dict(loss, eval_step, val, attn, out, spikes, diverged, ms_per_step, cfg, probe, model).
    hist[name]["probe"][step][matrix] = dict(W0, G, W1, lr, wd) для matrix in {"qkv", "proj", "up", "down"} слоя probe_layer.
    """
    data = need("data")
    c = {**BASE, **overrides}
    models, opts = {}, {}
    for n in names:
        torch.manual_seed(c["seed"])                      # одинаковая инициализация у всех
        models[n] = TinyLM(ModelCfg(**{**c["cfg_kw"], "qk_norm": c["qk_norm"]})).to(device)
        opts[n] = make_optimizer(n, models[n], c["lr"], c["wd"], c["beta2"])
        if c["qk_clip_tau"]:
            set_record(models[n], True)                   # qk_clip читает attn.max_logit после каждого forward
    ctx = models[names[0]].cfg.ctx
    layer = c["probe_layer"] if c["probe_layer"] is not None else models[names[0]].cfg.n_layer // 2
    gen = torch.Generator().manual_seed(c["seed"] + 1)
    hist = {n: dict(loss=[], eval_step=[], val=[], attn=[], out=[], time=0.0, diverged=False, cfg=c, probe={})
            for n in names}

    for step in range(c["steps"]):
        x, y = data.get_batch("train", c["batch"], ctx, gen)
        f = lr_factor(step, c["warmup"], c["steps"])
        for n in names:
            h = hist[n]
            if h["diverged"]:
                h["loss"].append(float("nan"))
                continue
            model, opt = models[n], opts[n]
            sync(); t0 = time.perf_counter()
            opt.set_lr(f)
            loss = ce(model(x), y)
            opt.zero_grad()
            loss.backward()
            if c["clip"]:
                nn.utils.clip_grad_norm_(model.parameters(), c["clip"])
            pre = _probe_pre(model, layer) if step in c["probe_steps"] else None
            opt.step()
            if pre is not None:
                h["probe"][step] = _probe_post(pre, opt, c["wd"])
            if c["qk_clip_tau"]:
                need("qk_clip")(model, c["qk_clip_tau"])
            sync(); h["time"] += time.perf_counter() - t0
            l = loss.item()
            h["loss"].append(l)
            if not math.isfinite(l):
                h["diverged"] = True
        if (step + 1) % eval_every == 0 or step + 1 == c["steps"]:
            msg = []
            for n in names:
                h = hist[n]
                v, o, a = (float("nan"),) * 3 if h["diverged"] else evaluate(models[n], data)
                h["eval_step"].append(step + 1); h["val"].append(v); h["out"].append(o); h["attn"].append(a)
                msg.append(f"{display_name(n)}: train={h['loss'][-1]:.3f} val={v:.3f} attn={a:.1f}")
            if verbose:
                print(f"шаг {step + 1:4d} | " + " | ".join(msg))
    for n in names:
        hist[n]["spikes"] = count_spikes(hist[n]["loss"])
        hist[n]["ms_per_step"] = 1000 * hist[n]["time"] / max(1, len(hist[n]["loss"]))
        hist[n]["model"] = models[n]
    return hist


# ----------------------------------------------------------------------------
# Графики
# ----------------------------------------------------------------------------
def config_label(cfg):
    """Короткая подпись конфигурации для заголовков графиков."""
    parts = [f"lr = {cfg['lr']:g}", "без warmup" if cfg["warmup"] == 0 else f"warmup {cfg['warmup']} шагов",
             "без clip" if not cfg["clip"] else f"clip {cfg['clip']:g}"]
    if cfg["qk_norm"]:
        parts.append("QK-Norm")
    if cfg["qk_clip_tau"]:
        parts.append(f"QK-clip, τ = {cfg['qk_clip_tau']:g}")
    return ", ".join(parts)


def _legend_label(n, h):
    return f"{display_name(n)}, спайков: {h['spikes']}" + (", РАСХОДИТСЯ" if h["diverged"] else "")


def plot_hist(hist, title=None):
    """Три графика для всех оптимизаторов из hist: train loss, максимальный attention-логит, максимальный выходной логит."""
    cfg = next(iter(hist.values()))["cfg"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    for n, h in hist.items():
        axes[0].plot(h["loss"], color=color_of(n), lw=1.2, label=_legend_label(n, h))
        axes[1].plot(h["eval_step"], h["attn"], color=color_of(n), marker="o", ms=3, label=display_name(n))
        axes[2].plot(h["eval_step"], h["out"], color=color_of(n), marker="o", ms=3, label=display_name(n))
    lo = np.nanmin([np.nanmin(h["loss"]) for h in hist.values()])
    axes[0].set_ylim(lo * 0.9, 8)
    titles = ["train loss", "максимальный attention-логит", "максимальный выходной логит"]
    ylabels = ["train loss (кросс-энтропия)", "макс. attention-логит q·k/√d, лог. шкала", "макс. |выходной логит|, лог. шкала"]
    for ax, t, yl in zip(axes, titles, ylabels):
        ax.set_title(t); ax.set_xlabel("шаг обучения"); ax.set_ylabel(yl); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    axes[1].set_yscale("log"); axes[2].set_yscale("log")
    fig.suptitle(title or config_label(cfg))
    fig.tight_layout(); plt.show()
    for n, h in hist.items():
        print(f"{display_name(n):28s}: итоговый val loss = {h['val'][-1]:.3f}, спайков = {h['spikes']}, "
              f"расходится = {'да' if h['diverged'] else 'нет'}, {h['ms_per_step']:.1f} мс/шаг")


def plot_grid(runs):
    """Сетка графиков: колонка на конфигурацию. runs = {подпись: hist}.
    Верхняя строка — train loss, нижняя — максимальный attention-логит (лог. шкала); если в конфигурации включен QK-clip,
    на нижнем графике пунктиром проведен порог τ. Под сеткой печатается таблица итогового val loss."""
    import pandas as pd

    fig, axes = plt.subplots(2, len(runs), figsize=(4.4 * len(runs), 6.6), squeeze=False)
    table = {}
    for j, (title, hist) in enumerate(runs.items()):
        cfg = next(iter(hist.values()))["cfg"]
        for n, h in hist.items():
            axes[0, j].plot(h["loss"], color=color_of(n), lw=1.1, label=_legend_label(n, h))
            axes[1, j].plot(h["eval_step"], h["attn"], color=color_of(n), marker="o", ms=3, label=display_name(n))
        if cfg["qk_clip_tau"]:
            axes[1, j].axhline(cfg["qk_clip_tau"], color="k", ls="--", lw=1, label=f"порог τ = {cfg['qk_clip_tau']:g}")
        axes[0, j].set_title(f"{title}\n{config_label(cfg)}", fontsize=9)
        axes[0, j].set_ylim(1.3, 6.5)
        axes[1, j].set_yscale("log")
        axes[0, j].legend(fontsize=7)
        axes[1, j].legend(fontsize=7)
        for i in range(2):
            axes[i, j].set_xlabel("шаг обучения")
            axes[i, j].grid(alpha=0.3)
        table[title] = {display_name(n): h["val"][-1] for n, h in hist.items()}
    axes[0, 0].set_ylabel("train loss (кросс-энтропия)")
    axes[1, 0].set_ylabel("макс. attention-логит q·k/√d, лог. шкала")
    fig.tight_layout(); plt.show()
    df = pd.DataFrame(table).round(3)
    print("итоговый val loss (NaN — запуск разошелся):")
    try:
        from IPython.display import display
        display(df)
    except ImportError:
        print(df.to_string())
    return df


# ----------------------------------------------------------------------------
# Профайлинг памяти и времени
# ----------------------------------------------------------------------------
def profile_optimizers(cfg=None, batch=16, steps=12, names=("adamw", "muon")):
    """Пик памяти, размер состояния оптимизатора и время шага — каждый оптимизатор на свежей модели (МБ и мс)."""
    data = need("data")
    cfg = cfg or ModelCfg()
    MB = 1 / 2**20
    rows = []
    for n in names:
        if device == "cuda":
            torch.cuda.empty_cache()
        torch.manual_seed(0)
        model = TinyLM(cfg).to(device)
        opt = make_optimizer(n, model, 1e-3, 0.1)
        t_fb = t_opt = 0.0
        peak_total = peak_step = 0.0
        for i in range(steps):
            x, y = data.get_batch("train", batch, cfg.ctx)
            if device == "cuda":
                torch.cuda.reset_peak_memory_stats()
            sync(); t0 = time.perf_counter()
            loss = ce(model(x), y)
            opt.zero_grad()
            loss.backward()
            sync(); t1 = time.perf_counter()
            if device == "cuda":
                p_fb = torch.cuda.max_memory_allocated()
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            opt.step()
            sync(); t2 = time.perf_counter()
            if i >= 2:                                   # первые шаги — прогрев (аллокация состояния, кэш cuBLAS)
                t_fb += t1 - t0; t_opt += t2 - t1
                if device == "cuda":
                    p_st = torch.cuda.max_memory_allocated()
                    peak_total = max(peak_total, p_fb, p_st)
                    peak_step = max(peak_step, p_st - before)
        k = steps - 2
        P = sum(p.numel() * p.element_size() for p in model.parameters())
        rows.append(dict(name=n, params=P * MB, grads=P * MB, state=opt.state_bytes() * MB,
                         peak=peak_total * MB, step_transient=peak_step * MB,
                         ms_fb=1000 * t_fb / k, ms_opt=1000 * t_opt / k))
        del model, opt
    return rows


def show_profile(rows):
    """Таблица и три столбчатые диаграммы: состояние оптимизатора, пик памяти за шаг, время opt.step()."""
    print(f"{'':10s}{'веса':>9s}{'градиенты':>11s}{'состояние':>11s}{'пик всего':>11s}{'пик в step()':>14s}{'fwd+bwd':>10s}{'opt.step':>10s}")
    for r in rows:
        print(f"{display_name(r['name']):10s}{r['params']:8.1f}M{r['grads']:10.1f}M{r['state']:10.1f}M{r['peak']:10.1f}M"
              f"{r['step_transient']:13.1f}M{r['ms_fb']:8.1f}ms{r['ms_opt']:8.1f}ms")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    names = [display_name(r["name"]) for r in rows]
    cols = [color_of(r["name"]) for r in rows]
    for ax, key, title, yl in zip(axes, ["state", "peak", "ms_opt"],
                                  ["состояние оптимизатора", "пик памяти за шаг", "время opt.step()"],
                                  ["МБ", "МБ", "мс"]):
        ax.bar(names, [r[key] for r in rows], color=cols)
        ax.set_title(title); ax.set_ylabel(yl); ax.grid(alpha=0.3, axis="y")
    fig.tight_layout(); plt.show()
