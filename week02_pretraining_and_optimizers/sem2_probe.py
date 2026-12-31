"""Раздел 3 (спектры апдейтов) и раздел 4 (оптимизаторы под микроскопом).

Запись пробинга (run_pair, ключ probe_steps) хранит для матрицы слоя dict(W0, G, W1, lr, wd). Шаг оптимизатора имеет вид
    W1 = (1 - lr*wd) * W0 - lr * U,
поэтому апдейт без вклада weight decay восстанавливается как  U = ((1 - lr*wd) * W0 - W1) / lr  (функция update_of).
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sem2_model import ce
from sem2_train import color_of, display_name

MATS = ("qkv", "W_Q", "proj", "up")
ALL_MATS = ("qkv", "W_Q", "W_K", "W_V", "proj", "up", "down")


# ----------------------------------------------------------------------------
# Базовые величины
# ----------------------------------------------------------------------------
def svals(M):
    """Сингулярные числа матрицы по убыванию (на CPU)."""
    return torch.linalg.svdvals(M.float()).cpu()


def stable_rank(M):
    """srank(M) = ||M||_F^2 / ||M||_2^2 = sum(sigma_i^2) / sigma_1^2. От 1 (один выброс) до min(m, n) (плоский спектр)."""
    s = svals(M)
    return (s.pow(2).sum() / s[0].pow(2)).item()


def update_of(record):
    """Апдейт U без вклада weight decay по записи пробинга: U = ((1 - lr*wd) * W0 - W1) / lr."""
    return ((1 - record["lr"] * record["wd"]) * record["W0"] - record["W1"]) / record["lr"]


def views(layer_record, d):
    """Из записи слоя {matrix: dict(W0, G, W1, lr, wd)} делает пары (градиент, апдейт) для
    qkv, W_Q, W_K, W_V, proj, up, down; W_Q = qkv[:d], W_K = qkv[d:2d], W_V = qkv[2d:]."""
    out = {}
    for name in ("qkv", "proj", "up", "down"):
        out[name] = (layer_record[name]["G"], update_of(layer_record[name]))
    G, U = out["qkv"]
    out["W_Q"], out["W_K"], out["W_V"] = ((G[i * d:(i + 1) * d], U[i * d:(i + 1) * d]) for i in range(3))
    return {k: out[k] for k in ALL_MATS}


def _views_of(hist, name, step):
    rec = hist[name]["probe"][step]
    return views(rec, rec["qkv"]["W0"].shape[1])


# ----------------------------------------------------------------------------
# Раздел 3
# ----------------------------------------------------------------------------
def plot_update_spectra(hist, step, names=("adamw", "muon"), mats=MATS):
    """Спектры градиента (пунктир) и апдейта (сплошная) выбранных матриц среднего слоя на шаге `step`.
    По вертикали sigma_i / sigma_1 в логарифмической шкале, в легенде — стабильный ранг."""
    fig, axes = plt.subplots(1, len(mats), figsize=(4.4 * len(mats), 4), squeeze=False)
    for ax, mat in zip(axes[0], mats):
        for n in names:
            G, U = _views_of(hist, n, step)[mat]
            g, u = svals(G), svals(U)
            ax.plot(g / g[0], color=color_of(n), ls="--", lw=1.2, alpha=0.7,
                    label=f"градиент ({display_name(n)}), srank = {stable_rank(G):.1f}")
            ax.plot(u / u[0], color=color_of(n), lw=2,
                    label=f"апдейт {display_name(n)}, srank = {stable_rank(U):.1f}")
        ax.set_yscale("log")
        ax.set_title(f"{mat}, шаг {step}")
        ax.set_xlabel("номер сингулярного числа i")
        ax.set_ylabel("σᵢ / σ₁, лог. шкала")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=6.5)
    fig.suptitle(f"Спектры градиента и апдейта, средний слой, шаг обучения {step}")
    fig.tight_layout(); plt.show()


def stable_rank_table(hist, step, names=("adamw", "muon")):
    """Таблица стабильных рангов градиента и апдейтов для qkv, W_Q, W_K, W_V, proj, up, down."""
    rows = {}
    for mat in ALL_MATS:
        row = {}
        for n in names:
            G, U = _views_of(hist, n, step)[mat]
            row[f"градиент, {display_name(n)}"] = stable_rank(G)
            row[f"апдейт, {display_name(n)}"] = stable_rank(U)
        rows[mat] = row
    df = pd.DataFrame(rows).T.round(1)
    print(f"стабильный ранг srank = ||U||_F² / ||U||₂², шаг {step} (максимум для матрицы = min(m, n)):")
    return df


# ----------------------------------------------------------------------------
# Раздел 4
# ----------------------------------------------------------------------------
def grad_sequence(model, data, n=30, batch=16, layer=None, mat="up"):
    """n градиентов матрицы `mat` слоя `layer` (по умолчанию средний) на разных батчах при замороженных весах."""
    layer = len(model.blocks) // 2 if layer is None else layer
    blk = model.blocks[layer]
    W = {"up": blk.up.weight, "down": blk.down.weight, "proj": blk.attn.proj.weight, "qkv": blk.attn.qkv.weight}[mat]
    g = torch.Generator().manual_seed(0)
    grads = []
    for _ in range(n):
        model.zero_grad(set_to_none=True)
        x, y = data.get_batch("train", batch, model.cfg.ctx, g)
        ce(model(x), y).backward()
        grads.append(W.grad.detach().clone())
    model.zero_grad(set_to_none=True)
    return grads


def adam_update(grads, b1=0.9, b2=0.95, eps=1e-8):
    """U = m_hat / (sqrt(v_hat) + eps) после прохода по последовательности градиентов, состояние стартует с нуля.
    Все операции поэлементные (с bias correction)."""
    m, v = torch.zeros_like(grads[0]), torch.zeros_like(grads[0])
    for t, g in enumerate(grads, 1):
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
    return (m / (1 - b1 ** t)) / ((v / (1 - b2 ** t)).sqrt() + eps)


def muon_input(grads, mu=0.95):
    """Матрица, которую Muon подает в ортогонализацию: M = g + mu * B с накопленным моментом B <- mu * B + g."""
    B = torch.zeros_like(grads[0])
    for g in grads:
        B = mu * B + g
    return grads[-1] + mu * B


def optimizer_updates(grads, newton_schulz):
    """Апдейты U пятью правилами по одной и той же последовательности градиентов (состояние с нуля).
    Возвращает {"SGD с моментом", "Adam", "signSGD", "Lion", "Muon": U}."""
    g = grads[-1]
    B = torch.zeros_like(g)
    for gi in grads:
        B = 0.9 * B + gi
    m = torch.zeros_like(g)
    for gi in grads:                                       # Lion: знак интерполяции, затем обновление момента
        u_lion = torch.sign(0.9 * m + 0.1 * gi)
        m = 0.99 * m + 0.01 * gi
    return {
        "SGD с моментом": B,
        "Adam": adam_update(grads),
        "signSGD": torch.sign(g),
        "Lion": u_lion,
        "Muon": newton_schulz(muon_input(grads), 5),
    }


def plot_optimizer_views(updates):
    """Спектры (σᵢ/σ₁, лог. шкала) и гистограммы |u_ij| / RMS(U) всех правил; возвращает таблицу
    со стабильным рангом и долей σ₁² / Σσᵢ²."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.4))
    rows = {}
    for name, U in updates.items():
        U = U.float().cpu()
        s = svals(U)
        axes[0].plot(s / s[0], lw=2, label=name)
        a = (U.abs() / U.pow(2).mean().sqrt()).flatten().numpy()
        counts, edges = np.histogram(a, bins=80, range=(0, 6))
        axes[1].step(edges[:-1], np.maximum(counts, 0.5), where="post", lw=2, label=name)
        rows[name] = {"стабильный ранг": s.pow(2).sum().item() / s[0].pow(2).item(),
                      "σ₁² / Σσᵢ²": s[0].pow(2).item() / s.pow(2).sum().item()}
    axes[0].set_yscale("log")
    axes[0].set_title("спектры апдейтов")
    axes[0].set_xlabel("номер сингулярного числа i")
    axes[0].set_ylabel("σᵢ / σ₁, лог. шкала")
    axes[1].set_yscale("log")
    axes[1].set_title("распределение модулей элементов апдейта")
    axes[1].set_xlabel("|uᵢⱼ| / RMS(U)")
    axes[1].set_ylabel("число элементов, лог. шкала")
    for ax in axes:
        ax.grid(alpha=0.3, which="both"); ax.legend()
    fig.suptitle("Пять правил обновления на одной матрице (up, средний слой), 30 градиентов")
    fig.tight_layout(); plt.show()
    return pd.DataFrame(rows).T.round(3)
