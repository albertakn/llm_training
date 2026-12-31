"""Раздел 5: почему Muon трудно раскидать по GPU. Всё считается на одной карте, куски имитируются срезами тензора.

layout_demo, chunked_orthogonalize, shard_equivalence, gather_cost.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from sem2_probe import adam_update, muon_input, svals
from sem2_train import need


# ----------------------------------------------------------------------------
# 5.3 Непрерывность памяти
# ----------------------------------------------------------------------------
def layout_demo(W, k=4):
    """Печатает shape, stride и is_contiguous() для целой матрицы, куска по строкам, куска по столбцам и W.T."""
    items = [("целая матрица W", W),
             (f"кусок по строкам (1/{k})", W.chunk(k, 0)[0]),
             (f"кусок по столбцам (1/{k})", W.chunk(k, 1)[0]),
             ("транспонированная W.T", W.T)]
    for name, t in items:
        print(f"{name:28s} shape={tuple(t.shape)!s:>12s}  stride={t.stride()!s:>12s}  is_contiguous={t.is_contiguous()}")


# ----------------------------------------------------------------------------
# Ортогонализация по кускам (нужна и в MuonQKV, и в разделе 5.4)
# ----------------------------------------------------------------------------
def chunked_orthogonalize(m, ns, n_chunks, steps=5):
    """Режет m на n_chunks кусков по строкам, ортогонализует каждый отдельно функцией ns(chunk, steps) и склеивает.

    Масштаб: у куска c ранга r_c норма Фробениуса после ортогонализации равна sqrt(r_c), у целой матрицы — sqrt(min(m, n)).
    Чтобы сравнивать форму спектра, а не масштаб шага, результат домножается на sqrt(min(m, n) / sum_c r_c).
    Для qkv размера 3d x d с тремя кусками это 1/sqrt(3).
    """
    chunks = m.chunk(n_chunks, dim=0)
    out = torch.cat([ns(c, steps) for c in chunks], dim=0)
    ranks = sum(min(c.shape) for c in chunks)
    return out * (min(m.shape) / ranks) ** 0.5


# ----------------------------------------------------------------------------
# 5.4 AdamW по кускам считается точно, Muon нет
# ----------------------------------------------------------------------------
def shard_equivalence(grads, newton_schulz, ks=(2, 4, 8)):
    """Сравнивает апдейт по целой матрице и по k кускам (по строкам) для AdamW и для Muon.

    AdamW: апдейт целиком против апдейта, посчитанного на каждом куске отдельно (формулы поэлементные).
    Muon: Newton-Schulz целиком против Newton-Schulz на каждом куске отдельно и склейки результата.
    Печатает таблицу и рисует спектры. Возвращает таблицу."""
    whole_adam = adam_update(grads)
    M = muon_input(grads)
    O_whole = newton_schulz(M, 5).float()
    s_whole = svals(O_whole)

    rows, spectra = {}, {}
    for k in ks:
        parts = torch.cat([adam_update([g.chunk(k, 0)[i] for g in grads]) for i in range(k)], 0)
        O_k = chunked_orthogonalize(M, newton_schulz, k).float()
        s_k = svals(O_k)
        spectra[k] = s_k
        rows[f"k = {k}"] = {
            "AdamW: max |целая - куски|": (whole_adam - parts).abs().max().item(),
            "Muon: ||целая - куски||_F / ||целая||_F": ((O_whole - O_k).norm() / O_whole.norm()).item(),
            "Muon: σ_max склейки": s_k[0].item(),
            "Muon: σ_min склейки": s_k[-1].item(),
        }
    df = pd.DataFrame(rows).T
    df["Muon: σ_max целой"] = s_whole[0].item()
    df["Muon: σ_min целой"] = s_whole[-1].item()

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    ax.plot(s_whole.numpy(), color="k", lw=2.5, label="NS целиком")
    for k, s in spectra.items():
        ax.plot(s.numpy(), lw=1.8, label=f"NS по k = {k} кускам, склейка")
    ax.set_yscale("log")
    ax.set_xlabel("номер сингулярного числа i")
    ax.set_ylabel("σᵢ апдейта Muon, лог. шкала")
    ax.set_title("Спектр апдейта Muon: целая матрица и куски по строкам")
    ax.grid(alpha=0.3, which="both"); ax.legend()
    fig.tight_layout(); plt.show()
    return df


# ----------------------------------------------------------------------------
# 5.5 Сколько надо передавать
# ----------------------------------------------------------------------------
def gather_cost(model, k=8, bytes_per_el=2, bandwidth_gbs=100):
    """Грубая оценка трафика шага Muon, если матрицы блоков шардированы по строкам на k рангов.

    Чтобы сделать шаг, каждому рангу нужно получить недостающие (k-1)/k каждой матрицы и затем вернуть обновленные куски.
    Для AdamW лишнего трафика из-за самого шага нет. Трафик градиентов (общий для обоих) в оценку НЕ входит,
    перекрытие передачи с вычислениями не учитывается. `model` может быть создана на torch.device("meta")."""
    hidden, other = need("split_params")(model)
    n_el = sum(p.numel() for p in hidden)
    volume = n_el * bytes_per_el
    recv = volume * (k - 1) / k
    t_ms = 1000 * 2 * recv / (bandwidth_gbs * 1e9)
    print(f"матриц под Muon: {len(hidden)}, элементов: {n_el / 1e9:.2f} млрд, объем: {volume / 1e9:.1f} ГБ ({bytes_per_el} байта на элемент)")
    print(f"параметров под AdamW (эмбеддинги, голова, нормы): {sum(p.numel() for p in other) / 1e6:.1f} млн")
    print(f"k = {k}: каждый ранг получает {recv / 1e6:.0f} МБ и возвращает столько же")
    print(f"при пропускной способности {bandwidth_gbs} ГБ/с это порядка {t_ms:.0f} мс за шаг оптимизатора "
          f"(без перекрытия с вычислениями)")
    return dict(matrices=len(hidden), volume_bytes=volume, recv_bytes=recv, time_ms=t_ms)
