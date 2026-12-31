"""Проверки к задачам семинара 2: каждая функция принимает то, что написал студент, и роняет assert при ошибке."""

import torch
import torch.nn as nn

from sem2_data import DEVICE as device
from sem2_model import ModelCfg, TinyLM, set_record
from sem2_train import need


def check_newton_schulz(newton_schulz):
    torch.manual_seed(0)
    for shape in [(256, 1024), (1024, 256), (256, 256)]:
        G = torch.randn(*shape, device=device)
        O = newton_schulz(G)
        assert O.shape == G.shape and O.dtype == G.dtype, (O.shape, O.dtype)
        sv = torch.linalg.svdvals(O.float())
        print(f"{shape}: сингулярные числа O: min={sv.min():.2f}  median={sv.median():.2f}  max={sv.max():.2f}")
        assert 0.5 < sv.median() < 1.3 and sv.max() < 1.5, "сингулярные числа должны быть около 1"

    # растянутый градиент: до NS сингулярные числа разнесены на порядки, после — собраны около 1
    G = torch.randn(256, 512, device=device) * torch.logspace(0, -3, 256, device=device)[:, None]
    sv_before, sv_after = torch.linalg.svdvals(G), torch.linalg.svdvals(newton_schulz(G).float())
    print(f"до NS: {sv_before.max() / sv_before.min():.0f}x разброс;  после: {sv_after.max():.2f} .. {sv_after.min():.2f}")
    print("newton_schulz OK")


def check_orthogonalize(Muon):
    """В классе есть метод orthogonalize(m, steps), и step вызывает именно его (проверяем подклассом-шпионом)."""
    assert hasattr(Muon, "orthogonalize"), "в Muon должен быть метод orthogonalize(self, m, steps)"
    calls = []

    class Spy(Muon):
        def orthogonalize(self, m, steps):
            calls.append((tuple(m.shape), steps))
            return super().orthogonalize(m, steps)

    W = nn.Parameter(torch.randn(32, 64, device=device))
    opt = Spy([W], lr=0.01, ns_steps=5)
    W.grad = torch.randn_like(W)
    opt.step()
    assert calls == [((32, 64), 5)], f"step должен вызвать self.orthogonalize(m, group['ns_steps']) один раз, вызовов: {calls}"
    print("orthogonalize OK")


def check_muon(Muon):
    torch.manual_seed(0)

    # 1) RMS одного шага ~ 0.2 * lr (ради этого и множитель 0.2*sqrt(max(m, n)))
    W = nn.Parameter(torch.randn(256, 512, device=device) * 0.02)
    W0 = W.detach().clone()
    opt = Muon([W], lr=0.01, weight_decay=0.0)
    W.grad = torch.randn_like(W)
    opt.step()
    rms = (W.detach() - W0).pow(2).mean().sqrt().item()
    print(f"RMS шага / lr = {rms / 0.01:.3f}  (ожидаем ~0.2)")
    assert 0.12 < rms / 0.01 < 0.30, "проверьте множитель 0.2*sqrt(max(m, n)) и ортогонализацию"

    # 2) weight decay: при нулевом градиенте матрица сжимается ровно в (1 - lr*wd)
    W = nn.Parameter(torch.randn(64, 64, device=device))
    W0 = W.detach().clone()
    opt = Muon([W], lr=0.1, weight_decay=0.5)
    W.grad = torch.zeros_like(W)
    opt.step()
    assert torch.allclose(W.detach(), W0 * (1 - 0.1 * 0.5), atol=1e-5), "decay должен быть развязан от градиента"

    # 3) оптимизирует: линейная регрессия W x = y за 100 шагов
    X = torch.randn(512, 64, device=device)
    Y = X @ (0.1 * torch.randn(64, 64, device=device))
    W = nn.Parameter(torch.zeros(64, 64, device=device))
    opt = Muon([W], lr=0.02, weight_decay=0.0)
    l0 = (X @ W - Y).pow(2).mean().item()
    for _ in range(100):
        loss = (X @ W - Y).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    print(f"регрессия: loss {l0:.2f} -> {loss.item():.4f}")
    assert loss.item() < 0.2 * l0, "Muon не оптимизирует"
    print("Muon OK")


def check_split_params(split_params):
    m = TinyLM(ModelCfg())
    muon_p, other_p = split_params(m)
    assert len(muon_p) + len(other_p) == len(list(m.parameters())) and all(p.ndim == 2 for p in muon_p)
    assert len(muon_p) == 4 * m.cfg.n_layer, "qkv, proj, up, down в каждом слое"
    assert not any(p is m.tok.weight or p is m.head.weight for p in muon_p), "эмбеддинги и голова остаются на AdamW"
    print(f"Muon: {sum(p.numel() for p in muon_p):,} параметров, AdamW: {sum(p.numel() for p in other_p):,}")
    print("split_params OK")


def check_probe(hist):
    """В записях пробинга есть все матрицы; RMS апдейта Muon на последнем записанном шаге в разумных пределах."""
    for n, h in hist.items():
        assert h["probe"], f"{n}: пустая запись — запускайте run_pair(probe_steps=(...))"
        for step, rec in h["probe"].items():
            assert set(rec) == {"qkv", "proj", "up", "down"}, f"{n}, шаг {step}: записаны не все матрицы"
    if "muon" in hist:
        step = max(hist["muon"]["probe"])
        r = hist["muon"]["probe"][step]["up"]
        U = ((1 - r["lr"] * r["wd"]) * r["W0"] - r["W1"]) / r["lr"]
        rms = U.pow(2).mean().sqrt().item()
        print(f"RMS апдейта Muon (матрица up, шаг {step}) = {rms:.3f}  (ожидаем порядка 0.1-0.2)")
        assert 0.06 < rms < 0.35, "RMS апдейта Muon вне допустимых пределов"
    print("probe OK")


def check_muon_qkv(MuonQKV):
    """MuonQKV: у qkv каждый из трех кусков ортогонализуется сам по себе, общий масштаб нормирован;
    остальные матрицы обрабатываются как у обычного Muon."""
    torch.manual_seed(0)
    D = 256
    opt = MuonQKV([nn.Parameter(torch.zeros(3 * D, D, device=device))])
    O = opt.orthogonalize(torch.randn(3 * D, D, device=device), 5).float()
    assert O.shape == (3 * D, D)
    for i, name in enumerate("qkv"):
        sv = torch.linalg.svdvals(O[i * D:(i + 1) * D])
        print(f"кусок {name}: σ_min={sv.min():.2f}  median={sv.median():.2f}  σ_max={sv.max():.2f}")
        assert sv.median() / sv.max() > 0.5, f"кусок {name} должен быть ортогонализован сам по себе"
    # масштаб: склейка трех кусков домножена на sqrt(min(m, n) / sum r_c) = 1/sqrt(3) для qkv
    ns = need("newton_schulz")
    raw = torch.cat([ns(c, 5).float() for c in torch.randn(3 * D, D, device=device).chunk(3, 0)], 0)
    ratio = O.norm().item() / raw.norm().item()
    assert abs(ratio - 3 ** -0.5) < 0.03, f"результат должен быть домножен на 1/sqrt(3) (получилось {ratio:.3f}); используйте chunked_orthogonalize"
    m2 = torch.randn(4 * D, D, device=device)
    assert torch.allclose(opt.orthogonalize(m2, 5).float(), super(MuonQKV, opt).orthogonalize(m2, 5).float()), \
        "матрицы не qkv должны обрабатываться как у обычного Muon"
    print("MuonQKV OK")


def check_qk_clip(qk_clip, data):
    m = TinyLM(ModelCfg()).to(device)
    set_record(m, True)
    D = m.cfg.d_model
    for blk in m.blocks:
        blk.attn.qkv.weight.data[: 2 * D] *= 20          # искусственно раздуваем q и k
    x, _ = data.get_batch("val", 8, m.cfg.ctx)
    m(x)
    before = max(blk.attn.max_logit for blk in m.blocks)
    qk_clip(m, 5.0)
    m(x)
    after = max(blk.attn.max_logit for blk in m.blocks)
    print(f"max attention-логит: {before:.1f} -> {after:.1f} (tau = 5)")
    # после клипа логит близок к tau, но не ровно tau: входы следующих слоев тоже изменились
    assert before > 5 and after < before / 10, "qk_clip должен сильно уменьшить логит"
    print("qk_clip OK")
