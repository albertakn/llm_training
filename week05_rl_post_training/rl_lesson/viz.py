"""Графики и таблицы всех этапов урока."""
import html
import random
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display

from . import models
from .expression import FAIL_REASONS
from .style import C, DIV_CMAP, LEVEL_COLORS, PALETTE, SEQ_CMAP, plain_log_ticks, show_tokens

FAIL_COLORS = {"верно": C["good"], "неверное значение": C["yellow"], "неверные числа": C["orange"],
               "не выражение": C["magenta"], "нет формата": C["gray"]}


# ── Таблицы ─────────────────────────────────────────────────────────────────

def answers_table(df, text_cols=("ответ",), reward_col=None, adv_col=None, adv_range=1.6):
    """Таблица с ответами модели: текст слева, награда и преимущество — цветом."""
    text_cols = [c for c in text_cols if c in df.columns]
    st = (df.style.format(escape="html", subset=text_cols)
          .set_properties(subset=text_cols, **{"text-align": "left", "font-size": "12px"}).hide(axis="index"))
    if reward_col:
        st = st.background_gradient(cmap=SEQ_CMAP, subset=[reward_col], vmin=0, vmax=1.4).format({reward_col: "{:.1f}"})
    if adv_col:
        st = (st.background_gradient(cmap=DIV_CMAP, subset=[adv_col], vmin=-adv_range, vmax=adv_range)
              .format({adv_col: "{:+.2f}"}))
    return st


def one_line(text, max_chars=None):
    text = text.strip()
    if max_chars and len(text) > max_chars:
        text = text[:max_chars] + "…"
    return text.replace("\n", " ↵ ")


def reward_table(reward_fn, cases):
    """Разложение награды для списка примеров (название, ответ, числа, цель)."""
    rows = []
    for name, text, nums, tgt in cases:
        info = reward_fn(text, nums, tgt)
        rows.append({"пример": name, "ответ модели": one_line(text), "числа → цель": f"{nums} → {tgt}",
                     "format_ok": info["format_ok"], "parsed_ok": info["parsed_ok"],
                     "numbers_ok": info["numbers_ok"], "value_ok": info["value_ok"],
                     "reward": info["reward"], "пояснение": info["error"]})

    def bool_style(v):
        return f"background-color: {'#d4f0d4' if v else '#f6d5d5'}; color: #0b0b0b"

    return (pd.DataFrame(rows).style
            .map(bool_style, subset=["format_ok", "parsed_ok", "numbers_ok", "value_ok"])
            .background_gradient(cmap=SEQ_CMAP, subset=["reward"], vmin=0, vmax=1.4)
            .format({"reward": "{:.1f}"})
            .format(escape="html", subset=["ответ модели"])
            .set_properties(subset=["ответ модели"], **{"font-family": "monospace", "text-align": "left"})
            .hide(axis="index"))


def show_prompt(text):
    """Промпт целиком; служебные токены chat template выделены цветом."""
    marked = re.sub(r"(&lt;\|[a-z_]+\|&gt;|&lt;/?think&gt;)",
                    r'<b style="background:#fde9c8;border-radius:3px">\1</b>', html.escape(text))
    display(HTML('<div style="font-family:monospace;font-size:15px;white-space:pre-wrap;border:1px solid #e1e0d9;'
                 f'border-radius:6px;padding:10px">{marked}</div>'))


def show_examples(df, reasons=FAIL_REASONS, n_per_reason=1, max_chars=600, seed=0):
    """По n примеров ответов на каждую причину ошибки."""
    rows = []
    for reason in reasons:
        sub = df[df.reason == reason]
        for _, r in sub.sample(min(n_per_reason, len(sub)), random_state=seed).iterrows():
            rows.append({"результат": reason, "задача": f"{r.numbers} → {r.target}",
                         "ответ модели": one_line(r.text, max_chars)})
    display(answers_table(pd.DataFrame(rows), text_cols=["ответ модели"]))


# ── Этап 1–2 ────────────────────────────────────────────────────────────────

SOL_BINS = [(1, 1, "1"), (2, 2, "2"), (3, 3, "3"), (4, 5, "4–5"), (6, 10, "6–10"), (11, 20, "11–20"), (21, 10**9, "21+")]


def plot_solution_counts(solution_counts, levels):
    fig, ax = plt.subplots(figsize=(13, 5.5))
    width = 0.8 / len(levels)
    for k, lvl in enumerate(levels):
        counts = np.array(solution_counts[lvl])
        share = [np.mean((counts >= lo) & (counts <= hi)) for lo, hi, _ in SOL_BINS]
        xs = np.arange(len(SOL_BINS)) + (k - (len(levels) - 1) / 2) * width
        ax.bar(xs, share, width=width * 0.92, color=LEVEL_COLORS[lvl], label=levels[lvl]["title"])
    ax.set_xticks(range(len(SOL_BINS)), [b[2] for b in SOL_BINS])
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    ax.set(xlabel="сколько решений у задачи", ylabel="доля задач уровня", title="Сколько решений у задач")
    ax.legend()
    plt.tight_layout()
    plt.show()


def plot_mc_convergence(mc_value, state, target, v_true, n=10_000, runs=5):
    """Монте-Карло-оценка V по мере роста числа эпизодов: несколько запусков и коридор ±2σ."""
    ns = np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(13, 5.5))
    for run in range(runs):
        rs = mc_value(state, target, n, random.Random(100 + run))
        ax.plot(ns, np.cumsum(rs) / ns, lw=1.8, alpha=0.85, color=PALETTE[run])
    band = 2 * np.sqrt(v_true * (1 - v_true) / ns)
    ax.fill_between(ns, v_true - band, v_true + band, color=C["gray"], alpha=0.18, label="±2σ")
    ax.axhline(v_true, color=C["ink"], lw=2, label=f"точное V^π = {v_true:.4f}")
    ax.set(xscale="log", ylim=(-0.02, 0.3), xlabel="число сыгранных эпизодов N",
           ylabel="оценка V(корень)", title="Монте-Карло-оценка V сходится к точному значению")
    plain_log_ticks(ax.xaxis)
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.show()


# ── Этап 4: базовая модель ──────────────────────────────────────────────────

def plot_pass_bars(pass_df, k, levels, title):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    x = np.arange(len(pass_df))
    for j, (col, color) in enumerate([("pass@1", C["blue"]), (f"pass@{k}", C["orange"])]):
        bars = ax.bar(x + (j - 0.5) * 0.38, pass_df[col], width=0.36, color=color, label=col)
        ax.bar_label(bars, labels=[f"{v:.0%}" for v in pass_df[col]], fontsize=13, padding=3)
    ax.set_xticks(x, [levels[l]["title"] for l in pass_df.index])
    ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    ax.set(ylim=(0, 1.08), title=title, ylabel="доля решённых задач")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.show()


def plot_reasons(df, levels, title, ax=None):
    """Доли ответов по первой проваленной проверке награды, по уровням."""
    show = ax is None
    ax = ax or plt.subplots(figsize=(12, 5))[1]
    shares = (df.groupby("level")["reason"].value_counts(normalize=True).unstack(fill_value=0)
              .reindex(index=list(levels), columns=FAIL_REASONS, fill_value=0))
    left = np.zeros(len(shares))
    for reason in FAIL_REASONS:
        vals = shares[reason].values
        ax.barh(range(len(shares)), vals, left=left, color=FAIL_COLORS[reason], label=reason,
                edgecolor="white", linewidth=2, height=0.6)
        for i, (l, v) in enumerate(zip(left, vals)):
            if v > 0.06:
                ax.text(l + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=12,
                        color="#0b0b0b" if reason == "неверное значение" else "white")
        left += vals
    ax.set_yticks(range(len(shares)), [levels[l]["title"] for l in shares.index])
    ax.xaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
    ax.set(xlim=(0, 1), title=title)
    ax.legend(ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=12, frameon=False)
    if show:
        plt.tight_layout()
        plt.show()
    return ax


def plot_lengths(df, levels, max_new_tokens):
    fig, ax = plt.subplots(figsize=(12, 5))
    bins = np.linspace(0, max_new_tokens, 33)
    for lvl in levels:
        ax.hist(df.loc[df.level == lvl, "length"], bins=bins, histtype="step", linewidth=2.5,
                color=LEVEL_COLORS[lvl], label=levels[lvl]["title"])
    ax.axvline(max_new_tokens, color=C["bad"], lw=2)
    ax.text(max_new_tokens, ax.get_ylim()[1] * 0.95, " лимит", color=C["bad"], ha="right", va="top", fontsize=13)
    ax.set(xlabel="длина ответа, токенов", ylabel="число ответов", title="Распределение длины ответов")
    ax.legend()
    plt.tight_layout()
    plt.show()


# ── Этап 5: модель как политика ─────────────────────────────────────────────

def pick_response(df, prefer_correct=True, min_len=40, max_len=200, seed=0):
    """Ответ средней длины (по возможности верный) для демонстрации."""
    cand = df[(df.length >= min_len) & (df.length <= max_len) & ~df.truncated]
    if prefer_correct and cand.correct.any():
        cand = cand[cand.correct]
    if cand.empty:
        cand = df
    return cand.sample(1, random_state=seed).iloc[0]


def token_category(tok):
    t = tok.strip()
    if re.fullmatch(r"\d+", t):
        return "числа"
    if t and all(ch in "+-*/×÷−=()" for ch in t):
        return "знаки операций"
    if not t or re.fullmatch(r"[\W_]+", t):
        return "пробелы и пунктуация"
    return "слова и теги"


def least_confident_position(tokens, entropy):
    """Позиция числа или знака операции, где энтропия выше всего."""
    decisive = [t for t, tok in enumerate(tokens) if token_category(tok) in ("числа", "знаки операций")]
    return max(decisive, key=lambda t: entropy[t]) if decisive else int(np.argmax(entropy))


def plot_top_tokens(top, chosen):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    labels = [repr(t) for t, _ in top][::-1]
    vals = [p for _, p in top][::-1]
    colors = [C["orange"] if t == chosen else C["blue"] for t, _ in top][::-1]
    bars = ax.barh(labels, vals, color=colors, height=0.6)
    ax.bar_label(bars, labels=[f"{v:.1%}" for v in vals], padding=4, fontsize=13)
    ax.set(xlabel="π(a | s_t)", title="Топ-10 следующих токенов (оранжевый — выбранный)", xlim=(0, max(vals) * 1.25))
    plt.tight_layout()
    plt.show()


# ── Этап 6: V и Q методом Монте-Карло ───────────────────────────────────────

def pick_mc_problem(df):
    """Задача, которую базовая модель решает примерно в половине случаев (иначе V почти везде 0 или 1)."""
    stats = df.groupby(["level", "problem"]).agg(rate=("correct", "mean")).reset_index()
    for lvl in ["medium", "easy", "hard"]:
        cand = stats[(stats.level == lvl) & stats.rate.between(0.25, 0.75)]
        if len(cand):
            row = cand.iloc[(cand.rate - 0.5).abs().argsort().iloc[0]]
            return df[(df.level == row.level) & (df.problem == row.problem)]
    return df[(df.level == "easy") & (df.problem == 0)]       # запасной вариант


def pick_mc_responses(mc_df, max_len=220):
    """Один верный и один неверный ответ на задачу (не оборванные и не слишком длинные)."""
    ok = mc_df[~mc_df.truncated & (mc_df.length <= max_len)]
    ok = ok if len(ok) else mc_df
    out = {}
    if ok.correct.any():
        out["верный ответ"] = list(ok[ok.correct].iloc[0].tokens)
    if (~ok.correct).any():
        out["неверный ответ"] = list(ok[~ok.correct].iloc[0].tokens)
    return out


def plot_v_curves(curves, responses, title):
    fig, ax = plt.subplots(figsize=(13, 6))
    colors = {"верный ответ": C["good"], "неверный ответ": C["bad"]}
    for name, res in curves.items():
        toks = responses[name]
        xs = np.array(list(res["positions"]) + [res["T"]])
        ys = np.array(list(res["V"]) + [res["final_reward"]])
        se = np.array(list(res["se"]) + [0.0])
        col = colors.get(name, C["blue"])
        # решающий токен t*: V(s_t*) → V(s_(t*+1)); подпись — текст перед ним и сам токен
        t = res["t_star"]
        before = models.decode(toks[max(0, t - 12):t]).replace("\n", "↵")[-28:]
        token = models.decode(toks[t:t + 1]).replace("\n", "↵")
        ax.fill_between(xs, ys - se, ys + se, color=col, alpha=0.15, linewidth=0)
        ax.plot(xs, ys, "-o", color=col, markersize=6, label=f"{name}: t* = {t}, «…{before}⟦{token}⟧»")
        v_after = dict(zip(xs, ys)).get(t + 1, np.nan)
        ax.plot([t + 1], [v_after], marker="*", markersize=22, color=col, markeredgecolor="white", zorder=5)
    ax.set(title=title, xlabel="номер токена t в ответе", ylabel="V(s_t) ≈ шанс решить", ylim=(-0.05, 1.1))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), frameon=False)
    plt.tight_layout()
    plt.show()


def v_per_token(res):
    """V(s_(t+1)) после каждого токена (между точками Монте-Карло — последнее известное значение)."""
    known = dict(zip(res["positions"], res["V"]))
    known[res["T"]] = res["final_reward"]
    out, last = [], known.get(0, np.nan)
    for t in range(res["T"]):
        last = known.get(t + 1, last)
        out.append(last)
    return np.array(out)


def show_v_tokens(curves, responses):
    for name, res in curves.items():
        toks = responses[name]
        show_tokens([models.TOKENIZER.decode([t]) for t in toks], v_per_token(res), cmap=DIV_CMAP, vmin=0, vmax=1,
                    title=f"{name}: V(s_(t+1)) после каждого токена (решающая позиция t* = {res['t_star']})",
                    label="V после токена", fmt=".2f")


def plot_pi_vs_q(qdf, v_s, title):
    fig, axes = plt.subplots(1, 2, figsize=(17, 5), sharey=True)
    labels = [repr(t) + ("  ← выбран" if ch else "") for t, ch in zip(qdf.token, qdf.chosen)][::-1]
    axes[0].barh(labels, qdf.pi[::-1], color=C["blue"], height=0.6)
    for y, v in enumerate(qdf.pi[::-1]):
        axes[0].text(v, y, f" {v:.1%}", va="center", fontsize=13)
    axes[0].set(title="π(a | s): что предпочитает модель", xlim=(0, qdf.pi.max() * 1.3))
    adv = (qdf.Q - v_s)[::-1]
    axes[1].barh(labels, qdf.Q[::-1], color=[C["blue"] if a >= 0 else C["bad"] for a in adv], height=0.6)
    axes[1].axvline(v_s, color=C["ink"], lw=2)
    for y, (q, a) in enumerate(zip(qdf.Q[::-1], adv)):
        axes[1].text(q, y, f"  Q={q:.2f}, A={a:+.2f}", va="center", fontsize=13)
    axes[1].set(title=f"Q(s, a): что на самом деле лучше\n(чёрная линия — V(s) = {v_s:.2f})", xlim=(0, 1.45))
    fig.suptitle(title, fontsize=19, fontweight="bold")
    plt.tight_layout()
    plt.show()


def plot_v_before_after(curves, curves_after, problem):
    fig, axes = plt.subplots(1, max(1, len(curves)), figsize=(8.5 * max(1, len(curves)), 5), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, name in zip(axes, curves):
        for res, label, col, ls in [(curves[name], "до", C["gray"], "--"), (curves_after[name], "после", C["blue"], "-")]:
            xs = list(res["positions"]) + [res["T"]]
            ys = list(res["V"]) + [res["final_reward"]]
            ax.plot(xs, ys, color=col, ls=ls, marker="o", ms=5, label=label)
        ax.set(title=name, xlabel="номер токена", ylim=(-0.05, 1.1))
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(integer=True))
        ax.legend()
    axes[0].set_ylabel("V(s_t) ≈ шанс решить")
    fig.suptitle(f"V вдоль ответа на задачу {problem.numbers} → {problem.target}", fontsize=19, fontweight="bold")
    plt.tight_layout()
    plt.show()


# ── Этапы 7–8: группы и шаг под микроскопом ─────────────────────────────────

def plot_groups(df, group_adv, reward_correct, n_each=2):
    """Несколько групп ответов базовой модели и их преимущества: пустые, без верных и смешанные."""
    groups = df.groupby(["level", "problem"])["reward"].apply(list)
    rates = groups.apply(lambda r: np.mean(np.array(r) == reward_correct))
    chosen = []
    for cond in [rates == 1, rates == 0, (rates > 0) & (rates < 1)]:
        chosen += list(groups[cond].index[:n_each])
    chosen = chosen[:3 * n_each]
    fig, axes = plt.subplots(1, len(chosen), figsize=(max(12, 3.4 * len(chosen)), 4.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, key in zip(axes, chosen):
        r = np.array(groups[key])
        adv = group_adv(r)
        ax.bar(range(len(r)), adv, color=[C["blue"] if a > 0 else C["bad"] if a < 0 else C["gray"] for a in adv])
        for i, (ri, a) in enumerate(zip(r, adv)):     # подпись над столбцом: сдвиг в пунктах, а не в единицах Â
            ax.annotate(f"{ri:g}", (i, max(a, 0)), xytext=(0, 4), textcoords="offset points",
                        ha="center", va="bottom", fontsize=10, color=C["ink2"])
        ax.axhline(0, color=C["ink2"], lw=1)
        if len(set(r)) == 1:
            verdict = "все награды равны\n→ Â = 0, сигнала нет"
        elif r.max() < reward_correct:
            verdict = "верных нет,\nсигнал только от формата"
        else:
            verdict = "есть верные\nи неверные"
        ax.set_title(f"{key[0]} #{key[1]}: {verdict}", fontsize=13)
        ax.set_xticks([])
        ax.margins(y=0.25)
    axes[0].set_ylabel("преимущество Â")
    fig.suptitle("Группы ответов и их преимущества (над столбцом — награда)", fontsize=19, fontweight="bold")
    plt.tight_layout()
    plt.show()
    return groups


def plot_logprob_change(adv, delta):
    fig, ax = plt.subplots(figsize=(12, 5))
    order = np.argsort(adv)
    ax.bar(range(len(order)), delta[order], width=0.6,
           color=[C["blue"] if adv[i] > 0 else C["bad"] if adv[i] < 0 else C["gray"] for i in order])
    ax.set_xticks(range(len(order)), [f"#{i}\nÂ={adv[i]:+.2f}" for i in order], fontsize=12)
    ax.axhline(0, color=C["ink2"], lw=1)
    ax.set(ylabel="Δ средней log π на токен", title="Как изменилась вероятность ответов после одного шага")
    plt.tight_layout()
    plt.show()


# ── Этап 9: дашборд и время ─────────────────────────────────────────────────

DASH_PANELS = [("reward", "Средняя награда"), ("accuracy", "Точность и формат (обучение)"), ("eval", "Eval-точность (жадно)"),
               ("length", "Длина ответа, токенов"), ("entropy", "Энтропия, нат"), ("clip_frac", "Доля клипнутых токенов"),
               ("kl", "KL(π_θ ‖ π_ref)"), ("grad_norm", "Норма градиента"), ("zero_adv_frac", "Пустые группы")]
# вторая линия на панели: (ключ метрики, подпись основной линии, подпись второй)
DASH_EXTRA = {"accuracy": ("format_rate", "верно", "выражение разобрано"),
              "zero_adv_frac": ("batch_fill", "доля пустых", "заполнение батча")}


def smooth(y, w=5):
    return pd.Series(y, dtype=float).rolling(w, min_periods=1).mean().values


def draw_dashboard(history, evals, levels, title="Обучение GRPO"):
    fig, axes = plt.subplots(3, 3, figsize=(18, 11))
    steps = [h["step"] for h in history]
    for ax, (key, name) in zip(axes.flat, DASH_PANELS):
        if key == "eval":
            for lvl in levels:
                xs = [e["step"] for e in evals]
                ys = [e.get(f"eval_{lvl}", np.nan) for e in evals]
                ax.plot(xs, ys, marker="o", color=LEVEL_COLORS[lvl], label=lvl)
            ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
            top = np.nanmax([e.get(f"eval_{l}", 0) for e in evals for l in levels] + [0])
            ax.set_ylim(0, max(0.05, top * 1.15))
            if evals:
                ax.legend(fontsize=11, loc="upper left")
        else:
            ys = [h.get(key, np.nan) for h in history]
            ax.plot(steps, ys, color=C["blue"], lw=1, alpha=0.35)
            ax.plot(steps, smooth(ys), color=C["blue"], lw=2.5, label=DASH_EXTRA.get(key, (None, None))[1])
            extra = DASH_EXTRA.get(key)
            ys2 = [h.get(extra[0], np.nan) for h in history] if extra else []
            if ys2 and not np.all(np.isnan(ys2)):
                ax.plot(steps, smooth(ys2), color=C["orange"], lw=2, ls="--", label=extra[2])
                ax.legend(fontsize=11, loc="best")
                ys = ys + ys2
            if key in ("accuracy", "zero_adv_frac", "clip_frac"):
                ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
                ax.set_ylim(0, max(0.05, np.nanmax(ys + [0]) * 1.15))
            if key in ("kl", "grad_norm") and np.nanmax(ys + [0]) > 0:    # редкие выбросы не сплющивают график
                ax.set_yscale("log", nonpositive="mask")
                plain_log_ticks(ax.yaxis)
        ax.set_title(name, fontsize=15)
        ax.tick_params(which="both", labelsize=11)
    for ax in axes[-1]:
        ax.set_xlabel("шаг", fontsize=12)
    recent = [h["reward"] for h in history[-10:]]
    fig.suptitle(f"{title}: шаг {history[-1]['step'] + 1 if history else 0}, "
                 f"награда за последние {len(recent)} шагов {np.mean(recent) if recent else float('nan'):.2f}",
                 fontsize=19, fontweight="bold")
    plt.tight_layout()
    return fig


class Dashboard:
    """Дашборд, который перерисовывается на месте после каждого шага обучения."""

    def __init__(self, title, levels):
        self.title, self.levels = title, levels
        self.handle = display(HTML("<i>Ждём первый шаг обучения…</i>"), display_id=True)

    def update(self, history, evals):
        fig = draw_dashboard(history, evals, self.levels, self.title)
        self.handle.update(fig)
        plt.close(fig)


def show_dashboard(history, evals, levels, title):
    draw_dashboard(history, evals, levels, title)
    plt.show()


TIME_KEYS = [("time_генерация", "генерация", C["orange"]), ("time_логпробы", "логпробы π_old, π_ref", C["aqua"]),
             ("time_обучение", "forward + backward", C["blue"]), ("time_синхронизация", "синхронизация весов", C["violet"])]


def plot_timings(history, last=40):
    h = history[-last:]
    if not h:
        return
    total = max(1e-9, sum(r.get(k, 0) for r in h for k, _, _ in TIME_KEYS))
    fig, ax = plt.subplots(figsize=(14, 5))
    bottom = np.zeros(len(h))
    xs = [r["step"] for r in h]
    for key, name, col in TIME_KEYS:
        vals = np.array([r.get(key, 0.0) for r in h])
        ax.bar(xs, vals, bottom=bottom, color=col, label=f"{name}: {vals.sum() / total:.0%}",
               width=0.85, edgecolor="white", linewidth=0.5)
        bottom += vals
    ax.set(xlabel="шаг", ylabel="секунды", title="Время на шаг по фазам (в легенде — доля времени)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=12, frameon=False)
    plt.tight_layout()
    plt.show()


def feed_table(evals):
    df = pd.DataFrame([{"шаг": e["step"], "награда": e["feed_reward"], "ответ модели": one_line(e["feed_text"])}
                       for e in evals])
    return answers_table(df, text_cols=["ответ модели"], reward_col="награда")


# ── Этап 10: до и после ─────────────────────────────────────────────────────

def plot_pass_before_after(before, after, k, levels):
    fig, axes = plt.subplots(1, 2, figsize=(17, 5.5), sharey=True)
    x = np.arange(len(levels))
    for ax, col in zip(axes, ["pass@1", f"pass@{k}"]):
        for j, (name, df, color) in enumerate([("до", before, C["gray"]), ("после", after, C["blue"])]):
            bars = ax.bar(x + (j - 0.5) * 0.38, df[col], width=0.36, color=color, label=name)
            ax.bar_label(bars, labels=[f"{v:.0%}" for v in df[col]], fontsize=13, padding=3)
        ax.set_xticks(x, [levels[l]["title"] for l in levels])
        ax.yaxis.set_major_formatter(mpl.ticker.PercentFormatter(1.0))
        ax.set(title=col, ylim=(0, 1.1))
        ax.legend(loc="upper right")
    plt.tight_layout()
    plt.show()


def plot_reasons_before_after(before, after, levels):
    fig, axes = plt.subplots(2, 1, figsize=(13, 9))
    plot_reasons(before, levels, "До обучения", ax=axes[0])
    plot_reasons(after, levels, "После обучения", ax=axes[1])
    axes[0].get_legend().remove()
    plt.tight_layout()
    plt.show()


# ── Этап 11: сравнение с TRL ────────────────────────────────────────────────

def plot_trl_comparison(our_log, trl_log, cfg):
    """Наш GRPO и GRPOTrainer по числу увиденных ответов."""
    seqs_per_opt = cfg.prompts_per_step * cfg.group_size / cfg.num_minibatches
    ours_x = [(h["step"] + 1) * cfg.prompts_per_step * cfg.group_size for h in our_log]
    trl_x = [r["step"] * seqs_per_opt for r in trl_log]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    pairs = [("reward", "reward", "Средняя награда"), ("length", "completions/mean_length", "Длина ответа"),
             ("entropy", "entropy", "Энтропия")]
    for ax, (ours_key, trl_key, title) in zip(axes, pairs):
        ax.plot(ours_x, smooth([h.get(ours_key, np.nan) for h in our_log]), color=C["blue"], label="наш GRPO")
        ax.plot(trl_x, smooth([r.get(trl_key, np.nan) for r in trl_log], 2 * cfg.num_minibatches + 1),
                color=C["orange"], label="TRL GRPOTrainer")
        ax.set(title=title, xlabel="увиденных ответов")
        ax.legend(fontsize=12)
    plt.tight_layout()
    plt.show()
