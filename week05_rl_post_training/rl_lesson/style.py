"""Цвета, единый стиль графиков и подсветка токенов (show_tokens)."""
import html

import matplotlib as mpl
import numpy as np
from IPython.display import HTML, display

PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
C = dict(blue=PALETTE[0], orange=PALETTE[1], aqua=PALETTE[2], yellow=PALETTE[3],
         magenta=PALETTE[4], green=PALETTE[5], violet=PALETTE[6], red=PALETTE[7],
         good="#0ca30c", bad="#d03b3b", warn="#fab219", gray="#898781",
         ink="#0b0b0b", ink2="#52514e", grid="#e1e0d9", axis="#c3c2b7", neutral="#f0efec")
LEVEL_COLORS = {"easy": C["blue"], "medium": C["orange"], "hard": C["aqua"]}
SEQ_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "seq_blue", ["#cde2fb", "#86b6ef", "#3987e5", "#256abf", "#184f95", "#0d366b"])
DIV_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "div_red_blue", [C["bad"], "#f2a3a3", C["neutral"], "#86b6ef", C["blue"]])


def apply_style():
    mpl.rcParams.update({
        # размеры и шрифты
        "figure.figsize": (11, 5.5), "figure.dpi": 100, "savefig.dpi": 150,
        "font.size": 18, "axes.titlesize": 19, "axes.titleweight": "bold", "axes.labelsize": 16,
        "xtick.labelsize": 14, "ytick.labelsize": 14, "legend.fontsize": 14, "legend.title_fontsize": 16,
        # цвета
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "figure.facecolor": "white", "axes.facecolor": "white",
        "text.color": ".15", "axes.labelcolor": ".15", "xtick.color": ".15", "ytick.color": ".15",
        "axes.edgecolor": C["axis"], "axes.linewidth": 1.875,
        "axes.spines.top": False, "axes.spines.right": False,
        # сетка под данными
        "axes.grid": True, "axes.axisbelow": True, "grid.color": C["grid"], "grid.linewidth": 0.8,
        "xtick.bottom": False, "ytick.left": False,
        # линии и столбцы
        "lines.linewidth": 2.5, "lines.markersize": 8, "lines.solid_capstyle": "round",
        "patch.edgecolor": "white", "patch.force_edgecolor": True, "patch.linewidth": 1.5,
        # токены вроде '$$' в подписях — обычный текст, а не формулы
        "text.parse_math": False,
    })


apply_style()


def plain_log_ticks(axis):
    """Подписи логарифмической оси обычным текстом (1, 10, 100…): формулы в подписях отключены."""
    axis.set_major_formatter(mpl.ticker.LogFormatter())
    axis.set_minor_formatter(mpl.ticker.LogFormatter(labelOnlyBase=False))


def text_color(rgba):
    """Чёрный или белый текст — что лучше читается на фоне rgba."""
    r, g, b = rgba[:3]
    return "#0b0b0b" if 0.299 * r + 0.587 * g + 0.114 * b > 0.55 else "#ffffff"


def show_tokens(tokens, values, cmap=SEQ_CMAP, title=None, vmin=None, vmax=None,
                center=None, label="значение", fmt=".3f", display_now=True):
    """Подсветка токенов фоном по значениям (наведите мышку на токен, чтобы увидеть число).

    tokens — список строк, values — числа той же длины (NaN = без подсветки).
    center — для расходящейся шкалы (например, преимущество: центр 0).
    """
    values = np.asarray(values, dtype=float)
    if len(tokens) != len(values):
        raise ValueError(f"токенов {len(tokens)}, значений {len(values)}")
    finite = values[np.isfinite(values)]
    if center is not None:
        m = np.abs(finite - center).max() if len(finite) else 1.0
        m = m if m > 0 else 1.0
        vmin, vmax = center - m, center + m
    vmin = finite.min() if vmin is None and len(finite) else (vmin if vmin is not None else 0.0)
    vmax = finite.max() if vmax is None and len(finite) else (vmax if vmax is not None else 1.0)
    if vmax <= vmin:
        vmax = vmin + 1e-9
    cmap = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)

    spans = []
    for tok, v in zip(tokens, values):
        shown = html.escape(tok).replace("\n", "↵<br>")
        tip = html.escape(f"{label}: {v:{fmt}}  |  токен: {tok!r}", quote=True)
        if np.isfinite(v):
            rgba = cmap(norm(v))
            bg, fg = mpl.colors.to_hex(rgba), text_color(rgba)
        else:
            bg, fg = "transparent", "#0b0b0b"
        spans.append(f'<span title="{tip}" style="background:{bg};color:{fg};'
                     f'padding:1px 1px;margin:0 0px;border-radius:3px">{shown}</span>')
    stops = ", ".join(mpl.colors.to_hex(cmap(x)) for x in np.linspace(0, 1, 7))
    legend = (f'<div style="display:flex;align-items:center;gap:8px;font-size:13px;margin-top:6px">'
              f'<span>{vmin:{fmt}}</span><span style="width:180px;height:12px;border-radius:3px;'
              f'background:linear-gradient(90deg,{stops})"></span><span>{vmax:{fmt}}</span>'
              f'<span style="color:#52514e">— {label}</span></div>')
    head = f'<div style="font-weight:bold;font-size:16px;margin-bottom:4px">{html.escape(title)}</div>' if title else ""
    body = ('<div style="font-family:Menlo,Consolas,monospace;font-size:15px;line-height:1.9;'
            'white-space:pre-wrap;border:1px solid #e1e0d9;border-radius:6px;padding:10px">'
            + "".join(spans) + "</div>")
    out = HTML(head + body + legend)
    if display_now:
        display(out)
        return None
    return out
