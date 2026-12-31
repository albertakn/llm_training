"""Countdown как игра для этапа 2: действия, переходы, награда и рисунок дерева игры."""
import itertools
from dataclasses import dataclass

import matplotlib as mpl
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from .countdown import tv_moves
from .style import C, SEQ_CMAP, text_color


@dataclass(frozen=True)
class Action:
    a: int
    b: int
    op: str
    result: int

    def __str__(self):
        sym = {"+": "+", "-": "−", "*": "×", "/": "÷"}[self.op]
        return f"{self.a} {sym} {self.b} = {self.result}"


def legal_actions(state):
    """Все допустимые действия в состоянии (state — отсортированный кортеж чисел)."""
    actions, seen = [], set()
    for i, j in itertools.combinations(range(len(state)), 2):
        a, b = state[j], state[i]                  # a >= b, потому что кортеж отсортирован
        for op, v in tv_moves(a, b):
            if (a, b, op) not in seen:             # одинаковые числа дают одинаковые действия
                seen.add((a, b, op))
                actions.append(Action(a, b, op, v))
    return actions


def env_step(state, action):
    rest = list(state)
    rest.remove(action.a)
    rest.remove(action.b)
    return tuple(sorted(rest + [action.result]))


def is_terminal(state):
    return len(state) == 1


def toy_reward(next_state, target):
    """Награда за переход в состояние next_state: 1 только при победе."""
    return 1.0 if is_terminal(next_state) and next_state[0] == target else 0.0


def build_game_tree(state, target):
    G = nx.DiGraph()
    counter = itertools.count()

    def add(s, depth, parent=None, action=None):
        nid = next(counter)
        G.add_node(nid, state=s, depth=depth, terminal=is_terminal(s),
                   win=is_terminal(s) and s[0] == target)
        if parent is not None:
            G.add_edge(parent, nid, action=action)
        if not is_terminal(s):
            for a in legal_actions(s):
                add(env_step(s, a), depth + 1, nid, a)
        return nid

    add(state, 0)
    return G


def tree_layout(G, root=0, dx=1.0):
    pos, ys = {}, itertools.count()

    def place(n):
        kids = list(G.successors(n))
        y = -next(ys) if not kids else float(np.mean([place(k) for k in kids]))
        pos[n] = (G.nodes[n]["depth"] * dx, y)
        return y

    place(root)
    return pos


def draw_game_tree(state, target, V, Q, V_star, Q_star, figsize=(19, 13)):
    """Дерево игры: цвет узла — V^π, зелёные жирные рёбра — оптимальные ходы, у первых ходов подписаны Q и A."""
    G = build_game_tree(state, target)
    pos = tree_layout(G)
    norm = mpl.colors.Normalize(0, 1)
    fig, ax = plt.subplots(figsize=figsize)
    for u, v in G.edges:
        s, a = G.nodes[u]["state"], G.edges[u, v]["action"]
        k = legal_actions(s).index(a)
        optimal = Q_star[s][k] == 1.0
        (x0, y0), (x1, y1) = pos[u], pos[v]
        ax.plot([x0, x1], [y0, y1], color=C["good"] if optimal else C["axis"],
                lw=3.5 if optimal else 1.2, zorder=1)
        if G.nodes[u]["depth"] == 0:
            q, adv = Q[s][k], Q[s][k] - V[s]
            ax.text(x0 + 0.55 * (x1 - x0), y0 + 0.55 * (y1 - y0), f"{a}   Q={q:.2f}  A={adv:+.2f}",
                    fontsize=12, ha="center", va="center", zorder=3,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec=C["grid"]))
    for n, d in G.nodes(data=True):
        x, y = pos[n]
        if d["terminal"]:
            a = G.edges[next(G.predecessors(n)), n]["action"]
            fc = C["good"] if d["win"] else C["neutral"]
            ax.text(x, y, f"{a}" + ("  ✓" if d["win"] else ""), fontsize=12, ha="left", va="center",
                    color="white" if d["win"] else C["ink2"], zorder=4,
                    bbox=dict(boxstyle="round,pad=0.3", fc=fc, ec="none"))
        else:
            rgba = SEQ_CMAP(norm(V[d["state"]]))
            ax.text(x, y, f"{list(d['state'])}\nVπ={V[d['state']]:.2f}  V*={V_star[d['state']]:.0f}",
                    fontsize=13, ha="center", va="center", color=text_color(rgba), zorder=4,
                    bbox=dict(boxstyle="round,pad=0.4", fc=rgba, ec=C["ink2"], lw=0.8))
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=SEQ_CMAP)
    fig.colorbar(sm, ax=ax, fraction=0.02, pad=0.01, label="V^π(s) — шанс выиграть при случайной игре")
    ax.set_xlim(-0.25, 2.55)
    ax.axis("off")
    ax.set_title(f"Дерево игры: числа {list(state)}, цель {target}")
    plt.tight_layout()
    plt.show()
