"""Проверки кода урока, вынесенные из ноутбука.

    python tests/test_rl_lesson.py        # без pytest
    pytest tests/                         # или с pytest

Функция награды живёт в ноутбуке (её разбирают на уроке), поэтому тест берёт её код из исходника этапа 3.
"""
import random
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rl_lesson.config import LEVELS                                          # noqa: E402
from rl_lesson.countdown import make_datasets, random_problem, solve        # noqa: E402
from rl_lesson.expression import (ExprError, evaluate, independent_verify,  # noqa: E402
                                  numbers_in, parse_expression)

N0, T0 = (3, 7, 25), 46
# (ответ модели, числа, цель, ожидаемые (format, parsed, numbers, value), ожидаемая награда) — те же примеры, что в этапе 3
REWARD_CASES = [
    ("3 × 7 = 21, 21 + 25 = 46.\n<answer>25 + 3 * 7</answer>", N0, T0, (1, 1, 1, 1), 1.0),
    ("<answer>(7 × 3) + 25</answer>", N0, T0, (1, 1, 1, 1), 1.0),
    ("<answer>3 - 7 + 25</answer>", N0, 21, (1, 1, 1, 1), 1.0),
    ("<answer>25 + 7 - 3</answer>", N0, T0, (1, 1, 1, 0), 0.1),
    ("<answer>25 + 25 - 7 + 3</answer>", N0, T0, (1, 1, 0, 1), 0.1),
    ("<answer>25 + 3 * 7 + 0</answer>", N0, T0, (1, 1, 0, 1), 0.1),
    ("<answer>25 + 21</answer>", N0, T0, (1, 1, 0, 1), 0.1),
    ("<answer>46</answer>", N0, T0, (1, 1, 0, 1), 0.1),
    ("Ответ: 25 + 3 * 7 = 46", N0, T0, (0, 0, 0, 0), 0.0),
    ("<answer>25 + 3 + 7</answer> или <answer>25 + 3 * 7</answer>", N0, T0, (0, 0, 0, 0), 0.0),
    ("<answer>25 + 3 * 7 = 46</answer>", N0, T0, (1, 0, 0, 0), 0.0),
    ("<answer>7**2 - 3</answer>", N0, T0, (1, 0, 0, 0), 0.0),
    ("<answer>__import__('os').system('ls')</answer>", N0, T0, (1, 0, 0, 0), 0.0),
    ("<answer>(8 + 20) / 3</answer>", (3, 8, 20), 9, (1, 1, 1, 0), 0.1),
    ("<answer>8 / (5 - 5)</answer>", (5, 5, 8), 18, (1, 1, 1, 0), 0.1),
]


def notebook_reward():
    """Код ячейки с функцией reward из tools/notebook_src/03_reward.nb."""
    src = (ROOT / "tools" / "notebook_src" / "03_reward.nb").read_text(encoding="utf-8")
    cell = next(c for c in src.split("#%% code\n") if "def reward(" in c).split("#%% md")[0]
    ns = dict(re=re, Counter=Counter, ExprError=ExprError, parse_expression=parse_expression,
              numbers_in=numbers_in, evaluate=evaluate, cfg=SimpleNamespace(reward_correct=1.0, reward_format=0.1))
    exec(cell.split("\nreward(")[0], ns)
    return ns["reward"]


def test_reward_cases():
    reward = notebook_reward()
    for text, nums, tgt, flags, expected in REWARD_CASES:
        info = reward(text, nums, tgt)
        got = tuple(int(info[k]) for k in ("format_ok", "parsed_ok", "numbers_ok", "value_ok"))
        assert got == flags, f"{text!r}: флаги {got}, ожидалось {flags}"
        assert info["reward"] == expected, f"{text!r}: награда {info['reward']}, ожидалось {expected}"


def test_parser_rejects_everything_else():
    for bad in ["", "2.5 + 1", "0x1F", "1_000", "5 // 2", "abs(-3)", "+3", "(1 + 2", "3 % 2"]:
        try:
            parse_expression(bad)
        except ExprError:
            continue
        raise AssertionError(f"разборщик пропустил {bad!r}")


def test_independent_verify_agrees_with_reward():
    for text, nums, tgt, _, expected in REWARD_CASES:
        assert independent_verify(text, nums, tgt) == (expected == 1.0), text


def test_generated_problems_are_solvable():
    rng = random.Random(0)
    for level, spec in LEVELS.items():
        for _ in range(100):
            p = random_problem(rng, level, **spec)
            assert solve(p.numbers, p.target), p
            assert parse_expression(p.solution) and evaluate(parse_expression(p.solution)) == p.target, p


def test_eval_and_train_do_not_overlap():
    eval_sets, train_pools = make_datasets(LEVELS, 50, 200, seed=1)
    eval_keys = {p.key for ps in eval_sets.values() for p in ps}
    assert not eval_keys & {p.key for ps in train_pools.values() for p in ps}


if __name__ == "__main__":
    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_")]
    for name, fn in tests:
        fn()
        print("ok ", name)
    print(f"Все тесты пройдены: {len(tests)}")
