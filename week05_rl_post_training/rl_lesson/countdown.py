"""Задачи Countdown: выражения-деревья, ходы по правилам, генератор задач, решатель перебором, наборы данных."""
import random
from dataclasses import dataclass


@dataclass(frozen=True)
class Problem:
    numbers: tuple      # числа в том порядке, в котором их увидит модель
    target: int         # цель
    level: str          # уровень сложности
    solution: str = ""  # одно из решений

    @property
    def key(self):
        """Задачи с одинаковым набором чисел и целью считаем одинаковыми."""
        return (tuple(sorted(self.numbers)), self.target)


PREC = {"+": 1, "-": 1, "*": 2, "/": 2}


def expr_to_str(e, parent_op=None, is_right=False):
    """Дерево (op, left, right) или число -> строка с минимумом скобок."""
    if isinstance(e, int):
        return str(e)
    op, left, right = e
    s = f"{expr_to_str(left, op, False)} {op} {expr_to_str(right, op, True)}"
    if parent_op is not None:
        p, pp = PREC[op], PREC[parent_op]
        if p < pp or (is_right and p == pp and parent_op in "-/"):
            s = f"({s})"
    return s


def tv_moves(a, b):
    """Все допустимые результаты операции над числами a и b по классическим правилам.

    Возвращает список пар (операция, результат): вычитаем меньшее из большего, делим только нацело.
    """
    if a < b:
        a, b = b, a
    moves = [("+", a + b), ("*", a * b)]
    if a > b:
        moves.append(("-", a - b))
    if a % b == 0:
        moves.append(("/", a // b))
    return moves


def random_problem(rng, level, n, lo, hi, max_target, max_value=1000, **_):
    """Задача «с конца»: случайно объединяем пары чисел, пока не останется одно — оно и есть цель."""
    while True:
        nums = [rng.randint(lo, hi) for _ in range(n)]
        items = [(x, x) for x in nums]          # (дерево, значение)
        while len(items) > 1:
            i, j = rng.sample(range(len(items)), 2)
            (ta, a), (tb, b) = items[i], items[j]
            if a < b:
                (ta, a), (tb, b) = (tb, b), (ta, a)
            moves = [(op, v) for op, v in tv_moves(a, b)
                     if v <= max_value and not (op in "*/" and b == 1)]
            op, v = rng.choice(moves)           # "+" есть всегда, так что moves не пуст
            items = [it for k, it in enumerate(items) if k not in (i, j)] + [((op, ta, tb), v)]
        tree, target = items[0]
        if 1 <= target <= max_target and target not in nums:
            rng.shuffle(nums)
            return Problem(tuple(nums), target, level, expr_to_str(tree))


def solve(numbers, target):
    """Все решения по классическим правилам (как строки, без повторов)."""
    solutions = set()

    def rec(items):
        if len(items) == 1:
            if items[0][1] == target:
                solutions.add(expr_to_str(items[0][0]))
            return
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                rest = items[:i] + items[i + 1:j] + items[j + 1:]
                (ta, a), (tb, b) = items[i], items[j]
                if a < b:
                    (ta, a), (tb, b) = (tb, b), (ta, a)
                for op, v in tv_moves(a, b):
                    rec(rest + [((op, ta, tb), v)])

    rec([(x, x) for x in numbers])
    return sorted(solutions, key=lambda s: (len(s), s))


def make_datasets(levels, n_eval, n_train, seed):
    """Eval-задачи (фиксированные) и пулы обучающих задач; одинаковые задачи в оба набора не попадают."""
    eval_sets, seen = {}, set()
    rng = random.Random(seed)
    for level, spec in levels.items():
        probs = []
        while len(probs) < n_eval:
            p = random_problem(rng, level, **spec)
            if p.key not in seen:
                seen.add(p.key)
                probs.append(p)
        eval_sets[level] = probs

    rng = random.Random(seed + 1)
    train_pools = {}
    for level, spec in levels.items():
        probs, keys, attempts = [], set(), 0
        while len(probs) < n_train and attempts < 30 * n_train:
            attempts += 1
            p = random_problem(rng, level, **spec)
            if p.key not in seen and p.key not in keys:
                keys.add(p.key)
                probs.append(p)
        train_pools[level] = probs
    return eval_sets, train_pools


def count_solutions(problems):
    return [len(solve(p.numbers, p.target)) for p in problems]
