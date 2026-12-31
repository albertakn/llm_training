"""Безопасный разбор и точное вычисление арифметических выражений, разбор причин ошибок, независимая проверка.

eval(text) выполнил бы любой код, который напишет модель. Поэтому разбираем выражение модулем ast
и разрешаем только целые числа, + − * / и скобки. Считаем в точных дробях (Fraction).
"""
import ast
import operator
import re
from fractions import Fraction

ALLOWED_CHARS = re.compile(r"^[0-9+\-*/()\s]*$")
BINOPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


class ExprError(ValueError):
    pass


def parse_expression(text):
    """Строка -> AST арифметического выражения. Бросает ExprError, если есть что-то лишнее."""
    text = text.strip().replace("×", "*").replace("·", "*").replace("÷", "/").replace("−", "-")
    if not text:
        raise ExprError("пустое выражение")
    if len(text) > 200:
        raise ExprError("слишком длинное выражение")
    if not ALLOWED_CHARS.match(text):
        raise ExprError("недопустимые символы")
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError:
        raise ExprError("синтаксическая ошибка")
    for node in ast.walk(tree):
        if isinstance(node, (ast.Expression, ast.BinOp, ast.UnaryOp, ast.USub) + tuple(BINOPS)):
            continue
        if isinstance(node, ast.Constant) and type(node.value) is int:
            continue
        raise ExprError(f"запрещённый элемент: {type(node).__name__}")
    return tree.body


def numbers_in(node):
    """Все числа-литералы выражения."""
    return [n.value for n in ast.walk(node) if isinstance(n, ast.Constant)]


def evaluate(node):
    """Точное значение выражения (Fraction)."""
    if isinstance(node, ast.Constant):
        return Fraction(node.value)
    if isinstance(node, ast.UnaryOp):
        return -evaluate(node.operand)
    left, right = evaluate(node.left), evaluate(node.right)
    if isinstance(node.op, ast.Div) and right == 0:
        raise ExprError("деление на ноль")
    return BINOPS[type(node.op)](left, right)


FAIL_REASONS = ["верно", "неверное значение", "неверные числа", "не выражение", "нет формата"]


def failure_reason(info):
    """Первая проваленная проверка из разложения награды (для статистики ошибок)."""
    if not info["format_ok"]:
        return "нет формата"
    if not info["parsed_ok"]:
        return "не выражение"
    if not info["numbers_ok"]:
        return "неверные числа"
    if not info["value_ok"]:
        return "неверное значение"
    return "верно"


def independent_verify(text, numbers, target, tol=1e-9):
    """Независимая проверка ответа: без ast и без регулярки из reward(), свой разбор выражения."""
    start, end = text.find("<answer>"), text.find("</answer>")
    if start < 0 or end < start or text.count("<answer>") != 1:
        return False
    expr = text[start + len("<answer>"):end].replace("×", "*").replace("÷", "/").replace("−", "-").replace("·", "*")
    tokens = re.findall(r"\d+|[-+*/()]|\S", expr)
    if any(t not in "+-*/()" and not t.isdigit() for t in tokens):
        return False
    if sorted(int(t) for t in tokens if t.isdigit()) != sorted(numbers):
        return False
    prec, out, ops, prev = {"+": 1, "-": 1, "*": 2, "/": 2, "neg": 3}, [], [], None
    for t in tokens:                                    # сортировочная станция -> обратная польская запись
        if t.isdigit():
            out.append(float(t))
        elif t == "(":
            ops.append(t)
        elif t == ")":
            while ops and ops[-1] != "(":
                out.append(ops.pop())
            if not ops:
                return False
            ops.pop()
        else:
            op = "neg" if t == "-" and (prev is None or prev in "+-*/(") else t
            while ops and ops[-1] != "(" and op != "neg" and prec[ops[-1]] >= prec[op]:
                out.append(ops.pop())
            ops.append(op)
        prev = t
    while ops:
        if ops[-1] == "(":
            return False
        out.append(ops.pop())
    stack = []
    try:
        for t in out:
            if isinstance(t, float):
                stack.append(t)
            elif t == "neg":
                stack.append(-stack.pop())
            else:
                b, a = stack.pop(), stack.pop()
                stack.append(a + b if t == "+" else a - b if t == "-" else a * b if t == "*" else a / b)
    except (IndexError, ZeroDivisionError):
        return False
    return len(stack) == 1 and abs(stack[0] - target) < tol
