"""Countdown (TinyZero's Countdown-Tasks-3to4) solutions: enumeration, canonical form, rendering, worked steps.

A problem gives 3 or 4 numbers and a target; a solution is an arithmetic expression with + - * / and parentheses that
uses every number exactly once and equals the target (ladder/sft/eval/math_grader.py grade_countdown).

Expression trees: a leaf is ``("n", value)``, an inner node ``(op, left, right)`` with op in ``+ - * /``.

Canonical form (``canonical``): two expressions are the same solution when they differ only by the order of the
operands of + and * or by how sums and products are grouped: a sum is the sorted multiset of its signed terms
(``a - (b - c)`` = ``a - b + c``), a product the sorted multiset of its factors and divisors (``a / (b / c)`` =
``a * c / b``). Distributivity is not applied: ``a * b + a * c`` and ``a * (b + c)`` are different solutions.

Enumeration (``solve``): every way to combine two of the remaining numbers with one operation, recursively (the
24-game search), deduplicated by canonical form; the first tree found represents its class (deterministic order).
``integer=True`` keeps only steps with non-negative integer results (exact division, no negative differences): the
solutions written out as SFT data, whose worked steps are whole numbers. ``integer=False`` allows any rational step:
the full solution set, the denominator of the eval's coverage.
"""

import ast
from fractions import Fraction
from typing import Dict, Iterator, List, Sequence, Tuple, Union

Number = Union[int, Fraction]
Tree = tuple
PREC = {"+": 1, "-": 1, "*": 2, "/": 2}


def fmt(v: Number) -> str:
    v = Fraction(v)
    return str(v.numerator) if v.denominator == 1 else f"{v.numerator}/{v.denominator}"


def value(t: Tree) -> Fraction:
    op = t[0]
    if op == "n":
        return Fraction(t[1])
    if op == "neg":
        return -value(t[1])
    a, b = value(t[1]), value(t[2])
    if op == "+":
        return a + b
    if op == "-":
        return a - b
    if op == "*":
        return a * b
    return a / b


def leaves(t: Tree) -> List[Number]:
    if t[0] == "n":
        return [t[1]]
    return [x for child in t[1:] for x in leaves(child)]


def canonical(t: Tree) -> str:
    """Order- and grouping-free string of an expression (see the module docstring)."""

    def terms(u: Tree, sign: int) -> List[Tuple[int, str]]:
        if u[0] == "+":
            return terms(u[1], sign) + terms(u[2], sign)
        if u[0] == "-":
            return terms(u[1], sign) + terms(u[2], -sign)
        if u[0] == "neg":
            return terms(u[1], -sign)
        return [(sign, canon(u))]

    def factors(u: Tree, exp: int) -> List[Tuple[int, str]]:
        if u[0] == "*":
            return factors(u[1], exp) + factors(u[2], exp)
        if u[0] == "/":
            return factors(u[1], exp) + factors(u[2], -exp)
        return [(exp, canon(u))]

    def canon(u: Tree) -> str:
        if u[0] == "n":
            return fmt(u[1])
        if u[0] in ("+", "-", "neg"):
            return "S(" + ",".join(sorted(("+" if s > 0 else "-") + c for s, c in terms(u, 1))) + ")"
        return "P(" + ",".join(sorted(("*" if e > 0 else "/") + c for e, c in factors(u, 1))) + ")"

    return canon(t)


def parse(expr: str) -> Tree:
    """Tree of a plain arithmetic expression (numbers, + - * /, parentheses, unary minus)."""
    ops = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}

    def conv(node: ast.AST) -> Tree:
        if isinstance(node, ast.Expression):
            return conv(node.body)
        if isinstance(node, ast.BinOp) and type(node.op) in ops:
            return (ops[type(node.op)], conv(node.left), conv(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            inner = conv(node.operand)
            return inner if isinstance(node.op, ast.UAdd) else ("neg", inner)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            v = Fraction(str(node.value))
            return ("n", int(v) if v.denominator == 1 else v)
        raise ValueError(f"not plain arithmetic: {ast.dump(node)}")

    return conv(ast.parse(expr, mode="eval"))


def render(t: Tree) -> str:
    """The expression with the parentheses it needs (operators spaced, as in the eval's examples)."""
    if t[0] == "n":
        return fmt(t[1])
    if t[0] == "neg":
        inner = render(t[1])
        return f"-({inner})" if t[1][0] != "n" else f"-{inner}"
    op, left, right = t
    ls, rs = render(left), render(right)
    if left[0] in PREC and PREC[left[0]] < PREC[op]:
        ls = f"({ls})"
    if right[0] == "neg" or (right[0] in PREC and (PREC[right[0]] < PREC[op]
                                                   or (PREC[right[0]] == PREC[op] and op in "-/"))):
        rs = f"({rs})"
    return f"{ls} {op} {rs}"


def steps(t: Tree) -> List[Tuple[Number, str, Number, Number]]:
    """(left value, op, right value, result) of every operation, children first, left to right."""
    out: List[Tuple[Number, str, Number, Number]] = []

    def walk(u: Tree) -> Fraction:
        if u[0] == "n":
            return Fraction(u[1])
        a, b = walk(u[1]), walk(u[2])
        r = value((u[0], ("n", a), ("n", b)))
        out.append((a, u[0], b, r))
        return r

    walk(t)
    return out


def _combine(a: Number, ta: Tree, b: Number, tb: Tree, integer: bool) -> Iterator[Tuple[Number, Tree]]:
    # + and *: the operand computed before comes first, so the equation reads in the order of the worked steps
    # (4 + 37 + 14 after 4 + 37 = 41, not 14 + 4 + 37); the canonical form is the same either way
    fa, fb = (tb, ta) if ta[0] == "n" and tb[0] != "n" else (ta, tb)
    yield a + b, ("+", fa, fb)
    yield a * b, ("*", fa, fb)
    if not integer or a >= b:
        yield a - b, ("-", ta, tb)
    if not integer or b >= a:
        yield b - a, ("-", tb, ta)
    if b != 0 and (not integer or a % b == 0):
        yield (a // b if integer else a / b), ("/", ta, tb)
    if a != 0 and (not integer or b % a == 0):
        yield (b // a if integer else b / a), ("/", tb, ta)


def solve(nums: Sequence[int], target: int, integer: bool = True) -> Dict[str, Tree]:
    """canonical form -> one tree, for every solution (insertion order = search order, deterministic)."""
    found: Dict[str, Tree] = {}
    goal = int(target) if integer else Fraction(int(target))

    def rec(items: List[Tuple[Number, Tree]]) -> None:
        if len(items) == 1:
            if items[0][0] == goal:
                found.setdefault(canonical(items[0][1]), items[0][1])
            return
        n = len(items)
        for i in range(n):
            for j in range(i + 1, n):
                (a, ta), (b, tb) = items[i], items[j]
                rest = items[:i] + items[i + 1:j] + items[j + 1:]
                for v, t in _combine(a, ta, b, tb, integer):
                    rec(rest + [(v, t)])

    start = [(int(x) if integer else Fraction(int(x)), ("n", int(x))) for x in nums]
    rec(start)
    return found


def numbers_text(nums: Sequence[int]) -> str:
    nums = [str(int(x)) for x in nums]
    return nums[0] if len(nums) == 1 else ", ".join(nums[:-1]) + " and " + nums[-1]


def solution_text(nums: Sequence[int], target: int, t: Tree) -> str:
    """A worked solution in the style of the eval's few-shot examples, ending in the boxed equation."""
    expr = render(t)
    lines = [f"We need to combine {numbers_text(nums)}, each exactly once, to get {int(target)}."]
    lines += [f"{fmt(a)} {op} {fmt(b)} = {fmt(r)}." for a, op, b, r in steps(t)]
    lines.append(f"So {expr} = {int(target)}, and every number is used once.")
    return "\n".join(lines) + f"\n\nThe final equation is \\boxed{{{expr}}}."
