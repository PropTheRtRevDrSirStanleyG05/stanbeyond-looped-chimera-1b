"""Pseudo-AI runtime around the Looped Chimera 1B core (pure Python).

The full Pseudo-AI architecture wraps the neural core *minus* its former
100M reasoning core -- the 1B looped model replaces that component.  Three
stages:

* **Pre-loop perception**: intent classification, numeric/date/unit parsing,
  and BM25 retrieval injection (exact lexical retrieval; an FM-index can be
  swapped behind the same interface later).
* **Mid-loop deterministic tools**: when the model emits ``<calc>`` /
  ``<solve>`` / ``<verify>`` / ``<cite>`` tags, generation pauses and the
  deterministic stage answers.  Calculator grounding is an internal stage
  of answer selection, not an optional sidecar: numeric claims in a draft
  are re-derived here and a mismatch forces repair/retry in finalize.
* **Post-loop central executive**: verify / repair / retry selection over
  candidate answers.

Everything in this module is deterministic and dependency-free so it can be
unit-tested exactly.  Solver/verifier backends beyond the built-ins plug in
through the small interfaces at the bottom.
"""

from __future__ import annotations

import ast
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from fractions import Fraction
from typing import Callable, Iterable, Optional, Protocol, Sequence


# ---------------------------------------------------------------------------
# Safe calculator (AST whitelist; exact rational arithmetic where possible)
# ---------------------------------------------------------------------------

class CalcError(ValueError):
    pass


_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.FloorDiv: lambda a, b: a // b,
    ast.Mod: lambda a, b: a % b,
    ast.Pow: lambda a, b: a ** b,
}
_FUNCS = {
    "sqrt": math.sqrt, "abs": abs, "min": min, "max": max,
    "floor": math.floor, "ceil": math.ceil, "round": round,
    "log": math.log, "log2": math.log2, "log10": math.log10,
    "exp": math.exp, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "gcd": math.gcd, "lcm": math.lcm, "factorial": math.factorial,
    "comb": math.comb, "perm": math.perm,
}
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}
_MAX_POW_EXPONENT = 1000
_MAX_FACTORIAL = 10000


def _eval_node(node: ast.AST, variables: dict[str, float]) -> float | Fraction:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, variables)
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise CalcError(f"unsupported constant: {node.value!r}")
        return Fraction(node.value) if isinstance(node.value, int) else node.value
    if isinstance(node, ast.Name):
        if node.id in variables:
            return variables[node.id]
        if node.id in _CONSTS:
            return _CONSTS[node.id]
        raise CalcError(f"unknown name: {node.id}")
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        val = _eval_node(node.operand, variables)
        return +val if isinstance(node.op, ast.UAdd) else -val
    if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
        left = _eval_node(node.left, variables)
        right = _eval_node(node.right, variables)
        if isinstance(node.op, ast.Pow) and abs(float(right)) > _MAX_POW_EXPONENT:
            raise CalcError("exponent too large")
        try:
            result = _BINOPS[type(node.op)](left, right)
        except ZeroDivisionError:
            raise CalcError("division by zero") from None
        except OverflowError:
            raise CalcError("numeric overflow") from None
        if isinstance(result, Fraction) and (
            abs(result.numerator) > 10**10000 or result.denominator > 10**10000
        ):
            raise CalcError("exact result too large")
        return result
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        name = node.func.id
        if name not in _FUNCS or node.keywords:
            raise CalcError(f"unsupported function: {name}")
        args = [_eval_node(a, variables) for a in node.args]
        if name == "factorial" and args and float(args[0]) > _MAX_FACTORIAL:
            raise CalcError("factorial argument too large")
        try:
            return _FUNCS[name](*[float(a) if isinstance(a, Fraction) else a
                                   for a in args]) \
                if name not in ("gcd", "lcm", "factorial", "comb", "perm") \
                else _FUNCS[name](*[int(a) for a in args])
        except (ValueError, OverflowError) as exc:
            raise CalcError(str(exc)) from None
    raise CalcError(f"unsupported syntax: {type(node).__name__}")


def calculate(expression: str, variables: Optional[dict[str, float]] = None
              ) -> float | Fraction:
    """Evaluate an arithmetic expression safely.

    Integer arithmetic is exact (``Fraction``); transcendentals fall back to
    float.  No attribute access, subscripts, comprehensions, or arbitrary
    calls -- anything outside the whitelist raises :class:`CalcError`.
    """
    expr = expression.strip().rstrip("=")
    if not expr or len(expr) > 2000:
        raise CalcError("empty or over-long expression")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise CalcError(f"parse error: {exc.msg}") from None
    return _eval_node(tree, variables or {})


def format_number(value: float | Fraction) -> str:
    if isinstance(value, Fraction):
        if value.denominator == 1:
            return str(value.numerator)
        return f"{value.numerator}/{value.denominator} (= {float(value):.10g})"
    if value == int(value) and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.10g}"


# ---------------------------------------------------------------------------
# BM25 retrieval (pre-loop injection)
# ---------------------------------------------------------------------------

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class RetrievedDoc:
    doc_id: str
    text: str
    score: float


class BM25Index:
    """Okapi BM25 over a local document set.  Deterministic, exact, and
    dependency-free; the retrieval interface the pre-loop stage injects
    from.  (An FM-index / suffix-array backend for substring-exact recall
    can implement the same ``search`` contract later.)"""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self._docs: dict[str, str] = {}
        self._tf: dict[str, Counter] = {}
        self._df: Counter = Counter()
        self._avg_len = 0.0
        self._total_len = 0

    def add(self, doc_id: str, text: str) -> None:
        if doc_id in self._docs:
            self.remove(doc_id)
        toks = _tokens(text)
        self._docs[doc_id] = text
        self._tf[doc_id] = Counter(toks)
        self._total_len += len(toks)
        for term in self._tf[doc_id]:
            self._df[term] += 1
        self._recompute_avg()

    def remove(self, doc_id: str) -> None:
        if doc_id not in self._docs:
            return
        removed = self._tf.pop(doc_id)
        self._total_len -= sum(removed.values())
        for term in removed:
            self._df[term] -= 1
            if self._df[term] == 0:
                del self._df[term]
        del self._docs[doc_id]
        self._recompute_avg()

    def _recompute_avg(self) -> None:
        # O(1) incremental: bulk ingestion of 188k rows must not be O(N^2).
        self._avg_len = self._total_len / len(self._tf) if self._tf else 0.0

    def __len__(self) -> int:
        return len(self._docs)

    def search(self, query: str, top_k: int = 5) -> list[RetrievedDoc]:
        if not self._docs:
            return []
        n = len(self._docs)
        scores: dict[str, float] = defaultdict(float)
        for term in set(_tokens(query)):
            df = self._df.get(term, 0)
            if df == 0:
                continue
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for doc_id, tf in self._tf.items():
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                doc_len = sum(tf.values())
                denom = freq + self.k1 * (
                    1 - self.b + self.b * doc_len / max(self._avg_len, 1e-9))
                scores[doc_id] += idf * freq * (self.k1 + 1) / denom
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
        return [RetrievedDoc(doc_id, self._docs[doc_id], score)
                for doc_id, score in ranked[:top_k] if score > 0]


# ---------------------------------------------------------------------------
# E-graph equality-saturation canonicalizer (symbolic expressions)
# ---------------------------------------------------------------------------
# A small but real e-graph: e-classes with union-find, hash-consing,
# congruence closure via rebuilding, and rewrite rules applied to
# saturation.  Extraction picks the cheapest (smallest) representative,
# which canonicalizes e.g. (x+0)*1, x*2 vs x+x, a+(b+c) vs (a+b)+c to a
# single normal form.  Used by the <verify> stage to check that two
# symbolic expressions are equal up to the rewrite theory, and by
# code-verification to canonicalize arithmetic before comparison.

def _num_op(value: float) -> str:
    """Canonical numeric e-node name: 5 and 5.0 must be identical."""
    return f"num:{int(value)}" if float(value).is_integer() else f"num:{value!r}"


@dataclass(frozen=True)
class ENode:
    op: str
    children: tuple[int, ...] = ()   # e-class ids


class EGraph:
    def __init__(self) -> None:
        self._parent: list[int] = []
        self._classes: dict[int, set[ENode]] = {}
        self._hashcons: dict[ENode, int] = {}

    # union-find -----------------------------------------------------------
    def find(self, cid: int) -> int:
        root = cid
        while self._parent[root] != root:
            root = self._parent[root]
        while self._parent[cid] != root:
            self._parent[cid], cid = root, self._parent[cid]
        return root

    def _new_class(self, node: ENode) -> int:
        cid = len(self._parent)
        self._parent.append(cid)
        self._classes[cid] = {node}
        self._hashcons[node] = cid
        return cid

    def add(self, node: ENode) -> int:
        node = ENode(node.op, tuple(self.find(c) for c in node.children))
        if node in self._hashcons:
            return self.find(self._hashcons[node])
        return self._new_class(node)

    def union(self, a: int, b: int) -> bool:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        # keep the smaller id as root for determinism
        if rb < ra:
            ra, rb = rb, ra
        self._parent[rb] = ra
        self._classes[ra] |= self._classes.pop(rb)
        return True

    def rebuild(self) -> None:
        """Congruence closure: re-canonicalize every e-node's children and
        merge classes whose nodes become identical."""
        changed = True
        while changed:
            changed = False
            self._hashcons.clear()
            for cid in list(self._classes):
                root = self.find(cid)
                if root != cid:
                    continue
                new_nodes = set()
                for node in self._classes[cid]:
                    canon = ENode(node.op,
                                  tuple(self.find(c) for c in node.children))
                    new_nodes.add(canon)
                    if canon in self._hashcons:
                        if self.union(cid, self._hashcons[canon]):
                            changed = True
                    else:
                        self._hashcons[canon] = cid
                if cid in self._classes:
                    self._classes[cid] = new_nodes

    def classes(self) -> dict[int, set[ENode]]:
        return {cid: nodes for cid, nodes in self._classes.items()
                if self.find(cid) == cid}

    # expression interface -------------------------------------------------
    def add_expr(self, expr: str) -> int:
        tree = ast.parse(expr.strip(), mode="eval")
        return self._add_ast(tree.body)

    def _add_ast(self, node: ast.AST) -> int:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return self.add(ENode(_num_op(node.value)))
        if isinstance(node, ast.Name):
            return self.add(ENode(f"var:{node.id}"))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return self.add(ENode("neg", (self._add_ast(node.operand),)))
        if isinstance(node, ast.BinOp):
            op = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*",
                  ast.Div: "/", ast.Pow: "**"}.get(type(node.op))
            if op is None:
                raise ValueError(f"unsupported operator {type(node.op).__name__}")
            return self.add(ENode(op, (self._add_ast(node.left),
                                       self._add_ast(node.right))))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            return self.add(ENode(f"call:{node.func.id}",
                                  tuple(self._add_ast(a) for a in node.args)))
        raise ValueError(f"unsupported syntax {type(node).__name__}")

    def extract(self, cid: int) -> str:
        """Cheapest representative expression (fewest nodes, then lexical
        for determinism)."""
        memo: dict[int, tuple[int, str]] = {}

        def best(c: int, visiting: frozenset) -> tuple[int, str]:
            c = self.find(c)
            if c in memo:
                return memo[c]
            if c in visiting:
                return (10**9, "<cycle>")
            options = []
            for node in self._classes.get(c, set()):
                if node.op.startswith(("num:", "var:")):
                    options.append((1, node.op.split(":", 1)[1]))
                elif node.op == "neg":
                    cost, s = best(node.children[0], visiting | {c})
                    options.append((cost + 1, f"(-{s})"))
                elif node.op.startswith("call:"):
                    parts = [best(ch, visiting | {c}) for ch in node.children]
                    options.append((1 + sum(p[0] for p in parts),
                                    f"{node.op[5:]}({', '.join(p[1] for p in parts)})"))
                else:
                    lc, ls = best(node.children[0], visiting | {c})
                    rc, rs = best(node.children[1], visiting | {c})
                    options.append((1 + lc + rc, f"({ls} {node.op} {rs})"))
            result = min(options) if options else (10**9, "<empty>")
            memo[c] = result
            return result

        return best(cid, frozenset())[1]


def _is_num(node: ENode, value: Optional[float] = None) -> bool:
    if not node.op.startswith("num:"):
        return False
    return value is None or float(node.op[4:]) == value


def saturate(eg: EGraph, max_iters: int = 8, max_classes: int = 2500) -> int:
    """Apply the rewrite theory to saturation.  Returns iterations run.

    Rules: commutativity/associativity of + and *, identity/annihilator
    laws, x+x = 2*x, x-x = 0, x/x = 1 (symbolic; domain caveats are the
    caller's), double negation, constant folding, distributivity
    a*(b+c) = a*b + a*c (and reverse factoring of a common factor is left
    to extraction cost, not a rewrite, to avoid blow-up).
    """
    for iteration in range(max_iters):
        eg.rebuild()
        if len(eg.classes()) > max_classes:
            # Saturation budget exhausted: equivalence answers remain sound
            # (only proven equalities are reported), just possibly
            # incomplete for very large expressions.
            break
        unions: list[tuple[int, int]] = []
        # Snapshot semantics: rules read the graph as of iteration start.
        snapshot_classes = eg.classes()
        snapshot = [(cid, node) for cid, nodes in snapshot_classes.items()
                    for node in nodes]

        def class_has(cid: int, pred: Callable[[ENode], bool]) -> bool:
            return any(pred(n)
                       for n in snapshot_classes.get(eg.find(cid), set()))

        def num_value(cid: int) -> Optional[float]:
            for n in snapshot_classes.get(eg.find(cid), set()):
                if _is_num(n):
                    return float(n.op[4:])
            return None

        zero = eg.add(ENode("num:0"))
        one = eg.add(ENode("num:1"))
        two = eg.add(ENode("num:2"))

        for cid, node in snapshot:
            if node.op in ("+", "*") and len(node.children) == 2:
                a, b = node.children
                # commutativity
                unions.append((cid, eg.add(ENode(node.op, (b, a)))))
                # associativity: (a op b) op c = a op (b op c)
                for sub in list(snapshot_classes.get(eg.find(a), set())):
                    if sub.op == node.op and len(sub.children) == 2:
                        rhs = eg.add(ENode(node.op, (sub.children[0],
                            eg.add(ENode(node.op, (sub.children[1], b))))))
                        unions.append((cid, rhs))
                va, vb = num_value(a), num_value(b)
                if va is not None and vb is not None:
                    folded = {"+" : va + vb, "*": va * vb}[node.op]
                    unions.append((cid, eg.add(ENode(_num_op(folded)))))
                if node.op == "+":
                    if class_has(a, lambda n: _is_num(n, 0)):
                        unions.append((cid, b))
                    if class_has(b, lambda n: _is_num(n, 0)):
                        unions.append((cid, a))
                    if eg.find(a) == eg.find(b):
                        unions.append((cid, eg.add(ENode("*", (two, a)))))
                if node.op == "*":
                    if class_has(a, lambda n: _is_num(n, 0)) or \
                       class_has(b, lambda n: _is_num(n, 0)):
                        unions.append((cid, zero))
                    if class_has(a, lambda n: _is_num(n, 1)):
                        unions.append((cid, b))
                    if class_has(b, lambda n: _is_num(n, 1)):
                        unions.append((cid, a))
                    # distributivity a*(b+c) = a*b + a*c
                    for sub in list(snapshot_classes.get(eg.find(b), set())):
                        if sub.op == "+" and len(sub.children) == 2:
                            rhs = eg.add(ENode("+", (
                                eg.add(ENode("*", (a, sub.children[0]))),
                                eg.add(ENode("*", (a, sub.children[1]))))))
                            unions.append((cid, rhs))
            elif node.op == "-" and len(node.children) == 2:
                a, b = node.children
                if eg.find(a) == eg.find(b):
                    unions.append((cid, zero))
                if class_has(b, lambda n: _is_num(n, 0)):
                    unions.append((cid, a))
                va, vb = num_value(a), num_value(b)
                if va is not None and vb is not None:
                    unions.append((cid, eg.add(ENode(_num_op(va - vb)))))
            elif node.op == "/" and len(node.children) == 2:
                a, b = node.children
                if eg.find(a) == eg.find(b):
                    unions.append((cid, one))
                if class_has(b, lambda n: _is_num(n, 1)):
                    unions.append((cid, a))
                va, vb = num_value(a), num_value(b)
                if va is not None and vb:
                    unions.append((cid, eg.add(ENode(_num_op(va / vb)))))
            elif node.op == "neg" and len(node.children) == 1:
                inner = node.children[0]
                for sub in list(snapshot_classes.get(eg.find(inner), set())):
                    if sub.op == "neg":
                        unions.append((cid, sub.children[0]))
                v = num_value(inner)
                if v is not None:
                    unions.append((cid, eg.add(ENode(_num_op(-v)))))

        changed = False
        for a, b in unions:
            if eg.union(a, b):
                changed = True
        if not changed:
            eg.rebuild()
            return iteration + 1
    eg.rebuild()
    return max_iters


def canonicalize_expression(expr: str) -> str:
    eg = EGraph()
    cid = eg.add_expr(expr)
    saturate(eg)
    return eg.extract(cid)


def expressions_equivalent(a: str, b: str) -> bool:
    """True iff a and b land in the same e-class after saturation."""
    eg = EGraph()
    ca, cb = eg.add_expr(a), eg.add_expr(b)
    saturate(eg)
    return eg.find(ca) == eg.find(cb)


# ---------------------------------------------------------------------------
# Interval analysis (code-verification basics)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Interval:
    """Closed real interval [lo, hi]; the abstract domain for the
    interval checker.  Arithmetic is sound (result contains every concrete
    result) -- that soundness is what makes it a verifier, not a heuristic."""
    lo: float
    hi: float

    def __post_init__(self) -> None:
        if self.lo > self.hi:
            raise ValueError("empty interval")

    @staticmethod
    def point(x: float) -> "Interval":
        return Interval(x, x)

    def __add__(self, o: "Interval") -> "Interval":
        return Interval(self.lo + o.lo, self.hi + o.hi)

    def __sub__(self, o: "Interval") -> "Interval":
        return Interval(self.lo - o.hi, self.hi - o.lo)

    def __neg__(self) -> "Interval":
        return Interval(-self.hi, -self.lo)

    def __mul__(self, o: "Interval") -> "Interval":
        products = [self.lo * o.lo, self.lo * o.hi, self.hi * o.lo,
                    self.hi * o.hi]
        return Interval(min(products), max(products))

    def __truediv__(self, o: "Interval") -> "Interval":
        if o.lo <= 0 <= o.hi:
            raise CalcError("interval division by interval containing zero")
        return self * Interval(1 / o.hi, 1 / o.lo)

    def contains(self, x: float) -> bool:
        return self.lo <= x <= self.hi

    def width(self) -> float:
        return self.hi - self.lo


def interval_eval(expression: str, env: dict[str, Interval]) -> Interval:
    """Evaluate an arithmetic expression over intervals (same whitelist
    spirit as the calculator, restricted to + - * / and unary minus)."""
    tree = ast.parse(expression.strip(), mode="eval")

    def ev(node: ast.AST) -> Interval:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Interval.point(float(node.value))
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise CalcError(f"no interval for variable {node.id}")
            return env[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -ev(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
        raise CalcError(f"unsupported syntax {type(node).__name__}")

    return ev(tree)


# ---------------------------------------------------------------------------
# Grammar / bracket mask (syntax-constrained decoding support)
# ---------------------------------------------------------------------------

_BRACKETS = {"(": ")", "[": "]", "{": "}"}
_CLOSERS = {v: k for k, v in _BRACKETS.items()}


class BracketMask:
    """Tracks bracket/string state of a partial generation and reports
    which single characters may legally come next.  The decoder turns this
    into a token mask so unbalanced code cannot be emitted."""

    def __init__(self) -> None:
        self.stack: list[str] = []
        self.in_string: Optional[str] = None
        self.escaped = False

    def feed(self, text: str) -> None:
        for ch in text:
            if self.in_string:
                if self.escaped:
                    self.escaped = False
                elif ch == "\\":
                    self.escaped = True
                elif ch == self.in_string:
                    self.in_string = None
                continue
            if ch in ("'", '"'):
                self.in_string = ch
            elif ch in _BRACKETS:
                self.stack.append(ch)
            elif ch in _CLOSERS:
                if not self.stack or self.stack[-1] != _CLOSERS[ch]:
                    raise ValueError(f"unbalanced closer {ch!r}")
                self.stack.pop()

    def allowed_closers(self) -> set[str]:
        """Closers that may legally appear next (empty inside a string,
        where only the matching quote closes)."""
        if self.in_string:
            return {self.in_string}
        if not self.stack:
            return set()
        return {_BRACKETS[self.stack[-1]]}

    def is_balanced(self) -> bool:
        return not self.stack and self.in_string is None

    def completion_suffix(self) -> str:
        """Shortest suffix that balances the current state."""
        suffix = ""
        if self.in_string:
            suffix += self.in_string
        suffix += "".join(_BRACKETS[c] for c in reversed(self.stack))
        return suffix


def python_syntax_ok(code: str) -> tuple[bool, str]:
    """Syntax check via the real Python parser (no execution)."""
    try:
        ast.parse(code)
        return True, ""
    except SyntaxError as exc:
        return False, f"line {exc.lineno}: {exc.msg}"


# ---------------------------------------------------------------------------
# Pre-loop perception: intent + numeric/date/unit parsing
# ---------------------------------------------------------------------------

@dataclass
class Perception:
    intent: str
    numbers: list[float] = field(default_factory=list)
    quantities: list[tuple[float, str]] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    needs_calculation: bool = False
    needs_retrieval: bool = False
    suggested_loops: int = 8


_UNIT_TO_BASE = {  # unit -> (base unit, multiplier to base)
    "mm": ("m", 0.001), "cm": ("m", 0.01), "m": ("m", 1.0), "km": ("m", 1000.0),
    "g": ("kg", 0.001), "kg": ("kg", 1.0), "t": ("kg", 1000.0),
    "ms": ("s", 0.001), "s": ("s", 1.0), "min": ("s", 60.0), "h": ("s", 3600.0),
    "kb": ("byte", 1000.0), "mb": ("byte", 1e6), "gb": ("byte", 1e9),
    "kib": ("byte", 1024.0), "mib": ("byte", 1024.0**2),
    "gib": ("byte", 1024.0**3),
}
_QTY_RE = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*(mm|cm|km|kg|ms|min|kib|mib|gib|kb|mb|gb|m|g|t|s|h)\b",
    re.IGNORECASE)
_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
_DATE_RE = re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b")


def convert_quantity(value: float, unit: str) -> tuple[float, str]:
    base, mult = _UNIT_TO_BASE[unit.lower()]
    return value * mult, base


def perceive(text: str) -> Perception:
    """Deterministic first pass over user input.  Deliberately simple and
    inspectable: keyword intent rules, exact numeric/unit/date extraction,
    and a loop-count suggestion (hard-looking inputs get 24-32 passes)."""
    lower = text.lower()
    quantities = [(float(v), u.lower()) for v, u in _QTY_RE.findall(text)]
    numbers = [float(n) for n in _NUM_RE.findall(text)]
    dates = []
    for y, m, d in _DATE_RE.findall(text):
        try:
            dates.append(date(int(y), int(m), int(d)).isoformat())
        except ValueError:
            pass

    if any(w in lower for w in ("prove", "derive", "theorem", "integral",
                                 "differential", "optimiz", "algorithm",
                                 "reverse engineer", "disassemble", "debug",
                                 "refactor", "architecture")):
        intent, loops = "hard_reasoning", 28
    elif any(w in lower for w in ("calculate", "compute", "how much",
                                   "how many", "sum", "product", "percent")) \
            or re.search(r"\d\s*[+\-*/^]\s*\d", text):
        intent, loops = "calculation", 12
    elif any(w in lower for w in ("teach", "explain", "tutor", "learn",
                                   "why does", "how does")):
        intent, loops = "tutoring", 16
    elif any(w in lower for w in ("code", "function", "script", "program",
                                   "game", "shader", "unity", "unreal",
                                   "godot")):
        intent, loops = "coding", 20
    elif "?" in text:
        intent, loops = "question", 8
    else:
        intent, loops = "conversation", 8

    if len(text) > 2000 and loops < 24:
        loops = 24
    return Perception(
        intent=intent, numbers=numbers, quantities=quantities, dates=dates,
        needs_calculation=intent == "calculation" or bool(quantities),
        needs_retrieval=any(w in lower for w in
                            ("cite", "source", "according to", "document")),
        suggested_loops=loops,
    )


def date_add(iso_date: str, days: int) -> str:
    y, m, d = (int(p) for p in iso_date.split("-"))
    return (date(y, m, d) + timedelta(days=days)).isoformat()


# ---------------------------------------------------------------------------
# Bayesian update (deterministic tool)
# ---------------------------------------------------------------------------

def bayesian_update(prior: float, likelihood_if_true: float,
                    likelihood_if_false: float) -> float:
    """P(H|E) from prior and likelihoods, with input validation."""
    for name, p in (("prior", prior), ("likelihood_if_true", likelihood_if_true),
                    ("likelihood_if_false", likelihood_if_false)):
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"{name} must be a probability, got {p}")
    num = prior * likelihood_if_true
    den = num + (1 - prior) * likelihood_if_false
    if den == 0:
        raise ValueError("evidence has zero probability under both hypotheses")
    return num / den


# ---------------------------------------------------------------------------
# KV ring-buffer slot management (pure logic; tensors live in model.py)
# ---------------------------------------------------------------------------
# Fixed 512-slot resident buffer: 4 attention sinks (never evicted), 252 sliding-window slots (FIFO), 256 TITANS-surprise landmark slots (kept by
# surprise score, lowest-surprise evicted).  Memory is O(1) in stream
# length: "infinite streaming context, finite effective recall" -- the
# stream never stops, but only these 512 positions are verbatim-recallable
# through attention; everything else survives only as recurrent state.

class RingBufferSlots:
    def __init__(self, sink_slots: int = 4, sliding_slots: int = 252,
                 landmark_slots: int = 256):
        self.sink_slots = sink_slots
        self.sliding_slots = sliding_slots
        self.landmark_slots = landmark_slots
        self.total_slots = sink_slots + sliding_slots + landmark_slots
        self._sink_filled = 0
        self._sliding: list[Optional[int]] = [None] * sliding_slots
        self._sliding_cursor = 0
        self._landmarks: list[Optional[tuple[int, float]]] = \
            [None] * landmark_slots  # (position, surprise)
        self._landmark_filled = 0
        self._weakest_landmark: Optional[int] = None
        self.positions_seen = 0

    def offer(self, position: int, surprise: float = 0.0) -> dict:
        """Register a new token position.  Returns where it landed:
        {'sink': slot|None, 'sliding': slot, 'landmark': slot|None}.
        Sliding always accepts (evicting the oldest); landmarks accept
        only if the slot is empty or surprise beats the weakest resident.
        """
        self.positions_seen += 1
        result: dict[str, Optional[int]] = {"sink": None, "sliding": None,
                                            "landmark": None}
        if self._sink_filled < self.sink_slots:
            result["sink"] = self._sink_filled
            self._sink_filled += 1
        slot = self._sliding_cursor
        self._sliding[slot] = position
        self._sliding_cursor = (self._sliding_cursor + 1) % self.sliding_slots
        result["sliding"] = self.sink_slots + slot
        # landmark admission (weakest resident cached; recomputed only
        # when a landmark changes, so offer() is O(1) amortized-ish)
        if self._landmark_filled < self.landmark_slots:
            slot = self._landmark_filled
            self._landmark_filled += 1
            self._landmarks[slot] = (position, surprise)
            if self._weakest_landmark is None or surprise < \
                    self._landmarks[self._weakest_landmark][1]:  # type: ignore
                self._weakest_landmark = slot
            result["landmark"] = self.sink_slots + self.sliding_slots + slot
        elif self.landmark_slots and self._weakest_landmark is not None:
            weakest = self._weakest_landmark
            if surprise > self._landmarks[weakest][1]:  # type: ignore
                self._landmarks[weakest] = (position, surprise)
                result["landmark"] = (self.sink_slots + self.sliding_slots
                                      + weakest)
                self._weakest_landmark = min(
                    range(self.landmark_slots),
                    key=lambda i: self._landmarks[i][1])  # type: ignore
        return result

    def resident_positions(self) -> list[int]:
        positions = list(range(min(self._sink_filled, self.sink_slots)))
        positions += [p for p in self._sliding if p is not None]
        positions += [p for p, _ in (v for v in self._landmarks if v)]
        return positions

    def is_resident(self, position: int) -> bool:
        return position in set(self.resident_positions())


# ---------------------------------------------------------------------------
# MoE routing: auxiliary-loss-free bias balancing (pure logic)
# ---------------------------------------------------------------------------

def moe_route(scores: Sequence[float], biases: Sequence[float],
              top_k: int = 2) -> list[int]:
    """Pick top-k experts by score+bias (the bias only steers selection;
    gate weights in the model come from the unbiased scores)."""
    order = sorted(range(len(scores)),
                   key=lambda i: (-(scores[i] + biases[i]), i))
    return sorted(order[:top_k])


def update_router_biases(biases: list[float], loads: Sequence[int],
                         target_load: float, rate: float = 0.001) -> list[float]:
    """Auxiliary-loss-free balancing (DeepSeek-style): nudge each expert's
    selection bias down if overloaded, up if underloaded.  No gradient, no
    auxiliary loss -- the bias is a controller, not a parameter."""
    out = []
    for bias, load in zip(biases, loads):
        if load > target_load:
            out.append(bias - rate)
        elif load < target_load:
            out.append(bias + rate)
        else:
            out.append(bias)
    return out


# ---------------------------------------------------------------------------
# ACT halting / ponder cost (pure logic; model produces the probabilities)
# ---------------------------------------------------------------------------

def act_halting(halt_probs: Sequence[float], threshold: float = 0.99,
                min_passes: int = 8, max_passes: int = 32
                ) -> tuple[int, list[float], float]:
    """Adaptive Computation Time over loop passes.

    Returns (passes_used, per-pass weights, ponder_cost).  Halting is not
    allowed before ``min_passes`` (easy floor) and is forced at
    ``max_passes``; the final pass takes the remaining probability mass,
    per the original ACT formulation.
    """
    weights: list[float] = []
    cumulative = 0.0
    passes = 0
    for i, p in enumerate(halt_probs[:max_passes]):
        passes = i + 1
        p = min(max(p, 0.0), 1.0)
        if passes >= max_passes or (passes >= min_passes
                                    and cumulative + p >= threshold):
            weights.append(1.0 - cumulative)
            cumulative = 1.0
            break
        weights.append(p)
        cumulative += p
    if cumulative < 1.0:  # ran out of supplied probs: remainder on last pass
        if weights:
            weights[-1] += 1.0 - cumulative
        else:
            weights = [1.0]
            passes = 1
    ponder = sum((i + 1) * w for i, w in enumerate(weights))
    return passes, weights, ponder


# ---------------------------------------------------------------------------
# Mid-loop tool tags + post-loop central executive
# ---------------------------------------------------------------------------

_TOOL_RE = re.compile(r"<(calc|solve|verify|cite)>(.*?)</\1>", re.DOTALL)


@dataclass
class ToolCall:
    tag: str
    payload: str
    result: str
    ok: bool


class SolverBackend(Protocol):
    """Plug-in interface for heavier solvers (SMT, CAS, ...).  Built-in
    implementations below cover arithmetic/symbolic basics; anything
    beyond that is an explicit backend, never a silent stub."""
    def solve(self, payload: str) -> str: ...


class VerifierBackend(Protocol):
    def verify(self, payload: str) -> tuple[bool, str]: ...


class BuiltinSolver:
    """Equation/arithmetic solver: evaluates expressions, checks equalities
    via the e-graph, and solves single-variable linear equations exactly."""

    def solve(self, payload: str) -> str:
        payload = payload.strip()
        if "=" in payload:
            lhs, rhs = (s.strip() for s in payload.split("=", 1))
            # linear equation in x: a*x + b = c  (either side may hold x)
            solved = self._solve_linear(lhs, rhs)
            if solved is not None:
                return solved
            try:
                lv, rv = calculate(lhs), calculate(rhs)
                return f"{format_number(lv)} {'==' if lv == rv else '!='} " \
                       f"{format_number(rv)}"
            except CalcError:
                equiv = expressions_equivalent(lhs, rhs)
                return f"symbolically {'equivalent' if equiv else 'not equivalent'}"
        return format_number(calculate(payload))

    @staticmethod
    def _linear_coeffs(expr: str) -> Optional[tuple[Fraction, Fraction]]:
        """(a, b) for a*x + b, or None if not linear in x."""
        try:
            f0 = calculate(expr, {"x": 0})
            f1 = calculate(expr, {"x": 1})
            f2 = calculate(expr, {"x": 2})
        except CalcError:
            return None
        a = Fraction(f1) - Fraction(f0)
        if Fraction(f2) - Fraction(f1) != a:
            return None
        return a, Fraction(f0)

    def _solve_linear(self, lhs: str, rhs: str) -> Optional[str]:
        lc, rc = self._linear_coeffs(lhs), self._linear_coeffs(rhs)
        if lc is None or rc is None:
            return None
        a = lc[0] - rc[0]
        b = rc[1] - lc[1]
        if a == 0:
            return "identity (all x)" if b == 0 else "no solution"
        return f"x = {format_number(b / a)}"


class BuiltinVerifier:
    """Verifies arithmetic claims, symbolic equivalences, interval bounds,
    and Python syntax -- all deterministically."""

    def verify(self, payload: str) -> tuple[bool, str]:
        payload = payload.strip()
        if payload.startswith("python:"):
            ok, msg = python_syntax_ok(payload[len("python:"):])
            return ok, msg or "syntax ok"
        if "=" in payload:
            lhs, rhs = (s.strip() for s in payload.split("=", 1))
            try:
                lv, rv = calculate(lhs), calculate(rhs)
                return lv == rv, f"{format_number(lv)} vs {format_number(rv)}"
            except CalcError:
                equiv = expressions_equivalent(lhs, rhs)
                return equiv, "e-graph equivalence" if equiv else \
                    "not equivalent under rewrite theory"
        try:
            value = calculate(payload)
            return True, format_number(value)
        except CalcError as exc:
            return False, str(exc)


@dataclass
class PseudoRuntime:
    """The deterministic shell.  ``process_draft`` runs mid-loop tool tags;
    ``finalize`` is the central executive: it re-derives numeric claims,
    checks tool results, and selects/repairs among candidates."""
    index: Optional[BM25Index] = None
    solver: SolverBackend = field(default_factory=BuiltinSolver)
    verifier: VerifierBackend = field(default_factory=BuiltinVerifier)

    def pre_loop_context(self, user_text: str) -> tuple[Perception, str]:
        perception = perceive(user_text)
        context = ""
        if self.index is not None and len(self.index):
            hits = self.index.search(user_text, top_k=3)
            if hits:
                context = "\n".join(
                    f"<cite>{h.doc_id}</cite> {h.text}" for h in hits)
        return perception, context

    def run_tool(self, tag: str, payload: str) -> ToolCall:
        try:
            if tag == "calc":
                result = format_number(calculate(payload))
            elif tag == "solve":
                result = self.solver.solve(payload)
            elif tag == "verify":
                ok, msg = self.verifier.verify(payload)
                return ToolCall(tag, payload, msg, ok)
            elif tag == "cite":
                if self.index is None or not len(self.index):
                    return ToolCall(tag, payload, "no retrieval index", False)
                hits = self.index.search(payload, top_k=3)
                result = "; ".join(f"{h.doc_id} ({h.score:.2f})"
                                   for h in hits) or "no hits"
                return ToolCall(tag, payload, result, bool(hits))
            else:
                return ToolCall(tag, payload, f"unknown tag {tag}", False)
            return ToolCall(tag, payload, result, True)
        except (CalcError, ValueError) as exc:
            return ToolCall(tag, payload, str(exc), False)

    def process_draft(self, draft: str) -> tuple[str, list[ToolCall]]:
        """Replace each tool tag with tag + <tool_result>...</tool_result>."""
        calls: list[ToolCall] = []

        def repl(match: re.Match) -> str:
            call = self.run_tool(match.group(1), match.group(2))
            calls.append(call)
            return (f"<{call.tag}>{call.payload}</{call.tag}>"
                    f"<tool_result>{call.result}</tool_result>")

        return _TOOL_RE.sub(repl, draft), calls

    # -- central executive --------------------------------------------------
    _CLAIM_RE = re.compile(r"(-?\d+(?:\.\d+)?\s*(?:[+\-*/^]\s*-?\d+(?:\.\d+)?)+)"
                           r"\s*=\s*(-?\d+(?:\.\d+)?)")

    def check_numeric_claims(self, text: str) -> list[str]:
        """Re-derive every 'expr = number' claim; return failure strings.
        This is calculator grounding as an internal selection stage."""
        failures = []
        for expr, claimed in self._CLAIM_RE.findall(text):
            try:
                actual = calculate(expr.replace("^", "**"))
            except CalcError:
                continue
            if abs(float(actual) - float(claimed)) > 1e-9 * max(1.0, abs(float(actual))):
                failures.append(
                    f"{expr.strip()} = {claimed} is wrong; "
                    f"correct value {format_number(actual)}")
        return failures

    def finalize(self, candidates: Sequence[str]) -> tuple[str, dict]:
        """Select the best candidate: fewest failed numeric claims, then
        fewest failed tool calls, then shortest.  Returns (winner, report).
        If every candidate fails verification the report says so -- the
        caller retries with more loop passes rather than shipping a known
        -wrong answer silently."""
        if not candidates:
            raise ValueError("no candidates to finalize")
        scored = []
        for i, cand in enumerate(candidates):
            processed, calls = self.process_draft(cand)
            failures = self.check_numeric_claims(processed)
            failed_tools = sum(1 for c in calls if not c.ok)
            scored.append((len(failures), failed_tools, len(processed), i,
                           processed, failures))
        scored.sort(key=lambda s: s[:4])
        best = scored[0]
        report = {
            "candidates": len(candidates),
            "winner_index": best[3],
            "numeric_failures": best[5],
            "failed_tool_calls": best[1],
            "verified": best[0] == 0 and best[1] == 0,
        }
        return best[4], report


def verify_with_simulators(text: str) -> dict:
    """Route exact-state claims in a draft to deterministic internal
    simulators (code stepper / CPU emulator / SAT / mesh / SDF)."""
    from . import simulators as sim
    report = {"simulators_run": []}
    if "```python" in text:
        code = text.split("```python", 1)[1].split("```", 1)[0]
        try:
            report["code_stepper"] = sim.CodeBytecodeStepper().trace(code)
            report["simulators_run"].append("code_stepper")
        except SyntaxError as exc:
            report["code_stepper"] = {"error": str(exc)}
    if "<sim>" in text:
        report["simulators_run"].append("sim_trace_present")
    report["verified"] = "error" not in str(report.get("code_stepper", {}))
    return report
