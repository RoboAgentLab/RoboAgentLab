"""A small PDDL planner (``exec/pddl``) and symbolic world (``env/mock``), in plain Python.

The subset is STRIPS with ``:typing``, ``:negative-preconditions`` and ``:equality``: typed
parameters, objects and constants; preconditions and goals that are conjunctions of atoms, negated
atoms and (in)equalities; effects that add and delete atoms. Anything else (conditional effects,
quantifiers, disjunction, numbers, durations) is refused with a sentence naming it, so a model that
wrote it can be told what to change.

Parsing never evaluates anything: a domain or problem written by a model is text, read here as
s-expressions with bounded size, and the search is bounded in expanded states and seconds.

- :func:`parse_domain` / :func:`parse_problem` read the text and check names, arities and types;
- :func:`ground` instantiates the actions over the problem's objects, dropping those whose static
  preconditions (atoms no action changes) do not hold in the initial state;
- :func:`search` finds a plan: greedy best-first on the additive heuristic (``gbfs``, the default),
  or breadth-first (``bfs``, a shortest plan);
- :func:`execute` runs a plan step by step on a true state, checking every precondition, the way a
  symbolic world (``env/mock``) does when a plan comes from a problem whose initial state was not
  the world's.
"""

from __future__ import annotations

import heapq
import itertools
import re
import time
from collections import deque
from dataclasses import dataclass, field

MAX_TEXT = 64 * 1024
MAX_OBJECTS = 200
MAX_GROUND = 200_000

Atom = tuple  # (predicate, arg, ...)


class PddlError(ValueError):
    """A domain, problem or plan the planner cannot read; the message says what to change."""


# --------------------------------------------------------------------------- s-expressions


def _sexp(text: str, what: str) -> list:
    if len(text.encode()) > MAX_TEXT:
        raise PddlError(f"the {what} is longer than {MAX_TEXT} bytes")
    text = re.sub(r";[^\n]*", "", text).lower()
    stack: list[list] = [[]]
    for tok in re.findall(r"\(|\)|[^\s()]+", text):
        if tok == "(":
            stack.append([])
        elif tok == ")":
            if len(stack) == 1:
                raise PddlError(f"the {what} has a ')' with no '(' before it")
            done = stack.pop()
            stack[-1].append(done)
        else:
            stack[-1].append(tok)
    if len(stack) != 1:
        raise PddlError(f"the {what} has {len(stack) - 1} '(' that are never closed")
    top = stack[0]
    if len(top) != 1 or not isinstance(top[0], list):
        raise PddlError(f"the {what} must be exactly one (define ...) form")
    return top[0]


def _typed(items: list, what: str) -> list[tuple[str, str]]:
    """``a b - t c - u d`` -> [(a, t), (b, t), (c, u), (d, object)]."""
    out: list[tuple[str, str]] = []
    pending: list[str] = []
    i = 0
    while i < len(items):
        x = items[i]
        if not isinstance(x, str):
            raise PddlError(f"{what}: expected names, found a list {_show(x)}")
        if x == "-":
            if i + 1 >= len(items) or not isinstance(items[i + 1], str):
                raise PddlError(f"{what}: '-' must be followed by one type name")
            if items[i + 1] == "either" or (isinstance(items[i + 1], list)):
                raise PddlError(f"{what}: (either ...) types are not supported")
            out += [(p, items[i + 1]) for p in pending]
            pending = []
            i += 2
            continue
        pending.append(x)
        i += 1
    return out + [(p, "object") for p in pending]


def _show(x) -> str:
    return x if isinstance(x, str) else "(" + " ".join(_show(y) for y in x) + ")"


def _a(word: str) -> str:
    return f"{'an' if word[:1] in 'aeiou' else 'a'} {word}"


def show_atom(a: Atom) -> str:
    return "(" + " ".join(a) + ")"


# --------------------------------------------------------------------------- formulas


@dataclass(frozen=True)
class Literal:
    positive: bool
    atom: Atom  # ("=", x, y) for equality


def _literals(form, what: str) -> list[Literal]:
    if form == [] or form is None:
        return []
    if not isinstance(form, list) or not form:
        raise PddlError(f"{what}: expected a formula, found {_show(form)}")
    head = form[0]
    if head == "and":
        return [lit for f in form[1:] for lit in _literals(f, what)]
    if head == "not":
        if (
            len(form) != 2
            or not isinstance(form[1], list)
            or form[1][:1] in (["and"], ["not"], ["or"])
        ):
            raise PddlError(
                f"{what}: (not ...) must hold exactly one atom, found {_show(form)}"
            )
        (inner,) = _literals(form[1], what)
        return [Literal(False, inner.atom)]
    if head in (
        "or",
        "imply",
        "forall",
        "exists",
        "when",
        "increase",
        "decrease",
        "assign",
    ):
        raise PddlError(
            f"{what}: ({head} ...) is not supported; use a conjunction of atoms and negated atoms"
        )
    if not all(isinstance(x, str) for x in form):
        raise PddlError(
            f"{what}: an atom's arguments must be names, found {_show(form)}"
        )
    if head in ("<", ">", "<=", ">="):
        raise PddlError(f"{what}: numeric comparisons are not supported")
    return [Literal(True, tuple(form))]


# --------------------------------------------------------------------------- domain and problem


@dataclass
class Action:
    name: str
    params: list[tuple[str, str]]
    pre: list[Literal]
    add: list[Atom]
    delete: list[Atom]


@dataclass
class Domain:
    name: str
    parents: dict[str, str]  # type -> parent type
    constants: dict[str, str]  # name -> type
    predicates: dict[str, list[str]]  # name -> parameter types
    actions: dict[str, Action]

    def is_a(self, t: str, want: str) -> bool:
        seen = set()
        while True:
            if t == want or want == "object":
                return True
            if t == "object" or t in seen:
                return False
            seen.add(t)
            t = self.parents.get(t, "object")


@dataclass
class Problem:
    name: str
    domain: str
    objects: dict[str, str]
    init: frozenset
    goal: list[Literal]
    extra: dict = field(default_factory=dict)


SUPPORTED = {":strips", ":typing", ":negative-preconditions", ":equality"}


def _sections(form: list, kind: str) -> tuple[str, list]:
    if (
        len(form) < 2
        or form[0] != "define"
        or not isinstance(form[1], list)
        or len(form[1]) != 2
        or form[1][0] != kind
    ):
        raise PddlError(f"the {kind} must start (define ({kind} <name>) ...)")
    return form[1][1], form[2:]


def parse_domain(text: str) -> Domain:
    name, body = _sections(_sexp(text, "domain"), "domain")
    d = Domain(name, {}, {}, {}, {})
    for sec in body:
        if not isinstance(sec, list) or not sec or not isinstance(sec[0], str):
            raise PddlError(f"domain: unexpected {_show(sec)}")
        head = sec[0]
        if head == ":requirements":
            bad = [r for r in sec[1:] if r not in SUPPORTED]
            if bad:
                raise PddlError(
                    f"domain: requirement {' '.join(bad)} is not supported (only {' '.join(sorted(SUPPORTED))})"
                )
        elif head == ":types":
            for t, p in _typed(sec[1:], "domain :types"):
                d.parents[t] = p
        elif head == ":constants":
            d.constants.update(_typed(sec[1:], "domain :constants"))
        elif head == ":predicates":
            for p in sec[1:]:
                if not isinstance(p, list) or not p or not isinstance(p[0], str):
                    raise PddlError(f"domain :predicates: unexpected {_show(p)}")
                d.predicates[p[0]] = [t for _, t in _typed(p[1:], f"predicate {p[0]}")]
        elif head == ":action":
            a = _action(sec)
            if a.name in d.actions:
                raise PddlError(f"domain: action {a.name} is defined twice")
            d.actions[a.name] = a
        else:
            raise PddlError(f"domain: section {head} is not supported")
    if not d.actions:
        raise PddlError("domain: no :action")
    known = set(d.parents) | {"object"}
    for t in (
        list(d.parents.values())
        + list(d.constants.values())
        + [t for ts in d.predicates.values() for t in ts]
    ):
        if t not in known:
            raise PddlError(f"domain: type {t} is not declared in :types")
    for a in d.actions.values():
        names = dict(a.params)
        for t in names.values():
            if t not in known:
                raise PddlError(f"action {a.name}: type {t} is not declared in :types")
        for lit in a.pre:
            _check_atom(d, lit.atom, names, f"action {a.name} precondition")
        for atom in a.add + a.delete:
            if atom[0] == "=":
                raise PddlError(f"action {a.name}: an effect cannot be an equality")
            _check_atom(d, atom, names, f"action {a.name} effect")
    return d


def _action(sec: list) -> Action:
    if len(sec) < 2 or not isinstance(sec[1], str):
        raise PddlError("domain: (:action <name> ...) needs a name")
    name = sec[1]
    keys = dict(zip(sec[2::2], sec[3::2], strict=False))
    unknown = [k for k in keys if k not in (":parameters", ":precondition", ":effect")]
    if unknown or len(sec[2:]) % 2:
        raise PddlError(
            f"action {name}: expected :parameters, :precondition and :effect, found {' '.join(map(_show, unknown)) or 'an odd list'}"
        )
    params = _typed(keys.get(":parameters", []), f"action {name} :parameters")
    for p, _ in params:
        if not p.startswith("?"):
            raise PddlError(f"action {name}: parameter {p} must start with ?")
    pre = _literals(keys.get(":precondition"), f"action {name} precondition")
    eff = _literals(keys.get(":effect"), f"action {name} effect")
    return Action(
        name,
        params,
        pre,
        [lit.atom for lit in eff if lit.positive],
        [lit.atom for lit in eff if not lit.positive],
    )


def _check_atom(
    d: Domain,
    atom: Atom,
    variables: dict[str, str],
    where: str,
    objects: dict[str, str] | None = None,
) -> None:
    if atom[0] == "=":
        if len(atom) != 3:
            raise PddlError(f"{where}: (= ...) takes two arguments")
        args_types = [None, None]
    elif atom[0] not in d.predicates:
        raise PddlError(
            f"{where}: predicate {atom[0]} is not declared in the domain's :predicates"
        )
    else:
        args_types = d.predicates[atom[0]]
        if len(atom) - 1 != len(args_types):
            raise PddlError(
                f"{where}: {show_atom(atom)} has {len(atom) - 1} arguments, {atom[0]} takes {len(args_types)}"
            )
    for arg, want in zip(atom[1:], args_types, strict=True):
        if arg.startswith("?"):
            if arg not in variables:
                raise PddlError(f"{where}: {arg} is not a parameter")
            t = variables[arg]
        elif arg in d.constants:
            t = d.constants[arg]
        elif objects is not None and arg in objects:
            t = objects[arg]
        else:
            raise PddlError(
                f"{where}: {arg} in {show_atom(atom)} is not "
                + (
                    "an object or constant"
                    if objects is not None
                    else "a parameter or constant"
                )
            )
        # a parameter of a wider type may stand where a narrower one is wanted; an object may not
        if (
            want is not None
            and not d.is_a(t, want)
            and (not arg.startswith("?") or not d.is_a(want, t))
        ):
            if t == "object" and objects is not None and arg in objects:
                raise PddlError(
                    f"{where}: {arg} has no type in :objects (write {arg} - {want}); {atom[0]} wants {_a(want)}"
                )
            raise PddlError(f"{where}: {arg} is {_a(t)}, {atom[0]} wants {_a(want)}")


def parse_problem(text: str, domain: Domain) -> Problem:
    name, body = _sections(_sexp(text, "problem"), "problem")
    p = Problem(name, "", {}, frozenset(), [])
    init: list[Atom] = []
    seen = set()
    for sec in body:
        if not isinstance(sec, list) or not sec or not isinstance(sec[0], str):
            raise PddlError(f"problem: unexpected {_show(sec)}")
        head = sec[0]
        if head in seen:
            raise PddlError(f"problem: section {head} appears twice")
        seen.add(head)
        if head == ":domain":
            p.domain = sec[1] if len(sec) == 2 and isinstance(sec[1], str) else ""
        elif head == ":requirements":
            pass
        elif head == ":objects":
            for o, t in _typed(sec[1:], "problem :objects"):
                if o in p.objects or o in domain.constants:
                    raise PddlError(f"problem: object {o} is declared twice")
                p.objects[o] = t
        elif head == ":init":
            for a in sec[1:]:
                (lit,) = _literals(a, "problem :init") or [None]
                if lit is None or not lit.positive or lit.atom[0] == "=":
                    raise PddlError(
                        f"problem :init: only positive atoms, found {_show(a)}"
                    )
                init.append(lit.atom)
        elif head == ":goal":
            if len(sec) != 2:
                raise PddlError("problem: (:goal ...) holds exactly one formula")
            p.goal = _literals(sec[1], "problem :goal")
        else:
            raise PddlError(f"problem: section {head} is not supported")
    if p.domain != domain.name:
        raise PddlError(
            f"problem: (:domain {p.domain or '?'}) does not name the domain {domain.name}"
        )
    if ":goal" not in seen:
        raise PddlError("problem: no (:goal ...)")
    if len(p.objects) + len(domain.constants) > MAX_OBJECTS:
        raise PddlError(f"problem: more than {MAX_OBJECTS} objects")
    known = set(domain.parents) | {"object"}
    for o, t in p.objects.items():
        if t not in known:
            raise PddlError(
                f"problem: object {o} has type {t}, which the domain does not declare"
            )
    for a in init:
        _check_atom(domain, a, {}, "problem :init", p.objects)
    for lit in p.goal:
        _check_atom(domain, lit.atom, {}, "problem :goal", p.objects)
    p.init = frozenset(init)
    return p


# --------------------------------------------------------------------------- grounding


@dataclass(frozen=True)
class Ground:
    name: str
    args: tuple[str, ...]
    pre_pos: frozenset
    pre_neg: frozenset
    add: frozenset
    delete: frozenset

    def show(self) -> str:
        return "(" + " ".join((self.name, *self.args)) + ")"


def _subst(atom: Atom, b: dict[str, str]) -> Atom:
    return (atom[0], *(b.get(x, x) for x in atom[1:]))


def _holds_static(lit: Literal, b: dict[str, str], init: frozenset) -> bool:
    a = _subst(lit.atom, b)
    if a[0] == "=":
        return (a[1] == a[2]) == lit.positive
    return (a in init) == lit.positive


def ground(domain: Domain, problem: Problem) -> list[Ground]:
    objects = {**domain.constants, **problem.objects}
    fluent = {a[0] for act in domain.actions.values() for a in act.add + act.delete}
    out: list[Ground] = []
    for act in domain.actions.values():
        cands = [
            [o for o, t in objects.items() if domain.is_a(t, want)]
            for _, want in act.params
        ]
        names = [p for p, _ in act.params]
        # check each static literal as soon as its last variable is bound
        checks: list[list[Literal]] = [[] for _ in names] + [[]]
        for lit in act.pre:
            if lit.atom[0] == "=" or lit.atom[0] not in fluent:
                vs = [names.index(x) for x in lit.atom[1:] if x in names]
                (checks[max(vs)] if vs else checks[-1]).append(lit)

        def rec(
            i: int,
            b: dict[str, str],
            act: Action = act,
            cands: list = cands,
            names: list = names,
            checks: list = checks,
        ) -> None:
            if i == len(names):
                if not all(_holds_static(lit, b, problem.init) for lit in checks[-1]):
                    return
                if len(out) >= MAX_GROUND:
                    raise PddlError(
                        f"the problem has more than {MAX_GROUND} ground actions; use fewer objects"
                    )
                pos = frozenset(
                    _subst(lit.atom, b)
                    for lit in act.pre
                    if lit.positive and lit.atom[0] in fluent
                )
                neg = frozenset(
                    _subst(lit.atom, b)
                    for lit in act.pre
                    if not lit.positive and lit.atom[0] in fluent
                )
                out.append(
                    Ground(
                        act.name,
                        tuple(b[n] for n in names),
                        pos,
                        neg,
                        frozenset(_subst(a, b) for a in act.add),
                        frozenset(_subst(a, b) for a in act.delete),
                    )
                )
                return
            for o in cands[i]:
                b[names[i]] = o
                if all(_holds_static(lit, b, problem.init) for lit in checks[i]):
                    rec(i + 1, b)
                del b[names[i]]

        rec(0, {})
    return out


def apply(state: frozenset, g: Ground) -> frozenset:
    return (state - g.delete) | g.add


def applicable(state: frozenset, g: Ground) -> bool:
    return g.pre_pos <= state and not (g.pre_neg & state)


def goal_met(state: frozenset, goal: list[Literal]) -> bool:
    return all(
        ((lit.atom in state) == lit.positive)
        if lit.atom[0] != "="
        else ((lit.atom[1] == lit.atom[2]) == lit.positive)
        for lit in goal
    )


def unmet(state: frozenset, goal: list[Literal]) -> list[str]:
    out = []
    for lit in goal:
        ok = (lit.atom[1] == lit.atom[2]) if lit.atom[0] == "=" else (lit.atom in state)
        if ok != lit.positive:
            out.append(
                show_atom(lit.atom) if lit.positive else f"(not {show_atom(lit.atom)})"
            )
    return out


# --------------------------------------------------------------------------- search


INF = float("inf")


def h_add(state: frozenset, goal: list[Literal], actions: list[Ground]) -> float:
    cost = dict.fromkeys(state, 0.0)
    changed = True
    while changed:
        changed = False
        for g in actions:
            c = 0.0
            for a in g.pre_pos:
                v = cost.get(a)
                if v is None:
                    break
                c += v
            else:
                c += 1
                for a in g.add:
                    if c < cost.get(a, INF):
                        cost[a] = c
                        changed = True
    h = 0.0
    for lit in goal:
        if lit.atom[0] == "=":
            if (lit.atom[1] == lit.atom[2]) != lit.positive:
                return INF
        elif lit.positive:
            h += cost.get(lit.atom, INF)
        elif lit.atom in state:
            h += 1
    return h


@dataclass
class Result:
    status: str  # solved | unsolvable | limit
    plan: list[Ground]
    expanded: int
    seconds: float


def search(
    problem: Problem,
    actions: list[Ground],
    how: str = "gbfs",
    max_nodes: int = 200_000,
    seconds: float = 60.0,
    forbidden: frozenset = frozenset(),
) -> Result:
    """``forbidden`` holds ``(state, action)`` pairs the plan may not use: an action a caller found it
    cannot carry out from that state (``symbolic.tamp``). The pair is left out of the state graph, so
    the answer is a plan of the remaining graph, or ``unsolvable`` when it has none."""
    start = time.monotonic()
    s0 = problem.init
    if goal_met(s0, problem.goal):
        return Result("solved", [], 0, 0.0)
    parent: dict[frozenset, tuple[frozenset, Ground] | None] = {s0: None}

    def plan_to(s: frozenset) -> list[Ground]:
        out = []
        while parent[s] is not None:
            s, g = parent[s][0], parent[s][1]
            out.append(g)
        return out[::-1]

    expanded = 0
    if how == "bfs":
        frontier: deque = deque([s0])
        pop = frontier.popleft
        push = frontier.append
    elif how == "gbfs":
        h0 = h_add(s0, problem.goal, actions)
        if h0 == INF:
            return Result("unsolvable", [], 0, time.monotonic() - start)
        tie = itertools.count()
        heap = [(h0, 0, next(tie), s0)]
        depth = {s0: 0}
        pop = lambda: heapq.heappop(heap)[3]  # noqa: E731
        push = None
        frontier = heap  # type: ignore[assignment]
    else:
        raise PddlError(f"search {how} is not one of gbfs, bfs")
    while frontier:
        if expanded >= max_nodes or (
            expanded % 500 == 0 and time.monotonic() - start > seconds
        ):
            return Result("limit", [], expanded, time.monotonic() - start)
        s = pop()
        expanded += 1
        for g in actions:
            if not applicable(s, g) or (s, g) in forbidden:
                continue
            t = apply(s, g)
            if t in parent:
                continue
            parent[t] = (s, g)
            if goal_met(t, problem.goal):
                return Result("solved", plan_to(t), expanded, time.monotonic() - start)
            if how == "bfs":
                push(t)
            else:
                h = h_add(t, problem.goal, actions)
                if h < INF:
                    depth[t] = depth[s] + 1
                    heapq.heappush(heap, (h, depth[t], next(tie), t))
    return Result("unsolvable", [], expanded, time.monotonic() - start)


# --------------------------------------------------------------------------- executing a plan on a world


def parse_step(text: str) -> tuple[str, ...]:
    tok = re.findall(r"[^\s()]+", text.lower())
    if not tok:
        raise PddlError(f"plan step {text!r} is empty")
    return tuple(tok)


def execute(
    domain: Domain,
    objects: dict[str, str],
    state: frozenset,
    steps: list[tuple[str, ...]],
) -> dict:
    """Run ``steps`` on ``state``, checking every precondition (static ones too): what a symbolic world does."""
    objects = {**domain.constants, **objects}
    for k, step in enumerate(steps):
        act = domain.actions.get(step[0])
        if act is None:
            return {
                "executed": k,
                "failed_at": k,
                "step": show_atom(step),
                "reason": f"the world has no action {step[0]}",
                "state": state,
            }
        if len(step) - 1 != len(act.params):
            return {
                "executed": k,
                "failed_at": k,
                "step": show_atom(step),
                "reason": f"{step[0]} takes {len(act.params)} arguments",
                "state": state,
            }
        b = {}
        for (p, want), o in zip(act.params, step[1:], strict=True):
            if o not in objects:
                return {
                    "executed": k,
                    "failed_at": k,
                    "step": show_atom(step),
                    "reason": f"the world has no object {o}",
                    "state": state,
                }
            if not domain.is_a(objects[o], want):
                return {
                    "executed": k,
                    "failed_at": k,
                    "step": show_atom(step),
                    "reason": f"{o} is {_a(objects[o])}, not {_a(want)}",
                    "state": state,
                }
            b[p] = o
        missing = []
        for lit in act.pre:
            if not _holds_static(lit, b, state):
                a = _subst(lit.atom, b)
                missing.append(
                    show_atom(a) if lit.positive else f"(not {show_atom(a)})"
                )
        if missing:
            return {
                "executed": k,
                "failed_at": k,
                "step": show_atom(step),
                "reason": "these preconditions did not hold: " + " ".join(missing),
                "state": state,
            }
        state = (state - {_subst(a, b) for a in act.delete}) | {
            _subst(a, b) for a in act.add
        }
    return {
        "executed": len(steps),
        "failed_at": None,
        "step": None,
        "reason": None,
        "state": state,
    }
