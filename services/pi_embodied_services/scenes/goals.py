"""Goals over a scene, as data (``infra/gen_task``): what has to hold of the things for a task to be done.

A goal is one JSON object. These say one thing of the state:

    {"on": ["cup", "table"]}                      the second bears the first: it holds up a quarter of its weight or more
    {"in": ["cup", "tray"]}                       the first's middle is within the box around the second
    {"touch": ["cup", "agent"]}                   they touch
    {"held": "cup"}                               two parts of the agent touch it, and nothing else bears it
    {"near": ["cup", "plate"], "within": 0.05}    their middles are that close; the second may be a point [x, y, z],
                                                  and "axes": "xy" measures along those alone
    {"joint": "cabinet/door", "above": 1.0}       the joint is past a value: "above", "below", or both
    {"moved": "cup", "by": 0.1}                   its frame is that far from where it was when the episode began;
                                                  "along": [0, 0, 1] counts the way in that direction alone
    {"upright": "cup", "within": 0.2}             it leans at most that many radians more than when the episode began
    {"still": "cup", "under": 0.05}               it moves slower than that, in m/s

and these put them together:

    {"all": [...]}, {"any": [...]}, {"not": {...}}
    {"order": [...]}                              each in turn: the next one counts once the one before it has held
    {"for": 0.5, "goal": {...}}                   it has held without a break for that many seconds

``on`` and ``held`` are read off the forces of a moment, which one knock can make. So neither is taken to have changed, to
yes or to no, before it has been the other way for :data:`LASTS` seconds without a break. A task may say another time,
``{"held": "cup", "lasting": 1.0}``, or none with 0. What an episode begins with counts at once: the scene has settled.

A thing is named as in the scene, one link of an asset as ``cabinet/drawer``, the ground is ``world`` and whoever acts is
``agent``. :func:`read` checks a goal against what the scene has and refuses (SpecError) a name it has not, a thing that
can never move where it has to, and a joint's value that is outside its range. It returns a :class:`Goal`, which is asked
once a step, with the state ``task_env`` measures. Nothing of a goal is ever run as code.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from pi_embodied_services.scenes.spec import (  # fmt: skip
    SpecError,
    _matrix,
    _number,
    _object,
    _vector,
)

#: The deepest a goal goes, and the most objects in one.
MAX_DEPTH = 8
MAX_PARTS = 64
#: The share of a thing's weight what it is on holds up.
BEARS = 0.25
#: The share of a held thing's weight something else may hold up.
RESTS = 0.05
#: Seconds ``on`` and ``held`` must last to count, when the goal does not say.
LASTS = 0.2
AGENT = "agent"
WORLD = "world"
#: The keys that name the kinds of goal, and what else each may and must have.
KINDS = {
    "on": ((), ("lasting",)),
    "in": ((), ()),
    "touch": ((), ()),
    "held": ((), ("lasting",)),
    "near": (("within",), ("axes",)),
    "joint": ((), ("above", "below")),
    "moved": (("by",), ("along",)),
    "upright": (("within",), ()),
    "still": (("under",), ()),
    "all": ((), ()),
    "any": ((), ()),
    "not": ((), ()),
    "order": ((), ()),
    "for": (("goal",), ()),
}


def _g(x: float) -> str:
    return f"{x:.3g}"


def middle(state: dict, name: str) -> list[float]:
    """The middle of a thing's box, or of one link's, in the world; the agent's own point."""
    if name == AGENT:
        return state["agent"]["pos"]
    thing, _, link = name.partition("/")
    of = state["things"][thing]
    if link:
        of = of["links"][link]
    low, high = of["box"]
    half = [(a + b) / 2 for a, b in zip(low, high)]
    rows = _matrix(of["quat"])
    return [p + sum(r * h for r, h in zip(row, half)) for p, row in zip(of["pos"], rows)]  # fmt: skip


def touching(state: dict, a: str, b: str) -> list[float]:
    """The upward force on ``a`` of every contact it has with ``b``, in newtons."""

    def of(want, thing, link):
        return want == thing or want == f"{thing}/{link}"

    out = []
    for thing, link, other, part, up in state["touch"]:
        if of(a, thing, link) and of(b, other, part):
            out.append(up)
        elif of(b, thing, link) and of(a, other, part):
            out.append(-up)
    return out


def _within(state: dict, a: str, b: str) -> bool:
    at = middle(state, a)
    thing, _, link = b.partition("/")
    of = state["things"][thing]
    if link:
        of = of["links"][link]
    away = [x - p for x, p in zip(at, of["pos"])]
    rows = _matrix(of["quat"])
    local = [sum(rows[i][k] * away[i] for i in range(3)) for k in range(3)]
    return all(lo <= x <= hi for lo, x, hi in zip(of["box"][0], local, of["box"][1]))


def held(state: dict, name: str) -> bool:
    parts, borne = set(), 0.0
    for thing, link, other, part, up in state["touch"]:
        if other == name:
            thing, link, other, part, up = other, part, thing, link, -up
        if thing != name:
            continue
        if other == AGENT:
            parts.add(part)
        else:
            borne += max(0.0, up)
    return len(parts) >= 2 and borne <= RESTS * state["things"][name]["weight"]


class Goal:
    """A checked goal. :meth:`begin` before an episode, then :meth:`holds` once for every state of it, in order."""

    def __init__(self, parts: list, root: Callable[[dict], bool], said: list[str]):
        self._parts, self._root = parts, root
        self._first = True
        #: What each part that looks at the state asks for, in words.
        self.said = said
        #: What each found in the last state, and in words how it was; None for one that was not asked.
        self.found: list[tuple[bool, str] | None] = [None] * len(said)

    def begin(self) -> None:
        for part in self._parts:
            part.count, part.yes = 0.0, False
        self._first = True
        self.found[:] = [None] * len(self.said)

    def holds(self, state: dict) -> bool:
        self.found[:] = [None] * len(self.said)
        held = self._root(state)
        self._first = False
        return held

    def memory(self) -> list[float]:
        """What the goal remembers of the episode, each in [0, 1]: how far an ``order`` and a ``for`` have come, and how
        far an ``on`` or a ``held`` is from no (0) to yes (1). A policy that is not told these cannot know what is left
        to do."""
        return [part.far() for part in self._parts]


class _Memory:
    def __init__(self, whole: float):
        self.count, self.whole, self.yes = 0.0, whole, False

    def far(self) -> float:
        share = min(1.0, self.count / self.whole)
        return 1.0 - share if self.yes else share


def read(value, has: dict, step_s: float, where: str = "goal") -> Goal:
    """The goal of a parsed JSON value. ``has`` is what the scene holds: ``things``, by name whether each is ``free``,
    its ``links`` and whether these can ``move``, and ``joints``, by name their ``range``. ``step_s`` is the time from one
    state to the next."""
    memories: list[_Memory] = []
    said: list[str] = []
    goal = Goal(memories, lambda state: False, said)
    count = 0

    def thing(name, at: str, moves=False, agent=False, world=False, links=True) -> str:
        if not isinstance(name, str):
            raise SpecError(f"{at} must be a name")
        if name == AGENT and agent or name == WORLD and world:
            return name
        base, slash, link = name.partition("/")
        known = has["things"].get(base)
        if known is None or slash and (not links or link not in known["links"]):
            what = "no thing of the scene" + (" or link of one" if links else "")
            raise SpecError(f"{at} names {name[:80]!r}, which is {what}")
        if moves and not (known["free"] or link and known["links"][link]):
            raise SpecError(f"{at}: {name} is fixed and never moves")
        return name

    def two(v, at: str) -> list:
        if not isinstance(v, list) or len(v) != 2:
            raise SpecError(f"{at} must be a list of two")
        return v

    def leaf(text: str, look: Callable[[dict], tuple[bool, str]]):
        k = len(said)
        said.append(text)

        def ask(state):
            goal.found[k] = found = look(state)
            return found[0]

        return ask

    def lasting(v: dict, at: str, look: Callable[[dict], tuple[bool, str]]):
        """``look``, whose answer changes only once it has been another one for a while."""
        seconds = _number(v["lasting"], f"{at}.lasting", 0.0, 60.0) if "lasting" in v else LASTS  # fmt: skip
        steps = math.ceil(seconds / step_s - 1e-9)
        if steps <= 0:
            return look
        memory = _Memory(steps)
        memories.append(memory)

        def slow(state):
            now, text = look(state)
            if goal._first:
                memory.yes = now
            memory.count = 0.0 if now == memory.yes else memory.count + 1
            if memory.count > memory.whole:
                memory.yes, memory.count = now, 0.0
            if memory.yes != now:
                text += f", for less than {_g(seconds)} s"
            return memory.yes, text

        return slow

    def build(v, at: str, depth: int):
        nonlocal count
        count += 1
        if depth > MAX_DEPTH or count > MAX_PARTS:
            raise SpecError(f"{where} has over {MAX_PARTS} parts or is over {MAX_DEPTH} deep")  # fmt: skip
        named = [k for k in KINDS if isinstance(v, dict) and k in v]
        if len(named) != 1:
            raise SpecError(f"{at} must be an object with one of {', '.join(KINDS)}")
        kind = named[0]
        _object(v, at, (kind, *KINDS[kind][0]), KINDS[kind][1])
        x, at = v[kind], f"{at}.{kind}"
        if kind in ("all", "any", "order"):
            if not isinstance(x, list) or not x:
                raise SpecError(f"{at} must be a list of goals")
            memory = _Memory(len(x)) if kind == "order" else None
            if memory:
                memories.append(memory)
            of = [build(g, f"{at}[{i}]", depth + 1) for i, g in enumerate(x)]
            if memory is None:
                both = all if kind == "all" else any
                # Every one is asked, for its memory and for what is said of it.
                return lambda state: both([g(state) for g in of])

            def in_turn(state):
                if memory.count < len(of) and of[int(memory.count)](state):
                    memory.count += 1
                return memory.count == len(of)

            return in_turn
        if kind == "not":
            inner = build(x, at, depth + 1)
            return lambda state: not inner(state)
        if kind == "for":
            seconds = _number(x, at, step_s, 60.0)
            memory = _Memory(math.ceil(seconds / step_s - 1e-9))
            memories.append(memory)
            inner = build(v["goal"], f"{at}.goal", depth + 1)

            def unbroken(state):
                memory.count = memory.count + 1 if inner(state) else 0.0
                return memory.count > memory.whole

            return unbroken
        if kind == "on":
            a, b = two(x, at)
            a, b = thing(a, at, moves=True, links=False), thing(b, at, world=True)
            if a == b.partition("/")[0]:
                raise SpecError(f"{at} names {a} twice")

            def on(state):
                up = sum(touching(state, a, b))
                share = up / state["things"][a]["weight"]
                return share >= BEARS, f"{b} bears {_g(100 * share)}% of {a}'s weight"

            return leaf(f"{a} on {b}", lasting(v, at, on))
        if kind == "in":
            a, b = two(x, at)
            a, b = thing(a, at, moves=True), thing(b, at)
            if a.partition("/")[0] == b.partition("/")[0]:
                raise SpecError(f"{at} names {a.partition('/')[0]} twice")

            def inside(state):
                yes = _within(state, a, b)
                return yes, f"{a} is {'' if yes else 'not '}within {b}"

            return leaf(f"{a} in {b}", inside)
        if kind == "touch":
            a, b = two(x, at)
            a, b = thing(a, at, agent=True, world=True), thing(b, at, agent=True, world=True)  # fmt: skip
            if a == b or {a, b} == {AGENT, WORLD}:
                raise SpecError(f"{at} must name two things that can touch")

            def touch(state):
                yes = bool(touching(state, a, b))
                return yes, f"{a} {'touches' if yes else 'does not touch'} {b}"

            return leaf(f"{a} touches {b}", touch)
        if kind == "held":
            a = thing(x, at, moves=True, links=False)

            def is_held(state):
                yes = held(state, a)
                return yes, f"{a} is {'' if yes else 'not '}held"

            return leaf(f"{a} held", lasting(v, at, is_held))
        if kind == "near":
            a, b = two(x, at)
            a = thing(a, at, agent=True)
            if isinstance(b, list):
                b = _vector(b, f"{at}[1]", 3, -100.0, 100.0)
            else:
                b = thing(b, at, agent=True)
            if a == b:
                raise SpecError(f"{at} names {a} twice")
            within = _number(v["within"], f"{at}.within", 1e-4, 100.0)
            axes = v.get("axes", "xyz")
            if axes not in ("x", "y", "z", "xy", "xz", "yz", "xyz"):
                raise SpecError(f"{at}.axes must be some of xyz, in that order")
            to = b if isinstance(b, str) else f"[{', '.join(map(_g, b))}]"

            def near(state):
                p, q = middle(state, a), middle(state, b) if isinstance(b, str) else b
                d = math.sqrt(sum((p[k] - q[k]) ** 2 for k in map("xyz".index, axes)))
                return d <= within, f"{a} is {_g(d)} m from {to}"

            return leaf(f"{a} within {_g(within)} m of {to} along {axes}", near)
        if kind == "joint":
            if not isinstance(x, str) or x not in has["joints"]:
                raise SpecError(f"{at} names {str(x)[:80]!r}, which is no joint of the scene's assets")  # fmt: skip
            span = has["joints"][x]["range"] or [-100.0, 100.0]
            if "above" not in v and "below" not in v:
                raise SpecError(f"{at} needs above or below")
            low = _number(v["above"], f"{at}.above", *span) if "above" in v else -math.inf  # fmt: skip
            high = _number(v["below"], f"{at}.below", *span) if "below" in v else math.inf  # fmt: skip
            if low >= high:
                raise SpecError(f"{at}.above is not under its below")

            def joint(state):
                q = state["joints"][x]["pos"]
                return low < q < high, f"{x} is at {_g(q)}"

            bounds = " and ".join(f"{k} {_g(v[k])}" for k in ("above", "below") if k in v)  # fmt: skip
            return leaf(f"{x} {bounds}", joint)
        a = thing(x, at, moves=True, links=False)
        if kind == "moved":
            by = _number(v["by"], f"{at}.by", 1e-3, 100.0)
            along = None
            if "along" in v:
                along = _vector(v["along"], f"{at}.along", 3, -1.0, 1.0)
                length = math.hypot(*along)
                if length < 1e-3:
                    raise SpecError(f"{at}.along has no direction")
                along = [c / length for c in along]

            def moved(state):
                t = state["things"][a]
                way = [p - q for p, q in zip(t["pos"], t["start"]["pos"])]
                d = math.hypot(*way) if along is None else sum(p * q for p, q in zip(way, along))  # fmt: skip
                return d >= by, f"{a} has moved {_g(d)} m"

            to = "" if along is None else f" along [{', '.join(map(_g, along))}]"
            return leaf(f"{a} moved {_g(by)} m{to}", moved)
        if kind == "upright":
            within = _number(v["within"], f"{at}.within", 1e-3, math.pi)

            def upright(state):
                t = state["things"][a]
                # What pointed up in its own frame when the episode began, and where that points now.
                up = _matrix(t["start"]["quat"])[2]
                now = sum(r * c for r, c in zip(_matrix(t["quat"])[2], up))
                lean = math.acos(max(-1.0, min(1.0, now)))
                return lean <= within, f"{a} leans {_g(lean)} rad"

            return leaf(f"{a} upright within {_g(within)} rad", upright)
        under = _number(v["under"], f"{at}.under", 1e-3, 100.0)

        def still(state):
            speed = math.hypot(*state["things"][a]["vel"])
            return speed < under, f"{a} moves at {_g(speed)} m/s"

        return leaf(f"{a} slower than {_g(under)} m/s", still)

    goal._root = build(value, where, 1)
    return goal
