"""Tasks that stand on a scene: goals as data (``scenes/goals.py``), the task file (``scenes/task.py``), a task's own
functions in a process of theirs (``scenes/functions.py``), ``PiTask-v0`` and the admission job.

What steps a scene is skipped where MuJoCo is not installed, and what needs a uid of its own where nobody is root.
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from pi_embodied_services.rl.sandbox import IsolationError
from pi_embodied_services.scenes import functions, goals, picture, task
from pi_embodied_services.scenes.asset_store import AssetStore
from pi_embodied_services.scenes.functions import FunctionError, Functions
from pi_embodied_services.scenes.spec import SpecError
from pi_embodied_services.utils import code_exec

STEP = task.STEP_S
UPRIGHT = [1.0, 0.0, 0.0, 0.0]
rooted = pytest.mark.skipif(
    not (sys.platform.startswith("linux") and os.getuid() == 0),
    reason="only root on Linux can give a program a uid of its own",
)


# ---------------------------------------------------------------------------
# Goals


HAS = {
    "things": {
        "cup": {"free": True, "links": {}},
        "plate": {"free": True, "links": {}},
        "table": {"free": False, "links": {}},
        "cabinet": {"free": False, "links": {"frame": False, "drawer": True}},
    },
    "joints": {
        "cabinet/slide": {"range": [0.0, 0.3]},
        "cabinet/wheel": {"range": None},
    },
}


def lying(pos=(0, 0, 0), quat=UPRIGHT, half=0.05, vel=(0, 0, 0), **more) -> dict:
    pos, quat = list(pos), list(quat)
    return {"pos": pos, "quat": quat, "box": [[-half] * 3, [half] * 3], "vel": list(vel), "weight": 10.0,
            "start": {"pos": pos, "quat": quat}, **more}  # fmt: skip


def state(touch=(), slide=0.0, wheel=0.0, agent=(0, 0, 1), **things) -> dict:
    drawer = {"pos": [2.0, 0.0, 0.0], "quat": UPRIGHT, "box": [[-0.2] * 3, [0.2] * 3]}
    here = {
        "cup": lying(),
        "plate": lying((1, 0, 0)),
        "table": lying((0, 0, -1), half=0.5),
        "cabinet": lying((2, 0, 0), half=0.5, links={"frame": drawer, "drawer": drawer}),
    }  # fmt: skip
    return {
        "agent": {"pos": list(agent)},
        "things": here | things,
        "joints": {"cabinet/slide": {"pos": slide}, "cabinet/wheel": {"pos": wheel}},
        "touch": [list(t) for t in touch],
    }


def holds(goal, *states) -> bool:
    of = goals.read(goal, HAS, STEP)
    of.begin()
    return [of.holds(s) for s in states][-1]


def bears(a, b, up, part=None) -> tuple:
    return (a, None, b, part, up)


def turned(rad) -> list[float]:
    return [math.cos(rad / 2), math.sin(rad / 2), 0.0, 0.0]


@pytest.mark.parametrize(
    ("goal", "yes", "no"),
    [
        ({"on": ["cup", "table"]}, state([bears("cup", "table", 2.5)]), state([bears("cup", "table", 2.4)])),
        # The same contact listed the other way round: the cup pushes the table down.
        ({"on": ["cup", "table"]}, state([bears("table", "cup", -9.0)]), state([bears("table", "cup", 9.0)])),
        ({"on": ["cup", "world"]}, state([bears("cup", "world", 9.0)]), state([bears("cup", "table", 9.0)])),
        ({"on": ["cup", "cabinet/drawer"]}, state([bears("cup", "cabinet", 9.0, "drawer")]), state([bears("cup", "cabinet", 9.0, "frame")])),
        ({"on": ["cup", "cabinet"]}, state([bears("cup", "cabinet", 1.5, "drawer"), bears("cup", "cabinet", 1.5, "frame")]), state()),
        ({"in": ["cup", "cabinet/drawer"]}, state(cup=lying((2.1, 0.1, -0.1))), state(cup=lying((2.3, 0, 0)))),
        # A box that reaches up from where it stands and lies on its side: up is then the way of -y.
        ({"in": ["cup", "table"]}, state(cup=lying((0, -0.5, -1)), table=lying((0, 0, -1), turned(math.pi / 2)) | {"box": [[-0.1, -0.1, 0], [0.1, 0.1, 1]]}), state(cup=lying((0, 0.5, -1)), table=lying((0, 0, -1), turned(math.pi / 2)) | {"box": [[-0.1, -0.1, 0], [0.1, 0.1, 1]]})),
        ({"in": ["cup", "table"]}, state(cup=lying((0.4, 0, -1)), table=lying((0, 0, -1), turned(0.5), half=0.5)), state(cup=lying((0, 0.65, -1)), table=lying((0, 0, -1), turned(0.2), half=0.5))),
        ({"touch": ["cup", "agent"]}, state([bears("agent", "cup", 0.0)]), state([bears("cup", "table", 9.0)])),
        ({"near": ["cup", "plate"], "within": 1.0}, state(), state(plate=lying((1.01, 0, 0)))),
        ({"near": ["cup", [0.3, 0.4, 9]], "within": 0.5, "axes": "xy"}, state(), state(cup=lying((-0.01, 0, 0)))),
        ({"near": ["agent", "cup"], "within": 0.5}, state(agent=(0, 0, 0.5)), state(agent=(0, 0, 0.51))),
        ({"joint": "cabinet/slide", "above": 0.2}, state(slide=0.21), state(slide=0.2)),
        ({"joint": "cabinet/slide", "above": 0.1, "below": 0.2}, state(slide=0.15), state(slide=0.25)),
        ({"joint": "cabinet/wheel", "below": -7.0}, state(wheel=-8.0), state(wheel=-6.0)),
        ({"moved": "cup", "by": 0.1}, state(cup=lying((0, 0.1, 0)) | {"start": lying()}), state(cup=lying((0, 0.09, 0)) | {"start": lying()})),
        ({"moved": "cup", "by": 0.1, "along": [0, 0, 0.5]}, state(cup=lying((9, 0, 0.1)) | {"start": lying()}), state(cup=lying((9, 0, -0.1)) | {"start": lying()})),
        ({"upright": "cup", "within": 0.2}, state(cup=lying(quat=turned(0.19)) | {"start": lying()}), state(cup=lying(quat=turned(-0.21)) | {"start": lying()})),
        ({"still": "cup", "under": 0.1}, state(cup=lying(vel=(0.05, 0.05, 0.05))), state(cup=lying(vel=(0.1, 0, 0)))),
        ({"not": {"still": "cup", "under": 0.1}}, state(cup=lying(vel=(1, 0, 0))), state()),
        ({"all": [{"near": ["cup", "plate"], "within": 2}, {"joint": "cabinet/slide", "above": 0.2}]}, state(slide=0.3), state()),
        ({"any": [{"near": ["cup", "plate"], "within": 0.1}, {"joint": "cabinet/slide", "above": 0.2}]}, state(slide=0.3), state()),
    ],
)  # fmt: skip
def test_a_goal_holds_where_it_should_and_not_beside_it(goal, yes, no):
    assert holds(goal, yes) is True
    assert holds(goal, no) is False


def test_a_thing_is_held_by_two_parts_of_the_agent_and_by_nothing_else():
    left, right = bears("cup", "agent", 5.0, "left"), bears("agent", "cup", -5.0)
    right = ("agent", "right", "cup", None, -5.0)
    goal = {"held": "cup"}
    assert holds(goal, state([left, right]))
    assert not holds(goal, state([left]))
    assert not holds(goal, state([left, left]))
    assert not holds(goal, state([left, right, bears("cup", "table", 1.0)]))
    # What lies on the cup pushes it down and does not bear it, nor does a touch from the side.
    assert holds(goal, state([left, right, bears("cup", "plate", -4.0), bears("cup", "table", 0.1)]))  # fmt: skip
    assert not holds(goal, state([left, right, ("table", None, "cup", None, -4.0)]))
    assert not holds({"held": "plate"}, state([left, right]))


def test_an_order_counts_each_goal_in_its_turn_and_remembers():
    slide = lambda v: {"joint": "cabinet/slide", "above": v}  # noqa: E731
    goal = {"order": [slide(0.2), {"not": slide(0.1)}]}
    shut, open_ = state(slide=0.0), state(slide=0.3)
    assert not holds(goal, shut)
    assert not holds(goal, shut, open_)
    assert holds(goal, open_, shut)
    # Done is done.
    assert holds(goal, open_, shut, open_)
    of = goals.read(goal, HAS, STEP)
    of.begin()
    assert of.memory() == [0.0]
    of.holds(open_)
    assert of.memory() == [0.5] and of.found[1] is None and of.found[0][0]
    of.begin()
    assert of.memory() == [0.0] and of.found == [None, None]
    # Both hold at once: still one a step.
    both = {"order": [slide(0.1), slide(0.2)]}
    assert not holds(both, open_) and holds(both, open_, open_)


def test_a_goal_has_to_hold_without_a_break_for_as_long_as_it_says():
    goal = {"for": 3 * STEP, "goal": {"joint": "cabinet/slide", "above": 0.2}}
    yes, no = state(slide=0.3), state()
    assert not holds(goal, yes, yes, yes)
    assert holds(goal, yes, yes, yes, yes)
    assert not holds(goal, yes, yes, no, yes, yes)
    of = goals.read(goal, HAS, STEP)
    of.begin()
    of.holds(yes)
    assert of.memory() == [pytest.approx(1 / 3)]


@pytest.mark.parametrize("goal", [{"on": ["cup", "table"]}, {"held": "cup"}])
def test_one_knock_is_no_on_and_no_held_and_one_slip_ends_neither(goal):
    if "on" in goal:
        yes = state([bears("cup", "table", 9.0)])
    else:
        yes = state([bears("cup", "agent", 5.0, "l"), bears("cup", "agent", 5.0, "r")])
    no = state()
    n = round(goals.LASTS / STEP)
    # Four steps of it are over 0.2 s only with the state they began from.
    assert not holds(goal, no, yes)
    assert not holds(goal, no, *[yes] * n)
    assert holds(goal, no, *[yes] * (n + 1))
    assert not holds(goal, no, *[yes] * n, no, *[yes] * n)
    # The other way as well, so that a slip of the fingers does not make a thing let go.
    assert holds(goal, yes) and holds(goal, yes, *[no] * n)
    assert not holds({"not": goal}, yes, *[no] * n)
    assert holds({"not": goal}, yes, *[no] * (n + 1))
    # As long as the task says, or not at all.
    assert holds(goal | {"lasting": 0}, no, yes)
    assert not holds(goal | {"lasting": 0.5}, no, *[yes] * 10)
    assert holds(goal | {"lasting": 0.5}, no, *[yes] * 11)
    # In an order it is first asked in its turn, and that is not the beginning of the episode.
    order = {"order": [{"joint": "cabinet/slide", "above": 0.2}, goal]}
    assert not holds(order, state(slide=0.3), yes, yes)
    of = goals.read(goal, HAS, STEP)
    of.begin()
    seen = [(of.holds(s), of.memory()[0]) for s in (no, yes, yes, no, yes, yes, yes, yes, yes, no)]  # fmt: skip
    assert [round(m, 2) for _, m in seen] == [0, 0.25, 0.5, 0, 0.25, 0.5, 0.75, 1, 1, 0.75]  # fmt: skip
    assert [y for y, _ in seen] == [False] * 8 + [True] * 2
    assert of.found[0][1].endswith("for less than 0.2 s")
    of.begin()
    assert of.memory() == [0.0]


def test_every_part_is_said_in_words_with_what_was_found():
    of = goals.read({"any": [{"near": ["cup", "plate"], "within": 0.1}, {"joint": "cabinet/slide", "above": 0.2, "below": 0.25}, {"on": ["cup", "table"]}]}, HAS, STEP)  # fmt: skip
    of.begin()
    of.holds(state([bears("cup", "table", 5.0)], slide=0.1))
    assert of.said == ["cup within 0.1 m of plate along xyz", "cabinet/slide above 0.2 and below 0.25", "cup on table"]  # fmt: skip
    assert of.found == [(False, "cup is 1 m from plate"), (False, "cabinet/slide is at 0.1"), (True, "table bears 50% of cup's weight")]  # fmt: skip


@pytest.mark.parametrize(
    ("goal", "why"),
    [
        ({}, "one of on, in"),
        ([], "one of on, in"),
        ({"on": ["cup", "table"], "held": "cup"}, "one of on, in"),
        ({"on": ["cup", "table"], "within": 1}, "unknown key 'within'"),
        ({"on": ["cup"]}, "list of two"),
        ({"on": ["cup", "cup"]}, "twice"),
        ({"on": ["mug", "table"]}, "'mug', which is no thing"),
        ({"on": [3, "table"]}, "must be a name"),
        ({"on": ["table", "world"]}, "never moves"),
        ({"on": ["cabinet/drawer", "table"]}, "no thing of the scene"),
        ({"in": ["cup", "world"]}, "no thing"),
        ({"in": ["cabinet/frame", "table"]}, "never moves"),
        ({"in": ["cabinet/drawer", "cabinet"]}, "twice"),
        ({"in": ["cup", "cabinet/shelf"]}, "'cabinet/shelf'"),
        ({"touch": ["agent", "world"]}, "two things that can touch"),
        ({"touch": ["cup", "cup"]}, "two things that can touch"),
        ({"held": "table"}, "never moves"),
        ({"held": "cup", "lasting": 61}, "must be in"),
        ({"in": ["cup", "plate"], "lasting": 1}, "unknown key 'lasting'"),
        ({"near": ["cup", "cup"], "within": 1}, "twice"),
        ({"near": ["cup", "plate"]}, "needs within"),
        ({"near": ["cup", "plate"], "within": 0}, "must be in"),
        ({"near": ["cup", [0, 0]], "within": 1}, "list of 3"),
        ({"near": ["cup", "plate"], "within": 1, "axes": "zx"}, "some of xyz"),
        ({"near": ["cup", "world"], "within": 1}, "no thing"),
        ({"joint": "cabinet/door", "above": 1}, "no joint"),
        ({"joint": ["cabinet/slide"], "above": 1}, "no joint"),
        ({"joint": "cabinet/slide"}, "above or below"),
        ({"joint": "cabinet/slide", "above": 0.4}, "must be in"),
        ({"joint": "cabinet/slide", "above": 0.2, "below": 0.2}, "not under"),
        ({"moved": "cup", "by": 1, "along": [0, 0, 0]}, "no direction"),
        ({"moved": "table", "by": 1}, "never moves"),
        ({"upright": "cup", "within": 4}, "must be in"),
        ({"still": "cup", "under": -1}, "must be in"),
        ({"still": "cup", "under": True}, "must be a number"),
        ({"all": []}, "list of goals"),
        ({"order": {"held": "cup"}}, "list of goals"),
        ({"not": "cup"}, "one of on, in"),
        ({"for": 0.01, "goal": {"held": "cup"}}, "must be in"),
        ({"for": 1}, "needs goal"),
        ({"any": [{"held": "cup"}] * 64}, "over 64 parts"),
    ],
)  # fmt: skip
def test_a_goal_the_scene_cannot_have_is_refused(goal, why):
    with pytest.raises(SpecError, match=why.replace("[", r"\[")):
        goals.read(goal, HAS, STEP)


def test_a_goal_too_deep_is_refused():
    goal = {"held": "cup"}
    for _ in range(goals.MAX_DEPTH - 1):
        goal = {"not": goal}
    goals.read(goal, HAS, STEP)
    with pytest.raises(SpecError, match="deep"):
        goals.read({"not": goal}, HAS, STEP)


# ---------------------------------------------------------------------------
# The file


def box(name, size, mass=None, **more) -> dict:
    shape = {"type": "box", "size": list(size), **({"mass": mass} if mass else {})}
    return {"name": name, "geoms": [shape], **more}


def tray(**more) -> dict:
    wall = lambda size, pos: {"type": "box", "size": size, "pos": pos}  # noqa: E731
    return {"name": "tray", "fixed": True, "pos": [0.25, 0, 0.4], "geoms": [
        wall([0.2, 0.2, 0.01], [0, 0, 0.005]), wall([0.2, 0.01, 0.05], [0, 0.1, 0.025]), wall([0.2, 0.01, 0.05], [0, -0.1, 0.025]),
        wall([0.01, 0.18, 0.05], [0.095, 0, 0.025]), wall([0.01, 0.18, 0.05], [-0.095, 0, 0.025])], **more}  # fmt: skip


def cabinet(**more) -> dict:
    """A box with a drawer that slides out towards -x, with a bar on it to pull at."""
    return {"name": "cabinet", "pos": [0.35, 0, 0.0], **more, "spec": {
        "version": 1, "name": "cabinet", "mount": "mounted",
        "links": [
            {"name": "frame", "geoms": [{"type": "box", "size": [0.3, 0.4, 0.2], "pos": [0, 0, 0.1]}]},
            {"name": "drawer", "geoms": [{"type": "box", "size": [0.24, 0.3, 0.08], "mass": 0.4}, {"type": "box", "size": [0.02, 0.03, 0.12], "pos": [-0.15, 0, 0.06], "mass": 0.05}]},
        ],
        "joints": [{"name": "slide", "parent": "frame", "child": "drawer", "type": "slide", "axis": [-1, 0, 0], "origin": [-0.02, 0, 0.26], "range": [0, 0.2], "damping": 5}],
    }}  # fmt: skip


def desk(*more, **keys) -> dict:
    table = box("table", (1.2, 0.8, 0.4), fixed=True, pos=[0, 0, 0.2])
    return {"version": 2, "name": "desk", "world": {"size": [3, 3, 2]}, "bodies": [table, *more], **keys}  # fmt: skip


def cube(at=(-0.2, 0), **more) -> dict:
    return box("cube", (0.04, 0.04, 0.04), 0.1, place={"on": "table", "at": list(at)}, **more)  # fmt: skip


INTO = {"all": [{"in": ["cube", "tray"]}, {"not": {"held": "cube"}}, {"still": "cube", "under": 0.05}]}  # fmt: skip


def tasked(scene=None, **more) -> dict:
    out = {
        "version": 1,
        "name": "cube_in_tray",
        "instruction": "Put the cube into the tray.",
        "scene": scene or desk(cube(), tray()),
        "goal": INTO,
        "horizon": 120,
        **more,
    }
    return {k: v for k, v in out.items() if v is not None}


def text(value) -> bytes:
    return json.dumps(value).encode()


@pytest.fixture
def store(tmp_path) -> AssetStore:
    (tmp_path / "store").mkdir()
    return AssetStore(tmp_path / "store")


REWARD = "def reward(state, action):\n    return 1.5\n"


def test_a_task_is_read_and_its_scene_kept_by_digest(store):
    one = task.load(text(tasked(program=REWARD)), store)
    assert one.functions == ("reward",) and not one.template
    kept = task.pack(one, None, store)
    digest = json.loads(kept)["scene"]
    assert store.get(digest, 1 << 20, "scene") == task.text_of(one.scene)
    again = task.load(kept, store)
    assert again.scene == one.scene and again.spec["scene"] == digest
    # What it names goes along, and what else is in the store does not.
    robot = arm(store)
    store.put(b"other")
    one = task.load(text(tasked(store.put(text(desk(cube(), robot=robot)) + b"\n"))), store)  # fmt: skip
    there = AssetStore(store.root / "there")
    assert task.pack(one, store, there) == task.text_of(one.spec)
    assert {f.name for f in there.root.rglob("*") if f.is_file()} == {one.spec["scene"], robot["asset"]}  # fmt: skip
    with pytest.raises(SpecError, match="no store was named"):
        task.load(kept)
    # A success of its own is goal enough.
    task.load(text(tasked(goal=None, program="def success(state):\n    return True\n")))
    assert task.load(text(tasked(scene=desk(cube(), tray(), variants={"set": []})))).template  # fmt: skip


@pytest.mark.parametrize(
    ("more", "why"),
    [
        ({"version": True}, "version must be 1"),
        ({"version": 2}, "version must be 1"),
        ({"name": "Cube"}, "name must be"),
        ({"instruction": " "}, "one line"),
        ({"instruction": "a\nb"}, "one line"),
        ({"instruction": 3}, "one line"),
        ({"horizon": 0}, "horizon"),
        ({"horizon": 5001}, "horizon"),
        ({"horizon": 10.0}, "horizon"),
        ({"agent": {"type": "puck"}}, "agent.type"),
        ({"agent": {"type": "robot", "pos": [0, 0, 1]}}, "the gripper's"),
        ({"agent": {"pos": [0, 0, 1]}}, "the gripper's"),
        ({"agent": {"type": "gripper", "pos": [0, 0]}}, "list of 3"),
        ({"start": []}, "start must be"),
        ({"never": {}}, "never must be"),
        ({"never": [INTO] * 17}, "never must be"),
        ({"goal": None}, "needs a goal"),
        ({"goal": None, "program": REWARD}, "needs a goal"),
        ({"robot": 1}, "unknown key"),
        ({"scene": {"version": 1}}, "version 2"),
        ({"scene": [2]}, "version 2"),
        ({"scene": "a" * 64}, "not in the asset store"),
        ({"scene": "../x"}, "named by its SHA-256"),
        ({"program": 3}, "must be Python text"),
        ({"program": "x = '" + "a" * task.PROGRAM_BYTES + "'"}, "must be Python text"),
        ({"program": "def reward(:"}, "does not parse"),
        ({"program": "x = 1"}, "defines none of"),
        ({"program": "import os\n" + REWARD}, "imports 'os'"),
        ({"program": "def reward(state):\n    return 1"}, "must take exactly"),
        ({"program": REWARD + REWARD}, "2 times"),
    ],
)  # fmt: skip
def test_a_task_that_is_none_is_refused(store, more, why):
    with pytest.raises(SpecError, match=why):
        task.load(text(tasked(**more)), store)


def test_what_a_task_can_need_is_read_once_and_kept(store):
    inner = store.put(b"mesh")
    record = store.put(text({"links": [{"mesh": inner}]}))
    held = task.Loaded.of(store, text({"asset": record, "other": "b" * 64}))
    assert set(held.held) == {inner, record}
    for digest in (inner, record):
        (store.root / digest[:2] / digest).unlink()
    for one in (held, held.for_one_scene()):
        assert one.get(inner, 4, "a mesh") == b"mesh"
        with pytest.raises(SpecError, match="over the 3 bytes"):
            one.get(inner, 3, "a mesh")
        with pytest.raises(SpecError, match="not in the asset store"):
            one.get("b" * 64, 9, "a mesh")
        with pytest.raises(SpecError, match="named by its SHA-256"):
            one.get("../x", 9, "a mesh")
    assert held.for_one_scene().shapes == {} and held.shapes is None


# ---------------------------------------------------------------------------
# The functions


@pytest.fixture
def anyone(monkeypatch):
    """The same process, under this one's uid: what it answers is tested wherever the tests run."""
    monkeypatch.setattr(functions, "own_uid", lambda: (None, None))


def test_functions_are_refused_where_no_uid_is_their_own(monkeypatch):
    monkeypatch.setenv(code_exec.ALLOW_UNISOLATED_ENV, "1")
    monkeypatch.setattr(os, "getuid", lambda: 1000)
    monkeypatch.setattr(code_exec, "take_uid", lambda: pytest.fail("asked for a uid"))
    with pytest.raises(IsolationError, match="root on Linux"):
        Functions(REWARD, ("reward",))
    monkeypatch.setattr(os, "getuid", lambda: 0)
    monkeypatch.setattr(code_exec, "_proc_isolation_relevant", lambda: True)
    monkeypatch.setattr(code_exec, "take_uid", lambda: None)
    with pytest.raises(IsolationError, match="root on Linux"):
        Functions(REWARD, ("reward",))


ALL = """
import numpy as np

calls = 0

def reward(state, action):
    global calls
    calls += 1
    state["x"] = 99
    return np.float64(state["x"] - 98) * calls * action[0]

def success(state):
    return bool(state["x"] > 1)

def observe(state):
    return np.array([state["x"], 2.0])

def reset(state, draws):
    return {"things": {"cube": {"pos": np.array([draws[0], 0, 1])}}, "joints": {"a/b": np.float32(0.5)}}
"""


def test_functions_answer_with_checked_values(anyone):
    f = Functions(ALL, ("reward", "success", "observe", "reset"))
    try:
        got = f.ask(("reward", "success", "observe"), {"x": 1}, action=[2.0])
        # What one writes into the state another does not see.
        assert got == {"reward": 2.0, "success": False, "observe": [1.0, 2.0]}
        assert f.ask(("reward",), {"x": 1}, action=[2.0]) == {"reward": 4.0}
        put = f.ask(("reset",), {}, draws=[0.25] * 32)["reset"]
        assert put == {"things": {"cube": {"pos": [0.25, 0.0, 1.0], "quat": UPRIGHT}}, "joints": {"a/b": 0.5}}  # fmt: skip
        child = f._child
    finally:
        f.close()
    assert child.returncode is not None and not Path(f._work).exists()
    with pytest.raises(FunctionError, match="has ended"):
        f.ask(("success",), {"x": 1})
    f.close()


@pytest.mark.parametrize(
    ("body", "why"),
    [
        ("reward(state, action):\n    return None", "no finite number"),
        ("reward(state, action):\n    return True", "no finite number"),
        ("reward(state, action):\n    return float('nan')", "raised|no JSON|JSON"),
        ("reward(state, action):\n    return state['y']", "`reward` raised KeyError"),
        ("success(state):\n    return 1", "neither True nor False"),
        ("observe(state):\n    return []", "no list"),
        ("observe(state):\n    return [1, 'a']", "no list"),
        ("observe(state):\n    return [0] * 513", "no list"),
        ("reset(state, draws):\n    return []", "no object"),
        ("reset(state, draws):\n    return {'bodies': {}}", "no object"),
        ("reset(state, draws):\n    return {'things': []}", "must each be an object"),
        ("reset(state, draws):\n    return {'things': {'a': {}}}", "needs a pos"),
        ("reset(state, draws):\n    return {'things': {'a': {'pos': [1, 2]}}}", "not 3 finite"),
        ("reset(state, draws):\n    return {'things': {'a': {'pos': [1, 2, 3], 'quat': [2, 0, 0, 0]}}}", "length 1"),
        ("reset(state, draws):\n    return {'joints': {'a': '1'}}", "no finite number"),
    ],
)  # fmt: skip
def test_what_a_function_may_not_return_is_an_error(anyone, body, why):
    name = body.partition("(")[0]
    f = Functions(f"def {body}\n", (name,))
    try:
        with pytest.raises(FunctionError, match=why):
            f.ask((name,), {}, action=[0.0], draws=[0.5])
    finally:
        f.close()


def test_a_program_that_does_not_run_is_an_error(anyone):
    with pytest.raises(FunctionError, match="ZeroDivisionError"):
        Functions("x = 1 / 0\n" + REWARD, ("reward",))


def test_the_job_says_so_where_a_program_can_have_no_uid(tmp_path, monkeypatch, capsys):
    pytest.importorskip("mujoco")
    pytest.importorskip("gymnasium")
    from pi_embodied_services.rl.sandbox import EXIT_NOT_ISOLATED
    from pi_embodied_services.scenes import task_gen

    monkeypatch.setattr(functions.code_exec, "take_uid", lambda: None)
    monkeypatch.setenv("PI_EMBODIED_CODE_ALLOW_UNISOLATED", "1")
    file = tmp_path / "task.json"
    file.write_bytes(text(tasked(program=ALL)))
    line = ["--task", str(file), "--out", str(tmp_path / "out"), "--episodes", "1"]
    assert task_gen.main(line) == EXIT_NOT_ISOLATED == 3
    assert "refused: it runs only under a uid of its own" in capsys.readouterr().err
    assert not (tmp_path / "out" / "admission.json").exists()


def test_a_program_outlives_the_thread_that_made_it(anyone):
    import threading

    made: list = []
    of = threading.Thread(target=lambda: made.append(Functions(ALL, ("success",))))
    of.start()
    of.join()
    f = made[0]
    try:
        time.sleep(0.3)
        assert f.ask(("success",), {"x": 2}) == {"success": True}
        assert f._child.poll() is None
    finally:
        f.close()
    assert f._child.returncode is not None


def test_a_function_that_does_not_come_back_is_ended(anyone, monkeypatch):
    monkeypatch.setattr(functions, "ANSWER_S", 0.5)
    f = Functions("def success(state):\n    while True: pass\n", ("success",))
    child, began = f._child, time.monotonic()
    with pytest.raises(FunctionError, match="did not answer in 0.5 s"):
        f._ask({"ask": ["success"], "state": {}}, 0.5)
    assert child.returncode is not None and time.monotonic() - began < 5
    with pytest.raises(FunctionError, match="has ended"):
        f.ask(("success",), {})


@pytest.mark.parametrize(
    ("does", "why"),
    [
        ("sock.sendall(b'{\"success\": true}\\n')", "not asked"),
        ('sock.sendall(b\'{"success": true, "n": 2}\\n\')', "not asked"),
        ("sock.sendall(b'nothing\\n'); time.sleep(9)", "ended or gave no JSON"),
        ("os._exit(0)", "program ended"),
    ],
)
def test_a_program_that_speaks_for_itself_is_ended(anyone, does, why):
    # The process's own frames are in reach of its program: what it says then is still one answer, or none.
    source = (
        "import math\n"
        "def success(state):\n"
        "    e = Exception()\n"
        "    try: raise e\n"
        "    except Exception: f = e.__traceback__.tb_frame\n"
        "    while 'sock' not in f.f_locals: f = f.f_back\n"
        "    sock = f.f_locals['sock']\n"
        "    b = f.f_globals; os, time = b['os'], b['time']\n"
        f"    {does}\n"
        "    return True\n"
    )
    f = Functions(source, ("success",))
    try:
        with pytest.raises(FunctionError, match=why):
            f.ask(("success",), {})
            f.ask(("success",), {})
    finally:
        f.close()


@rooted
def test_a_program_has_a_uid_no_other_has_and_ends_with_its_environment(tmp_path):
    secret = tmp_path / "secret"
    secret.write_text("x")
    secret.chmod(0o600)
    source = (
        "import numpy as np\n"
        "def observe(state):\n"
        "    os = np.lib._datasource.os if hasattr(np.lib, '_datasource') else __builtins__['__import__']('os')\n"
        "    try: open(state['file']); read = 1\n"
        "    except OSError: read = 0\n"
        "    try: os.fork(); forked = 1\n"
        "    except OSError: forked = 0\n"
        "    return [os.getuid(), os.getgid(), read, forked]\n"
    )
    one, two = Functions(source, ("observe",)), Functions(source, ("observe",))
    try:
        got = [f.ask(("observe",), {"file": str(secret)})["observe"] for f in (one, two)]  # fmt: skip
        uids = [g[0] for g in got]
        base = code_exec.SANDBOX_UID_BASE
        assert all(base <= u < base + code_exec.SANDBOX_UID_COUNT for u in uids) and uids[0] != uids[1]  # fmt: skip
        assert code_exec.sandbox_uid() not in uids
        assert all(g[1:] == [g[0], 0, 0] for g in got)
    finally:
        one.close()
        two.close()
    assert not code_exec._uid_processes(int(uids[0]))


@rooted
def test_a_program_ends_when_the_process_that_asked_it_is_killed():
    import signal
    import subprocess

    source = "def success(state):\n    while True: pass\n"
    made = subprocess.Popen(
        [sys.executable, "-c",
         "import json, sys, time\n"
         "from pi_embodied_services.scenes.functions import Functions, _send\n"
         f"f = Functions({source!r}, ('success',))\n"
         "_send(f._sock, {'ask': ['success'], 'state': {}, 'n': 2})\n"
         "print(f._child.pid, flush=True)\n"
         "time.sleep(60)\n"],
        stdout=subprocess.PIPE, cwd=Path(__file__).parents[1],
    )  # fmt: skip
    pid = int(made.stdout.readline())
    os.kill(pid, 0)
    made.send_signal(signal.SIGKILL)
    made.wait()
    for _ in range(100):
        state = code_exec._proc_status(pid).get("State", "Z")
        if state.startswith("Z"):
            break
        time.sleep(0.05)
    assert state.startswith("Z")


# ---------------------------------------------------------------------------
# The environment


def env_of(tmp_path, value, store=None):
    pytest.importorskip("mujoco")
    pytest.importorskip("gymnasium")
    from pi_embodied_services.scenes.task_env import TaskEnv

    file = tmp_path / "task.json"
    file.write_bytes(text(value))
    return TaskEnv(str(file), *([] if store is None else [str(store.root)]))


#: Picks the cube up and lets it go over the tray: what the tasks here are solved with.
CARRY = """
import numpy as np

def act(obs, step):
    hand, cube = obs[:3], obs[9:12]
    def to(x, y, z, grip):
        way = np.clip((np.array([x, y, z]) - hand) / 0.02, -1, 1)
        return np.array([way[0], way[1], way[2], 0.0, grip])
    if step < 20: return to(cube[0], cube[1], 0.6, 1)
    if step < 36: return to(cube[0], cube[1], 0.42, 1)
    if step < 44: return np.array([0, 0, 0, 0, -1.0])
    if step < 56: return to(hand[0], hand[1], 0.6, -1)
    if step < 82: return to(0.25, 0, 0.6, -1)
    if step < 92: return to(0.25, 0, 0.5, -1)
    return np.array([0, 0, 0, 0, 1.0])
"""


def played(env, source=CARRY, seed=1):
    scope: dict = {}
    exec(source, scope)
    obs, info = env.reset(seed=seed)
    out = [(obs, 0.0, False, False, info)]
    while not (out[-1][2] or out[-1][3]):
        out.append(env.step(np.asarray(scope["act"](out[-1][0], len(out) - 1), np.float32)))  # fmt: skip
    return out


def test_the_gripper_carries_a_cube_into_a_tray(tmp_path):
    env = env_of(tmp_path, tasked())
    assert env.labels[:6] == ["agent.x", "agent.y", "agent.z", "agent.yaw_sin", "agent.yaw_cos", "agent.open"]  # fmt: skip
    assert env.labels[9:] == [f"cube.{c}" for c in ("x", "y", "z", "qw", "qx", "qy", "qz", "vx", "vy", "vz")] + ["goal.0"]  # fmt: skip
    ran = played(env)
    obs, reward, ended, late, info = ran[-1]
    assert ended and not late and info["is_success"] and reward == 1.0
    assert all(r == 0.0 and not i["is_success"] for _, r, _, _, i in ran[:-1])
    # It was held on the way, in the air.
    up = next(o for o, _, _, _, i in ran if i["goal"][1] and o[11] > 0.5)
    assert abs(up[11] - up[2]) < 0.03
    # It is where it began, on the table, 2 cm above it.
    assert ran[0][0][9:12] == pytest.approx([-0.2, 0, 0.42], abs=2e-3)
    env.close()


def test_an_episode_is_a_function_of_its_seed_and_zeros_hold_still(tmp_path):
    env = env_of(tmp_path, tasked(horizon=30))
    a, b = played(env, "def act(obs, step): return [0] * 5"), played(env, "def act(obs, step): return [0] * 5")  # fmt: skip
    assert len(a) == 31 and a[-1][3] and not a[-1][2]
    assert all(np.array_equal(x[0], y[0]) for x, y in zip(a, b))
    assert np.abs(a[-1][0] - a[0][0]).max() < 2e-3
    assert a[0][0][:6] == pytest.approx([0, 0, 0.6, 0, 1, 0.1], abs=1e-3)


def test_what_is_never_to_be_ends_the_episode_as_failed(tmp_path):
    env = env_of(tmp_path, tasked(never=[{"moved": "cube", "by": 0.05, "along": [0, 0, 1]}]))  # fmt: skip
    *_, (obs, reward, ended, _, info) = played(env)
    assert ended and info["broke"] and not info["is_success"] and reward == 0.0
    assert 0.47 < obs[11] < 0.52


def test_a_thing_that_leaves_the_world_ends_the_episode(tmp_path):
    ball = {"name": "cube", "pos": [1.3, 0, 1.0], "geoms": [{"type": "sphere", "radius": 0.03, "friction": 0}]}  # fmt: skip
    ramp = box("ramp", (0.6, 0.6, 0.02), fixed=True, pos=[1.1, 0, 0.6], quat=[math.cos(0.3), 0, math.sin(0.3), 0])  # fmt: skip
    env = env_of(tmp_path, tasked(desk(ball, ramp, tray())))
    ran = played(env, "def act(obs, step): return [0] * 5")
    assert ran[-1][2] and ran[-1][4]["left"] and not ran[-1][4]["is_success"]
    assert ran[-1][0][9] > 1.5


def test_a_goal_reached_in_breaking_a_rule_or_in_leaving_the_world_is_not_reached(tmp_path):  # fmt: skip
    up = {"moved": "cube", "by": 0.05, "along": [0, 0, 1]}
    *_, (_, reward, ended, _, info) = played(env_of(tmp_path, tasked(goal=up, never=[up])))  # fmt: skip
    assert ended and info["broke"] and not info["is_success"] and reward == 0.0
    # The goal was asked all the same: what is said of the last state is of that state.
    assert info["goal"].tolist() == [1.0]
    ball = {"name": "cube", "pos": [1.3, 0, 1.0], "geoms": [{"type": "sphere", "radius": 0.03, "friction": 0}]}  # fmt: skip
    ramp = box("ramp", (0.6, 0.6, 0.02), fixed=True, pos=[1.1, 0, 0.6], quat=[math.cos(0.3), 0, math.sin(0.3), 0])  # fmt: skip
    # The world ends at 1.5 m, and the goal begins there.
    out = {"near": ["cube", [2.5, 0, 0]], "within": 1.0, "axes": "x"}
    env = env_of(tmp_path, tasked(desk(ball, ramp), goal=out))
    *_, (_, reward, ended, _, info) = played(env, "def act(obs, step): return [0] * 5")
    assert ended and info["left"] and info["goal"].tolist() == [1.0]
    assert not info["is_success"] and reward == 0.0


def test_a_program_that_says_yes_does_not_make_up_for_the_goal(tmp_path, anyone):
    yes = "def success(state): return True\n"
    env = env_of(tmp_path, tasked(program=yes))
    try:
        ran = played(env)
        assert (
            not any(i["is_success"] for *_, i in ran[:-1]) and ran[-1][4]["is_success"]
        )
        assert ran[-1][4]["goal"].tolist() == [1.0, 0.0, 1.0]
    finally:
        env.close()


def test_an_episode_remembers_nothing_of_the_one_before(tmp_path):
    order = {"order": [{"near": ["agent", [0, 0, 0.7]], "within": 0.05}, {"held": "cube"}]}  # fmt: skip
    env = env_of(tmp_path, tasked(goal=order))
    first, _ = env.reset(seed=0)
    for _ in range(8):
        obs, *_, info = env.step(np.array([0, 0, 1, 0, 0], np.float32))
    at = env.labels.index("goal.0")
    assert first[at] == 0 and obs[at] == 0.5
    again, _ = env.reset(seed=0)
    assert np.array_equal(first, again)


OPEN = {"joint": "cabinet/slide", "above": 0.1}
#: Takes the bar between its fingers and backs off.
PULL = """
import numpy as np

def act(obs, step):
    if step < 14: return np.array([np.clip((0.18 - obs[0]) / 0.02, -1, 1), 0, 0, 0, 1.0])
    if step < 30: return np.array([0, 0, np.clip((0.36 - obs[2]) / 0.02, -1, 1), 0, 1.0])
    if step < 38: return np.array([0, 0, 0, 0, -1.0])
    return np.array([-0.6, 0, 0, 0, -1.0])
"""


def room(*bodies, **more) -> dict:
    return {"version": 2, "name": "room", "world": {"size": [3, 3, 2]}, "bodies": list(bodies), "assets": [cabinet()], **more}  # fmt: skip


def test_a_drawer_is_pulled_open_and_a_start_draws_its_joint(tmp_path):
    env = env_of(tmp_path, tasked(room(), goal=OPEN, agent={"type": "gripper", "pos": [0, 0, 0.6]}))  # fmt: skip
    assert env.labels[9:] == ["cabinet/slide", "cabinet/slide.speed"]
    ran = played(env, PULL)
    assert ran[-1][4]["is_success"] and ran[0][0][9] == pytest.approx(0, abs=1e-3)
    env = env_of(tmp_path, tasked(room(), goal=OPEN, start={"cabinet/slide": [0.02, 0.09]}))  # fmt: skip
    at = [env.reset(seed=s)[0][9] for s in range(6)]
    assert min(at) >= 0.019 and max(at) <= 0.091 and len({round(float(v), 4) for v in at}) == 6  # fmt: skip
    env = env_of(tmp_path, tasked(room(), goal=OPEN, start={"cabinet/slide": 0.15}))
    assert env.reset(seed=0)[1]["is_success"]


def arm(store) -> dict:
    links = [
        {"name": "base", "geoms": [{"type": "cylinder", "radius": 0.05, "length": 0.1, "pos": [0, 0, 0.05]}]},
        {"name": "upper", "geoms": [{"type": "capsule", "radius": 0.02, "length": 0.3, "pos": [0.2, 0, 0], "quat": [math.sqrt(0.5), 0, math.sqrt(0.5), 0]}]},
    ]  # fmt: skip
    joints = [{"name": "turn", "parent": "base", "child": "upper", "type": "hinge", "axis": [0, 0, 1], "origin": [0, 0, 0.15], "range": [-2, 2]}]  # fmt: skip
    spec = {"version": 2, "name": "arm", "mount": "mounted", "links": links, "joints": joints,
            "origin": {"scale": "measured", "mass": "estimated", "friction": "prior"}}  # fmt: skip
    return {"name": "arm", "asset": store.put(text(spec)), "pos": [-0.3, 0, 0.4]}


def test_the_scenes_robot_acts_by_its_joints(tmp_path, store):
    scene = desk(cube((0, 0.1)), robot=arm(store))
    # The bar sweeps over the cube's height: it is pushed along.
    scene["bodies"][1]["geoms"][0]["size"] = [0.04, 0.04, 0.2]
    env = env_of(tmp_path, tasked(scene, goal={"moved": "cube", "by": 0.05}), store)
    assert env.world.kind == "robot" and env.actions == ["arm/turn"]
    assert env.labels[:5] == ["arm/turn", "arm/turn.speed", "agent.x", "agent.y", "agent.z"]  # fmt: skip
    idle = played(env, "def act(obs, step): return [0]")
    assert not idle[-1][4]["is_success"] and abs(idle[-1][0][0]) < 1e-3
    assert played(env, "def act(obs, step): return [1]")[-1][4]["is_success"]
    # Beside a robot the gripper can still be the one who acts: the robot is then a thing like any other.
    env = env_of(tmp_path, tasked(scene, goal={"touch": ["agent", "arm/upper"]}, agent={"type": "gripper", "pos": [0, -0.3, 0.7]}), store)  # fmt: skip
    assert "arm" in env.world.has["things"] and "arm/turn" in env.labels
    scene.pop("robot")
    with pytest.raises(SpecError, match="the scene has none"):
        env_of(tmp_path, tasked(scene, goal={"moved": "cube", "by": 0.05}, agent={"type": "robot"}))  # fmt: skip


@pytest.mark.parametrize("damping, friction", [(0, 0), (2, 0), (2, 1), (0, 1), (0, 5)])
def test_a_light_wrist_goes_where_it_is_driven_against_its_own_friction(tmp_path, store, damping, friction):  # fmt: skip
    robot = arm(store)
    spec = json.loads(store.get(robot["asset"], 1 << 20, "arm"))
    spec["links"].append({"name": "tool", "geoms": [{"type": "sphere", "radius": 0.02, "mass": 0.02}]})  # fmt: skip
    spec["joints"].append({"name": "roll", "parent": "upper", "child": "tool", "type": "hinge", "axis": [1, 0, 0],
                           "origin": [0.4, 0, 0], "range": [-3, 3], "damping": damping, "friction_loss": friction})  # fmt: skip
    env = env_of(tmp_path, tasked(desk(cube((0, 0.3)), robot=robot | {"asset": store.put(text(spec))}), goal={"touch": ["cube", "agent"]}), store)  # fmt: skip
    env.reset(seed=0)
    most = 0.0
    for k in range(25):
        obs, *_ = env.step(np.array([0, 1.0 if k < 5 else 0], np.float32))
        most = max(most, obs[1])
    # Five steps of 0.1 rad each, and at most the slack short of it or past it. More friction than a drive may be stiff
    # against, for the simulation to stay one, keeps it further off, and at rest.
    assert obs[1] == pytest.approx(0.5, abs=0.025 if friction < 5 else 0.13) and most < 0.53  # fmt: skip
    assert abs(obs[3]) < 0.05 and abs(obs[0]) < 0.01


SPREAD = {
    "set": [{"at": "bodies/cube/geoms/0/friction", "uniform": [0.8, 1.2]}],
    "scatter": [
        {"name": "cube", "on": "table", "region": [[-0.35, -0.2], [0.05, 0.2]]}
    ],
}


def spread() -> dict:
    scene = desk(cube(), tray(), variants=SPREAD)
    del scene["bodies"][1]["place"]
    return scene


def test_every_episode_of_a_template_has_a_scene_of_its_own(tmp_path, store):
    env = env_of(tmp_path, tasked(store.put(text(spread()))), store)
    # The store is not opened again once the environment is made.
    for f in store.root.rglob("*"):
        if f.is_file():
            f.unlink()
    at = [env.reset(seed=s)[0][env.labels.index("cube.x")] for s in range(20)]
    assert len({round(float(v), 4) for v in at}) == 20
    assert np.array_equal(env.reset(seed=3)[0], env.reset(seed=3)[0])
    assert len(env._worlds) <= 16
    # Where the fixed things are is part of what is seen, since it may differ.
    assert "tray.x" in env.labels and "table.qw" in env.labels
    assert "tray.vx" not in env.labels


@pytest.mark.parametrize(
    ("value", "why"),
    [
        ({"start": {"cabinet/door": 0.1}}, "no joint"),
        ({"start": {"cabinet/slide": 0.5}}, "must be in"),
        ({"start": {"cabinet/slide": [0.1, 0.05]}}, "low end"),
        ({"start": {"cabinet/slide": [0.1, 0.1, 0.1]}}, "must be a number"),
        ({"goal": {"held": "cabinet"}}, "never moves"),
        ({"never": [{"held": "cup"}]}, r"never\[0\]"),
        ({"agent": {"type": "gripper", "pos": [0.35, 0, 0.15]}}, "cannot begin: .* in each other"),
    ],
)  # fmt: skip
def test_a_task_its_scene_cannot_have_is_refused(tmp_path, value, why):
    with pytest.raises(SpecError, match=why):
        env_of(tmp_path, tasked(room(), **{"goal": OPEN, **value}))


SHAPED = """
def reward(state, action):
    return -abs(state["things"]["cube"]["pos"][0] - 0.25)

def success(state):
    return state["things"]["cube"]["pos"][2] < 0.43

def observe(state):
    return state["things"]["cube"]["pos"] + state["agent"]["pos"] + [state["agent"]["open"]]

def reset(state, draws):
    return {"things": {"cube": {"pos": [-0.3 + 0.2 * draws[0], 0.2 * draws[1] - 0.1, 0.421]}}}
"""


def test_a_tasks_own_functions_say_what_the_goal_cannot(tmp_path, anyone):
    env = env_of(tmp_path, tasked(program=SHAPED))
    try:
        assert env.observation_space.shape == (7,)
        at = np.array([env.reset(seed=s)[0][:2] for s in range(5)])
        assert (np.ptp(at, axis=0) > 0.02).all() and (at[:, 0] < -0.09).all()
        assert np.array_equal(env.reset(seed=2)[0], env.reset(seed=2)[0])
        obs, reward, *_ = env.step(np.zeros(5))
        assert reward == pytest.approx(-(0.25 - obs[0]), abs=1e-5)
    finally:
        env.close()
    assert env._functions._sock is None
    # Beside the goal, both must hold.
    for says, done in (("True", True), ("False", False)):
        env = env_of(tmp_path, tasked(goal={"on": ["cube", "table"]}, program=f"def success(state):\n    return {says}\n"))  # fmt: skip
        assert env.reset(seed=0)[1]["is_success"] is done
        env.close()


@pytest.mark.parametrize(
    ("body", "why"),
    [
        ("reset(state, draws):\n    return {'things': {'table': {'pos': [0, 0, 1]}}}", "no thing of the scene that can move"),
        ("reset(state, draws):\n    return {'joints': {'a/b': 1}}", "no joint"),
        ("reset(state, draws):\n    return {'joints': {'cabinet/slide': 1}}", "outside its range"),
        ("reset(state, draws):\n    return {'things': {'cube': {'pos': [0, 0, 0.3]}}}", "cannot begin: .* in each other"),
        ("reset(state, draws):\n    return {'things': {'cube': {'pos': [9, 0, 0.5]}}}", "cannot begin: cube is outside"),
    ],
)  # fmt: skip
def test_a_reset_that_puts_things_where_they_cannot_be_is_refused(tmp_path, anyone, body, why):  # fmt: skip
    small = cabinet(pos=[-1.0, 0, 0])
    with pytest.raises((FunctionError, SpecError), match=why):
        env_of(tmp_path, tasked(desk(cube(), tray(), assets=[small]), program=f"def {body}\n"))  # fmt: skip


def test_observe_must_return_as_many_numbers_every_time(tmp_path, anyone):
    env = env_of(tmp_path, tasked(program="def observe(state):\n    return [0] * (1 + min(state['step'], 1))\n"))  # fmt: skip
    try:
        with pytest.raises(FunctionError, match="2 numbers, and 1 before"):
            env.step(np.zeros(5))
    finally:
        env.close()


def test_a_broken_simulation_ends_the_episode(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # MuJoCo writes its log where it is.
    env = env_of(tmp_path, tasked())
    env.reset(seed=0)
    env.data.qvel[:] = np.nan
    obs, reward, ended, _, info = env.step(np.zeros(5))
    assert ended and reward == 0 and not obs.any() and info["left"] and not info["is_success"]  # fmt: skip


# ---------------------------------------------------------------------------
# The admission


@pytest.fixture
def waived(monkeypatch):
    if sys.platform.startswith("linux") and os.getuid() == 0:
        return
    monkeypatch.setenv(code_exec.ALLOW_UNISOLATED_ENV, "1")
    monkeypatch.setattr(code_exec, "sandbox_uid", lambda: None)


def admit(tmp_path, store, value, expert=None, *extra, to="out"):
    pytest.importorskip("mujoco")
    pytest.importorskip("gymnasium")
    from pi_embodied_services.scenes import task_gen

    file = tmp_path / "given.json"
    file.write_bytes(text(value))
    args = ["--task", str(file), "--store", str(store.root), "--out", str(tmp_path / to), "--episodes", "2", *extra]  # fmt: skip
    if expert:
        (tmp_path / "act.py").write_text(expert)
        args += ["--expert", str(tmp_path / "act.py")]
    status = task_gen.main(args)
    got = tmp_path / to / "admission.json"
    return status, json.loads(got.read_text()) if got.exists() else None


def test_a_thing_that_leaves_with_nobody_acting_is_no_task(tmp_path, store):
    ball = {"name": "cube", "pos": [1.3, 0, 1.0], "geoms": [{"type": "sphere", "radius": 0.03, "friction": 0}]}  # fmt: skip
    ramp = box("ramp", (0.6, 0.6, 0.02), fixed=True, pos=[1.1, 0, 0.6], quat=[math.cos(0.3), 0, math.sin(0.3), 0])  # fmt: skip
    # The scene's own gate looks too briefly to see it go.
    status, a = admit(tmp_path, store, tasked(desk(ball, ramp, tray())), None, "--settle", "0.1")  # fmt: skip
    assert status == 0 and a["gates"]["scene"] and not a["gates"]["idle"] and "random" not in a["gates"]  # fmt: skip
    assert a["reasons"] == ["doing nothing ends with a thing outside the world, or the simulation broken, on 2 of 2 seeds"]  # fmt: skip
    assert a["traces"][0]["left"]


def test_an_expert_that_wins_just_as_often_as_it_must_is_enough(tmp_path, store, waived):  # fmt: skip
    _, a = admit(tmp_path, store, tasked(), CARRY, "--min-expert", "1", "--episodes", "1")  # fmt: skip
    assert a["admitted"] and a["proven"] and a["thresholds"]["min_expert"] == 1.0


def test_a_task_its_expert_solves_is_admitted_and_judges_another(tmp_path, store, waived):  # fmt: skip
    status, a = admit(tmp_path, store, tasked(spread()), CARRY)
    # CARRY reads the plain scene's numbers, and a template shows the fixed things first.
    assert status == 0 and not a["admitted"] and a["gates"] == dict.fromkeys(("scene", "reset", "start", "idle", "random"), True) | {"expert": False}  # fmt: skip
    assert "the expert reaches the goal in 0%" in a["reasons"][0] and "seed 0 ended with: cube in tray: no" in a["reasons"][0]  # fmt: skip
    assert a["traces"][0]["who"] == "expert" and len(a["traces"][0]["shown"]) == 8
    at = a["observation"].index("cube.x")
    expert = CARRY.replace("obs[9:12]", f"obs[{at}:{at + 3}]")
    status, a = admit(tmp_path, store, tasked(spread()), expert, to="two")
    assert status == 0 and a["admitted"] and a["proven"] and a["reasons"] == [] and a["traces"] == []  # fmt: skip
    assert a["expert"]["rate"] == 1.0 and a["random"]["rate"] == 0.0 and a["idle"]["rate"] == 0.0  # fmt: skip
    kept = tmp_path / "two" / "task.json"
    assert task.sha256(kept.read_bytes()) == a["task"]["sha256"] and a["template"]
    assert json.loads(kept.read_text())["scene"] == a["scene_sha256"]
    # It needs nothing but what is beside it.
    from pi_embodied_services.scenes.task_env import TaskEnv

    env = TaskEnv(str(kept))
    assert env.task.template and len(list((kept.parent / "files").glob("*/*"))) == 1
    with pytest.raises(ValueError, match="is not a directory"):
        TaskEnv(str(kept), str(tmp_path / "nowhere"))
    # The task as it was kept, and another program.
    frozen = json.loads(kept.read_text())
    store = AssetStore(kept.parent / "files")
    lazy = "def act(obs, step):\n    return [0, 0, 0, 0, 0]\n"
    status, b = admit(tmp_path, store, frozen, lazy, "--judge", to="three")
    assert status == 0 and not b["admitted"] and b["gates"] == {"expert": False} and b["idle"] is None  # fmt: skip
    assert b["task"]["sha256"] == a["task"]["sha256"]
    status, b = admit(tmp_path, store, frozen, expert, "--judge", to="four")
    assert b["proven"] and b["gates"] == {"expert": True}


def test_a_task_without_an_expert_is_admitted_and_not_proven(tmp_path, store):
    status, a = admit(tmp_path, store, tasked())
    assert status == 0 and a["admitted"] and not a["proven"] and a["expert"] is None
    assert a["agent"] == "gripper" and a["actions"] == ["x", "y", "z", "yaw", "open"]
    assert a["goal"] == ["cube in tray", "cube held", "cube slower than 0.05 m/s"]


def test_each_gate_says_why_a_task_fails_it(tmp_path, store):
    status, a = admit(tmp_path, store, tasked(goal={"on": ["cube", "table"]}))
    assert status == 0 and a["gates"] == {"scene": True, "reset": True, "start": False}
    assert "the goal holds before anybody acts, on seeds [0, 1]" in a["reasons"][0] and "cube on table: yes" in a["reasons"][0]  # fmt: skip
    # A ball that rolls to where it should be by itself.
    ball = {"name": "cube", "pos": [-0.5, 0, 0.75], "geoms": [{"type": "sphere", "radius": 0.03}]}  # fmt: skip
    ramp = box("ramp", (0.4, 0.4, 0.02), fixed=True, pos=[-0.4, 0, 0.55], quat=[math.cos(0.2), 0, math.sin(0.2), 0])  # fmt: skip
    stop = box("stop", (0.02, 0.8, 0.2), fixed=True, pos=[0.5, 0, 0.5])
    rolls = tasked(desk(ball, ramp, stop), goal={"moved": "cube", "by": 0.3})
    _, a = admit(tmp_path, store, rolls, to="b")
    assert a["gates"]["idle"] is False and "doing nothing reaches the goal, on 2 of 2 seeds" in a["reasons"]  # fmt: skip
    assert a["traces"][0]["who"] == "idle" and "random" not in a["gates"]
    _, a = admit(tmp_path, store, rolls | {"goal": {"held": "cube"}, "never": [{"moved": "cube", "by": 0.3}]}, to="c")  # fmt: skip
    assert a["reasons"] == ["doing nothing breaks a rule of never, on 2 of 2 seeds"]
    # Anything at all does it.
    _, a = admit(tmp_path, store, tasked(goal={"not": {"near": ["agent", [0, 0, 0.6]], "within": 0.03}}), to="d")  # fmt: skip
    assert a["gates"]["random"] is False and "a random policy reaches the goal in 100%" in a["reasons"][0]  # fmt: skip
    _, a = admit(tmp_path, store, tasked(goal={"not": {"near": ["agent", [0, 0, 0.6]], "within": 0.03}}), None, "--max-random", "1", to="e")  # fmt: skip
    assert a["admitted"]


def test_a_scene_that_does_not_stand_is_said_with_a_way_to_mend_it(tmp_path, store):
    sunk = desk(box("cube", (0.04, 0.04, 0.04), 0.1, pos=[-0.2, 0, 0.41]), tray())
    status, a = admit(tmp_path, store, tasked(sunk))
    assert status == 0 and a["gates"] == {"scene": False} and "overlap at the start" in a["reasons"][0]  # fmt: skip
    assert a["fixes"] and "cube" in a["fixes"][0]


def test_an_expert_that_fails_is_a_reason_and_no_error(tmp_path, store, waived):
    status, a = admit(tmp_path, store, tasked(), "def act(obs, step):\n    return obs['x']\n")  # fmt: skip
    assert status == 0 and not a["admitted"] and "the expert exited 1" in a["reasons"][0]  # fmt: skip


def test_a_reward_has_to_pay_the_expert_more_than_chance(tmp_path, store, waived, monkeypatch):  # fmt: skip
    pytest.importorskip("mujoco")
    if not (sys.platform.startswith("linux") and os.getuid() == 0):
        pytest.skip("the expert's process needs a uid for the task's program too")
    wrong = "def reward(state, action):\n    return state['things']['cube']['pos'][0] * -1.0\n"  # fmt: skip
    status, a = admit(tmp_path, store, tasked(program=wrong), CARRY)
    assert status == 0 and a["gates"]["expert"] and a["gates"]["reward"] is False
    assert "the reward pays the expert" in a["reasons"][0] and not a["proven"]
    good = "def reward(state, action):\n    return state['things']['cube']['pos'][2] - 0.4\n"  # fmt: skip
    _, a = admit(tmp_path, store, tasked(program=good), CARRY, to="two")
    assert a["proven"] and a["functions"] == ["reward"]


def test_an_uneven_reset_is_found(tmp_path, store, anyone):
    count = "n = 0\ndef reset(state, draws):\n    global n\n    n += 1\n    return {'things': {'cube': {'pos': [-0.3 + 0.01 * (n % 9), 0, 0.421]}}}\n"  # fmt: skip
    _, a = admit(tmp_path, store, tasked(program=count))
    assert a["gates"] == {"scene": True, "reset": False, "start": True}
    assert "two resets with one seed" in a["reasons"][0]


def test_a_scene_is_put_into_a_task_that_has_none(tmp_path, store, capsys):
    (tmp_path / "scene.json").write_bytes(text(desk(cube(), tray())))
    given = ("--scene", str(tmp_path / "scene.json"))
    value = tasked()
    status, _ = admit(tmp_path, store, value, None, *given)
    assert status == 4 and "a scene of its own" in capsys.readouterr().err
    del value["scene"]
    status, a = admit(tmp_path, store, value, None, *given)
    assert status == 0 and a["admitted"]
    status, _ = admit(tmp_path, store, value, to="none")
    assert status == 4 and "needs scene" in capsys.readouterr().err
    status, _ = admit(tmp_path, store, value, None, *given)
    assert status == 1 and "already exists" in capsys.readouterr().err


def test_a_scene_is_described_for_whoever_writes_its_tasks(tmp_path, store, capsys):
    pytest.importorskip("mujoco")
    pytest.importorskip("gymnasium")
    from pi_embodied_services.scenes import task_gen

    (tmp_path / "scene.json").write_bytes(text(desk(cube(), tray(), assets=[cabinet(pos=[-1.0, 0, 0])])))  # fmt: skip
    line = ["--describe", "--scene", str(tmp_path / "scene.json"), "--store", str(store.root)]  # fmt: skip
    assert task_gen.main(line) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["agent"] == "gripper" and len(d["first"]) == len(d["observation"])
    assert d["things"]["cube"]["free"] and d["things"]["cube"]["box"] == [[-0.02] * 3, [0.02] * 3]  # fmt: skip
    assert d["things"]["cabinet"]["links"] == ["drawer", "frame"] and d["joints"]["cabinet/slide"]["range"] == [0, 0.2]  # fmt: skip
    assert task_gen.main([*line, "--agent", "robot"]) == 4
    assert "the scene has none" in capsys.readouterr().err
    assert task_gen.main(["--describe"]) == 1


@pytest.mark.parametrize(
    ("extra", "why"),
    [
        (("--episodes", "0"), "--episodes"),
        (("--episodes", "201"), "--episodes"),
        (("--seed", "-1"), "--seed"),
        (("--min-expert", "1.5"), "--min-expert"),
        (("--max-random", "-0.1"), "--max-random"),
        (("--settle", "0"), "settling"),
        (("--judge",), "--judge needs --expert"),
        (("--timeout", "0"), "--timeout"),
        (("--store", "/nowhere"), "--store"),
    ],
)
def test_options_out_of_bounds_are_refused(tmp_path, store, capsys, extra, why):
    status, _ = admit(tmp_path, store, tasked(), None, *extra)
    assert status == 1 and why in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(sys.platform.startswith("linux") and os.getuid() == 0, reason="root on Linux can isolate it")  # fmt: skip
def test_a_program_is_refused_where_it_cannot_be_isolated(tmp_path, store, monkeypatch, capsys):  # fmt: skip
    monkeypatch.setenv(code_exec.ALLOW_UNISOLATED_ENV, "1")
    status, _ = admit(tmp_path, store, tasked(program=REWARD))
    assert status == 3 and "uid of its own" in capsys.readouterr().err


def test_a_task_goes_on_in_a_room_and_its_walls_are_the_worlds(tmp_path, store):
    red = store.put(picture.png(1, 1, b"\xff\0\0"))
    room = {"name": "lab", "center": [0, 0], "size": [2, 2]}
    plan = {"height": 1.8, "rooms": [room], "walls": {"material": {"texture": red}}}
    env = env_of(tmp_path, tasked(desk(cube(), tray(), floor_plan=plan)), store)
    *_, (_, reward, ended, _, info) = played(env)
    assert ended and info["is_success"] and reward == 1.0
    wall = env.unwrapped.world.model.body("pi_room_lab").id
    assert env.unwrapped.world.owner[wall] == ("world", None)
    env.close()
