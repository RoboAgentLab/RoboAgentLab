"""A simulator's state taken and put back (utils/sim_snapshot.py): what counts as plain data,
that copies are copies, that a generator goes on from where it was in the same object, and,
with MuJoCo installed, that a model stepped after a restore repeats what it did before."""

from __future__ import annotations

import random
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from pi_embodied_services.utils import sim_snapshot as snap


def test_plain_is_numbers_text_arrays_generators_and_containers_of_them():
    for v in (
        None,
        True,
        3,
        0.5,
        "a",
        b"a",
        np.float32(1),
        np.zeros(3),
        np.random.default_rng(0),
        [1, (2.0, "x")],
        {"a": np.ones(2), 3: [None]},
    ):
        assert snap.plain(v), v
    for v in (
        object(),
        SimpleNamespace(),
        np.array([object()], dtype=object),
        [1, object()],
        {"a": object()},
        {(1, 2): 3},
        {1.5: 3},
        lambda: 0,
        {1, 2},
    ):
        assert not snap.plain(v), v


def test_plain_stops_at_the_depth_limit():
    v: list = [1]
    for _ in range(snap.MAX_DEPTH - 1):
        v = [v]
    assert snap.plain(v)
    assert not snap.plain([v])


class _Thing:
    def __init__(self):
        self.count = 3
        self.prev = np.arange(4.0)
        self.nested = {"a": [np.zeros(2)]}
        self.rng = np.random.default_rng(7)
        self.model = SimpleNamespace(n=1)


def test_attributes_come_back_as_they_were_and_the_rest_stays_by_reference():
    t = _Thing()
    model, rng = t.model, t.rng
    saved = snap.take_attrs(t)
    assert set(saved) == {"count", "prev", "nested", "rng"}
    expect = np.random.default_rng(7).random(3)
    t.count += 5
    t.prev[0] = 99  # in place: the copy must not be the array itself
    t.nested["a"][0][1] = 9
    t.rng.random(11)
    t.model.n = 2
    t.extra = np.ones(1)
    t.handle = SimpleNamespace()
    snap.put_attrs(t, saved)
    assert t.count == 3
    assert t.prev.tolist() == [0, 1, 2, 3]
    assert t.nested["a"][0].tolist() == [0, 0]
    assert t.rng is rng, (
        "others hold the generator: its state is put back, not the object"
    )
    assert t.rng.random(3).tolist() == expect.tolist()
    assert t.model is model and t.model.n == 2, "not plain: left where it is"
    assert not hasattr(t, "extra"), "a plain attribute made since is removed"
    assert hasattr(t, "handle")


def test_a_snapshot_can_be_put_back_twice():
    t = _Thing()
    saved = snap.take_attrs(t)
    for _ in range(2):
        t.prev[1] = -1
        t.nested["a"][0][0] = 5
        t.rng.random(2)
        snap.put_attrs(t, saved)
        t.prev[2] = 7  # must not reach the saved copy
        snap.put_attrs(t, saved)
        assert t.prev.tolist() == [0, 1, 2, 3]
        assert t.nested["a"][0].tolist() == [0, 0]
        assert t.rng.random(1).tolist() == np.random.default_rng(7).random(1).tolist()
        snap.put_attrs(t, saved)


def test_what_was_replaced_comes_back_as_the_object_it_was():
    t = _Thing()
    prev, rng, nested = t.prev, t.rng, t.nested
    saved = snap.take_attrs(t)
    t.prev, t.rng, t.nested, t.count = np.zeros(4), None, {}, None
    del t.count
    snap.put_attrs(t, saved)
    assert t.prev is prev and t.rng is rng and t.nested is nested and t.count == 3


def test_a_view_of_another_array_stays_a_view():
    # Metaworld's init_left_pad is get_body_com's view of MjData.xpos: it moves with the body.
    t = _Thing()
    xpos = np.arange(6.0).reshape(2, 3)
    t.pad = xpos[1]
    t.fixed = np.arange(3.0)
    t.fixed.flags.writeable = False
    saved = snap.take_attrs(t)
    xpos[1] = 9
    snap.put_attrs(t, saved)
    assert xpos[1].tolist() == [3, 4, 5]
    xpos[1, 0] = 7
    assert t.pad.tolist() == [7, 4, 5]
    assert t.fixed.tolist() == [0, 1, 2]


def test_containers_come_back_in_place():
    t = SimpleNamespace(a=[1, np.zeros(1)], b={"x": 1}, c=(np.zeros(1), 2))
    a, b, c = t.a, t.b, t.c
    saved = snap.take_attrs(t)
    a.append(3)
    a[1][0] = 5
    b.update(x=2, y=3)
    c[0][0] = 5
    snap.put_attrs(t, saved)
    assert t.a is a and len(a) == 2 and a[1].tolist() == [0]
    assert t.b is b and b == {"x": 1}
    assert t.c is c and c[0].tolist() == [0]


def test_only_the_names_asked_for_are_taken_and_put_back():
    t = SimpleNamespace(a=1, b=2)
    names = ("a", "later", "never")
    saved = snap.take_attrs(t, names)
    assert set(saved) == {"a"}
    t.a, t.b, t.later, t.other = 5, 6, 7, 8
    snap.put_attrs(t, saved, names)
    assert vars(t) == {"a": 1, "b": 6, "other": 8}


class _Part:
    """Stands for a controller: plain goals, a link back to its owner, a foreign handle."""

    def __init__(self, owner):
        self.owner = owner
        self.goal = np.zeros(3)
        self.handle = threading.Lock()


class _Owner:
    def __init__(self):
        self.parts = {"arm": _Part(self)}
        self.rng = np.random.default_rng(1)
        self.names = {"a"}
        self.mixed = [_Part(self), np.zeros(1), "x"]
        self.count = 0
        self.serial = 5


def test_a_graph_comes_back_through_containers_and_cycles_as_the_objects_it_was():
    o = _Owner()
    arm, second, goal = o.parts["arm"], o.mixed[0], o.parts["arm"].goal
    lock, want = arm.handle, np.random.default_rng(1).random()
    puts = snap.take_graph([o], (__name__,), keep=frozenset({"serial"}))
    for _ in range(2):
        arm.goal[0] = 3  # in place
        arm.goal = np.ones(3)  # and replaced
        second.goal[1] = 4
        arm.made = 1
        arm.cache = _Part(o)
        o.parts["new"] = _Part(o)
        o.parts.pop("arm")
        o.names.add("b")
        o.mixed.reverse()
        o.mixed.append(1)
        o.rng.random(3)
        o.count = o.serial = 9
        snap.put_graph(puts)
        assert o.parts == {"arm": arm} and arm.goal is goal
        assert goal.tolist() == [0, 0, 0] and second.goal.tolist() == [0, 0, 0]
        assert o.mixed[0] is second and len(o.mixed) == 3 and o.names == {"a"}
        assert o.count == 0 and o.serial == 9, "a kept attribute stays as it is by then"
        assert arm.handle is lock and not hasattr(arm, "made")
        assert hasattr(arm, "cache"), "what is not plain and made since is left"
        assert o.rng.random() == want


def test_a_graph_enters_only_the_packages_named_and_none_of_the_skipped():
    o = _Owner()
    assert snap.take_graph([o], ("elsewhere",)) == []
    assert snap.take_graph([o], (__name__,), skip=(__name__,)) == []
    assert snap.take_graph([o], (__name__[:-1],)) == [], "a package, not a prefix"
    f = SimpleNamespace(arm=_Part(None))  # a foreign object is not entered
    assert snap.take_graph([f], (__name__,)) == []


def test_the_planners_ids_come_back_and_an_id_is_never_given_twice():
    from pi_embodied_services.utils.grasp import GraspPlanner

    planner = GraspPlanner(lambda camera: {}, cameras=["agentview"])
    book, epoch = planner._book, planner.epoch
    mask = np.ones((2, 2), bool)
    facade = SimpleNamespace(_grasp=planner)
    first = book.add({"mask": mask})
    planner._held[None] = {"grasp_id": first}
    at = epoch.observation
    puts = snap.take_books(facade)
    planner.invalidate()  # a motion of the rehearsal: every id expires
    second = book.add({"mask": mask})
    planner._held.clear()
    assert book.ids == [second] != [first]
    snap.put_graph(puts)
    assert book.ids == [first] and epoch.observation == at
    assert planner._held == {None: {"grasp_id": first}}
    assert planner._book is book and book.epoch is epoch
    third = book.add({"mask": mask})
    assert len({first, second, third}) == 3
    assert book.known(second), "stale, not unknown"
    assert snap.take_books(SimpleNamespace()) == []


def test_the_global_random_streams_come_back():
    random.seed(5)
    np.random.seed(5)
    saved = snap.take_random()
    want = (random.random(), np.random.rand())
    random.random()
    np.random.rand(4)
    snap.put_random(saved)
    assert (random.random(), np.random.rand()) == want


XML = """
<mujoco>
  <option timestep="0.002"/>
  <worldbody>
    <geom type="plane" size="1 1 0.1"/>
    <body name="hand" mocap="true" pos="0 0 0.3"/>
    <body name="ball" pos="0 0 0.2">
      <freejoint/>
      <geom type="sphere" size="0.03" mass="0.1"/>
    </body>
    <body name="arm" pos="0.2 0 0.1">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="capsule" fromto="0 0 0 0.1 0 0" size="0.01" mass="0.1"/>
    </body>
  </worldbody>
  <actuator><motor joint="hinge" gear="1"/></actuator>
</mujoco>
"""


def test_mujoco_repeats_itself_after_a_restore():
    mujoco = pytest.importorskip("mujoco")
    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)

    def roll(n: int, sign: float) -> list:
        out = []
        for i in range(n):
            data.ctrl[0] = sign * 0.2 * np.sin(0.1 * i)
            data.mocap_pos[0, 0] += sign * 0.001
            mujoco.mj_step(model, data)
            out.append(
                np.concatenate(
                    [data.qpos, data.qvel, data.xpos.ravel(), data.mocap_pos.ravel()]
                ).copy()
            )
        return out

    roll(60, 1.0)  # the ball is on the floor: contacts and a warm start exist
    saved = snap.take_mujoco(model, data)
    held = data
    first = roll(80, 1.0)
    snap.put_mujoco(model, data, saved)
    assert data is held
    roll(50, -1.0)  # another branch in between
    snap.put_mujoco(model, data, saved)
    again = roll(80, 1.0)
    assert all((a == b).all() for a, b in zip(first, again)), "bitwise the same"
    assert not (first[-1] == roll(1, 1.0)[0]).all()
