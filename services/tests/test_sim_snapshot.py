"""A simulator's state taken and put back (utils/sim_snapshot.py): what counts as plain data,
that copies are copies, that a generator goes on from where it was in the same object, and,
with MuJoCo installed, that a model stepped after a restore repeats what it did before."""

from __future__ import annotations

import random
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
