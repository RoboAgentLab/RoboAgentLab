# Copyright 2026 The pi-embodied Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The ik service's ``mujoco`` backend (components/ik_mujoco.py): the arms file, IK, collision checks, sampled paths and
their timing, on small arms written here. Collision queries only: nothing is simulated.

What reads a model is skipped where MuJoCo is not installed, what samples a path where OMPL is not."""

from __future__ import annotations

import json
import math
import sys

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from pi_embodied_services.components import ik_mujoco, ik_server
from pi_embodied_services.components.ik_mujoco import read_arms, time_path
from pi_embodied_services.utils.motion import MotionPlanner

# Three links of 0.4 m in the plane z = 0.5, on a post. Between 0 and pi/2 nothing of it is near itself.
PLANAR = """
<mujoco model="planar"><compiler angle="radian"/><worldbody>
  <body name="post"><geom type="capsule" fromto="0 0 0.05 0 0 0.4" size="0.05"/>
   <body name="one" pos="0 0 0.5"><joint name="j1" axis="0 0 1" range="-3 3"/>
    <geom type="capsule" fromto="0.05 0 0 0.35 0 0" size="0.03"/>
    <body name="two" pos="0.4 0 0"><joint name="j2" axis="0 0 1" range="-2.8 2.8"/>
     <geom type="capsule" fromto="0.05 0 0 0.35 0 0" size="0.03"/>
     <body name="three" pos="0.4 0 0"><joint name="j3" axis="0 0 1" range="-2.8 2.8"/>
      <geom type="capsule" fromto="0.05 0 0 0.35 0 0" size="0.03"/>
     </body></body></body></body>
</worldbody></mujoco>"""

# Six joints: a full pose can be asked of it.
SIX = """
<mujoco model="six"><compiler angle="radian"/><worldbody>
  <body name="base"><geom type="cylinder" pos="0 0 0.05" size="0.08 0.05"/>
   <body name="l1" pos="0 0 0.2"><joint name="j1" axis="0 0 1" range="-3 3"/>
    <geom type="sphere" size="0.06"/>
    <body name="l2"><joint name="j2" axis="0 1 0" range="-2 2"/>
     <geom type="capsule" fromto="0 0 0.08 0 0 0.35" size="0.04"/>
     <body name="l3" pos="0 0 0.4"><joint name="j3" axis="0 1 0" range="-2.6 2.6"/>
      <geom type="capsule" fromto="0 0 0.08 0 0 0.25" size="0.04"/>
      <body name="l4" pos="0 0 0.35"><joint name="j4" axis="0 0 1" range="-3 3"/>
       <geom type="sphere" size="0.02" contype="0" conaffinity="0"/>
       <body name="l5"><joint name="j5" axis="0 1 0" range="-2 2"/>
        <geom type="capsule" fromto="0 0 0.02 0 0 0.05" size="0.03"/>
        <body name="l6" pos="0 0 0.08"><joint name="j6" axis="0 0 1" range="-3 3"/>
         <geom type="capsule" fromto="0 0 0.02 0 0 0.06" size="0.025"/>
        </body></body></body></body></body></body></body>
</worldbody></mujoco>"""

PLANAR_ARM = {"mjcf": "planar.xml", "joints": ["j1", "j2", "j3"], "tool": "three", "tool_offset_xyz": [0.4, 0, 0], "home_q": [0, 0.5, 0.5]}  # fmt: skip
SIX_ARM = {"mjcf": "six.xml", "joints": [f"j{i}" for i in range(1, 7)], "tool": "l6", "tool_offset_xyz": [0, 0, 0.1], "home_q": [0, 0.4, 1.4, 0, 1.2, 0], "speed": [2.0] * 6, "acceleration": [5.0] * 6}  # fmt: skip
START, GOAL = [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]
#: On the way of the stretched planar arm, near its tip.
POLE = {"type": "sphere", "name": "pole", "center": [1.0, 0, 0.5], "radius": 0.08}


def written(tmp_path, arms, xml=None):
    (tmp_path / "planar.xml").write_text(xml or PLANAR)
    (tmp_path / "six.xml").write_text(xml or SIX)
    path = tmp_path / "arms.json"
    path.write_text(json.dumps({"arms": arms}))
    return path


@pytest.fixture
def make(tmp_path):
    pytest.importorskip("mujoco")

    def make(xml=None, arm=PLANAR_ARM, plan_time=10.0, **changes):
        arms = {"arm": {**arm, **changes}}
        return ik_mujoco.MujocoBackend(written(tmp_path, arms, xml), plan_time=plan_time)  # fmt: skip

    return make


def moved(xml: str, old: str, new: str) -> str:
    assert old in xml
    return xml.replace(old, new, 1)


# ---- the arms file ---------------------------------------------------------------------------


def test_the_arms_file(tmp_path):
    arms = read_arms(written(tmp_path, {"p": PLANAR_ARM, "s": {**SIX_ARM, "static": ["l1"], "note": "x"}}))  # fmt: skip
    assert arms["p"].source == tmp_path / "planar.xml" and arms["p"].speed is None
    model = arms["s"].model
    assert (model.name, model.ee_link, model.static_links) == ("s", "l6", ("l1",))
    assert arms["s"].speed == (2.0,) * 6 and arms["s"].acceleration == (5.0,) * 6


@pytest.mark.parametrize(
    "changes, why",
    [
        ({"urdf": "x"}, r"does not take \['urdf'\]"),
        ({"joints": None}, "needs joints"),
        ({"tool": None}, "needs tool"),
        ({"home_q": None}, "needs home_q"),
        ({"asset": "0" * 64}, "needs one of mjcf and asset"),
        ({"mjcf": None}, "needs one of mjcf and asset"),
        ({"joints": []}, "joints is empty"),
        ({"joints": ["j1", "j1", "j3"]}, "different names"),
        ({"home_q": [0, 0]}, "home_q must be 3 numbers"),
        ({"home_q": [0, 0, True]}, "home_q must be 3 numbers"),
        ({"tool_offset_xyz": [0, 0, float("inf")]}, "tool_offset_xyz must be 3 numbers"),
        ({"fixed_joints": {"j1": 0}}, "fixed_joints names a joint of the arm"),
        ({"fixed_joints": ["x"]}, "maps a joint to its value"),
        ({"fixed_joints": {"f": "0"}}, "fixed_joints must be 1 numbers"),
        ({"speed": [1, 1, 1]}, "both speed and acceleration"),
        ({"speed": [1, 1, 0], "acceleration": [1, 1, 1]}, "speed must be 3 positive"),
        ({"static": "post"}, "static must list"),
        ({"tool": 3}, "are texts"),
    ],
)  # fmt: skip
def test_an_arm_that_is_refused(tmp_path, changes, why):
    arm = {k: v for k, v in {**PLANAR_ARM, **changes}.items() if v is not None}
    with pytest.raises(ValueError, match=why):
        read_arms(written(tmp_path, {"p": arm}))


@pytest.mark.parametrize("text", ["{", "[]", '{"arms": {}}', '{"arms": {"p": 1}}', '{"arms": {}, "x": 1}'])  # fmt: skip
def test_a_file_that_holds_no_arms(tmp_path, text):
    path = tmp_path / "arms.json"
    path.write_text(text)
    with pytest.raises(ValueError, match="arms.json"):
        read_arms(path)


def test_the_service_takes_the_flags_with_this_backend_only(tmp_path):
    with pytest.raises(ValueError, match="needs --arms"):
        ik_server.build_backend("mujoco", pos_tol=0.005, ori_tol=0.05)
    for flags, named in (({"arms": "x"}, "--arms"), ({"plan_time": 1.0}, "--plan-time"), ({"asset_store": "x", "seed": 0}, "--asset-store, --seed")):  # fmt: skip
        with pytest.raises(ValueError, match=f"^{named}: only the mujoco backend"):
            ik_server.build_backend("pyroki", pos_tol=0.005, ori_tol=0.05, **flags)


# ---- timing ----------------------------------------------------------------------------------


def test_one_line_is_a_trapezoid_or_a_triangle():
    # 1 rad at 1 rad/s and 2 rad/s^2: 0.5 s up, 0.5 s down, 0.5 s between.
    assert time_path([[0.0], [1.0]], [1.0], [2.0])[-1] == pytest.approx(1.5)
    # Too short to reach the speed: 2 sqrt(d / a).
    assert time_path([[0.0], [0.125]], [1.0], [2.0])[-1] == pytest.approx(0.5)
    # The slowest joint sets the pace.
    assert time_path([[0, 0], [1, 1]], [1, 100], [2, 200])[-1] == pytest.approx(1.5)
    assert time_path([[0.0], [0.0]], [1.0], [1.0]).tolist() == [0, 0]
    assert time_path([[0.0]], [1.0], [1.0]).tolist() == [0]


def test_rows_on_one_line_do_not_slow_it_down():
    rows = np.linspace(0, 1, 11)[:, None]
    times = time_path(np.insert(rows, 4, rows[4], axis=0), [1.0], [2.0])
    assert times[-1] == pytest.approx(1.5)
    assert times[4] == times[5]
    at = [1 / 2 * 2 * t**2 for t in times[:3]]
    np.testing.assert_allclose(at, [0, 0.1, 0.2], atol=1e-12)


def test_a_turn_is_slowed_for():
    path = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]
    # The corner is passed with a_max * CORNER_S = 0.04 rad/s, so nearly at rest.
    whole = time_path(path, [1, 1], [2, 2])
    assert 2 * 1.5 - 0.1 < whole[-1] < 2 * 1.5
    back = time_path([[0.0], [1.0], [0.0]], [1.0], [2.0])
    assert 2 * 1.5 - 0.1 < back[-1] < 2 * 1.5


@pytest.mark.parametrize("seed", range(5))
def test_no_joint_goes_over_its_limits(seed):
    rng = np.random.default_rng(seed)
    path = np.cumsum(rng.normal(0, 0.3, (30, 4)) * (rng.random((30, 1)) < 0.8), axis=0)
    speed, acceleration = rng.uniform(0.5, 2, 4), rng.uniform(1, 5, 4)
    times = time_path(path, speed, acceleration)
    took, steps = np.diff(times), np.diff(path, axis=0)
    assert (took >= 0).all()
    moving = took > 0
    assert (np.abs(steps[~moving]) == 0).all()
    mean = np.abs(steps[moving]) / took[moving][:, None]
    assert (mean <= speed + 1e-9).all()
    # A mean speed is the speed at some moment of its row, so two of them differ by what the time between allows, and by
    # one step at the corner. Before the first row and after the last one the arm rests.
    signed = np.vstack([[0] * 4, steps[moving] / took[moving][:, None], [0] * 4])
    lasts = np.concatenate([[0], took[moving], [0]])
    allowed = lasts[:-1] + lasts[1:] + ik_mujoco.CORNER_S
    assert (
        np.abs(np.diff(signed, axis=0)) <= acceleration * allowed[:, None] + 1e-9
    ).all()


# ---- the model -------------------------------------------------------------------------------


def test_the_forward_kinematics_of_the_planar_arm(make):
    q = np.array([0.3, -0.7, 1.1])
    pos, quat = make().fk("arm", q)
    turns = np.cumsum(q)
    want = [0.4 * np.cos(turns).sum(), 0.4 * np.sin(turns).sum(), 0.5]
    np.testing.assert_allclose(pos, want, atol=1e-12)
    np.testing.assert_allclose(Rotation.from_quat(quat).as_rotvec(), [0, 0, turns[-1]], atol=1e-12)  # fmt: skip


@pytest.mark.parametrize(
    "old, new, changes, why",
    [
        ("", "", {"joints": ["j1", "j2", "j9"]}, "no joint 'j9'"),
        ("", "", {"tool": "hand"}, "no body 'hand'"),
        ("", "", {"static": ["table"]}, "no body 'table'"),
        ("", "", {"fixed_joints": {"finger": 0.0}}, "no joint 'finger'"),
        ("", "", {"tool": "post"}, "none of its joints moves the tool body post"),
        ("", "", {"home_q": [0, 0, 2.9]}, "home_q is outside the joint limits"),
        ("", "", {"home_q": [0, 2.7, 2.7]}, "at home_q .* touches .*; exclude the pair"),
        ('name="j2" axis="0 0 1" range="-2.8 2.8"', 'name="j2" type="ball"', {}, "joint j2 does not turn or slide"),
        ('name="j2" axis="0 0 1" range="-2.8 2.8"', 'name="j2" type="slide"', {}, "the slide j2 has no range"),
        ('size="0.03"', 'size="0.03" contype="0" conaffinity="0"', {}, "no collision geometry"),
    ],
)  # fmt: skip
def test_a_model_that_is_refused(make, old, new, changes, why):
    with pytest.raises(ValueError, match=why):
        make(PLANAR.replace(old, new) if old else None, **changes).fk("arm", [0, 0, 0])


def test_an_unknown_arm_is_refused(make):
    with pytest.raises(ValueError, match=r"unknown robot 'panda'; known: \['arm'\]"):
        make().solve("panda", [0, 0, 0, 0, 0, 0, 1])


def test_no_point_moves_further_than_the_reach_says(make):
    """The bound the spacing of the checks rests on, against the points of the model itself."""
    for backend, name in ((make(), "p"), (make(arm=SIX_ARM), "s")):
        world = backend._world("arm", [])
        rng = np.random.default_rng(1)
        for _ in range(200):
            q = rng.uniform(world.lower, world.upper)
            step = rng.normal(0, 0.01, len(q))
            ends = []
            for at in (q, q + step):
                pos = world.tcp(at)[0]
                ends.append(np.vstack([world.d.geom_xpos, pos]))
            gone = np.linalg.norm(ends[1] - ends[0], axis=1).max()
            assert gone <= np.abs(step) @ world.reach + 1e-9, name
        assert world.reach[0] < 2.0


# ---- IK --------------------------------------------------------------------------------------


def test_ik_reaches_what_the_arm_can_reach(make):
    backend = make(arm=SIX_ARM)
    world = backend._world("arm", [])
    rng = np.random.default_rng(0)
    asked = 0
    while asked < 20:
        q = rng.uniform(world.lower, world.upper)
        if world.touching(q, 0.0):
            continue
        asked += 1
        pos, quat = backend.fk("arm", q)
        got = backend.solve("arm", [*pos, *quat])
        assert got["ok"], got["error"]
        at, turned = backend.fk("arm", got["q"])
        assert np.linalg.norm(at - pos) < 1e-3
        assert ik_server.orientation_error(turned, quat) < 1e-2
        assert world.within(np.array(got["q"])) and world.touching(np.array(got["q"]), 0.0) is None  # fmt: skip


def test_ik_says_what_it_cannot(make):
    backend = make(arm=SIX_ARM)
    far = backend.solve("arm", [2.0, 0, 0.5, 0, 0, 0, 1])
    assert not far["ok"] and far["seeds_tried"] == 1 + ik_mujoco.IK_RESTARTS
    assert "unreachable: best of 25 seeds misses by" in far["error"]


def test_ik_passes_over_a_solution_in_which_the_arm_touches_itself(make, monkeypatch):
    backend = make(arm=SIX_ARM)
    folded = [0, 0.3, 2.6, 0, 2.0, 0]
    world = backend._world("arm", [])
    hit = world.touching(np.array(folded), 0.0)
    assert hit is not None
    pose = np.concatenate(backend.fk("arm", folded))
    got = backend.solve("arm", pose, seed_q=folded)
    assert got["seeds_tried"] > 1
    if got["ok"]:
        assert world.touching(np.array(got["q"]), 0.0) is None
    monkeypatch.setattr(ik_mujoco, "IK_RESTARTS", 0)
    got = backend.solve("arm", pose, seed_q=folded)
    assert not got["ok"] and f"has {hit[0]} touch {hit[1]}" in got["error"]


def test_ik_starts_from_the_callers_joints_and_repeats_itself(make):
    # The same pose with the elbow on either side; home has it on the other.
    planar, bent = make(), [0.9, -0.8, 0.4]
    got = planar.solve("arm", np.concatenate(planar.fk("arm", bent)), seed_q=bent)
    np.testing.assert_allclose(got["q"], bent, atol=1e-6)
    backend = make(arm=SIX_ARM)
    q = [0.5, 0.6, 1.2, 0.3, 0.9, -0.4]
    pose = np.concatenate(backend.fk("arm", q))
    near = backend.solve("arm", pose, seed_q=[v + 0.05 for v in q])
    assert near["seeds_tried"] == 1
    np.testing.assert_allclose(near["q"], q, atol=1e-3)
    elsewhere = [0.2, 0.0, 1.3, 0, 0.7, 0, 1]
    one = backend.solve("arm", elsewhere)
    backend.solve("arm", pose)
    assert backend.solve("arm", elsewhere)["q"] == one["q"]


# ---- collisions ------------------------------------------------------------------------------


def test_the_clearance_to_each_kind_of_obstacle(make):
    # The last capsule of the stretched arm ends at x = 1.15 and is 0.03 thick.
    backend = make(home_q=[0, 0, 0])
    facade = ik_server.IkFacade(backend)
    q = [0.0, 0.0, 0.0]
    half = math.sqrt(0.5)
    for obstacle, want in (
        ({"type": "sphere", "center": [1.4, 0, 0.5], "radius": 0.1}, 0.12),
        ({"type": "box", "position": [1.4, 0, 0.5], "extent": [0.2, 1, 1]}, 0.12),
        ({"type": "box", "position": [1.4, 0, 0.5], "extent": [1, 0.2, 1], "quat_xyzw": [0, 0, half, half]}, 0.12),
        ({"type": "capsule", "position": [1.4, 0, 0.5], "radius": 0.1, "height": 1.0}, 0.12),
        ({"type": "capsule", "position": [1.4, 0, 0.5], "radius": 0.1, "height": 0.1, "quat_xyzw": [0, half, 0, half]}, 0.07),
        ({"type": "halfspace", "point": [0, 0, 0.3], "normal": [0, 0, 1]}, 0.17),
        ({"type": "halfspace", "point": [0, 0, 0.6], "normal": [0, 0, -1]}, 0.07),
        ({"type": "sphere", "center": [1.0, 0, 0.55], "radius": 0.1}, -0.08),
    ):  # fmt: skip
        far = {"type": "sphere", "name": "far", "center": [0, 3, 0], "radius": 0.1}
        out = facade.check("arm", q=q, obstacles=[far, obstacle])
        assert out["min_clearance_m"] == pytest.approx(want, abs=1e-4), obstacle
        assert out["nearest"] == f"{obstacle['type']}_1"
        assert out["collision_free"] is (want > 0)
        assert out["backend"] == "mujoco"
        world = backend._world("arm", [ik_server.parse_obstacle(obstacle)])
        assert (world.touching(np.array(q), want + 0.001 if want < 0.009 else 0.0) is None) is (want > 0)  # fmt: skip


def test_check_judges_every_row_with_its_margin(make):
    facade = ik_server.IkFacade(make())
    out = facade.check("arm", path=[START, [0, 0, 0], GOAL], obstacles=[POLE])
    assert out["worst_index"] == 1 and out["nearest"] == "pole"
    assert out["clearances"][0] > 0.5 > 0 > out["clearances"][1]
    near = facade.check("arm", q=[0.2, 0, 0], obstacles=[POLE], margin=0.0)
    assert near["collision_free"]
    assert not facade.check("arm", q=[0.2, 0, 0], obstacles=[POLE], margin=0.12)["collision_free"]  # fmt: skip


def test_the_arm_meets_itself_and_the_models_own_world(make):
    backend = make()
    folded = np.array([0.0, 2.7, 2.7])
    a, b, depth = backend._world("arm", []).touching(folded, 0.0)
    assert {a, b} == {"one", "three"} and depth < 0
    # A wall of the model, not of the call: next to it is too close, but it is not the arm itself.
    wall = moved(PLANAR, "<worldbody>", '<worldbody><geom type="box" pos="0 0.9 0.5" size="1 .05 .5"/>')  # fmt: skip
    world = make(wall)._world("arm", [])
    assert world.touching(np.array([1.5, 0, 0]), 0.0)[1] == "the model's world"
    # The post under the first link is the arm's own: 2 cm from it by design, and never "too close".
    assert world.touching(np.array([0.0, 0, 0]), 0.05) is None


def test_a_static_body_may_stand_in_the_table(make):
    table = {"type": "box", "name": "table", "position": [0.2, 0, 0.44], "extent": [0.2, 0.2, 0.08]}  # fmt: skip
    start, goal = [0.2, 0.3, 0.3], [0.4, 0.3, 0.3]
    got = make().plan("arm", start, goal_q=goal, obstacles=[table])
    assert got["error"] == "at the start one touches table"
    got = make(static=["one"]).plan("arm", start, goal_q=goal, obstacles=[table])
    assert got["ok"] and got["margin_m"] == 0.01


def test_the_arms_own_base_is_not_kept_away_from(make):
    # 8.5 mm from the first link, whatever the joints: nearer than the margin.
    backend = make(moved(PLANAR, "0 0 0.4", "0 0 0.427"))
    assert backend.plan("arm", START, goal_q=GOAL)["margin_m"] == 0.01


def test_the_models_switches_do_not_hide_a_contact(make):
    backend = make(moved(PLANAR, "<worldbody>", '<option><flag contact="disable"/></option><worldbody>'))  # fmt: skip
    assert backend._world("arm", []).touching(np.array([0.0, 2.7, 2.7]), 0.0)


def test_other_joints_are_held_where_the_file_says(make):
    finger = moved(PLANAR, '</body></body></body></body>', '<body name="tip" pos="0.4 0 0"><joint name="f" type="slide" axis="1 0 0" range="0 0.2"/><geom size="0.03"/></body></body></body></body></body>')  # fmt: skip
    q = [0.0, 0.0, 0.0]
    at = lambda **changes: make(finger, tool="tip", tool_offset_xyz=[0, 0, 0], **changes).fk("arm", q)[0][0]  # noqa: E731  # fmt: skip
    assert at() == pytest.approx(1.2)
    assert at(fixed_joints={"f": 0.15}) == pytest.approx(1.35)


def test_the_nearest_obstacle_among_many(make):
    backend = make(arm=SIX_ARM)
    rng = np.random.default_rng(4)
    many = [ik_server.parse_obstacle({"type": "box", "name": str(k), "position": rng.uniform(-0.8, 0.8, 3).tolist(), "extent": rng.uniform(0.02, 0.5, 3).tolist()}) for k in range(25)]  # fmt: skip
    rows = rng.uniform(-1, 1, (10, 6))
    far, which = backend.check("arm", rows, many)
    alone = np.stack([backend.check("arm", rows, [o])[0] for o in many])
    np.testing.assert_allclose(far, alone.min(axis=0))
    assert which.tolist() == alone.argmin(axis=0).tolist()


def test_more_contacts_than_fit_count_as_a_contact(make, monkeypatch):
    backend = make()
    world = backend._world("arm", [])

    def full(m, d):
        d.warning.number[0] = 1

    monkeypatch.setattr(world._mj, "mj_collision", full)
    assert world.touching(np.zeros(3), 0.0) == ("the arm", "more things than can be checked", 0.0)  # fmt: skip


# ---- plans -----------------------------------------------------------------------------------


def proved(backend, path, obstacles, margin=0.0):
    """The path judged again a lot more finely than the planner does."""
    world = backend._world("arm", [ik_server.parse_obstacle(o) for o in obstacles])
    path = np.asarray(path)
    for a, b in zip(path[:-1], path[1:]):
        for t in np.linspace(0, 1, 40):
            hit = world.touching(a + (b - a) * t, margin)
            assert hit is None, hit
            assert world.within(a + (b - a) * t)


def test_a_free_way_is_a_straight_line(make):
    backend = make()
    got = backend.plan("arm", START, goal_q=GOAL, waypoints=9)
    assert got["ok"] and got["method"] == "straight" and "times" not in got
    np.testing.assert_allclose(got["path"], np.linspace(START, GOAL, 9))
    assert got["min_clearance_m"] is None and got["margin_m"] == 0.01
    six = make(arm=SIX_ARM)
    start = SIX_ARM["home_q"]
    pos, quat = six.fk("arm", start)
    got = six.plan("arm", start, goal_pose=[*(pos + [0.05, 0.1, 0.05]), *quat], waypoints=12)  # fmt: skip
    assert got["ok"] and got["method"] == "straight"
    tcp = np.array(got["tcp_path"])
    np.testing.assert_allclose(tcp[:, :3], pos + np.linspace(0, 1, 12)[:, None] * [0.05, 0.1, 0.05], atol=5e-3)  # fmt: skip
    assert len(got["times"]) == 12 and got["times"][-1] == got["duration_s"] > 0


def test_a_blocked_way_is_sampled_around(make):
    pytest.importorskip("ompl")
    backend = make()
    got = backend.plan("arm", START, goal_q=GOAL, obstacles=[POLE], waypoints=48)
    assert got["ok"], got["error"]
    assert got["method"] == "rrt_connect" and got["margin_m"] == 0.01
    assert got["path"][0] == START
    np.testing.assert_allclose(got["path"][-1], GOAL, atol=1e-9)
    assert got["min_clearance_m"] >= 0.01 and 40 < len(got["path"]) < 60
    proved(backend, got["path"], [POLE], margin=0.009)
    np.testing.assert_allclose(got["tcp_path"], backend.tcp_poses("arm", got["path"]))


def test_a_pose_behind_a_wall_is_reached(make):
    pytest.importorskip("ompl")
    backend = make(arm=SIX_ARM)
    wall = {"type": "box", "name": "wall", "position": [0.45, 0, 0.3], "extent": [0.4, 0.04, 0.6]}  # fmt: skip
    start = [-0.7, 0.4, 1.4, 0, 1.2, 0]
    goal = np.concatenate(backend.fk("arm", [0.7, *start[1:]]))
    got = backend.plan("arm", start, goal_pose=goal, obstacles=[wall])
    assert got["ok"], got["error"]
    assert got["method"] == "rrt_connect" and len(got["times"]) == len(got["path"])
    np.testing.assert_allclose(got["tcp_path"][-1][:3], goal[:3], atol=5e-3)
    proved(backend, got["path"], [wall], margin=0.009)


def test_nothing_is_passed_through(make):
    """A sheet far thinner than the arm's step from one row to the next, and not on a row."""
    backend = make(plan_time=0.2)
    sheet = {"type": "box", "name": "sheet", "position": [0.75, 0, 0.5], "extent": [0.8, 0.001, 1.0]}  # fmt: skip
    for goal in ([0.7, 0, 0], [0.55, 0.1, 0], [0.3, 0.1, 0.1]):
        line = np.array([START, goal])
        world = backend._world("arm", [ik_server.parse_obstacle(sheet)])
        assert backend._blocked(world, line, 0.01)[1] == "sheet"
        assert backend._blocked(world, line, 0.0)[1] == "sheet"


def test_a_line_whose_joints_jump_is_not_taken(make):
    pytest.importorskip("ompl")
    backend = make()
    goal = np.concatenate(backend.fk("arm", [0.9, 0.5, 0.5]))
    assert backend.plan("arm", [0, 0.5, 0.5], goal_pose=goal, waypoints=40)["method"] == "straight"  # fmt: skip
    assert backend.plan("arm", [0, 0.5, 0.5], goal_pose=goal, waypoints=2)["method"] == "rrt_connect"  # fmt: skip


def test_an_end_near_an_obstacle_lowers_the_margin_to_what_it_keeps(make):
    backend = make()
    # 4 mm below the arm, all the way.
    table = {"type": "halfspace", "name": "table", "point": [0, 0, 0.466], "normal": [0, 0, 1]}  # fmt: skip
    got = backend.plan("arm", START, goal_q=GOAL, obstacles=[table])
    assert got["ok"] and got["margin_m"] == pytest.approx(0.004, abs=1e-6)
    # The start is far from this one, the goal 4 mm.
    tip = 1.15 * np.array([math.cos(1.0), math.sin(1.0), 0]) + [0, 0, 0.5]
    out = np.array([-math.sin(1.0), math.cos(1.0), 0])
    post = {"type": "sphere", "name": "post", "center": (tip + out * 0.084).tolist(), "radius": 0.05}  # fmt: skip
    got = backend.plan("arm", START, goal_q=GOAL, obstacles=[post])
    assert got["method"] == "straight" and got["margin_m"] == pytest.approx(0.004, abs=1e-6)  # fmt: skip
    got = backend.plan("arm", START, goal_q=GOAL, obstacles=[{**table, "point": [0, 0, 0.471]}])  # fmt: skip
    assert got["status"] == "INVALID_START_STATE_WORLD_COLLISION"


def test_what_cannot_be_planned_says_why(make):
    pytest.importorskip("ompl")
    backend = make(plan_time=0.3)
    plan = lambda start, obstacles=(), **goal: backend.plan("arm", start, obstacles=list(obstacles), **goal)  # noqa: E731  # fmt: skip
    got = plan([0, 0, 0], [POLE], goal_q=GOAL)
    assert got["status"] == "INVALID_START_STATE_WORLD_COLLISION"
    assert got["error"] == "at the start three touches pole" and got["path"] is None
    got = plan([0, 2.7, 2.7], goal_q=GOAL)
    assert got["status"] == "INVALID_START_STATE_SELF_COLLISION"
    got = plan([3.1, 0, 0], goal_q=GOAL)
    assert got["status"] == "INVALID_START_STATE_JOINT_LIMITS"
    assert plan(START, goal_q=[0, 0, 2.9])["error"] == "goal_q is outside the joint limits"  # fmt: skip
    assert plan(START, [POLE], goal_q=[0, 0, 0])["error"] == "at goal_q three touches pole"  # fmt: skip
    # Planes the arm would have to cross on either side.
    fence = [{"type": "box", "name": "fence", "position": [0.45, 0, 0.5], "extent": [0.6, 0.02, 1]},
             {"type": "box", "name": "back", "position": [-0.45, 0, 0.5], "extent": [0.6, 0.02, 1]}]  # fmt: skip
    got = plan(START, fence, goal_q=GOAL)
    assert got["status"] == "SAMPLING_FAIL"
    assert got["error"].startswith("no path found in 0.3 s of sampling; on the straight line ")  # fmt: skip
    # Off the plane the arm moves in, and out of its reach.
    got = plan(START, goal_pose=[0.5, 0, 0.9, 0, 0, 0, 1])
    assert got["status"] == "IK_FAIL" and "the goal is out of reach; the straight line leaves" in got["error"]  # fmt: skip
    goal = np.concatenate(backend.fk("arm", GOAL))
    cage = {"type": "sphere", "name": "cage", "center": goal[:3].tolist(), "radius": 0.15}  # fmt: skip
    got = plan(START, [cage], goal_pose=goal)
    assert got["status"] == "IK_FAIL" and "no configuration found that reaches the goal is clear" in got["error"]  # fmt: skip
    for bad in ({}, {"goal_q": GOAL, "goal_pose": goal}):
        with pytest.raises(ValueError, match="exactly one of goal_pose or goal_q"):
            plan(START, **bad)
    for n in (1, 1001):
        with pytest.raises(ValueError, match="waypoints must be"):
            plan(START, goal_q=GOAL, waypoints=n)


def test_a_sampled_path_that_does_not_hold_is_refused(make, monkeypatch):
    backend = make()
    monkeypatch.setattr(backend, "_sample", lambda world, start, goals, margin: np.array([START, GOAL]))  # fmt: skip
    got = backend.plan("arm", START, goal_q=GOAL, obstacles=[POLE])
    assert got["status"] == "SAMPLING_FAIL" and got["error"] == "the sampled path has three touch pole"  # fmt: skip


def test_without_ompl_only_the_straight_line_is_planned(make, monkeypatch):
    monkeypatch.setitem(sys.modules, "ompl", None)
    backend = make()
    assert backend.plan("arm", START, goal_q=GOAL)["ok"]
    with pytest.raises(RuntimeError, match="OMPL is missing; install the services' `ik-mujoco` extra"):  # fmt: skip
        backend.plan("arm", START, goal_q=GOAL, obstacles=[POLE])


def test_a_planning_time_that_is_none(make):
    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="positive number of seconds"):
            make(plan_time=bad)


def test_the_worlds_kept_are_few(make):
    backend = make()
    for k in range(10):
        backend.check("arm", [START], [ik_server.parse_obstacle({**POLE, "radius": 0.05 + k / 1000})])  # fmt: skip
    assert len(backend._worlds) == ik_mujoco.WORLDS
    # An obstacle that only changed its place is another world, not the kept one.
    near = ik_server.parse_obstacle({**POLE, "center": [0.6, -0.9, 0.5]})
    assert backend.check("arm", [START], [near])[0][0] < 0.2


# ---- behind the service ----------------------------------------------------------------------


def test_the_service_and_the_env_servers_planner_over_it(make, monkeypatch):
    pytest.importorskip("ompl")
    facade = ik_server.IkFacade(make(arm=SIX_ARM))
    facade.warmup(["arm"])
    with pytest.raises(ValueError, match=r"unknown robot 'panda'; known: \['arm'\]"):
        facade.warmup(["panda"])
    robots = facade.robots()
    assert robots["backend"] == "mujoco"
    known = robots["robots"]["arm"]
    assert known["loaded"] and known["timed"] and known["upper"] == [3, 2, 2.6, 3, 2, 3]

    class Client:
        def call(self, method, args, kwargs, timeout_s=None):
            return json.loads(json.dumps(facade._serve_dispatch(method, args, kwargs)))

    planner = MotionPlanner("http://ik", "arm", client=Client())
    start = [-0.45, 0.4, 1.4, 0, 1.2, 0]
    here = facade.fk("arm", start)["pos"]
    there = facade.fk("arm", [0.45, *start[1:]])
    post = {"type": "box", "name": "post", "position": [here[0], 0, here[2]], "extent": [0.1, 0.04, 0.12]}  # fmt: skip
    out = planner.plan(start, here, there["pos"], there["quat_xyzw"], [post])
    assert out["status"] == "planned", out["message"]
    assert out["backend"] == "mujoco" and len(out["waypoints"]) >= 2
    assert planner.check(out["q_path"], [post])["status"] == "clear"
    out = planner.plan(start, here, [2.0, 0, 0.5], [0, 0, 0, 1], [post])
    assert out["status"] == "blocked" and "the goal pose is out of reach" in out["message"]  # fmt: skip


def test_an_arm_out_of_the_asset_store(tmp_path):
    pytest.importorskip("mujoco")
    from pi_embodied_services.scenes.asset_store import AssetStore

    geom = lambda: {"type": "box", "size": [0.05, 0.05, 0.2], "pos": [0, 0, 0.25]}  # noqa: E731  # fmt: skip
    joint = lambda name, parent, child, z: {"name": name, "type": "hinge", "parent": parent, "child": child, "axis": [0, 1, 0], "origin": [0, 0, z], "range": [-2, 2]}  # noqa: E731  # fmt: skip
    record = {
        "version": 1,
        "name": "two",
        "mount": "mounted",
        "links": [{"name": n, "geoms": [geom()]} for n in ("root", "upper", "lower")],
        "joints": [joint("a", "root", "upper", 0.5), joint("b", "upper", "lower", 0.5)],
    }
    store = AssetStore(tmp_path / "store")
    digest = store.put(json.dumps(record).encode())
    arm = {"asset": digest, "joints": ["a", "b"], "tool": "lower", "home_q": [0, 0]}
    path = written(tmp_path, {"arm": arm})
    backend = ik_mujoco.MujocoBackend(path, asset_store=tmp_path / "store")
    np.testing.assert_allclose(backend.fk("arm", [0, 0])[0], [0, 0, 1.0], atol=1e-9)
    assert backend.plan("arm", [0, 0], goal_q=[0.5, 0.5])["ok"]
    from pi_embodied_services.scenes.spec import SpecError

    stands = store.put(json.dumps({**record, "mount": "standing"}).encode())
    path = written(tmp_path, {"arm": {**arm, "asset": stands}})
    with pytest.raises(ValueError, match="the asset stands by itself"):
        ik_mujoco.MujocoBackend(path, asset_store=tmp_path / "store").fk("arm", [0, 0])

    with pytest.raises(SpecError, match="no store was named"):
        ik_mujoco.MujocoBackend(path).fk("arm", [0, 0])
