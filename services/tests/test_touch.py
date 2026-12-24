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

"""Touch (pi's --touch, utils/touch.py): the finger pads' contact forces and the wrist sensor
read from a fake MuJoCo sim (robosuite 1.4 and 1.5 names, a stand-in for mj_contactForce), the
LIBERO worker and facade and the robosuite facade around it, and a real squeeze in MuJoCo when
it is installed (uv run --with mujoco==3.3.0)."""

from __future__ import annotations

import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pi_embodied_services.robots.libero import env_server as libero
from pi_embodied_services.robots.robosuite import env_server as robosuite
from pi_embodied_services.utils.geometry import mujoco_grip_state
from pi_embodied_services.utils.touch import mujoco_touch_state, touch_summary
from tests.test_geometry import FakeContact, FakeSim
from tests.test_ground_truth import _Worker
from tests.test_libero_code import ArmSim
from tests.test_robosuite_code import facade as robosuite_facade

PADS_14 = ["gripper0_finger1_pad_collision", "gripper0_finger2_pad_collision"]


class Contact:
    def __init__(self, g1, g2, efc_address=0):
        self.geom1, self.geom2, self.efc_address = g1, g2, efc_address


class Model:
    """robosuite's MjModel wrapper in miniature: ``<kind>_name2id`` raises ValueError for a name
    the model lacks, ``<kind>_id2name`` and ``n<kind>``, and the sensor arrays."""

    def __init__(self, geoms, sensors=(), sites=("gripper0_ft_frame",)):
        self.geoms = list(geoms)
        # (name, dim, site id) per sensor; each reads 3 numbers from its own address.
        self.sensors = list(sensors)
        self.sites = list(sites)
        self.sensor_dim = np.array([s[1] for s in self.sensors], dtype=int)
        self.sensor_adr = np.cumsum([0] + [s[1] for s in self.sensors])[:-1]
        self.sensor_objid = np.array([s[2] for s in self.sensors], dtype=int)
        self.lookups = 0

    def _id(self, names, kind, name):
        self.lookups += 1
        if name not in names:
            raise ValueError(f'No "{kind}" with name {name} exists.')
        return names.index(name)

    ngeom = property(lambda self: len(self.geoms))
    nsensor = property(lambda self: len(self.sensors))
    nsite = property(lambda self: len(self.sites))

    def geom_name2id(self, name):
        return self._id(self.geoms, "geom", name)

    def geom_id2name(self, i):
        return self.geoms[i]

    def sensor_name2id(self, name):
        return self._id([s[0] for s in self.sensors], "sensor", name)

    def sensor_id2name(self, i):
        return self.sensors[i][0]

    def site_id2name(self, i):
        return self.sites[i]


def sim(geoms, contacts, sensors=(), sensordata=(), sites=("gripper0_ft_frame",)):
    return SimpleNamespace(
        model=Model(geoms, sensors, sites),
        data=SimpleNamespace(
            ncon=len(contacts),
            contact=list(contacts),
            sensordata=np.asarray(sensordata, dtype=np.float64),
        ),
    )


#: A robosuite 1.4 Panda (LIBERO's): the pads, the other robot geoms, two objects, the wrist sensors.
GEOMS = PADS_14 + [
    "robot0_link7_collision",
    "gripper0_hand_collision",
    "table",
    "cube_g0",
    None,
]
SENSORS = [("gripper0_force_ee", 3, 0), ("gripper0_torque_ee", 3, 0)]
SENSORDATA = [0.5, -1.5, 7.0, 0.01, 0.02, -0.03]


def forces(table):
    """A stand-in for mj_contactForce: contact i's force in its frame, from ``table``."""
    return lambda i: np.asarray(table[i], dtype=np.float64)


def test_pads_in_contact_sum_their_forces_and_a_free_pad_reads_nothing():
    s = sim(
        GEOMS,
        [Contact(0, 5), Contact(4, 0), Contact(5, 6)],
        SENSORS,
        SENSORDATA,
    )
    out = mujoco_touch_state(
        s, force=forces([[5, 3, 4, 0, 0, 0], [2, 0, -1, 0, 0, 0], [9, 9, 9, 0, 0, 0]])
    )
    finger1, finger2 = out["pads"]
    # Two contacts of finger1 with the world (the cube, and the table as geom2's partner):
    # their normals add, and so do the magnitudes of their friction.
    assert finger1 == {
        "pad": "finger1",
        "geom": "gripper0_finger1_pad_collision",
        "in_contact": True,
        "normal_N": 7.0,
        "tangential_N": 6.0,
        "contacts": 2,
    }
    # The cube touching an unnamed geom is no pad's.
    assert finger2 == {
        "pad": "finger2",
        "geom": "gripper0_finger2_pad_collision",
        "in_contact": False,
        "normal_N": 0.0,
        "tangential_N": 0.0,
        "contacts": 0,
    }
    assert out["wrist"] == {
        "force_N": [0.5, -1.5, 7.0],
        "torque_Nm": [0.01, 0.02, -0.03],
        "frame": "gripper0_ft_frame",
    }
    assert "touching" not in finger1


def test_touch_and_the_grip_geometry_read_the_same_contacts_of_one_sim():
    # The geometric toolset's fake (test_geometry.py): both pads on the table, the arm on a pad,
    # no wrist sensors. Touch counts the contacts the grip geometry calls the robot's with the
    # world, per pad, and never the robot touching itself.
    out = mujoco_touch_state(
        FakeSim(), objects=True, force=forces([[2, 0, 0], [3, 0, 0], [50, 0, 0]])
    )
    assert [(p["contacts"], p["normal_N"], p["touching"]) for p in out["pads"]] == [
        (1, 2.0, ["table"]),
        (1, 3.0, ["table"]),
    ]
    assert out["wrist"] is None
    grip = mujoco_grip_state(FakeSim())["contacts"]
    assert {c["other_geom"] for c in grip} == {"table"}

    class Margin(FakeSim):
        class data(FakeSim.data):
            contact = [
                FakeContact([0.0, 0.0, 0.08], 0, 2, efc_address=-1),
                *FakeSim.data.contact[1:],
            ]

    out = mujoco_touch_state(Margin(), force=forces([[2, 0, 0], [3, 0, 0], [50, 0, 0]]))
    assert [p["in_contact"] for p in out["pads"]] == [False, True]


def test_the_robot_touching_itself_and_a_contact_without_force_are_left_out():
    s = sim(
        GEOMS,
        [
            Contact(0, 1),  # pad on pad
            Contact(2, 0),  # the arm's link on a pad
            Contact(1, 3),  # a pad on the hand
            Contact(
                1, 5, efc_address=-1
            ),  # within the margin: the solver applies no force
            Contact(3, 5),  # the hand on the cube: not a pad
        ],
        SENSORS,
        SENSORDATA,
    )
    read = []

    def force(i):
        read.append(i)
        return np.array([1.0, 1.0, 1.0, 0, 0, 0])

    out = mujoco_touch_state(s, force=force)
    assert [p["contacts"] for p in out["pads"]] == [0, 0]
    assert [p["in_contact"] for p in out["pads"]] == [False, False]
    assert read == [], "no force is read for a contact that is left out"


def test_without_the_wrist_sensors_the_wrist_is_null():
    s = sim(
        GEOMS,
        [Contact(1, 5)],
        sensors=[("gripper0_force_ee", 3, 0)],
        sensordata=[1, 2, 3],
    )
    out = mujoco_touch_state(s, force=forces([[4, 0, 0, 0, 0, 0]]))
    assert out["wrist"] is None
    assert out["pads"][1]["normal_N"] == 4.0
    assert mujoco_touch_state(sim(GEOMS, []))["wrist"] is None


def test_robosuite_15_names_are_found_by_their_ends():
    geoms = [
        "robot0_link7_collision",
        "gripper0_right_finger1_pad_collision",
        "gripper0_right_finger2_pad_collision",
        "cubeA_g0",
    ]
    sensors = [("gripper0_right_force_ee", 3, 1), ("gripper0_right_torque_ee", 3, 1)]
    s = sim(
        geoms,
        [Contact(3, 2)],
        sensors,
        [0, 0, 9.0, 0, 0, 0],
        sites=("robot0_right_center", "gripper0_right_ft_frame"),
    )
    out = mujoco_touch_state(s, objects=True, force=forces([[3, 0, 4, 0, 0, 0]]))
    assert [p["geom"] for p in out["pads"]] == geoms[1:3]
    assert out["pads"][1] | {} == {
        "pad": "finger2",
        "geom": "gripper0_right_finger2_pad_collision",
        "in_contact": True,
        "normal_N": 3.0,
        "tangential_N": 4.0,
        "contacts": 1,
        "touching": ["cubeA_g0"],
    }
    assert out["wrist"] == {
        "force_N": [0.0, 0.0, 9.0],
        "torque_Nm": [0.0, 0.0, 0.0],
        "frame": "gripper0_right_ft_frame",
    }


def test_what_a_pad_touches_is_named_only_when_asked():
    s = sim(
        GEOMS,
        [Contact(0, 4), Contact(0, 5), Contact(0, 4), Contact(1, 6)],
        SENSORS,
        SENSORDATA,
    )
    f = forces([[1, 0, 0, 0, 0, 0]] * 4)
    plain = mujoco_touch_state(s, force=f)
    assert all("touching" not in p for p in plain["pads"])
    named = mujoco_touch_state(s, objects=True, force=f)
    # Sorted, each once; an unnamed geom is named by its id.
    assert [p["touching"] for p in named["pads"]] == [["cube_g0", "table"], ["geom:6"]]
    assert [p["contacts"] for p in named["pads"]] == [3, 1]


def test_names_are_looked_up_once_per_model():
    s = sim(GEOMS, [Contact(0, 5)], SENSORS, SENSORDATA)
    f = forces([[1, 0, 0, 0, 0, 0]])
    cache: dict = {}
    first = mujoco_touch_state(s, cache=cache, force=f)
    lookups = s.model.lookups
    assert lookups > 0
    assert mujoco_touch_state(s, cache=cache, force=f) == first
    assert s.model.lookups == lookups
    # A hard reset builds a new model: its names are looked up again.
    s.model = Model(GEOMS, SENSORS)
    assert mujoco_touch_state(s, cache=cache, force=f) == first
    assert s.model.lookups == lookups, "the new model's own count, from zero"
    assert cache["model"] is s.model


def test_a_failure_is_returned_not_raised():
    # The worker loop has no try/except: an exception would kill the env worker.
    assert mujoco_touch_state(object())["error"].startswith("AttributeError:")
    no_pads = sim(["table"], [])
    assert mujoco_touch_state(no_pads) == {
        "error": "ValueError: the model has no geom gripper0_*finger1_pad_collision"
    }
    flat = sim(
        GEOMS,
        [],
        [("gripper0_force_ee", 1, 0), ("gripper0_torque_ee", 3, 0)],
        [0, 0, 0, 0],
    )
    assert mujoco_touch_state(flat) == {
        "error": "ValueError: sensor gripper0_force_ee gives 1 numbers, not 3"
    }

    def broken(i):
        raise RuntimeError("mj_contactForce failed")

    s = sim(GEOMS, [Contact(0, 5)], SENSORS, SENSORDATA)
    assert mujoco_touch_state(s, force=broken) == {
        "error": "RuntimeError: mj_contactForce failed"
    }


def test_the_summary_keeps_contact_and_normal_force_and_the_wrist_force_magnitude():
    s = sim(GEOMS, [Contact(0, 5)], SENSORS, [3.0, 0.0, 4.0, 1, 1, 1])
    touch = mujoco_touch_state(s, force=forces([[2.5, 1, 1, 0, 0, 0]]))
    assert touch_summary(touch) == {
        "pads": [
            {"pad": "finger1", "in_contact": True, "normal_N": 2.5},
            {"pad": "finger2", "in_contact": False, "normal_N": 0.0},
        ],
        "wrist_force_N": 5.0,
    }
    assert touch_summary({"pads": [], "wrist": None}) == {
        "pads": [],
        "wrist_force_N": None,
    }


# ---- LIBERO: the worker reads the sim, the facade asks the worker ------------------------------


def worker_env(s):
    """A LIBERO worker env as `_exposing_poses` wraps it: OffScreenRenderEnv -> the domain's sim."""
    return libero._exposing_poses(lambda: SimpleNamespace(env=SimpleNamespace(sim=s)))()


class TouchArm(ArmSim):
    """The LIBERO stand-in with a worker that answers touch_state from a fake sim."""

    def __init__(self, s=None):
        super().__init__()
        self.sim = (
            s if s is not None else sim(GEOMS, [Contact(0, 5)], SENSORS, SENSORDATA)
        )
        self.touch_calls = []

    def reset(self):
        # ArmSim's reset builds the arm anew: the sim and the calls are the test's to keep.
        s, calls = self.sim, self.touch_calls
        out = super().reset()
        self.sim, self.touch_calls = s, calls
        return out

    def env_call(self, name, args=None, kwargs=None, target="robosuite"):
        if name != "touch_state":
            return super().env_call(name, target)
        assert target == "self"
        self.touch_calls.append(kwargs)
        return worker_env(self.sim).touch_state(*(args or []), **(kwargs or {}))


def test_the_libero_worker_reads_the_sim_and_never_raises():
    s = sim(GEOMS, [Contact(0, 5)], SENSORS, SENSORDATA)
    env = worker_env(s)
    # The default force is MuJoCo's mj_contactForce, which a fake sim has no data for: an error.
    out = env.touch_state(objects=True)
    assert set(out) == {"error"}
    # Through the worker as the facade calls it.
    broken = libero._exposing_poses(lambda: SimpleNamespace(env=SimpleNamespace()))()
    assert broken.touch_state() == {
        "error": "AttributeError: 'types.SimpleNamespace' object has no attribute 'sim'"
    }
    assert _Worker(broken).env_call(
        "touch_state", kwargs={"objects": False}, target="self"
    ) == {
        "error": "AttributeError: 'types.SimpleNamespace' object has no attribute 'sim'"
    }


def libero_facade(touch=True, s=None) -> libero.LiberoEnvFacade:
    f = libero.LiberoEnvFacade(TouchArm(s), meta={"suite": "libero_10"}, touch=touch)
    f.reset()
    return f


def test_libero_touch_state_asks_the_worker_and_get_state_carries_the_summary(
    monkeypatch,
):
    # The worker's reading with a stand-in force (the fake sim has no MuJoCo data).
    monkeypatch.setattr(
        "pi_embodied_services.utils.touch._mujoco_force",
        lambda sim: forces([[6.0, 0.6, 0.8, 0, 0, 0]]),
    )
    f = libero_facade()
    assert f._rpc["env.get_env_meta"]()["touch"] is True
    out = f._rpc["env.touch_state"]()
    assert out["pads"][0]["normal_N"] == 6.0 and out["pads"][0]["tangential_N"] == 1.0
    assert "touching" not in out["pads"][0]
    assert f._rpc["env.touch_state_privileged"]()["pads"][0]["touching"] == ["cube_g0"]
    assert f._env.touch_calls[-2:] == [{"objects": False}, {"objects": True}]
    state = f._rpc["env.get_state"]()
    assert state["touch"] == {
        "pads": [
            {"pad": "finger1", "in_contact": True, "normal_N": 6.0},
            {"pad": "finger2", "in_contact": False, "normal_N": 0.0},
        ],
        "wrist_force_N": round(math.hypot(0.5, 1.5, 7.0), 3),
    }
    assert f._rpc["env.get_observation"]()["touch"] == state["touch"]


def test_libero_without_touch_reads_nothing_and_says_so():
    f = libero_facade(touch=False)
    assert f._rpc["env.get_env_meta"]()["touch"] is False
    assert "touch" not in f._rpc["env.get_state"]()
    for method in ("env.touch_state", "env.touch_state_privileged"):
        with pytest.raises(ValueError, match="start it with --touch"):
            f._rpc[method]()
    assert f._env.touch_calls == []


def test_libero_worker_error_is_raised_by_the_facade():
    f = libero_facade(s=sim(["table"], []))
    with pytest.raises(
        RuntimeError, match="touch_state failed in the env worker: ValueError"
    ):
        f._rpc["env.touch_state"]()


def available(f, tier):
    return f._rpc["code.api"](tier)["available"]


def test_code_api_lists_touch_state_with_touch_only():
    on, off = libero_facade(), libero_facade(touch=False)
    assert "touch_state" in available(on, "low")
    assert "touch_state" not in available(off, "low")
    assert "touch_state" not in available(on, "raw")
    # The privileged variant takes its place under +privileged, and only with touch.
    assert available(on, "low+privileged").count("touch_state") == 1
    assert "touch_state" not in available(off, "low+privileged")
    docs = {p["name"]: p["doc"] for p in on._code.api("low", privileged=True)}
    assert "touching" in docs["touch_state"]
    assert (
        "touching"
        not in {p["name"]: p["doc"] for p in on._code.api("low")}["touch_state"]
    )


# ---- robosuite: the facade reads its own sim ----------------------------------------------------


def robosuite_touch(task="Lift", touch=True, s=None):
    f = robosuite_facade(task)
    f._touch, f._touch_ids = touch, {}
    f._env = SimpleNamespace(
        sim=s if s is not None else sim(GEOMS, [Contact(0, 5)], SENSORS, SENSORDATA)
    )
    return f


def test_robosuite_touch_state_reads_its_sim_and_its_state_carries_the_summary(
    monkeypatch,
):
    monkeypatch.setattr(
        "pi_embodied_services.utils.touch._mujoco_force",
        lambda sim: forces([[4.0, 0, 0, 0, 0, 0]]),
    )
    f = robosuite_touch()
    out = f._rpc["env.touch_state"]()
    assert out["pads"][0] | {} == {
        "pad": "finger1",
        "geom": "gripper0_finger1_pad_collision",
        "in_contact": True,
        "normal_N": 4.0,
        "tangential_N": 0.0,
        "contacts": 1,
    }
    assert f._rpc["env.touch_state_privileged"]()["pads"][0]["touching"] == ["cube_g0"]
    assert f._touch_summary()["touch"]["pads"][0] == {
        "pad": "finger1",
        "in_contact": True,
        "normal_N": 4.0,
    }
    assert "touch_state" in available(f, "low")


def test_robosuite_without_touch_refuses_and_its_observations_carry_nothing():
    f = robosuite_touch(touch=False)
    assert f._touch_summary() == {}
    with pytest.raises(ValueError, match="start it with --touch"):
        f._rpc["env.touch_state"]()
    assert "touch_state" not in available(f, "low")
    # A sim failure is raised to pi, never a silent empty reading.
    g = robosuite_touch(s=sim(["table"], []))
    with pytest.raises(RuntimeError, match="touch state: ValueError"):
        g._rpc["env.touch_state"]()


@pytest.mark.parametrize(
    ("task", "why"),
    [
        ("TwoArmLift", "--touch needs a one-arm task; TwoArmLift has 2"),
        ("Wipe", "--touch reads the finger pads; Wipe's wiping gripper has none"),
    ],
)
def test_robosuite_refuses_touch_on_two_arms_and_on_the_sponge(task, why, monkeypatch):
    # The refusal comes before robosuite builds the scene: a stand-in module is enough, and
    # building is the test's failure.
    built = []
    monkeypatch.setitem(
        sys.modules, "robosuite", SimpleNamespace(make=lambda *a, **k: built.append(a))
    )
    monkeypatch.setitem(
        sys.modules,
        "robosuite.controllers",
        SimpleNamespace(load_composite_controller_config=lambda **k: {}),
    )
    with pytest.raises(ValueError) as err:
        robosuite.RobosuiteEnvFacade(task=task, seed=0, touch=True)
    assert str(err.value) == why
    assert built == []


# ---- a real squeeze in MuJoCo ---------------------------------------------------------------------

SQUEEZE = """
<mujoco model="squeeze">
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic"/>
  <worldbody>
    <geom name="table" type="plane" size="1 1 0.05" pos="0 0 0"/>
    <body name="robot0_link7" pos="0 0 0.4">
      <geom name="robot0_link7_collision" type="box" size="0.03 0.03 0.03" pos="0 0 0.06" mass="1"/>
      <body name="{p}right_gripper" pos="0 0 0">
        <site name="{p}ft_frame" pos="0 0 0" size="0.01"/>
        <geom name="{p}hand_collision" type="box" size="0.06 0.02 0.01" mass="0.5"/>
        <body name="{p}leftfinger" pos="0 0.04 -0.05">
          <joint name="{p}finger_joint1" type="slide" axis="0 -1 0" damping="5" range="-0.05 0.05"/>
          <geom name="{p}finger1_pad_collision" type="box" size="0.01 0.005 0.03" mass="0.05" friction="1.5 0.005 0.0001"/>
        </body>
        <body name="{p}rightfinger" pos="0 -0.04 -0.05">
          <joint name="{p}finger_joint2" type="slide" axis="0 1 0" damping="5" range="-0.05 0.05"/>
          <geom name="{p}finger2_pad_collision" type="box" size="0.01 0.005 0.03" mass="0.05" friction="1.5 0.005 0.0001"/>
        </body>
      </body>
    </body>
    <body name="cube" pos="0 0 0.35">
      <freejoint/>
      <geom name="cube_g0" type="box" size="0.02 0.02 0.02" mass="0.2" friction="1.5 0.005 0.0001"/>
    </body>
  </worldbody>
  <actuator>
    <position name="{p}grip1" joint="{p}finger_joint1" kp="1000" forcerange="-20 20" forcelimited="true"/>
    <position name="{p}grip2" joint="{p}finger_joint2" kp="1000" forcerange="-20 20" forcelimited="true"/>
  </actuator>
  <sensor>
    <force name="{p}force_ee" site="{p}ft_frame"/>
    <torque name="{p}torque_ee" site="{p}ft_frame"/>
  </sensor>
</mujoco>
"""


class Named:
    """robosuite's model wrapper in miniature over a raw MjModel: name lookups that raise when a
    name is absent, and the raw model's attributes."""

    KINDS = {"geom": "mjOBJ_GEOM", "site": "mjOBJ_SITE", "sensor": "mjOBJ_SENSOR"}

    def __init__(self, model, mujoco):
        self._model, self._mj = model, mujoco

    def __getattr__(self, attr):
        kind, _, op = attr.partition("_")
        if kind in self.KINDS and op in ("name2id", "id2name"):
            obj = getattr(self._mj.mjtObj, self.KINDS[kind])
            if op == "id2name":
                return lambda i: self._mj.mj_id2name(self._model, obj, int(i))

            def name2id(name):
                i = self._mj.mj_name2id(self._model, obj, name)
                if i < 0:
                    raise ValueError(f'No "{kind}" with name {name} exists.')
                return i

            return name2id
        return getattr(self._model, attr)


@pytest.mark.parametrize("prefix", ["gripper0_", "gripper0_right_"])
def test_a_real_squeeze_reads_the_pads_and_the_wrist(prefix):
    mujoco = pytest.importorskip("mujoco")
    m = mujoco.MjModel.from_xml_string(SQUEEZE.replace("{p}", prefix))
    d = mujoco.MjData(m)
    s = SimpleNamespace(model=Named(m, mujoco), data=d)
    # Close both fingers on the cube (aim past its faces: each presses with its 20 N limit).
    d.ctrl[:] = 0.04
    for _ in range(1500):
        mujoco.mj_step(m, d)
    held = mujoco_touch_state(s, objects=True)
    assert "error" not in held, held
    for pad in held["pads"]:
        assert pad["in_contact"] and pad["touching"] == ["cube_g0"], pad
        assert pad["normal_N"] == pytest.approx(20.0, rel=0.05), pad
    weight = 0.2 * 9.81
    # The friction of both pads carries the cube (a sum of magnitudes: at least its weight).
    friction = sum(p["tangential_N"] for p in held["pads"])
    assert weight * 0.95 <= friction <= weight * 1.5, held
    # The wrist carries the gripper (0.6 kg) and the cube it holds (0.2 kg).
    wrist = np.linalg.norm(held["wrist"]["force_N"])
    assert wrist == pytest.approx(0.8 * 9.81, rel=0.05), held
    assert held["wrist"]["frame"] == f"{prefix}ft_frame"
    assert touch_summary(held)["wrist_force_N"] == pytest.approx(wrist, abs=1e-3)
    # Open: the cube falls to the table, and the pads touch nothing.
    d.ctrl[:] = -0.04
    for _ in range(1500):
        mujoco.mj_step(m, d)
    released = mujoco_touch_state(s)
    assert [p["in_contact"] for p in released["pads"]] == [False, False], released
    assert np.linalg.norm(released["wrist"]["force_N"]) == pytest.approx(
        0.6 * 9.81, rel=0.05
    )


# ---- the servers as main() builds them: the flag, the meta, the observations ---------------------

#: The summary of ``sim(GEOMS, [Contact(0, 5)], SENSORS, SENSORDATA)`` under a 6 N stand-in force.
SUMMARY = {
    "pads": [
        {"pad": "finger1", "in_contact": True, "normal_N": 6.0},
        {"pad": "finger2", "in_contact": False, "normal_N": 0.0},
    ],
    "wrist_force_N": round(math.hypot(0.5, 1.5, 7.0), 3),
}


def served(module, facade_cls, monkeypatch, argv):
    """The facade ``module.main()`` builds from ``argv`` and would serve: every line of main runs
    but the GPU pin and the serving itself, which hands the facade back instead."""
    got = []
    monkeypatch.setattr(sys, "argv", ["env_server", *argv])
    monkeypatch.setattr(module, "pin_egl", lambda device: None)
    monkeypatch.setattr(facade_cls, "serve", lambda self, **kwargs: got.append(self))
    monkeypatch.setattr(facade_cls, "close", lambda self: None)
    # The stand-in sims have no MuJoCo data: one contact, pressing with 6 N.
    monkeypatch.setattr(
        "pi_embodied_services.utils.touch._mujoco_force",
        lambda sim: forces([[6.0, 0.6, 0.8, 0, 0, 0]]),
    )
    module.main()
    assert len(got) == 1
    return got[0]


@pytest.mark.parametrize("touch", [True, False])
def test_libero_main_passes_touch_to_the_facade_its_meta_and_its_state(
    touch, monkeypatch
):
    made = []

    def make_env(task, seed, **kwargs):
        made.append((task, seed, kwargs))
        arm = TouchArm()
        arm.process = "the simulator's process"
        return arm

    watched = []
    monkeypatch.setattr(libero, "make_env", make_env)
    monkeypatch.setattr(libero, "end_with_worker", lambda *a: watched.append(a))
    f = served(
        libero,
        libero.LiberoEnvFacade,
        monkeypatch,
        ["--suite", "libero_10", "--task", "3", "--seed", "2"]
        + (["--touch"] if touch else []),
    )
    assert [(m[0], m[1]) for m in made] == [(3, 2)]
    # The server ends when the simulator's process dies, and close() is no death (utils/worker_watch.py).
    [(process, closing)] = watched
    assert process == "the simulator's process" and closing() is False
    f._closing = True
    assert closing() is True
    assert f._has("tactile") is touch
    meta = f._rpc["env.get_env_meta"]()
    assert meta["touch"] is touch and meta["task"] == 3
    f._rpc["env.reset"]()
    state = f._rpc["env.get_state"]()
    observation = f._rpc["env.get_observation"]()
    if touch:
        assert state["touch"] == SUMMARY and observation["touch"] == SUMMARY
        assert f._rpc["env.touch_state"]()["wrist"]["force_N"] == [0.5, -1.5, 7.0]
        # A program of the low tier reads the summary in get_state.
        out = f._rpc["code.run"](
            "RESULT = get_state()['touch']", timeout_s=30, tier="low"
        )
        assert out["status"] == "ran" and out["result"] == SUMMARY, out
    else:
        assert "touch" not in state and "touch" not in observation
        assert f._env.touch_calls == []
        with pytest.raises(ValueError, match="start it with --touch"):
            f._rpc["env.touch_state"]()


class Scene:
    """robosuite's env in miniature, for the facade's own constructor, reset, step and packing:
    one Panda's observations, a sim that renders black frames and holds the touch stand-in."""

    action_dim = 7

    def __init__(self, env_name, kwargs):
        self.made = (env_name, kwargs)
        self.sim = sim(GEOMS, [Contact(0, 5)], SENSORS, SENSORDATA)
        self.sim.render = lambda camera_name, width, height, depth=False: np.zeros(
            (height, width, 3), np.uint8
        )
        self.table_offset = np.array([0.0, 0.0, 0.8])
        self.table_full_size = (0.8, 0.8, 0.05)
        self.stepped = 0

    def reset(self):
        self.stepped = 0

    def step(self, action):
        self.stepped += 1

    def reward(self, action):
        return 0.0

    def _check_success(self):
        return False

    def _get_observations(self):
        return {
            "robot0_eef_pos": [0.0, 0.0, 1.0],
            "robot0_eef_quat": [0.0, 0.0, 0.0, 1.0],
            "robot0_joint_pos": [0.0] * 7,
            "robot0_gripper_qpos": [0.04, -0.04],
        }


def stand_in_robosuite(monkeypatch):
    """A ``robosuite`` module whose ``make`` builds a `Scene`; the scenes it built."""
    scenes = []

    def make(env_name, **kwargs):
        scenes.append(Scene(env_name, kwargs))
        return scenes[-1]

    monkeypatch.setitem(sys.modules, "robosuite", SimpleNamespace(make=make))
    monkeypatch.setitem(
        sys.modules,
        "robosuite.controllers",
        SimpleNamespace(load_composite_controller_config=lambda **k: {}),
    )
    return scenes


@pytest.mark.parametrize("touch", [True, False])
def test_robosuite_main_passes_touch_to_the_facade_its_meta_and_every_observation(
    touch, monkeypatch
):
    scenes = stand_in_robosuite(monkeypatch)
    f = served(
        robosuite,
        robosuite.RobosuiteEnvFacade,
        monkeypatch,
        ["--task", "Lift", "--seed", "4", "--camera-size", "8"]
        + (["--touch"] if touch else []),
    )
    assert len(scenes) == 1 and scenes[0].made[0] == "Lift"
    assert f._has("tactile") is touch
    meta = f._rpc["env.get_env_meta"]()
    assert meta["touch"] is touch and meta["seed"] == 4
    # Every observation the server packs, and both state reads.
    reset_obs, _ = f._rpc["env.reset"]()
    step_obs = f._rpc["env.step"]([0.0] * 7)[0]
    run = f._rpc["code.run"](
        "RESULT = get_state().get('touch')", timeout_s=30, tier="low"
    )
    assert run["status"] == "ran", run
    carried = [
        reset_obs,
        step_obs,
        run["obs"],
        f._rpc["env.state"](),
        f._rpc["env.get_state"](),
    ]
    assert reset_obs["agentview"].shape == (8, 8, 3) and step_obs["env_steps"] == 1
    if touch:
        assert [o["touch"] for o in carried] == [SUMMARY] * 5
        assert run["result"] == SUMMARY
        assert f._rpc["env.touch_state"]()["wrist"]["force_N"] == [0.5, -1.5, 7.0]
    else:
        assert ["touch" in o for o in carried] == [False] * 5
        assert run["result"] is None
        with pytest.raises(ValueError, match="start it with --touch"):
            f._rpc["env.touch_state"]()
    # The robot's state alone stays as robosuite gives it.
    assert "touch" not in f._rpc["env.raw_obs"]()


# ---- real robosuite (uv run --python 3.11 --with robosuite==1.5.1 --with mujoco==3.3.0) ----------


def test_a_real_robosuite_lift_carries_touch_from_reset_to_a_grasp():
    """The facade over robosuite itself: the names of a real Panda, the reading at rest that the
    prompts quote, and a grasp of Lift's cube in every observation that packs it."""
    pytest.importorskip("robosuite")
    f = robosuite.RobosuiteEnvFacade(task="Lift", seed=0, camera_size=64, touch=True)
    try:
        assert f.get_env_meta()["touch"] is True and f._has("tactile")
        obs, _ = f.reset()
        free = obs["touch"]
        assert [p["in_contact"] for p in free["pads"]] == [False, False], free
        # Not tared: the gripper's own weight. The prompts say about 5 N at rest.
        assert 4.0 <= free["wrist_force_N"] <= 5.5, free
        at_rest = f.touch_state()
        assert [p["geom"] for p in at_rest["pads"]] == [
            "gripper0_right_finger1_pad_collision",
            "gripper0_right_finger2_pad_collision",
        ]
        assert at_rest["wrist"]["frame"] == "gripper0_right_ft_frame"
        # robosuite's own reading of the same sensor.
        assert np.linalg.norm(f._env.robots[0].ee_force["right"]) == pytest.approx(
            free["wrist_force_N"], abs=0.05
        )
        cube = f.ground_truth_poses()["poses"]["cube"]["pos"]
        above = f.move_to([cube[0], cube[1], cube[2] + 0.10])
        assert above["info"]["ok"], above["info"]
        assert [p["in_contact"] for p in above["obs"]["touch"]["pads"]] == [False] * 2
        assert f.move_to([cube[0], cube[1], cube[2] + 0.005])["info"]["ok"]
        held = f.set_gripper(True)["obs"]["touch"]
        for pad in held["pads"]:
            assert pad["in_contact"] and pad["normal_N"] > 5.0, held
        assert [p["touching"] for p in f.touch_state_privileged()["pads"]] == [
            ["cube_g0"],
            ["cube_g0"],
        ]
        lifted = f.move_to([cube[0], cube[1], cube[2] + 0.15])["obs"]
        assert lifted["success"] and all(
            p["in_contact"] for p in lifted["touch"]["pads"]
        )
        # The wrist now carries the cube too.
        assert lifted["touch"]["wrist_force_N"] > free["wrist_force_N"] + 0.2, lifted
        stepped = f.step([0.0] * 6 + [1.0])[0]["touch"]
        assert stepped == f.state()["touch"] == f.get_state()["touch"]
        assert all(p["in_contact"] for p in stepped["pads"])
    finally:
        f.close()
    # Without the flag the same server says so and packs nothing.
    g = robosuite.RobosuiteEnvFacade(task="Lift", seed=0, camera_size=64)
    try:
        assert g.get_env_meta()["touch"] is False and not g._has("tactile")
        assert "touch" not in g.reset()[0] and "touch" not in g.get_state()
        with pytest.raises(ValueError, match="start it with --touch"):
            g.touch_state()
    finally:
        g.close()
