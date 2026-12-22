"""The GUI bridge can be checked without a window, simulator extras or hardware."""

import base64
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from pi_embodied_services.robots.gym_bridge.manipulation.camera import Camera
from pi_embodied_services.robots.gym_bridge.manipulation.control import Controller
from pi_embodied_services.robots.gym_bridge.manipulation.drivers import Driver
from pi_embodied_services.robots.gym_bridge.manipulation.env_server import (
    ManipulationFacade,
)
from pi_embodied_services.robots.gym_bridge.manipulation.feedback import pressures
from pi_embodied_services.robots.gym_bridge.manipulation.runtime import (
    DRIVERS,
    PROFILES,
)


class Robot(Driver):
    def _open(self, seed):
        self.positions = {side: np.zeros(3) for side in self.sides}
        self.values = np.zeros(3)

    def position(self, side):
        return self.positions[side]

    def q(self, side):
        return self.values

    def ranges(self, side):
        return np.tile([-1.0, 1.0], (3, 1))

    def gap(self, side):
        return 1.0

    def tick(self, goals, step):
        for side, target in goals.items():
            self.positions[side] = target.xyz.copy()
            if target.angles is not None:
                self.values = target.angles.copy()


@pytest.fixture()
def controller(monkeypatch):
    camera = Camera.__new__(Camera)
    camera.width = camera.height = 6
    camera.fx = 6
    camera.radius = 1.0
    camera.pos = np.array([0.0, 0.0, 1.0])
    camera.forward = np.array([0.0, 0.0, -1.0])
    camera.up = np.array([0.0, 1.0, 0.0])
    camera.right = np.array([1.0, 0.0, 0.0])
    camera.depth = np.ones((6, 6), dtype=np.float32)
    monkeypatch.setattr(Camera, "__init__", lambda self, drv: None)
    instance = Controller(Robot({"task": "unit-test"}, 2))
    instance.camera = camera
    return instance


@pytest.mark.parametrize("reward", [0, 4])
def test_guided_vision_refuses_success_at_reset(monkeypatch, reward):
    closed = []
    physics = SimpleNamespace(
        model=SimpleNamespace(ptr="model"), data=SimpleNamespace(ptr="data")
    )
    env = SimpleNamespace(
        unwrapped=SimpleNamespace(
            get_reward=lambda: reward, max_reward=4, _physics=physics
        ),
        reset=lambda seed: ({"agent_pos": np.zeros(14)}, {}),
        close=lambda: closed.append(True),
    )
    monkeypatch.setitem(sys.modules, "gym_guided_vision", SimpleNamespace())
    monkeypatch.setitem(
        sys.modules, "gymnasium", SimpleNamespace(make=lambda *a, **kw: env)
    )
    driver = DRIVERS["guided"]
    if reward == 4:
        with pytest.raises(RuntimeError, match="success at reset"):
            driver(PROFILES["av-hook"], 2)
        assert closed == [True]
    else:
        d = driver(PROFILES["av-hook"], 2)
        assert d.model == "model" and d.data == "data" and not closed
        d.close()


def test_profile_coverage():
    assert set(DRIVERS) == {value["driver"] for value in PROFILES.values()}
    identities = {(value["slug"], value["task"]) for value in PROFILES.values()}
    assert len(identities) == len(PROFILES)


def test_depth_and_strokes_use_matching_camera(controller):
    camera = controller.camera
    camera.depth[3, 3] = 0.9
    assert np.frombuffer(base64.b64decode(camera.cloud()), dtype="<u2").tolist() == [
        1000,
        1000,
        1000,
        900,
    ]
    controller.dispatch(
        {"type": "line", "start": [0.5, 0.5], "end": [0.7, 0.4], "lift": 30}
    )
    first, last = controller.latest
    np.testing.assert_allclose(first["arms"]["arm"], [0.0, 0.0, 0.13], atol=1e-6)
    np.testing.assert_allclose(last["arms"]["arm"], [0.18, 0.09, 0.13], atol=1e-6)
    camera.depth[0, 0] = np.nan
    with pytest.raises(ValueError, match="No surface"):
        controller.dispatch({"type": "pixel", "uv": [0, 0]})


@pytest.mark.parametrize(
    "action",
    [
        {"type": "units", "steps": [{"arm": "MV_FWD"}, {"arm": "RELEASE"}]},
        {"type": "units", "steps": [{"arm": "STILL"}]},
        {"type": "jog", "arm": "right", "mm": [1, 2, 3]},
        {"type": "jog", "mm": [10, False, 0]},
        {"type": "jog", "mm": [10, 0, float("nan")]},
        {"type": "waypoint", "xyz": [0.5, 0.1, 0.25], "opening": 0.9},
        {"type": "waypoint", "xyz": [4, 0, 0]},
        {"type": "waypoint", "xyz": [4, 0, 0], "settle": True},
        {"type": "waypoint", "xyz": [0, 0.1, 0], "settle": 1},
        {"type": "waypoint", "xyz": [0, 0.1, 0], "settle": True, "deg": [1, 0, 0]},
        {"type": "jog", "mm": [1, 0, 0], "settle": True},
        {"type": "line", "start": [0.5, 0.5], "end": [0.7, 0.7], "deg": [0, 0, 2]},
        {"type": "line", "start": [0.5, 0.5], "end": [0.7, 1.2]},
        {"type": "skill", "name": "pick", "object": "missing"},
        {"type": "joints", "radians": [0.3, 0.2, 0.1]},
        {"type": "grip", "opening": 0},
    ],
)
def test_invalid_inputs_rejected_before_motion(controller, action):
    controller.driver.grips = False
    with pytest.raises(ValueError):
        controller.dispatch(action)
    assert controller.driver.steps == 0
    assert controller.driver.openings["arm"] == 1.0


def test_point_control_keeps_one_goal_and_counts_native_steps(controller):
    action = {"type": "waypoint", "xyz": [0.23, 0.0, 0.0]}
    controller.dispatch(dict(action, settle=True))
    xs = [sample["arms"]["arm"][0] for sample in controller.latest]
    assert xs == pytest.approx([0.06, 0.12, 0.18, 0.23])
    assert controller.driver.steps == controller.latest[-1]["step"] == 8
    assert controller.caption == "Position error 0.0 mm"
    # Older recordings were single controller commands.
    controller.dispatch({"type": "waypoint", "xyz": [0.0, 0.0, 0.0]})
    assert len(controller.latest) == 1


@pytest.mark.parametrize("terminal", [False, True])
def test_waypoint_stops_at_obstacle_or_episode_end(controller, monkeypatch, terminal):
    d = controller.driver

    def block(_targets, _step):
        d.ended = terminal

    monkeypatch.setattr(d, "tick", block)
    controller.dispatch({"type": "waypoint", "xyz": [0.2, 0, 0], "settle": True})
    assert d.steps == (1 if terminal else 2 * d.budget)
    assert controller.caption == "Position error 200.0 mm"


def test_no_mutation_if_ik_fails(controller, monkeypatch):
    def fail(targets):
        raise ValueError("No solution")

    monkeypatch.setattr(controller.driver, "prepare", fail)
    with pytest.raises(ValueError, match="No solution"):
        controller.dispatch({"type": "waypoint", "xyz": [0.25, 0, 0.1], "opening": 0})
    assert controller.driver.openings["arm"] == 1.0
    assert controller.driver.steps == 0


def test_joint_limits_and_terminal(controller):
    controller.driver.joints = True
    with pytest.raises(ValueError, match="limit"):
        controller.dispatch({"type": "joints", "radians": [1.5, 0.2, 0.1]})
    controller.dispatch({"type": "joints", "radians": [0.5, -0.2, 0.1]})
    np.testing.assert_allclose(controller.driver.q("arm"), [0.5, -0.2, 0.1])
    controller.dispatch({"type": "end"})
    assert controller.driver.success is None
    with pytest.raises(ValueError, match="Episode over"):
        controller.dispatch({"type": "skill", "name": "descend"})


def test_synchronous_left_right(controller):
    class Pair(Robot):
        sides = ("left", "right")

    controller.driver = Pair({"task": "both"}, 2)
    controller.dispatch(
        {
            "type": "units",
            "steps": [
                {"left": "MV_FWD", "right": "MV_RIGHT"},
                {"left": "STILL", "right": "MV_UP"},
            ],
            "mm": 15,
        }
    )
    assert len(controller.latest) == 2
    np.testing.assert_allclose(controller.driver.position("left"), [0.015, 0.0, 0.0])
    np.testing.assert_allclose(
        controller.driver.position("right"), [0.0, -0.015, 0.015]
    )


@pytest.fixture()
def rpc(controller, monkeypatch):
    service = ManipulationFacade("panda", 2)
    service.controller = controller
    service.version = 0
    monkeypatch.setattr(
        controller, "observe", lambda *args: {"step": controller.driver.steps}
    )
    return service


def test_rpc_no_replay(rpc):
    assert rpc.get_env_meta()["seed"] == 2
    assert rpc.observe()["version"] == 0
    action = {"type": "jog", "mm": [10, 0, 0]}
    first = rpc.step(action, 0)
    with pytest.raises(ValueError, match="changed"):
        rpc.step(action, 0)
    assert first == rpc.observe()
    assert first["version"] == 1
    np.testing.assert_allclose(rpc.controller.driver.position("arm"), [0.01, 0, 0])
    with pytest.raises(ValueError, match="changed"):
        rpc.observe(version=0, sensor="head")
    with pytest.raises(ValueError, match="seed"):
        rpc.reset(3)


def test_native_video_follows_ticks_and_expires_at_next_action(rpc, monkeypatch):
    driver = rpc.controller.driver
    monkeypatch.setattr(
        rpc.controller.camera,
        "render_rgb",
        lambda: np.full((6, 6, 3), driver.steps, dtype=np.uint8),
    )
    action = {"type": "jog", "mm": [10, 0, 0]}
    before = rpc.observe()
    after = rpc.step(action, before["version"], record=True)
    frames = rpc.video_frames(after["version"], 0)
    assert len(frames) == after["frame"]["step"]
    assert [int(f[0, 0, 0]) for f in frames] == list(range(1, len(frames) + 1))
    assert driver.after_step is None
    assert rpc.video_frames(after["version"], len(frames)) == []
    with pytest.raises(ValueError, match="offset"):
        rpc.video_frames(after["version"], -1)
    following = rpc.step(action, after["version"])
    assert not rpc.video_frames(following["version"], 0)
    with pytest.raises(ValueError, match="revision"):
        rpc.video_frames(after["version"], 0)


def test_stop_during_queue_invalidates_frame(rpc, monkeypatch):
    driver = rpc.controller.driver
    monkeypatch.setattr(driver, "stop_requested", lambda: driver.steps > 0)
    with pytest.raises(ValueError, match="cancelled"):
        rpc.chunk_step([{"arm": "MV_FWD"}, {"arm": "MV_UP"}], 0)
    assert rpc.observe() == {"version": 1, "frame": {"step": 1}}
    np.testing.assert_allclose(driver.position("arm"), [0.02, 0.0, 0.0])
    with pytest.raises(ValueError, match="changed"):
        rpc.step({"type": "jog", "mm": [10, 0, 0]}, 0)
    with pytest.raises(ValueError, match="cancelled"):
        rpc.step({"type": "grip", "opening": 0}, 1)
    assert rpc.version == 1
    assert driver.openings["arm"] == 1.0


@pytest.mark.parametrize("profile", sorted(PROFILES))
def test_manipulation_descriptor_matches_native_controls(profile):
    service = ManipulationFacade(profile, 2)
    description = service._rpc["env.describe"]()
    assert description["contract"] == {"version": 1, "missing": []}
    assert (
        service._rpc["code.api"]()["manifest_digest"] == description["manifest_digest"]
    )
    driver = PROFILES[profile]["driver"]
    assert ("joint" in description["action"]["motion"]) == (
        driver in {"so101", "act", "duo", "guided"}
    )
    assert ("left" in description["arms"]) == (driver in {"act", "duo", "guided"})
    assert (description["grippers"] == "none") == (profile in {"push", "slide"})
    assert description["cameras"][0] == "head"
    assert description["depth"] == "all"
    assert service.controller is None


def test_auxiliary_eyes_never_alter_native_camera(rpc, monkeypatch):
    rpc.profile = PROFILES["aloha"]
    camera = rpc.controller.camera
    camera.driver = rpc.controller.driver
    camera.driver.profile = rpc.profile
    monkeypatch.setattr(
        rpc.controller, "observe", lambda *_: {"aux": camera.wide_wrist}
    )
    assert rpc.observe(wide_wrist=True)["frame"] == {"aux": True, "wristFov": 65}
    assert not camera.wide_wrist
    assert rpc.observe()["frame"] == {"aux": False, "wristFov": 20}
    with pytest.raises(ValueError, match="no wrist"):
        rpc.observe(sensor="unavailable", wide_wrist=True)
    assert not camera.wide_wrist
    assert rpc.version == 0


def test_bullet_contacts_use_finger_frame_and_external_bodies():
    def contact(body, newtons):
        return (0, 3, body, 9, -1, [1.5, 2, 3.25], None, None, 0, newtons)

    pb = SimpleNamespace(
        getLinkState=lambda *_: ([1, 2, 3], [0, 0, 0, 1]),
        getMatrixFromQuaternion=lambda _: np.eye(3),
        getContactPoints=lambda bodyA, linkIndexA: (
            [contact(bodyA, 8.0), contact(7, 0.0), contact(7, 2.5), contact(7, 0.5)]
            if linkIndexA == 9
            else []
        ),
    )
    driver = SimpleNamespace(
        profile={"driver": "bullet"},
        uid=3,
        pb=pb,
        finger_bounds={key: (np.zeros(3), np.ones(3)) for key in (9, 10)},
    )
    left, right = pressures(driver, "arm")
    assert left == {
        "force": 3.0,
        "contacts": [
            {"u": 0.5, "v": 0.75, "force": 2.5},
            {"u": 0.5, "v": 0.75, "force": 0.5},
        ],
    }
    assert right == {"force": 0, "contacts": []}


def test_so101_excludes_the_palm_and_linkage(monkeypatch):
    def read_force(model, data, idx, wrench):
        wrench[0] = 1.0 + idx

    monkeypatch.setitem(
        sys.modules, "mujoco", SimpleNamespace(mj_contactForce=read_force)
    )
    geom_names = ["palm", "fixed_jaw_1", "moving_jaw_2", "cube", "forearm"]
    model = SimpleNamespace(
        body=lambda name: SimpleNamespace(id={"fixed": 0, "moving": 1}[name]),
        geom=lambda i: SimpleNamespace(name=geom_names[i]),
        geom_bodyid=[0, 0, 1, 2, 3],
        body_rootid=[0, 0, 2, 0],
        geom_size=np.ones((5, 3)),
    )
    pairs = [(0, 3), (1, 3), (3, 2), (1, 2), (4, 1)]
    data = SimpleNamespace(
        ncon=len(pairs),
        geom_xpos=np.zeros((5, 3)),
        geom_xmat=np.tile(np.eye(3).ravel(), (5, 1)),
        contact=[
            SimpleNamespace(geom1=a, geom2=b, frame=np.eye(3).ravel(), pos=np.zeros(3))
            for a, b in pairs
        ],
    )
    driver = SimpleNamespace(
        profile={"driver": "so101"},
        model=model,
        data=data,
        contact_bodies=(("fixed",), ("moving",)),
    )
    assert [pad["force"] for pad in pressures(driver, "arm")] == [2.0, 3.0]


def test_pick_refuses_goal_and_target_markers():
    from pi_embodied_services.robots.gym_bridge.manipulation.control import MARKER

    for name in ("goal", "goal:cube", "target", "object_target_0", "goal_site"):
        assert MARKER.search(name), name
    for name in ("cube", "object_0", "targeted_block", "bowl"):
        assert not MARKER.search(name), name
