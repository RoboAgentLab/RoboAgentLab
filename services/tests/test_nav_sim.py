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

"""The navigation robot (robots/nav_sim): AI2-THOR's ObjectNav and PointNav episodes and their env server, over a
stand-in controller (an empty 3 m room on AI2-THOR's 0.25 m grid)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("gymnasium")

from pi_embodied_services.components import manifest as manifests  # noqa: E402
from pi_embodied_services.robots.nav_sim import ai2thor_env as ae  # noqa: E402
from pi_embodied_services.robots.nav_sim import env_server as ns  # noqa: E402

SIZE = 3.0
OBJECTS = {"Television": (2.5, 2.5), "Mug": (0.5, 2.5), "Sofa": (1.5, 0.25)}
#: For the scene graph: heights above the floor, and what rests on what.
HEIGHTS = {"Television": 1.1, "Mug": 0.45}
PARENTS = {"Sofa": ["Floor|0"], "Mug": ["Sofa|1"]}


class Thor:
    """AI2-THOR's controller for an empty SIZE x SIZE room: the agent at height 0.9, its camera at 1.4."""

    made: list = []

    def __init__(self, **init):
        self.init, self.calls, self.stopped = init, [], False
        self.pos, self.yaw, self.horizon = {"x": 0.0, "y": 0.9, "z": 0.0}, 0.0, 0.0
        Thor.made.append(self)

    def _event(self, ok=True, ret=None, error=""):
        fwd = (math.sin(math.radians(self.yaw)), math.cos(math.radians(self.yaw)))
        objects, seen = [], {}
        for kind, (x, z) in OBJECTS.items():
            dx, dz = x - self.pos["x"], z - self.pos["z"]
            d = math.hypot(dx, dz)
            ahead = d == 0 or (dx * fwd[0] + dz * fwd[1]) / d >= math.cos(
                math.radians(45)
            )
            objects.append(
                {
                    "objectId": f"{kind}|1",
                    "objectType": kind,
                    "position": {"x": x, "y": HEIGHTS.get(kind, 0.5), "z": z},
                    "parentReceptacles": PARENTS.get(kind),
                    "visible": d <= self.init["visibilityDistance"] and ahead,
                }
            )
            # The simulator's masks, when asked for: an object within 45 degrees of the heading, smaller with
            # distance (600 pixels at 1 m); the floor always.
            if ahead:
                seen[f"{kind}|1"] = int(600 / max(d, 0.25) ** 2)
        h, w = self.init["height"], self.init["width"]
        masks = None
        if self.init.get("renderInstanceSegmentation"):
            objects.append(
                {
                    "objectId": "Floor|0",
                    "objectType": "Floor",
                    "position": {"x": 0.0, "y": 0.0, "z": 0.0},
                    "parentReceptacles": None,
                    "visible": True,
                }
            )
            seen["Floor|0"] = h * w // 3
            # A mask of something the metadata does not list (a wall): never an object.
            seen["Wall|9"] = 900
            masks = {}
            for oid, n in seen.items():
                mask = np.zeros(h * w, bool)
                mask[: min(n, h * w)] = True
                masks[oid] = mask.reshape(h, w)
        return SimpleNamespace(
            instance_masks=masks,
            metadata={
                "lastActionSuccess": ok,
                "errorMessage": error,
                "actionReturn": ret,
                "agent": {
                    "position": dict(self.pos),
                    "rotation": {"x": 0.0, "y": self.yaw, "z": 0.0},
                    "cameraHorizon": self.horizon,
                },
                "cameraPosition": {**self.pos, "y": 1.4},
                "objects": objects,
            },
            frame=np.full((h, w, 3), int(self.yaw) % 255, np.uint8),
            depth_frame=np.full((h, w), 2.0, np.float32),
        )

    def reset(self, scene):
        self.calls.append(("reset", {"scene": scene}))
        self.pos, self.yaw, self.horizon = {"x": 0.0, "y": 0.9, "z": 0.0}, 0.0, 0.0
        return self._event()

    def step(self, action, **kw):
        self.calls.append((action, kw))
        if action == "GetReachablePositions":
            n = int(SIZE / 0.25) + 1
            grid = [
                {"x": i * 0.25, "y": 0.9, "z": j * 0.25}
                for i in range(n)
                for j in range(n)
            ]
            return self._event(ret=grid)
        if action == "Teleport":
            self.pos, self.yaw = dict(kw["position"]), float(kw["rotation"]["y"])
            self.horizon = float(kw["horizon"])
            return self._event()
        if action == "MoveAhead":
            t = math.radians(self.yaw)
            x = self.pos["x"] + kw["moveMagnitude"] * math.sin(t)
            z = self.pos["z"] + kw["moveMagnitude"] * math.cos(t)
            if not (-1e-6 <= x <= SIZE + 1e-6 and -1e-6 <= z <= SIZE + 1e-6):
                return self._event(ok=False, error="blocked")
            self.pos = {"x": round(x, 6), "y": 0.9, "z": round(z, 6)}
            return self._event()
        if action in ("RotateLeft", "RotateRight"):
            sign = 1 if action == "RotateRight" else -1
            self.yaw = (self.yaw + sign * kw["degrees"]) % 360
            return self._event()
        if action in ("LookUp", "LookDown"):
            if self.init["agentMode"] == "locobot" and "degrees" in kw:
                return self._event(ok=False, error="Must have degrees == 0 for now.")
            step = kw.get("degrees", 30)
            new = self.horizon + (1 if action == "LookDown" else -1) * step
            if abs(new) > 30:
                return self._event(ok=False, error="tilt limit")
            self.horizon = new
            return self._event()
        if action == "GetShortestPath":
            if kw["objectType"] not in OBJECTS:
                return self._event(ok=False, error="no such object")
            x, z = OBJECTS[kw["objectType"]]
            return self._event(
                ret={"corners": [dict(kw["position"]), {"x": x, "y": 0.9, "z": z}]}
            )
        if action == "GetShortestPathToPoint":
            # The real action's arguments: `position` and `target`, nothing else.
            assert set(kw) == {"position", "target"}, kw
            return self._event(
                ret={"corners": [dict(kw["position"]), dict(kw["target"])]}
            )
        raise AssertionError(action)

    def stop(self):
        self.stopped = True


def nav(**kw) -> ae.AI2ThorNav:
    return ae.AI2ThorNav(controller=Thor, **kw)


def goto(env, x, z, yaw=0.0):
    """Put the stand-in agent somewhere (the episode's own path is not extended)."""
    c = env._controller
    c.pos, c.yaw = {"x": x, "y": 0.9, "z": z}, yaw
    env._event = c._event()


# ---- the episode ----


def test_an_episode_is_drawn_from_the_seed_and_told_in_words():
    a, b, c = nav(), nav(), nav()
    a.reset(seed=3), b.reset(seed=3), c.reset(seed=4)
    assert a.episode == b.episode and a.episode != c.episode
    ep = a.episode
    assert ep.target in ("Television", "Mug") and ep.goal is None
    assert ep.yaw % 30 == 0 and ae.path_length(ep.shortest) >= ae.MIN_PATH
    assert (
        a.instruction
        == f"Find a {ep.target} and stop with it in view, within 1 m of it."
    )
    # The start is the teleport: the agent stands there, level, facing the drawn heading.
    tp = [kw for name, kw in a._controller.calls if name == "Teleport"][-1]
    assert (
        tp["position"] == ep.start
        and tp["rotation"]["y"] == ep.yaw
        and tp["horizon"] == 0.0
    )
    # Seeds differ in the target too, among the challenge's types the scene has (never the Sofa).
    seen = set()
    for seed in range(12):
        e = nav()
        e.reset(seed=seed)
        seen.add(e.episode.target)
    assert seen == {"Television", "Mug"}


def test_the_controller_is_made_as_the_challenge_sets_it():
    env = nav()
    init = env._controller.init
    assert init["agentMode"] == "locobot" and init["gridSize"] == 0.25
    assert init["visibilityDistance"] == 1.0
    assert init["renderDepthImage"] is True and init["fieldOfView"] == 60.0
    # Off the grid, or a move follows an axis instead of the heading; no noise, or a seed does not replay.
    assert init["snapToGrid"] is False and init["applyActionNoise"] is False
    # The 5.0 build never answers an Initialize that names a turn step with the LoCoBot and depth.
    assert (init["width"], init["height"]) == (400, 300)
    assert "rotateStepDegrees" not in init
    # An iTHOR scene: the default agent, free of the 90 degree grid, placed standing.
    ithor = nav(scene="FloorPlan1", width=64, height=48)
    init = ithor._controller.init
    assert init["agentMode"] == "default" and init["snapToGrid"] is False
    assert init["fieldOfView"] == 90.0 and "applyActionNoise" not in init
    assert "rotateStepDegrees" not in init
    ithor.reset(seed=0)
    # iTHOR's agent tilts by the angle named; the LoCoBot refuses one and tilts its own 30 degrees.
    ithor.step(ae.DOWN)
    assert ithor._controller.calls[-1] == ("LookDown", {"degrees": 30})
    env.reset(seed=0)
    obs, _, _, _, info = env.step(ae.DOWN)
    assert env._controller.calls[-1] == ("LookDown", {})
    assert info["last_action_success"] is True and obs["horizon"].tolist() == [30.0]
    env.step(ae.RIGHT)
    assert env._controller.calls[-1] == ("RotateRight", {"degrees": 30})
    tp = [kw for name, kw in ithor._controller.calls if name == "Teleport"][-1]
    assert tp["standing"] is True
    env.reset(seed=0)
    assert (
        "standing" not in [kw for n, kw in env._controller.calls if n == "Teleport"][-1]
    )


def test_a_named_target_and_what_is_refused():
    env = nav(target=" Sofa ")
    env.reset(seed=0)
    assert env.episode.target == "Sofa"
    with pytest.raises(ValueError, match="has no Fridge; it has Mug, Sofa, Television"):
        nav(target="Fridge").reset(seed=0)
    with pytest.raises(ValueError, match="task must be one of objectnav, pointnav"):
        nav(task="vln")
    with pytest.raises(ValueError, match="max_steps must be 1 or more"):
        nav(max_steps=0)
    with pytest.raises(ValueError, match="no target type"):
        nav(task="pointnav", target="Mug")


def test_the_pose_is_relative_to_the_start_and_a_blocked_move_stays():
    env = nav(target="Television")
    obs, info = env.reset(seed=1)
    assert obs["rgb"].shape == (300, 400, 3) and obs["rgb"].dtype == np.uint8
    assert obs["pose"].tolist() == [0.0, 0.0, 0.0] and info == {
        "success": False,
        "last_action_success": True,
    }
    assert set(obs) == {"rgb", "pose", "horizon"}
    # Start in the far corner facing the wall, whatever the seed drew.
    env.episode.start, env.episode.yaw = {"x": 3.0, "y": 0.9, "z": 3.0}, 90.0
    goto(env, 3.0, 3.0, 90.0)
    env._path = [dict(env.episode.start)]
    obs, reward, term, trunc, info = env.step(ae.MOVE)
    assert info == {"success": False, "last_action_success": False, "collided": True}
    assert obs["pose"].tolist() == [0.0, 0.0, 0.0] and (reward, term, trunc) == (
        0.0,
        False,
        False,
    )
    assert len(env._path) == 1
    obs, *_ = env.step(ae.RIGHT)
    assert obs["pose"].tolist() == [0.0, 0.0, 30.0]
    for _ in range(2):
        obs, *_ = env.step(ae.RIGHT)
    # Facing -z in the world: a quarter turn right of the start heading (+x).
    obs, _, _, _, info = env.step(ae.MOVE)
    assert (
        np.allclose(obs["pose"], [0.25, 0.0, 90.0], atol=1e-5)
        and "collided" not in info
    )
    for _ in range(3):
        obs, *_ = env.step(ae.RIGHT)
    obs, *_ = env.step(ae.MOVE)
    assert np.allclose(obs["pose"], [0.25, -0.25, 180.0], atol=1e-5)
    # The tilt: down is positive, and a tilt past the limit fails without ending anything.
    obs, _, _, _, info = env.step(ae.DOWN)
    assert obs["horizon"].tolist() == [30.0] and info["last_action_success"]
    obs, _, _, _, info = env.step(ae.DOWN)
    assert obs["horizon"].tolist() == [30.0] and not info["last_action_success"]
    assert "collided" not in info
    obs, *_ = env.step(ae.UP)
    assert obs["horizon"].tolist() == [0.0]
    assert ae.wrap(180) == 180 and ae.wrap(-180) == 180 and ae.wrap(190) == -170


def test_stop_is_judged_where_the_agent_stands_and_gives_spl():
    env = nav(target="Television")
    env.reset(seed=0)
    env.episode.start, env.episode.yaw = {"x": 2.5, "y": 0.9, "z": 0.5}, 0.0
    env.episode.shortest = [dict(env.episode.start), {"x": 2.5, "y": 0.9, "z": 2.5}]
    goto(env, 2.5, 0.5)
    env._path = [dict(env.episode.start)]
    # A detour: turn around, one step back, turn again, then seven steps to 0.75 m from the target.
    for a in [ae.RIGHT] * 6 + [ae.MOVE] + [ae.RIGHT] * 6 + [ae.MOVE] * 6:
        obs, _, term, trunc, info = env.step(a)
        assert not term and not trunc and info["success"] is False and "spl" not in info
    assert env.metrics() == {
        "success": False,
        "spl": 0.0,
        "path_length": 1.75,
        "shortest_path_length": 2.0,
        "distance_to_goal": 0.75,
    }
    obs, _, term, trunc, info = env.step(ae.STOP)
    assert term and not trunc and info["success"] is True
    # The path taken is no shorter than the shortest here: SPL is 1; a longer one lowers it.
    assert info["spl"] == 1.0 and info["path_length"] == 1.75
    assert env.metrics()["success"] is True
    with pytest.raises(RuntimeError, match="the episode is over"):
        env.step(ae.MOVE)
    env._path = env._path + [dict(env._path[-2]), dict(env._path[-1])] * 3
    assert env.metrics()["spl"] == round(2.0 / 3.25, 4)

    # Stopped too far, or with the target behind: a failure, SPL 0.
    for x, z, yaw in [(2.5, 1.0, 0.0), (2.5, 2.0, 180.0)]:
        env.reset(seed=0)
        goto(env, x, z, yaw)
        _, _, term, _, info = env.step(ae.STOP)
        assert term and info["success"] is False and info["spl"] == 0.0
        assert info["distance_to_goal"] == round(2.5 - z, 3)
    with pytest.raises(ValueError, match="an action is 0 to 5, not 6"):
        (env.reset(seed=0), env.step(6))


def test_the_episode_is_truncated_at_its_step_limit():
    env = nav(max_steps=3)
    env.reset(seed=0)
    out = [env.step(ae.LEFT) for _ in range(3)]
    assert [(t, tr) for _, _, t, tr, _ in out] == [
        (False, False),
        (False, False),
        (False, True),
    ]
    info = out[-1][4]
    assert (
        info["success"] is False and info["spl"] == 0.0 and info["path_length"] == 0.0
    )
    assert env.spec.max_episode_steps == 3


def test_pointnav_gives_the_goal_as_distance_and_bearing():
    env = nav(task="pointnav")
    obs, _ = env.reset(seed=5)
    ep = env.episode
    assert ep.target == "" and ep.goal is not None and "pointgoal" in obs
    assert "pointgoal" in env.instruction and "0.2 m" in env.instruction
    assert env._controller.init["visibilityDistance"] == 1.5
    env.episode.start, env.episode.yaw = {"x": 1.0, "y": 0.9, "z": 1.0}, 0.0
    env.episode.goal = {"x": 2.0, "y": 0.9, "z": 2.0}
    env.episode.shortest = [dict(env.episode.start), dict(env.episode.goal)]
    goto(env, 1.0, 1.0)
    env._path = [dict(env.episode.start)]
    obs, *_ = env.step(ae.LEFT)
    # The goal is ahead to the right: 45 degrees from +z, 75 after turning 30 left.
    assert np.allclose(obs["pointgoal"], [math.sqrt(2), 75.0], atol=1e-4)
    goto(env, 2.0, 1.75)
    assert env.metrics()["distance_to_goal"] == 0.25
    _, _, term, _, info = env.step(ae.STOP)
    assert term and info["success"] is False
    env.reset(seed=5)
    env.episode.goal = {"x": 2.0, "y": 0.9, "z": 2.0}
    goto(env, 2.0, 1.875)
    assert env.step(ae.STOP)[4]["success"] is True


def test_a_scene_without_a_start_or_without_targets_is_refused(monkeypatch):
    monkeypatch.setattr(ae, "MIN_PATH", 99.0)
    with pytest.raises(
        RuntimeError,
        match="no start with a path of at least 99 m to an object of type Mug in 200",
    ):
        nav(target="Mug").reset(seed=0)
    with pytest.raises(RuntimeError, match="to a goal point"):
        nav(task="pointnav").reset(seed=0)
    monkeypatch.setattr(ae, "OBJECTNAV_TARGETS", ("Apple",))
    with pytest.raises(
        ValueError,
        match="none of the ObjectNav target types; name one it has: Mug, Sofa",
    ):
        nav().reset(seed=0)


def test_a_depth_pixel_becomes_a_point_of_the_episode_frame():
    env = nav(width=64, height=48)
    env.reset(seed=0)
    env.episode.start, env.episode.yaw = {"x": 1.0, "y": 0.9, "z": 1.0}, 90.0
    goto(env, 1.5, 1.0, 90.0)
    k, pose = env.camera_intrinsics(), env.camera_pose()
    f = 24 / math.tan(math.radians(30))
    assert np.allclose(k, [[f, 0, 32], [0, f, 24], [0, 0, 1]])
    centre = pose @ np.array([0.0, 0.0, 2.0, 1.0])
    # 0.5 m ahead of the start, the camera 0.5 m above the agent's own height: 2 m further along the view.
    assert np.allclose(centre, [0.0, 2.5, 0.5, 1.0], atol=1e-9)
    assert np.allclose(np.linalg.det(pose[:3, :3]), 1.0)
    # A pixel right of and below the centre: to the right and lower.
    p = pose @ np.array([1.0, 1.0, 2.0, 1.0])
    assert np.allclose(p, [1.0, 2.5, -0.5, 1.0], atol=1e-9)
    # Turned 90 right and tilted 30 down: the view points right and down.
    goto(env, 1.5, 1.0, 180.0)
    env._controller.horizon = 30.0
    env._event = env._controller._event()
    view = env.camera_pose()[:3, 2]
    assert np.allclose(view, [math.cos(math.radians(30)), 0.0, -0.5], atol=1e-9)
    assert env.depth.shape == (48, 64) and env.depth.dtype == np.float32


# ---- the env server ----


def facade(**kw) -> ns.NavSimFacade:
    return ns.NavSimFacade(controller=Thor, **kw)


def place(f, x, z, yaw=0.0):
    env = f._env
    env.episode.start, env.episode.yaw = {"x": x, "y": 0.9, "z": z}, yaw
    goto(env, x, z, yaw)
    env._path = [dict(env.episode.start)]


def test_the_meta_tells_the_episode_and_the_server_matches_its_manifest():
    f = facade(target="Television", seed=2, width=64, height=48)
    meta = f.get_env_meta()
    assert meta["task"] == "objectnav" and meta["scene"] == "FloorPlan_Train1_1"
    assert (meta["target"], meta["seed"], meta["backend"], meta["env"]) == (
        "Television",
        2,
        "ai2thor",
        "ai2thor",
    )
    assert (
        meta["instruction"]
        == "Find a Television and stop with it in view, within 1 m of it."
    )
    assert meta["embodiment"] == "mobile_base" and meta["cameras"] == ["rgb"]
    assert meta["state_keys"] == ["pose", "horizon"] and meta["env_max_steps"] == 500
    assert meta["max_steps"] is None and meta["success_rule"] == "info:success"
    assert meta["success_doc"].startswith(
        "calling `stop_here` with a Television in view, within 1 m of it. `stop_here` ends the episode"
    )
    assert (
        "0 MoveAhead: 0.25 m forward" in meta["action_doc"]
        and "Discrete 6" in meta["action_doc"]
    )
    assert (meta["step_m"], meta["turn_deg"], meta["look_deg"], meta["fov_deg"]) == (
        0.25,
        30,
        30,
        60.0,
    )
    assert meta["action_space"]["n"] == 6 and meta["policy_task"] == ""
    assert f.get_task_language() == meta["instruction"]
    # A drawn target is the episode's, and the instruction names it.
    g = facade(seed=3)
    drawn = g.get_env_meta()
    assert (
        drawn["target"] == g._env.episode.target
        and drawn["target"] in drawn["instruction"]
    )
    point = facade(task="pointnav").get_env_meta()
    assert point["target"] == "" and point["state_keys"] == [
        "pose",
        "horizon",
        "pointgoal",
    ]
    assert "within 0.2 m of the goal point" in point["success_doc"]

    f._manifest_ready()
    d = f._rpc["env.describe"]()
    assert (d["robot"], d["kind"], d["base"]) == ("nav_sim", "mobile_base", "planar")
    assert d["contract"]["missing"] == []
    low = set(f._rpc["code.api"]("low")["available"])
    assert {
        "move_ahead",
        "turn",
        "tilt_camera",
        "stop_here",
        "state",
        "render_camera",
        "get_camera_meta",
    } <= low
    assert not {"step", "chunk_step"} & low
    assert {"step", "chunk_step"} <= set(f._rpc["code.api"]("raw")["available"])
    manifests.self_check(f, manifests.load_manifest("nav_sim"), lambda _c: False)
    with pytest.raises(ValueError, match="--backend must be one of ai2thor"):
        facade(backend="habitat")
    f.close()
    assert f._env._controller.stopped


def test_a_named_gpu_is_ai2thors_device():
    Thor.made.clear()
    facade(gpu=3)
    assert Thor.made[-1].init["gpu_device"] == 3
    facade()
    assert "gpu_device" not in Thor.made[-1].init


def test_move_ahead_turn_and_look_run_the_discrete_actions():
    f = facade(target="Television", width=64, height=48)
    place(f, 1.0, 1.0)
    packet, rewards, term, trunc, out = f.move_ahead(1.0)
    assert out == {
        "executed": 4,
        "info": {"success": False, "last_action_success": True},
    }
    assert rewards == [0.0] * 4 and (term, trunc) == (False, False)
    assert packet["state"]["pose"] == [0.0, 1.0, 0.0] and packet["env_steps"] == 4
    assert (
        packet["images"]["rgb"].shape == (48, 64, 3) and packet["success_known"] is True
    )
    # The wall is 1 m ahead: four steps go, the fifth is blocked and the rest do not run.
    _, rewards, _, _, out = f.move_ahead(2.5)
    assert (
        out["executed"] == 5
        and out["stopped"] == "collided"
        and out["info"]["collided"] is True
    )
    assert f.state()["state"]["pose"] == [0.0, 2.0, 0.0]
    assert f.move_ahead()[4]["executed"] == 1
    packet, _, _, _, out = f.turn("right", 90)
    assert out["executed"] == 3 and packet["state"]["pose"] == [0.0, 2.0, 90.0]
    assert f.turn("left")[0]["state"]["pose"] == [0.0, 2.0, 60.0]
    assert f.turn("left", 180)[4]["executed"] == 6
    packet, _, _, _, out = f.tilt_camera("down")
    assert packet["state"]["horizon"] == [30.0] and out["executed"] == 1
    assert f.tilt_camera("down")[4]["info"]["last_action_success"] is False
    assert f.tilt_camera("up")[0]["state"]["horizon"] == [0.0]
    steps = f.state()["env_steps"]
    for call, why in [
        (lambda: f.move_ahead(0.3), "distance is a multiple of 0.25, not 0.3"),
        (lambda: f.move_ahead(0), "distance is a multiple of 0.25, not 0"),
        (lambda: f.move_ahead(-0.25), "distance is a multiple of 0.25"),
        (lambda: f.move_ahead(5.25), "distance is at most 5, not 5.25"),
        (lambda: f.move_ahead("1"), "distance is a number"),
        (lambda: f.move_ahead(True), "distance is a number"),
        (lambda: f.move_ahead(float("nan")), "distance is a multiple"),
        (lambda: f.turn("back"), "direction is left or right, not 'back'"),
        (lambda: f.turn("left", 45), "degrees is a multiple of 30, not 45"),
        (lambda: f.turn("left", 210), "degrees is at most 180, not 210"),
        (lambda: f.tilt_camera("left"), "direction is up or down, not 'left'"),
    ]:
        with pytest.raises(ValueError, match=why):
            call()
    assert f.state()["env_steps"] == steps
    assert f.move_ahead(5.0)[4]["stopped"] == "collided"


def test_stop_ends_the_episode_with_the_simulators_verdict():
    f = facade(target="Television", width=64, height=48)
    place(f, 2.5, 1.5)
    f._env.episode.shortest = [
        dict(f._env.episode.start),
        {"x": 2.5, "y": 0.9, "z": 2.5},
    ]
    assert f.nav_metrics() == {
        "success": False,
        "spl": 0.0,
        "path_length": 0.0,
        "shortest_path_length": 1.0,
        "distance_to_goal": 1.0,
    }
    f.move_ahead(0.5)
    assert f.verdict()["success"] is False and f.verdict()["known"] is True
    packet, _, term, trunc, out = f.stop_episode()
    assert (
        term and not trunc and out["stopped"] == "terminated" and out["executed"] == 1
    )
    assert packet["success"] is True and packet["ended"] == "terminated"
    assert out["info"]["spl"] == 1.0 and out["info"]["distance_to_goal"] == 0.5
    assert f.verdict() == {
        "success": True,
        "source": "simulator",
        "rule": "info:success",
        "known": True,
        "return": 0.0,
    }
    assert f.nav_metrics()["success"] is True and f.nav_metrics()["spl"] == 1.0
    for call in (
        f.move_ahead,
        lambda: f.turn("left"),
        lambda: f.tilt_camera("up"),
        f.stop_episode,
    ):
        with pytest.raises(
            ValueError, match=r"the episode is over \(terminated\): call finish"
        ):
            call()
    # A reset starts the same episode again; stopping at once fails.
    packet, info = f.reset()
    assert packet["success"] is False and packet["ended"] is None and info["seed"] == 0
    assert info["instruction"] == f.get_env_meta()["instruction"]
    assert f.stop_episode()[0]["success"] is False
    # The step limit truncates: the navigation call stops there.
    g = facade(max_steps=2)
    _, _, term, trunc, out = g.turn("left", 90)
    assert (term, trunc, out["executed"], out["stopped"]) == (
        False,
        True,
        2,
        "truncated",
    )
    assert out["info"]["spl"] == 0.0


def test_a_cancelled_call_stops_between_actions(monkeypatch):
    f = facade(width=64, height=48)
    place(f, 1.0, 1.0)
    polls = iter([False, True])
    monkeypatch.setattr(f, "stop_requested", lambda: next(polls))
    out = f.move_ahead(1.0)[4]
    assert out["executed"] == 1 and out["stopped"] == "cancelled"


def test_the_depth_and_the_camera_meta():
    f = facade(width=64, height=48)
    place(f, 1.0, 1.0)
    depth = f.render_camera("rgb", depth=True)
    assert (
        depth.shape == (48, 64)
        and depth.dtype == np.float32
        and float(depth[0, 0]) == 2.0
    )
    assert f.render_camera().shape == (48, 64, 3)
    meta = f.get_camera_meta()
    assert (meta["camera_name"], meta["height"], meta["width"], meta["depth"]) == (
        "rgb",
        48,
        64,
        True,
    )
    assert meta["intrinsic_K"].shape == (3, 3) and meta["fov_deg"] == 60.0
    assert np.allclose(meta["extrinsic_cam2world"][:3, 3], [0.0, 0.0, 0.5])
    with pytest.raises(ValueError, match="no camera 'wrist' \\(have: rgb\\)"):
        f.render_camera("wrist")
    with pytest.raises(ValueError, match="no camera 'wrist'"):
        f.get_camera_meta("wrist")
    f._env.depth = None
    with pytest.raises(ValueError, match="no depth frame"):
        f.render_camera(depth=True)


def test_a_program_navigates_through_the_same_methods():
    f = facade(target="Television", width=64, height=48)
    place(f, 2.5, 1.5)
    f._manifest_ready()
    out = f._rpc["code.run"](
        "a = move_ahead(0.5)\n"
        "t = turn('left', 30)\n"
        "t = turn('right', 30)\n"
        "d = render_camera('rgb', depth=True)\n"
        "m = get_camera_meta('rgb')\n"
        "s = stop_here()\n"
        "RESULT = [sorted(a), a['executed'], t['state']['pose'], list(d.shape), list(m['intrinsic_K'].shape),"
        " s['success'], s['stopped'], state()['ended']]\n",
        timeout_s=30,
        tier="low",
    )
    assert out["status"] == "ran", out
    keys, executed, pose, shape, k, success, stopped, ended = out["result"]
    assert "images" not in keys and {"state", "info", "executed", "rewards"} <= set(
        keys
    )
    assert (executed, pose, shape, k) == (2, [0.0, 0.5, 0.0], [48, 64], [3, 3])
    assert (success, stopped, ended) == (True, "terminated", "terminated")
    assert out["success"] is True and out["steps"] == 5
    # One video frame per navigation call.
    assert len(out["frames"]) == 4
    # The raw tier steps by index.
    g = facade(width=64, height=48)
    g._manifest_ready()
    raw = g._rpc["code.run"](
        "r = chunk_step([[1], [1], [5]])\nRESULT = [r['executed'], r['stopped'], step is not None]\n",
        timeout_s=30,
        tier="raw",
    )
    assert raw["status"] == "ran" and raw["result"][:2] == [3, "terminated"], raw


def test_the_command_line_names_the_episode_and_the_gpu(monkeypatch):
    seen = {}

    class Fake:
        def __init__(self, **kw):
            seen.update(kw)

        def serve(self, **kw):
            seen["serve"] = kw
            seen["cuda"] = ns.os.environ.get("CUDA_VISIBLE_DEVICES")

        def close(self):
            seen["closed"] = True

    monkeypatch.setattr(ns, "NavSimFacade", Fake)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5,6")
    monkeypatch.delenv("PI_EMBODIED_CUDA_DEVICE", raising=False)
    ns.main(
        [
            "--task",
            "pointnav",
            "--scene",
            "FloorPlan2",
            "--seed",
            "7",
            "--max-steps",
            "50",
            "--port",
            "0",
        ]
    )
    assert (seen["task"], seen["scene"], seen["seed"], seen["max_steps"]) == (
        "pointnav",
        "FloorPlan2",
        7,
        50,
    )
    assert (seen["target"], seen["width"], seen["height"], seen["backend"]) == (
        "",
        400,
        300,
        "ai2thor",
    )
    # The first visible GPU, by its physical index; AI2-THOR must not map it a second time.
    assert seen["gpu"] == 5 and seen["cuda"] is None and seen["closed"]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    ns.main(["--cuda-device", "2", "--target", "Mug"])
    assert seen["gpu"] == 2 and seen["target"] == "Mug"
    assert seen["back_project"] is False
    ns.main(["--back-project"])
    assert seen["back_project"] is True
    ns.main([])
    assert seen["gpu"] is None and seen["task"] == "objectnav"


def test_the_bridge_reads_an_environments_task_after_its_reset():
    from pi_embodied_services.robots.gym_bridge import env_server as gb

    f = facade(seed=3)
    assert (
        f._instruction == f._env.instruction
        and "Reach the success condition" not in f._instruction
    )
    assert (
        gb.GymBridgeFacade.MANIFEST == "gym_bridge"
        and ns.NavSimFacade.MANIFEST == "nav_sim"
    )


def test_a_reset_starts_the_count_and_the_verdict_again():
    env = nav(target="Television", max_steps=3)
    env.reset(seed=1)
    goto(env, 2.0, 2.0, 45.0)
    _, _, terminated, _, info = env.step(ae.STOP)
    assert terminated and info["success"] is True and env.metrics()["success"] is True
    env.reset(seed=1)
    assert env.metrics()["success"] is False
    # The step limit counts from the reset: three more actions fit.
    flags = [env.step(ae.LEFT)[2:4] for _ in range(3)]
    assert flags == [(False, False), (False, False), (False, True)]


def test_the_start_heading_is_drawn_too():
    env = nav(target="Television")
    yaws = set()
    for seed in range(12):
        env.reset(seed=seed)
        yaws.add(env.episode.yaw)
        assert env.episode.yaw % ae.TURN_DEG == 0 and 0 <= env.episode.yaw < 360
    assert len(yaws) > 3


def test_only_the_rgb_camera_exists():
    f = facade(width=64, height=48)
    for call in (
        lambda: f.render_camera("wrist"),
        lambda: f.render_camera("wrist", depth=True),
        lambda: f.get_camera_meta("wrist"),
    ):
        with pytest.raises(ValueError, match="rgb"):
            call()


def test_a_given_instruction_stays_the_bridges_after_a_reset():
    from pi_embodied_services.robots.gym_bridge import env_server as gb

    env = nav(target="Television")
    f = gb.GymBridgeFacade(
        env="stand-in",
        make=lambda *_a: env,
        instruction=" go to the TV ",
        success="info:success",
    )
    assert f._instruction == "go to the TV"
    f.reset()
    assert (
        f._instruction == "go to the TV"
        and f.get_env_meta()["instruction"] == "go to the TV"
    )
