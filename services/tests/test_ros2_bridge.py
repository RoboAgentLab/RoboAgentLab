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

"""The ROS 2 bridge (robots/ros2_bridge): the rosbridge client, the profiles and the env server, over an in-process
rosbridge with turtlesim behind it (fake_rosbridge.py) on the test's clock. One test speaks to a local websocket
server through the real transport, when websockets is importable."""

from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path

import pytest
from fake_rosbridge import Clock, FakeRosbridge

from pi_embodied_services.components import manifest as manifests
from pi_embodied_services.robots.ros2_bridge import env_server as es
from pi_embodied_services.robots.ros2_bridge import profile as pr
from pi_embodied_services.robots.ros2_bridge.rosbridge import (
    LinkDown,
    RosbridgeClient,
    RosbridgeError,
    WebSocketTransport,
)

TURTLESIM = pr.load_profile("turtlesim")
BASE = json.loads(Path(TURTLESIM.file).read_text())
EMPTY = "std_srvs/srv/Empty"
#: Nav2's NavigateToPose as a profile names it.
NAVIGATE = {
    "action": "/navigate_to_pose",
    "type": "nav2_msgs/action/NavigateToPose",
    "x": "pose.pose.position.x",
    "y": "pose.pose.position.y",
    "orientation": "pose.pose.orientation",
    "frame": "pose.header.frame_id",
    "remaining": "distance_remaining",
    "frame_id": "map",
}


def graph(clock: Clock | None = None):
    clock = clock or Clock()
    fake = FakeRosbridge(clock)
    client = RosbridgeClient(fake, clock=clock, sleep=clock.sleep, threaded=False)
    return clock, fake, client


def facade(*, reset: bool = True, **kw):
    clock, fake, client = graph()
    f = es.Ros2BridgeFacade(
        client=client,
        profile=kw.pop("profile", TURTLESIM),
        clock=clock,
        sleep=clock.sleep,
        **kw,
    )
    if reset:
        f.reset()
    return f, fake, clock


def place(f, fake, clock, x: float, y: float, heading: float) -> None:
    """Put the turtle at a pose by hand (the episode's start is the seed's), and let a pose arrive."""
    fake.sim.x, fake.sim.y, fake.sim.theta = x, y, heading
    clock.sleep(0.05)
    f.state()


def moving(fake, since: int = 0):
    return [t for t in fake.twists[since:] if t[1:] != (0.0, 0.0)]


# ---- the server and its contract ----


def test_the_server_matches_its_manifest_and_serves_its_limits():
    f, fake, _ = facade()
    f._manifest_ready()
    d = f._rpc["env.describe"]()
    assert (d["robot"], d["kind"], d["base"], d["cameras"]) == (
        "ros2_bridge",
        "mobile_base",
        "planar",
        [],
    )
    # The control rate is the profile's rate_hz (the manifest names none).
    assert d["control_hz"] == 20 and d["contract"]["missing"] == []
    assert d["variant"] is None
    assert d["limits"] == {
        "mode": "refuse",
        "max_linear_mps": 1.0,
        "max_angular_radps": 1.5,
        "command_expiry_s": 0.5,
    }
    low = set(f._rpc["code.api"]("low")["available"])
    assert {
        "get_observation",
        "move_ahead",
        "turn",
        "stop_here",
        "get_task_language",
    } <= low
    manifests.self_check(f, manifests.load_manifest("ros2_bridge"), lambda _c: False)
    # No camera and no raw action space: the robot moves through its primitives only.
    assert not {
        "env.step",
        "env.chunk_step",
        "env.render_camera",
        "env.get_camera_meta",
    } & set(f._rpc)
    meta = f.get_env_meta()
    assert (meta["task"], meta["profile"], meta["real"], meta["rate_hz"]) == (
        "reach_goal",
        "turtlesim",
        False,
        20.0,
    )
    assert meta["limits"] == {
        "mode": "refuse",
        "file": TURTLESIM.file,
        "sha256": TURTLESIM.sha256,
    }
    assert meta["profile_sha256"] == TURTLESIM.sha256
    assert meta["topics"] == {"cmd_vel": "/turtle1/cmd_vel", "pose": "/turtle1/pose"}
    # The bridge subscribed to the pose and advertised the velocity, by their ROS 2 types.
    assert fake.subscribed == {"/turtle1/pose": "turtlesim/msg/Pose"}
    assert fake.advertised == {"/turtle1/cmd_vel": "geometry_msgs/msg/Twist"}
    assert f._serve_dispatch("healthz", (), {})["service"] == "ros2-bridge-env"
    f.close()
    assert fake.closed and "/turtle1/pose" not in fake.subscribed


def test_env_describe_serves_the_running_profiles_rate_whatever_its_name(tmp_path):
    # A copy of turtlesim's profile at 10 Hz, under its name and under another: the rate is the file's.
    for name in ("turtlesim", "my_robot"):
        tree = copy.deepcopy(BASE)
        tree.update(name=name, rate_hz=10)
        path = tmp_path / f"{name}.json"
        path.write_text(json.dumps(tree))
        f, _, _ = facade(profile=pr.load_profile(str(path)), reset=False)
        f._manifest_ready()
        d = f._rpc["env.describe"]()
        assert (d["control_hz"], f.get_env_meta()["rate_hz"]) == (10, 10), name


def test_reset_teleports_to_the_seeds_start_and_the_seed_draws_the_goal():
    f, fake, clock = facade(seed=3)
    (sx, sy, sh), (gx, gy) = es.draw_episode(3, TURTLESIM.workspace)
    assert fake.calls["/reset"] == [{}]
    assert fake.calls["/turtle1/teleport_absolute"] == [{"x": sx, "y": sy, "theta": sh}]
    pose = f.state()["state"]["pose"]
    assert abs(pose["x"] - sx) < 1e-3 and abs(pose["y"] - sy) < 1e-3
    assert abs(math.radians(pose["heading_deg"]) - sh) < 1e-3
    meta = f.get_env_meta()
    assert meta["start"] == {
        "x": sx,
        "y": sy,
        "heading_deg": round(math.degrees(sh), 3),
    }
    assert meta["goal"] == {"x": gx, "y": gy} and not meta["goal_given"]
    assert (
        meta["instruction"]
        == f"Drive the robot to the goal at x {gx:.2f} m, y {gy:.2f} m and stop there, within 0.3 m of it."
    )
    assert f.get_task_language() == meta["instruction"]
    # Start and goal lie a margin inside the workspace, apart from each other; the seed alone decides them.
    for seed in range(30):
        (x, y, _), goal = es.draw_episode(seed, TURTLESIM.workspace)
        for px, py in ((x, y), goal):
            assert 1.5 <= px <= 9.5 and 1.5 <= py <= 9.5
        assert math.hypot(x - goal[0], y - goal[1]) >= es.MIN_GOAL_M
    assert es.draw_episode(3, TURTLESIM.workspace) == ((sx, sy, sh), (gx, gy))
    assert es.draw_episode(4, TURTLESIM.workspace) != ((sx, sy, sh), (gx, gy))
    # A reset with a seed starts that seed's episode.
    _, info = f.reset(seed=5)
    (x5, y5, _), goal5 = es.draw_episode(5, TURTLESIM.workspace)
    assert info == {"seed": 5, "instruction": f.get_task_language()}
    assert f.state()["state"]["goal"] == {"x": goal5[0], "y": goal5[1]}
    assert f"x {goal5[0]:.2f} m, y {goal5[1]:.2f} m" in f.get_task_language()
    assert fake.calls["/turtle1/teleport_absolute"][-1]["x"] == x5
    # The meta still tells the launch seed's episode, the one a reset without a seed starts (pi's and the MCP
    # server's): pi's attach check (its --seed against the meta's) passes for seed 3 and refuses 5.
    later = f.get_env_meta()
    assert later["seed"] == 3 and later == meta
    f.reset()
    assert fake.calls["/turtle1/teleport_absolute"][-1] == {
        "x": sx,
        "y": sy,
        "theta": sh,
    }
    assert f.state()["state"]["goal"] == meta["goal"]
    # --goal names the goal; the start is still the seed's, away from it.
    g, _, _ = facade(seed=3, goal=(8.0, 3.0))
    meta = g.get_env_meta()
    assert meta["goal"] == {"x": 8.0, "y": 3.0} and meta["goal_given"]
    assert (
        math.hypot(meta["start"]["x"] - 8.0, meta["start"]["y"] - 3.0) >= es.MIN_GOAL_M
    )
    with pytest.raises(
        ValueError,
        match=r"--goal 10\.8,1 is outside the turtlesim workspace \(x 0\.5\.\.10\.5 m",
    ):
        facade(goal=(10.8, 1.0), reset=False)
    # Before env.reset nothing moves.
    h, fake_h, _ = facade(reset=False)
    with pytest.raises(ValueError, match="no episode yet: env.reset starts one"):
        h.move_ahead(1.0)
    assert fake_h.twists == []


def test_a_move_and_a_turn_end_within_tolerance_closed_loop_on_the_pose():
    f, fake, clock = facade()
    place(f, fake, clock, 3.0, 3.0, 0.0)
    n = len(fake.twists)
    r = f.move_ahead(1.0)
    assert abs(r["moved"]["distance_m"] - 1.0) <= 0.03 and "stopped" not in r
    assert (
        abs(r["state"]["pose"]["x"] - 4.0) <= 0.03
        and abs(r["state"]["pose"]["y"] - 3.0) <= 0.01
    )
    sent = moving(fake, n)
    # At the profile's speed, never above it, streamed at its 20 Hz; the last velocity sent is zero.
    assert max(t[1] for t in sent) == pytest.approx(0.5) and len(sent) > 20
    gaps = [b[0] - a[0] for a, b in zip(sent, sent[1:])]
    assert max(gaps) == pytest.approx(0.05)
    assert fake.twists[-1][1:] == (0.0, 0.0)
    assert r["env_steps"] == 1 and r["limits"] == {
        "mode": "refuse",
        "clamped": 0,
        "refused": 0,
    }
    r = f.turn(90)
    assert abs(r["moved"]["turned_deg"] - 90) <= 1.5
    assert abs(r["state"]["pose"]["heading_deg"] - 90) <= 1.5
    # A turn moves nothing forward.
    assert abs(r["state"]["pose"]["x"] - 4.0) <= 0.03
    n = len(fake.twists)
    r = f.turn(-45, speed=30)
    assert abs(r["moved"]["turned_deg"] + 45) <= 1.5
    assert max(abs(t[2]) for t in moving(fake, n)) == pytest.approx(math.radians(30))
    # A half turn goes the way it was asked.
    r = f.turn(180)
    assert abs(r["moved"]["turned_deg"] - 180) <= 1.5 and r["env_steps"] == 4
    for bad, why in ((0, "must not be 0"), (181, "at most 180"), ("90", "a number")):
        with pytest.raises(ValueError, match=why):
            f.turn(bad)
    for bad, why in ((0, "above 0"), (-1, "above 0"), (16, "at most 15")):
        with pytest.raises(ValueError, match=why):
            f.move_ahead(bad)
    with pytest.raises(ValueError, match="speed must be a positive number of m/s"):
        f.move_ahead(1.0, speed=-1)


def test_a_speed_above_the_cap_is_refused_and_nothing_moves():
    f, fake, clock = facade()
    place(f, fake, clock, 3.0, 3.0, 0.0)
    n = len(fake.twists)
    with pytest.raises(
        ValueError,
        match=r"^the linear speed 2 m/s is above the limit 1 m/s \(max_linear_mps\) \(the turtlesim profile's limits; "
        r"asked 2 m/s\); nothing moved$",
    ):
        f.move_ahead(1.0, speed=2.0)
    with pytest.raises(
        ValueError,
        match=r"the angular speed 2\.0944 rad/s is above the limit 1\.5 rad/s .*asked 120 deg/s",
    ):
        f.turn(90, speed=120)
    assert fake.twists[n:] == []
    s = f.state()
    assert s["state"]["pose"]["x"] == 3.0 and s["env_steps"] == 0
    assert s["limits"] == {"mode": "refuse", "clamped": 0, "refused": 2}


def test_clamp_mode_runs_a_fast_move_at_the_cap_and_records_what_ran():
    f, fake, clock = facade(limits_mode="clamp")
    place(f, fake, clock, 3.0, 3.0, 0.0)
    n = len(fake.twists)
    r = f.move_ahead(2.0, speed=3.0)
    assert r["limits_applied"] == [
        {
            "index": 0,
            "action": [1.0, 0.0],
            "reason": "clamped: the linear speed 3 to 1 m/s (max_linear_mps)",
        }
    ]
    assert max(t[1] for t in moving(fake, n)) == pytest.approx(1.0)
    assert abs(r["moved"]["distance_m"] - 2.0) <= 0.03
    assert r["limits"] == {"mode": "clamp", "clamped": 1, "refused": 0}
    assert f.get_env_meta()["limits"]["mode"] == "clamp"
    # A call within the limits carries no limits_applied.
    assert "limits_applied" not in f.turn(45)


def test_clamp_mode_records_a_fast_turn_with_the_sign_its_yaw_rate_ran_at():
    f, fake, clock = facade(limits_mode="clamp")
    place(f, fake, clock, 3.0, 3.0, 0.0)
    reason = "clamped: the angular speed 2.0944 to 1.5 rad/s (max_angular_radps)"
    n = len(fake.twists)
    r = f.turn(-90, speed=120)
    # Clockwise: the yaw rate that ran is negative, in the record as on the wire.
    assert r["limits_applied"] == [
        {"index": 0, "action": [0.0, -1.5], "reason": reason}
    ]
    rates = [t[2] for t in moving(fake, n)]
    assert rates and all(w < 0 for w in rates), rates
    assert min(rates) == pytest.approx(-1.5)
    assert abs(r["moved"]["turned_deg"] + 90) <= 1.5
    n = len(fake.twists)
    r = f.turn(90, speed=120)
    assert r["limits_applied"] == [{"index": 0, "action": [0.0, 1.5], "reason": reason}]
    assert all(t[2] > 0 for t in moving(fake, n))
    assert r["limits"] == {"mode": "clamp", "clamped": 2, "refused": 0}


def test_a_clamped_call_stopped_before_its_first_velocity_records_no_clamp():
    # A clamp is what ran at the cap: a call that sent no velocity ran nothing, so it reports and counts none.
    f, fake, clock = facade(limits_mode="clamp")
    place(f, fake, clock, 3.0, 3.0, 0.0)
    n = len(fake.twists)
    f._active_generation = f._stop_generation  # as inside a running call
    f.request_stop()  # before its first tick
    try:
        for r in (f.move_ahead(2.0, speed=3.0), f.turn(-90, speed=120)):
            assert (r["stopped"], r["cancelled"]) == ("stop", True)
            assert "limits_applied" not in r
            assert r["limits"] == {"mode": "clamp", "clamped": 0, "refused": 0}
    finally:
        f._active_generation = None
    assert moving(fake, n) == []
    # The same move, once it runs, is clamped and counted.
    r = f.move_ahead(2.0, speed=3.0)
    assert r["limits_applied"][0]["action"] == [1.0, 0.0]
    assert r["limits"] == {"mode": "clamp", "clamped": 1, "refused": 0}


def test_a_limits_file_replaces_the_profiles_and_is_named_by_its_digest(tmp_path):
    # Its caps are the profile's default speeds (0.5 m/s, 1 rad/s): a cap equal to a default speed is accepted.
    slow = tmp_path / "slow.json"
    slow.write_text(
        json.dumps(
            {"max_linear_mps": 0.5, "max_angular_radps": 1.0, "command_expiry_s": 0.5}
        )
    )
    f, fake, clock = facade(limits_file=str(slow))
    meta = f.get_env_meta()["limits"]
    assert meta["mode"] == "refuse" and meta["file"] == str(slow.resolve())
    assert meta["sha256"] != TURTLESIM.sha256 and len(meta["sha256"]) == 64
    place(f, fake, clock, 3.0, 3.0, 0.0)
    # A speed the profile's limits allow (1 m/s) is above the file's cap: the file's limits are the ones held.
    with pytest.raises(
        ValueError,
        match=r"above the limit 0\.5 m/s \(max_linear_mps\) \(--limits; asked 0\.6 m/s\)",
    ):
        f.move_ahead(1.0, speed=0.6)
    r = f.move_ahead(0.5)
    assert abs(r["moved"]["distance_m"] - 0.5) <= 0.03
    assert abs(f.turn(45)["moved"]["turned_deg"] - 45) <= 1.5
    assert f.state()["limits"] == {"mode": "refuse", "clamped": 0, "refused": 1}
    box = tmp_path / "box.json"
    box.write_text(
        json.dumps(
            {
                "max_linear_mps": 0.2,
                "command_expiry_s": 0.5,
                "workspace_min": [0, 0, 0],
                "workspace_max": [1, 1, 1],
            }
        )
    )
    with pytest.raises(
        ValueError, match=r"holds velocities only .* not workspace_max, workspace_min"
    ):
        facade(limits_file=str(box), reset=False)
    lasting = tmp_path / "lasting.json"
    lasting.write_text(json.dumps({"max_linear_mps": 0.2}))
    with pytest.raises(ValueError, match="must set command_expiry_s"):
        facade(limits_file=str(lasting), reset=False)


def test_a_limits_file_that_caps_a_default_speed_stops_the_start_before_rosbridge(
    tmp_path, monkeypatch
):
    # A move or turn that asks for no speed runs at the profile's (0.5 m/s, 1 rad/s): under a cap below one, every
    # such call would be refused or clamped, and counted, though the planner asked for nothing above a limit.
    base = {"max_linear_mps": 1.0, "max_angular_radps": 1.5, "command_expiry_s": 0.5}
    linear = tmp_path / "linear.json"
    linear.write_text(json.dumps({**base, "max_linear_mps": 0.2}))
    angular = tmp_path / "angular.json"
    angular.write_text(json.dumps({**base, "max_angular_radps": 0.5}))
    refused = {
        linear: r"^--limits \S+linear\.json: max_linear_mps \(0\.2 m/s\) is below the turtlesim profile's "
        r"speeds\.linear_mps \(0\.5 m/s\), the speed of every move that asks for none: lower the profile's "
        r"speeds\.linear_mps or raise the file's max_linear_mps$",
        angular: r"^--limits \S+angular\.json: max_angular_radps \(0\.5 rad/s\) is below the turtlesim profile's "
        r"speeds\.angular_radps \(1 rad/s\), the speed of every turn that asks for none: lower the profile's "
        r"speeds\.angular_radps or raise the file's max_angular_radps$",
    }
    for mode in ("refuse", "clamp"):
        for path, why in refused.items():
            with pytest.raises(ValueError, match=why):
                facade(limits_file=str(path), limits_mode=mode, reset=False)
    # The command line refuses it before it connects: no link to rosbridge opens.
    connected = []

    def connect(url):
        connected.append(url)
        return graph()[2]

    monkeypatch.setattr(es, "connect", connect)
    for path, why in refused.items():
        with pytest.raises(SystemExit, match=why):
            es.main(["--limits", str(path)])
    assert connected == []
    # A cap the file leaves unset holds no speed: only the caps it sets are compared.
    unset = tmp_path / "unset.json"
    unset.write_text(json.dumps({"max_linear_mps": 0.5, "command_expiry_s": 0.5}))
    f, _, _ = facade(limits_file=str(unset))
    assert f.get_env_meta()["limits"]["file"] == str(unset.resolve())
    assert abs(f.turn(90)["moved"]["turned_deg"] - 90) <= 1.5


def test_a_move_whose_end_leaves_the_workspace_is_refused_before_anything_moves():
    f, fake, clock = facade()
    place(f, fake, clock, 9.8, 5.0, 0.0)
    n = len(fake.twists)
    with pytest.raises(
        ValueError,
        match=r"^the move would end at \(10\.80, 5\.00\), outside the workspace \(x 0\.5\.\.10\.5 m, y 0\.5\.\.10\.5 m\): "
        r"nothing moved$",
    ):
        f.move_ahead(1.0)
    assert fake.twists[n:] == [] and f.state()["env_steps"] == 0
    # A shorter move stays inside, and a turn moves nothing out.
    assert abs(f.move_ahead(0.5)["moved"]["distance_m"] - 0.5) <= 0.03
    f.turn(180)
    # A robot that is outside the box (moved there by someone else) does not drive at all.
    place(f, fake, clock, 10.8, 5.0, math.pi)
    with pytest.raises(
        ValueError, match=r"the robot is at \(10\.80, 5\.00\), outside the workspace"
    ):
        f.move_ahead(0.5)


def test_a_move_slower_than_one_call_may_take_is_refused_before_anything_moves():
    # pi waits 600 s for a motion call: a move that could outlive it never starts.
    f, fake, clock = facade()
    place(f, fake, clock, 3.0, 3.0, 0.0)
    n = len(fake.twists)
    with pytest.raises(
        ValueError,
        match=r"^5 m at 0\.02 m/s takes 250 s, longer than one call may take \(120 s\): ask a shorter move or a "
        r"higher speed; nothing moved$",
    ):
        f.move_ahead(5.0, speed=0.02)
    with pytest.raises(
        ValueError, match=r"^180 degrees at 1 deg/s takes 180 s, longer than one call"
    ):
        f.turn(-180, speed=1)
    assert fake.twists[n:] == [] and f.state()["env_steps"] == 0
    # At the limit it runs: 1 m at 0.01 m/s is 100 s.
    assert abs(f.move_ahead(1.0, speed=0.01)["moved"]["distance_m"] - 1.0) <= 0.03
    assert es.TIMEOUT_FACTOR * es.MAX_CALL_S + es.TIMEOUT_SLACK_S < 600


def test_a_stop_mid_move_sends_a_zero_velocity_at_the_next_tick_and_cancels():
    f, fake, clock = facade()
    place(f, fake, clock, 3.0, 3.0, 0.0)
    f._active_generation = f._stop_generation  # as inside a running call
    stopped_at = []

    def stop():
        stopped_at.append(clock())
        f.request_stop()

    clock.after(0.5, stop)
    r = f.move_ahead(3.0)
    f._active_generation = None
    assert r["cancelled"] is True and r["stopped"] == "stop"
    after = [t for t in fake.twists if t[0] >= stopped_at[0]]
    # The next tick sends zero, and nothing but zero follows.
    assert after and after[0][1:] == (0.0, 0.0)
    assert after[0][0] - stopped_at[0] <= 0.05 + 1e-9
    assert all(t[1:] == (0.0, 0.0) for t in after)
    assert 0.15 <= r["moved"]["distance_m"] <= 0.3 and r["env_steps"] == 1


def test_a_stale_pose_is_refused_and_a_pose_that_goes_stale_ends_the_move():
    f, fake, clock = facade()
    place(f, fake, clock, 3.0, 3.0, 0.0)
    fake.freeze_pose = True
    clock.sleep(1.0)
    n = len(fake.twists)
    stale = r"the pose on /turtle1/pose is 1\.\d\d s old, older than the command expiry \(0\.5 s\): not acting on a stale pose; nothing moved"
    with pytest.raises(ValueError, match=stale):
        f.move_ahead(1.0)
    with pytest.raises(ValueError, match="not acting on a stale pose"):
        f.turn(90)
    assert moving(fake, n) == []
    # Nothing can be judged on it either: the episode goes on.
    with pytest.raises(ValueError, match="not acting on a stale pose"):
        f.stop_here()
    assert f.state()["ended"] is None
    # A pose that freezes during a move: the expiry of the commands made from it ends the move with a zero.
    fake.freeze_pose = False
    clock.sleep(0.05)
    clock.after(0.5, lambda: setattr(fake, "freeze_pose", True))
    r = f.move_ahead(3.0)
    assert r["stopped"].startswith("limits: the command is 0.5")
    assert r["stopped"].endswith("commands expire after 0.5 s (command_expiry_s)")
    assert fake.twists[-1][1:] == (0.0, 0.0) and r["limits"]["refused"] == 1
    assert r["moved"]["distance_m"] < 0.6


def test_clamp_mode_sends_zero_on_a_stale_pose_and_goes_on_when_it_is_fresh():
    f, fake, clock = facade(limits_mode="clamp")
    place(f, fake, clock, 3.0, 3.0, 0.0)
    clock.after(0.5, lambda: setattr(fake, "freeze_pose", True))
    clock.after(1.8, lambda: setattr(fake, "freeze_pose", False))
    r = f.move_ahead(1.5)
    assert "stopped" not in r and abs(r["moved"]["distance_m"] - 1.5) <= 0.03
    (stop,) = [a for a in r["limits_applied"] if a["action"] == [0.0, 0.0]]
    assert stop["reason"].endswith(
        "commands expire after 0.5 s (command_expiry_s): stop"
    )
    assert r["limits"] == {"mode": "clamp", "clamped": 1, "refused": 0}


def test_a_lost_link_fails_healthz_and_refuses_every_move():
    f, fake, clock = facade()
    assert f._serve_dispatch("healthz", (), {})["status"] == "ok"
    fake.drop()
    f.state()
    assert not f._client.connected
    with pytest.raises(
        RuntimeError,
        match=r"ros2-bridge-env: the rosbridge link to ws://127\.0\.0\.1:9090 is down \(connection reset\)",
    ):
        f._serve_dispatch("healthz", (), {})
    with pytest.raises(
        RuntimeError, match=r"is down \(connection reset\): nothing moves"
    ):
        f.move_ahead(1.0)
    with pytest.raises(RuntimeError, match="nothing moves"):
        f.reset()
    # A link lost during a move ends it there; nothing is sent after.
    g, fake_g, clock_g = facade()
    place(g, fake_g, clock_g, 3.0, 3.0, 0.0)
    clock_g.after(0.3, fake_g.drop)
    r = g.move_ahead(2.0)
    assert r["stopped"] == "link down (connection reset)"
    assert (
        all(t[0] <= clock_g() for t in fake_g.twists) and r["moved"]["distance_m"] < 0.5
    )


def test_stop_here_judges_the_distance_to_the_goal_and_ends_the_episode():
    f, fake, clock = facade(goal=(5.0, 3.0), tolerance=0.3)
    place(f, fake, clock, 3.0, 3.0, 0.0)
    f.move_ahead(2.0)
    v = f.verdict()
    # Not judged before stop_here: the distance is the latest pose's.
    assert (v["success"], v["known"]) == (False, False) and v["distance_m"] <= 0.03
    s = f.stop_here()
    assert s["success"] and s["success_known"] and s["terminated"]
    assert s["ended"] == "terminated" and s["distance_m"] <= 0.03
    assert f.verdict() == {
        "success": True,
        "known": True,
        "source": "pose",
        "rule": "stop_here at most 0.3 m from the goal",
        "distance_m": s["distance_m"],
        "tolerance_m": 0.3,
    }
    with pytest.raises(
        ValueError, match=r"the episode is over \(terminated\): call finish"
    ):
        f.move_ahead(0.5)
    # Away from the goal: a failure, with its distance.
    g, fake_g, clock_g = facade(goal=(8.0, 3.0))
    place(g, fake_g, clock_g, 3.0, 3.0, 0.0)
    s = g.stop_here()
    assert s["success"] is False and s["distance_m"] == pytest.approx(5.0, abs=1e-3)
    assert g.verdict()["distance_m"] == s["distance_m"]


def test_the_episode_ends_after_max_steps_moves_and_turns():
    f, fake, clock = facade(max_steps=2)
    place(f, fake, clock, 3.0, 3.0, 0.0)
    f.turn(30)
    r = f.turn(-30)
    assert r["truncated"] and r["ended"] == "--max-steps 2" and not r["success"]
    with pytest.raises(ValueError, match=r"the episode is over \(--max-steps 2\)"):
        f.turn(10)
    f.reset()
    s = f.state()
    assert (s["env_steps"], s["ended"], s["truncated"]) == (0, None, False)
    with pytest.raises(
        ValueError, match="--max-steps must be a whole number of 1 or more"
    ):
        facade(max_steps=0, reset=False)
    with pytest.raises(ValueError, match="--tolerance must be a positive number"):
        facade(tolerance=0, reset=False)


def test_a_program_drives_through_the_same_methods():
    f, fake, clock = facade(goal=(4.0, 3.0))
    place(f, fake, clock, 3.0, 3.0, 0.0)
    f._manifest_ready()
    out = f._rpc["code.run"](
        "a = move_ahead(1.0)\n"
        "t = turn(90)\n"
        "t = turn(-90)\n"
        "s = stop_here()\n"
        "RESULT = [a['moved']['distance_m'], round(t['moved']['turned_deg']), s['success'],"
        " get_observation()['ended'], get_task_language()]\n",
        timeout_s=30,
        tier="low",
    )
    assert out["status"] == "ran", out
    moved, turned, success, ended, task = out["result"]
    assert abs(moved - 1.0) <= 0.03 and turned == -90
    assert success and ended == "terminated" and "x 4.00 m, y 3.00 m" in task
    assert out["success"] is True and out["steps"] == 3 and out["frames"] == []


def test_the_server_waits_for_a_first_pose_and_says_where_the_graph_should_be():
    clock, fake, client = graph()
    fake.freeze_pose = True
    with pytest.raises(
        RuntimeError,
        match=r"no pose on /turtle1/pose within 5 s: is the ROS graph up behind rosbridge",
    ):
        es.Ros2BridgeFacade(
            client=client, profile=TURTLESIM, clock=clock, sleep=clock.sleep
        )


def test_the_command_line_names_the_episode(monkeypatch, tmp_path):
    seen = {}
    clock, fake, client = graph()

    def connect(url):
        seen["url"] = url
        return client

    class Fake:
        def __init__(self, **kw):
            seen.update(kw)

        def serve(self, **kw):
            seen["serve"] = kw

        def close(self):
            seen["closed"] = True

    monkeypatch.setattr(es, "connect", connect)
    monkeypatch.setattr(es, "Ros2BridgeFacade", Fake)
    es.main(
        [
            "--rosbridge",
            "ws://127.0.0.1:9191",
            "--seed",
            "4",
            "--goal",
            "8,3",
            "--tolerance",
            "0.2",
            "--max-steps",
            "12",
            "--limits-mode",
            "clamp",
        ]
    )
    assert (seen["url"], seen["seed"], seen["goal"], seen["tolerance"]) == (
        "ws://127.0.0.1:9191",
        4,
        (8.0, 3.0),
        0.2,
    )
    assert (seen["max_steps"], seen["limits_mode"], seen["limits_file"]) == (
        12,
        "clamp",
        "",
    )
    assert seen["profile"].name == "turtlesim" and seen["closed"]
    es.main([])
    assert seen["url"] == es.ROSBRIDGE_URL and seen["goal"] is None
    assert seen["limits_mode"] == "refuse"
    with pytest.raises(SystemExit, match="--goal must be X,Y in metres"):
        es.main(["--goal", "8"])
    with pytest.raises(
        SystemExit, match="--profile: no profile 'nope'; the bundled ones are turtlesim"
    ):
        es.main(["--profile", "nope"])
    real = tmp_path / "arm.json"
    real.write_text(json.dumps({"real": True}))
    with pytest.raises(
        SystemExit,
        match="real profiles need the hardware lock and the motion gate, not yet supported",
    ):
        es.main(["--profile", str(real)])


# ---- profiles ----


@pytest.mark.parametrize(
    "change, why",
    [
        (lambda p: p.update(extra=1), r"unknown key\(s\) extra"),
        (lambda p: p.pop("speeds"), r"missing speeds"),
        (lambda p: p["roles"].pop("teleport"), r"roles: missing teleport"),
        (lambda p: p["roles"].update(arm={}), r"roles: unknown key\(s\) arm"),
        (
            lambda p: p["roles"]["cmd_vel"].update(type="geometry_msgs/Twist"),
            r"'geometry_msgs/Twist' is a ROS 1 name; ROS 2 names it geometry_msgs/msg/Twist",
        ),
        (
            lambda p: p["roles"]["reset"].update(type="std_srvs/msg/Empty"),
            r"is a msg type where a srv type belongs",
        ),
        (
            lambda p: p["roles"]["pose"].update(topic="turtle1/pose"),
            r"must be an absolute ROS 2 name",
        ),
        (
            lambda p: p["roles"]["pose"].pop("heading"),
            r"one of heading \(a yaw in radians\) or orientation",
        ),
        (
            lambda p: p["roles"]["pose"].update(orientation="pose.orientation"),
            r"one of heading",
        ),
        (lambda p: p["roles"]["cmd_vel"].update(linear="linear x"), r"dotted path"),
        (lambda p: p["roles"]["teleport"].pop("y"), r"teleport: missing y"),
        (lambda p: p.update(rate_hz=0), r"rate_hz must be 1 to 100, not 0"),
        (lambda p: p.update(rate_hz=math.nan), r"rate_hz must be finite"),
        (lambda p: p.update(rate_hz="20"), r"rate_hz must be a number"),
        (lambda p: p.update(rate_hz=True), r"rate_hz must be a number"),
        (lambda p: p["limits"].update(max_linear_mps=-1), r"max_linear_mps"),
        (
            lambda p: p["limits"].update(command_expiry_s=None),
            r"command_expiry_s must be set",
        ),
        (
            lambda p: p["limits"].pop("command_expiry_s"),
            r"limits: missing command_expiry_s",
        ),
        (
            lambda p: p["limits"].update(workspace_min=[0, 0, 0]),
            r"limits: unknown key\(s\) workspace_min",
        ),
        (
            lambda p: p["speeds"].update(linear_mps=2.0),
            r"speeds\.linear_mps must be above 0 and at most limits\.max_linear_mps \(1\), not 2",
        ),
        (lambda p: p["workspace"].update(min=[11, 0.5]), r"min must be below max"),
        (lambda p: p["workspace"].update(max=[10.5]), r"must be \[x, y\] in metres"),
        (lambda p: p.update(name="turtle sim"), r"name must be letters"),
        (lambda p: p["roles"].update(navigate="/navigate_to_pose"), r"navigate"),
        (
            lambda p: p["roles"].update(navigate={**NAVIGATE, "frame_id": ""}),
            r"frame_id must name the pose topic's frame",
        ),
        (
            lambda p: p["roles"].update(
                navigate={k: v for k, v in NAVIGATE.items() if k != "frame_id"}
            ),
            r"frame_id must name .* not None",
        ),
        (
            lambda p: p["roles"].update(navigate={**NAVIGATE, "frame_id": "a b"}),
            r"frame_id",
        ),
        (
            lambda p: p["roles"].update(
                navigate={**NAVIGATE, "type": "nav2_msgs/srv/NavigateToPose"}
            ),
            r"navigate",
        ),
        (
            lambda p: p["roles"].update(
                navigate={k: v for k, v in NAVIGATE.items() if k != "orientation"}
            ),
            r"navigate: missing orientation",
        ),
        (
            lambda p: p["roles"].update(navigate={**NAVIGATE, "heading": "z"}),
            r"navigate: unknown key\(s\) heading",
        ),
        (lambda p: p.update(real="yes"), r"real must be true or false"),
    ],
)
def test_a_bad_profile_is_refused_with_the_reason(change, why):
    tree = copy.deepcopy(BASE)
    change(tree)
    with pytest.raises(ValueError, match=why):
        pr.parse_profile(tree)


def test_a_real_profile_is_refused_outright():
    tree = copy.deepcopy(BASE)
    tree["real"] = True
    with pytest.raises(
        ValueError,
        match=r"^the profile: real profiles need the hardware lock and the motion gate, not yet supported$",
    ):
        pr.parse_profile(tree)
    # Whatever else it says: no other check comes first.
    with pytest.raises(ValueError, match="real profiles need"):
        pr.parse_profile({"real": True, "unknown": 1})


def test_a_profile_reads_a_quaternion_heading_and_writes_its_field_maps():
    tree = copy.deepcopy(BASE)
    pose = tree["roles"]["pose"]
    pose.pop("heading")
    pose.update(
        type="nav_msgs/msg/Odometry",
        x="pose.pose.position.x",
        y="pose.pose.position.y",
        orientation="pose.pose.orientation",
    )
    p = pr.parse_profile(tree)
    yaw = 0.7
    msg = {
        "pose": {
            "pose": {
                "position": {"x": 1.5, "y": -2.0},
                "orientation": {
                    "x": 0,
                    "y": 0,
                    "z": math.sin(yaw / 2),
                    "w": math.cos(yaw / 2),
                },
            }
        }
    }
    x, y, heading = p.pose_of(msg)
    assert (x, y) == (1.5, -2.0) and heading == pytest.approx(yaw)
    with pytest.raises(ValueError, match="has no field pose.pose.orientation"):
        p.pose_of({"pose": {"pose": {"position": {"x": 1, "y": 2}}}})
    assert TURTLESIM.twist(0.5, -0.25) == {
        "linear": {"x": 0.5},
        "angular": {"z": -0.25},
    }
    assert TURTLESIM.teleport_args(1, 2, 3) == {"x": 1.0, "y": 2.0, "theta": 3.0}
    assert pr.bundled() == ["turtlesim"]


# ---- the rosbridge client ----


def test_only_ros2_names_and_finite_numbers_go_on_the_wire():
    _, fake, client = graph()
    with pytest.raises(
        ValueError,
        match=r"'geometry_msgs/Twist' is a ROS 1 name; ROS 2 names it geometry_msgs/msg/Twist",
    ):
        client.advertise("/turtle1/cmd_vel", "geometry_msgs/Twist")
    with pytest.raises(ValueError, match="is a msg type where a srv type belongs"):
        client.call_service("/reset", "std_srvs/msg/Empty", timeout_s=1)
    with pytest.raises(ValueError, match="absolute ROS 2 name"):
        client.subscribe("turtle1/pose", "turtlesim/msg/Pose")
    with pytest.raises(ValueError, match="is an action type where a msg type belongs"):
        client.subscribe("/turtle1/pose", "turtlesim/action/RotateAbsolute")
    assert fake.received == []
    client.advertise("/turtle1/cmd_vel", "geometry_msgs/msg/Twist")
    with pytest.raises(
        ValueError, match=r"/turtle1/cmd_vel\.linear\.x is nan: not sent"
    ):
        client.publish("/turtle1/cmd_vel", {"linear": {"x": math.nan}})
    with pytest.raises(ValueError, match="not advertised"):
        client.publish("/chatter", {"data": "hi"})
    assert [m["op"] for m in fake.received] == ["advertise"]


def test_service_replies_are_matched_by_id_and_a_late_one_answers_nothing():
    clock, fake, client = graph()
    fake.silent.add("/reset")
    t0 = clock()
    with pytest.raises(TimeoutError, match=r"^the service /reset: no reply in 0\.5 s$"):
        client.call_service("/reset", EMPTY, timeout_s=0.5)
    assert clock() - t0 == pytest.approx(0.5, abs=0.01)
    late = fake.received[-1]["id"]
    # Its reply comes during the next call: it answers nothing, and the next call gets its own.
    fake.silent.clear()
    fake.inject(
        {
            "op": "service_response",
            "id": late,
            "service": "/reset",
            "values": {"late": True},
            "result": True,
        }
    )
    assert client.call_service("/reset", EMPTY, timeout_s=0.5) == {}
    ids = [m["id"] for m in fake.received if m["op"] == "call_service"]
    assert len(set(ids)) == 2 and all(":call_service:" in i for i in ids)
    # A failed call raises with rosbridge's words, and so does an error status that names the call.
    with pytest.raises(RosbridgeError, match=r"^/nope: Service /nope does not exist$"):
        client.call_service("/nope", EMPTY, timeout_s=0.5)
    fake.failing["/reset"] = "the service's node crashed"
    with pytest.raises(RosbridgeError, match=r"^/reset: the service's node crashed$"):
        client.call_service("/reset", EMPTY, timeout_s=0.5)
    # A status that names no request is kept, not raised.
    fake.inject({"op": "status", "level": "warning", "msg": "slow subscriber"})
    client.pump()
    assert client.last_status["msg"] == "slow subscriber"


def test_an_action_goal_gets_its_feedback_and_result_by_id_and_a_timeout_cancels_it():
    _, fake, client = graph()
    action, kind = "/turtle1/rotate_absolute", "turtlesim/action/RotateAbsolute"
    goal = client.send_action_goal(action, kind, {"theta": 1.0})
    # A result for another goal answers nothing.
    fake.inject(
        {
            "op": "action_result",
            "id": "another",
            "values": {},
            "status": 6,
            "result": False,
        }
    )
    r = client.action_result(goal, timeout_s=5.0)
    assert (r["status"], r["result"]) == ("succeeded", True)
    assert r["values"]["delta"] == pytest.approx(1.0, abs=0.03)
    assert abs(r["feedback"]["remaining"]) < 0.1
    sent = [m for m in fake.received if m["op"] == "send_action_goal"]
    assert sent == [
        {
            "op": "send_action_goal",
            "id": goal,
            "action": action,
            "action_type": kind,
            "args": {"theta": 1.0},
            "feedback": True,
        }
    ]
    # No result in time: the goal is cancelled by its id, then the wait fails.
    fake.silent.add(action)
    goal = client.send_action_goal(action, kind, {"theta": -1.0})
    with pytest.raises(
        TimeoutError, match=r"no result in 0\.2 s; the goal was cancelled"
    ):
        client.action_result(goal, timeout_s=0.2)
    assert fake.received[-1] == {
        "op": "cancel_action_goal",
        "id": goal,
        "action": action,
    }
    with pytest.raises(ValueError, match="is waiting for its result"):
        client.action_result(goal, timeout_s=1.0)
    # A cancelled goal's result comes with its status.
    fake.silent.clear()
    goal = client.send_action_goal(action, kind, {"theta": 3.0})
    client.cancel_action_goal(goal)
    r = client.action_result(goal, timeout_s=1.0)
    assert (r["status"], r["result"]) == ("canceled", False)


def test_a_lost_link_is_down_for_good():
    _, fake, client = graph()
    client.advertise("/turtle1/cmd_vel", "geometry_msgs/msg/Twist")
    fake.drop("reset by peer")
    client.pump()
    assert not client.connected and client.down_reason == "reset by peer"
    # Nothing leaves: the request is refused before it is sent.
    with pytest.raises(
        LinkDown, match=r"^the rosbridge link is down \(reset by peer\)$"
    ):
        client.call_service("/reset", EMPTY, timeout_s=1)
    with pytest.raises(LinkDown, match=r"down \(reset by peer\)"):
        client.publish("/turtle1/cmd_vel", {"linear": {"x": 0.0}})
    client.close()
    assert fake.closed


def test_the_websocket_transport_against_a_local_server():
    pytest.importorskip("websockets")
    from websockets.sync.server import serve

    def handler(ws):
        for text in ws:
            msg = json.loads(text)
            if msg["op"] == "subscribe":
                pose = {"x": 1.0, "y": 2.0, "theta": 0.5}
                ws.send(
                    json.dumps({"op": "publish", "topic": msg["topic"], "msg": pose})
                )
            elif msg["op"] == "call_service":
                # A stale reply first: the client matches by id.
                ws.send(
                    json.dumps(
                        {
                            "op": "service_response",
                            "id": "stale",
                            "values": {},
                            "result": True,
                        }
                    )
                )
                ws.send(
                    json.dumps(
                        {
                            "op": "service_response",
                            "id": msg["id"],
                            "service": msg["service"],
                            "values": {"ok": 1},
                            "result": True,
                        }
                    )
                )
            elif msg["op"] == "publish" and msg["topic"] == "/bye":
                ws.close()

    def until(cond, s=5.0):
        deadline = time.monotonic() + s
        while not cond() and time.monotonic() < deadline:
            time.sleep(0.01)
        return cond()

    with serve(handler, "127.0.0.1", 0) as server:
        port = server.socket.getsockname()[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        client = RosbridgeClient(WebSocketTransport(f"ws://127.0.0.1:{port}"))
        try:
            client.subscribe("/turtle1/pose", "turtlesim/msg/Pose")
            assert until(lambda: client.latest("/turtle1/pose") is not None)
            msg, stamp = client.latest("/turtle1/pose")
            assert (
                msg == {"x": 1.0, "y": 2.0, "theta": 0.5} and stamp <= time.monotonic()
            )
            assert client.call_service("/reset", EMPTY, timeout_s=5) == {"ok": 1}
            client.advertise("/bye", "std_msgs/msg/Empty")
            client.publish("/bye", {})
            # The server closed the connection: the client is down, and says so.
            assert until(lambda: not client.connected)
            assert "rosbridge closed the connection" in client.down_reason
        finally:
            client.close()
            server.shutdown()
    with pytest.raises(LinkDown, match="cannot reach rosbridge at ws://127.0.0.1:1"):
        WebSocketTransport("ws://127.0.0.1:1", open_timeout=2)
    with pytest.raises(ValueError, match=r"must be ws://HOST:PORT"):
        WebSocketTransport("http://127.0.0.1:9090")


def test_the_websocket_transport_never_goes_through_a_proxy(monkeypatch):
    # rosbridge is local or on the tailnet: a proxy the shell exports, with no no_proxy to spare the host, must not
    # carry the link (websockets 15 and later would route it through one by default).
    pytest.importorskip("websockets")
    from websockets.sync.server import serve

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        dead = f"http://127.0.0.1:{s.getsockname()[1]}"
    for name in ("http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.setenv(name, dead)
        monkeypatch.setenv(name.upper(), dead)
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)

    def handler(ws):
        for text in ws:
            msg = json.loads(text)
            if msg["op"] == "call_service":
                ws.send(
                    json.dumps(
                        {
                            "op": "service_response",
                            "id": msg["id"],
                            "values": {"ok": 1},
                            "result": True,
                        }
                    )
                )

    with serve(handler, "127.0.0.1", 0) as server:
        port = server.socket.getsockname()[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            client = RosbridgeClient(
                WebSocketTransport(f"ws://127.0.0.1:{port}", open_timeout=5)
            )
            try:
                assert client.call_service("/reset", EMPTY, timeout_s=5) == {"ok": 1}
            finally:
                client.close()
        finally:
            server.shutdown()


# ---- the ROS 2 graph (setup_robostack.sh) ----

ROBOSTACK = Path(es.__file__).resolve().parent / "setup_robostack.sh"


def _robostack(tmp_path: Path, cmd: str, **env: str):
    """setup_robostack.sh <cmd> over a workspace in tmp_path, with a stand-in pixi that exits at once and logs each
    call with the ROS settings it ran under; returns the process and the logged calls."""
    log = tmp_path / "pixi.log"
    log.unlink(missing_ok=True)
    pixi = tmp_path / "bin" / "pixi"
    pixi.parent.mkdir(exist_ok=True)
    pixi.write_text(
        "#!/usr/bin/env bash\n"
        'echo "$* | ROS_HOME=${ROS_HOME-unset}'
        ' ROS_AUTOMATIC_DISCOVERY_RANGE=${ROS_AUTOMATIC_DISCOVERY_RANGE-unset}"'
        f' >>"{log}"\n',
        encoding="utf-8",
    )
    pixi.chmod(0o755)
    # None of the ROS settings of the shell that runs the tests.
    base = {k: v for k, v in os.environ.items() if not k.startswith("ROS")}
    proc = subprocess.run(
        ["bash", str(ROBOSTACK), cmd],
        env={
            **base,
            "PATH": f"{pixi.parent}{os.pathsep}{os.environ['PATH']}",
            "ROS2_BRIDGE_WORKSPACE": str(tmp_path / "ws"),
            **env,
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    calls = log.read_text(encoding="utf-8").splitlines() if log.exists() else []
    return proc, calls


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash")
def test_setup_robostack_installs_the_ros2_verbs_and_starts_the_graph_in_its_workspace(
    tmp_path,
):
    proc, calls = _robostack(tmp_path, "install")
    assert proc.returncode == 0, proc.stderr
    (add,) = [c.split(" | ")[0].split() for c in calls if c.startswith("add ")]
    # The ros2 CLI that turtlesim and rosbridge_server pull in has no run or launch verb: start needs both.
    for package in (
        "ros-jazzy-turtlesim",
        "ros-jazzy-rosbridge-server",
        "ros-jazzy-ros2run",
        "ros-jazzy-ros2launch",
    ):
        assert package in add, add
    ws = tmp_path / "ws"
    (ws / "pixi.toml").write_text("", encoding="utf-8")
    # ROS's logs go to the workspace and its discovery stays on the host, unless the caller set either.
    for env, home, discovery in (
        ({}, f"{ws}/ros-home", "LOCALHOST"),
        (
            {
                "ROS_HOME": str(tmp_path / "mine"),
                "ROS_AUTOMATIC_DISCOVERY_RANGE": "SUBNET",
            },
            str(tmp_path / "mine"),
            "SUBNET",
        ),
    ):
        proc, calls = _robostack(tmp_path, "start", **env)
        # The stand-in nodes exit at once, and so does start.
        assert proc.returncode == 1 and "exited" in proc.stderr, proc.stderr
        runs = sorted(c for c in calls if c.startswith("run "))
        assert [r.split()[3:5] for r in runs] == [
            ["ros2", "launch"],
            ["ros2", "run"],
        ], runs
        for r in runs:
            assert r.endswith(
                f" | ROS_HOME={home} ROS_AUTOMATIC_DISCOVERY_RANGE={discovery}"
            ), r
        assert Path(home).is_dir()


# ---- a navigation stack (the profile's navigate role) ----


def nav_profile(**changes):
    tree = copy.deepcopy(BASE)
    tree["roles"]["navigate"] = {**NAVIGATE, **changes}
    return pr.parse_profile(tree)


def navigator(x=3.0, y=3.0, heading=0.0, **kw):
    f, fake, clock = facade(profile=kw.pop("profile", None) or nav_profile(), **kw)
    place(f, fake, clock, x, y, heading)
    return f, fake, clock


def cancels(fake):
    return [m for m in fake.received if m["op"] == "cancel_action_goal"]


def test_only_a_profile_with_a_navigation_action_serves_navigate_to():
    f, _, _ = facade()
    f._manifest_ready()
    assert "env.navigate_to" not in f._rpc and f.get_env_meta()["navigate"] is None
    assert "navigate_to" not in f._rpc["code.api"]("high")["available"]
    f, _, _ = navigator()
    f._manifest_ready()
    assert f.get_env_meta()["navigate"] == "/navigate_to_pose"
    assert "navigate_to" in f._rpc["code.api"]("high")["available"]
    assert f._has("navigate") and not f._has("lidar")


def test_the_stack_drives_to_the_point_and_this_server_only_watches():
    f, fake, _ = navigator()
    since = len(fake.twists)
    r = f.navigate_to(6.0, 7.0, 90)
    assert fake.nav_goals == [
        {
            "pose": {
                "header": {"frame_id": "map"},
                "pose": {
                    "position": {"x": 6.0, "y": 7.0},
                    "orientation": {
                        "x": 0.0,
                        "y": 0.0,
                        "z": pytest.approx(math.sqrt(0.5)),
                        "w": pytest.approx(math.sqrt(0.5)),
                    },
                },
            }
        }
    ]
    assert r["moved"]["navigation"] == "succeeded" and "stopped" not in r
    assert r["moved"]["distance_m"] == pytest.approx(5.0, abs=0.05)
    assert r["moved"]["remaining_m"] < 0.05
    pose = r["state"]["pose"]
    assert (pose["x"], pose["y"]) == (
        pytest.approx(6, abs=0.05),
        pytest.approx(7, abs=0.05),
    )
    assert pose["heading_deg"] == pytest.approx(90, abs=2)
    assert r["env_steps"] == 1 and "limits_applied" not in r
    # No velocity of this server's while the stack drives; a zero one after it.
    assert moving(fake, since) == [] and len(fake.twists) == since + 1
    assert cancels(fake) == []


def test_without_a_heading_the_robot_ends_facing_the_way_it_came():
    f, _, _ = navigator()
    r = f.navigate_to(3.0, 6.0)
    assert r["state"]["pose"]["heading_deg"] == pytest.approx(90, abs=2)


def test_a_feedback_without_the_distance_leaves_it_out():
    for profile in (nav_profile(remaining="no.such.field"), nav_profile()):
        if profile.navigate.fields["remaining"] == "distance_remaining":
            profile.navigate.fields.pop("remaining")
        f, _, _ = navigator(profile=profile)
        r = f.navigate_to(4.0, 3.0)
        assert r["moved"]["navigation"] == "succeeded"
        assert "remaining_m" not in r["moved"]


@pytest.mark.parametrize(
    "args, why",
    [
        ((11.0, 3.0), r"\(11.00, 3.00\) is outside the workspace .*nothing moved"),
        ((math.nan, 3.0), r"x must be a number"),
        ((3.0, "4"), r"y must be a number"),
        ((True, 3.0), r"x must be a number"),
        ((4.0, 3.0, math.inf), r"heading_deg must be a number"),
    ],
)
def test_a_bad_navigation_goal_is_refused_before_it_is_sent(args, why):
    f, fake, _ = navigator()
    with pytest.raises(ValueError, match=why):
        f.navigate_to(*args)
    assert fake.nav_goals == [] and f.state()["env_steps"] == 0


def test_navigation_needs_a_live_episode_a_fresh_pose_and_a_robot_inside():
    f, fake, clock = navigator()
    fake.freeze_pose = True
    clock.sleep(1.0)
    with pytest.raises(ValueError, match="stale pose"):
        f.navigate_to(4.0, 3.0)
    f, fake, _ = navigator(x=0.2)
    with pytest.raises(ValueError, match=r"the robot is at \(0.20, 3.00\), outside"):
        f.navigate_to(4.0, 3.0)
    assert fake.nav_goals == []
    f, fake, _ = navigator()
    f.stop_here()
    with pytest.raises(ValueError, match="the episode is over"):
        f.navigate_to(4.0, 3.0)
    assert fake.nav_goals == []


def test_a_stop_cancels_the_goal():
    f, fake, clock = navigator()
    clock.after(2.0, lambda: setattr(f, "stop_requested", lambda: True))
    r = f.navigate_to(8.0, 3.0)
    assert (r["stopped"], r["cancelled"]) == ("stop", True)
    assert r["moved"]["navigation"] == "canceled" and len(cancels(fake)) == 1
    assert 0.8 < r["moved"]["distance_m"] < 1.2


def test_a_goal_reached_while_it_is_cancelled_was_reached():
    f, fake, clock = navigator()
    fake.deaf = True
    clock.after(1.5, lambda: setattr(f, "stop_requested", lambda: True))
    r = f.navigate_to(4.0, 3.0)
    assert r["moved"]["navigation"] == "succeeded" and r["cancelled"] is True
    assert "stopped" not in r and len(cancels(fake)) == 1


def test_the_goal_is_cancelled_when_the_pose_goes_stale():
    f, fake, clock = navigator()
    clock.after(1.0, lambda: setattr(fake, "freeze_pose", True))
    r = f.navigate_to(8.0, 3.0)
    assert r["stopped"] == "no fresh pose" and len(cancels(fake)) == 1
    assert r["moved"]["navigation"] == "canceled"


def test_the_goal_is_cancelled_when_the_robot_leaves_the_workspace():
    f, fake, clock = navigator(x=1.0)
    # The stack takes a way of its own, out of the box.
    clock.after(0.2, lambda: fake.sim.nav.update(x=0.0, y=3.0))
    r = f.navigate_to(8.0, 3.0)
    assert r["stopped"] == "workspace" and len(cancels(fake)) == 1
    assert fake.sim.x > 0.4


@pytest.mark.parametrize(
    "knob, value, why",
    [
        (
            "nav_speed",
            1.5,
            r"limits: .*drives at 1\.\d\d m/s, above max_linear_mps \(1 m/s\)",
        ),
        (
            "nav_turn",
            2.5,
            r"limits: .*drives at 2\.\d\d rad/s, above max_angular_radps \(1.5 rad/s\)",
        ),
    ],
)
def test_a_stack_over_the_limits_is_cancelled_and_counted(knob, value, why):
    f, fake, _ = navigator(heading=math.pi / 2 if knob == "nav_turn" else 0.0)
    setattr(fake.sim, knob, value)
    r = f.navigate_to(8.0, 3.0, 180) if knob == "nav_speed" else f.navigate_to(3.0, 1.0)
    assert re.search(why, r["stopped"]), r["stopped"]
    assert r["limits"]["refused"] == 1 and len(cancels(fake)) == 1


def test_a_stack_that_speeds_up_on_the_way_is_judged_by_its_latest_poses():
    f, fake, clock = navigator()
    clock.after(6.0, lambda: setattr(fake.sim, "nav_speed", 1.5))
    r = f.navigate_to(9.9, 3.0)
    assert r["stopped"].startswith("limits: ") and len(cancels(fake)) == 1
    # Half a second of it, not the whole way's average.
    assert r["moved"]["distance_m"] < 4.5


def test_a_stack_at_the_limits_is_left_alone():
    f, fake, _ = navigator()
    fake.sim.nav_speed, fake.sim.nav_turn = 1.0, 1.5
    r = f.navigate_to(8.0, 8.0, -90)
    assert r["moved"]["navigation"] == "succeeded" and r["limits"]["refused"] == 0


def test_a_goal_that_takes_too_long_is_cancelled(monkeypatch):
    monkeypatch.setattr(es, "NAVIGATE_S", 3.0)
    f, fake, clock = navigator()
    t0 = clock()
    r = f.navigate_to(9.0, 3.0)
    assert r["stopped"] == "timeout" and len(cancels(fake)) == 1
    assert 3.0 <= clock() - t0 < 3.5


def test_what_the_stack_says_is_passed_on():
    f, fake, _ = navigator()
    fake.nav_status = 6
    r = f.navigate_to(8.0, 3.0)
    assert (r["stopped"], r["moved"]["navigation"]) == ("navigation aborted", "aborted")
    f, fake, _ = navigator()
    fake.failing["/navigate_to_pose"] = "no action server"
    r = f.navigate_to(8.0, 3.0)
    assert r["moved"]["navigation"] == "refused"
    assert (
        r["stopped"].startswith("navigation refused: ")
        and "no action server" in r["stopped"]
    )


def test_a_stack_that_does_not_confirm_its_stop_is_said_so():
    f, fake, clock = navigator()
    fake.deaf = True
    clock.after(1.0, lambda: setattr(f, "stop_requested", lambda: True))
    t0 = clock()
    r = f.navigate_to(9.9, 3.0)
    assert r["stopped"] == "stop; the navigation stack did not confirm that it stopped"
    assert (r["cancelled"], r["moved"]["navigation"]) == (True, "unknown")
    assert clock() - t0 < es.CANCEL_S + 2
    # It may still drive, so the episode is over: no second driver.
    assert r["truncated"] and r["ended"] == "navigation not confirmed stopped"
    with pytest.raises(ValueError, match="the episode is over"):
        f.move_ahead(1.0)


def test_a_lost_link_ends_the_wait():
    f, fake, clock = navigator()
    clock.after(1.0, lambda: fake.drop("gone"))
    r = f.navigate_to(8.0, 3.0)
    assert (
        r["stopped"]
        == "link down (gone); the navigation stack did not confirm that it stopped"
    )
    assert r["moved"]["navigation"] == "unknown"


def test_a_pose_that_cannot_be_read_cancels_the_goal(monkeypatch):
    f, fake, clock = navigator()

    def broken():
        raise ValueError("no field x")

    clock.after(1.0, lambda: monkeypatch.setattr(f, "_pose", broken))
    with pytest.raises(ValueError, match="no field x"):
        f.navigate_to(8.0, 3.0)
    assert len(cancels(fake)) == 1


def test_a_program_navigates_within_its_travel_budget():
    f, fake, _ = navigator()
    assert f._code_move_m("env.navigate_to", {"x": 6.0, "y": 7.0}) == pytest.approx(
        5, abs=0.01
    )
    assert f._code_move_m("env.move_ahead", {"distance": 2.0}) == 2.0
    assert f._code_move_m("env.turn", {"degrees": 90}) == 0.0
