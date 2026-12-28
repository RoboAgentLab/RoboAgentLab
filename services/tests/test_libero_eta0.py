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
"""An ETA0 model's action and observation on LIBERO: the checks, the interpolation, one segment, the texts."""

from __future__ import annotations

import base64
import io
import json

import numpy as np
import pytest

pytest.importorskip("scipy")
pytest.importorskip("PIL")

from pi_embodied_services.robots.libero import eta0  # noqa: E402

IDENTITY = [1.0, 0.0, 0.0, 0.0]
POSE = {"position_m": [0.5, 0.0, 0.3], "quaternion_wxyz": IDENTITY}


def move(**changes):
    action = {
        "stage": "move_to",
        "observation_id": "view0-tick0",
        "delta_position_mm": [100, 0, -50],
        "delta_rotation_vector_deg": [0, 0, 90],
        "gripper_command": "open",
        "horizon_ticks": 5,
    }
    return {**action, **changes}


def trajectory(knots, n=3, **changes):
    action = {
        "stage": "motion_traj",
        "schema_version": "interactive-keynodes-mm-rotvec-v1",
        "observation_id": "view0-tick0",
        "coordinate_frame": "robot0_base",
        "control_hz": 20,
        "horizon_ticks": n,
        "gripper_command": "close",
        "knots": knots,
    }
    return {**action, **changes}


def knot(tick, xyz=(500, 0, 300), rotvec=(0, 0, 0)):
    return {
        "tick": tick,
        "position_base_mm": list(xyz),
        "rotation_vector_deg": list(rotvec),
    }


def test_move_to_is_a_change_from_the_measured_pose_along_the_base_axes():
    start = {
        "position_m": [0.5, 0.0, 0.3],
        "quaternion_wxyz": [0.0, 1.0, 0.0, 0.0],
    }  # the tool points down
    made = eta0.to_controller(move(), "view0-tick0", start)
    first, last = made["knots"]
    assert (first["tick"], last["tick"]) == (0, 4) and first[
        "position_base_m"
    ] == start["position_m"]
    assert np.allclose(last["position_base_m"], [0.6, 0.0, 0.25])
    # 90 degrees about the base's z, applied on the left: R_target = R_delta @ R_current.
    want = eta0.quaternion_to_matrix(
        [np.sqrt(0.5), 0, 0, np.sqrt(0.5)]
    ) @ eta0.quaternion_to_matrix(start["quaternion_wxyz"])
    assert np.allclose(eta0.quaternion_to_matrix(last["quaternion_wxyz"]), want)
    assert made["schema_version"] == eta0.VERSION and made["gripper_command"] == "open"
    # One step: the goal alone, at tick 0.
    assert [
        k["tick"]
        for k in eta0.to_controller(move(horizon_ticks=1), "view0-tick0", start)[
            "knots"
        ]
    ] == [0]


def test_a_trajectory_is_interpolated_on_a_line_and_by_slerp():
    made = eta0.to_controller(
        trajectory([knot(0), knot(4, (500, 200, 300), (0, 0, 90))], n=5),
        "view0-tick0",
        POSE,
    )
    poses = eta0.expand(made)
    assert len(poses) == 5 and all(p["gripper_command"] == "close" for p in poses)
    assert np.allclose([p["position_m"][1] for p in poses], [0, 0.05, 0.1, 0.15, 0.2])
    half = poses[2]["quaternion_wxyz"]
    assert np.allclose(
        half, [np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)]
    )  # 45 degrees, not half the vector's sum
    # After the last knot's tick nothing moves on; between two knots at ticks 0 and 1 of 2 there is no middle.
    assert eta0.expand(
        eta0.to_controller(trajectory([knot(0)], n=1), "view0-tick0", POSE)
    )[0]["position_m"] == [
        0.5,
        0.0,
        0.3,
    ]


@pytest.mark.parametrize(
    ("action", "said"),
    [
        (move(horizon_ticks=61), "horizon_ticks must be an integer from 1 to 60"),
        (move(horizon_ticks=0), "horizon_ticks must be an integer from 1 to 60"),
        (move(horizon_ticks=5.0), "horizon_ticks must be an integer from 1 to 60"),
        (move(speed=1), "move_to requires the six documented fields"),
        (move(delta_position_mm=[1, 2]), "expected a finite numeric three-vector"),
        (
            move(delta_position_mm=[1, 2, float("nan")]),
            "expected a finite numeric three-vector",
        ),
        (
            move(delta_rotation_vector_deg=[0, 0, 181]),
            "rotation vector must use the principal degree branch",
        ),
        (move(gripper_command="squeeze"), "gripper_command"),
        (
            move(delta_position_mm=[1600, 0, 0]),
            "goal is outside the declared +/-2000 mm workspace bounds",
        ),
        (move(stage="jump"), "available actions are move_to, motion_traj and finish"),
        (
            trajectory([knot(0), knot(2)], schema_version="v0"),
            "unsupported millimetre/degree trajectory schema",
        ),
        (
            trajectory([{**knot(0), "extra": 1}, knot(2)]),
            "trajectory knot fields do not match the documented schema",
        ),
        (trajectory([knot(1), knot(2)]), "knots_must_cover_zero_to_horizon_minus_one"),
        (trajectory([knot(0), knot(1)]), "knots_must_cover_zero_to_horizon_minus_one"),
        (trajectory([knot(0), knot(0), knot(2)]), "knot_ticks_strictly_increasing"),
        (trajectory([knot(0), knot(2)], control_hz=10), "control_hz_must_be_20"),
        (
            trajectory([knot(0), knot(2)], coordinate_frame="world"),
            "motion_traj_coordinate_frame",
        ),
        (trajectory([]), "knots_length"),
        (
            trajectory([knot(0), knot(2)], observation_id="view9-tick0"),
            "stale_observation",
        ),
    ],
)
def test_an_action_that_is_not_one_is_refused_in_the_harness_words(action, said):
    with pytest.raises(ValueError, match=f"^{said.replace('+', '[+]')}$"):
        eta0.to_controller(action, "view0-tick0", POSE)


class Arm:
    """An arm that reaches a fraction of the way to each goal, and counts its steps."""

    def __init__(self, gain=1.0, ends_after=None):
        self.pose = {"position_m": [0.5, 0.0, 0.3], "quaternion_wxyz": list(IDENTITY)}
        self.gain, self.ends_after, self.steps = gain, ends_after, 0

    def measure(self):
        return self.pose

    def step(self, goal):
        position = np.asarray(self.pose["position_m"])
        position = position + self.gain * (np.asarray(goal["position_m"]) - position)
        self.pose = {
            "position_m": position.tolist(),
            "quaternion_wxyz": goal["quaternion_wxyz"],
        }
        self.steps += 1
        return {
            "position_m": goal["position_m"],
            "quaternion_wxyz": goal["quaternion_wxyz"],
        }

    def live(self):
        return self.ends_after is None or self.steps < self.ends_after


def test_a_segment_runs_its_steps_and_says_where_the_arm_is():
    arm = Arm()
    made = eta0.to_controller(
        move(delta_rotation_vector_deg=[0, 0, 0]), "view0-tick0", arm.pose
    )
    told = eta0.run_segment(made, arm.measure, arm.step, arm.live)
    assert arm.steps == 5 and told["termination"] == "path_complete"
    assert (
        told["requested_ticks"],
        told["executed_ticks"],
        told["next_tick"],
        told["last_executed_tick"],
    ) == (
        5,
        5,
        5,
        4,
    )
    assert (
        told["elapsed_sim_seconds"] == 0.25
        and told["remaining_knots"] == []
        and told["completed_knot_count"] == 2
    )
    assert told["before_eef_pose_base"]["position_m"] == [0.5, 0.0, 0.3]
    assert np.allclose(told["actual_eef_pose_base"]["position_m"], [0.6, 0.0, 0.25])
    assert (
        told["final_pose_within_tolerance"] is True and told["grasp_verified"] is False
    )
    # The model reads millimetres under ..._mm names, at every depth.
    public = eta0.public_mm(told)
    assert np.allclose(public["actual_eef_pose_base"]["position_mm"], [600, 0, 250])
    assert (
        public["final_goal_error"]["position_error_mm"] == 0
        and "position_m" not in public["requested_final_pose"]
    )
    assert json.loads(json.dumps(public)) == public


def test_a_segment_stops_where_the_arm_is_too_far_behind_or_the_episode_ends():
    arm = Arm(gain=0.0)  # held: it does not move at all
    made = eta0.to_controller(
        trajectory([knot(0), knot(59, (500, 590, 300))], n=60, gripper_command="hold"),
        "view0-tick0",
        arm.pose,
    )
    told = eta0.run_segment(made, arm.measure, arm.step, arm.live)
    # The goal moves 10 mm a step: at tick 19 it is 190 mm ahead, more than the 180 allowed.
    assert (
        told["termination"] == "tracking_lag_reobserve"
        and told["executed_ticks"] == 19 == arm.steps
    )
    assert told["next_tick"] == 19 and told["final_pose_within_tolerance"] is False
    assert [k["tick"] for k in told["remaining_knots"]] == [59] and told[
        "completed_knot_count"
    ] == 1
    arm = Arm(ends_after=2)
    told = eta0.run_segment(
        eta0.to_controller(move(), "view0-tick0", arm.pose),
        arm.measure,
        arm.step,
        arm.live,
    )
    assert (
        told["termination"] == "episode_ended"
        and told["executed_ticks"] == 2
        and told["next_tick"] == 2
    )
    arm = Arm(ends_after=0)
    told = eta0.run_segment(
        eta0.to_controller(move(), "view0-tick0", arm.pose),
        arm.measure,
        arm.step,
        arm.live,
    )
    assert (
        told["executed_ticks"] == 0
        and told["last_executed_tick"] is None
        and told["last_applied_goal_pose"] is None
    )


def measured():
    # A camera 0.5 m above the tool, looking straight down at it (OpenGL axes: -z forward, +y up).
    looking_down = np.eye(3)
    camera = eta0.camera_contract([0.5, 0.0, 0.8], looking_down, 60.0)
    return {
        "pose": POSE,
        "applied": None,
        "tcp_base_m": [0.5, 0.0, 0.3],
        "gripper_open_width_m": 0.08,
        "cameras": {"external": camera, "wrist": camera},
        "pads_base_m": [[0.5, 0.04, 0.3], [0.5, -0.04, 0.3]],
    }


def test_the_calibration_puts_a_base_point_on_the_turned_picture():
    camera = measured()["cameras"]["wrist"]
    k, t = (
        np.array(camera["K_image_px"]),
        np.array(camera["T_robot_base_from_camera_optical"]),
    )
    assert camera["image_size_wh"] == [512, 512] and k[0, 0] < 0 < k[1, 1]

    def pixel(point):
        optical = np.linalg.inv(t) @ [*point, 1.0]
        u, v, w = k @ optical[:3]
        return u / w, v / w

    assert np.allclose(
        pixel([0.5, 0.0, 0.3]), [255.5, 255.5]
    )  # on the axis: the picture's middle
    # The optical frame's x is the base's x here; the turned picture mirrors it, so +x in the base is to the left.
    assert pixel([0.6, 0.0, 0.3])[0] < 255.5
    assert np.isclose(pixel([0.5, 0.0, 0.3 + 1e-9])[1], 255.5)


def test_the_model_reads_two_pictures_and_the_state_in_millimetres():
    rendered = {
        name: np.full((512, 512, 3), 90, dtype=np.uint8) for name in eta0.CAMERAS
    }
    rendered["external"][0, 0] = [
        255,
        0,
        0,
    ]  # the top left corner ends at the bottom right
    frames, notice = eta0.pictures(rendered, measured(), "view3-tick40")
    from PIL import Image

    external = np.asarray(Image.open(io.BytesIO(base64.b64decode(frames["external"]))))
    wrist = np.asarray(
        Image.open(io.BytesIO(base64.b64decode(frames["wrist_overlay"])))
    )
    assert external.shape == (512, 512, 3) and external[-1, -1].tolist() == [255, 0, 0]
    assert (external[:-1, :-1] == 90).all()  # nothing is drawn on the external picture
    assert (
        wrist.shape == (512, 512, 3) and (wrist != 90).any(axis=2).sum() > 500
    )  # axes, ticks and the title bar
    assert notice.startswith(
        "Robot-only overlay: origin is measured gripper0_grip_site. Red +X, green +Y,"
    )
    assert (
        "robot0_base directions" in notice
        and "(view3-tick40)" in notice
        and "White line joins" in notice
    )

    previous = {
        "termination": "path_complete",
        "actual_eef_pose_base": POSE,
        "final_goal_error": {"position_error_m": 0.001},
    }
    read = eta0.state(measured(), previous)
    assert list(read) == [
        "eef_pose_base",
        "rotation_vector_deg",
        "gripper_open_width_mm",
        "previous_execution",
        "cameras",
    ]
    assert read["eef_pose_base"] == {
        "position_mm": [500.0, 0.0, 300.0],
        "quaternion_wxyz": IDENTITY,
    }
    assert (
        read["rotation_vector_deg"] == [0.0, 0.0, 0.0]
        and read["gripper_open_width_mm"] == 80.0
    )
    assert read["previous_execution"]["final_goal_error"] == {"position_error_mm": 1.0}
    assert eta0.state(measured(), None)["previous_execution"] is None
    camera = read["cameras"]["wrist"]
    assert list(camera) == [
        "K_image_px",
        "image_size_wh",
        "T_robot_base_from_camera_optical_mm",
    ]
    assert np.allclose(
        np.array(camera["T_robot_base_from_camera_optical_mm"])[:3, 3], [500, 0, 800]
    )
    text = eta0.context("pick up the bowl", "view3-tick40", read, notice)
    assert text.startswith(
        '{"task": "pick up the bowl", "observation_id": "view3-tick40", "reference_frame": "robot0_base", '
    )
    assert list(json.loads(text)) == [
        "task",
        "observation_id",
        "reference_frame",
        "measured_state",
        "overlay_notice",
    ]


class Sim:
    """RLinf's LiberoEnv with a worker that answers as eta0.on_worker's does: the arm reaches each goal it is given."""

    task_descriptions = ["pick up the bowl"]

    def __init__(self, gain=1.0, ends_at=None):
        self.pose = {"position_m": [0.5, 0.0, 0.3], "quaternion_wxyz": list(IDENTITY)}
        self.gain, self.ends_at = gain, ends_at
        self.goal, self.applied, self.actions = None, None, []
        self.workers = [self]

    @property
    def env(self):
        return self

    @property
    def current_raw_obs(self):
        return [
            {
                "robot0_eef_pos": np.asarray(self.pose["position_m"]),
                "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
                "robot0_gripper_qpos": np.array([0.04, -0.04]),
            }
        ]

    def env_call(self, name, args=(), kwargs=None, target="self"):
        if name == "eta0_goal":
            self.goal = args[0]
            return {}
        assert name == "eta0_measure"
        now = {"pose": self.pose, "applied": self.applied}
        self.applied = None
        return (
            now
            if args and args[0] is False
            else {**measured(), **now, "tcp_base_m": self.pose["position_m"]}
        )

    def _out(self):
        image = np.zeros((1, 4, 4, 3), dtype=np.uint8)
        done = self.ends_at is not None and len(self.actions) >= self.ends_at
        obs = {
            "main_images": image,
            "wrist_images": image,
            "states": np.zeros((1, 8), dtype=np.float32),
        }
        return obs, {"episode": {"success_once": np.array([done])}}

    def reset(self):
        return self._out()

    def step(self, action):
        self.actions.append(np.asarray(action, dtype=np.float64).reshape(7).tolist())
        if self.goal is not None:
            position = np.asarray(self.pose["position_m"])
            position = position + self.gain * (
                np.asarray(self.goal["position_m"]) - position
            )
            self.pose = {
                "position_m": position.tolist(),
                "quaternion_wxyz": self.goal["quaternion_wxyz"],
            }
            self.applied, self.goal = (
                {k: self.goal[k] for k in ("position_m", "quaternion_wxyz")},
                None,
            )
        obs, info = self._out()
        no = np.zeros(1, dtype=bool)
        return obs, np.zeros(1), no, no, info

    def render_camera(self, camera_name, height, width, depth):
        return np.full((height, width, 3), 90, dtype=np.uint8)


def done(out):
    """What a segment did, from the text the model reads of it."""
    assert out["execution"].startswith('{"execution": {"termination": "')
    return json.loads(out["execution"])["execution"]


def facade(**scene):
    from pi_embodied_services.robots.libero.env_server import LiberoEnvFacade

    f = LiberoEnvFacade(Sim(**scene), meta={"suite": "libero_goal"}, eta0_tools=True)
    f.reset()
    return f


def test_the_env_server_serves_them_only_with_the_flag():
    from pi_embodied_services.robots.libero.env_server import LiberoEnvFacade

    f = LiberoEnvFacade(Sim(), meta={})
    assert not [m for m in f._rpc if "eta0" in m] and f.get_env_meta()["eta0"] is False
    f = facade()
    assert {"env.eta0_observe", "env.eta0_segment"} <= set(f._rpc) and f.get_env_meta()[
        "eta0"
    ] is True


def test_a_segment_runs_from_the_observation_it_names_and_gives_the_next_one():
    f = facade()
    first = f.eta0_observe()
    assert first["observation_id"] == "view0-tick0" and set(first["frames"]) == {
        "external",
        "wrist_overlay",
    }
    read = json.loads(first["context"])
    assert (
        read["task"] == "pick up the bowl"
        and read["measured_state"]["previous_execution"] is None
    )
    out = f._rpc["env.eta0_segment"](
        move(delta_rotation_vector_deg=[0, 0, 0], gripper_command="close")
    )
    sim = f._env
    # Five control steps: no change is asked of the controller (its goal is written), the gripper closes throughout.
    assert (
        sim.actions == [[0, 0, 0, 0, 0, 0, 1.0]] * 5
        and out["steps_used"] == 5
        and f._grip == 1.0
    )
    assert done(out)["termination"] == "path_complete" and "rejected" not in out
    assert np.allclose(done(out)["actual_eef_pose_base"]["position_mm"], [600, 0, 250])
    following = out["observation"]
    assert following["observation_id"] == "view1-tick5"
    read = json.loads(following["context"])["measured_state"]
    assert read["previous_execution"] == done(out) and np.allclose(
        read["eef_pose_base"]["position_mm"], [600, 0, 250]
    )
    # The next segment starts from where the arm is measured now, and a held gripper keeps the last command.
    out = f.eta0_segment(
        move(
            observation_id="view1-tick5",
            delta_position_mm=[0, 0, 10],
            gripper_command="hold",
            horizon_ticks=2,
        )
    )
    assert np.allclose(done(out)["actual_eef_pose_base"]["position_mm"], [600, 0, 260])
    assert sim.actions[-1] == [0, 0, 0, 0, 0, 0, 0.0] and f._grip == 1.0
    assert out["observation"]["observation_id"] == "view2-tick7"
    f.reset()
    assert f.eta0_observe()["observation_id"] == "view0-tick0"


def test_an_action_that_is_refused_takes_no_step_and_an_observation_takes_one_segment():
    f = facade()
    assert (
        f.eta0_segment(move())["rejected"] == "stale or missing observation_id"
    )  # nothing observed yet
    f.eta0_observe()
    for action, said in [
        (move(observation_id="view7-tick0"), "stale or missing observation_id"),
        ("up", "stale or missing observation_id"),
        (move(horizon_ticks=99), "horizon_ticks must be an integer from 1 to 60"),
        (
            {"stage": "finish", "observation_id": "view0-tick0", "horizon_ticks": 1},
            "available actions are move_to, motion_traj and finish",
        ),
    ]:
        out = f.eta0_segment(action)
        assert (
            out["rejected"] == said
            and out["steps_used"] == 0
            and "observation" not in out
        )
    assert f._env.actions == []
    assert "rejected" not in f.eta0_segment(
        move()
    )  # the observation is still the current one after a refusal
    assert (
        f.eta0_segment(move())["rejected"] == "stale or missing observation_id"
    )  # and is spent by its segment
    assert len(f._env.actions) == 5


def test_a_segment_ends_with_the_episode():
    f = facade(ends_at=3)
    f.eta0_observe()
    out = f.eta0_segment(move())
    assert (
        out["steps_used"] == 3
        and out["terminated"] is True
        and "observation" not in out
    )
    assert (
        done(out)["termination"] == "episode_ended" and done(out)["executed_ticks"] == 3
    )
    # Its observation is spent, though no other followed it.
    assert f.eta0_segment(move())["rejected"] == "stale or missing observation_id"


def test_the_startup_self_check_accepts_the_two_methods_with_and_without_the_flag():
    # serve() runs this before the first request: a served method the manifest does not name stops the server.
    from pi_embodied_services.robots.libero.env_server import LiberoEnvFacade

    for f in (
        facade(),
        LiberoEnvFacade(Sim(), meta={}),
        LiberoEnvFacade(Sim(), meta={}, setpoints=True),
    ):
        f._manifest_ready()
        assert f.manifest["robot"] == "libero"
