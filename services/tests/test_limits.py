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

"""The shared declarative limit filter (components/limits.py): the spec, one decision per kind of command, refuse
and clamp, expiry on a fake clock, and the files it is read from."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from pi_embodied_services.components.limits import Limits, load_limits, parse_spec


class Clock:
    """A fake clock: the filter reads ``now``, the test moves it."""

    def __init__(self, now=100.0):
        self.now = now

    def __call__(self):
        return self.now


def both(spec, **kw):
    return Limits(spec, mode="refuse", **kw), Limits(spec, mode="clamp", **kw)


# ---- vector actions ----


def test_an_action_inside_the_box_passes_as_given():
    refuse, clamp = both({"action_low": -1, "action_high": 1})
    a = np.array([0.5, -0.5], np.float32)
    for f in (refuse, clamp):
        d = f.check_action(a)
        assert (d.verdict, d.reason) == ("ok", "within the limits")
        assert d.command is a


def test_an_action_outside_the_box_is_refused_or_clamped_to_it():
    refuse, clamp = both({"action_low": [-1, -0.5], "action_high": [1, 0.5]})
    a = np.array([0.2, 0.9], np.float32)
    d = refuse.check_action(a)
    assert d.verdict == "refused" and d.command is None
    assert d.reason == "action[1] = 0.9 is outside the limits' [-0.5, 0.5]"
    d = clamp.check_action(a)
    assert d.verdict == "clamped"
    # The form it came in: a float32 array of the same shape.
    assert d.command.dtype == np.float32 and d.command.shape == (2,)
    assert d.command.tolist() == pytest.approx([0.2, 0.5])
    assert d.reason == "clamped: action[1] = 0.9 to 0.5 (the limits' [-0.5, 0.5])"
    # A list stays a list.
    assert clamp.check_action([3.0, -3.0]).command == [1.0, -0.5]


def test_one_side_of_the_box_leaves_the_other_open():
    refuse, clamp = both({"action_high": 2})
    assert refuse.check_action([-1e9]).verdict == "ok"
    assert (
        refuse.check_action([2.5]).reason
        == "action[0] = 2.5 is outside the limits' [-inf, 2]"
    )
    assert clamp.check_action([2.5]).command == [2.0]


def test_float_noise_at_a_bound_is_inside_it():
    refuse, _ = both({"action_low": -0.1, "action_high": 0.1})
    # float32(0.1) reads a little above 0.1.
    assert refuse.check_action(np.array([0.1, -0.1], np.float32)).verdict == "ok"
    assert refuse.check_action([0.1001]).verdict == "refused"


def test_the_delta_cap_holds_each_change_from_the_previous_action():
    refuse, clamp = both({"action_max_delta": [0.5, 0.1]})
    prev = np.array([0.0, 0.0])
    assert refuse.check_action([0.5, 0.1], prev).verdict == "ok"
    d = refuse.check_action([0.4, -0.3], prev)
    assert d.verdict == "refused"
    assert (
        d.reason
        == "action[1] changes by -0.3 from the previous action; the limit is 0.1 per step"
    )
    d = clamp.check_action([0.9, -0.3], prev)
    assert d.verdict == "clamped" and d.command == pytest.approx([0.5, -0.1])
    assert d.reason == (
        "clamped: action[0] = 0.9 to 0.5 (at most 0.5 from the previous action); "
        "action[1] = -0.3 to -0.1 (at most 0.1 from the previous action)"
    )
    # The first action of a run has no previous one.
    assert refuse.check_action([9.0, 9.0]).verdict == "ok"


def test_the_change_allows_the_float_noise_of_large_actions():
    # Float32 actions near 1000 are off their decimal values by up to 3e-5 each: exactly the cap apart, they read
    # 0.30005 apart, past the cap by more than the cap's own share of noise.
    refuse, clamp = both({"action_max_delta": 0.3})
    prev = np.array([1000.1, 1000.0], np.float32)
    at_cap = np.array([1000.4, 1000.0], np.float32)
    assert float(at_cap[0]) - float(prev[0]) > 0.3 + 1e-6
    for f in (refuse, clamp):
        assert f.check_action(at_cap, prev).verdict == "ok"
    past = np.array([1000.41, 1000.0], np.float32)
    assert refuse.check_action(past, prev).reason == (
        "action[0] changes by 0.309998 from the previous action; the limit is 0.3 per step"
    )
    d = clamp.check_action(past, prev)
    assert d.verdict == "clamped" and d.command[0] == pytest.approx(1000.4, abs=1e-3)
    # Small actions keep the absolute allowance: 1e-5 past the cap is past it.
    assert refuse.check_action([0.30001], [0.0]).verdict == "refused"


def test_box_and_delta_together_clamp_into_the_box():
    _, clamp = both({"action_low": -1, "action_high": 1, "action_max_delta": 0.5})
    # Clamped to the box first (1.0), then to at most 0.5 from 0.8.
    assert clamp.check_action([3.0], [0.8]).command == [1.0]
    assert clamp.check_action([-3.0], [0.8]).command == pytest.approx([0.3])
    # A previous action outside the box (it ran before the limits) never pulls the next one out of it.
    assert clamp.check_action([5.0], [4.0]).command == [1.0]


def test_a_malformed_action_is_refused_in_either_mode():
    for f in both(
        {"action_low": [-1, -1], "action_high": [1, 1], "action_max_delta": 1}
    ):
        assert (
            f.check_action([0.0, float("nan")]).reason
            == "the action holds a number that is not finite"
        )
        assert (
            f.check_action([0.0]).reason
            == "the command has 1 numbers; the limits' action_low has 2"
        )
        assert f.check_action("go").reason == "the action is not a list of numbers"
        assert (
            f.check_action([0, 0], [0]).reason
            == "the previous action has 1 numbers, not 2"
        )
        assert all(f.check_action(a).verdict == "refused" for a in ([], [[0, 0, 0]]))


def test_more_than_three_clamped_elements_are_counted_not_named():
    _, clamp = both({"action_high": 0})
    d = clamp.check_action([1, 2, 3, 4, 5])
    assert d.reason.endswith("action[2] = 3 to 0 (the limits' [-inf, 0]); and 2 more")


# ---- position targets ----


def test_the_workspace_box_and_the_z_floor():
    refuse, clamp = both(
        {
            "workspace_min": [0, -0.5, 0],
            "workspace_max": [0.8, 0.5, 0.6],
            "z_floor_m": 0.05,
        }
    )
    assert refuse.check_target([0.4, 0.0, 0.3]) == clamp.check_target([0.4, 0.0, 0.3])
    assert refuse.check_target([0.4, 0.0, 0.3]).verdict == "ok"
    d = refuse.check_target([0.9, 0.0, 0.3])
    assert (
        d.reason == "the target's x = 0.9 m is outside the workspace box's [0, 0.8] m"
    )
    d = refuse.check_target([0.4, 0.0, 0.02])
    assert d.reason == "the target's z = 0.02 m is below the z floor 0.05 m"
    d = clamp.check_target(np.array([0.9, -0.7, 0.02]))
    assert d.verdict == "clamped"
    position, rotation = d.command
    assert position.tolist() == pytest.approx([0.8, -0.5, 0.05]) and rotation is None
    assert d.reason == (
        "clamped: x 0.9 to 0.8 m (the workspace box); y -0.7 to -0.5 m (the workspace box); "
        "z 0.02 to 0.05 m (the z floor)"
    )


def test_the_per_call_move_and_turn_caps():
    refuse, clamp = both({"max_move_m": 0.1, "max_rotate_rad": 0.5})
    here = [0.0, 0.0, 0.5]
    assert (
        refuse.check_target(
            [0.06, 0.08, 0.5], current=here, rotation=[0, 0, 0.5]
        ).verdict
        == "ok"
    )
    d = refuse.check_target([0.3, 0.4, 0.5], current=here)
    assert (
        d.reason
        == "the target is 0.5 m from the current position; the limit is 0.1 m per call (max_move_m)"
    )
    d = refuse.check_target([0.0, 0.0, 0.5], current=here, rotation=[0.6, 0.8, 0])
    assert (
        d.reason
        == "the rotation turns 1 rad; the limit is 0.5 rad per call (max_rotate_rad)"
    )
    d = clamp.check_target([0.3, 0.4, 0.5], current=here, rotation=[0.6, 0.8, 0])
    position, rotation = d.command
    # Shortened along the same line, and the turn about the same axis.
    assert position == pytest.approx([0.06, 0.08, 0.5])
    assert rotation == pytest.approx([0.3, 0.4, 0.0])
    # Without the current position a per-call cap cannot hold: refused in both modes.
    for f in (refuse, clamp):
        d = f.check_target([0.0, 0.0, 0.5])
        assert d.verdict == "refused" and "needs the current position" in d.reason


def test_the_altitude_band_and_the_geofence():
    # PEACE's numbers: an altitude band of [1, 50] m and a geofence of 500 m from home.
    refuse, clamp = both({"altitude_min_m": 1, "altitude_max_m": 50, "geofence_m": 500})
    assert refuse.check_target([-499.0, 499.0, 1.0]).verdict == "ok"
    assert (
        refuse.check_target([0, 0, 60]).reason
        == "the target's z = 60 m is outside the altitude band [1, 50] m"
    )
    assert refuse.check_target([0, 0, 0.5]).verdict == "refused"
    d = refuse.check_target([0.0, -600.0, 10.0])
    assert (
        d.reason
        == "the target's y = -600 m is outside the geofence (|y| at most 500 m from home)"
    )
    position, _ = clamp.check_target([700.0, -600.0, 80.0]).command
    assert position == [500.0, -500.0, 50.0]


def test_a_malformed_target_is_refused():
    for f in both({"geofence_m": 10}):
        assert f.check_target([0, 0]).reason == "the target has 2 numbers, not 3"
        assert f.check_target([0, 0, float("inf")]).verdict == "refused"


# ---- joint targets ----


def test_the_joint_step_cap():
    refuse, clamp = both({"max_joint_step_rad": [0.1, 0.2]})
    assert refuse.check_joints([0.1, -0.2], [0.0, 0.0]).verdict == "ok"
    d = refuse.check_joints([0.1, -0.3], [0.0, 0.0])
    assert (
        d.reason
        == "joint 1 moves 0.3 rad; the limit is 0.2 rad per call (max_joint_step_rad)"
    )
    d = clamp.check_joints(np.array([0.5, -0.3]), np.array([0.0, 0.0]))
    assert d.command.tolist() == pytest.approx([0.1, -0.2])
    assert refuse.check_joints([0.1, 0.0, 0.0], [0.0, 0.0, 0.0]).verdict == "refused"


def test_the_joint_speed_cap_needs_the_move_time():
    refuse, clamp = both({"max_joint_radps": 1.0, "max_joint_step_rad": 0.3})
    assert refuse.check_joints([0.1], [0.0], dt=0.1).verdict == "ok"
    d = refuse.check_joints([0.2], [0.0], dt=0.1)
    assert (
        d.reason == "joint 0 moves at 2 rad/s; the limit is 1 rad/s (max_joint_radps)"
    )
    # The smaller of the step cap and speed times dt.
    assert clamp.check_joints([0.5], [0.0], dt=0.1).command == pytest.approx([0.1])
    assert clamp.check_joints([0.5], [0.0], dt=1.0).command == pytest.approx([0.3])
    for dt in (None, 0.0, -1.0, float("nan"), True):
        d = clamp.check_joints([0.01], [0.0], dt=dt)
        assert d.verdict == "refused" and "needs the seconds its move takes" in d.reason


# ---- velocity commands ----


def test_speed_caps_scale_a_twist_keeping_its_direction():
    refuse, clamp = both({"max_linear_mps": 0.5, "max_angular_radps": 1.0})
    assert refuse.check_twist([0.3, 0.4, 0.0], [0, 0, 1.0]).verdict == "ok"
    d = refuse.check_twist([0.6, 0.8, 0.0], [0, 0, 0.5])
    assert (
        d.reason == "the linear speed 1 m/s is above the limit 0.5 m/s (max_linear_mps)"
    )
    d = refuse.check_twist([0.1, 0, 0], [0, 0, -2.0])
    assert (
        d.reason
        == "the angular speed 2 rad/s is above the limit 1 rad/s (max_angular_radps)"
    )
    d = clamp.check_twist([0.6, 0.8, 0.0], [0, 0, -2.0])
    linear, angular = d.command
    assert linear == pytest.approx([0.3, 0.4, 0.0]) and angular == pytest.approx(
        [0, 0, -1.0]
    )


def test_an_expired_command_is_refused_or_becomes_a_stop():
    clock = Clock(100.0)
    refuse, clamp = both({"command_expiry_s": 0.5}, clock=clock)
    assert refuse.check_twist([0.2, 0, 0], [0, 0, 0.1], stamp=100.0).verdict == "ok"
    clock.now = 100.5
    assert refuse.check_twist([0.2, 0, 0], [0, 0, 0.1], stamp=100.0).verdict == "ok"
    clock.now = 100.75
    d = refuse.check_twist([0.2, 0, 0], [0, 0, 0.1], stamp=100.0)
    assert d.verdict == "refused"
    assert (
        d.reason
        == "the command is 0.75 s old; commands expire after 0.5 s (command_expiry_s)"
    )
    d = clamp.check_twist(np.array([0.2, 0, 0]), np.array([0, 0, 0.1]), stamp=100.0)
    assert d.verdict == "clamped" and d.reason.endswith(": stop")
    linear, angular = d.command
    assert linear.tolist() == [0, 0, 0] and angular.tolist() == [0, 0, 0]
    # A command checked as it is issued (no stamp) has no age.
    assert refuse.check_twist([0.2, 0, 0], [0, 0, 0.1]).verdict == "ok"


def test_a_twist_never_carries_the_robot_further_out_of_its_workspace():
    refuse, clamp = both(
        {"workspace_min": [0, 0, 0], "workspace_max": [1, 1, 1], "z_floor_m": 0.2}
    )
    inside = [0.5, 0.5, 0.5]
    assert (
        refuse.check_twist([-0.1, 0.1, -0.1], [0, 0, 0], position=inside).verdict
        == "ok"
    )
    # At the x min edge: back inside is fine, further out is not.
    edge = [0.0, 0.5, 0.5]
    assert refuse.check_twist([0.1, 0, 0], [0, 0, 0], position=edge).verdict == "ok"
    d = refuse.check_twist([-0.1, 0, 0], [0, 0, 0], position=edge)
    assert d.reason == (
        "the robot is at the workspace's x min (0 m) and the command moves it further out (x at -0.1 m/s)"
    )
    # Below the z floor (above the box's own z min): only the part toward the floor is zeroed.
    linear, _ = clamp.check_twist(
        [0.1, 0.0, -0.2], [0, 0, 0], position=[0.5, 0.5, 0.1]
    ).command
    assert linear == [0.1, 0.0, 0.0]
    # Without the robot's position the workspace cannot hold: refused in both modes.
    for f in (refuse, clamp):
        d = f.check_twist([0.1, 0, 0], [0, 0, 0])
        assert (
            d.verdict == "refused"
            and d.reason
            == "the limits set a workspace: a twist needs the robot's position"
        )


def test_a_twist_at_a_max_edge_or_above_a_floor_alone():
    refuse, clamp = both({"workspace_min": [0, 0, 0], "workspace_max": [1, 1, 1]})
    # At the x max edge: further out is refused, or only that part zeroed; back inside is fine.
    edge = [1.0, 0.5, 0.5]
    d = refuse.check_twist([0.1, 0.05, 0], [0, 0, 0], position=edge)
    assert d.reason == (
        "the robot is at the workspace's x max (1 m) and the command moves it further out (x at 0.1 m/s)"
    )
    linear, _ = clamp.check_twist([0.1, 0.05, 0], [0, 0, 0], position=edge).command
    assert linear == [0.0, 0.05, 0.0]
    assert refuse.check_twist([-0.1, 0, 0], [0, 0, 0], position=edge).verdict == "ok"
    # A z floor alone fences a twist too, and needs the robot's position.
    refuse, clamp = both({"z_floor_m": 0.2})
    assert (
        refuse.check_twist([0.1, 0, 0], [0, 0, 0]).reason
        == "the limits set a workspace: a twist needs the robot's position"
    )
    on = [5.0, -5.0, 0.2]
    d = refuse.check_twist([0, 0, -0.1], [0, 0, 0], position=on)
    assert d.reason == (
        "the robot is at the workspace's z floor (0.2 m) and the command moves it further out (z at -0.1 m/s)"
    )
    # Its open sides hold nothing: any x and y velocity, and up.
    assert refuse.check_twist([-3.0, 3.0, 0.5], [0, 0, 0], position=on).verdict == "ok"
    linear, _ = clamp.check_twist([-3.0, 3.0, -0.5], [0, 0, 0], position=on).command
    assert linear == [-3.0, 3.0, 0.0]
    # A floor below the box's own z min leaves the box's edge where it is.
    refuse, _ = both(
        {"workspace_min": [0, 0, 0.5], "workspace_max": [1, 1, 1], "z_floor_m": 0.2}
    )
    d = refuse.check_twist([0, 0, -0.1], [0, 0, 0], position=[0.5, 0.5, 0.5])
    assert d.reason == (
        "the robot is at the workspace's z min (0.5 m) and the command moves it further out (z at -0.1 m/s)"
    )


def test_a_malformed_twist_is_refused_with_the_reason():
    # A malformed command is a refusal in words in either mode, never an exception from inside the checks.
    for spec in ({"max_linear_mps": 1.0}, {"command_expiry_s": 0.5}):
        for f in both(spec, clock=Clock()):
            for stamp, why in (
                ("soon", "the command's stamp must be a number, not 'soon'"),
                (float("nan"), "the command's stamp must be finite, not nan"),
                (True, "the command's stamp must be a number, not True"),
            ):
                d = f.check_twist([0.1, 0, 0], [0, 0, 0], stamp=stamp)
                assert (d.verdict, d.reason) == ("refused", why)
    # Under a workspace the linear velocity is x y z in the box's frame; here the robot is at the floor.
    for f in both({"z_floor_m": 0.0}):
        d = f.check_twist([0.1, 0], [0, 0, 0], position=[0, 0, 0])
        assert (d.verdict, d.reason) == (
            "refused",
            "with a workspace, the linear velocity has 2 numbers, not 3",
        )
        d = f.check_twist([0.1, 0, 0], [0, 0, 0], position=[0, 0])
        assert (d.verdict, d.reason) == ("refused", "the position has 2 numbers, not 3")


# ---- the spec ----


@pytest.mark.parametrize(
    ("spec", "error"),
    [
        ({"max_speed": 1}, "unknown key(s) max_speed"),
        ({"action_low": float("nan")}, "limits.action_low must be finite"),
        ({"action_low": [0, float("inf")]}, "limits.action_low[1] must be finite"),
        ({"action_high": True}, "limits.action_high must be a number, not True"),
        ({"geofence_m": "500"}, "limits.geofence_m must be a number, not '500'"),
        ({"max_move_m": [0.1]}, "limits.max_move_m must be a number"),
        ({"max_move_m": 0}, "limits.max_move_m must be positive"),
        ({"action_max_delta": [0.1, -0.1]}, "limits.action_max_delta must be positive"),
        ({"workspace_min": [0, 0, 0]}, "workspace_min and workspace_max go together"),
        (
            {"workspace_min": [0, 0], "workspace_max": [1, 1]},
            "must be 3 numbers [x, y, z], not 2",
        ),
        # A corner is a point: one number for all three axes is refused, not read as a box.
        (
            {"workspace_min": 0, "workspace_max": [1, 1, 1]},
            "limits.workspace_min must be 3 numbers [x, y, z], not 0",
        ),
        (
            {"workspace_min": [0, 2, 0], "workspace_max": [1, 1, 1]},
            "workspace_min[1] = 2 is above workspace_max[1] = 1",
        ),
        (
            {"altitude_min_m": 50, "altitude_max_m": 1},
            "altitude_min_m = 50 is above altitude_max_m = 1",
        ),
        (
            {"action_low": [0, 2], "action_high": 1},
            "action_low[1] = 2 is above action_high[1] = 1",
        ),
        (
            {"action_low": [0, 0], "action_high": [1, 1, 1]},
            "the lists of action_low, action_high, action_max_delta have 2 and 3 numbers",
        ),
        # A list goes element by element: one of one number is for a one-element command only.
        (
            {"action_low": [0], "action_max_delta": [1, 1]},
            "the lists of action_low, action_high, action_max_delta have 1 and 2 numbers",
        ),
        (
            {"max_joint_step_rad": [0.1, 0.1], "max_joint_radps": [1, 1, 1]},
            "the lists of max_joint_step_rad, max_joint_radps have 2 and 3 numbers",
        ),
        # Bounds that leave a target no value on an axis.
        (
            {
                "workspace_min": [0, 0, 0],
                "workspace_max": [1, 1, 0.5],
                "z_floor_m": 0.6,
            },
            "the limits leave a target no z: at least 0.6 m and at most 0.5 m",
        ),
        (
            {
                "workspace_min": [0, 0, 0],
                "workspace_max": [1, 1, 0.5],
                "altitude_min_m": 1,
            },
            "the limits leave a target no z: at least 1 m and at most 0.5 m",
        ),
        (
            {
                "workspace_min": [20, 0, 0],
                "workspace_max": [30, 1, 1],
                "geofence_m": 10,
            },
            "the limits leave a target no x: at least 20 m and at most 10 m",
        ),
        (
            {
                "workspace_min": [0, 20, 0],
                "workspace_max": [1, 30, 1],
                "geofence_m": 10,
            },
            "the limits leave a target no y: at least 20 m and at most 10 m",
        ),
        ({"action_low": []}, "limits.action_low must not be an empty list"),
        ({}, "limits sets no limit"),
        ({"geofence_m": None}, "limits sets no limit"),
        ([1, 2], "limits must be a mapping of limits, not list"),
    ],
)
def test_a_bad_spec_is_refused(spec, error):
    with pytest.raises(ValueError, match=None) as e:
        parse_spec(spec)
    assert error in str(e.value)


def test_a_bad_mode_is_refused():
    with pytest.raises(
        ValueError, match="the limits' mode is refuse or clamp, not 'clip'"
    ):
        Limits({"geofence_m": 1}, mode="clip")


def test_to_dict_serves_the_mode_and_the_set_bounds():
    f = Limits(
        {"action_low": [-1, -2], "action_high": 1, "geofence_m": None}, mode="clamp"
    )
    assert f.to_dict() == {
        "mode": "clamp",
        "action_low": [-1.0, -2.0],
        "action_high": 1.0,
    }
    json.dumps(f.to_dict())


# ---- files ----


def test_a_limits_file_in_yaml_or_json(tmp_path):
    spec = {"action_low": -1, "action_high": 1, "action_max_delta": 0.25}
    (tmp_path / "limits.json").write_text(json.dumps(spec))
    (tmp_path / "limits.yaml").write_text(
        "action_low: -1\naction_high: 1\naction_max_delta: 0.25\ngeofence_m: null\n"
    )
    for name in ("limits.json", "limits.yaml"):
        f = load_limits(tmp_path / name, mode="clamp")
        assert f.mode == "clamp" and f.bounds == {k: float(v) for k, v in spec.items()}
        data = (tmp_path / name).read_bytes()
        assert f.source == {
            "file": str((tmp_path / name).resolve()),
            "sha256": hashlib.sha256(data).hexdigest(),
        }


def test_a_limits_file_is_the_spec_itself_not_a_robot_yaml(tmp_path):
    # The real robots keep their own limit classes in their YAMLs: a file with a limits: section is not read from it.
    robot = tmp_path / "robot.yaml"
    robot.write_text(
        "robot: piper\nlimits:\n  workspace_min: [0.1, -0.3, 0.0]\n  workspace_max: [0.5, 0.3, 0.4]\n"
    )
    with pytest.raises(
        ValueError, match=r"robot\.yaml: unknown key\(s\) limits, robot; the keys are"
    ):
        load_limits(robot)


def test_a_file_that_does_not_load_says_why(tmp_path):
    with pytest.raises(ValueError, match="No such file or directory"):
        load_limits(tmp_path / "missing.yaml")
    bad = tmp_path / "bad.json"
    bad.write_text("{action_low: 1}")
    with pytest.raises(ValueError, match=r"bad\.json is not JSON"):
        load_limits(bad)
    bad = tmp_path / "bad.yaml"
    bad.write_text("action_low: [1, 2\n")
    with pytest.raises(ValueError, match=r"bad\.yaml is not YAML"):
        load_limits(bad)
