"""Only public task requirements are sent to the GUI, never a solution."""

import numpy as np

from pi_embodied_services.robots.gym_bridge.manipulation.tabletop import OGBench


def test_puzzle_goals_do_not_use_current_buttons():
    spec = {
        "task_name": "task1",
        "init_button_states": np.zeros(9, dtype=int),
        "goal_button_states": np.array([1, 1, 0, 1, 0, 1, 0, 1, 1]),
    }
    assert OGBench.public_assignment("puzzle-3x3-v0", spec) == {
        "kind": "puzzle",
        "pattern": [[1, 1, 0], [1, 0, 1], [0, 1, 1]],
    }


def test_scene_instruction_is_discrete_and_does_not_include_coordinates():
    spec = {
        "task_name": "task4_put_in_drawer",
        "goal": {
            "drawer_pos": 0.0,
            "window_pos": 0.0,
            "button_states": np.array([1, 0]),
            "block_xyzs": np.ones((1, 3)),
        },
    }
    assert OGBench.public_assignment("scene-v0", spec) == {
        "kind": "scene",
        "inDrawer": True,
        "drawerOpen": False,
        "windowOpen": False,
        "unlocked": [True, False],
    }


def test_cube_reports_only_the_arrangement():
    for name, stack, swap in [
        ("task4_swap", False, True),
        ("task5_stack", True, False),
        ("task1_single_pnp", False, False),
    ]:
        assert OGBench.public_assignment("cube-double-v0", {"task_name": name}) == {
            "kind": "cube",
            "stack": stack,
            "swap": swap,
        }
