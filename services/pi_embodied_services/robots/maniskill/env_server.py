# Copyright 2026 The Show-Harness Authors.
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
#
# Modified by pi-embodied: adapted from Show-Harness core/sim/maniskill_task.py and
# core/sim/maniskill_scenes.py (the stock scenes here; the RLinf real2sim rigs in
# ./scenes.py) into an RPC env server; the atomic-token controller lives in the pi robot.

"""RPC server wrapping one ManiSkill 3 env in ``pd_ee_delta_pos``.

Action ``[dx, dy, dz, gripper]`` in [-1, 1]: a base-frame position delta normalised by
the arm's 0.1 m bound, and the gripper in pi's convention (> 0 open, < 0 close) whatever
the ``--robot``; ``RobotSpec.action`` turns it into the robot's own action (the Robotiq's
+1 closes). Observations
carry the agentview (``base_camera``; ``external_cam`` on the RLinf rigs) and, on a robot
with a wrist camera, the wrist (``hand_camera``) RGB, the TCP pose and the gripper
opening; ``info`` is flattened to plain scalars (``success``, ``is_grasped``, ...). An env id of ./scenes.py (BlockPAP-v1,
BlockStack-v1) runs that rig with Show-Harness's calibrated cameras, reset and views; the
other ids (``ENV_IDS``) are stock ManiSkill tabletop tasks on the shared oblique camera.

Motion: ``env.move_delta`` (the ``move_delta`` tool and primitive, and the units' moves) splits a
translation into ~2 cm waypoints (:func:`phases`) and servos to each (:meth:`servo`), with the
per-call cap, ``stop`` between steps and the success latched since the reset in one place.

VLA adapters (pi's ``--vla-adapter``, packages/embodied/src/primitives/vla-adapters.ts):
``env.vla_observation`` hands a policy the raw sensor frames and the arm's state, and
``env.vla_step`` executes its action chunk, translated from the adapter's action space into the
robot's control mode (:data:`VLA_ACTION_SPACES`: Bridge V2's end-effector delta drives the bridge
twins' WidowX 250 S).

Code mode (``code.run``, utils/code_exec.py ``CodeRunMixin``): a program calls the primitives of
the robot's manifest (packages/embodied/src/primitives/manifests/maniskill.json) in a sandboxed
subprocess, so the server requires its RPC token and
refuses other business calls while a program runs. What a program receives carries no object
state: of a step's info only the flags (``success``, ``is_grasped``, ...; the distances and poses
some tasks report are object state), no reward (ManiSkill's dense rewards are computed from the
object poses) and no images of a motion (they go to the run's video; ``_code_reply``).

MotorMind mode (``--mm``: ``env.mm_observe`` / ``env.mm_run_step``, utils/motormind.py) drives the
Panda and the xArm6 on the stock scenes (``MM_ROBOTS``; the other arms and the RLinf rigs refuse
it, ``mm_spec``). The server then runs ``MM_CONTROL_MODE``, a copy of the arm's
``pd_ee_delta_pose`` scaled so that one normalised unit moves the tool 0.05 m or turns it 0.5 rad
in a control step, as LIBERO's OSC does: a tick is one 20 Hz control step in the base frame. The
views are the agentview (padded square), the task's render camera moved to the rig's side mount
(base +Y) and the wrist camera, raw as the sensors render them, with SAPIEN's calibration.
``move_delta`` and the programs' actions keep their metres (``RobotSpec.pos_scale``).
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np

from pi_embodied_services.components.env_facade_base import BaseEnvFacade
from pi_embodied_services.robots.libero import motormind_rig as rig
from pi_embodied_services.utils import (
    back_projection,
    ground_truth,
    primitives,
    reach,
)
from pi_embodied_services.utils.code_exec import CodeRunMixin
from pi_embodied_services.utils.gpu import add_cuda_argument, pin_cuda
from pi_embodied_services.utils.logging import get_logger
from pi_embodied_services.utils.motormind import MM_HOME, MotorMindMixin
from pi_embodied_services.utils.perception import (
    add_perception_arguments,
    install_perception,
    render_view,
)
from pi_embodied_services.utils.rpc.main_thread_serve import MainThreadServeMixin

logger = get_logger("env_server")

#: Show-Harness core/sim/maniskill_scenes.py SCENES (stock ManiSkill rows), then the stock
#: tabletop tasks of OpenETA's ManiSkill table (every registered env minus locomotion,
#: humanoid and dexterous hands) that a translation-only Panda with a gripper can attempt on
#: the shared table scene: the task text.
INSTRUCTIONS = {
    # PickCube's success is the cube inside a goal sphere (goal_thresh 2.5 cm, up to 0.3 m above
    # the table), not the lift alone: the text names it, and SHOW_GOALS renders the sphere.
    "PickCube-v1": "pick up the red cube, align its center with the center of the green goal sphere, and hold the robot still there; the green sphere is a non-solid 3D position marker, so keep holding the cube at that height",
    "StackCube-v1": "stack the red cube on top of the green cube",
    "PushCube-v1": "push the cube to the goal marker",
    "PullCube-v1": "pull the cube to the goal marker",
    "PokeCube-v1": "poke the cube to the goal marker",
    "LiftPegUpright-v1": "lift the peg upright",
    # PlaceSphere succeeds with the ball resting on the bin's floor within 5 mm of its centre.
    "PlaceSphere-v1": "pick up the blue ball and place it inside the small bin",
    # StackPyramid: cubes A (red) and B (green) side by side, cube C (blue) resting on both.
    "StackPyramid-v1": "put the red and green cubes side by side, touching, then stack the blue cube on top so it rests on both",
    # PullCubeTool: the cube starts out of reach; success is the cube within 0.6 m of the base.
    "PullCubeTool-v1": "pick up the L-shaped tool and use its hook to pull the blue cube toward the robot, within reach",
    # PegInsertionSide: the peg's head into the hole on the side of the box.
    "PegInsertionSide-v1": "pick up the peg and insert its head sideways into the hole of the box",
    # PlugCharger: position within 5 mm and orientation within 0.2 rad of the receptacle's slots.
    "PlugCharger-v1": "pick up the charger and plug its two prongs into the receptacle",
    # PickSingleYCB samples one YCB object per episode (ycb assets); the goal sphere is SHOW_GOALS.
    "PickSingleYCB-v1": "pick up the object on the table and move it into the green goal sphere",
    # FMBAssembly1Easy: success is the bridge's centre within 5 mm of its slot on the board
    # (position only); it starts lying on its side next to the reorienting fixture.
    "FMBAssembly1Easy-v1": "pick up the green bridge piece and assemble it onto the board so it straddles the yellow peg between the purple and blue pieces; the grey fixture can help stand it upright",
    # PickCubeWidowXAI registers PickCube with the WidowX AI fixed (--robot widowxai only).
    "PickCubeWidowXAI-v1": "pick up the red cube, align its center with the center of the green goal sphere, and hold the robot still there; the green sphere is a non-solid 3D position marker, so keep holding the cube at that height",
    # The panda_stick tasks (--robot panda_stick: a stick instead of a gripper). PushT
    # succeeds when the T covers >= 90 % of the goal outline (position and turn).
    "PushT-v1": "push the red T-shaped block with the stick so it lies exactly on the grey T-shaped outline",
    # Drawing: the stick paints a red dot at every control step its tip is within ~8 mm
    # of the canvas; success is a dot within 2.5 cm (triangle) / 10 cm (svg) of every
    # point of the outline.
    "DrawTriangle-v1": "draw the outlined triangle on the white canvas: trace all three edges with the stick's tip touching the canvas so every part of the outline has a red dot within 2.5 cm, and paint nothing farther than 2.5 cm from the outline (lift the tip off the canvas to travel); the canvas holds at most 300 control steps of drawing",
    "DrawSVG-v1": "draw the outlined shape on the white canvas: trace its whole outline with the stick's tip touching the canvas so every part of the outline has a red dot within 10 cm, and paint nothing farther than 10 cm from the outline (lift the tip off the canvas to travel); the canvas holds at most 500 control steps of drawing",
    # The two-robot scenes (--robot panda_pair). TwoRobotPickCube: the cube starts on the
    # left arm's side, the goal on the right's; success is the cube inside the goal
    # sphere (2.5 cm) with the right arm still.
    "TwoRobotPickCube-v1": "pick up the red cube with the left arm, hand it over to the right arm, and hold it still with the right arm inside the green goal sphere",
    # TwoRobotStackCube: the green cube inside the target, the blue cube on it, neither held.
    "TwoRobotStackCube-v1": "with the right arm, place the green cube on the red-and-white target; with the left arm, stack the blue cube on top of the green cube; then release both",
    # The BridgeData V2 digital twins (--robot widowx250s, SIMPLER's scenes): their own
    # WidowX 250 S, camera and real-image background; the texts are the scenes' own
    # instructions. Success is the source object resting on the target.
    "PutCarrotOnPlateInScene-v1": "put carrot on plate",
    "PutEggplantInBasketScene-v1": "put eggplant into yellow basket",
    "StackGreenCubeOnYellowCubeBakedTexInScene-v1": "stack the green block on the yellow block",
    "PutSpoonOnTableClothInScene-v1": "put the spoon on the towel",
}
#: --env-id accepts these: the RLinf rigs (./scenes.py) and the stock tasks above.
ENV_IDS = ["BlockPAP-v1", "BlockStack-v1", *INSTRUCTIONS]
CAMERAS = {"agentview": "base_camera", "wrist": "hand_camera"}
#: The actors each task needs the model to see, by env attribute: checked in the agentview
#: at every reset (``check_visible``).
TASK_ACTORS = {
    "PickCube-v1": ["cube", "goal_site"],
    "StackCube-v1": ["cubeA", "cubeB"],
    "PushCube-v1": ["obj", "goal_region"],
    "PullCube-v1": ["obj", "goal_region"],
    "PokeCube-v1": ["cube", "peg", "goal_region"],
    "LiftPegUpright-v1": ["peg"],
    "PlaceSphere-v1": ["obj", "bin"],
    "StackPyramid-v1": ["cubeA", "cubeB", "cubeC"],
    "PullCubeTool-v1": ["cube", "l_shape_tool"],
    "PegInsertionSide-v1": ["peg", "box"],
    "PlugCharger-v1": ["charger", "receptacle"],
    "PickSingleYCB-v1": ["obj", "goal_site"],
    "FMBAssembly1Easy-v1": ["bridge", "board", "peg"],
    "PickCubeWidowXAI-v1": ["cube", "goal_site"],
    "PushT-v1": ["tee", "goal_tee"],
    "DrawTriangle-v1": ["canvas", "goal_tri"],
    "DrawSVG-v1": ["canvas", "goal_outline"],
    "TwoRobotPickCube-v1": ["cube", "goal_site"],
    "TwoRobotStackCube-v1": ["cubeA", "cubeB", "goal_region"],
    # The bridge scenes keep their objects in ``objs`` (by model id): ``objs/<id>``. The
    # eggplant's target is an invisible plane in the sink's basket: the sink stands in.
    "PutCarrotOnPlateInScene-v1": [
        "objs/bridge_carrot_generated_modified",
        "objs/bridge_plate_objaverse_larger",
    ],
    "PutEggplantInBasketScene-v1": ["objs/eggplant", "sink"],
    "StackGreenCubeOnYellowCubeBakedTexInScene-v1": [
        "objs/baked_green_cube_3cm",
        "objs/baked_yellow_cube_3cm",
    ],
    "PutSpoonOnTableClothInScene-v1": [
        "objs/bridge_spoon_generated_modified",
        "objs/table_cloth_generated_shorter",
    ],
}
#: The drawing scenes record one dot per control step and index past their buffers after
#: this many (measured: DrawTriangle's 300 dot actors, DrawSVG's 500-wide dots_dist, its
#: registered max_episode_steps, though it builds 1000 dots): at the limit the episode ends
#: as truncated instead of stepping the env again.
DOT_LIMIT = {"DrawTriangle-v1": 300, "DrawSVG-v1": 500}
#: Success markers a task keeps in ``_hidden_objects`` (drawn for the human viewer only, never
#: in the sensor cameras) although its success depends on them: shown to the cameras at every
#: reset, so the model can see the goal (and ``check_visible`` can require it).
SHOW_GOALS = {
    "PickCube-v1": ["goal_site"],
    "PickSingleYCB-v1": ["goal_site"],
    "PickCubeWidowXAI-v1": ["goal_site"],
    "TwoRobotPickCube-v1": ["goal_site"],
}
#: The bridge digital twins (their robot, camera and control mode are the scene's).
BRIDGE_ENVS = (
    "PutCarrotOnPlateInScene-v1",
    "PutEggplantInBasketScene-v1",
    "StackGreenCubeOnYellowCubeBakedTexInScene-v1",
    "PutSpoonOnTableClothInScene-v1",
)
#: Env ids whose registration fixes the robot (``gym.make`` must not pass ``robot_uids``).
FIXED_ROBOT_ENVS = ("PickCubeWidowXAI-v1", *BRIDGE_ENVS)
#: The table top of a scene not at z = 0 (meta ``table_z``): the bridge twins' table
#: (measured: the plate rests at 0.870), and the sink's floor under the eggplant.
TABLE_Z = {
    "PutCarrotOnPlateInScene-v1": 0.87,
    "PutEggplantInBasketScene-v1": 0.91,
    "StackGreenCubeOnYellowCubeBakedTexInScene-v1": 0.87,
    "PutSpoonOnTableClothInScene-v1": 0.87,
}
#: Fewest agentview pixels (640x480 sensor) a task actor may show; a 4 cm cube at the far
#: edge of the workspace covers ~60.
MIN_VISIBLE_PX = 20
#: Stock Panda arm_pd_ee_delta_pos position bound: action 1.0 = 0.1 m.
DELTA_BOUND_M = 0.1
#: Code mode: the video frames one run hands back (halved, every other one kept, when full), the
#: most control steps one ``servo`` and the most actions one ``chunk_step`` may ask for.
CODE_MAX_FRAMES = 128
CODE_MAX_SERVO_STEPS = 100
CODE_MAX_CHUNK = 200
#: ``move_delta``: metres per ~2 cm decision (the MVTOKEN convention), the servo gain (command per
#: metre of remaining error: configs/robot_maniskill.yaml's step_m 0.026 per 2 cm decision; 0.026 x
#: 2 control steps measured 20.2 mm on BlockPAP, 20.6 mm on PickCube from rest), the control steps
#: of one waypoint (at least the yaml's sim_steps_per_decision, up to 8 until the TCP is within
#: 2 mm: open-loop 2-step decisions fell short after a reversal), the default gripper hold
#: (closing takes 3 steps, opening ~6; ``RobotSpec.gripper_steps``) and the largest translation
#: one call may command.
STEP_M = 0.02
GAIN = 0.026 / 0.02
SERVO_MIN_STEPS = 2
SERVO_MAX_STEPS = 8
SERVO_TOL_M = 0.002
GRIPPER_STEPS = 6
MAX_MOVE_M = 0.2


def waypoints(
    start: list[float], delta: list[float], step_m: float = STEP_M
) -> list[list[float]]:
    """The waypoints of one move: one per ~2 cm decision, ceil(|delta| / step_m) of them,
    evenly spaced from ``start`` (a zero move is one waypoint at ``start``)."""
    n = max(1, math.ceil(math.hypot(*delta) / step_m - 1e-9))
    return [
        [p + (delta[k] * (i + 1)) / n for k, p in enumerate(start)] for i in range(n)
    ]


def phases(
    start: list[float],
    delta: list[float],
    gripper_changed: bool,
    gripper_steps: int = GRIPPER_STEPS,
    step_m: float = STEP_M,
) -> list[tuple[list[float], int, int]]:
    """The servo legs ``(target, min_steps, max_steps)`` of one move. A gripper change is its
    own leg first, holding still at ``start`` for ``gripper_steps`` until the fingers settle
    (Show-Harness's GRASP / RELEASE are separate tokens: the fingers never close while the arm
    travels); then the ~2 cm waypoints. A call that neither moves nor changes the gripper
    (STOP) holds for one decision."""
    out = [(list(start), gripper_steps, gripper_steps)] if gripper_changed else []
    if math.hypot(*delta) > 0:
        out += [
            (t, SERVO_MIN_STEPS, SERVO_MAX_STEPS)
            for t in waypoints(start, delta, step_m)
        ]
    return out or [(list(start), SERVO_MIN_STEPS, SERVO_MIN_STEPS)]


def bridge_to_widowx(actions) -> np.ndarray:
    """Bridge V2 end-effector deltas [N, 7] (``bridge_ee_delta_euler``: OpenVLA's ``bridge_orig``
    output, [dx, dy, dz] m, [droll, dpitch, dyaw] rad, the gripper in [0, 1] with 1 open) as the
    bridge twins' WidowX 250 S actions: the translation in metres as it is (the controller takes
    it unnormalised), the rotation as an axis-angle vector of the static-xyz Euler angles, the
    gripper binarised to +1 open / -1 close. SimplerEnv's ``widowx_bridge`` policy setup:
    transforms3d's ``euler2axangle(roll, pitch, yaw)`` (axes ``sxyz``) and
    ``2 * (open > 0.5) - 1``, action scale 1."""
    from scipy.spatial.transform import Rotation

    a = np.asarray(actions, dtype=np.float64).reshape(-1, 7)
    # scipy's lowercase "xyz" is extrinsic (static) x, then y, then z: transforms3d's "sxyz".
    rotvec = Rotation.from_euler("xyz", a[:, 3:6]).as_rotvec()
    grip = np.where(a[:, 6] > 0.5, 1.0, -1.0)
    return np.concatenate([a[:, :3], rotvec, grip[:, None]], axis=1).astype(np.float32)


#: A VLA adapter's action space (``vla.info``'s ``action_space``) -> the ``--robot`` ids whose
#: control mode it drives on this server, and its translation into their native actions. The
#: bridge twins' WidowX 250 S takes Bridge's actions in its scene's own controller (copied
#: without its target, ``RobotSpec.untargeted_from``: the delta acts on the current pose).
VLA_ACTION_SPACES = {"bridge_ee_delta_euler": (("widowx250s",), bridge_to_widowx)}


def vla_actions(action_space: str, robot: str, actions) -> np.ndarray:
    """The native actions [N, d] of ``robot`` for a VLA chunk in ``action_space``; refused for an
    action space this server does not translate, or one that does not drive ``robot``."""
    if action_space not in VLA_ACTION_SPACES:
        raise ValueError(
            f"no translation for the VLA action space {action_space!r}; this server "
            f"translates {sorted(VLA_ACTION_SPACES)}"
        )
    robots, translate = VLA_ACTION_SPACES[action_space]
    if robot not in robots:
        raise ValueError(
            f"{action_space} actions drive --robot {', '.join(robots)}, not {robot}"
        )
    return translate(actions)


def program_info(info: dict) -> dict:
    """The flags of a step's info (``success``, ``is_grasped``, ...): what a program may see."""
    return {k: v for k, v in info.items() if isinstance(v, (bool, np.bool_))}


def _np(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def show_goals(env, names: list[str]) -> None:
    """Take the actors ``names`` of ``env`` (unwrapped) out of ``_hidden_objects`` and show them.

    ManiSkill hides every hidden object before each sensor capture; ``_load_scene`` re-adds
    them on a reconfiguring reset, so this runs after every reset."""
    goals = [getattr(env, n) for n in names]
    env._hidden_objects = [
        o for o in env._hidden_objects if not any(o is g for g in goals)
    ]
    for g in goals:
        g.show_visual()


def _actor(env, name: str):
    """A TASK_ACTORS entry of ``env``: an attribute, or ``objs/<model id>`` in its
    ``objs`` dict (the bridge twins)."""
    if name.startswith("objs/"):
        return env.objs[name[len("objs/") :]]
    return getattr(env, name)


def _letterbox(image: np.ndarray, size: int) -> np.ndarray:
    """Equal-ratio resize into a ``size`` square with centred black bars (Show-Harness
    ``prepare_view(square_size=...)``, the real rigs' ``resize_with_pad``)."""
    from PIL import Image

    h, w = image.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    resized = np.asarray(Image.fromarray(image).resize((nw, nh), Image.BILINEAR))
    out = np.zeros((size, size, 3), dtype=np.uint8)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = resized
    return out


#: ik_server's model of each arm (``--robot``) and its arm joint count; an arm without one
#: answers env.preview_reach with "unknown".
IK_MODELS = {"panda": "panda", "xarm6_robotiq": "xarm6"}
IK_JOINTS = {"panda": 7, "xarm6": 6}


#: The observation the env server renders: the views, metric depth and segmentation.
OBS_MODE = "rgb+depth+segmentation"


def obs_mode_for(env_id: str) -> str:
    """``OBS_MODE`` where the env id accepts it, else ``rgb+segmentation``: the BridgeData
    digital twins (the widowx250s scenes) composite a real background behind the render and
    accept no depth (their ``SUPPORTED_OBS_MODES``); their views then have none."""
    from mani_skill.utils.registration import REGISTERED_ENVS

    entry = REGISTERED_ENVS.get(env_id)
    supported = getattr(entry.cls, "SUPPORTED_OBS_MODES", None) if entry else None
    # ManiSkill's own rule (sapien_env): a listed mode, or any texture combination where the
    # class lists "any_textures".
    if not supported or OBS_MODE in supported or "any_textures" in supported:
        return OBS_MODE
    return "rgb+segmentation"


def _place_depth(depth: np.ndarray, nh: int, nw: int, size: int) -> np.ndarray:
    """``depth`` resized to ``nh`` x ``nw`` (nearest: no depth is blended across an edge) and
    centred in a ``size`` square of zeros (no depth), as the letterboxes place the image."""
    h, w = depth.shape
    rows = np.minimum((np.arange(nh) + 0.5) * h / nh, h - 1).astype(int)
    cols = np.minimum((np.arange(nw) + 0.5) * w / nw, w - 1).astype(int)
    out = np.zeros((size, size), dtype=np.float32)
    y0, x0 = (size - nh) // 2, (size - nw) // 2
    out[y0 : y0 + nh, x0 : x0 + nw] = depth[rows][:, cols]
    return out


def _orient(image: np.ndarray, degrees: int, flip: str) -> np.ndarray:
    """Show-Harness core/record/images.rotate_and_flip: rotate CCW, then flip."""
    k = (int(degrees) % 360) // 90
    if k:
        image = np.rot90(image, k=k)
    if flip in ("vertical", "both"):
        image = image[::-1]
    if flip in ("horizontal", "both"):
        image = image[:, ::-1]
    return np.ascontiguousarray(image)


def view_pixel_map(
    h: int,
    w: int,
    *,
    rotation: int = 0,
    flip: str = "none",
    crop: float | None = None,
    size: int = 0,
    exact_scale: bool = False,
) -> np.ndarray:
    """The 3x3 map from a raw sensor pixel ``[col, row, 1]`` (``h`` x ``w``) to the pixel of the view
    the model sees, following the same steps as the images: rotate CCW (``np.rot90``), flip, centre
    crop to aspect ``crop``, letterbox into a ``size`` square (``exact_scale``: the rigs'
    ``int(w * scale)``, else the stock ``round``). ``map @ K`` is the view's intrinsics."""
    A = np.eye(3)
    for _ in range((int(rotation) % 360) // 90):
        # np.rot90 (CCW): new[i, j] = old[j, w - 1 - i]: col' = row, row' = w - 1 - col.
        A = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, w - 1.0], [0.0, 0.0, 1.0]]) @ A
        h, w = w, h
    if flip in ("vertical", "both"):
        A = np.array([[1.0, 0, 0], [0, -1.0, h - 1.0], [0, 0, 1.0]]) @ A
    if flip in ("horizontal", "both"):
        A = np.array([[-1.0, 0, w - 1.0], [0, 1.0, 0], [0, 0, 1.0]]) @ A
    if crop and abs(w / h - crop) >= 1e-6:
        if w / h > crop:
            nw = int(round(h * crop))
            A = np.array([[1.0, 0, -((w - nw) // 2)], [0, 1.0, 0], [0, 0, 1.0]]) @ A
            w = nw
        else:
            nh = int(round(w / crop))
            A = np.array([[1.0, 0, 0], [0, 1.0, -((h - nh) // 2)], [0, 0, 1.0]]) @ A
            h = nh
    if size:
        if exact_scale:
            scale = min(size / w, size / h)
            nw, nh = int(w * scale), int(h * scale)
        else:
            scale = size / max(h, w)
            nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        sx, sy = nw / w, nh / h
        x0, y0 = (size - nw) // 2, (size - nh) // 2
        # Pixel centres: u -> (u + 0.5) * s - 0.5, then the bar offset.
        A = (
            np.array(
                [
                    [sx, 0, 0.5 * sx - 0.5 + x0],
                    [0, sy, 0.5 * sy - 0.5 + y0],
                    [0, 0, 1.0],
                ]
            )
            @ A
        )
    return A


#: Show-Harness core/sim/maniskill_scenes.py WRIST_MOUNTS["centered"]: the D415 orientation
#: on ``panda_hand`` without the stock rig's 2 cm lateral ``camera_link`` hop, so the finger
#: pair is centred (on their rig ``wrist_flip: both`` then puts the fingertips at the top;
#: the stock scenes' start pose needs a 270 deg rotation instead, see ``main``).
_Q_D415 = [0.0, 0.7071068, 0.0, 0.7071068]  # wxyz


def center_wrist_camera() -> None:
    """Move the stock ``panda_wristcam`` hand camera to the centred mount.

    Patched in place rather than registered under a new uid: the stock tabletop scenes
    (TableSceneBuilder) only place and pose robots whose uid they know."""
    import sapien
    from mani_skill.agents.robots.panda.panda_wristcam import PandaWristCam
    from mani_skill.sensors.camera import CameraConfig

    PandaWristCam._sensor_configs = property(
        lambda self: [
            CameraConfig(
                uid="hand_camera",
                pose=sapien.Pose(p=[0.035, 0.0, 0.036], q=_Q_D415),
                width=256,
                height=256,
                fov=np.pi / 2,
                near=0.01,
                far=100,
                mount=self.robot.links_map["panda_hand"],
            )
        ]
    )


#: Agentview for the stock scenes. Show-Harness's calibrated ``external_cam`` exists only on
#: the RLinf real2sim rigs (BlockPAP-v1 / BlockStack-v1, ./scenes.py). The stock
#: ``base_camera`` (eye [0.3, 0, 0.6], 128 px) faces the robot head-on, so the arm and
#: gripper hide a cube under the TCP. This pose (compared against the stock camera and
#: 7 others on PickCube/StackCube/PushCube seed 0, at reset and with the fingertips at the
#: cube) sits low in front of the robot, 15 deg toward its left: the cube stays visible at
#: reset and beside the fingers during the descent, and image left/right and bottom/top
#: stay close to the robot's -y/+y and +x/-x. 640x480 like their external_cam.
AGENTVIEW = {
    "eye": [0.6, 0.16, 0.45],
    "target": [-0.08, 0.0, 0.05],
    "fov_deg": 60.0,
    "width": 640,
    "height": 480,
}


@dataclass(frozen=True)
class RobotSpec:
    """One ``--robot``: a ManiSkill agent with a parallel gripper, driven in
    ``pd_ee_delta_pos`` (base-frame TCP translation, orientation held by the IK).

    ``gripper`` is the (open, close) gripper action held while the command lasts, None
    for a tool without one (the action is the translation alone); ``width`` how
    ``gripper_width`` is measured: ``("qpos",)`` the sum of the last two joint positions
    (two prismatic fingers), ``("pads", link_a, link_b, offset)`` the distance between two
    finger links minus their distance when closed on nothing, ``("none",)`` always 0.
    ``envs`` are the stock env ids its reset, visibility gate and reach were checked on
    (the rigs fix their own Panda). ``wrist`` is the hand camera: ``mount`` ("centered":
    the Panda's patched D415 mount; otherwise the agent's own link it is added on, with
    ``pose`` [p, q wxyz] from ManiSkill's ``*_wristcam`` variant), and the view transform;
    None: the robot has no camera link, and observations carry the agentview alone.
    ``ee_joints`` adds a ``pd_ee_delta_pos`` mode (ManiSkill's PDEEPosController on these
    joints and the agent's TCP link) to an agent that ships joint control only. ``arms``
    names the agents of a multi-robot uid (a tuple), in ManiSkill's agent order: each
    servo call drives one arm while the others hold still with their last gripper
    command."""

    uid: str | tuple[str, ...]
    name: str
    gripper: Optional[tuple[float, float]]
    width: tuple
    envs: tuple[str, ...]
    wrist: Optional[dict]
    ee_joints: Optional[tuple[str, ...]] = None
    arms: Optional[tuple[str, ...]] = None
    #: Control steps ``move_delta`` holds still after a gripper change (the fingers settle).
    gripper_steps: int = GRIPPER_STEPS
    #: The scene's own controller when it ships one (the bridge twins): ``pos_scale`` m per
    #: normalised unit (an unnormalised controller) and ``rot_dims`` zero rotation entries
    #: between the translation and the gripper (a pose controller held at its orientation).
    control_mode: str = "pd_ee_delta_pos"
    pos_scale: float = 1.0
    rot_dims: int = 0
    #: The TCP link of an agent without a ``tcp`` attribute.
    tcp_link: Optional[str] = None
    #: The agent's own camera used as the agentview (no oblique camera is added).
    agentview: Optional[str] = None
    #: The env's reward mode when the task's default cannot be computed for this robot
    #: (None: the task's default).
    reward_mode: Optional[str] = None
    #: ``(agent uids, the scene's mode)``: ``control_mode`` is added to those agents as a copy
    #: of that mode acting on the current pose (``use_target`` off). A target-based mode sums
    #: every commanded delta into its target, so a closed-loop servo pressing against the
    #: table winds the target up and the arm lunges when released.
    untargeted_from: Optional[tuple[tuple[str, ...], str]] = None

    @property
    def open(self) -> Optional[float]:
        return self.gripper[0] if self.gripper else None

    def gripper_action(self, command: float) -> Optional[float]:
        """``command`` > 0 opens, <= 0 closes (the servo's and pi's convention); None
        without a gripper."""
        if not self.gripper:
            return None
        return self.gripper[0] if command > 0 else self.gripper[1]

    def action(self, delta: np.ndarray, command: float) -> np.ndarray:
        """One control action: the normalised translation, then the gripper action (a
        robot with one)."""
        g = self.gripper_action(command)
        if self.pos_scale != 1.0 or self.rot_dims:
            delta = np.concatenate([delta * self.pos_scale, np.zeros(self.rot_dims)])
        return delta if g is None else np.append(delta, g)


#: Stock tasks another robot owns: registered with it fixed (FIXED_ROBOT_ENVS) or built for
#: it alone (the panda_stick scenes: no gripper).
_OTHER_ROBOT = {
    "PickCubeWidowXAI-v1": "widowxai",
    "PushT-v1": "panda_stick",
    "DrawTriangle-v1": "panda_stick",
    "DrawSVG-v1": "panda_stick",
    "TwoRobotPickCube-v1": "panda_pair",
    "TwoRobotStackCube-v1": "panda_pair",
    "PutCarrotOnPlateInScene-v1": "widowx250s",
    "PutEggplantInBasketScene-v1": "widowx250s",
    "StackGreenCubeOnYellowCubeBakedTexInScene-v1": "widowx250s",
    "PutSpoonOnTableClothInScene-v1": "widowx250s",
}
#: The stock env ids the Panda's reset was checked on; PickCube-v1 has a per-robot
#: layout (ManiSkill's PICK_CUBE_CONFIGS: cube size, spawn area, goal height).
_ALL_STOCK = tuple(e for e in INSTRUCTIONS if e not in _OTHER_ROBOT)
#: ``--robot``: the ManiSkill 3.0.1 agents with a parallel gripper that the stock table
#: scene places (TableSceneBuilder) and that reach the tasks' objects in
#: ``pd_ee_delta_pos``. Measured on the box (reset, visibility gate, reach, MV_* probe):
#: see ``_ALL_STOCK`` for the Panda and ``envs`` for the others.
ROBOTS: dict[str, RobotSpec] = {
    # The default: panda_wristcam with Show-Harness's centred wrist mount (``main``).
    "panda": RobotSpec(
        uid="panda_wristcam",
        name="Franka Panda",
        gripper=(1.0, -1.0),
        width=("qpos",),
        envs=_ALL_STOCK,
        wrist={"mount": "centered", "rotation": 270, "flip": "none"},
    ),
    # Robotiq 2F-85 in delta mode: +1 closes by 0.15 rad per control step, -1 opens; held,
    # the command drives the knuckle to its limit (0.81 closed) or presses the object.
    # ``eef`` (the TCP) sits between the fingertips. The hand camera is
    # xarm6_robotiq_wristcam's, added on ``camera_link`` of xarm6_robotiq (the wristcam
    # uid is not placed by the table scene: its arm spawns inside the table).
    "xarm6_robotiq": RobotSpec(
        uid="xarm6_robotiq",
        name="UFactory xArm6 with a Robotiq 2F-85 gripper",
        gripper=(-1.0, 1.0),
        width=("pads", "left_inner_finger_pad", "right_inner_finger_pad", 0.0067),
        # PushCube / PokeCube put the goal (and PokeCube the cube) beyond its reach (x > 0.1,
        # 0.62 m from the base); PegInsertionSide resets a Panda's joint vector only;
        # PickSingleYCB has no xarm6 layout. PullCubeTool succeeds with the cube within
        # 0.6 m of the base, and the xArm6's base (x = -0.522) is 9 cm nearer the cube
        # than the Panda's: ~8 % of seeds start solved.
        envs=(
            "PickCube-v1",
            "StackCube-v1",
            "PullCube-v1",
            "LiftPegUpright-v1",
            "PlaceSphere-v1",
            "StackPyramid-v1",
            "PlugCharger-v1",
        ),
        # The dense rewards of StackCube / PlaceSphere divide by twice the last joint's upper
        # limit, the Panda's finger width; the Robotiq's last joint is the right inner finger,
        # limit 0 (measured): the ungrasp term is a division by zero. Success-based instead.
        reward_mode="sparse",
        wrist={
            "mount": "camera_link",
            "pose": [[0.0, 0.0, -0.05], [0.70710678, 0.0, 0.70710678, 0.0]],
            # Measured (PickCube / StackCube seed 0, world axes projected through the
            # camera): raw image left = +x, down = +y; 90 deg CCW gives the Panda's
            # convention (right = +y, bottom = +x) with the fingertips at the top corners.
            "rotation": 90,
            "flip": "none",
        },
    ),
    # Joint control only in ManiSkill: ``ee_joints`` adds pd_ee_delta_pos on its six arm
    # joints and ``ee_gripper_link``. wxai_base.urdf has no camera link (the D405 is on
    # widowxai_wristcam's wxai_follower.urdf, which PickCube has no layout for).
    "widowxai": RobotSpec(
        uid="widowxai",
        name="Trossen WidowX AI",
        gripper=(1.0, -1.0),
        width=("qpos",),
        # With the gripper held pointing down its reach ends ~0.37 m from the base (the
        # wrist pitch hits its limit): only PickCube's own layout (cube at x -0.25, goal up
        # to 0.2 m) is within it; the other scenes' objects sit at x ~ 0, 0.6 m away.
        envs=("PickCube-v1", "PickCubeWidowXAI-v1"),
        wrist=None,
        ee_joints=tuple(f"joint_{i}" for i in range(6)),
        # The carriages close from 87 mm to 4 mm in 6 control steps, under 1 mm by the 10th.
        gripper_steps=10,
    ),
    # A Panda holding a stick (ManiSkill's panda_stick: pd_ee_delta_pos on the arm, no
    # gripper, no camera link): the pushing and drawing scenes built for it.
    "panda_stick": RobotSpec(
        uid="panda_stick",
        name="Franka Panda with a stick",
        gripper=None,
        width=("none",),
        envs=("PushT-v1", "DrawTriangle-v1", "DrawSVG-v1"),
        wrist=None,
        gripper_steps=0,
    ),
    # Two Pandas facing each other across the table (the two-robot scenes): agent 0 at
    # y = -0.75 (the agentview's left), agent 1 at y = +0.75. The plain panda uid: the
    # table scene places ("panda", "panda") like the scenes' wristcam pair, and the
    # agentview shows both arms.
    "panda_pair": RobotSpec(
        uid=("panda", "panda"),
        name="two Franka Pandas",
        gripper=(1.0, -1.0),
        width=("qpos",),
        envs=("TwoRobotPickCube-v1", "TwoRobotStackCube-v1"),
        wrist=None,
        arms=("left", "right"),
    ),
    # The bridge twins' WidowX 250 S (the scene picks its flat-table or sink variant): its
    # arm_pd_ee_target_delta_pose_align2 controller, copied without its target (a Muse
    # episode pressed the gripper into the table, the summed target sent the arm 0.43 m on
    # the next release and left it at an unreachable target), takes an unnormalised
    # [dx, dy, dz] in m and a rotation (held at zero), then the normalised mimic gripper
    # (+1 open); the TCP is ee_gripper_link; the agentview is the scene's 3rd_view_camera
    # (with the real background composited behind the objects).
    "widowx250s": RobotSpec(
        uid="widowx250s",
        name="WidowX 250 S",
        gripper=(1.0, -1.0),
        width=("qpos",),
        envs=BRIDGE_ENVS,
        wrist=None,
        control_mode="pi_ee_delta_pose_gripper_pd_joint_pos",
        untargeted_from=(
            (
                "widowx250s_bridgedataset_flat_table",
                "widowx250s_bridgedataset_sink",
            ),
            "arm_pd_ee_target_delta_pose_align2_gripper_pd_joint_pos",
        ),
        pos_scale=DELTA_BOUND_M,
        rot_dims=3,
        tcp_link="ee_gripper_link",
        agentview="3rd_view_camera",
        # The mimic gripper closes (74 mm to 30 mm on nothing) in 3-4 control steps.
        gripper_steps=4,
    ),
}


#: MotorMind mode's arms: a parallel gripper, a wrist camera with depth (the clearance under the
#: tool) and a 20 Hz controller with a pose mode, which the Panda and the xArm6 have. ``gripper``
#: is the agent's gripper controller (a hold commands its joint where it is); ``open_rate`` the
#: step, in its action units, an opening's target moves past the fingers each tick, measured to
#: open about 4 mm of gap a tick (the Panda's fingers, normalised over [-0.01, 0.04] m, lag their
#: target like the arm; the Robotiq's knuckle in rad), where a full-open target opens them 31 mm
#: (Panda) or 64 mm (Robotiq) in one tick, too coarse for an open-to; ``caps`` the capability
#: fields: the Panda's are LIBERO's (the same arm and hand) with ManiSkill's 80 mm
#: finger span; the xArm6's span is the Robotiq's measured pad gap at the reset, its pad the
#: 2F-85's, its reach UFactory's 0.70 m (comfortable at LIBERO's share of it); its tilt limits
#: are not measured and repeat the Panda's.
MM_ROBOTS = {
    "panda": {
        "gripper": "gripper",
        "open_rate": 0.2,
        "caps": {
            "gripper_open_span_m": 0.08,
            "gripper_pad_length_m": rig.GRIPPER_PAD_LENGTH_M,
            "reach_m": 0.78,
            "comfortable_reach_m": 0.727,
            "tilt_limits_deg": {
                "roll_cw": 88.6,
                "roll_ccw": 83.7,
                "pitch_down": 91.7,
                "pitch_up": 53.6,
            },
        },
    },
    "xarm6_robotiq": {
        "gripper": "gripper_active",
        "open_rate": 0.04,
        "caps": {
            "gripper_open_span_m": 0.086,
            "gripper_pad_length_m": 0.022,
            "reach_m": 0.70,
            "comfortable_reach_m": 0.652,
            "tilt_limits_deg": {
                "roll_cw": 88.6,
                "roll_ccw": 83.7,
                "pitch_down": 91.7,
                "pitch_up": 53.6,
            },
        },
    },
}
#: Why the other ``--robot`` ids refuse MotorMind mode.
MM_REFUSED = {
    "widowxai": "has no wrist camera (no clearance under the tool) and no pose control",
    "panda_stick": "holds a stick: no fingers and no wrist camera",
    "panda_pair": "has two arms; MotorMind drives one",
    "widowx250s": "runs its scene's 5 Hz controller (a MotorMind tick is 0.05 s) and has no wrist camera",
}
#: MotorMind's per-tick limits (LIBERO's OSC output_max) and the share of a held command
#: ``pd_ee_delta_pose`` realises each control step, measured on PickCube seed 0 with both arms
#: (0.379-0.383 of a translation, 0.392 of a rotation, from the second step on; nothing after the
#: command stops): MM_CONTROL_MODE's bounds are the limits over these shares.
MM_POS_M = 0.05
MM_ROT_RAD = 0.5
MM_TRACK_POS = 0.38
MM_TRACK_ROT = 0.39
MM_CONTROL_MODE = "pi_mm_ee_delta_pose"
#: The side view: the task's human render camera (rendered only when asked), at MotorMind's
#: render size and the agentview's field of view.
MM_SIDE_CAMERA = "render_camera"


def mm_spec(spec: RobotSpec, robot: str, rig_env: bool) -> RobotSpec:
    """``spec`` in MotorMind mode: MM_CONTROL_MODE, pi's translation scaled to its bound and a zero
    rotation (``move_delta`` and the programs keep their metres). Refused on an RLinf rig (its
    recorded episodes' pd_ee_delta_pos is its contract) and on an arm outside MM_ROBOTS."""
    if rig_env:
        raise ValueError(
            "MotorMind mode (--mm) runs the stock scenes: an RLinf rig keeps the "
            "pd_ee_delta_pos control of its recorded episodes"
        )
    if robot not in MM_ROBOTS:
        raise ValueError(
            f"MotorMind mode (--mm) drives --robot {' or '.join(MM_ROBOTS)}; "
            f"{robot} {MM_REFUSED[robot]}"
        )
    return dataclasses.replace(
        spec,
        control_mode=MM_CONTROL_MODE,
        pos_scale=DELTA_BOUND_M / (MM_POS_M / MM_TRACK_POS),
        rot_dims=3,
    )


def add_mm_mode(agent_cls) -> None:
    """Add MM_CONTROL_MODE to ``agent_cls``: a copy of its ``pd_ee_delta_pose`` (the rotation about
    the TCP on base-aligned axes, acting on the current pose) whose bounds make one normalised unit
    realise MM_POS_M and MM_ROT_RAD a control step. Idempotent."""
    prop = agent_cls._controller_configs
    if getattr(prop.fget, "_pi_mm", False):
        return

    def configs(self):
        cfg = prop.fget(self)
        mode = dict(cfg["pd_ee_delta_pose"])
        arm = copy.deepcopy(mode["arm"])
        arm.pos_lower, arm.pos_upper = -MM_POS_M / MM_TRACK_POS, MM_POS_M / MM_TRACK_POS
        arm.rot_lower, arm.rot_upper = (
            -MM_ROT_RAD / MM_TRACK_ROT,
            MM_ROT_RAD / MM_TRACK_ROT,
        )
        return {**cfg, MM_CONTROL_MODE: {**mode, "arm": arm}}

    configs._pi_mm = True  # type: ignore[attr-defined]
    agent_cls._controller_configs = property(configs)


def _square(rgb: np.ndarray, depth: Optional[np.ndarray], k: np.ndarray):
    """A render padded square with centred black bars (depth 0 there), its intrinsics' principal
    point moved with the bars; a square render as it is."""
    h, w = rgb.shape[:2]
    n = max(h, w)
    if h == w:
        return rgb, depth, k
    y0, x0 = (n - h) // 2, (n - w) // 2
    out = np.zeros((n, n, 3), dtype=np.uint8)
    out[y0 : y0 + h, x0 : x0 + w] = rgb
    if depth is not None:
        d = np.zeros((n, n), dtype=np.float32)
        d[y0 : y0 + h, x0 : x0 + w] = depth
        depth = d
    k = np.array(k, dtype=np.float64)
    k[0, 2] += x0
    k[1, 2] += y0
    return out, depth, k


def add_wrist_camera(agent_cls, link: str, pose: list) -> None:
    """Give ``agent_cls`` a 256 px ``hand_camera`` on its ``link`` (in place, like
    ``center_wrist_camera``: the table scene only places uids it knows)."""
    import sapien
    from mani_skill.sensors.camera import CameraConfig

    agent_cls._sensor_configs = property(
        lambda self: [
            CameraConfig(
                uid="hand_camera",
                pose=sapien.Pose(p=pose[0], q=pose[1]),
                width=256,
                height=256,
                fov=np.pi / 2,
                near=0.01,
                far=100,
                mount=self.robot.links_map[link],
            )
        ]
    )


def add_ee_control(agent_cls, joints: tuple[str, ...]) -> None:
    """Add ``pd_ee_delta_pos`` to ``agent_cls``: ManiSkill's PDEEPosController (0.1 m
    bound, the arm's own gains) on ``joints`` and the agent's TCP link, with the
    gripper controller of its ``pd_joint_pos`` mode. Idempotent."""
    from mani_skill.agents.controllers import PDEEPosControllerConfig

    base = agent_cls._controller_configs
    # The mark sits on the wrapping property's getter (a property takes no attributes).
    if getattr(base.fget, "_pi_ee", False):
        return

    def configs(self):
        cfg = base.fget(self)
        arm = PDEEPosControllerConfig(
            joint_names=list(joints),
            pos_lower=-DELTA_BOUND_M,
            pos_upper=DELTA_BOUND_M,
            stiffness=self.arm_stiffness,
            damping=self.arm_damping,
            force_limit=self.arm_force_limit,
            ee_link=self.ee_link_name,
            urdf_path=self.urdf_path,
        )
        rest = {k: v for k, v in cfg["pd_joint_pos"].items() if k != "arm"}
        return {**cfg, "pd_ee_delta_pos": {"arm": arm, **rest}}

    prop = property(configs)
    prop.fget._pi_ee = True  # type: ignore[attr-defined]
    agent_cls._controller_configs = prop


def robot_spec(robot: str, env_id: str, rig: bool) -> RobotSpec:
    """The ``--robot`` spec, refused unless it was checked on ``env_id``; a rig
    (BlockPAP-v1 / BlockStack-v1) runs its own Panda only."""
    if robot not in ROBOTS:
        raise ValueError(f"unknown robot {robot!r}; one of {list(ROBOTS)}")
    spec = ROBOTS[robot]
    if rig:
        if robot != "panda":
            raise ValueError(
                f"{env_id} is a real2sim rig with its own Panda; --robot panda only"
            )
    elif env_id not in spec.envs:
        raise ValueError(f"--robot {robot} runs {list(spec.envs)}, not {env_id}")
    return spec


def add_untargeted_mode(agent_cls, base: str, name: str) -> None:
    """Add mode ``name`` to ``agent_cls``: a copy of its mode ``base`` whose arm acts on the
    current end-effector pose (``use_target`` off). Idempotent."""
    prop = agent_cls._controller_configs
    if getattr(prop.fget, "_pi_untargeted", False):
        return

    def configs(self):
        cfg = prop.fget(self)
        mode = dict(cfg[base])
        arm = copy.deepcopy(mode["arm"])
        arm.use_target = False
        return {**cfg, name: {**mode, "arm": arm}}

    configs._pi_untargeted = True  # type: ignore[attr-defined]
    agent_cls._controller_configs = property(configs)


def prepare_robot(spec: RobotSpec, wrist_mount: str) -> None:
    """Patch the agent class before ``gym.make``: the wrist camera and the EE mode."""
    from mani_skill.agents.registration import REGISTERED_AGENTS

    if spec.untargeted_from:
        uids, base = spec.untargeted_from
        for uid in uids:
            add_untargeted_mode(
                REGISTERED_AGENTS[uid].agent_cls, base, spec.control_mode
            )
        return
    if spec.arms or (spec.wrist is None and not spec.ee_joints):
        return  # the agent as it is: no wrist camera, its own EE mode
    cls = REGISTERED_AGENTS[spec.uid].agent_cls
    if spec.ee_joints:
        add_ee_control(cls, spec.ee_joints)
    if spec.wrist is None:
        return
    if spec.wrist["mount"] == "centered":
        if wrist_mount == "centered":
            center_wrist_camera()
    else:
        add_wrist_camera(cls, spec.wrist["mount"], spec.wrist["pose"])


class ManiskillEnvFacade(
    primitives.ScriptedMotions,
    MotorMindMixin,
    CodeRunMixin,
    MainThreadServeMixin,
    BaseEnvFacade,
):
    """One ManiSkill env (``num_envs=1``); every call runs on the main thread."""

    SERVICE_NAME = "maniskill-env"
    #: Control steps since the launch, the success latched since the last reset, the last step's
    #: info and gripper command (> 0 open), and code mode's run: the count before it and its
    #: video frames (class defaults so the registry can be built on a bare facade, as in the tests).
    _steps = 0
    _success_once = False
    _last_info: dict = {}
    _gripper_command = 1.0
    _run_start = 0
    _run_frames: list | tuple = ()
    #: MotorMind mode (``--mm``), the control step its episode began at, and the gripper action
    #: a hold sends (None: no hold).
    _mm = False
    _episode_start = 0
    _mm_hold_at: Optional[float] = None

    def __init__(
        self,
        *,
        env_id: str,
        seed: int,
        robot: str = "panda",
        wrist_mount: str = "centered",
        control_mode: str = "pd_ee_delta_pos",
        sim_backend: str = "physx_cpu",
        agentview: str = "oblique",
        view_size: int = 256,
        max_episode_steps: int = 100_000,
        settle_steps: int = 8,
        wrist_rotation: int | None = None,
        wrist_flip: str | None = None,
        scene: dict | None = None,
        mm: bool = False,
        mm_home: str = "refuse",
        mm_truth: str | None = None,
    ):
        super().__init__()
        import gymnasium as gym
        import mani_skill.envs  # noqa: F401 -- registers the stock env ids

        from pi_embodied_services.robots.maniskill import scenes

        if env_id not in ENV_IDS:
            raise ValueError(f"unknown env id {env_id!r}; one of {ENV_IDS}")
        #: An RLinf real2sim rig (./scenes.py) and its options, or None for a stock scene.
        self._rig = scenes.SCENES.get(env_id)
        #: The --robot (ROBOTS): gripper actions, width, wrist camera.
        self._robot = robot_spec(robot, env_id, bool(self._rig))
        self._mm = bool(mm)
        if self._mm:
            self._robot = mm_spec(self._robot, robot, bool(self._rig))
        wrist = self._robot.wrist or {}
        if wrist.get("mount") != "centered":
            # The Panda's --wrist-mount choice; another robot's camera is its own.
            wrist_mount = wrist.get("mount", "none")
        if wrist_rotation is None:
            wrist_rotation = wrist.get("rotation", 0)
        if wrist_flip is None:
            wrist_flip = wrist.get("flip", "none")
        robot_uids = self._robot.uid
        self._scene = None
        self._cameras = CAMERAS
        self._obs_mode = OBS_MODE
        table_z = 0.0
        if self._rig:
            # The rig fixes the robot, both cameras and the view transform (its training
            # contract); the stock-scene camera arguments do not apply.
            self._scene = scenes.scene_options(env_id, **(scene or {}))
            self._env = scenes.make_env(
                env_id,
                self._scene,
                obs_mode=OBS_MODE,
                control_mode=control_mode,
                sim_backend=sim_backend,
                max_episode_steps=int(max_episode_steps),
            )
            self._cameras = scenes.CAMERAS
            table_z = float(self._env.unwrapped.TABLE_Z)
            robot_uids, agentview = self._rig.robot_uids, scenes.CAMERAS["agentview"]
            wrist_mount = self._scene["wrist_mount"]
            wrist_rotation = scenes.VIEWS["wrist"]["rotation"]
            wrist_flip = scenes.VIEWS["wrist"]["flip"]
        else:
            if scene:
                raise ValueError(f"--scene options apply to {list(scenes.SCENES)} only")
            table_z = TABLE_Z.get(env_id, 0.0)
            prepare_robot(self._robot, wrist_mount)
            if self._mm:
                from mani_skill.agents.registration import REGISTERED_AGENTS

                add_mm_mode(REGISTERED_AGENTS[self._robot.uid].agent_cls)
            if self._robot.control_mode != "pd_ee_delta_pos":
                control_mode = self._robot.control_mode
            if self._robot.agentview:
                # The scene's own camera is the agentview; no camera is added.
                agentview = self._robot.agentview
                self._cameras = {"agentview": agentview}
            # An env id that fixes its robot (FIXED_ROBOT_ENVS) takes no robot_uids.
            fixed = env_id in FIXED_ROBOT_ENVS
            self._obs_mode = obs_mode_for(env_id)
            self._env = gym.make(
                env_id,
                num_envs=1,
                obs_mode=self._obs_mode,
                control_mode=control_mode,
                **({} if fixed else {"robot_uids": robot_uids}),
                **(
                    {"reward_mode": self._robot.reward_mode}
                    if self._robot.reward_mode
                    else {}
                ),
                sim_backend=sim_backend,
                max_episode_steps=int(max_episode_steps),
                sensor_configs=(
                    {}
                    if self._robot.agentview
                    else self._sensor_configs(
                        agentview, wrist=self._robot.wrist is not None
                    )
                ),
                # MotorMind's side view renders at its size, on demand only.
                **(
                    {
                        "human_render_camera_configs": {
                            MM_SIDE_CAMERA: {
                                "width": rig.CAMERA_PX,
                                "height": rig.CAMERA_PX,
                                "fov": np.deg2rad(AGENTVIEW["fov_deg"]),
                            }
                        }
                    }
                    if self._mm
                    else {}
                ),
            )
        self._seed = int(seed)
        self._settle_steps = int(settle_steps)
        self._wrist_rotation = int(wrist_rotation)
        self._wrist_flip = wrist_flip
        self._view_size = int(view_size)
        self._obs: dict = {}
        self._closed = False
        from mani_skill.utils.registration import REGISTERED_ENVS

        registered = REGISTERED_ENVS.get(env_id)
        self._meta = {
            "env_id": env_id,
            "seed": self._seed,
            "robot": robot,
            "robot_uids": robot_uids,
            "control_mode": control_mode,
            "reward_mode": self._env.unwrapped.reward_mode,
            "sim_backend": sim_backend,
            "agentview": agentview,
            "view_size": self._view_size,
            "settle_steps": self._settle_steps,
            "wrist_mount": wrist_mount,
            "wrist_rotation": self._wrist_rotation,
            "wrist_flip": wrist_flip,
            "scene": self._scene,
            "table_z": table_z,
            # A multi-robot env's action space is a dict: its per-agent shapes.
            "action_space": (
                list(self._env.action_space.shape)
                if self._env.action_space.shape is not None
                else {
                    k: list(v.shape) for k, v in self._env.action_space.spaces.items()
                }
            ),
            "gripper_action": (
                {"open": self._robot.gripper[0], "close": self._robot.gripper[1]}
                if self._robot.gripper
                else None
            ),
            "wrist": self._robot.wrist is not None or bool(self._rig),
            "arms": list(self._robot.arms) if self._robot.arms else None,
            # The task's registered episode length (SimplerEnv's for the bridge twins): a VLA-alone
            # baseline's step budget. The server itself never truncates before max_episode_steps.
            "episode_steps": getattr(registered, "max_episode_steps", None),
            "mm": self._mm,
        }
        #: The last gripper command of each arm (> 0 open), held while another arm moves.
        self._grip = [1.0] * len(self._robot.arms or [None])
        self._mm_setup(mm_home, mm_truth)

    def _register_rpc(self) -> None:
        super()._register_rpc()
        self._rpc["env.state"] = self.state
        self._rpc["env.servo"] = self.servo
        self._rpc["env.move_delta"] = self.move_delta
        self._rpc["env.ground_truth_poses"] = self.ground_truth_poses
        # pi's VLA adapter tools (manifest "internal": a policy loop, never a program's primitive).
        self._rpc["env.vla_observation"] = self.vla_observation
        self._rpc["env.vla_step"] = self.vla_step
        self._readonly_methods.add("env.vla_observation")
        # MotorMind mode (utils/motormind.py): the observation and one segment of an action.
        self._rpc.update(self._mm_rpc())
        # Tools and code primitives: packages/embodied/src/primitives/manifests/maniskill.json.
        self._manifest_code_run(
            "maniskill",
            have=self._has,
            move_m=self._code_move_m,
            check=self._code_check,
            reply=self._code_reply,
            begin=self._begin_run,
            finish=self._finish_run,
        )

    #: ``--ik`` was given and the arm has an IK model (``main``: env.preview_reach answers).
    _ik = False
    #: ``--scripted``: push, pull, pick, place (utils/primitives.py, the registry's exec/primitive).
    _scripted_on = False

    def _has(self, capability: str) -> bool:
        """What this server can serve of the manifest's ``requires``."""
        return {
            "sam3": "env.detect" in self._rpc,
            "unidepth": "env.enhance_depth" in self._rpc,
            "ik": self._ik,
            "scripted": self._scripted_on,
            "back_project": "env.back_project" in self._rpc,
            "privileged": True,
        }.get(capability, False)

    # ---- code mode (run_code) ----

    def _begin_run(self) -> None:
        self._run_start = self._steps
        self._run_frames = []

    def _finish_run(self) -> dict:
        """The run's effect for pi: control steps taken, the success latched since the reset,
        the new observation (the tools' ``obs``), the last step's flags, the gripper command
        (> 0 open) and the run's video frames (agentview and wrist side by side, as pi's video
        records them; the agentview alone without a wrist camera)."""
        return {
            "steps": self._steps - self._run_start,
            "success": self._success_once,
            "obs": self._pack(self._obs),
            "info": program_info(self._last_info),
            "gripper": 1 if self._gripper_command > 0 else -1,
            "frames": list(self._run_frames),
        }

    def _keep_frames(self, packs) -> None:
        for p in packs:
            if len(self._run_frames) >= CODE_MAX_FRAMES:
                self._run_frames = self._run_frames[::2]
            views = [p["agentview"]] + ([p["wrist"]] if "wrist" in p else [])
            self._run_frames.append(np.concatenate(views, axis=1))

    @staticmethod
    def _robot_state(pack: dict) -> dict:
        """An observation without its images."""
        return {k: v for k, v in pack.items() if k not in ("agentview", "wrist")}

    def _code_reply(self, method: str, out: Any) -> Any:
        """What a program receives: of a step's info only the flags, no reward, and no images
        of a motion (they go to the run's video)."""
        if method in ("env.move_delta", *primitives.SCRIPTED_METHODS):
            self._keep_frames(out["frames"])
            return {
                **out["result"],
                "info": program_info(out["info"]),
                "state": self._robot_state(out["obs"]),
            }
        if method == "env.servo":
            packs, info = out
            self._keep_frames(packs)
            return [[self._robot_state(p) for p in packs], program_info(info)]
        if method == "env.state":
            return {**out, "info": program_info(out["info"])}
        if method == "env.step":
            pack, _rew, terminated, truncated, info = out
            self._keep_frames([pack])
            return {
                "terminated": terminated,
                "truncated": truncated,
                "info": program_info(info),
                "state": self._robot_state(pack),
            }
        if method == "env.chunk_step":
            packs, _rews, terms, truncs, info = out
            packs = packs if isinstance(packs, list) else [packs]
            self._keep_frames(packs)
            states = [self._robot_state(p) for p in packs]
            return {
                "steps": int(len(terms)),
                "terminated": bool(np.any(terms)),
                "truncated": bool(np.any(truncs)),
                "info": program_info(info),
                "state": states[-1],
                **({"states": states} if len(states) > 1 else {}),
            }
        return out

    def _code_move_m(self, method: str, kwargs: dict) -> float:
        """How far a program's call may move the TCP (the run's translation cap)."""
        if method == "env.move_delta":
            return float(
                np.linalg.norm(np.asarray(kwargs["delta_xyz"], dtype=np.float64))
            )
        if method in primitives.SCRIPTED_METHODS:
            # The path the call runs: the travel up, across, the motion and the way back.
            mover = self._mover()
            start = mover.current()
            return primitives.path_length(
                start,
                primitives.legs_for(
                    method, start, kwargs, gripper=mover.gripper is not None
                ),
            )
        if method == "env.servo":
            target = np.asarray(kwargs["target_xyz"], dtype=np.float64).reshape(3)
            # The arm the call drives (a two-arm robot's state has no top-level tcp_pos).
            agent = self._agents[self._arm(kwargs.get("arm"))]
            tcp = _np(self._tcp(agent).p).reshape(-1)
            return float(np.linalg.norm(target - tcp))
        if method in ("env.step", "env.chunk_step"):
            a = kwargs["action"] if method == "env.step" else kwargs["actions"]
            # pi's convention, per arm: [dx, dy, dz, gripper], or [dx, dy, dz] without a gripper.
            per = 3 + (self._robot.gripper is not None)
            a = np.clip(np.asarray(a, dtype=np.float64).reshape(-1, per)[:, :3], -1, 1)
            return float(np.linalg.norm(a, axis=1).sum() * DELTA_BOUND_M)
        return 0.0

    def _code_check(self, method: str, kwargs: dict) -> None:
        """Refuse a program's call that the run's wall clock could not bound."""
        if (
            method == "env.servo"
            and int(kwargs.get("max_steps", 8)) > CODE_MAX_SERVO_STEPS
        ):
            raise ValueError(
                f"max_steps is at most {CODE_MAX_SERVO_STEPS} per call in code mode"
            )
        if method == "env.chunk_step":
            dim = (3 + (self._robot.gripper is not None)) * len(
                self._robot.arms or [None]
            )
            n = np.asarray(kwargs["actions"], dtype=np.float64).size // dim
            if n > CODE_MAX_CHUNK:
                raise ValueError(
                    f"chunk_step takes at most {CODE_MAX_CHUNK} actions per call in code mode"
                )

    # ---- helpers ----

    @staticmethod
    def _sensor_configs(agentview: str, wrist: bool = True) -> dict:
        """The agentview pose (``oblique`` = AGENTVIEW, or the scene's ``stock`` camera)
        and a 256 px wrist render (on a robot with a wrist camera)."""
        cfg: dict = {"hand_camera": {"width": 256, "height": 256}} if wrist else {}
        if agentview == "oblique":
            from mani_skill.utils import sapien_utils

            cfg["base_camera"] = {
                "pose": sapien_utils.look_at(AGENTVIEW["eye"], AGENTVIEW["target"]),
                "fov": np.deg2rad(AGENTVIEW["fov_deg"]),
                "width": AGENTVIEW["width"],
                "height": AGENTVIEW["height"],
            }
        return cfg

    @property
    def _agent(self):
        return self._env.unwrapped.agent

    @property
    def _agents(self) -> list:
        """The arm agents, in ``RobotSpec.arms`` order (the one agent of a single arm)."""
        agent = self._agent
        return list(agent.agents) if self._robot.arms else [agent]

    def _arm(self, arm: Optional[str]) -> int:
        """The index of ``arm`` (required on a multi-arm robot, refused on one arm)."""
        arms = self._robot.arms
        if not arms:
            if arm is not None:
                raise ValueError(f"--robot {self._meta['robot']} has one arm; no arm")
            return 0
        if arm not in arms:
            raise ValueError(f"arm must be one of {list(arms)}, not {arm!r}")
        return arms.index(arm)

    def _env_action(self, actions: list) -> Any:
        """Per-arm actions as the env takes them: the array (one arm) or a dict keyed by
        the multi-agent action space's agent ids, in agent order."""
        if not self._robot.arms:
            return actions[0]
        return dict(zip(self._env.action_space.spaces.keys(), actions))

    def _hold(self) -> Any:
        """Every arm still, each with its last gripper command."""
        return self._env_action(
            [self._robot.action(np.zeros(3), g).astype(np.float32) for g in self._grip]
        )

    def _rgb(self, obs: dict, name: str) -> np.ndarray:
        """One view through Show-Harness's transform: orient (wrist only) -> letterbox.

        Their 4:3 wrist crop is not applied: after the 270 deg rotation the fingertips sit
        at the top and bottom of the left edge, and the crop would cut them off."""
        rgb = _np(obs["sensor_data"][self._cameras[name]]["rgb"])[0].astype(np.uint8)
        if self._rig:
            from pi_embodied_services.robots.maniskill import scenes

            v = scenes.VIEWS[name]
            return scenes.prepare_view(
                rgb, v["rotation"], v["flip"], v["crop"], self._view_size
            )
        if name == "wrist":
            rgb = _orient(rgb, self._wrist_rotation, self._wrist_flip)
        return _letterbox(rgb, self._view_size) if self._view_size else rgb

    def _depth(self, obs: dict, name: str) -> np.ndarray:
        """Metric depth (float32 m, 0 = none) of one view, through the same orientation,
        crop and letterbox as :meth:`_rgb`, so pixel (row, col) of both is one ray."""
        raw = _np(obs["sensor_data"][self._cameras[name]]["depth"])[0]
        depth = raw.reshape(raw.shape[:2]).astype(np.float32) / 1000.0  # int16 mm
        if self._rig:
            from pi_embodied_services.robots.maniskill import scenes

            v = scenes.VIEWS[name]
            depth = _orient(depth, v["rotation"], v["flip"])
            h, w = depth.shape
            crop = v["crop"]
            if crop and abs(w / h - crop) >= 1e-6:
                if w / h > crop:
                    nw = int(round(h * crop))
                    depth = depth[:, (w - nw) // 2 : (w - nw) // 2 + nw]
                else:
                    nh = int(round(w / crop))
                    depth = depth[(h - nh) // 2 : (h - nh) // 2 + nh]
            if not self._view_size:
                return np.ascontiguousarray(depth)
            h, w = depth.shape
            scale = min(self._view_size / w, self._view_size / h)
            return _place_depth(depth, int(h * scale), int(w * scale), self._view_size)
        if name == "wrist":
            depth = _orient(depth, self._wrist_rotation, self._wrist_flip)
        if not self._view_size:
            return np.ascontiguousarray(depth)
        h, w = depth.shape
        scale = self._view_size / max(h, w)
        nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
        return _place_depth(depth, nh, nw, self._view_size)

    def _gripper_width(self, qpos: np.ndarray, agent=None) -> float:
        """The finger opening, m (``RobotSpec.width``); about 0 closed on nothing."""
        width = self._robot.width
        if width[0] == "none":
            return 0.0
        if width[0] == "qpos":
            return float(qpos[-1] + qpos[-2])
        links = (agent or self._agent).robot.links_map
        a, b = (_np(links[n].pose.p).reshape(-1) for n in width[1:3])
        return max(0.0, float(np.linalg.norm(a - b)) - width[3])

    @property
    def _has_wrist(self) -> bool:
        return self._meta["wrist"]

    def _tcp(self, agent):
        """The agent's TCP pose (``RobotSpec.tcp_link`` for an agent without ``tcp``)."""
        if self._robot.tcp_link:
            return agent.robot.links_map[self._robot.tcp_link].pose
        return agent.tcp.pose

    def _arm_state(self, agent) -> dict:
        tcp = self._tcp(agent)
        qpos = _np(agent.robot.get_qpos()).reshape(-1)
        return {
            "tcp_pos": _np(tcp.p).reshape(-1).astype(np.float32),
            "tcp_quat_wxyz": _np(tcp.q).reshape(-1).astype(np.float32),
            "gripper_width": self._gripper_width(qpos, agent),
            "qpos": qpos.astype(np.float32),
        }

    def _state(self) -> dict:
        """The arm's TCP pose, gripper opening and joints; a multi-arm robot's per arm
        under ``arms``."""
        if not self._robot.arms:
            return self._arm_state(self._agent)
        return {
            "arms": {
                name: self._arm_state(agent)
                for name, agent in zip(self._robot.arms, self._agents)
            }
        }

    def _pack(self, obs: dict) -> dict:
        """The agentview, the wrist view (a robot with a wrist camera only) and the state."""
        self._obs = obs
        views = {"agentview": self._rgb(obs, "agentview")}
        if self._has_wrist:
            views["wrist"] = self._rgb(obs, "wrist")
        return {**views, **self._state()}

    @staticmethod
    def _info(info: dict) -> dict:
        out = {}
        for key, value in info.items():
            if isinstance(value, dict):
                continue
            arr = _np(value).reshape(-1)
            if arr.size == 1:
                out[key] = arr[0].item()
            elif arr.size:
                out[key] = arr
        return out

    def _step(self, action) -> tuple:
        limit = DOT_LIMIT.get(self._meta["env_id"])
        if limit and int(getattr(self._env.unwrapped, "draw_step", 0)) >= limit:
            # Out of dots: a further env.step would raise (IndexError); report the end.
            info = {**getattr(self, "_last_info", {}), "step_limit": True}
            return self._obs, 0.0, False, True, info
        if isinstance(action, dict):
            a = {
                k: np.asarray(v, dtype=np.float32).reshape(1, -1)
                for k, v in action.items()
            }
        else:
            a = np.asarray(action, dtype=np.float32).reshape(1, -1)
        obs, rew, term, trunc, info = self._env.step(a)
        self._steps += 1
        info = self._info(info)
        if self._rig:
            # BlockStack reports no grasp flag at all (BlockPAP only its lift-based
            # is_cube_grasped): add ManiSkill's contact-based one for the carried object.
            env = self._env.unwrapped
            held = env.agent.is_grasping(getattr(env, self._rig.carried))
            info["is_grasped"] = bool(_np(held).reshape(-1)[0])
        self._success_once = self._success_once or bool(info.get("success"))
        self._last_info = info
        # The one arm's gripper command (code mode's run result); a two-arm robot's actions are
        # per agent and a stick has no gripper element.
        if not isinstance(a, dict) and self._robot.gripper is not None:
            g = float(a.reshape(-1)[-1])
            self._gripper_command = (
                1.0
                if abs(g - self._robot.open) <= abs(g - self._robot.gripper[1])
                else -1.0
            )
            # move_delta's "gripper changed" test reads it (a program's raw steps included).
            self._grip[0] = self._gripper_command
        return (
            obs,
            float(_np(rew).reshape(-1)[0]),
            bool(_np(term).reshape(-1)[0]),
            bool(_np(trunc).reshape(-1)[0]),
            info,
        )

    # ---- gym-like surface ----

    def reset(self, seed: int | None = None):
        """Reset to ``seed`` (default: the launch seed), then hold still with the gripper
        open for ``settle_steps`` (Show-Harness ``reset_maniskill``); an RLinf rig resets
        like its training episodes (``scenes.reset``)."""
        self._grip = [1.0] * len(self._grip)
        hold = self._hold()
        self._success_once = False
        if self._rig:
            from pi_embodied_services.robots.maniskill import scenes

            last: list = []
            self._meta["layout"] = scenes.reset(
                self._env,
                self._meta["env_id"],
                self._scene,
                self._seed if seed is None else int(seed),
                lambda: last.append(self._step(hold)),
            )
            obs, info = last[-1][0], last[-1][4]
            self.check_visible(obs)
            self._episode_start = self._steps
            return self._pack(obs), info
        obs, info = self._env.reset(seed=self._seed if seed is None else int(seed))
        info = self._info(info)
        goals = SHOW_GOALS.get(self._meta["env_id"], [])
        if goals:
            show_goals(self._env.unwrapped, goals)
            obs = self._env.unwrapped.get_obs()
        for _ in range(self._settle_steps):
            obs, _r, _te, _tr, info = self._step(hold)
        self.check_visible(obs)
        self._episode_start = self._steps
        if self._mm:
            self._mm_hold_at = None
            self._mm_place_side()
            self._mm_new_episode()
        return self._pack(obs), info

    def visible_pixels(self, obs: dict) -> dict:
        """Agentview pixels of each task actor (per-actor segmentation of base_camera)."""
        seg = _np(obs["sensor_data"][self._cameras["agentview"]]["segmentation"])
        seg = seg[0, ..., 0]
        env = self._env.unwrapped
        out = {}
        actors = [self._rig.carried, self._rig.target] if self._rig else None
        for name in actors or TASK_ACTORS.get(self._meta["env_id"], []):
            ids = _np(_actor(env, name).per_scene_id).reshape(-1)
            out[name] = int(np.isin(seg, ids).sum())
        return out

    def check_visible(self, obs: dict) -> None:
        """Refuse an episode whose agentview does not show every task actor: a hidden
        object makes the planner's failure meaningless (the stock PickCube camera hid the
        cube behind the gripper). Raising fails the reset, so the robot never starts."""
        px = self.visible_pixels(obs)
        self._meta["visible_px"] = px
        hidden = {k: v for k, v in px.items() if v < MIN_VISIBLE_PX}
        if hidden:
            raise RuntimeError(
                f"task objects not visible in the agentview after reset: {hidden} px "
                f"(need >= {MIN_VISIBLE_PX}); refusing the episode"
            )

    def _split(self, action) -> Any:
        """A flat code-mode action in pi's convention, ``[dx, dy, dz, gripper]`` per arm
        (``[dx, dy, dz]`` without a gripper; arms concatenated in arm order), as the env
        takes it: the gripper value keeps its magnitude with the robot's sign (the
        Robotiq's +1 closes, so pi's +1 open becomes -1), the translation the robot's
        scale and zero rotation (``RobotSpec.action``). The Panda's is unchanged."""
        a = np.asarray(action, dtype=np.float32).reshape(-1)
        n = len(self._robot.arms or [None])
        out = []
        for arm in a.reshape(n, -1):
            # Normalised like every pd_ee_delta_pos action: [-1, 1] (0.1 m), also for a robot
            # whose controller takes metres unnormalised (the bridge WidowX), whose cap
            # (_code_move_m) assumes it.
            native = self._robot.action(np.clip(arm[:3], -1, 1), 1.0).astype(np.float32)
            if self._robot.gripper:
                native[-1] = arm[3] * self._robot.gripper[0]
            out.append(native)
        return self._env_action(out)

    def step(self, action):
        obs, rew, term, trunc, info = self._step(self._split(action))
        return self._pack(obs), rew, term, trunc, info

    def chunk_step(self, actions, *, return_all_frames: bool = False):
        """Run ``actions`` [N, 4] in one call; stops early on ``stop``, termination,
        truncation or success. Arrays hold one entry per executed action."""
        frames, rews, terms, truncs = [], [], [], []
        info: dict = {}
        dim = (3 + (self._robot.gripper is not None)) * len(self._robot.arms or [None])
        for action in np.asarray(actions, dtype=np.float32).reshape(-1, dim):
            if self.stop_requested():
                info["cancelled"] = True
                break
            obs, rew, term, trunc, info = self._step(self._split(action))
            frames.append(obs)
            rews.append(rew)
            terms.append(term)
            truncs.append(trunc)
            if term or trunc or info.get("success"):
                break
        if not frames:
            obs = self._pack(self._obs)
            return ([obs] if return_all_frames else obs), [], [], [], info
        packed = [self._pack(o) for o in frames] if return_all_frames else None
        last = packed[-1] if packed else self._pack(frames[-1])
        return (
            packed if return_all_frames else last,
            np.asarray(rews, dtype=np.float32),
            np.asarray(terms, dtype=bool),
            np.asarray(truncs, dtype=bool),
            info,
        )

    def servo(
        self,
        target_xyz,
        gripper: float,
        *,
        gain: float = 1.3,
        tol_m: float = 0.002,
        min_steps: int = 2,
        max_steps: int = 8,
        arm: Optional[str] = None,
        past_success: bool = False,
    ):
        """Drive the TCP to ``target_xyz`` (world, m) with the gripper command held (> 0
        open, <= 0 close; the robot's gripper action, ``RobotSpec.gripper``): each
        control step commands ``clip(error * gain / 0.1)``, until the error is below
        ``tol_m`` (after ``min_steps``), ``max_steps``, success or ``stop`` (``past_success``:
        on through success and termination, for ``move_delta``'s retreat; a truncation ends
        it and is said in ``info["truncated"]``). The closed-loop
        2 cm execution of Show-Harness's real2sim tokenizer; open-loop steps fall short when
        the arm reverses (PD lag). A multi-arm robot drives ``arm``; the others hold still
        with their last gripper command. Returns ``[frames, info]`` with one frame per step,
        each with the action it applied (flat: every arm's in agent order) and its
        ``success`` (a call that ran no step returns the current frame alone, without them)."""
        target = np.asarray(target_xyz, dtype=np.float64).reshape(3)
        idx = self._arm(arm)
        agent = self._agents[idx]
        self._grip[idx] = float(gripper)
        frames: list = []
        info: dict = {}
        for k in range(int(max_steps)):
            if self.stop_requested():
                info["cancelled"] = True
                break
            err = target - _np(self._tcp(agent).p).reshape(-1).astype(np.float32)
            if k >= int(min_steps) and np.linalg.norm(err) < tol_m:
                break
            actions = [
                self._robot.action(np.zeros(3), g).astype(np.float32)
                for g in self._grip
            ]
            actions[idx] = self._robot.action(
                np.clip(self._to_root(err, agent) * gain / DELTA_BOUND_M, -1, 1),
                float(gripper),
            )
            a = self._env_action(actions)
            obs, _rew, term, trunc, info = self._step(a)
            # The env action of the step and its success, for the Flywheel recorder.
            frames.append(
                {
                    **self._pack(obs),
                    "action": np.concatenate(
                        [np.asarray(x, dtype=np.float32).reshape(-1) for x in actions]
                    ),
                    "success": bool(info.get("success")),
                }
            )
            if past_success and trunc:
                info = {**info, "truncated": True}
            if trunc or (not past_success and (term or info.get("success"))):
                break
        if not frames:
            frames.append(self._pack(self._obs))
        return frames, info

    def move_delta(
        self,
        delta_xyz,
        gripper: Optional[str] = None,
        arm: Optional[str] = None,
        retreat: bool = False,
    ) -> dict:
        """Translate the TCP by ``delta_xyz`` (m; base frame on a one-arm robot at the table's
        -x end, the world frame on the pair and the bridge twins), optionally opening or
        closing the gripper first: the :func:`phases` legs, each a closed-loop :meth:`servo`
        (``GAIN``, ``SERVO_TOL_M``), stopping at the success latched since the reset, a
        cancelled leg (``stop``) or the drawing scenes' step limit. At most ``MAX_MOVE_M`` per
        call. A two-arm robot moves ``arm``, the other holding still. ``retreat``: the lift
        before a finish is checked (the units verifier's), which runs after the success too:
        straight up, without a gripper command, until a truncation; the success stays latched.
        Returns ``result``
        (``commanded_m``, ``moved_m``, ``gripper``, ``env_steps``, ``arm``, ``step_limit``),
        ``frames`` (every control step, as :meth:`servo` returns them), ``obs`` (the last
        observation) and ``info`` (the last step's)."""
        delta = [float(v) for v in np.asarray(delta_xyz, dtype=np.float64).reshape(3)]
        norm = math.hypot(*delta)
        if not norm <= MAX_MOVE_M:
            raise ValueError(
                f"delta moves {round(norm, 4)} m; the limit is {MAX_MOVE_M} m per call. Split the motion."
            )
        if gripper not in (None, "open", "close"):
            raise ValueError(f"gripper must be open or close, not {gripper!r}")
        if gripper and self._robot.gripper is None:
            raise ValueError(
                "this robot holds a stick and has no gripper; leave `gripper` out"
            )
        names = self._robot.arms
        if names and arm not in names:
            raise ValueError(
                f"this robot has two arms; arm must be one of {', '.join(names)}"
            )
        if not names and arm is not None:
            raise ValueError("this robot has one arm; leave `arm` out")
        idx = self._arm(arm)
        if retreat and (
            gripper is not None or delta[0] or delta[1] or not delta[2] > 0
        ):
            raise ValueError(
                "a retreat lifts straight up and commands no gripper: delta_xyz [0, 0, > 0], no `gripper`"
            )
        if self._success_once and not retreat:
            return {
                "result": {"error": "the task is already solved; call finish"},
                "frames": [],
                "obs": self._pack(self._obs),
                "info": dict(self._last_info),
            }
        before = self._grip[idx]
        command = before if gripper is None else (1.0 if gripper == "open" else -1.0)
        changed = (command > 0) != (before > 0)
        agent = self._agents[idx]
        start = [float(v) for v in _np(self._tcp(agent).p).reshape(-1)[:3]]
        frames: list = []
        info: dict = dict(self._last_info)
        steps = 0
        limited = False
        for target, lo, hi in phases(
            start, delta, changed, self._robot.gripper_steps, STEP_M
        ):
            if self._success_once and not retreat:
                break
            legs, info = self.servo(
                target,
                command,
                gain=GAIN,
                tol_m=SERVO_TOL_M,
                min_steps=lo,
                max_steps=hi,
                arm=arm,
                past_success=retreat,
            )
            frames.extend(legs)
            steps += sum(1 for f in legs if "action" in f)
            limited = bool(info.get("step_limit"))
            if info.get("cancelled") or limited or info.get("truncated"):
                break
        end = [float(v) for v in _np(self._tcp(agent).p).reshape(-1)[:3]]
        result: dict = {
            **({"arm": arm} if arm else {}),
            "commanded_m": [round(v, 4) for v in delta],
            "moved_m": [round(e - s, 4) for e, s in zip(end, start)],
            "gripper": "open" if command > 0 else "close",
            "env_steps": steps,
        }
        if limited:
            # The drawing scenes' step budget is spent (DOT_LIMIT): nothing more can run.
            result["step_limit"] = primitives.STEP_LIMIT
        if info.get("cancelled"):
            result["cancelled"] = True
        obs = frames[-1] if frames else self._pack(self._obs)
        return {"result": result, "frames": frames, "obs": obs, "info": info}

    # ---- the scripted primitives (--scripted; utils/primitives.py) ----

    def enable_scripted(self) -> None:
        """--scripted: serve push, pull, pick and place, in code.api too (``_has``)."""
        self._scripted_on = True
        self._register_scripted()

    def _mover(self) -> primitives.Mover:
        """move_delta (its legs, gripper hold, stop and success latch) and a gripper change in
        place, as utils/primitives.py runs them, on a one-arm robot."""
        if self._robot.arms:
            raise ValueError(
                f"--robot {self._meta['robot']} has two arms; the scripted primitives move one"
            )
        agent = self._agents[0]

        def move(delta, g):
            out = self.move_delta([float(v) for v in delta], gripper=g)
            r = out["result"]
            error = r.get("error") or r.get("step_limit")
            return {
                "frames": out["frames"],
                "control_steps": r.get("env_steps", 0),
                **({"error": error} if error else {}),
                **({"cancelled": True} if r.get("cancelled") else {}),
            }

        return primitives.Mover(
            current=lambda: _np(self._tcp(agent).p).reshape(-1)[:3].astype(np.float64),
            move=move,
            gripper=(lambda g: move(np.zeros(3), g)) if self._robot.gripper else None,
            stop=self.stop_requested,
            solved=lambda: self._success_once,
            max_step=MAX_MOVE_M,
        )

    def _scripted(self, method: str, kwargs: dict) -> dict:
        """move_delta's answer for a scripted path: ``result`` (the run's report with
        ``env_steps`` and the gripper command held), every control step as ``frames``, the last
        observation and step info. Nothing moves when the arguments are refused; a solved task
        runs nothing, as move_delta."""
        mover = self._mover()
        legs = primitives.legs_for(
            method, mover.current(), kwargs, gripper=mover.gripper is not None
        )
        if self._success_once:
            return {
                "result": {"error": "the task is already solved; call finish"},
                "frames": [],
                "obs": self._pack(self._obs),
                "info": dict(self._last_info),
            }
        out = primitives.run(method.removeprefix("env."), legs, mover)
        frames = out.pop("frames")
        out["env_steps"] = out.pop("control_steps")
        out["gripper"] = "open" if self._grip[0] > 0 else "close"
        obs = frames[-1] if frames else self._pack(self._obs)
        return {
            "result": out,
            "frames": frames,
            "obs": obs,
            "info": dict(self._last_info),
        }

    def vla_observation(
        self, main: str = "agentview", wrist: Optional[str] = None
    ) -> dict:
        """What a VLA adapter takes: the raw sensor frames of the cameras ``main`` and ``wrist``
        (uint8 [H, W, 3] as rendered, no orientation, crop or letterbox: the policy's own
        preprocessing applies; the bridge twins' with their real background composited) and the
        one arm's state [tcp xyz, tcp quat wxyz, gripper width] (float32 [8])."""
        if self._robot.arms:
            raise ValueError(
                f"--robot {self._meta['robot']} has two arms; no VLA runs it"
            )

        def raw(name: str) -> np.ndarray:
            rgb = _np(self._obs["sensor_data"][self._camera(name)]["rgb"])[0]
            return np.ascontiguousarray(rgb.astype(np.uint8))

        s = self._arm_state(self._agent)
        state = np.concatenate(
            [s["tcp_pos"], s["tcp_quat_wxyz"], [s["gripper_width"]]]
        ).astype(np.float32)
        return {
            "main": raw(main),
            "wrist": raw(wrist) if wrist else None,
            "state": state,
        }

    def vla_step(self, actions, action_space: str) -> dict:
        """Execute a VLA adapter's action chunk [N, 7] in ``action_space``, translated into this
        robot's control mode (:func:`vla_actions`): one control step per action, stopping early on
        ``stop``, termination, truncation or success (latched since the reset: a solved task runs
        nothing). Returns ``frames`` (every control step, with the native action it applied and
        its success, as :meth:`servo` returns them), ``obs`` (the last observation), ``info``
        (the last step's), ``steps``, ``gripper`` (the command held, > 0 open) and
        ``cancelled``."""
        native = vla_actions(action_space, self._meta["robot"], actions)
        if self._success_once:
            return {
                "error": "the task is already solved; call finish",
                "frames": [],
                "obs": self._pack(self._obs),
                "info": dict(self._last_info),
                "steps": 0,
                "gripper": self._gripper_command,
            }
        frames: list = []
        info: dict = dict(self._last_info)
        cancelled = False
        for a in native:
            if self.stop_requested():
                cancelled = True
                break
            obs, _rew, term, trunc, info = self._step(a)
            frames.append(
                {
                    **self._pack(obs),
                    "action": a,
                    "success": bool(info.get("success")),
                }
            )
            if term or trunc or info.get("success"):
                break
        return {
            "frames": frames,
            "obs": frames[-1] if frames else self._pack(self._obs),
            "info": info,
            "steps": len(frames),
            "gripper": self._gripper_command,
            **({"cancelled": True} if cancelled else {}),
        }

    # ---- MotorMind mode (utils/motormind.py) ----

    def _mm_place_side(self) -> None:
        """MotorMind's side view: the task's render camera moved by the rig's side mount (aim at the
        base + 0.47 m on the table, the agentview's standoff, base +Y, 35 deg up); again after
        every reset, which may rebuild the camera from its config."""
        from mani_skill.utils import sapien_utils

        base = _np(self._agent.robot.pose.p).reshape(-1)
        m = rig.side_mount(base, self._meta["table_z"], AGENTVIEW["eye"])
        pose = sapien_utils.look_at(m["eye"], m["aim"])
        cam = self._env.unwrapped.scene.human_render_cameras[MM_SIDE_CAMERA]
        cam.camera.set_local_pose(pose.sp)

    def _mm_static(self) -> dict:
        if not self._mm:
            raise RuntimeError(
                "MotorMind mode needs the env server started with --mm (its pose control); "
                f"this one runs {self._meta['control_mode']}"
            )
        pose = self._agent.robot.pose
        q = _np(pose.q).reshape(-1)
        return {
            "body": self._agent.robot.root.name,
            "pos": _np(pose.p).reshape(-1).astype(np.float64).tolist(),
            "xmat": rig.quat_xyzw_matrix(q[[1, 2, 3, 0]]),
            "max_translation_m": MM_POS_M,
            "max_rotation_rad": MM_ROT_RAD,
            "fingers": True,
            "caps": MM_ROBOTS[self._meta["robot"]]["caps"],
        }

    def _mm_tool(self) -> tuple[np.ndarray, np.ndarray]:
        tcp = self._tcp(self._agent)
        q = _np(tcp.q).reshape(-1).astype(np.float64)
        return _np(tcp.p).reshape(-1).astype(np.float64), rig.quat_xyzw_matrix(
            q[[1, 2, 3, 0]]
        )

    def _mm_opening(self) -> float:
        return self._gripper_width(_np(self._agent.robot.get_qpos()).reshape(-1))

    def _mm_opening_ahead(self) -> float:
        """The finger gap a tick from now: the gap and its last tick's change (the fingers chase
        an absolute target several mm a tick), so an open-to holds them before they pass it."""
        return self._mm_opening() + self._mm_opening_step

    def _mm_tick(self, dp_world, dr_world, grip: float, until=None) -> None:
        """One control step of MM_CONTROL_MODE: the increments in the base frame over MotorMind's
        per-tick limits, the rotation negated (ManiSkill 3.0.1's pose mode turns the tool the
        other way about the commanded base axis: measured on both arms, every axis), and the
        gripper channel as the robot's close or open action, or for 0 its finger joint held where
        it was when the hold began; an opening ramps its target (MM_ROBOTS ``open_rate``)."""
        arm = np.concatenate(
            [
                np.clip(self._to_root(np.asarray(dp_world)) / MM_POS_M, -1, 1),
                np.clip(-self._to_root(np.asarray(dr_world)) / MM_ROT_RAD, -1, 1),
            ]
        )
        if grip > 0:
            self._mm_hold_at = None
            g = self._robot.gripper[1]
        elif grip < 0:
            self._mm_hold_at = None
            now, full = self._mm_finger_action(), self._robot.gripper[0]
            rate = MM_ROBOTS[self._meta["robot"]]["open_rate"]
            g = (
                full
                if abs(full - now) <= rate
                else now + math.copysign(rate, full - now)
            )
        else:
            if self._mm_hold_at is None:
                self._mm_hold_at = self._mm_finger_action()
            g = self._mm_hold_at
        self._obs = self._step(np.append(arm, g).astype(np.float32))[0]

    def _mm_finger_action(self) -> float:
        """The gripper action that holds the fingers where they are: the controlled finger joint's
        position in its controller's action units (the Panda's normalised over [lower, upper],
        the Robotiq's radians)."""
        ctrl = self._agent.controller.controllers[
            MM_ROBOTS[self._meta["robot"]]["gripper"]
        ]
        q = float(_np(ctrl.qpos).reshape(-1)[int(ctrl.control_joint_indices[0])])
        c = ctrl.config
        if not c.normalize_action:
            return q
        return 2.0 * (q - c.lower) / (c.upper - c.lower) - 1.0

    def _mm_status(self) -> tuple[bool, bool, int]:
        # No horizon: the server runs past the task's registered length (max_episode_steps),
        # MotorMind's budget is the mission's clock.
        return self._success_once, False, self._steps - self._episode_start

    def _mm_cameras(self) -> dict:
        return {
            "scene": self._cameras["agentview"],
            "side": MM_SIDE_CAMERA,
            "wrist": self._cameras["wrist"],
        }

    def _mm_shots(self, cameras: dict, size: int, depth) -> dict:
        """The sensors' raw renders of the last control step (the side view rendered now), with
        SAPIEN's OpenCV calibration; a render that is not square is padded square (``_square``),
        as the mosaic tiles squares."""
        env = self._env.unwrapped
        out = {}
        for name, cam in cameras.items():
            d = None
            if cam == MM_SIDE_CAMERA:
                rgb = _np(env.render_rgb_array(cam))[0]
                param = env.scene.human_render_cameras[cam].get_params()
            else:
                data = self._obs["sensor_data"][cam]
                rgb = _np(data["rgb"])[0]
                param = self._obs["sensor_param"][cam]
                if name in depth:
                    raw = _np(data["depth"])[0]
                    d = raw.reshape(raw.shape[:2]).astype(np.float32) / 1000.0
            w2c = np.eye(4)
            w2c[:3] = _np(param["extrinsic_cv"])[0]
            rgb, d, k = _square(rgb.astype(np.uint8), d, _np(param["intrinsic_cv"])[0])
            out[name] = {
                "rgb": rgb,
                "K": k,
                "cam2world": np.linalg.inv(w2c),
                **({"depth": d} if d is not None else {}),
            }
        return out

    def _mm_video_frame(self):
        """The episode video's frame of a tick: the agentview and the wrist view side by side, as
        the motions' frames are."""
        return np.concatenate(
            [self._rgb(self._obs, "agentview"), self._rgb(self._obs, "wrist")], axis=1
        )

    def _mm_reset_scene(self) -> None:
        self.reset()

    def _mm_truth_extra(self) -> dict:
        info = self._info(self._env.unwrapped.evaluate())
        return {
            "success_now": bool(info.get("success")),
            "objects": self.ground_truth_poses()["poses"],
        }

    def _to_root(self, vec: np.ndarray, agent=None) -> np.ndarray:
        """A world-frame vector in the robot base's frame, where ``pd_ee_delta_pos``
        acts: unchanged for a base at the identity rotation (the one-arm table scenes),
        rotated for a base turned about z (the two-robot scenes' arms)."""
        q = _np((agent or self._agent).robot.pose.q).reshape(-1)
        if np.allclose(q, [1.0, 0.0, 0.0, 0.0]):
            return vec
        from scipy.spatial.transform import Rotation

        r = Rotation.from_quat([q[1], q[2], q[3], q[0]])  # xyzw
        return r.inv().apply(vec)

    def state(self) -> dict:
        """TCP pose, gripper opening and the current success flags (no stepping)."""
        info = self._info(self._env.unwrapped.evaluate())
        return {**self._state(), "info": info}

    def ground_truth_poses(self, names=None) -> dict:
        """World poses of ``names`` (default all) from the scene's own object list
        (``--privileged``): its actors (goal markers included) and its articulations other
        than the robot."""
        env = self._env.unwrapped
        # A multi-robot scene's agent holds its arms in ``agents``.
        robots = [a.robot for a in getattr(env.agent, "agents", [env.agent])]
        objects = {
            **env.scene.actors,
            **{
                k: a
                for k, a in env.scene.articulations.items()
                if not any(a is r for r in robots)
            },
        }
        return ground_truth.respond(
            {
                name: ground_truth.pose(
                    _np(o.pose.p).reshape(-1), _np(o.pose.q).reshape(-1)
                )
                for name, o in objects.items()
            },
            names,
        )

    def _camera(self, camera_name: str) -> str:
        if camera_name == "wrist" and not self._has_wrist:
            raise ValueError(f"--robot {self._meta['robot']} has no wrist camera")
        return self._cameras[camera_name]

    def render_camera(
        self, camera_name: str = "agentview", depth: bool = False, **_: Any
    ):
        """Latest frame of ``agentview`` or ``wrist``, as the model sees it; with ``depth``,
        ``[rgb, depth_m]`` (float32 metres, 0 = none: the letterbox bars) on the same pixels."""
        self._camera(camera_name)
        rgb = self._rgb(self._obs, camera_name)
        # A scene without depth (obs_mode_for) answers with the image alone.
        if not depth or "depth" not in self._obs_mode:
            return rgb
        return [rgb, self._depth(self._obs, camera_name)]

    def get_camera_meta(self, camera_name: str = "agentview", **_: Any) -> dict:
        """OpenCV intrinsics and camera-to-world extrinsic of a sensor camera (raw sensor
        pixels, before the orientation and letterbox of ``render_camera``)."""
        param = self._obs["sensor_param"][self._camera(camera_name)]
        w2c = np.eye(4)
        w2c[:3] = _np(param["extrinsic_cv"])[0]
        return {
            "intrinsic_K": _np(param["intrinsic_cv"])[0],
            "extrinsic_cam2world": np.linalg.inv(w2c),
        }

    def view_intrinsics(self, camera_name: str = "agentview") -> np.ndarray:
        """The 3x3 intrinsics of the view ``render_camera`` returns (the sensor's K through the
        view's orientation, crop and letterbox): pixel (row, col) of that image and of its depth
        back-projects with it."""
        name = self._camera(camera_name)
        K = _np(self._obs["sensor_param"][name]["intrinsic_cv"])[0].astype(np.float64)
        h, w = _np(self._obs["sensor_data"][name]["rgb"])[0].shape[:2]
        if self._rig:
            from pi_embodied_services.robots.maniskill import scenes

            v = scenes.VIEWS[camera_name]
            A = view_pixel_map(
                h,
                w,
                rotation=v["rotation"],
                flip=v["flip"],
                crop=v["crop"],
                size=self._view_size,
                exact_scale=True,
            )
        elif camera_name == "wrist":
            A = view_pixel_map(
                h,
                w,
                rotation=self._wrist_rotation,
                flip=self._wrist_flip,
                size=self._view_size,
            )
        else:
            A = view_pixel_map(h, w, size=self._view_size)
        return A @ K

    # ---- back-projection (--back-project; utils/back_projection.py) ----

    def enable_back_project(self) -> None:
        """--back-project: serve env.back_project, in code.api too (``_has``)."""
        if "depth" not in self._obs_mode:
            raise ValueError(
                f"--back-project needs depth, and {self._meta['env_id']} renders none"
            )
        self._rpc["env.back_project"] = self.back_project
        self._readonly_methods.add("env.back_project")

    def back_project(
        self,
        row: Optional[int] = None,
        col: Optional[int] = None,
        camera: str = "agentview",
        row_range=None,
        col_range=None,
        z_min: Optional[float] = None,
        z_max: Optional[float] = None,
        pixels=None,
    ):
        """World xyz (the frame of ``tcp_pos``) of pixel (row, col) of the ``camera`` image as
        the model sees it, through the rendered depth and the view's own intrinsics; the
        letterbox bars have none. Beside it ``from_tcp``, the offset from the TCP
        that ``move_delta`` takes. Region mode and ``pixels``: ``back_projection.answer``."""
        _rgb, depth = self.render_camera(camera, depth=True)
        xyz = back_projection.world_map(
            depth,
            self.view_intrinsics(camera),
            self.get_camera_meta(camera)["extrinsic_cam2world"],
        )
        out = back_projection.answer(
            xyz,
            {"camera": camera, "image_size": list(xyz.shape[:2])},
            row=row,
            col=col,
            row_range=row_range,
            col_range=col_range,
            z_min=z_min,
            z_max=z_max,
            pixels=pixels,
        )
        # Two arms have no one tcp_pos to measure from.
        tcp = self._state().get("tcp_pos")
        return out if tcp is None else back_projection.with_offset(out, tcp)

    def get_task_language(self) -> str:
        if self._rig:
            return self._rig.instruction
        return INSTRUCTIONS.get(self._meta["env_id"], self._meta["env_id"])

    def get_env_meta(self) -> dict:
        return dict(self._meta)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._env.close()


def _view_with_intrinsics(facade: ManiskillEnvFacade):
    """The perception view: render_view's rgb and depth with the view's own intrinsics."""
    base = render_view(facade, intrinsics=False)

    def view(camera: str) -> dict:
        out = base(camera)
        out["intrinsic_K"] = facade.view_intrinsics(camera)
        return out

    return view


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--transport", choices=["http"], default="http")
    p.add_argument("--host", type=str, default="127.0.0.1")
    p.add_argument("--port", type=int, default=0)
    p.add_argument("--env-id", choices=ENV_IDS, default="BlockPAP-v1")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--robot",
        choices=list(ROBOTS),
        default="panda",
        help="the arm (ROBOTS); the rigs run their own Panda (panda only)",
    )
    p.add_argument(
        "--wrist-mount",
        choices=["centered", "camera_link"],
        default="centered",
        help="the Panda's wrist camera mount; another robot's is its own",
    )
    p.add_argument("--sim-backend", default="physx_cpu")
    p.add_argument("--agentview", choices=["oblique", "stock"], default="oblique")
    p.add_argument(
        "--view-size", type=int, default=256, help="letterbox square, px (0 = raw)"
    )
    p.add_argument("--settle-steps", type=int, default=8)
    # Measured on the stock scenes (PickCube seed 0, cube projected through the wrist
    # calibration while stepping MV_LEFT / MV_FWD): the centred camera renders image right =
    # -x, image down = +y, i.e. 90 deg off Show-Harness's RLinf rig, whose calibrated start
    # pose rolls the hand; their `flip: both` would put MV_FWD at the image left here.
    # Rotating 270 (CCW, no flip) gives the agentview's convention: image right = +y
    # (MV_RIGHT), image bottom = +x (MV_FWD); the fingertips sit at the left edge and the
    # point under the TCP at mid-height, 31-41 % of the width from the left.
    # Another robot's wrist transform (ROBOTS[...].wrist) was measured the same way; the
    # default is the robot's.
    p.add_argument(
        "--wrist-rotation", type=int, choices=[0, 90, 180, 270], default=None
    )
    p.add_argument(
        "--wrist-flip",
        choices=["none", "vertical", "horizontal", "both"],
        default=None,
    )
    p.add_argument(
        "--back-project",
        action="store_true",
        help="serve env.back_project, the world xyz of a pixel (utils/back_projection.py)",
    )
    p.add_argument(
        "--scripted",
        action="store_true",
        help="serve the scripted push, pull, pick and place (utils/primitives.py)",
    )
    p.add_argument(
        "--scene",
        default="",
        help="RLinf rig options as key=value,... (scenes.py: table_tex, cam_t, traj_id, "
        "layout, cam_jitter, wrist_mount, wrist_resolution); the rig ignores the camera flags",
    )
    p.add_argument(
        "--parent-watch",
        action="store_true",
        help="watch parent process via stdin pipe and exit when it dies",
    )
    p.add_argument(
        "--mm",
        action="store_true",
        help="MotorMind mode: the pose control env.mm_run_step drives (MM_CONTROL_MODE)",
    )
    p.add_argument(
        "--mm-home",
        choices=list(MM_HOME),
        default="refuse",
        help="MotorMind mode's home: refused, or the episode reset",
    )
    p.add_argument(
        "--mm-truth", default=None, help="MotorMind mode's privileged truth log (jsonl)"
    )
    add_perception_arguments(p, sam3=True)
    reach.add_ik_argument(p)
    add_cuda_argument(p)
    args = p.parse_args()
    # SAPIEN renders on the visible GPU (utils/gpu.py); its Vulkan still opens a ~6 MiB context on
    # every GPU while enumerating them.
    pin_cuda(args.cuda_device)

    facade = ManiskillEnvFacade(
        env_id=args.env_id,
        seed=args.seed,
        robot=args.robot,
        sim_backend=args.sim_backend,
        agentview=args.agentview,
        view_size=args.view_size,
        settle_steps=args.settle_steps,
        wrist_mount=args.wrist_mount,
        wrist_rotation=args.wrist_rotation,
        wrist_flip=args.wrist_flip,
        scene=dict(kv.split("=", 1) for kv in args.scene.split(",") if kv) or None,
        mm=args.mm,
        mm_home=args.mm_home,
        mm_truth=args.mm_truth,
    )
    # --ik: env.preview_reach through the ik service's model of the arm (ik_server ROBOTS; the other
    # arms answer "unknown").
    ik_model = IK_MODELS.get(facade._meta["robot"])

    def _wxyz_to_xyzw(q) -> list[float]:
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        return [float(q[1]), float(q[2]), float(q[3]), float(q[0])]

    def _base() -> dict:
        pose = facade._agent.robot.pose
        return {"pos": _np(pose.p).reshape(-1), "quat_xyzw": _wxyz_to_xyzw(_np(pose.q))}

    reach.install_preview_reach(
        facade,
        reach.reach_from_args(args, ik_model) if ik_model else None,
        joints=lambda: _np(facade._agent.robot.get_qpos()).reshape(-1)[
            : IK_JOINTS[ik_model]
        ],
        eef_quat_xyzw=lambda: _wxyz_to_xyzw(facade._state()["tcp_quat_wxyz"]),
        base_pose=_base,
    )
    # --sam3 / --unidepth: env.detect, env.select_detection, env.reject_detection, env.enhance_depth
    # (no rendered depth here: enhance_depth supplies it). The views are letterboxed: no K.
    facade._ik = bool(ik_model and getattr(args, "ik", ""))
    # The manifest's one parameter set: preview_reach(xyz, quat_xyzw) (utils/reach.py takes pos).
    by_pos = facade._rpc["env.preview_reach"]

    def preview_reach(xyz, quat_xyzw=None) -> dict:
        return by_pos(xyz, quat_xyzw=quat_xyzw)

    facade._rpc["env.preview_reach"] = preview_reach
    if args.back_project:
        facade.enable_back_project()
    if args.scripted:
        # Before perception, which expires its ids after every motion (MOTION_METHODS).
        facade.enable_scripted()
    install_perception(
        facade,
        args,
        cameras=["agentview", "wrist"],
        # The views are oriented and letterboxed: their intrinsics are the sensor's K through the
        # same steps (view_intrinsics), so UniDepth and the camera points see the true focal length.
        view=_view_with_intrinsics(facade),
        mutating=("env.servo", "env.vla_step", "env.mm_run_step"),
    )
    try:
        facade.serve(
            transport=args.transport,
            host=args.host,
            port=args.port,
            parent_watch=args.parent_watch,
        )
    finally:
        facade.close()


if __name__ == "__main__":
    main()
