"""Simulation-only actions shared by the different manipulation interfaces."""

from __future__ import annotations

import math
import re

import numpy as np

from .camera import Camera
from .feedback import pressures

# Goal and target markers that a task lists among its objects: not things to pick.
MARKER = re.compile(r"(?:^|_)(?:goal|target)(?:$|[:_])", re.IGNORECASE)

MOVES = {
    "MV_FWD": (1, 0, 0),
    "MV_BACK": (-1, 0, 0),
    "MV_LEFT": (0, 1, 0),
    "MV_RIGHT": (0, -1, 0),
    "MV_UP": (0, 0, 1),
    "MV_DOWN": (0, 0, -1),
}


def number(x, low, high):
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not low <= x <= high:
        raise ValueError(f"Expected a number in [{low}, {high}]")
    return float(x)


def vector(x, n, limit):
    if not isinstance(x, list) or len(x) != n:
        raise ValueError(f"Expected {n} coordinates")
    return np.array([number(v, -limit, limit) for v in x])


class Controller:
    def __init__(self, driver):
        self.driver = driver
        self.camera = Camera(driver)
        self.latest = []
        self.caption = ""

    def close(self):
        self.camera.close()
        self.driver.close()

    def observe(self, cloud=False):
        d = self.driver
        view = self.camera.capture()
        images = self.camera.additional()
        if cloud:
            view["depth"] = self.camera.cloud()
            view["views"] = self.camera.views()
        arms = {s: {**d.state(s), "pads": pressures(d, s)} for s in d.sides}
        return {
            **view,
            "images": images,
            "arms": arms,
            "table": d.table,
            "view": {
                "yaw": self.camera.yaw,
                "pitch": self.camera.pitch,
                "distance": self.camera.radius,
            },
            "viewDefault": {
                "yaw": d.view[0],
                "pitch": d.view[1],
                "distance": d.distance,
            },
            "step": d.steps,
            "reward": d.reward,
            "ended": bool(d.ended),
            "success": d.success,
            "successEver": bool(d.succeeded),
            "engine": d.engine,
            "objects": d.objects(),
            "last": self.latest,
            "message": self.caption,
            "controls": {"grip": d.grips, "rotation": d.rotates, "joints": d.joints},
        }

    def _move(self, targets):
        for s, t in targets.items():
            if t.opening != self.driver.openings[s] and not self.driver.grips:
                raise ValueError("This task locks the gripper")
            if t.rotate is not None and not self.driver.rotates:
                raise ValueError("This backend locks end-effector orientation")
            if np.linalg.norm(t.xyz - self.driver.position(s)) > 1.2:
                raise ValueError("Target is outside the arm's workspace")
        self.driver.move(targets)
        self.latest.append(
            {
                "step": self.driver.steps,
                "arms": {
                    s: self.driver.position(s).tolist() for s in self.driver.sides
                },
            }
        )

    def _units(self, action):
        steps = action["steps"]
        if not isinstance(steps, list) or not 1 <= len(steps) <= 64:
            raise ValueError("Expected a short unit sequence")
        d = self.driver
        tokens = set(MOVES) | {"STILL"}
        if d.grips:
            tokens.update(("GRASP", "RELEASE"))
        if d.rotates:
            tokens.update(("ROTATE_CCW", "ROTATE_CW"))
        for units in steps:
            if (
                not isinstance(units, dict)
                or set(units) != set(d.sides)
                or not set(units.values()) <= tokens
            ):
                raise ValueError("Unit or arm is unavailable on this task")
            if all(u == "STILL" for u in units.values()):
                raise ValueError("At least one arm must move")
        size = number(action.get("mm", 20), 1, 100) / 1000
        angle = math.radians(number(action.get("degrees", 10), 1, 28))
        for units in steps:
            goals = d.targets()
            for side, key in units.items():
                goal = goals[side]
                if key in MOVES:
                    goal.xyz += np.array(MOVES[key]) * size
                elif key in ("GRASP", "RELEASE"):
                    goal.opening = float(key == "RELEASE")
                elif key.startswith("ROTATE_"):
                    goal.rotate = np.array(
                        [0.0, 0.0, (angle if key == "ROTATE_CW" else -angle)]
                    )
            self._move(goals)
            if d.ended:
                break

    def _approach_waypoint(self, side, point, opening):
        """Recompute short native moves from the observed pose. Never alter the scene."""
        d = self.driver
        previous = np.linalg.norm(point - d.position(side))
        if previous > 1.2:
            raise ValueError("Target is outside the arm's workspace")
        stalled = 0
        # A full image-space move can exceed one controller update by an order
        # of magnitude. Limit both the change in setpoint and total native work.
        for _ in range(min(16, max(1, 600 // d.budget))):
            start = d.position(side).copy()
            targets = d.targets()
            targets[side].opening = opening
            targets[side].xyz = start + (point - start) * min(
                1.0, d.waypoint_spacing / max(previous, 1e-9)
            )
            self._move(targets)
            error = np.linalg.norm(point - d.position(side))
            if d.ended or error <= 0.003:
                break
            stalled = stalled + 1 if previous - error < 0.0007 else 0
            if stalled >= 2:
                break
            previous = error

    def _pixels(self, pair, z=None):
        if not isinstance(pair, list) or len(pair) != 2:
            raise ValueError("Expected two pixel fractions")
        return self.camera.world(number(pair[0], 0, 1), number(pair[1], 0, 1), z=z)

    def dispatch(self, action):
        if not isinstance(action, dict):
            raise ValueError("Expected a GUI action")
        self.latest = []
        self.caption = ""
        d = self.driver
        kind = action["type"]
        settle = action.get("settle", False)
        if not isinstance(settle, bool) or (
            settle and (kind != "waypoint" or "deg" in action)
        ):
            raise ValueError("Settle requires a position waypoint without rotation")
        if kind == "view":
            yaw = number(action["yaw"], -360, 360)
            pitch = number(action["pitch"], -90, -5)
            radius = number(action["distance"], 0.18, 3.0)
            self.camera.yaw, self.camera.pitch, self.camera.radius = yaw, pitch, radius
            return
        if d.ended:
            raise ValueError("Episode over. Reset first.")
        if kind == "end":
            d.ended = True
            return
        if kind == "units":
            self._units(action)
            return
        side = action.get("arm", d.sides[0])
        if side not in d.sides:
            raise ValueError("Select one of the active arms")
        targets = d.targets()
        target = targets[side]
        if "opening" in action:
            if not d.grips:
                raise ValueError("This task locks the gripper")
            target.opening = number(action["opening"], 0, 1)
        rotation = None
        if "deg" in action:
            if kind not in ("jog", "waypoint", "pixel", "line") or not d.rotates:
                raise ValueError("This action does not support rotation")
            rotation = np.deg2rad(vector(action["deg"], 3, 28))
        if kind == "jog":
            target.xyz += vector(action.get("mm", [0, 0, 0]), 3, 150) / 1000
        elif kind == "joints":
            if not d.joints:
                raise ValueError("This task exposes no joint control")
            angles = vector(action["radians"], len(d.q(side)), 2 * math.pi)
            low, high = d.ranges(side).T
            if np.any(angles < low - 1e-6) or np.any(angles > high + 1e-6):
                raise ValueError("Joint limit exceeded")
            target.angles = np.clip(angles, low, high)
        elif kind == "waypoint":
            target.xyz = vector(action["xyz"], 3, 4)
        elif kind == "grip":
            if "opening" not in action:
                raise ValueError("Missing gripper command")
        elif kind == "pixel":
            hit = self._pixels(action["uv"])
            target.xyz = hit.copy()
            target.xyz[2] += number(action.get("lift", 60), -40, 350) / 1000
        elif kind == "line":
            start = self._pixels(action["start"])
            end = self._pixels(action["end"], z=float(start[2]))
            dz = number(action.get("lift", 60), -30, 250) / 1000
            start[2] += dz
            end[2] += dz
            if np.linalg.norm(end - start) > 0.7:
                raise ValueError("Draw a shorter stroke")
            target.xyz = start
            self._move(targets)
            if d.ended:
                return
            target.xyz = end
            target.angles = None
        elif kind == "skill":
            self._skill(side, action)
            return
        else:
            raise ValueError("Unknown manipulation control")
        target.rotate = rotation
        if settle:
            self._approach_waypoint(side, target.xyz, target.opening)
        else:
            self._move(targets)
        if kind in ("waypoint", "pixel", "line"):
            error = 1000 * np.linalg.norm(d.position(side) - target.xyz)
            self.caption = f"Position error {error:.1f} mm"

    def _skill(self, side, action):
        d = self.driver
        name = action["name"]
        amount = number(action.get("mm", 50), 1, 180) / 1000
        objects = d.objects()
        key = action.get("object", "")
        if not isinstance(key, str) or (name == "pick" and MARKER.search(key)):
            raise ValueError("Select a task object")
        coords = objects.get(key)
        if name in ("approach", "align", "pick", "lower") and coords is None:
            raise ValueError("Select a task object")
        here = d.position(side)
        start = d.openings[side]
        if name in ("open", "close", "pick") and not d.grips:
            raise ValueError("This task locks the gripper")
        if name in ("open", "close"):
            path = [(here.copy(), float(name == "open"))]
        elif name in ("lift", "descend"):
            path = [(here + [0.0, 0.0, amount if name == "lift" else -amount], start)]
        elif name in ("approach", "align", "lower"):
            z = {"approach": coords[2] + amount, "align": here[2], "lower": coords[2]}[
                name
            ]
            path = [(np.array([*coords[:2], z]), start)]
        elif name == "pick":
            cube = np.array(coords)
            above = cube + [0.0, 0.0, max(0.08, amount)]
            path = [
                (here.copy(), 1.0),
                (above, 1.0),
                (above, 1.0),
                (cube + [0.0, 0.0, 0.035], 1.0),
                (cube, 1.0),
                (cube, 0.0),
                (cube, 0.0),
                (cube + [0.0, 0.0, amount / 2], 0.0),
                (cube + [0.0, 0.0, amount], 0.0),
            ]
        else:
            raise ValueError("Unknown primitive")
        for point, opening in path:
            goals = d.targets()
            goals[side].xyz = point
            goals[side].opening = opening
            self._move(goals)
            if d.ended:
                break
