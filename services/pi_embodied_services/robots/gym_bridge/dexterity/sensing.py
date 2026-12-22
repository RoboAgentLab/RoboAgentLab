"""Read the W01 fingertip arrays and score held or nested cups from physical contacts."""

import base64
import math

import mujoco as mj
import numpy as np

from .scene import FINGERS, TABLE, TIP, N

TASKS = {
    "insert": (
        "竖销入孔",
        "捏起直立的销钉，对准插孔，放到底后完全松手，保持稳定 0.5 秒。",
    ),
    "nest": ("蓝杯套入白杯", "拿起蓝杯，将它放入白杯，完全松手并保持稳定 0.5 秒。"),
    "lift": ("提起蓝杯", "将蓝杯竖直提离桌面至少 6 厘米，持续握稳 1 秒。"),
    "gentle": (
        "轻握提杯",
        "竖直提起蓝杯至少 6 厘米，连续 1 秒握稳，期间每个指垫法向力都不超过 6 N。",
    ),
}
SAMPLE_MS = 5
# Sensor and grader use distinct channels. A link touching a cup is not necessarily touching it with its pad.
OBJECT = 5
RECEIVER = 6
DESK = 7
ROBOT = 8
FLOOR = 9


def _classify(body, geom):
    if body in ("blue_cup", "peg"):
        return OBJECT
    if body in ("white_cup", "hole_block"):
        return RECEIVER
    if geom == "table":
        return DESK
    if geom == "ground":
        return FLOOR
    for i, name in enumerate(FINGERS):
        if body.startswith("right_" + name + "_"):
            return i
    return ROBOT


class Contacts:
    def __init__(self, model):
        self.m = model
        bodies = [model.body(model.geom_bodyid[i]).name for i in range(model.ngeom)]
        self.parts = np.array(
            [_classify(b, model.geom(i).name) for i, b in enumerate(bodies)]
        )
        self.pads = np.array([TIP.index(b) if b in TIP else -1 for b in bodies])
        self.wrench = np.zeros(6)
        self.force = np.zeros(5)
        self.peak = np.zeros(5)
        self.fingers = set()

    def read(self, d):
        self.force.fill(0)
        self.fingers.clear()
        self.on_desk = self.receiver_supported = self.touching = self.nested = (
            self.bottomed
        ) = False
        for i, c in enumerate(d.contact):
            g, h = c.geom
            a, b = self.parts[g], self.parts[h]
            if a > b:
                g, h, a, b = h, g, b, a
            if a > RECEIVER or (b < OBJECT and a < OBJECT):
                continue
            mj.mj_contactForce(self.m, d, i, self.wrench)
            fn = self.wrench[0]
            if fn < 0.0001:
                continue
            if self.pads[g] >= 0 and b in (OBJECT, RECEIVER, DESK):
                self.force[self.pads[g]] += fn
            if a < OBJECT and b == OBJECT:
                self.fingers.add(int(a))
            if (a in (OBJECT, RECEIVER) and b == ROBOT) or (
                a < OBJECT and b in (OBJECT, RECEIVER)
            ):
                self.touching = True
            if (a, b) == (OBJECT, DESK):
                self.on_desk = True
            if (a, b) == (RECEIVER, DESK):
                self.receiver_supported = True
            if (a, b) == (OBJECT, RECEIVER):
                self.nested = True
                if self.m.geom(h).name == "socket_floor":
                    self.bottomed = True
        np.maximum(self.peak, self.force, out=self.peak)


class Score:
    """RoboAgentLab's own criteria. The upstream example provides no scorer."""

    def __init__(self, task):
        self.task = task
        self.held_ms = 0
        self.was_lifted = False
        self.outcome = "running"
        self.hold_required = 500 if task in ("nest", "insert") else 1000

    def update(self, d, contacts):
        if self.outcome != "running":
            return
        peg_task = self.task == "insert"
        a, b = ("peg", "hole_block") if peg_task else ("blue_cup", "white_cup")
        item = d.body(a)
        receptacle = d.body(b)
        pos = item.xpos
        offset = pos - receptacle.xpos
        if min(pos[2], receptacle.xpos[2]) < TABLE - 0.16:
            self.outcome = "dropped"
            return
        held = (
            0 in contacts.fingers
            and len(contacts.fingers) >= 2
            and not contacts.on_desk
            and not contacts.nested
            and pos[2] >= TABLE + (0.049456 if peg_task else 0) + 0.06
            and item.xmat[-1] >= math.cos(math.radians(10))
        )
        self.was_lifted |= bool(held)
        low_speed = np.linalg.norm(d.joint(a).qvel[:3]) < 0.012
        if peg_task:
            axis = item.xmat.reshape(3, 3)[:, 2]
            target = receptacle.xmat.reshape(3, 3)
            tip = target.T @ (offset - 0.04945636 * axis)
            good = (
                self.was_lifted
                and contacts.bottomed
                and contacts.receiver_supported
                and not contacts.touching
                and not contacts.on_desk
                and low_speed
                and np.linalg.norm(d.joint(b).qvel[:3]) < 0.012
                and np.linalg.norm(tip[:2]) < 0.0009
                and abs(tip[2] - 0.00690025) < 0.00045
                and axis @ target[:, 2] > math.cos(math.radians(1.6))
                and receptacle.xmat[-1] > math.cos(math.radians(3))
            )
        elif self.task == "nest":
            good = (
                self.was_lifted
                and contacts.nested
                and contacts.receiver_supported
                and not contacts.touching
                and not contacts.on_desk
                and low_speed
                and np.linalg.norm(d.joint(b).qvel[:3]) < 0.012
                and np.linalg.norm(offset[:2]) < 0.008
                and 0 < offset[2] < 0.020
                and min(item.xmat[-1], receptacle.xmat[-1]) > math.cos(math.radians(8))
            )
        else:
            good = (
                held
                and low_speed
                and (self.task == "lift" or contacts.force.max() <= 6)
            )
        self.held_ms = self.held_ms + SAMPLE_MS if good else 0
        if self.held_ms >= self.hold_required:
            self.outcome = "success"


def channels(world, i):
    return world.d.sensor(FINGERS[i]).data.reshape(3, -1)


def sensor_frame(world, contacts):
    """Transmit native penetration in mm and the local norm of tangential speed in mm/s."""
    fingers = []
    for i, name in enumerate(FINGERS):
        valid = world.masks["TH" if not i else "4F"]
        depths, sx, sy = channels(world, i) * 1000
        tile = np.zeros((N, N), dtype=np.uint8)
        # 0 lies outside the W01 footprint. 1 marks a valid taxel with no indentation.
        tile[valid] = np.minimum(254, depths * 254 / 0.8).astype(np.uint8) + 1
        speed = np.hypot(sx, sy)
        fingers.append(
            dict(
                id=name,
                force=round(float(contacts.force[i]), 3),
                peak=round(float(contacts.peak[i]), 3),
                depth=round(float(depths.max()), 3),
                speed=round(float(speed[depths > 0.005].max(initial=0)), 2),
                map=base64.b64encode(tile.tobytes()).decode(),
            )
        )
    return fingers
