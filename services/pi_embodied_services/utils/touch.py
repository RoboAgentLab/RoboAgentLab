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

"""What the Panda's fingers and wrist feel in a MuJoCo sim (``--touch``, the registry's
``obs/tactile:mujoco_contact``): per finger pad, the force of its contacts with the world, and the
wrist's force-torque sensor. Read on the simulator side (LIBERO's env worker, robosuite's main
thread) from robosuite's ``MjSim`` (``sim.model`` / ``sim.data``); nothing here is an image.

A pad is one of the gripper's two pad geoms (``geometry.GRIP_PADS``, found by name as the
geometric toolset finds them). Its contacts are MuJoCo's contacts between it and a geom that is
not the robot's (``geometry.robot_and_world``: the other finger and the hand are left out), and
only those the solver applies a force through (``efc_address >= 0``; an excluded contact, or one
within the margin, has none). ``normal_N`` sums the normal component of each such contact's force
(``mujoco.mj_contactForce``, in the contact's frame), and ``tangential_N`` the magnitude of its
two friction components, summed the same way: a sum of magnitudes, not the net friction.

The wrist is the gripper's ``force_ee`` and ``torque_ee`` sensors (robosuite puts both on the
``ft_frame`` site of the gripper's root body), as MuJoCo reports them: the force and torque
between the gripper and the arm in that site's frame, from the gripper toward the arm, the
gripper's own weight and inertia included (nothing is tared). ``wrist`` is None in a model
without the two sensors.

The names of the geoms a pad touches are the simulator's knowledge of the scene: they are given
only when asked (``objects=True``, the privileged variant). Nothing here raises: a worker's
``env_call`` has no try/except, so a failure is ``{"error": ...}``.
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np

from pi_embodied_services.utils.geometry import (
    GRIP_PADS,
    ROBOT_PREFIXES,
    mujoco_geom_name,
    mujoco_id,
    robot_and_world,
)

#: Each pad's name in a reading, in ``GRIP_PADS``' order.
PADS = ("finger1", "finger2")
#: The gripper's force and torque sensors, as robosuite names them for robot0 (robosuite 1.5's
#: ``gripper0_right_force_ee`` is found by its ends).
WRIST_SENSORS = ("gripper0_force_ee", "gripper0_torque_ee")


def _lookup(model: Any) -> dict[str, Any]:
    """The pads' geom ids and names, and the wrist sensors' ids and site name (None when the
    model lacks either sensor) of ``model``."""
    pads = []
    for name in GRIP_PADS:
        gid = mujoco_id(model, "geom", name)
        pads.append((gid, mujoco_geom_name(model, gid)))
    try:
        sensors = [mujoco_id(model, "sensor", name) for name in WRIST_SENSORS]
    except ValueError:
        return {"model": model, "pads": pads, "wrist": None}
    for sid, name in zip(sensors, WRIST_SENSORS):
        if int(model.sensor_dim[sid]) != 3:
            raise ValueError(
                f"sensor {name} gives {int(model.sensor_dim[sid])} numbers, not 3"
            )
    frame = model.site_id2name(int(model.sensor_objid[sensors[0]]))
    return {"model": model, "pads": pads, "wrist": (sensors[0], sensors[1], str(frame))}


def _mujoco_force(sim: Any) -> Callable[[int], np.ndarray]:
    """Contact ``i``'s force in its own frame (normal, two friction directions, then torques), from
    the raw MuJoCo model and data behind robosuite's wrappers."""
    import mujoco

    m = getattr(sim.model, "_model", sim.model)
    d = getattr(sim.data, "_data", sim.data)
    out = np.zeros(6, dtype=np.float64)

    def force(i: int) -> np.ndarray:
        mujoco.mj_contactForce(m, d, i, out)
        return out.copy()

    return force


def mujoco_touch_state(
    sim: Any,
    *,
    objects: bool = False,
    cache: dict[str, Any] | None = None,
    force: Callable[[int], Any] | None = None,
) -> dict[str, Any]:
    """The pads' contacts and the wrist's force-torque reading of a MuJoCo sim.

    Args:
        sim: robosuite's ``MjSim`` (``sim.model``, ``sim.data``).
        objects: add each pad's ``touching``, the names of the geoms it touches (privileged).
        cache: a dict the caller keeps between calls: the names are looked up once per model,
            and again when the sim's model changes (a hard reset rebuilds it).
        force: contact ``i``'s force in its frame; MuJoCo's ``mj_contactForce`` by default.

    Returns:
        ``{"pads": [{"pad", "geom", "in_contact", "normal_N", "tangential_N", "contacts"}, ...],
        "wrist": {"force_N", "torque_Nm", "frame"} or None}``, newtons and newton-metres rounded
        to 1 mN; ``{"error": ...}`` on a failure.
    """
    try:
        model, data = sim.model, sim.data
        ids = cache if cache is not None and cache.get("model") is model else None
        if ids is None:
            ids = _lookup(model)
            if cache is not None:
                cache.clear()
                cache.update(ids)
        # MuJoCo is asked for at the first contact that counts: a reading with no pad in contact
        # needs no force.
        read = force
        sums = [[0.0, 0.0, 0, set()] for _ in ids["pads"]]
        for i in range(int(data.ncon)):
            c = data.contact[i]
            pair = (int(c.geom1), int(c.geom2))
            for k, (gid, _) in enumerate(ids["pads"]):
                if gid not in pair:
                    continue
                names = [
                    mujoco_geom_name(model, pair[0]),
                    mujoco_geom_name(model, pair[1]),
                ]
                touched = robot_and_world(names, ROBOT_PREFIXES)
                if touched is None or int(c.efc_address) < 0:
                    continue
                if read is None:
                    read = _mujoco_force(sim)
                f = np.asarray(read(i), dtype=np.float64).reshape(-1)
                sums[k][0] += float(f[0])
                sums[k][1] += math.hypot(float(f[1]), float(f[2]))
                sums[k][2] += 1
                sums[k][3].add(touched[1])
        pads = []
        for label, (_, name), (normal, tangential, n, touching) in zip(
            PADS, ids["pads"], sums
        ):
            pad = {
                "pad": label,
                "geom": name,
                "in_contact": n > 0,
                "normal_N": round(normal, 3),
                "tangential_N": round(tangential, 3),
                "contacts": n,
            }
            if objects:
                pad["touching"] = sorted(touching)
            pads.append(pad)
        wrist = None
        if ids["wrist"] is not None:
            fid, tid, frame = ids["wrist"]

            def sensor(sid: int) -> list[float]:
                adr = int(model.sensor_adr[sid])
                values = np.asarray(data.sensordata[adr : adr + 3], dtype=np.float64)
                return [round(float(v), 3) for v in values]

            wrist = {"force_N": sensor(fid), "torque_Nm": sensor(tid), "frame": frame}
        return {"pads": pads, "wrist": wrist}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def touch_summary(touch: dict[str, Any]) -> dict[str, Any]:
    """What every observation carries under ``--touch``: each pad's ``in_contact`` and
    ``normal_N``, and the wrist force's magnitude (``wrist_force_N``, None without the sensor)."""
    wrist = touch["wrist"]
    return {
        "pads": [
            {"pad": p["pad"], "in_contact": p["in_contact"], "normal_N": p["normal_N"]}
            for p in touch["pads"]
        ],
        "wrist_force_N": None
        if wrist is None
        else round(float(np.linalg.norm(wrist["force_N"])), 3),
    }
