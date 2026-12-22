"""Contact reactions projected into each finger's local coordinates."""

from __future__ import annotations

import numpy as np


def _empty():
    return [{"force": 0.0, "contacts": []} for _ in range(2)]


def _sample(pad, u, v, force):
    pad["force"] += float(force)
    pad["contacts"].append({"u": float(u), "v": float(v), "force": float(force)})


def _bullet_pads(driver):
    """Bullet reports each contact in world coordinates and force in N."""
    pb = driver.pb
    readings = _empty()
    for slot, (link, (low, span)) in enumerate(driver.finger_bounds.items()):
        position, quat = pb.getLinkState(driver.uid, link)[:2]
        axes = np.asarray(pb.getMatrixFromQuaternion(quat)).reshape(3, 3).T
        for contact in pb.getContactPoints(bodyA=driver.uid, linkIndexA=link):
            # Ignore self-contact and separated points from the persistent manifold.
            force = contact[9]
            if contact[2] == driver.uid or force <= 0:
                continue
            local = axes @ (np.asarray(contact[5]) - position)
            # Finger travel is along Y. The mesh returned in simulation mode
            # and getLinkState origin are both in the link's inertial frame.
            u, _, v = np.clip((local - low) / span, 0.0, 1.0)
            _sample(readings[slot], u, 1 - v, force)
    return readings


def pressures(driver, side):
    """Two lists of measured contacts in metres and newtons. No sensor is an empty list."""
    if driver.profile["driver"] == "bullet":
        return _bullet_pads(driver)
    pads = driver.contact_bodies
    if driver.profile["driver"] == "act":
        pads = tuple((f"vx300s_{side}/{s}_finger_link",) for s in ("left", "right"))
    if driver.profile["driver"] == "guided":
        pads = tuple((f"{side}_{s}_finger_link",) for s in ("left", "right"))
    if driver.profile["driver"] == "duo":
        pads = tuple((f"gripper{side}_{s}_pad",) for s in ("left", "right"))
    if len(pads) != 2 or not all(pads):
        return []
    return _mujoco_pads(
        driver.model,
        driver.data,
        _lookup(driver.model, pads),
        driver.profile["driver"] == "so101",
    )


def _lookup(model, pads):
    return {model.body(name).id: k for k, bodies in enumerate(pads) for name in bodies}


def _mujoco_pads(model, data, lookup, shared_jaw=False):
    import mujoco as mj

    result = _empty()
    wrench = np.empty(6)
    for idx in range(data.ncon):
        contact = data.contact[idx]
        first, second = int(contact.geom1), int(contact.geom2)
        if first < 0 or second < 0:
            continue
        a, b = int(model.geom_bodyid[first]), int(model.geom_bodyid[second])
        if (a in lookup) == (b in lookup):
            continue
        body = a if a in lookup else b
        # Exclude internal reactions along the same kinematic tree.
        if model.body_rootid[a] == model.body_rootid[b]:
            continue
        mj.mj_contactForce(model, data, idx, wrench)
        if wrench[0] <= 0:
            continue
        pad = result[lookup[body]]
        geom = first if a in lookup else second
        # SO-101's fixed jaw shares its body with the palm and wrist servo.
        if shared_jaw and not model.geom(geom).name.startswith(
            ("fixed_jaw_", "moving_jaw_")
        ):
            continue
        axes = data.geom_xmat[geom].reshape(3, 3).T
        p = axes @ (contact.pos - data.geom_xpos[geom])
        normal = axes @ contact.frame[:3]
        tangent = np.delete(np.arange(3), np.argmax(np.abs(normal)))
        size = model.geom_size[geom, tangent]
        # Mesh/capsule half-extents can be absent. Keep the force and use the
        # marker centre for that axis instead of claiming calibrated pressure.
        uv = np.divide(p[tangent], 2 * size, out=np.zeros(2), where=size > 1e-6)
        u, v = np.clip(0.5 + np.array([1, -1]) * uv, 0.0, 1.0)
        _sample(pad, u, v, wrench[0])
    return result


class FingerImpact:
    """Observe short impacts between frames of a locked-hand Panda task.

    A slide may have ended contact before the first native observation.
    Split only this environment's batched mj_step calls into the same physics
    steps. Both pad readings belong to the instant of peak total normal force.
    """

    def __init__(self, api, model, pads):
        self.api = api
        self.lookup = _lookup(model, pads)
        self.fingers = {
            i for i, body in enumerate(model.geom_bodyid) if body in self.lookup
        }
        self.reset()

    def __getattr__(self, name):
        return getattr(self.api, name)

    def reset(self):
        self.force = 0.0
        self.pads = _empty()

    def mj_step(self, model, data, nstep=1):
        for _ in range(nstep):
            self.api.mj_step(model, data)
            for contact in data.contact:
                if (contact.geom1 in self.fingers) != (contact.geom2 in self.fingers):
                    pads = _mujoco_pads(model, data, self.lookup)
                    force = pads[0]["force"] + pads[1]["force"]
                    if force > self.force:
                        self.pads = pads
                        self.force = force
                    break
