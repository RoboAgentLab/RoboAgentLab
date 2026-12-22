"""Offline integration checks for the D01-S facade, scorer and local renderer.

Invoke run.sh --check. This never connects to a device or to a running GUI session.
"""

import json
import tempfile
from base64 import b64decode
from pathlib import Path

import imageio_ffmpeg
import mujoco as mj
import numpy as np

from .env_server import HEIGHT, WIDTH, DexterityFacade
from .studio import Studio


def grip(percent, finger="all"):
    return dict(type="curl", finger=finger, percent=percent)


def jog(x=0, y=0, z=0):
    return dict(type="jog", mm=[x, y, z])


WAIT = {"type": "wait"}


def reject(env, action, version=None):
    old = env.version, env.steps, env.time_ms
    try:
        env.step(action, env.version if version is None else version)
    except ValueError:
        assert old == (env.version, env.steps, env.time_ms)
        return
    raise AssertionError(f"Accepted {action} at {env.steps}")


def send(env, *actions):
    for action in actions:
        previous = env.version
        obs = env.step(action, previous)
        assert obs["version"] == previous + 1
        assert obs["frame"]["step"] == env.steps
        assert np.isfinite(env.world.d.qpos).all()


def finish(env):
    for _ in range(4):
        if env.score.outcome != "running":
            break
        send(env, WAIT)
    assert env.score.outcome == "success", env.trace()["measurements"]
    reject(env, WAIT)
    print(
        f"  {env.task} ({env.mode}): {env.steps} actions, {env.time_ms} ms, {env.score.outcome}"
    )


def check_model(env: DexterityFacade):
    model = env.world.m
    assert model.nu == 66 and model.nsensor == 5
    assert np.all(model.sensor_type == mj.mjtSensor.mjSENS_TACTILE)
    assert list(model.sensor_dim // 3) == [710, 717, 717, 717, 717]
    assert model.neq == 0
    assert len(env.settings()["joints"]) == 22
    assert env.time_ms == 0 and not env.contacts.fingers
    camera = env.render_camera("side")
    assert camera.shape == (HEIGHT, WIDTH, 3) and camera.std() > 10
    assert env.time_ms == 0
    for bad in (
        grip(110),
        grip(-1),
        grip(float("nan")),
        jog(),
        jog(40, 40),
        jog(z=-40),
        dict(type="joint", index=22, degrees=1),
        dict(type="wait", goal=True),
        dict(type="pick"),
    ):
        reject(env, bad)
    send(env, dict(type="joint", index=2, degrees=7))
    assert env.observe()["frame"]["target_deg"][2] == 7 and env.curls[0] is None
    send(env, grip(15, "thumb"))
    assert env.curls == [15, 0, 0, 0, 0]
    reject(env, WAIT, env.version - 1)
    initial = env.reset(seed=7)
    q = env.world.d.qpos.copy()
    env.reset(seed=8)
    assert not np.allclose(q[66:], env.world.d.qpos[66:])
    env.reset(seed=7)
    assert env.run_id != initial["frame"]["run_id"]
    np.testing.assert_allclose(env.world.d.qpos, q, rtol=0, atol=1e-10)
    print("  D01-S, W01, five taxel arrays, camera, seeds and action guards OK")


def check_cups(env):
    env.reset("lift", 0, "touch")
    send(env, jog(z=40), jog(z=40), WAIT, WAIT)
    assert not env.score.was_lifted and env.score.held_ms == 0

    # Same starting pose and actions. Switching feedback must leave physics unchanged.
    env.reset("lift", 0, "vision")
    send(env, grip(80), jog(z=40), jog(z=40))
    q = env.world.d.qpos.copy()
    finish(env)
    assert env.observe()["frame"]["tactile"] is None
    assert all("fingers" not in a for a in env.history)
    env.reset("gentle", 0, "touch")
    send(env, grip(80), jog(z=40), jog(z=40))
    np.testing.assert_allclose(env.world.d.qpos, q, rtol=0, atol=1e-10)
    send(env, WAIT, WAIT)
    assert env.score.was_lifted and env.score.held_ms == 0
    thumb = env.readings()[0]
    assert (
        thumb["force"] > 6 and thumb["depth"] > 0 and max(b64decode(thumb["map"])) > 1
    )
    send(env, grip(50))
    finish(env)
    assert env.contacts.force.max() <= 6 and env.score.held_ms == 1000

    env.reset("nest")
    send(
        env,
        grip(80),
        *[jog(z=40)] * 3,
        jog(z=20),
        *[jog(y=40)] * 4,
        jog(40),
        jog(20),
        jog(10),
        jog(z=-40),
    )
    assert env.score.was_lifted and env.score.outcome == "running"
    send(env, grip(0))
    finish(env)
    assert (
        env.contacts.nested
        and not env.contacts.touching
        and env.contacts.receiver_supported
    )


def check_pin(env):
    env.reset("insert", 0, "touch")
    assert {"x", "y"}.issubset(env.cameras)
    send(env, grip(80), jog(z=40), jog(z=40))
    assert env.score.was_lifted and {0, 1, 2}.issubset(env.contacts.fingers)
    send(env, *[jog(y=40)] * 3, jog(z=-20), jog(z=-5), jog(z=-5))
    assert env.score.outcome == "running"
    send(env, grip(0))
    finish(env)
    assert (
        env.contacts.bottomed
        and not env.contacts.touching
        and env.contacts.receiver_supported
    )


def check_recording(studio):
    for mode in ("vision", "touch"):
        studio.reset("lift", 1, mode)
        e = studio.env
        studio.move(grip(50), e.version, "side", lambda _: None)
        studio.record.save(e)
        folder = studio.record.folder
        trace = json.loads((folder / "trace.json").read_text())
        assert trace["outcome"] == "running" and trace["run_id"] == e.run_id
        assert "__EPISODE__" not in (folder / "replay.html").read_text()
        video = imageio_ffmpeg.read_frames(str(folder / "episode.mp4"))
        assert next(video)["size"] == (WIDTH, HEIGHT)
        assert sum(1 for frame in video) == len(trace["frame_ms"])
        path = folder / "sensors.npz"
        assert path.exists() == (mode == "touch")
        if path.exists():
            with np.load(path) as data:
                assert data["time_ms"].tolist() == trace["frame_ms"]
                assert data["normal_force_N"].shape == (trace["frames"], 5)
                assert data["native_samples"].shape == (trace["frames"], 10734)
    print(
        "  Video frames match timestamps, tactile capture and vision-only exclusion OK"
    )


def main():
    if not __debug__:
        raise RuntimeError("Run checks without Python optimization.")
    with tempfile.TemporaryDirectory() as folder:
        studio = Studio(Path(folder))
        try:
            check_model(studio.env)
            check_cups(studio.env)
            check_pin(studio.env)
            check_recording(studio)
        finally:
            studio.close()


if __name__ == "__main__":
    main()
