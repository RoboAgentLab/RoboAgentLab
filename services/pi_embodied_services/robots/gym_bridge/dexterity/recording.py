"""Self-contained replay page and aligned simulation evidence for each saved episode."""

import base64
import json
import subprocess
import zlib
from pathlib import Path
from tempfile import SpooledTemporaryFile

import imageio_ffmpeg
import numpy as np

from .env_server import INTERVAL
from .scene import FINGERS, N
from .sensing import TASKS

STATIC = (
    Path(__file__).resolve().parents[5] / "packages/embodied/src/capabilities/dexterity"
)
CAMERA_NAMES = {
    "side": "近景",
    "top": "俯视",
    "back": "手背",
    "wide": "全身",
    "x": "X 微距",
    "y": "Y 微距",
}
DIGITS = dict(zip(FINGERS, ("拇指", "食指", "中指", "无名指", "小指")))


def json_bytes(data):
    return json.dumps(
        data, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).encode()


def label(action, task):
    kind = action["type"]
    if kind == "jog":
        return "　".join(
            f"{axis} {v:+g} mm" for v, axis in zip(action["mm"], "XYZ") if v
        )
    if kind == "wait":
        return "等待 0.5 s"
    if kind == "joint":
        return f"关节 {action['index'] + 1}　{action['degrees']:g}°"
    who = DIGITS.get(action["finger"], "三指" if task == "insert" else "整手")
    return f"{who}　{action['percent']:g}%"


def replay_data(trace, rows, masks):
    frames = []
    for ms, view, _, _, values in rows:
        frames.append([ms, CAMERA_NAMES[view], values])
    return dict(
        title=TASKS[trace["task"]][0],
        engine=trace["engine"],
        touch=trace["mode"] == "touch",
        seed=trace["seed"],
        id=trace["run_id"],
        fps=trace["fps"],
        outcome=trace["outcome"],
        actions=[
            [v["ms"], label(v["action"], trace["task"])] for v in trace["actions"]
        ],
        n=N,
        mask=[np.flatnonzero(masks[k]).tolist() for k in ("TH", "4F")]
        if trace["mode"] == "touch"
        else [],
        limit=trace["task"] == "gentle",
        frames=frames,
    )


def compact(reading):
    tile = np.frombuffer(base64.b64decode(reading["map"]), dtype="u1")
    active = np.flatnonzero(tile > 1)
    return [
        reading["force"],
        reading["depth"],
        reading["speed"],
        np.column_stack((active, tile[active])).ravel().tolist(),
    ]


def write(path, data):
    stage = path.with_name(path.name + ".part")
    stage.write_bytes(data)
    stage.replace(path)


class Recording:
    """Each camera frame and each sensor row belong to the same simulation tick."""

    def __init__(self, folder):
        self.folder = folder
        self.stream = SpooledTemporaryFile(max_size=12 * 1024 * 1024)
        self.rows = []
        self.saved = -1

    def record(self, env, image, view, readings):
        self.stream.write(image)
        force = samples = values = None
        if readings is not None:
            force = env.contacts.force.copy()
            samples = zlib.compress(env.world.d.sensordata.astype("<f4").tobytes(), 1)
            values = [compact(t) for t in readings]
        self.rows.append((env.time_ms, view, force, samples, values))

    def save(self, env):
        if not env.steps or self.saved == env.version:
            return
        self.folder.mkdir(exist_ok=True, parents=True)
        self.stream.seek(0)
        out = self.folder / "episode.mp4"
        stage = self.folder / "episode.incomplete.mp4"
        try:
            subprocess.run(
                [
                    imageio_ffmpeg.get_ffmpeg_exe(),
                    "-nostdin",
                    "-y",
                    "-loglevel",
                    "error",
                    "-f",
                    "mjpeg",
                    "-r",
                    str(1000 // INTERVAL),
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-threads",
                    "2",
                    "-crf",
                    "18",
                    "-movflags",
                    "+faststart",
                    str(stage),
                ],
                stdin=self.stream,
                check=True,
            )
        finally:
            self.stream.seek(0, 2)
        stage.replace(out)
        times, views, force, samples, _ = zip(*self.rows)
        trace = {
            **env.trace(),
            "video": out.name,
            "frames": len(times),
            "fps": 1000 // INTERVAL,
            "frame_ms": times,
            "views": views,
        }
        if env.mode == "touch":
            sensor_path = self.folder / "sensors.npz"
            temporary = self.folder / "sensors.part.npz"
            np.savez_compressed(
                temporary,
                time_ms=times,
                camera=views,
                names=FINGERS,
                normal_force_N=force,
                native_samples=np.stack(
                    [np.frombuffer(zlib.decompress(s), dtype="<f4") for s in samples]
                ),
                channels=["depth_m", "abs_tangent_1_m_s", "abs_tangent_2_m_s"],
                counts=env.world.m.sensor_dim // 3,
                thumb_valid=env.world.masks["TH"],
                finger_valid=env.world.masks["4F"],
            )
            temporary.replace(sensor_path)
        data = json_bytes(replay_data(trace, self.rows, env.world.masks)).replace(
            b"<", b"\\u003c"
        )
        template = (STATIC / "replay.html").read_bytes()
        write(self.folder / "replay.html", template.replace(b"__EPISODE__", data))
        write(self.folder / "trace.json", json_bytes(trace))
        self.saved = env.version

    def close(self):
        self.stream.close()
