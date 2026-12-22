"""RoboAgentLab Gym Bridge for local simulation of the D01-S right W01."""

import argparse
import secrets

import mujoco as mj
import numpy as np

from pi_embodied_services.components.env_facade_base import BaseEnvFacade
from pi_embodied_services.utils.rpc.main_thread_serve import MainThreadServeMixin

from .assets import ASSETS
from .control import FINGER, FINGER_MAP, HAND, WRIST, World, grasp
from .scene import FINGERS, TABLE, N
from .sensing import SAMPLE_MS, TASKS, Contacts, Score, sensor_frame

CAMERAS = {
    "side": ([0.519, -0.090, 0.858], 0.548, -30, 196),
    "back": ([0.498, -0.107, 0.855], 0.521, -26, 144),
    "top": ([0.493, -0.102, 0.857], 0.544, -89.9, 0),
    "wide": ([0.253, -0.041, 0.915], 1.36, -16.5, 149),
}
PIN_CAMERAS = {
    **CAMERAS,
    "side": ([0.50, -0.093, 0.820], 0.425, -22, 223),
    "back": ([0.50, -0.09, 0.822], 0.415, -21, 158),
    "top": ([0.496, -0.094, 0.809], 0.386, -89.9, 0),
    "x": ([0.496, -0.032, 0.800], 0.17, -14, 270),
    "y": ([0.496, -0.032, 0.800], 0.17, -14, 180),
}
WIDTH, HEIGHT = 896, 544
INTERVAL = 50


def number(value, lo, hi):
    if type(value) not in (int, float) or not lo <= value <= hi:
        raise ValueError(f"数值须在 {lo:g} 到 {hi:g} 之间")
    return value


class DexterityFacade(MainThreadServeMixin, BaseEnvFacade):
    """Act exclusively through the model's motors. One instance controls one episode."""

    REQUIRE_TOKEN = True
    SERVICE_NAME = "d01-dexterity"

    def __init__(self, folder=ASSETS, task="nest", seed=0, mode="touch"):
        self.folder = folder
        self.world = World(folder, assembly=task == "insert")
        self.contacts = Contacts(self.world.m)
        self.task, self.seed, self.mode = task, seed, mode
        self.renderer = None
        self.version = -1
        self.capture = None
        super().__init__()
        self.reset()

    def _register_rpc(self):
        super()._register_rpc()
        self._rpc["env.gui_observe"] = self.observe
        self._readonly_methods.add("env.gui_observe")

    def reset(self, task=None, seed=None, mode=None):
        task = self.task if task is None else task
        seed = self.seed if seed is None else seed
        mode = self.mode if mode is None else mode
        if (
            task not in TASKS
            or type(seed) is not int
            or not 0 <= seed < 2**31
            or mode not in ("touch", "vision")
        ):
            raise ValueError("任务、种子或观测模式无效")
        if (task == "insert") != self.world.assembly:
            world = World(self.folder, assembly=task == "insert")
            self.close()
            self.world = world
            self.contacts = Contacts(world.m)
        self.task, self.seed, self.mode = task, seed, mode
        self.run_id = "d01-" + task + "-" + secrets.token_hex(6)
        self.score = Score(task)
        self.steps = 0
        self.time_ms = 0
        self.version += 1
        self.curls = [0] * 5
        rng = np.random.default_rng(seed)
        pin = self.world.assembly
        self.world.reset(
            offset=rng.uniform(-0.004, 0.004, 2) if seed and not pin else (0, 0)
        )
        if seed:
            # Vary the hole, leaving the upright 18 mm peg between the open fingertips.
            jitter = (
                rng.integers(-12, 13, 2) * 0.001
                if pin
                else rng.uniform(-0.009, 0.009, 2)
            )
            self.world.d.qpos[73:75] += jitter
        self.world.run(steps=150, pause=0)
        self.contacts.peak.fill(0)
        self.contacts.read(self.world.d)
        self.history = []
        return self.observe()

    def get_task_language(self):
        return TASKS[self.task][1]

    @property
    def cameras(self):
        return PIN_CAMERAS if self.world.assembly else CAMERAS

    def get_env_meta(self):
        return dict(
            profile="d01-s-w01",
            task=self.task,
            seed=self.seed,
            mode=self.mode,
            engine="MuJoCo " + mj.__version__,
            run_id=self.run_id,
            grader="ral-upright-pin-v1" if self.world.assembly else "ral-cups-v1",
            hands=["right"],
            camera_names=list(self.cameras),
            clock="stepped",
            dt_ms=1,
        )

    def _tick(self, world):
        self.time_ms += 1
        if self.time_ms % SAMPLE_MS:
            return False
        # mj_step has integrated qpos. Recompute contacts and sensor values at the new tick.
        mj.mj_forward(world.m, world.d)
        self.contacts.read(world.d)
        self.score.update(world.d, self.contacts)
        if self.capture and self.time_ms % INTERVAL == 0:
            self.capture(self)
        return self.score.outcome != "running"

    def readings(self):
        return sensor_frame(self.world, self.contacts) if self.mode == "touch" else None

    def observe(self):
        w = self.world
        d = w.d
        shifted = (d.body(WRIST).xpos - HAND) * 1e3
        frame = dict(
            step=self.steps,
            time_ms=self.time_ms,
            outcome=self.score.outcome,
            task=self.task,
            seed=self.seed,
            mode=self.mode,
            run_id=self.run_id,
            offset_mm=shifted.round(1).tolist(),
            target_mm=((w.target - HAND) * 1e3).round(2).tolist(),
            finger_targets=self.curls.copy(),
            target_deg=np.rad2deg(w.ctrl[FINGER]).round(2).tolist(),
            measured_deg=np.rad2deg(d.qpos[FINGER]).round(2).tolist(),
            tactile=self.readings(),
            resolution=N,
        )
        return dict(version=self.version, frame=frame)

    def settings(self):
        m = self.world.m
        return dict(
            tasks=TASKS,
            joints=[
                dict(
                    id=m.joint(12 + i).name.removeprefix("right_"),
                    lo=int(np.ceil(np.rad2deg(r[0]))),
                    hi=int(np.floor(np.rad2deg(r[1]))),
                    finger=FINGERS[FINGER_MAP[i]],
                )
                for i, r in enumerate(m.jnt_range[FINGER])
            ],
        )

    def step(self, action, version):
        if type(version) is not int or version != self.version:
            raise ValueError("回合已更新，先刷新画面再操作。")
        if self.score.outcome != "running":
            raise ValueError("本回合已结束。")
        if not isinstance(action, dict):
            raise ValueError("无效动作")
        fields = {
            "jog": {"type", "mm"},
            "curl": {"type", "finger", "percent"},
            "joint": {"type", "index", "degrees"},
            "wait": {"type"},
        }
        if not isinstance(action.get("type"), str) or set(action) != fields.get(
            action.get("type")
        ):
            raise ValueError("无效动作字段")
        kind = action.get("type")
        hand = self.world.ctrl[FINGER].copy()
        curls = self.curls.copy()
        if kind == "jog":
            mm = action.get("mm")
            if not isinstance(mm, list) or len(mm) != 3:
                raise ValueError("需要 XYZ 三轴增量")
            delta = [number(v, -40, 40) for v in mm]
            if not 0 < np.linalg.norm(delta) <= 40:
                raise ValueError("移动距离须大于 0 且不超过 40 mm")
            params = dict(
                delta=delta,
                steps=350 if np.linalg.norm(delta) > 20 else 225,
                pause=150 if np.linalg.norm(delta) > 20 else 125,
            )
        elif kind == "curl":
            digit = action.get("finger")
            if digit not in ("all", *FINGERS):
                raise ValueError("未知手指")
            value = number(action.get("percent"), 0, 100)
            pin = self.world.assembly and digit not in ("ring", "pinky")
            q = grasp(value / 100, pin)
            if digit == "all":
                hand = q
                curls = [value] * 3 + [0, 0] if pin else [value] * 5
            else:
                idx = FINGERS.index(digit)
                hand[FINGER_MAP == idx] = q[FINGER_MAP == idx]
                curls[idx] = value
            params = dict(hand=hand, steps=450 if digit == "all" else 300, pause=150)
        elif kind == "joint":
            i = action.get("index")
            if type(i) is not int or not 0 <= i < 22:
                raise ValueError("关节编号无效")
            lo, hi = self.world.m.jnt_range[12 + i]
            hand[i] = np.deg2rad(
                number(action.get("degrees"), np.rad2deg(lo), np.rad2deg(hi))
            )
            curls[FINGER_MAP[i]] = None
            params = dict(hand=hand, steps=350, pause=150)
        elif kind == "wait":
            params = dict(steps=500, pause=0)
        else:
            raise ValueError("未知动作")
        self.contacts.peak.fill(0)
        self.world.run(**params, cb=self._tick)
        self.contacts.read(self.world.d)
        self.version += 1
        self.steps += 1
        self.curls = curls
        obs = self.observe()
        obs_frame = obs["frame"]
        record = dict(
            action=action,
            step=self.steps,
            ms=self.time_ms,
            target_mm=obs_frame["target_mm"],
            offset_mm=obs_frame["offset_mm"],
            outcome=self.score.outcome,
            measured_deg=obs_frame["measured_deg"],
        )
        if self.mode == "touch":
            record["fingers"] = [
                {k: v for k, v in t.items() if k != "map"} for t in obs_frame["tactile"]
            ]
        self.history.append(record)
        return obs

    def chunk_step(self, actions, version):
        if not isinstance(actions, list) or len(actions) != 1:
            raise ValueError("请根据最新观测一次提交一个动作。")
        return self.step(actions[0], version)

    def get_camera_meta(self, camera_name="side"):
        if camera_name not in self.cameras:
            raise ValueError("未知相机")
        center, distance, elevation, azimuth = self.cameras[camera_name]
        return dict(
            camera=camera_name,
            width=WIDTH,
            height=HEIGHT,
            lookat=center,
            distance=distance,
            elevation=elevation,
            azimuth=azimuth,
            fovy=38,
            depth=False,
        )

    def render_camera(self, camera_name="side"):
        if camera_name not in self.cameras:
            raise ValueError("未知相机")
        if self.renderer is None:
            self.renderer = mj.Renderer(self.world.m, height=HEIGHT, width=WIDTH)
        c = mj.MjvCamera()
        c.lookat[:], c.distance, c.elevation, c.azimuth = self.cameras[camera_name]
        opt = mj.MjvOption()
        opt.geomgroup[3:] = 0
        self.renderer.update_scene(self.world.d, c, scene_option=opt)
        return self.renderer.render()

    def measurements(self):
        """Persist terminal geometry in the evidence bundle only. The control UI never receives it."""
        d = self.world.d
        item, receiver = (
            ("peg", "hole_block") if self.world.assembly else ("blue_cup", "white_cup")
        )
        p = d.body(item)
        other = d.body(receiver)
        delta = other.xmat.reshape(3, 3).T @ (p.xpos - other.xpos)
        base = dict(
            lifted=self.score.was_lifted,
            held_ms=self.score.held_ms,
            touches_robot=self.contacts.touching,
            objects_in_contact=self.contacts.nested,
            receiver_supported=self.contacts.receiver_supported,
        )
        if self.world.assembly:
            axis = other.xmat.reshape(3, 3).T @ p.xmat.reshape(3, 3)[:, 2]
            tip = delta - 0.04945636 * axis
            return {
                **base,
                "tip_mm_above_base": round(float(1000 * tip[2]), 4),
                "tip_radial_offset_mm": round(float(1000 * np.linalg.norm(tip[:2])), 4),
                "on_socket_floor": self.contacts.bottomed,
            }
        return {
            **base,
            "cup_bottom_height_mm": round(float((p.xpos[2] - TABLE) * 1000), 3),
            "cup_center_offset_mm": round(float(1000 * np.linalg.norm(delta[:2])), 3),
        }

    def trace(self):
        return {
            **self.get_env_meta(),
            "protocol": "ral.dexterity.v1",
            "instructions": self.get_task_language(),
            "outcome": self.score.outcome,
            "measurements": self.measurements(),
            "elapsed_ms": self.time_ms,
            "actions": self.history,
        }

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=TASKS, default="nest")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--mode", choices=["vision", "touch"], default="touch")
    args = parser.parse_args()
    facade = DexterityFacade(task=args.task, seed=args.seed, mode=args.mode)
    try:
        facade.serve(transport="http", host="127.0.0.1", port=args.port)
    finally:
        facade.close()
