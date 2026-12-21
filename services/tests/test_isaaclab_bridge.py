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

"""The gym bridge's Isaac Lab backend without Isaac: a stand-in for a manager-based task (batched tensors, one
environment, the termination and action managers, a reset inside the ending step) behind :class:`IsaacLabEnv`, the
bridge's facade and the env server's command line, and stand-in ``isaaclab`` modules for the app's start."""

from __future__ import annotations

import sys
import types
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest

from pi_embodied_services.robots.gym_bridge import env_server as gb
from pi_embodied_services.robots.gym_bridge import isaaclab_backend as il


class Batch:
    """A batched tensor as Isaac Lab hands one out (``detach().cpu().numpy()``), numpy inside."""

    def __init__(self, a):
        self.a = np.asarray(a)

    def detach(self):
        return self

    def cpu(self):
        return self

    def numpy(self):
        return self.a


class Proxy:
    """Isaac Lab 3's ProxyArray: the tensor is ``.torch``."""

    def __init__(self, a):
        self.torch = Batch(a)


class Terms:
    def __init__(self, names):
        self.active_terms = list(names)
        self.now = {n: True for n in names}  # the manager keeps the last step's values

    def get_term(self, name):
        return Batch([self.now[name]])


def term(kind, dim, **cfg):
    t = type(kind, (), {})()
    t.action_dim = dim
    t.cfg = SimpleNamespace(**cfg)
    return t


class Actions:
    def __init__(self, terms):
        self.terms = dict(terms)
        self.active_terms = list(self.terms)

    def get_term(self, name):
        return self.terms[name]


#: The bridge's words for the success it reads (env_server success_doc).
SUCCESS_DOC = "the environment's info flag `success`"

IK = term(
    "DifferentialInverseKinematicsAction",
    6,
    scale=0.5,
    body_name="panda_hand",
    controller=SimpleNamespace(command_type="pose", use_relative_mode=True),
)
GRIPPER = term(
    "BinaryJointPositionAction", 1, scale=1.0, joint_names=["panda_finger.*"]
)


class Lift:
    """A manager-based RL task as one process sees it: batched spaces and tensors, one environment, a reset inside
    the step that ends the episode."""

    def __init__(self, success_at=3, length=10, frame=None):
        self.single_observation_space = gym.spaces.Dict(
            {"policy": gym.spaces.Box(-np.inf, np.inf, (4,), np.float32)}
        )
        self.single_action_space = gym.spaces.Box(-np.inf, np.inf, (7,), np.float32)
        self.action_manager = Actions({"arm_action": IK, "gripper_action": GRIPPER})
        self.termination_manager = Terms(["time_out", "success"])
        self.device = "cuda:0"
        self.render_mode = "rgb_array"
        self.spec = gym.envs.registration.EnvSpec(
            "Isaac-Lift-Franka", entry_point="x:y"
        )
        self.max_episode_length = length
        self.unwrapped = self
        self.success_at, self.length, self.frame = success_at, length, frame
        self.sim = SimpleNamespace(visualizers=[])
        self.t = 0
        self.seeds = []
        self.closed = False

    def _obs(self):
        return {"policy": Batch(np.full((1, 4), float(self.t), np.float32))}

    def reset(self, seed=None, options=None):
        self.t = 0
        self.seeds.append(seed)
        return self._obs(), {"log": {}}

    def step(self, action):
        self.t += 1
        won, late = self.t >= self.success_at, self.t >= self.length
        self.termination_manager.now = {"time_out": late and not won, "success": won}
        obs = self._obs()
        if won or late:
            self.t = 0  # Isaac Lab resets an ended environment inside the step
        return obs, Proxy([0.25]), Batch([won]), Batch([late and not won]), {"log": {}}

    def render(self):
        return self.frame

    def close(self):
        self.closed = True


class App:
    def __init__(self):
        self.closed = False

    def close(self):
        self.closed = True


def wrapped(render=True, **kw):
    sent = []

    def to_tensor(a):
        sent.append(a)
        return Batch(a.reshape(1, -1))

    app = App()
    env = il.IsaacLabEnv(Lift(**kw), app, render=render, to_tensor=to_tensor)
    return env, sent, app


def test_to_numpy_takes_the_one_environment_of_a_batch():
    assert il.to_numpy(Batch([[1.0, 2.0]])).tolist() == [1.0, 2.0]
    assert il.to_numpy(Proxy([True])) == np.True_
    assert il.to_numpy({"a": Batch([[1]]), "b": {"c": Batch([3.5])}}) == {
        "a": [1],
        "b": {"c": 3.5},
    }
    assert il.to_numpy(np.float32(2.0)) == 2.0
    with pytest.raises(ValueError, match="a batch of 2 environments"):
        il.to_numpy(Batch([[1.0], [2.0]]))


def test_one_environment_in_numpy_and_the_terminations_in_the_info():
    env, sent, _ = wrapped()
    assert env.action_space.shape == (7,) and env.unwrapped is env
    obs, info = env.reset(seed=4)
    assert obs["policy"].shape == (4,) and env._env.seeds == [4]
    # At a reset every term is False, whatever the manager still holds from the last step.
    assert info == {"time_out": False, "success": False}
    obs, reward, terminated, truncated, info = env.step([0.1] * 7)
    assert sent[0].dtype == np.float32 and sent[0].shape == (7,)
    assert obs["policy"].tolist() == [1.0] * 4
    assert (reward, terminated, truncated) == (0.25, False, False)
    assert info == {"time_out": False, "success": False}
    env.step([0.0] * 7)
    *_, terminated, truncated, info = env.step([0.0] * 7)
    assert terminated and not truncated and info == {"time_out": False, "success": True}
    # Out of time without the success: truncated, the time_out term set.
    env, _, _ = wrapped(success_at=99, length=2)
    env.reset()
    env.step([0.0] * 7)
    *_, terminated, truncated, info = env.step([0.0] * 7)
    assert truncated and not terminated and info == {"time_out": True, "success": False}


def test_the_action_terms_in_words():
    env, _, _ = wrapped()
    assert env.action_doc == (
        "arm_action: 6 values (DifferentialInverseKinematicsAction, relative pose command of panda_hand, "
        "scaled by 0.5); gripper_action: 1 value (BinaryJointPositionAction, joints panda_finger.*, "
        "a negative value closes, any other opens)"
    )
    joints = Actions(
        {
            "action": term(
                "RelativeJointPositionAction", 9, scale=0.1, joint_names=[".*"]
            )
        }
    )
    assert (
        il.action_doc(joints)
        == "action: 9 values (RelativeJointPositionAction, joints .*, scaled by 0.1)"
    )


def test_the_spec_takes_the_task_length_only_where_the_registration_has_none():
    lift = Lift(length=7)
    assert il.IsaacLabEnv(lift, to_tensor=np.asarray).spec.max_episode_steps == 7
    assert lift.spec.max_episode_steps is None, (
        "a copy: the registered spec is left alone"
    )
    lift.spec = gym.envs.registration.EnvSpec(
        "X-v0", entry_point="x:y", max_episode_steps=50
    )
    assert il.IsaacLabEnv(lift, to_tensor=np.asarray).spec.max_episode_steps == 50
    lift.spec = None
    assert il.IsaacLabEnv(lift, to_tensor=np.asarray).spec is None
    # A task without an episode length (Isaac Lab's ManagerBasedEnv, no RL): the registration as it is.
    lift.spec = gym.envs.registration.EnvSpec("Y-v0", entry_point="x:y")
    lift.max_episode_length = None
    assert il.IsaacLabEnv(lift, to_tensor=np.asarray).spec.max_episode_steps is None


def test_frames_from_the_render_or_else_a_visualizer():
    # Isaac Lab 2: render_mode="rgb_array" renders the viewport camera.
    env, _, _ = wrapped(frame=np.full((6, 8, 4), 7, np.uint8))
    assert env.render().shape == (6, 8, 3)
    # Isaac Lab 3: render() gives None, the Kit visualizer the frame (a tensor); one that cannot capture, or has
    # nothing yet, is passed over.
    env, _, _ = wrapped()

    class Mute:
        def render_rgb_array(self):
            raise NotImplementedError

    class Blank:
        def render_rgb_array(self):
            return None

    class Kit:
        def render_rgb_array(self):
            return Proxy(np.full((5, 9, 3), 9, np.uint8))

    env._base.sim.visualizers = [object(), Mute(), Blank(), Kit()]
    frame = env.render()
    assert frame.shape == (5, 9, 3) and frame.dtype == np.uint8 and frame[0, 0, 0] == 9
    env._base.sim.visualizers = [Mute()]
    assert env.render() is None
    env, _, _ = wrapped(render=False, frame=np.zeros((6, 8, 3), np.uint8))
    assert env.render_mode is None and env.render() is None


def test_close_closes_the_environment_then_the_app_even_when_the_environment_fails():
    env, _, app = wrapped()
    env.close()
    assert env._env.closed and app.closed
    env, _, app = wrapped()

    def boom():
        raise RuntimeError("stage gone")

    env._env.close = boom
    with pytest.raises(RuntimeError):
        env.close()
    assert app.closed


def facade(**kw):
    made = []

    def make(spec, kwargs, imports, render):
        made.append((spec, kwargs, imports, render))
        return wrapped(render=render)[0]

    f = gb.GymBridgeFacade(
        env="Isaac-Lift-Franka",
        seed=0,
        kwargs={},
        imports=[],
        backend="isaaclab",
        make=make,
        **kw,
    )
    return f, made


def test_the_bridge_judges_the_success_term_and_describes_the_terms():
    f, made = facade()
    assert made == [("Isaac-Lift-Franka", {}, [], True)]
    meta = f.get_env_meta()
    assert meta["backend"] == "isaaclab"
    # The simulator under the bridge is the backend's own declaration.
    assert meta["modules"] == ["env/isaac-lab"]
    # Isaac Lab registers no step limit: the task's episode length in steps is the environment's own.
    assert meta["env_max_steps"] == 10 and meta["max_steps"] is None
    assert gym.spec("CartPole-v1").max_episode_steps == 500, (
        "the registry's specs stay as they are"
    )
    assert meta["action_doc"].startswith("7 numbers (Box [7], float32)")
    assert meta["action_doc"].endswith(
        "; " + il.action_doc(f._env._base.action_manager)
    )
    # The success term is known from the reset on.
    assert meta["success_doc"] == SUCCESS_DOC
    assert f.reset()[0]["success_known"]
    for _ in range(2):
        assert not f.step([0.0] * 7)[0]["success"]
    packet = f.step([0.0] * 7)[0]
    assert packet["success"] and packet["ended"] == "terminated"
    with pytest.raises(Exception, match="over|ended"):
        f.step([0.0] * 7)


def test_the_isaaclab_backend_makes_the_task_through_isaac_lab(monkeypatch):
    made = []

    def make(spec, kwargs, imports, render):
        made.append((spec, kwargs, imports, render))
        return wrapped(render=render)[0]

    monkeypatch.setattr(il, "make", make)
    f = gb.GymBridgeFacade(
        env="Isaac-Reach-Franka",
        seed=0,
        kwargs={"episode_length_s": 4},
        backend="isaaclab",
        render=False,
    )
    assert made == [("Isaac-Reach-Franka", {"episode_length_s": 4}, [], False)]
    assert f.get_env_meta()["backend"] == "isaaclab"


def test_a_gym_environment_keeps_its_space_text_and_backend():
    f = gb.GymBridgeFacade(env="CartPole-v1", seed=0, render=False)
    meta = f.get_env_meta()
    assert meta["backend"] == "gym"
    assert meta["action_doc"] == gb.describe_space(f._action)
    with pytest.raises(ValueError, match="--backend must be one of gym, isaaclab"):
        gb.GymBridgeFacade(env="CartPole-v1", backend="mujoco")


# ---- the app's start and the task's make, with stand-in isaaclab modules ----


class Launcher:
    seen = []

    @staticmethod
    def add_app_launcher_args(parser):
        # Isaac Lab 2 has the two flags; Isaac Lab 3 dropped them and reads the settings from the arguments.
        if Launcher.flags:
            parser.add_argument("--headless", action="store_true")
            parser.add_argument("--enable_cameras", action="store_true")
        parser.add_argument("--device", default="cuda:0")
        if Launcher.kit:
            parser.add_argument("--kit_args", default="")
        if Launcher.viz:
            parser.add_argument("--viz", "--visualizer", default=None)

    def __init__(self, args):
        Launcher.seen.append(vars(args).copy())
        self.app = App()

    viz = True
    flags = True
    kit = True


class Cfg:
    def __init__(self):
        self.scene = SimpleNamespace(num_envs=1)
        self.episode_length_s = 5.0
        self.updates = []

    def from_dict(self, data):
        self.updates.append(data)
        for k, v in data.items():
            if k == "scene":
                for kk, vv in v.items():
                    setattr(self.scene, kk, vv)
            else:
                setattr(self, k, v)


@pytest.fixture
def isaac(monkeypatch):
    """Stand-in isaaclab, isaaclab.app, isaaclab_tasks and isaaclab_tasks.utils; gymnasium.make records its call."""
    Launcher.seen = []
    Launcher.viz = True
    Launcher.flags = True
    Launcher.kit = True
    calls = SimpleNamespace(cfg=[], make=[], imported=[])
    app_mod = types.ModuleType("isaaclab.app")
    app_mod.AppLauncher = Launcher
    tasks_utils = types.ModuleType("isaaclab_tasks.utils")

    def parse_env_cfg(task, device=None, num_envs=None):
        calls.cfg.append((task, device, num_envs))
        cfg = Cfg()
        calls.made_cfg = cfg
        return cfg

    tasks_utils.parse_env_cfg = parse_env_cfg
    extra = types.ModuleType("my_tasks")
    calls.extra = extra
    for name, mod in {
        "isaaclab": types.ModuleType("isaaclab"),
        "isaaclab.app": app_mod,
        "isaaclab_tasks": types.ModuleType("isaaclab_tasks"),
        "isaaclab_tasks.utils": tasks_utils,
        "my_tasks": extra,
    }.items():
        monkeypatch.setitem(sys.modules, name, mod)

    def make(task, cfg=None, render_mode=None):
        calls.make.append((task, cfg, render_mode))
        return Lift()

    monkeypatch.setattr(gym, "make", make)
    monkeypatch.delenv(il.KIT_ARGS_ENV, raising=False)
    return calls


def test_make_starts_kit_then_makes_one_environment_of_the_task(isaac, monkeypatch):
    monkeypatch.setenv(
        il.KIT_ARGS_ENV, "--/rtx/verifyDriverVersion/enabled=false  --/a/b=1"
    )
    env = il.make("Isaac-Lift-Franka", {"episode_length_s": 10}, ["my_tasks"], True)
    (args,) = Launcher.seen
    assert args["headless"] is True and args["enable_cameras"] is True
    assert args["device"] == "cuda:0"
    assert args["viz"] == "kit" and args["multi_gpu"] is False
    assert args["kit_args"] == "--/rtx/verifyDriverVersion/enabled=false --/a/b=1"
    assert isaac.cfg == [("Isaac-Lift-Franka", "cuda:0", 1)]
    assert isaac.made_cfg.updates == [{"episode_length_s": 10}]
    assert isaac.make == [("Isaac-Lift-Franka", isaac.made_cfg, "rgb_array")]
    assert isinstance(env, il.IsaacLabEnv) and env.render_mode == "rgb_array"


def test_without_render_no_cameras_and_no_viewport(isaac):
    env = il.make("Isaac-Reach-Franka", {}, [], False)
    (args,) = Launcher.seen
    assert args["headless"] is True and args["enable_cameras"] is False
    assert args["viz"] is None and args["kit_args"] == ""
    assert isaac.make[0][2] is None and env.render_mode is None


def test_isaac_lab_2_has_no_viz(isaac):
    Launcher.viz = False
    il.make("Isaac-Lift-Cube-Franka-v0", {}, [], True)
    (args,) = Launcher.seen
    assert args["enable_cameras"] and "viz" not in args


def test_isaac_lab_3_has_no_headless_or_camera_flag_and_gets_both_settings(isaac):
    Launcher.flags = False
    il.make("Isaac-Reach-Franka", {}, [], True)
    (args,) = Launcher.seen
    assert args["headless"] is True and args["enable_cameras"] is True
    assert args["viz"] == "kit"
    Launcher.seen.clear()
    il.make("Isaac-Reach-Franka", {}, [], False)
    (args,) = Launcher.seen
    assert args["headless"] is True and args["enable_cameras"] is False


def test_a_launcher_without_an_option_the_bridge_passes_is_refused_before_kit_starts(
    isaac, monkeypatch
):
    Launcher.kit = False
    monkeypatch.setenv(il.KIT_ARGS_ENV, "--/a/b=1")
    with pytest.raises(
        ValueError, match=r"AppLauncher does not take \['--kit_args=--/a/b=1'\]"
    ):
        il.make("Isaac-Reach-Franka", {}, [], True)
    assert Launcher.seen == []


def test_a_failure_once_kit_is_up_prints_and_leaves_with_1(isaac, monkeypatch, capsys):
    def leave(code):
        raise SystemExit(code)

    monkeypatch.setattr(il.os, "_exit", leave)
    with pytest.raises(SystemExit) as out:
        il.make("Isaac-Lift-Franka", {"scene": {"num_envs": 4}}, [], True)
    assert out.value.code == 1
    assert (
        "scene.num_envs: the bridge drives one environment" in capsys.readouterr().err
    )
    with pytest.raises(SystemExit) as out:
        il.make("Isaac-Lift-Franka", {}, ["no_such_module_here"], True)
    assert out.value.code == 1
    assert "No module named 'no_such_module_here'" in capsys.readouterr().err


# ---- the env server's command line ----


class Recorder:
    made = []

    def __init__(self, **kw):
        Recorder.made.append(kw)
        if kw["env"] == "broken":
            raise RuntimeError("no stage")

    def serve(self, **kw):
        pass

    def close(self):
        pass


@pytest.fixture
def server(monkeypatch):
    pins = []
    Recorder.made = []
    monkeypatch.setattr(gb, "GymBridgeFacade", Recorder)
    monkeypatch.setattr(gb, "pin_isaac", lambda d: pins.append(("isaac", d)) or d)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("OMNI_KIT_ACCEPT_EULA", raising=False)
    monkeypatch.setattr(gb, "pin_egl", lambda d: pins.append(("egl", d)))
    return pins


def test_the_isaaclab_backend_pins_isaac_and_passes_the_backend(server):
    gb.main(
        ["--backend", "isaaclab", "--env", "Isaac-Reach-Franka", "--cuda-device", "2"]
    )
    assert server == [("isaac", 2)]
    assert (
        Recorder.made[0]["backend"] == "isaaclab"
        and Recorder.made[0]["env"] == "Isaac-Reach-Franka"
    )
    assert gb.os.environ["OMNI_KIT_ACCEPT_EULA"] == "YES"
    assert "CUDA_VISIBLE_DEVICES" not in gb.os.environ, "pin_isaac's own"
    gb.main(["--env", "CartPole-v1"])
    assert server[1] == ("egl", None) and Recorder.made[1]["backend"] == "gym"
    # No GPU named: Kit and CUDA on GPU 0 alone.
    gb.main(["--backend", "isaaclab", "--env", "Isaac-Reach-Franka"])
    assert server[2] == ("isaac", None) and gb.os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    with pytest.raises(SystemExit):
        gb.main(["--backend", "mujoco", "--env", "x"])


def test_a_start_failure_under_isaac_leaves_with_1_under_gym_raises(
    server, monkeypatch, capsys
):
    def leave(code):
        raise SystemExit(code)

    monkeypatch.setattr(gb.os, "_exit", leave)
    with pytest.raises(SystemExit) as out:
        gb.main(["--backend", "isaaclab", "--env", "broken"])
    assert out.value.code == 1 and "RuntimeError: no stage" in capsys.readouterr().err
    with pytest.raises(RuntimeError, match="no stage"):
        gb.main(["--env", "broken"])
