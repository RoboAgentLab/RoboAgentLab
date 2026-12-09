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

"""The LeRobot policy loader (components/lerobot_policy_server.py) without LeRobot: the feature
names LeRobot's gym conversion gives an observation, the checkpoint check, and the facade over a
stand-in runtime. LeRobot itself is exercised on a GPU host (the PR's lab runs)."""

from __future__ import annotations

import os
import subprocess
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from pi_embodied_services.components import lerobot_policy_server as lp

PUSHT_INPUTS = {
    "observation.image": {"type": "VISUAL", "shape": [3, 96, 96]},
    "observation.state": {"type": "STATE", "shape": [2]},
}


def pusht_obs(h: int = 96, w: int = 96) -> dict:
    return {
        "pixels": np.zeros((h, w, 3), dtype=np.uint8),
        "agent_pos": np.array([256.0, 300.0], dtype=np.float64),
    }


class Stand:
    """A loaded checkpoint as the facade sees it: records what it was given."""

    def __init__(
        self,
        inputs=PUSHT_INPUTS,
        action_dim: int = 2,
        reply=None,
        empty_cameras: int = 0,
    ):
        self.inputs = inputs
        self.action_dim = action_dim
        self.empty_cameras = empty_cameras
        self.info = {
            "type": "diffusion",
            "lerobot": "0.7.0",
            "device": "cpu",
            "inputs": inputs,
        }
        self.reply = reply
        self.calls: list[tuple[dict, str]] = []
        self.resets: list[int | None] = []
        #: The thread each reset and act ran on.
        self.threads: list[int] = []

    def reset(self, seed: int | None = None) -> None:
        self.threads.append(threading.get_ident())
        self.resets.append(seed)

    def act(self, obs: dict, task: str) -> np.ndarray:
        self.threads.append(threading.get_ident())
        self.calls.append((obs, task))
        if self.reply is not None:
            return self.reply
        return np.random.uniform(size=(1, self.action_dim))


def facade(runtime=None, rename=None) -> lp.LeRobotPolicyFacade:
    return lp.LeRobotPolicyFacade(
        runtime or Stand(),
        model="lerobot/diffusion_pusht",
        revision="abc",
        rename=rename or {},
    )


def test_converted_names_follow_lerobots_gym_conversion():
    obs = {
        "pixels": {
            "top": np.zeros((48, 64, 3), np.uint8),
            "wrist": np.zeros((1, 8, 8, 3), np.uint8),
        },
        "agent_pos": np.zeros(14),
        "environment_state": np.zeros((1, 6)),
        "goal": [0.1, 0.2, 0.3],
        "steps": np.float32(3),
        "robot_state": {"joints": np.zeros(7)},
    }
    assert lp.converted(lp.as_arrays(obs), {}) == {
        "observation.images.top": (3, 48, 64),
        "observation.images.wrist": (3, 8, 8),
        "observation.state": (14,),
        "observation.environment_state": (6,),
        "observation.goal": (3,),
        "observation.robot_state": (),
    }
    # One image is observation.image; a renamed name is what the checkpoint sees.
    single = lp.converted(pusht_obs(), {"observation.image": "observation.images.top"})
    assert single == {"observation.images.top": (3, 96, 96), "observation.state": (2,)}
    # A Box observation (the gym bridge's `obs`) maps to a state by --rename only.
    assert lp.converted(
        {"obs": np.zeros(4)}, {"observation.obs": "observation.state"}
    ) == {"observation.state": (4,)}
    with pytest.raises(ValueError, match="uint8 channel-last"):
        lp.converted({"pixels": np.zeros((3, 96, 96), np.uint8)}, {})
    with pytest.raises(ValueError, match=r"pixels\.top: .*float64"):
        lp.converted({"pixels": {"top": np.zeros((8, 8, 3))}}, {})


def test_problems_apply_lerobots_own_admission_rule():
    assert (
        lp.problems(
            PUSHT_INPUTS, {"observation.image": (3, 64, 80), "observation.state": (2,)}
        )
        == []
    )
    found = lp.problems(
        PUSHT_INPUTS, {"observation.image": (1, 96, 96), "observation.state": (3,)}
    )
    assert found == [
        "observation.image: the checkpoint takes [3, 96, 96], the observation gives [1, 96, 96]",
        "observation.state: the checkpoint takes [2], the observation gives [3]",
    ]
    assert lp.problems(PUSHT_INPUTS, {"observation.state": (2,)}) == [
        "observation.image [3, 96, 96] is missing"
    ]
    # A nested dict cannot be sized: present is enough. The policy's placeholder cameras are never asked for.
    inputs = {
        "observation.robot_state": {"type": "STATE", "shape": [7]},
        "observation.images.empty_camera_0": {"type": "VISUAL", "shape": [3, 8, 8]},
    }
    assert lp.problems(inputs, {"observation.robot_state": ()}, empty_cameras=1) == []
    assert lp.problems(inputs, {"observation.robot_state": ()}) == [
        "observation.images.empty_camera_0 [3, 8, 8] is missing"
    ]


def test_the_facade_checks_runs_and_resets():
    stand = Stand()
    f = facade(stand)
    info = f.info()
    assert (
        info["service"] == "lerobot-policy"
        and info["model"] == "lerobot/diffusion_pusht"
    )
    assert (info["revision"], info["type"], info["rename"]) == ("abc", "diffusion", {})
    assert f.check(pusht_obs()) == {
        "ok": True,
        "problems": [],
        "provided": {"observation.image": [3, 96, 96], "observation.state": [2]},
    }
    assert f.check({"agent_pos": [1, 2, 3]})["ok"] is False
    assert f.check({"agent_pos": [1, 2, 3]})["problems"] == [
        "observation.image [3, 96, 96] is missing",
        "observation.state: the checkpoint takes [2], the observation gives [3]",
    ]
    action = f.select_action(pusht_obs(), "push the T")
    assert action.dtype == np.float32 and action.shape == (2,)
    obs, task = stand.calls[-1]
    assert task == "push the T" and obs["pixels"].dtype == np.uint8
    assert f.reset() == {"ok": True, "seed": None}
    assert f.reset(7) == {"ok": True, "seed": 7}
    assert stand.resets == [None, 7]
    for bad in (-1, 2**32, 1.5, True, "7"):
        with pytest.raises(ValueError, match="seed must be"):
            f.reset(bad)
    assert stand.resets == [None, 7], "a bad seed resets nothing"


def test_select_action_refuses_what_does_not_fit_before_the_policy_runs():
    stand = Stand()
    f = facade(stand)
    with pytest.raises(
        ValueError,
        match=r"does not fit lerobot/diffusion_pusht: observation\.image .* is missing",
    ):
        f.select_action({"agent_pos": [1.0, 2.0]}, "push")
    with pytest.raises(ValueError, match="task must be a string"):
        f.select_action(pusht_obs(), ["push"])
    assert stand.calls == []
    with pytest.raises(
        RuntimeError, match=r"expected 2 finite action values, got \(3,\)"
    ):
        facade(Stand(reply=np.zeros(3))).select_action(pusht_obs(), "push")
    with pytest.raises(RuntimeError, match="finite"):
        facade(Stand(reply=np.array([[0.0, np.nan]]))).select_action(
            pusht_obs(), "push"
        )
    # A renamed observation fits a checkpoint that names its features otherwise.
    renamed = facade(
        Stand(inputs={"observation.state": {"type": "STATE", "shape": [4]}}),
        {"observation.obs": "observation.state"},
    )
    assert renamed.select_action({"obs": [0.0, 0.1, 0.2, 0.3]}, "").shape == (2,)


def test_a_seed_makes_a_sampling_policy_repeat_itself():
    f = facade(Stand())
    a = f.select_action(pusht_obs(), "push", {"seed": 7})
    b = f.select_action(pusht_obs(), "push", {"seed": 7})
    c = f.select_action(pusht_obs(), "push", {"seed": 8})
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    with pytest.raises(ValueError, match="seed must be"):
        f.select_action(pusht_obs(), "push", {"seed": -1})


def test_rename_and_resolve(tmp_path, monkeypatch):
    assert lp.parse_rename("") == {}
    assert lp.parse_rename('{"a": "b"}') == {"a": "b"}
    for bad in ("[1]", '{"a": 1}', "{"):
        with pytest.raises(ValueError, match="--rename"):
            lp.parse_rename(bad)
    # A local checkpoint is used as it is: its revision is what the flags say.
    assert lp.resolve(str(tmp_path), None) == (str(tmp_path), None)
    # A Hub checkpoint resolves to its cache snapshot, whose path names the commit.
    sha = "0123456789abcdef0123456789abcdef01234567"
    monkeypatch.setattr(
        lp, "snapshot", lambda repo, rev: f"/cache/models--lerobot--x/snapshots/{sha}"
    )
    assert lp.resolve("lerobot/x", None) == (
        f"/cache/models--lerobot--x/snapshots/{sha}",
        sha,
    )
    monkeypatch.setattr(lp, "snapshot", lambda repo, rev: "/elsewhere/x")
    assert lp.resolve("lerobot/x", "v1") == ("/elsewhere/x", "v1")


SETUP = Path(lp.__file__).resolve().parents[2] / "setup.sh"


def _setup(
    tmp_path: Path, torch_sees_gpu: bool, gpu: bool = True
) -> subprocess.CompletedProcess:
    """setup.sh lerobot-policy with stand-ins: an existing venv whose python answers the torch check,
    uv (installs nothing) and nvidia-smi (a GPU, or none)."""
    venv = tmp_path / "venv"
    bins = tmp_path / "bin"
    (venv / "bin").mkdir(parents=True)
    bins.mkdir()
    scripts = {
        venv / "bin" / "python": (
            '#!/usr/bin/env bash\ncase "$*" in *cuda.is_available*) exit '
            f"{0 if torch_sees_gpu else 1};; *torch.__version__*) echo 2.15.0+cu132;; *) exit 0;; esac\n"
        ),
        bins / "uv": "#!/usr/bin/env bash\nexit 0\n",
        bins / "nvidia-smi": (
            "#!/usr/bin/env bash\n"
            + (
                'case "$*" in -L) echo "GPU 0";; *) echo 570.133.20;; esac\n'
                if gpu
                else "exit 9\n"
            )
        ),
    }
    for path, body in scripts.items():
        path.write_text(body)
        path.chmod(0o755)
    env = {k: v for k, v in os.environ.items() if not k.startswith("PI_EMBODIED")}
    env["PATH"] = f"{bins}{os.pathsep}{env['PATH']}"
    return subprocess.run(
        ["bash", str(SETUP), "lerobot-policy", "--venv", str(venv), "--no-assets"],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_setup_refuses_a_torch_that_sees_no_gpu_on_a_gpu_host(tmp_path):
    r = _setup(tmp_path, torch_sees_gpu=False)
    assert r.returncode != 0
    assert "sees no GPU (driver 570.133.20)" in r.stderr, r.stderr
    assert "--index-url https://download.pytorch.org/whl/cu128" in r.stderr
    ok = _setup(tmp_path / "ok", torch_sees_gpu=True)
    assert ok.returncode == 0, ok.stderr
    env_file = (tmp_path / "ok" / "venv" / "pi-embodied.env").read_text()
    assert "export PI_EMBODIED_LEROBOT_PYTHON=" in env_file
    assert "export PI_EMBODIED_PYTHON=" not in env_file, (
        "LeRobot's venv is no robot's Python"
    )
    # A host without a GPU runs the checkpoint on the CPU: nothing to refuse.
    assert _setup(tmp_path / "cpu", torch_sees_gpu=False, gpu=False).returncode == 0


def test_every_policy_call_runs_on_the_serving_thread():
    """torch keeps cuDNN's tuned kernels per thread: calls on the transport's thread per request would tune
    every convolution again at each action chunk."""
    from pi_embodied_services.utils.rpc.http_rpc import HttpRpcClient

    stand = Stand()
    served = facade(stand)
    bound: dict = {}
    original = served._bind_and_announce

    def capture(*args, **kwargs):
        server = original(*args, **kwargs)
        bound["port"] = server.server_address[1]
        return server

    served._bind_and_announce = capture  # type: ignore[method-assign]
    serving = threading.Thread(
        target=served.serve,
        kwargs={"transport": "http", "host": "127.0.0.1", "port": 0},
        daemon=True,
    )
    serving.start()
    deadline = time.time() + 60
    while "port" not in bound:
        assert time.time() < deadline, "server did not bind"
        time.sleep(0.01)
    client = HttpRpcClient(f"http://127.0.0.1:{bound['port']}")
    try:
        obs = {"pixels": np.zeros((96, 96, 3), np.uint8), "agent_pos": np.zeros(2)}
        client.call("policy.reset", kwargs={"seed": 3}, timeout_s=60)
        for _ in range(3):
            client.call("policy.select_action", args=(obs, ""), timeout_s=60)
    finally:
        client.call("shutdown", timeout_s=10)
        serving.join(timeout=10)
    assert len(stand.threads) == 4
    assert set(stand.threads) == {serving.ident}
