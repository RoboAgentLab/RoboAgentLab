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

"""A LeRobot policy checkpoint behind the services' RPC: the ``exec/policy`` loader.

    python -m pi_embodied_services.components.lerobot_policy_server --policy lerobot/diffusion_pusht
    python -m pi_embodied_services.components.lerobot_policy_server --policy <dir>/pretrained_model \\
        --rename '{"observation.obs": "observation.state"}'

LeRobot (github.com/huggingface/lerobot, written against 0.7.0) loads the checkpoint with its own code,
as its ``lerobot-eval`` does: the policy class the checkpoint's config names, the pre- and
post-processors saved with it (normalisation, device, tokenisers), and the observation conversion of
its gym evaluation (``preprocess_observation``). An environment's ``pixels`` become
``observation.image`` (or ``observation.images.<camera>`` for a dict of them), ``agent_pos`` becomes
``observation.state``, ``environment_state`` becomes ``observation.environment_state``, and any other
array becomes ``observation.<key>``. An environment LeRobot evaluates through gym (gym-pusht, gym-aloha,
gym-xarm) therefore feeds its checkpoints unchanged. Another names its keys for the checkpoint's
features with ``--rename`` (LeRobot's ``rename_map``, applied to the converted names). The
environment processors of LeRobot's own benchmark wrappers (LIBERO, Isaac Lab Arena) are not applied.

Methods (``policy.*``):

- ``info()``: ``{"service", "model", "revision", "type", "lerobot", "device", "inputs" {name: {"type",
  "shape"}}, "action" {"shape"}, "n_action_steps", "rename"}``.
- ``check(obs)``: the checkpoint's inputs that an environment observation does not provide, or provides
  with another shape (``{"ok", "problems", "provided"}``). LeRobot's own rule applies: a state must
  match its shape, an image only its channels. Nothing runs.
- ``reset(seed=None)``: a new episode for the policy (its action queue, its observation history and its
  processors' per-episode state); ``seed`` seeds LeRobot's random generators first (``set_seed``: Python,
  numpy, torch and CUDA), as ``lerobot-eval --seed`` does before its first episode.
- ``select_action(obs, task, options)``: one action, ``float32 [action_dim]``, for the observation
  ``obs`` and the instruction ``task``. ``options["seed"]`` seeds the call (a sampler such as diffusion).
  An observation that does not fit the checkpoint is refused before the policy runs.

Run it in the ``lerobot-policy`` environment (``services/setup.sh lerobot-policy``). LeRobot pins its
own torch and numpy, so it gets an environment of its own; an environment server may share it (gym-pusht
and gym-aloha are LeRobot extras).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Callable, Mapping
from typing import Any, Protocol

import numpy as np

from pi_embodied_services.components.vla_adapter_base import (
    add_server_args,
    apply_cuda_device,
    snapshot,
)
from pi_embodied_services.components.vla_facade_base import inference_seed, seeded
from pi_embodied_services.utils.logging import get_logger
from pi_embodied_services.utils.rpc import RpcFacade
from pi_embodied_services.utils.rpc.main_thread_serve import MainThreadServeMixin

logger = get_logger("lerobot_policy_server")

#: The LeRobot release this loader was written and checked against (reported, not enforced).
LEROBOT_TESTED = "0.7.0"
#: LeRobot's names (lerobot.utils.constants) for what preprocess_observation produces.
OBS_IMAGE = "observation.image"
OBS_IMAGES = "observation.images"
OBS_STATE = "observation.state"
OBS_ENV_STATE = "observation.environment_state"
#: Keys preprocess_observation renames; every other array key becomes ``observation.<key>``.
RENAMED = {"agent_pos": OBS_STATE, "environment_state": OBS_ENV_STATE}
#: Keys it passes on as they are (nested dicts of LeRobot's own wrappers); the check cannot size them.
PASSED = ("robot_state", "policy", "camera_obs")


def converted(obs: Mapping[str, Any], rename: Mapping[str, str]) -> dict[str, tuple]:
    """The features LeRobot's ``preprocess_observation`` makes of one environment observation, then
    ``rename``: name -> shape without the batch dimension, an image channel-first ``(C, H, W)``."""
    out: dict[str, tuple] = {}

    def put(name: str, shape: tuple) -> None:
        out[rename.get(name, name)] = shape

    for key, value in obs.items():
        if key == "pixels":
            frames = value if isinstance(value, Mapping) else {"": value}
            for camera, frame in frames.items():
                a = np.asarray(frame)
                if a.ndim == 4 and a.shape[0] == 1:
                    a = a[0]
                if (
                    a.ndim != 3
                    or a.dtype != np.uint8
                    or not a.shape[2] < min(a.shape[:2])
                ):
                    raise ValueError(
                        f"pixels{f'.{camera}' if camera else ''}: LeRobot takes uint8 channel-last "
                        f"images [H, W, C], got {a.dtype} {list(a.shape)}"
                    )
                put(
                    f"{OBS_IMAGES}.{camera}" if camera else OBS_IMAGE,
                    (a.shape[2], *a.shape[:2]),
                )
        elif key in PASSED or isinstance(value, Mapping):
            put(f"observation.{key}", ())
        else:
            a = np.asarray(value)
            if a.ndim == 0:
                continue
            put(
                RENAMED.get(key, f"observation.{key}"),
                a.shape[1:] if a.ndim > 1 and a.shape[0] == 1 else a.shape,
            )
    return out


def problems(
    inputs: Mapping[str, Mapping[str, Any]],
    provided: Mapping[str, tuple],
    empty_cameras: int = 0,
) -> list[str]:
    """What keeps ``provided`` from feeding a checkpoint with ``inputs`` (LeRobot's own
    ``validate_checkpoint`` rule): a missing input, a state of another shape, an image of other
    channels. Image sizes are not checked; nor are the policy's placeholder cameras."""
    placeholders = {f"{OBS_IMAGES}.empty_camera_{i}" for i in range(empty_cameras)}
    out = []
    for name, feature in inputs.items():
        if name in placeholders:
            continue
        want = tuple(feature["shape"])
        if name not in provided:
            out.append(f"{name} {list(want)} is missing")
            continue
        got = provided[name]
        if got == ():
            continue
        if feature.get("type") == "VISUAL":
            fits = len(want) == 3 and len(got) == 3 and want[0] == got[0]
        else:
            fits = want == got
        if not fits:
            out.append(
                f"{name}: the checkpoint takes {list(want)}, the observation gives {list(got)}"
            )
    return out


def as_arrays(obs: Any) -> Any:
    """The wire's observation as numpy: nested dicts kept, lists of numbers as float32 arrays."""
    if isinstance(obs, Mapping):
        return {str(k): as_arrays(v) for k, v in obs.items()}
    if isinstance(obs, np.ndarray):
        return obs
    if isinstance(obs, (list, tuple)):
        return np.asarray(obs, dtype=np.float32)
    if isinstance(obs, (int, float)) and not isinstance(obs, bool):
        return np.asarray([obs], dtype=np.float32)
    return obs


class Runtime(Protocol):
    """A loaded checkpoint: what the facade needs of it (LeRobot's, or a test's stand-in)."""

    info: dict
    inputs: dict
    action_dim: int
    empty_cameras: int

    def reset(self, seed: int | None = None) -> None: ...

    def act(self, obs: dict, task: str) -> np.ndarray: ...


class LeRobotRuntime:
    """The checkpoint loaded with LeRobot's own code; LeRobot and torch are imported here only."""

    def __init__(
        self,
        path: str,
        revision: str | None,
        device: str | None,
        rename: Mapping[str, str],
    ):
        import torch
        from lerobot import __version__
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.envs.utils import preprocess_observation
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors
        from lerobot.processor import (
            bind_relative_anchor,
            policy_output_to_transition,
            transition_to_policy_action,
        )
        from lerobot.utils.random_utils import set_seed

        # lerobot-eval's numerics: cuDNN picks its fastest kernels, and matmuls and convolutions run in TF32
        # (its --tf32, true by default).
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self._torch = torch
        self._set_seed = set_seed
        self._preprocess = preprocess_observation
        self._to_action = lambda out: transition_to_policy_action(
            policy_output_to_transition(out)
        )
        cfg = PreTrainedConfig.from_pretrained(path)
        if device:
            cfg.device = device
        cfg.pretrained_path = path
        self.policy = get_policy_class(cfg.type).from_pretrained(path, config=cfg)
        self.policy.eval()
        # lerobot-eval's overrides: the processors run on the policy's device and rename what it is told to.
        self.pre, self.post = make_pre_post_processors(
            policy_cfg=cfg,
            pretrained_path=path,
            preprocessor_overrides={
                "device_processor": {"device": str(cfg.device)},
                "rename_observations_processor": {"rename_map": dict(rename)},
            },
        )
        # A relative-action checkpoint holds its chunk's anchor until the queue drains (as lerobot-eval binds it).
        bind_relative_anchor(self.policy, self.pre)
        self.inputs = {
            name: {
                "type": getattr(f.type, "value", str(f.type)),
                "shape": list(f.shape),
            }
            for name, f in (cfg.input_features or {}).items()
        }
        action = (cfg.output_features or {}).get("action")
        if action is None:
            raise ValueError(f"{path}: the checkpoint declares no action feature")
        self.action_dim = int(np.prod(action.shape))
        self.empty_cameras = int(getattr(cfg, "empty_cameras", 0) or 0)
        self.info = {
            "type": cfg.type,
            "lerobot": __version__,
            "device": str(cfg.device),
            "inputs": self.inputs,
            "action": {"shape": list(action.shape)},
            "n_action_steps": getattr(cfg, "n_action_steps", None),
        }

    def reset(self, seed: int | None = None) -> None:
        if seed is not None:
            self._set_seed(seed)
        # lerobot-eval resets the processors too: a step may latch per-episode state.
        self.policy.reset()
        self.pre.reset()
        self.post.reset()

    def act(self, obs: dict, task: str) -> np.ndarray:
        batch = self._preprocess(obs)
        batch["task"] = [task]
        batch = self.pre(batch)
        with self._torch.inference_mode():
            action = self._to_action(self.policy.select_action(batch))
        action = self.post(action)
        return action.to("cpu").numpy()


class LeRobotPolicyFacade(MainThreadServeMixin, RpcFacade):
    """``policy.*`` over one loaded checkpoint (see the module doc).

    Every call runs on the thread that serves (the one that loaded the checkpoint), never on the transport's
    thread per request: torch keeps cuDNN's tuned kernels per thread, so with lerobot-eval's autotuning each new
    thread would tune every convolution again (a diffusion policy's chunk: 0.4 s on one thread, 14 s on a new one).
    """

    SERVICE_NAME = "lerobot-policy"

    def __init__(
        self,
        runtime: Runtime,
        *,
        model: str,
        revision: str | None,
        rename: Mapping[str, str],
    ):
        super().__init__()
        self._runtime = runtime
        self._model = model
        self._revision = revision
        self._rename = dict(rename)
        rpc: dict[str, Callable] = {
            "policy.info": self.info,
            "policy.check": self.check,
            "policy.reset": self.reset,
            "policy.select_action": self.select_action,
        }
        self._rpc.update(rpc)

    def info(self) -> dict:
        return {
            "service": self.service_name,
            "model": self._model,
            "revision": self._revision,
            "rename": self._rename,
            **self._runtime.info,
        }

    def check(self, obs: dict) -> dict:
        provided = converted(as_arrays(obs), self._rename)
        found = problems(self._runtime.inputs, provided, self._runtime.empty_cameras)
        return {
            "ok": not found,
            "problems": found,
            "provided": {k: list(v) for k, v in provided.items()},
        }

    def reset(self, seed: int | None = None) -> dict:
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32
        ):
            raise ValueError(
                f"seed must be a whole number from 0 to 2**32 - 1, got {seed!r}"
            )
        self._runtime.reset(seed)
        return {"ok": True, "seed": seed}

    def select_action(
        self, obs: dict, task: str = "", options: dict | None = None
    ) -> np.ndarray:
        if not isinstance(task, str):
            raise ValueError(f"task must be a string, got {type(task).__name__}")
        arrays = as_arrays(obs)
        found = problems(
            self._runtime.inputs,
            converted(arrays, self._rename),
            self._runtime.empty_cameras,
        )
        if found:
            raise ValueError(
                f"the observation does not fit {self._model}: {'; '.join(found)}"
            )
        with seeded(inference_seed(options)):
            action = np.asarray(self._runtime.act(arrays, task), dtype=np.float32)
        if action.ndim == 2 and action.shape[0] == 1:
            action = action[0]
        if action.shape != (self._runtime.action_dim,) or not np.isfinite(action).all():
            raise RuntimeError(
                f"{self._model}: expected {self._runtime.action_dim} finite action values, got {action.shape}"
            )
        return action


#: A Hugging Face cache path names its commit: .../snapshots/<sha>.
SNAPSHOT_SHA = re.compile(r"/snapshots/([0-9a-f]{40})/?$")


def resolve(policy: str, revision: str | None) -> tuple[str, str | None]:
    """The checkpoint's local directory and the commit it is at: a local directory as given (its
    revision unknown, None), else the Hub snapshot of ``policy`` at ``revision`` (default the main
    branch), whose commit hash the cache path names."""
    path = snapshot(policy, revision)
    if path == policy:
        return path, revision
    m = SNAPSHOT_SHA.search(path)
    return path, m.group(1) if m else revision


def parse_rename(text: str) -> dict[str, str]:
    """``--rename``: a JSON object of feature names (LeRobot's rename_map)."""
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError as e:
        raise ValueError(f"--rename is not JSON: {e}") from None
    if not isinstance(value, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    ):
        raise ValueError(
            '--rename must be a JSON object of names, e.g. {"observation.obs": "observation.state"}'
        )
    return value


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_server_args(p)
    p.add_argument(
        "--policy",
        required=True,
        help="a LeRobot checkpoint: a Hub repo id or a local pretrained_model dir",
    )
    p.add_argument(
        "--revision",
        default=None,
        help="the Hub commit to fetch (default: the main branch)",
    )
    p.add_argument(
        "--device",
        default=None,
        help="torch device (default: the checkpoint's, cuda when there is one)",
    )
    p.add_argument(
        "--rename",
        default="{}",
        help="JSON object renaming the observation's features (rename_map)",
    )
    args = p.parse_args()
    apply_cuda_device(args.cuda_device)
    rename = parse_rename(args.rename)
    t0 = time.time()
    path, revision = resolve(args.policy, args.revision)
    logger.info("loading %s (revision=%s) from %s ...", args.policy, revision, path)
    runtime = LeRobotRuntime(path, revision, args.device, rename)
    logger.info(
        "policy %s ready in %.1fs on %s",
        runtime.info["type"],
        time.time() - t0,
        runtime.info["device"],
    )
    LeRobotPolicyFacade(
        runtime, model=args.policy, revision=revision, rename=rename
    ).serve(
        transport=args.transport,
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
