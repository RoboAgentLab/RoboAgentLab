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

"""A reinforcement-learning policy file behind the services' RPC: the ``exec/policy`` runner of ``rl/policy.py``.

    python -m pi_embodied_services.components.rl_policy_server --policy <file or training job's directory>
        [--sha256 <hex>] [--trust]

``rl/policy.py`` states the formats and which of them are loaded by default (arrays and ONNX; TorchScript
only with ``--trust``; no pickle at all). The methods are the LeRobot server's (``policy.info``,
``policy.check``, ``policy.reset``, ``policy.select_action``), so the same client drives both. The policy acts
without sampling and keeps no state: ``reset`` changes nothing, and the instruction is not read.

It needs numpy; an ``.onnx`` file needs onnxruntime and a TorchScript one torch, on the CPU.
"""

from __future__ import annotations

import argparse

import numpy as np

from pi_embodied_services.components.vla_adapter_base import add_server_args
from pi_embodied_services.rl.policy import Policy, PolicyError, flatten, load
from pi_embodied_services.utils.logging import get_logger
from pi_embodied_services.utils.rpc import RpcFacade

logger = get_logger("rl_policy_server")


class RlPolicyFacade(RpcFacade):
    """``policy.*`` over one loaded policy."""

    SERVICE_NAME = "rl-policy"

    def __init__(self, policy: Policy, *, model: str):
        super().__init__()
        self._policy = policy
        self._model = model
        self._rpc.update(
            {
                "policy.info": self.info,
                "policy.check": self.check,
                "policy.reset": self.reset,
                "policy.select_action": self.select_action,
            }
        )

    def _size(self) -> int:
        """The numbers one action is: a discrete choice is one."""
        i = self._policy.info
        return 1 if i["kind"] == "discrete" else i["act_dim"]

    def info(self) -> dict:
        i = self._policy.info
        return {
            "service": self.service_name,
            "model": self._model,
            "revision": i["sha256"],
            "rename": {},
            "type": i["format"],
            "device": "cpu",
            "inputs": {"obs": {"type": "STATE", "shape": [i["obs_dim"]]}},
            "action": {"shape": [self._size()]},
            "n_action_steps": 1,
        }

    def check(self, obs: dict) -> dict:
        want, problems = self._policy.info["obs_dim"], []
        try:
            size = flatten(obs, self._policy.info["obs"]).size
            if size != want:
                problems.append(
                    f"the policy reads {want} numbers, the observation has {size}"
                )
        except (PolicyError, ValueError, TypeError) as e:
            problems.append(str(e))
        provided = {str(k): list(np.shape(v)) for k, v in obs.items()}
        return {"ok": not problems, "problems": problems, "provided": provided}

    def reset(self, seed: int | None = None) -> dict:
        return {"ok": True, "seed": seed}

    def select_action(
        self, obs: dict, task: str = "", options: dict | None = None
    ) -> np.ndarray:
        action = np.asarray(self._policy.act(obs), dtype=np.float32).reshape(-1)
        if action.shape != (self._size(),) or not np.isfinite(action).all():
            raise RuntimeError(
                f"{self._model}: expected {self._size()} finite action values, got {action.tolist()}"
            )
        return action


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    add_server_args(p)
    p.add_argument(
        "--policy", required=True, help="a policy file, or a training job's directory"
    )
    p.add_argument("--sha256", default=None, help="the SHA-256 the file must have")
    p.add_argument(
        "--trust", action="store_true", help="also load TorchScript, which is a program"
    )
    args = p.parse_args()
    try:
        policy = load(args.policy, args.sha256, args.trust)
    except PolicyError as e:
        raise SystemExit(f"rl_policy_server: {e}") from None
    logger.info("policy %s (%s)", policy.info["file"], policy.info["format"])
    RlPolicyFacade(policy, model=args.policy).serve(
        transport=args.transport,
        host=args.host,
        port=args.port,
        parent_watch=args.parent_watch,
    )


if __name__ == "__main__":
    main()
