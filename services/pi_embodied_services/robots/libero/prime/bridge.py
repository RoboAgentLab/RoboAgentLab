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

"""A PRIME episode behind LIBERO's env server: the facade's ``prime_brief``, ``prime_observe`` and ``prime_exec``."""

from __future__ import annotations

import tempfile
import time

from pi_embodied_services.robots.libero.prime import host, texts
from pi_embodied_services.utils import code_exec


def isolation_error() -> str | None:
    """Why this server may not run a model's Python, or None: the rule of the platform's code mode
    (``code_exec.code_isolation_error``). The worker needs the sandbox uid a root server on Linux holds for its
    programs, unless the operator says the host is isolated another way."""
    return code_exec.code_isolation_error()


class FacadeSim:
    """host.Sim over the env server's facade and its worker (sim.py)."""

    def __init__(self, facade):
        self.facade = facade
        self._static = facade._worker_call("prime_static")
        self.control_dt = float(self._static["control_dt"])
        self.steps = 0

    def static(self) -> dict:
        return self._static

    def state(self) -> dict:
        return self.facade._worker_call("prime_state")

    def capture(self) -> dict:
        return self.facade._worker_call("prime_capture")

    def plan(self, position, quaternion, budget) -> dict:
        return self.facade._worker_call(
            "prime_plan",
            position,
            quaternion,
            self.control_dt,
            dict(host.SPEED_LIMITS),
            int(budget),
        )

    def reachable(self, positions, quaternions) -> list:
        return self.facade._worker_call("prime_reachable", positions, quaternions)[
            "reachable"
        ]

    def step(self, joints, width, force_close) -> None:
        facade = self.facade
        grip = float(
            facade._worker_call(
                "prime_command",
                [float(v) for v in joints],
                float(width),
                bool(force_close),
            )["grip"]
        )
        facade._act([0.0] * 6 + [grip])
        self.steps += 1
        if grip:
            facade._grip = grip

    def ended(self) -> str | None:
        if self.facade._terminated:
            return "task_success"
        return "control_step_budget" if self.facade._truncated else None

    def stopped(self) -> bool:
        return bool(self.facade.stop_requested())


class Episode:
    """One host per episode, made at the first call after a reset; the wall time counts from the reset."""

    def __init__(self, facade):
        self.facade, self.host, self.sim = facade, None, None
        self.started = time.monotonic()

    def begin(self) -> None:
        """A new episode: the namespace, the snapshots and the budgets start over."""
        self.close()
        self.started = time.monotonic()

    def close(self) -> None:
        if self.host is not None:
            self.host.discard()
        self.host = self.sim = None

    def _host(self) -> host.Host:
        if self.host is None:
            facade = self.facade
            meta = facade.get_env_meta()
            self.sim = FacadeSim(facade)
            self.host = host.Host(
                self.sim,
                # PRIME seeds the sensor noise by suite/task/init state; this server's seed picks the init state.
                f"{meta.get('suite')}/{meta.get('task')}/{meta.get('seed')}",
                tempfile.mkdtemp(prefix="pi-embodied-prime-"),
                facade.get_task_language() or "",
                started=self.started,
                uid=code_exec.sandbox_uid(),
            )
        return self.host

    def brief(self) -> dict:
        return self._host().brief()

    def observe(self, turn, total_tokens) -> dict:
        return self._host().turn(turn, total_tokens)

    def execute(self, code) -> tuple[int, bool, dict]:
        """(control steps taken, stopped by the operator, the result's fields)."""
        problem = isolation_error()
        if problem:
            raise RuntimeError(problem)
        episode = self._host()
        before = self.sim.steps
        payload, images = episode.execute(code)
        return (
            self.sim.steps - before,
            self.sim.stopped(),
            {"result": texts.display_dumps(payload), "images": images},
        )
