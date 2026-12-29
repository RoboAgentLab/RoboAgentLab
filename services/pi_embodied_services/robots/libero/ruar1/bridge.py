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

"""A RUA-R1 episode behind LIBERO's env server: the facade's ``ruar1_brief`` and ``ruar1_call``."""

from __future__ import annotations

import base64

import numpy as np

from pi_embodied_services.robots.libero.ruar1 import harness


class FacadeSim:
    """harness.Sim over the env server's facade and its worker (sim.py)."""

    def __init__(self, facade):
        self.facade = facade
        self.steps = 0

    def control(self, fresh: bool = False) -> dict:
        return self.facade._worker_call("ruar1_control", bool(fresh))

    def capture(self, camera: str) -> dict:
        return self.facade._worker_call("ruar1_capture", camera)

    def step(self, action) -> None:
        facade = self.facade
        action = [float(v) for v in np.asarray(action, dtype=np.float64).reshape(7)]
        facade._act(action)
        self.steps += 1
        if action[6]:
            facade._grip = action[6]

    def ended(self) -> str | None:
        if self.facade._terminated:
            return "terminated"
        return "truncated" if self.facade._truncated else None

    def stopped(self) -> bool:
        return bool(self.facade.stop_requested())

    def segment(self, rgb, *, text_prompt, point, min_score: float) -> dict:
        """The platform's SAM3 service (``--sam3``), asked as the env server's own ``segment`` asks it."""
        return self.facade._sam3_mask({"rgb": rgb}, text_prompt, point, min_score)


def _png64(images) -> list[str]:
    return [base64.b64encode(bytes(image)).decode("ascii") for image in images]


class Episode:
    """One harness per episode, made at the first call after a reset."""

    def __init__(self, facade):
        self.facade, self.harness, self.sim = facade, None, None
        self._brief: dict | None = None

    def begin(self) -> None:
        """A new episode: the observation steps, the masks and the coordinates block start over."""
        self.harness = self.sim = self._brief = None

    def _harness(self) -> harness.Episode:
        if self.harness is None:
            self.sim = FacadeSim(self.facade)
            self.harness = harness.Episode(
                self.sim, self.facade.get_task_language() or ""
            )
        return self.harness

    def brief(self) -> dict:
        """The same answer however often it is asked: the opening carries the coordinates block once."""
        if self._brief is None:
            out = self._harness().brief()
            self._brief = {**out, "images": _png64(out["images"])}
        return self._brief

    def call(self, name, arguments) -> tuple[int, bool, dict]:
        """(control steps taken, stopped by the operator, the result's fields)."""
        episode = self._harness()
        before = self.sim.steps
        try:
            out = episode.call(name, arguments)
        except harness.Stopped:
            return self.sim.steps - before, True, {}
        return (
            self.sim.steps - before,
            False,
            {**out, "images": _png64(out["images"])},
        )
