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

"""What pi's LIBERO modes run where the simulator is, for an MSP service's worker (``--msp``).

An Open X-Simulation worker loads the functions its launcher names in ``OXS_WORKER_EXTENSIONS`` and answers
calls to what they add to its environment (its ``msp/extensions.py``). :func:`attach` adds what the env server's
own worker carries for the same modes: SPAR's setpoint motions (``setpoint.py``), ETA0's measurement and goal
(``eta0.py``), MotorMind's scene (``motormind_worker.py``) and RUA-R1's control state and camera capture
(``ruar1/sim.py``). The first two read the robot's controller at
every step, which no sensor channel carries; MotorMind mounts a camera, renders at its own size and, for its
interface checks, casts rays and places bodies. With a folder in ``PI_EMBODIED_RECORD_DIR`` (``--record-dir``)
the env also records its episodes there (``oxs/record.py``), innermost as in the env server's worker.

This module is imported in the worker's Python, after MuJoCo: it must not import the env server.
"""

from __future__ import annotations

import os

from pi_embodied_services.oxs.record import recording
from pi_embodied_services.robots.libero import eta0, motormind_worker, setpoint
from pi_embodied_services.robots.libero.ruar1 import sim as ruar1_sim

#: The entry ``msp_env.make`` gives the service's launcher.
ENTRY = __name__ + ":attach"
#: The launcher's variable for ``--record-dir``.
RECORD_DIR = "PI_EMBODIED_RECORD_DIR"


def attach(env) -> None:
    """Add the modes' calls to ``env`` (LIBERO's env around robosuite's), as attributes."""
    fn = lambda: env  # noqa: E731
    out = os.environ.get(RECORD_DIR)
    if out:
        # The service placed the episode's initial state before it loaded this.
        fn = recording(fn, out, placed=True)
    ruar1_sim.on_worker(
        motormind_worker.on_worker(eta0.on_worker(setpoint.on_worker(fn)))
    )()
