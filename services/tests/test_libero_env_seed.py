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

"""The LIBERO worker env's wrappers: seed() also seeds the worker's global RNGs, and the worker
takes and puts back its own episode for a rehearsal."""

from __future__ import annotations

import random
from types import SimpleNamespace

import numpy as np
import pytest

from pi_embodied_services.robots.libero.env_server import (
    _rehearsal_worker,
    _seeding_globals,
)


class StoresSeed:
    """Like robosuite 1.5 under LIBERO's wrapper: seed() only stores the value."""

    def seed(self, value):
        self.stored = value

    def reset(self):
        return random.random(), float(np.random.standard_normal())


def test_seed_before_reset_makes_reset_draws_repeat():
    env = _seeding_globals(StoresSeed)()
    env.seed(1)
    first = env.reset()
    env.reset()  # draws move on without a new seed
    env.seed(1)
    assert env.reset() == first
    assert env.stored == 1
    env.seed(2)
    assert env.reset() != first


XML = """<mujoco><option timestep="0.01"/><worldbody>
<geom type="plane" size="1 1 .1"/><site name="burner" rgba="1 0 0 0" size=".01"/>
<body name="b" pos="0 0 .3"><freejoint/><geom name="g" size=".05" mass="1"/></body>
</worldbody></mujoco>"""


class _Controller:
    __module__ = "robosuite.fake"

    def __init__(self):
        self.goal = np.zeros(3)


class _Problem:
    """Stands for LIBERO's env: MuJoCo behind ``sim``, a controller, a burner lit by a step."""

    __module__ = "libero.fake"

    def __init__(self, mujoco):
        model = mujoco.MjModel.from_xml_string(XML)
        self.mj = mujoco
        self.sim = SimpleNamespace(
            model=SimpleNamespace(_model=model),
            data=SimpleNamespace(_data=mujoco.MjData(model)),
        )
        self.arm = _Controller()
        self.timestep = 0

    def step(self, a):
        m, d = self.sim.model._model, self.sim.data._data
        self.arm.goal += a
        m.site_rgba[0, 3] = 1
        m.body_pos[1, 0] += 0.01
        d.qvel[:3] = self.arm.goal + np.random.rand()
        self.mj.mj_step(m, d)
        self.timestep += 1
        return d.qpos.tobytes(), d.site_xpos.tobytes(), self.timestep


class _Wrapper:
    __module__ = "libero.fake"

    def __init__(self, env):
        self.env = env


def test_the_worker_takes_and_puts_back_its_own_episode():
    mujoco = pytest.importorskip("mujoco")
    env = _rehearsal_worker(lambda: _Wrapper(_Problem(mujoco)))()
    rob = env.env
    model = rob.sim.model._model
    rob.step(0.1)
    model.site_rgba[0, 3] = 0
    at = model.body_pos.copy()
    assert env.rehearse_take() == {}
    first = [rob.step(0.1) for _ in range(5)]
    for _ in range(2):  # more than once from one snapshot
        assert env.rehearse_put() == {}
        assert model.site_rgba[0, 3] == 0 and np.array_equal(model.body_pos, at)
        assert rob.timestep == 1 and rob.arm.goal.tolist() == [0.1] * 3
        assert [rob.step(0.1) for _ in range(5)] == first


def test_a_worker_that_cannot_answers_with_the_error():
    env = _rehearsal_worker(lambda: _Wrapper(SimpleNamespace()))()
    assert "sim" in env.rehearse_take()["error"]
    assert "error" in env.rehearse_put()
