"""Practice may extend Gym's clock, never the task's own end conditions."""

import gymnasium as gym
import numpy as np
import pytest

from pi_embodied_services.robots.gym_bridge.manipulation.drivers import Driver


class CountingTask(gym.Env):
    def __init__(self, end=0, truncate=0, goal=0):
        self.spec = gym.envs.registration.EnvSpec("Counter-v0")
        self.end, self.truncate, self.goal = end, truncate, goal
        self.count = 0

    def step(self, action):
        self.count += 1
        return (
            self.count,
            0.0,
            self.count == self.end,
            self.count == self.truncate,
            {"is_success": self.count == self.goal},
        )


class CountingDriver(Driver):
    budget = 1

    def _open(self, seed):
        clock = gym.wrappers.TimeLimit(
            self.task, max_episode_steps=self.profile["limit"]
        )
        self.env = self.gym_environment(clock)
        self.env.reset(seed=seed)

    def position(self, side):
        return np.zeros(3)

    def q(self, side):
        return np.zeros(1)

    def gap(self, side):
        return 1.0

    def tick(self, goals, step):
        _, self.reward, done, truncated, info = self.env.step(0)
        self.ended = done or truncated
        self.success = info["is_success"]

    def advance(self, count):
        for _ in range(count):
            self.move(self.targets())


def test_practice_renews_across_windows_and_retains_original_verdict():
    native = CountingDriver({"task": CountingTask(goal=51), "limit": 50}, 2)
    practice = CountingDriver(
        {"task": CountingTask(goal=51), "limit": 50, "interactive": True}, 2
    )
    native.advance(50)
    practice.advance(50)
    assert native.ended and not practice.ended
    assert native.time_budget()["limit"] == 50
    assert practice.time_budget() == {
        "adaptive": True,
        "native": 50,
        "limit": 500,
        "extra": 0,
        "successWithinLimit": False,
    }
    with pytest.raises(ValueError, match="Episode over"):
        native.advance(1)
    practice.advance(1)
    assert practice.success and practice.time_budget()["successWithinLimit"] is False
    practice.advance(949)
    assert practice.task.count == 1000
    assert practice.time_budget()["limit"] == 1500
    assert practice.time_budget()["extra"] == 950
    assert native.task.count == 50


@pytest.mark.parametrize("end,truncate", [(500, 0), (0, 500)])
def test_inner_termination_and_truncation_end_practice_at_boundary(end, truncate):
    trial = CountingDriver(
        {"task": CountingTask(end, truncate, 50), "limit": 50, "interactive": True}, 2
    )
    trial.advance(500)
    assert trial.ended
    assert trial.time_budget()["successWithinLimit"] is True
    assert trial.time_budget()["limit"] == 500
    with pytest.raises(ValueError, match="Episode over"):
        trial.advance(1)


def test_keep_longer_windows_and_nested_wrappers():
    trial = CountingDriver(
        {"task": CountingTask(), "limit": 1024, "interactive": True}, 2
    )
    assert trial.time_budget()["limit"] == 1024
    trial.advance(1024)
    assert trial.time_budget()["limit"] == 2048
    nested = gym.Wrapper(gym.wrappers.TimeLimit(CountingTask(), max_episode_steps=3))
    assert trial.gym_environment(nested) is nested
    assert trial.gym_environment(trial.task) is trial.task
