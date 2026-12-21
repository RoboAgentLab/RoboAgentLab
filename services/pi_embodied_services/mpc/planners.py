"""MPPI and CEM: two planners over a sequence of bounded actions, in numpy.

Both keep a mean action sequence of ``horizon`` steps. A plan samples ``samples`` sequences around
it, asks the caller for each one's return (``returns_of``, the model: here copies of the true
environment), and moves the mean towards the better ones, ``iterations`` times:

- MPPI weighs every sample by ``exp((return - best) / (temperature * spread))``, where ``spread``
  is the standard deviation of the samples' returns, so the temperature means the same whatever the
  scale of an environment's reward. The noise keeps its width.
- CEM refits the mean and the width to the ``elites`` best samples.

The first action of the mean is the one to execute; the rest, moved up one step, starts the next
plan (the last step is repeated). Everything random comes from the generator the planner is given.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

PLANNERS = ("mppi", "cem")
#: MPPI's temperature and CEM's share of elites when none is given.
DEFAULT_TEMPERATURE = 0.5
DEFAULT_ELITE_SHARE = 8


@dataclass(frozen=True)
class Settings:
    planner: str
    horizon: int
    samples: int
    iterations: int
    #: The standard deviation the samples start from, as a share of half the action range.
    noise: float
    #: MPPI only (None for CEM).
    temperature: float | None
    #: CEM only (None for MPPI).
    elites: int | None

    def as_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k != "planner"}


def settings(
    planner: str,
    horizon: int = 20,
    samples: int = 64,
    iterations: int = 2,
    noise: float = 0.5,
    temperature: float | None = None,
    elites: int | None = None,
) -> Settings:
    """The settings of one planner, checked; ValueError names the option that is wrong.

    An option of the other planner is refused, not ignored: a record must not carry a temperature
    that weighed nothing."""
    if planner not in PLANNERS:
        raise ValueError(
            f"--planner must be one of {', '.join(PLANNERS)}, not {planner!r}"
        )
    for name, value, least in (
        ("horizon", horizon, 1),
        ("samples", samples, 2),
        ("iterations", iterations, 1),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < least:
            raise ValueError(
                f"--{name} must be a whole number >= {least}, not {value!r}"
            )
    if not (isinstance(noise, (int, float)) and 0 < noise < float("inf")):
        raise ValueError(f"--noise must be a number above 0, not {noise!r}")
    if planner == "mppi":
        if elites is not None:
            raise ValueError("--elites is CEM's: MPPI weighs every sample")
        if temperature is None:
            temperature = DEFAULT_TEMPERATURE
        if not (
            isinstance(temperature, (int, float)) and 0 < temperature < float("inf")
        ):
            raise ValueError(
                f"--temperature must be a number above 0, not {temperature!r}"
            )
        temperature = float(temperature)
    else:
        if temperature is not None:
            raise ValueError("--temperature is MPPI's: CEM keeps its elites")
        if elites is None:
            elites = max(2, samples // DEFAULT_ELITE_SHARE)
        if (
            isinstance(elites, bool)
            or not isinstance(elites, int)
            or not 2 <= elites <= samples
        ):
            raise ValueError(
                f"--elites must be a whole number from 2 to --samples ({samples}), not {elites!r}"
            )
    return Settings(
        planner, horizon, samples, iterations, float(noise), temperature, elites
    )


class Planner:
    """One planner over actions between ``low`` and ``high`` (arrays of the action's shape)."""

    def __init__(self, s: Settings, low, high, rng: np.random.Generator):
        self.s = s
        self.low = np.asarray(low, dtype=np.float64)
        self.high = np.asarray(high, dtype=np.float64)
        if not (np.all(np.isfinite(self.low)) and np.all(np.isfinite(self.high))):
            raise ValueError(
                "the action bounds are not finite: a sampling planner needs a range to sample in"
            )
        self.rng = rng
        self.sigma = s.noise * (self.high - self.low) / 2.0
        self.reset()

    def reset(self) -> None:
        """Forget the plan: the mean is the middle of the range at every step."""
        middle = (self.low + self.high) / 2.0
        self.mean = np.broadcast_to(middle, (self.s.horizon, *middle.shape)).copy()

    def plan(self, returns_of) -> np.ndarray:
        """The action to execute now. ``returns_of(candidates)`` takes ``samples`` sequences
        (``[samples, horizon, action]``) and gives each one's return."""
        s = self.s
        shape = (s.samples, *self.mean.shape)
        std = np.broadcast_to(self.sigma, self.mean.shape).copy()
        for _ in range(s.iterations):
            candidates = np.clip(
                self.mean + self.rng.standard_normal(shape) * std, self.low, self.high
            )
            # The mean itself is a candidate, so a plan that was good is not lost to a round of bad samples.
            candidates[0] = self.mean
            returns = np.asarray(returns_of(candidates), dtype=np.float64)
            if returns.shape != (s.samples,) or not np.all(np.isfinite(returns)):
                raise ValueError("the model did not give one finite return per sample")
            if s.planner == "mppi":
                spread = float(returns.std())
                if spread > 0.0:
                    w = np.exp((returns - returns.max()) / (s.temperature * spread))
                    self.mean = np.tensordot(w / w.sum(), candidates, axes=1)
            else:
                # A stable sort, so equal returns are ranked by their index on every platform.
                best = np.argsort(-returns, kind="stable")[: s.elites]
                self.mean = candidates[best].mean(axis=0)
                std = candidates[best].std(axis=0)
        action = self.mean[0].copy()
        self.mean = np.concatenate([self.mean[1:], self.mean[-1:]])
        return action
