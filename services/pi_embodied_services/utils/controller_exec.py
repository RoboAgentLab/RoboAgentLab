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

"""A controller program run at control rate on a gym environment (``act/controller``), with no language model.

    python -m pi_embodied_services.utils.controller_exec --env CartPole-v1 --controller controller.py --hz 50
        --out <dir> [--late apply|drop] [--episodes 1] [--max-steps <n>] [--seed 0] [--kwargs '{...}']
        [--limits FILE [--limits-mode refuse|clamp]] [--timeout 600] [--import <module>]

The program is Python text that someone else wrote (a model, a paper's released controller). Its contract:

- ``step(obs)`` is defined once at the top level with exactly that parameter. It is called once per control tick
  with the environment's current observation (a copy) and returns the action for that tick: one action of the
  environment's own action space, as the gym bridge's ``env.step`` takes it (a list or array of the space's size,
  or one integer of a Discrete space).
- ``reset(obs)`` is optional, defined the same way. It is called once at the start of every episode with the first
  observation, under no deadline, and returns None or the action to hold until the first answer of ``step`` is in.
- The program imports ``math`` and ``numpy`` only. Its module is loaded once per job, so what it keeps at module
  level lasts over the ticks and the episodes of one job.

The control period is ``1 / --hz`` seconds, and the environment's step is one period: the simulation waits for the
program, and the time ``step`` took is charged in ticks. An answer within the period runs on its own tick. A later
one missed ``ceil(time / period) - 1`` deadlines: on that many ticks the previous action is held (the last action
the environment ran, or the one ``reset`` returned), and then the late answer runs on the next tick (``--late
apply``, the default, the rule of Thinking_Faster's controller host) or is dropped (``--late drop``). The program is
next called with the observation that follows. When there is no previous action to hold (the first answer of an
episode whose ``reset`` named none) the late answer runs on its own tick and is still counted late.

Every action passes the gym bridge's own check of the action space and then, with ``--limits``, the shared
declarative filter (:mod:`pi_embodied_services.components.limits`, ``exec/safety``) before it reaches the
environment, held actions included. A ride ends when the environment ends the episode (``terminated``,
``truncated``), at the step cap (``max_steps``), when the program raises (``error``), when an answer is no action
of the space (``action``), or when the filter refuses one (``limits``, in ``refuse`` mode; ``clamp`` steps the
clamped action and counts it). The last three are recorded with their reason: they end the ride, not the job.

Whatever the program raises ends its ride and nothing else, ``KeyboardInterrupt``, ``SystemExit``,
``GeneratorExit`` and a ``BaseException`` class of its own included: the next episode still rides. That is told
apart from a real signal by where each can come from. The operator's Ctrl-C goes to the job, which never runs the
program and so sees no exception of its; it ends the child, which rides in a session of its own. The child takes
SIGINT with the system's default action instead of Python's handler, so a signal sent to it ends it (the job then
fails with the child's status and writes no account) and never becomes an exception inside ``step``: a
``KeyboardInterrupt`` raised there is the program's own.

The program runs as ``rl.isolated`` runs a reward program (:mod:`pi_embodied_services.rl.sandbox`): a child builds
the environment, enters the sandbox (rlimits, on a root Linux server the sandbox uid for good, no new process),
and only then reads the program and rides. Where no uid of its own can be given the job is refused (exit 3) unless
the operator waived isolation (``PI_EMBODIED_CODE_ALLOW_UNISOLATED``); the account says which it was. The sandbox
does not cut the network, and the account says so.

This process never loads the program. The child leaves the action it sent the environment's way at every tick;
this process replays them on an environment of its own under the same seeds, through the same checks and limits,
and the returns, lengths, success flags and limit counts of the account are the replay's. A replay whose
observations differ from the ones the child saw is refused: the environment is not deterministic under its seed,
or the program reached into it. What only the child can know is marked as the sandbox's: which ticks were late,
and how long ``step`` took.

``<dir>`` gets ``controller.py`` (the program), ``actions.npz`` (per episode the actions that ran, ``episode_<i>``,
and where each came from, ``source_<i>``: 0 an answer in time, 1 the previous action held, 2 a late answer),
the limits file when there was one, and ``controller.json``, the account. ``<dir>`` must not already hold a
``controller.json``. A job whose rides could leave more than it reads back of the child (the actions, or the
per-episode summary) is refused before anything rides. The last line printed is its path. Exit 3 when the host cannot isolate the program (nothing
of it ran), 1 on any other refusal or failure.
"""

from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import io
import json
import math
import signal
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from pi_embodied_services.components.limits import MODES as LIMIT_MODES
from pi_embodied_services.components.limits import Limits, load_limits
from pi_embodied_services.rl import sandbox
from pi_embodied_services.rl.reward import RewardError, check_function
from pi_embodied_services.rl.sandbox import IsolationError, SandboxError

#: The parameter ``step`` and ``reset`` take.
SIGNATURE = ("obs",)
#: What becomes of an answer that missed its deadline: it runs on the next free tick, or not at all.
LATE_MODES = ("apply", "drop")
#: Where a tick's action came from (``source_<i>`` in ``actions.npz``).
FRESH, HELD, LATE = 0, 1, 2
#: How a ride ends. The last three carry a reason.
ENDS = ("terminated", "truncated", "max_steps", "error", "action", "limits")
#: The ends on the program's side: each is told with its reason, and the environment's own ends with none.
WITH_REASON = ("error", "action", "limits")
#: The info keys that carry the environment's own success flag (the planning job reads the same).
SUCCESS_KEYS = ("is_success", "success")
#: Wall-clock limit of the riding child, in seconds (--timeout).
DEFAULT_TIMEOUT_S = 600.0
#: What is read back of the child's files, and so the most ticks and episodes a job rides (``ride_bytes``,
#: ``summary_bytes``: a job that could leave more is refused before it rides).
RIDE_BYTES = 32 << 20
SUMMARY_BYTES = 8 << 20
#: How much of a reason is kept.
REASON_CHARS = 500
#: What one array costs in ``ride.npz`` beside its numbers, at most: the zip's two headers with the array's name
#: and the format's own header.
NPZ_ARRAY_BYTES = 512
#: The longest one episode's entry of ``ride.json`` gets: a reason of full length in which every character is
#: written as two escapes, counts of 19 digits and times of a double's longest form, with its separator.
EPISODE_SUMMARY_BYTES = 2 + len(
    json.dumps(
        {
            "ended": max(ENDS, key=len),
            "reason": "\U0010ffff" * (REASON_CHARS + 3),
            "digest": "f" * 64,
            "overruns": 2**63 - 1,
            "dropped": 2**63 - 1,
            "calls": 2**63 - 1,
            "step_seconds": -sys.float_info.max,
            "max_step_seconds": -sys.float_info.max,
        }
    )
)
#: The largest seed a reader of ``controller.json`` keeps exactly: JSON numbers are doubles there.
MAX_SEED = 2**53 - 1
#: A deadline is missed only past float noise: a ``step`` that took exactly the period is in time.
PERIOD_TOL = 1e-9


class ControllerError(ValueError):
    """A controller program that cannot be used."""


@dataclass(frozen=True)
class Program:
    """A loaded controller program: ``step(obs)`` and, when it defines one, ``reset(obs)``."""

    step: Callable[[Any], Any]
    reset: Callable[[Any], Any] | None = None


def check_program(source: str) -> bool:
    """Raise ControllerError unless ``source`` is a controller program (the module doc's contract); whether it
    defines ``reset``."""
    try:
        check_function(source, "step", SIGNATURE, "controller program")
        resets = [
            n
            for n in ast.parse(source).body
            if isinstance(n, ast.FunctionDef) and n.name == "reset"
        ]
        if resets:
            check_function(source, "reset", SIGNATURE, "controller program")
    except RewardError as e:
        raise ControllerError(str(e)) from None
    return bool(resets)


def load_program(source: str) -> Program:
    """The checked program's functions. The text runs here with this process's rights: the job calls this in the
    sandboxed child only."""
    has_reset = check_program(source)
    scope: dict = {"__name__": "controller_program"}
    exec(compile(source, "<controller program>", "exec"), scope)  # noqa: S102 (in the sandboxed child only)
    return Program(scope["step"], scope["reset"] if has_reset else None)


def deadlines_missed(elapsed: float, period: float) -> int:
    """How many tick deadlines an answer that took ``elapsed`` seconds missed (0: it was in time)."""
    if not elapsed > period * (1 + PERIOD_TOL):
        return 0
    return max(1, math.ceil(elapsed / period - PERIOD_TOL) - 1)


def _raised(e: BaseException) -> str:
    """What the program raised, in a line. Its message is the program's own code to run (``__str__``), so one
    that fails in turn, whatever it raises, is left out; so is an empty one."""
    try:
        said = str(e)
    except BaseException:  # noqa: BLE001
        said = ""
    return f"{type(e).__name__}: {said}" if said.strip() else type(e).__name__


def _reason(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= REASON_CHARS else text[:REASON_CHARS] + "..."


def end_error(ended: Any, reason: Any, limits_mode: str | None) -> str | None:
    """What is wrong with how a ride is said to have ended, or None. ``limits_mode`` is the mode of the job's
    limits, None without a limits file.

    The one statement of these rules on this side: what the child tells is held to it as it is read, and the
    account once more before it is written. ``endError`` in the extension's ``src/infra/controller.ts`` states
    the same for the reader, and both are run on the cases of ``test/fixtures/controller-ends.json`` there, so
    the job writes no account its own reader refuses."""
    if ended not in ENDS:
        return f"the end is not one of {', '.join(ENDS)}"
    if reason is not None and not (isinstance(reason, str) and reason):
        return "the reason is neither null nor text"
    if (ended in WITH_REASON) == (reason is None):
        return f"the reason does not go with the end {ended}"
    if ended == "limits" and limits_mode != "refuse":
        return "the end is limits without limits that refuse"
    return None


def ride_bytes(episodes: int, max_steps: int, size: int) -> int:
    """The most ``ride.npz`` can hold for a job: per episode the actions (float64) and the sources (int8) of
    ``max_steps`` ticks, each array with its headers."""
    return episodes * (max_steps * (size * 8 + 1) + 2 * NPZ_ARRAY_BYTES)


def summary_bytes(episodes: int) -> int:
    """The most ``ride.json`` can hold for a job, were every episode's entry the longest there is."""
    return 2 + episodes * EPISODE_SUMMARY_BYTES


def _digest_into(h: Any, value: Any) -> None:
    """Feed one observation to ``h``: a mapping by sorted key, a sequence in order, anything else as an array
    with its type and shape, so two observations hash alike only when they are alike."""
    if isinstance(value, Mapping):
        for key in sorted(value, key=str):
            h.update(f"k:{key};".encode())
            _digest_into(h, value[key])
    elif isinstance(value, (list, tuple)):
        h.update(f"l:{len(value)};".encode())
        for part in value:
            _digest_into(h, part)
    else:
        a = np.ascontiguousarray(_bridge().numpy_of(value))
        if a.dtype.kind == "O":
            h.update(f"o:{a!r};".encode())
        else:
            h.update(f"a:{a.dtype.str}:{a.shape};".encode())
            h.update(a.tobytes())


def _bridge() -> Any:
    # The gym bridge's server module (its space checks and both gym APIs), imported when a ride starts: it pulls
    # in the RPC stack, which a caller that only checks a program does not need.
    from pi_embodied_services.robots.gym_bridge import env_server

    return env_server


@dataclass
class Episode:
    """One episode on the environment's side: every action goes through the space's check and the limits, the
    environment steps, and what happened is kept (the actions as checked and as they ran, their sources, the
    return, how it ended) with a digest of everything the environment returned."""

    env: Any
    space: dict
    limits: Limits | None
    seed: int
    max_steps: int
    obs: Any = None
    info: dict = field(default_factory=dict)
    commanded: list = field(default_factory=list)
    actions: list = field(default_factory=list)
    sources: list = field(default_factory=list)
    total: float = 0.0
    clamped: int = 0
    refused: int = 0
    ended: str | None = None
    reason: str | None = None
    #: The answers are a program's own objects (a ride, not its replay): reading one runs the program's code.
    theirs: bool = False

    def __post_init__(self) -> None:
        self._seen = hashlib.sha256()
        self._prev: np.ndarray | None = None
        self.obs, self.info = _bridge().reset_env(self.env, self.seed)
        _digest_into(self._seen, self.obs)

    @property
    def ticks(self) -> int:
        return len(self.actions)

    @property
    def previous(self) -> np.ndarray | None:
        """The last action the environment ran (flat), or None before the first."""
        return self._prev

    @property
    def digest(self) -> str:
        return self._seen.hexdigest()

    def end(self, how: str, why: str | None = None) -> None:
        self.ended, self.reason = how, None if why is None else _reason(why)

    def apply(self, answer: Any, source: int) -> bool:
        """Run ``answer`` on the environment for one tick; False once the ride has ended (by this tick, or
        because the answer was refused and nothing stepped)."""
        bridge = _bridge()
        try:
            action = bridge.check_action(self.space, answer)
        except ValueError as e:
            self.end("action", str(e))
            return False
        except BaseException as e:  # noqa: BLE001
            # An answer is the program's object: one that fails as it is read (its own ``__array__``) is no action,
            # whatever it raises. A replay reads arrays of this process's own, where anything that is no plain
            # error is not a program's doing (the operator's Ctrl-C) and goes on up.
            if not (self.theirs or isinstance(e, Exception)):
                raise
            self.end(
                "action", f"the answer could not be read as an action ({_raised(e)})"
            )
            return False
        commanded = np.array(action, dtype=np.float64).reshape(-1)
        if self.limits is not None:
            d = self.limits.check_action(action, self._prev)
            if d.verdict == "refused":
                self.refused += 1
                self.end("limits", d.reason)
                return False
            if d.verdict == "clamped":
                self.clamped += 1
                action = d.command
        # Copied before it steps: an environment may change the array it was given in place, and the next
        # change is measured from what was sent (the gym bridge's rule).
        sent = np.array(action, dtype=np.float64).reshape(-1)
        obs, reward, terminated, truncated, info = bridge.step_env(self.env, action)
        self.commanded.append(commanded)
        self.actions.append(sent)
        self.sources.append(source)
        self._prev = sent
        self.obs, self.info = obs, info
        r = bridge.as_float(reward)
        if r is not None:
            self.total += r
        _digest_into(self._seen, obs)
        self._seen.update(f"r:{r!r}:{terminated}:{truncated};".encode())
        if terminated:
            self.end("terminated")
        elif truncated:
            self.end("truncated")
        elif self.ticks >= self.max_steps:
            self.end("max_steps")
        return self.ended is None

    def success(self) -> bool | None:
        """The environment's own flag in the last info, or None when it names none."""
        for key in SUCCESS_KEYS:
            if key in self.info:
                return _bridge().truthy(self.info[key])
        return None


@dataclass
class Timing:
    """What only the process that called the program knows of a ride."""

    overruns: int = 0
    dropped: int = 0
    calls: int = 0
    step_seconds: float = 0.0
    max_step_seconds: float = 0.0


def ride(
    env: Any,
    space: dict,
    program: Program,
    *,
    seed: int,
    period: float,
    max_steps: int,
    late: str = "apply",
    limits: Limits | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[Episode, Timing]:
    """One episode of ``program`` on ``env`` at one tick per ``period`` seconds (the module doc's rules).
    ``clock`` times ``step``; a test injects one and rides late without sleeping.

    Everything the program raises is taken as its ride's end, a ``KeyboardInterrupt`` too: the job calls this
    in the child only, where a signal ends the process and raises nothing (``_child``). A caller that rides in
    a process the operator can interrupt gives up that interrupt for the time the program's code runs."""
    if late not in LATE_MODES:
        raise ValueError(f"late must be one of {', '.join(LATE_MODES)}, not {late!r}")
    if not (math.isfinite(period) and period > 0):
        raise ValueError(f"the control period must be > 0 s, not {period}")
    if max_steps < 1:
        raise ValueError(f"max_steps must be >= 1, not {max_steps}")
    ep = Episode(env, space, limits, seed, max_steps, theirs=True)
    timing = Timing()
    first: Any = None
    # BaseException: whatever the program raises (SystemExit, KeyboardInterrupt, GeneratorExit, a class of its
    # own) must end its ride, not the process that rides it and with it the episodes still to come.
    if program.reset is not None:
        try:
            first = program.reset(copy.deepcopy(ep.obs))
        except BaseException as e:  # noqa: BLE001 (whatever the program raises is its ride's reason)
            ep.end("error", f"reset: {_raised(e)}")
    while ep.ended is None:
        started = clock()
        try:
            answer = program.step(copy.deepcopy(ep.obs))
        except BaseException as e:  # noqa: BLE001
            ep.end("error", _raised(e))
            break
        elapsed = clock() - started
        timing.calls += 1
        timing.step_seconds += elapsed
        timing.max_step_seconds = max(timing.max_step_seconds, elapsed)
        missed = deadlines_missed(elapsed, period)
        if missed == 0:
            ep.apply(answer, FRESH)
            continue
        timing.overruns += 1
        held = ep.previous if ep.previous is not None else first
        if held is None:
            # Nothing to hold in its place: the answer runs on its own tick, late.
            ep.apply(answer, LATE)
            continue
        for _ in range(missed):
            # The action last run, which the limits may have changed on its way: held as it ran.
            if not ep.apply(ep.previous if ep.previous is not None else first, HELD):
                break
        if ep.ended is None:
            if late == "apply":
                ep.apply(answer, LATE)
            else:
                timing.dropped += 1
    return ep, timing


def replay(
    env: Any,
    space: dict,
    commanded: np.ndarray,
    sources: np.ndarray,
    *,
    seed: int,
    max_steps: int,
    limits: Limits | None = None,
) -> Episode:
    """The episode that ``commanded`` (one checked action per tick, before the limits) gives on ``env``: the ride
    again without its program, through the same checks and limits."""
    ep = Episode(env, space, limits, seed, max_steps)
    for action, source in zip(commanded, sources):
        if ep.ended is not None or not ep.apply(action, int(source)):
            break
    return ep


# ---------------------------------------------------------------------------
# The child


def _limits_of(setup: dict) -> Limits | None:
    given = setup["limits"]
    return None if given is None else Limits(given["bounds"], mode=given["mode"])


def _child() -> None:
    """Entry of the riding child (``sandbox.run_child``)."""
    setup = sandbox.setup_of()
    bridge = _bridge()
    # The environment is built, and everything a ride needs imported, while the interpreter is still readable
    # (a root server's under /root may not be once the uid is dropped).
    env = bridge.make_env(setup["env"], setup["kwargs"], setup["imports"], False)
    space = bridge.space_info(env.action_space)
    limits = _limits_of(setup)
    # A signal sent to this process ends it, as the system has it, and is never raised inside the program: from
    # here on a KeyboardInterrupt can only be one the program raised itself, and ``ride`` takes it as such.
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    sandbox.enter(setup)
    program = load_program(Path("controller.py").read_text(encoding="utf-8"))
    arrays, episodes = {}, []
    try:
        for e in range(setup["episodes"]):
            ep, timing = ride(
                env,
                space,
                program,
                seed=setup["seed"] + e,
                period=setup["period"],
                max_steps=setup["max_steps"],
                late=setup["late"],
                limits=limits,
            )
            arrays[f"commanded_{e}"] = np.asarray(ep.commanded, np.float64).reshape(
                ep.ticks, space["size"]
            )
            arrays[f"source_{e}"] = np.asarray(ep.sources, np.int8)
            episodes.append(
                {
                    "ended": ep.ended,
                    "reason": ep.reason,
                    "digest": ep.digest,
                    "overruns": timing.overruns,
                    "dropped": timing.dropped,
                    "calls": timing.calls,
                    "step_seconds": timing.step_seconds,
                    "max_step_seconds": timing.max_step_seconds,
                }
            )
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001, S110 (a scene that does not close must not hide the ride)
            pass
    np.savez("ride.npz", **arrays)
    Path("ride.json").write_text(json.dumps(episodes), encoding="utf-8")


# ---------------------------------------------------------------------------
# Reading the child's files back


def read_ride(
    work: Path,
    episodes: int,
    size: int,
    max_steps: int,
    late: str = "apply",
    limits_mode: str | None = None,
) -> list[dict]:
    """What the child left, per episode: its summary with ``commanded`` (float [ticks, size], finite) and
    ``sources`` (one of 0, 1, 2 per tick). SandboxError when a file is not what a ride under the ``late`` rule
    and limits of ``limits_mode`` (None without a limits file) leaves: the account is written from it, and must
    be one its reader takes."""
    data = sandbox.read_file(work / "ride.npz", RIDE_BYTES, "ride")
    text = sandbox.read_file(work / "ride.json", SUMMARY_BYTES, "ride summary")
    try:
        summary = json.loads(text.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        raise SandboxError("the ride summary is not JSON") from None
    if not isinstance(summary, list) or len(summary) != episodes:
        raise SandboxError(f"the ride summary is not a list of {episodes} episodes")
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as npz:
            arrays = {k: np.asarray(npz[k]) for k in npz.files}
    except Exception as e:  # noqa: BLE001 (any unreadable file is the same refusal)
        raise SandboxError(
            f"the ride file is not readable as arrays: {type(e).__name__}"
        ) from None
    want = sorted(f"{k}_{e}" for e in range(episodes) for k in ("commanded", "source"))
    if sorted(arrays) != want:
        raise SandboxError(f"the ride has arrays {sorted(arrays)}, not {want}")
    out = []
    for e, s in enumerate(summary):
        commanded, sources = arrays[f"commanded_{e}"], arrays[f"source_{e}"]
        if (
            commanded.dtype.kind != "f"
            or commanded.ndim != 2
            or commanded.shape[1] != size
            or commanded.shape[0] > max_steps
            or not np.all(np.isfinite(commanded))
        ):
            raise SandboxError(
                f"episode {e}'s actions are {commanded.dtype}{list(commanded.shape)}, not finite "
                f"float[<= {max_steps}, {size}]"
            )
        if (
            sources.dtype.kind != "i"
            or sources.shape != (commanded.shape[0],)
            or not np.all(np.isin(sources, (FRESH, HELD, LATE)))
        ):
            raise SandboxError(f"episode {e}'s sources are not one of 0, 1, 2 per tick")
        if not isinstance(s, dict) or s.get("ended") not in ENDS:
            raise SandboxError(f"episode {e} does not say how it ended")
        why = s.get("reason")
        if why is not None and not isinstance(why, str):
            raise SandboxError(f"episode {e}'s reason is not text")
        why = None if why is None else _reason(why)
        wrong = end_error(s["ended"], why, limits_mode)
        if wrong:
            raise SandboxError(f"episode {e}: {wrong}")
        if not isinstance(s.get("digest"), str):
            raise SandboxError(f"episode {e} has no digest of what it observed")
        one = {
            "ended": s["ended"],
            "reason": why,
            "digest": s["digest"],
            "commanded": commanded.astype(np.float64),
            "sources": sources.astype(np.int8),
        }
        for key in ("overruns", "dropped", "calls"):
            v = s.get(key)
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise SandboxError(f"episode {e}'s {key} is not a count")
            one[key] = v
        for key in ("step_seconds", "max_step_seconds"):
            v = s.get(key)
            if (
                isinstance(v, bool)
                or not isinstance(v, (int, float))
                or not math.isfinite(v)
                or v < 0
            ):
                raise SandboxError(f"episode {e}'s {key} is not a time")
            one[key] = float(v)
        # What the child counted agrees with its ticks: a tick that ran no answer in time follows a call that
        # overran, and a dropped answer is such a call's, under ``drop`` alone, where the only late answer
        # that runs is an episode's first (it had nothing to hold).
        if (
            one["overruns"] > one["calls"]
            or one["dropped"] > one["overruns"]
            or (one["overruns"] == 0 and bool(np.any(sources != FRESH)))
            or (late != "drop" and one["dropped"] > 0)
            or (late == "drop" and bool(np.any(sources[1:] == LATE)))
        ):
            raise SandboxError(f"episode {e}'s late ticks and its counts do not agree")
        out.append(one)
    return out


def check_replay(e: int, told: dict, ep: Episode) -> None:
    """SandboxError unless the replay ``ep`` is the ride the child told of: as many ticks, the same end where
    the environment decided it, and the same observations."""
    ticks = len(told["commanded"])
    by_env = told["ended"] in ("terminated", "truncated", "max_steps")
    same_end = ep.ended == told["ended"] if by_env else ep.ended is None
    if ep.ticks != ticks or not same_end or ep.digest != told["digest"]:
        raise SandboxError(
            f"episode {e} did not replay outside the sandbox (the child rode {ticks} ticks to "
            f"{told['ended']!r}; the replay went {ep.ticks} ticks to {ep.ended!r}, and its observations "
            f"{'are the same' if ep.digest == told['digest'] else 'differ'}): the environment is not "
            "deterministic under its seed, or the program reached into it"
        )


# ---------------------------------------------------------------------------
# The job


def composition(body: dict) -> dict:
    """What ran, from an account's own fields, in the terms an ``eval_report``'s composition uses.

    The controller program is left out, so two programs ridden alike have one composition and can be compared;
    ``exec/safety`` is among the modules only when a limits file held the actions."""
    limits = body["limits"]
    return {
        "robot": f"gym:{body['env']}",
        "planner": "controller",
        "params": {
            "hz": body["control"]["hz"],
            "late": body["control"]["late"],
            "max_steps": body["max_steps"],
            "seed": body["seed"],
            "kwargs": body["kwargs"],
            "imports": body["imports"],
            "gym": body["gym"],
            "eval_episodes": body["evaluation"]["episodes"],
            "judge": None if body["success_from"] is None else "env",
            "limits": None if limits is None else limits["sha256"],
            "limits_mode": None if limits is None else limits["mode"],
        },
        "modules": sorted(
            ["act/controller"] + ([] if limits is None else ["exec/safety"])
        ),
    }


def _kwargs(text: str) -> dict:
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError as e:
        raise ValueError(f"--kwargs is not JSON: {e}") from None
    if not isinstance(value, dict):
        raise ValueError("--kwargs must be a JSON object")
    return value


def _make(spec: str, kwargs: dict, imports: list[str]) -> Any:
    """The environment, as the gym bridge makes one (no frames are asked of it). What its package raises for an
    id it does not know is the operator's to read, like any other refusal, not a traceback."""
    try:
        return _bridge().make_env(spec, kwargs, imports, False)
    except (ValueError, ImportError, RuntimeError, OSError):
        raise
    except Exception as e:  # noqa: BLE001 (gymnasium's own error classes, a callable's)
        raise ValueError(f"--env {spec}: {type(e).__name__}: {e}") from None


def run(args) -> dict:
    out = Path(args.out)
    if (out / "controller.json").exists():
        raise ValueError(
            f"{out / 'controller.json'} already exists: a controller job never overwrites another's"
        )
    if not (math.isfinite(args.hz) and args.hz > 0):
        raise ValueError(f"--hz must be > 0, not {args.hz}")
    if args.late not in LATE_MODES:
        raise ValueError(
            f"--late must be one of {', '.join(LATE_MODES)}, not {args.late!r}"
        )
    if args.episodes < 1:
        raise ValueError(f"--episodes must be >= 1, not {args.episodes}")
    if not 0 <= args.seed <= MAX_SEED:
        raise ValueError(
            f"--seed must be from 0 to {MAX_SEED}, not {args.seed}: a reader of the record keeps no "
            "larger number exactly"
        )
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError(f"--max-steps must be >= 1, not {args.max_steps}")
    if not args.timeout > 0:
        raise ValueError(f"--timeout must be > 0, not {args.timeout}")
    if args.limits is None and args.limits_mode is not None:
        raise ValueError("--limits-mode needs --limits FILE")
    kwargs = _kwargs(args.kwargs)
    source = sandbox.program(args.controller, "controller program")
    has_reset = check_program(source)
    limits = None
    if args.limits is not None:
        limits = load_limits(args.limits, mode=args.limits_mode or "refuse")
        limits_bytes = Path(args.limits).expanduser().read_bytes()
        # The copy kept beside the account must be the file the bounds were read from.
        if hashlib.sha256(limits_bytes).hexdigest() != limits.source["sha256"]:
            raise ValueError(f"{args.limits} changed while it was read")
    where = sandbox.isolation()
    bridge = _bridge()
    period = 1.0 / args.hz
    env = _make(args.env, kwargs, args.imports)
    try:
        space = bridge.space_info(env.action_space)
        if limits is not None:
            bridge.check_limits(limits, space)
        spec = getattr(env, "spec", None)
        limit = getattr(spec, "max_episode_steps", None) if spec else None
        max_steps = args.max_steps if args.max_steps is not None else limit
        if not isinstance(max_steps, (int, np.integer)):
            raise ValueError(
                f"{args.env} names no step limit of its own: give --max-steps"
            )
        max_steps = int(max_steps)
        # Both files the child leaves are bounded here, before anything rides: one found too large afterwards
        # would cost the whole ride and leave no account.
        if ride_bytes(args.episodes, max_steps, space["size"]) > RIDE_BYTES:
            raise ValueError(
                f"{args.episodes} episodes of up to {max_steps} ticks are more than a job reads back "
                f"({RIDE_BYTES} bytes): ride fewer"
            )
        if summary_bytes(args.episodes) > SUMMARY_BYTES:
            raise ValueError(
                f"the summary of {args.episodes} episodes can be more than a job reads back ({SUMMARY_BYTES} "
                f"bytes, up to {EPISODE_SUMMARY_BYTES} an episode): ride fewer"
            )
        setup = {
            "env": args.env,
            "kwargs": kwargs,
            "imports": list(args.imports),
            "episodes": args.episodes,
            "seed": args.seed,
            "period": period,
            "max_steps": max_steps,
            "late": args.late,
            "limits": None
            if limits is None
            else {
                "mode": limits.mode,
                "bounds": {k: v for k, v in limits.to_dict().items() if k != "mode"},
            },
        }
        with sandbox.run_child(
            "pi_embodied_services.utils.controller_exec:_child",
            setup,
            {"controller.py": source},
            where,
            args.timeout,
            "the ride",
        ) as (work, seconds):
            told = read_ride(
                work,
                args.episodes,
                space["size"],
                max_steps,
                args.late,
                None if limits is None else limits.mode,
            )
        # The ride again, here: what the account says of returns, ends and limits is this environment's.
        started = time.perf_counter()
        rides = []
        for e, t in enumerate(told):
            ep = replay(
                env,
                space,
                t["commanded"],
                t["sources"],
                seed=args.seed + e,
                max_steps=max_steps,
                limits=limits,
            )
            check_replay(e, t, ep)
            if ep.ended is None:
                # Ended on the program's side (it raised, or its answer was refused before anything stepped):
                # nothing of that is in the actions, so how and why are the child's to tell.
                ep.end(t["ended"], t["reason"])
                ep.refused += t["ended"] == "limits"
            # The account is written from these two: held to the rules its reader holds it to, here too.
            wrong = end_error(
                ep.ended, ep.reason, None if limits is None else limits.mode
            )
            if wrong:
                raise SandboxError(f"episode {e}: {wrong}")
            rides.append(ep)
        replay_seconds = time.perf_counter() - started
        observation = str(getattr(env, "observation_space", None))
    finally:
        env.close()
    out.mkdir(parents=True, exist_ok=True)
    taken = {}
    for e, ep in enumerate(rides):
        taken[f"episode_{e}"] = np.asarray(ep.actions, np.float64).reshape(
            ep.ticks, space["size"]
        )
        taken[f"source_{e}"] = np.asarray(ep.sources, np.int8)
    np.savez(out / "actions.npz", **taken)
    (out / "controller.py").write_text(source, encoding="utf-8")
    limits_file = None
    if limits is not None:
        # Under its own suffix: the filter reads a file as JSON or YAML by its name.
        limits_file = "limits" + (Path(args.limits).suffix.lower() or ".yaml")
        (out / limits_file).write_bytes(limits_bytes)
    flags = [ep.success() for ep in rides]
    judged = [f for f in flags if f is not None]
    returns = [float(ep.total) for ep in rides]
    lengths = [ep.ticks for ep in rides]
    held = [ep.sources.count(HELD) for ep in rides]
    late = [ep.ticks - ep.sources.count(FRESH) for ep in rides]
    calls = sum(t["calls"] for t in told)
    body = {
        "env": args.env,
        "kwargs": kwargs,
        "imports": list(args.imports),
        "gym": bridge.gym_version(),
        "spaces": {"observation": observation, "action": space},
        "controller": {
            "file": "controller.py",
            "sha256": hashlib.sha256(source.encode("utf-8")).hexdigest(),
            "reset": has_reset,
        },
        "control": {"hz": args.hz, "period_s": period, "late": args.late},
        "limits": None
        if limits is None
        else {
            "file": limits_file,
            "sha256": hashlib.sha256(limits_bytes).hexdigest(),
            "mode": limits.mode,
            "bounds": {k: v for k, v in limits.to_dict().items() if k != "mode"},
        },
        "seed": args.seed,
        "max_steps": max_steps,
        "evaluation": {
            "episodes": args.episodes,
            "mean_task_return": float(np.mean(returns)),
            "min_task_return": float(np.min(returns)),
            "mean_length": float(np.mean(lengths)),
            "success_rate": sum(judged) / len(judged)
            if len(judged) == args.episodes
            else None,
            "task_returns": returns,
            "lengths": lengths,
            "successes": flags,
        },
        # Who said an episode succeeded: the environment's ``info``, or nobody.
        "success_from": "info" if judged else None,
        # Per episode, in seed order. ``late_ticks`` ran no answer in time: ``held_ticks`` the previous action,
        # the rest a late answer. ``overruns`` counts the calls of ``step`` that took longer than the period.
        "rides": {
            "ended": [ep.ended for ep in rides],
            "reasons": [ep.reason for ep in rides],
            "late_ticks": late,
            "held_ticks": held,
            "overruns": [t["overruns"] for t in told],
            "dropped": [t["dropped"] for t in told],
            "clamped": [ep.clamped for ep in rides],
            "refused": [ep.refused for ep in rides],
        },
        "totals": {
            "ticks": sum(lengths),
            "late_ticks": sum(late),
            "held_ticks": sum(held),
            "clamped": sum(ep.clamped for ep in rides),
            "refused": sum(ep.refused for ep in rides),
        },
        "isolation": {
            **where,
            # The sandbox leaves the network as it is: a host that must keep the program off it runs the job
            # in a container.
            "network": "open",
            "ride": "sandbox",
            "evaluation": "replayed outside the sandbox",
            "timing": "sandbox",
            "seconds": round(seconds, 3),
        },
        "timing": {
            "seconds": round(seconds, 3),
            "replay_seconds": round(replay_seconds, 3),
            "step_calls": calls,
            "mean_step_seconds": sum(t["step_seconds"] for t in told) / calls
            if calls
            else None,
            "max_step_seconds": max(t["max_step_seconds"] for t in told),
        },
        "actions": {
            "file": "actions.npz",
            "sha256": hashlib.sha256((out / "actions.npz").read_bytes()).hexdigest(),
        },
    }
    body["composition"] = composition(body)
    (out / "controller.json").write_text(
        json.dumps(body, indent=2) + "\n", encoding="utf-8"
    )
    return body


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--env", required=True)
    ap.add_argument("--controller", required=True)
    ap.add_argument("--hz", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--late", default="apply")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--max-steps", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--kwargs", default="{}")
    ap.add_argument("--limits")
    ap.add_argument("--limits-mode", choices=LIMIT_MODES)
    ap.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S)
    ap.add_argument("--import", dest="imports", action="append", default=[])
    args = ap.parse_args(argv)
    try:
        run(args)
    except IsolationError as e:
        print(f"controller_exec: {e}", file=sys.stderr)
        return sandbox.EXIT_NOT_ISOLATED
    except (ValueError, OSError, ImportError, RuntimeError) as e:
        # RuntimeError: SandboxError, and the bridge's refusal of a registered id without a gym package.
        print(f"controller_exec: {e}", file=sys.stderr)
        return 1
    print(Path(args.out) / "controller.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
