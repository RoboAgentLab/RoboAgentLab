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

"""AgenDexGrasp behind the gym bridge (adapters/agendexgrasp.py): the environment over a stand-in trial, and the seam
over a stand-in clone and a stand-in MuJoCo. The real clone and the real MuJoCo are not needed here."""

from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from pi_embodied_services.robots.gym_bridge import env_server as gb
from pi_embodied_services.robots.gym_bridge.adapters import agendexgrasp as ag

EMBODIED = Path(__file__).resolve().parents[2] / "packages" / "embodied"
PINNED = ag.COMMIT + "0" * 32
OTHER = "1" * 40
NAMES = ("zero", "low", "high")
# What each stand-in program does: (feasible, consecutive, peak lift, final lift, held).
RESULTS = {
    0: (True, 0, 0.01, 0.0, False),
    1: (False, 0, 0.0, 0.0, False),
    2: (True, 200, 0.16, 0.15, True),
}


class StubTrial:
    """A trial whose programs give fixed outcomes; it keeps what it was asked."""

    programs = NAMES
    needed = 121
    lift_m = 0.1

    def __init__(self, results=RESULTS):
        self.results, self.loaded, self.tried, self.closed = results, [], [], False

    def load(self, index):
        self.loaded.append(index)
        return {"size_m": [0.08, 0.1, 0.12], "start_m": [0.5, 0.0, 0.06]}

    def attempt(self, program):
        self.tried.append(program)
        got = self.results[program]
        if isinstance(got, dict):
            return got
        return dict(zip(ag.OUTCOME, got))

    def frame(self):
        return np.full((4, 6, 3), len(self.tried), dtype=np.uint8)

    def close(self):
        self.closed = True


# ---- the environment ----


def test_a_step_is_one_whole_attempt_with_the_program_the_action_names():
    trial = StubTrial()
    env = ag.AgenDexGraspEnv(trial, render_mode="rgb_array")
    assert env.action_space.shape == (1,) and env.action_space.high.tolist() == [2.0]
    obs, info = env.reset(seed=7)
    assert trial.loaded == [ag.INDEX + 7] and info["index"] == 20007
    assert list(obs) == [
        "object_size_m", "object_start_m", "program", "feasible", "consecutive", "peak_lift_m", "final_lift_m",
        "held", "attempts",
    ]  # fmt: skip
    assert obs["object_size_m"].tolist() == [0.08, 0.1, 0.12]
    assert obs["program"].tolist() == [-1.0] and obs["attempts"].tolist() == [0.0]
    assert info["program"] is None and info["is_success"] is False
    obs, reward, terminated, truncated, info = env.step([1.0])
    assert trial.tried == [1] and (reward, terminated, truncated) == (0.0, False, False)
    assert obs["program"].tolist() == [1.0] and obs["feasible"].tolist() == [0.0]
    assert (
        info["program"] == "low" and info["feasible"] is False and info["attempts"] == 1
    )
    assert env.render()[0, 0, 0] == 1
    obs, reward, terminated, truncated, info = env.step([2.0])
    assert (reward, terminated, truncated) == (1.0, True, False)
    assert (
        info["is_success"] is True
        and info["consecutive"] == 200
        and info["needed"] == 121
    )
    assert obs["consecutive"].tolist() == [200.0] and obs["held"].tolist() == [1.0]
    assert obs["peak_lift_m"].tolist() == [0.16] and obs["attempts"].tolist() == [2.0]
    with pytest.raises(RuntimeError, match="after the episode ended"):
        env.step([0.0])
    env.close()
    assert trial.closed
    # Without a seed the index is the bank index itself; without rendering there is no picture.
    plain = ag.AgenDexGraspEnv(StubTrial(), index=5)
    plain.reset()
    assert plain.trial.loaded == [5] and plain.render() is None


def test_an_episode_is_truncated_after_its_attempts_and_success_needs_the_whole_run():
    almost = {**RESULTS, 2: (True, 120, 0.16, 0.15, True)}
    env = ag.AgenDexGraspEnv(StubTrial(almost), attempts=2)
    env.reset(seed=0)
    assert env.spec.max_episode_steps == 2 and env.timing["attempts_per_episode"] == 2
    *_, terminated, truncated, info = env.step([2.0])
    assert (terminated, truncated, info["is_success"]) == (False, False, False)
    *_, terminated, truncated, info = env.step([0.0])
    assert (terminated, truncated, info["is_success"]) == (False, True, False)
    # The same program may be tried again: every attempt is from the same start.
    env.reset(seed=0)
    env.step([0.0])
    env.step([0.0])
    assert env.trial.tried[-2:] == [0, 0]


def test_a_broken_simulation_ends_the_episode_unsolved_with_its_reason():
    fault = {
        **dict(zip(ag.OUTCOME, RESULTS[2])),
        "fault": "the solver raised a warning",
    }
    env = ag.AgenDexGraspEnv(
        StubTrial({0: fault, 1: (True, float("nan"), 0, 0, False)})
    )
    env.reset(seed=0)
    _, reward, terminated, _, info = env.step([0.0])
    assert (reward, terminated, info["is_success"]) == (0.0, True, False)
    assert info["lost"] == "the solver raised a warning"
    env.reset(seed=0)
    obs, reward, terminated, _, info = env.step([1.0])
    assert (
        terminated
        and reward == 0.0
        and info["lost"] == "the attempt's outcome is no longer finite"
    )
    assert obs["consecutive"].tolist() == [0.0]
    # An attempt that leaves a number out is the seam's fault, and is not passed on.
    env = ag.AgenDexGraspEnv(StubTrial({0: {"feasible": True}}))
    env.reset(seed=0)
    with pytest.raises(
        ValueError, match="the attempt reports no consecutive, peak_lift_m"
    ):
        env.step([0.0])


@pytest.mark.parametrize("bad", [[3.0], [-1.0], [0.5]])
def test_an_action_that_names_no_program_is_refused_and_runs_nothing(bad):
    env = ag.AgenDexGraspEnv(StubTrial())
    env.reset(seed=0)
    with pytest.raises(ValueError, match="a whole number from 0 to 2, not"):
        env.step(bad)
    with pytest.raises(ValueError, match="the action has 2 numbers, not 1"):
        env.step([0.0, 1.0])
    with pytest.raises(ValueError, match="not finite"):
        env.step([float("nan")])
    assert env.trial.tried == []


def test_the_options_are_checked_before_anything_runs():
    for options, said in (
        ({"render_mode": "human"}, "render_mode is rgb_array or none"),
        ({"attempts": 0}, "attempts must be a whole number of at least 1"),
        ({"attempts": 2.5}, "attempts must be a whole number"),
        ({"index": -1}, "index must be a whole number of at least 0"),
        ({"index": True}, "index must be a whole number"),
    ):
        with pytest.raises(ValueError, match=said):
            ag.AgenDexGraspEnv(StubTrial(), **options)
    twice = StubTrial()
    twice.programs = ("zero", "zero")
    with pytest.raises(ValueError, match="each once"):
        ag.AgenDexGraspEnv(twice)
    short = StubTrial()
    short.load = lambda index: {"size_m": [1, 2], "start_m": [0, 0, 0]}
    with pytest.raises(ValueError, match="size_m is not three finite numbers"):
        ag.AgenDexGraspEnv(short).reset(seed=0)


def test_the_words_for_the_planner_name_the_programs_the_rule_and_the_timing():
    env = ag.AgenDexGraspEnv(
        StubTrial(), cell="Shadow.Franka.Wall.Parallel", thing="mug"
    )
    assert env.instruction == (
        "Grasp the mug with the Shadow hand and lift it 100 mm: choose a grasp program that holds it there for "
        "121 samples in a row."
    )
    assert "a whole number: 0 zero, 1 low, 2 high;" in env.action_doc
    assert "one whole attempt of 4 s of simulated time" in env.action_doc
    assert "every attempt starts from the same settled scene" in env.action_doc
    assert (
        env.timing["attempt_s"] == 4.0
        and env.timing["control_ticks_per_attempt"] == 481
    )
    assert env.timing["settle_s"] == 2.0 and env.timing["between_calls"] == "paused"
    assert env.timing == json.loads(json.dumps(env.timing))
    assert env.declared_modules == ("exec/primitive",)


def test_the_defaults_are_the_ones_the_docs_and_the_declaration_state():
    docs = (EMBODIED / "docs/modules-and-papers.md").read_text()
    assert ag.ENV in docs and f"checkout {ag.COMMIT}" in docs and ag.CELL in docs
    paper = json.loads(
        (EMBODIED / "src/infra/modules/papers/agendexgrasp.json").read_text()
    )
    assert paper["paper"]["sha"] == ag.COMMIT and paper["paper"]["repo"] in ag.REPO
    assert set(ag.MODULES) <= set(paper["compose"]["exec"])
    assert "env/gym-bridge" in paper["compose"]["env"]
    assert (ag.TICKS, ag.HZ, ag.SUBSTEPS, ag.SETTLE, ag.ATTEMPTS, ag.INDEX) == (
        481,
        120,
        4,
        960,
        4,
        20000,
    )


# ---- the clone ----


def clone_at(root: Path, head: str, **files: str) -> Path:
    """A stand-in clone under ``root`` whose .git/HEAD reads ``head``, with these files in it."""
    clone = root / ag.CLONE
    (clone / ".git").mkdir(parents=True)
    (clone / ".git" / "HEAD").write_text(head + "\n")
    for name, text in files.items():
        (clone / name).parent.mkdir(parents=True, exist_ok=True)
        (clone / name).write_text(text)
    return clone


def test_the_clone_is_found_under_the_weights_directory_at_the_pinned_commit(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("PI_EMBODIED_WEIGHTS", str(tmp_path / "w"))
    where = tmp_path / "w" / "agendexgrasp"
    with pytest.raises(
        ag.Refusal, match="AgenDexGrasp's clone is not at .*agendexgrasp: git clone"
    ) as e:
        ag.locate()
    assert f"git clone {ag.REPO} {where} && git -C {where} checkout 8f7959ca" in str(
        e.value
    )
    assert "pip install -r experiments/cross_embodiment/requirements.txt" in str(
        e.value
    )
    clone_at(tmp_path / "w", OTHER)
    with pytest.raises(ag.Refusal, match="is at commit 111111111111, not 8f7959ca"):
        ag.locate()
    assert (
        ag.locate(clone_at(tmp_path / "x", PINNED)) == tmp_path / "x" / "agendexgrasp"
    )
    # The bridge's --env refuses the same way, and binds nothing.
    monkeypatch.setattr(
        ag, "bind", lambda *a: pytest.fail("bound a clone that was refused")
    )
    with pytest.raises(RuntimeError, match="is at commit 111111111111, not 8f7959ca"):
        gb.GymBridgeFacade(env=ag.ENV)


def test_the_object_is_a_sample_of_the_clone_by_name_or_a_urdf_by_path(tmp_path):
    clone = clone_at(tmp_path, PINNED, **{"assets/sample_objects/mug.urdf": "<robot/>"})
    assert ag.object_urdf(clone, "mug") == clone / "assets/sample_objects/mug.urdf"
    own = tmp_path / "own.urdf"
    own.write_text("<robot/>")
    assert ag.object_urdf(clone, own) == own
    with pytest.raises(ag.Refusal, match="the object's URDF is not at .*box.urdf"):
        ag.object_urdf(clone, "box")
    with pytest.raises(
        ValueError, match="object is one of mug, box, cylinder .* not 'teapot'"
    ):
        ag.object_urdf(clone, "teapot")


def test_a_cell_is_checked_against_the_clones_own_tables():
    hands, mounts = {"XHand": 1, "Wuji": 1}, {"xArm7.Table.Vertical": 1}
    assert ag.split_cell(ag.CELL, hands, mounts) == ag.CELL
    for cell, said in (
        ("XHand.xArm7.Table", "cell is Hand.Arm.ArmMount.HandMount"),
        ("XHand..Table.Vertical", "cell is Hand.Arm.ArmMount.HandMount"),
        (
            "Claw.xArm7.Table.Vertical",
            "names the hand 'Claw'; the clone has Wuji, XHand",
        ),
        (
            "XHand.xArm7.Ceiling.Vertical",
            "names the arm and mounts 'xArm7.Ceiling.Vertical'; the clone has",
        ),
    ):
        with pytest.raises(ValueError, match=said):
            ag.split_cell(cell, hands, mounts)


# ---- the seam, over a stand-in clone and a stand-in MuJoCo ----

PROFILES = """
def program(profile="shared", cell=None):
    return {"dz": 0.0, "profile": profile, "cell": cell}
def candidates(base):
    return {"zero": base, "low": {**base, "dz": -0.01}, "high": {**base, "dz": 0.2}}
"""
RIGS = """
import numpy as np
PALM = {"XHand": "palm", "Wuji": "palm"}
MOUNTS = {"xArm7.Table.Vertical": {}}
BUILT = []
def build(cell):
    BUILT.append(cell)
    spec = dict.fromkeys(("base", "offsets", "axes", "limits", "tool", "cal"), 0)
    return dict(spec, home=np.array([0.3, 0.4]), cloud=np.zeros((4, 3)), extra="unused")
"""
OBJECTS = """
import numpy as np
PREPARED = []
def prepare(path, i):
    PREPARED.append((str(path), i))
    return dict(cloud=np.array([[0.0, 0.0, 0.0], [0.1, 0.2, 0.3]]), index=i)
"""
CRITERION = """
SAMPLES = 3
LIFT_M = 0.1
def consecutive(previous, height_m, touch):
    return previous + 1 if touch and height_m >= LIFT_M else 0
"""
# The stand-in's run is the real one's loop over the stand-in MuJoCo, so that the seam can be held against it.
ROLLOUT = """
import copy
import numpy as np
import mujoco as mj
from simulation.criterion import consecutive, LIFT_M
CALLS = []
class Controller:
    def __init__(self, robot, program):
        CALLS.append(("controller", sorted(robot), dict(program)))
        self.dz, self.ok = program["dz"], program["dz"] >= 0
    def step(self, t, points, environment, q):
        CALLS.append(("tick", t, points.tolist(), environment.shape, q.tolist()))
        return np.array([self.dz, 0.0, 0.0])
def world_object(local_pc, rotation, position):
    return local_pc + position
def compile_model(spec, obj, *, add_support=None):
    return mj.MjModel(obj), np.array([0, 1, 2]), 1, 2
def enable_interdigit(m, first, spec):
    m.interdigit = first
def run(spec, obj, configs, observe=None):
    robot = {k: spec[k] for k in ("base", "offsets", "axes", "limits", "home", "tool", "cal")}
    m, addr, target, first = compile_model(spec, obj)
    enable_interdigit(m, first, spec)
    initial = mj.MjData(m)
    initial.qpos[addr] = initial.ctrl[:] = np.r_[spec["home"], np.zeros(m.nu - len(spec["home"]))]
    mj.mj_step(m, initial, nstep=960)
    mj.mj_forward(m, initial)
    z0 = initial.xpos[target, 2]
    force = np.zeros(6)
    outcomes = []
    for cfg in configs:
        d = initial if len(configs) == 1 else copy.copy(initial)
        control = Controller(robot, cfg)
        count = best = 0
        for t in range(481):
            pos = d.xpos[target]
            action = control.step(t, world_object(obj["cloud"], d.xmat[target], pos), spec["cloud"], d.qpos[addr])
            held = False
            if pos[2] - z0 >= LIFT_M:
                for k, c in enumerate(d.contact):
                    u, v = m.geom_bodyid[c.geom]
                    if (u == target and v >= first) or (v == target and u >= first):
                        mj.mj_contactForce(m, d, k, force)
                        if force[0] > 1e-5:
                            held = True
                            break
            count = consecutive(count, pos[2] - z0, held)
            best = max(best, count)
            if t < 480:
                d.ctrl[:] = action
                mj.mj_step(m, d, nstep=4)
                mj.mj_forward(m, d)
        outcomes.append([best, bool(control.ok)])
    return outcomes
"""
FILES = {
    "experiments/cross_embodiment/cloud_grasp/__init__.py": "",
    "experiments/cross_embodiment/cloud_grasp/profiles.py": PROFILES,
    "experiments/cross_embodiment/simulation/rigs.py": RIGS,
    "experiments/cross_embodiment/simulation/objects.py": OBJECTS,
    "experiments/cross_embodiment/simulation/criterion.py": CRITERION,
    "experiments/cross_embodiment/simulation/rollout.py": ROLLOUT,
    "assets/sample_objects/mug.urdf": "<robot/>",
}
CLONE_MODULES = (
    "cloud_grasp", "cloud_grasp.profiles", "simulation", "simulation.rigs", "simulation.objects",
    "simulation.criterion", "simulation.rollout",
)  # fmt: skip


class StubData:
    """MuJoCo's data for one arm joint pair and one object (body 1) that rises towards the first control."""

    def __init__(self):
        self.qpos, self.qvel, self.ctrl = np.zeros(9), np.zeros(8), np.zeros(3)
        self.xpos, self.xmat = np.zeros((3, 3)), np.tile(np.eye(3).reshape(-1), (3, 1))
        self.xpos[1] = [0.5, 0.0, 0.3]
        self.contact, self.time, self.steps = [], 0.0, 0
        self.warning = SimpleNamespace(number=[0, 0])

    def __copy__(self):
        return copy.deepcopy(self)


class StubMujoco:
    """The few names of MuJoCo the seam uses. The object falls to the table while the scene settles, then follows
    the first control up at 1 mm a physics step and touches the hand (bodies 2 and up) while that control is above
    zero."""

    def __init__(self):
        self.steps: list = []
        self.rendered: list = []
        self.rest, self.speed, self.warn = 0.05, 0.0, False

    def MjModel(self, obj):
        return SimpleNamespace(
            nu=3,
            opt=SimpleNamespace(timestep=1 / 480),
            geom_bodyid=np.array([0, 1, 2]),
            geom_rgba=np.ones((3, 4)),
            vis=SimpleNamespace(
                headlight=SimpleNamespace(ambient=np.zeros(3), diffuse=np.zeros(3))
            ),
            obj=obj,
        )

    def MjData(self, model):
        return StubData()

    def MjvCamera(self):
        return SimpleNamespace(
            lookat=np.zeros(3), distance=0.0, azimuth=0.0, elevation=0.0
        )

    def mj_step(self, model, data, nstep=1):
        self.steps.append(nstep)
        data.time += nstep * model.opt.timestep
        data.steps += nstep
        if nstep == 960:
            data.xpos[1, 2] = self.rest
            data.qvel[-6:-3] = [self.speed, 0.0, 0.0]
            return
        up = float(data.ctrl[0])
        if up > 0:
            data.xpos[1, 2] = min(self.rest + up, data.xpos[1, 2] + 0.001 * nstep)
        data.contact = [SimpleNamespace(geom=np.array([1, 2]))] if up > 0 else []
        if self.warn:
            data.warning.number[1] = 1

    def mj_forward(self, model, data):
        pass

    def mj_contactForce(self, model, data, k, force):
        force[0] = 1.0

    def Renderer(self, model, height, width):
        this = self

        class Renderer:
            closed = False

            def update_scene(self, data, camera):
                this.rendered.append((data.xpos[1, 2], camera))

            def render(self):
                return np.zeros((height, width, 3), dtype=np.uint8)

            def close(self):
                self.closed = True

        return Renderer()


@pytest.fixture
def clone_modules(monkeypatch):
    """The clone's module names are bare (cloud_grasp, simulation): each test imports its own, and leaves none
    behind."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in CLONE_MODULES:
        monkeypatch.delitem(sys.modules, name, raising=False)
    yield
    for name in CLONE_MODULES:
        sys.modules.pop(name, None)


@pytest.fixture
def bound(tmp_path, clone_modules, monkeypatch):
    """The seam over the stand-in clone and the stand-in MuJoCo."""
    fake = StubMujoco()
    monkeypatch.setitem(sys.modules, "mujoco", fake)
    monkeypatch.setenv("PI_EMBODIED_WEIGHTS", str(tmp_path))
    clone = clone_at(tmp_path, PINNED, **FILES)

    def trial(render=False, cell=ag.CELL):
        return ag.bind(clone, cell, clone / "assets/sample_objects/mug.urdf", render)

    return SimpleNamespace(trial=trial, mujoco=fake, clone=clone)


def test_the_seam_reads_the_programs_the_rule_and_the_robot_from_the_clone(bound):
    trial = bound.trial()
    assert trial.programs == ("zero", "low", "high")
    assert (trial.needed, trial.lift_m) == (3, 0.1)
    assert sys.modules["simulation.rigs"].BUILT == [ag.CELL]
    facts = trial.load(20003)
    assert sys.modules["simulation.objects"].PREPARED == [(str(trial.urdf), 20003)]
    # The scene settles for the clone's 960 steps, with the arm at its home and the hand open.
    assert bound.mujoco.steps == [960]
    assert facts["size_m"].tolist() == pytest.approx([0.1, 0.2, 0.3])
    assert facts["start_m"].tolist() == pytest.approx([0.5, 0.0, 0.05])


def test_an_attempt_is_the_clones_own_loop_and_every_attempt_starts_from_the_same_scene(
    bound,
):
    trial = bound.trial()
    trial.load(20000)
    calls = sys.modules["simulation.rollout"].CALLS
    bound.mujoco.steps.clear()
    high = trial.attempt(2)
    # 481 ticks of the controller, four physics steps after each but the last.
    ticks = [c for c in calls if c[0] == "tick"]
    assert [c[1] for c in ticks] == list(range(481)) and bound.mujoco.steps == [4] * 480
    # The controller is handed what rollout.run hands it: the rig's seven entries, and the program.
    assert calls[0] == (
        "controller",
        ["axes", "base", "cal", "home", "limits", "offsets", "tool"],
        {"dz": 0.2, "profile": "shared", "cell": ag.CELL},
    )
    # Its inputs: the object's cloud at its pose, the support's cloud, the joints the model addresses.
    assert ticks[0][2] == [[0.5, 0.0, 0.05], [0.6, 0.2, 0.35]] and ticks[0][3] == (4, 3)
    assert ticks[0][4] == [0.3, 0.4, 0.0]
    # 0.1 m at 4 mm a tick is reached at tick 25; from there every sample holds, to the last.
    assert (
        high["feasible"] is True
        and high["consecutive"] == 481 - 25
        and high["held"] is True
    )
    assert high["peak_lift_m"] == pytest.approx(0.2) and high[
        "final_lift_m"
    ] == pytest.approx(0.2)
    assert "fault" not in high
    # The next attempt starts where the first did, not where it ended.
    calls.clear()
    zero = trial.attempt(0)
    assert [c for c in calls if c[0] == "tick"][0][2] == [
        [0.5, 0.0, 0.05],
        [0.6, 0.2, 0.35],
    ]
    assert zero == {
        "feasible": True,
        "consecutive": 0,
        "peak_lift_m": 0.0,
        "final_lift_m": 0.0,
        "held": False,
    }
    low = trial.attempt(1)
    assert low["feasible"] is False and low["consecutive"] == 0
    # The clone's own run gives the same for each program.
    assert [trial.reference(k) for k in range(3)] == [
        (0, True),
        (0, False),
        (456, True),
    ]
    # A program is handed to the controller as a copy: the clone's table of them is not written to.
    assert trial._configs["high"]["dz"] == 0.2


def test_the_check_runs_every_program_here_and_in_the_clone_and_refuses_a_difference(
    bound, monkeypatch
):
    env = ag.AgenDexGraspEnv(bound.trial())
    account = ag.check(env, seed=2)
    assert (
        account["index"] == 20002
        and account["needed"] == 3
        and account["same_as_clone"] is True
    )
    assert [(r["program"], r["consecutive"], r["is_success"]) for r in account["programs"]] == [
        ("zero", 0, False), ("low", 0, False), ("high", 456, True),
    ]  # fmt: skip
    assert account["successes"] == 1 and account == json.loads(json.dumps(account))
    monkeypatch.setattr(env.trial, "reference", lambda k: (7, True))
    with pytest.raises(
        ag.Refusal,
        match=r"program 0 \(zero\) gave consecutive, feasible = \(0, True\) here and",
    ):
        ag.check(env, seed=2)
    with pytest.raises(ag.Refusal, match="no reference run of the clone"):
        ag.check(ag.AgenDexGraspEnv(StubTrial()), seed=0)


def test_an_object_that_does_not_settle_refuses_the_reset_and_a_solver_warning_ends_the_episode(
    bound,
):
    trial = bound.trial()
    bound.mujoco.speed = 0.5
    with pytest.raises(
        ag.Refusal,
        match=r"the object did not settle at index 20000 \(height 0.050 m, speed 0.50",
    ):
        trial.load(20000)
    bound.mujoco.speed, bound.mujoco.rest = 0.0, -0.02
    with pytest.raises(ag.Refusal, match="did not settle"):
        trial.load(20000)
    bound.mujoco.rest = 0.05
    env = ag.AgenDexGraspEnv(trial)
    env.reset(seed=0)
    bound.mujoco.warn = True
    _, reward, terminated, _, info = env.step([2.0])
    assert (reward, terminated, info["is_success"]) == (0.0, True, False)
    assert info["lost"] == "the solver raised a warning"
    with pytest.raises(RuntimeError, match=r"attempt\(\) before load\(\)"):
        bound.trial().attempt(0)


def test_the_seams_picture_is_the_scene_as_the_last_attempt_left_it(bound):
    assert bound.trial().frame() is None
    trial = bound.trial(render=True)
    assert trial.frame() is None
    trial.load(20000)
    assert trial.frame().shape == (*ag.FRAME, 3)
    height, camera = bound.mujoco.rendered[-1]
    assert height == pytest.approx(0.05) and camera.lookat.tolist() == pytest.approx(
        [0.5, 0.0, 0.13]
    )
    trial.attempt(2)
    trial.frame()
    assert bound.mujoco.rendered[-1][0] == pytest.approx(0.25)
    # A new object is a new model: the old renderer is closed, and closing the trial closes the last.
    first = trial._renderer
    trial.load(20001)
    assert first.closed and trial._renderer is not first
    last = trial._renderer
    trial.close()
    assert last.closed and trial.frame() is None


def test_the_seam_refuses_a_clone_that_is_not_the_one_it_assumes(
    tmp_path, clone_modules, monkeypatch
):
    monkeypatch.setitem(sys.modules, "mujoco", StubMujoco())
    urdf = tmp_path / "o.urdf"
    for n, (name, old, new, said) in enumerate(
        (
            ("simulation/objects.py", "def prepare(path, i)", "def prepare(path)", r"assumes objects.prepare\(path, index\), 2 arguments; at 8f7959ca the signature is \(path\)"),
            ("simulation/rollout.py", "def step(self, t, points, environment, q)", "def step(self, t, points, q)", r"assumes Controller.step\(self, t, points, environment, q\), 5 arguments"),
            ("simulation/rollout.py", "def enable_interdigit", "def enable_fingers", "has no simulation.rollout.enable_interdigit"),
            ("simulation/criterion.py", "SAMPLES = 3", "SAMPLES = 0", "a number criterion.SAMPLES above 0; at 8f7959ca it is 0"),
            ("cloud_grasp/profiles.py", "def candidates(base)", "def variations(base)", "has no cloud_grasp.profiles.candidates"),
        )
    ):  # fmt: skip
        for module in CLONE_MODULES:
            sys.modules.pop(module, None)
        files = dict(FILES)
        key = "experiments/cross_embodiment/" + name
        assert old in files[key]
        files[key] = files[key].replace(old, new)
        clone = clone_at(tmp_path / str(n), PINNED, **files)
        with pytest.raises(ag.Refusal, match=said):
            ag.bind(clone, ag.CELL, urdf, False)
    # A cell the clone's tables do not have is refused before anything is built.
    for module in CLONE_MODULES:
        sys.modules.pop(module, None)
    clone = clone_at(tmp_path / "ok", PINNED, **FILES)
    with pytest.raises(
        ValueError, match="names the hand 'Shadow'; the clone has Wuji, XHand"
    ):
        ag.bind(clone, "Shadow.xArm7.Table.Vertical", urdf, False)
    assert sys.modules["simulation.rigs"].BUILT == []
    # Without the experiment's folder, or without MuJoCo, the refusal says what is missing.
    with pytest.raises(ag.Refusal, match="AgenDexGrasp's experiment is not at"):
        ag.clone_module(clone_at(tmp_path / "bare", PINNED), "simulation.rigs")
    monkeypatch.setitem(sys.modules, "mujoco", None)
    with pytest.raises(ag.Refusal, match="AgenDexGrasp needs MuJoCo in this Python"):
        ag.bind(clone, ag.CELL, urdf, False)


def test_a_module_of_the_clones_name_from_elsewhere_is_refused(tmp_path, clone_modules):
    clone = clone_at(tmp_path / "a", PINNED, **FILES)
    other = clone_at(tmp_path / "b", PINNED, **FILES)
    root = clone.resolve() / "experiments" / "cross_embodiment"
    assert (
        Path(ag.clone_module(clone, "simulation.criterion").__file__).parent
        == root / "simulation"
    )
    assert sys.path[0] == str(root)
    with pytest.raises(
        ag.Refusal,
        match="the module 'simulation.criterion' was imported from .*, not from AgenDexGrasp's clone at",
    ):
        ag.clone_module(other, "simulation.criterion")


# ---- the bridge and the command line ----


def test_the_bridge_serves_the_grasp_with_its_modules_its_timing_and_its_words(bound):
    kwargs = {"attempts": 3, "render_mode": "rgb_array", "object": "mug"}
    facade = gb.GymBridgeFacade(env=ag.ENV, kwargs=kwargs, seed=4)
    meta = facade.get_env_meta()
    assert (
        meta["env"]
        == "pi_embodied_services.robots.gym_bridge.adapters.agendexgrasp:make"
    )
    assert meta["modules"] == ["exec/primitive"] and meta["timing"]["attempt_s"] == 4.0
    assert meta["env_max_steps"] == 3 and meta["cameras"] == ["render"]
    assert meta["instruction"].startswith(
        "Grasp the mug with the XHand hand and lift it 100 mm"
    )
    assert meta["action_doc"].startswith(
        "1 numbers (Box [1], float32), each in [0, 2]; element 0 is a grasp program, a whole number: 0 zero, 1 low"
    )
    assert meta["state_keys"] == [
        "object_size_m", "object_start_m", "program", "feasible", "consecutive", "peak_lift_m", "final_lift_m",
        "held", "attempts",
    ]  # fmt: skip
    assert facade.render_camera("render").shape == (*ag.FRAME, 3)
    out, reward, terminated, truncated, info = facade.step([0.0])
    assert (
        out["success"] is False
        and out["success_known"] is True
        and info["program"] == "zero"
    )
    assert info["index"] == 20004
    with pytest.raises(ValueError, match=r"action\[0\] = 3 is outside \[0, 2\]"):
        facade.step([3.0])
    out, reward, terminated, *_ = facade.step([2.0])
    assert (out["success"], terminated, facade.verdict()["rule"]) == (
        True,
        True,
        "info:is_success",
    )
    facade.close()


def test_the_checks_command_line_writes_the_account_or_prints_a_refusal_alone(
    bound, tmp_path, capsys
):
    out = tmp_path / "check.json"
    assert (
        ag.main(["--out", str(out), "--seed", "1", "--kwargs", '{"attempts": 1}']) == 0
    )
    account = json.loads(out.read_text())
    assert account["index"] == 20001 and account["successes"] == 1
    assert json.loads(capsys.readouterr().out) == {
        "index": 20001,
        "successes": 1,
        "same_as_clone": True,
    }
    out.unlink()
    assert (
        ag.main(
            [
                "--out",
                str(out),
                "--kwargs",
                '{"cell": "XHand.xArm7.Table.Vertical", "object": "box"}',
            ]
        )
        == 1
    )
    said = capsys.readouterr()
    assert (
        said.err.startswith("agendexgrasp: the object's URDF is not at ")
        and said.err.count("\n") == 1
    )
    assert "Traceback" not in said.err and said.out == "" and not out.exists()


def test_the_command_line_as_a_module_prints_a_refusal_alone(tmp_path):
    """As ``python -m``, the file is ``__main__`` and the package's copy runs: the refusal of a missing clone is
    caught, with no traceback."""
    import os

    env = dict(
        os.environ, PI_EMBODIED_WEIGHTS=str(tmp_path / "weights"), HOME=str(tmp_path)
    )
    out = tmp_path / "o.json"
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "pi_embodied_services.robots.gym_bridge.adapters.agendexgrasp",
            "--out",
            str(out),
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=str(Path(__file__).parent.parent),
        timeout=120,
    )
    assert done.returncode == 1 and not out.exists()
    lines = done.stderr.strip().splitlines()
    assert len(lines) == 1 and lines[0].startswith(
        "agendexgrasp: AgenDexGrasp's clone is not at "
    )
    assert "Traceback" not in done.stderr and done.stdout == ""
