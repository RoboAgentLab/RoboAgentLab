"""The gym bridge's MSP adapter (robots/gym_bridge/adapters/msp.py) over a stand-in service: one run per episode,
the action space the run states, sensor channels in the observation, and what it refuses."""

from __future__ import annotations

import base64
import sys
import textwrap

import numpy as np
import pytest

from pi_embodied_services.robots.gym_bridge import env_server as gb
from pi_embodied_services.robots.gym_bridge.adapters import msp
from pi_embodied_services.robots.gym_bridge.adapters.clone import Refusal

SPEC = {
    "shape": [2],
    "dtype": "float64",
    "minimum": [-1.0, -1.0],
    "maximum": [1.0, 1.0],
}


class Service:
    """A stand-in MSP service: a point that moves by the action, ends after ``horizon`` steps, and has one
    8x8 camera. It keeps the protocol's own refusals (a stale step, a closed run) and a log of every call."""

    def __init__(self, spec=SPEC, horizon=3, pending=0, seeds=(0, 7), start_state=None):
        self.spec, self.horizon, self.pending = spec, horizon, pending
        self.seeds, self.start_state = seeds, start_state
        self.calls: list = []
        self.runs: dict = {}
        self.closed = False

    def call(self, tool, **a):
        self.calls.append((tool, a))
        return getattr(self, tool)(**a)

    def close(self):
        self.closed = True

    def start_run(
        self, task_id, controller, seed, profile_id=None, prepared_run_id=None
    ):
        assert controller == "agent"
        if seed not in self.seeds:
            raise Refusal("MSP start_run: native task supports only its default reset")
        run_id = f"run-{len(self.runs)}"
        self.runs[run_id] = {
            "step": 0,
            "x": np.full(2, float(seed)),
            "wait": self.pending,
            "open": True,
        }
        state = self.start_state or ("pending" if self.pending else "running")
        return {
            "run_id": run_id,
            "profile_id": profile_id or "p-v1",
            "controller": "agent",
            "state": state,
        }

    def get_run(self, run_id):
        run = self.runs[run_id]
        run["wait"] -= 1
        return {"run_id": run_id, "state": "pending" if run["wait"] > 0 else "ready"}

    def _state(self, run, reward=None):
        return {
            "step_index": run["step"],
            "time_s": 0.1 * run["step"],
            "ended": run["step"] >= self.horizon,
            "reward": reward,
            "observation": {"position": run["x"].tolist()},
            "action_spec": self.spec,
        }

    def _live(self, run_id):
        run = self.runs[run_id]
        if not run["open"]:
            raise Refusal("MSP: run_closed")
        return run

    def observe(self, run_id):
        return self._state(self._live(run_id))

    def step(self, run_id, expected_step, action):
        run = self._live(run_id)
        if expected_step != run["step"]:
            raise Refusal("MSP step: stale_step")
        assert all(type(x) is float for x in action)
        run["x"] = run["x"] + np.asarray(action)
        run["step"] += 1
        return self._state(run, reward=float(run["x"].sum()))

    def read_sensors(self, run_id, channels, expected_step):
        run = self._live(run_id)
        if expected_step != run["step"]:
            raise Refusal("MSP read_sensors: stale_step")
        image = np.full((8, 8, 3), run["step"], np.uint8)
        table = {
            "rgb/top": dict(
                shape=[8, 8, 3],
                dtype="uint8",
                encoding="base64",
                data=base64.b64encode(image.tobytes()).decode(),
            ),
            "gyro": dict(
                shape=[3],
                dtype="float64",
                encoding="json",
                data=[0.0, 1.0, float(run["step"])],
            ),
        }
        return {
            "schema": "oxs.sensor-frame/1",
            "step_index": run["step"],
            "samples": {c: table[c] for c in channels},
        }

    def close_run(self, run_id):
        self.runs[run_id]["open"] = False
        return {
            "run_id": run_id,
            "state": "closed",
            "result": {"step_index": self.runs[run_id]["step"]},
        }

    def tools(self):
        return [tool for tool, _ in self.calls]


def env(service=None, **options):
    service = service or Service()
    return msp.MspEnv(service, "point", poll_s=0, **options), service


def test_an_episode_is_one_run_stepped_to_its_end():
    e, s = env()
    assert e.action_space.shape == (2,) and e.action_space.low.tolist() == [-1, -1]
    obs, info = e.reset(seed=0)
    assert obs["position"].tolist() == [0, 0] and info == {
        "run_id": "run-0",
        "step_index": 0,
        "time_s": 0.0,
    }
    obs, reward, terminated, truncated, info = e.step([0.5, -0.25])
    assert (
        obs["position"].tolist() == [0.5, -0.25]
        and reward == 0.25
        and not terminated
        and not truncated
    )
    e.step([0, 0])
    _, _, terminated, _, info = e.step([0, 0])
    assert terminated and info["step_index"] == 3
    with pytest.raises(RuntimeError, match="after the episode ended"):
        e.step([0, 0])
    e.close()
    assert (
        e.receipt["state"] == "closed"
        and e.receipt["result"] == {"step_index": 3}
        and s.closed
    )
    assert s.tools().count("start_run") == 1 and s.tools()[-1] == "close_run"


def test_the_first_reset_keeps_the_run_and_a_later_one_starts_another():
    e, s = env()
    e.reset(seed=0)
    e.reset(seed=0)
    assert list(s.runs) == ["run-0"]
    e.step([1, 1])
    obs, info = e.reset(seed=0)
    assert (
        list(s.runs) == ["run-0", "run-1"]
        and not s.runs["run-0"]["open"]
        and info["run_id"] == "run-1"
    )
    assert obs["position"].tolist() == [0, 0]
    obs, _ = e.reset(seed=7)
    assert list(s.runs)[-1] == "run-2" and obs["position"].tolist() == [7, 7]
    obs, _ = e.reset()
    assert list(s.runs)[-1] == "run-2", "no seed: the run's own"


def test_a_seed_the_service_refuses_is_refused():
    e, s = env()
    with pytest.raises(Refusal, match="only its default reset"):
        e.reset(seed=3)
    with pytest.raises(Refusal, match="only its default reset"):
        env(seed=3)


def test_the_run_is_waited_for_and_a_run_that_ends_first_is_refused():
    e, s = env(Service(pending=3))
    assert s.tools().count("get_run") == 3 and s.tools()[-1] == "observe"
    for state in ("failed", "unknown", "succeeded"):
        s = Service(start_state=state)
        with pytest.raises(Refusal, match=f"is {state} before any action"):
            env(s)
        assert s.closed and not s.runs["run-0"]["open"], (
            "the run and the service are released"
        )
    s = Service(pending=10**9)
    with pytest.raises(Refusal, match="not ready within 0 s"):
        env(s, wait_s=0)


def test_channels_join_the_observation_at_the_same_step():
    e, s = env(channels=["rgb/top", "gyro"])
    obs, _ = e.reset(seed=0)
    assert (
        obs["rgb/top"].shape == (8, 8, 3)
        and obs["rgb/top"].dtype == np.uint8
        and obs["gyro"].tolist() == [0, 1, 0]
    )
    obs, *_ = e.step([0, 0])
    assert int(obs["rgb/top"].max()) == 1 and obs["gyro"][2] == 1
    state, images = gb.split_observation(obs)
    assert set(images) == {"rgb/top"} and set(state) == {"position", "gyro"}
    with pytest.raises(ValueError, match="repeat"):
        env(channels=["gyro", "gyro"])


def test_a_reading_that_is_not_its_stated_shape_is_refused():
    good = dict(
        shape=[2, 2],
        dtype="uint8",
        encoding="base64",
        data=base64.b64encode(bytes(4)).decode(),
    )
    assert msp.decode(good).shape == (2, 2)
    with pytest.raises(Refusal, match="3 bytes"):
        msp.decode({**good, "data": base64.b64encode(bytes(3)).decode()})
    with pytest.raises(Refusal, match="shape"):
        msp.decode(dict(shape=[3], dtype="float64", data=[1.0, 2.0]))


def test_named_actions_and_missing_bounds():
    box, names = msp.action_box(
        {"names": ["left", "right"], "lower": [-500, -500], "upper": [500, 500]}
    )
    assert (
        names == ("left", "right")
        and box.shape == (2,)
        and box.high.tolist() == [500, 500]
    )
    box, names = msp.action_box({"shape": [3]})
    assert names == () and np.all(np.isinf(box.low)) and np.all(np.isinf(box.high))
    for bad in (
        {},
        {"shape": [2, 2]},
        {"names": ["a", "a"]},
        {"names": ["a"], "shape": [2]},
        {"shape": [2], "minimum": [0]},
    ):
        with pytest.raises(Refusal):
            msp.action_box(bad)


def test_a_new_run_with_another_action_space_is_refused():
    e, s = env()
    e.step  # the bridge has read the space by now
    s.spec = {**SPEC, "maximum": [2.0, 2.0]}
    with pytest.raises(Refusal, match="another action space"):
        e.reset(seed=7)


def test_the_launcher_is_named_or_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("OXS_MSP_LAUNCHER", raising=False)
    monkeypatch.delenv("OXS_SCENE_ROOT", raising=False)
    with pytest.raises(Refusal, match="name the MSP launcher"):
        msp.launcher_command()
    with pytest.raises(Refusal, match="not a file"):
        msp.launcher_command([str(tmp_path / "absent"), "msp"])
    oxs = tmp_path / "native" / "oxs"
    oxs.parent.mkdir()
    oxs.write_text("")
    monkeypatch.setenv("OXS_SCENE_ROOT", str(tmp_path))
    assert msp.launcher_command() == [str(oxs), "msp"]
    monkeypatch.setenv("OXS_MSP_LAUNCHER", str(oxs))
    assert msp.launcher_command() == [str(oxs), "msp"]
    assert msp.launcher_command([str(oxs), "msp", "--x"]) == [str(oxs), "msp", "--x"]


def test_the_bridge_serves_a_run_over_stdio(tmp_path):
    """The whole path: a FastMCP service as a child process, the adapter, and the bridge's own env server."""
    pytest.importorskip("mcp")
    server = tmp_path / "server.py"
    server.write_text(
        textwrap.dedent(
            """
            from mcp.server.fastmcp import FastMCP
            app = FastMCP("stand-in")
            runs = {}
            def state(r):
                return dict(step_index=r["step"], time_s=0.0, ended=r["step"] >= 2, reward=float(r["x"]),
                            observation={"x": [r["x"]]},
                            action_spec=dict(shape=[1], minimum=[-1.0], maximum=[1.0]))
            @app.tool()
            async def start_run(task_id: str, controller: str = "native", seed: int = 0) -> dict:
                runs["r"] = dict(step=0, x=float(seed))
                return dict(run_id="r", profile_id="p", controller=controller, state="running")
            @app.tool()
            async def observe(run_id: str) -> dict:
                return state(runs[run_id])
            @app.tool()
            async def step(run_id: str, expected_step: int, action: list[float]) -> dict:
                r = runs[run_id]
                if expected_step != r["step"]:
                    raise ValueError("stale_step")
                r["x"] += action[0]; r["step"] += 1
                return state(r)
            @app.tool()
            async def close_run(run_id: str) -> dict:
                return dict(run_id=run_id, state="closed", result=state(runs[run_id]))
            app.run(transport="stdio")
            """
        )
    )
    srv = gb.GymBridgeFacade(
        env=msp.ENV,
        seed=0,
        success="return>=1.5",
        kwargs={
            "task": "stand-in",
            "launcher": [sys.executable, str(server)],
            "timeout_s": 60,
        },
    )
    e = srv._env
    try:
        assert srv.get_env_meta()["action_space"]["shape"] == [1]
        srv.step([1.0])
        packet, reward, terminated, truncated, _ = srv.step([0.75])
        assert reward == 1.75 and terminated and not truncated
        assert (
            packet["success"] is True
            and packet["ended"] == "terminated"
            and packet["state"]["x"] == [1.75]
        )
        with pytest.raises(Refusal, match="MSP step"):
            e._link.call("step", run_id="r", expected_step=0, action=[0.0])
    finally:
        srv.close()
    assert e.receipt["state"] == "closed" and e.receipt["result"]["step_index"] == 2


def test_a_task_that_judges_itself_gives_the_bridge_its_flag_and_its_text():
    class Judged(Service):
        def _state(self, run, reward=None):
            done = run["step"] >= 2
            return {
                **super()._state(run, reward),
                "success": done,
                "success_once": done,
                "native_state": {"instruction": "move the point"},
            }

    e, _ = env(Judged())
    assert e.instruction == "move the point"
    _, info = e.reset(seed=0)
    assert info["success"] is False
    e.step([0, 0])
    *_, info = e.step([0, 0])
    assert info["success"] is True and info["success_once"] is True
    assert gb.judge(("auto", None), info, 0.0, 0.0, False, None) == (
        True,
        "info:success",
    )
    plain, _ = env()
    assert plain.instruction is None and "success" not in plain.reset(seed=0)[1]
