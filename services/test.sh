#!/usr/bin/env bash
# The services' unit tests and lint, with the test dependencies only. The robot extras in
# pyproject.toml are mutually incompatible by design (one venv per backend, as setup.sh builds
# them), so plain `uv run pytest` - which resolves every extra into one environment - does not
# work; --no-project skips that resolution. pytest-timeout enforces pyproject's `timeout = 60`
# per test (a hung socket or RPC test fails instead of blocking the run). gymnasium (no extras) runs the
# gym bridge against real environments (CartPole, Pendulum), and websockets the openpi client and the ROS 2 bridge
# against local servers. Extra arguments go to pytest.
#
# MuJoCo is not among the first run's dependencies: the services pin mujoco==3.3.0, which has no wheel for every
# interpreter a runner may bring (none for Python 3.14), and the suite runs on whatever that is. The tests that load a
# model (tests/test_scenes.py's audit, PiScene-v0 and job half, tests/test_asset_check.py's checks and job,
# two of tests/test_touch.py, tests/test_bodies.py's body job, PiSwimmer-v0 and training half,
# tests/test_libero_msp_env.py's planning world, grip and touch, the MuJoCo halves of tests/test_asset_record.py,
# tests/test_asset_import.py, tests/test_variants.py, tests/test_scene_task.py, tests/test_scene_looks.py, tests/test_asset_library.py and
# tests/test_scene_export.py (whose USD is read by OpenUSD, usd-core), all of tests/test_real2sim_stand.py,
# tests/test_real2sim_verify.py and tests/test_real2sim_run.py, the cuts of tests/test_real2sim_collide.py, which need
# coacd and fast-simplification, and the planning in
# tests/test_ik_mujoco.py, which needs OMPL too) skip there. The second run is those seventeen files again on an
# interpreter the pin has wheels for (uv fetches Python 3.12 when the runner has none), so the audit, the checks of an articulated asset,
# the body job and the environments are exercised wherever this script runs. They step physics or cast rays and render
# nothing, and MUJOCO_GL=disable says so to MuJoCo: tests/test_touch.py imports the robots' env servers, which default
# MUJOCO_GL to egl, and with that `import mujoco` needs an EGL display a headless runner may not have (and no macOS
# has). With arguments of the caller's the second run is left out: the caller named what to run.
set -euo pipefail
cd "$(dirname "$0")"
uv run -q --no-project --with numpy --with pytest --with pytest-timeout --with pyyaml --with scipy --with omegaconf \
	--with msgpack --with pillow --with pyarrow --with gymnasium --with websockets --with small_gicp \
	--with opencv-python-headless python -m pytest -q "${@:-tests}"
if [ "$#" -eq 0 ]; then
	MUJOCO_GL=disable uv run -q --no-project --python 3.12 --with mujoco==3.3.0 --with numpy --with pytest \
		--with pytest-timeout --with pyyaml --with scipy --with omegaconf --with msgpack --with pillow --with pyarrow \
		--with gymnasium --with ompl==2.0.3 --with usd-core --with coacd --with fast-simplification \
		python -m pytest -q tests/test_scenes.py tests/test_asset_check.py \
		tests/test_touch.py tests/test_bodies.py tests/test_libero_msp_env.py \
		tests/test_asset_record.py tests/test_asset_import.py tests/test_variants.py tests/test_scene_task.py \
		tests/test_scene_looks.py tests/test_asset_library.py tests/test_scene_export.py tests/test_ik_mujoco.py \
		tests/test_real2sim_collide.py tests/test_real2sim_stand.py tests/test_real2sim_verify.py tests/test_real2sim_run.py
fi
uvx ruff check .
uvx ruff format --check .
