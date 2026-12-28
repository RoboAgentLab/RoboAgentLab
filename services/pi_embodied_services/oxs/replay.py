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
"""Runs a dataset's episodes again in LIBERO and compares each with its record::

    python -m pi_embodied_services.oxs.replay --suite libero_spatial --task 0 --out replayed.json <inputs dir>

``<inputs dir>`` is what ``write --replay-inputs <dataset>`` made. The scene comes from the dataset's initial state and
not from the seed, so the env here is made with another one. An episode is verified when the success of every step is the
recorded one, every scene body stands where the record has it, the first picture matches and no state entry drifts: the
verdict alone shows neither a fixture in the wrong place nor, when the episode failed, another motion.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np

from pi_embodied_services.oxs.record import initial, inner, restore, sim_state

#: A pixel that differs by more than this is another picture and not the video's compression.
PIXEL = 48
#: The largest difference of any state entry at any step that is still the same motion.
STATE = 1e-6


def replay(env, saved: dict, episode: dict) -> dict:
    env.reset()
    obs = restore(env, saved)
    for action in saved["warmup_actions"]:
        obs = env.step(action)[0]
    rob = inner(env)
    model = initial(rob)
    # An initial state that does not say where the scene's bodies are cannot show they are in place.
    placed = max(
        (
            float(np.abs(model[k] - v).max())
            for k, v in saved.items()
            if k.startswith("model.")
        ),
        default=float("inf"),
    )
    picture = np.abs(
        obs["agentview_image"][::-1].astype(int) - episode["picture"].astype(int)
    ).max(-1)
    errors = [float(np.abs(sim_state(rob.sim) - episode["state"][0])[1:].max())]
    success = []
    for action, state in zip(episode["actions"], episode["state"][1:]):
        env.step(action)
        success.append(bool(env.check_success()))
        errors.append(float(np.abs(sim_state(rob.sim) - state)[1:].max()))
    same = success == episode["success"].tolist()
    other = float((picture > PIXEL).mean())
    return {
        "verified": bool(
            same and placed < 1e-9 and other < 0.001 and max(errors) < STATE
        ),
        "same_success": same,
        "scene_error": placed,
        "picture_other": other,
        "state_error": max(errors),
        "steps": len(success),
        "success": any(success),
    }


def main() -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("inputs", type=Path)
    p.add_argument("--suite", required=True)
    p.add_argument("--task", type=int, required=True)
    p.add_argument(
        "--seed", type=int, default=12345, help="not the recorded one, on purpose"
    )
    p.add_argument(
        "--episodes", type=lambda s: [int(x) for x in s.split(",")], help="only these"
    )
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    import mujoco
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    task = benchmark.get_benchmark_dict()[args.suite]().get_task(args.task)
    bddl = os.path.join(
        get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
    )
    found = []
    for path in sorted(args.inputs.glob("*.init.npz")):
        i = int(path.name.split(".")[0])
        if args.episodes is not None and i not in args.episodes:
            continue
        with np.load(path) as f:
            saved = {k: f[k] for k in f.files}
        with np.load(args.inputs / f"{i:06d}.npz") as f:
            episode = {k: f[k] for k in f.files}
        height, width = episode["picture"].shape[:2]
        horizon = len(saved["warmup_actions"]) + len(episode["actions"]) + 1
        env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=height,
            camera_widths=width,
            horizon=horizon,
        )
        np.random.seed(args.seed)
        env.seed(args.seed)
        found.append({"episode": i, **replay(env, saved, episode)})
        print(json.dumps(found[-1]), flush=True)
        env.close()
    args.out.write_text(
        json.dumps(
            {"engine": f"MuJoCo {mujoco.__version__}", "episodes": found}, indent=1
        )
    )


if __name__ == "__main__":
    main()
