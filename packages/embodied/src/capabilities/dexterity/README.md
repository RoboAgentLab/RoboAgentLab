# D01-S dexterity studio

A local RoboAgentLab Gym Bridge environment for screen-based manipulation. The browser and physics server bind only to 127.0.0.1. No hardware SDK or device is used.

## Launch on macOS

From the repository root, run `packages/embodied/src/capabilities/dexterity/run.sh`. The script opens <http://127.0.0.1:18745/>. Stop the foreground process with Ctrl+C. Opening the launcher again reuses the live episode.

- `--prepare` downloads the pinned assets and creates the dedicated Python 3.11 environment using uv. The first run needs Git, Git LFS, uv and access to the package index and public upstream repositories.
- `--no-open` starts the local service without opening a tab.
- `--check` exercises motors, rendering, tactile sensing, both observation modes, replay export and the four task criteria in separate temporary episodes. Run this with the installed assets. The normal service tests intentionally do not require MuJoCo or a display.
- Override `RAL_DEXTERITY_PORT`, `RAL_DEXTERITY_CACHE` or `RAL_DEXTERITY_RUNS` to change the listener, asset cache or recording directory. Use absolute paths for the last two.

## Interface

The code lives under `services/pi_embodied_services/robots/gym_bridge/dexterity/`. The browser assets live under `packages/embodied/src/capabilities/dexterity/`. The launcher bundles the UI and its own Gym Bridge facade in one process. This keeps physics and rendering on the main thread and isolates these dependencies from other manipulation environments. The facade follows the GUI versioned observation convention. It does not advertise the two-finger gripper action space or a hardware interface.

For a screen-only trial, select a task, set the observation mode and seed, then copy the prompt from the top right. The agent operates the visible controls. Use a new conversation for each evaluation condition to avoid leaking prior outcomes. Changing the task, mode or seed resets the episode. Camera selection never advances the clock. The four action types are wrist displacement at fixed orientation, digit synergy target, joint target and half-second hold. During an action the world integrates at 1 ms. It waits between actions, including during agent reasoning. The controller rejects invalid, stale and post-terminal commands. The studio has no autonomous pickup, alignment or task-solving command.

## Sources and model assumptions

- [Sharpa D01-S HA2.0 with W01](https://github.com/sharpa-robotics/sharpa-urdf-usd-xml/tree/8007f8aba499373bf6cae0e5c2d8fd10148cae36/d01/ha2.0/d01-s-w01) supplies the fixed-base, precise-collision MJCF. One seven-joint arm and its 22-joint hand are controlled. The other joints hold their starting targets. The studio adds PD control and bias compensation. W01 gains and armature values follow the [mjlab Sharpa joint classes](https://github.com/mujocolab/mjlab/blob/447b0edb93844cc6ea25ff1a0aab8dd8ee173730/src/mjlab/asset_zoo/robots/sharpa_wave/sharpa_constants.py). The model excludes one overlapping pair of adjacent base links.
- [Sharpa W01 geometry](https://github.com/sharpa-robotics/sharpa-tactile-sensor-assets/tree/f07d6731abbc86b61761ae91188e0a1b00043ab8/W01) supplies pad points and normals. Each 240 × 240 map is sampled at stride eight. Only valid cells are used, 710 on the thumb and 717 on each other digit. [MuJoCo tactile](https://mujoco.readthedocs.io/en/stable/XMLreference.html#sensor-tactile) computes penetration and two absolute tangential speed components. The UI plots penetration and shows peak local sliding speed over contacting cells. Each force readout sums the normal contact forces on the distal elastomer against a task object or the tabletop. A proximal link can hold the object without loading the pad. These are simulation signals, uncalibrated against hardware. [Sharpa TacMap](https://github.com/sharpa-robotics/sharpa-tacmap) and [RevoSim](https://github.com/BrainCoTech/RevoSim) use separate Isaac Lab implementations.
- [Real2Worlds2Real examples](https://github.com/real2worlds2real/real2worlds2real/tree/e59869add74d33d11280e010f3d74f0dddeb3850/examples) supply the visual meshes, textures, dimensions and masses in two USDZ files. This adapter builds its own MuJoCo contacts and approximate inertias. Convex sectors keep the cup mouths and the socket open. The pin starts upright next to the open fingers, removing the original reorientation stage. The socket is free to move. The pin-to-bore radial clearance is approximately 0.62 mm. Seed 0 uses the aligned starts. Other seeds perturb the cup positions or the socket. Initial hand shapes and synergy targets are task-specific and fixed before rollout. After reset, impulses and motor forces produce motion.
- The adapter downloads assets into `~/Library/Caches/RoboAgentLab/dexterity/assets-v2` and preserves upstream notices. It does not redistribute the source assets in the code repository.

## Evaluation and evidence

The success criteria are local to this adapter. The upstream [scope](https://github.com/real2worlds2real/real2worlds2real#scope-and-limits) excludes task-specific policy development. The evaluator samples every 5 ms. A valid lift requires the thumb and one other finger in contact, at least 60 mm of height, an upright object and no support from the table or receiver.

| Task | Physical criterion |
| --- | --- |
| lift | A stable lift for a continuous second. |
| gentle | As above with each pad at or below 6 N throughout that second. This is a chosen simulation threshold. |
| nest | Lift, release, nested cup contact, upright alignment and a supported, stable final configuration for 0.5 s. |
| insert | Lift, release, pin tip on the socket floor and upright alignment in the supported socket for 0.5 s. |

The UI excludes object transforms. Vision-only runs omit the pad arrays and force readings. Thumb and finger angles, wrist displacement and the final outcome are available in both modes. Terminal episodes automatically save under `~/Movies/RoboAgentLab/Dexterity/<run_id>/`. Manually save unfinished trials before resetting. The sibling files must stay together for playback.

- `replay.html` displays `episode.mp4`, the action list and per-frame readings. Select an action to seek to its last recorded frame.
- `trace.json` contains action inputs, camera names, simulation times, outcome and final measurements. The first frame is the initial state. At 20 fps, a terminal frame off the 50 ms grid is appended. Use `frame_ms` for exact simulation time.
- `sensors.npz` is created only in touch mode. The row index matches the video frame. `normal_force_N` has one column per finger. `native_samples` concatenates the five sensors in `names` order. Split each sensor into three blocks of length `counts[i]` using `channels`. Scatter into the row-major `thumb_valid` or `finger_valid` mask to reconstruct the 30 × 30 view.
