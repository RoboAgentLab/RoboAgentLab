# Manipulation GUIs on macOS

Use one RoboAgentLab episode to compare different ways of controlling a simulated arm. The operator and the planner use the same [robot extension](index.ts), [primitive manifest](../../primitives/manifests/manipulation.json), command checks, observations, native task evaluation and worker lifecycle. This extension has no physical robot transport.

## Try it on this Mac

Run from the repository root on Apple Silicon. Use a recent Node.js with TypeScript support, npm, Git, uv and a working OXS Scene checkout containing `tools/local_run.sh`. The default checkout is `$HOME/workspace/open-x-simulation-scene`. Set `OXS_SCENE_ROOT` to use another location. OXS Scene is a separate project that is not published yet, so without that checkout the task environments cannot be installed.

```sh
packages/embodied/src/robots/manipulation/run.sh
```

The first launch needs network access for the project dependencies, pinned frontends and missing simulator assets. Allow about 10 GB for the task environments, in addition to the npm, Git and uv caches. This command opens the [GUI gallery](http://127.0.0.1:18741/gallery). Use `--no-open` for terminal startup or `--prepare` for installation alone. Set `RAL_GUI_PORT` to change the loopback port. The operator uses an in-memory pi session and sends no model requests. No camera device, teleoperation hardware or cloud GPU is required.

On macOS you can let the local link start the operator. Prepare the dependencies once, then run `python3 -I -B packages/embodied/src/robots/manipulation/on_demand.py enable`. Use `status` to check the setting and `disable` to turn it off after saving your work. The user LaunchAgent listens on 127.0.0.1 port 18741. Its worker exits after 30 minutes without a request. An idle exit releases the simulation, so export your trace before a long pause.

1. Pick an interface in 图谱 or 表格. Open its preview for the pinned upstream source, reconstruction notes, and a first gesture. Use 组合矩阵 to keep the task fixed while changing interfaces. Rows are native tasks grouped by project. On tasks with a replay, the play button starts a comparison of all supported panels in the same episode. Selecting a task in the gallery also switches the preview images to that task when cached captures are available.
2. Select a cell. The first visit loads a simulator process. The GUI selector changes the panel without restarting the episode. For single-arm panels in a bimanual scene, use 操作臂 to switch sides. GUMI, UIverse and RoboClock also accept paired actions.
3. Use 重置 for the same seed. Changing a task or resetting it replaces the current simulation. Export a trace first if you want to replay your actions. Multiple tabs of the same operator share one active episode. A stale command requires a fresh observation.
4. Try [bimanual transfer](http://127.0.0.1:18741/?example=transfer), [stacking two cubes](http://127.0.0.1:18741/?example=stack) or [two-point pick and place](http://127.0.0.1:18741/?example=urai-pass). In 复跑, choose 首步前暂停 or a later panel from the pause menu. In the gallery, 复测此界面 sets that stop for you. Earlier commands still run through pi and their recorded results are checked before the selected panel opens. Use 下一步 to step through the commands, 继续 to resume or 接手 to take over. At a marked stop, the footer shows the original input. Submit a manual command after 接手 to compare end-effector position, joint angle and gripper opening with that step. A comparison measures the largest difference across arms. The examples run in the simulator and stop on observed divergence. In the replay menu, 逐个试用 exercises each supported panel for the selected task. You can also select ▶ on a task row in 组合矩阵. Replay sends captured robot commands through pi and re-renders the task. It does not replay mouse movement. These comparisons are short control checks. Use the original task result for success.
5. Stop the server with Ctrl+C. The server owns the episode and releases the child process on shutdown. Keep the checkout and manifest revision fixed during an episode. Restart the server after editing a manifest.

When a planner runs the episode (`pi -e packages/embodied/src/robots/manipulation`), the page can move the robot only while the agent is idle. Each such move is marked in the video, reported to the agent, and counted as `manual_steps` in the result, next to `success_once` (whether any step reported success). The MOSS panel shows the simulator's position of the selected object, which the other panels do not.

### Give Skydive the current task

Click 复制 Prompt in the top bar. The adjacent arrow opens a preview where you can edit the goal or omit the panel-specific instructions. If the browser blocks clipboard access, the text is selected for manual copying. Copy again after changing panels or handing over an episode. During replay, take over first.

The prompt includes the task, the active controls and the visible simulation status. For OGBench, the driver also passes the sampled goal pattern or target arrangement. The prompt contains no hidden positions or reference actions. The instruction asks Skydive to operate the visible GUI with the mouse and keyboard. Some GUI skills use privileged state internally.

Manual OXS sessions extend an outer Gymnasium TimeLimit in windows of at least 500 simulator steps. The task's own end conditions still apply. Results beyond the original limit are marked as practice. Use [Panda with the original budget](http://127.0.0.1:18741/?profile=panda&gui=gumi&seed=2&budget=native&trial=1) for a fresh timed trial. Planner sessions and older traces keep their original limits. Exported practice traces carry their budget mode.

The [robo-panda practice page](http://127.0.0.1:18741/?profile=rp-lift&gui=rp-xyz&trial=1) runs the pinned MuJoCo WebAssembly simulator in a sandbox. Its 48 tasks have two upstream control modes, XYZ and Drag. The prompt follows the instruction and any randomized target order on screen. End the trial in the simulator for its score. These entries are available only in the manual gallery and have no pi trace export.

## Run in pi

The setup wizard includes `manipulation`. For a terminal session use the same extension directly.

```sh
bash services/setup.sh manipulation
source services/.venv-manipulation/pi-embodied.env
node packages/embodied/src/infra/check.ts manipulation --task panda
node packages/coding-agent/dist/cli.js --no-extensions -e ./packages/embodied/src/robots/manipulation --task panda --seed 2 --gui touch
```

Use `--gui` to select the initial interface. Run `/manipulation` to retrieve its URL, or type `/manipulation via` for a different view of the same robot. Completion lists the interfaces available on the current task. The interface IDs match the GUI column of the exported matrix. The flag changes the initial view and leaves the planner's native primitives available. It uses a free port unless `RAL_GUI_PORT` is set. The task and seed belong to that pi episode. A browser cannot reset it or replace it with another task. The optional `--privileged` flag exposes simulator body poses to the planner through the standard ground-truth interface. The manual gallery is for interactive comparisons. Object-targeted macros such as PICK can use simulated object coordinates. Do not report these trials as vision-only policy results.

Call `gui_observe` first. Use the returned version and a listed arm name with `gui_action`. For a single arm when the returned version is zero, the following moves 5 mm in world X.

```json
{"version":0,"action":{"type":"jog","arm":"arm","mm":[5,0,0]}}
```

The `image_order` field identifies the returned cameras. `feedback` includes measured waypoint error when available. Read the new version after each operation. If a response is lost, observe before deciding whether to act again. Actions stop at the native terminal state. The planner can call `finish` to report its assessment. The result's `success_known` distinguishes an unavailable evaluator from a measured result.

## Reuse across interfaces

| Interaction | Panels | Shared representation |
| --- | --- | --- |
| Cartesian nudges and queues | GUMI, UIverse, Skydive, Skydive Touch, LeIsaac, BiGym 2.0, RoboClock | Per-arm displacements in mm, optional rotation in degrees, normalized gripper opening |
| 3D targets | VIA, RoboARCade, RoboSimStudio | World coordinates in metres, depth and camera extrinsics from the same simulation step |
| Pixel goals | URAI, TidyBot, RobiButler | Normalized image coordinates from the top left, calibrated depth, optional stroke |
| Skills | MOSS × Jev, RPent / Lento | Parameterized motion sequences using the same per-arm controllers |
| Joint targets | YAM, InSpatio, Strands | Bounded joint positions in radians and gripper opening between 0 and 1 |

The [catalog](../../capabilities/manipulation/gallery.json) records which interfaces use upstream markup and styles. TidyBot, RoboSimStudio and YAM reconstruct OpenCV or Viser layouts. Button behavior runs through the local simulation adapters. Original planner services, device-specific controls and training loops are outside this extension. [Source pins](../../capabilities/manipulation/sources.json) include the upstream repositories, revisions and checksums. Pinned files are read from `~/Library/Caches/RoboAgentLab/manipulation`.

[Task profiles](../../../../../services/pi_embodied_services/robots/gym_bridge/manipulation/profiles.json) map short IDs to native tasks. ACT, AV-ALOHA (two-arm variants), SO-101 Nexus and DuoBench expose joint targets. DuoBench uses RCS's absolute joint mode. The remaining tasks use their native end-effector or position controllers. Panda push and slide mechanically lock the gripper. TidyBot supports Move on these two tasks, with the pick modes disabled. The Touch panel reports peak contact on those tasks even when the gripper is locked. BiGym 2.0 and RoboClock expose a single set of controls on single-arm tasks. Rotation and grip availability also vary per task. The two-finger display uses simulated normal forces in newtons with approximate local contact projections. A detail camera is labelled separately on tasks that lack a wrist camera.

AV-ALOHA pins MuJoCo 3.3.7 with dm-control 1.0.34. Its upstream contact checks count marker pairs in the contact list. The [MuJoCo contact change](https://github.com/google-deepmind/mujoco/commit/a4e49f2d) can make distant markers with a large `gap` appear in that list. The driver rejects a reset that already earns the maximum reward. Its native geometry, reward and success flag remain unchanged.

RoboPal uses a damped position controller at 20 Hz. Its native 50-step limit includes the 12 initialization steps that bring the grip site inside the workspace. The panel counter starts after initialization. The controller estimates half a tick of motion from the measured grip-site velocity, then sends the bounded, base-relative action through the environment. The native budget leaves 38 interactive steps. Practice mode can extend it and labels steps beyond the original horizon separately. Use `budget=native` for the original limit.

[RobiButler](https://github.com/threefruits/zoom_robot_interface/blob/2174833bb85b3ef5d3df38a7c8ef067a2610f600/webgesture/server/server_button.py) uses the button variant. Select an image point, then Pick or Place. Move directs the arm over a selected point on the table or a named scene object. Navigation, container Open/Close and Ask are unavailable. No conference or ROS session is started.

In YAM, check Alignment Confirmed, press Enable Robot and select IK control or Joint sliders. The enable switch only affects the simulated operator. VIZ is read-only. IK control and RoboSimStudio share the same depth-calibrated handles. Drag a coloured handle, or focus Move or Rotate and press Left/Right for X, Down/Up for Y, and Page Down/Page Up for Z. Drag the background to orbit. For Joint sliders, enter degrees and a gripper position from 0 to 1. Only tasks with native joint commands offer this mode. InSpatio and Strands use joint targets for the 21 compatible profiles and XYZ in millimetres for the other 28. In joint mode on the InSpatio panel, paste one complete pose in j00, in joint order (radians) followed by the gripper opening. Press Enter and then SEND TO SIM. A partial row or one out-of-range value blocks submission. A single value changes one target. Leave LIVE off while editing multiple targets. To try the transfer at a specific point, use [left-hand grasp](http://127.0.0.1:18741/?example=transfer&pause=34) or [right-hand release](http://127.0.0.1:18741/?example=transfer&pause=36). A numeric pause selects a one-based command within an example. Cross-panel comparisons also accept a panel ID.

In InSpatio, edit the value on the left of a target / measured pair or use the slider. With live mode off, press SEND TO SIM to commit. Field j00 accepts a whole row of native joint angles in radians followed by gripper openness (0 to 1). Paste space- or comma-separated numbers, press Enter to stage them, then send. Values are checked against the current robot before staging. The arm picker chooses the receiving arm.

When a comparison is paused, the footer shows the UI gesture as well as the action. On 接手 you can submit one movement yourself. The readout compares its resulting pose to the reference at the same point in the sequence. It reports the largest end-effector distance across arms, the largest absolute joint-angle difference and the largest absolute change in normalized opening. For image selection, the percentages run from left to right and top to bottom within the camera image. The diagnostic has no effect on the native evaluator.

## Verify a change

```sh
ui=packages/embodied/src/capabilities/manipulation
node "$ui/verify.ts" panda aloha av-hook duo-carry-pot
node "$ui/verify.ts" --jogs panda aloha av-hook duo-carry-pot
node "$ui/replay.ts" "$ui/examples/stack.json" --video /tmp/ral-stack.mp4
```

Each of the 49 OXS profiles has a comparison in `examples/compare` covering all 18 interfaces. These commands check the controls. A successful movement alone does not establish task success. Bimanual records finish with BiGym 2.0 and RoboClock commands verified by running them through the same controller. [Try both interfaces on ACT](http://127.0.0.1:18741/?example=twopads&pause=bigym). Each JSON can be passed to `replay.ts` in the same way as the stack example. Regenerate a comparison by resetting with seed 2, performing a movement in each available GUI in sequence, and using 导出记录. Verify the exported file against a fresh process before replacing a comparison.

Omit the profile IDs to check every installed combination. The first check exercises the pi primitive path and measures robot motion and frame changes. The second measures signed 5 mm nudges along each axis. Neither establishes task success. The replay command also accepts JSON from 导出记录. It refuses to overwrite an existing MP4. [Replay checks](../../capabilities/manipulation/trace.ts) compare arm and object positions within 1 mm, joints within 0.002 rad, opening within 0.005, and reward within 0.0001, along with step, termination and native success. Replay MP4s show the simulator camera at a fixed playback rate.

To add a UI, pin the upstream layout, implement its input bindings under [panels](../../capabilities/manipulation/panels), and declare its preview and compatibility in the catalog. To add a backend, keep its interpreter and code pins separate under [env](../../../../../services/pi_embodied_services/robots/gym_bridge/manipulation/env), implement the native driver and evaluator, register the task, add its instruction to [goals.json](../../capabilities/manipulation/goals.json), and test the observations, commands and copied prompts. Re-run setup and restart the operator. The isolated runtime directory is `$OXS_SCENE_ROOT/local/_ral-manipulation`. Other OXS task environments can be pruned or upgraded independently.
