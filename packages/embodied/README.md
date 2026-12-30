# RoboAgentLab

Robotics extensions for the pi agent harness. Robots and algorithms connect through callable services; skills explain their workflows, and shared primitive declarations also expose capabilities to generated Python programs.

[Paper (arXiv)](https://arxiv.org/abs/2611.39431) · [Website](https://roboagentlab.github.io/) · [Get started](https://roboagentlab.github.io/docs/quickstart.html) · [Documentation](https://roboagentlab.github.io/docs/)

## Quickstart

Requires Node.js 22.19+ and a Linux NVIDIA GPU machine for simulation. Build pi from this fork:

```bash
git clone https://github.com/RoboAgentLab/RoboAgentLab ~/RoboAgentLab
cd ~/RoboAgentLab
npm ci --ignore-scripts
npm run build
npm link --ignore-scripts --workspace @earendil-works/pi-coding-agent
pi install ./packages/embodied
mkdir -p ~/robot-runs
cd ~/robot-runs
pi
```

Inside pi, configure an image-capable planner with `/login`, then run `/embodied-setup`.
The wizard selects a robot, its cell in the survey's observation × execution grid (O1–O3 × A1–A3),
optionally a paper's setting in that cell, the deployment, the planner and the experiment directory;
the agent then installs the services and runs the preflight checks, and nothing else. Afterwards,
run the printed launch command yourself and enter `Solve the task.`.

See the [full Quickstart](https://roboagentlab.github.io/docs/quickstart.html) for installation, one LIBERO episode, and the dashboard.

The package's one skill is `embodied-quickstart` (`skills/`: install, preflight, run). The five task
skills adapted from OpenETA's `agent/skills/*.md` (`skills/openeta/`: `embodied-pick`, `embodied-place`,
`embodied-stack`, `embodied-push-pull`, `embodied-object-memory`) are that work's guidance to its agent,
so they load only when a run uses its setting, `--preset openeta` (`src/infra/tiers.ts`), and `/skill:`
does not list them otherwise.

## Planner × surface

Two independent axes: the **planner** (who returns the next action) and the **action surface** it speaks
(the survey's A1–A3). Every planner drives every surface; the mechanism is the same tool call in every cell,
so a session, its `robot_result` row and the eval scripts never notice which planner ran.

| Planner \ surface | A1 units (`--units`, `act`) | A2 tools (the robot's tools) | A3 code (`--code`, `run_code`) |
| --- | --- | --- | --- |
| Frontier API model (`--model anthropic/...`) | implemented | implemented | implemented |
| Self-hosted model (`--model selfhost/...`) | implemented | implemented | implemented |
| Distilled student (`--model finetuned/<adapter>`) | implemented, released adapters (`--ft-surface units`, default) | implemented, no trained adapter yet (`--ft-surface tools`) | implemented, no trained adapter yet (`--ft-surface code`) |
| SPAR model (`--model spar/<provider>/<id>`) | — | implemented on LIBERO, released checkpoint (`--setpoints`) | — |
| ETA0 model (`--model eta0/<provider>/<id>`) | — | implemented on LIBERO, minimal loop (`--eta0`) | — |
| PRIME model (`--model prime/<provider>/<id>`) | — | implemented on LIBERO, without cuRobo (`--prime`) | — |
| RUA-R1 model (`--model ruar1/<provider>/<id>`) | — | implemented on LIBERO, its harness with the platform's SAM 3 service (`--ruar1`) | — |
| No-model replay (`--model flash/replay`) | implemented: `<name>_units.json`, a pure replay (nothing to re-anchor) | implemented: `<name>_plan.json` / `_recipe.jsonl`, re-anchored by the robot's Flash hook | implemented: `<name>_program.py` named with `--flash-plan` or in `dirs.flash_plans`, run once through `run_code` |

- The student (`src/modes/finetuned`) sends one stateless request per step on every surface: the observation's
  images, then the surface's prompt. `tools` lists the active tools from the robot's manifest schemas and parses one
  JSON call, checked against the schema; anything else runs the read-only `--ft-observe` tool. `code` lists the tier's
  primitives exactly as code mode renders them and parses one fenced program run through `run_code` under code mode's
  tier and whitelist; anything else runs a program that only observes. Training pairs for both come from teacher
  sessions: `src/modes/finetuned/sessions_to_sft.ts` (or `python -m pi_embodied_services.finetuned.sessions_to_sft`),
  which renders the prompts with the same functions over the tools the session declared to the teacher and the
  variables the robot recorded, leaves out runs that claimed success where the environment or the operator judged
  otherwise, and refuses to write a prompt with a manifest variable neither the session nor `--vars` fills.
- `--record-dir <dir>` (LIBERO) records a session as data: every env step's action, camera frames and full simulator
  state, the initial scene, and which tool call or program took which steps; a rehearsal's steps are left out.
  `python -m pi_embodied_services.oxs.write` turns the records into one OXS-Format v1.0 dataset, which LeRobot v3.0
  loads, and `python -m pi_embodied_services.oxs.replay` runs its episodes again and compares each with its record.
  `python -m pi_embodied_services.oxs.leaderboard --out <folder> [--agent agent.json] <dir>` writes the files of a RUA
  Leaderboard LIBERO submission from the records of an evaluation: a cell `libero_<suite>_t<task>_s<seed>` is the
  leaderboard's sample `<suite>-<task>-<seed % 50>`, with its result line, its simulator states and its trace of
  calls (and, with pi's session at `<cell>/session.jsonl`, what the model read and wrote). One rollout counts per
  sample, a rollout is cut at its suite's step limit, and the answer lists what a whole submission still lacks.
- The replay (`src/capabilities/flash`) plays whatever kind the plan file holds (`src/capabilities/flash/kinds.ts`
  reads units and program plans by content; a tool plan stays the robot's hook's). `--flash-plan <file>` names a plan
  directly. Code runs only from a plan that `--flash-plan` names or the deployment's `dirs.flash_plans` holds, outside the
  memory library and the memory's output directory: a program from the memory library, which the memory sync fills,
  or a tool plan from there that calls `run_code`, is not replayed (the episode is invalid), named with
  `--flash-plan` or not, so copy such a plan out before naming it. A tool plan's
  recorded view is used only as a PNG file beside the plan. `src/capabilities/flash/generate.ts --kind units|program
  --session <s>.jsonl` writes the two new kinds from a solved session, `--kind tools` (the default) the anchored tool
  plan as before. Robots with Flash: the "Flash" entries of the table below.

## Using the robots from Codex or Claude Code

`src/integrations/mcp/server.ts` serves a robot's primitive manifest as MCP tools; the plugins in `integrations/` start
it for Codex and Claude Code. Tools only: units, code mode, VDM, memory, exploration and evaluation stay in pi. On a
real arm the MCP server refuses every motion and `reset` unless one of two channels authorises it:
`PI_EMBODIED_MOTION_CONFIRMED=1` (or `true`, `yes`; any other value, `0` included, authorises nothing) in its
environment at launch, for the whole session; or a ticket, the tool's name written into `--confirm-file`
(`PI_EMBODIED_CONFIRM_FILE`) right before the call, which that call consumes. The confirm file (an absolute or `~/`
path, e.g. `~/.pi/agent/confirm-<robot>`) must lie in a directory only the operator can write: outside the workspace,
the temp directories and every directory the host lets the model write, not writable by group or others (on Linux with
local accounts a user private group is fine), reached through no link the model or another account could change; the
file itself a plain file, not writable by group or others (write it with umask 077). The server refuses a confirm file
wherever it finds otherwise, and every ticket under Codex's danger-full-access or auto review (`--approve-for-me`):
once one call of a session came that way, its tickets are refused until the server is started again, and so is a ticket
that was there when the server started (write tickets while it runs). The server judges what the host says of the calls
that reach it, no more. What it cannot see is the host's to rule out: a command the operator approves to run outside
the sandbox (or a rule that lets one), a terminal kept from a turn with broader access, a turn without a sandbox that
calls no tool of the server, and Claude Code in a permission mode that lets its shell write outside the working
directories it lists. Where one of these may happen, use the session channel instead. A
host started in the home directory (or at `/`) makes every file below it the model's, the documented confirm file
included: start it in a project folder. A refusal says what is wrong; `robot_status` shows it as
`operator_gate.problem`.

The MCP server reads its deployment from `~/.pi/agent/embodied.json` or `$PI_EMBODIED_CONFIG` only, never from a
`.pi/embodied.json` in its working directory, which may be the model's workspace. With `--serve` it starts the env
server only when it finds the deployment file, the python and the services tree outside its working directory and the
temp directories, where no other account can change them: keep them where the model cannot write; a deployment kept
in the workspace has to move. It starts the python it judged (a bare name as found on `PATH`), without that python's
user site; what else the python imports is the operator's to keep out of the model's reach.

## Guides

- [Mac manipulation GUIs](src/robots/manipulation/README.md) for a local simulation with or without a planner
- [Environments and robots](https://roboagentlab.github.io/docs/environments.html)
- [Agent interfaces](https://roboagentlab.github.io/docs/modes.html)
- [Services and deployment](https://roboagentlab.github.io/docs/services.html)
- [Evaluation and replay](https://roboagentlab.github.io/docs/evaluation.html)
- [Data collection](https://roboagentlab.github.io/docs/data.html)
- [Develop an integration](https://roboagentlab.github.io/docs/development.html)
- [Modules and paper declarations](docs/modules-and-papers.md): the shared modules a run is composed from, and one declaration per paper

<details>
<summary>Robot modules (checked against the extension registrations)</summary>

| Robot | Extension | Success signal | Shared modules |
| --- | --- | --- | --- |
| LIBERO / LIBERO-PRO / LIBERO-plus | `src/robots/libero` | LIBERO `terminated` | memory, explore, video, units, VDM, code, `--privileged`, flywheel, operator, Flash, MotorMind; the `--vla-alone pi0` baseline (Pi0.5, or a mounted `--vla-adapter`); `--touch`: the finger pads' contact forces and the wrist's force-torque sensor read from the simulator (`touch_state`; its summary rides in every observation as `state.touch`), recorded as `obs/tactile:mujoco_contact` (O1), no tactile image |
| RoboCasa | `src/robots/robocasa` | `env._check_success()` | memory, explore, video, units, VDM, code, `--privileged`, flywheel, Flash, MotorMind; MotorMind drives the arm, the base held; the `--vla-alone rldx` baseline (RLDX-1) |
| RoboTwin | `src/robots/robotwin` | `eval_success` | memory, explore, video, units, VDM, code, `--privileged`, flywheel, Flash, XPolicyLab, MotorMind; MotorMind drives one arm (`--robotwin-mm-arm`); the `--vla-alone lingbot` baseline (LingBot-VLA) |
| ManiSkill | `src/robots/maniskill` | ManiSkill `success` | memory, explore, video, units, VDM, code, `--privileged`, flywheel, Flash, MotorMind; `--vla-adapter openvla` (OpenVLA on the bridge WidowX) and its `--vla-alone` baseline; MotorMind drives `--arm panda` and `xarm6_robotiq` on the stock scenes |
| RoboLab | `src/robots/robolab` | RoboLab's task predicate | memory, explore, video, units, VDM, code, `--privileged`, Flash |
| RoboDojo (two ARX X5) | `src/robots/robodojo` | RoboDojo's `is_episode_end` (`score` = partial credit) | memory, explore, video, units, VDM, code, `--privileged`, flywheel, Flash, XPolicyLab; the `--vla-alone xpolicy` baseline (the XPolicyLab policy at `--xpolicy`) |
| Robosuite | `src/robots/robosuite` | robosuite `_check_success` (Restack adds CaP-X's off-table rule), latched | memory, explore, video, units, VDM, code, `--privileged`, flywheel, MotorMind; MotorMind runs on the one-arm tasks; `--touch` on the one-arm tasks with fingers (not Wipe): robot0's finger pads and wrist sensor, as on LIBERO |
| Metaworld | `src/robots/metaworld` | Metaworld `info["success"]`, latched | memory, explore, video, units, VDM, code, `--privileged`, flywheel, MotorMind; MotorMind refuses rotations (the Sawyer's hand orientation is fixed); the `--vla-alone pi0` baseline (Pi0.5, RLinf's MetaWorld SFT) |
| Genesis | `src/robots/genesis` | the task predicate (cube_pick: an 8 cm lift) | memory, explore, video, units, VDM, code, `--privileged`, flywheel |
| Gym bridge (one Gymnasium or gym environment: a registered id or `module:callable`) | `src/robots/gym_bridge` | the environment's own signal by `--gym-success` (auto: the info's `success` / `is_success`, else the registered reward threshold on the episode's return at its end), latched | memory, explore, video, code, LeRobot, RL policy; the environment's own action space, checked before anything steps; the `--vla-alone lerobot` and `rl-policy` baselines (the LeRobot checkpoint at `--lerobot-policy`, the policy a training job wrote at `--rl-policy`); `--gym-backend isaaclab`: an Isaac Lab task (`Isaac-*`, one environment), its termination terms as the info |
| [Mac manipulation](src/robots/manipulation/README.md) | `src/robots/manipulation` | the selected task's native success or unknown | video, `--privileged` |
| Navigation in AI2-THOR (ObjectNav, PointNav; RoboTHOR's LoCoBot or iTHOR's agent) | `src/robots/nav_sim` | the simulator's verdict at `stop_here`: a target of the type in view within 1 m (ObjectNav), within 0.2 m of the goal (PointNav); the result records SPL, the path lengths and the distance left | memory, explore, video, code; `move_ahead`, `turn`, `tilt_camera`, `stop_here` over the pose relative to the start; depth and the camera's pose for programs; `--nav-map`: a floor map built from the depth frames (`view_map`, with frontiers) and `go_to`, which walks its shortest path to a point; `--nav-scene-graph`: the objects the camera has shown, with positions and what rests on what, from the simulator's segmentation (`view_scene_graph`): simulator truth, recorded as `obs/gt_scene_graph` (O3), which CaP-X's S3 and S4 (no ground truth) refuse; older runs with the flag (`params["nav-scene-graph"]`, `nav_scene_graph` true) list `obs/scene_graph` (O2) instead, or nothing for it in pure code runs recorded before a run's modules counted every primitive of its tier (O1); none of them may be pooled with newer ones; `--nav-scan`: a planar range scan read from the depth frames over the camera's field of view only, not 360 degrees (`view_scan`; its summary rides in every observation as `state.scan`), recorded as `obs/lidar:depth_scan` (O1) |
| ROS 2 bridge (a ROS 2 robot through rosbridge, named by a profile: turtlesim's reach-goal episode) | `src/robots/ros2_bridge` | the pose at `stop_here`: within `--ros-tolerance` (0.3 m) of the goal; the result records the distance | code; `move_ahead`, `turn`, `stop_here` over the pose topic, `navigate_to` when the profile names a navigation action (Nav2), every velocity held to the profile's limits by the shared filter (exec/safety; refused, or clamped with `--ros-limits-mode clamp`); the graph runs outside pi (`setup_robostack.sh start`); a real profile is refused |
| HumanCLAW (SMPL-X humanoid, HSSD homes) | `src/robots/humanclaw` | HumanClawBench's NavSR@20cm | video, units, VDM, `--privileged` |
| BEHAVIOR-1K / R1Pro | `src/robots/behavior` | the BDDL activity's `success`, latched (`q_score` = partial credit) | memory, explore, video, units, VDM, code, `--privileged`; the `--vla-alone pi0` baseline (Pi0.5, RLinf's BEHAVIOR-1K checkpoint, on the challenge's robot) |
| Franka (real) | `src/robots/franka` | operator verdict (`--operator`) | memory, explore, video, units, VDM, code, operator |
| Dual Franka (real) | `src/robots/dual_franka` | operator verdict (required) | memory, explore, video, units, VDM, code, operator, XPolicyLab |
| Piper / dual Piper (real) | `src/robots/piper` | operator verdict (required) | memory, explore, video, units, VDM, code, operator |
| UR5e (real) | `src/robots/ur5e` | operator verdict (required) | memory, explore, video, units, VDM, code, operator |

</details>
