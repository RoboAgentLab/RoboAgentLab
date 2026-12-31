# Wire protocol

Every service except the LingBot-VLA launcher speaks the same JSON-over-HTTP RPC
(`pi_embodied_services/utils/rpc/http_rpc.py`, `rpc_facade.py`). pi-embodied's client is
`packages/embodied/src/infra/rpc.ts`.

## Transport

- `POST /call` with a JSON body. Any other path answers `404`.
- Request: `{"method": str, "args": [..], "kwargs": {..}, "session_id": str | null, "token": str}`.
  `args` and `kwargs` may be omitted. `session_id` is only meaningful for session servers
  (RLDX, below); send `null` otherwise. `token` only matters on a server that requires one
  (below); omit it otherwise.
- Response: always HTTP `200`, body `{"ok": true, "result": <value>}` or
  `{"ok": false, "error": str, "traceback": str}`. On the RoboCasa env server (which runs
  calls on its main thread) `error` of a failed business call is the full server traceback.
- Tuples come back as JSON arrays. A result that is not JSON-encodable (after the numpy
  rules below) makes the server drop the connection instead of answering.
- The server binds `--host` (default `127.0.0.1`) and `--port` (default `0` = any free
  port) and prints `RPC server listening on http://HOST:PORT` to stdout once bound.
- **Token (opt-in per server; every env server built on `utils/code_exec.py` `CodeRunMixin`: the
  simulators that serve `code.run`, and the real-robot servers, with or without `--code`).** The
  server draws a random 32-hex-digit token at start and prints it on that line only:
  `RPC server listening on http://HOST:PORT (token HEX)` (stdout, i.e. the pipe of the process
  that spawned it; never the log). Every business call and `shutdown` must carry it as
  `"token"`, or it fails with `requires its RPC token`; `healthz`, `stop` and `cancel` need
  none. pi (`robot.serve`) reads it from the line, sends it on every call and writes the line
  to its log file with the token redacted; to attach to such a server by URL (pi's `--env-url`, the
  MCP server's `--env`, a bring-up tool's `--env`), pass `URL#token=HEX`: with a bare URL
  `healthz` answers and the first business call is refused. The `--viser` view (`components/viser_view.py`) gets it from pi in its
  environment (`PI_EMBODIED_ENV_TOKEN`, never argv). The other servers do not require it: the env
  servers call the model servers, which have no way to learn a token.
- Only HTTP exists. The pickle-framed `socket` transport was removed (unpickling a
  request is remote code execution for anyone who can reach the port); `--transport`
  accepts only `http`.

### numpy encoding (both directions, applied recursively inside lists and dicts)

- ndarray: `{"__ndarray__": base64(arr.tobytes()), "dtype": str(arr.dtype), "shape": [..]}`
  -- raw C-order bytes in the machine byte order (little-endian on x86/ARM), dtype names as
  numpy prints them (`"float32"`, `"uint8"`, `"float64"`, `"bool"`, ...). The server decodes
  such a dict only if it has no other keys.
- numpy scalar of kind bool/int/uint/float: `{"__npscalar__": value, "dtype": "float32"}`.
  Other numpy scalars are not encodable.
- Torch tensors are converted to numpy on the server before encoding.

## Execution model

- **One call at a time per server process.** Every business call (and `session.*`) takes a
  process-wide lock, so no two calls overlap, including across clients and sessions and when
  a client times out, drops the connection and retries while the first call still runs (the
  first call finishes; the retry waits behind it). Earlier versions let "read-only" methods run in
  parallel; that is gone (a concurrent `env.render_camera` broke LIBERO's worker pipe).
- Lock-free methods, answered at once even while a call runs: `healthz`, `stop`, `cancel`,
  `shutdown` (`shutdown` still waits for the running call before it takes effect).
- While a `code.run` program executes, every other business call that arrives is refused at
  once (`refused: a run_code program is running`) instead of queueing behind it: the program's
  primitives run inside the server, never over the port, so anything arriving on the port then
  is not pi's (pi sends one call at a time per endpoint) and would otherwise run after the
  program, outside its budgets.

## Framework methods (every RPC server)

| method | args | result |
|---|---|---|
| `healthz` | - | `{"status": "ok", "version": "<pi-embodied-services version>", "service": "<name>", "pid": <server pid>}` (the pid lets a client that started the server tell it from another process on the port) |
| `stop` / `cancel` | - | `{"ok": true, "stop_generation": int, "call_in_progress": bool}` |
| `shutdown` | - | `{"ok": true}`; the process exits after answering |

Service names: `libero-env`, `robocasa-env`, `maniskill-env`, `metaworld-env`, `genesis-env`, `rldx-vla`,
`robotwin-env`, `robolab-env`, `robodojo-env`, `behavior-env`, `humanclaw-env`, `franka-env`, `dual-franka-env`, `franka-polymetis-env`, `ur5e-env`, `pi05-vla`, `sam3`, `molmo`,
`unidepth`, `openvla`, `openvla-oft`, `gr00t`, `openpi`, `ik`, `asr`, `embed`, `detector`, `sam3d`, `xpolicy-bridge` (`xpolicy.*`, see
`components/xpolicy_bridge.py`).

### `stop` semantics

`stop` increments a process-wide stop generation and returns immediately. Then:

1. A call that was received *before* the stop and is still waiting for the lock is rejected
   without running: `{"ok": false, "error": "<method>: cancelled by stop before it started"}`.
2. The call that is executing sees the stop at its next step boundary if it has one (table
   below) and returns early with `"cancelled": true` in its result (an ordinary `ok: true`
   envelope; for motion primitives the inner `ok` reflects whether the target was reached).
3. Calls received *after* the stop run normally; nothing needs to be re-armed.

The stop is process-wide: on a shared server (RLDX with several sessions) it affects every
client's queued calls.

| service | what `stop` interrupts | what it cannot interrupt |
|---|---|---|
| libero-env | queued calls | a running `env.chunk_step` (one RLinf `LiberoEnv.chunk_step`, typically 5 actions), `env.step`, `env.reset`, renders |
| robocasa-env | queued calls; the motion methods (`env.move_to`, `env.move_delta`, `env.rotate_pitch`, `env.set_gripper`, `env.release`, `env.scripted_grasp`, `env.navigate_to`, `env.move_base`, `env.goto_pose`, `env.home_pose`, `env.open_gripper`, `env.close_gripper`) before each env step (`cancelled: true`) | the robosuite `step` in progress, `env.reset`, renders |
| robosuite-env | queued calls; `env.move_to` / `env.move_delta` / `env.set_gripper` before each control step and `env.chunk_step` before each action (`cancelled: true`) | the control step in progress (one robosuite `step`), `env.reset`, renders |
| metaworld-env | queued calls; `env.chunk_step` before each action and `env.move_delta` / `env.set_gripper` before each control step (`cancelled: true`) | the control step in progress (one MuJoCo `step`), `env.reset`, renders |
| robotwin-env | queued calls; `env.chunk_step` and the motion methods (`env.move_to`, `env.rotate_wrist`, `env.set_gripper`, `env.release`, `env.move_to_joints`, `env.move_along_trajectory`) before each native action (`info.cancelled = true`) | the native action being executed (one `take_action`, i.e. one planned qpos/ee motion), `env.step`, `env.reset`, a cuRobo plan (`env.move_to`'s, `env.solve_ik`, `env.traj_plan`), renders |
| robolab-env | queued calls; `env.move_delta` / `env.rotate_delta` before each control step; `env.chunk_step` before each action | the Isaac Lab `env.step` in progress (one control step of 8 physics substeps), `env.reset` |
| robodojo-env | queued calls; `env.move_to` / `env.move_delta` / `env.rotate_delta` / `env.set_gripper` / `env.go_home` before each control step (`cancelled: true`); `env.chunk_step` before each action | the RoboDojo `take_action` in progress (one 25 Hz control step: 10 physics steps of 4 ms), `env.reset` (a layout load, 300+ settling steps and the stability check) |
| behavior-env | queued calls; every primitive (`env.navigate_to_pose`, `env.move_hand`, `env.grasp_object`, `env.open_gripper`, `env.close_gripper`) between control steps (`cancelled: true`, `ok: false`); `env.chunk_step` before each action | the OmniGibson `env.step` in progress (one action, 4 physics substeps), a cuRobo plan being computed, `env.reset` |
| humanclaw-env | queued calls (every business call runs on the main thread, one at a time) | the decision step in progress (`env.step`: one motion-model generation and one 0.5 s chunk of Half-Physics), `env.reset` (Habitat scene build, motion weights), `env.finish` (metrics, trajectories, videos) |
| franka-env | queued calls; `env.move_delta` / `env.rotate_delta` / `env.set_gripper` before each servo step; `env.chunk_step` after each action | the servo step in progress (one RLinf `env.step`: one Cartesian target plus the pacing sleep, and up to 0.6 s when it toggles the gripper); `env.reset` (RLinf go-to-rest / joint reset) |
| franka-polymetis-env | queued calls; `env.move_delta` / `env.rotate_delta` before each servo tick (setpoint advance <= `servo_step_m` / `servo_step_rad`) and during settle; `env.set_gripper` between width polls; `env.reset` between lift ticks and joint-stream ticks (`reset.method: joint_stream`) | the ZeroRPC call in flight (one setpoint); a gripper command already sent; `env.reset` with `reset.method: move_to_joint_positions` (blocking on the NUC) |
| ur5e-env | queued calls; `env.move_delta` / `env.move_pose` / `env.rotate_delta` between polls of the running moveL (`limits.poll_s`, default 20 ms), which is then brought to rest with ur_rtde `stopL`; `env.open_gripper` / `env.close_gripper` between Robotiq register polls; `env.reset` and `env.move_to_joints` between polls of the moveJ (`stopJ`) | the deceleration itself (stopL at 10 m/s^2, stopJ at 2 rad/s^2); a Robotiq command already sent (the fingers finish it). After a stop the setpoint is cleared: the next command starts from the measured pose |
| dual-franka-env | as franka-env; `env.recover_joint_posture` skips its return-to-start moves and reports `cancelled: true, ok: false` | as franka-env; in `recover_joint_posture` the two-arm joint reset and the gripper re-commands that restore the pre-recovery gripper state |
| ros2-bridge-env | queued calls; `env.move_ahead` / `env.turn` at their next velocity tick (1 / the profile's `rate_hz`), which publishes a zero velocity instead (`cancelled: true`); `env.navigate_to` at its next look at the pose, which cancels the goal | the velocity already published (it runs until the zero); `env.reset` (the reset and teleport service calls and the wait for the start pose); `env.stop_here`; a navigation stack that does not take the cancellation (the reply says it did not confirm it). On a real graph a stop only stops sending velocities: it is not an emergency stop |
| pi05-vla, openvla, openvla-oft, gr00t, openpi, rldx-vla, sam3, sam3d, molmo, unidepth | queued calls | a running inference |
| ik | queued calls | a running solve or plan (milliseconds with PyRoKi; up to the plan `timeout` with cuRobo, up to `--plan-time` and a second with MuJoCo) |
| LingBot-VLA (RoboTwin) | nothing (WebSocket server, no `/call`) | - |

Real robots: RLinf (pinned `bde6c918`) exposes no stop/hold call for the Franka arm (its arm
parts offer `clear_errors`, `reset_joint`, `reconfigure_compliance_params`,
`wait_until_still`; the ROS backend's `stop_impedance` shuts the controller down rather than
holding). `stop` therefore stops *sending* targets: under Cartesian impedance control the
arm settles on the last commanded target, which is at most one clipped servo step ahead of
the measured pose (single Franka: `action_scale`; dual Franka: `move_max_step_m` = 0.02 m,
`rotate_max_step_rad` = 0.1 by default). Gripper commands already issued complete. The
worker loops run in a Ray actor, possibly on another node, so the facade publishes the stop
through a small Ray actor that each loop polls between steps (one Ray round trip per
step; if the flag cannot be read within 1 s the loop logs a warning and continues).
`stop` is not an emergency stop; use the robot's hardware E-stop for that.

## Sessions (RLDX VLA only)

`rldx-vla` requires a `session_id` on every call. `session.register` (no args) registers
it, `session.close` drops it and resets its policy state; idle sessions expire after
`--session-timeout-s` (default 3600 s, swept every `--session-sweep-s`, default 60 s).
Calls with an unknown or missing session fail.

## Env servers

`obs`, `info`: dicts of numpy arrays / scalars / strings as produced by the simulator
wrapper; single-env servers strip the leading env dimension.

`env.ground_truth_poses` (libero-env, robocasa-env, robosuite-env, maniskill-env, metaworld-env, genesis-env; simulation only, behind pi's
`--privileged`, CaP-X's S1 tier): kw `names=null` (list of str; null or empty = every object) ->
`{"frame": "world", "poses": {name: {"pos": [x, y, z], "quat_xyzw": [x, y, z, w]}}}`, simulator
world frame, metres, rounded to 1e-5. The names are the simulator's own object list (per server
below); an unknown name is an error that lists them. humanclaw-env's has another shape (its
section): the target instances' centres and the humanoid root, Habitat world frame, y up.

`env.describe` (every env server whose manifest has an `embodiment` block: all of them): no args ->
`{"robot", "manifest_digest", "kind": arm | dual_arm | mobile_manipulator | mobile_base | humanoid | quadruped |
drone | multi_robot, "arms": [the arm names the tools take; empty for one unnamed arm or none], "grippers":
parallel | dexterous | suction | none, "base": none | planar | legged | aerial, "cameras": [names], "depth": all |
some | none (which of the cameras give depth), "action": {"step": the native `env.step` in words or null when the
server has none, "motion": [pose, joint, nav: the styles its primitives offer]}, "control_hz": number or null (the
manifest's, or the rate the server's own configuration sets: ros2-bridge-env's profile),
"cameras_from_config": true on a real robot (the names are the example config's), "variant": name or null,
"contract": {"version": 1, "missing": [the methods of the env contract this server does not serve]}[, "limits":
{"mode": refuse | clamp, the bounds set} when the server holds its commands to the shared declarative filter
(`components/limits.py`: the gym bridge's `--limits`)]}`. The env
contract, version 1, is `code.api`, `env.describe`, `env.get_env_meta` and `env.reset` (`REQUIRED_RPC`); a server
that lacks one still starts, and says so here. The
block is the manifest's; a manifest may give partial blocks under `variants`, chosen by the value of the env meta
field `variant_from` (maniskill: `robot`, so `panda_pair` is two arms; piper: `arm`, `dual`; robosuite: `env`, the
two-arm tasks and Wipe). pi resolves the same block from its copy of the manifest (`embodimentOf`). It is not a
read-only method: it asks `env.get_env_meta`, so it waits for a running call.

`code.api` (read-only; every env server): derived from the robot's primitive manifest
(`packages/embodied/src/primitives/manifests/<robot>.json`, read by `components/manifest.py`; pi
reads the same file for its tool schemas and the code-mode prompt). kw `tier=null` (`"high"`: CaP-X's
semantic functions, `"low"`: perception, IK and motion parts, `"low-noexamples"`: the low tier
without the docs' examples (S4), `"raw"`: step and the raw observation, `"privileged"`: high with
ground truth, `"<tier>+privileged"`: that tier with ground truth; null = every non-privileged
primitive) -> `{"manifest_digest": sha256 hex (over the manifest file and the shared files it
uses), "tier", "available": [names of the tier's primitives this run has: their `requires` and
the server's state], "digest": sha256 of manifest digest + tier + available}`. pi compares the
manifest digest with its own copy and refuses a server of another version, checks that its view of
what is available agrees, renders the prompt from its manifest and records `digest` as
`code_tier_digest`. A server checks its RPC methods against the manifest when it starts (`serve`):
a declared, available primitive without its method, or a business method neither declared nor
internal, stops it. A program's calls go through the server's `CodeApi.resolve`, the whitelist
built from the manifest: only the tier's declared names, parameters, enum values and ranges;
`env.reset`, `stop` and `code.*` are never primitives. The VLA and skill tools (`side: ts`: LIBERO's
`pi0_pick` / `openvla_act` / `openvla_oft_act` / `gr00t_act` / `openpi_act`, RoboCasa's `rldx_skill` / `rldx_arm`,
RoboTwin's `lingbot_act`, the Franka `vla_*` grasps) are tool-mode only, by design: their closed
loops run in pi (the policy server, frame history, seeds, the Flywheel), not on the env server, and
no source spec (CaP-X's API, RPent's skills) puts them in a program's namespace; they are never in
`code.api` (a manifest test holds the boundary). A server without a manifest answers
`unknown RPC method: 'code.api'`.

`--geometry` (libero-env, robosuite-env on one-arm tasks, franka-env, franka-polymetis-env;
`utils/geometry.py`, OpenETA's `openeta-for-codex` geometric tools) adds the methods below and
their `code.api` primitives (high tier). The grip frame is the robot's tool frame (LIBERO's and
robosuite's `eef_quat`, the Franka TCP) turned by a fixed rotation: +X the jaw (closing) axis,
+Z the approach; in simulation it is measured once from the MuJoCo grip site and its finger pads,
on the Franka the jaw is the TCP's Y (not measured on the robot). Point ids and pending clicks
are dropped by `env.reset`; an orthographic view and a pending half-click expire when the state
digest changes (the robot moved).

| method | args | result |
|---|---|---|
| `env.point_views` | kw `views=null` (up to 5 of `pointcloud_top`, `pointcloud_front`, `pointcloud_side` and the server's cameras; null = the three) | `{"views": [{view, width, height, right, up, seen_from, <axis>_range_m, m_per_px} or {view, width, height, camera: true}], "images": [PNG base64], "grip_xyz_m", "approach_world", "jaw_world", "marks": {id: xyz}}`: the cameras' depth fused into one world cloud (cut to the robot's envelope), drawn orthographically: top = right +x / up +y from above, front = right +x / up +z from -y, side = right +y / up +z from +x; pixel (x, y) is `h0 + x * m`, `v1 - y * m` |
| `env.mark_point` | `point_id`, `view`, `x` (column), `y` (row) | a camera pixel: `{"status": "solved", "xyz_m", ...}` (its depth, or the median within 3 px); an orthographic pixel: `{"status": "pending", "fixed_m", "needs": [views]}` until a complementary view's click (`solved`; the shared axis within 15 mm, else `inconsistent`); `images` show the result |
| `env.grip_target` | kw `xyz` \| `point_id` \| `delta_mm` (+ `delta_frame` `world` \| `grip_site` = [JAW, LAT, APP]), `approach`, `jaw` (world directions; the jaw's sign nearer the current frame), `gripper` `open` \| `close`, `preview`, `execute_preview_id` (alone) | `{"status": "execute" \| "preview", "motion", "gripper", "target": {grip_xyz_m, approach_world, jaw_world, tool_quat_xyzw}, "current", "delta_mm", "rotation_deg"}`; a preview adds zoomed `preview_top/front/side` views (markable) and the first camera with the target, its hand, axes and finger pads (open hollow, closed filled, the closing corridor); a `close` is always previewed first and frozen under `preview_id`, executed by `execute_preview_id` only while the grip site stays within 2 mm / 1 deg of where it was previewed |
| `env.grip_state` | kw `target_xyz`, `target_approach`, `target_jaw`, `tol_m=0.005`, `tol_rad=0.05` | `{"grip_xyz_m", "approach_world", "jaw_world", "gripper_width", "closed_on_nothing", "remaining_delta_mm", "remaining_distance_mm", "rotation_error_deg", "motion_status": "reached" \| "not_reached", "contacts": [{xyz_m, robot_geom, other_geom}]}` (simulation: the robot touching the world, at most 6), and `images` (the first camera with the contacts) when there are any |
| `env.move_grip` | `env.grip_target`'s kw, `max_steps=200` | libero-env only (code mode): `grip_target`, the servo of position and orientation together, the gripper only when `motion_status` is `reached`, then `grip_state`'s fields; a preview answers `motion_status: "previewed"` |

`--scripted` (libero-env, maniskill-env on one-arm robots, metaworld-env, robosuite-env on one-arm tasks with fingers; `utils/primitives.py`, the registry's
`exec/primitive`) adds the methods below and their `code.api` primitives (low tier). Each is a path
of straight legs computed from the call's geometry, run as the server's own bounded `env.move_delta`
steps (LIBERO 0.10 m with the orientation held, ManiSkill and Metaworld 0.2 m, robosuite its `--max-move`) and gripper commands, so the robot's
limits, reach checks, stop and success latch apply to every step. The hand first rises to the travel
height when it is below it, then crosses above the path. The task's success ends a path at the step
that reaches it (`solved`); a leg that ends more than 1 cm short of its point, a refused or failed move (the
step limit: `the episode's step limit is reached ...`) or `stop` ends it (`stalled` / `stopped`, with
`stalled: true` and `error`). LIBERO refuses unmoved a crossing to the path longer than 0.30 m in xy
and, with `--ik`, a point the ik service cannot reach; maniskill-env refuses a robot with two arms;
metaworld-env and robosuite-env refuse unmoved a path with a point outside their workspace (robosuite-env, with `--ik`,
also one the ik service cannot reach). robosuite-env's methods take `record=false` as its `env.move_to`.
A program's travel cap counts the whole path.

| method | args | result |
|---|---|---|
| `env.push` | `point` (xyz m: where the hand first touches the object), `direction` ([dx, dy] horizontal, or [dx, dy, dz]), `distance` (m, at most 0.30), kw `standoff=0.05` (at most 0.15), `hover=0.10` (at most 0.20) | the gripper closed (the fingers push; a stick pushes with its tip): `above` (`hover` over `pre`), `pre` (`standoff` behind `point`), `end` (`distance` past `point`), `lift` (`hover` over `end`); `{"status": "done" \| "solved" \| "stalled" \| "stopped", "legs": [{"to", "gripper", "final_dist_m", "error"?} or {"gripper", "error"?}], "waypoints": {leg: xyz}}` with the fields of the server's `env.move_delta` (libero-env: `name` the method's, `steps_used`, `eef_pos`, `terminated`, `truncated`; maniskill-env: `{result, frames, obs, info}`, the report in `result`; metaworld-env: `gripper`, `gripper_width`, `steps_used`, `frames`, `info`; robosuite-env: `{obs, info}` as its `env.move_to`, the report in `info`) |
| `env.pull` | `env.push`'s, kw `standoff=0.06`, `approach` `above` \| `front`, `hinge` ([x, y]: a door's vertical axis), `grip=true` | the gripper opened: `above`, `pre` (`standoff` above the handle, or in front of it along the pull), `handle`, close (`grip`; `grip=false` hooks it, the only pull of a robot without a gripper), `end` along `direction` (a drawer) or `swing1`..`end` (a door: chords of at most 10 degrees about `hinge`, starting along `direction`), open, then `lift` (from `above`) or `back` and `lift` (from `front`); refused: a hinge within 0.05 m of the handle, a direction within 30 degrees of the line from the hinge to the handle, a swing over 120 degrees |
| `env.pick` | `point` (xyz m: where the fingers close on the object), kw `hover=0.10` (0.02 to 0.20) | from above, in the hand's present orientation: the gripper opened, `above` (`hover` over `point`), `grasp` (`point`), close, `lift` (back to `above`); answers as `env.push`. `done` says the path was run, not that the object is held; refused on a robot without a gripper |
| `env.place` | `point` (xyz m: where the hand lets go), kw `hover=0.10` (0.02 to 0.20) | the gripper as it is on the way: `above`, `release` (`point`), open, `lift`; answers as `env.push`; refused on a robot without a gripper |

`--touch` (libero-env, robosuite-env on its one-arm tasks with fingers; `utils/touch.py`, the registry's
`obs/tactile:mujoco_contact`) reads what the Panda's two finger pads and its wrist feel from the MuJoCo sim (LIBERO's
env worker, robosuite's main thread), adds the methods below (both `touch_state` in `code.api`: the first at the low
tier, the privileged one in the tiers that add the privileged entries, in place of the first), and `env.get_env_meta`
reports `"touch": true`. Without the flag both methods refuse. A pad is one of the gripper's pad geoms (`gripper0_finger1_pad_collision`,
`gripper0_finger2_pad_collision`, robosuite 1.5's `gripper0_right_` names found by their ends); its contacts are
MuJoCo's contacts between it and a geom whose name does not start with `robot0_` or `gripper0_`, of those the solver
applies a force through (`efc_address >= 0`). `normal_N` sums the normal component of each one's force in its contact
frame (`mujoco.mj_contactForce`), `tangential_N` the magnitude of its two friction components, summed the same way.
The wrist is the gripper's `force_ee` and `torque_ee` sensors (on its `ft_frame` site; the robot's own `ee_force`
and `ee_torque` in robosuite read them too) as MuJoCo reports them: the interaction between the gripper and the arm in that
site's frame, the gripper's own weight and inertia included, nothing tared (about 5 N at rest: compare a reading
with one taken before contact); null in a model without them. robosuite-env
refuses `--touch` on a two-arm task and on Wipe, whose wiping gripper has no pads.

| method | args | result |
|---|---|---|
| `env.touch_state` | - | `{"pads": [{"pad": "finger1" \| "finger2", "geom", "in_contact", "normal_N", "tangential_N", "contacts"}], "wrist": {"force_N" [x, y, z], "torque_Nm" [x, y, z], "frame"} or null}` (N and N m, rounded to 1 mN) |
| `env.touch_state_privileged` | - | `env.touch_state`'s, each pad with `"touching"`: the sorted names of the geoms it touches (the simulator's knowledge of the scene) |

Every observation then carries `touch`, the summary: `{"pads": [{"pad", "in_contact", "normal_N"}], "wrist_force_N"}`
(the wrist force's magnitude, null without the sensors). libero-env adds it to `env.get_state` (so to
`env.get_observation`), which pi reads into each observation's `state.touch`, not to `env.raw_obs` or `env.step`;
robosuite-env to every obs (`env.reset`, `env.step`, the motions' `obs`, `code.run`'s) and to `env.state` /
`env.get_state`, not to a recorded step (`record`).

### libero-env (`robots/libero/env_server.py`)

| method | args | result |
|---|---|---|
| `env.get_env_meta` | - | `{"suite", "task", "seed", "max_episode_steps"}` |
| `env.reset` | - | `[obs, info]` (RLinf `LiberoEnv` obs, env dim stripped) |
| `env.step` | `action` float[7] | `[obs, reward, terminated, truncated, info]` |
| `env.chunk_step` | `actions` float[N,7], kw `return_all_frames=false` | `[obs or list[obs], reward[N], terminated[N], truncated[N], info]` |
| `env.raw_obs` | - | robosuite raw observation dict (e.g. `robot0_eef_quat`) |
| `env.render_camera` | `camera_name="agentview"`, `height=1024`, `width=1024`, `depth=false` | RLinf `render_camera` output: rgb uint8[H,W,3], or `[rgb, depth]` |
| `env.get_camera_meta` | `camera_name="agentview"`, `height=256`, `width=256` | intrinsics/extrinsics dict or `null` |
| `env.get_task_language` | - | str |
| `env.ground_truth_poses` | kw `names=null` | poses of LIBERO's `obj_body_id` bodies (movable objects and fixtures), read in the env worker |
| `env.preview_reach` | `pos` float[3] (m, world frame), kw `quat_xyzw=null` (null = the current gripper orientation) | reach preview (below); `status: "unknown"` without `--ik` |
| `env.plan_motion` | `pos` float[3] (m, world), kw `quat_xyzw=null`, `target_yaw=null` (rad) | `--ik` only: `{"status": "planned" \| "blocked" \| "unknown", "message", "waypoints": [[x, y, z, qx, qy, qz, qw], ...] (world TCP poses, goal last, at most 10), "path_m", "backend", "obstacles", "left_out"}` (collision-free motion, below) |
| `env.check_motion` | kw `segment=null` (a waypoint index of the last `env.plan_motion`) | `--ik` only: `{"status": "clear" \| "contact" \| "unknown", "min_clearance_m", "nearest", "message"}` for the current joints and the planned ones at `segment` |
| `env.mm_observe` | kw `images=true`, `aim_base_m=null`, `cameras=null`, `aim_tracked_m=null`, `delivered=null` | MotorMind mode's observation in the `robot0_base` frame (m, rad): pose, gripper, grasp, frame clock, caps, table height, degraded flags, the server's `config`; with `images` three 768 renders (scene / side / wrist) as marked and raw JPEGs with `intrinsic` and `cam2base`, the wrist clearance and a 768x256 mosaic; with `delivered` the hand-back (`transitions`, `call_id`) |
| `env.mm_run_step` | kw `seg` (one segment: `kind` translate / rotate / gripper / wait / home), `observe="state"`, `aim_base_m=null`, `trace=false`, `aim_tracked_m=null`, `delivered=null`, `tool_call` | the segment's measurement (`outcome` done / contact / limited / refused, `abort_reason`, `moved_m`, `along_axis_m`, `lateral_m`, `turned_rad`, ticks, ...) and the observation after it; with `delivered` the hand-back (`late_steps`, `call_id`) |

`env.reset` takes kw `tool_call=false`; `info["settle_ticks"]` counts the zero-action steps of
`--settle-ticks`, and with `tool_call` `info["transitions"]` carries them. `--side-camera`,
`--settle-ticks`, `--mm-home refuse|reset` and `--mm-truth <jsonl>` configure MotorMind mode;
`--privileged` adds its test RPCs (`env.mm_debug_project`, `env.mm_debug_stall`,
`env.mm_debug_table`, `env.mm_debug_truth`, `env.mm_debug_set_body`). The full field list is in
`robots/libero/env_server.py` (MotorMind section) and `robots/libero/motormind_rig.py`.

`env.preview_reach` (libero-env, franka-env, franka-polymetis-env; `--ik <url>` names the `ik`
service, robot model `panda_libero` for LIBERO and `panda` for the Frankas) solves IK for the
TCP target from the current joints without touching the sim or the arm:
`{"status": "reachable" | "unreachable" | "unknown", "reachable": bool | null, "q": [7 joints] |
null, "position_err" m, "orientation_err" rad, "message", "target": {"frame": "world" | "base",
"pos", "quat_xyzw"[, "base_pose"]}, "robot", "backend", "path_checked": false}`. `unknown` means
the check could not run (no `--ik`, the service is down or errored) and is not approval. With
`--ik`, the Frankas' `env.move_delta` / `env.rotate_delta` and LIBERO's `move_to` plan the whole
path instead (collision-free motion, below), and a server-side Robosuite `move_to` should call
`utils/reach.py`'s `require_reachable(self.preview_reach(xyz), "move_to")` before stepping. The
LIBERO server converts the world target into the `robot0_base` frame (read from the worker once
per reset). `path_checked` is always false: only the end pose is solved, not the path. Each
robot's manifest declares `preview_reach` (low tier, `requires: ["ik"]`).

Placement (`env.plan_place`, `utils/grasp.py`): AnyPlace gets the clouds in the world frame
(gravity-aligned, as it was trained; `extrinsic_cam2world`) and its transforms come back in the
camera frame. Deviation from upstream AnyPlace: by default a placement keeps only the model's
turn about world +z and its landing point (`model_tilt_deg` reports the dropped tilt), is set down
on the region's surface at the grasp's measured height above its old support, and is refused when
it would approach more than 45 deg from straight down or land off the region. Tilted insertions and
placements need `keep_tilt: true`, which keeps the full predicted rotation and drops the
from-above check; only an executor servoing the full orientation (LIBERO's `execute_place`) runs
them.

Collision-free motion (`--ik`, `utils/motion.py`): LIBERO's `env.move_to` (and pi's `move_to`
tool and every leg of its `execute_grasp` / `execute_place`, through `env.plan_motion` /
`env.check_motion`) and the Frankas' `env.move_delta` /
`env.rotate_delta` (single and dual) first plan a path with `ik.plan` from the current joints
through the server's planning world and raise (`... refused: no collision-free path ...`,
nothing moves) when none exists; they then servo through the path's TCP waypoints within the
call's own limits and check the arm with `ik.check` before each segment, stopping on predicted
contact (`stopped: "contact"` in the result). The planning world is LIBERO's collidable non-robot
geoms (one box per movable object, oriented boxes per fixture geom), a Franka cell's
`$PI_EMBODIED_IK_WORLD` JSON obstacle list (base frame; `right_base` on the dual rig), and on the
dual rig the other arm at its current joints. Obstacles within 4 cm of the start or goal TCP (the
object being grasped, held or placed on) are left out, but a goal more than 5 mm inside a `fixed`
obstacle (LIBERO's table and fixture geoms, the floor plane, a static scene file's entries) is refused
before planning (`move_to refused: the target lies inside <name> (<n> mm deep), a fixture the hand
cannot enter`). A movable object is its axis-aligned bounding
box, so a neighbour's corners count: a goal whose hand (not TCP) reaches a neighbouring object's
box is refused, and the refusal says why, by the planner's status first: the arm already touches
an obstacle where it stands (`the arm is already touching <object>'s bounding box where it is;
back off before planning`, cuRobo's `INVALID_START_STATE_*`), the goal is clear and only the path
is blocked (cuRobo's own collision-aware IK found the goal, trajectory optimisation failed), the
goal is out of reach, or the goal configuration found touches an obstacle (`the goal configuration
found touches <object>'s bounding box`; cuRobo's `IK_FAIL`, or a backend without a status). The geometry is infrastructure: used with
or without `--privileged`, never returned (results carry counts, clearances and the nearest
obstacle's name). A planner error or invalid answer refuses the move (an unchecked segment
stops it); an unreachable ik service refuses too, unless `--ik-allow-unplanned` lets the move run
unplanned (`unknown`). The dual Franka server refuses to start with `--ik` on an ik server whose
backend is not `curobo` (the arm-arm check needs cuRobo's collision spheres). Execution-time checks run at
the waypoints only (the current joints and the next planned configuration, before each segment):
the Franka servers follow the plan's TCP waypoints with their Cartesian primitives, so the arm
between two waypoints is not checked, and its joints may leave the planned path there (at most 10
segments, each at least 2 cm).

`env.reset` reseeds the env worker's global numpy and Python RNGs with the episode seed, so every
reset restores the same state and the same actions give bitwise-identical transitions in any process.

#### Code mode (`code.run`, `code.helpers`; pi's `--code`, CaP-X's run_code)

Every env server that mixes in `utils/code_exec.py` `CodeRunMixin` serves `code.run` over its
registry the same way (libero-env first; robosuite-env: its motion primitives' replies to a program
drop the observation images and video frames, which go to the run's `frames`, and a raw `step`
answers `{reward, success, truncated, state}`; its run fields are `steps` (control steps in the
run), `success`, `success_step` (the episode's), `obs` (the tools' observation) and `frames` (at
most 128, halved when full)). `tier` also accepts `low-noexamples` (the low tier's primitives,
docs without their examples). pi's `--code-oracle <file>` sends a ported CaP-X human oracle
(`packages/embodied/src/robots/<robot>/oracle/`) as one `code.run` instead of asking the model.

The servers with `code.run`: libero-env, robosuite-env, metaworld-env, maniskill-env, genesis-env,
behavior-env, robocasa-env, robolab-env, robotwin-env, robodojo-env, and, only when started with `--code` (pi
passes it with `--code-real`), franka-env, franka-polymetis-env, dual-franka-env, piper-env and
ur5e-env. humanclaw-env serves `code.api` (the registry pi records) but no `code.run`: HumanCLAW
has no code mode. Each one's run fields are what its pi robot absorbs: the steps the run took, the
episode's (latched) success or termination flags, the new observation in the shape its tools
return, and a bounded video (`frames`; real robots record the run as their next state step).
What a program receives of a primitive is that facade method's result minus object state (e.g.
MetaWorld's 39-D observation and its reward metrics, Genesis' `lift_m`, BEHAVIOR's `privileged`
block, RoboCasa's object observations, ManiSkill's dense rewards, RoboDojo's partial-credit
`score`) and minus bulk (motion video
frames, observation images). A real-robot server takes pi's per-call limits at spawn
(`--max-move`, `--max-rotate` / `--max-yaw`, Franka's `--workspace-xy` / `--z-floor`;
`utils/code_real.py`) and enforces them in its motion methods for every caller, a tool's call or a
program's; `env.get_env_meta().motion_limits` reports them, and pi refuses an attached server whose
limits are looser than its flags.

libero-env serves `code.run` over its registry (`code.api`, above): the runner is
`utils/code_exec.py` (`CodeRunner` + `registry_primitives`), and every call a program makes goes
through `CodeApi.resolve` (the declared name, parameters and tier) to the registered `env.*`
method, so a program's `move_to` steps the env under the same limits and stop generation as the
robot's tools. The primitives it reaches are declared in
`packages/embodied/src/primitives/manifests/libero.json` (with pi's tools): high tier CaP-X's
`get_object_pose(object_name, use_multiview)` / `sample_grasp_pose` (SAM3 + depth; a grasp server's
best candidate when there is one), `goto_pose(position, quaternion_wxyz, z_approach)`, `home_pose`,
`open_gripper`, `close_gripper`; low tier `get_state`, `get_observation` (512x512 upright rgb +
metric depth + `intrinsic_K` + `extrinsic_cam2world` per camera: `agentview`, `wrist`),
`back_project`, `segment` (`--sam3`), `move_to`, `move_pose`, `rotate_wrist`, `rotate_pitch`,
`move_delta`, `rotate_delta`, `set_gripper(gripper, steps)`, `release`, the planned-grasp
primitives; raw tier `step`, `chunk_step`, `raw_obs`, `render_camera`; the privileged tier adds
`ground_truth_poses` and the simulator's `get_object_pose` / `sample_grasp_pose`. The motion
methods are the tools' own (the same defaults: `move_to`'s `gripper` opens unless given, `None`
keeps the last command); pi's tools pass `tool_call=true` (not a primitive parameter) to get every
env step back as `transitions` and a refusal as `refused`. Each motion stops at the episode's end
(success latched or truncated) and between env steps on `stop`.

| method | args | result |
|---|---|---|
| `code.run` | kw `code` str, `timeout_s=60`, `tier="high"` (`high`, `low`, `low-noexamples`, `privileged`), `max_calls=50`, `max_move_m=null`, `helpers=false`, `value_map=false` (binds `value_map`, the helper group of that name), `tools=null` (a harness's tools and a skill library's functions, `[{"name", "source", "sha256"}]`: checked as `code.tools` checks them before anything starts, then callable by name in the program), `rehearse=false` (the program runs in the simulator, which is then put back where it was; refused by a server whose `code.preflight` does not say `rehearse`) | `{"status": "ran" | "error" | "timeout", "stdout", "stderr" (8 KB each), "traceback", "error", "result" (the program's `RESULT`, JSON-able), "calls": [{name, args, kwargs, ms, error?, refused?, move_m?, cancelled?}], "n_calls", "move_m", "limit"?, "cancelled"?, "stop_issued"?, "timeout_s", "ms"}`, with `rehearse` also `"rehearsed": true` (and `"restored": false` when a primitive still runs and nothing could be put back), plus the server's run fields, which a rehearsal gives as they were at the program's end, without `frames` (libero-env: `steps`, `success_step` (within the run, or null), `terminated`, `truncated`, `obs` (pi's `Obs`), `frames` (one agentview image per mutating primitive, at most 32)) |
| `code.helpers` | kw `group="capx"` | `[{"name", "signature", "doc", "kind": "helper"}]` of a helper group: `capx`, CaP-X's nine numpy helpers a run with `helpers=true` injects; `value_map`, the one a run with `value_map=true` injects (`utils/voxel_map.py`: a voxel value map a program fills and plans a path through). Pure computation both. An unknown group is an error; a server from before the groups takes no argument |
| `code.tools` | kw `tools` `[{"name", "source", "sha256"}]` | `[{"name", "signature", "doc", "sha256", "kind": "tool" \| "skill", "uses"?, "skills"?}]`, sorted by name (a skill is a tool whose first parameter is `robot`: it is called without it and gets the primitives it names, `uses`, which `code.run` refuses where the tier lacks one, and the other tools of the list it names, `skills`): a harness's tools, or a skill library's functions, as `utils/tool_check.py` reads them from their text (nothing of a tool runs here). An error says why one is refused: its form, a digest that is not its text's, a skill that comes to call itself, more than 32 or over 64 KiB together, or a name that is Python's, a program global's, a helper's or a primitive's of any tier of this robot. Read-only; a server before it answers `unknown RPC method`, which pi turns into a refused start |

`code.run` starts a fresh Python process (`python -c`, not a re-import of the server) that
holds no env object: its globals are `np`, `math`, `RESULT`, one function per tool it was sent
(loaded after the limits and the uid drop, each in a namespace of its own with `np` and `math`,
and counted per call: the result's `tools` `{name: calls}`, the child's own word, null when it
was killed before it gave it, absent without `tools`) and one stub per primitive of the
tier (positional arguments fill the declared parameters in order); a stub sends the call over a
pipe and the parent resolves and executes it. Isolation: the child's environment is built for
it (the server's minus secret-looking names; the server's own environment is never modified),
it runs in its own session with stdin/stdout on /dev/null, and the server is non-dumpable
(`prctl(PR_SET_DUMPABLE, 0)`), so no process of the server's uid can read its
`/proc/<pid>/environ` or memory. That protects the server process, but not the pi process that
launched it: a same-uid program can read *its* `/proc/<pid>/environ` (the API keys), and its
dumpable flag is not something the server can set; off Linux a same-uid program can read the
environment of that uid's other processes too, and on any platform it opens every file of that uid
(pi's stored keys among them). So the real isolation is a uid of the program's own, which only a
root server on Linux can give; **any other server (not root, or not Linux) refuses code mode**
(`code.run` returns `run_code refused: ...`) unless the operator opts out with
`PI_EMBODIED_CODE_ALLOW_UNISOLATED=1` (or `PI_EMBODIED_CODE_UID=none`) for a deployment isolated
another way (a container or VM). The refusal is known before the episode: pi's code mode calls
`code.preflight` (no arguments; a `remote` kw from older pi is ignored) when it starts -- a real
robot the moment its server answers, before the operator confirms anything and the arm resets --
and does not start when it answers `{"error": "run_code refused: ..."}`. The answer is
`{"isolated": true, "error": null, "uid": <uid>}` when the programs run under the sandbox uid (one
the server found unused, or the one `PI_EMBODIED_CODE_UID` names, which the operator keeps for the
programs alone); an opt-out answers `{"isolated": false, "error": null, "unisolated":
"<NAME>=<value, trimmed and lowercased>: programs run as this server's uid <uid>"}`. pi records the
answer in the episode's result as `code_isolated` (a server that can rehearse a program, `code.run`'s
`rehearse`, adds `"rehearse": true` to either answer; Metaworld's, robosuite's and LIBERO's do): true only with the sandbox uid named (a server
before that answered `isolated` true whenever it refused nothing), false, or null when the server
does not say. A caller on another host may be waived: the server decides it per call, from the
connection's peer address (loopback, or an address one of the server host's interfaces holds, is
local -- a pi on the same host reaching the server by its FQDN, LAN or tailnet address is not
remote; what the caller says about itself is never consulted), and only when the operator set
`PI_EMBODIED_CODE_REMOTE_OK=1` on the server: a remote pi's keys are not in this host's processes,
but every file of the server's uid on this host, and the environment of every other process of
that uid (the shell that started it, a bridge started from it; on Linux their memory too), stays
readable to its programs. Then `code.preflight` answers `{"isolated": false, "error": null,
"waived": "remote caller <ip> (...)"}` and `code.run` runs; without the variable both name it in
the refusal. Nothing is remembered between calls: a same-host caller is refused as usual. Real
robots: run the env server as root on Linux (programs then run under the dedicated uid), or on the
robot's own computer attached from pi's by `URL#token` with `PI_EMBODIED_CODE_REMOTE_OK=1`; a
server that shares pi's host and uid serves no code mode unless its operator opts out. A root server
on Linux runs the program as an
unprivileged uid of its own (61000 + n, one per server, held by an flock in /run/lock;
`PI_EMBODIED_CODE_UID=<uid>` or `none` overrides): the child preloads common stdlib modules, `numpy.linalg/random/fft` and
`scipy.spatial.transform`, sets its limits and drops to that uid and gid for good before the
program runs (other imports may then fail when the interpreter lives under a private home).
Limits: `RLIMIT_NPROC` 1 (no processes or threads), `RLIMIT_AS` (4 GiB beyond what the interpreter
had mapped when the program starts), `RLIMIT_CPU` (the timeout + 2 s beyond the CPU already
spent), `RLIMIT_FSIZE`, a temporary working directory owned by the program's uid. At the end of
every run the child's session and group, its descendants and every process of the sandbox uid
are killed. Past `timeout_s` the child is killed, `status` is `timeout` and the server issues
itself a `stop` (`stop_issued`); every outbound RPC a primitive makes (SAM3, the grasp planners,
IK) has its timeout cut to what is left of the run, and a raw `chunk_step` runs at most 64
actions and `render_camera` at most 1024 px per side, so no primitive outlives the timeout by
more than one env step or one render. A primitive that ignores stop anyway (an internal loop
that never returns) is abandoned 10 s after the deadline: the program is killed and `code.run`
returns `status: "timeout"`, `abandoned: <primitive>` and an error saying so. Python cannot
interrupt a thread, so the primitive keeps running on its server thread. The moment it is
abandoned the server stops the robot (its `stop`) and halts motion: `stop_requested` stays
true in and outside any call, so a primitive that wakes up is refused before it commands
hardware (UR5e refuses in its pre-motion check, Piper's streams stop at their next step);
once its thread returns the server stops again and lifts the halt; until it returns the
server refuses every business call (including `code.run`) with `refused: a run_code program is
running on this server (or a primitive it left running)` -- restart the server. The program's
stderr at the file-descriptor level (`os.write(2, ...)`, C extensions, a crash before its own
capture) goes through the same 8 KB cap as `sys.stderr` and into `stderr`, never to the server's
own stderr. Past `max_calls` calls or
`max_move_m` metres of commanded translation (estimated per call before it runs: `move_to`'s
distance to the target, `move_delta`'s norm, a raw `step`'s clipped translation) the call is
refused: the program gets a `CodeLimitError` and the result carries `limit`. A call with a NaN or
infinite number anywhere in its arguments is refused before any accounting (and `move_to`,
`move_delta`, `rotate_wrist`, `rotate_delta` refuse non-finite values for pi's tools too). A
`stop` while a run executes kills the child and the running primitive returns at its next env step
(`cancelled: true`). A program that raises ends with `status: "error"` and its `traceback`;
`error` is the traceback's last line. A child that breaks the pipe protocol (wrong message kinds
or field types, nesting too deep) is killed with `status: "error"` and `error` naming the
malformed message; like every other ending, the run's fields (`steps`, `success_step`, ...) are
still reported.

The env runs with `ignore_terminations: True`: it keeps stepping after success, and `terminated` is
RLinf's latched `success_once` ("LIBERO success at or before this step"). Only `truncated` (max
episode steps) ends an episode.

### robocasa-env (`robots/robocasa/env_server.py`)

| method | args | result |
|---|---|---|
| `env.get_env_meta` | - | `{"task_name", "split", "seed", "camera_h", "camera_w"}` |
| `env.reset` | - | robosuite obs dict (honours `RLDX_RESET_SEED`) |
| `env.step` | `flat_action` float[12] (PandaOmron composite: eef_pos 3, eef_rot 3, gripper 1, base 4, mode 1) | `[obs, reward, done, info]` |
| `env.chunk_step` | - | not implemented (error) |
| `env.render_camera` | `camera_name`, `height`, `width`, `depth` | rgb uint8[H,W,3], or `[rgb, depth_m float[H,W]]` (robosuite orientation) |
| `env.get_camera_meta` | `camera_name`, `height=null`, `width=null` | `{"camera_name", "height", "width", "intrinsic" 3x3, "extrinsic_cam2world" 4x4, "depth_near", "depth_far"}` |
| `env.get_camera_transform` | `camera_name`, `height`, `width` | float64[4,4] pixel-to-world (`inv(K_ext)`) |
| `env.check_success` | - | bool |
| `env.grasp_contact` | - | `[bool, object_name or null]` |
| `env.reassemble_env_action` | `unmap_result` dict of per-part arrays | float[action_dim] |
| `env.get_success_criteria_text` | - | str (<= 9000 chars) |
| `env.get_task_progress` | - | dict of scalar success-check variables |
| `env.get_task_language` | - | str or null |
| `env.ground_truth_poses` | kw `names=null` | poses of the kitchen's objects (`obj_body_id`) and fixtures (root bodies) |
| `env.get_state` | - | the robot's `robot0_*` observations and `env_steps` |
| `env.move_to` / `env.move_delta` | `xyz` / `dxyz`, kw `gripper="hold"` (close / open / hold / a number), `step_clip=0.02`, `max_steps=200` / `80`, `tol=0.012` (move_to) | the OSC servo (a measured action Jacobian, probed again after the base turns): `{"ok", "steps", "final_dist", "eef", "gripper_qpos"}` |
| `env.rotate_pitch` | kw `target_pitch=0.6`, `gripper=1`, `n=12` | `{"ok", "eef"}` |
| `env.set_gripper` / `env.release` | kw `gripper=1`, `steps=10` / kw `steps=10` | `{"ok", "gripper_qpos"}` |
| `env.scripted_grasp` | `xyz`, kw `approach_z=0.1`, `grasp_z_offset=0`, `step_clip=0.02` | open, hover, descend, close, lift: a move report (`stage` where it failed) |
| `env.navigate_to` | `xy`, kw `tol=0.2`, `max_steps=300`, `gripper="hold"` | `{"ok", "steps", "final_dist", "moved", "stuck", "start_pos", "base_pos"}` |
| `env.move_base` | kw `forward`, `lateral`, `turn` (each clipped to [-1, 1]), `steps=10`, `gripper="hold"` | `{"ok", "base_moved", "base_pos"}` |
| `env.goto_pose` / `env.home_pose` / `env.open_gripper` / `env.close_gripper` | `position`, kw `z_approach=0` / - / - / - | the high tier (CaP-X's names; the servo holds the orientation) |
| `env.get_object_pose` | `object_name`, kw `return_bbox_extent=false` | `[position, quaternion_wxyz (identity), extent or null]` from SAM3 (`--sam3`) and depth |
| `env.set_recording` | kw `on=true` | the motion methods add the Flywheel's per-step records (`policy_frames`: action, success, RLDX-1's cameras and state) |

Every motion method's reply also carries `frames` (the top-down agentview after every env step), `obs`
(the new `robot0_*` observations) and `env_steps`.

maniskill-env (`robots/maniskill/env_server.py`) serves `env.ground_truth_poses` over the scene's
actors (goal markers included) and its articulations other than the robot. `env.servo`'s frames
(one per control step) carry `action` float32[4] (the `pd_ee_delta_pos` action it sent, the arm's
own gripper action) and `success`; a call that ran no step returns the current frame without them.
`env.move_delta` runs no step once the task's success is latched, except with `retreat: true` (the
units verifier's lift before its check: straight up, no `gripper`), which runs every leg after the
success too and ends at a truncation; the success stays latched.

It also serves pi's VLA adapter tools (`--vla-adapter`; manifest `internal`, never a program's primitive):

| Method | Args | Returns |
|---|---|---|
| `env.vla_observation` | kw `main="agentview"`, `wrist=null` (camera names) | `{"main" uint8[H,W,3], "wrist" uint8[H,W,3] or null, "state" float32[8]}`: the raw sensor frames (no orientation, crop or letterbox; the bridge twins' 640x480 Bridge camera with its real background) and the arm's [tcp xyz, tcp quat wxyz, gripper width] |
| `env.vla_step` | `actions` float32[N,7], kw `action_space` (`vla.info`'s) | the chunk translated into the arm's control mode (`VLA_ACTION_SPACES`: `bridge_ee_delta_euler` drives `--robot widowx250s`, the Euler delta as an axis-angle vector and the gripper as +1 open / -1 close, SimplerEnv's `widowx_bridge` conversion), one control step per action until `stop`, termination or success: `{"frames" list[obs] (each with "action" float32[7], the native action, and "success"), "obs", "info", "steps", "gripper" (> 0 open)[, "cancelled"][, "error" when already solved]}`; refuses an action space it does not translate or another robot |

`env.get_env_meta` carries `episode_steps`, the task's registered episode length (60 on the bridge
twins but the eggplant's 120, SimplerEnv's): the default budget of `--vla-alone`.

### metaworld-env (`robots/metaworld/env_server.py`)

One Metaworld MT50 task (`metaworld==3.1.1`, MuJoCo 3.3.0; the 50 `*-v3` names and their
instructions are the server's `INSTRUCTIONS` table). Action `[dx, dy, dz, gripper]` in [-1, 1]:
a world-frame hand translation, 1.0 = 1 cm per control step, and the gripper effort (+1 close,
-1 open). `obs` is `{"agentview" uint8[256,256,3] (corner4, turned 180 deg so +z is up),
"wrist" uint8[256,256,3] (gripperPOV), "tcp_pos" float32[3], "gripper_width" float (m, the
finger pad distance: 0.095 open, 0.023 closed on nothing), "obs" float32[39]}`; `info` is the
task's metrics as scalars (`success`, `grasp_success`, `near_object`, `obj_to_target`, ...) plus
`success_once`.

| method | args | result |
|---|---|---|
| `env.get_env_meta` | - | `{"task", "seed", "metaworld", "agentview", "wrist", "view_size", "action_scale_m", "max_move_m", "gripper_steps", "action_space", "workspace" {min, max} (after a reset)}` |
| `env.reset` | kw `seed=null` (default the launch seed) | `[obs, info]`; the hand at the task's start pose, gripper open |
| `env.step` | `action` float[4] | `[obs, reward, terminated (= success), truncated, info]` |
| `env.chunk_step` | `actions` float[N,4], kw `return_all_frames=false` | `[obs or list[obs], reward[N], terminated[N], truncated[N], info]`; stops at success or `stop` |
| `env.move_delta` | `delta_xyz` float[3] (m, world), kw `gripper=null` ("open" / "close" first, held 20 steps), `tol_m=0.006`, `retreat=false` | `{"ok", "requested_delta_xyz", "start_tcp_pos", "final_tcp_pos", "final_error_m", "moved_m", "gripper", "gripper_width", "steps_used", "frames" list[obs] (one per control step, each with "action" float32[4], the env action applied, and "success"), "info"[, "cancelled"]}`; refuses (error, nothing commanded) more than 0.2 m or a target outside the workspace box (the mocap bounds, in TCP coordinates). The mocap target moves 1 cm per step and the hand settles behind it; a move ends at a step whose `success` holds, except with kw `retreat=true` (the units verifier's lift before its check: straight up, no `gripper`), which runs on through it |
| `env.set_gripper` | kw `open` bool | as `env.move_delta` with `target_gripper_open` |
| `env.state` | - | `{"tcp_pos", "gripper_width", "gripper_command", "success", "success_once", "info", "workspace"}` (no stepping) |
| `env.raw_obs` | - | `{"obs" float64[39], "info"}` |
| `env.render_camera` | `camera_name="agentview"`, `height=256`, `width=256`, `depth=false` | rgb uint8[H,W,3] rows top-first, or `[rgb, depth_m float32[H,W]]` |
| `env.get_camera_meta` | `camera_name`, `height=256`, `width=256` | `{"camera_name", "height", "width", "intrinsic_K" 3x3 (OpenCV), "extrinsic_cam2world" 4x4}` (the agentview's includes its 180 deg turn) |
| `env.get_task_language` | - | str |
| `env.ground_truth_poses` | kw `names=null` | poses of the scene's named MuJoCo bodies outside the robot and its stand, plus `goal` (the task's target position) |
| `code.api` | kw `tier=null` | from the robot's manifest (`code.api`, above) |

`env.reset` reseeds the env's RNG and the process's global numpy and Python RNGs with the episode
seed, so a seed draws the same layout in any process and every reset restores the same state.
Metaworld's own 500-step horizon is lifted; the planner's budget ends an episode.

### genesis-env (`robots/genesis/env_server.py`)

One Genesis 1.4 scene: a Franka Panda, a table plane and the task's objects (`cube_pick`: a 4 cm
cube sampled over the reachable table by the seed). The server owns the motion: `env.move_delta`
runs a base-frame delta as ~2 cm IK decisions with the reset orientation held; `env.set_gripper`
opens or closes and holds. Limits are checked before anything moves (a refusal is an error and
nothing moves): at most `max_move_m` (0.2) per call, the TCP above `z_floor_m` (0.012) and inside
`workspace`. Each observation is `{"agentview" uint8[256,256,3], "wrist" uint8[256,256,3],
"tcp_pos" float32[3], "tcp_quat_wxyz" float32[4], "gripper_width", "gripper_command",
"qpos" float32[9], "success", "is_grasped", "lift_m", "env_steps"}`; `success` (cube_pick: the
cube's bottom face >= `lift_m` (0.08) above the table for 5 control steps) latches. `stop`
interrupts `env.move_delta` / `env.set_gripper` before each control step and `env.chunk_step`
before each action (`cancelled: true`), not the Genesis step in progress.

| method | args | result |
|---|---|---|
| `env.get_env_meta` | - | `{"task", "seed", "instruction", "backend", "dt", "substeps", "view_size", "agentview", "wrist_offset", "wrist_fov_deg", "step_m", "workspace" {min, max}, "z_floor_m", "max_move_m", "lift_m", "empty_width_m", "objects"[, "layout", "visible_px"]}` |
| `env.reset` | kw `seed=null` (default: the launch seed) | `[obs, {"instruction", "seed"}]`; refuses (error) when the front camera does not show the task object |
| `env.step` | `action` float[4] `[dx, dy, dz, gripper]` (m, base frame; +1 open / -1 close), one control step | `[obs, 0.0, success, false, {"success"}]` |
| `env.chunk_step` | `actions` float[N,4], kw `return_all_frames=false` | `[obs or list[obs], reward[n], terminated[n], truncated[n], {"success"[, "cancelled"]}]`, n = executed actions (stops at success or `stop`) |
| `env.move_delta` | `delta_xyz` float[3] (m), kw `gripper` "open"/"close"/null (first, holding still), `return_frames=false`, `record=false` | obs + `{"commanded_m", "moved_m", "decisions", "control_steps"[, "frames" (both views side by side, one per decision), "steps" (`record`: one obs per control step with "action" float32[4], the step as `env.step` takes it: the commanded TCP point minus the TCP before it, and the gripper), "cancelled"]}` |
| `env.set_gripper` | kw `open` bool, `return_frames=false`, `record=false` | obs + `{"control_steps"[, "frames", "steps" (as `env.move_delta`), "grasp_empty" (a close ending at or below `empty_width_m`), "cancelled"]}` |
| `env.state` | - | the obs without images (no stepping) |
| `env.render_camera` | `camera_name="agentview"` or `"wrist"`, `depth=false` | rgb uint8[256,256,3] as the model sees it, or `[rgb, depth_m float32[256,256]]` |
| `env.get_camera_meta` | `camera_name="agentview"` | `{"intrinsic_K" 3x3, "extrinsic_cam2world" 4x4 (OpenCV), "width", "height"}` |
| `env.back_project` | `camera_name`, kw `pixels` [[row, col], ...] | list of `[x, y, z]` (world, m) or null where the depth is missing |
| `env.get_task_language` | - | str |
| `env.ground_truth_poses` | kw `names=null` | poses of the task objects (`cube`) |
| `code.api` | kw `tier=null` | from the robot's manifest (`code.api`, above) |

### gym-bridge-env (`robots/gym_bridge/env_server.py`)

One Gymnasium (or classic gym) environment, no batch dimension, every call on the main thread. `--env`
is a registered id (`--import` names the modules that register it, repeatable or comma-separated;
`module:EnvId-vN` imports the module first) made with `--kwargs` (a JSON object) as keyword
arguments, or `module:callable`, called with them. It is made with `render_mode="rgb_array"` unless
`--no-render` (a constructor that takes no `render_mode` is called without it). The action is one of
the environment's own space: Box (a flat list of `size` numbers inside `low`..`high`), Discrete (one
integer from `start` to `start + n - 1`), MultiDiscrete (one integer per entry) or MultiBinary (0 or 1
per entry); another space stops the start. Every action is checked before anything steps: a wrong
length, a number outside the bounds by more than 1e-6, a non-integer where integers are required or
a non-finite number is an error and nothing steps (inside the tolerance a Box action is clipped,
never beyond it). Success is the environment's own signal by `--success` and latches for the
episode: `auto` (the info's `success`, else `is_success`, else the episode's return against the
registered `reward_threshold`, else unknown), `info:<key>`, `reward>=<x>` (one step's reward),
`return>=<x>`, `terminated` or `none`. A return (`return>=<x>` and `auto`'s threshold) is the
episode's total reward and is judged on the step that ends the episode, never on the running sum. The episode ends when the environment terminates or truncates
it, or at `--max-steps` (0: the environment's own limit); after that every stepping call is an
error. Each observation is a packet `{"state", "reward", "return", "env_steps", "success",
"success_known", "terminated", "truncated", "ended", "info"[, "images"]}`: `state` is the observation
without its images (a dict keeps its keys; an array of at most 64 numbers is listed, a larger one is
`{shape, dtype, min, max, mean}`), `images` the rendered frame (`render`, when the environment
renders) and every top-level uint8 HxWx3|4 entry of the observation of at least 8x8 (an observation
that is one such array is the camera `obs`), as RGB; `info` keeps up to
32 keys, not the `_`-prefixed ones. `--embodiment` (arm by default) names what the environment
drives for `env.describe` (the manifest's variants). `stop` interrupts `env.chunk_step` before each
action (`stopped: "cancelled"`). `--limits FILE` (YAML, or JSON when it ends in `.json`; the file's top level is the
spec) holds every action of `env.step` and `env.chunk_step` to the shared declarative filter
(`components/limits.py`) after the space's check and before anything steps: a Box action's `action_low` /
`action_high` and `action_max_delta`, its largest change from the episode's previous action (each action of a chunk
from the one before it; the episode's first action has none). `--limits-mode refuse` (the default) makes an action
outside them an error and nothing steps; `clamp` steps it clamped to them. Another key, another space, lists of
another length than the action, bounds that miss the space and `clamp` on an integer Box stop the start. With
`--limits` each packet has `"limits": {"mode", "clamped", "refused"}`, what the filter did in the episode (a clamped
action counts once it stepped, a refused one before the error). The packet a call of `env.step` or `env.chunk_step`
returns (with `return_all_frames`, its last) has `"limits_applied": [{"index", "action", "reason"}]` when the filter
clamped an action of the call that stepped, one entry per such action: its place in the call (0 for `env.step`),
the action as it stepped (flat) and the filter's reason; `env.state` never has it.

`--backend isaaclab` serves one environment of an Isaac Lab task instead (`robots/gym_bridge/isaaclab_backend.py`).
The Kit app starts first, headless on the one visible GPU (cameras, and Isaac Lab 3's Kit viewport visualizer, when it
renders; `PI_EMBODIED_KIT_ARGS` adds Kit arguments); `isaaclab_tasks` and `--import` register the ids; `--env` is the
task, made with one environment; `--kwargs` set fields of its config (nested objects for nested fields;
`scene.num_envs` stays 1). The observation, the reward and the flags are the environment's own in numpy; the info is
the termination terms (all false at a reset; a `success` term is `auto`'s success); `action_doc` adds the action
terms in words; `env_max_steps` is the task's episode length in steps; the `render` frame is the viewport camera. Isaac Lab resets an environment inside the step that ends
its episode, so that step's observation is the next episode's first. A failure once Kit is up ends the server with
exit code 1.

| method | args | result |
|---|---|---|
| `env.get_env_meta` | - | `{"task", "env", "seed", "instruction", "policy_task" (the task a learned policy gets, as lerobot-eval reads it: `--instruction`, else the environment's `task_description`, else its `task`, else ""), "action_space" {"type": box \| discrete \| multi_discrete \| multi_binary, "size", ...}, "action_doc", "cameras", "state_keys", "max_steps" (null: the environment's own), "env_max_steps", "success_rule", "success_doc" (the rule in words, for the planner), "reward_threshold", "embodiment", "kwargs", "imports", "backend" (gym or isaaclab), "gym", "limits" (`{"mode", "file", "sha256"}` of `--limits`, or null)}` |
| `env.reset` | kw `seed=null` (default: the launch seed) | `[packet, {"seed", "instruction"}]`; the same seed gives the same start |
| `env.step` | `action` (the space's) | `[packet, reward, terminated, truncated, info]` |
| `env.chunk_step` | `actions` (1 to 200 actions), kw `return_all_frames=false` | `[packet or list[packet], rewards[n], terminated, truncated, {"executed", "info"[, "stopped": "success" \| "terminated" \| "truncated" \| "--max-steps N" \| "cancelled"]}]`, n = executed actions; every action is checked before the first steps |
| `env.state` | - | the packet without images (no stepping) |
| `env.observation` | - | the environment's whole observation for a policy (no stepping), neither summarised nor split: a dict observation by key (nested dicts kept, a tuple's parts by their index), any other as `{"obs": array}` |
| `env.render_camera` | `camera_name="render"`, `depth=false` (RGB only: `depth=true` is an error) | rgb uint8[H,W,3] |
| `env.get_camera_meta` | `camera_name="render"` | `{"camera", "width", "height", "intrinsics": null, "extrinsics": null, "depth": false}` |
| `env.verdict` | - | `{"success", "source": "simulator", "rule" (the rule that gave the verdict), "known", "return"}` |
| `env.get_task_language` | - | str: `--instruction`, else the environment's own (`instruction`, `task_description`, `language_instruction`), else its name |
| `code.api` | kw `tier=null` | from the robot's manifest (`code.api`, above) |

### nav-sim-env (`robots/nav_sim/env_server.py`)

One navigation episode in AI2-THOR (`robots/nav_sim/ai2thor_env.py`): ObjectNav (find an object of the target type)
or PointNav (reach a goal point). RoboTHOR's LoCoBot in a RoboTHOR scene, iTHOR's agent in the others; 0.25 m moves
and 30 degree turns and tilts, off the simulator's grid and with the LoCoBot's action noise off, so a move follows
the heading exactly and a seed replays. The episode is drawn from `--seed`: the
start among the reachable positions with a path of at least 1 m to the goal, the heading in 30 degree steps, and
ObjectNav's target type among the RoboTHOR challenge's types the scene has unless `--target` names it. The server is
the gym bridge's facade over that environment (`env.reset`, `env.step` and `env.chunk_step` over the six action
indices, `env.state`, `env.verdict` and code mode are the bridge's) with the navigation methods below. Success is
judged by the simulator at `env.stop_here` and nowhere else: an object of the type visible within 1 m (ObjectNav),
within 0.2 m of the goal (PointNav). The episode also ends, as a failure, after `--max-steps` actions (500).

The observation is the camera's RGB image (`rgb`) and the numbers `pose` (metres to the right of the start heading,
metres ahead of the start, degrees turned right), `horizon` (the camera tilt, down positive) and, for PointNav,
`pointgoal` (metres to the goal, degrees to turn right to face it). The info carries `last_action_success` and
`collided`. Nothing an observation or a program receives tells how far the goal is; the ending step's info and
`env.nav_metrics` carry the record.

| Method | Arguments | Returns |
|---|---|---|
| `env.get_env_meta` | - | the bridge's meta with `"task"` (objectnav or pointnav), `"scene"`, `"target"` (the episode's type; "" for PointNav), `"backend"` (ai2thor), `"success_distance"`, `"step_m"`, `"turn_deg"`, `"look_deg"`, `"fov_deg"`, `"simulator"` |
| `env.move_ahead` | `distance` (metres, a multiple of 0.25, at most 5; default 0.25) | `[observation, rewards, terminated, truncated, {"executed", "stopped"?, "info"}]`; stops at the first blocked step (`stopped: "collided"`) |
| `env.turn` | `direction` (left or right), `degrees` (a multiple of 30, at most 180; default 30) | as `env.move_ahead` |
| `env.tilt_camera` | `direction` (up or down) | as `env.move_ahead`; a tilt past the camera's limit fails (`last_action_success: false`) |
| `env.stop_here` | - | as `env.move_ahead`: the episode ends (`stopped: "terminated"`), the observation's `success` is the verdict |
| `env.render_camera` | `camera_name` (rgb), `depth` | the RGB image, uint8 `[H, W, 3]`, or the depth along the view axis in metres, float32 `[H, W]` |
| `env.get_camera_meta` | `camera_name` (rgb) | `{"camera_name", "height", "width", "intrinsic_K", "extrinsic_cam2world", "depth": true, "fov_deg"}`; the pose is in the episode's frame: x right of the start heading, y ahead of it, z up from the start |
| `env.nav_map` | `pixels` (4 to 32 a cell; default 16) | with `--map`: `{"cell_m", "free_cells", "occupied_cells", "extent" {"right", "ahead"}, "agent" {"right", "ahead", "heading"}, "frontiers" [{"right", "ahead", "cells"}], "frames", "image"}`: the floor map of the episode so far and its picture from above, the start heading up (free white, occupied black, unknown grey, the trail blue, frontiers green, the agent red); a program gets it without the image |
| `env.go_to` | `right`, `ahead` (metres in the episode's frame), `max_actions` (1 to 200; default 60) | with `--map`: as `env.move_ahead`, with `"arrived"`, `"at"`, `"goal"` (the cell aimed at: the free cell within 0.5 m of an occupied point) and `"plans"`; `stopped` is `no_path`, `blocked` (8 plans did not get there), `max_actions`, the episode's end or `cancelled` |
| `env.scene_graph` | `types` (a list of object type names; default all) | with `--scene-graph`: `{"objects" [{"name", "type", "right", "ahead", "height", "first_seen", "last_seen", "in_view"}], "relations" [[name, "on", name]], "types" {type: count}, "step"}`: the objects the episode's camera has shown so far |
| `env.scan` | `beams` (1 to one per pixel at the frame's centre; default one per degree), `sectors` (1 to `beams`; default 5, or `beams` when fewer) | with `--scan`: `{"angles_deg", "ranges_m", "fov_deg", "max_range_m", "band_m", "body" {"radius_m", "top_m"} or null, "source": "depth", "step", "sectors" [{"from_deg", "to_deg", "min_m"}], "nearest" {"range_m", "angle_deg"} or null, "ahead_m", "blind_m", "low_m", "status"}`: the planar range scan of the current depth frame over the camera's horizontal field of view |
| `env.back_project` | `row`, `col`, or `row_range` + `col_range` (+ `height_min` / `height_max`), or `pixels` [[row, col], ...] | with `--back-project`: `{"pixel", "right", "ahead", "height", "distance_m"}`, where a pixel of the current image is: the pose's metres, the height above the floor, the distance over the floor from the agent; a window: `{"mode": "region", "right", "ahead", "height", "distance_m", "n_valid"}`, the median of what it shows; `pixels`: a list of `[right, ahead, height]` or null; `{"error"}` where there is no depth |
| `env.nav_metrics` | - | `{"success", "spl", "path_length", "shortest_path_length", "distance_to_goal"}`: pi's record of the episode (SPL: success weighted by the shortest path's length over the longer of it and the path taken); not a program's primitive |

With `--map` the server keeps a floor map (`robots/nav_sim/mapping.py`) and `env.get_env_meta` reports `"map": true`.
The map is built only from what the episode gave: each depth frame back-projected with the camera's intrinsics and
pose into 0.25 m cells (floor seen: free; something 0.15 to 1.5 m above the floor: occupied, which wins; at least 3
points a cell; nothing beyond 5 m), the cells the agent stood in (free) and the cells a blocked move aimed at
(occupied). A frontier is a group of free cells, none of them stood in, that touch unknown ones. `env.go_to` plans
the shortest 4-connected path over free cells, through unknown ones at three times the cost when it must, and walks
it with the episode's own actions; a blocked move or a newly seen obstacle on the path makes it plan again.

With `--scene-graph` the server keeps a graph of the objects the camera has shown (`robots/nav_sim/scene_graph.py`)
and `env.get_env_meta` reports `"scene_graph": true`. It is ground truth about what was seen: the simulator renders
its instance segmentation with each frame, and an object enters the graph when its mask covers at least 150 pixels
of a frame, with the simulator's type and position for it (in the episode's frame, the height above the floor) and
the simulator's receptacle relation to other seen objects. The floor is left out. What the camera has not shown is
not in it.

With `--scan` the server reads a planar range scan from each depth frame (`robots/nav_sim/scan.py`) and
`env.get_env_meta` reports `"scan": true`. It covers the camera's horizontal field of view only (about 75 degrees for
the LoCoBot, 106 for iTHOR's agent at 400x300), not 360 degrees. Each beam's range is the horizontal distance from the
camera to the nearest back-projected point 0.15 to 1.5 m above the floor (the map's obstacle band) whose bearing falls
in the beam, null when none is within 5 m; angles are degrees right of the heading, and a tilted camera gives the
ranges a level one gives where it still sees the band. The LoCoBot's camera tilted down sees the robot's own base: in
a RoboTHOR scene the points within 0.25 m of the camera, horizontally, and at most 0.3 m above the floor are left out,
and `body` says so (`{"radius_m": 0.25, "top_m": 0.3}`; null in an iTHOR scene, whose agent never sees itself).
`ahead_m` is the robot's path: of the points the ranges are read from, those at most 0.2 m to the side of the heading,
the nearest distance along it, null when none is; it is read from the points, not the beams, so every `beams` gives
the same `ahead_m` and `status`. The camera sees the path's whole width only from 0.2 / tan(fov / 2) m ahead (about
0.26 m on the LoCoBot, 0.15 m on iTHOR's agent). `blind_m` is how far ahead, along the heading, no height of the band
is in the camera's view, from its pitch, its height and its vertical field of view (0 when the camera sits within the
band and sees the horizon, null when no band height is in view within 5 m). `low_m` is the lowest height above the
floor the camera sees 0.35 m ahead along the heading, from the same three (0 when its lowest ray meets the floor
before that or points straight down or past it, null when no band height is in view there): an obstacle lower than
that within 0.35 m ahead is not in the scan, the blind zone of any scan read from a depth camera, and tilting the
camera down lowers it. `status` is `unknown` while `blind_m` is null or beyond 0.35 m, else `blocked` when `ahead_m`
is within 0.35 m (one 0.25 m move plus the body in front of the camera), `slow` within 0.5 m, `clear` otherwise, which
says nothing of what the camera cannot see. Every observation's numbers then carry `scan`, the summary (`sectors`,
`nearest`, `ahead_m`, `blind_m`, `low_m`, `status`) of its own frame, without the ranges or `body`, which is the same
in every observation of a run.

A named GPU (`--cuda-device`, else the deployment's) is AI2-THOR's `gpu_device`, which it maps to its Vulkan device
with `vulkaninfo`; `CUDA_VISIBLE_DEVICES` is cleared for the Unity process.

### ros2-bridge-env (`robots/ros2_bridge/env_server.py`)

One reach-goal episode of a ROS 2 robot through rosbridge: the server speaks rosbridge's v2 JSON protocol over its
websocket (`--rosbridge`, default `ws://127.0.0.1:9090`; `robots/ros2_bridge/rosbridge.py`, the `ros2-bridge` extra's
websockets) and needs no ROS itself. The ROS graph runs outside it, an attach runtime: `setup_robostack.sh start` runs
turtlesim and rosbridge_server from RoboStack. It keeps ROS's logs in its workspace: `ROS_HOME`, unless set, is
`<workspace>/ros-home`. It keeps DDS discovery on the host: `ROS_AUTOMATIC_DISCOVERY_RANGE`, unless set, is
`LOCALHOST`, so graphs on other hosts of the network (domain 0 by default) neither join the graph nor see it. A
profile (`--profile`: a bundled name, `turtlesim`, or a JSON file; `robots/ros2_bridge/profile.py`) names the robot's
four roles by their ROS 2 names and types: `cmd_vel` (a velocity topic and the fields of its forward speed and yaw
rate), `pose` (a pose topic: x, y and a yaw or a quaternion), `reset` and `teleport` (services); and its control rate,
workspace box, default speeds and limits. Names are ROS 2's only (`pkg/msg/Type`); an unknown key, a missing role, a
default speed above its cap and `real: true` stop the start (real profiles need the hardware lock and the motion gate,
not yet supported). A fifth role is optional: `navigate`, the action of a navigation stack that drives the robot to a
pose, such as Nav2's:

```json
"navigate": {
	"action": "/navigate_to_pose", "type": "nav2_msgs/action/NavigateToPose",
	"x": "pose.pose.position.x", "y": "pose.pose.position.y", "orientation": "pose.pose.orientation",
	"frame": "pose.header.frame_id", "remaining": "distance_remaining", "frame_id": "map"
}
```

`frame_id` is the frame the profile's pose topic is in (for Nav2 a pose in `map`: odometry in another frame would put
the goal and the workspace in different places). The bundled profile has no such role, and nothing changes without it.

`env.reset` calls the reset service, teleports the robot to a start drawn from the seed and waits for a pose there;
the goal is drawn from the same seed unless `--goal X,Y` names it (both at least 1 m inside the workspace, at least
2 m apart): the same seed gives the same episode. Success is judged at `env.stop_here` and nowhere else, on a fresh
pose: reached at most `--tolerance` (0.3 m) from the goal. The episode also ends, as a failure, after `--max-steps`
(40) moves and turns; after that every motion call is an error.

A move streams velocities at the profile's rate (turtlesim: 20 Hz), closed loop on the pose topic, and each one
through the shared limit filter (`components/limits.py`): the profile's `max_linear_mps`, `max_angular_radps` and
`command_expiry_s`, or those of `--limits FILE` (these keys only, `command_expiry_s` among them, and each cap at least
the profile's default speed: a file that caps one below it stops the start before rosbridge is reached; the box is the
profile's workspace). The call's own speed is checked before anything moves: under `--limits-mode refuse` (the
default) a speed above a cap is an error and nothing moves; under `clamp` it runs at the cap. Each velocity is stamped
with the time its pose arrived, and one older than `command_expiry_s` is not sent: under `refuse` the move ends there
(`stopped: "limits: ..."`), under `clamp` that tick sends a zero. A reply has `"limits_applied": [{"index": 0,
"action": [m/s, rad/s], "reason"}]` when the filter clamped a velocity the call sent (signed as it ran: a clockwise
turn's yaw rate is negative), one entry per velocity, and every packet has `"limits": {"mode", "clamped", "refused"}`,
what the filter did in the episode (a motion call counts once). A move from or to a point outside the workspace, a
move or `env.stop_here` on a pose older than `command_expiry_s`, and a move or turn whose distance at its speed takes
more than 120 s (so that no call outlives the 600 s its caller waits) are refused before anything moves. A lost link
makes `healthz` fail and every call that moves an error; nothing reconnects. There is no camera and no raw action
space: no `env.step`, `env.chunk_step`, `env.render_camera` or `env.get_camera_meta`.

The stack behind `env.navigate_to` plans and drives by itself, so its velocities do not pass this server's filter. The
server watches the pose instead, at the profile's rate, and cancels the goal when the robot leaves the workspace, when
the pose is older than `command_expiry_s`, when the pose shows a speed more than a fifth over `max_linear_mps` or
`max_angular_radps` over half a second (counted under `refused`), at a stop, and after 300 s. That comes after the
fact: the stack's own limits belong in its configuration. A goal whose cancellation the stack does not confirm within
10 s is reported so (`stopped: "...; the navigation stack did not confirm that it stopped"`) and
ends the episode: nothing else may command a robot the stack may still be driving.

The packet: `{"state": {"pose": {"x", "y", "heading_deg"} or null, "pose_age_s", "goal": {"x", "y"}}, "env_steps",
"success", "success_known", "terminated", "truncated", "ended", "limits"}`; metres in the pose topic's frame, the
heading counter-clockwise from +x.

| method | args | result |
|---|---|---|
| `env.get_env_meta` | - | `{"task": "reach_goal", "profile", "profile_file", "profile_sha256", "rosbridge", "seed", "start" {x, y, heading_deg}, "goal" {x, y}, "goal_given", "tolerance", "max_steps", "instruction", "success_doc", "rate_hz", "workspace" {min, max}, "speeds" {linear_mps, angular_radps}, "topics" {cmd_vel, pose}, "services" {reset, teleport}, "navigate" (the action's name or null), "real": false, "limits" {"mode", "file", "sha256"} (the profile's file, or `--limits`)}`: the launch seed's episode (`--seed`, the one `env.reset` without a seed starts), whatever seed an earlier reset ran |
| `env.reset` | kw `seed=null` (default: the launch seed) | `[packet, {"seed", "instruction"}]` |
| `env.state` | - | the packet |
| `env.move_ahead` | `distance` (m, above 0, at most 15), kw `speed=null` (m/s; null: the profile's) | forward along the heading it starts with, slowing over its end and holding that heading: the packet with `"moved": {"distance_m"}`, and when it ended early `"stopped"` (`stop` with `"cancelled": true`, `timeout`, `workspace`, `no pose`, `link down (...)` or `limits: ...`) |
| `env.turn` | `degrees` (not 0, at most 180 either way; positive counter-clockwise), kw `speed=null` (deg/s) | in place: as `env.move_ahead`, with `"moved": {"turned_deg"}` |
| `env.navigate_to` (a profile with `navigate`) | `x`, `y` (m, inside the workspace), kw `heading_deg=null` (null: the direction from here to the point) | a goal for the navigation stack: the packet with `"moved": {"distance_m" (from the start, as the crow flies), "navigation" (the action's status: `succeeded`, `aborted`, `canceled`, ...; `refused`; `unknown`)[, "remaining_m"]}`, and `"stopped"` when it did not arrive |
| `env.stop_here` | - | a zero velocity, then the packet with `"distance_m"`: the episode ends (`ended: "terminated"`) and `success` is the verdict |
| `env.verdict` | - | `{"success", "known", "source": "pose", "rule", "distance_m" (where it stopped, else the latest pose's), "tolerance_m"}` |
| `env.get_task_language` | - | str: the goal and the tolerance in words |
| `code.api` | kw `tier=null` | from the robot's manifest (`code.api`, above); `code.run`'s run fields are `steps`, `success`, `obs` (the packet) and `frames` (none) |

`env.describe`'s `control_hz` is the running profile's `rate_hz`, whatever the profile's name.

### robosuite-env (`robots/robosuite/env_server.py`)

CaP-X's seven robosuite tasks (`robots/robosuite/tasks.py`: `Lift`, `Stack`, `Restack`, `Wipe`,
`NutAssemblySquare`, `TwoArmLift`, `TwoArmHandover`) on upstream robosuite 1.5 with Pandas under the
BASIC composite controller's OSC_POSE (the OpenETA convention; not CaP-X's joint-position
controller), its own venv (the `robosuite` extra conflicts with LIBERO's robosuite 1.4).
`Restack` is robosuite's Stack with two 4 cm cubes and the green one placed on the red one at reset.
`arm` is `robot0` or `robot1` on the two-arm tasks and omitted on one arm; `Wipe`'s sponge gripper
has no fingers (no gripper command, action dim 6). Every observation is `{"agentview" uint8[512,512,3]
(the task camera: `robot0_robotview`, or CaP-X's overhead `agentview` on the two-arm tasks), "wrist"
uint8[512,512,3] (`robot0_eye_in_hand`), per arm "<arm>_eef_pos", "<arm>_eef_quat" (xyzw),
"<arm>_joint_pos", "<arm>_gripper_qpos", "<arm>_gripper_width", "<arm>_gripper_command", "success",
"success_step", "truncated", "env_steps"}`; images are upright. `success` is robosuite's
`_check_success` (Restack: refused while both cubes are more than 0.04 m above the table, CaP-X's
rule), latched at its first control step; the episode keeps stepping after it. Object poses leave the
server only through `env.ground_truth_poses`: `env.raw_obs` holds the robots' state alone, and the
handover task renders no instance segmentation.

| method | args | result |
|---|---|---|
| `env.get_env_meta` | - | `{"task", "seed", "env", "arms", "gripper", "action_dim", "controller", "camera", "wrist_camera", "camera_size", "max_episode_steps", "max_move_m", "language", "capabilities" {segment, reach, grasp...}, "box" [xmin, xmax, ymin, ymax], "z_floor", "z_ceiling", "table_z"}` |
| `env.reset` | - | `[obs, {"language"}]`; reseeds the global numpy / Python RNGs (robosuite 1.5's samplers draw from them) with the episode seed, then settles 20 steps with the grippers open |
| `env.step` | `action` float[action_dim] (per arm: 6 OSC_POSE deltas in [-1, 1], then the gripper, +1 close / -1 open) | `[obs, reward, success, truncated, state]` |
| `env.chunk_step` | `actions` float[N, action_dim], kw `return_all_frames=false` | `[obs or list[obs], reward[n], success[n], truncated[n], info]`; stops at `stop` (`info.cancelled`) |
| `env.move_to` | `target_xyz` float[3] (m, world), kw `arm`, `quat_xyzw` or `rotvec` (a world-frame turn applied to the current orientation), `gripper` "open"/"close"/null (set first), `tol_m=0.005`, `tol_rad=0.03`, `step_m=0.02`, `step_rad=0.2`, `max_steps=100`, `record=false` | `{"obs", "info": {"ok", "arm", "target_xyz", "final_eef_pos", "final_dist_m", "final_rot_err_rad"?, "steps_used", "success", "cancelled", "frames" list[uint8[256,256,3]] (the task camera every 4 steps), "steps"? (`record`: per control step "agentview" and "wrist" uint8[256,256,3], the obs's state fields and "action" float32[action_dim], the composite action sent)}}`; refuses (error, nothing moves) a target more than `--max-move` (0.3 m) away, outside the table box (footprint + 0.1 m, widened 0.15 m around each arm's start), below `z_floor` (table + 0.005 m; Wipe: table - 0.02) or above `z_ceiling`, and with `--ik` an unreachable one |
| `env.move_delta` | `delta_xyz` float[3] (m, world), kw as `env.move_to` | as `env.move_to` |
| `env.set_gripper` | `close` bool or "open"/"close", kw `arm`, `steps=15`, `record=false` | `{"obs", "info": {"ok", "arm", "gripper", "gripper_width", "steps_used", "cancelled", "frames"[, "steps"]}}`; the fingers stop early once they no longer move |
| `env.state` / `env.get_state` | - | the obs without images plus `home_eef_pos`, `table_z` (no stepping; `get_state` as plain lists) |
| `env.raw_obs` | - | robosuite's `robot*_` observations only |
| `env.render_camera` | `camera_name="agentview"` or `"wrist"`, `height=512`, `width=512`, `depth=false` | upright rgb uint8[H,W,3], or `[rgb, depth_m float32[H,W]]` |
| `env.get_camera_meta` | `camera_name`, `height=512`, `width=512` | `{"camera_name", "height", "width", "intrinsic_K" 3x3, "extrinsic_cam2world" 4x4 (robosuite's, for the upright image), "depth_metric": true}` |
| `env.get_observation` | - | `{"agentview", "wrist": {"rgb", "depth", "intrinsic_K", "extrinsic_cam2world"}}` at 512 px plus `get_state`'s fields |
| `env.back_project` | `row`, `col`, kw `camera="agentview"` | `{"camera", "pixel", "world_xyz"}` through the current depth |
| `env.segment` | `prompt`, kw `camera`, `min_score=0.2` | SAM3 (`--sam3`) mask: `{"found", "score", "box", "mask" bool[512,512], "n_pixels", "centroid_rowcol", "world_xyz"}` |
| `env.get_task_language` | - | str |
| `env.ground_truth_poses` | kw `names=null` | poses of robosuite's task objects (`cube`; `cubeA`, `cubeB`; `SquareNut`, `RoundNut`, `peg1`, `peg2`; `pot` + `pot_handle0` / `pot_handle1`; `hammer` + `hammer_handle`; Wipe's dirt markers) |
| `env.preview_reach` | `pos`, `quat_xyzw=null`, kw `arm` | the `--ik` reach preview (robot model `panda_libero`), or the `unknown` answer without it |
| `code.api` | kw `tier=null` | from the robot's manifest (`code.api`, above) |
| `code.run`, `code.helpers` | as libero-env (Code mode, above) | robosuite-env's run fields: `steps`, `success`, `success_step`, `obs`, `frames`; the server requires its RPC token |

`stop` interrupts `env.move_to` / `env.move_delta` / `env.set_gripper` between control steps
(`info.cancelled`) and `env.chunk_step` between actions.

### robotwin-env (`robots/robotwin/env_server.py`)

`action_type` is `"qpos"` (14-D) or `"ee"` (16-D, eef16).

| method | args | result |
|---|---|---|
| `env.get_env_meta` | - | `env_runtime_contract(...)` (`robots/robotwin/contract.py`) |
| `env.reset` | - | `[obs, info]`; `info` has `instruction`, `instruction_source`, `requested_seed`, `robot_state`, `episode_status` |
| `env.step` | `action` float[14 or 16], kw `action_type="qpos"` | `[obs, reward, terminated, truncated, info]` |
| `env.chunk_step` | `actions` float[N,14 or 16], kw `action_type`, `return_all_frames=false` | `[obs or {"frames", "final"}, rewards[executed], terminated[executed], truncated[executed], info]`; `info.executed_actions`, `info.cancelled` when stopped |
| `env.render_camera` | `camera_name` in head/left_wrist/right_wrist, `depth=false` | rgb, or `[rgb, depth float (NaN = no hit)]` |
| `env.get_camera_meta` | `camera_name` | `{"intrinsic_K", "extrinsic_cv", "cam2world_gl", "width", "height"}` |
| `env.get_task_language` | - | str |
| `env.move_to` | `arm` left/right, `xyz`, kw `quat=null` (wxyz; default keep), `gripper=null`, `substeps=25` (0 = every planned waypoint), `return_policy_frames=false` | cuRobo plans the eef pose, the qpos waypoints run as one chunk: the motion report `{"completed", "requested_steps", "executed_steps", "stop_reason" (native_success / budget_exhausted / cancelled / completed / runtime_failure / plan_failed), "plan_status", "waypoints", "final_eef_xyz", "final_dist_m", "info" (the chunk's `robot_state`, `episode_status`, `executed_actions`), "frames" (head, one per action)[, "policy_frames", "per_step" {reward, terminated, truncated}]}` |
| `env.rotate_wrist` | `arm`, `delta_yaw_deg`, kw `gripper=null`, `substeps=25` | `env.move_to` about world z at the same eef xyz, plus `requested_delta_yaw_deg` |
| `env.set_gripper` / `env.release` | `arm`, `val` (release: default 1.0), kw `steps=10` | the gripper ramped linearly over `steps` native actions: the motion report plus `gripper_val` |
| `env.solve_ik` | `position` float[3], `quaternion_wxyz` float[4], `arm` | `{"status", "joints" float[6] or null}`: the end of cuRobo's planned path (RoboTwin exposes its planner, not a bare IK) |
| `env.traj_plan` | `start_pose_wxyz_xyz` float[7], `end_pose_wxyz_xyz` float[7], `arm` | `{"status", "trajectory" float[N,6] or null}` from the current joints (the start pose must be the current eef pose) |
| `env.move_to_joints` / `env.move_along_trajectory` | `joints` float[6] / `trajectory` float[N,6], `arm`, kw `gripper=null` | one native qpos action per target: the motion report plus `final_joints` |

The env worker runs torch with deterministic algorithms (`CUBLAS_WORKSPACE_CONFIG=:4096:8`) and cuRobo's
L-BFGS step on torch ops instead of its fused CUDA kernel, so cuRobo returns the same plan for the same
start and target (about 150 ms per plan instead of 50), and `env.reset` reseeds the worker's global
Python, numpy and torch RNGs with the episode seed. The same actions then give bitwise-identical
transitions and frames in any process and after any number of resets.

### robodojo-env (`robots/robodojo/env_server.py`)

One RoboDojo task (Isaac Sim 6.1 / Isaac Lab 3.0, `robodojo-isaac61.patch`) on its two ARX X5 arms, as
RoboDojo's own `EvalEnv` with one env (RoboDojo's heterogeneous parallel simulation is not used). The seed
is an eval layout id (`Assets/Eval_Layout/RoboDojo/arx_x5/<eval_seed>/<task>_<n>.json`). Every motion is
RoboDojo's `take_action` (one 25 Hz control step, counted against the task's `step_lim`, judged by its
`is_episode_end`). Poses are `[x, y, z, qw, qx, qy, qz]` in the env frame; grippers are normalized, 1 open
.. 0 closed. An observation is `{"head", "left_wrist", "right_wrist" uint8[480,640,3], "arms": {"left"|
"right": {"eef_pos", "eef_quat_wxyz", "joints", "joints_command", "gripper", "gripper_command"}},
"success", "ended", "truncated", "score", "env_steps", "step_lim", "seed"[, "policy_frames"]}`;
`score` is RoboDojo's (1 on success, else its partial-credit tiers / 100). `code.api` serves its manifest (above).

| method | args | result |
|---|---|---|
| `env.get_env_meta` | - | `{"task", "seed", "eval_seed", "dimension", "layouts", "eval_num", "robot", "env_cfg_type", "control_hz", "step_m", "depth", "instruction", "step_lim", ...}` |
| `env.reset` | `seed` (layout id; default `--seed`) | `[obs, {"instruction", "seed"[, "error"]}]`; a second reset relaunches the simulation (RoboDojo's main.py); an unstable layout sets `error` and refuses motion |
| `env.step` | `action`: RoboDojo action dict (`<arm>_arm_joint_state` 6, `<arm>_ee_joint_state` 1, or `<arm>_ee_pose` 7) | `[obs, score, success, truncated, {"success"}]` |
| `env.chunk_step` | `actions` (list of action dicts), `return_all_frames` | `[obs (+ "frames"), success, truncated, {"executed", "success"[, "cancelled"]}]` |
| `env.get_obs` | `depth` | RoboDojo's native observation dict (what XPolicyLab reads) |
| `env.move_to` | `arm`, `xyz`, `quat_wxyz`, `gripper`, `return_frames` | obs + `{"moved_m", "final_error_m", "waypoints", "executed", "control_steps"[, "stopped", "frames"]}` |
| `env.move_delta` | `arm`, `delta_xyz`, `gripper`, `return_frames` | as `env.move_to`, plus `commanded_m` |
| `env.rotate_delta` | `arm`, `yaw` (rad, + counter-clockwise from above; clipped to 0.8) | as `env.move_to`, plus `commanded_yaw`, `yaw`[, `clipped`] |
| `env.set_gripper` | `arm`, `value` | obs + `{"control_steps"}` |
| `env.go_home` | `return_frames` | obs + `{"control_steps"}` (both arms to their reset joints) |
| `env.solve_ik` | `position`, `quaternion_wxyz`, `arm` | 6 joint angles (cuRobo IK from the current joints; raises without a solution) |
| `env.move_to_joints` | `joints` (6), `arm`, `gripper`, `return_frames` | obs + `{"moved_m", "final_joint_error_rad", "waypoints", "executed", "control_steps"[, "cancelled", "frames"]}` (joint-space, 0.05 rad per control step) |
| `env.traj_plan` | `start_pose_wxyz_xyz` (the current pose), `end_pose_wxyz_xyz`, `arm` | joint waypoints [N, 6], N <= 100 (cuRobo `plan_path`, else IK along a line); nothing moves |
| `env.move_along_trajectory` | `trajectory` [N, 6], `arm`, `gripper`, `return_frames` | as `env.move_to_joints` |
| `env.back_project` | `pixels` [[col, row], ...], `camera_name` "head" | `{"frame": "env", "xyz": [[x, y, z] | null, ...]}` from the same step's depth |
| `env.get_camera_meta` | `camera_name` "head" | `{"intrinsic_K", "extrinsic_cam2world" (OpenCV, camera to env), "width", "height", "frame"}` |
| `env.render_camera` | `camera_name` head / left_wrist / right_wrist | uint8[H,W,3] |
| `env.state` | - | the observation without images |
| `env.set_recording` | `on` | the current Flywheel frame (`{head, left_wrist, right_wrist, state, action}`, 14-vectors) or null; while on, every result carries `policy_frames` |
| `env.ground_truth_poses` | `names` | `{"frame": "env", "poses": {label: {pos, quat_xyzw}}}` of the layout's labelled objects |
| `code.run`, `code.helpers` | as libero-env (Code mode, above) | robodojo-env's run fields: `steps` (control steps), `success`, `ended`, `truncated`, `obs`, `frames` (head images, at most 128); a program never receives images or `score`; the server requires its RPC token |

### robolab-env (`robots/robolab/env_server.py`)

One RoboLab (Isaac Lab) task on a Franka + Panda hand under relative IK. The motion primitives
hold the orientation at the reset pose by a per-control-step correction in the IK's rotation
slots; `env.rotate_delta` turns that hold's reference about the base vertical (+yaw = right-handed
about +z, counter-clockwise seen from above) and runs the hold with zero translation until the
heading is reached. Each observation is `{"agentview" uint8[H,W,3], "wrist" uint8[256,256,3]
(fingertips at the top), "eef_pos" float32[3], "eef_quat_wxyz" float32[4], "tilt_deg", "yaw_deg"
(from the reset heading), "gripper_width", "gripper_command", "success", "terminated",
"truncated", "env_steps"[, "subtask"]}`. `code.api` serves the primitive manifest
`packages/embodied/src/primitives/manifests/robolab.json`.

`--back-project` (off by default) adds `env.back_project(row, col)`, the base-frame xyz (`eef_pos`'s frame) of a pixel
of the front image, with `row_range` + `col_range` (+ `z_min` / `z_max`) and `pixels` as metaworld-env's
(`utils/back_projection.py`). The wrist camera has no calibration here and is not offered.

| method | args | result |
|---|---|---|
| `env.get_env_meta` | - | `{"task", "seed", "instruction", "instruction_type", "subtask", "robot", "step_m", "command_gain", "steps_per_decision", "gripper_hold_steps", "settle_steps", "episode_length_s", "control_hz", "ik_scale", "output_dir", ...}` |
| `env.reset` | - | `[obs, {"instruction"}]` (opens the gripper, settles, latches the orientation hold) |
| `env.step` | `action` float[7] `[dx, dy, dz, drx, dry, drz, gripper]` (raw relative IK, no hold) | `[obs, 0.0, terminated, truncated, {"success"}]` |
| `env.chunk_step` | `actions` float[N,7], kw `return_all_frames=false` | `[obs or list[obs], terminated, truncated, info[, "cancelled"]]` |
| `env.move_delta` | `delta_xyz` float[3] (m, base frame; refused beyond 0.3 m), kw `gripper` "open"/"close"/null, `return_frames=false` | obs + `{"commanded_m", "moved_m", "decisions", "control_steps"[, "frames" (agentview per decision), "cancelled", "error"]}` |
| `env.rotate_delta` | `yaw` float (rad about base +z; clipped to 0.3), kw `return_frames=false` | obs + `{"requested_yaw", "commanded_yaw", "yaw" (executed, measured), "moved_m" (drift), "decisions", "control_steps"[, "clipped", "frames", "cancelled", "error"]}` |
| `env.state` | - | the obs without images (no stepping) |
| `env.render_camera` | `camera_name="agentview"` or `"wrist"`, `depth=false` | the latest frame, or `[rgb, depth_m float32]` (each camera's `distance_to_image_plane`, 0 = no hit, turned like the rgb) |
| `env.get_camera_meta` | `camera_name="agentview"` | `{"intrinsic_K" 3x3, "extrinsic_cam2world" 4x4, "width", "height"}` |
| `env.get_task_language` | - | str |
| `env.ground_truth_poses` | kw `names=null` | the scene's object poses (behind pi's `--privileged`) |

### behavior-env (`robots/behavior/env_server.py`)

One BEHAVIOR-1K 2025-challenge activity on the R1Pro in OmniGibson (Isaac Sim), the primitives
of OmniGibson's StarterSemanticActionPrimitives (cuRobo plans) run one control step at a time.
`--task` is the activity (`robots/behavior/tasks.py`: CaP-X's `turning_on_radio`,
`picking_up_trash`, then the other 48), `--seed` its pre-sampled instance id, `--gpu-id` the
simulator's GPU (`OMNIGIBSON_GPU_ID`). Each observation is `{"head", "left_wrist", "right_wrist"
uint8[S,S,3], "<camera>_depth" float32[S,S] (m), "base_pos" float32[3], "base_quat_xyzw"
float32[4], "base_yaw", "eef": {left/right: {"pos", "quat_xyzw", "gripper_width"}}, "success"
(the BDDL task's own termination), "q_score" (BEHAVIOR's partial credit: goal predicates newly
satisfied over all, 1 on success), "goals": {"satisfied", "total"}, "terminated", "truncated",
"env_steps", "privileged": {"in_hand": {left, right: object name or null}, "picked"}}`.
`privileged` is what only the simulator knows (OmniGibson's grasp state and CaP-X's
pick_up_*_reward judgement, a reference field, never success); the pi robot shows `in_hand` to the
planner only under `--privileged` and records `picked` in `robot_result.reference`. Every
primitive's result is the observation plus `{"primitive", "ok", "phase", "steps"[, "error"
(OmniGibson's ActionPrimitiveError or a stuck primitive; nothing more moved), "cancelled"]}`.

| method | args | result |
|---|---|---|
| `env.get_env_meta` | - | `{"task", "task_index", "seed", "instruction", "scene_model", "instances", "robot", "cameras", "image_size", "grasping_mode", "max_steps", "gpu_id"}` |
| `env.reset` | - | `[obs, {"instruction", ...}]` (reloads the instance, settles, latches the goal predicates and object heights) |
| `env.step` | `action` float[action_dim] (the R1Pro's full action vector) | `[obs, 0.0, terminated, truncated, {"success"}]` |
| `env.chunk_step` | `actions` float[N,action_dim], kw `return_all_frames=false` | `[obs or list[obs], terminated, truncated, info[, "cancelled"]]` |
| `env.navigate_to_pose` | kw `x`, `y`, `yaw` (world, m / rad; refused beyond 5 m) | obs + primitive report + `{"goal", "reached_pos", "reached_yaw", "distance_left_m", "yaw_left_rad"}` |
| `env.move_hand` | kw `arm` left/right, `position` float[3], `quat_xyzw=null` (default: the current orientation; refused beyond 1.5 m of the base in xy) | obs + report + `{"arm", "eef_pos", "eef_quat_xyzw", "distance_left_m", "gripper_width"}` |
| `env.move_hand_delta` | `arm`, `delta_xyz` float[3] (m, BASE frame: +x ahead, +y left, +z up; at most 0.1), kw `yaw=0` (rad about world +z; at most 0.3), `gripper=null` ("open" / "close" first) | as `env.move_hand` (a zero step without a gripper command settles in place); the units' primitive |
| `env.grasp_object` | kw `arm`, `position`, `quat_xyzw=null`, `pregrasp_offset_m=0.1` | obs + report (phases open, pregrasp, close/approach, settle, lift) + `{"grasping_mode", ...as move_hand}` |
| `env.open_gripper` / `env.close_gripper` | kw `arm` | obs + report + `{"arm", "gripper_width"}` |
| `env.get_robot_position` | - | `{"pos", "quat_xyzw", "yaw", "eef": {left/right: {"pos", "quat_xyzw"}}}` (no stepping) |
| `env.state` | - | the obs without images |
| `env.raw_obs` | - | `{"proprio", "joint_positions", "joint_names"}` (no task state: the BDDL low-dim observation is privileged) |
| `env.render_camera` | `camera_name="head"`, `left_wrist`, `right_wrist`, kw `depth=false` | rgb uint8[S,S,3], or `[rgb, depth_m float32[S,S]]` |
| `env.get_camera_meta` | `camera_name` | `{"camera", "intrinsic_K" 3x3, "extrinsic_cam2world" 4x4, "convention": "opengl" (looks along -Z, +Y up), "width", "height"}` at the current pose |
| `env.get_task_language` | - | str (the challenge's task description) |
| `env.ground_truth_poses` | kw `names=null` | poses of the task's BDDL object instances (`task.object_scope` names) |
| `code.api` | kw `tier=null` | from the robot's manifest (`code.api`, above) |

### humanclaw-env (`robots/humanclaw/env_server.py`)

One HumanClawBench rollout at a time (HumanCLAW @c4f9351, profile `paper_fullval_v1`) over the
release's own evaluator objects: Habitat + Half-Physics, the motion diffusion model, the trajectory
recorder, and with `--metrics` the paper metric recorder (metrics.json), with `--video` the ego/exo
writers. `--output-root` is the evaluator's layout (`<scene>_ep<id>_<category>/rollout_NN`),
`--cuda-device` the GPU (sets CUDA_VISIBLE_DEVICES, as the release's dispatcher), `--max-steps` a
smoke-only cap. Every call runs on the main thread (Habitat contexts are not thread-safe); Habitat is
closed at `env.finish` and rebuilt by the next `env.reset`. An observation is `{"ego" uint8[448,448,3],
"instruction", "step", "max_steps", "done", "stopped", "episode": {scene_id, episode_id,
object_category, rollout, key, output_dir}}` plus `"proprioception"` (measured self-motion: `turned_left_deg`,
`horizontal_displacement_m`, `height_from_start_m`) only when `env.reset` asked for it; body and object
states never leave the server. pi's robot (`packages/embodied/src/robots/humanclaw`) drives one
decision per `env.record_decision` + `env.step`; the `env.<skill>` methods are the manifest's code
primitives (served as `code.api`, no `code.run`), each one `env.step` of the SkillCall HumanCLAW's
own parser (`_chooser_action`) makes of the action name.

| method | args | result |
|---|---|---|
| `env.get_env_meta` | - | `{"profile", "compute_metrics", "save_video", "device", "output_root", "agent_asset", "max_steps"}` |
| `env.list_episodes` | kw `subset="one"` (`one`, `val100`, `fullval`, a JSON episode list) | `[{scene_id, episode_id, object_category}, ...]` in the release's order |
| `env.reset` | kw `episode="one"` (`one`, `val100:<i>`, `fullval:<i>`, `<list.json>:<i>`, `<scene>_ep<id>_<category>` or `{scene_id, episode_id, object_category}`), `rollout=0`, `proprioception=false` | the first observation (an unfinished earlier rollout is closed first: replay written, no metrics) |
| `env.record_decision` | kw `decision` (the planner/verifier record: `raw_plan`, `action`, `planner_skill`, `verifier`, `stages`), `find_observation=null` | `{"step", "written": [stepNNN_*.json]}`; the metric recorder gets the decision with the target pixels of the image the model saw |
| `env.step` | kw `skill` (one of the eight), `cond`, `action_name`, `action_id`, `reasoning` | the observation plus `{"action", "action_text", "collision": {"collided": bool} (metric mode; `{}` otherwise)}`; `stand` commits the pose and ends the episode; a decision nobody recorded counts as one |
| `env.walk_forward` `speed="slow"`, `env.turn` `direction, degree`, `env.side_walk` `direction, distance`, `env.step_back` `distance`, `env.step_climb_up`, `env.step_climb_down`, `env.sit` `height`, `env.stand` | as the manifest's parameters (clamped by HumanCLAW's parser) | as `env.step` |
| `env.metric_observation` | - | `metric_find_observation()` of the image last returned; `{"available": false, ...}` without `--metrics` |
| `env.finish` | - | `{"episode", "steps", "active_stop", "metrics" (the paper summary: success variants, collision scalars, jerk, cost; null without `--metrics`), "metrics_path", "videos"}`; unloads the motion model, writes the artifacts, closes Habitat |
| `env.ground_truth_poses` | kw `names` (ignored) | `{"frame": "habitat_world_y_up", "targets": [{object_name, object_id, center}], "human_root": {"pos", "quat_xyzw"}}` (behind pi's `--privileged`) |
| `env.render_camera` | `camera_name="ego"` | `{"rgb": uint8[448,448,3]}` (the image last returned) |
| `env.get_camera_meta` | `camera_name="ego"` | `{"camera_name", "resolution", "fps", "frames_per_step": 15}` |
| `env.get_task_language` | - | str (the episode's instruction) |
| `env.chunk_step` | - | an error: HumanCLAW steps one skill per decision |
| `code.api` | kw `tier=null` | from the robot's manifest (`code.api`, above); there is no `code.run` |

### franka-env (`robots/franka/env_server.py`)

| method | args | result |
|---|---|---|
| `env.get_env_meta` | - | `{"ok", "action_dim", "action_scale", "use_relative_frame", "backend", "capabilities"}` |
| `env.reset` | - | `{"ok", "info", "robot_state", "states"}` (moves the arm) |
| `env.get_robot_state` | - | `{"raw_base_state", "action_dim", "action_scale", "use_relative_frame"}` |
| `env.get_observation` | - | live camera frames: `main_images`, `extra_view_images`, `main_depths`, `extra_view_depths` (empty dict on camera failure) |
| `env.get_camera_meta` | - | RLinf camera metadata + `observation_camera_map`, or `{"error", "error_type"}` |
| `env.move_delta` | `delta_xyz` float[3] (m, base frame) | `{"ok", "requested_delta_xyz_base", "start_tcp_pose", "final_tcp_pose", "final_error_m", "steps_used", "states"[, "cancelled"]}` |
| `env.rotate_delta` | `delta_rpy` float[3] (rad) | `{"ok", "requested_delta_rpy_base", "start_tcp_pose", "final_tcp_pose", "final_error_rad", "steps_used", "states"[, "cancelled"]}` |
| `env.set_gripper` | kw `open` bool | `{"ok", "target_gripper_open", "steps_used", "robot_state", "states"[, "cancelled"]}` |
| `env.chunk_step` | `actions` float[N,action_dim], kw `return_all_frames=false` | `{"observation", "terminated", "truncated", "info"[, "cancelled"]}` |
| `env.preview_reach` | `xyz` float[3] (m, base frame), kw `quat_xyzw=null` (null = the current TCP orientation) | reach preview (see libero-env); with `--ik`, `env.move_delta` / `env.rotate_delta` refuse an unreachable end pose |
| `env.open_gripper` / `env.close_gripper` | - | `env.set_gripper`'s result (open / closed) |
| `env.get_object_pose` | `object_name`, kw `return_bbox_extent=false` | `[position, quaternion_wxyz (identity), extent or null]`, base frame, from `env.segment` (`--sam3`) and depth through the hand-eye calibration |
| `env.sample_grasp_pose` | `object_name` | `[position, quaternion_wxyz]` of a TCP pose: `env.plan_grasp`'s best candidate, or without a grasp server the object's median point with the current orientation |
| `env.goto_pose` | `position`, `quaternion_wxyz`, kw `z_approach=0` | the last leg's result + `legs`, `reached`: rotate_delta then move_delta legs within pi's limits, at most 8 per call, the route checked before the first |
| `env.home_pose` | - | `env.goto_pose` to the TCP pose of the last `env.reset` |
| `env.solve_ik` / `env.traj_plan` | (`--ik`) pose; start and end poses (wxyz + xyz) | 7 joints / `[N, 7]` joint waypoints (nothing moves) |
| `env.move_to_joints` / `env.move_along_trajectory` | (Polymetis with `--ik`) `joints` float[7]; `trajectory` float[N,7] | refused unless every joint turns at most `limits.max_joint_step_rad` per call and the forward-kinematics TCP path stays within pi's limits and the workspace; a stop-polled joint stream |

### franka-polymetis-env (`robots/franka_polymetis/env_server.py`)

The franka-env methods, argument and result shapes, on a Polymetis NUC (Show-Harness's
stack). Differences: `env.get_env_meta` / `env.get_robot_state` report `action_dim`,
`action_scale` = null and `backend: "polymetis"`; `env.chunk_step` always errors (no VLA
action space); `states` is null. `env.move_delta` / `env.rotate_delta` refuse (error, nothing
commanded) a call beyond `limits.max_move_m` / `max_rotate_rad` or ending outside the
workspace box / below `z_floor_m`; results add `target_tcp_pose` and, for a descent that
travelled < 70% of the command, `descent_blocked`, `descent_travelled_m`, `note`.
`env.set_gripper` adds `gripper_width_m` and, when a close ends at or below
`gripper.empty_width_m`, reopens and reports `grasp_empty: true, ok: false`. `env.reset`
opens, lifts, moves to `reset.begin_joints` and returns `{"ok", "info", "robot_state",
"states"}`. `env.get_camera_meta` has the franka-env layout (`cameras.<name>.intrinsic_K` of
the letterboxed image, `raw_color_intrinsics`, `letterbox`, `observation_camera_map`).

Both franka servers' `env.get_env_meta` carry `backend` and `capabilities`: `{"backend",
"has_vla", "cameras" (observation key -> camera), "has_depth", "workspace" {min, max} | null,
"z_floor_m", "table_z_m", "max_move_m", "max_rotate_rad" (per-call limits the server
refuses beyond; null = none), "servo_step_m", "servo_step_rad", "empty_grasp_reopen_m"}`.

#### Perception primitives (`--sam3 <url>`, `--unidepth <url>`; `utils/perception.py`)

Both franka servers compose the model servers over their *current observation*: the frames
the last `env.get_observation` returned (the client's latest state step). Without the flags
none of these methods exist; `capabilities.perception` = `{"segment": bool, "enhance_depth":
bool}` says which are on, and `code.api` lists them (the manifest's entries that require `sam3` /
`unidepth`) only then. `camera` is `"wrist"` (main) or `"third_person"` (extra_0).

| method | args | result |
|---|---|---|
| `env.segment` | `camera="wrist"`, kw exactly one of `prompt` / `point` `[row, col]`, `min_score=0.2`, `all=false` | `{"found", "observation", "camera", "count", "detections": [{"id", "rank", "score", "box", "area_px", "centroid_rc", "depth_m", "point_camera" (OpenCV camera frame, m), "mask_png_base64", "prompt", "point", "observation"}], "ids", "invalidated", "overlay"? uint8[H,W,3], "reason"?}` |
| `env.select_detection` | `id` | `{"ok", "detection"?, "error"?, "observation", "ids", "selected", "rejected", "invalidated"}` |
| `env.reject_detection` | `id` | same shape; the id stays resolvable and is listed in `rejected` |
| `env.enhance_depth` | `camera="wrist"` | `{"ok", "observation", "camera", "depth" float32[H,W] (fused, m, 0 = none), "report" {mode `filled` / `mono_only` / `sensor_only`, scale, overlap_pixels, filled_pixels, ...}, "estimate", "invalidated"}` |

Short ids (`d7`) are OpenETA's evidence chain: the planner passes ids, the server resolves
them to the mask and frame they came from (stage 8's grasp and place primitives take these
ids). Every `env.get_observation` invalidates all ids; a stale id is refused with the
observation it belonged to, and `invalidated` on the next perception result lists the ids
dropped since the previous one. Ids are never reused within a server process.
`env.enhance_depth` replaces that camera's depth in the current observation (sensor holes
filled with the UniDepth estimate scaled to their overlap; a camera without depth takes the
estimate as-is), so later `env.segment` calls project through it.

With `--detector` (the env servers that serve `env.detect`; not the Franka ones) there are three more, whose ids and
results are `env.detect`'s. Its value is the URL of a detector server, `given` (the caller finds the boxes) or `sam3`
(`env.segment_at` only). `capabilities.perception.detector` then has the detector's `detect.info` (or `{"provider":
"given" | "sam3"}`) and `sam3_model`, or `error` / `sam3_error` where a server does not answer.

| method | args | result |
|---|---|---|
| `env.detect_objects` | `camera`, kw `phrases` [str], `min_score=null` (the detector's own), `all=false` (the best of each phrase), `masks=false`; with `given`: `boxes` `[{"box" [x0, y0, x1, y1] pixels, "phrase", "score"?}]` and the `observation` they were found on, instead of `phrases` | as `env.detect`, a detection with `phrase`, `text`? and `region`: `mask` (`masks=true`: cut out of the box by SAM 3's box prompt, `mask_score`) or `box` (no mask; `centroid_rc` is the box's centre, `depth_m` the median over its middle third; `plan_grasp` refuses it). `left_out`: boxes past the best 24; `unsegmented`: boxes SAM 3 cut nothing out of |
| `env.segment_at` | `camera`, kw `points` `[[row, col], ...]`, `labels` (1 / 0), `box`, `prompt` (with points: its best mask, corrected), `min_score=0.2`; needs `--sam3` | as `env.detect`, one detection |
| `env.detector_frame` | `camera`; only with `given` | `{"observation", "rgb" uint8[H,W,3], "invalidated"}` |

Every other env server (the simulators, Piper, UR5e) serves the same primitives with the same
`--sam3` / `--unidepth` flags, the segmentation under the name `env.detect` (their own
`env.segment`, where they have one, is the code-mode primitive). The simulators render the
camera (`camera` = the model's view names, e.g. `agentview` / `wrist`, `head` / `left_wrist` /
`right_wrist`) when a primitive first needs it and keep that frame until the next motion, which
also expires the ids; Piper and UR5e read `env.get_observation`'s `images[name]` / `depths[name]`
as the Frankas do. `enhance_depth` fills a camera's sensor depth with the UniDepth estimate scaled
to it, or gives a camera without depth (the Piper and UR5e webcams) the estimate as-is; every
simulator renders sensor depth. ManiSkill's views are oriented and letterboxed: its perception
passes the views' own intrinsics (`view_intrinsics`: the sensor K through the same steps).

`--back-project` (maniskill-env; off by default) adds `env.back_project(row, col, camera="agentview")`, the world xyz
(`tcp_pos`'s frame) of a pixel of the image the model sees, through the same view intrinsics; `row_range` + `col_range`
(+ `z_min` / `z_max`) and `pixels` answer as metaworld-env's (`utils/back_projection.py`). It moves nothing. A scene
without depth (the BridgeData twins) refuses the flag.

### ur5e-env (`robots/ur5e/env_server.py`)

One UR5e over ur_rtde (moveL / moveJ at `limits.speed_mps` 0.25 and `accel_mps2` 0.5 by default),
a Robotiq 2F gripper over the URCap socket (port 63352), and cameras through the shared
`components/cameras` layer (RealSense D400 / L515, webcam, RTSP; `--cameras name=type:source,...`
overrides the config's devices). Poses are the UR base frame; `tcp_pose` is `[x, y, z, qx, qy, qz,
qw]`, `tcp_pose_rotvec` the UR `[x, y, z, rx, ry, rz]`. The config is bound to one arm:
`calibration.arm_id` must equal the controller's serial number (`--print-identity`), and each
camera's hand-eye YAML (written by `robots/ur5e/calibrate.py`, applied by a human) must name the
same arm and, when recorded, the same camera serial. `code.api` serves the primitives of
`packages/embodied/src/primitives/manifests/ur5e.json` (the motion and state methods below; no
privileged tier). pi's `--max-move` / `--max-rotate` arrive at spawn and hold for every caller, on
top of the config's limits (`env.get_env_meta().motion_limits`).

Refusals (error, nothing commanded): a translation beyond `limits.max_move_m`, a turn beyond
`max_rotate_rad`, a target outside the workspace box or below `z_floor_m` (a move from outside
back toward the box is allowed), a tool tilt past `max_tilt_rad`, `env.reset` without
`calibration.begin_joints`, `env.open_gripper` / `env.close_gripper` without a gripper. A motion that is stopped, times
out (`move_timeout_s`, stopL), raises in the driver (stopL, `RuntimeError`) or ends farther than
`move_tolerance_m` / `rotate_tolerance_rad` from its target reports `ok: false` and clears the
setpoint (`raw_base_state.setpoint_pose` is null) so the next command starts from the measured pose.

| method | args | result |
|---|---|---|
| `env.get_env_meta` | - | `{"ok", "robot": "ur5e", "backend": "ur_rtde", "arm_id", "config_path", "cameras", "main_camera", "gripper", "has_begin_pose", "limits", "capabilities" (the franka layout plus `camera_depth` {name: bool} and `arm_id`), "tasks"}` |
| `env.reset` | - | `{"ok", "gripper", "move" {ok, target_joints, final_joints, final_error_rad, final_tcp_pose}, "info", "robot_state", "states": null[, "cancelled"]}` (opens the gripper, moveJ to `begin_joints`) |
| `env.get_robot_state` | - | `{"raw_base_state" {tcp_pose, tcp_pose_rotvec, tool_tilt_rad, joints, joint_speeds, setpoint_pose, gripper_position [width_m], gripper_open, gripper_grasped, gripper_commanded_open, gripper {...}, z_floor_m, robot_status}, "backend", "arm_id"}` |
| `env.get_observation` | - | `{"images" {name: uint8[H,W,3]}, "depths" {name: float32[H,W] m, cameras with depth only}, "timestamps" {name: s}}` |
| `env.get_camera_meta` | - | `{"cameras" {name: {role, mount, has_depth, intrinsic_K 3x3 or null, raw_color_intrinsics, output_resolution, extrinsic {frame "tcp" or "base", matrix 4x4 (camera -> that frame), path, arm_id} or null, camera_type, ...}}, "observation_camera_map", "arm_id", ...}` |
| `env.move_delta` | `delta_xyz` float[3] (m, base frame) | `{"ok", "requested_delta_xyz_base", "start_tcp_pose", "target_tcp_pose", "final_tcp_pose", "final_error_m", "final_error_rad", "steps_used", "elapsed_s", "states": null[, "cancelled", "timed_out", "note"]}` |
| `env.move_pose` | `xyz` float[3], kw `rotvec` float[3] or `rpy` float[3] (extrinsic xyz, rad; converted to a rotation vector) or neither (orientation held) | as `env.move_delta` plus `requested_pose_rotvec`; refused beyond `max_move_m` / `max_rotate_rad` from the current setpoint |
| `env.rotate_delta` | `delta_rpy` float[3] (rad, about the base axes) | as `env.move_delta` with `requested_delta_rpy_base` |
| `env.solve_ik` | `position` float[3] (m), kw `quaternion_wxyz` float[4] (default: the current orientation) | `{"reachable", "joints" float[6] or null, "max_joint_change_rad", "max_joint_step_rad", "reason"}` (the controller's IK, checked with its FK; nothing moves) |
| `env.move_to_joints` | `joints` float[6] (rad) | as the reset's `move` plus `max_joint_change_rad`, `robot_state`; refused whole beyond `limits.max_joint_step_rad` per joint, or when the TCP along the sampled joint path leaves the per-call limits, the workspace or the tilt limit |
| `env.open_gripper` / `env.close_gripper` | - | `{"ok", "target_gripper_open", "object_detected", "steps_used", "gripper_width_m", "robot_state", "states": null[, "gripper_jammed", "grasp_empty", "note", "cancelled"]}`; a close ending at or below `gripper.empty_width_m` with nothing detected reopens (`grasp_empty`); fingers that did not move toward the command and hold nothing are `gripper_jammed` |

### dual-franka-env (`robots/dual_franka/env_server.py`)

Same method names; poses are reported in the `right_base` frame. `arm` is `"left"` or
`"right"`.

| method | args | result |
|---|---|---|
| `env.get_env_meta` | - | `{"ok", "action_dim" (20), "per_arm_dim" (10), "action_scale", "arms", "explicit_reset_only", "perception_cameras", "agent_observation", "projection_views"}` |
| `env.reset` | - | `{"ok", "info", "robot_state"}` |
| `env.get_robot_state` | - | `{"coordinate_frame", "left_arm", "right_arm", "joint_health", "action_dim", "per_arm_dim", "action_scale"}` |
| `env.get_observation` | - | wrapped observation + `raw_camera_frames`, `raw_camera_depths`, `<alias>_images`, `<alias>_depths` |
| `env.get_camera_meta` | - | `{"cameras", "observation_camera_map", "agent_observation", "projection_views", ...}` |
| `env.move_delta` | `arm`, `delta_xyz` float[3] | pose/error report `[, "cancelled"]` |
| `env.rotate_delta` | `arm`, `delta_rpy` float[3] | pose/error report `[, "cancelled"]` |
| `env.set_gripper` | `arm`, kw `open` | `{"ok", "arm", "target_gripper_open", "steps_used", "robot_state"[, "cancelled"]}` |
| `env.open_gripper` / `env.close_gripper` | `arm` | `env.set_gripper`'s result |
| `env.recover_joint_posture` | `reason=""`, `return_to_start=true` | recovery report `[, "cancelled"]` (a tool only: no program reaches it) |
| `env.chunk_step` | `actions` float[N,20], kw `return_all_frames=false` | `{"observation", "terminated", "truncated", "info"[, "cancelled"]}` |

## Model servers

| service | method | args | result |
|---|---|---|---|
| pi05-vla | `vla.predict` | `obs` (openpi wire dict, encoded by the client), `options={"mode": "eval"[, "seed": int]}` | float32 action chunk from openpi's `predict_action_batch`, batch first (LIBERO: 5 steps x 7; dual Franka: 20 x 20) |
| openvla, openvla-oft, gr00t | `vla.predict` | `obs` (the Pi0.5 LIBERO wire dict: `main_images` uint8[1,H,W,3], `wrist_images` uint8[1,H,W,3] or null, `states` float32[1,8], `task_descriptions` [str]), `options={"mode": "eval"[, "seed": int]}` | float32[1, horizon, 7] in LIBERO's OSC action space (gripper -1 open / +1 close), ready for `env.chunk_step`: OpenVLA 1 step, OpenVLA-OFT 8, GR00T its action horizon (16). The adapter does the model's own preprocessing (LIBERO's upside-down frame flipped, OpenVLA's 224 resize / OFT's 0.9 center crop, prompt template) and denormalisation |
| openvla, openvla-oft, gr00t | `vla.reset` | - | `{"ok": true}` (per-episode state; a no-op for these stateless policies) |
| openvla, openvla-oft, gr00t | `vla.info` | - | `{"service", "model" (repo id or path), "revision" (pinned commit hash or null), "suite" (the dataset its actions are un-normalised with: a LIBERO suite, `bridge_orig`, or null), "action_space" (`libero_osc`, or `bridge_ee_delta_euler`: OpenVLA's raw Bridge V2 action, [dx, dy, dz] m, [droll, dpitch, dyaw] rad, open in [0, 1], which the robot's env server translates), "horizon", "action_dim": 7, "wrist": bool}`; the robot records `service model@revision` per tool as `vla` in `robot_result` and refuses a suite or action space it cannot run |
| openpi | `vla.predict`, `vla.reset`, `vla.info` | as the three above | the same wire; the chunk comes from a policy served over openpi's websocket protocol (`--policy`), mapped by an embodiment file (`--embodiment`). `vla.info` adds `"seeded": false`: the protocol takes no seed, and `options.seed` is refused; `model` is `--model` or the address, and `revision` null |
| lerobot-policy | `policy.info` | - | `{"service", "model" (the Hub id or directory), "revision" (the snapshot's commit; a directory's is the flag's or null), "rename", "type" (the policy: diffusion, act, pi0, ...), "lerobot" (its version), "device", "inputs" {name: {"type", "shape"}}, "action" {"shape"}, "n_action_steps"}` |
| lerobot-policy | `policy.check` | `obs` (an environment observation, as `policy.select_action` takes it) | `{"ok", "problems": [str], "provided" {name: shape}}`: the inputs the observation lacks or gives with another shape, by LeRobot's own rule (a state of the input's shape, an image of its channels); nothing runs |
| lerobot-policy | `policy.reset` | kw `seed=null` (0 to 2**32 - 1) | `{"ok": true, "seed"}`: a new episode (the policy's action queue and observation history, its processors' per-episode state); a seed seeds LeRobot's generators first (`set_seed`: Python, numpy, torch, CUDA), as `lerobot-eval --seed` does before its first episode |
| lerobot-policy | `policy.select_action` | `obs` (as LeRobot's gym evaluation reads one: `pixels` uint8[H,W,C] or a dict of cameras, `agent_pos`, `environment_state`, other arrays), `task` str (the instruction; "" for a policy without one), `options={"seed": int}` optional | float32[action_dim], through the checkpoint's own processors (normalised in, unnormalised out); an observation that does not fit is an error before the policy runs |
| rldx-vla | `vla.get_modality_config` | - | `{"video_delta_indices": [int], "hist_maxlen": int}` |
| rldx-vla | `vla.predict` | `obs_dict`, `options` (must not contain `session_ids`; optional `"seed": int`) | dict of action arrays |
| rldx-vla | `vla.reset_session` | - | `{"ok": true}` |
| sam3 | `sam3.segment` | `image_base64` (PNG/JPEG bytes), one prompt: kw `text_prompt` str; `point` `[row, col]`; `points` `[[row, col], ...]` with `labels` (1 on the object, 0 off it; all 1 without); `box` `[x0, y0, x1, y1]` pixels, with or without `points`; or `text_prompt` with `points`, which correct the best text mask; `min_score=0.2`, `all=false` | `{"found", "score"?, "box"?, "mask_png_base64"?, "mask_shape"? [H,W], "reason"?}`; with `all=true`: `{"found", "count", "detections": [{"index", "score", "box"?, "area_px", "mask_png_base64", "mask_shape"}], "reason"?}`, best first, every non-empty mask at or above `min_score` (a point prompt gives SAM3's three multimask candidates; `points` and `box` one mask without `all`, those three with it) |
| sam3 | `sam3.info` | - | `{"model", "prompts"}`: `model` is the checkpoint's file name and the first 16 hex of its SHA-256, computed at the first call (as long as reading the file takes) |
| molmo | `molmo.ground` | `image_base64`, `query` str | `{"point_xy"? [x, y] pixels, "answer", "image_size" [W, H]}` (byte-identical on both backends) |
| molmo (`--model molmopoint`) | `molmo.ground_set` | `images_base64` list of 1-4 base64 PNG/JPEG (Image 1, 2, ... in the prompt), `query` str (the pointing prompt as authored) | `{"points": [{"id", "image_index" (0-based), "pixel_x", "pixel_y"}], "point_count", "answer", "image_sizes" [[W, H], ...], "coordinate_convention"}` |
| unidepth | `depth.estimate` | `rgb` uint8[H,W,3] (or base64 PNG/JPEG), kw `K` 3x3 pinhole intrinsics of that image or null | `{"depth" float32[H,W] metres (0 = none), "confidence"? float32[H,W], "model", "resolution_level", "used_intrinsics", "valid_ratio", "depth_range_m", "inference_s"}` |
| asr | `asr.transcribe` | exactly one of kw `wav_base64` (the WAV file's bytes) or `path` (a WAV on the server's host), kw `language=null` (a code such as `en`; null: the model's own) | `{"text", "segments": [{"start_s", "end_s", "text"}], "language", "duration_s", "gated", "model"}`: 16-bit PCM, mono or stereo (mixed to mono), any rate (resampled to 16 kHz); another encoding, sample width or channel count is an error, so is a data chunk shorter than its header says; a clip whose loudest 20 ms is below `--silence-dbfs` (-50) is gated: the model does not run, and the reply has `gated` true, `model` null and empty `text` and `segments`; a clip the model ran on and found no words in has empty `text` with `gated` false and its `model` |
| embed | `embed.info` | - | `{"model", "dim", "max_tokens"}`: `model` is the model's name and the first 16 hex of a SHA-256 over its weights |
| embed | `embed.encode` | `texts` (1 to 256 non-empty strings), `kind` `query` \| `passage` | `{"vectors" float32[texts, dim] (each of length 1), "model", "cut"}`: `cut` counts the texts longer than the 512 tokens the model reads |
| detector | `detect.info` | - | `{"provider" (`grounding-dino` \| `owlv2`), "model" (its name and the first 16 hex of a SHA-256 over its weights), "box_threshold", "text_threshold" (null for owlv2), "nms_iou"}`: what a call without its own thresholds uses |
| detector | `detect.boxes` | `image_base64` (PNG/JPEG bytes), `phrases` (1 to 32 different strings), kw `box_threshold=null`, `text_threshold=null` (grounding-dino), `all=true` | `{"detections": [{"box" [x0, y0, x1, y1] (pixels of the image sent, clipped to it), "score", "phrase", "phrase_index", "text"? (grounding-dino: the phrase's words at or above the text threshold)}], "provider", "model", "image_size" [W, H], "reason"?}`, best first; `all=false` keeps the best box of each phrase |
| sam3d | `shape.info` | - | `{"model" (the repository and the first 12 hex of the commit its weights were downloaded at), "licence"}` |
| sam3d | `shape.sample` | `rgb` uint8[H,W,3] (or a base64 PNG), `mask` bool[H,W], `depth` float[H,W] metres along the camera's axis (0 = none; at least 50 pixels of the mask need one), `K` 3x3, kw `seed=0` | `{"points" float32[N,3] (the middles of a coarse shape's cells, metres, the picture's camera: x right, y down, z ahead), "cell" float32[3] (the size of one), "pose" 4x4 (that camera from the shape's own frame), "model", "inference_s"}` |
| sam3d | `shape.mesh` | the same | `{"vertices" float32[N,3] (metres, the shape's own frame), "faces" int32[M,3], "colours" uint8[N,3], "pose" 4x4, "model", "inference_s"}`: the shape `shape.sample` gives for the same arguments, worked out |
| ik | `ik.robots` | - | `{"backend": "pyroki" \| "curobo" \| "mujoco", "robots": {name: {"description", "ee_link", "tool_offset_xyz", "arm_joints", "fixed_joints", "home_q", "note", "loaded"[, "lower", "upper"][, "curobo_config", "supported"]}}}` |
| ik | `ik.solve` | `robot` str, `target_pose` (`{"pos": [x, y, z], "quat_xyzw": [...]}` or flat `[x, y, z, qx, qy, qz, qw]`, TCP in the robot base frame, m), kw `seed_q=null` (arm joints, rad) | `{"robot", "q": [arm joints] \| null, "ok", "error" str \| null, "position_err" m, "orientation_err" rad, "solve_ms"}` plus `seeds_tried` (pyroki) or `self_collision_checked` (curobo, mujoco); `ok` needs both errors within `--pos-tol` (5 mm) / `--ori-tol` (0.05 rad) and the joints within limits; `q` on failure is the best attempt |
| ik | `ik.check` | `robot`, exactly one of kw `q` / `path`, kw `obstacles=null` (as `ik.plan`), `margin=0.0` (m) | `{"robot", "backend", "checked", "obstacles", "collision_free", "min_clearance_m" \| null, "clearances", "worst_index", "nearest", "check_ms"}`: PyRoKi's collision capsules or cuRobo's collision spheres against the obstacles |
| ik | `ik.fk` | `robot`, `q` | `{"robot", "pos", "quat_xyzw"}` (TCP, base frame) |
| ik | `ik.plan` | `robot`, `start_q`, exactly one of kw `goal_pose` / `goal_q`, kw `obstacles=null` (list of `{"type": "box", "position", "extent"[, "quat_xyzw"]}`, `{"type": "sphere", "center", "radius"}`, `{"type": "capsule", "position", "radius", "height"[, "quat_xyzw"]}`, `{"type": "halfspace", "point", "normal"}`, each with optional `name` and `fixed`, `{"type": "robot", "robot", "q", "base_pose"}` (another arm, expanded into its cuRobo collision spheres; curobo only), m, base frame), kw `waypoints=20` | `{"robot", "backend", "tcp_path" (TCP poses xyz + xyzw per waypoint, when ok), "path": [[arm joints], ...] \| null, "ok", "error", "plan_ms", "collision_free": bool \| null (null = no obstacles given)}` plus `max_joint_step_rad`, `min_clearance_m` (pyroki) or `status`, `dt`, `obstacles` (curobo); mujoco: `method` (`straight`, `rrt_connect`), `margin_m` (the clearance the path was checked at), `status` when refused, and `times` (s, per waypoint) with `duration_s` when the arm declares its limits |

`lerobot-policy` (`components/lerobot_policy_server.py`, `exec/policy`) loads a LeRobot checkpoint (a Hub id at
`--revision`, or a `pretrained_model` directory) with LeRobot's own code, as `lerobot-eval` does: the policy class
its config names and the pre- and post-processors saved with it. An observation is converted as LeRobot's gym
evaluation converts one (`pixels` to `observation.image`, or `observation.images.<camera>` for a dict of them,
`agent_pos` to `observation.state`, `environment_state` to `observation.environment_state`, any other array to
`observation.<key>`), then renamed by `--rename` (a JSON object, LeRobot's `rename_map`). It runs with lerobot-eval's
numerics (cuDNN autotuning, TF32 matmuls and convolutions) and answers every call on one thread: torch keeps the
tuned kernels per thread, so a server tunes them once, at its first action chunk (about 15 s for a diffusion policy on
an L40S), not at every chunk. A robot's `lerobot_act` tool runs it in closed loop: one
`policy.reset` with the episode's seed plus the call's index, then per step one `env.observation`, one
`policy.select_action` (the task: the gym bridge's `policy_task`) and one `env.step`.

`asr` (`components/asr_server.py`, `obs/audio:asr`) is pi's `--listen` (packages/embodied/src/observation/listen.ts):
the operator's spoken clips, from a recorder's spool folder, as text. It runs faster-whisper (MIT; Whisper on
CTranslate2; 1.2.1 or later, earlier releases fail at import in a fresh venv) in its own venv (`services/setup.sh asr`,
the `asr` extra) with `--model tiny.en` (default), `base.en` or
`small.en`, `--device auto` (a CUDA GPU when CTranslate2 sees one, else the CPU; `cpu` and `cuda` force it), int8 on
the CPU and float16 on a GPU, and faster-whisper's voice-activity filter on: stretches without speech are not decoded.
The weights (`Systran/faster-whisper-<model>`) are fetched by huggingface_hub at the first start (`HF_ENDPOINT` for a
mirror, `HF_HUB_OFFLINE=1` for the cache alone). Its port is 18900 (`services.asr`); the robots that start their own
model servers (behavior, genesis, libero, maniskill, metaworld, robocasa, robodojo, robolab, robosuite, robotwin)
start it with `--serve-models asr` (`ASR_MODEL` and `ASR_DEVICE` pass `--model` and `--device`; `--serve-models all`
includes it only with `--listen`); every other robot (gym_bridge, nav_sim, ros2_bridge, humanclaw, the real ones) has
no `--serve-models` and attaches to a server started by hand, at `services.asr`. Before the model, the server decodes
the WAV itself (RIFF chunks, 16-bit PCM only, stereo mixed to mono), resamples it in numpy (a Kaiser-windowed sinc,
flat to about 6.5 kHz when going down to 16 kHz) and measures the loudest 20 ms frame: below `--silence-dbfs` the clip
is silence and the gate fires (`gated` true): its text is empty, the model does not run, and the reply's `model` is
null. pi records such a clip as skipped `silence`, and one the model ran on without finding words as skipped
`no speech` with the model's name.

`embed` (`components/embed_server.py`) gives pi's `--retrieval dense | hybrid` and `--recall` their vectors
(packages/embodied/src/infra/retrieval.ts): an E5 encoder (`--model`, `intfloat/e5-base-v2` by default: a folder or a
Hub id) in its own venv (`services/setup.sh embed`, the `embed` extra), on `--device auto` (a CUDA GPU when torch sees
one, else the CPU). As the model card says, a text gets `query: ` or `passage: ` in front, the last hidden states are
averaged over its tokens and the mean is scaled to length 1. Its port is 18910 (`services.embed`); the robots that start
their own model servers start it with `--serve-models embed` (`EMBED_MODEL` and `EMBED_DEVICE` pass `--model` and
`--device`; `--serve-models all` includes it only when the run ranks by embeddings), and every other robot attaches to
one started by hand.

`detector` (`components/detector_server.py`) finds boxes for phrases with Grounding DINO or OWLv2 (`--provider`; `--model`
names another model of that family by folder or Hub id) in its own venv (`services/setup.sh detector`), on `--device auto`.
Grounding DINO gets the phrases as one caption, lower case and each ended by a full stop, and a box belongs to the phrase
that holds its highest token, whose probability is the score; OWLv2 gets one query per phrase, `a photo of a <phrase>`.
Two boxes of one phrase that overlap by more than `--nms-iou` (0.5) are one. Its port is 18920 (`services.detector`); the
robots that start their own model servers start it with `--serve-models detector` (`DETECTOR_MODEL` and `DETECTOR_DEVICE`
pass `--model` and `--device`), and the env servers ask it (`--detector`, above).

`sam3d` (`components/sam3d_server.py`) makes a whole mesh of a thing that a picture shows from one side, with SAM 3D Objects,
in its own venv (`services/setup.sh sam3d`; a CUDA GPU with about 18 GB free). The model has no scale of its own: a caller sends
the depth it measured, from which sizes and places are metres, and the model that would guess one is not loaded. One seed
gives one shape. `infra/real2sim` draws several coarse ones from several pictures, holds them against all the pictures it has
and has the best worked out (`scenes/real2sim/shapes.py`). Its port is 18930; no robot starts it. The model's code and weights
are under the SAM License, the weights gated: they are downloaded with the user's own account.

`ik` (`components/ik_server.py`) is an internal dependency of the env servers (`env.preview_reach`,
their motion primitives' reach check and collision-free moves, a Robosuite `move_to`), not an
agent tool; `--backend curobo` is the switch for collision-avoiding plans (MotionGen) and the
dual Franka's arm-arm check (other arms become collision spheres). The Panda's base links
(`panda_link0` / `panda_link1`) keep their cuRobo collision spheres; an obstacle they already
penetrate at the start configuration (a table a mounted arm stands in) is named in that plan's or
check's `excluded_by_base` and carved around the base: the column the base's spheres reach (plus
1 cm) is cut out of it and the rest stays in the world for every other link, so only the
(obstacle, base) pair is excused and an elbow dipping into the table is still a collision; plan and
check see the same pieces. PyRoKi leaves those two links out of world collision (its capsules put
a LIBERO Panda's base 126 mm into the table's box). 未上机验证: the cuRobo base-sphere behaviour
(which obstacles a LIBERO scene excludes, how deep franka_mesh.yml's `link0` spheres, z 0.055-0.115,
sit in the table box) is covered by test_motion_plan.py's fake kinematics, not by a GPU run; a scene
whose table top lies below the base spheres excludes nothing and cuRobo reports
`INVALID_START_STATE_WORLD_COLLISION` for every plan. Robot models:
`panda` (TCP = libfranka's O_T_EE, flange + 0.1034 m; the Frankas' `tcp_pose`), `panda_libero`
(robosuite's `robot0_eef_pos` grip site 0.097 m below `panda_hand`, `robot0_eef_quat`; poses in
the `robot0_base` frame), `ur5e` (TCP = `tool0`), `piper` (TCP = `gripper_base`). Backends:
`--backend pyroki` (default; JAX on the CPU, MIT) solves IK as a least-squares problem from the
seed, the home pose and 6 random restarts, and plans by interpolating the pose and solving each
waypoint from the previous one; with obstacles it adds PyRoKi's collision costs and verifies the
path against them, so it only avoids obstacles locally (no graph search; `ok` is false when the
path penetrates one). `--backend curobo` (GPU, `ik-curobo` extra, Panda and UR5e) uses cuRobo's
IKSolver (self-collision aware) and MotionGen (collision-free trajectory optimisation with graph
seeds; `path` is the interpolated trajectory `dt` apart, or `waypoints` samples of it).
`--backend mujoco` (CPU, `ik-mujoco` extra: MuJoCo, Apache-2.0, and OMPL, BSD-3) serves the arms of `--arms FILE`, each
an MJCF or a record of the asset store; `components/ik_mujoco.py` describes the file. It tries the straight line, and
when that is blocked or out of reach it samples with OMPL's RRT-Connect in joint space, shortens the path and checks
the result again at a spacing that lets nothing thinner than the check pass, against the obstacles, the model's fixed
geometry and the arm itself. A plan that is not found within `--plan-time` (5 s) is refused, with `status`
`INVALID_START_STATE_JOINT_LIMITS`, `INVALID_START_STATE_WORLD_COLLISION`, `INVALID_START_STATE_SELF_COLLISION`,
`IK_FAIL` or `SAMPLING_FAIL`. It steps no simulation, refuses `robot` obstacles (another arm), and knows nothing of an
object in the hand; the timing is a proposal, which no env server executes yet. The first
solve per robot compiles (PyRoKi about 1-2 s; cuRobo's planner warm-up about a minute); `--robots`
(default `panda,panda_libero`) does that before serving.

`molmo_server --model` picks the backend: `molmo2` (default; `allenai/Molmo2-8B`, `molmo.ground`
only) or `molmopoint` (`allenai/MolmoPoint-8B` rev `188130f`, OpenETA's pointing model; the HF ids
are accepted as aliases). `molmo.ground` is its one-image case; `molmo.ground_set` is OpenETA's
Pointing Image Set (`tools/molmopoint_core.py`): one prompt over an ordered set of up to four
images in a single inference, the model's `extract_image_points` tagging each point with the
0-based index of the image it lies in. `MOLMO_CHECKPOINT_PATH` names that backend's weights.
`unidepth_server` serves OpenETA's checkpoint `lpiccinelli/unidepth-v2-vitl14` (`UNIDEPTH_MODEL`
overrides; a local directory works) at `--resolution-level 4`.

LingBot-VLA (`robots/robotwin/vla_server.py`) is the upstream `deploy` WebSocket policy
server: msgpack frames with openpi's numpy extension, server metadata
(`vla_runtime_contract()`) first, then one reply per inference request; `GET /healthz` over
HTTP on the same port. Inferences are serialized through the same one-call lock. An optional
int `seed` key in the observation is removed before the policy sees it and seeds that inference.

A VLA `seed` (int in [0, 2^32)) makes that one inference a function of its inputs: the server
seeds torch (CPU and every CUDA device), numpy and Python `random` for the call and restores
their previous states afterwards. Without it, sampling is unseeded as before. The robots send one
per call (`--vla-seed`, see `packages/embodied/src/planner/vla-seed.ts`) and record it as `vla_seeds` in
the tool result.
