# RoboAgentLab releases

## v1.1.1 — 1 December 2026

A fix found by the first runs of v1.1 with a hosted model.

- **Claude Fable 5.2 with the default camera-frame history** (#85). The model signs its thinking together with
  what came before it and refuses a request that sends the thinking back after different content. The robot base
  replaces older camera frames by a stub in every request (`--keep-images`), so every episode ended at its fourth
  request with `Invalid signature in thinking block`, recorded as a `planner_error`. A reply's thinking now goes
  back only while the frames stubbed before it are those of its own request; `--stateless` sends the reply it
  keeps without its thinking. The session keeps every block. On v1.1 the workaround is `--keep-images 100`.
- The rule goes by the api (Anthropic, Bedrock), not by the model: a Claude model that does not bind its thinking
  loses the replay of earlier thinking too. With the default cut that is every reply's thinking but the first's;
  with `--image-trim-every` a reply keeps its thinking until the next cut.

### Validation

CI (`node`, `services`) passed. With the real endpoint on ManiSkill, default flags: `claude-fable-5-2` ran
PickCube-v1 and StackCube-v1 (tools) and PickCube-v1 (units) to a success, and PickCube-v1 with
`--image-trim-every 4`; `claude-opus-4-5`, which did not show the error, ran 34 turns without one. Bedrock and
`--stateless` were not run against an endpoint. These are a handful of episodes, not a benchmark evaluation.

## v1.1 — 1 December 2026

v1.1 collects the changes on `main` since v1.0 (`git log v1.0..v1.1`) and closes a review of
what a run may claim, read, write and move: real-robot authorisation, code mode and Flash,
the memory and file guard, the planners, the episode's claim and the units verifier, and
replay. Pull request numbers below are of this repository.

### Upgrade notes: behaviour that changes

Read these before running an existing setup on this release.

- **Real-robot env servers always require their RPC token** (#56). Start the server and the client with the same
  `URL#token=HEX`; a real robot's server without a token no longer starts.
- **Code mode refuses programs it cannot isolate** (#66). On a host without the sandbox the run is refused unless
  `PI_EMBODIED_CODE_ALLOW_UNISOLATED=1` is set on purpose. Result rows say `code_isolated`.
- **Flash runs no library code** (#68): a program is run only from `--flash-plan` or the deployment's
  `dirs.flash_plans`; a library program is refused even when named. Views are read beside the plan.
- **MCP server on a real robot** (#80): the confirm file must lie where only the operator can write (outside the
  workspace, temp directories and every directory the host lets the model write). Tickets must be written while the
  server runs. Under Codex full access or auto review every ticket is refused until the server is started again:
  use `PI_EMBODIED_MOTION_CONFIRMED=1` there. The server reads its deployment from the global file only, and
  `--serve` starts only a python and a services tree outside the workspace.
- **Replay** (#74–#77, #81, #82): a replay now stops, with exit code 1 without a UI, where it used to go on from
  a state the recording never had: before a recorded `policy_goal`; at a call the recording does not say the end of
  (no result, or cut by an abort) when recorded motion follows; at a refused finish the verifier lifted before when
  this run's verifier does not lift or has no model. A branched session (`/tree`) with robot calls off the replayed
  branch is refused. A recording with a cut last line now loads.
- **The episode's claim is the first finish that runs** (#65); `finish_verified` describes that finish (#79). A
  second finish in an episode is refused with "The episode is finished."
- **Environment success is `terminated` only** (#71): RoboDojo and robosuite report it; a truncated episode is not a
  success.
- **Memory**: a cell's files are exact names, read-only directories only add, robot memory needs a cell (#70);
  `/memory merge` checks the cell and a refused start writes nothing (#59); the sync and the runtime writers go
  through no symbolic link (#57, #67); `ls` lists links by name (#73); names joined into paths must be one file name
  (#58).
- **Planners**: the ensemble refuses planner models as delegates (#55); stepwise planners and Flash's replay stop
  after another planner's calls (#71, #72); the fallback planner counts its own turns only (#61); a HumanCLAW
  session runs its rollout once (#62); a Flash plan replays once per branch (#69); an unparsed tool call is sent
  back (twice at most), then scored (`planner_unparsed_call`), never rerun as a planner error (#64).
- **Units**: the finish check's lift passes the robot's gates (#78).

### Fixes by area

| Area | PRs |
|---|---|
| Real robots, services | #56 |
| MCP integration (Codex, Claude Code) | #80 |
| Code mode, Flash | #66, #68, #69, #72 |
| Memory and file guard | #57, #58, #59, #60, #67, #70, #73 |
| Planners | #54, #55, #61, #62, #63, #64, #71 |
| Episode claim and units verifier | #65, #78, #79 |
| Replay | #74, #75, #76, #77, #81, #82 |
| CI, tests | #53, #83 |

### Validation

- macOS: `npm run check` and the embodied suite on main `45bcab402` (#78): 1612 tests, 1564 pass, 0 fail, 48 skipped.
- Linux (lab host, Ubuntu 22.04, node 22) on main `fd871d0df` (#82): services 1142 passed, 38 skipped; embodied suite
  1650 tests, 1603 pass, 43 skipped, 4 fail. Three of the four are artifacts of the check script's temp directory
  (they pass with a private temp directory outside the tree); the fourth is a test clean-up hook under node 22,
  fixed in #83.
- CI (`node`, `services`) passed on every merged pull request.

The tests run scripted planners and recorded sessions. This release does not claim a completed
cross-benchmark or real-robot evaluation.

## v1.0 — 20 October 2026

RoboAgentLab makes robot tasks and robotics development accessible through a shared
coding-agent workspace. pi provides the agent loop and persistent sessions; robotics
extensions expose downstream simulation, hardware, perception, planning, and policy
services. Skills explain setup and use, and the same declared capabilities can be
called by agent tools and generated Python programs.

This source release includes:

- Robotics extensions for the simulators and real-arm configurations listed in the
  [quickstart](README.md).
- Service implementations and the shared [RPC protocol](services/PROTOCOL.md).
- Behavior-unit, tool, and code interfaces, with memory, exploration, replay,
  dashboard, and data-export modules.
- Codex and Claude Code integrations through MCP.
- Setup, evaluation, and test utilities.

Use the per-backend documentation for assets, model checkpoints, system dependencies,
and hardware configuration. Docker images remain planned in this release.

The release consolidates the RoboAgentLab changes from
`LV-Robotics-Lab/RoboAgentLab` at `1dca0c21b` into one platform commit on top of pi
at `5ab7fe74c400097b386662205cd93900695b8a71`. pi's upstream history and MIT license
are retained; RoboAgentLab additions use Apache-2.0 as described in [NOTICE](NOTICE).

### Validation

The source snapshot's existing CI built the Node packages and passed the Python
services job. Its Node checks failed because provider-model test fixtures still
referenced `mimo-v2.5-pro` after live model discovery exposed `mimo-v2.6-pro`;
subsequent Node tests were skipped. This release does not claim a completed
cross-benchmark or real-robot evaluation.

The release preparation updates repository links and release documentation without
changing robot runtime code.
