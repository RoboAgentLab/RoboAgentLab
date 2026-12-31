# Modules and paper declarations

The platform runs several papers' methods on the same robots. To keep one implementation per function, a method is
described as a composition of shared modules, and a paper is a declaration of that composition. This page describes
the two files that hold this; nothing here changes how a run behaves.

## The module registry

`src/infra/modules/registry.json` lists the modules, each `<class>/<name>` with a state:

| Class | What it is | Examples |
|---|---|---|
| `env` | an env server and its robot | `env/libero`, `env/robotwin`, `env/franka` |
| `obs` | what the planner can observe; `tier` O1 (sensor), O2 (derived by a model or geometry), O3 (simulator truth) | `obs/rgb`, `obs/segmenter`, `obs/gt_poses` |
| `act` | the surface the planner acts through; `level` A1, A2, A3 | `act/units`, `act/tools`, `act/code` |
| `exec` | what turns the planner's output into motion | `exec/ik`, `exec/vla`, `exec/policy` |
| `loop` | a feature of the planning loop | `loop/verifier`, `loop/finetuned`, `loop/replay` |
| `mem` | state kept within or across episodes | `mem/history`, `mem/lessons`, `mem/skills` |
| `infra` | a pipeline around runs | `infra/eval`, `infra/collect`, `infra/serve` |
| `evo` | what keeps a change for later runs | `evo/memory`, `evo/skill`, `evo/gate` |

States: `exists`; `partial` (the function is in the platform, but not yet behind one contract shared by every
robot); `planned` (named so that declarations can refer to it; no code yet). A reference may name an implementation
after a colon, `obs/segmenter:sam3`; the module is the part before it.

Two modules give the planner image points and are kept apart by who chooses the point. `obs/pointing` is a pointing
model's answer to a phrase: the planner describes a target and Molmo says where it is (`point`, `molmo_point`).
`obs/keypoints` is proposed contact points: candidates for where the gripper should touch, which the planner then
acts on. Its first provider is the units mode's point plugin (`obs/keypoints:vlm`): the planner, a VLM, marks the
points on a camera image itself, and that is all the module name says. The side check is optional
(`--units-point-verify` rounds, 0 for none): with one round or more a side vision call judges each mark on the
marked image and may move it, with 0 no side call is made, and the run records `obs/keypoints:vlm` either way, with
the rounds in its `params`. The module is `partial`: only robots with a units point spec have it (LIBERO), and
candidates proposed from masks, as MOKA draws them, are not here yet.

Each mark comes with the way to it from the gripper in the arm's own units (`MV_BACK 1.4 cm, MV_LEFT 7.1 cm`), again
after every `act`. The mark lies on the surface the camera sees, 2 to 3 cm from the middle of LIBERO's can and bottle,
and the prompt says so. With Qwen3.8-27B (thinking off) on `libero_object` tasks 0 to 2, seeds 0 and 1, no episode
succeeded, with the point plugin or without it. When a mark still came with an offset vector in the base frame, no
close in the six point episodes was left holding anything; with the way in units, four of the six had one that was
(three of the six without the plugin).
Two of those four held the wrong object: the model had marked the butter as the soup, and the side check agreed.

## A paper declaration

`src/infra/modules/papers/<id>.json`, one per paper. It holds no code.

```json
{
	"id": "rpent",
	"paper": { "name": "RPent", "arxiv": "2607.08448", "repo": "RLinf/RPent", "sha": "4d8d37cd", "license": "Apache-2.0" },
	"taxonomy": { "role": "actor", "cell": "O1/A2", "also": ["evolver"] },
	"mode": "native",
	"compose": {
		"env": ["env/libero-pro"], "obs": ["obs/rgbd"], "act": ["act/tools", "act/subgoal"], "exec": ["exec/vla"],
		"loop": ["loop/react"], "mem": ["mem/lessons"], "infra": ["infra/eval"],
		"evo": [{ "module": "evo/memory", "gate": "train_success" }]
	},
	"settings": [{ "preset": "rpent" }],
	"reproduce": [
		{
			"suite": "libero-pro", "metric": "success_rate", "episodes": 800,
			"reported": { "value": 0.9263, "source": "README of RLinf/RPent at 4d8d37cd" },
			"level": "not_run", "measured": null
		}
	]
}
```

Show-Harness's preset reproduces its released `configs/robot_franka.yaml`, which has the affordance (point) plugin
off, so the preset stays without it and the point-on run is a second setting:

```json
"settings": [
	{ "preset": "showharness" },
	{
		"preset": "showharness",
		"flags": { "units-plugins": "recovery,auto_release,proprioception,variable_step,action_chunk,rotation,plan,mem_text,point" },
		"modules": ["obs/back_project", "obs/keypoints:vlm"]
	}
]
```

The point-on run stays a setting of this form, a preset with flags, and is no preset of its own: `--preset` names
remain the released configurations, and the setup wizard lists presets only. The point-on run is started by giving
the flag on top of `--preset showharness`.

- `compose` is the paper's method: every module it uses, planned ones included.
- `mode`: `native` (run from the shared modules), `bridge` (the source repository's own code runs behind an env
  server, a policy server or MCP), `catalog` (declared only).
- `settings` are the `--preset` names that run the paper here (`capx-<tier>` is `--tier <tier>`). A setting may give
  flags on top of its preset, with the modules those flags add: a run of the paper that its released config leaves
  off. The check derives the added modules itself and compares: it runs the record's own derivation
  (`runModules`) for the preset's run with and without the flags, and refuses a setting whose `modules` differ from
  the result in either direction, so `modules` is exactly what the flags add. A declaration names no robot, so this
  works only for a flag whose effect is settled by its value and a table the robots share. `units-plugins` is the
  one flag with such a rule so far (`SETTING_FLAGS`): its names must be units plugins, the preset must run units
  mode, and of the plugins only point changes the record, on the robots with a units point spec that the
  declaration's `env` lists (`POINT_PROVIDES` in `src/modes/units/vocabulary.ts`, which those robots' specs read).
  On LIBERO point adds `obs/keypoints:vlm` and `obs/back_project`, the depth map that turns each mark into a world
  xyz, so `compose` lists both. Any other flag in a setting is refused, a misspelt name included, until a rule for
  it exists; a flag the preset settles is refused with the message the robot gives at start. The listed modules
  must also be in `compose` and in the registry, and not planned.
- `reproduce`: a number the paper reports, with its source, and how far a run here has come: `not_run`, `runnable`
  (an episode ends with the environment's verdict), `protocol` (the paper's suite, episode count and metric),
  `matched` (the measured value agrees with the reported one), or `blocked` with the reason. Every level but
  `not_run` and `blocked` carries `measured` (value, episodes, the run it comes from).
- An `evo` entry names the gate the paper itself uses before it keeps a change: `none`, `train_success`,
  `held_out`, `parent_vs_candidate`, `human`.

## Evaluation suites

`reproduce[].suite` names a file in `src/infra/modules/suites/`, so two works measured on one suite are measured on
the same episodes:

| suite | splits | episodes | score | counts from |
| --- | --- | --- | --- | --- |
| `libero` | the five task suites (130 tasks) | a result names its seeds | successes over episodes | LIBERO |
| `libero-pro` | task and swap perturbations of Spatial, Object, Goal, Long (10 tasks x 10 seeds each) | 800 | successes over episodes | RPent's leaderboard |
| `robotwin` | `demo_randomized`, 50 tasks x 5 seeds | 250 | successes over episodes | the eval script's seed file |
| `robocasa` | Target50: atomic, composite seen, composite unseen | 340 | successes over episodes | the eval script's protocol file |
| `robodojo` | Generalization (standard, random), Precision, Memory, Long-Horizon | 1,700 | equal-weight mean of the four dimensions | RPent's leaderboard |
| `turtlesim-reach` | `reach`: the turtlesim profile, seeds 0 to 19 | 20 | successes over episodes | the ROS 2 bridge's eval script |

A suite gives its robot and env module, the eval script and flags that run it, the result field that says an episode
succeeded, and per split the tasks, seeds and episodes. A count its source does not give is `null` and explained
under `open`. `score(suite, results)` (`src/infra/modules/suites.ts`) combines per-split successes and episodes by
the suite's rule. A declaration that names an unknown suite, or an episode count other than the suite's, fails the
check; a test compares the RoboTwin and RoboCasa suites with the files their eval scripts read.

## Records, eval reports and the revision gate

What a pipeline makes is kept as a record (`src/infra/records.ts`): `{kind, id, digest, parents, produced_by:
{pipeline, params, run}, created, body}`, with `kind` one of `asset`, `scene`, `task`, `checker`, `expert`,
`trajectories`, `annotations`, `dataset`, `reward`, `checkpoint`, `eval_report`, `diagnosis`, `skill`, `memory`,
`harness`, `archive`. `digest` is the SHA-256 of the body's canonical JSON; `id` is `<kind>-<16 hex>` of the body with its
parents, so the same content made from the same records has the same id. A store is a directory (`--store`, else
`$PI_EMBODIED_DIRS_RECORDS`) holding `<kind>/<id>.json`; a record is never rewritten, and its parents must be there
first.

`infra/eval` turns an eval dir into an `eval_report`:

```bash
node packages/embodied/src/scripts/eval-report.mjs <out dir> --suite libero --parent <record> --store <dir>
```

The report holds each cell's verdict (the eval script's `status`: `success` and `failure` are scored, any other is an
invalid episode), steps, turns, tool calls, cost and tokens; the totals; with a suite, each split's rate and the
suite's score. It also holds the composition every episode ran under: the robot, the model, thinking level and
planner kind, the experiment flags (`params` without the cell's and the deployment's), the modules, the auxiliary
models, the code-mode API, the prompt templates, the in-context examples' demos file by digest (`demos`), by digest
the libraries it read (`memory`: the memory library; `skills`: the program library of a Flash replay, or the `--skill-library`; an exploring
run's report names no memory library, as it merges what it learns between cells), by digest the limits file the
actions were held to (`limits`: the gym bridge's `--gym-limits`, the ROS 2 bridge's `--ros-limits`), and by digest the
robot profile file the env server ran (`profile`: the ROS 2 bridge's `--ros-profile`, which `params` names only by its
name or path), and by kwarg name and digest the files a job's environment was made with (`assets`: the `--kwargs` of
the RL and MPC jobs that named a file, below; empty for an eval dir, whose result rows name no such file), and by
digest the user's preferences the prompt showed (`preferences`: `--preferences`, below; null without the flag), and by
digest the harness the runs read (`harness`: `--harness`, below; null without the flag; the folder's path is left out of
`params`, so one harness at two paths compares equal).
Without `--ros-limits` the actions were held to the profile's own limits, and `limits` is null:
`profile` names that file already, so an edited profile differs in `profile` alone, and a switch to or from a
`--ros-limits` file differs in `limits`. A dir whose episodes differ in any of these is refused, as the eval scripts'
own summaries refuse it; an episode that left no result row (the robot refused to start) is an invalid episode
outside the composition. The code versions are listed. `--parent` names the record the episodes ran with (a memory
library, a program library, a harness, a checkpoint).
Results written before `demos` existed, and the reports built from them,
do not compose with later ones: every later result records the `demos-file` flag in its `params`, and theirs lack it.
A report written before `assets` existed lacks the field and compares as one with no assets, which is what it ran
with, so it still composes with a later report that names none, and not with one that names a file. A report written
before `preferences` existed lacks that field and compares as null: its runs read no user's preferences. So does one
written before `harness` existed. The scripted operator's answers (`operator_answers`: `--operator-answers`, below) are
compared by digest too, and the field is in a report only when its runs had the flag; so are the checks of
`--verify-checks` (`verify_checks`).

`infra/diagnose` (`src/infra/diagnose.ts`) turns the same dir into a `diagnosis`: every episode that did not
succeed, with the cause its own records show.

```bash
node packages/embodied/src/scripts/diagnose.mjs <out dir> --text                      # a few lines
node packages/embodied/src/scripts/diagnose.mjs <out dir> --suite libero --store <dir>  # the record, child of the report
```

A failed episode's cause is the first of these its `result.json` shows: `false_success` (the planner finished with
success and the environment's check said no), `no_action` (0 environment steps), `budget_exhausted` (the planner's
tool-call or token budget ran out), `turn_limit` (the turns ran out before a finish), `declared_failure` (the planner
finished with failure), `no_verdict` (the run ended without a finish). An episode that was not scored has its status
as its cause. Signals stand beside the cause: `at_turn_limit`, and from the episode's session file `repeated_call`
(the same call with the same arguments three or more times in a row) and `tool_errors` (at least half of four or more
tool results were errors). Each entry keeps its evidence: what the planner claimed, its summary, steps, turns, and the
session's counts. By itself the record does not say why.

Where a failure began, and whose it was, is asked for:

```bash
node packages/embodied/src/scripts/diagnose.mjs <out dir> --locate --text                        # rules alone
node packages/embodied/src/scripts/diagnose.mjs <out dir> --model <provider/id> --keep <dir>     # and a model on the rest
```

`--locate` adds `origins` to the diagnosis (`src/infra/failure-origin.ts`). Rules read each failure's session, with its
calls numbered from 1, and point at a call: where the errors, the refused arguments or the motions that moved
nothing began that lasted to the end, the first of a run of the same call, the finish that claimed a success that was none, the first error.
They name the responsible part only where the record leaves no other: `environment` for an environment error, `plan` for a
run that never acted or that made one same call to its end, `call_arguments` for arguments refused to the end. A call the end of the run cut off says
nothing. Failures with the same cause, part, rule and tool are one group, counted, most first; `parts` counts the
parts and `tasks` the failures per task. Rules settle few failures: they see that a call ended badly, not that it
went well at the wrong place.

`--model` asks a model about the scored failures the rules did not settle (`--settled`: about all). It gets the task, the
calls with their arguments and results (as many as fit one argument of a command) and at most `--pictures` (12) camera pictures
of the results, picked by rule: around the calls the rules point at, the last and the first, where the gripper changed
or a subgoal was checked, then evenly spaced. It answers as data: whether the episode failed, the earliest call that
went wrong, the part (`perception`, `plan`, `call_arguments`, `execution`, `checker`, `environment`), what happened, the
calls and pictures that show it, and a suggestion; with `--taxonomy <file>` (`{"<name>": "<meaning>", ...}`) also one
of your own kinds of failure. An answer that names a call or a picture it was not given, or that breaks the form, is refused
and asked again with the reason, `--tries` (3) times in all; an episode without an answer keeps the reason instead.
The references are checked, the judgement is not: score it first (Agreement, below). `--blind` does not tell the model
that the episode failed, and asks about the successes too. The text and the pictures go to the model's
provider. `--keep` keeps each question, picture and reply, and `--replies <dir>` answers from such a folder without a
model. A harness proposer reads the origins with `propose-harness.mjs --diagnosis <record>` (Proposing a harness, below).

The methods are those of several catalogued works: a failure explained and placed in time from a summary and frames
(REFLECT, ViFailback), the earliest divergence read from tool traces and sampled frames (RACaP), a taxonomy
that can be replaced (RAPT), failures grouped (SERA, Zetta). None of their code or trained models is here. What
is missing: a diagnosis while the episode runs beyond the critic's (`--critic`), probes that act to find out, and models
trained to diagnose.

`infra/annotate` (`src/infra/annotate.ts`) turns recorded episodes into language-labelled segments, an
`annotations` record:

```bash
node packages/embodied/src/scripts/annotate.mjs <out dir | session.jsonl>... --parent <record> --store <dir>
```

The labels are the planner's own. A segment is one call of a tool that acted on the robot (not a reading tool, the finish, or a file tool on the
memory library), with the sentence the
planner wrote in that turn (300 characters at most; none when it wrote none), the tool and its arguments, the outcome
(`ok` or `error`), the environment's step counter before and after where the robot's results carry one, and how many
reading calls came before it. Each episode carries its robot, task, the instruction where a result gave one, and what
its result said. Only successful episodes are kept unless `--include-failures`; the record lists what was left out
and why.

That is the provider `planner`. Two others cut an episode into subtasks (`src/infra/subtasks.ts`), of a session or of a
raw episode (`--robot`, a directory of `episode_*`; read by the services' `pi_embodied_services/annotate/`):

```bash
node packages/embodied/src/scripts/annotate.mjs <out dir> --provider rules
node packages/embodied/src/scripts/annotate.mjs <raw episodes dir> --provider rules --robot libero --parent <record> --store <dir>
node packages/embodied/src/scripts/annotate.mjs <raw episodes dir> --provider model --model <provider/id> --robot libero --wordings 3
```

Their segments cover the whole episode in order, each from its `start` to its `end`, both inside: calls from 1 for a session, steps from 0
for a raw episode. Each has what ended it, a label and a caption; beside them stand the keyframes, other wordings of the instruction and the
digest of the file they are of. The episodes are only read.

- `rules` cuts where the gripper closed or opened: in a session at the call after which its results say so, in a raw
  episode once the fingers settled after the command changed (three steps at least; which way the command closes is
  taken from the fingers). A raw episode is also cut where the recorded primitive changed and in the middle of a pause (the tool under 5% of its usual speed for
  `--pause` steps, a quarter of a second by default). Segments are at least `--min-length` steps (half a second); of two cuts closer than that
  the gripper's stays, then the primitive's. Labels are the planner's sentence or the primitive's name, else null. The keyframes are the ends of the segments
  and the start. RoboDojo's motors are not named, so its grippers are not found.
- `model` shows a model the rules' cuts, the calls or the measured state, and at most `--pictures` (16) camera pictures, and
  takes its segments, labels, captions, keyframes and `--wordings` rewritten instructions. `--keep-cuts` has it name the
  rules' segments. An answer whose segments overlap, leave a gap or leave the episode, whose keyframes are outside it, or whose
  wordings are too few or repeat is refused and asked again. `--tries`, `--keep` and `--replies` are `diagnose.mjs`'s.

Of the catalogued works, InSight starts its segments at gripper-velocity boundaries and names them with a vision-language
model, NILS lets several heuristics vote on the boundaries and has a model write each segment's instruction, AtomicVLA segments
demonstrations into atomic skills, V2D_Ingestion_Agent has rejected clips annotated again, and ETP-R1 and RoboTwin_2.0
have a model write several instructions per episode. Their code, detectors and prompts are not here.
Labels of regions, rewards or progress, and a tool for a person to label with, are missing.

An export takes the labels as the language of its frames:

```bash
python -m pi_embodied_services.flywheel.cli export-lerobot --robot libero --select <path> --annotations <record.json>
```

Each frame's `task` is then the label of the subtask it is in (the episode's instruction where a segment has none), or
with `--annotation-use rewrite` one of the episode's wordings, taken in turn over the episodes. The record must hold every exported
episode as it is now (by digest), and cover it; the dataset's `meta/flywheel.json` names it. Which episodes are exported is still the admission's.

**Agreement.** `agree.mjs` scores an annotator against given labels before what it wrote is used
(`src/infra/agreement.ts`):

```bash
node packages/embodied/src/scripts/agree.mjs <annotations record> <reference record> --tolerance 10 --text
node packages/embodied/src/scripts/agree.mjs <diagnosis record> <labels.json> --tolerance 2 --text
```

For subtasks: precision, recall and F1 of the cuts (each matched once, within the tolerance) and of the keyframes, the mean best overlap of
the reference's segments, and the share of positions with the same label with Cohen's kappa. For readings of failures, against
`{"labels": [{"id", "failed"?, "began"?, "part"?, "kind"?}, ...]}`: the share that agree and kappa for each field, and how far the call is off;
without a labels file, `failed` of a `--blind` reading against the environment's verdicts. It sets no
threshold. Kappa is null when both sides use one same name throughout.

`infra/admit` (`src/infra/admit.ts`, the services' `pi_embodied_services/admit/`) decides which recorded episodes
may become training data and keeps the decision as a `dataset` record:

```bash
node packages/embodied/src/scripts/admit.mjs sessions <out dir | session.jsonl>... --parent <record> --store <dir>
node packages/embodied/src/scripts/admit.mjs trajectories --robot libero <raw episodes dir> --store <dir>
node packages/embodied/src/scripts/admit.mjs units <rollouts dir> --store <dir>
node packages/embodied/src/scripts/admit.mjs --check <record id | record.json> --store <dir>
```

The record lists every episode with `kept` or `excluded`, the stage and provider that excluded it, the reason and
the episode's content digest; its parameters are the providers that ran with theirs, and its parents the records
the episodes came from. The rules run in the services (`python -m pi_embodied_services.admit`, which prints the same
decisions without a record), in stages; an episode a stage excluded is not looked at again:

| stage | provider | what it excludes | from |
| --- | --- | --- | --- |
| validity | `planner_session` | a session with no result or two, an env or planner error, a reply that left a tool call as text | the planner export's rule (`flywheel/planner_export.py`) |
| validity | `flywheel_episode` | a raw episode whose arrays do not hold the robot's spec | `flywheel/episode.py` |
| outcome | `planner_session`, `environment_success` | an episode the environment did not judge a success (`--include-failures` keeps it), one a person judged (`--include-operator`), a session no model planned (`--include-planner`) | the environment's success flag, as 22 of the 61 catalogued works with an admission step use it |
| quality | `unit_tokens` | a unit-token rollout that breaks the dataset contract (ends on a retreat, no stalled or empty-handed steps) | Show-Harness's `check_dataset.py`, its code (vendored before) |
| quality | `joint_motion` | a joint that jumps more than `--max-joint-jump-deg` between two steps (default 30), or reverses direction in more than `--max-reversal-frac` of its moves (off by default) | the kinds of check in open-evo-wam's action-quality filter; 30 degrees is its number, the method alone is reused |
| quality | `robot_limits` | an episode with an action or joint step that the robot's limits file would refuse (`--limits`) | HALO's motion check has a limits check; here `components/limits.py` decides |
| hygiene | `planner_session` | a run in which simulator ground truth was on offer (`--include-privileged`) | the planner export's rule |
| hygiene | `expert_privileged` | a raw episode of an expert that reads the simulator's state (`--include-privileged`); the stage is in the record only when an episode is marked or the option is given | the mark `infra/gen_expert` leaves (below) |
| hygiene | `eval_overlap` | an episode of a task instance an evaluation holds (`--against <instances.json or eval dir>`) | Real2SimLab's export against evaluation tasks, ActiveMoMa's and Robo-Harness_K1's held-out instances; method only |
| selection | `score_threshold`, `top_share` | a score below `--min-score`, or outside the best `--top-share` (`--score`: a number of a session's result, a trajectory's `return`) | Hermes_Embodied keeps total reward of 0.5 or more, SPARC a score of 0.95 or more, InSight the top 70% of successful demonstrations; no default here |
| dedup | `content_digest` | a second episode with the same bytes (`--keep-duplicates`) | |

A check that did not run must not look as if it had: an option the source does not read is refused, and so is
`--against` when no instance can be compared with an episode (the instances name fields the episode did not record).

The exporters keep what they kept before and read the same rules: the planner export
(`export-planner`) and the LeRobot export call them, the session converter (`sessions_to_sft.ts`) and `infra/annotate`
use the TypeScript outcome rules of `src/infra/admit.ts`, which a fixture written by the services
(`test/fixtures/admit-golden.json`) holds to the Python ones. They differ on purpose and are named apart: an
evaluation's status for the planner export, the result's claim not judged otherwise for teacher sessions, the
result's own `success` for a session read alone. The LeRobot export still stops on an episode that does not hold the
spec, where the admit step leaves it out and goes on. The export's reasons `steering`, `empty` and `no_seed` belong
to its row formats, not to admission. An episode an expert left says so in its metadata (`planner: "expert"`, `expert`,
`privileged`), and the LeRobot export of such episodes counts them in `meta/flywheel.json` (`planners`, `experts`,
`privileged_episodes`); an export without one is as it was.

A trainer takes the record as `ADMIT=<record id or file>` (`finetuned/train.sh`) and checks it before it reads
anything; without one it trains and prints a notice, since recordings made before the admit step have no record.
Not here yet: a model's verdict on an episode (Tether, Zero2Skill, SOAR), admission by replaying the episode in the
simulator (SPAR, REAL; `oxs/replay.py` replays but is not a provider), tournament ranking (MASS, InSight's Swiss
rounds), mixing ratios between rounds (AuraWorld's 2:1), the group filters of RL updates (RUA-R1's equal-reward
groups and invalid-tool masks, which act on rollout groups inside a trainer), a queue for a person's review, and a
check that the files a trainer reads are the ones the record kept (`train.mjs`, below, refuses a LeRobot dataset with
more episodes than the record keeps, and no more).

`--with-tasks` lists each kept episode's task instance (its `robot_task` fields; sessions and trajectories): what an
evaluation of a checkpoint trained on them is compared with. Without it the record is as it was.

`infra/train` (`src/infra/train.ts`, `src/scripts/train.mjs`) starts a trainer you installed, in its own environment,
and keeps the checkpoint it leaves as a record:

```bash
S=packages/embodied/src/scripts
# an imitation policy, or a VLA (--init <weights>), on the flywheel's LeRobot export
node $S/train.mjs --backend lerobot --python <venv>/bin/python --name act-1 --out <run> --data <LeRobot dataset> \
  --dataset <dataset record> --policy act --steps 10000 --save-every 1000 --validation-split 0.1 --select best --store <dir>
# a planner on a LLaMA-Factory dataset, with a flat yaml of yours for the rest
node $S/train.mjs --backend llamafactory --python <venv>/bin/python --name sft-1 --out <run> --data <dir of dataset_info.json> \
  --dataset-name sessions --config lora.yaml --steps 300 --save-every 100 --store <dir>
# RLinf: a planner on task success, a VLA by reinforcement learning, a VLA fine-tuned (LeRobot v2.1 data)
RPENT_ROOT=<RPent> node $S/train.mjs --backend rlinf --stage planner_rl --python <venv>/bin/python --repo <RLinf> \
  --path <RPent> --path <Megatron-LM> --config <name> --init <model> --steps 100 --save-every 10 --name rl-1 --out <run>
node $S/train.mjs --backend rlinf --stage vla_rl --python <venv>/bin/python --repo <RLinf> \
  --config libero_spatial_ppo_openpi_pi05 --init <model> --steps 100 --save-every 10 --name vla-1 --out <run>
node $S/train.mjs verify <checkpoint record> --store <dir>
```

| back end | stage | program | options read at |
| --- | --- | --- | --- |
| `lerobot` | `policy_sft` | `python -m lerobot.scripts.lerobot_train` | v0.7.0, needs its `training` extra |
| `llamafactory` | `planner_sft` | `python -m llamafactory.cli train <run>/<name>.yaml` | 9ce6b663 (`finetuned/setup_llamafactory.sh`) |
| `rlinf` | `planner_rl`, `vla_rl`, `vla_sft` | `examples/{agent/rpent/train,embodiment/train_embodied_agent,sft/train_vla_sft}.py` of its checkout | d45c347e (reproduce/rua-r1) for `planner_rl`, 8b01da94 for the others |

Another version or commit is refused unless `--unpinned`; `--dry-run` prints the command and writes nothing. A setting
the options do not name goes through `--set <key>=<value>` in the trainer's own words; one that uploads, runs elsewhere
or names a secret is refused. The run's account is `<run>/train.json`; `--resume` goes on from the last complete
checkpoint. RLinf's simulators, SAM 3 and task files for `planner_rl` are set up by its own instructions and started
before; its evaluation numbers go to TensorBoard, which is not read, so its checkpoints have no validation number.

The record holds the stage, the program's version, the recipe (settings, configuration digest, seed, the digest of the
starting weights), the data's digest, the step, and every weight file's SHA-256; its parents are the dataset record and,
with `--parent`, the checkpoint it started from, whose files are digested again first. The directory is in
`produced_by`, not in the body. An evaluation of it is an eval report with it as `--parent`. `--validation-split` holds
out a share of the data (episodes for LeRobot; rows for LLaMA-Factory, where steps of one episode fall on both sides:
`--eval-dataset` avoids that), and `--select best` takes the saved step with the lowest loss on it. `--held-out
<instances.json or eval dir>` refuses to train when the data holds one of those task instances, once for each list
(dev, test). `finetuned/train.sh` writes the same record for its adapter when there is a record store.

LeRobot's result is served by `components/lerobot_policy_server.py --policy <the directory verify prints>`, an adapter
by `finetuned/serve.sh`; RLinf's checkpoints are converted first, by RLinf's own scripts.

RLinf reads LeRobot v2.0 and v2.1, and the flywheel writes v3.0. `to-v21` writes a v3.0 dataset again as v2.1, in the
flywheel's environment: the rows, the images' bytes and the videos' packets are the source's, nothing is encoded again,
and the source is only read. `--rename` gives columns the names a training configuration reads:

```bash
python -m pi_embodied_services.flywheel.cli to-v21 <dataset> --output <dir> --rename observation.images.agentview=image \
  --rename observation.images.wrist=wrist_image --rename observation.state=state --rename action=actions
```

These are the names RLinf's LIBERO configuration reads by default. A name is all that changes: whether the state and the
action mean what a configuration takes them to mean (rotation, gripper sign, absolute or relative) has to be checked for each.
A video whose episode does not start at a key frame is refused.

Corrections: a GUMI recording marks who acted at each step (`src`) and the steps from a takeover on (`dagger`), and the
record counts them over the runs behind the data (`--runs`; a GUMI export names its own). A round of DAgger is then a
dataset of the runs so far, the corrected ones among them. Not recorded, so not here: an expert's action for a state the
policy went through without a takeover, a weight or filter per frame, corrections of a planner's turns, and corrections
in words (OLAF, YAY_Robot).

None of the three trainers was run by this front: its tests use stand-ins, and the options were checked against the
trainers' sources (RLinf's by composing its configs with them; its data-collection and deployment configs, and those
that train a small policy over a frozen VLA, refuse them). Not covered: world and video models (AuraWorld, open-evo-wam), residual heads over a frozen policy
(CoRe, FIND), a provider's fine-tuning API (LLM-Personalize), and other trainers (verl, ms-swift, TRL, slime).

`act/reward` and `exec/rl_train` (`src/infra/rl-train.ts`, the services' `pi_embodied_services/rl/`) train a policy
under a reward program and keep both as records, a `reward` and the `checkpoint` made under it:

```bash
node packages/embodied/src/scripts/rl-train.mjs <dir> --env CartPole-v1 --reward reward.py --store <dir>
node packages/embodied/src/scripts/rl-train.mjs <dir> --store <dir>      # a job that already ran, here or elsewhere
```

A reward program is Python text that defines `reward(obs, action, next_obs, info)` and imports `math` and `numpy`
only; it must return one finite number. The check states the form and is not a sandbox: the program runs in the
training process, for the operator who handed it over. The job is a PPO in numpy over one gymnasium environment
(`Box` observations, `Discrete` or one-dimensional `Box` actions), sized for a CPU. It writes `train.json`,
`policy.npz` and the program it trained under. The environment's own reward stays in `info["task_reward"]`: the curve
carries both returns, and the final policy is evaluated by the environment's own, so a reward that trains the wrong
behaviour shows in the record. The reader refuses a directory whose policy or program is not the one `train.json`
names. A training that is not finite fails: when a point of the curve, an array of the final policy or a number of
its evaluation is a NaN or an infinity, the job writes nothing, says which it was as its last line and exits 1, so a
`train.json` is always strict JSON; a training whose numbers are all finite is as it was. (The isolated job of the
reward loop and of task generation has its own checks and is not changed by this.)

`--trainer` picks what trains. The numpy PPO (`ppo-numpy`) is the default and the reference. The others are libraries
in the interpreter's venv (`services/setup.sh rl-train`), called through their own classes and pinned:

| `--trainer` | trains | for | hyperparameters of its own (`--set`) |
| --- | --- | --- | --- |
| `ppo-numpy` | `rl/ppo.py` | one gymnasium environment | `rollout`, `epochs`, `minibatch`, `clip`, `lam`, ... |
| `sb3-ppo` | Stable-Baselines3 2.9.2 PPO | one gymnasium environment | the same names |
| `sb3-sac`, `sb3-td3` | Stable-Baselines3 2.9.2 SAC, TD3 | bounded continuous actions | `buffer`, `starts`, `tau`, `train_every`, `updates`, `her` |
| `rsl-rl-ppo` | rsl_rl 6.1.0, the trainer of Isaac Lab and mjlab | many copies at once | `num_envs`, `rollout`, `minibatches`, `desired_kl`, `normalize`, ... |

```bash
node packages/embodied/src/scripts/rl-train.mjs <dir> --env Pendulum-v1 --trainer sb3-sac --steps 20000
node packages/embodied/src/scripts/rl-train.mjs <dir> --env <goal environment> --trainer sb3-sac --set her=4
node packages/embodied/src/scripts/rl-train.mjs <dir> --env vec:my_sim:make --trainer rsl-rl-ppo --set num_envs=4096
```

`her` is how many of its goals hindsight replay relabels a transition with; it takes an environment with goals that has
`compute_reward`, and no `--reward`, since a program's reward cannot be asked for another goal. `vec:<module>:<callable>`
is a vectorised simulator: the callable is given `num_envs` and the kwargs and returns an object with the few members
`rl/vec.py` names, or a `VecEnv` of rsl_rl's own (what the wrappers of Isaac Lab and mjlab make). It trains under its own
reward. A gymnasium id with `rsl-rl-ppo` is stepped copy by copy, which is for trying a set-up, not for speed.
Whatever trained, `policy.npz` is arrays, read out of the trained network and compared with it on observations it
saw before they are written; those arrays are what is evaluated. `train.json` then names the library's version.
Both PPOs of the libraries end on a whole rollout, so they may run a few more steps than asked. The isolated job, which
runs a model's reward, trains with `ppo-numpy` only: torch needs threads and late imports, which the sandbox refuses.
`--init <policy.npz>` starts `ppo-numpy` from a policy it made for the same spaces and width.

`exec/policy` mounts such a policy on the gym bridge as the tool `rl_policy_act` (`--rl-policy`), or runs it alone:

```bash
pi -e packages/embodied/src/robots/gym_bridge --task CartPole-v1 --rl-policy <job dir> --rl-revision <sha256>
pi -e packages/embodied/src/robots/gym_bridge --task CartPole-v1 --rl-policy <job dir> --vla-alone rl-policy
```

A job directory's policy must be the file its `train.json` names, and `--rl-revision` holds it to a digest. `.npz` and `.onnx` files
are read as data. TorchScript (`.pt`, `.jit`, `.ts`) is a program and is loaded only with `--rl-trust`, by a torch that still
does (2.16 does not). Stable-Baselines3 `.zip` files and `.pkl`, `.pth` and `.ckpt` checkpoints run code as they are
unpickled and are never loaded: train through the job, or export to `.onnx`. The policy reads the environment's own
observation at every step and gives its raw action; an environment whose observation does not fit is refused at the start.

Not covered: distilling a teacher into a student, model-based RL, residual policies on top of another, fine-tuning a
VLA by RL, randomising a simulator's dynamics, and training on a real robot. No vectorised simulator has been trained
here: the contract ran on toy environments, on a CPU.

`--kwargs` gives the environment's constructor its keyword arguments, on this job and on the ones below (the reward
loop, task generation, the curriculum and `exec/mpc`), which pass it to every environment they make:

```bash
node packages/embodied/src/scripts/rl-train.mjs <dir> --env Pendulum-v1 --kwargs '{"g": 9.81}'
node packages/embodied/src/scripts/rl-train.mjs <dir> --env <id> --import <module> --kwargs '{"scene": "./scenes/a.xml"}'
```

It is one JSON object (`src/infra/env-kwargs.ts`, the services' `rl/env_kwargs.py`): the names are keyword names
(`id` is `gymnasium.make`'s own), the values any JSON. A launcher refuses a malformed one before the interpreter
starts, and a whole number past 2^53 - 1 with it, since the account read back would name a number the environment
was not given. The job's account (`train.json`, `task.json`, `mpc.json`) records them in two fields, and each kwarg
is in exactly one of them. `kwargs` holds the ones that named no file, as given. `assets` holds the ones that named a
file, by kwarg name: the absolute path the environment was given in place of the string, and the SHA-256 of the
file's bytes; the string as it was written is not kept. A kwarg is a file when its value is a string with a `/` in it
that names an existing regular file, read against the directory the launcher runs in. A string without a `/` is
never a file (write `./name` for one beside the job), nor is a directory, a path to nothing, or a string inside a
list or an object: those are passed and recorded as given, in `kwargs`. So a directory is recorded by the string that
named it alone: its contents are not digested, a relative one is not made absolute, and two jobs given `./scene` in
different places compare equal. An environment whose files should be in the record takes each as a kwarg of its own.

The digest is taken once, when the job reads its arguments, and the file is digested again before and after every
`gymnasium.make` of the job; a file that changed in between fails the job, so the digest recorded is of the bytes
the environment was given. That holds for a constructor that reads its files itself. The jobs that run a model's
program make the sandboxed child's environment, and check the file there, before the child drops to the sandbox uid,
which may not be able to read it. The child makes it in the directory the launcher runs in, not in its own empty
one, so a relative directory, or a path the environment completes itself, names there what it names for the
evaluation; when kwargs were given, the child then resets it once from the job's seed, in its own directory, and the job fails
unless that first observation is the one the job's own environment gave. An environment that reads a relative path
only at a reset fails so. One whose reset is not a function of its seed (the job's own two resets from one seed
differ) is not compared, and neither is a job given no kwargs. A loop's own account (`loop.json`, `gen.json`, `curriculum.json`) keeps the object
as given; each job under it says which kwargs were files. The loops do not check that a file stayed the same from
one of their jobs to the next: each `train.json` names the digest its own environments had.

`infra/reward_loop` (`src/infra/reward-loop.ts`) writes the reward from a task in words and revises it from the
curve, as Eureka does: every round a proposer writes reward programs, each is trained, and the next round's prompt
carries the best program so far with its evaluation and curve, and the reasons the failed ones gave:

```bash
node packages/embodied/src/scripts/reward-loop.mjs <dir> --env CartPole-v1 --task "Keep the pole upright." \
  --model <provider/id> --rounds 3 --samples 4 --store <dir>
node packages/embodied/src/scripts/reward-loop.mjs <dir> --env CartPole-v1 --task "..." --proposals <dir>  # r<round>-<k>.py
```

The proposer is a planner model asked through pi in print mode, without tools, extensions, skills or context files,
or a folder of programs. A program a model wrote is not run like an operator's: the isolated job
(`python -m pi_embodied_services.rl.isolated`) trains it in code mode's sandbox (a fresh interpreter with a scrubbed
environment and rlimits, on a root Linux server under a uid of its own; elsewhere refused unless
`PI_EMBODIED_CODE_ALLOW_UNISOLATED=1` says the host is isolated another way, and the loop then stops), and evaluates
the policy in a process that never loads the program, after checking the arrays it left are a policy for this
environment. A candidate is ranked by its success rate when the environment reports one, else by its mean task
return (`--fitness`). `<dir>/loop.json` is the account; with a store every trained candidate is a `reward` record
whose parent is the best reward of the rounds before it, with its `checkpoint`.

Before the first round the environment's own reward (`info["task_reward"]` as it is) is trained in the same way. Every
prompt says what it reached, `loop.json` has it as `baseline`, and the summary says whether the best program scored
higher; `--no-baseline` leaves it out. It is no candidate and no record. The best is the highest of many scores, each
of one training, so part of its lead is luck. `--confirm <n>` trains it and the environment's own reward again on n
new seeds and writes both rows of scores to `loop.json`.

`--keep <k>` keeps the k best programs so far instead of one (`mem/archive`, `src/infra/archive.ts`; 1 to 8, default
1). The next round's prompt then carries these elites best first, each with its evaluation and curve as the single
best has. They are ranked as the best is: the higher score first, the earlier candidate on a tie. A program proposed
twice is one elite, at its best rank, and a candidate that was refused or whose training failed is never one. Before
there are k trained programs the prompt carries the ones there are, and a prompt of one reads as it does without the
flag. A prompt is one argument of the proposer's command, so it carries at most 96 KiB of programs: the best always,
then the next while they fit, and the loop says on stderr when it left some out. With `--proposals` no prompt is
sent, so nothing is left out and nothing is said.

The model is told of the environment what `rl.describe` prints: its spaces, its limits, a first observation, and the
documentation in its class (at most 6000 characters), which says what the numbers of an observation mean. A paragraph
that speaks of a reward, a return or a cost is left out, so the environment's own reward is not given away.
`gen-task.mjs` and `curriculum.mjs` tell their model the same.

```bash
node packages/embodied/src/scripts/reward-loop.mjs <dir> --env CartPole-v1 --task "..." --model <provider/id> \
  --keep 3 --store <dir>
node packages/embodied/src/scripts/archive.mjs --store <dir> --text     # the elites, round by round
node packages/embodied/src/scripts/archive.mjs --store <dir> --loop <dir> --text   # checked against loop.json
```

With k above 1 `loop.json` gains `keep` and `archive`, per finished round the elites' program SHA-256s best first and the round's
record (null without a store), and with a store every such round ends in an `archive` record: `{search, round, keep, ranking, elites}`, where `ranking`
states the rule (its `score` is `success_rate_else_mean_task_return` or `mean_task_return`, after `--fitness`) and
each elite has the candidate's round and index, its program's SHA-256, its `score` and
`evaluation` as the account has them, and its `reward` record. The record's parent is the archive of the round
before, none in round 0. With
`--keep 1` none of this is written: the prompts, `loop.json` and the store are what they were before the flag.

`--archive <scheme>` keeps a population instead (`src/infra/population.ts`) and gives every sample a prompt of its own,
from the one or two programs drawn as its parents, which are also its record's parents:

| `--archive` | keeps | draws a parent | numbers (`--archive-set <name>=<n>`) |
| --- | --- | --- | --- |
| `islands` | separate populations; a child joins its parents' island when it scores at least that island's mean, and a full one drops its lowest | an island by the softmax of its mean, one parent, or two for a crossover, by the softmax of their scores | `islands` 4, `size` 8, `crossover` 0.5, `migration` 0.3, `temperature` 1 (REvolve_2024) |
| `cells:<a>[,<b>...]` | MAP-Elites: the best program of each niche, the niches being an even split (CVT) of the first scored round's range | evenly from the `top` best, two for a crossover | `niches` 25, `crossover` 0.15, `top` 3, `margin` 0.05 (TacEvo) |
| `softmax` | the k best | `mix`/k + (1 - `mix`) x softmax(`alpha` x score x `scale`) | `keep` 4, `alpha` 0.2, `mix` 0.3, `scale` 100 (AgentCanvas) |

A niche is found from one to four numbers of a training: a number of its evaluation (`mean_length`, `min_task_return`,
...), `checker_rate`, or `terms.<name>`. TacEvo's own descriptors are of a sensor's design. The softmax reads scores as
they are: it was made for scores of about one, so with returns in the hundreds give a higher `temperature` or a lower `scale`. The draws
are seeded by `--seed`, the round and the sample, so the account alone (`population`, and per candidate its `origin`)
says what every archive must be, and `archive.mjs --loop` works it out again and refuses another. From the store
alone it is held to less: the scheme's sizes, that a niche goes only to a higher score, and that the best candidate
stays. Not covered: Pareto fronts, and archives of whole agents.

Further options of the loop, each off by default, and then in no prompt and no account:

- `--terms`: the model may return `(total, {name: value})`. The feedback then has each term's sum over an episode along
  the curve, with its largest, mean and least value, and what to read from it (Eureka's reflection). Terms are taken from
  any program that returns them, an operator's too, at most 16; a program that returns a number is as it was.
- `--source`: the prompt shows the environment class's own code. Its reward is cut out: the value `step` returns, every
  statement that makes it, everything that names a reward, and all comments. A class whose `step` does not return
  the five values itself is refused, since its reward could not be found.
- `--rank checker`: programs are ranked, and the baseline judged, by the share of episodes `--checker` passes.
- `--corrections <n>` (0 to 3): a program that was refused or failed goes back to the model with the reason, up to n
  times within the same sample.

Not covered: a judge that watches videos, a learned reward or progress model, and a person's comments between rounds.

`archive.mjs` prints the chain of one archive record, or every chain of the store. A chain follows one rule: a
round's elites are the top k of the elites of the round before and the round's own candidates. From the store alone
the reader refuses, in any round's archive:

- a body whose elites are out of order, there twice, more than k, without a score or without a program;
- an elite of the reward loop that names no `reward` record, or one that is missing from the store or is another
  program's (the loop stores a `reward` record for a trained candidate only);
- a parent link that is broken: a parent that is missing, is no archive, is not the round before's, or is of another
  search, k or ranking;
- a round that contradicts the one before it: an elite of an earlier round that the archive before had dropped or
  holds with another program, score or record, and an elite of the archive before that is gone though the archive
  has room for it or keeps one that ranks after it.

The records do not say which candidate was trained and what it scored: an archive that gives a refused or failed
candidate a score and the `reward` record of its program reads as valid from the store alone. `--loop <loop dir or
loop.json>` adds the loop's account. It reads the chain the account ends in (or the one named), and refuses an
archive that is not the record the account names for its round, an elite that is not a trained candidate of the
account with that program and score, and elites that are not the best k of the account's candidates up to that
round. The loop writes its archives from the same account, so its own chain always passes.

The archive is the loop's own selection and never a gate decision. The loop proposes nothing to the gate with any k:
a `reward` revision is proposed by hand for one candidate against its parent (`evo/reward`, below), the `reward`
records and their parents are the same whatever k was, and the gate takes no `archive` record as a parent or a
candidate. The module is `partial`: one population ranked by one score. Islands, MAP-Elites cells and Pareto fronts
over several scores are not covered, and the reward loop is the only search that writes an archive so far.

`infra/gen_task`, `infra/gen_checker` and `infra/gen_expert` (`src/infra/gen-task.ts`) generate tasks for a gymnasium
environment: a proposer writes an instruction, a checker `check(observations, actions, infos)` and an expert
`act(obs, step)`, and the task is admitted only when they agree, as GenSim and RoboGen filter theirs:

```bash
node packages/embodied/src/scripts/gen-task.mjs <dir> --env CartPole-v1 --idea "balance tasks" --model <provider/id> \
  --samples 4 --store <dir>
node packages/embodied/src/scripts/gen-task.mjs <dir> --env CartPole-v1 --proposals <dir>   # <k>.md, read as replies
```

The admission job (`python -m pi_embodied_services.rl.gen_task`) runs each program in its own sandboxed child, as the
reward loop does (`rl/sandbox.py`). The expert's child returns only its actions. They are replayed in an environment the
job owns, from the same seeds, beside a random policy, and the checker's child then judges those trajectories. A task is
admitted when the checker passes at least `--min-expert` (0.8) of the expert's episodes and at most `--max-random` (0.2)
of the random policy's. The expert cannot tell the checker what it did, and neither program writes the account. Each
later proposal is told the tasks already admitted, and the last three that were not with the reason. A reply that is no
task, fails or is not admitted goes back to the proposer, at most `--corrections` (2, up to 3) times, with the reason
and what the simulator saw: the mean return of the expert and of the random policy by the environment's own reward, and
some steps (observation, action, reward) of an episode of the expert's that the checker failed or of the random policy's
that it passed. A checker and an expert share their author's mistakes, such as which angle is upright, and the rates
alone do not show one. A correction is judged on the next `--episodes` seeds, so not on an episode it was shown. An admitted task is a `task` record whose parents are its `checker`
and `expert` records. It names the environment's `--kwargs` as a composition does, `kwargs` and `assets` (the files
by digest) each only when there are some, so a task admitted with none is the record, with the id, that the same
task was before the job took any. A task is generated for an environment that exists: its scene is another module's
(`infra/gen_scene`, below), and so are its articulated objects (`infra/gen_asset`, after it). An environment generated with
its task is the next section's.

#### Tasks on a generated scene

`gen-env.mjs` (`src/infra/gen-env.ts`) generates the environment with the task. A proposer writes one JSON object: a
scene of version 2 or a template of many (`infra/gen_scene`, next), who acts, where things start, a goal, and what must
never be. The goal is data over the scene's things and not a program:

```bash
node packages/embodied/src/scripts/gen-env.mjs <dir> --idea "put something into something" --model <provider/id> \
  --python <python with mujoco> --store <dir>
node packages/embodied/src/scripts/gen-env.mjs <dir> --scene <spec.json or scene record> --proposals <dir> --python ...
```

```json
{"version": 1, "name": "cup_in_tray", "instruction": "Put the cup into the tray.", "scene": {"version": 2, "...": "..."},
 "goal": {"all": [{"in": ["cup", "tray"]}, {"not": {"held": "cup"}}, {"still": "cup", "under": 0.05}]},
 "never": [{"moved": "glass", "by": 0.05}], "horizon": 200}
```

The predicates are `on`, `in`, `touch`, `held`, `near`, `joint`, `moved`, `upright` and `still`; `all`, `any`, `not`,
`order` (one after the other) and `for` (without a break for so many seconds) put them together
(`services/pi_embodied_services/scenes/goals.py` states each). `on` and `held` are read off contact forces, which one
knock can make, so either changes, to yes or to no, only after it has been so for 0.2 s; `"lasting"` beside it is
another time, and 0 is none. The rule holds in `never` too. What an episode begins with counts at once.

The admission job (`python -m pi_embodied_services.scenes.task_gen`) tries a task gate by gate, on `--episodes` (5)
seeds: every scene stands and nothing is in anything else; two resets with one seed begin the same episode; the goal
does not hold at the start; nobody acting neither reaches it nor breaks a rule; a random policy reaches it in at most
`--max-random` (0) of its episodes; and the expert, an `act(obs, step)` as above, reaches it in at least `--min-expert`
(0.8). A task that came without an expert is admitted and marked not `proven`. A reply that fails goes back at most
`--corrections` (2) times with the reasons, some steps of an episode that shows them with what each part of the goal
said, and how overlapping things could be parted; a correction is judged on the next seeds. A task that asks the same
of the same scene as one in the store, or as an earlier one of the run, is refused, whatever it is called.

What data cannot say may come as Python: `reward(state, action)`, `success(state)`, `observe(state)` and
`reset(state, draws)`. The program is never imported by the platform. It runs in a process of its own, under a uid that
no other program has, the expert's included, and is asked over a socket; its answers are checked as data. Only a server
that is root on Linux can give it that uid. Anywhere else a task with a program is refused, and there is no waiver. A
`success` is asked beside the goal and both must hold; a `reward` must pay the expert more than the random policy.

An admission's directory is the environment: `PiTask-v0` (`scenes/task_env.py`) takes `{"task": "<dir>/task.json"}` and
finds the scene in the `files` beside it. Whoever acts is the scene's robot, each joint driven to a place, or a gripper
that floats: a hand with two fingers, moved in x, y, z and about the vertical. Without a `reward` the step that does the
task pays 1. The command that trains on it is printed. An admitted task is a `task` record whose parents are its
`checker` (the goal, the rules, and the program if it has a `success`), its `expert` if it has one, and the `scene`
record it was made for. `rl-report.mjs --parent <task>` ties a training to it by the task file's digest. `--judge
<admission dir> --expert <act.py>` tries another expert on an admitted task, whose goal is then the frozen judge, and
keeps one that passes as an `expert` record under the task.

PhysHow admits a task when its scene is stable, its goal is unmet by an idle robot and a reference solution reaches it
without breaking a rule, over five seeds. GenSim, GenSim2, OMNI-EPIC and robocommons have a model write the environment
with its success test, and RoboGen a configuration of the scene with the task's steps. The methods are reused, none of
their code.

Not covered: a curriculum over generated environments (`ladder.mjs`, below, climbs levels an operator lists), and proposals chosen by what a policy has learned or how new a
task is (OMNI-EPIC's judge of interestingness): a proposer is told the tasks there are, and an exact repetition is
refused, no more. Also not: a library of earlier tasks' code to retrieve from, a graded score or a
rubric, a success judged by a model from pictures, terrains and rooms, PDDL domains, a simulator other than MuJoCo,
pictures as observations, and an expert that is planned from the goal and not written. A task written by a model has not
been run here: `--model` is tested with a stand-in for pi, and the admission job with proposals written by hand.

#### Experts on a robot's simulator

`infra/gen_expert` also makes experts for the robots here (`src/infra/expert.ts`). An expert is a program for the robot's
code API at one tier, kept as an `expert` record. It runs as `--code-oracle` runs a program: through the robot's own
`eval.sh`, in the env server's sandbox, with the budgets of code mode, and no model is asked.

```bash
X=packages/embodied/src/scripts/expert.mjs
node $X import lift --robot robosuite --store <dir>                      # an oracle of the robot, or a file
node $X goals goals.json --robot robosuite --task Stack --tier privileged --store <dir>
node $X generate --robot robosuite --task Lift --tier high --instruction "lift the red cube" --reference stack \
  --model <provider/id> --out <dir> --store <dir>                        # or --proposals <dir of k.md>
node $X verify <expert id> --seeds 0-9 --out <dir> --store <dir>         # the id it prints is the verified expert's
node $X run <verified id> --seeds 0-49 --out <dir> --store <dir>         # or --seeds kept
```

A program comes from one of three places and is held to the same rules after that:

- by hand: a `--code-oracle` file. Its header gives the tier and the task, its prelude is inlined;
- from goals: `[{"pick": "red cube"}, {"place": "green cube", "above_m": 0.045}]`, picks and places in turn. They become a
  program over the pose and motion primitives where the tier has them (`high`, `privileged`), else over the
  deployment's grasp provider and its executors (`plan_grasp`, `execute_grasp`, `plan_place`, `execute_place`: `low`). The
  goals cross as data. No planner is added for this: what moves the arm is what moves it for every program;
- from a model: it is told the task, the tier's functions as code mode documents them, and the reference programs named
  with `--reference`, which may not solve the same task. A program that does not reach the rate goes back at most
  `--corrections` (2, up to 3) times with the seeds it solved and, for the first two it failed, the reason, the last
  calls, what it printed and its traceback. Every attempt is run on seeds no earlier one was run on.

`verify` runs the program from start to end on every seed and stores a second record, whose parent is the first, with
`verification`: the judge (the simulator's own success signal), the rate, the seeds it solved (`kept`), the reason for every
other, and whether the server ran programs under a uid of their own. An expert is `usable` at `--min-rate` (0.8) or above.
A seed whose run has no verdict (an environment that failed, a server that did not start) is neither a success nor a
failure: the step stops, and the same command again runs those seeds only.

`run` replays a usable expert with `--collect-flywheel-data` and hands the raw episodes, the last one of each seed, to the
admit step, so the demonstrations are a `dataset` record whose parent is the expert. Failed episodes are left out by its
outcome rule (`--admit=--include-failures` keeps them). The success rate over the replayed seeds is in `run.json`: seeds
taken with `kept` were chosen because the expert solved them, so their rate says nothing about it.

An expert may read the simulator's state, as many of the catalogued ones do. Its tier says so (`privileged`,
`<tier>+privileged`), the record has `privileged: true`, and so has every episode it leaves. `run` admits those with
`--include-privileged`; given to the admit step by hand they are left out without it. What is privileged is the program:
the episode's own arrays are the images, robot state and actions every recording has.

A program's control steps reach the recorder through the env server: `code.run` with `record` keeps every step, and pi
fetches them in slices when the program has ended (`code.recorded`). At most 2000 steps are kept; an episode that is
longer, or whose steps do not add up to the ones the server counted, is not written, and `run` names its seed under
`not_recorded`. This holds for any `--code-oracle` run with `--collect-flywheel-data` on robosuite and LIBERO; before, such
a run wrote an episode without steps. A session line of an oracle run is marked `planner: "expert"` only when the
program names its record; any other oracle run reads as it did.

What was run here, on a Linux host's CPU as root, all with the simulator's state (`privileged`) and no model: CaP-X's
`lift_privileged` and the goals above on robosuite's `Lift` and `Stack`, seeds 0 to 3, and a hand-written program and the
goals soup, basket on LIBERO's `libero_object` task 0, seeds 0 to 2. Every seed was solved, and every seed that was
replayed was recorded and admitted. These are few seeds of easy tasks: they show that the pieces work together, not how
often a goals program solves a task.

Of the catalogued works with an expert of this kind: GenManip solves pick and place goals with cuRobo and AnyGrasp,
RoboTwin_2.0 and HumanoidGen have a model write the program of each task, RoboPRO_Benchmark keeps a seed only where its
expert plans and succeeds, AW-0 replays validated programs without a model, and DemoFoundry runs a task's program again
over randomized layouts. The methods are reused, none of their code.

Not covered: experts written for the environment (GenSim2's solver configurations, PhysHow's reference solutions beside a
generated environment; for a task on a generated scene an `act(obs, step)` comes with it, see above), a frozen checker as the judge
of a program for a robot (the checkers of `infra/gen_checker` read gymnasium trajectories or a generated scene), collision-free motion planners and Arcadia's navigation follower, experts that keep a policy's state between
calls, mixing an expert's actions with a policy's, and collecting on Metaworld, ManiSkill and Genesis, whose experts can be
verified but whose env servers do not hand a program's steps back. A program written by a model has not been run here:
`--model` is tested with a stand-in for pi.

`infra/gen_scene` (`src/infra/gen-scene.ts`, the services' `scenes/`) makes MuJoCo scenes from a spec, in
Text2MuJoCo's order of work: the spec is validated first, the model is written from the spec, and checks in the
simulator decide whether the scene is kept.

```bash
node packages/embodied/src/scripts/gen-scene.mjs <dir> --proposals <dir of spec files> --store <dir>
node packages/embodied/src/scripts/gen-scene.mjs <dir> --model <provider/id> --task "a table with two cups" --samples 2
```

A spec is one JSON object (`scenes/spec.py` states the format and is the authority on it):

```json
{
	"version": 1, "name": "two_blocks", "world": { "size": [2, 2, 1] }, "ground": { "friction": 1.0 },
	"bodies": [
		{ "name": "block", "pos": [0.3, 0, 0.05], "geoms": [{ "type": "box", "size": [0.1, 0.1, 0.1], "mass": 0.2 }] },
		{ "name": "wall", "pos": [0, 0.8, 0.1], "fixed": true, "geoms": [{ "type": "box", "size": [1, 0.05, 0.2] }] }
	],
	"assets": []
}
```

The world is a box of the given size, centred on the origin in x and y and standing on the ground plane z = 0. A body
is free unless `fixed`, has a pose (`pos`, and `quat` as w, x, y, z) and one to eight primitive geoms: a `box` with
its three edge lengths as `size`, a `sphere` with a `radius`, a `cylinder` or a `capsule` with a `radius` and a
`length`. Lengths are metres and whole dimensions, not MuJoCo's half sizes. A geom has a pose in its body's frame, a
`mass` or a `density`, a `friction` and an `rgba`. Validation is strict: an unknown key is refused at every level, and
so are a name that is not lower-case letters, digits and underscores, a duplicate name or key, a number that is not
finite or is outside its bounds, more than 64 bodies, and a geom that reaches outside the world (rotations counted).
`version` is 1. `assets` places articulated objects (`infra/gen_asset`, below) and may be left out; meshes and
textures are not part of this version.

A spec of `version` 2 may say more; one of the first version is read and compiled as before.

```json
{
	"version": 2, "name": "tray_on_table", "world": { "size": [3, 3, 2] },
	"bodies": [
		{ "name": "table", "fixed": true, "pos": [0, 0, 0.2], "geoms": [{ "type": "box", "size": [1, 0.8, 0.4] }] },
		{ "name": "cup", "place": { "in": "tray", "at": [0.05, 0] }, "geoms": [{ "type": "cylinder", "radius": 0.03, "length": 0.08 }] }
	],
	"assets": [{ "name": "tray", "asset": "<SHA-256>", "place": { "on": "table", "yaw": 0.3 }, "joints": { "lid": 1.2 } }],
	"robot": { "name": "arm", "asset": "<SHA-256>", "pos": [-1, 0, 0] },
	"cameras": [{ "name": "front", "pos": [1, 0, 1], "look_at": [0, 0, 0.4], "fovy": 60, "size": [640, 480] }]
}
```

- `asset` names a record of an asset store by its SHA-256 (`infra/gen_asset`, below; the launcher's `--assets <dir>`
  is the store); `spec` still holds an asset whole. `joints` puts its joints somewhere else than at their rest.
- `place` stands a body, an asset or the robot `on` or `in` another one, or `on` the `world`: `at` an offset along the
  parent's own x and y, turned by `yaw`, and on one link (`part`) when that is named. The thing is let down to the
  highest shape of the parent under it, by the boxes around their shapes, parents first. What would stand on nothing, is
  said to be `in` something and sticks out, or `on` it and sinks below its middle, and places that go in a circle are
  refused. With a `pos` as well the pose is kept, and refused when it is over 5 mm too high or too low. A support that
  is tilted or round counts as its box, so what is on it starts above it, and the audit says how far it then moved.
- `robot` is an asset too, at most one. Nothing drives its joints: a scene has no actuator. The platform's list of
  embodiments holds no robot models, so the robot is a record like any other.
- `cameras` stand in the world (`look_at` or `quat`) or on a link of an asset or the robot (`"on": "arm/hand"`, with
  `quat`). They are in the model for a renderer to use; nothing here renders one.
- `lights`, up to 8, stand in the world too: `pos`, `look_at`, `rgb`, `parallel` (rays as the sun's) and `shadow`. A
  scene without any is lit as MuJoCo lights a model by itself.

Seating an object on its support by half-size arithmetic is what Text2MuJoCo's scenes do too; none of its code is used.

A `variants` block makes a spec of version 2 a template of many scenes (`scenes/variants.py` states it and is the
authority on it):

```json
"variants": {
	"tries": 20,
	"set": [
		{ "at": "bodies/cup/geoms/0/mass", "uniform": [0.1, 0.3] },
		{ "at": ["bodies/cup/scale", "assets/tray/scale"], "uniform": [0.9, 1.1] },
		{ "at": "assets/tray/asset", "choice": ["<SHA-256>", "<SHA-256>"] },
		{ "at": "cameras/front/size/0", "integer": [320, 640] }
	],
	"scatter": [
		{ "name": "tray", "on": "table", "yaw": [-0.3, 0.3], "clearance": 0.01 },
		{ "name": "cup", "in": "tray", "region": [[-0.1, -0.05], [0.1, 0.05]] },
		{ "name": "ball", "box": [[-0.5, -0.5, 1.0], [0.5, 0.5, 1.4]], "turn": "any" }
	]
}
```

```bash
node packages/embodied/src/scripts/gen-scene.mjs <dir> --variants template.json --count 100 --seed 7 --store <dir>
```

`set` draws a value (`uniform` between two numbers or two lists of them, `integer`, or a `choice` of anything) and
writes it at a way into the spec: poses, sizes, masses, frictions, colours, cameras, lights, the world, or which asset a
thing is. `scale` makes a body or an asset that many times as large at the same density. `scatter` draws where a thing
is: `on` a support, `in` a thing, or in a `box` of the world, there also turned any way. A pose is drawn again, at most
100 times, when the thing would leave the world, stand partly beside its support or come nearer than `clearance`
(5 mm) to anything else; what is placed on it goes with it. A scene that is refused, or in which two things overlap by
more than an audit allows, is drawn anew as a whole, at most `tries` times. After that the refusal names the thing that
did not fit and counts what was in its way, and no scene is written.

Each variant is a normal spec with a SHA-256 of its own, so a run names its scene and needs neither the template nor the
seed to have it again. Every number of variant k is a function of the seed, k and what it is drawn for: more variants, or
another dimension, leave the others as they were. The launcher draws the scenes once (`python -m
pi_embodied_services.scenes.variants`, also of use by itself: it writes `specs/` and an `index.json`), then audits and
stores each like any proposal. The record's params name the template's digest, the seed, the number and what was drawn,
and its parents are the asset records the template named. Two variants may be the same scene, which the index says
(`same_as`) and nothing prevents.

The kinds of dimension and drawing anew on a rejection are those of Genie Sim's generalization spec, a scene named by
its hash and drawn from a seed is RoboShadow's idea, and the fixes below are LiteReality-Agent's. All are written here
from their descriptions; none of their code is used.

The compiler (`scenes/compile.py`) takes a validated spec only and writes every element and attribute of the model
itself, from the spec's numbers and names. No text of the spec is passed through, and the model has no include,
plugin, actuator or sensor, and only in version 2 a mesh, as numbers and never as a file, and a texture, as a file named by its digest: a ground plane,
one body per spec body with its geoms, the gravity and a fixed timestep. The same spec gives the same bytes. The spec is therefore the only thing of a proposer's that reaches
MuJoCo, and validation is what stands between the two; the writer also escapes every attribute, and the reader of a
compiled scene (`read_scene`, which the audit and the environment load a file through) takes only the elements the
compiler writes, so a scene file edited by hand brings in no file or plugin either.

The audit (`scenes/audit.py`) loads the model in MuJoCo and steps it for `--settle` seconds (2) with nothing acting on
it. It fails a scene that does not load, that starts with two geoms in each other by more than `--penetration` (0.001
m), whose state stops being finite, or one of whose bodies leaves the world's box. Leaving is judged as validation
judges the start: by each geom's extent along each axis, rotations counted, wherever the body's frame is. A geom may
reach 5 mm past the sides or the top (`world_slack` in the report). Below the ground it may reach 0.5 m
(`ground_slack`), because the ground is a plane no body passes and a body that lands is in MuJoCo's soft contact for a
moment, by centimetres after a fall of a metre; where the settling ends the bound below is the 5 mm again, so a body
that stays in the ground fails. `--settle` is 0.002 to 60 seconds: one timestep at least, so every audit steps the
scene, and the launcher and the job refuse a shorter one by the same bound before anything runs. A report with no steps
never says passed. The audit also reports every body's resting pose and how far it moved, the energy at the end and
whether the scene is at rest; a scene that is still moving is reported and not failed. How far two geoms are in each
other is measured from their shapes, as the checks of an asset do below (`scenes/overlap.py`), because MuJoCo's list of
contacts leaves out some pairs altogether. For a scene that fails for its overlaps the account also says how each two
things could be parted (`audit.start.fixes`, `scenes/layout.py`): the shortest way found, sideways or up and at most
0.5 m, that leaves the moved thing clear of everything, in the world and as well supported as before, with where it is
then and what goes with it. It is given as data and as a sentence, which `gen.json` and the launcher's output repeat;
nobody carries it out but whoever writes the next spec. Each is worked out for its two things alone: two fixes carried
out together can get in each other's way. Two links of one asset are told apart from this, since only the asset can be
changed: the sentence names the `--free` that would say they never touch. Two fixed bodies, or a fixed one and the ground, never collide in MuJoCo, so
they may be in each other and are not reported. The scene job (`python -m pi_embodied_services.scenes.gen --spec <file>
--out <dir>`) runs the three steps and writes `scene.json`: the SHA-256 of the spec's bytes and of the model's,
MuJoCo's version and the audit's report. The model is `scene.xml` when the audit passed and `rejected.xml` when it did
not. The job has `--timeout` (300) seconds and ends itself after them, since many shapes deep in each other can take
the simulator minutes; a scene whose job does not finish is refused. So is one with more contacts than MuJoCo has
memory for, some thousands: it would go on without any. The job's interpreter (`--python`, else
`$PI_EMBODIED_RL_PYTHON`) needs numpy and mujoco, and the environment below gymnasium as well; the services pin
`mujoco==3.3.0`. `services/test.sh` runs the tests that load a model in a second run on Python 3.12, which that version
has wheels for, so CI exercises the audit and the environment.

`PiScene-v0` (`scenes/env.py`, registered when the module is imported) is a gymnasium environment on a compiled
scene, so the RL jobs train on one through `--kwargs`:

```bash
node packages/embodied/src/scripts/rl-train.mjs <dir> --env PiScene-v0 --import pi_embodied_services.scenes.env \
  --kwargs '{"scene": "<run>/0/scene/scene.xml", "task": "push", "body": "block", "target": [0.7, 0]}'
```

The scene brings the bodies. The agent and the goal are the environment's, and the spec has no say in either: a puck
on two slide joints bounded by the world, driven by two motors, with `task` `reach` (bring the agent to `target`,
the default) or `push` (bring the free body `body` to `target`), a `radius` that counts as there, and an optional
`start`. A target nobody names is drawn in the world at each reset. The observation is the task's own objects (the
agent, the pushed body, the target relative to what must reach it) and not the scene's other bodies. The reward is
ten times what the step closed of a potential, plus 1 on the step that succeeds. For `reach` the potential is the
agent's distance to the target; for `push` it is the body's distance to the target plus half the agent's distance to
the body, so coming up to the body is paid for before it moves. `info` carries `is_success` and `distance`, and a
reset is a function of its seed. The `scene`
kwarg is a file, so a job records it under `assets` by its SHA-256 (`rl/env_kwargs.py`), and a sandboxed job
(`reward-loop.mjs`, `gen-task.mjs`) makes the environment, MuJoCo imported with it, before its child drops to the
sandbox uid.

The launcher takes proposals from a folder (`--proposals`: every `*.json` in it, in name order), from a template
(`--variants`, above) or from a planner model (`--model`, asked `--samples` times through pi in print mode without tools for a scene for `--task`, and told
the scenes already kept). Each proposal is checked here for what needs no interpreter, then handed to the scene job.
The scene job runs with its proposal's directory as its working directory, so the MUJOCO_LOG.TXT MuJoCo writes when
an audit goes unstable is beside that proposal and not where the launcher was started.
`gen.json` lists every proposal as `passed`, `failed` (the audit's reasons) or `refused` (the validation's), and for
each scene that passed the launcher prints the `rl-train.mjs` command that trains on it, with the launcher's `--python`
when one was named, so the training runs on the interpreter whose MuJoCo audited the scene. With a store a passing scene
becomes a `scene` record: the spec, the two digests, MuJoCo's version and the audit in a few numbers, produced by
`infra/gen_scene` with the proposer among its params. A refused or failed proposal is never a record. A checkpoint
trained on the scene names it by digest: its `assets.scene.sha256` is the record's `xml_sha256`; the record does not
hold the model, which the compiler writes again from the record's spec.

A geom of a body and the `ground` of a spec of version 2 may have a `material`: `{ "texture": "<SHA-256>", "tile": 0.5,
"roughness": 0.8, "metallic": 0 }`, each key optional. A texture is a picture of the asset store, made of a PNG or a
JPEG by `python -m pi_embodied_services.scenes.picture --file wood.jpg --store <dir>` (it needs Pillow), and there it is
always the same plain kind of PNG, which is checked chunk by chunk before MuJoCo is handed it. It repeats every `tile`
metres or, without `tile`, covers each face once. What collides stays the primitive: a textured one gets a visual of
its own shape with texture coordinates (`scenes/skin.py`). The job puts each picture beside `scene.xml` under its
digest, since a texture is the one thing MuJoCo reads from a file only; the audit and the environments load the model without them. A variant can draw a
texture like any other value.

`floor_plan` gives such a spec rooms (`scenes/rooms.py`): rectangles that may touch, each with four walls of its own,
with doors, open ways and windows cut into them and a look for the walls and each floor.

```json
"floor_plan": {
	"height": 2.5, "thickness": 0.05,
	"rooms": [{ "name": "kitchen", "center": [-1.5, 0], "size": [3, 4] }, { "name": "hall", "center": [1, 0], "size": [2, 4] }],
	"openings": [
		{ "name": "way_in", "type": "door", "room": "hall", "wall": "south", "at": 0.5 },
		{ "name": "between", "type": "door", "room": "kitchen", "wall": "east", "at": 1.0, "width": 0.9 },
		{ "name": "light", "type": "window", "room": "kitchen", "wall": "north", "at": 0.8 }]
}
```

A door between two rooms goes through both walls. The walls are fixed bodies, in the way of everything as any other. Of a
scene with rooms the audit also has `rooms`: what each holds, what each door joins, and as reasons to fail what stands
before a door (0.8 m) or a window (0.5 m, from its sill up), what is held in a wall, and a room no door leads to. The
scatter of a template takes `"room": "kitchen"`, there also `"against": "wall"`, which puts a thing's back (its -y side)
to a wall, and with `height` hangs it there. Small things follow with `"on"` the furniture, which is placed first. The rectangles,
the openings and the space kept free are as SceneSmith has them (MIT, 67cc408f), and that every room is reached is
Holodeck's rule (Apache-2.0, 362b8ed9); both are written anew here. A scene without materials and rooms compiles to the
same bytes as before.

```bash
node packages/embodied/src/scripts/asset-library.mjs export --assets <store> --to usd --out <dir> --scene <dir>/0/scene/scene.xml
```

writes a compiled scene, or with `--asset <SHA-256>` an asset of the store, as USD (`scene.usda`: UsdPhysics and
UsdPreviewSurface) or as SDF 1.8 (`--to sdf`, with its meshes as OBJ), with the pictures beside it (`scenes/export.py`, no USD
library needed). Kept are the bodies in their places, both kinds of shapes, masses, centres and inertias, sliding friction,
joints with limits and damping, looks, cameras, lights and gravity. The job prints what is `lost`: in both, MuJoCo's soft
contacts, its rule for two frictions, and twisting and rolling friction; in USD a joint's dry friction, the softness of
its limits, a light's brightness, a light without a shadow, and the size in pixels of a camera's picture; in SDF the softness of the limits, which pairs of links must not
touch, that neighbours touch, and a joint's own zero, which becomes where the asset rests. The tests hold frames,
masses and joints of both against MuJoCo's model and read the USD with OpenUSD's library; no file was loaded into Isaac Sim, Drake or Gazebo.

The module is `partial`. Not covered: variants that differ in how many things they hold, a check of what a camera sees
of a variant, reading a USD or an SDF scene, rooms that are no rectangles, stairs, ceilings, door leaves and panes, maps
other than the base colour (normals, roughness), and a floor plan or a room's furniture chosen by a model: the launcher's prompt
does not offer rooms or materials. A scene made from
a recording is `infra/real2sim`'s, below. A model is asked once per scene: the fixes of a failed one are not sent back to it. The launcher's `--model` path is tested with a stand-in for pi: no layout written by a model was
generated or audited here.

`infra/gen_asset` (`src/infra/gen-asset.ts`, the services' `scenes/asset_spec.py`, `scenes/asset_check.py`) makes
articulated objects, such as a cabinet with a hinged door, a drawer in its shell or a box with a lid, and keeps the
ones whose behaviour a simulator verifies. The order of work is SimSure's: tests at rest and then of the motion, a
named reason for every failure, one verdict. The sweep that looks for parts that collide on a joint's way is
Artisan's. Both are written here from their descriptions; none of their code is used.

```bash
node packages/embodied/src/scripts/gen-asset.mjs <dir> --proposals <dir of spec files> --store <dir>
node packages/embodied/src/scripts/gen-asset.mjs <dir> --model <provider/id> --task "a cabinet with one door" \
  --rounds 3 --samples 2 --store <dir>
```

A spec is one JSON object of links and the joints between them (`scenes/asset_spec.py` is the authority on it):

```json
{
	"version": 1, "name": "cabinet", "mount": "standing",
	"links": [
		{ "name": "case", "geoms": [
			{ "type": "box", "size": [0.4, 0.3, 0.02], "pos": [0, 0, 0.01] }, { "type": "box", "size": [0.4, 0.3, 0.02], "pos": [0, 0, 0.49] },
			{ "type": "box", "size": [0.02, 0.3, 0.46], "pos": [-0.19, 0, 0.25] }, { "type": "box", "size": [0.02, 0.3, 0.46], "pos": [0.19, 0, 0.25] },
			{ "type": "box", "size": [0.36, 0.02, 0.46], "pos": [0, 0.14, 0.25] }] },
		{ "name": "door", "geoms": [{ "type": "box", "size": [0.396, 0.015, 0.496], "pos": [0.2, 0, 0], "density": 600 }] }
	],
	"joints": [
		{ "name": "hinge", "parent": "case", "child": "door", "type": "hinge", "axis": [0, 0, 1],
		  "origin": [-0.2, -0.16, 0.252], "range": [-1.6, 0], "rest": 0, "damping": 0.2, "friction_loss": 0.05 }
	],
	"prior": { "mass": [5, 30], "size": [[0.3, 0.2, 0.4], [0.5, 0.4, 0.6]] }
}
```

There are 2 to 12 links, each of one to eight of the scene's primitive geoms, and one joint fewer: the links are one
tree, whose root is the child of no joint. A child's frame has its origin at its joint's `origin`, given in the
parent's frame. A `hinge` turns the child about the axis (radians, inside -π to π) and a `slide` moves it along the
axis (metres, inside -2 to 2). `rest` is where the joint is when the object is made and must be inside `range`; it is 0
when left out, `damping` is 0.1 and `friction_loss` (dry friction, N m or N) is 0. A `standing` object is free, with
its lowest point on the ground; a `mounted` one has its root fixed to the world. `prior` is what the writer expects of
the finished object, its mass and its size along each axis at rest, each as a lowest and a highest; a check without a
prior does not apply. Validation is as strict as a scene's and names the field: an unknown key, a link with two
parents, a cycle, an axis of no length, an empty range and a rest outside it are each refused with their own sentence.

The compiler is the scene's (`scenes/compile.py`): it writes every element from the spec's numbers and names, the same
spec gives the same bytes, and a compiled asset is accepted only when it is byte for byte what the compiler writes for
its spec. Two things differ from MuJoCo's defaults in a model that holds an asset. Contacts between a link and its
parent count (`filterparent` is off): MuJoCo lets them through unless the parent is fixed to the world, so a standing
cabinet's door would swing through its case. And joint limits and dry friction are firmer (`solimplimit`,
`solimpfriction`), because with the defaults a lid that friction holds open sinks slowly and a light part is pushed far
past its limit.

The checks run in MuJoCo and none stops another, so an asset gets every reason it fails for:

| test | reason | fails when |
| --- | --- | --- |
| `loads` | `does_not_load` | MuJoCo refuses the model |
| `link_mass` | `implausible_mass` | a link weighs under 1 g, or is under 5 or over 25,000 kg/m³ for its geoms' volume |
| `link_inertia` | `implausible_inertia` | a principal inertia of a link is under 1e-9 kg m² |
| `no_overlap_at_rest` | `interpenetrates` | two links overlap by more than 1 mm at rest; the finding gives both shapes' extents in the root's frame |
| `state_finite` | `not_finite` | a simulation goes unstable, left alone or pushed |
| `settles` | `does_not_settle` | left alone for 2 s, something still moves faster than 0.05 m/s or rad/s in the last 0.25 s |
| `stays_upright` | `topples` | a standing asset leans by more than 0.1 rad |
| `stays_put` | `slides_away` | a standing asset moves more than 1 cm over the ground |
| `joints_stay_at_rest` | `opens_by_itself` | a joint leaves its rest by more than 0.05 rad or 5 mm with nothing pushing it |
| `mass_as_expected` | `mass_outside_prior` | the mass is outside the prior's |
| `size_as_expected` | `size_outside_prior` | the size at rest is outside the prior's along an axis |
| `parts_are_together` | `floats_free` | what a joint moves is more than 2 cm from everything else of the asset at rest, by the shapes' boxes |
| `joint_ranges` | `range_too_small` | a joint's whole range is under 0.05 rad or 5 mm |
| `joints_move` | `falls_short` | a joint pushed for 10 s stays short of an end by more than 5% of its range |
| `joints_stop_at_limits` | `passes_limit` | the push takes it more than 0.1 rad or 1 cm past the end |
| `sweep_is_clear` | `collides_on_sweep` | two links overlap by more than 1 mm at a pose of one joint's sweep, the others at rest |
| `sweep_is_resolved` | `too_close_to_tell` | a pair stays so close over a long way that the sweep cannot tell in bounded time whether it collides |

The push is a hand's: a force at the farthest point the joint moves, 2 N and one and a half times the moved part's
weight, at most 60 N, that rises within 0.2 s and lets up when the joint would cross its range in under 1 s. It lasts 3
s, and up to 10 s for a joint that is not at its end by then: 0.5 s longer than it takes to get there, or until nothing
has moved for 1 s under all the hand gives. MuJoCo's friction is soft: a joint it holds creeps on under a push, to the
end of a short range in 10 s. In these pushes it does not: a joint that its dry friction can hold stays where it is,
and MuJoCo's `noslip` solver holds shapes that rub, up to half of their friction. Pulled harder than that they slide as
they do in a scene. For a joint that stays short of its end the finding says how far it got, or that it gets no
farther, and lists what acted against the push over the last half second, the greatest first and each with its share of
the push: the weight the joint moves, its damping, its friction loss, what it takes to speed the part up, and each
contact by its two geoms. What acted with the push, as a weight does that shuts a lid, is listed apart. Three forces
are named each way and the rest is summed up. It does not say which of them to change. The thresholds are this
platform's own choices and nobody's published numbers; every report carries them with the version of the checks. The
verdict is `failed` when a test down to `joints_stay_at_rest` fails or could not be run, `partial` when only a prior or
a motion test does (it can stand in a scene, and its joints are no working mechanism), and `verified` otherwise. It says that the object
stands and its joints work, not that it is what was asked for: look at it before relying on its shape.

Overlap is measured from the shapes and poses alone (`scenes/overlap.py`), for every two geoms of different links and
every geom against the ground: MuJoCo 3.3.0 lists no contact for a cylinder that shares its centre with another shape,
nor for many boxes that pierce each other. The depth is the shortest way that parts the two. It is never understated,
and overstated by at most 0.1 mm for each cylinder of the pair. A sweep starts from 33 poses and looks between them
wherever a pair could be more than 1.05 mm deep there, given how far the moved part can travel from one pose to the
next. No geom is thinner than 2 mm, so a part that goes right through another is never taken for clear. The reading is
the deepest overlap at the poses looked at: a clear sweep can have passed one of up to 1.05 mm between them, and one
that collides ends where it found that, so the parts may go deeper elsewhere. A sweep that would measure more than 100
million directions, some seconds of work, ends there, and `too_close_to_tell` names the pair that came the closest. A
shape is solid: a wheel written as one cylinder on a shaft is an overlap, and its hub has to be built from pieces
around the shaft or set beside it.

The launcher takes proposals from a folder or from a model through pi, as `gen-scene.mjs` does, and hands each to the
asset job (`python -m pi_embodied_services.scenes.gen_asset --spec <file> --out <dir>`), run in the proposal's own
directory. The job writes `asset.json` (the digests, the versions and the whole report) with `asset.xml` when the asset
is verified and `rejected.xml` when it is not. It has `--timeout` (300) seconds and ends itself after them: most assets
take one or two, but many shapes deep in each other can take the simulator minutes, and an asset whose job does not
finish is refused. So is one with more contacts than the checks have memory for (some 1,400). A model is asked for
`--rounds` (3) rounds of `--samples` (1): each round's prompt carries the last round's proposals (three at most, and a
spec only up to 8,000 characters) with the reasons they were refused or failed, and the first round with a verified
asset is the last. A model is told to give a `prior` only when `--task` states a mass or a size: one that nobody asked
for is its own guess, and an object that works would fail for missing it. `gen.json` lists every proposal as `verified`, `partial`, `failed` or `refused`.

With a store a verified asset becomes an `asset` record (`src/infra/asset.ts`): `asset` is `articulated`, with the spec
as it was written, its digest, the digest of the model, the compiler's and MuJoCo's versions, and the thresholds and
readings of its checks, produced by `infra/gen_asset` with the proposer among its params. Nothing else is stored, a
partial asset neither. The gate reads such a record as any asset that is no robot body.

A scene places assets in its `assets` list, each under a name of its own with a `pos` and an optional `quat`:

```json
"assets": [
	{ "name": "cupboard", "pos": [-0.5, -0.3, 0], "record": "asset-0123456789abcdef" },
	{ "name": "chest", "pos": [0.6, -0.5, 0], "file": "assets/chest.json" }
]
```

`record` is an asset of the store `gen-scene.mjs` is given, and `file` a path below the `--proposals` folder (in a
subfolder, since every `*.json` at its top is a scene); an entry may also hold the asset's `spec` itself, which is
what the launcher turns the other two into before the scene job sees them. The scene's record therefore holds every
asset whole, and names the ones from the store as its parents. A scene holds up to 8 assets, one of version 2 up to 64. In the scene's model
every name of an asset is behind the name it was placed under (`cupboard/door`), so one asset can be placed twice; at
rest every geom of it must lie inside the world, and the audit counts its geoms as it does a body's. The audit reports
where each asset came to rest and where each joint was at the start and at the end. A joint that moved there does not
fail the scene, and the scene job does not run the asset checks again. `PiScene-v0` loads such a scene with the assets
as furniture: they can be bumped into, their joints return to rest at a reset, and no task or observation names them.
A scene without assets compiles to the same bytes as before.

An asset with mesh files is a record of `version` 2 (`scenes/asset_record.py`). The files and the records are in an
asset store (`scenes/asset_store.py`), each under the SHA-256 of its bytes and asked for by that alone: no text of a
spec is a path, a file is read up to a limit, and a symbolic link or a file whose bytes changed is refused. A
geom of such a record may be a `mesh`, one convex piece that collides (at most 64 vertices; one that is not convex is
refused, since MuJoCo would collide with its hull), and `visuals` are meshes that are only seen. A link may have its
own `inertial`, a joint may be `fixed`, turned (`quat`) or without an end (`"range": null`), and `contact_free` names the
links that never touch. `origin` says of the scale, the mass and the friction each whether it was `measured`,
`estimated`, a `prior` for the kind of thing, or is `unstated`. The compiler writes a mesh into the model as numbers, so
the model names no file and is whole without the store.

```bash
python -m pi_embodied_services.scenes.asset_import --file arm.urdf --store <dir> --root <folder of the meshes>
```

makes a record of a URDF or of one body of an MJCF, prints its SHA-256, and says what it renamed, what it left out
(mimic joints, effort and velocity limits, actuators, visuals that are neither STL nor OBJ, and so on) and how far each
mesh's farthest corner is outside of its colliders. A mesh that collides becomes its convex hull, or the pieces CoACD
cuts it into with `--colliders coacd`, where that package is installed. The XML may have no document type and includes
nothing, and a mesh is looked for only below `--root`. What the format cannot hold (ball, planar and floating joints,
two joints between the same bodies, height fields, ellipsoids) is a refusal. Links next to each other are written as
`contact_free`, as the two formats mean it, and so are pairs named with `--free <link>:<link>`. Other links that are in
each other by more than 1 mm at rest are listed as `overlaps`, the deepest first, each with the `--free` that would name
it: none is freed unless it is asked for, because the import cannot tell a coarse collider from a wrong pose. The
interpreter needs numpy and scipy.

```bash
python -m pi_embodied_services.scenes.gen_asset --asset <SHA-256> --store <dir> --out <dir>
```

runs the checks above on such a record, with the same thresholds, and writes the same account with the `files` the
record is made of. What a fixed joint holds counts as one with what it is held to, links of `contact_free` are not held
against each other, a hinge without an end is swept a whole turn and not pushed, and a test that has nothing to look at (no joint,
a joint that moves only a weight) does not apply. No motor holds a joint in these checks, so a robot's arm falls:
`opens_by_itself` and often `does_not_settle` are expected of one, and the sweeps and the pushes are what is to be read.
A scene does not ask for a record's checks: whether to place one that failed is up to whoever places it.

A single mesh file becomes a record too: GLB, OBJ with its material library, or STL.

```bash
python -m pi_embodied_services.scenes.mesh_import --file mug.glb --store <dir> --longest 0.12 --mass 0.3 --licence "CC BY 4.0"
```

What is seen is the mesh, a visual for each look it has, with its colour, base colour picture and texture coordinates
(the store's kind of texture, above); what collides are convex pieces, as with the other imports. The size is the
file's times `--scale`, or the longest edge or a box to fit into; the mass is given or a density's. `origin` says
`estimated` for what the call said and `unstated` for the rest. The GLB reader takes a file's own bytes only: one that names another
file for its numbers, needs Draco or meshopt, or has an offset past its end is refused, and a picture elsewhere is left
out and listed. `asset_import.py --looks` reads a URDF's OBJ visuals in the same way, joining those that look the same.

Assets the operator already has on disk are found through an index (`src/infra/asset-library.ts`, the services'
`scenes/library.py`). Nothing is downloaded.

```bash
node packages/embodied/src/scripts/asset-library.mjs index <folder> --out index.json
node packages/embodied/src/scripts/asset-library.mjs search index.json "a wooden office chair" --placement floor --size 0.6,0.6,1.0 --licensed --text
node packages/embodied/src/scripts/asset-library.mjs take index.json <id> --assets <store>
```

The index knows the folders as the works lay them out: Objaverse as Holodeck annotates it (objathor) and as SceneSmith
prepares it, HSSD as SceneSmith reads it, PartNet-Mobility as in GenSim2 (MIT, 4c3a5da3), YCB and Google Scanned Objects
as in RoboCodeX (BSD-3-Clause, d5b3f198), EmbodiedGen's `dataset_index.csv` (Apache-2.0, f0124197), folders of ambientCG's
surfaces, an asset store, any folder of mesh files and URDFs, and one with a `library.jsonl` that says for each file what the
operator knows. No pickle is opened: an objathor asset without a GLB is skipped, and what is skipped is counted. Each asset has its `source` and its `licence`,
which is what the asset's own description says, or `--licence`, the operator's word for the rest, or null: not known, and never guessed from the
library's name. Both go into the record that `take` makes.

`search` ranks by the words (`--retrieval lexical`, the default), by embeddings (`dense`) or by both (`hybrid`), with
the ranking every library here has and the embedding server the operator names (`--embed`), among the assets that pass
the filters: `--category`, `--placement`, `--min` and `--max` for the longest edge, `--licensed`, `--licences`. An asset whose size is not known
passes no filter of size. With `--size` the best by the text are put in the order of how near their sorted edges are, SceneSmith's second stage.
`take` prints the digest a spec's `assets` name (`gen-scene.mjs --assets`).

```bash
node packages/embodied/src/scripts/asset-library.mjs make --assets <store> --provider trellis --image chair.png --longest 0.9 \
  --command '["/opt/trellis/python", "run.py", "--image", "{image}", "--out", "{out}"]'
```

has a model the operator runs make the mesh of a picture (with an optional `--mask`) or a `--text`
(`scenes/generated.py`): a command, started without a shell in an empty folder and with only the environment variables
`--env` names, or a service (`--url`), which gets one POST of JSON and answers with the file. Redirects and paths in
the answer are not followed. The answer is imported as any mesh file is, and refused as any is; the size must be said, since such a
model does not know it. The record's `source.made` has the provider's name, the model's and the SHA-256 of each input,
and neither the text nor the address or a key. No such model is part of the platform and none was run: the tests use a
script and a server that hand back a box.

The module is `partial`. Of SimSure's method it has no refinement: SimSure repairs a failed asset (colliders, mass,
rest pose, range, friction), while here the reasons go to the proposer and nothing changes a spec. Of Artisan's
checks it has no sweep of two or more joints at once and no test of stability with a joint open, and it does not notice
a geom that floats apart from the rest of its link. Not covered: a URDF writer, visual realism, priors from a
vision-language model, search by a picture (CLIP over renders, as Holodeck and SceneSmith rank), a model's choice among what was found, turning an
object to its front, articulated objects from a generated mesh, USD, FBX and Collada files, a mesh of over 200,000 triangles, and materials beyond the
base colour, roughness and metal. `gen-asset.mjs` proposes and stores specs of the first version only; the checks of a record with mesh files are run by
the command above, and their report is no part of the record. The launcher's
`--model` path is tested with a stand-in for pi: no asset written by a model was generated or checked here, and no
policy was trained on opening one.

`infra/real2sim` (the services' `scenes/real2sim/`) starts from the other end: a recording of things on a table becomes
a scene of their meshes, which the scene job above compiles and audits as it does any spec.

```bash
services/setup.sh real2sim && source services/.venv-real2sim/pi-embodied.env   # the job's own venv (CoACD, fast-simplification, MuJoCo)
services/setup.sh sam3d --weights && source services/.venv-sam3d/pi-embodied.env   # SAM 3D Objects, on a GPU, and the job, which draws there (--device cuda)
# The two servers, each in a shell of its own. SAM 3 is the one of the robots, from a venv with [sam3]
SAM3_CHECKPOINT_PATH=/ckpt/sam3/sam3.pt python -m pi_embodied_services.components.sam3_server --port 18300
$PI_EMBODIED_SAM3D_PYTHON -m pi_embodied_services.components.sam3d_server --port 18930
node packages/embodied/src/scripts/real2sim.mjs <dir> --recording <dir> --things things.json --assets <store> --device cuda \
  --sam3 http://127.0.0.1:18300 --sam3d http://127.0.0.1:18930 --store <records> --text
```

A **recording** is a folder with a `recording.json` (`scenes/real2sim/capture.py` states the format and is the authority
on it): pinhole cameras, worn, standing or carried by a gripper; pictures with the time and the pose of their camera and,
where there is one, a metric depth, a map of how much of it was measured, and a mask of the person and the grippers; and for
each gripper its track, the opening of its jaw, the force on its pads (felt by a sensor, or read
from pictures of the pads) and where its two pads are. It can come from anywhere, so
every file is looked for below the folder and never through a link, every array's header is held to its bytes, nothing
is unpickled, and a refusal names the field. `capture.write` makes one of arrays, for whoever turns another format into
this one. Its z is up and its 0 about the height of the board; a recording that only guesses these says `"up": "guessed"`,
and the board is looked for farther off. When a gripper had something in it is read from the force on its pads and its
opening (`scenes/real2sim/holds.py`), unless the recording lists its holds itself. What the scene should hold is a **list of
things** (`scenes/real2sim/things.py`): a name, the words a segmenter is asked for (several names with a `|` between them), the material, and for a door or a
drawer its joint and its measured boards.

What somebody who has looked at the recording knows better goes into one more file, `--corrections`
(`scenes/real2sim/corrections.py` states it), and holds in every run: `drop` leaves things out and `add` puts more in, by where a gripper closes on them or by a
pixel of a picture; `names` has other words for a thing (`unknown_words` in the account of a run are those SAM 3 found nothing by); `held` says who has a thing when; and `first` turns a thing that came the wrong way
round, or was seen only after it had been tipped over, before it is fitted. The record of the scene keeps them.
`lids` names the screw caps that come off, and a run that is given one is refused, since nothing cuts a cap from its bottle yet.

The job is one pipeline put together from what the catalogued works of this kind do: a part for each function and no
second way to do it. The code is written here; the works' methods are what it follows (the registry's entry lists them too):

| stage | what it does | after |
| --- | --- | --- |
| `outlines` | SAM 3 names every thing's pixels in every picture by the words of the list. The answers of all pictures are one thing where they lie in one place, like things are told apart by where they are, and what a gripper took hold of that the list does not name becomes a thing of its own. What a gripper has at the first moment is the thing the pictures show in its place only once that gripper has been there; where they do not tell, it is left out | Agentic Real2Sim, SceneMosaic |
| `shapes` | SAM 3D Objects gives several shapes from several pictures, with the recording's own depth as its point map. Each is held against all the pictures, and only the best are worked out as meshes. A door or a drawer is its measured boards on its joint, a paper its own outline | RoboSkills (OpenRoboKit), SceneRig, Agentic Real2Sim, SIMPACT, StageCraft, LiteReality-Agent, RoboShadow, EmbodiedSWE, SceneMosaic |
| `place` | One fit gives the size, the place, the shape and each hold's own small move together (a hold whose pictures want more is tried turned about the line between the pads, as a thing swings there): the outlines of all pictures with what hides them left out, the depth, and the opening of the pads that closed on the thing. The feet of all the things say where the board is, and each is set down on what is under it | RoboSkills (OpenRoboKit), RoboShadow, SceneRig, SimFoundry, GALATEA, Agentic Real2Sim, SIMPACT, SceneMosaic, DexAgent |
| `track` | A thing goes with the gripper that has it and rests otherwise. Its own way through the pictures is not followed yet | |
| `colliders` | One hull where that is the shape, cut through its middle into up to eight parts, because nothing rights a hull that leans on its one flat side and it creeps, else convex pieces by CoACD from coarse to fine, until the hollows stay open, nothing sticks out and nothing is missed; flat sides are made flat; what takes CoACD too long is cut with less detail | SceneRig, SimFoundry, EmbodiedSWE, EnRealWorld, LiteReality-Agent, RoboShadow, InSpatio-R2S2R, DexAgent |
| `room` | The depth of all pictures without the things is one surface. What is flat in it becomes slabs, the rest convex pieces, and what a picture looks through stays open | EmbodiedSWE, StageCraft, LiteReality-Agent, HomeBody, SceneRig, RoboSkills (OpenRoboKit) |
| `scene` | The pictures become textures, the material gives density and friction, overlaps are parted, and everything comes to rest before it is written as asset records and a scene spec | RoboSkills (OpenRoboKit), SceneRig, LiteReality-Agent, SimFoundry, DexAgent, Agentic Real2Sim, InSpatio-R2S2R |
| `replay` | The recorded grippers go their ways through the scene twice, with the strength of an arm (80 N), so that they stay behind where something is in their way. First what they carried is tied to them and led along its recorded way until they let it go; then friction alone has to hold it. For either it counts the seconds a thing went with its gripper, those it was within 3 cm and 30 degrees of its recorded way, and how far it was from that in the end | RoboSimStudio, DexAgent, RoboShadow, RoboSkills (OpenRoboKit), Video2World |

Of the other catalogued works of this kind ABot-N1, EmbodiVerse, Recova, RoboUniverse-10K, RobotAgentBench, RobotArena Infinity, RobotArena∞ 360 and SkillWeaver do not publish the code that rebuilt their scenes; Nebius Physical AI has a guide to neural reconstruction; Genie Sim rebuilds places as Gaussian splats, which the module does not do yet; BART (Berkeley Agentic Robotics Toolkit) rebuilds a scene by RoboSimStudio, which is above; Code2RSI, DemoFoundry, Gemini Robotics Plugin for Antigravity, PyRUA-DataFarm and STRING have an agent make the scene, by instructions or as a program, which leaves no function to take over; Articulate-Anything, DiagGen and RoboSimGS have a model name the parts, the joints or the materials of one object: here the list of things does; EMPIRIC, LLMPhy, RoboBuilder and Swim2Real fit a simulator's numbers to what was recorded: not in the module yet; Real2SimLab runs and scores the reconstructions of others on benchmarks; IKER writes a reward in a scene it is given; ChatSim and DrivingBench are about driving.

Every stage leaves its result in `<dir>/reconstruction/stages`, so a run goes on where it was stopped, `--until <stage>` ends
one early and `--again <stage>` makes one and all after it anew; a run whose recording, list, corrections or options have changed since is
refused. The job writes `spec.json`, `reconstruction.json` (for each
thing how well it fills its outlines, what its collider's gates say, what it stands on, its mass and where that is from) and
`replay.json`. The launcher then has the scene audited. It is `passed` when nothing came out badly, and `partial`, kept
only with `--keep-partial`, when a thing is left out, fills less than 75% of its outlines, has a collider that fails its gates
or, tied to a gripper, neither goes with it nor is on its recorded way for 90% of a hold, or when the recorded grippers were not
driven through it (`--until scene`); what friction alone holds is said and decides nothing. A stored `scene` record has a
`recording` block with these numbers.

Without `--gripper` a recorded gripper is its two pads in the replay. With `--gripper <name>=<file>` it is a MuJoCo model
of the user's own (`scenes/real2sim/verify.py` states the file: the model, the body the track is of, the joint of each
finger with its places by opening, and the friction of its pads). Each finger's collision mesh is cut into slices, because the hull of a whole finger
fills the opening behind its pad. `replay.json` names what it was made with by its digest, and a run with another model makes
it anew. The contacts of the replay are not those of the scene as it is compiled, which are MuJoCo's defaults as in every scene here. They are
firmer (`solref` 0.006, `solimp` 0.95 0.99), because by the defaults 20 N press a carton of 150 g through a board of 3 cm, and their
friction cone is elliptic with `impratio` 100, because by the defaults a held thing creeps out from between the pads.

The job runs on the CPU. `--device cuda` draws through nvdiffrast instead, which NVIDIA licenses for non-commercial use
only; SAM 3D Objects uses it too. That model's code and weights are under the SAM License, and the weights are gated: ask for
them with your own account. CoACD and fast-simplification are MIT.

The module is `partial`. What a thing does without a gripper, or between its fingers, is not followed: `track.json` and `track.npz`
(`scenes/real2sim/track.py` states both) have room for it and the replay leads by it, and until a tracker writes them a thing in a gripper goes
stiffly with that, as the pictures of the hold have it between the pads. A lid does not come off its jar, though the corrections have a place for it. Without
depth every thing of the list needs its `rough` place, and the scene has no room. Not covered: cloth and liquids, depth
estimated from the pictures, mass and friction measured from the motion, and light (a texture keeps that of the recording, and
the scene lights it once more). The tests hold each part against made-up recordings whose truth is known, and run all
stages once with stand-ins for the two models.

With both models three real recordings of 20 s each went through the job from start to end, on one GPU and four processor cores. Who had
what when was given through the corrections, and either gripper was a model with the friction of its pads. The seconds are those of all holds in
which the thing was on its recorded way:

| recording | things | outlines filled, median and lowest | tied | by friction alone | by friction alone, contacts of the exported scene | minutes |
| --- | --- | --- | --- | --- | --- | --- |
| first | 4 | 96%, 93% | 9.6 of 9.6 s | 9.6 of 9.6 s | 1.9 of 9.6 s | 18 |
| second | 6 | 92%, 90% | 14.7 of 16.8 s | 4.4 of 16.8 s | 0.2 of 16.8 s | 23 |
| third | 13 | 91%, 70% | 7.5 of 10.8 s | 2.8 of 10.8 s | 2.2 of 10.8 s | 30 |

The friction of the first two needs the contacts of the replay. The scene that is written out compiles to MuJoCo's defaults, and the last column
but one is the same replay with those: little stays on its way in the first two, while the third, which loses most either way, hardly differs. A
simulation in which a gripper has to hold such things has to set the elliptic cone and `impratio` 100 itself.

By the launcher's rules the first is `passed` and the other two are `partial`: in each of them one collider fails its gates, in the third two things
fill 70 and 71% of their outlines, and five of their fifteen holds lose the thing before the end, among them such in which it turns between the
fingers, which is not followed yet. The first went through the launcher's command above too, as it stands there, with neither corrections nor a
model of the grippers: its holds were read from the pads, and it is `passed` after 20 minutes. One thing falls 42 cm there once it is let go,
because what it was put on was not rebuilt whole; how far each thing ends from its recorded place is in `replay.json` and decides nothing.

`infra/curriculum` (`src/infra/curriculum.ts`) teaches a target task in stages, as CurricuLLM and Eurekaverse do. A
proposer splits the task into stages of rising difficulty, the last being the task itself, and writes each stage's
instruction, reward program and checker:

```bash
node packages/embodied/src/scripts/curriculum.mjs <dir> --env CartPole-v1 --task "<the target task>" --model <provider/id> \
  --stage-steps 20000 --store <dir>
node packages/embodied/src/scripts/curriculum.mjs <dir> --env CartPole-v1 --task "<...>" --proposal <reply.md>
```

Each stage is trained by the reward loop's isolated job, starting from the previous stage's policy (`--init`). The
stage's checker judges the trained policy's evaluation episodes in a sandboxed child of its own (`--checker`). At a
rate of at least `--advance` (0.8) the next stage begins; otherwise the stage is trained again from its own policy, up to
`--attempts` (2) times, and then the curriculum stalls. A stalled curriculum's last policy is still judged on the last
stage. Unless `--no-baseline`, the last stage's reward is also trained from scratch for as many steps as the curriculum
used, and judged the same way, so `curriculum.json` shows whether the stages helped. The final judgement is by the
last stage's checker, which the proposer wrote; `--target-checker <check.py>` gives the operator's checker for the
target task instead, and it judges both the curriculum's last policy and the baseline. Every trained stage is a `reward`,
a `checker` and a `checkpoint` record; the checkpoint's parents are its reward and the checkpoint it started from.

`--samples <k>` trains k reward programs per stage from the same policy and goes on with the one the stage's checker passes
most (then the higher task return): the proposal's own, and k - 1 more the model is asked for with the programs of the
earlier stages. CurricuLLM trains three, and has the model choose from statistics of the trajectories. `--final-steps`
gives the last two stages a budget of their own, as its scripts do. The baseline gets the steps of every program that was
trained. `--init nearest` starts the first stage from the stored `checkpoint` whose task reads most like this one (TF-IDF over
the checker's instruction and the reward program), among those of the same environment, spaces and width whose file is
unchanged and whose own checker passed it at `--advance` (`src/infra/nearest.ts`; OMNI-EPIC resumes from the most similar
archived task by an embedding of its code).

Which task comes next is `task-sampler.mjs` (`src/infra/task-sampler.ts`): p(task) from a ledger of successes, or from eval
dirs, and a list drawn by it for an evaluation, for collecting episodes or for training:

```bash
node packages/embodied/src/scripts/task-sampler.mjs <ledger.jsonl | eval dir>... --rule find --n 4 --distinct --list
```

| `--rule` | weight of a task |
| --- | --- |
| `uniform` | 1 |
| `find` | FIND's: max(0.05, 1 - success rate of the last 20 episodes), none for an `--infeasible` one; the paper gives the floor no number |
| `tether` | Tether's: exp(-successes / 10), drawn without replacement |
| `rua-r1` | RUA-R1's: by a moving average (0.3) of its groups' success rates, 1 from 0.10 to 0.85, 0.15 above, 0.45 below, 0.10 after three groups without a success |

How hard an environment is made is `ladder.mjs` (`src/infra/ladder.ts`), with Eurekaverse's rule: `--levels` lists sets of
keyword arguments, easiest first; one policy is trained on over the rounds, a success above 80% goes one level up,
below 20% one down, and otherwise another variant of the same level comes:

```bash
node packages/embodied/src/scripts/ladder.mjs <dir> --env <id> --levels '[{"gap": 0.2}, [{"gap": 0.4}, {"gap": 0.4, "seed": 1}], {"gap": 0.6}]'
```

The levels are the operator's: no model writes an environment here, as Eurekaverse's does. Not covered either: trees of tasks
(Neso), and quotas per task within one batch of rollouts (RUA-R1).

`exec/mpc` (`src/infra/mpc.ts`, the services' `pi_embodied_services/mpc/`) plans with a sampling planner on copies of
the environment itself, the setting GIF-MCTS calls planning on the true environment: no language model, nothing
learned, and a CPU is enough:

```bash
node packages/embodied/src/scripts/mpc.mjs <dir> --env Pendulum-v1 --planner mppi --episodes 2 --store <dir>
node packages/embodied/src/scripts/mpc.mjs <dir> --env MountainCarContinuous-v0 --planner cem --reward reward.py
node packages/embodied/src/scripts/mpc.mjs <dir> --store <dir>           # a job that already ran, here or elsewhere
```

MPPI and CEM (numpy) keep a mean action sequence of `--horizon` steps, sample `--samples` sequences around it between
the action space's bounds, and move the mean towards the better ones `--iterations` times: MPPI by weights
(`--temperature`, relative to the spread of the samples' returns), CEM by refitting to its `--elites`. An option of the
other planner is refused. At every step the real environment's state is copied into a second in-process copy, the
samples are rolled out there, and the plan's first action is executed. A gymnasium environment has no call that copies
its state, so `mpc/envs.py` holds an adapter per supported environment that says where the state lives; the time
limit's step counter travels with it. Pendulum-v1 and MountainCarContinuous-v0 have one, a module given with `--import`
may add its own, and an environment without one, or whose actions are not a bounded `Box`, is refused. A job is
deterministic given `--seed`: episode `i` is reset with `seed + i` and plans from a generator of its own.

The planner maximises the environment's own reward, or an operator's reward program (`--reward`, the form and check of
the training job's). The program is loaded in the planning process, so one a model wrote is refused. A `reward` record
does not say who wrote its program, so a record is never taken as a program, and a file is recognised by the marks the
jobs that run a model's program leave: a reward loop's `loop.json` or a curriculum's `curriculum.json` in a directory
above it, the isolated job's `train.json` beside it, or a checkpoint in the store that the isolated job trained under
the same text. Running such a program in the sandbox (`rl/sandbox.py`) is a later step. Episodes are scored by the
environment's own reward either way.

The job writes `mpc.json`, `actions.npz` (the actions it executed, which replay to the recorded returns) and the
program it planned under: the planner and its settings, per episode the return, the length and the environment's
success flag (`info`'s, or termination where the adapter says termination is the goal, and `success_from` says which;
null where the environment names no success, as Pendulum), the same episodes under uniformly random actions, the
seconds and model steps it took, and the composition that ran. The composition names the environment as the training
job's does (`robot` is `gym:<env>`; an in-process gymnasium environment is no `env` module), the planner, its settings
and seed, the judge (`env`, `env:terminated`, or null when no episode was judged), the environment's `--kwargs` when it
was given any (both copies are made with them; the files among them as `assets`, by digest), and the modules that ran:
`exec/mpc:mppi` or `exec/mpc:cem`, with `act/reward` only when a program steered the plan. The program itself is left
out, so the gate can compare two reward programs planned alike (`--kind reward`). The reader refuses a directory whose
actions or program are not the ones `mpc.json` names, or whose composition is not the one its other fields give. With
a store the episodes are a `trajectories` record of `exec/mpc` under the program's `reward` record; the record's body
is the account, so a job the environment did not judge still says what ran. When every episode was judged there is
also an `eval_report` whose parents are both, under the account's composition. A `--seed` past 2^53 - 1 is refused,
since a JSON reader would round it and the record would name a seed that did not run.

Not part of this yet: a call the planner loop could plan through (no env server can copy its state), a model's reward
run in the sandbox, MuJoCo and robot environments, models that are learned or generated instead of the environment
itself, and runs at a paper's budget. With its own reward MountainCarContinuous-v0 pays only at the goal, which no
short random plan reaches, so the planners stay put there; an energy-shaped operator reward reaches it.

`act/controller` (`src/infra/controller.ts`, the services' `pi_embodied_services/utils/controller_exec.py`) rides a
controller program at control rate on a gymnasium environment, with no language model in the loop. It is the half of
code as policy that runs after the writing: Thinking Faster's second arm has a model write `control(state)` and then
lets that function ride alone at 20 Hz. The program here is Python text whose `step(obs)` is called once per control
tick with the observation and returns the action:

```bash
node packages/embodied/src/scripts/controller-run.mjs <dir> --env CartPole-v1 --controller pd.py --hz 50 --store <dir>
node packages/embodied/src/scripts/controller-run.mjs <dir> --env Pendulum-v1 --controller swing.py --hz 20 \
    --limits limits.json --limits-mode clamp --episodes 5
node packages/embodied/src/scripts/controller-run.mjs <dir> --text      # a job that already ran, here or elsewhere
```

```python
def reset(obs):          # optional: once per episode, under no deadline; None, or the action to hold at first
    return None

def step(obs):           # once per control tick: the action for this tick
    x, v, angle, rate = obs
    return 1 if angle + 0.5 * rate > 0 else 0
```

`step` and `reset` take exactly `obs`, a copy of the environment's observation, and the program imports `math` and
`numpy` only. `step` returns one action of the environment's own action space, as the gym bridge's `step` takes it.
The module is loaded once per job, so what it keeps at module level lasts over the ticks and the episodes. The
environment is made as the gym bridge makes one: `--env` is a registered id or `module:callable`, with `--kwargs` and
`--import`; an environment that names no step limit needs `--max-steps`. Episode `i` is reset with `seed + i`.

`--hz` is the control rate that one step of the environment stands for, and the period is its inverse. The simulation
waits for the program, and the time `step` took is charged in ticks: an answer within the period runs on its own tick,
and a later one missed `ceil(time / period) - 1` deadlines. On each of those ticks the previous action is held, the
one the environment last ran or the one `reset` named, and then the late answer runs on the next tick (`--late apply`,
the default and the rule of Thinking Faster's controller host) or is dropped (`--late drop`); the program is next
called with the observation that follows. A late first answer with nothing to hold runs on its own tick and is still
counted late. An action that held ticks or ran late is marked so in `actions.npz` (`source_<i>`: 0 in time, 1 held, 2
late), and the account counts the late ticks, the held ones among them, the calls that overran and the answers dropped.

Every action, a held one included, passes the gym bridge's check of the action space and then, with `--limits`, the
shared limit filter (`exec/safety`, `components/limits.py`) before it reaches the environment. In `clamp` mode an
action outside the limits is clamped and counted; in `refuse` mode, the default, it ends the ride (`limits`) before
anything steps. A ride also ends when the program raises (`error`) or returns what is no action of the space
(`action`). These three ends are recorded with their reason and end the ride, not the job; the next episode still
rides. That holds for whatever the program raises, a `KeyboardInterrupt`, a `SystemExit` or an exception class of
its own included. A real signal is another thing: the operator's Ctrl-C goes to the job, which never runs the
program and ends the riding child, and the child takes SIGINT with the system's default action, so a signal sent
to it ends it (the job fails and writes no account) and is never raised inside `step`.

The program is someone else's code, a model's or a paper's, so it runs as the isolated training job runs a reward
program (`rl/sandbox.py`): a child builds the environment, sets its limits, on a root Linux server drops to the sandbox
uid for good, and only then reads the program. Where no uid of its own can be given (not root, or not Linux) the job
is refused with exit status 3 unless the operator waived isolation for a host isolated another way
(`PI_EMBODIED_CODE_ALLOW_UNISOLATED=1`), and `isolation` in the account says which it was: the uid, or the waiver. The
sandbox does not cut the network, and the account says that too (`isolation.network` is `open`); a host that must keep
a program off the network runs the job in a container. The job's own process never loads the program. The child
leaves the action it sent at every tick, and the job replays them on an environment of its own under the same seeds,
through the same checks and limits: the returns, lengths, success flags and limit counts of the account are the
replay's. A replay whose observations differ from the child's is refused, so an environment that is not deterministic
under its seed cannot be ridden this way yet. Which ticks were late and how long `step` took only the child can know,
and `isolation.timing` marks them as the sandbox's.

The job reads back at most 32 MiB of actions and 8 MiB of per-episode summary from the child, and refuses before
anything rides a job whose episodes and step cap could leave more (the summary allows about 1,300 episodes).

The job writes `controller.json`, `controller.py`, `actions.npz` and the limits file when there was one. The account
holds the environment and its `kwargs`, the program's digest, the rate, the period and the late rule, the limits by
file, digest, mode and bounds, per ride the return, the length, the environment's success flag where it reports one in
`info` (null where it names none, as CartPole and Pendulum), how the ride ended and why, its late and held ticks and
what the limits did, the totals, the isolation and the timing. Its composition names the environment as the other jobs
do (`robot` is `gym:<env>`), `controller` as the planner, the settings, the limits by digest, the judge, and the
modules that ran: `act/controller`, with `exec/safety` only when a limits file held the actions. The program is left
out of the composition, so two controllers ridden alike can be compared, and is named by its digest in the account.
The reader refuses a directory whose program, actions or limits file are not the ones `controller.json` names, an
account whose counts do not agree with each other, and one whose composition is not the one its fields give. How a
ride ended and its reason are held to one set of rules by the job as it writes the account and by the reader
(`test/fixtures/controller-ends.json` holds the cases both decide). With a store the rides are a `trajectories`
record of `act/controller`, and an `eval_report` under it when the environment judged every ride; the report's
composition names the limits file by its digest (`limits`), as the other reports name theirs.

The gym bridge gets no `controller.run` tool with this: a tool that takes a controller would need a planner session
that writes one, and a session's model can already step its own loop in code mode. The job is the provider, and the
writing half (a session that writes, practises and submits a controller) is a later step.
`pi_embodied_services/robots/gym_bridge/adapters/` holds what such environments need to reach the bridge: a base class
that puts a repository's own environment class, one with its own observation dictionary and command, behind the
Gymnasium calls, so that `--env <module>:<callable>` serves it and a controller rides it.

Not part of this yet: Thinking Faster's own held-out rides (they need its repository in its own Python on a root
Linux host, behind an adapter; its declaration is `catalog`, and the index's licence guess `NOASSERTION` is settled by
its README, "The code in `code/` and `controllers/` is under the MIT License"), MuJoCo rides of any kind, a network
cut for the sandboxed program, rides in real time against a simulation that does not wait, and a controller kept as a
record of its own.

`exec/drone` has its first provider: Jev_Drone's MuJoCo quadrotor behind the gym bridge
(`pi_embodied_services/robots/gym_bridge/adapters/jev_drone.py`). Jev_Drone (`RomanSlack/jev-drone`, MIT) flies a Skydio
X2 through a five-station obstacle course with three layers of ordinary code under a hosted judgment model: a geometric
controller at 500 Hz (`flight.Pilot`), guidance with a safety reflex at 50 Hz (`run.Guidance`) that turns one of six
maneuvers into velocity and yaw setpoints, and a camera summary at 15 Hz (`flight.Eye`). Nothing of it is copied. The
adapter imports those modules from a clone at commit `974b4737` and puts them behind the Gymnasium calls, so the
planner's action is a guidance command and never a motor command: element 0 of the action names it by position
(`hold_course`, `gap_left`, `gap_right`, `climb`, `brake`, `reacquire`). A guidance that also flies to points adds a
last command `go_to` with the point in elements 1 to 3; Jev_Drone's own takes the six maneuvers only. The course is a
chase: a rover drives ahead through the stations, the guidance follows it, and a maneuver says how to pass what is in
the way. The guidance takes a maneuver only where its own rules allow it (something near, or the rover out of view;
`climb` only with every way round blocked and clear air above), and its reflex overrides any command; the action's
description tells the planner so. The observation is the drone's state by name (position, velocity, yaw, progress along
the course, time, how many things it touched, the command last held), the scene summary that Jev_Drone's own model reads
(the free range in five sectors and above, at and below its height, where the rover is), and how many guidance ticks of
the last window the command and the reflex changed. With `render_mode` set to `rgb_array` the drone's camera is the
bridge's `render` camera. Success is the drone having passed `goal_m` along it (59 m by default, just past the last
pillar at 58 m; the 77.5 m of the README's run is how far a drone can follow the rover in 65 s, not a mark on the
course). A drone on the deck for 1.5 s ends the episode unsolved, and an episode that has not after `episode_s` of
flight (65 s by default) is truncated unsolved. An episode is a whole number of windows, so an `episode_s` that is not
is rounded up to the next one: 65 s in 0.4 s windows is 163 windows, 65.2 s of flight. The reward is the new ground made
in the step, in metres.

The timing differs from Jev_Drone's own and is declared. There the judgment model runs beside the flight on a wall
clock: the drone keeps flying while the model thinks, and a judgment that comes late is dropped. pi blocks for one
call at a time. One step here therefore holds its command for one commit window, `window_s` of simulated time (0.4 s
by default, 20 guidance ticks), flies it, and returns, and the simulation is paused until the next step, however long
the planner takes. A run through the adapter says nothing about a planner's latency. The environment states the
rule in numbers (`timing`: the window, the guidance and control rates, the clock, and the flight time an episode can
reach, `episode_s`, beside the one asked for, `episode_s_asked`), the bridge serves it in `env.get_env_meta`, the
planner reads it in the action's description, and the run's result carries it.

The adapter declares the module itself. An environment may name the registry modules an episode of it runs
(`declared_modules`), the bridge passes them on (`env.get_env_meta` `modules`), and the run records them beside
`env/gym-bridge`. `checkProvides` reads manifests and cannot see such a declaration, so the gym bridge checks it when
the episode starts (`checkDeclared`): a module the registry lacks or marks planned stops the start, as does one of a
class that is pi's own to record (an environment declares `env`, `obs` and `exec` modules) and `exec/safety`, which
is recorded only when a limits file held the actions. The Isaac Lab backend declares `env/isaac-lab` the same way.
`--gym-limits` holds the command as it holds any action, so a limits file with `action_high: 0` leaves a run
`hold_course` alone.

On a Linux host, in the gym bridge's venv (`services/setup.sh gym-bridge`, or any Python with the services tree on
its path) with Jev_Drone's requirements added (`mujoco`, and `typesafe-sdk`, which its modules import; the adapter
never calls the hosted model, so no key is set):

```bash
W=${PI_EMBODIED_WEIGHTS:-~/.cache/pi-embodied}
git clone https://github.com/RomanSlack/jev-drone $W/jev-drone
git -C $W/jev-drone checkout 974b4737
(cd $W/jev-drone && ./setup.sh)                      # its own venv, and the Skydio X2 model the course needs
source services/.venv-gym-bridge/bin/activate && uv pip install -r $W/jev-drone/requirements.txt

# the hold_course ablation: no model, every window hold_course, through the bridge's own step
(cd services && MUJOCO_GL=egl python -m pi_embodied_services.robots.gym_bridge.adapters.jev_drone --out hold_course.json)

# the env server alone, and a planner on it (pi starts the server itself)
(cd services && MUJOCO_GL=egl python -m pi_embodied_services.robots.gym_bridge.env_server \
    --env pi_embodied_services.robots.gym_bridge.adapters.jev_drone:make --embodiment drone \
    --kwargs '{"render_mode": "rgb_array"}')
MUJOCO_GL=egl pi -e packages/embodied/src/robots/gym_bridge \
    --task pi_embodied_services.robots.gym_bridge.adapters.jev_drone:make --gym-embodiment drone \
    --gym-kwargs '{"render_mode": "rgb_array"}'
```

The adapter refuses to start without the clone, and says where it goes and at which commit. It reads the commit from
the clone's `.git` (`HEAD`, or the ref `HEAD` names: what `git -C <clone> rev-parse HEAD` prints) and takes only one
that starts with `974b4737`; a folder without a `.git`, an unpacked archive for one, has no commit to check and is
refused. Files changed in the working tree are not detected. `--gym-kwargs '{"clone": "<dir>"}'` names another
directory. The ablation writes an account with the windows flown, how the episode ended, the environment's verdict
and its info (progress, collisions), the timing, the limits when a file was given, and the modules that ran
(`exec/drone`, with `exec/safety` under a limits file). Its `command` is what the environment flew, read from the
environment's info after every window. Limits that clamp can rewrite the command before it steps (`--limits-mode
clamp` with `action_low` above 0 turns `hold_course` into another maneuver): the ablation stops at the first window
that flew anything else, writes no account and exits 1 with the reason, as it does without the clone or when the
clone's classes do not fit. It is close to Jev_Drone's own `--no-jev` baseline, which also searches for a rover it
lost.

What the adapter needs of the three layers is a small protocol in the same file (a world that steps, gives its state,
its progress and its collisions; a guidance that takes a command and gives setpoints; a pilot that turns a setpoint
into motor commands), and the tests fly stand-in layers with that protocol. One function, `bind`, maps the clone's
own classes onto it, and does around them what the clone's episode loop does, at the same steps: the start its seed
gives, the moving rover, turnstiles and gate, the eye's look every 33 physics steps, and the end of a flight whose
drone lies on the deck. The argument lists it uses are checked as the rig is built: a method the class does not define
or a mismatch stops the start, the mismatch with the class's real signature.

It has flown the clone's course on a Linux host (2026-12-24, MuJoCo 4.2, software rendering). Four flights, 83,934
physics steps in all, were flown again through the clone's own `run.episode` with the same commands in the place of its
hosted model: position and attitude were the same at every step. `hold_course` alone stops at the low beam, 18.0 m in
40 s with no collision (the README's baseline stops at 17.7 m). Four lines of rules over the state (climb when the
sectors are blocked and the air above is clear, a gap when the center is, reacquire when the rover is lost) pass the
course from seed 0 in 46.0 s with no collision, and from seed 1 end on the deck at 38.4 m after three: a check of the
adapter and no result of a planner. A planner has flown it too (Qwen3.8-27B on vLLM, 2026-12-24): seeds 0 and 1 both
to the end of the course, at 59 m.

Not part of this yet: Jev_Drone's own planner, asynchronous and advisory, with its hosted model; its tunnel
experiment; and the other Jev works (the PX4 room search among them).

`loop/finetuned` has a second provider: a SPAR model as the planner (`--model spar/<provider>/<id>`,
`src/modes/spar`). SPAR (`manyuan97/spar`, Apache-2.0, arXiv 2612.22941) is a 9B VLM that reads the measured state as
JSON and the camera images and answers with one JSON block that changes every quantity of the state, in one
conversation that keeps every earlier turn with its images. The provider writes that conversation as SPAR's own client
does (the released zero-CoT "Fast" checkpoints' form: the reply is begun for the model up to its first number,
temperature 0, thinking off), asks a model of pi's registry for the answer, and carries it out as one tool call. The
begun reply is vLLM's (`continue_final_message`), so the model is served by vLLM over `openai-completions`.

The robot side is `--setpoints` (`src/primitives/setpoints.ts`), so far on LIBERO: `setpoint_state` returns what SPAR
reads and `setpoint_delta` carries out one action and returns the same after it. SPAR was trained in closed loop on one
motion law, and `robots/libero/setpoint.py` is that law, ported from its evaluation: it works from the simulator's mass
matrix and joint state at every control step, ends a motion when the target is reached and the arm is at rest or when
something holds it up, and steps through the env server like every other tool, so the video, the step count and the
success latch stay the platform's. The conventions are SPAR's: the robot base frame in centimeters and radians, 512x512
JPEGs turned by 180 degrees, and the task's words "left" and "right" swapped with them. The two tools are ordinary
primitives and any planner may be given them.

```bash
vllm serve SPAR-9B-RL-LIBERO-Fast --served-model-name spar-9b --dtype bfloat16 --limit-mm-per-prompt '{"image": 160}' \
  --enable-prefix-caching --mamba-cache-mode align
src/robots/libero/eval.sh runs/spar libero_spatial 0-9 0 --libero-type standard --setpoints \
  -e src/modes/spar --model spar/<provider>/spar-9b
```

An episode ends when LIBERO reports success, after 35 answers (`--spar-max-turns`) or the control steps SPAR's
evaluation gives the suite (220, 280, 300, 520 and 400 for spatial, object, goal, 10 and 90), or at an answer that is
no action. Each answer is a `spar_step` entry. Two things differ from SPAR's evaluation: LIBERO is settled by RLinf's
fifteen steps after a reset where SPAR's takes ten, and its history compaction and speculative decoding are left out.

Runs with SPAR-9B-RL-LIBERO-Fast (2026-12-24, vLLM in BF16 on one A100, seed 0 of each of the 40 tasks, robosuite 1.5):
10 of 10 on spatial, object and goal, 5 of 10 on LIBERO-10. All five failures had used their 35 answers. LIBERO-10
again with `--spar-max-turns 70` and the same 520 control steps gives 9 of 10; the tenth ran out of steps. The model
card reports 99.6, 100, 99.8 and 98.6% over 500 episodes each. 35 is the default of SPAR's own script; AsyncRUA (arXiv
2612.35234), which measured 99.45% over 2,000 episodes with the same checkpoint, gives an episode 100 answers and
LIBERO-10 780 control steps. Give LIBERO-10 more answers. Every answer adds two images to the conversation and vLLM
refuses a request above `--limit-mm-per-prompt`, so that number has to be at least twice `--spar-max-turns`.

On LIBERO-Pro (2026-12-26 and 27, `--libero-type pro`, seed 0 of the ten tasks of each suite) an episode has its base
suite's control steps. The task files are the published ones, `zhouxueyang/LIBERO-Pro` at c86fc3b8:

| perturbation | 35 answers | 70 answers | the report |
|---|---|---|---|
| language | 31 of 40 | 38 of 40 | 96% |
| object | 27 of 40 | 30 of 40 | not given |
| position (`swap`) | 16 of 40 | 22 of 40 | 62.9% |
| task | 27 of 40 | 31 of 40 | 80.2% |
| all | 101 of 160 | 121 of 160 (76%) | 80.25% over 1,510 episodes |

The 35-answer column of object and task counts the successes of the 70-answer runs that took at most 35.

`RLinf/LIBERO-PRO`, which `setup.sh libero-pro` installs, has the same language and position files, but ten task
definitions and thirty init-state files of its object and task suites (d1e11fb1) are others. With those, 29 of 39 and 27
of 37 episodes succeed with 70 answers. Four of the thirty hold no states (`libero_10_object` 4, `libero_10_task` 2,
`libero_spatial_task` 3 and 7): those tasks cannot start, and the env server says so. For numbers to set beside a
paper's, download the published `bddl_files` and `init_files`, and give `--libero-config` a directory whose `config.yaml`
names them, with the other paths of `~/.liberopro/config.yaml`.

`--spar-schedule` puts such an episode on a clock that runs while the model answers (`src/modes/spar/schedule.ts` and
`robots/libero/timed.py`). By default (`off`) the simulator waits and thinking costs nothing. With `sync` the arm holds
its pose for as long as each answer took, in control steps of 50 ms. `async` is AsyncRUA (`SuhZhang/AsyncRUA`, MIT, arXiv
2612.35234), which keeps the arm moving with the same frozen model. While one command is carried out the model is asked
for the next from the latest images and the state expected at the command's end; this forecast is not kept in the
conversation. After the motion the new observation is answered as always, and meanwhile the arm already moves on the
forecast, with the gripper left alone. When a number of the answer comes out more than 1 cm or 0.05 rad from the
forecast's, or the gripper differently, the arm brakes until the answer is complete. When both moves are at least 2 cm
long, turn by at most 60 degrees and leave the gripper, the arm goes on past the waypoint without stopping.

The simulator cannot run while a request is out, so the times are measured first (from the request to its last text)
and played by the motion: `setpoint_delta` takes them as `timing` and returns in `clock` where the steps went. An
episode has AsyncRUA's budgets, 100 answers and 330, 420, 450 or 780 control steps for spatial, object, goal and
LIBERO-10, waiting included; `--spar-max-steps` replaces them. A request above two seconds stops the simulator, and the
clock counts it. The episode's time is a `spar_clock` entry: waiting plus executed steps. It depends on the server and
its load, so compare schedules on the same one, or play its times as another server's with `--spar-time-scale`. AsyncRUA's reuse of the forecast as draft tokens of the answer is left out: it is a plugin of the
inference engine and changes the speed only.

The server decides how much there is to gain. The checkpoint is a hybrid model (Qwen3.5: linear attention with a
recurrent state), for which vLLM 0.27.1 leaves prefix caching off, so every answer reads the whole conversation again:
add `--enable-prefix-caching --mamba-cache-mode align`. Do not add n-gram speculation: with it answers came out with
repeated digits (`-0.4.1`), which are no JSON. An episode of 100 answers needs `--limit-mm-per-prompt '{"image": 202}'`.

Runs of 2026-12-25 (seed 0 of the 40 tasks, both schedules at once on one A100 with prefix caching, 1,500 control steps
an episode; the times are means over the pairs in which both succeeded):

| time of an answer | sync | async | episode, sync | episode, async | async faster |
|---|---|---|---|---|---|
| 0.9 s, as measured | 39/40 | 36/40 | 26.4 s | 32.7 s | 0 of 36 |
| 0.36 s (`--spar-time-scale 0.4`) | 39/40 | 39/40 | 16.9 s | 15.5 s | 33 of 38 |

So `async` pays when a forecast takes less time than the arm needs for a command, about half a second here. On a slower
server it costs time: the arm waits for the forecast too, and no waypoint is passed without stopping (2.4 an episode at
0.36 s). With AsyncRUA's own budgets and 0.9 s an answer the steps run out in waiting; the three failures of `async` on
LIBERO-10 ran out of the 1,500 as well. AsyncRUA reports 11.47 and 7.92 s on an H100 with its own engine.

`loop/finetuned` has a third provider: an ETA0 model as the planner (`--model eta0/<provider>/<id>`, `src/modes/eta0`,
arXiv 2612.40976, `OpenMOSS/OpenETA` at `0dfc5fe6`, Apache-2.0). ETA0-27B reads each observation as two pictures of
512 px and a JSON text: the agentview camera, the wrist camera with the measured tool point, the jaw line and the
robot base's axes drawn on it, and the measured state in mm and degrees in the base frame. It answers with one JSON
action: `move_to` (a relative pose reached in 1 to 60 control steps at 20 Hz), `motion_traj` (key poses with their
steps) or `finish`. LIBERO serves this with `--eta0=true`: `eta0_observe` and `eta0_segment`
(`robots/libero/eta0.py`, with OpenETA's overlay drawing ported in `eta0_overlay.py`). A segment's interpolated pose
is the controller's goal itself at every step, as in OpenETA's executor, the gripper opens, closes or holds
throughout, and the segment ends early when the tool is more than 180 mm behind its goal. The provider keeps one
conversation as OpenETA's minimal harness writes it: its system prompt word for word, the answers with their
reasoning, what each segment did, a refusal's reason, and the pictures of the last eight observations. It asks the
base model with OpenETA's sampling settings (temperature 0.8, top-p 0.95, top-k 20, repetition penalty 1.08, thinking
kept, the seed 1234 going up by one with every answer).

```bash
pi -p -e src/robots/libero -e src/modes/eta0 --eta0=true --libero-type standard --suite libero_object --task 0 \
  --seed 0 --model eta0/<provider>/eta0-27b "Solve the task."
```

An episode ends when the simulator reports the task done, when the model answers `finish`, and after
`--eta0-max-calls` answers (120) or `--eta0-max-actions` segments (40). What is ported is the minimal loop. Left out
are the parts ETA0's reported runs had on top of it: the compaction of a long conversation, the depth and marking
queries, the progress query, the simulator's own success fed back on `finish` and the larger budgets (360 answers,
120 segments), as well as the request workbench and supervisor. A long episode can therefore outgrow the server's
context. Serve the weights with vLLM as OpenETA's `deploy/serve_vllm.py` does (`--reasoning-parser qwen3
--chat-template-content-format string --mm-processor-kwargs '{"max_pixels":262144}' --generation-config vllm
--no-enable-prefix-caching`). The recorded actions of such an episode do not replay it, because the controller's goal
is set beside them.

A first run with the released weights (2026-12-29; tasks 0 and 1 of each suite, seed 0, one attempt each, ETA0-27B in
BF16 on one A100 behind vLLM with a 131,072-token context): 6 of 8 episodes succeeded, 2 of 2 on libero_spatial and
libero_object, 1 of 2 on libero_goal and libero_10. A success took 10 to 24 answers and 225 to 678 steps. Of the two
failures, the model gave up one after 12 answers, and the other reached the 50-minute limit after 33 answers with a
prompt of 116,080 tokens. Four episodes at once took 20 to 51 minutes each. Eight episodes are a check that the
port works, not a success rate to set beside the paper's.

`loop/finetuned` has a fourth provider: a PRIME model as the planner (`--model prime/<provider>/<id>`, `src/modes/prime`,
arXiv 2612.33800, `UMass-Embodied-AGI/PRIME` at `3fe253a9`, Apache-2.0). PRIME-27B writes one Python program a turn
against a fixed interface and measures from the cameras itself: `get_cloud()` gives one camera's points in the robot
base with their source pixels, `move_tcp` an absolute pose along a straight line, `close_gripper`, `release_gripper`,
`set_gripper`, `wait`, `look` and `check_reachable` the rest, in a namespace that lasts the episode. At the start of
every turn it reads the robot's state, the agentview and wrist pictures (512 px) and the remaining budget. LIBERO
serves this with `--prime=true`: `prime_observe` and `prime_exec` (`robots/libero/prime`). The server writes every
text as PRIME's runtime does for its LIBERO evaluation (the system prompt with the interface text, the tool
definitions, the result of a program, the budget) and corrupts the rendered depth with PRIME's stereo noise model
before it builds the cloud. The provider keeps the conversation as PRIME's runner does and asks the base model with
the settings of that evaluation (temperature 0.2, 8,192 tokens an answer, thinking kept, 60 turns).

```bash
pi -p -e src/robots/libero -e src/modes/prime --prime=true --libero-type standard --suite libero_object --task 0 \
  --seed 0 --model prime/<provider>/prime-27b "Solve the task."
```

What differs from PRIME's own runtime: `move_tcp` and `check_reachable` plan with a numerical inverse kinematics on
the MuJoCo model (joint limits and the arm's own collision geometry) instead of cuRobo, and the arm follows the plan
through LIBERO's operational-space controller instead of PRIME's joint tracking; the episode starts from the
platform's reset; the history window drops the oldest turn once a prompt reached it, without a token count before
each request; `move_tcp`'s speed argument, the second arm and the run without depth are not ported; an opening
counts as set or released within 4 mm, not 1 mm, because LIBERO's fingers rest short of the commanded opening.
Programs run in a worker process under the code mode's own isolation, a uid of its own on a root Linux server, with
PRIME's seccomp filter (no sockets, no new processes) and Landlock file rules added where the kernel has them; PRIME
itself refuses to run without Landlock. Under the uid alone a program still reads every file open to all. Serve the
weights with vLLM and `--enable-auto-tool-choice --tool-call-parser qwen3_xml --reasoning-parser qwen3`.

A first run with the released weights (2026-12-29; seed 0, one attempt each, PRIME-27B in BF16 on one A100 behind vLLM
with a 262,144-token context): 1 of 3 episodes succeeded. Task 1 of libero_object succeeded after 12 answers and 248
steps. On task 0 of libero_object the model placed the can 7 cm from where it stood, closed on nothing until its
31st answer, then held the can and reached the 90-minute limit after 33 answers with a prompt of 137,240 tokens. On
task 0 of libero_spatial it reported the bowl on the plate after 28 answers and the simulator did not count it. An
answer took about three minutes (some 4,000 generated tokens at 24 a second), so an episode runs for an hour or more.
A grasp at the simulator's own pose of that can lifts it, and the cloud lies within 2 cm of it: the miss was the
model's. Three episodes are a check that the port works, not a success rate to set beside the paper's.

`loop/finetuned` has a fifth provider: a RUA-R1 model as the planner (`--model ruar1/<provider>/<id>`,
`src/modes/ruar1`, arXiv 2612.41437, Apache-2.0). Its harness is RPent's `robots/rl` (`RLinf/RPent`, branch
`reproduce/rua-r1` at `b732f22`), ported for LIBERO. RUA-R1 makes one tool call an answer against four tools and
reads positions in centimetres in the robot's base frame (x forward, y left, z up, origin at the mount), with the
tool point between the finger pads: `view_env` shows the latest pictures, `segment` asks SAM 3 for one object's mask
on a recorded picture and measures its visible surface, `back_project` gives the position of a pixel, a box or a
mask, and `execute_actions` runs up to four `move_to` and `set_gripper` items in order. LIBERO serves this with
`--ruar1=true`: `ruar1_brief`, `ruar1_perceive` and `ruar1_execute` (`robots/libero/ruar1`). The server writes what
RPent's harness writes: the system prompt from RPent's own prompt files, the four tool schemas, the opening with the
task, the measured state, the coordinates block and the step-0 agentview and wrist pictures (512 px, visual geoms
only, metric depth), and every result text. A motion is RPent's servo on the native delta OSC_POSE action (steps of
at most 3 cm and 0.12 rad, reached within 4 mm and 0.02 rad at rest, stopped after 15 steps without progress or 300
steps), the gripper is a normalized opening with `jaw_mm`, a move that falls short stops the list, and a gripper
stopped by what it holds does not. `segment` goes through the platform's SAM 3 service (`--sam3`, the same
`sam3.segment` call RPent's client makes, lowest score 0.2). The provider keeps the conversation as RPent's rollout
does (tool results as a JSON list, a view's pictures in a following `<tool_response>` user message, `Validation
feedback:` for a call that is not run, at most one such answer in a row) and its compaction: past 115,000 prompt
tokens the pictures of all but the opening and the last four picture messages and the reasoning of all but the last
four answers are dropped, and only then the history is cut to its last ten messages behind the opening. It asks the
base model with the settings of RUA-R1's evaluation (temperature 0.6, top_p 0.9, top_k 20, 8,192 tokens an answer,
thinking kept, 100 answers, a 131,072-token window).

```bash
pi -p -e src/robots/libero -e src/modes/ruar1 --ruar1=true --libero-type standard --suite libero_object --task 0 \
  --seed 0 --libero-max-steps 25000 --model ruar1/<provider>/rua-r1 "Solve the task."
```

What differs from RPent's own runtime. The model: pi parses the answer, so a call's arguments go back into the
history re-serialized, and arguments that are no JSON reach the schema check as pi repaired them instead of getting
RPent's malformed-call feedback; the prompt size between requests is the last request's measured tokens plus RPent's
character estimate of what was added, without its tokenizer; `top_k` and `chat_template_kwargs` are sent to every
server (RPent sends them to SGLang only; `--ruar1-openai` leaves them out); a transport error is retried by pi and
is then the turn's error, without RPent's episode retry. The tools: the four schemas are written out by hand in
pydantic's layout and checked by a validator of our own in python-jsonschema's wording (pydantic and jsonschema are
not dependencies here; 60,000 random calls gave the same first error as python-jsonschema); a whole-valued float is
taken where an integer is asked; a failure inside a motion is the call's error, not a latched infrastructure error;
an operator's stop ends the call; parallel read calls, the seen-view rule, the sim-to-real perturbation, the robust
depth filter and the mask erosion (all off in RUA-R1's LIBERO evaluation) are not ported. The episode: it starts
from the platform's reset (the same 15 open-gripper steps) on the platform's task and seed; its step limit is
`--libero-max-steps` (10,000 unless set; RUA-R1's evaluation uses 25,000); the pictures come from a second MuJoCo
renderer beside robosuite's own. pi's session shows three tools (`ruar1_brief`, `ruar1_perceive`, `ruar1_execute`)
and its own `finish`; the model sees RPent's four and never `finish`. Serve the weights with SGLang or vLLM with
tool-call and reasoning parsing for Qwen3 (`--enable-auto-tool-choice --tool-call-parser qwen3_xml
--reasoning-parser qwen3` on vLLM), and start a SAM 3 server for `--sam3`.

A first run with the released weights (2026-12-29: RUA-R1 in BF16 on vLLM and the SAM 3 server on one A100, a
131,072-token window, seed 0 of the ten tasks of each of the four suites, a 25,000-step limit, four simulators at
once) succeeded in 37 of 40 episodes: 10 of 10 on `libero_object`, 10 of 10 on `libero_spatial`, 9 of 10 on
`libero_goal` and 8 of 10 on `libero_10`. A successful episode took a median of 7 answers, 263 control steps and
about three minutes. The three failures (opening the middle drawer, the two mugs on the two plates, the mug into
the microwave) each used all 100 answers, with most action lists stopped at a stalled move; their prompts ended
near 114,000 tokens, just under the compaction threshold, so compaction has not yet run with the model.

On LIBERO-Pro (2026-12-30, the same weights and server, `--libero-type pro`, seed 0 of the ten tasks of each suite, a
25,000-step limit) an episode had 40 answers (`--ruar1-max-turns 40`), not the 100 of the run above:

| perturbation | spatial | object | goal | long | all |
|---|---|---|---|---|---|
| language | 9 of 10 | 10 of 10 | 8 of 10 | 7 of 10 | 34 of 40 |
| object | 7 of 10 | 6 of 10 | 8 of 10 | 4 of 10 | 25 of 40 |
| position (`swap`) | 10 of 10 | 8 of 10 | 7 of 10 | 3 of 10 | 28 of 40 |
| task | 8 of 10 | 9 of 10 | 8 of 10 | 4 of 10 | 29 of 40 |
| all | 34 of 40 | 33 of 40 | 31 of 40 | 18 of 40 | 116 of 160 (72.5%) |

The paper reports 88.3%. The two are not the same measurement: this is one episode a task and fewer answers. All 44
failures used their 40 answers, and 23 of the 116 successes took more than 20, up to 39, so a higher limit may well
raise the number; that has not been run. A successful episode took a median of 9 answers and 398 control steps. The
language and position files are those of `RLinf/LIBERO-PRO`, the object and task files the published ones (above). No
conversation was compacted.

`exec/policy` also runs under a dexterous hand: DexSkydive's pen spinning behind the gym bridge
(`pi_embodied_services/robots/gym_bridge/adapters/dexskydive.py`). DexSkydive (`gulucaptain/DexSkydive`, Apache-2.0)
lets a computer-use agent press buttons on a web page while a Wuji Hand 2 (20 joints) spins a pen in MuJoCo. A button
sends a fixed sentence to a small text model, a learned curve model draws the joint reference every 20 ms, a frozen
residual policy adds the contact correction, and a safety filter tries every planned change in a copy of the simulation
before the hand makes it. Nothing of it is copied: `dexskydive_host.mjs`, beside the adapter, loads the repository's
own modules under Node.js from a clone at commit `23471082`, and the adapter talks to it over a pipe. The action is one
whole number: 0 presses nothing, 1 to 13 press the page's buttons (hold, resume, spin the pen, five for the speed, four
that shift the thumb or the index finger, and one that resets them). It is pressed at the start of a window of
`window_s` simulated seconds (1 by default), and the simulation is paused between two steps (`timing`), whereas on the
page the pen spins on while the agent thinks: a run here says nothing about a planner's latency and is not the paper's
live trial. The state has the joints and their targets, the pen's place from the wrist, how far it has turned and how
fast, whether the hand holds still or is about to, the speed, the finger shifts, and how often the safety filter
stepped in. Success is the pen having turned `goal_deg` (360 by default) either way; a dropped pen ends the episode
unsolved, and `episode_s` (40 s) truncates it. Seed 0 starts as the page does; the others take the repository's three
recorded starts of the same motion in turn. `render_mode` `rgb_array` draws the state in this Python's `mujoco`, which
steps nothing.

```bash
W=${PI_EMBODIED_WEIGHTS:-~/.cache/pi-embodied}
git clone https://github.com/gulucaptain/DexSkydive $W/dexskydive
git -C $W/dexskydive checkout 23471082
# Node.js 22 or newer on the path, or named in PI_EMBODIED_NODE; no GPU. mujoco in the bridge's venv for pictures only
MUJOCO_GL=egl pi -e packages/embodied/src/robots/gym_bridge \
    --task pi_embodied_services.robots.gym_bridge.adapters.dexskydive:make \
    --gym-kwargs '{"render_mode": "rgb_array"}'
```

It has run the clone on a Linux host (2026-12-24, no GPU). Eight episodes, 11,500 control ticks in all, were run again
through the clone's own `run` with the same commands taken from its buttons' definitions in the place of the text
model: the joints and the pen were the same to the last bit at the end of every window. `spin_pen` once and then `wait`
turns the pen a full circle in 12 s from seed 0 and between 760 and 835 degrees in 30 s from the three starts, with no
drop: a check of the adapter and no result of a planner. A planner has run it too (Qwen3.8-27B on vLLM, tools, with
pictures, `goal_deg` 720, seeds 0 to 2): three of three solved, each by `spin_pen`, in two of them a faster speed, and
waiting. Pressing `spin_pen` and waiting reaches 720 degrees from these starts as well, so the runs show that the path
works and not what a planner adds. The gym bridge has no embodiment kind for a hand: the run is recorded as `arm`.

`exec/primitive` also runs under an arm with a five-finger hand: AgenDexGrasp's cross-embodiment grasp behind the gym
bridge (`pi_embodied_services/robots/gym_bridge/adapters/agendexgrasp.py`). AgenDexGrasp (`ForthgoerGa/AgenDexGrasp`,
MIT, arXiv 2612.37328) has a coding agent write closed-loop Python grasp policies. A kept policy needs no model: 120
times a second it turns the object's and the support's point clouds and the measured joints into joint targets, with
the grasp planned once from the robot's own geometry, and its MuJoCo experiment runs it on 80 arm, hand and mount
combinations. Nothing of it is copied: the adapter imports the experiment's modules (`experiments/cross_embodiment`)
from a clone at commit `8f7959ca`. One episode is one robot (`cell`, `Hand.Arm.ArmMount.HandMount`, by default
`XHand.xArm7.Table.Vertical`), one object (`object`: the clone's `mug`, `box` or `cylinder`, or a single-link URDF's
path) and one placement (the clone's bank index: `index`, 20000 by default, plus the seed). The action is one whole
number: which grasp program to try, among the clone's own preset variations of its shared policy (the policy
unchanged, then seven variations of approach offset, wrist pitch and finger timing). One step is one whole attempt,
4 s at 120 Hz, from the same settled scene every time, and the simulation is paused between two steps (`timing`).
The state has the object's bounding box and resting place and, of the last attempt, the program, whether it found a
grasp it could reach, the longest run of samples that held the lift, the peak and the final lift, and whether the
hand still held at the end. Success is the clone's own rule: the object 100 mm above its start, in contact with the
hand, for 121 samples in a row; `attempts` (4) truncates the episode. `render_mode` `rgb_array` gives the scene as
the last attempt left it.

```bash
W=${PI_EMBODIED_WEIGHTS:-~/.cache/pi-embodied}
git clone https://github.com/ForthgoerGa/AgenDexGrasp $W/agendexgrasp
git -C $W/agendexgrasp checkout 8f7959ca
# the bridge's venv needs the experiment's requirements (numpy, scipy, trimesh, fast-simplification, mujoco); no GPU
pip install -r $W/agendexgrasp/experiments/cross_embodiment/requirements.txt
MUJOCO_GL=egl pi -e packages/embodied/src/robots/gym_bridge \
    --task pi_embodied_services.robots.gym_bridge.adapters.agendexgrasp:make \
    --gym-kwargs '{"cell": "XHand.xArm7.Table.Vertical", "object": "mug", "render_mode": "rgb_array"}'
# every program once here and once through the clone's own simulation.rollout.run; refuses a difference
python -m pi_embodied_services.robots.gym_bridge.adapters.agendexgrasp --out check.json --seed 0
```

What it is not: in the paper the tuner is a coding agent that rewrites the policy's code and keeps a change after a
paired comparison on matched cases; here the planner only chooses among the eight variations the repository ships,
with each attempt's outcome as its feedback. The Isaac Sim tasks, the coding loop with its sandbox and judge, the
dynamic scenes (conveyor belt, bowl) and the two object banks of the paper's protocol are not here. Defaults that can
be overturned: an attempt always starts from the settled scene (the clone's own comparison of programs does the
same) rather than from where the last one left the object; the seed moves the bank index, which sets the object's
placement and its sampled points; the picture is one free camera on the object's start, with a light and colours the clone's model lacks; the gym bridge has no
embodiment kind for an arm with a hand, so the run is recorded as `arm`.

Checked on a real simulator (2026-12-29, MuJoCo 4.2.0 on a CPU; the clone pins 4.0.1): over six robots (three of
them with a hand or an arm the shared policy never saw), the three bundled objects and two seeds, all eight programs
gave the same result through the adapter as through the clone's own `simulation.rollout.run`, 36 comparisons of 36.
An attempt takes about half a second.

A planner has driven it (2026-12-29, Qwen3.8-27B on vLLM on one A100, six pairs of robot and object, seeds 0 and
1): 10 of 12 episodes succeeded, nine of them at the first attempt. On the Sharpa hand with a UR5 and the box at seed
0, where three of the eight programs lift it, the planner's first program failed and its second succeeded. The two
failures are the Sharpa hand with the mug, where none of the eight programs lifts it: the planner tried four
different programs and the episode ended at the attempt limit. The twelve episodes shared one memory folder.

`act/symbolic` over `exec/pddl` on a symbolic world (`env/mock`; `src/infra/symbolic.ts`) splits the work as LLM+P
does: a writer turns an instruction into PDDL, a planner finds the actions, and the world runs them:

```bash
node packages/embodied/src/scripts/symbolic.mjs <dir> --world kitchen --model <provider/id>             # the goal
node packages/embodied/src/scripts/symbolic.mjs <dir> --world blocks --write problem --proposals <dir>  # the whole problem
```

A world is `domain.pddl`, `world.pddl` (the true state, and the operator's goal) and `task.md`; `blocks` and `kitchen`
ship with the services (`pi_embodied_services/symbolic/worlds/`), and any directory of the same shape is one too. The
writer sees the domain, the objects, the facts that hold and the instruction, never the operator's goal. The planning
job (`python -m pi_embodied_services.symbolic.plan`) reads the PDDL (STRIPS with typing, negative preconditions and
equality; anything else is refused by name), plans with the built-in planner (greedy best-first on the additive
heuristic, or breadth-first with `--search bfs` for a shortest plan, bounded in states and seconds), and runs the plan
on the world with every precondition checked against the true state. When the PDDL cannot be read, no plan exists, or a
step fails on the world, the writer is told why and writes again, up to `--attempts` (3) times. The first plan that
runs through ends the run, and the operator's goal judges the state it left; that verdict is recorded in
`symbolic.json` but never shown to the writer. Behaviour trees and the symbolic world as a robot for the planner loop
are not part of this yet.

`--fast-downward <path to fast-downward.py>` plans with a Fast Downward the operator installed instead. It is a program
of its own (GPL), run as a separate process on the two PDDL files; nothing of it is in this repository or installed by
it. `--search` then names one of `lama-first` (the default: the first plan LAMA finds), `lama` (LAMA until the time is
up), `seq-opt-lmcut`, `astar-lmcut` and `astar-blind` (shortest plans), and `--timeout` limits it. The built-in reader
still reads the PDDL first, so the language is the same subset, and the plan that comes back is run through the same
checks before it counts: a program that breaks down, or whose plan does not hold, fails the job instead of being
reported to the writer. `symbolic.json` records which planner it was and the version it gives. The bilevel planner
below keeps the built-in one. Checked with a stand-in that prints and exits as the program documents; Fast Downward
itself has not been run here.

`exec/tamp:bilevel` (`src/infra/tamp.ts`) plans on a symbolic world that also has a continuous state: the built-in
planner gives a skeleton, and the world's refiners turn each step into numbers or say that its geometry does not hold.
It runs on a CPU and asks no model:

```bash
node packages/embodied/src/scripts/symbolic.mjs <dir> --world obstruction --tamp --seed 0             # the world's own goal
node packages/embodied/src/scripts/symbolic.mjs <dir> --world <dir> --tamp --trust-refiners <dir> --model <provider/id>
```

Such a world has two more files: `state.json`, the continuous state its facts are read from, and `refiners.py`, the
geometry. `obstruction` ships with the services: a table top seen from above, a target region that two blocks jut
into, and a block `a` to put on the target. Its domain has only `pick` and `place` over the regions `target` and
`side`; whether a block fits where it is put is not in the PDDL. A refiner is a function per action (`REFINERS` in
`refiners.py`), called with the state, the step's arguments and the run's random generator, that draws the step's continuous parameters (where the block's corner goes) and answers
with them and the state they lead to, or with a short reason (`a would overlap o1`, `o1 is out of reach`). The job
(`python -m pi_embodied_services.symbolic.tamp`) checks that the facts of the returned state (`facts(state)`) are the
ones the action's effects give, so a refiner cannot drift from the domain.

The search has two levels. The task level asks the planner for a skeleton, breadth-first unless `--search gbfs`, so
the shortest is tried first. The motion level refines it depth-first: a step gets `--samples` (16) draws, and when
none works the step before it is drawn again; `--max-samples` (2000) bounds the draws of one skeleton. When a skeleton
cannot be refined, the step no sample got past is forbidden to the planner from the symbolic state it was tried in (a
`(state, action)` pair left out of the planner's state graph), and the planner is asked again, up to `--skeletons`
(16) times and `--timeout` (60) seconds in all. On `obstruction` the first skeleton is `(pick a side) (place a
target)`; it sticks at the placement, the two skeletons that move one obstacle stick there too, and the fourth, which
moves both away first, is refined. Forbidding a step is as strong as the sampling was: the step was dropped after a
bounded number of draws, and for every continuous state with those facts although only some were tried, so
`infeasible` means that no plan was found within the budgets, not that none exists. A refinement that
`--max-samples` or the time ended did not give a step up: nothing is forbidden for it, the planner would only give
the same skeleton again, and the job ends with `limit`. Its skeleton records what stopped it (`stopped`) and names a
step only when that step ran out of draws and no sample of it worked. A run is the same for the same world, goal,
seed and budgets, unless the time ran out.

Refiners are Python that the job runs in its own process, so they are operator files. The writer of `act/symbolic`
writes PDDL only, which is parsed and never run, and nothing in a run marks a file as a model's; the job therefore
goes by where the file is. It loads `refiners.py` from a world shipped with the services, or from a folder the
operator names a second time with `--trust-refiners <dir>`; it refuses a link, and a folder that holds a run's files
(`symbolic.json`, `tamp.json`, `plan.json`, `refined.json`, a model's `reply.md` or `given.pddl`) or lies inside one.
That is a guard against loading a run's output by mistake, not a sandbox: a refiner that a model wrote needs the
sandboxed child the generated checkers run in, and is not supported.

Without a writer the world's own goal is planned once. With `--model` or `--proposals` the writer writes the goal as
above (`--write problem` is refused: the plan starts from the world's state), and when no plan can be refined it is
told why in the planner's words, the failed step and the refiners' reasons; the operator's verdict is never among
them. A job that a budget ended (`limit`) is passed on in the job's own words, since the world refused nothing
there. The run's folder must not hold a run yet, of this kind or of `act/symbolic` alone (`tamp.json`,
`symbolic.json` or an attempt's folder): both write `<k>/prompt.md`, `reply.md` and `given.pddl`. `tamp.json` holds, per attempt, every skeleton tried with the draws each step took, why draws failed, the step
it stuck at, what stopped it early and what was forbidden; then the refined plan with each step's parameters, the state it left, `goal_met`
(the world's goal on that state's facts), `violations` (what the world's own `check` finds wrong with the state),
`success` (a refined plan ran, the goal is met and nothing is violated), the seed, the budgets, the seconds, the
SHA-256 of `domain.pddl`, `world.pddl`, `state.json` and `refiners.py`, and under `composition.modules` what ran:
`env/mock`, and once a job ran `exec/pddl` and `exec/tamp:bilevel`, with `act/symbolic` only when the job planned a
goal a writer wrote. A run whose job never started (no reply, or none with PDDL in it) lists the world alone, and its
seed, budgets and digests are null.

Not part of this yet: refiners written by a model, geometric backtracking on a simulated robot (LIBERO would need
snapshots of the environment to go back to), KinDER's environments, and PDDLStream or Fast Downward as the task
level (the symbolic job above takes the latter). KinDER and Coding Agents for TAMP are declared as `catalog`: both name `exec/tamp` for the bilevel planner
they use as a baseline, neither has been run here, and their declarations carry no `reproduce` entry because no suite
of theirs exists on the platform.

`exec/safety` holds what an executor sends to declared limits. The shared filter is the services'
`pi_embodied_services/components/limits.py`: one spec, a file of its own whose top level is the spec, and one
decision per kind of command: a vector action against the previous one (`check_action`), a position
target (`check_target`), a joint target (`check_joints`) and a velocity command (`check_twist`, which expires on an
injected clock). Each returns the command as given, clamped, or refused, with the reason. The gym bridge is the first
executor to use it:

```bash
pi -e packages/embodied/src/robots/gym_bridge --task Pendulum-v1 --gym-limits limits.yaml [--gym-limits-mode clamp]
```

```yaml
action_low: -1.0          # a number for every element, or a list of one per element
action_high: [1.0]
action_max_delta: 0.25    # the largest change of an element from the previous action
```

The other keys are for the executors to come: `workspace_min` and `workspace_max` (`[x, y, z]` in m), `z_floor_m`,
`max_move_m` and `max_rotate_rad` per call for position targets; `max_joint_step_rad` and `max_joint_radps` for joint
targets; `max_linear_mps`, `max_angular_radps` and `command_expiry_s` for velocity commands; `altitude_min_m`,
`altitude_max_m` and `geofence_m` for aerial bases. The geofence is a square around home: `|x|` and `|y|` each at most
`geofence_m`. Every key is optional and null leaves it unset; an unknown key, a number that is not finite and a minimum
above its maximum are refused when the file is read. The bridge holds a Box action to the `action_*` keys after the
space's own check and before anything steps, on `step` and on every action of `chunk_step` (each measured from the one
before it). The first action of an episode has no change check, as no action ran before it. By default an action
outside the limits is refused and nothing steps, as an action outside the space is; with `--gym-limits-mode clamp` it
steps clamped to them, and the call's result gives the planner one line per clamped action, what ran and why
(`clamped`; the server's reply names them under `limits_applied`). Under `--vla-alone lerobot` or `rl-policy` a refused policy
action ends the episode as a scored one, judged by the environment's own success: the result's `vla_alone` stops for
`limits`, with the server's reason in `limits.stopped`. Another key, lists of another length than the action, and
bounds that miss the space stop the start. `env.describe` serves the bounds under `limits`, the planner reads them in
the action's description, the result's `limits` counts what the filter did in the episode and names the file by its
SHA-256 (`{mode, sha256, clamped, refused}`), and the run's modules list `exec/safety`. An attached server
(`--env-url`) must hold the same file, compared by its SHA-256, and so must the episodes of one eval dir:
`params-match.mjs` counts a kept result whose file at the same path has changed since as another configuration, and a
report refuses a dir that mixes two (`limits` in its composition). A robot YAML is no limits file (its `limits:` key
is refused): the real robots' own limit classes and pi's move checks on the arms are not folded into the filter yet.
The ROS 2 bridge, below, is the second executor on the filter: its velocity commands go through `check_twist`.

`env/ros2-bridge` puts a ROS 2 robot behind the env contract through rosbridge's websocket. The ROS graph runs outside
pi and outside the env server, which needs no ROS of its own; the bundled profile drives RoboStack's turtlesim:

```bash
services/setup.sh ros2-bridge          # the env server's Python, and turtlesim and rosbridge_server through pixi
bash services/pi_embodied_services/robots/ros2_bridge/setup_robostack.sh start
pi -e packages/embodied/src/robots/ros2_bridge --seed 0 [--ros-goal 8,3] [--ros-limits-mode clamp]
```

A profile names the robot (`--ros-profile`: the bundled `turtlesim`, or a JSON file): its velocity and pose topics,
its reset and teleport services, all by their ROS 2 names, with the control rate, the workspace box, the default
speeds and the velocity limits. A field that is missing, unknown or out of range stops the start, and so does `real:
true`: a stop on a ROS graph only stops sending velocities, and the hardware lock and the motion gate of the real arms
are not there yet. `env.reset` calls the reset service and teleports the robot to a start drawn from `--seed`, which
draws the goal too unless `--ros-goal` names it. `move_ahead` and `turn` close the loop on the pose topic: the server
streams velocities at the profile's rate until the pose says the move is done, and refuses before anything moves a
move whose end leaves the box, a move on a stale pose and one that would take longer than a call may. Every velocity
goes through the filter with the profile's limits, or those of `--ros-limits FILE` (no cap below the profile's default
speed for it), stamped with the time its pose arrived, so a frozen pose stops the move; a speed above a cap is
refused, or with `--ros-limits-mode clamp` runs at the cap, recorded as on the gym bridge (`limits_applied`, and the
result's `limits` with the SHA-256 of the file the limits came from). `stop_here` ends the episode, and success is the
pose there within `--ros-tolerance` (0.3 m) of the goal; the result records the distance. The suite `turtlesim-reach`
is seeds 0 to 19 of the turtlesim profile, run one after another on one graph (`eval.sh <out> 0-19`); an out dir never
mixes profile files: it keeps only results of the file the command names now, and its summary refuses results of two
(an env server attached with `--env-url` reads its own), as an eval report does (`profile` in its composition). ROS
MCP Server's declaration names the suite, with its setting as `--preset ros-mcp-server`: the same tools in a tool
loop, the pose as text.

A profile may also name the action of a navigation stack (`navigate`: Nav2's `NavigateToPose`; the services'
PROTOCOL.md has the entry). The robot then has `navigate_to(x, y[, heading_deg])` too, and a run that offers it lists
`exec/nav`. The stack plans and drives the way itself, around the obstacles it knows, so the filter does not see its
velocities: the server refuses a point outside the box before the goal is sent, watches the pose while the stack
drives, and cancels the goal when the robot leaves the box, its pose goes stale or shows a speed over the limits, at a
stop and after five minutes. The result says what the stack answered. Checked on a model of the graph, not yet against
Nav2; turtlesim has no such stack, and the bundled profile is as it was.

`exec/planner:mujoco` plans an arm's way around obstacles by sampling, on a CPU: the ik service's third backend
(`--backend mujoco`; the services' `components/ik_mujoco.py`), so every robot with `--ik` can use it, in
`preview_reach`, in the plan before a move, and under the poses that programs and scripted primitives ask for. An arm is
an MJCF, or an arm imported into the asset store, plus a short entry in the operator's file: its joints, the body the
tool hangs off, a rest pose, optionally speed and acceleration limits. The straight line is tried first; where it is
blocked, OMPL's RRT-Connect looks for a way in joint space and shortens it. PhysHow (MIT) puts the same two libraries
together; the code here is our own, and OMPL (BSD-3) does the sampling.

```bash
uv pip install -e "services[ik-mujoco]"
python -m pi_embodied_services.components.ik_server --port 18400 --backend mujoco --arms arms.json --plan-time 5
pi -e packages/embodied/src/robots/libero --ik                   # services.ik in the deployment config names it
```

Checked on imported xArm7, UR5e and Panda models among random boxes (2026-12-30): 90 of 90 problems solved, 58 by the
straight line and 32 by sampling, with a median of about 0.1 s for a sampled path. A second program with MuJoCo alone
found no contact in 180,000 configurations along the paths. An env server follows a plan with its own controller in at
most ten straight pieces of the tool's way and refuses a detour of more than 0.35 m, which 8 of the 32 sampled paths
were. Not here: another arm as an obstacle, the object in the hand as part of the arm, a world built from perception,
and execution of the timed joint path.

`exec/vla` also takes a policy that runs elsewhere, behind the websocket protocol of openpi
(`--vla-adapter openpi`, on LIBERO): `components/openpi_server.py` asks it for every chunk and answers as the other
adapters do. An embodiment file says which keys the policy reads, which key its actions are under, their dimension and
space, and how many of a chunk to run before asking again (`openpi_embodiments/libero.json`: openpi's LIBERO layout, 5
steps a chunk). The robot refuses an action space other than its own, and the adapter refuses a chunk with another
dimension, too few steps, or values no action of that space has. The checkpoint's statistics stay with the policy
server. The protocol carries neither a checkpoint's name nor a seed: `--model` says what is served, for the record,
and the result's `vla_seeds` is null. Messages are parsed without pickle and up to 16 MB.

```bash
python -m pi_embodied_services.components.openpi_server --policy ws://127.0.0.1:8000 --model pi05_libero --port 18850
pi -e packages/embodied/src/robots/libero --vla-adapter openpi      # services.openpi in the deployment config
```

Checked against a server written for the test; no episode with a real openpi policy has been run through it yet.

`obs/audio:asr` (`src/observation/listen.ts`, the services' `components/asr_server.py`) turns the operator's speech
into text. A recorder drops each utterance into a spool folder as one WAV file, and the robot takes every new clip
once, through the speech-recognition server at `services.asr` (faster-whisper, `tiny.en` by default):

```bash
services/setup.sh asr && source services/.venv-asr/pi-embodied.env       # the server's own venv
pi -p -e packages/embodied/src/robots/libero --listen <spool> --serve-models asr "Solve the task."
pi -p -e packages/embodied/src/robots/<robot> --listen <spool> --listen-as instruction --listen-wake robot "Wait."
```

`--serve-models asr` starts the server on the robots that start their own model servers (behavior, genesis, libero,
maniskill, metaworld, robocasa, robodojo, robolab, robosuite, robotwin; `--serve-models all` includes it only with
`--listen`). The other robots (gym_bridge, nav_sim, ros2_bridge, humanclaw and the real ones) have no `--serve-models`:
they attach to a server started by hand, at `services.asr`. `/robot-check` probes `services.asr` when `--listen` is on, and fails as the start would: when it is off, does not answer, or answers as another service.

A clip counts once it is a regular file in the folder whose name ends in `.wav` and does not start with a dot, so a
recorder writes it elsewhere on the same file system (or under a dot name) and renames it in: a rename is atomic, and no
half-written clip is read. A clip is identified by its name: each needs one of its own, and a name is heard once in a
session, after a restart too. Clips already in the folder when the session starts are never heard. A clip that comes
while the robot is still starting is never heard either: it is not sent to the server and is recorded as skipped
(`before the robot was up`), so evaluation cells that share one spool do not take a remark about the last cell as the
next one's first line. After the episode ended nothing is heard and nothing more is recorded. The robot never writes,
moves or deletes in the folder (nor reads it under `~/.pi`). The server takes 16-bit PCM, mono or stereo, at any rate.
A clip whose loudest 20 ms frame stays below -50 dBFS is gated: the model does not run and the clip is recorded as
skipped `silence` with no model; a clip the model ran on and found no words in is skipped `no speech` with the model's
name. With `--listen-as correction` (the default) each text goes into the session as an operator line, a steering
message: while the planner runs, a line waits until the turn it arrived in has ended and is in the next turn's request,
and a line that comes while the turn that calls `finish` runs starts no further turn (it is recorded as skipped
`after finish` and is not in `heard`). With `--listen-as instruction` the first utterance is the episode's request: the
prompt only starts the wait (at most `--listen-wait`, 120 s, outside the time budget) and is replaced by what was said,
and a run without a UI that hears nothing in time ends as an env_error; an episode that breaks during the wait ends at
once, with the robot's own error (the env server's exit and its log). Later utterances reach the planner only through
the tool. `--listen-wake <word>` keeps only utterances with that word (any case, a whole word) and takes it out of the
text. The `listen` tool returns what was heard since its last call and moves nothing. Pure units and code mode leave
the tool out and keep the lines and the request; in instruction mode nothing more is heard there after the request
(an utterance still on its way is skipped `after the request`). `--listen` is refused where nothing would read the
words: MotorMind mode, `--vla-alone` and `--code-oracle` (no planner), and the `flash/`, `replay/`, `finetuned/`,
`spar/` and `humanclaw-psv/` planners, which build their own requests. The spool's path is a recorded parameter (`--listen`), and
the speech model is not part of the run's composition: each `robot_heard` entry names the model that ran on its clip.
An evaluation script counts `listen` among a result's `extras`, like `--progress` and `--ask-image`, so a `--listen`
run resumes over its own finished cells and refuses those of a run without it. A speech recognizer can mishear, and
the planner's lines say so. Sounds of the environment (a collision, a motor stalling) are not part of this.

`loop/roles` (`src/planner/roles.ts`) is the shape most multi-agent works take: a fixed sequence of prompts inside one
decision (decompose, then act; an analyst before an actor; a planner model above a coder model). Agents with contexts of
their own are its other form, a team (below):

```bash
pi -p -e packages/embodied/src/robots/<robot> --model roles/<provider/id> --roles roles.json "Solve the task."
```

`roles.json` is `{"roles": [{"name", "prompt", "model"?, "when"?, "every"?, "tools"?}, ...]}`, one to eight roles in order. Each role is
asked with the session's transcript plus a note: its place in the sequence, its prompt, and what the roles before it
said. Only the last role acts; the others answer in text, and a tool call one of them makes anyway does not run. A
`first_turn` role speaks once and is shown to every later turn (a plan written once, then followed). A role may name its
own model. A failing role fails the turn, so pi's retry applies; `--roles-timeout` (180 s) bounds each role before the
last. Each turn writes a `planner_roles` entry with every role's text, and the turn's message carries every call's
cost. The last role's tools are the session's (restrict them with `--only-tools`).

`"tools": ["segment", ...]` gives a role a set of its own out of the session's tools, as RobotUse gives each of its roles
a prompt and a tool subset. The last role is then held to it, and to `finish`. A role before it may name only tools that
look, measure or plan and move nothing, and calls them before it speaks: that reply is a turn of the session, its calls
run under every rule of the run, and the next turn goes on with the same role, at most four times. A tool the run does
not have, or an earlier role's that moves the robot, fails the start. A call outside a role's set does not run.

`loop/roles:team` (`src/planner/team.ts`) is several planner agents, each with a context of its own, on one robot:

```json
{"team": "hierarchical", "agents": [
  {"name": "lead", "prompt": "Decide what each arm does next."},
  {"name": "left", "prompt": "Carry out your part.", "arms": ["left"]},
  {"name": "right", "prompt": "Carry out your part.", "arms": ["right"], "model": "<provider/id>"}
]}
```

The file and the command are those of the roles: `--model roles/<provider/id> --roles team.json`. RoboTeam's designs are the reference:

| `team` | Who decides |
|---|---|
| `hierarchical` | The first agent leads: it moves nothing, speaks first in every cycle, says what each worker does (`TO <name>:` lines address some of them, the others then wait), and alone ends the episode. A worker's message, and a worker's `finish`, go to the leader |
| `decentralised` | No leader. Each cycle starts with `rounds` (0 to 3, default 1) rounds of messages, each agent in order, over once the last message of every agent holds a line `AGREE`; then each has the floor. A `finish` runs once every other agent, asked in turn, answers `AGREE` |

RoboTeam's single agent is any planner without a team; its adaptive design, in which the controller creates agents and
hands arms over during the episode, is not part of this. RoCo's agents talk in order in the same way until one closes the
round.

One agent acts at a time. The agents share one pi session, so one reply's calls run at a time, in order, under the
robot's one lock, and a motion never starts beside another. An agent has the floor until a reply of its own moved the
robot, until it replies without a tool call (a message), or for `replies` replies (default 4). The run's tools, tiers,
budgets, approval, finish check and the operator's stop hold for all agents together as for one planner, and an env
server that drops its detections after a motion drops them for all. Two cycles in which nobody calls a tool end
the run, as a reply without a call does; a `finish` the others still object to runs then.

`arms` names the arms an agent moves (`"all"`: the whole robot), no arm twice; without it the agent only looks. An agent that
has not every arm moves only through tools that take an `arm`, and names its own: any other call that moves the robot
does not run and is answered with the reason. So a robot whose motion tools name no arm takes one mover with `"all"`, as
do code mode and the resets. What a tool that takes an arm moves besides it (a base, a torso) is not checked. `tools` narrows an
agent further. The start fails when an agent's arm or tool is not the run's, or nothing could move its arm.

An agent sees the task, its own calls and results whole, one line for each call of another agent with its outcome, the
messages meant for it, and the newest pictures when another's call made them.

- Records: a `planner_team` entry for each turn (every model call with its agent, text, calls, cost and tokens, and whose reply the turn
  is) and the result's `team` with each agent's counts, tokens and cost. All costs count toward `--max-cost` and all
  tokens toward `--max-tokens`, both checked at the next tool call, so one turn's messages may overshoot them.
- The result's `planner` is `team`. Training exports take no such session: its transcript is no single agent's context.
- `context_version.roles_digest` is the file's digest, for a team or a role with `tools`, and the evaluation report
  compares it. The file is read at the start; a later edit changes nothing.
- `--calls-per-turn one` holds for each reply. `--replan-every` and `--replan-on` hand the shortened call's result to the
  agent that made it. `--ask-operator`'s tool is every agent's unless `tools` leaves it out. Units mode works with an
  agent per arm.
- Refused: `--text-actions` (as for all roles), and as an agent's model any planner that plays the session's own episode
  (`flash/`, `replay/`, `finetuned/`, `motormind/` and the like) or `roles/...` itself.
- A resumed session knows whose reply was whose; the messages between agents start anew.

Two arms moving at the same moment is not part of this: that is one call to a tool that moves both. The only environment
here with more than one robot is robosuite's two-arm tasks, two Panda arms facing each other: `arms` then names `robot0`
and `robot1`. No environment runs several mobile robots. No success rate has been measured with a team.

`loop/hierarchy` is the same planner with an upper role, `"when": "at_boundary"`: a strong model sets a subgoal and a
cheaper one, the last role, acts on it turn after turn.

```json
{"roles": [
  {"name": "director", "model": "<provider/strong>", "when": "at_boundary", "every": 15, "prompt": "Set one short subgoal the actor can check in the pictures."},
  {"name": "actor", "prompt": "Carry out the subgoal with the robot's tools."}
]}
```

The upper role speaks on the first turn, when the last role reports (`SUBGOAL DONE` or `SUBGOAL FAILED: <reason>` on a
line of its text), and, with `every`, after that many turns without a report. A report without a tool call is answered
in the same turn, so the episode goes on (at most three times in one turn). `finish`
ends the episode, not the subgoal, so the last role's first call to it is held back and the upper role says in the same
turn whether the task is over; called again after that answer, it runs. The result's `roles.subgoals` counts why the
upper role spoke, and the run's modules carry `loop/hierarchy`. The upper role sees the lower one's whole transcript and
a list of its own subgoals so far with how each ended; it
does not itself act or check that a report is true, beyond what it sees in the pictures; `--verify-subgoals` adds that
check (Checking a finish or a subgoal, below). A lower level that is a policy
rather than a model, and levels at control rates of their own, are not part of this.

`loop/search:sample_and_score` (`src/planner/score.ts`) samples several candidate turns from the same state and keeps
one of them unchanged, as RoboVerify keeps one of K samples picked by a fresh-context call of the same model:

```bash
pi -p -e packages/embodied/src/robots/<robot> --model score/<provider/id> --score-n 5 "Solve the task."
pi -p -e packages/embodied/src/robots/<robot> --model score/<provider/id> --score-by classifier:<provider/id> "Solve the task."
```

The candidates are the base model sampled `--score-n` (5) times at `--score-temperature` (1.0), or the models of
`--score-models`, each once at its own temperature. They answer the same transcript in parallel, and one that fails or
runs past `--score-timeout` (180 s) is left out. A sampling temperature that pi-ai would leave out of a candidate's
request, by its own rule for that model's API, is refused before any call: Anthropic with thinking on, an OpenAI model
that takes a temperature only at the reasoning effort none while the request has another, a model that takes none,
Codex, and a temperature the model's sampling parameters send in its place. The same rule refuses `--ensemble-temps`.
The scorer sees each candidate's text and proposed tool calls, none of which has run. By default it is the base model,
asked for one JSON object of probabilities over the candidates and its choice; the reply is refused unless every
candidate has a finite non-negative probability and the choice has the highest, a refused reply is asked for once more
with the reason, and `--score-by model:<provider/id>` names another chat model. `--score-by classifier:<provider/id>`
asks a pi-ai classifier one choice question whose options are the candidates: a llama.cpp model answers with the
softmax over its label tokens' log-probabilities (recorded as kind `logprob`), a hosted decision API with its own
probabilities (`decision`). `--score-context latest` shows the scorer the system prompt and the latest observation, its
images included when the scorer takes images, instead of the whole transcript. A chat scorer shown the transcript gets
the session's tool definitions with it, unchanged, since Anthropic's and Bedrock's APIs refuse the transcript's tool
calls and results in a request without tools, and is asked to call none, also by the tool choice `none` where its API
takes one and pi-ai's adapter keeps the tools with it (Bedrock's Converse API has no such choice); shown the latest
context, which gives the tool results as text, it gets no tool definitions. Its text is what is read.
`--score-when acting` asks one candidate first and the others only when it failed or one of its calls is of a tool
outside the read-only set the closed loop uses (`NON_MOTION`). The candidate with the highest probability is the turn,
ties going to the lower number: the message its model returned, in that model's name, so that pi-ai sends its thinking
and signatures back to that model on later turns. A scorer that fails, or whose answer is refused twice, fails the turn,
and no candidate is taken in its place; pi's retry judges the scorer's error as it judges a model's. Only the session's
own turns are sampled and scored: any other request to the planner (the model check, pi's compaction and summaries, a
side call that defaults to the session's model) goes to the base model once, as it came, and is counted nowhere. Each
turn writes a `planner_score` entry with every candidate, the scorer's probabilities and its choice, and the refused
reply when the scorer was asked again; the turn's message carries every call's cost, and the result's `score_planner`
counts the turns, the scored ones, the failures and the scorer's second asks. A robot's own `score`, such as RoboDojo's
partial credit, stays as the robot gave it. Option catalogues (SayCan, KnowNo) and search over whole episodes are not part of
this, and simulating a candidate before choosing it is code mode's ("Rehearsals"). The ensemble (`loop/search:ensemble`,
`--model ensemble/<provider/id>`) fans out only the session's own turns by the same rule, and sends any other request
to its synthesis model, whose message ends each of its turns. Neither planner may ask a model of its own provider
(`ensemble/...`, `score/...`), directly or as the primary or backup of a `fallback/...` delegate, since that would
bring the request back to it without end. A configuration is refused, at the start of a turn and of any other request
alike and before any model is asked, when one is among the ensemble's candidates and synthesis model (its base model is
only the default of either) or among sample-and-score's candidates, chat scorer and base model, which answers the
requests that are no turn.

`loop/critic` (`src/planner/critic.ts`) reads a robot call's outcome with a second model (`--aux-model`, else the
deployment's `aux.verify`, else the session's). `--critic after_failure` diagnoses a call that failed, at most 5 per
episode. `--critic after_action` does that too, and judges every call that moves the robot and reported no failure, as
the works that compare the pictures before and after each action do: a grasp that closed on nothing is no error to the
robot. The model gets the call, its result and the camera views from before and after it, and answers WORKED, FAILED
or UNCLEAR. Only FAILED reaches the planner, appended to the call's result with the reason and marked as a model's
reading; nothing is refused or retried on it. A call whose result carries no full set of views, or that comes after a
motion which returned none (the last views are then out of date), is not judged (a robot that declares no camera views
refuses the mode at start), a scene reset never is, and at most 40 calls are per episode. In code mode one call is a
whole program, judged as one step; one that raised or ran out of time is a failed call, and one that took no simulator
step and moved nothing is not judged. The planner waits for each judgement, up to 90 s. The model reasons at the
session's `--thinking` level, as every side call does: `off` is off, and a model that cannot turn reasoning off gets
its lowest level. The result has `critic_judged`, `critic_verdicts` `{worked, failed, unclear}`, `critic_unseen`
(motions without views on both sides) and `critic_still` (programs that moved nothing) beside `critic_calls` (the
diagnoses), `critic_errors` and `critic_cost_usd`, and each reply is a `robot_critic` entry of the session. How often
the verdicts are right depends on the model and is not measured here. A review before a motion is `--approval
reviewed`.

`mem/episodes` and `mem/retrieval` (`src/infra/episodes.ts`) keep finished episodes and retrieve them by task, as the
works that show a planner its own earlier solutions do (retrieved in-context examples):

```bash
node packages/embodied/src/scripts/episodes.mjs add <store> runs/libero/*/          # recorded sessions → episodes
node packages/embodied/src/scripts/episodes.mjs search <store> --robot libero --task '{"suite":"libero_10","task":"3"}'
pi -p -e packages/embodied/src/robots/<robot> --demos 3 --demos-dir <store> ...         # in a run
```

An episode is built from a pi session file: the robot, the task fields, the environment's verdict, the finish summary
and the tool calls on the result's branch with their arguments (at most 60). Only a model's planning is kept (a person or
a replay planning is not, as in the planner export), and an episode whose environment or planner failed is not kept
either. A store is `<store>/<robot>/<id>.json`, the id a digest of the content, so adding a session twice stores it once;
it is never under `~/.pi`, by the path as written or by where its links lead, for the store and each robot folder in
it (a link into `~/.pi` above a folder that does not exist yet is refused before the first write; `src/infra/real-path.ts`). Retrieval ranks a robot's successful episodes by TF-IDF over the task text (the task fields
but the seed; stopwords and Gymnasium version suffixes left out) and always leaves out the same task instance. With
`--demos <k>` (store: `--demos-dir`, else the deployment's `dirs.episodes`) the k most similar episodes are appended to
the robot's prompt once per session, and the result's `demos` records which were retrieved. No store named, or one under
`~/.pi` or at a path the system cannot open, stops the robot at start with the reason, as a demos file it cannot use
does (below); a store that is empty or does not exist yet runs with no examples (a flywheel's first run has an empty
store). A session is one episode by its file's digest, whatever the id, so a store holding one session under two ids
shows it once. An episode stored before its `models` (the planner's models) were read from the result's context version
keeps them empty: adding its session again does not refresh it; to refresh, move the robot's folder aside and add again.
Storing episodes as a run ends is not part of this; search by embeddings follows.

`mem/retrieval` also ranks by text embeddings, for the example picker above and for the planner itself
(`src/infra/retrieval.ts`, `src/capabilities/recall.ts`), as the works do that keep their experience in a vector store:

```bash
services/setup.sh embed && source services/.venv-embed/pi-embodied.env      # E5, in its own venv
pi -p -e packages/embodied/src/robots/libero --demos 3 --demos-dir <store> --retrieval hybrid --serve-models embed ...
pi -p -e packages/embodied/src/robots/<robot> --recall --demos-dir <store> --retrieval hybrid ...
```

`--retrieval` is `lexical` (the TF-IDF above, the default, which needs no model), `dense` (the cosine of embeddings) or
`hybrid` (both rankings fused by reciprocal rank with the constant 60; a text that shares no word with the query has no
lexical rank). `--retrieval-min-score <x>` leaves out what is less similar than x: the embeddings' cosine, or the TF-IDF
cosine with `lexical`. E5's cosines lie between about 0.7 and 1 even for unrelated texts, so pick x from the scores a run
records. With embeddings an episode is searched by its task fields and finish summary, and the query is the run's task
fields with the task in the robot's words; `lexical` compares what it always did.

`--recall` gives the planner `recall(query, from, k?)`: the texts most like its own words, whole, from `lessons` (the
notes in global/ and suite/ of the run's memory library), `episodes` (this robot's successful ones in the store, never
the same task instance) or `skills` (the `--harness` folder's tools, by name and source, and the `--skill-library`). It works with every
`--retrieval`. At most 12,000 characters a call. It is refused where no planner would call it (as `--ask-operator`), and
when the run has none of these.

The embeddings come from `services.embed` (port 18910): `components/embed_server.py`, `intfloat/e5-base-v2` by default,
whose id is its name and a digest of its weights. It reads English, and the first 512 tokens of a text. The robots that start their own model servers start it with
`--serve-models embed`; the others attach to one started by hand. With `--embedding-model <name>`, `services.embed` is
instead the base URL of an OpenAI-compatible API (`https://.../v1`), asked for that model with the key in
`$PI_EMBODIED_EMBEDDING_KEY`: it is sent the texts (episodes, notes, tool sources, queries), and only its name
identifies it. A server that does not answer stops the robot at the start, and an embedding that fails later is that
`recall` call's error: a run never falls back to the words alone, since two episodes of one evaluation would then be
ranked in two ways. `/robot-check` probes the local server.

Vectors are kept beside the records (`<store>/<robot>.vectors/`, `<demos file>.vectors/`), a file per model and in it a
vector per text by the text's SHA-256: a changed text is embedded again, and two models are never mixed. They can be
deleted at any time. Where that folder cannot be written, and for memory notes and harness tools, they last for the session.

The result's `retrieval` has the mode, the least score, the embedding model, how many texts were embedded and reused, and
the number of `recall` calls and errors; each call is a `robot_recall` entry of the session; `demos.retrieved` has each
example's similarities. `context_version.retrieval_digest` covers the model and the store's texts, and the evaluation
report compares it. A resumed evaluation compares the flags only: another model behind the same address shows in the
report, not in `params-match.mjs`.

Not covered: embeddings of images or of robot states, a vector database server (Chroma, Milvus, FAISS), indexes of
assets, landmarks or a manual's pages, a weighted sum of the two scores, and a second selection by a model.

`loop/demos` (`src/capabilities/demos.ts`) gives the planner in-context examples, from the store above or from a demos
file: a paper's few-shot block, or episodes frozen from a store so that later runs see the same ones.

```bash
node packages/embodied/src/scripts/episodes.mjs freeze <store> --robot libero --ids <id>,<id> --out demos.json
node packages/embodied/src/scripts/episodes.mjs freeze <store> --robot libero --task '{"suite":"libero_10"}' --k 3 --out demos.json
pi -p -e packages/embodied/src/robots/<robot> --demos-file demos.json ...             # every example, in file order
pi -p -e packages/embodied/src/robots/<robot> --demos-file demos.json --demos 3 ...    # the 3 most like the task
```

A demos file is JSON `{"source": "<where the examples come from>", "examples": [{"id"?, "task": {<task fields>}, "text":
"<what the prompt shows>", "frames"?: [<pictures, below>]}]}`; an example without an id is `#<n>`, its place in the
file. On its own, every example goes into the prompt in file order (`fixed`); with `--demos <k>`, the k most like the
task by the store's TF-IDF, never the same task instance (`retrieved`). Giving `--demos-dir` as well names two sources,
and the robot refuses to start. Like a store, a demos file is never read under `~/.pi` (by the path as written, by where
its links lead, or by a spelling a case-folding volume opens as `~/.pi`). A file there, one that cannot be read and one
that does not hold that shape stop the robot at start as well, with the reason (the result row has `env_error` and the
message): an eval run without the examples it names would be wasted whole. The start reads the file before the robot
boots, and the section shows that read. `freeze` writes the episodes `--ids` names, or the `--k` that `search` prints
for `--task`, each with its verdict and what `--demos` shows of it, and never overwrites a file. From either source the
section is chosen once per session and holds at most 12,000 characters, later examples left out first.

The result's `demos` is `{kind, source, k, examples, shown}` (`fixed` or `retrieved`; `store` or `file`; how many
examples the source holds; the ids the section shows), with the store's `dir`, `store_episodes` and `retrieved`, or
the file's `file`, `sha256` and, when retrieving, `retrieved`. The file's digest is also
`context_version.demos_digest`, which the eval report compares as the composition's `demos`: only a `harness` revision
may change it (between two harness folders, only when the flags they declare differ).
A store is not versioned and records no digest, so runs that are to be compared read a frozen file. A
paper's examples are passed by path, with `source` naming the paper, its commit and its licence; none from a
repository without a licence is committed here. Code mode's docstring examples belong to its tiers (`low` keeps them,
`low-noexamples` drops them), not to this module.

An example may have pictures of the demonstration, as the works that show a planner keyframes of a recorded episode do:

```bash
node packages/embodied/src/scripts/episodes.mjs freeze <store> --robot libero --ids <id> --out demos.json --frames 6 runs/libero/*/
```

In the file they are the example's `"frames": [{"file", "sha256", "caption"?}]`: PNG or JPEG files inside the demos
file's folder (a path relative to it, never leading out of it or into `~/.pi`), at most 3.75 MB each. The digests are
required, since `context_version.demos_digest` covers the pictures only through them, and a picture that is missing or
is not the one its digest names stops the robot at start as any other fault of the file does. `freeze --frames <n>`
takes the pictures of `n` of an episode's tool results, evenly spaced with the first and the last among them (every view
of each), from the recorded sessions named after it, matched to the episodes by digest, and writes them to
`demos-frames/` beside the file; an episode whose session is not named or shows no picture is an error. Frames of a
video are given by writing the file.

LIBERO's own teleoperated demonstrations (one HDF5 file per task) are converted in the Python LIBERO is installed in:

```bash
cd services && python -m pi_embodied_services.robots.libero.demo_file --suite libero_spatial --demos 0,3 --frames 6 \
  --out demos.json <task>_demo.hdf5 ...
```

An example's text is the demonstration's path in the `libero` robot's calls: the corners of the hand's path as `move_to`
(`move_pose` where the hand tilts by more than 0.3 rad), the gripper's as `set_gripper` and `release`. A person drove
the arm in small steps and made no such calls; the text says so. `--frames <n>` adds both cameras after `n` of the
calls. The task's number is LIBERO's own, so a demonstration of the task a run is on is an example of that very task
from other start positions: say so where such runs are compared. A demonstration that was not solved is refused. Checked
on `libero_spatial` task 3 (2026-12-24): from the start state of each of its 50 demonstrations, the written calls alone,
without looking, solved the task 44 times, as often as the demonstrations' own recorded actions did.

A system prompt holds text only, so the pictures of the examples shown are the first message of each of the planner's
requests, each under its example's number and caption. They are no camera frames of the episode: `--keep-images` neither
counts nor stubs them, and `--stateless` and a compaction keep them. The session file does not hold them; the result's
`demos.frames` lists `{example, file, sha256}`. A prompt shows at most 40 pictures and 12 MB of them, later examples
left out first, text and pictures together. With `--keep-images 0` (without `--anchor-image`) or in MotorMind mode,
where the planner is shown no camera frame or its messages are built by the mode, a file with pictures is refused. A
demos file's pictures reach only a planner whose model takes images.

`evo/gate` (`src/infra/gate.ts`, `src/scripts/gate.mjs`) keeps a candidate only when its gate accepts it on stored
reports:

```bash
node packages/embodied/src/scripts/gate.mjs propose --kind memory --parent <record> --candidate <record> \
  --gate parent_vs_candidate --suite libero --episodes 50 --threshold 0 --store <dir>
node packages/embodied/src/scripts/gate.mjs decide <revision> --evidence <report> --evidence <report> --store <dir>
node packages/embodied/src/scripts/gate.mjs current --kind memory --store <dir>
```

| gate | accepted when |
| --- | --- |
| `none` | always, without evidence |
| `train_success`, `held_out` | the candidate's rate on the gate's suite (or the mean of its `--metric`) reaches the threshold |
| `parent_vs_candidate` | over the same episodes and the same composition, the candidate's rate minus the parent's (or the improvement of the mean of its `--metric`) reaches the threshold |
| `human` | a person accepts it (`judge --accept --by <name> --reason <text>`) |

Every gate but `held_out` may name no suite; its reports are then of episodes run without one (a robot without a
suite file, or the candidate's own training episodes). A report counts as evidence for the one record of the revision
it names among its parents; for a `memory` or `skill` revision, only when it also ran with that record's library (its
composition names the record's digest), and for a harness folder (Harnesses, below) only when its runs read that folder.
A report with an invalid episode or fewer scored episodes than the gate's
`episodes` decides nothing, and neither do reports of parent and candidate that differ in episodes or composition.
Only what the revision's kind changes may differ: the memory library and the user's preferences the runs read
(`preferences`) for `memory`; the program or skill library for `skill`;
the model for `weights`; the code, flags, modules, prompts, code-mode API, limits file, in-context examples (`demos`)
and robot profile for `harness` (less between two harness folders, below); the robot profile for `environment`; nothing
for the others, unless the revision names the field (`--allow`). With
`--regressions-suite` the candidate must also not score below its parent there. The reason of a `parent_vs_candidate`
decision counts the episodes only one of the two solved, and gives how often a fair coin would favour the candidate at
least that much: `only the candidate solved 4, only the parent 1 (by chance 18.8%)`. By default this decides nothing.
`--max-chance 0.05` also rejects a candidate above that. The number is right for one comparison whose episodes were
chosen beforehand: with many candidates, or episodes added after a look at the result, luck passes more often.

A threshold gate can read a number in place of the success rate (`--metric <name> --better higher|lower`): the mean of
that number over the episodes the rate would count (the scored ones, with a suite those a split of it claims; a plain
mean over episodes, whatever the suite's scoring rule weights). The number is one of an episode's own (`env_steps`,
`turns`, `tool_calls`, `cost_usd`) or one of its `metrics`: an eval cell's `result.json` may hold `metrics`, finite
numbers by name (a lower-case letter, then lower-case letters, digits or `_`; another name or value is refused when the
report is built), and a training job's report holds each evaluation episode's `task_return`, and its `x_displacement`
when no episode ended unstable (an unstable episode reports 0 m, which is no measurement, and the job's account does
not say which episode it was, so such a report has no displacement at all). `--threshold` is then in the metric's unit:
what the candidate's mean must reach (at least it when higher is better, at most it when lower is), and for
`parent_vs_candidate` how much better the candidate's mean must be than the parent's. An episode without the number
decides nothing, and the refusal names it. The reason gives both means, and the count beside it is of the episodes in
which one of the two did strictly better (`--max-chance` reads that count); under `--regressions-suite` the candidate's
mean there must not be worse than its parent's.

```bash
node packages/embodied/src/scripts/gate.mjs propose --kind reward --parent <record> --candidate <record> \
  --gate parent_vs_candidate --episodes 20 --metric task_return --better higher --threshold 5 --store <dir>
```

`--max-lost <n>` (`parent_vs_candidate`, with or without a metric) rejects a candidate that fails more than n episodes
its parent solved; 0 keeps every success of the incumbent. A metric gate does not compare success: a candidate that
spends fewer steps because it gives up sooner passes, so the reason states both success rates, and `--max-lost` or a
`--regressions-suite` is what holds success. What this does not do: a mean hides the spread (two
candidates with the same mean and very different worst episodes pass alike), the sign test is the only test made, a
gate reads one metric (a rule over two, or per group of episodes, takes one revision each or a person), the margin is
absolute and not a share of the parent's value, and "strictly better" is a small positive threshold. A
decision is stored with its reason and evidence and is final (`decide` exits 0 accepted, 2 rejected, 1 when the
evidence cannot decide). `current` gives the record a run of that kind reads: the accepted candidates followed from
the parent (where two were accepted on one parent, the one decided last). Revisions are kept under
`revisions/<id>.json` in the store.

`evo/weights`: the candidate of a `weights` revision is a `checkpoint` record. Of one that `infra/train` wrote, two
things more are read:

- `--validation loss:lower:0.01`: the trainer's validation number must be at least that much better than the parent's
  (`parent_vs_candidate`), or reach the value (a threshold gate), beside what the reports say. The two numbers must be
  of the same kind and measured on the same data; a split of a dataset that grew is other data, so rounds need a fixed
  `--eval-dataset` (LeRobot's trainer has none). A `parent_vs_candidate` gate with a validation and no `--episodes` or
  `--threshold` reads no report: a lower loss alone, which says nothing of success.
- the task instances it, and every checkpoint it came from, was trained on. Under `held_out`, or any gate with
  `--disjoint`, a report with one of them decides nothing, and neither does one where that is not known. Both sides
  must name their instances (`admit.mjs --with-tasks` or `train.mjs --instances`; `eval-report.mjs --instances`). The
  other gates state it in the reason: `3 of the 50 episodes are ones checkpoint-... was trained on`. The data behind
  weights that no record names is not known to it.

`weights-rounds.mjs` (`src/infra/weights-rounds.ts`) runs the rounds: collect, admit, export, train, convert, serve,
evaluate, gate, the next from the checkpoint kept last:

```bash
node packages/embodied/src/scripts/weights-rounds.mjs <dir> --plan plan.json --store <dir> --dry-run   # every command
node packages/embodied/src/scripts/weights-rounds.mjs <dir> --plan plan.json --store <dir>
```

The plan is a JSON file of command lines (its fields are in the header of `src/infra/weights-rounds.ts`), run without a
shell. `<dir>/rounds.json` is the account: each step's command, the SHA-256 of it and of its output, its exit code and
the record it left. A step that fails stops the rounds (exit 1) and the same command goes on from there; a rejected
round stops them unless the plan says `"on_reject": "continue"`, and a human gate waits for `gate.mjs judge` (exit 3). A
`test` evaluation runs once, on the checkpoint kept at the end. It runs one step at a time on one host; how much a round
collects, and with what exploration, is the plan's commands' business.

`evo/reward` (`src/infra/rl-report.ts`, `src/scripts/rl-report.mjs`) makes a training job's evaluation the evidence of
a `reward` revision. Each policy is trained under its reward program (`rl-train.mjs`, `reward-loop.mjs`) and reported
as an `eval_report` whose parent is that reward record:

```bash
node packages/embodied/src/scripts/rl-report.mjs <job of reward A> --parent <reward A> --store <dir>
node packages/embodied/src/scripts/rl-report.mjs <job of reward B> --parent <reward B> --store <dir>
node packages/embodied/src/scripts/gate.mjs propose --kind reward --parent <reward A> --candidate <reward B> \
  --gate parent_vs_candidate --episodes 20 --threshold 0 --store <dir>
node packages/embodied/src/scripts/gate.mjs decide <revision> --evidence <report A> --evidence <report B> --store <dir>
```

The report has one scored episode per evaluation episode, in seed order. An episode is judged by the job's checker
when it had one (`--checker`), else by the environment's success flag; a job whose episodes were not all judged is no
evidence. The composition is the environment, the trainer and its config, the seed, the evaluation's size, the judge
and the starting policy, so only two rewards trained alike are compared; the reward program is the one thing that may
differ. Jobs trained before this change record no per-episode results and must be trained again. The environment's
`--kwargs` are compared too: the ones that are no files among the params (`kwargs`, when there are any), and the files
as the composition's `assets`, by kwarg name and digest and never by path. Two trainings whose file under one kwarg
differs are refused by the gate, and the same bytes kept at another path, or on another host, compare equal. A
training from before the jobs took kwargs was given none, and its report composes with a later one given none.

`evo/environment` keeps a generated environment, a `task` record of `infra/gen_task` or a `scene` record of
`infra/gen_scene`, when a policy trained on it passes. It adds no script: the training's report names the
environment as its parent, and the gate reads it. For a task, the reward loop has each trained policy judged by the
task's checker over the task's horizon (`--checker`, `--horizon`):

```bash
S=packages/embodied/src/scripts
node $S/gen-task.mjs <gen> --env CartPole-v1 --proposals <replies> --store <dir>        # prints the task record's id
node $S/reward-loop.mjs <loop> --env CartPole-v1 --task "<the task's instruction>" --proposals <rewards> \
  --checker <gen>/0/admission/checker.py --horizon <the task's horizon> --eval-episodes 20 --store <dir>
node $S/rl-report.mjs <loop>/round-0/0/train --parent <task> --store <dir>               # prints the report's id
node $S/gate.mjs propose --kind environment --candidate <task> --gate train_success --episodes 20 --threshold 0.8 \
  --store <dir>
node $S/gate.mjs decide <revision> --evidence <report> --store <dir>
```

For a scene, the training is the command `gen-scene.mjs` prints, on `PiScene-v0` with its goal among the kwargs,
and the judge is the environment's own success flag:

```bash
node $S/gen-scene.mjs <gen> --proposals <specs> --python <python with mujoco> --store <dir>   # prints the scene's id
node $S/rl-train.mjs <job> --env PiScene-v0 --import pi_embodied_services.scenes.env \
  --kwargs '{"scene": "<gen>/0/scene/scene.xml", "target": [0.5, 0]}' --eval-episodes 20 --python <the same python>
node $S/rl-report.mjs <job> --parent <scene> --store <dir>
node $S/gate.mjs propose --kind environment --candidate <scene> --gate train_success --episodes 20 --threshold 0.8 \
  --store <dir>
node $S/gate.mjs decide <revision> --evidence <report> --store <dir>
```

`rl-report.mjs` checks the tie against the job's own account (`train.json`) and refuses a report that names an
environment its job did not run on. For a task: the job's `env` is the task's; its `checker.sha256` and
`checker.horizon` are the task's `checker_sha256` and `horizon`; and its `kwargs` and `assets` (by kwarg name and
digest, never by path) are the task's. For a scene: the job's `env` is `PiScene-v0`, its `imports` are exactly
`pi_embodied_services.scenes.env`, its `assets.scene.sha256` is the scene's `xml_sha256`, and it had no checker.
For a task on a generated scene (`gen-env.mjs`): `PiTask-v0`, exactly `pi_embodied_services.scenes.task_env`, the task
file's digest as `assets.task.sha256`, no other kwargs, and no checker, since the goal is the environment's own.
The id is a name any imported module can register an environment under, so a job with another import, or one more,
is refused: its success flag need not be the platform's. The goal a scene was trained for (`task`, `target`, `body`,
`radius`, `start`) is the environment's and not the scene's: it is not compared, and it stays in the report's
composition. `reward-loop.mjs --checker` writes the checker into `loop.json` (path, SHA-256, horizon) and each
trained candidate's `checker_rate`; the candidates are still ranked by `--fitness`, and which training is reported
is the operator's choice. The checker is the operator's and not the model's: the loop has the job check it once
before the first round (`rl.isolated --check`), and a job that fails on it later (exit 4: it crashed or ran out of
time while judging) stops the loop with the checker's error. That candidate is not recorded as refused or failed,
and the error is in no prompt.

An environment has no parent to beat, so the gate is `train_success` without a suite and without `--parent`: the
revision is accepted when the report's success rate reaches `--threshold` over at least `--episodes` scored
episodes, and rejected below it; a report of fewer episodes, or one whose parents do not name the candidate, decides
nothing. The gate also reads the judge the report names (`composition.params.judge`). For a task or scene candidate
under a threshold gate (`train_success`, `held_out`), the report must name the candidate's own judge: the task's
checker by SHA-256 (`checker:<sha256>`), `env` for a scene and for a task on a generated scene, whose goal the
environment holds. A report that names another judge decides nothing, and
neither does one that names none: that is a report `eval-report.mjs --parent` wrote, which takes the record on
trust, so nothing checked that its episodes ran in the candidate. The reports that qualify are the ones
`rl-report.mjs --parent <task or scene>` writes after checking the tie above. One flow is unchanged:
`parent_vs_candidate`, which sets a candidate against its parent on the same episodes of a suite (a robot profile
edited under an `environment` revision); it asks for no judge, and its reason has no judge clause unless the
candidate's report names one. Decisions for every other candidate kind read as they did. The stored revision is the
record of what was kept: `kind`, the `candidate`, the `gate`, the report under `evidence`, and a `reason` that ends
with the judge, as in `without a suite (train_success): candidate 90.0%, at least the threshold 80.0%; judged by the
task's own checker (checker:<sha256>): it shows the task can be solved, not that it is a good one`. `gate.mjs list
--kind environment --decision accepted` lists the environments kept. No record names `evo/environment` as a module:
the report's composition lists the modules that ran (`act/reward`, `exec/rl_train`), as it does for `evo/reward`.

The limits follow from the judge. The evidence is of solvability, not of quality: a task that is too easy, or
whose checker passes what it should not, is kept, and so is a scene whose goal any policy reaches. A task's
admission (the checker fails a random policy) is the only guard against the first, and nothing guards a scene. The
gate reads a success rate only; a continuous measure (a return, a distance) needs a later change of the gate. The
module is `partial`: datasets, assets, checkers and experts as candidates of their own, and environments of other
simulators, are not covered, and nothing proposes a revision by itself.

`evo/morphology` (`src/infra/morphology.ts`, `src/scripts/morph.mjs`, the services' `rl/bodies.py` and
`rl/swimmer.py`) searches over robot bodies and keeps one through the gate. It is RoboMorph's loop at a small scale:
a proposer gives a body, the platform compiles it, a policy is trained on it, the body is scored by what the trained
policy does with it, and the best few bodies so far are the next round's examples.

```bash
S=packages/embodied/src/scripts
node $S/morph.mjs <dir> --proposals <dir of parameter files> --rounds 1 --samples 3 --python <python with mujoco> \
  --store <dir>
node $S/morph.mjs <dir> --model <provider/id> --rounds 3 --samples 4 --keep 3 --steps 200000 --store <dir>
```

A body is a planar chain of capsule links in a viscous medium, as Gymnasium's Swimmer is, and a proposal is its
numbers and nothing else (`rl/bodies.py` states the format and is the authority on it):

```json
{
	"version": 1, "family": "swimmer",
	"links": [{ "length": 1.0, "radius": 0.1 }, { "length": 1.0, "radius": 0.1 }, { "length": 1.0, "radius": 0.1 }],
	"joints": [{ "range": 1.75, "gear": 150 }, { "range": 1.75, "gear": 150 }]
}
```

There are 3 to 6 links, head first, each with the `length` of its straight part (0.2 to 2 m) and its `radius` (0.02
to 0.2 m), and one joint between each two neighbours: a hinge that turns `range` radians either way (0.2 to 2.5)
with a motor of `gear` (10 to 300, the torque at full command). The lengths add up to at most 6 m. The example is
Swimmer's own body. Validation is strict: an unknown key at any level, a duplicate key, a number that is not finite
or is outside its bounds, and a count of joints that is not one less than the links' are refused. The search changes
a body's proportions and strength, and the number of its links; it has no other structure to choose.

The compiler (`to_mjcf`) takes validated parameters only and writes the whole model itself: the medium's density and
viscosity, the timestep and the integrator (Swimmer's), the chain along -x from the head, the head's three planar
joints, a hinge and a motor per joint. It uses none of Gymnasium's asset files, writes no include, mesh or plugin,
and gives the same bytes for the same parameters. Contacts are off, since a chain's links overlap at their joints and
there is nothing else to touch. The reader of a compiled body (`read_body`) reads the parameters back out of a file,
compiles them again and takes the file only when those bytes are the file's, so a file is accepted exactly when the
compiler wrote it. The body job (`python -m pi_embodied_services.rl.bodies --params <file> --out <dir>`) validates,
compiles, loads the model in MuJoCo and audits it, and writes `body.xml` and `body.json`: the parameters in normal
form, the SHA-256 of the parameter file's and the model's bytes, the compiler's version, MuJoCo's, what MuJoCo loaded
(links, motors, mass) and the audit. Refused parameters exit 4 and write nothing. The module lives beside the RL jobs
and not in `scenes/`, whose compiler's contract is a model with no joint or actuator.

Numbers inside the bounds can describe a body the simulator cannot integrate. Thin links weigh little, and a strong
motor on them gives accelerations the timestep does not resolve: six links of 0.2 m by 0.02 m with gear 300 reach
velocities past 10,000 within a few steps of full commands, MuJoCo then warns and resets the state, and until it
does every step would pay that speed as progress. A state is called unstable when a coordinate is not finite or
moves faster than 1,000 (m/s for the head's slides, rad/s for the hinges; bodies that swim stayed below 150 in 300
sampled ones, and the ones that diverged passed 10,000 within a step or two), or when MuJoCo counted a bad-state
warning. The body job's audit simulates 8 s from a jittered pose under each of four strokes (no command, then full
commands held, alternated and drawn at random) and refuses the parameters at the first unstable state, with the
stroke and the time as the reason; a body that passed has the strokes, the bound and the fastest any coordinate
moved in its account. The scene audit is not the one run: it settles free bodies on a ground, and a body has
neither. The audit is a screen and no proof. Of 300 sampled bodies it refused 13 and passed one that a random policy
later drove unstable, which is why the environment holds every simulation step to the same test.

`PiSwimmer-v0` (`rl/swimmer.py`, registered when the module is imported) is Swimmer's task on such a body:

```bash
node $S/rl-train.mjs <dir> --env PiSwimmer-v0 --import pi_embodied_services.rl.swimmer \
  --kwargs '{"body": "<run>/round-0/0/body/body.xml", "min_dx": 0.5}'
```

An action is one command in [-1, 1] per joint motor. The observation is the head's heading and the joint angles,
then every velocity, so it is `2 n + 2` numbers for `n` links. The reward is forward progress minus control cost:
the speed along +x over the step, less 0.0001 times the squared commands. Two things differ from Swimmer, both so
that the number measured is the swimming. Progress is of the body's centre of mass, not of the head's joint, so a
body does not score by reaching its head forward. And a reset jitters the pose and starts the body at rest: in a
medium with this little drag, a body that is given a speed coasts for the whole episode whatever its policy does (a
policy of no commands then drifts by tenths of a metre either way; here it stays where it is). An episode is always
200 steps (8 s), unless the simulation goes unstable (the test above, after every simulation step): that step ends
the episode as a failure, with reward 0, an observation of zeros, no displacement, no success whatever `min_dx` is,
and `info["unstable"]`. No step returns a number that is not finite. `info` carries `x_displacement`, how far forward the centre of mass has come since the reset, and
`is_success`: whether that is at least `min_dx` metres (0.5 by default). A training job's evaluation of such an
environment gains `x_displacements` per episode, `mean_x_displacement` and `unstable_episodes`, how many episodes
ended unstable; the evaluation of any other environment is what it was. An unstable episode reports 0 m, which is no
measurement: `morph.mjs` marks a body whose evaluation holds one as failed, with no score and no record. The `body` kwarg is a file, so the job records it under `assets` by its SHA-256.

The launcher runs `--rounds` rounds of `--samples` proposals. They come from a folder (`--proposals`: its `*.json`
in name order, `--samples` to a round, and the search ends when they run out) or from a planner model (`--model`,
asked through pi in print mode without tools; its reply's last fenced JSON block is the proposal). Each proposal is
checked here for what needs no interpreter, handed to the body job, and its body is trained by the plain training
job (`rl.train`, with `--steps`, `--seed`, `--eval-episodes` and `--set` as `rl-train.mjs` takes them). The training
is not sandboxed, because nothing a proposer wrote is run or loaded: its text is read as JSON and held to the
bounds, the compiler writes the model, and the job's kwargs are written by the launcher from the model's path and
`--min-dx`. A body's score is its evaluation's `mean_x_displacement`. The `--keep` best bodies so far (3 by default,
RoboMorph's own k) are the elites of `mem/archive`: the higher score first, the earlier on a tie, a body proposed
twice once. The next round's prompt carries each elite's parameters and score, and the reasons of the last
proposals that were refused or failed. `morph.json` lists every proposal as `trained`, `refused` (with the
validation's or the audit's reason) or `failed` (with the training's; a training that exits 0 over an account that
cannot be read, such as a `train.json` that is no JSON, is failed too, with what the reader said); a refused or
failed one is never an elite and never a record, and the search goes on with the next proposal. Both jobs run with
the proposal's directory (`round-<r>/<k>/`) as their working directory, so the MUJOCO_LOG.TXT MuJoCo writes when a
simulation goes unstable is beside the body it is of and nothing is written where the search was started.

With a store, each trained body is an `asset` record (`src/infra/asset.ts` defines the body of every asset record,
and `infra/gen_asset` writes the same kind): `asset` is `body`, with the `family`, the parameters, their
digest, the model's `xml_sha256`, and the compiler's and MuJoCo's versions, produced by `evo/morphology` with the
proposer among its params. The record is of the body, so the same parameters written with other spacing are the
same record. Its policy is a `checkpoint` and its evaluation an `eval_report`, both children of the asset. The
report is written only after the tie is checked against the job's own account, as for a scene: the job's `env` is
`PiSwimmer-v0`, its `imports` are exactly `pi_embodied_services.rl.swimmer`, its `assets.body.sha256` is the
record's `xml_sha256`, and it had no checker. `rl-report.mjs --parent <asset>` writes the same report for a job
that ran elsewhere. Every round ends in an `archive` record whose parent is the round before's, and
`archive.mjs --store <dir> --loop <dir>/morph.json` checks the chain against the account; an elite names its body's
asset record.

The gate keeps a body in one of two ways, and the launcher prints the first for the best body:

```bash
node $S/gate.mjs propose --kind morphology --candidate <asset> --gate train_success --episodes 20 --threshold 0.8 \
  --store <dir>
node $S/gate.mjs decide <revision> --evidence <the asset's report> --store <dir>

node $S/gate.mjs propose --kind morphology --parent <asset A> --candidate <asset B> --gate parent_vs_candidate \
  --episodes 20 --threshold 0.2 --store <dir>
node $S/gate.mjs decide <revision> --evidence <report of A> --evidence <report of B> --store <dir>
```

Without a parent the body is accepted when the share of evaluation episodes that reached `min_dx` is at least
`--threshold`. Against a parent body it is accepted when its rate exceeds the parent's by the margin; the two
reports must be of the same job (trainer, config, seed, evaluation size, `min_dx`), and their compositions may
differ in `assets` alone. That difference is allowed only between two bodies whose reports each hold their own
body's model, not by the revision's kind: two `asset` records that are no bodies have nothing that ties a report to
its asset, and their reports must agree in `assets` as any other candidate's (`may differ in nothing`). In both,
each report must hold its own body's model (`assets.body` is that record's `xml_sha256`) and name the environment's success flag as its judge;
one that does not, such as a report `eval-report.mjs --parent` stored on trust, decides nothing. The reason ends
with the judge and the distance, as in `without a suite (train_success): candidate 100.0%, at least the threshold
80.0%; judged by the environment's own success flag (env): it shows a trained policy moved the body forward by at
least 0.5 m, not that it is a good body`. An `asset` record that is no body is read as before, and so is every
other kind's decision. `gate.mjs current --kind morphology` gives the body kept last.

The limits. The fitness is continuous and the gate reads a rate, so the fitness is thresholded: `min_dx` turns each
episode's displacement into a success, the search ranks by the displacement itself, and a gate on a continuous
measure is a later change. The evidence is of the kind a scene's is: a policy got this body that far, which a low
`min_dx` makes easy to show, and it says nothing of whether another body would do better. A body's score is one
training from one seed at whatever budget the operator set, so two bodies that are close are not told apart, and a
parent and a candidate are compared on one training each. The module is `partial`: other families of bodies
(legs, wheels, branches, the grammar RoboMorph's model writes), terrains, real robots, and co-design of the
controller's structure are not covered.

What was run here: one round of three hand-written parameter files on a laptop CPU with MuJoCo 3.3.0, at 4,096
training steps and 10 evaluation episodes each, to see the pieces work together and not to measure bodies. Swimmer's
own body moved 0.19 m (0 of 10 episodes reached 0.5 m), a longer, thinner four-link body 2.13 m (10 of 10), and the
third file was refused for a link out of its bounds. The gate accepted the four-link body on its own report and
against the first, and rejected the first on its own. No model proposed a body: the `--model` path is tested with a
stand-in for pi, and more than one round was run only with stand-in jobs. A later round of four files at the same
budget added the thin body above (six links of 0.2 m by 0.02 m, gear 300): the audit refused it 0.03 s into full
commands, the other bodies read as before (Swimmer's own 0.19 m, a four-link body 1.50 m and 10 of 10, one file
out of bounds), and the directory the search was started from stayed empty. Trained directly with the audit left
out, the thin body's job ended with a `train.json` of finite numbers: about a thousand episodes in 4,096 steps,
nearly all of them ended by the instability test within a few steps.

### Memory and program libraries

`mem/lessons` (the memory library) and `mem/skills` (the plans Flash replays from `dirs.flash_plans`, and the skill library below) are versioned
as records (`src/infra/libraries.ts`, `src/scripts/library.mjs`). A library record's body is `{files: {"<path>":
"<sha256>"}}`: every regular file of the library, less a memory library's `_internal/` (inboxes, merge archives,
conflicts). Each file's bytes are kept once in the store's `blobs/`. A library holds files only: a snapshot refuses a
link. A run records the digest of the library it read at its start (`context_version.memory_digest`,
`flash_plans_digest`, `skills_digest`), which is the digest of that library's record.

```bash
L=packages/embodied/src/scripts/library.mjs
node $L snapshot <library> --kind memory                                   # the root: the library runs read now
node $L checkout <root> --to <work>                                        # an explorer's writable copy
PI_EMBODIED_DIRS_MEMORY=<work> <eval script> ... --explore --auto-merge-memory
node $L snapshot <work> --kind memory --parent <root> --pipeline evo/memory  # the candidate
node packages/embodied/src/scripts/gate.mjs propose --kind memory --parent <root> --candidate <candidate> \
  --gate parent_vs_candidate --suite libero --episodes 50 --threshold 0
PI_EMBODIED_DIRS_MEMORY=$(node $L checkout <root>) <eval script> ... --memory-profile local       # the parent's episodes
PI_EMBODIED_DIRS_MEMORY=$(node $L checkout <candidate>) <eval script> ... --memory-profile local  # the candidate's
# eval-report.mjs on each out dir with --parent <root> / <candidate>, then gate.mjs decide
PI_EMBODIED_DIRS_MEMORY=$(node $L checkout <root> --current) <eval script> ... --memory-profile local
```

`checkout` without `--to` writes the store's shared `checkouts/<id>/`, read-only; it is verified each time it is
handed out again, and one that changed is refused. `--current` checks out the library the root's accepted revisions
lead to. `--memory-profile local` is needed: the default profile of a published robot reads the synced published
corpus, not `dirs.memory`. A program library is checked out the same way and named by `dirs.flash_plans`
(`PI_EMBODIED_DIRS_FLASH_PLANS`). `digest <dir>` prints what a run on a directory records, and `diff <dir> <id>`
how a directory differs from a record.

### Skill library

`mem/skills` also has a library a planner reads: `--skill-library <folder>` (`src/infra/skill-library.ts`,
`src/capabilities/skill-library.ts`), one folder per skill in the form of the Agent Skills directories.

```
<library>/open-low-drawer/SKILL.md     frontmatter (name, description, when), then the text
<library>/open-low-drawer/skill.py     optional: the function open_low_drawer(robot, ...)
<library>/open-low-drawer/cases.json   optional, beside a skill.py: calls of it with canned answers
```

```yaml
---
name: open-low-drawer
description: Opens a drawer whose handle is below the gripper's rest height.
when: The handle is lower than 0.2 m and nothing stands in front of it.
---
```

It merges what the catalogued works keep apart: a document whose name and description are in the prompt and whose text
is loaded by the planner (THEA, PhyAgentOS), a document with a program beside it (AW-0, RoboRSI, Skill-RSI), a status
with usage counts (RATs), skills that call each other (RATs, LYRA), tests beside a skill (The Harness), a tool with which an
agent saves one (Agentic Policies Tutorial), and a review before others get it (SkillClaw). The name is the
folder's; the function's is the same with `_` for `-`; `description` and `when` are one line each. `license`,
`compatibility` and `metadata` may be there too, and any other key is refused, as are links, other files (`scripts/`,
`references/`), a folder under `~/.pi`, more than 256 skills, a SKILL.md over 32 KiB, and code beyond what a harness's
tools may have together with them (32 functions, 64 KiB). The code has a tool's or a skill's form (below).

The planner chooses. The prompt gets one line per skill, and `load_skill(name)` returns its text, with the signature and
the docstring of a callable one. Above 24 skills the prompt only says how many there are, and `find_skills(query, k?)`
ranks them as `--retrieval` says; `recall` with `from: skills` searches the library as well. The section and every
loaded skill say that this is a record of earlier work: the task, the prompt's rules and the robot's limits decide.

The programs of code mode call a skill's function as they call a harness's tools. Without code mode the planner gets
`use_skill(name, args)`, which runs that one function as a program: in the same sandbox, under `--code-timeout`,
`--code-max-calls` and `--code-max-move`, with the primitives of `--code-api` (the highest tier by default), and behind
the approval gate, which treats it as `run_code`. A skill may call the others and the harness's tools with
`robot.<function>(...)`; one that comes to call itself is refused at the start, and a call inside a skill counts like
the program's own. A library with code does not start on a real robot, on a robot without code mode, in units mode or
with `--only-tools`; one of texts does. No library starts where no planner reads the prompt (as `--recall`), but a
session replay takes one with code, since the calls it repeats need the functions.

```bash
S=packages/embodied/src/scripts
<eval script> ... --explore --skill-library <live> --skill-inbox <inbox>      # save_skill proposes candidates
node $S/skills.mjs admit <inbox>/<id> --library <live> --out <next>            # its form, its cases, a new version
node $S/library.mjs snapshot <live> --kind skill                               # the parent
node $S/library.mjs snapshot <next> --kind skill --parent <parent>             # the candidate
node $S/gate.mjs propose --kind skill --parent <parent> --candidate <candidate> --gate parent_vs_candidate \
  --suite libero --episodes 50 --threshold 0                                   # then runs with each, and decide
node $S/skills.mjs stats <next> --evals <out> --root <parent>                  # standing, usage, successes
```

`save_skill` exists only in an exploration with `--skill-inbox`. It checks the form, writes one skill with `status:
candidate` and where it came from (robot, task, model, whether the episode was solved by then, commit) into a folder of
its own in the inbox, at most 8 a session, and never into a library. No run reads a library that holds a candidate.
`admit` writes a new version beside the old one once every case of the result passes; code without a case needs
`--untested`. An empty folder is a library too, so that a first version has a parent. `skills.mjs import` makes a library
of a harness folder's tools or of the notes in a memory library's `global/`; the two keep their own forms and digests.

A case is `{"name", "args", "robot": {"<primitive>": [<answer>, ...]}, "calls", "expect", "tolerance", "raises"}`: the
function is called with `args`, each primitive answers with the next value of its list, and the primitives it called, what
it returned or the error it ended with must be the stated ones (`utils/skill_cases.py`). It runs in the sandbox of code
mode, and not at all on a host where that would refuse a program. It shows what a skill computes and calls, not that its
motions work.

Nothing in a file says that a skill is good. `status` there is `candidate` or `deprecated` (kept, neither shown nor
called). `stats` calls a skill `verified` when an accepted revision brought these very bytes in and the library the gate
accepts now still has them, and counts its uses from the results: the runs that had it, how often they loaded and called
it, and how many of the runs that did succeeded, which does not show that it helped.

A run records `context_version.skills_digest`, the library's digest as its `skill` record has it, and `skill_library`
{dir, digest, skills, loaded, searches, calls, uncounted, run}; the eval report compares the digest as the composition's
`skills`, and a resumed evaluation reads the folder again (`params-match.mjs`).

Not covered: revising a whole task program over rounds, trained policies and motion primitives as skills, skills as
parameter sets, evidence of use in the gate (a `skill` revision asks for no episode that loaded or called the changed
skill, as a `tool` revision does), the other files of an Agent Skills directory, code on real robots and in units mode,
running the cases when a skill is saved or a run starts, finding duplicates, mining skills from sessions into this form
(`propose-skill.mjs`, below, writes a harness's), and the hand-written workflow skills of this repository
(`packages/embodied/skills`), which are pi's own. The pieces were tested with stand-ins for the robot and the planner;
no simulator or language model has used a library yet.

### Harnesses

`evo/harness` has its first provider: a harness as a folder that a run reads, that the store keeps as a record, and that
the gate retains on reports whose runs read it. A harness here is a section of the planner's prompt and the platform
flags it needs. The module is `partial`: a model proposes the section only (Proposing a harness, below; a person, or
another program, may edit the whole folder), and a harness holds no workflow graph and no code but its tools, which are `evo/tool`'s (Tools of a harness,
below).

```json
{ "flags": { "max-turns": 100, "units": "both", "progress": true } }
```

That is `harness.json`. Beside it stands `prompt.md`, the section, which a harness without one leaves out
(`src/infra/harness.ts`). A flag's value is a string without white space, a number, `true` or `false`; the section is
UTF-8 text and not blank. The folder holds these two files and its tools (`tools/<name>.py`) only, and `harness.json` that
one key only, so whatever is in the record's digest is something a run reads. No flags and no section is a harness too: the root, which stands for
the runs made without one. Like a demos file, a harness is never read under `~/.pi`.

Not every flag is a harness's to choose, and a folder that declares another is refused, each flag with its reason. A
harness could loosen what it is judged by, so the flags that pick the episode (`CELL_FLAGS` in `src/infra/params.ts`:
the task, the seed) and those that say what an episode is, how it is judged or when it ends (`EVALUATION_FLAGS`:
`--gym-success`, `--libero-max-steps`) belong to the evaluation. `--privileged` and `--nav-scene-graph` give the planner
the simulator's answers, and `--code-oracle` runs no model. The operator sets `--approval` and its options, `--listen`
(a person's words in the episode), `--ask-operator`, `--operator`, `--gumi-operator`, `--code-real`, and how far and where a real arm may
move: in one call (`--max-move`, `--workspace-xy`), in one program (`--code-max-move`), and by a limits file
(`--gym-limits`, `--ros-limits`), which can take the place of a robot profile's own limits. pi's own flags (the model,
the thinking level) are the run's. `--tier` and `--preset` stand for other flags, so those are declared
(`src/scripts/tier-flags.mjs` prints them).

What a machine runs, and where, is the deployment's: an address or a port (`--xpolicy`, `--lerobot-url`,
`--viser-port`), what it starts beside a run and on which GPU (`--serve-models`, `--viser`, `--lerobot-device`), a
checkout it has (`--xpolicylab`), and how many model calls it makes at once (`--max-api-concurrency`). So is the file or
folder where it keeps what its runs write (`--policy-store`, `--object-memory-dir`). A file or folder that a run reads
as its input may be declared (`--demos-file`, `--demos-dir`), and the harness's record holds its path, not its contents.
A secret (`--ft-api-key`) may not be, as a harness is stored and recorded as written.

The platform's budgets (`--max-turns`, `--time-limit`, `--max-tool-calls`, `--max-tokens`, `--max-cost`) may be
declared, and the gate's reason names each one that changed. A budget of one mode that ends its episode
(`--mm-budget-s`, `--ft-max-steps`) is the evaluation's. A new flag has to be sorted: `test/harness.test.ts` goes
through every flag that `src/` registers, and fails for one that is neither refused nor in its list of those a harness
may declare.

```bash
export PI_EMBODIED_DIRS_RECORDS=<dir>     # the record store; without one eval-report.mjs prints its report and stores none
S=packages/embodied/src/scripts
node $S/library.mjs snapshot h0 --kind harness                   # the root: h0/harness.json is {"flags": {}}
node $S/library.mjs checkout <root> --to work                    # then edit work/harness.json and work/prompt.md
node $S/library.mjs snapshot work --kind harness --parent <root> --pipeline evo/harness     # the candidate
P=$(node $S/harness-flags.mjs "$(node $S/library.mjs checkout <root>)") &&
  C=$(node $S/harness-flags.mjs "$(node $S/library.mjs checkout <candidate>)") &&
  $S/eval-parallel.sh -j 2 --variant parent="$P" --variant candidate="$C" <robot> <out> <selection> ...
node $S/eval-report.mjs <out>/parent --parent <root>
node $S/eval-report.mjs <out>/candidate --parent <candidate>
node $S/gate.mjs propose --kind harness --parent <root> --candidate <candidate> --gate parent_vs_candidate \
  --episodes 10 --threshold 0.5
node $S/gate.mjs decide <revision> --evidence <report> --evidence <report>
node $S/library.mjs checkout <root> --current                    # the harness kept last
```

`harness-flags.mjs <folder>` prints the pi arguments of a run with that harness on one line: `--harness=<folder>`, then
each declared flag as `--<flag>=<value>`. A flag declared `false` prints nothing, because pi turns a switch on whatever
value it is given; one that takes a string and is not off by default (`--units-verify`) is declared off as the string
`"false"`, which is printed. The line goes into a variable first: written inside `--variant`, a failure of the script is
lost and that variant runs without its harness. The folder's absolute path may hold no white space, where
`eval-parallel.sh` splits a variant's arguments.

`--harness <folder>` (`src/capabilities/harness.ts`) adds `prompt.md` to the system prompt as written, after the robot's
own prompt and before the examples of `--demos` and the user's preferences. The robot checks the declared flags and never
sets them: the command line gives them, where the eval scripts and `params-match.mjs` read a run's configuration and the
modes that refuse a flag judge it. It refuses to start when the folder is no harness; when the robot lacks a declared
flag, or the run has another value of one (what a tier, a preset or the planner's provider gives an unnamed flag counts;
the message has both values); and when the harness has a section that no model would read, in the runs that refuse
`--preferences`. A switch that is on by default (`--gym-render`) can therefore not be declared off, as no argument turns
it off. The start's read of the folder is what the session shows and records, whatever is written there since: the
result has `harness` `{dir, digest, flags}`, and `context_version.harness_digest` is the digest of the folder's record. A
kept result whose folder has been edited since is another configuration to the eval scripts (`params-match.mjs`).

The gate ties both sides to their folders. In a `harness` revision, a report of a harness folder counts only when its
composition's `harness` is that record's digest, on the regressions suite as well. So the root has to be run with
`--harness` too: a baseline run without the flag is no evidence for it. When parent and candidate are both folders,
their reports may differ in `harness` and, if the two declare the same flags, in nothing else. If the declared flags
differ, `params` may differ in exactly those, and so may the fields that a declared flag moves: `modules`, `prompts`,
`code_api`, `demos`, `aux_models`, `memory`, `skills`, `preferences` and `planner`. Another flag, another version of the
code, another model, robot profile or limits file is refused unless the revision names the field. The reason ends with
what was compared, as in `without a suite: candidate 100.0% vs parent 0.0%, at least the margin +50.0%; only the
candidate solved 5, only the parent 0 (by chance 3.1%); the candidate changes the prompt, --max-turns 0 (not declared)
-> 100; the reports differ in params, harness`. Where the runs on the regressions suite had another value of a flag
their folder does not declare, the reason has both and names that suite for the second. A `harness` record that is no
such folder (one written by hand, without a `harness.json`) is read as before, a difference in the code included.

The limits. Without `--max-chance` the gate decides on two success rates: on few episodes a difference can be noise,
and a section can raise the rate by gaming the robot's success rule. The record holds the path of a file a flag names (a
demos file), not its contents. When the declared flags differ, the fields that hold such files' digests may differ as
well, so a file edited in place between the two runs is not refused, and shows only among the fields the reason lists.
SERA (`papers/sera.json`) is declared as a catalog entry: the controller that picks its interventions, its paired
verification and the interventions that are code are not here.

What was run here: the flow above, but proposed with `--episodes 5`, on the gym bridge's `CartPole-v1`, seeds 0 to 4
(five episodes a side), with `--gym-max-steps 60 --gym-success 'return>=40'`, to see the pieces work together and not to
compare harnesses. The planner was no model but a stand-in, a small local server that answers as one: it pushes the cart
to the side the pole leans to when the candidate's sentence is in the system prompt, and always to the right without it.
The candidate declared that sentence and `max-turns: 100`. The root's five episodes failed, the candidate's five
succeeded, and the gate accepted it. The robot refused to start the candidate without its flags, and the gate refused
the root's episodes reported as the candidate's and a candidate run with a `--keep-images` it does not declare.

### Proposing a harness

`propose-harness.mjs` (`src/infra/propose-harness.ts`) is the critic between episodes: a model reads the failed episodes
of an eval dir, says why they failed, and rewrites the harness's prompt section.

```bash
node $S/propose-harness.mjs <out>/parent --harness <the parent's folder> --out <dir> --model <provider/id> [--samples 3]
```

The eval dir must hold runs with `--harness <that folder>`, unchanged since; failures under another harness say nothing
about this one. The proposer gets the current section, the declared flags, the names of the tools, and up to 8 failed
episodes, one of each cause in turn: the request and the task, the last 10 calls with their results as text, the planner's closing
words, and the diagnosis's cause and signals. It gets no images and none of the planner's thinking. This text goes to the
model's provider. With `--diagnosis <record.json>`, what `diagnose.mjs --locate` or `--model` printed for this eval dir, each episode also
says where it went wrong, by the rule or in the other model's words; a diagnosis that is not of the eval dir as it is now is refused.
The reply is a reading of the failures and a whole new section of at most 8 KiB; one without both, or
with the parent's own section, is refused with the reason.

A candidate (`<dir>/<k>/harness/`) is the parent with the new section. Its flags and its tools are the parent's, so a
proposal cannot win by a larger budget or another mode, and nothing a model wrote is run as code. `propose.json` has each
reading, which is a model's words and no measurement. With a record store the parent, the eval report, the diagnosis and
the candidates are records, a candidate's parents being the harness and the diagnosis, and `library.mjs checkout` and
`gate.mjs propose` go on from there as above. `--replies <dir>` reads `<k>.md` in place of a model.

Nothing is adopted here. The model has seen that these episodes failed, and may write a section that fits them alone, so
compare the candidate with its parent on other seeds.

What was run here: the flow on the gym bridge's `CartPole-v1` with the stand-in planner of the run above, which also
answered as the proposer: it wrote its sentence only after it had found, in the episodes of the prompt, that every push
went right. The root failed on seeds 0 to 4, the proposal was made from those, and on seeds 5 to 9 the root failed five
times, the candidate succeeded five times, and the gate accepted it. It shows that the pieces work together; no language
model has proposed a harness here yet.

### Tools of a harness

`evo/tool` has its first provider: a harness folder may hold tools, small Python functions that the programs of a
code-mode run call beside the robot's primitives, and the gate keeps a folder whose tools changed only on runs that
called them. A person writes the file, or a model does (`propose-skill.mjs --kind tool`, below). The module is `partial`.

```python
"""tools/pole_action.py"""
import math


def pole_action(obs):
    """The CartPole action that pushes the cart toward the side the pole leans to: 0 (left) or 1 (right)."""
    return 1 if obs[2] + 0.5 * obs[3] > 0 else 0
```

A tool is `tools/<name>.py` in the folder, and `<name>` (`[a-z][a-z0-9_]*`) is what a program calls. A harness holds at
most 32, of at most 64 KiB of source together, as UTF-8 text; `tools/` holds nothing else, and a harness without tools
leaves the folder out (`src/infra/harness.ts`). The files are in the record's digest, so a changed byte of a tool is
another harness.

The form of a tool is checked by the services (`utils/tool_check.py`) from its text alone, which never runs there. The
top level holds a docstring, imports, constants and functions, so loading a tool defines things and calls nothing: a
constant is a literal, a container or arithmetic of literals, or a name like `np.pi`, and a default value and an
annotation are held to the same. One function is public, named as the file, with a docstring of at most 1,000
characters, which is what the planner reads of it, and no decorator; a helper's name starts with `_`. A tool imports
`math`, `numpy`, `numpy.linalg`, `numpy.random` and `numpy.fft`, the parts the sandboxed process has loaded before it
gives up its uid. It may not use `open`, `exec`, `eval`, `compile`, `input`, `breakpoint`, `globals`, `locals`, `vars`,
`getattr`, `setattr`, `delattr` or `__import__`, nor a name with two underscores at each end, and its own name may not
be Python's, a global of every program (`np`, `math`, `RESULT`), a helper's or a primitive's of any tier of the robot.
`python -m pi_embodied_services.utils.tool_check <folder>` prints what each tool is, or why it is refused. This check
states what a tool is; it is no sandbox. numpy's own file functions get past it. The boundary is the one every program
of code mode runs behind: a process of its own, under the sandbox uid on a root server, with its limits.

A run reads the tools with the folder (`--harness`), once, at its start, and code mode (`src/modes/code`) gives those
bytes to every program: the server describes them (`code.tools`, which also refuses a name that is a primitive's), the
prompt lists each tool's signature and docstring under `TOOLS`, after the helpers, and every `code.run` carries the
sources, so a server on another host, or one that was restarted, has them. In the program's process each tool is
loaded after the limits and the uid drop, in a namespace of its own that holds `np` and `math`: it sees no primitive,
no helper and no other tool, so it computes and cannot move the robot (a skill, below, is given the primitives it
names). A tool that fails to load ends the run with an
error that names it before a line of the program runs. A harness with tools is refused where no program could call
them or where they would go unseen, instead of running without them: outside code mode, on a real robot (its operator
confirms a program by its text and would not see the tools), with the fine-tuned planner's code surface (its own text
of the API never names them), and by a server from before `code.tools`. `--code-oracle` runs them.

Every call of a tool is counted in the program's process, and the run's result has `code_tools` `{names, calls,
uncounted}`: the calls of each tool over the run's programs, and how many programs were killed before they reported.
The count is the sandboxed program's own word. The server passes on only the tools it sent, as whole numbers, so a
program cannot report a tool that was not there; it can under-report or over-report its own calls, and a call is not a
use: a program may call a tool and ignore what it returns. An episode of a report has `tools` when its row has the
field.

```bash
node $S/library.mjs snapshot work --kind harness --parent <root> --pipeline evo/tool        # work/tools/ edited
node $S/gate.mjs propose --kind tool --parent <root> --candidate <candidate> --gate parent_vs_candidate \
  --episodes 10 --threshold 0.5
```

A `tool` revision is a harness revision of two folders that differ in `tools/` alone; a candidate that also changes the
prompt or a flag is proposed as a `harness` revision. Its reports are held to what a harness's are: each names its
folder's digest, and they differ in nothing else. One thing more is asked. The candidate's report on the gate's suite
must hold a scored episode that called a tool the candidate adds or changes, or nothing is decided: a rate that no call
of the tool went into says nothing of the tool. A candidate that only removes tools has no such call to show. The
reason lists each changed tool with its calls and the scored episodes that made them, and a `harness` revision whose
folders differ in tools lists them in the same words and asks for no call. Both kinds change the one record a run
reads, so `gate.mjs current` and `library.mjs checkout --current` follow the accepted revisions of both as one line.

Not covered: a call inside an episode that keeps one, SciPy and OpenCV in a tool, real robots, and runs without code
mode. A tool gets no other tool (a skill does, below), and test cases stand beside a function in a skill library
(above), not in a harness. Mibot-RUA
(`papers/mibot-rua.json`) keeps such tools in a snapshot its agent writes during development, behind a gate of cited
evidence; of that, only where a kept tool lives and how it is kept is here.

What was run here: the gym bridge's `CartPole-v1`, seeds 0 to 4, on a Linux host as root, so every program ran under the
sandbox uid (the rows say `code_isolated: true`), with `--code=true --code-api=low --gym-max-steps 60 --gym-success
'return>=40'`. No model took part: `--code-oracle` ran one reference program, a loop of `step([pole_action(obs)])`, and
no model wrote or chose the tool, so this shows that the pieces work together and nothing about tools a planner would
write. The parent's `pole_action` always pushes right, the candidate's is the one above. The parent's five episodes
failed with 8 to 10 calls each, the candidate's five succeeded with 60 calls each, and the gate accepted the candidate,
its reason ending in `the candidate's tools: pole_action (300 calls in 5 of 5 scored episodes)`; `library.mjs checkout
<parent> --current` then gave the candidate. Two refusals were kept: the candidate's folder run with a program that
balances the pole without the tool succeeded five times and decided nothing, and a harness whose tool is named `step`
did not start.

### Skills of a harness

`evo/skill` has its first provider: a skill is a tool that moves the robot. It is a file of `tools/` like the others,
and what makes it one is that its function's first parameter is `robot`.

```python
"""tools/stack_on.py"""


def stack_on(robot, a, b, gap=0.047):
    """Pick the block at a and put it on the block at b. Returns place's report."""
    robot.pick(a)
    return robot.place([b[0], b[1], b[2] + gap])
```

A program calls it without that argument, `stack_on(a, b)`. The skill gets the primitives it names, as
`robot.<primitive>(...)`, and they are the ones the program itself calls: each call inside a skill runs on the robot as
it is made, counts toward `--code-max-calls` and `--code-max-move`, stands in the program's log, and is refused where
the program's own would be. Which primitives those are is read from the text, so `robot` is used in no other way than
`robot.<name>(...)` and as the first argument of a function of the same file whose first parameter is `robot` too. The
server refuses a name the robot has in no tier, and the run does not start where its tier lacks one: a skill made with
`--scripted`'s `pick` does not run without the flag, in place of failing in the middle of an episode.

The prompt lists skills under `SKILLS`, after the tools, each with its signature, its docstring and the primitives it
calls, and the result's `code_tools` has them in `skills`. Everything else is a tool's: the form, the digest, the
count, the refusals, and the gate, where a `tool` revision keeps a folder with a new skill only on runs that called it.

What was run here: robosuite's `Stack`, seeds 0 to 4, on a Linux host as root, with `--code=true --code-api=low
--scripted --privileged`. No model took part: `--code-oracle` ran one program that reads the two cubes' true positions
and calls `stack_on`, so this shows that the pieces work together and nothing about skills a planner would write. The
parent's `stack_on` lets go 6 cm beside the green cube, the candidate's is the one above. The parent solved 0 of 5, the
candidate 5 of 5, and the gate accepted the candidate, its reason ending in `the candidate's tools: stack_on (5 calls in
5 of 5 scored episodes)`.

A skill calls the harness's other skills and tools the same way, `robot.<name>(...)`; the prompt names them after the
primitives, and a skill that would come to call itself is refused.

Not covered: real robots. Test cases beside a skill, a skill as a tool of the planner outside code mode, and a document
beside one are the skill library's (above), which `skills.mjs import --harness` makes of a harness's tools.

### Proposing a skill

`propose-skill.mjs` (`src/infra/propose-skill.ts`) has a model write a skill from the episodes that succeeded.

```bash
node $S/propose-skill.mjs <out>/parent --harness <the parent's folder> --out <dir> --model <provider/id> [--samples 3]
```

The eval dir must hold code-mode runs with `--harness <that folder>`, unchanged since. The proposer gets up to 6
succeeded episodes, one of each task in turn: the request and the task, and the last 6 programs that ran to their end,
each in full with its primitive calls, their arguments and errors, and its `RESULT`. A program over 8 KiB is left out
and counted, never cut. It also gets the documentation of the primitives those programs called, as the planner read it
(the session keeps its system prompt), and the source of the tools the harness has. It gets no images. This text goes to the
model's provider.

This script and every other one that asks a model with `--model` (`gen-*.mjs`, `propose-harness.mjs`, `morph.mjs`,
`reward-loop.mjs`, `curriculum.mjs`, `symbolic.mjs`, `preferences-*.mjs`) waits 10 minutes for an answer, the preference
scripts 5. `PI_EMBODIED_ASK_TIMEOUT_S` sets another limit in seconds, for a slow or self-hosted model that thinks long.

The reply is a reading, a name and one Python file of at most 8 KiB. The services check its form as they check any
tool's (`utils/tool_check.py`, with `--python`, else `$PI_EMBODIED_PYTHON`, else `python3`; it needs numpy), and nothing
of it runs here. It is refused, with the reason, when the check refuses it, when it takes no `robot`, and when it calls
a primitive that no program shown called without an error: no episode tells how that one behaves. A primitive of the
privileged tier can be among those, and a skill that calls one starts only in runs with `--privileged`.

A refused reply goes back to the model with the reason, once for each candidate; `--corrections <0 to 3>` sets another
number. The replies are `<k>/reply.md`, then `<k>/reply-1.md` and so on, and `propose.json` has the reasons under
`corrected`. A folder of replies holds a correction as `<k>-1.md`.

A candidate (`<dir>/<k>/harness/`) is the parent with the skill in `tools/`, in place of the tool of that name if there
is one. Every other file has the parent's bytes, so the gate takes it as a `tool` revision. `propose.json` has each
reading, a model's words and no measurement. With a record store the parent, the eval report and the candidates are
records, a candidate's parents being the harness and the report, and `library.mjs checkout` and `gate.mjs propose --kind
tool` go on from there. `--replies <dir>` reads `<k>.md` in place of a model.

`--kind tool` asks for a tool in place of a skill: a function that only computes, such as a grasp point, an order or a
check of a result that the programs worked out again and again. The model gets the same episodes, and a file that takes
`robot` is refused. Without the flag it is asked for a skill.

Nothing is adopted here. The proposer has seen which episodes succeeded, so compare the candidate with its parent on
other seeds.

What was run here: robosuite's `Stack` with `--code=true --code-api=low --scripted --privileged`, on a stand-in for the
planner and the proposer. Its planner writes one fixed program, which aims beside the green cube when the red one is on
its right, and calls `stack_on` where the prompt lists it; its proposer returns a fixed skill once the prompt shows
programs that called `pick` and `place`. The parent solved 2 of seeds 0 to 4, and the skill was proposed from those two.
On seeds 5 to 9 the parent solved 1 of 5 and the candidate 5 of 5, and the gate accepted it. It shows that the pieces
work together; no language model has written a skill here yet.

## Value maps

`obs/voxel_map` has its first provider: `value_map`, a helper of code mode that a program fills from what it perceived
and plans a path through, after VoxPoser's composed 3D value maps. The module is `partial`.

```python
vm = value_map(lo, hi, cell=0.02)        # a box in the world frame, metres
vm.attract(goal)                         # where the end effector should go
vm.avoid(points, radius=0.07, hard=0.04) # what it should keep away from, [N, 3]
for p in vm.plan(tcp)[1:]:               # waypoints of the cheapest path
    ...                                  # followed with the robot's own primitive
```

`--code-value-map` binds it in every program of the run, lists it in the prompt under `VALUE MAP`, and is part of the
run's configuration key (`code_budget_flags` ends in `+value_map`, so an eval directory never mixes runs with and
without it). It is a helper group of its own on the server (`code.helpers` with `group: "value_map"`), apart from
CaP-X's nine of `--code-helpers`, which stay what they were. A server from before it refuses the start.

The map (`services/.../utils/voxel_map.py`) is numpy and a heap: it reads no sensor and moves nothing, and what goes
into it is the program's word. A grid has cubic cells and at most 64 cells cubed. `attract` marks a cell, or with a
radius a ball, and refuses a target outside the box. `avoid` blocks the cells within `hard` of a point (by default the
cells that hold the points) and makes the cells within `radius` cost more per metre, falling to nothing at `radius`;
points that are not finite, as a depth image's invalid pixels give them, are dropped, and a dense cloud is thinned to
one point a cell. `plan` is Dijkstra over a cell's 26 neighbours from the start's cell to the nearest target, a step
costing its length times one plus the cost of the cell it enters, and returns the corners of that path. It raises an
error that says why there is no path: no target, a start outside the box or inside an obstacle, every target blocked,
or no way through. VoxPoser's own planner descends the summed map greedily and smooths the result; a shortest path is
used here because it cannot stop behind an obstacle.

Not covered: the rotation, velocity and gripper maps, a model that writes the maps (here a program calls `value_map`,
whoever wrote the program), VoxPoser's MPC and push model for moving an object, and a map outside code mode. VoxPoser
(`papers/voxposer.json`) is declared in `catalog` mode with what of it is here.

What was run here: Metaworld's `reach-wall-v3`, seeds 0 to 9, on a Linux host as root (the rows say `code_isolated:
true`), with `--code=true --code-api=low --privileged`. No model took part: `--code-oracle` ran one of two reference
programs, so this shows that the pieces work together and nothing about maps a planner would write. Both read the goal
from the simulator's ground truth. One moves to it in a straight line. The other back-projects every fourth pixel of
the agentview through the depth (`back_project`, 4,088 points), drops the points at the gripper and at the goal's own
marker, avoids the rest, and follows the planned path with `move_delta`. The straight program succeeded on 6 of 10
seeds: on the four where the goal is low behind the wall the gripper stopped in front of it. The planned one succeeded
on 9 of 10, those four among them. Its one failure is the program's own, and was left as it came: on seed 8 the goal
is just behind the wall's top edge, within the 4 cm the program blocks round every point, and `plan` refused with
`every target cell is blocked` before anything moved. The two programs were written before the ten seeds were run and
not changed after.

With a model (Qwen3.8-27B, thinking off, the same task, seeds, tier and `--privileged`, the goal's pose read from the
simulator): the run with the map solved 9 of 10 and the run without it 10 of 10, so this task shows no gain from the
map. The tenth was no attempt at the task: one program's call log, 5,112 pixels passed to `back_project`, overran the
model's context (the log now shortens such arguments). The model called `value_map` in 5 of the 10 episodes. In all
five it wrote the obstacles down from its guess of the wall's size, none from the depth, and in two it then followed
the path that `plan` returned; in the other three it moved by its own waypoints.

## Rehearsals

`loop/search:rehearse` is a program run in the simulator before it is run for good. `--code-rehearse N` (1 to 64) gives
code mode a second tool, `rehearse_code`, for at most N programs an episode:

```bash
pi -p -e packages/embodied/src/robots/metaworld --task push-v3 --code=true --code-rehearse 4 "Solve the task."
```

A rehearsal is a `run_code` in every respect (the sandbox, the tier's primitives, the limits), between a snapshot of
the episode and its restore. The planner reads the program's output, its call log, the steps it took and `success`,
whether the task was solved at its end, and gets no images; the episode's step count, success and video do not move.
The server refuses `rehearse` when it has no snapshot, and pi then does not start: only Metaworld's, robosuite's
and LIBERO's have one (`code.preflight` says so), and a real robot is refused by name.

It is the episode's own simulator that is put back, so a rehearsal tells the planner what will happen, not what a model
of the scene predicts, and `success` comes from the simulator. Read a score with it as one with that help: the row
says `code_rehearse` {limit, used, steps, solved}, `code_budget_flags` ends in `+rehearse=N`, so an eval directory
never mixes the two, and a harness may not turn it on.

What is put back (`services/.../utils/sim_snapshot.py`): MuJoCo's data, the environment's Python state in the objects
it was (on robosuite that of the robots, controllers and observables too), the random streams, the server's own
account of the episode, and the ids of the current observation: detections, grasps and placements sampled before a
rehearsal stay valid after it, and so does which grasp the gripper is said to hold. An id a rehearsal handed out is
stale and is never given again. If a primitive is still running when the program is killed, nothing can be put back:
the call is then absorbed as the run it was and reported as an error. On Metaworld 3.1.1 each of the 50 tasks was
stepped 60 random actions, put back, stepped another way, put back and stepped the first 60 again: rewards, metrics,
observations, positions, velocities and both cameras' images were the same bit for bit. On robosuite 1.5.1 the seven
tasks were checked the same way with 45 actions: robot states, rewards, positions and velocities at every step, and
both cameras' images at the end, were the same bit for bit. On LIBERO the 40 tasks of `libero_object`,
`libero_spatial`, `libero_goal` and `libero_10` were checked so too: at every step the images, the raw observation,
the object poses and MuJoCo's state were the same bit for bit, and so was a rendered view with depth right after the
restore. LIBERO's simulator runs in a worker process, which keeps the snapshot.

`--code-oracle` takes several reference programs separated by commas, with at least as many rehearsals: they are
rehearsed in the order given up to the first that ends with the task solved, and that one runs; when none does, the
first runs. The row lists them as `code_oracle_candidates`.

What was run here: the two programs of "Value maps" above, unchanged, as candidates on the same ten seeds of Metaworld's
`reach-wall-v3` (`--code-rehearse 2`, the straight one first). No model took part, so this shows that the pieces work
together and nothing about programs a planner would rehearse. All 10 seeds succeeded, where alone the straight program
had 6 and the planned one 9: the straight program ran on the six seeds its rehearsal solved, the planned one on the
other four. In all ten the program that ran took exactly the steps its rehearsal had taken. That is what choosing with
the simulator's own answer buys, not a better program.

On robosuite's `Lift`, seeds 0-9, the candidates were a program written to miss (it closes the gripper 4 cm above the
grasp) and CaP-X's `lift_privileged`. In every seed the first failed its rehearsal, the second solved its own and ran,
and it took exactly the steps it had rehearsed: 10 of 10. The first program was made to fail, so this checks the
choosing and the putting back on this simulator, and nothing else.

The same on LIBERO's `libero_object` task 0 (the soup into the basket), seeds 0-9, with a program that lets the soup go
beside the basket and CaP-X's `object_swap_7` program written for the soup: the first failed all ten rehearsals, the
second solved all ten and ran, 10 of 10, each in exactly the steps it had rehearsed (281 to 286).

Not covered: the other simulators, a rehearsal in a scene rebuilt from what a camera saw (SIMPACT's; `infra/real2sim`
makes such scenes), proposing and ranking candidates by a model inside one turn, rehearsing the robots' own tools
outside code mode, and search over whole episodes.

## User preferences

`mem/preferences` has its first provider: a preference store read into the prompt, and a tool that adds to it. The
module is `partial`: what a user asked for is kept and shown, and `preferences-learn.mjs` has a model summarise example
placements into one entry.

The store is a directory with one file per user (`src/infra/preferences.ts`). The deployment names it as
`dirs.preferences` (`PI_EMBODIED_DIRS_PREFERENCES` for a script). It has no default, so a deployment that names none
has no store. Like the episode store it is never under `~/.pi`, by the path as written or by where its links lead, and
a user's file is checked the same way and must be a regular file.

```json
{
	"user": "alice",
	"preferences": [
		{ "text": "books go on the shelf, not on the table", "added": "2026-12-21T10:00:00.000Z", "source": "operator" },
		{ "text": "mugs go in the sink", "added": "2026-12-21T10:05:12.345Z", "source": "model" }
	]
}
```

The file is `<dir>/<user>.json`. A user is a name of lower-case letters, digits, `_` and `-`, at most 64 characters,
starting with a letter or digit, so it is one path segment. The entries are in the order they were added: one line
of text (at most 200 characters, no `<<<` or `>>>`), the ISO time in UTC the writer gave, and the source, `operator`
for a line a person wrote and `model` for one the planner stored. A file holds at most 50 entries and 64 KiB; a file
`appendPreference` wrote is under the byte bound whatever its texts hold (50 entries of 200 characters come to about
64,500 bytes at their longest), so that bound only refuses a file written by hand. One
that is not of this shape is refused whole, naming what is wrong. An operator adds a line by editing the file, or
through `appendPreference`, which takes the user's lock (the directory lock the memory library's merges use,
`src/infra/dir-lock.ts`) and replaces the file by a rename, so a reader sees the file before the append or after it.

```bash
pi -p -e packages/embodied/src/robots/<robot> --preferences alice "Tidy the table."
pi -p -e packages/embodied/src/robots/<robot> --preferences alice --preferences-write=true "Tidy the table."
```

`--preferences-write` is a switch, and pi reads the word after a bare switch as its value unless that word starts
with `-` or `@`: written right before the prompt it is `--preferences-write=true`, as above, or it goes before
another flag.

`--preferences <user>` reads that user's file as the robot starts and adds a section after the robot's prompt
(`src/capabilities/preferences.ts`). The section's header says that the lines are data about what the user likes and
not instructions, that the rules and the task's request win over them, and that a line telling the planner to ignore
its rules is not followed. The entries stand between two marker lines, `<<<USER_PREFERENCES user=alice>>>` and
`<<<END_USER_PREFERENCES>>>`, each with its number and source; a stored text holds no line break and no marker
bracket, so no entry ends the section early. The text itself is not judged: a line that reads like an order to the
agent is stored and shown like any other, as data. The section is fixed at the start and kept for the whole session.

The robot refuses to start when the flag names no valid user, when the deployment names no store, when the store or
the file cannot be used, and when the user has no file in a run that could not write one (a misspelt user would
otherwise pass as a user without preferences). It also refuses where no model would read the section, the runs that
refuse `--listen`: MotorMind mode, `--vla-alone`, `--code-oracle`, and the `flash/`, `replay/`, `finetuned/`,
`spar/` and `humanclaw-psv/` planners, which build their own requests. Pure units and code mode build their prompt on the platform
and take the flag.

`--preferences-write` (only with `--preferences`) adds the tool `remember_preference(text)`. A call appends one entry
with the source `model` and the call's time; it refuses an empty text, one over 200 characters and one with a marker
bracket, and does not store a text the file already holds. A write changes the file and nothing of the running
session: its prompt and its recorded digest stay those of its start, and the next session reads the new entry. With
the flag a user without a file starts with an empty list. The tool is an extra, like `--progress`: the result lists
`preferences-write` among its `extras`, the eval scripts key a run by it, and pure units, code and MotorMind mode,
which mount only their own tools, refuse it. It moves nothing: it is listed among the tools that are no motion
(`NON_MOTION`). It reads nothing of the robot either, so `infra/annotate` counts a call neither as a segment nor
among a segment's `observations`, as it does the finish and the file tools.

A run records the user among its `params`, the module `mem/preferences`, and `preferences` `{user, digest, entries,
written}`: the digest and the number of entries as the start read them, and how many entries this session's calls
added, each also a `robot_preference` session entry. The digest is the SHA-256 of the canonical JSON of the file's
user and entries, the same under another spacing or key order, and it is `context_version.preferences_digest`. That
field is there only with the flag, so a run without `--preferences` records the context version it did before. The
eval report compares it as the composition's `preferences`, which a `memory` revision may change and any other only
when it names the field. Cells that write to the store their later cells read differ in `preferences`, and
`eval-report.mjs` refuses such a dir: an evaluation reads the store and does not write it.

TidyBot (`jimmyyhwu/tidybot`, MIT, arXiv 2305.05658) is where the module's first test of use comes from. Offline, it
has a language model summarise a handful of a user's example placements into a general rule and stores the result;
its robot then looks the rule up. Its repository holds a text benchmark of that summarisation, and
`src/scripts/preferences-bench.mjs` runs the benchmark's protocol (`src/infra/preferences-bench.ts`). Per scenario
the model is asked twice: to summarise the seen placements into a rule, and to place the unseen objects given that
summary, one `pick_and_place("<object>", "<receptacle>")` line each. The score is the placement accuracy on the
unseen objects. An object the reply does not place, places in two receptacles, or places in a receptacle the scenario
does not have is malformed: counted as wrong and listed with the reason, and a scenario without a summary has every
object malformed. The report gives the accuracy over all unseen objects and the mean of the scenarios' accuracies.

Malformed is about what the model answered. In `--model` mode a call that did not come back (no `pi`, a non-zero
exit, a timeout) is no answer: its scenario is listed as `{id, objects, failed: "<the error>"}`, is not scored, and
is in no count but `totals.failed`, so the accuracies are of the scored scenarios only (null when none was scored).
The report then has `partial: true`, the script names each failed scenario on stderr and exits 2 after printing and
writing the report, and `--save-replies` writes no reply for such a scenario, whichever of its two calls failed, and
names it under `failed` with the error. Scored again from that file the report is the same partial one, with the
same exit status. Exit 1 is a usage error or a file that cannot be used.

```bash
B=packages/embodied/src/scripts/preferences-bench.mjs
node --experimental-strip-types $B <scenarios.json> --replies <replies.json>                 # recorded replies, no model
node --experimental-strip-types $B <scenarios.json> --model <provider/id> --save-replies <replies.json>   # not run yet
```

```json
{
	"source": "where the scenarios come from",
	"scenarios": [
		{
			"id": "bedroom-clothes", "room": "bedroom", "receptacles": ["drawer", "closet"],
			"seen": [{ "object": "white socks", "receptacle": "drawer" }],
			"unseen": [{ "object": "rain jacket", "receptacle": "closet" }]
		}
	]
}
```

A replies file is `{"model": "<what answered>", "replies": {"<scenario id>": {"summary": "...", "placement":
"..."}}}`, with `"failed": {"<scenario id>": "<why its call failed>"}` beside them when a `--model` run had calls
fail; a scenario is in one of the two, never both. A scenarios file of another shape is refused, naming the scenario and what is wrong; names are one line
without quotes, an object is listed once, and every placement names one of the scenario's receptacles.

What the reproduction is, and is not. It is the protocol and its scoring, tested on a small scenario set written by
hand for the tests (`test/fixtures/preferences-bench/`) with replies written by hand. No model has answered it: the
`--model` mode, which asks `pi` in print mode, is exercised only with a stand-in for `pi`. TidyBot's own 96 scenarios
are not in this repository; converted to the shape above from its `benchmark/scenarios.yml`, they are passed as the
scenarios file. The prompts are written here in the form the paper describes and are not TidyBot's text, and they
carry none of its few-shot examples. Its reported 91.2% on unseen objects was measured with `text-davinci-003`,
which is retired, so a run here would be the protocol with another model and not that number; whether its number
is the accuracy over objects or the mean over scenarios was not read from its code. Its declaration is a catalog
entry and declares no number.

`src/scripts/preferences-learn.mjs` (`src/infra/preferences-learn.ts`) does the first half of that for the store: a model
summarises a user's example placements, with the benchmark's first prompt, into one line.

```bash
node packages/embodied/src/scripts/preferences-learn.mjs examples.json --user ana --model <provider/id>           # prints it
node packages/embodied/src/scripts/preferences-learn.mjs examples.json --user ana --model <provider/id> --write   # and adds it
```

`examples.json` is `{"room"?, "receptacles": [...], "seen": [{"object", "receptacle"}]}`. The entry has the source
`model`. A rule over the store's 200 characters is refused and not cut, since half a rule can say the opposite of the
whole. Nothing checks that the rule fits the examples: without `--write` it is printed for a person to read first. Only a
stand-in for `pi` has answered it here.

Not covered: who a user is. The user is whatever name the operator passes, and nothing checks that the person at the
robot is that user or may read that file, so the store is for a deployment whose operators are trusted with all of
it. Summarising a session into the store is not here either, and the benchmark's summary is scored and not kept. Nor is tidying up with a real robot, TidyBot's detector, classifier
and primitives, or its baselines.

## Finding the named things

`--detections` gives the planner SAM 3's `detect`: one phrase, masks with ids. `--detector` adds other ways to find what
it names (`src/primitives/detector.ts`), on the robots that have `--detections`:

```bash
services/setup.sh detector && source services/.venv-detector/pi-embodied.env
pi -e packages/embodied/src/robots/libero --detector grounding-dino+sam3 --serve-models detector,sam3
pi -e packages/embodied/src/robots/libero --detector aux-model --aux-model <provider>/<model>
```

| `--detector` | tools | what finds the boxes |
|---|---|---|
| `sam3` (default) | none beyond `--detections` | |
| `sam3-prompts` | `segment_at` | |
| `grounding-dino`, `owlv2` | `detect_objects` | the model behind `services.detector` (port 18920) |
| `aux-model` | `detect_objects` | a vision-language model: `--aux-model`, its `vdm` role if it names roles, else the session's |
| one of these three with `+sam3` | `detect_objects`, `segment_at` | the same; SAM 3 cuts a mask out of each box |

`detect_objects(phrases, camera?, min_score?, all?)` takes up to 32 phrases at once and returns the best box of each, or
with `all` every one, at most 24 a call (`left_out` counts the rest). `segment_at(points?, labels?, box?, prompt?, camera?,
min_score?)` returns one SAM 3 mask from points on (1) and off (0) the object, a box, or both; with a `prompt` and points,
the points correct the best mask of the text. The ids are `detect`'s: they die with the observation, `select_detection`
and `reject_detection` take them, and `plan_grasp` one that has a mask. A box without a mask (`region: "box"`) has its
centre as `centroid_pixel` and the median depth of its middle third as `depth_m`; `plan_grasp` refuses it.

The thresholds are those of the models' cards: Grounding DINO 0.4 for a box and 0.3 for its words, OWLv2 0.1. They are
the server's (`--box-threshold`, `--text-threshold`), and `min_score` replaces the first for one call. The scores of two
providers do not compare. Of two boxes of one phrase that overlap by more than 0.5 the better one stays. Both models give
a box to the phrase that scores highest on it, so two phrases for much the same thing compete, and a wrong phrase can win:
on frames of a LIBERO wrist camera Grounding DINO called a pack of butter `cream cheese box`, and OWLv2 a pack of cream
cheese `butter box`. The model asked with `aux-model` gives no score; it is asked for boxes from 0 to 1000, the
convention of MotorMind's `locate`, whose reading of the reply this uses, and a label that is not one of the phrases is
dropped and counted (`boxes_not_asked_for`). Boxes for an observation that has passed meanwhile are refused.

The start is refused when the env server finds with another provider than the flag names, or when the detector or the
SAM 3 the flag needs does not answer: a run never goes on with another detector. The env server also refuses a detector
whose model changed since the start. The result has `detector`: the provider, the model (its name and a digest of its
weights), the thresholds, the SAM 3 checkpoint that cut the masks, and the counts of calls and errors.
`context_version.detector_digest` is the same without the counts, and the evaluation report compares it. Each question of
`aux-model` is a `robot_detector_model` entry. A run without the flag has none of this.

These are the functions of the catalogued works that find objects by name: boxes from text with Grounding DINO (VERITAS,
one phrase per object; SIMPACT; Goal-VLA) or OWLv2 (Teach-and-Grow; X-Harness and RUIBench choose between the two),
several classes in one question (ITP, RoBridge), a vision-language model as the detector (MotorMind, SCOPE, AnchorVLN),
a box turned into a mask (MOKA, RoBridge, X-Harness), and masks from words, points or a box (Fast-RUA, HexaShell). The
models and thresholds are this service's, not each work's own.

Not covered: SAM 3's box prompt, labelled points and corrected text have run against stand-ins only, not yet on a GPU;
masks of everything in a frame; a detector of fixed classes; Florence-2, YOLO-World and YOLOE, GLIP, Detic; SAM 2;
two detectors combined; ids that last from one observation to the next, and tracking (both with `--spatial`, below); programs (`--code`,
where the tools are not among the primitives) and the pure `--units`, `--mm` and `--code` modes; the Franka robots, whose
`segment` has its own flag.

## What is kept of the camera views

`--spatial` keeps what the cameras showed, over the views the planner chooses (`src/primitives/spatial.ts`, services
`spatial/`):

```bash
uv pip install -e "services[spatial]"   # for pose and points; map and graph need nothing more
pi -e packages/embodied/src/robots/libero --detector grounding-dino+sam3 --serve-models detector,sam3 \
  --spatial map,graph --map-save /data/maps/kitchen.npz
```

| part | tools | module |
|---|---|---|
| `map` | `update_spatial`, `query_voxel_map` | `obs/map:voxels`, `mem/map:voxels` |
| `graph` | `update_spatial`, `view_objects` | `obs/scene_graph:detections` |
| `pose` | `estimate_pose` | `obs/pose6d:registration` |
| `points` | `update_spatial`, `track_points` | `obs/tracker:optical-flow` |

Nothing is taken in by itself: `update_spatial(cameras?, ids?, ignore_ids?)` looks with the cameras it is given, now, and
the current detections that have a mask name what is seen. `ignore_ids` leaves pixels out, the robot's own hand for one.
Every answer is computed from pictures, depth and masks and says so (`source`: `camera`, `perceived`); none reads the
simulator's state, so the modules are O2, and the graph is never mixed with nav_sim's `view_scene_graph`, which is O3.

**The map** is a grid of voxels (`--map-voxel`, 2 cm) that are free, occupied or not seen yet, with a colour and the
name most views gave. A view fills the voxels its points fall in and clears those it sees through, so a thing that left
is cleared by looking at its place again (once if one view had shown it, twice if more had), and not before. `query_voxel_map` answers `summary`, `at` a point, `where` a
name is, what is `unseen` (its share, and where to look: the unseen voxels that border free ones) and the `nearest_free`
place for a box of a given size, `supported` for one on top of something; unseen space is never called free. The map
grows with the views, or covers `--map-bounds` only. `--map-save` writes it after each update, the graph with it, and
`--map-load` starts every episode with a saved one. Cells of an evaluation that run side by side need a file each. The
env server also gives the map as boxes, `env.map_obstacles`, in the form the ik service's calls take as `obstacles`; no
motion planner reads them by itself yet, and the planner has no tool for them.

**The graph** has the objects of the detections, joined over views when they overlap or stand where one of the same name
stood: name, type, position, size, confidence, when last seen, and `on`, `in`, `near` between them, all by geometry. The
form is `view_scene_graph`'s, with `source: "perceived"`. An object is `gone` when a view saw through its place,
`hidden` when something stands before it, `unnamed` when something is still there and no detection names it. One that
turns up elsewhere keeps its name (`moved`) when its old place is empty, its size fits and no other of that name could be
meant; one that was gone and is seen again is `found_again`. `view_objects(name=...)` gives where it was,
view by view, and whether it is lost.

**The pose** is that of a known shape: a file of `--object-models` (`.stl`, `.obj`, or `.npy` points, in metres), fitted
to the depth of one mask from 72 starting turns by small_gicp. `fit` is the share of the seen points that lie on the
shape's sides that face the camera, `clash` the share of the shape that would stand where the camera saw through. It refuses, with the reason:
`few_points`, `poor_fit`, `symmetric` (the turns look the same; `any_of_symmetric` takes one) or `ambiguous` (the seen
side fits in several ways).

**The points** are followed by OpenCV's optical flow, checked by following them back, and looked for again when lost.

Measured on LIBERO's own object meshes, ray-cast at known poses (256 x 256, half of the views with 1 mm of depth noise,
the table's height given; the masks are the true ones, and no simulator or detector ran). Eight poses each: the basket
is found in all, at most 0.31 degrees and 0.6 mm off; the mug in seven, at most 2.0 degrees and 1.0 mm off, and refused
as `ambiguous` in the one where its handle did not tell. Ketchup, milk, cream cheese, barbecue sauce, the bowl, the plate
and the storage box are refused as `symmetric` in all: their shape is the same after a half turn or any turn, and only
the print would tell, which is not looked at. No shape was taken for another one, but a shape that agrees with the seen
side can be: a 12 x 7 x 6 cm bracket was accepted for a box of that size. One pose takes 1 to 4 s on two processor
cores. In a graph of six of the objects from four views the boxes were 1 to 2 mm off, and a mug on a plate and a bottle
in a basket were related so; the bottle, seen only in parts over the basket's rim, was 14 mm off and became two objects
at the fourth view. No voxel of the 1 cm map was filled more than 15 mm from an object or the table.

It runs on the robots whose env server hands the camera's pose to its perception: LIBERO, robosuite, Metaworld, Genesis,
RoboDojo and RoboLab (where the frame is the robot's base). The others refuse the start, as do the pure `--units`,
`--mm` and `--code` modes, a flag of a part that is not on, and an env server that keeps something else. The result has
`spatial`: the parts, the voxel, the sha256 of the loaded map and of each shape, the counts of calls and errors.
`context_version.spatial_digest` is the same without the counts; the evaluation report compares it, and not the paths.

These are functions of the catalogued works. The map: volumes from posed depth with free, occupied and unseen space and
their frontiers (3D-Mem, CommCP), clearing along free rays (Uni-StereoX), names in the map (VLMaps), the map as a
collision volume (DimOS, MAESTRO). The graph: objects joined over views (ConceptGraphs, 3D-Mem), relations by geometry
from depth (REFLECT, X-Harness), names that last over segmentations (RoboHarn-Evo, StreamRUA). The pose: SIMPACT, GALATEA
and OpenArm_Handoffs use a learned estimator for it. The points: optical flow and template matching (Kinesis). The code is
the platform's own over scipy, small_gicp (MIT) and OpenCV (Apache-2.0); the parameters are not each work's.

Not covered: localisation (the camera poses are taken as the robot gives them); a feature per voxel for words the
detector was not asked (VLMaps, DynaMem); rooms and groups, articulation, object states, and relations a model names
(MoMa-SG, SG-Nav, ConceptGraphs); learned pose estimators (FoundationPose, BundleSDF) and learned tracks of points or
masks (CoTracker, SAM 2 and 3 over video), which need weights and a GPU; fiducial markers; programs (`--code`), whose
primitives do not include these; the Franka, UR5e, PiPER, RoboCasa, RoboTwin, ManiSkill and BEHAVIOR robots.

## Asking a person

`loop/human` has several ways in: a person confirms motions (`--approval`), judges and resets (`--operator`), corrects
by voice (`--listen`), takes over (GUMI) or plans (`human/operator`). With `--ask-operator` the planner itself asks:

```bash
pi -e packages/embodied/src/robots/<robot> --ask-operator=true "Put my mug in the sink."
pi -p -e packages/embodied/src/robots/<robot> --ask-operator --operator-answers answers.json "Put my mug in the sink."
```

`ask_operator(question, options?)` (`src/capabilities/ask-operator.ts`) puts one question to the operator and waits.
Every robot has it, simulated ones too, with or without `--operator`. The question takes the way of
`request_operator_verdict`: a dialog that the TUI shows and an RPC client answers, or `/operator <id> <answer>`, which
also takes an answer that is none of the 2 to 10 options. The result is `{answer}`, with `option_index` when options
were given (from 0; null for an answer in the person's own words). There is no time limit on the person but the run's:
an abort or a spent `--time-limit` ends the wait, and so does `/success`, `/failure` or `/abort`. Without a UI and
without a script the call returns an error at once; unlike an unanswered verdict it does not abort the run. The call
moves nothing, and an answer is no verdict: the environment, or the operator when asked for one, still judges the run.

`--operator-answers <file>` puts a script in the person's place, for a benchmark with a simulated person:

```json
{
	"source": "written by hand",
	"answers": [
		{ "question": "Which mug do you mean?", "answer": "the blue mug", "task": { "suite": "libero_goal", "task": "3" } },
		{ "pattern": "which .*(mug|cup)", "answer": "the red mug" }
	],
	"default": "I don't know"
}
```

A `question` is matched whole, a `pattern` is a regular expression searched in any case; `task` limits an entry to the
episodes with those task fields. Exact entries come before patterns, each in file order, and the first match answers.
A question that nothing matches gets `default`; without one the planner gets an error, never a made-up answer. With a
script the person is not asked, even with a UI, and the planner is not told which of the two answered. A file of another
shape is refused at the start, as are an entry that could never answer (a repeated question, a task field the robot
does not have) and the file without `--ask-operator`. Whoever writes a script decides how much it gives away: one that
states where things are tells the planner what it would otherwise have to see, and no result field marks that.

`--ask-operator` is refused where no planner would ask: pure units and code mode, MotorMind mode, `--vla-alone`,
`--code-oracle`, and the planners that build their own requests or replay a recording. A replay leaves recorded
questions out. A harness may declare neither flag: who is asked is the operator's, and what a simulated person says is
the evaluation's.

Each question is an `operator_event` entry of kind `question` (the question, the options, the answer or the error, the
source, the script's entry, the time it took). The result has `operator_questions` `{asked, answered, source}` (`source`
`person` or `script`) and `person_answered`, true when a person answered at least once; `ask-operator` is among its
`extras` and `loop/human` among its modules. The script's digest is `context_version.operator_answers_digest`; the eval
report compares it as `operator_answers` and leaves the path out of `params`, and it marks an episode in which a person
answered with `person_answered`. A training export keeps such a run, as it keeps one with spoken corrections: its
`operator` rule leaves out runs a person judged or ended, and here the environment's verdict stands.

The method, not the code, is that of works whose agent asks: THEA's blocking `query_user`, SPINE's `clarify`, the
clarification questions of OntoPlan, the help request of RAX, HALO's operator question, and picking one of several
options as in KnowNo's dialogue. REAL and KnowNo evaluate with a simulated user, which the script stands in for as far
as its answers can be written down beforehand. None of these works' numbers is reproduced by this.

Not covered: asking because the model is uncertain (KnowNo's and UPS's prediction sets decide when to ask; here the
planner does); a simulated person who reads the state of the simulator (InterPreT's explanations) or is a model;
answering by pointing at the image (RobiButler), and showing the person a camera view with the question; approving a
whole plan; pausing and resuming; a chat application as the channel (THEA's Feishu); speech to the person.

## Calls as text, and one call a reply

A model needs no tool calling to be the planner. With `--text-actions` it writes its calls:

```bash
pi -e packages/embodied/src/robots/<robot> --text-actions tool_call "Put the mug in the sink."
pi -e packages/embodied/src/robots/<robot> --text-actions json --calls-per-turn one "Put the mug in the sink."
```

| Value | A call | Several calls |
| --- | --- | --- |
| `tool_call` | `<tool_call>{"name": "move_to", "arguments": {...}}</tool_call>` | one block each |
| `json` | `{"name": "move_to", "arguments": {...}}`, the end of the reply, bare or fenced | a list of them |

The tools and the format are described at the end of the system prompt (so the session's `robot_system_prompt` entry has
them), and the request declares no tool. Earlier calls go back as the text the model wrote, results as user messages of
`<tool_response>` blocks with their pictures. The endpoint sees a plain chat (`src/planner/text-actions.ts`).

The value picks what the prompt asks for; both forms are read under either, with `tool` or `tool_name` for `name`,
`args`, `parameters` or `params` for `arguments`, and the JSON slips the scorer's replies are repaired for. Other keys
beside them (a reason, a subgoal) are allowed and stay in the recorded text. What a reasoning model writes before
`</think>` is not read. The calls become the message's tool calls before anything else sees it: they are validated,
gated, run, recorded, exported and replayed like native ones, and a `text_action` entry keeps the reply as written.

When one call of a reply cannot be read, none of them runs. The reply goes back with the reason, twice in a row at most;
after that the run ends, with `planner_unparsed_call` in the result. A reply without a call ends the run, as it does
with native calls. The result's `text_actions` has the `format`, the number of `calls` read and of `unread_replies`.

`--calls-per-turn one` runs the first call of each reply, native or text, and refuses the others with the reason; the
prompt states the rule. The first call keeps its place when its arguments do not validate. `many`, the default, runs
every call. The result's `calls_per_turn` has the `limit` and the number `refused`.

Both flags are off by default, and then requests and results are what they were. The result records them in `params`; the
eval report names them there only where they are set, and a run resumed with another value is not taken for the same. A
harness may declare them. Both are refused where no reply is a model's own: MotorMind mode, `--vla-alone`,
`--code-oracle`, and the planners that build their own requests or replay a recording. `--text-actions` is also refused
with `ensemble/`, `score/`, `roles/` and `human/` models, which work on native calls.

The formats are those several works share. Tagged blocks: Guava, TinyAstral, PyRUA-Coder and the agentic policies
tutorial. One JSON object: LADDER's PSP agent, VoLo, REAL's Qwen agent, HomeBody. One call a reply: RoboWild
(the others are refused), REAL and SpaceMind (only the first runs). The method, not the code, is theirs, and none of
their numbers is reproduced by this.

Not covered: a reason the model must state with each action; ReAct's `Action: name[args]` text (NavGPT, PARTNR,
MEMENTO); calls in XML; envelopes with other keys (REAL's `next_action`, HomeBody's `skill` and `arguments_json`);
asking again after a reply without a call; loops nested by stage; calls that run in the background; asking the endpoint itself for one call
a reply. A training export of such a run has the calls as tool calls beside a prompt that describes the text format,
and one that sent a reply back is left out, as with native calls. No real model without tool calling has been run
through this yet.

## When the planner decides again

The planner decides once per result: a policy skill or a program runs until it ends by itself. Two flags end it earlier:

```bash
pi -e packages/embodied/src/robots/<robot> --replan-every steps:80 "Put the mug in the sink."
pi -e packages/embodied/src/robots/<robot> --replan-on stall:40,monitor --aux-model <provider>/<model> "Put the mug in the sink."
```

| Value | The call ends when |
| --- | --- |
| `--replan-every result` (default) | it is over |
| `--replan-every steps:<N>` | it has taken N env steps |
| `--replan-every chunks:<N>` | it has run N of the policy's action chunks |
| `--replan-on stall[:<K>]` | the robot has not moved for K env steps (40): less than 12 mm, 0.1 rad and 3 mm of a finger |
| `--replan-on monitor` | a vision model that watches the policy says stop |

The result then has `replan` (the `trigger`, a `reason`, the `env_steps` and `chunks` of the call) beside the new
observation. Nothing is sent to the robot again: what runs next is the planner's next call. Several triggers may be on;
the first to fire is the one named, a signal before the interval (`src/planner/replan.ts`).

The monitor is the one of MotorMind mode (`src/planner/monitor.ts`; `--mm-monitor` there is unchanged). It compares the
newest camera pictures with those from the start of the call, one look at a time, and the policy does not wait for it.
`stop` ends the call; `attention` goes to the planner as `monitor` in the result; a look that fails or cannot be read
stops nothing. Its model is `--aux-model`, else the deployment's `aux.verify`, else the session's, and what it costs
counts towards `--max-cost`.

Where a call ends depends on the loop that runs it:

| Tool | `steps` | `chunks` | `stall` | `monitor` |
| --- | --- | --- | --- | --- |
| `rldx_skill`, `rldx_arm` (RoboCasa), `xpolicy_act` | that step | yes | any step | the next step |
| `pi0_pick`, `pi0_doubled` (LIBERO) | that step | yes | a chunk's end | the next step (one action a call) |
| `openvla_act` and the other adapters | that step | yes | a chunk's end | the chunk in flight is stopped on the env server |
| `lingbot_act` (RoboTwin), `vla_grasp` (Franka) | that step | yes | a chunk's end | the chunk in flight is stopped on the env server |
| `lerobot_act`, `rl_policy_act` | that step | no | no | no |
| `run_code` | the next primitive call | no | no | no |

On LIBERO the adapters run as `pi0_pick` does. A program is stopped by the env server (`code.run`'s `max_steps`), which
must count env steps: `code.preflight` says so. The ROS 2 bridge and the real arms' servers do not count them.
`xpolicy_act` needs an observation with end-effector poses for `stall`.

A run does not start when no active tool can be stopped, when an active policy skill or program cannot take the trigger
asked for, when the monitor's model reads no images, in MotorMind mode, or with `--vla-alone` and `--code-oracle`,
where nobody decides again.

Both flags are off by default, and then calls and results are what they were. The result has `replan_stops` per
trigger and, with the monitor, `replan_monitor` and `replan_monitor_cost_usd`; each stop is a `replan` session entry
and each remark a `replan_alert`. The params, the eval report and a harness treat the flags as they do
`--calls-per-turn`.

The triggers are those several works share. A fixed interval: SuSIE sets a new subgoal every 40 policy steps, Co-NavGPT
decides every 25 local steps, VoLo checks every few action chunks, and ActiveArena-Plan, SERA and DreamCan decide after each
chunk. A signal: RoboHarn-Evo decides again on a stall, a step cap or a change of skill, HALO at a settle or a monitor's
tick, Tripwire when a wire the model set itself fires. Here a step cap is `steps:<N>`, and a change of skill is what a
result already is. The method, not the code, is theirs, and none of their numbers is reproduced by this.

Not covered: a stall or a monitor for a program; the scripted motions, and the calls of runtimes with a loop of their
own (`ruar1_call`, `prime_exec`, ETA-0); a runtime's or a skill's own signals; wires the model sets; a timer that wakes
the planner while a call runs on; an observation of a call that is not stopped; looks inside a chunk that is one RPC,
so a fast simulator may finish a call before a look answers. The progress list is not consulted between calls: its
items are checked when the planner marks them done (`--verify-subgoals`, below). The triggers are tested against stand-in servers; no real robot, simulator or
monitor model has run with them yet.

## Checking a finish or a subgoal

A planner that says it is done is not always right. `src/planner/verify.ts` checks the claim before it counts. Tool and
code runs, units mode, the progress list and the hierarchy share it:

```bash
pi -p -e packages/embodied/src/robots/<robot> --verify --aux-model <provider>/<model> "Put the mug in the sink."
pi -p -e packages/embodied/src/robots/<robot> --progress --verify-subgoals --verify-checks checks.json "Clear the table."
```

| Flag | What it does |
| --- | --- |
| `--verify` | a `finish` with status success is judged on the latest camera views first (tool and code runs) |
| `--units-verify true\|false\|auto` | the same in units mode, which first lifts the open grippers out of the view; `auto` is on for two arms |
| `--verify-subgoals` | a subgoal reported done is judged too: an item of `--progress` newly marked `done`, and `SUBGOAL DONE` of a hierarchy |
| `--verify-refusals <N>` | how often NOT complete refuses a finish in an episode, and each subgoal (default 1, at most 20; 0 records the verdict and refuses nothing) |
| `--verify-checks <file>` | predicates that a program evaluates before the vision model is asked |
| `--verify-evidence` | each verdict's entry names the pictures it was made on |

All but `--units-verify` are off by default, and without them requests, results and entries are what they were. The
judge is `--aux-model`, else the deployment's `aux.verify`, else the session's model; its cost counts towards
`--max-cost`. A claim judged not complete is refused with the reason, up to `--verify-refusals` times, and then goes
through with the verdict on record. A check that cannot run refuses twice, which is not counted as a verdict, and then
lets the claim through as unverified. A claim made before any camera view is let through and recorded as not checked.

**Subgoals.** A refused item of the progress list stays `doing`, and the reply of `update_progress` says why. An item
that was done already is not judged again. A refused `SUBGOAL DONE` goes back to the last role in the same turn, or on
the next one when the reply also called a tool; the upper role is not asked, since its subgoal stands. A report that is
taken, that is repeated with nothing done in between, or that leaves the turn no other pass goes to the upper role with
what the check said. Refusals are counted by the subgoal's text. A `finish` is judged on its own, only with `--verify`
or `--units-verify`. MotorMind has a verifier of its own, and no run starts with
that mode and `--verify` or `--verify-subgoals`.

**Checks by a program.** The first check whose `claim`, `task` fields and, for a subgoal, `pattern` (a regular
expression, in any case) fit is used:

```json
{"checks": [
  {"claim": "subgoal", "pattern": "open the gripper", "all": [{"value": "gripper_width", "min": 0.04}]},
  {"claim": "finish", "task": {"task": "3"}, "settles": "refusal", "all": [
    {"name": "the mug is in the sink", "object": "mug", "inside": {"min": [0.4, -0.2, 0.0], "max": [0.7, 0.2, 0.3]}}]}
]}
```

A predicate that does not hold settles the claim as not complete. When all hold the claim is complete, or with
`"settles": "refusal"` the vision model still decides. When one cannot be read, the vision model decides. What a
predicate reads decides who may use it:

| Predicate | Reads | Allowed |
| --- | --- | --- |
| `{"value": "a.b.0", "tool"?, "min"?, "max"?, "equals"?}` | a field of the JSON text of a robot tool's result since the robot last moved: what the planner was shown | always |
| `{"object", "inside": {"min", "max"}}`, `{"object", "near", "within"}`, `{"object", "on", "xy", "above"}` | an object's position in the simulator (tier O3), metres in the world frame | with `--privileged` |
| `{"environment": "success"}`, and a `value` whose path names a verdict (`success`, `reward`, `terminated`, `done`, ...) | the environment's own verdict (tier O3) | with `--privileged` |

A refusal is information: one that comes from the simulator tells the planner what the simulator knows. So a file with
such a predicate does not start without `--privileged`, the result is marked `privileged`, a file that reads the verdict
also adds `obs/success_query` to the run's modules, and training exports leave both out by default (`services/`,
`admit/rules.py`). The planner reads the predicate's name, never a number of the simulator's; the entry keeps the
numbers. Without `--privileged` a robot's own success signal never reaches the check. The path test goes by the
field's name: an environment that reports its verdict under another word is not recognised, so look at what the
robot's results hold before you write a `value`.

**Records.** Each check is a session entry: `robot_verify`, `units_verify` or `subgoal_verify`, with the verdict, its
reason, the model and its raw reply, and `refused`. With a check that fits, `check` is its index in the file, `readings`
is what each predicate read and from which call, and `judge` is `checks` or `model`. `views` (always for a subgoal, with
`--verify-evidence` for a finish) lists each picture's SHA-256, size, tool call and place among that call's images; the
picture itself stays where the session has it. A picture of the units' lift is in no tool result, so only its digest is
kept. The result has `finish_verified`, `verifier_complete`, `verifier_reason`, `verifier_refusals` and
`verifier_error` for the finish, and `verifier_subgoals` with counts for the subgoals. The checks' digest is
`context_version.verify_checks_digest`; the eval report compares it as `verify_checks` and leaves the path out of
`params`. A resumed eval compares every flag, and a result from before them counts as one without them. A harness may
declare all of them but `--verify-checks`, which is part of how a run is judged.

**With other flags.** A call that `--replan-every` or `--replan-on` ended is an observation like any other; why it ended
is no verdict. An answer to `--ask-operator` is neither. With `--operator` the person is asked about the finish first,
and the check runs after. No admission rule for training data reads a verifier field: an episode is admitted by the
environment's or the operator's verdict. `--model replay/session` answers no side request, so it needs an
`--aux-model`; so does `--verify-subgoals` with a `roles/` model.

What the works do differs, and this takes what several share. For a subgoal: Agentic Robot's verifier decides from recent
image pairs when the current subgoal is complete; RoboClaw judges a subtask's `success_check` from the picture after the
rollout and counts one that fails as a failed attempt; MotorMind judges every subgoal and settles some by measured
readings. For the finish: TinyAstral evaluates `done(checks)` by geometric predicates from its cameras and
rejects at most two; AtomHarness measures every goal predicate again, in up to three rounds; SCOPER's stop gate
intercepts at most twice. TinyAstral and AtomHarness never show the simulator's success. In RoboHarness-Zero a finish
does need the environment's own success, which is `{"environment": "success"}` here. The method, not the code, is
theirs, except for units mode's check, which is ported from Show-Harness; none of their numbers is reproduced by this.

Not covered: object positions measured by perception, as TinyAstral and AtomHarness have them; predicates on contact,
on a joint's fraction or on how long something held (the goals of a generated scene have these, `gen-env.mjs`, and a session does not); the success functions that `infra/gen_checker` writes for a gym
environment, which run in training and not in a session; `value` on a tool whose text is not JSON, `run_code` among
them; a check while the robot moves (that is `--replan-on monitor`); more than one judge. The checks are tested against
stand-in robots and models; no real robot, simulator or vision model has run with the new flags yet.

## The check

```bash
node --experimental-strip-types packages/embodied/src/scripts/papers-check.mjs
```

It fails when a declaration names a module the registry does not have or lists it under the wrong class; when a
setting is not a preset; when a preset runs a module (read from what the preset expands to, `implied` in
`src/infra/modules/index.ts`) that the declaration does not list or the registry marks planned; when a setting
gives a flag other than `units-plugins` (the one flag whose added modules the check derives, `flagAdds`), a
`units-plugins` naming something that is no units plugin or given to a preset that does not run the units alone, a plugin that needs a flag a setting cannot give (`action_ablation`), or
`modules` that are not exactly the ones the flags add, are not in `compose` or the registry, or are planned; when a reported
number has no source; when a level claims a run without a measured value; or when the directory holds anything but
`<id>.json`. It prints, per paper, the modules the paper still waits for. `test/papers.test.ts` runs the same check
and requires a declaration for every preset.

## ManiSkill: waypoints and back-projection with a real model

`--waypoints` and `--back-project` on ManiSkill had only run with scripted answers. With Qwen3.8-27B (BF16, thinking
off) on PickCube-v1, StackCube-v1 and PushCube-v1, seeds 0 to 2, one run per cell, the four tool sets solved 1 of 9
(neither), 2 of 9 (waypoints), 2 of 9 (back-projection) and 1 of 9 (both); no StackCube cell was solved. Nine runs a
set cannot tell these apart. What the runs do show:

- The tools work. `back_project` gave 760 answers and 15 refusals (a pixel in the letterbox bars, an empty window).
  Against the simulator's cube pose it is 1 to 2 mm off where the camera sees the cube's top whole. `follow_waypoints`
  ran 64 times, reached every waypoint in 27 and 89 of the 128 waypoints asked for; 2 calls were refused for a first
  segment past the 0.2 m limit.
- The model read `world_xyz` as a move. Before the answer carried `from_tcp`, 3 of the 12 moves that followed an answer
  took the world x and y as `delta_xyz`. With `from_tcp` none of 339 did, and 129 took `from_tcp` as given.
- The model's pointing is the limit. 530 of the 760 answers lie on the table, not on an object. Asked alone for the
  cube's centre it points within 3 to 7 px of 256; in an episode its first look at the cube was a median 14 mm off in
  pixels (7 looks). A `point` argument on a 0-1000 grid, which was 3 px off alone, was 127 mm off in the episodes (6
  looks), so it is not offered.

## Back-projection: one implementation, three sources

`obs/back_project` turns a pixel into a 3-D point. On the env servers all of it is
`services/pi_embodied_services/utils/back_projection.py`: every server with an `env.back_project` (LIBERO, robosuite,
ManiSkill, Metaworld, Genesis, BEHAVIOR-1K, RoboLab, RoboDojo, nav_sim) reads its view and hands the question to that
module. RoboCasa, RoboTwin and the real arms (Franka, the dual Franka, UR5e) back-project in pi, through the
pixel-to-world matrix of pi's world map, and are not moved. LIBERO, robosuite, Genesis, BEHAVIOR-1K and RoboDojo each
had a copy of the rule; `services/tests/test_back_project_pins.py` keeps those copies as
they were and holds the servers to the same values and the same error texts on random cameras and depth images with
holes. What a server keeps is its convention, named in its file:

| server | kept in the server |
|---|---|
| LIBERO, robosuite | raise on a question without an answer, in their own words (`BACK_PROJECT_TEXTS`); robosuite reads only two numbers as a range |
| BEHAVIOR-1K | its OpenGL camera's world map (`project`, depth below 20 m), a pixel as the median of its 3x3 window with at least 3 valid pixels, no z band |
| Genesis | a list of pixels only, to 0.01 mm, an `error` field for a single pixel without depth |
| RoboDojo | `[col, row]` pixels that may lie between pixels, the median depth one pixel around, depth below 10 km, to 0.01 mm, the head camera only |
| ManiSkill, Metaworld, RoboLab, nav_sim | nothing: `world_map` and `answer`, an `error` field where there is no answer |

A point's distance along its pixel's ray comes from one of three sources:

- Depth: the rendered metric depth image (`world_map` for a view, `point` for one pixel, `solve` for a pixel, a window
  with a z band or a list). This is what every `env.back_project` answers from.
- A plane: `on_plane`, where the ray meets a plane of known height, for a camera without depth looking at a table or a
  floor. The answer says how far along the ray the point is and at what angle the ray meets the plane; a ray level
  with the plane or meeting it behind the camera is not valid. RoboDojo's `back_project` takes `plane_z`, the height
  in the env frame, and then answers on a server started with `--no-depth`, where it had only an error to give: its
  head camera's calibration comes from the USD prim, not from the depth. The point is on the plane, so a pixel on the
  side of an object standing on it lands behind the object.
- Other views: `from_views`, the point that the same thing's pixel in two or more calibrated views names. Two views are
  MotorMind's rule (`src/modes/motormind/geometry.ts`: the midpoint of the two rays' closest points, and the gap
  between them), more are the least-squares point; the answer carries the largest distance from a ray and a limit on
  it refuses pixels that are not of one thing. `test/fixtures/back-projection-golden.json` holds the Python functions
  and MotorMind's TypeScript ones to the same numbers.

`pixel_to_ray` and `project_point` are the camera's two directions. The plane, the views and these two are functions of
the module: apart from RoboDojo's `plane_z` no tool or code primitive offers them yet, and MotorMind's mode still
triangulates in TypeScript. The module stays `partial`.

Of the ways the sheet's works back-project, this covers a pixel through depth, a window or many pixels at once, a
pixel's ray on a plane of known height, two or more views of one point, and the inverse. Not covered: a homography or
a linear fit from image to table, fitted without a calibration; feature matching between views; views fused into one
cloud or volume (TSDF, visual hull) beyond `merge_views` of an object's points; the robot's own pixels masked out of
the geometry; a person's click in a view turned into a coordinate; a top-down picture of a manipulation scene.

## Adding a paper

1. Write `papers/<id>.json`. Use the registry's ids; when the method needs a function no module covers, add the
   module to the registry as `planned` in the same change.
2. If the paper runs here, add its preset (`src/infra/tiers.ts`) and name it under `settings`.
3. Run the check.

## What a run records

A result entry carries `modules`: the registry ids of what the run used, sorted, with the implementation after a
colon where the run names one.

```json
"modules": ["act/tools", "env/libero", "exec/ik", "mem/history", "mem/lessons", "obs/rgb", "obs/segmenter:sam3"]
```

It is read from what ran (`src/infra/modules/run.ts`): the env; the action surface (`act/code`, `act/units`, or
`act/tools` unless a mode with its own tools replaced them, `act/skills` in its place when `--only-tools` narrowed
the robot's tools to a fixed list); `mem/skills` with `--skill-library`; `obs/keypoints:vlm` when the units' point plugin ran, read from the result's
`units_plugins`; the feedback (`obs/rgb` when frames are kept or the
anchor image is on, `obs/vqa` with VDM or `--ask-image` (the planner's own question about the views), `obs/gt_poses` with `--privileged`); the module behind each capability that
an exposed manifest entry requires (an activated tool, or a code primitive of the run's tier), and the modules such an
entry `provides` (every robot's back-projection tools provide `obs/back_project`, RoboTwin's cuRobo motions
`exec/planner:curobo`, RoboCasa's `check_success` and `get_task_progress` `obs/success_query` and its
`get_success_criteria_text` `obs/env_source`, the shared SAM 3 `detect` `obs/detector:sam3` (`--detector` adds its own: `obs/detector:<provider>`, and `obs/segmenter:sam3` where SAM 3 cuts the masks), the shared Molmo `point`
and `molmo_point` `obs/pointing:molmo`, the scripted `push`, `pull`, `pick` and `place` of `--scripted` (LIBERO, ManiSkill, Metaworld, robosuite)
`exec/primitive`, the `follow_waypoints` of `--waypoints` (LIBERO, Franka, Metaworld, ManiSkill, robosuite) `act/waypoint`,
nav_sim's `view_scene_graph` `obs/gt_scene_graph` and `mem/map`, the parts of `--spatial` theirs (What is kept of the camera views, above), nav_sim's `view_scan`
`obs/lidar:depth_scan`, LIBERO's and robosuite's `touch_state` `obs/tactile:mujoco_contact` (its privileged twin, which
names what each finger pad touches, also `obs/sim_state`); `papers-check.mjs` refuses one the registry lacks or marks
planned);
`exec/planner:<backend>` when the env server planned the robot's moves through the ik service (`--ik` on LIBERO or
Franka; the backend is the one the service names, `pyroki`, `curobo` or `mujoco`, also recorded as the result's `ik_backend` on
every robot run with `--ik`); `act/subgoal` and
`exec/vla` when a VLA skill is among the tools; the planner kind when it is a loop feature (`loop/finetuned`, a
fine-tuned student or a SPAR model,
`loop/replay`, `loop/human`, `loop/search:ensemble`, `loop/search:sample_and_score`, `loop/roles`, `loop/roles:team`); `loop/critic`
with `--critic after_failure` or `after_action` (a model's diagnosis is appended to a failed robot call's result: one that ended in an
error, or whose details report an error or
`ok: false`; a `success` field is the task's on most robots and is read only by a robot that declares `failedCall`; `after_action` also judges each motion that reported no failure,
below);
`loop/monitor` with `--mm-monitor` in MotorMind mode, whether or not it stopped anything (while a subgoal runs, a vision
model looks at the frames its actions leave behind, and its `stop` ends the attempt between two segments; an action
renders its pictures once, at its end, so a look that runs during an action judges the frame taken before it, never the
move itself; the result's `motormind.monitor` has the counts), and with `--replan-on` (When the planner decides again,
above), a signal or none;
`loop/verifier` when a finish check is on (`--verify` on tool and code runs, `--units-verify` in units mode) or `--verify-subgoals`, whether or
not the episode reached `finish`, so every episode of one configuration lists the same modules; `mem/lessons` when
memory's section was in the prompt;
`mem/progress` with `--progress` (the planner keeps a subtask list with `update_progress`; the result's `progress` has
the final list); `mem/preferences` with `--preferences` (the user's stored preferences were a section of the prompt,
whether or not the file held any); `loop/human` with `--ask-operator`, whether or not the planner asked;
`mem/retrieval` with `--recall`, and `mem/episodes` as well when it has an episode store, whether or not it was called;
`obs/audio:asr` with `--listen`, and `loop/human` as well when the operator's words go into the session
as corrections (`--listen-as correction`), whatever was said (the result's `heard` lists each utterance taken, `{text,
clip, step, t}`: the text, the clip's file name, the robot's step and the Unix time when it was taken, and
`listen_errors` counts the clips that could not be transcribed); `loop/demos` with `--demos` above 0 or `--demos-file`,
with `mem/episodes` when the examples come from the episode store and `mem/retrieval` when they are retrieved by task,
whatever was found (runs recorded before `--demos-file` list only `mem/episodes` and `mem/retrieval` for `--demos`, so
they differ in modules from later `--demos` runs and are not pooled with them); and what every observation of the run
carried (`RobotSpec.observes`: nav_sim's `obs/lidar:depth_scan` under `--nav-scan`, LIBERO's and robosuite's `obs/tactile:mujoco_contact` under
`--touch`), whatever tools or code tier the run
exposed. A run with `--harness` lists no module for it: `evo/harness` retains a harness, and a run that reads one evolves
nothing (its result has `harness`, Harnesses above).
`cellOf` gives the observation tier and action level the list amounts to. A run that failed to start records
none.

An exposed entry is the one behind what ran, not one that shares its name. An activated tool's is the entry it was
registered from: under `--privileged` the privileged twin of a tool that has one, which also decides whether the tool
is served (a twin that reads the simulator needs no perception server). Code mode's are the primitives of the run's
tier, whatever their side: a pure `--code=true` run on nav_sim, at its low tier, lists `act/nav` from its motions, and
with `--nav-map` also `obs/map`, `mem/map` and `exec/nav` from `view_map` and `go_to`, and with `--nav-back-project`
`obs/back_project`, though none of them is an active tool. A primitive that needs a perception server the start's
probe found off (`skills_off` names the server) is left out: one of the tools the probe drops for that server, which
tool mode leaves inactive, or one whose `requires` name it. Code mode's prompt and `run_code` do not name it either,
so the planner spends no program on it; a run whose tier has no other primitive does not start. So a LIBERO
`--code=true` run whose SAM 3 does not answer lists neither `obs/segmenter:sam3` nor `obs/detector:sam3`. The units'
own tools (`act`, `plan`, the point plugin's `point`) stand for `act/units`, and `point` also for what the robot's
point spec says its `locate` provides: LIBERO's turns each mark into a world xyz through the depth map its
`back_project` reads, `obs/back_project`. The shared entry named `point` is Molmo's, which LIBERO mounts as
`molmo_point`. The marks themselves are `obs/keypoints:vlm`, whatever the spec says of `locate`, and whether or not
the planner called `point` in the episode, as with every tool. `units_plugins` is the list of plugins that ran, not
the one `--units-plugins` named: a `point` named for a robot without a point spec is dropped from it, and that run
records no keypoints. A units run with point is O2 where the same run without it is O1, and it differs in `modules`
from a run of that configuration recorded before the module had a provider, so the two are not pooled. Results
recorded before this change keep the lists they were written with: those counted every entry that shares an activated
tool's name (Molmo, without the back-projection, for LIBERO's units `point`) and, in code mode, the code-side
primitives of the robot's registry whatever their tier (of its privileged tier under `--privileged`) and whatever the
probe found, and an env-side one only as an active tool. Their cells can differ too: a RoboCasa code run at the high
tier listed `obs/success_query` and `obs/env_source`, from the low tier's `check_success` and
`get_success_criteria_text`, which made it O3. Where such a list differs from a later run's of the same configuration,
an eval dir that holds both is refused, and the gate compares their reports only for a revision that may change
modules.

The tier is where the information comes from, not its form. nav_sim's scene graph (`--nav-scene-graph`) is the
simulator's instance segmentation and receptacle relations for what the camera showed, so `view_scene_graph` provides
`obs/gt_scene_graph` (O3), not `obs/scene_graph` (O2, a graph from perception). A pure code run at the low tier
records it too, since its programs may call `view_scene_graph()`, and its prompt then leaves out the
perception-isolation rule ("object coordinates are never given"), as under `--privileged`; at the raw tier, which has
no such primitive, the run keeps the rule and lists no graph. RoboCasa's `check_success` and
`get_success_criteria_text` are O3 too but give no coordinates, so they leave the rule in place. A CaP-X tier without
ground truth (`--tier S2`, `S3` or `S4`, or `--preset capx-S2` to `capx-S4`) refuses to start when a primitive of its
tier gives the programs the simulator's object coordinates (`obs/gt_poses`, `obs/gt_scene_graph`), as
`--tier S3 --nav-scene-graph` does: its record would name that setting for a run that had them. An M tier or another
preset leaves ground truth to the run and starts with such a primitive; its `modules` say what the run had.

A job that runs its own episodes without a planner model (`exec/rl_train`, `exec/mpc`, the admission of a generated
task) writes an account instead of a result row, and the account names the environment it made: its id, the
`kwargs` it was given that named no file, and under `assets` the SHA-256 of each file the others named, taken from
the bytes the environment read. A report built from such an account compares the kwargs and the digests, and a path appears in the account
alone, so the same file elsewhere is the same environment and an edited file at the same path is not.

A loop's account (`loop.json`) lists no modules, so `mem/archive` is recorded where the archive is: the account's
`keep` and `archive`, and the `archive` records, whose `produced_by` names `mem/archive` with the search and k. Both
are there only when the loop kept more than one program (`--keep` above 1, or `--archive`, whose scheme the account has as
`population` in place of `keep`); a loop that kept one records what it did
before the flag. A candidate's `eval_report` (`rl-report.mjs`) lists `act/reward` and `exec/rl_train` with any k: its
composition is the training's, which never reads the archive, so reports of loops run with different k still compare.

A morphology search's account (`morph.json`) lists no modules either. It names the search (`evo/morphology`), the
environment, the proposer, `min_dx`, and every proposal with its status, and `keep` and `archive` are always there,
with any k. A body's `eval_report` lists the modules the training's report always lists (`act/reward`,
`exec/rl_train`) and names the body by digest under `assets`; `evo/morphology` is named where it acted: as the
pipeline of the `asset` record, and as the search of the `archive` records.

An O1 module may give a typed result, a shape its readers can rely on. The first is `Scan`, nav_sim's planar range
scan under `--nav-scan` (`view_scan`, `obs/lidar:depth_scan`), read from the depth frame over the camera's horizontal
field of view only, never 360 degrees; `Touch` follows it, and Heard will.

```json
{"angles_deg": [-37.09, ...], "ranges_m": [2.51, null, ...], "fov_deg": 75.2, "max_range_m": 5, "band_m": [0.15, 1.5],
 "body": {"radius_m": 0.25, "top_m": 0.3}, "source": "depth", "step": 3,
 "sectors": [{"from_deg": -37.6, "to_deg": -22.6, "min_m": 2.18}, ...],
 "nearest": {"range_m": 2.0, "angle_deg": 0}, "ahead_m": 2.0, "blind_m": 0, "low_m": 0.67, "status": "clear"}
```

Angles are each beam's middle, in degrees right of the heading; a range is the horizontal distance to the nearest point
0.15 to 1.5 m above the floor in that beam, null when none is within `max_range_m`; the LoCoBot's own base, which its
camera sees tilted down, is left out, and `body` gives its `radius_m` and `top_m` (null for iTHOR's agent, whose camera
never sees itself). `ahead_m` is the robot's path: of the points the ranges are read from, those at most 0.2 m to the
side of the heading, the nearest distance along it, null when none is, read from the points rather than the beams, so
every beam count gives the same `ahead_m` and `status`; the camera sees the path's whole width only from
0.2 / tan(fov / 2) m ahead (about 0.26 m on the LoCoBot, 0.15 m on iTHOR's agent). `blind_m` is how far ahead no height
of that band is in the camera's view, from its pitch, height and vertical field of view (0 when the camera sits within
the band and sees the horizon, null when none is in view within `max_range_m`), and `low_m` the lowest height above the
floor in its view 0.35 m ahead (0 when it sees down to the floor there, null when no band height is in view there): an
obstacle lower than that within 0.35 m ahead is not seen, the blind zone of any scan read from a depth camera, and
tilting the camera down lowers it. `status` is `unknown` while `blind_m` is null or beyond 0.35 m, else `blocked` when
`ahead_m` is within 0.35 m (a 0.25 m move plus the body in front of the camera), `slow` within 0.5 m, `clear` otherwise,
which says nothing of what the camera cannot see. Every observation carries the summary (`sectors` to `status`) as
`state.scan`, so `--nav-scan` records the module whatever tools or code tier the run exposes, the raw tier's included.
It stays O1: the robot's own sensor, no object named, so S3 starts with it and a code prompt keeps the
perception-isolation rule.

`Touch` is what the Panda's fingers and wrist feel under `--touch` on LIBERO and robosuite (`touch_state`,
`obs/tactile:mujoco_contact`), read from the MuJoCo sim by the env server (`services/pi_embodied_services/utils/touch.py`).
No tactile image is simulated.

```json
{"pads": [{"pad": "finger1", "geom": "gripper0_finger1_pad_collision", "in_contact": true, "normal_N": 18.42,
  "tangential_N": 0.73, "contacts": 2}, {"pad": "finger2", ...}],
 "wrist": {"force_N": [0.41, -0.12, 6.87], "torque_Nm": [0.012, 0.031, -0.002], "frame": "gripper0_ft_frame"}}
```

A pad is one of the gripper's two pad geoms, found by name as the geometric toolset finds the grip site (robosuite 1.5's
`gripper0_right_` names by their ends). Its contacts are MuJoCo's contacts between it and a geom that is not the
robot's, so the other finger and the hand are left out, and of those only the ones the solver applies a force through:
`normal_N` sums the normal component of each one's force in its contact frame (`mj_contactForce`), `tangential_N` the
magnitude of its two friction components, summed the same way, a sum of magnitudes rather than the net friction. The
wrist is the gripper's `force_ee` and `torque_ee` sensors on its `ft_frame` site, as MuJoCo reports them: the force and
torque between the gripper and the arm in that site's frame, the gripper's own weight and inertia included and nothing
tared (robosuite's own `ee_force` and `ee_torque` of the robot read the same two sensors); `wrist` is null in a model
without them. Every observation the robot shows carries the summary as `state.touch`, each pad's `in_contact` and
`normal_N` and `wrist_force_N`, the wrist force's magnitude (a program of the low tier reads it in
`get_state()["touch"]`), so `--touch` records the module whatever tools or code tier the run exposes, the raw tier's
included. It is O1, the robot's own sensing. The names of what a pad touches are the simulator's knowledge of the
scene: only the privileged twin under `--privileged` gives them (each pad's `touching`), and it provides
`obs/sim_state` (O3) too. The env server's meta says `touch`, and the robot refuses a server that disagrees with the
flag, either way. robosuite reads robot0 on its one-arm tasks with fingers: a two-arm task and Wipe, whose wiping
gripper has no pads, refuse the flag, and so do MotorMind mode, pure units mode and a VLA-alone run, whose observations
would not carry the summary. The prompt explains `state.touch` in every mode that shows the observation: the robots'
own prompts in a section kept under the flag, and pure code mode (`--code=true`, at every `--code-api` tier, the raw
one included), which drops those prompts, in a `STATE` section of its own (`CodeSpec.notes`).

Two defaults stand until the owner overturns them. Pure units mode refuses `--touch`: `act` shows the model the
position and the gripper width only, so a run there would record touch its agent never saw (`--units=both` keeps the
tools' observations and runs). The wrist reading is not tared: it is the sensor's own, the gripper's weight included
(about 5 N with nothing held or touched; 5.1 N at rest on robosuite 1.5.1's Panda), and the docs and the prompts
say to compare it with its value before contact rather than with zero.

Runs with the flag recorded while `view_scene_graph` provided `obs/scene_graph` (`params["nav-scene-graph"]` true,
the result's `nav_scene_graph`) list other modules: tool and `--code=both` runs list `obs/scene_graph` (O2); pure code
runs recorded before the change above (code mode then counted an env-side primitive only as an active tool) list no
scene-graph module (O1), and those recorded after it `obs/scene_graph`. None of them may be pooled with newer ones:
`eval-report.mjs` refuses a dir that holds both, but nav_sim's `eval.sh` resumed in a dir that holds such runs keeps
them, and its summary counts them with the new. The planner export (`export-planner`) leaves out of training data a
run that lists an O3 module, and any nav_sim run recorded with `nav_scene_graph`, unless `--include-privileged` is
given, as it leaves out `--privileged` runs.

The result's `planner` is read from the turns' messages, except on a run where a `loop/roles`,
`loop/search:sample_and_score` or `loop/search:ensemble` turn ran: each such turn is in the name of the model that
answered it (the acting role, the chosen candidate, the synthesis model), so the run is marked `roles`, `score` or
`ensemble` from the module that played it, and `context_version.planner_models` names the models that answered. A turn
a person answered makes the run `human` all the same. Ensemble runs recorded before this change were marked from their
last turn's message, `model` for most, and list no `loop/search:ensemble`: an eval dir that holds both is refused, and
the gate compares reports of both only for a revision that may change the planner kind and the modules (`--allow`). A
planner module's block never replaces a field of the robot's own result: such a field stays as the robot gave it, and
the planner's value of it is kept under `planner_result_clash`.
