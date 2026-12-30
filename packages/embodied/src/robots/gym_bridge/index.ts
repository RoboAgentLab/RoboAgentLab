/**
 * The gym bridge for pi: one Gymnasium (or classic gym) environment, a repository's own scene, driven through its
 * native action space.
 *
 *   pi -e packages/embodied/src/robots/gym_bridge --task Pusher-v5 --seed 0
 *   pi -e packages/embodied/src/robots/gym_bridge --task FetchReach-v4 --gym-import gymnasium_robotics
 *   pi -e packages/embodied/src/robots/gym_bridge --task my_pkg.envs:make_env --gym-kwargs '{"level": 2}' --gym-success info:is_success
 *   pi -e packages/embodied/src/robots/gym_bridge --task CartPole-v1 --code=true    (run_code over step, chunk_step, state)
 *   pi -e packages/embodied/src/robots/gym_bridge --task gym_pusht/PushT-v0 --gym-import gym_pusht \
 *      --gym-kwargs '{"obs_type": "pixels_agent_pos"}' --lerobot-policy lerobot/diffusion_pusht [--vla-alone lerobot]
 *   pi -e packages/embodied/src/robots/gym_bridge --task Pendulum-v1 --gym-limits limits.yaml [--gym-limits-mode clamp]
 *
 * `--task` names the environment: a registered id (`--gym-import` names the modules that register it), or
 * `module:callable` returning it (called with `--gym-kwargs`). The env server
 * (services/.../robots/gym_bridge/env_server.py) runs in the repository's own Python: the deployment's
 * `python.gym_bridge`, else $PI_EMBODIED_GYM_PYTHON; the services tree and $PI_EMBODIED_GYM_PATH (the repository's
 * directories, colon-separated, when its package is not installed there) are its PYTHONPATH (on Linux, MuJoCo renders
 * through EGL unless MUJOCO_GL names another backend). `step` and `chunk_step`
 * take actions of the environment's own space, which the server checks before anything steps and never clips to fit
 * it. Success is the environment's own signal (`--gym-success`: auto, info:<key>, reward>=<x>, return>=<x>,
 * terminated or none), latched for the episode and recorded with the rule that gave it. Tools and code primitives:
 * ../../primitives/manifests/gym_bridge.json (the env server reads it too); `--gym-embodiment` declares what the
 * environment drives (the manifest's variants, `env.describe`). `--lerobot-policy` loads a LeRobot checkpoint
 * (../../primitives/lerobot.ts) that reads the environment's own observation (`env.observation`) and steps it through
 * `env.step`: `lerobot_act` for the planner, or `--vla-alone lerobot` to run it alone to the episode's end.
 * `--gym-limits FILE` holds every action to the shared declarative filter (services/.../components/limits.py; a Box
 * action's `action_low` / `action_high` and `action_max_delta`, its largest change from the previous action) after
 * the space's check: an action outside them is refused and nothing steps, or with `--gym-limits-mode clamp` it steps
 * clamped to them and the tool's result says what ran (`clamped`); the result's `limits` counts what the filter did in
 * the episode and names the file by its SHA-256. Under `--vla-alone lerobot` a refused policy action ends the episode,
 * scored as any other, with the refusal in `limits.stopped`.
 *
 *   pi -e packages/embodied/src/robots/gym_bridge --task Isaac-Reach-Franka --gym-backend isaaclab
 *
 * `--gym-backend isaaclab` serves one environment of an Isaac Lab task (services/.../gym_bridge/isaaclab_backend.py)
 * from Isaac Lab's Python: the deployment's `python.isaaclab`, else $PI_EMBODIED_ISAACLAB_PYTHON (services/setup.sh
 * isaaclab). Kit starts headless on the run's GPU ($PI_EMBODIED_KIT_ARGS adds Kit arguments), `--gym-kwargs` set fields
 * of the task's config, the termination terms are the info (a `success` term is the auto success) and the action
 * terms are described in words; the run records `env/isaac-lab`.
 *
 *   pi -e packages/embodied/src/robots/gym_bridge --task pi_embodied_services.robots.gym_bridge.adapters.jev_drone:make \
 *      --gym-embodiment drone
 *
 * An environment may declare the registry modules an episode of it runs (the server's `env.get_env_meta` `modules`:
 * the Isaac Lab backend's `env/isaac-lab`, the drone adapter's `exec/drone`, the pen-spinning hand's `exec/policy`
 * from `adapters.dexskydive:make`, the grasp programs' `exec/primitive` from `adapters.agendexgrasp:make`): the run
 * records them. They are checked
 * against the registry when the episode starts, since no manifest names them: one the registry lacks or marks planned
 * stops the start. An environment may also say how its steps relate to time (`timing`: the drone and the hand hold one
 * command for a fixed window of simulated time per step, and the simulation is paused between steps); the
 * result carries it.
 *
 *   pi -e packages/embodied/src/robots/gym_bridge --task pi_embodied_services.robots.gym_bridge.adapters.msp:make \
 *      --gym-kwargs '{"task": "dm-control", "channels": ["rgb/global"]}' --gym-success none
 *
 * `adapters.msp:make` drives one task of an MSP service (Open X-Simulation Scene's Model Simulation Protocol, MCP
 * tools over stdio) as an agent's run: the service steps the task in its own simulator, wherever that runs, and
 * nothing simulates in the bridge's process. The launcher is the kwarg `launcher`, $OXS_MSP_LAUNCHER, or
 * `native/oxs` of the checkout at $OXS_SCENE_ROOT; the bridge's Python needs the `mcp` package. MSP has no success
 * flag of its own: `--gym-success` names the task's criterion.
 */

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, join, resolve } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { simDistil } from "../../capabilities/explore.ts";
import { python, servicesDir } from "../../infra/config.ts";
import { checkDeclared, loadRegistry } from "../../infra/modules/index.ts";
import { trackFlags } from "../../infra/params.ts";
import { encodePng } from "../../infra/png.ts";
import type { NdArray, RpcClient } from "../../infra/rpc.ts";
import { template } from "../../planner/context-version.ts";
import { vlaAlone } from "../../planner/vla-alone.ts";
import { type LeRobotRun, MAX_STEPS as POLICY_MAX_STEPS } from "../../primitives/lerobot.ts";
import { EMBODIMENT_KINDS } from "../../primitives/manifest.ts";
import { attach, defineRobot, type Json, message } from "../../robot.ts";
import { StringEnum } from "../../string-enum.ts";

const SYSTEM = template(new URL("./SYSTEM.md", import.meta.url));
const EXPLORE = template(new URL("./explore.md", import.meta.url));

/** The kinds `--gym-embodiment` may declare (the manifest's base block and its variants). */
export const EMBODIMENTS = EMBODIMENT_KINDS;
/** The tools a run starts with (code mode and exploration add theirs). */
export const TOOLS = ["view_env_state", "step", "chunk_step", "finish"] as const;
/** At most this many actions per `chunk_step` (env_server MAX_CHUNK; the manifest's maxItems). */
export const MAX_CHUNK = 200;
/** `--vla-alone lerobot`: the name of the bridge's VLA alone, the LeRobot policy of --lerobot-policy. */
export const LEROBOT_ALONE = "lerobot";
/** `--vla-alone rl-policy`: the trained RL policy of --rl-policy, alone. */
export const RL_ALONE = "rl-policy";
/** What serves the environment (`--gym-backend`; env_server BACKENDS). */
export const BACKENDS = ["gym", "isaaclab"] as const;
/** What the env server does with an action outside --gym-limits (`--gym-limits-mode`; components/limits.py MODES). */
export const LIMITS_MODES = ["refuse", "clamp"] as const;

/** The action space as the env server describes it (env_server space_info). */
export type Space = {
	type: "box" | "discrete" | "multi_discrete" | "multi_binary";
	size: number;
	shape?: number[];
	dtype?: string;
	low?: (number | null)[];
	high?: (number | null)[];
	n?: number;
	start?: number | number[];
	nvec?: number[];
};
type Meta = {
	task: string;
	seed: number;
	instruction: string;
	/** The task a learned policy gets, as lerobot-eval reads it (env_server policy_task; "" for none). */
	policy_task?: string;
	action_space: Space;
	action_doc: string;
	cameras: string[];
	state_keys: string[];
	max_steps: number | null;
	env_max_steps: number | null;
	success_rule: string;
	/** The success rule in words (env_server success_doc). */
	success_doc: string;
	reward_threshold: number | null;
	embodiment: string;
	kwargs: Record<string, unknown>;
	imports: string[];
	/** What serves the environment (absent on a server older than the backends: gym). */
	backend?: string;
	gym: string | null;
	/** The limits the server holds actions to (--limits: its file and that file's SHA-256), null for none. */
	limits?: { mode: string; file: string | null; sha256: string | null } | null;
	/** The registry modules the environment declares an episode of it runs (absent on a server older than them). */
	modules?: string[];
	/** How the environment says its steps relate to time (the drone adapter's commit window), null when it says nothing. */
	timing?: Record<string, Json> | null;
};
/** One observation (env_server `_packet`): the numbers, the step's reward, the episode's flags, the images. */
type Packet = {
	state: Json;
	reward: number | null;
	return: number | null;
	env_steps: number;
	success: boolean;
	success_known: boolean;
	terminated: boolean;
	truncated: boolean;
	ended: string | null;
	info: Json;
	/** What --limits did in the episode (only with --limits). */
	limits?: { mode: string; clamped: number; refused: number };
	/** The actions of the call --limits clamped that stepped (only on a stepping call's reply, only when it clamped). */
	limits_applied?: Applied[];
	images?: Record<string, NdArray>;
};
/** One clamped action that stepped (env_server `limits_applied`): its place in the call, what ran, the filter's reason. */
type Applied = { index: number; action: number[]; reason: string };
type Stepped = [Packet, number | null, boolean, boolean, Json];
type Chunked = [Packet, (number | null)[], boolean, boolean, { executed: number; stopped?: string; info: Json }];

/**
 * The server's --limits refused an action of the call and nothing of it stepped. Told from other errors by the server's
 * own count (`limits.refused` went up across the call), never by the message.
 */
class LimitsRefusal extends Error {}

/** A file and memory-cell safe form of an environment name (`my_pkg.envs:make_env` -> `my_pkg.envs_make_env`). */
export const safeName = (task: string) => task.replace(/[^\w.-]+/g, "_");
/** The memory cell of an environment at a seed. */
export const cellTag = (task: string, seed: string) => `gym_${safeName(task)}_s${seed}`;

/** `--gym-kwargs` as an object, or why it is not one. */
export function parseKwargs(text: string): Record<string, unknown> {
	let value: unknown;
	try {
		value = JSON.parse(text.trim() || "{}");
	} catch (e) {
		throw new Error(`--gym-kwargs is not JSON: ${(e as Error).message}`);
	}
	if (!value || typeof value !== "object" || Array.isArray(value))
		throw new Error("--gym-kwargs must be a JSON object");
	return value as Record<string, unknown>;
}

/** Numbers rounded for the planner's text (the server's values stay whole in the details). */
function rounded(v: unknown): unknown {
	if (typeof v === "number") return Number.isInteger(v) ? v : Number(v.toPrecision(5));
	if (Array.isArray(v)) return v.map(rounded);
	if (v && typeof v === "object") return Object.fromEntries(Object.entries(v).map(([k, x]) => [k, rounded(x)]));
	return v;
}

export default function gymBridge(pi: ExtensionAPI) {
	// Every flag this robot registers is tracked: numbers fail closed, the result records them (../../infra/params.ts).
	trackFlags(pi);
	const flag = (name: string, fallback: string) => String(pi.getFlag(name) ?? fallback);
	pi.registerFlag("task", {
		type: "string",
		default: "CartPole-v1",
		description: "The environment: a registered id, module:EnvId-vN, or module:callable returning it",
	});
	pi.registerFlag("seed", { type: "string", default: "0", description: "Reset seed" });
	pi.registerFlag("gym-import", {
		type: "string",
		default: "",
		description: "Modules to import before the environment is made (they register its id), comma-separated",
	});
	pi.registerFlag("gym-kwargs", {
		type: "string",
		default: "{}",
		description: "The environment's keyword arguments, a JSON object",
	});
	pi.registerFlag("gym-success", {
		type: "string",
		default: "auto",
		description:
			"Success: auto (the info's success / is_success, else the registered reward threshold), info:<key>, reward>=<x>, return>=<x>, terminated or none",
	});
	pi.registerFlag("gym-max-steps", {
		type: "string",
		default: "0",
		description: "End the episode after this many steps (0: the environment's own limit)",
	});
	pi.registerFlag("gym-instruction", {
		type: "string",
		default: "",
		description: "The task language (default: the environment's own, else its name)",
	});
	pi.registerFlag("gym-embodiment", {
		type: "string",
		default: "arm",
		description: `What the environment drives: ${EMBODIMENTS.join(", ")}`,
	});
	pi.registerFlag("gym-render", {
		type: "boolean",
		default: true,
		description:
			"Show the environment's rendered frames (--gym-render=false: its numbers and image observations only)",
	});
	pi.registerFlag("gym-backend", {
		type: "string",
		default: "gym",
		description: `What serves the environment: ${BACKENDS.join(" or ")} (an Isaac Lab task; --gym-kwargs set fields of its config)`,
	});
	pi.registerFlag("gym-limits", {
		type: "string",
		default: "",
		description:
			"Hold every action to the limits in this file (action_low, action_high, action_max_delta; YAML, or JSON when it ends in .json)",
	});
	pi.registerFlag("gym-limits-mode", {
		type: "string",
		default: "refuse",
		description: "An action outside --gym-limits: refuse (nothing steps) or clamp (it steps clamped to them)",
	});
	pi.registerFlag("env-url", {
		type: "string",
		description: "Attach to a running env server instead of starting one",
	});

	let env: RpcClient;
	let packet: Packet;
	let meta: Meta;
	/** Under --vla-alone: the --gym-limits refusal that ended the episode, in the server's words. */
	let limitsStop: string | undefined;
	/** Env steps the episode has left: --gym-max-steps, else the environment's own limit, else one policy call's. */
	const left = () => Math.max(0, (meta.max_steps || meta.env_max_steps || POLICY_MAX_STEPS) - packet.env_steps);
	/** A policy's task: the environment's own, as lerobot-eval reads it (an older server: the planner's instruction). */
	const policyTask = () => meta.policy_task ?? meta.instruction;

	const robot = defineRobot(pi, {
		name: "gym_bridge",
		// Tools and code primitives: ../../primitives/manifests/gym_bridge.json (the env server reads it too).
		manifest: "gym_bridge",
		capabilities: () => false,
		// What the environment declares of itself, as the env server reports it and the start checked it (the simulator
		// under the bridge, a flight controller under the actions). A server older than the declarations names its
		// backend only.
		envModules: () => meta?.modules ?? (meta?.backend === "isaaclab" ? ["env/isaac-lab"] : []),
		// The server held every action to --gym-limits (exec/safety), as its meta says.
		safety: () => meta?.limits != null,
		task: ["task", "seed"],
		keepImages: 4,
		video: true,
		// The env server's code.api (from the manifest), recorded per episode.
		codeApi: () => env,
		// No corpus is published for the bridge: memory is what exploration writes locally, one cell per environment and seed.
		memory: {
			cell: () => ({ tag: cellTag(robot.task.task, robot.task.seed), reference: cellTag(robot.task.task, "0") }),
			primitives: ["step", "chunk_step"],
			published: false,
		},
		explore: {
			reset: async (result, _ctx, signal) => {
				const [p] = await env.call<[Packet, unknown]>("env.reset", {}, 300_000, [], signal);
				packet = p;
				return observe({ ...result, reset: true });
			},
			prompt: () => EXPLORE.replaceAll("{{task}}", robot.task.task).replaceAll("{{seed}}", robot.task.seed),
			distil: () =>
				simDistil({
					suite: "gym_bridge",
					task: robot.task.task,
					seed: robot.task.seed,
					auditFields: "task, seed, success",
				}),
			rewrite: [
				[
					/This is a single episode: you cannot restart it\./,
					"This is an exploration run: `reset` starts a fresh attempt (see Exploration).",
				],
			],
		},
		// Code mode (../code): the env server runs the program against the manifest's registry; the result
		// carries the steps, the latched success, the new observation and the video frames.
		code: {
			rpc: () => env,
			instruction: () => meta.instruction,
			refuse: () => refusal(),
			observe: async (r) => {
				// The run's frames already end with its last observation's.
				for (const f of (r.frames as NdArray[] | undefined) ?? []) robot.video.frame(f);
				if (r.obs) packet = r.obs as Packet;
				return observe({ name: "run_code", status: r.status, env_steps: Number(r.steps) || 0 }, false);
			},
		},
		// A LeRobot checkpoint (--lerobot-policy) or a trained RL policy (--rl-policy): the environment's own observation, one action per env step.
		lerobot: {
			observe: (signal) => env.call<Json>("env.observation", {}, 60_000, [], signal),
			act: async (action, signal) => {
				const [p] = await stepping(() => env.call<Stepped>("env.step", { action }, 300_000, [], signal), signal);
				took(p);
				const first = Object.values(p.images ?? {})[0];
				if (first) robot.video.frame(first);
			},
			over: () => (packet?.success ? "success" : packet?.ended ? "episode_over" : undefined),
			remaining: () => left(),
			actionSize: () => meta.action_space.size,
			instruction: policyTask,
			seed: () => meta.seed,
			// Each step already added its frame to the video.
			present: async (extra) => observe(extra, false),
			refuse: () => refusal(),
		},
		start: startEpisode,
		prompt: () =>
			SYSTEM.replaceAll("{{task_language}}", meta.instruction)
				.replaceAll("{{env}}", meta.task)
				.replaceAll("{{action_doc}}", meta.action_doc)
				.replaceAll("{{success_doc}}", meta.success_doc)
				.replaceAll("{{cameras}}", meta.cameras.length ? meta.cameras.join(", ") : "none")
				.replaceAll(
					"{{limit}}",
					meta.max_steps
						? `at most ${meta.max_steps} steps`
						: meta.env_max_steps
							? `at most ${meta.env_max_steps} steps`
							: "the environment's own end",
				),
		result: () => ({
			task: robot.task.task,
			seed: Number(robot.task.seed),
			success: packet?.success ?? false,
			success_rule: meta?.success_rule ?? flag("gym-success", "auto"),
			success_known: packet?.success_known ?? false,
			env_steps: packet?.env_steps ?? 0,
			return: packet?.return ?? null,
			ended: packet?.ended ?? null,
			embodiment: meta?.embodiment ?? flag("gym-embodiment", "arm"),
			gym: meta?.gym ?? null,
			// The environment's own timing rule, only when it declares one.
			...(meta?.timing ? { timing: meta.timing } : {}),
			// What --gym-limits did in the episode, as the server counted it (null without limits), and which file it
			// held: the digest of the one the server read, which the eval tooling compares.
			limits: packet?.limits
				? {
						mode: packet.limits.mode,
						sha256: meta?.limits?.sha256 ?? null,
						clamped: packet.limits.clamped,
						refused: packet.limits.refused,
						...(limitsStop !== undefined ? { stopped: limitsStop } : {}),
					}
				: null,
			...va.result(),
		}),
		status: () => ({ language: meta.instruction, step: packet.env_steps, solved: packet.success }),
		finish: {
			description:
				"End the episode after checking the latest observation. Success is the environment's own signal, not this call.",
			parameters: Type.Object({
				status: StringEnum(["success", "failure"] as const),
				summary: Type.String(),
			}),
			result: (params) => ({
				content: [{ type: "text", text: `Episode finished (success=${packet.success}).` }],
				details: params,
			}),
		},
	});

	// The policy alone (--vla-alone lerobot, with --lerobot-policy): it runs the episode to its end, no planner.
	const va = vlaAlone(pi, {
		ready: () => robot.ready,
		mounted: () => [],
		skills: [LEROBOT_ALONE, RL_ALONE],
		run: async (name, steps) => {
			const before = packet.env_steps;
			// The whole budget in one run (--vla-alone-steps, else the episode's rest): the policy is never reset mid-episode.
			const budget = steps || left();
			let r: LeRobotRun | undefined;
			try {
				r = await (name === RL_ALONE ? robot.rlPolicy : robot.lerobot).run(budget);
			} catch (e) {
				// A refusal by --gym-limits is the filter doing its job, not a broken environment: the episode ends
				// there, scored by the environment's own success, with the refusal under the result's limits. Any
				// other error broke the run (an env_error).
				if (!(e instanceof LimitsRefusal)) throw e;
				limitsStop = e.message;
			}
			return {
				tool: name === RL_ALONE ? "rl_policy_act" : "lerobot_act",
				instruction: policyTask(),
				steps_budget: r?.requested_steps ?? budget,
				env_steps: packet.env_steps - before,
				stop_reason: r?.stop_reason ?? "limits",
				success: packet.success,
			};
		},
		ran: robot.ranWithoutPlanner,
	});

	/**
	 * A call that steps the environment. When it fails under --gym-limits the server may have refused an action of it
	 * (nothing stepped): the episode's counts are read again, so the result counts that refusal too, and a refusal is
	 * thrown as a LimitsRefusal (the same message).
	 */
	async function stepping<T>(call: () => Promise<T>, signal?: AbortSignal): Promise<T> {
		const before = packet?.limits?.refused;
		try {
			return await call();
		} catch (e) {
			if (before !== undefined && !signal?.aborted) {
				const counts = await env.call<Packet>("env.state", {}, 30_000).then(
					(s) => s?.limits,
					() => undefined,
				);
				if (counts) {
					packet = { ...packet, limits: counts };
					// The server counts a refusal and raises at once, at most once a call (the first refused action ends
					// it): a count that went up is this call's refusal. The error reply carries no type of its own.
					if (counts.refused > before) throw new LimitsRefusal(message(e), { cause: e });
				}
			}
			throw e;
		}
	}

	/**
	 * A stepping call's observation becomes the episode's, without the call's own `limits_applied`: the actions
	 * --gym-limits clamped in it, each as one line for the planner (`chunk`: named by their place in the chunk).
	 */
	function took(p: Packet, chunk = false): string[] {
		const { limits_applied: applied = [], ...rest } = p;
		packet = rest;
		return applied.map(
			(a) =>
				`${chunk ? `actions[${a.index}]` : "the action"} ran as [${(rounded(a.action) as number[]).join(", ")}] (${a.reason})`,
		);
	}

	/** Why no action may run now, else undefined. */
	function refusal(): string | undefined {
		if (packet?.success) return "the task is already solved; call finish";
		if (packet?.ended) return `the episode is over (${packet.ended}); call finish`;
		return undefined;
	}

	/**
	 * The result with the new observation, then its images (each camera's, in the server's order). An observation
	 * after a step adds its first image to the episode video.
	 */
	function observe(result: Record<string, unknown>, stepped = true) {
		const images = Object.entries(packet.images ?? {});
		const first = images[0]?.[1];
		if (stepped && first) robot.video.frame(first);
		const { images: _images, ...rest } = packet;
		const details = {
			result,
			step: packet.env_steps,
			success: packet.success,
			// Exploration reads `terminated` as the success signal (../../capabilities/explore.ts); the environment's
			// own flags are under `episode`.
			terminated: packet.success,
			task_language: meta.instruction,
			episode: { terminated: packet.terminated, truncated: packet.truncated, ended: packet.ended },
			observation: rounded(rest),
			images: images.map(([name, a]) => `${name} ${a.shape[1]}x${a.shape[0]}`),
		};
		return {
			content: [
				{ type: "text" as const, text: JSON.stringify(details) },
				...images.map(([, a]) => ({
					type: "image" as const,
					data: encodePng(a.data, a.shape[1], a.shape[0]).toString("base64"),
					mimeType: "image/png",
				})),
			],
			details,
		};
	}

	// Every tool below runs one env server method with the manifest's parameters
	// (../../primitives/manifests/gym_bridge.json); here only what the planner sees is shaped.
	robot.tool("view_env_state", "", Type.Object({}), async () => observe({}, false));

	robot.tool("step", "", Type.Object({}), async (params: Json, signal) => {
		const why = refusal();
		if (why) return observe({ error: why }, false);
		const [p, reward] = await stepping(() => env.call<Stepped>("env.step", params, 300_000, [], signal), signal);
		// What ran, when --gym-limits clamped the action asked for.
		const clamped = took(p);
		return observe({ reward, ...(clamped.length ? { clamped } : {}) });
	});

	robot.tool("chunk_step", "", Type.Object({}), async (params: Json, signal) => {
		const why = refusal();
		if (why) return observe({ error: why }, false);
		// One observation: return_all_frames is a program's option only (the manifest refuses it here).
		const [p, rewards, , , out] = await stepping(
			() => env.call<Chunked>("env.chunk_step", params, 600_000, [], signal),
			signal,
		);
		const clamped = took(p, true);
		return observe({
			executed: out.executed,
			rewards,
			...(out.stopped ? { stopped: out.stopped } : {}),
			...(clamped.length ? { clamped } : {}),
		});
	});

	async function startEpisode() {
		limitsStop = undefined;
		const { task, seed } = robot.task;
		if (!task.trim()) throw new Error("--task names the environment: a registered id or module:callable");
		if (!/^\d+$/.test(seed)) throw new Error(`--seed must be a whole number, not ${seed}`);
		const kwargs = parseKwargs(flag("gym-kwargs", "{}"));
		const imports = flag("gym-import", "")
			.split(",")
			.map((m) => m.trim())
			.filter(Boolean);
		const rule = flag("gym-success", "auto").trim();
		const maxSteps = flag("gym-max-steps", "0").trim();
		if (!/^\d+$/.test(maxSteps)) throw new Error(`--gym-max-steps must be a whole number, not ${maxSteps}`);
		const embodiment = flag("gym-embodiment", "arm").trim();
		const backend = flag("gym-backend", "gym").trim();
		if (!(BACKENDS as readonly string[]).includes(backend))
			throw new Error(`unknown --gym-backend ${backend}; one of ${BACKENDS.join(", ")}`);
		const isaac = backend === "isaaclab";
		// --vla-alone lerobot has nothing to run without a checkpoint: refused before the environment starts.
		const alone = va.configError({
			[LEROBOT_ALONE]: {
				on: flag("lerobot-policy", "").trim() !== "" || flag("lerobot-url", "").trim() !== "",
				reason: "not named: pass --lerobot-policy <checkpoint>",
			},
			[RL_ALONE]: {
				on: flag("rl-policy", "").trim() !== "" || flag("rl-url", "").trim() !== "",
				reason: "not named: pass --rl-policy <file>",
			},
		});
		if (alone) throw new Error(alone);
		if (!(EMBODIMENTS as readonly string[]).includes(embodiment))
			throw new Error(`unknown --gym-embodiment ${embodiment}; one of ${EMBODIMENTS.join(", ")}`);
		const instruction = flag("gym-instruction", "").trim();
		const limits = limitsFlags();
		const endpoint = pi.getFlag("env-url") as string | undefined;
		if (endpoint) env = await attach(endpoint);
		else {
			const services = servicesDir(pi);
			const paths = (process.env.PI_EMBODIED_GYM_PATH ?? "").split(delimiter).filter(Boolean);
			env = await robot.serve({
				python: isaac
					? python(pi, "isaaclab", ["PI_EMBODIED_ISAACLAB_PYTHON"])
					: python(pi, "gym_bridge", ["PI_EMBODIED_GYM_PYTHON"]),
				args: [
					...["-m", "pi_embodied_services.robots.gym_bridge.env_server"],
					...["--env", task, "--seed", seed, "--kwargs", JSON.stringify(kwargs)],
					...imports.flatMap((m) => ["--import", m]),
					...["--success", rule, "--max-steps", maxSteps, "--embodiment", embodiment],
					...(instruction ? ["--instruction", instruction] : []),
					...(pi.getFlag("gym-render") === false ? ["--no-render"] : []),
					...(isaac ? ["--backend", backend] : []),
					// The server runs in the services directory: the file goes by its absolute path.
					...(limits ? ["--limits", limits.file, "--limits-mode", limits.mode] : []),
				],
				cwd: services,
				env: {
					...process.env,
					PYTHONPATH: [services, ...paths].join(delimiter),
					// MuJoCo renders headless through EGL on Linux unless the caller picks another backend (osmesa).
					...(process.platform === "linux" && !process.env.MUJOCO_GL ? { MUJOCO_GL: "egl" } : {}),
					// Isaac Sim asks to accept NVIDIA's EULA at its first start; the other Isaac robots accept it too.
					...(isaac ? { OMNI_KIT_ACCEPT_EULA: "YES" } : {}),
				},
				log: (port) => join(tmpdir(), `pi-embodied-gym-${safeName(task)}-s${seed}-${port}.log`),
				// A repository's simulator may compile or download its assets on the first make.
				readyMs: 900_000,
			});
		}
		meta = await env.call<Meta>("env.get_env_meta");
		// An attached server must run what the flags ask for.
		const differs = [
			meta.task !== task && `the environment ${meta.task}`,
			meta.seed !== Number(seed) && `seed ${meta.seed}`,
			meta.success_rule !== rule && `--gym-success ${meta.success_rule}`,
			(meta.max_steps ?? 0) !== Number(maxSteps) && `--gym-max-steps ${meta.max_steps ?? 0}`,
			meta.embodiment !== embodiment && `--gym-embodiment ${meta.embodiment}`,
			JSON.stringify(meta.kwargs) !== JSON.stringify(kwargs) && `--gym-kwargs ${JSON.stringify(meta.kwargs)}`,
			JSON.stringify(meta.imports) !== JSON.stringify(imports) && `--gym-import ${meta.imports.join(",")}`,
			instruction && meta.instruction !== instruction && `the instruction "${meta.instruction}"`,
			(meta.backend ?? "gym") !== backend && `--gym-backend ${meta.backend ?? "gym"}`,
			limitsDiffer(meta.limits ?? null, limits),
		].filter(Boolean);
		if (differs.length) throw new Error(`the env server runs ${differs.join(", ")}, not what the flags ask for`);
		// The modules the environment declares go into the run's record, and no manifest names them: checked here,
		// before anything is reset. exec/safety is the one the record takes from the limits alone.
		if (meta.modules !== undefined) {
			const unfit = [
				...checkDeclared(meta.modules, loadRegistry()),
				...(Array.isArray(meta.modules) && meta.modules.some((m) => String(m).split(":")[0] === "exec/safety")
					? ["the environment declares exec/safety, which a run records only when --gym-limits held its actions"]
					: []),
			];
			if (unfit.length) throw new Error(`the env server cannot start this run: ${unfit.join("; ")}`);
		}
		const [p] = await env.call<[Packet, unknown]>("env.reset", {}, 300_000);
		packet = p;
		return [...TOOLS];
	}

	/**
	 * How the server's --limits differ from what the flags ask for, else undefined. The file goes by its digest: an
	 * attached server may read it by another path.
	 */
	function limitsDiffer(served: Meta["limits"] | null, asked: { sha256: string; mode: string } | null) {
		if (!served) return asked ? "no --limits" : undefined;
		if (!asked || served.sha256 !== asked.sha256) return `--limits ${served.file ?? "(not from a file)"}`;
		if (served.mode !== asked.mode) return `--limits-mode ${served.mode}`;
		return undefined;
	}

	/** --gym-limits and --gym-limits-mode: the file (absolute) with its SHA-256 and the mode, or null for no limits. */
	function limitsFlags(): { file: string; sha256: string; mode: string } | null {
		const given = flag("gym-limits", "").trim();
		const mode = flag("gym-limits-mode", "refuse").trim();
		if (!(LIMITS_MODES as readonly string[]).includes(mode))
			throw new Error(`unknown --gym-limits-mode ${mode}; one of ${LIMITS_MODES.join(", ")}`);
		if (!given) {
			if (mode !== "refuse") throw new Error(`--gym-limits-mode ${mode} needs --gym-limits FILE`);
			return null;
		}
		const file = resolve(given);
		let bytes: Buffer;
		try {
			bytes = readFileSync(file);
		} catch (e) {
			throw new Error(`--gym-limits ${given}: ${(e as Error).message}`);
		}
		return { file, sha256: createHash("sha256").update(bytes).digest("hex"), mode };
	}
}
