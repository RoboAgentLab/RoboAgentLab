/**
 * The gym bridge for pi: one Gymnasium (or classic gym) environment, a repository's own scene, driven through its
 * native action space.
 *
 *   pi -e packages/embodied/src/robots/gym_bridge --task Pusher-v5 --seed 0
 *   pi -e packages/embodied/src/robots/gym_bridge --task FetchReach-v4 --gym-import gymnasium_robotics
 *   pi -e packages/embodied/src/robots/gym_bridge --task my_pkg.envs:make_env --gym-kwargs '{"level": 2}' --gym-success info:is_success
 *   pi -e packages/embodied/src/robots/gym_bridge --task CartPole-v1 --code=true    (run_code over step, chunk_step, state)
 *
 * `--task` names the environment: a registered id (`--gym-import` names the modules that register it), or
 * `module:callable` returning it (called with `--gym-kwargs`). The env server
 * (services/.../robots/gym_bridge/env_server.py) runs in the repository's own Python: the deployment's
 * `python.gym_bridge`, else $PI_EMBODIED_GYM_PYTHON; the services tree and $PI_EMBODIED_GYM_PATH (the repository's
 * directories, colon-separated, when its package is not installed there) are its PYTHONPATH (on Linux, MuJoCo renders
 * through EGL unless MUJOCO_GL names another backend). `step` and `chunk_step`
 * take actions of the environment's own space, which the server checks before anything steps and never clips. Success
 * is the environment's own signal (`--gym-success`: auto, info:<key>, reward>=<x>, return>=<x>, terminated or none),
 * latched for the episode and recorded with the rule that gave it. Tools and code primitives:
 * ../../primitives/manifests/gym_bridge.json (the env server reads it too); `--gym-embodiment` declares what the
 * environment drives (the manifest's variants, `env.describe`).
 */

import { tmpdir } from "node:os";
import { delimiter, join } from "node:path";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { simDistil } from "../../capabilities/explore.ts";
import { python, servicesDir } from "../../infra/config.ts";
import { trackFlags } from "../../infra/params.ts";
import { encodePng } from "../../infra/png.ts";
import type { NdArray, RpcClient } from "../../infra/rpc.ts";
import { template } from "../../planner/context-version.ts";
import { EMBODIMENT_KINDS } from "../../primitives/manifest.ts";
import { attach, defineRobot, type Json } from "../../robot.ts";
import { StringEnum } from "../../string-enum.ts";

const SYSTEM = template(new URL("./SYSTEM.md", import.meta.url));
const EXPLORE = template(new URL("./explore.md", import.meta.url));

/** The kinds `--gym-embodiment` may declare (the manifest's base block and its variants). */
export const EMBODIMENTS = EMBODIMENT_KINDS;
/** The tools a run starts with (code mode and exploration add theirs). */
export const TOOLS = ["view_env_state", "step", "chunk_step", "finish"] as const;
/** At most this many actions per `chunk_step` (env_server MAX_CHUNK; the manifest's maxItems). */
export const MAX_CHUNK = 200;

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
	gym: string | null;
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
	images?: Record<string, NdArray>;
};
type Stepped = [Packet, number | null, boolean, boolean, Json];
type Chunked = [Packet, (number | null)[], boolean, boolean, { executed: number; stopped?: string; info: Json }];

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
	pi.registerFlag("env-url", {
		type: "string",
		description: "Attach to a running env server instead of starting one",
	});

	let env: RpcClient;
	let packet: Packet;
	let meta: Meta;

	const robot = defineRobot(pi, {
		name: "gym_bridge",
		// Tools and code primitives: ../../primitives/manifests/gym_bridge.json (the env server reads it too).
		manifest: "gym_bridge",
		capabilities: () => false,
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
		const [p, reward] = await env.call<Stepped>("env.step", params, 300_000, [], signal);
		packet = p;
		return observe({ reward });
	});

	robot.tool("chunk_step", "", Type.Object({}), async (params: Json, signal) => {
		const why = refusal();
		if (why) return observe({ error: why }, false);
		// One observation: return_all_frames is a program's option only (the manifest refuses it here).
		const [p, rewards, , , out] = await env.call<Chunked>("env.chunk_step", params, 600_000, [], signal);
		packet = p;
		return observe({ executed: out.executed, rewards, ...(out.stopped ? { stopped: out.stopped } : {}) });
	});

	async function startEpisode() {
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
		if (!(EMBODIMENTS as readonly string[]).includes(embodiment))
			throw new Error(`unknown --gym-embodiment ${embodiment}; one of ${EMBODIMENTS.join(", ")}`);
		const instruction = flag("gym-instruction", "").trim();
		const endpoint = pi.getFlag("env-url") as string | undefined;
		if (endpoint) env = await attach(endpoint);
		else {
			const services = servicesDir(pi);
			const paths = (process.env.PI_EMBODIED_GYM_PATH ?? "").split(delimiter).filter(Boolean);
			env = await robot.serve({
				python: python(pi, "gym_bridge", ["PI_EMBODIED_GYM_PYTHON"]),
				args: [
					...["-m", "pi_embodied_services.robots.gym_bridge.env_server"],
					...["--env", task, "--seed", seed, "--kwargs", JSON.stringify(kwargs)],
					...imports.flatMap((m) => ["--import", m]),
					...["--success", rule, "--max-steps", maxSteps, "--embodiment", embodiment],
					...(instruction ? ["--instruction", instruction] : []),
					...(pi.getFlag("gym-render") === false ? ["--no-render"] : []),
				],
				cwd: services,
				env: {
					...process.env,
					PYTHONPATH: [services, ...paths].join(delimiter),
					// MuJoCo renders headless through EGL on Linux unless the caller picks another backend (osmesa).
					...(process.platform === "linux" && !process.env.MUJOCO_GL ? { MUJOCO_GL: "egl" } : {}),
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
		].filter(Boolean);
		if (differs.length) throw new Error(`the env server runs ${differs.join(", ")}, not what the flags ask for`);
		const [p] = await env.call<[Packet, unknown]>("env.reset", {}, 300_000);
		packet = p;
		return [...TOOLS];
	}
}
