/**
 * LeRobot policy checkpoints (github.com/huggingface/lerobot) as one robot tool, `lerobot_act`: the
 * `exec/policy` loader.
 *
 *   pi -e packages/embodied/src/robots/gym_bridge --task gym_pusht/PushT-v0 --gym-import gym_pusht \
 *      --gym-kwargs '{"obs_type": "pixels_agent_pos"}' --lerobot-policy lerobot/diffusion_pusht ...
 *
 * The services' `lerobot_policy_server` loads the checkpoint with LeRobot's own code (the policy class,
 * the processors saved with it, the observation conversion of LeRobot's gym evaluation) and answers
 * `policy.*`. This module starts it in the services dir with LeRobot's Python (`lerobotPython`: the deployment's
 * python.lerobot_policy, else $PI_EMBODIED_LEROBOT_PYTHON, else the venv `services/setup.sh lerobot-policy` makes),
 * or attaches to a running one (--lerobot-url). The
 * session start fails closed unless the robot's observation feeds the checkpoint (`policy.check`) and its
 * action has the checkpoint's size. A robot opts in with `lerobot` in its defineRobot spec: its
 * observation in the environment's own keys, one action applied, and whether the episode is over.
 *
 * `lerobot_act` runs the policy in closed loop for at most `steps` env steps (default: the steps the
 * episode has left), one observation and one action per step, as lerobot-eval does. It stops when the
 * task succeeds or the episode ends. Each call starts the policy fresh (`policy.reset`: its action queue
 * and observation history), so the planner's own steps in between never meet a stale chunk. Each start
 * and each call is a `lerobot` session entry, also a call an error or an interrupt ends (its steps moved
 * the environment); the robot result carries the lerobot_* fields. Off (the default), only the flags exist.
 *
 * The same loop runs a reinforcement-learning policy file as a tool of its own, `rl_policy_act` (`RL_POLICY`):
 *
 *   pi -e packages/embodied/src/robots/gym_bridge --task Pendulum-v1 --rl-policy <policy file or training job's dir>
 *
 * The services' `rl_policy_server` (`rl/policy.py`) loads arrays (.npz: `rl.train`'s) and ONNX graphs; TorchScript, which
 * is a program, only with --rl-trust; and nothing that is unpickled (a Stable-Baselines3 zip). The robot result carries
 * the rl_policy* fields, the file's SHA-256 as its revision; --rl-revision holds a run to one.
 */

import type { ChildProcess } from "node:child_process";
import { existsSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import type { AgentToolResult } from "@earendil-works/pi-agent-core";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { cudaDevice, deployment, python, servicesDir } from "../infra/config.ts";
import { NdArray, RpcClient } from "../infra/rpc.ts";
import { startService } from "../infra/service-process.ts";
import type { RunInput, RunWatch } from "../planner/replan.ts";
import { type Json, servicesEnv, shutdown } from "../robot.ts";
import type { RobotTool } from "./xpolicy.ts";

/** Session entry per start and per `lerobot_act`. */
export const LEROBOT_ENTRY = "lerobot";
/** The most env steps one `lerobot_act` may run. */
export const MAX_STEPS = 1000;
/** What a robot supplies (see the module comment). */
export type LeRobotSpec = {
	/** The environment's own observation, unsummarised (the gym bridge's `env.observation`). */
	observe: (signal?: AbortSignal) => Promise<Json>;
	/** Apply one action the policy chose; throws when the environment refuses it. */
	act: (action: number[], signal?: AbortSignal) => Promise<void>;
	/** Why the policy must stop now (`success`, `episode_over`), else undefined. */
	over: () => "success" | "episode_over" | undefined;
	/** Env steps the episode has left: a call's default budget. */
	remaining: () => number;
	/** The size of one action the robot executes. */
	actionSize: () => number;
	/** The policy's task: the episode's instruction as the policy's own evaluation gives it ("" for none). */
	instruction: () => string;
	/**
	 * The episode's seed: each call's `policy.reset` seeds LeRobot's generators with it plus the call's index, so the
	 * first call samples as `lerobot-eval --seed <seed>` does in its first episode (undefined: not seeded).
	 */
	seed?: () => number | undefined;
	/** The tool's result after a run: the robot's observation with `extra` added. */
	present: (extra: Json) => Promise<AgentToolResult<unknown>>;
	/** Why no action may run now (the robot's refusal of its own motion tools), else undefined. */
	refuse?: () => string | undefined;
};
/** `policy.info` (services lerobot_policy_server). */
export type LeRobotInfo = {
	service: string;
	model: string;
	revision: string | null;
	rename: Record<string, string>;
	type: string;
	lerobot: string;
	device: string;
	inputs: Record<string, { type: string; shape: number[] }>;
	action: { shape: number[] };
	n_action_steps: number | null;
};
/** One `lerobot_act` run. */
export type LeRobotRun = {
	requested_steps: number;
	executed_steps: number;
	stop_reason: "success" | "episode_over" | "budget" | "replan";
	policy_ms: number;
	/** The seed `policy.reset` got (null: none). */
	seed: number | null;
};

/** What the loop below is told apart by: whose policy it runs. */
export type PolicyKind = {
	/** Its flags' prefix (`--<prefix>-policy`), and its fields' in the robot result. */
	prefix: "lerobot" | "rl";
	field: "lerobot" | "rl_policy";
	tool: "lerobot_act" | "rl_policy_act";
	entry: string;
	name: string;
	server: string;
	description: string;
};

const DESCRIPTION =
	"Run this run's learned LeRobot policy (--lerobot-policy) in closed loop: each step it reads the observation and applies the policy's action, for at most `steps` env steps (default: the steps the episode has left). It stops when the task succeeds or the episode ends, and shows the new observation. The policy starts fresh at each call.";

export const LEROBOT: PolicyKind = {
	prefix: "lerobot",
	field: "lerobot",
	tool: "lerobot_act",
	entry: LEROBOT_ENTRY,
	name: "LeRobot",
	server: "pi_embodied_services.components.lerobot_policy_server",
	description: DESCRIPTION,
};
export const RL_POLICY: PolicyKind = {
	prefix: "rl",
	field: "rl_policy",
	tool: "rl_policy_act",
	entry: "rl_policy",
	name: "RL",
	server: "pi_embodied_services.components.rl_policy_server",
	description:
		"Run this run's trained reinforcement-learning policy (--rl-policy) in closed loop: each step it reads the observation and applies the policy's action, for at most `steps` env steps (default: the steps the episode has left). It does the one task it was trained on and reads no instruction. It stops when the task succeeds or the episode ends, and shows the new observation.",
};

/** The venv `services/setup.sh lerobot-policy` makes in the services dir. */
export const LEROBOT_VENV = ".venv-lerobot-policy";

/**
 * LeRobot's Python: the deployment's python.lerobot_policy, else $PI_EMBODIED_LEROBOT_PYTHON, else the venv
 * setup.sh lerobot-policy made in the services dir when it is there, else the generic python.default and
 * $PI_EMBODIED_PYTHON (which a robot's env file sets to the robot's venv, where LeRobot rarely is).
 */
export function lerobotPython(pi: ExtensionAPI): string {
	const own = deployment(pi).python?.lerobot_policy?.trim() || process.env.PI_EMBODIED_LEROBOT_PYTHON?.trim();
	if (own) return own;
	const venv = join(servicesDir(pi), LEROBOT_VENV, "bin", "python");
	return existsSync(venv) ? venv : python(pi, "lerobot_policy");
}

/** `--lerobot-rename`: a JSON object of feature names (LeRobot's rename_map). */
export function parseRename(text: string): Record<string, string> {
	let value: unknown;
	try {
		value = JSON.parse(text.trim() || "{}");
	} catch (err) {
		throw new Error(`--lerobot-rename is not JSON: ${(err as Error).message}`);
	}
	if (
		typeof value !== "object" ||
		value === null ||
		Array.isArray(value) ||
		!Object.values(value).every((v) => typeof v === "string")
	)
		throw new Error('--lerobot-rename must be a JSON object of names, e.g. {"observation.obs": "observation.state"}');
	return value as Record<string, string>;
}

/** One action off the wire: finite numbers (the server sends float32 [action_dim]). */
export function actionValues(raw: unknown, size: number): number[] {
	const values = raw instanceof NdArray ? raw.toArray() : Array.isArray(raw) ? raw.map(Number) : undefined;
	if (!values || values.length !== size || !values.every(Number.isFinite))
		throw new Error(`the policy returned no ${size} finite action values`);
	return values;
}

const sameRename = (a: Record<string, string>, b: Record<string, string>) =>
	JSON.stringify(Object.entries(a).sort()) === JSON.stringify(Object.entries(b).sort());

function lerobotFlags(pi: ExtensionAPI) {
	pi.registerFlag("lerobot-policy", {
		type: "string",
		default: "",
		description:
			"LeRobot policy checkpoint (a Hugging Face repo id or a local pretrained_model dir): adds lerobot_act (empty = off)",
	});
	pi.registerFlag("lerobot-revision", {
		type: "string",
		default: "",
		description: "Hub commit of --lerobot-policy (default: its main branch; the result records the commit)",
	});
	pi.registerFlag("lerobot-rename", {
		type: "string",
		default: "",
		description: "JSON object renaming the observation's features for the checkpoint (LeRobot's rename_map)",
	});
	pi.registerFlag("lerobot-device", {
		type: "string",
		default: "",
		description: "torch device of the policy (default: the checkpoint's, cuda when there is one)",
	});
	pi.registerFlag("lerobot-url", {
		type: "string",
		default: "",
		description: "Attach to a running lerobot_policy_server (http endpoint) instead of starting one",
	});
}

function rlFlags(pi: ExtensionAPI) {
	pi.registerFlag("rl-policy", {
		type: "string",
		default: "",
		description:
			"Trained RL policy (an .npz or .onnx file, or a training job's directory): adds rl_policy_act (empty = off)",
	});
	pi.registerFlag("rl-revision", {
		type: "string",
		default: "",
		description: "SHA-256 the file of --rl-policy must have (the result records it either way)",
	});
	pi.registerFlag("rl-trust", {
		type: "boolean",
		default: false,
		description: "Also load a TorchScript --rl-policy, which is a program: only for a file you trust as one",
	});
	pi.registerFlag("rl-url", {
		type: "string",
		default: "",
		description: "Attach to a running rl_policy_server (http endpoint) instead of starting one",
	});
}

export function lerobot(
	pi: ExtensionAPI,
	spec: LeRobotSpec | (() => LeRobotSpec | undefined),
	tool: RobotTool,
	/** --replan-every (../planner/replan.ts): watch one `lerobot_act`. */
	watchRun?: (tool: string, input: RunInput) => Promise<RunWatch | undefined>,
	kind: PolicyKind = LEROBOT,
) {
	const rl = kind.prefix === "rl";
	if (rl) rlFlags(pi);
	else lerobotFlags(pi);
	const current = () => (typeof spec === "function" ? spec() : spec);
	const flag = (key: string) => String(pi.getFlag(`${kind.prefix}-${key}`) ?? "").trim();
	const on = () => flag("policy") !== "" || flag("url") !== "";
	/** The policy as the server is given it: an RL policy is a path here, and the server runs in the services dir. */
	const named = () => (rl && flag("policy") ? resolve(flag("policy")) : flag("policy"));
	let server: { rpc: RpcClient; key: string; proc?: ChildProcess; log?: string } | undefined;
	let stopping = false;
	let session: { info: LeRobotInfo; calls: number; steps: number } | undefined;

	/** The policy server for these flags: attached, the one already started for them, or a new one. */
	async function ensureServer(rename: Record<string, string>): Promise<RpcClient> {
		const url = flag("url");
		if (url) {
			if (server?.key !== `url ${url}`) {
				server = { rpc: new RpcClient(url), key: `url ${url}` };
				await server.rpc.ready(60_000);
			}
			return server.rpc;
		}
		const args = [
			"-m",
			kind.server,
			"--policy",
			named(),
			...(flag("revision") ? [rl ? "--sha256" : "--revision", flag("revision")] : []),
			...(rl && pi.getFlag("rl-trust") === true ? ["--trust"] : []),
			...(Object.keys(rename).length ? ["--rename", JSON.stringify(rename)] : []),
			...(flag("device") ? ["--device", flag("device")] : []),
			// The deployment's GPU (PI_EMBODIED_CUDA_DEVICE, else its cuda_device), as the env servers get it.
			...(!rl && cudaDevice(pi) ? ["--cuda-device", cudaDevice(pi)] : []),
		];
		const key = JSON.stringify(args);
		const live = server?.proc && server.proc.exitCode === null && server.proc.signalCode === null;
		if (live && server && server.key === key) return server.rpc;
		if (server?.proc) await shutdown(server.proc, server.rpc);
		const root = servicesDir(pi);
		const owned = startService({
			python: rl ? python(pi, "rl_policy", ["PI_EMBODIED_RL_PYTHON"]) : lerobotPython(pi),
			args,
			cwd: root,
			env: servicesEnv({ root, python: "" }),
			log: (port) => join(tmpdir(), `pi-embodied-${kind.field.replace("_", "-")}-${port}.log`),
			// A first run downloads the checkpoint and builds the policy on the GPU.
			readyMs: 900_000,
		});
		server = { rpc: owned.rpc, key, proc: owned.proc };
		if (!stopping) {
			stopping = true;
			// A child with open pipes keeps pi's event loop alive, so pi would never exit without this.
			pi.on("session_shutdown", async () => {
				const s = server;
				server = undefined;
				if (s?.proc) await shutdown(s.proc, s.rpc);
			});
		}
		server.log = await owned.ready;
		return owned.rpc;
	}

	/**
	 * `lerobot_act`'s loop for at most `steps` env steps (default: the steps the episode has left, at most MAX_STEPS).
	 * The tool bounds `steps` by MAX_STEPS; a run without the planner (the robot's handle) may pass any budget, so the
	 * policy runs a long episode in one go, never reset in between.
	 */
	async function run(steps?: number, signal?: AbortSignal, watched = false): Promise<LeRobotRun> {
		const s = current();
		const rpc = server?.rpc;
		if (!session || !s || !rpc) throw new Error(`${kind.tool} needs --${kind.prefix}-policy (see the session start)`);
		const live = session;
		if (steps !== undefined && !(Number.isInteger(steps) && steps >= 1))
			throw new Error(`steps must be a whole number of at least 1, not ${steps}`);
		const budget = steps ?? Math.min(s.remaining(), MAX_STEPS);
		if (!(budget > 0)) throw new Error("the episode has no env step left for the policy");
		const size = s.actionSize();
		const task = s.instruction();
		const base = s.seed?.();
		const seed = base === undefined ? null : (base + live.calls) % 2 ** 32;
		await rpc.call("policy.reset", seed === null ? {} : { seed }, 30_000, [], signal);
		let executed = 0;
		let stop: LeRobotRun["stop_reason"] = "budget";
		let policyMs = 0;
		let error: string | undefined;
		const w = watched ? await watchRun?.(kind.tool, { instruction: task }) : undefined;
		try {
			while (executed < budget) {
				const why = s.over();
				if (why) {
					stop = why;
					break;
				}
				if (signal?.aborted) throw new Error(`${kind.tool} interrupted`);
				const obs = await s.observe(signal);
				const t0 = performance.now();
				const raw = await rpc.call<unknown>("policy.select_action", {}, 120_000, [obs, task], signal);
				policyMs += performance.now() - t0;
				await s.act(actionValues(raw, size), signal);
				executed++;
				if (executed < budget && !s.over() && (await w?.after(executed))) {
					stop = "replan";
					break;
				}
			}
			if (stop === "budget" && s.over()) stop = s.over() as LeRobotRun["stop_reason"];
		} catch (err) {
			error = err instanceof Error ? err.message : String(err);
			throw err;
		} finally {
			// The steps taken moved the environment, also when an error or an interrupt ended the call.
			live.calls++;
			live.steps += executed;
			pi.appendEntry(kind.entry, {
				kind: "act",
				requested_steps: budget,
				executed_steps: executed,
				stop_reason: error === undefined ? stop : "error",
				policy_ms: Math.round(policyMs),
				seed,
				...(error === undefined ? {} : { error }),
			});
		}
		return {
			requested_steps: budget,
			executed_steps: executed,
			stop_reason: stop,
			policy_ms: Math.round(policyMs),
			seed,
			...w?.fields(),
		};
	}

	/** Registered at the first start with a policy (off registers nothing). */
	let registered = false;
	const register = () =>
		tool(
			kind.tool,
			kind.description,
			Type.Object({
				steps: Type.Optional(
					Type.Integer({
						minimum: 1,
						maximum: MAX_STEPS,
						description: "Env steps at most (default: the steps the episode has left)",
					}),
				),
			}),
			async ({ steps }, signal) => {
				if (steps !== undefined && !(Number.isInteger(steps) && steps >= 1 && steps <= MAX_STEPS))
					throw new Error(`steps must be a whole number from 1 to ${MAX_STEPS}, not ${steps}`);
				const s = current();
				// The robot's own refusal (a solved or ended episode) answers as its motion tools do.
				const why = s?.refuse?.();
				if (s && why) return s.present({ error: why });
				const done = await run(steps, signal, true);
				// `run` throws without a spec: one is there.
				return (current() as LeRobotSpec).present({ [kind.field]: done });
			},
		);

	return {
		/** Start or attach the policy server (with a policy) and name the tool to activate. Throws when it cannot run. */
		async start(): Promise<string[]> {
			session = undefined;
			const rename = parseRename(flag("rename"));
			if (!on()) {
				const stray = ["revision", "rename", "device"].filter((f) => flag(f));
				if (rl && pi.getFlag("rl-trust") === true) stray.push("trust");
				if (stray.length)
					throw new Error(
						`${stray.map((f) => `--${kind.prefix}-${f}`).join(", ")} configure --${kind.prefix}-policy: it needs one`,
					);
				return [];
			}
			const s = current();
			if (!s) throw new Error(`--${kind.prefix}-policy: this robot has no ${kind.name} observation`);
			if (!registered) {
				registered = true;
				register();
			}
			const rpc = await ensureServer(rename);
			const info = await rpc.call<LeRobotInfo>("policy.info", {}, 30_000);
			// An attached server must be the checkpoint the flags name.
			const asked = named();
			const differs = [
				asked && info.model !== asked ? `policy ${info.model} (flags: ${asked})` : "",
				flag("revision") && info.revision !== flag("revision")
					? `revision ${info.revision} (flags: ${flag("revision")})`
					: "",
				!sameRename(info.rename ?? {}, rename) ? `rename ${JSON.stringify(info.rename)}` : "",
				// A server this module starts gets the flag; an attached one runs where it was started.
				flag("url") && flag("device") && info.device !== flag("device")
					? `device ${info.device} (flags: ${flag("device")})`
					: "",
			].filter(Boolean);
			if (differs.length)
				throw new Error(`the ${kind.name} policy server runs ${differs.join(", ")}, not what the flags ask for`);
			const want = info.action.shape.reduce((a, b) => a * b, 1);
			if (want !== s.actionSize())
				throw new Error(
					`${info.model} predicts ${want} action values, but this robot's action has ${s.actionSize()}: it was trained for another environment`,
				);
			const check = await rpc.call<{ ok: boolean; problems: string[]; provided: Record<string, number[]> }>(
				"policy.check",
				{ obs: await s.observe() },
				60_000,
			);
			if (!check.ok) {
				const provided = Object.entries(check.provided)
					.map(([k, v]) => `${k} [${v.join(", ")}]`)
					.join(", ");
				throw new Error(
					`the observation does not fit ${info.model}: ${check.problems.join("; ")}. The environment gives ${provided || "nothing"}${rl ? "" : "; --lerobot-rename maps names"}.`,
				);
			}
			session = { info, calls: 0, steps: 0 };
			pi.appendEntry(kind.entry, { kind: "start", ...info, ...(server?.log ? { server_log: server.log } : {}) });
			return [kind.tool];
		},
		run,
		/** Whether this episode has a policy (--lerobot-policy, after `start`). */
		connected: () => session !== undefined,
		/** The robot result's lerobot fields (none without a policy). */
		result: (): Json =>
			session
				? {
						[kind.field]: session.info.model,
						[`${kind.field}_revision`]: session.info.revision,
						[`${kind.field}_type`]: session.info.type,
						...(rl ? {} : { lerobot_version: session.info.lerobot }),
						[`${kind.field}_calls`]: session.calls,
						[`${kind.field}_steps`]: session.steps,
					}
				: {},
	};
}
