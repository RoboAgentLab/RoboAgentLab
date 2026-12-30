/**
 * When the planner decides again while a long action runs: a policy skill that runs chunk after chunk (`pi0_pick`,
 * `openvla_act`, `rldx_*`, `lingbot_act`, `vla_grasp`, `xpolicy_act`, `lerobot_act`, `rl_policy_act`) or a program (`run_code`). Without
 * these flags it decides once per result, when the action ends by itself. The other two moments, both off by default:
 *
 *   --replan-every steps:<N> | chunks:<N>   the running call has taken N env steps, or run N of the policy's chunks
 *   --replan-on stall[:<K>][,monitor]       a signal: the robot has not moved for K env steps (default 40), or the
 *                                           monitor (./monitor.ts), a vision model beside the policy, says stop
 *
 * When one fires, the call ends at its next env step and its result says why (`replan`: the trigger, one sentence, the
 * steps and chunks run) beside the robot's new observation. Nothing is sent to the robot again: what runs next is the
 * planner's next call. A stop cuts what is left of a chunk: `steps:<N>` sends no more of it than fits; a monitor's stop
 * asks the env server to stop the chunk in flight, as an operator's does, and waits for its result, so the steps it
 * took are known. A program stops at its next primitive call once its env steps are spent (the server's `max_steps`).
 *
 * Which signal a tool takes is the robot's declaration (`replan` in its spec). The start is refused when no active
 * tool can be stopped, or an active one that can be cannot take the signal asked for: a flag never does nothing.
 *
 * Each stop is a `replan` session entry and each remark of the monitor a `replan_alert`; the result counts them
 * (`replan_*`), and what the monitor's looks cost goes to --max-cost.
 */

import type { ImageContent, TextContent } from "@earendil-works/pi-ai";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { auxModel } from "../infra/config.ts";
import { encodePng } from "../infra/png.ts";
import type { NdArray, RpcClient } from "../infra/rpc.ts";
import { askVlm, parseJson, VLM_COST_EVENT, type VlmPrompt } from "../modes/units/vlm.ts";
import { type Alert, type Look, noLooks, stopSentence, type Watch, watchFrames } from "./monitor.ts";

export const REPLAN_EVERY = "replan-every";
export const REPLAN_ON = "replan-on";
/** Session entries: a stop, and what the monitor remarked. */
export const REPLAN_ENTRY = "replan";
export const REPLAN_ALERT_ENTRY = "replan_alert";

/** Env steps without motion that count as a stall when `stall` names no number. */
export const STALL_STEPS = 40;
/** Motion below these is none: RLDX's settle rule (12 mm, 3 mm of a finger; ../robots/robocasa) and 0.1 rad of a turn. */
export const STILL_M = 0.012;
export const STILL_GRIPPER = 0.003;
export const STILL_RAD = 0.1;
/** One look's deadline, s. */
export const LOOK_TIMEOUT_S = 60;

export type Trigger = "steps" | "chunks" | "stall" | "monitor";
/** What a tool's run can be stopped on; every one of them stops on `steps`. */
export type Signals = { chunks?: boolean; stall?: boolean; monitor?: boolean };
/** A loop that counts its chunks, reads the robot's pose and shows its cameras. */
export const EVERY_SIGNAL: Signals = { chunks: true, stall: true, monitor: true };
export type Every = { unit: "steps" | "chunks"; n: number };
export type On = { stall?: number; monitor: boolean };

const whole = (s: string) => (/^[1-9]\d{0,6}$/.test(s) ? Number(s) : undefined);

/** `--replan-every`: undefined for `result` (the default) and a string for a value that is none of them. */
export function parseEvery(value: string): Every | undefined | string {
	const v = value.trim();
	if (v === "" || v === "result") return undefined;
	const [unit, count, ...rest] = v.split(":");
	const n = whole(count ?? "");
	if ((unit !== "steps" && unit !== "chunks") || n === undefined || rest.length)
		return `--${REPLAN_EVERY} ${v}: must be result, steps:<N> or chunks:<N>, N a whole number of at least 1`;
	return { unit, n };
}

/** `--replan-on`: undefined for none, a string for a value that is none. */
export function parseOn(value: string): On | undefined | string {
	const v = value.trim();
	if (v === "") return undefined;
	const wrong = `--${REPLAN_ON} ${v}: must be stall, stall:<K> (K env steps, at least 1), monitor, or stall and monitor with a comma between`;
	const on: On = { monitor: false };
	for (const part of v.split(",").map((s) => s.trim())) {
		if (part === "monitor" && !on.monitor) on.monitor = true;
		else if (part === "stall" && on.stall === undefined) on.stall = STALL_STEPS;
		else if (part.startsWith("stall:") && on.stall === undefined) {
			const k = whole(part.slice("stall:".length));
			if (k === undefined) return wrong;
			on.stall = k;
		} else return wrong;
	}
	return on;
}

/** Where the robot is: each arm's pose (and a moving base's), in metres, and each gripper's opening. */
export type RobotState = { poses: { xyz: number[]; quat?: number[] }[]; grippers: number[] };

/** The quaternion of an axis-angle vector (LIBERO's and Pi0.5's state). */
export function quatOf(rotation: number[]): number[] {
	const angle = Math.hypot(...rotation);
	return angle < 1e-9
		? [1, 0, 0, 0]
		: [Math.cos(angle / 2), ...rotation.map((v) => (v / angle) * Math.sin(angle / 2))];
}

/** Whether `b` is somewhere else than `a`. */
export function moved(a: RobotState, b: RobotState): boolean {
	if (a.poses.length !== b.poses.length || a.grippers.length !== b.grippers.length) return true;
	const far = a.poses.some((p, i) => {
		const q = b.poses[i];
		if (Math.hypot(...p.xyz.map((v, k) => v - q.xyz[k])) >= STILL_M) return true;
		if (!p.quat || !q.quat) return false;
		const dot = Math.abs(p.quat.reduce((s, v, k) => s + v * (q.quat as number[])[k], 0));
		const norm = Math.hypot(...p.quat) * Math.hypot(...q.quat);
		return norm > 0 && 2 * Math.acos(Math.min(1, dot / norm)) >= STILL_RAD;
	});
	return far || a.grippers.some((g, i) => Math.abs(g - b.grippers[i]) >= STILL_GRIPPER);
}

/**
 * The stall rule: the robot is where it was `k` env steps ago or more. The place compared against moves on only when
 * the robot leaves it, so one that trembles on the spot is stalled and one that creeps is not.
 */
export function stallTracker(k: number, start: RobotState) {
	let at = start;
	let since = 0;
	return (steps: number, now: RobotState): number | undefined => {
		if (moved(at, now)) {
			at = now;
			since = steps;
		}
		return steps - since >= k ? steps - since : undefined;
	};
}

/** A camera picture, [H, W, 3] uint8. */
export type View = { name: string; image: Pick<NdArray, "data" | "shape"> };
type Maybe<T> = T | Promise<T>;
export type RunInput = {
	/** What the policy was told; a function is asked only under `monitor`. */
	instruction: string | (() => Maybe<string>);
	/** Read only under `stall`. */
	state?: () => Maybe<RobotState>;
	/** Read only under `monitor`. */
	views?: () => Maybe<View[]>;
};
export type Stop = { trigger: Trigger; reason: string; env_steps: number; chunks: number };

/** One running call as its loop sees it. */
export type RunWatch = {
	/** Env steps the call may still take: a chunk is sent no longer than this. */
	left(): number;
	/** The monitor said stop: send nothing more. */
	halted(): boolean;
	/** The loop should come back after each env step, where it can, not after each chunk. */
	readonly everyStep: boolean;
	/** Await a chunk that is one RPC on `rpc`; a monitor's stop meanwhile asks that server to stop it. */
	running<T>(rpc: Pick<RpcClient, "interrupt">, chunk: () => Promise<T>): Promise<T>;
	/** The call has taken `steps` env steps in all, and `chunk` when the last ended one of the policy's: why it ends here. */
	after(steps: number, chunk?: boolean): Promise<Stop | undefined>;
	/** The call is over, however it ended. */
	end(): Promise<void>;
	/** What its result adds: `replan` when it was stopped here, `monitor` for the monitor's last remark. */
	fields(): Record<string, unknown>;
};

type Frame = { step: number; views: View[] };

/** The monitor's question about a running policy (the levels and the rules of MotorMind's, ../modes/motormind/prompts). */
export function lookPrompt(
	task: string,
	tool: string,
	instruction: string,
	before: Frame,
	now: Frame,
): { prompt: VlmPrompt; images: ImageContent[] } {
	const shown = [
		...before.views.map((v) => ({ v, when: "at the start of the call" })),
		...now.views.map((v) => ({ v, when: `newest, after ${now.step} env steps` })),
	];
	const text = `TASK: ${task}

THE CALL THAT IS RUNNING: ${tool}
WHAT THE POLICY WAS TOLD: ${instruction}

PICTURES (in this order):
${shown.map(({ v, when }) => `- ${v.name} (${when})`).join("\n")}

Return only: {"level": "fine" | "attention" | "stop", "finding": "on_course" | "wrong_object" | "wrong_direction" | "dropped" | "obstacle" | "scene_changed" | "unsure", "because": "one sentence", "identity": "it reads '...', or empty when you read no text"}
No other keys.`;
	return {
		prompt: {
			system: `You monitor a robot while a learned policy carries out one instruction, and you say whether the policy may go on. Someone else plans the task and decides when it is finished: you do neither. You answer with one JSON object and nothing else.

The three levels:
- "fine": nothing needs attention. This is the usual answer, also when the instruction already looks carried out.
- "attention": something looks wrong, but it can still work out. The policy keeps going; your remark is passed on to the planner.
- "stop": going on would waste the call or do harm. The robot stops and the planner decides again. Say it when the arm works on something else than the instruction names, has lost what it was carrying, presses against or knocks over something, or keeps going away from where it should be, or when the scene changed so much that the instruction no longer makes sense.

How to look:
- Compare the newest pictures with the ones from the start of the call, and report only what you can point at in them.
- A small first move, a detour, or going up again after closing on nothing is ordinary work, not a wrong direction.
- Stopping throws away the rest of the call. When you are not sure, do not stop it.`,
			content: [{ type: "text", text } satisfies TextContent],
		},
		images: shown.map(({ v }) => ({
			type: "image" as const,
			data: encodePng(v.image.data, v.image.shape[1], v.image.shape[0]).toString("base64"),
			mimeType: "image/png",
		})),
	};
}

export type ReplanOptions = {
	/** Each policy skill the robot can stop, and on what: `run_code` is `program`'s. */
	tools: () => Record<string, Signals>;
	/** The name of the program tool, and whether the env server counts a program's env steps; undefined without code mode. */
	program: () => { tool: string; counted: boolean } | undefined;
	/** MotorMind mode is on: it has its own monitor. */
	motormind: () => boolean;
	task: () => string;
	ctx: () => ExtensionContext | undefined;
};

export function replan(pi: ExtensionAPI, o: ReplanOptions) {
	pi.registerFlag(REPLAN_EVERY, {
		type: "string",
		default: "result",
		description:
			"When the planner decides again while a policy skill or a program runs: result (when the call ends) | steps:<N> (after N env steps of it) | chunks:<N> (after N of the policy's action chunks)",
	});
	pi.registerFlag(REPLAN_ON, {
		type: "string",
		default: "",
		description: `Also decide again on a signal while a policy skill runs: stall[:<K>] (the robot has not moved for K env steps, default ${STALL_STEPS}) and/or monitor (a vision model beside the policy says stop; --aux-model or the deployment's aux.verify, else the session's model), with a comma between; default none`,
	});
	const flag = (name: string) => String(pi.getFlag(name) ?? "");
	const every = () => {
		const e = parseEvery(flag(REPLAN_EVERY));
		return typeof e === "string" ? undefined : e;
	};
	const on = () => {
		const s = parseOn(flag(REPLAN_ON));
		return typeof s === "string" ? undefined : s;
	};
	const named = () =>
		[...(every() ? [`--${REPLAN_EVERY}`] : []), ...(on() ? [`--${REPLAN_ON}`] : [])].join(" and ") || undefined;

	let stops: Record<Trigger, number> = { steps: 0, chunks: 0, stall: 0, monitor: 0 };
	let looks = noLooks();
	let cost = 0;
	pi.on("session_start", () => {
		stops = { steps: 0, chunks: 0, stall: 0, monitor: 0 };
		looks = noLooks();
		cost = 0;
	});
	function fired(tool: string, stop: Stop) {
		stops[stop.trigger]++;
		pi.appendEntry(REPLAN_ENTRY, { tool, ...stop });
	}
	const spent = (n: number, unit: string) =>
		`${n} ${unit} of this call have run (--${REPLAN_EVERY} ${flag(REPLAN_EVERY).trim()})`;

	async function ask(tool: string, input: RunInput, before: Frame, f: Frame, signal: AbortSignal): Promise<Look> {
		const ctx = o.ctx();
		if (!ctx) return { kind: "failed" };
		const told = typeof input.instruction === "string" ? input.instruction : await input.instruction();
		const { prompt, images } = lookPrompt(o.task(), tool, told, before, f);
		const signals = ctx.signal ? [signal, ctx.signal] : [signal];
		try {
			const r = await askVlm(
				ctx,
				auxModel(pi, "verify"),
				pi.getThinkingLevel(),
				prompt,
				images,
				AbortSignal.any(signals),
				{ deadlineMs: LOOK_TIMEOUT_S * 1000 },
			);
			cost += r.cost;
			pi.events.emit(VLM_COST_EVENT, r.cost);
			const json = parseJson(r.text);
			return json === undefined ? { kind: "unreadable" } : { kind: "reply", json };
		} catch {
			return { kind: signals.some((s) => s.aborted) ? "aborted" : "failed" };
		}
	}

	return {
		/** Whether a signal is watched for (`loop/monitor`). */
		monitoring: () => on() !== undefined,
		/** The env steps a program may take (`code.run`'s `max_steps`), or undefined. */
		programSteps: () => {
			const e = every();
			return e?.unit === "steps" ? e.n : undefined;
		},
		/** A program was stopped at its env steps: what its result adds. */
		programStopped(tool: string, steps: number): Record<string, unknown> {
			const stop: Stop = { trigger: "steps", reason: spent(steps, "env steps"), env_steps: steps, chunks: 0 };
			fired(tool, stop);
			return { replan: stop };
		},

		/** Why the robot must not start with these flags, else undefined. */
		configError(): string | undefined {
			const e = parseEvery(flag(REPLAN_EVERY));
			if (typeof e === "string") return e;
			const s = parseOn(flag(REPLAN_ON));
			if (typeof s === "string") return s;
			const which = named();
			if (!which) return undefined;
			if (o.motormind())
				return `${which} cannot run in MotorMind mode (the mission decides after every action, and --mm-monitor is its monitor); drop it`;
			for (const alone of ["vla-alone", "code-oracle"])
				if (flag(alone).trim())
					return `${which} cannot run with --${alone} (it runs without a planner: nobody decides again); drop one`;
			return undefined;
		},
		/** The same, once the robot is up and its tools are known. */
		startError(active: readonly string[]): string | undefined {
			const which = named();
			if (!which) return undefined;
			const e = every();
			const s = on();
			const policies = Object.entries(o.tools()).filter(([t]) => active.includes(t));
			const p = o.program();
			const program = p && active.includes(p.tool) ? p : undefined;
			if (!policies.length && !program)
				return `${which}: no tool of this run can be stopped while it runs (a policy skill or run_code); mount one or drop it`;
			const asked: [string, boolean, (x: Signals) => boolean | undefined][] = [
				[`--${REPLAN_EVERY} chunks`, e?.unit === "chunks", (x) => x.chunks],
				[`--${REPLAN_ON} stall`, s?.stall !== undefined, (x) => x.stall],
				[`--${REPLAN_ON} monitor`, s?.monitor === true, (x) => x.monitor],
			];
			for (const [what, wanted, takes] of asked) {
				if (!wanted) continue;
				const cannot = policies.filter(([, x]) => !takes(x)).map(([t]) => t);
				if (program) cannot.push(program.tool);
				if (cannot.length) return `${what} cannot stop ${cannot.join(", ")} while it runs; drop one or the other`;
			}
			if (e?.unit === "steps" && program && !program.counted)
				return `--${REPLAN_EVERY} steps cannot stop ${program.tool} here: this env server does not count the env steps of a program (its code.preflight says max_steps when it does); drop one`;
			const ref = auxModel(pi, "verify");
			const ctx = o.ctx();
			if (s?.monitor && ctx) {
				const slash = ref.indexOf("/");
				const m = ref ? ctx.modelRegistry.find(ref.slice(0, slash), ref.slice(slash + 1)) : ctx.model;
				if (!m)
					return `--${REPLAN_ON} monitor: ${ref ? `unknown model ${ref}` : "no model is selected"} (--aux-model names the monitor's)`;
				if (m.input && !m.input.includes("image"))
					return `--${REPLAN_ON} monitor needs a model that reads images, and ${m.provider}/${m.id} does not: name one with --aux-model`;
			}
			return undefined;
		},

		/** Watch one call of a policy skill; undefined when no flag is on, and the loop then runs as it always did. */
		async watch(tool: string, input: RunInput): Promise<RunWatch | undefined> {
			const e = every();
			const s = on();
			if (!e && !s) return undefined;
			let steps = 0;
			let chunks = 0;
			let stop: Stop | undefined;
			let halt: string | undefined;
			let inFlight: Pick<RpcClient, "interrupt"> | undefined;
			let interrupting: Promise<void> | undefined;
			let going = true;
			const start = s?.stall !== undefined && input.state ? await input.state() : undefined;
			if (start && !start.poses.length)
				throw new Error(
					`${tool}: --${REPLAN_ON} stall needs the end effector's pose, which this robot's observation does not carry; nothing moved`,
				);
			const stalled = start && s?.stall !== undefined ? stallTracker(s.stall, start) : undefined;
			let frames: Watch<Frame> | undefined;
			const see = async () => {
				if (frames && input.views) frames.see({ step: steps, views: await input.views() });
			};
			if (s?.monitor && input.views) {
				frames = watchFrames<Frame>({
					clock: (f) => (f.views.length ? f.step : undefined),
					look: (before, f, signal) => ask(tool, input, before, f, signal),
					over: () => !going || halt !== undefined,
					acting: () => going,
					stop: (r) => {
						halt = stopSentence(r, "the policy");
						if (inFlight) interrupting = inFlight.interrupt();
					},
					counts: looks,
					onAlert: (a: Alert) => pi.appendEntry(REPLAN_ALERT_ENTRY, { tool, ...a }),
				});
				await see();
			}
			return {
				everyStep: frames !== undefined,
				left: () => (e?.unit === "steps" ? Math.max(e.n - steps, 0) : Number.POSITIVE_INFINITY),
				halted: () => halt !== undefined,
				async running(rpc, chunk) {
					inFlight = rpc;
					try {
						return await chunk();
					} finally {
						inFlight = undefined;
						// The server has taken the stop before another call is sent, which it could otherwise hit.
						await interrupting;
					}
				},
				async after(total, chunk = false) {
					if (stop) return stop;
					steps = total;
					if (chunk) chunks++;
					const still = stalled && input.state ? stalled(steps, await input.state()) : undefined;
					if (halt === undefined) await see();
					const why: [Trigger, string] | undefined =
						halt !== undefined
							? ["monitor", halt]
							: still !== undefined
								? ["stall", `the robot has not moved for ${still} env steps (--${REPLAN_ON} stall)`]
								: e?.unit === "steps" && steps >= e.n
									? ["steps", spent(steps, "env steps")]
									: e?.unit === "chunks" && chunks >= e.n
										? ["chunks", spent(chunks, "chunks")]
										: undefined;
					if (why) {
						stop = { trigger: why[0], reason: why[1], env_steps: steps, chunks };
						if (why[0] === "monitor") looks.stopped_attempts++;
						fired(tool, stop);
					}
					return stop;
				},
				async end() {
					going = false;
					await frames?.end();
				},
				fields() {
					const a = frames?.alert();
					return {
						...(stop ? { replan: stop } : {}),
						...(a && stop?.trigger !== "monitor"
							? { monitor: { level: a.level, finding: a.finding, because: a.because } }
							: {}),
					};
				},
			};
		},

		/** The result's fields (none without the flags). */
		result: (): Record<string, unknown> =>
			named()
				? {
						replan_stops: { ...stops },
						...(on()?.monitor
							? { replan_monitor: { ...looks }, replan_monitor_cost_usd: Number(cost.toFixed(6)) }
							: {}),
					}
				: {},
	};
}
export type Replan = ReturnType<typeof replan>;
