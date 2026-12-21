/**
 * `act/controller` as records (./records.ts): a controller job's rides are a `trajectories` record, and their
 * verdicts an `eval_report` when the environment judged every one. The job's account names the composition that
 * ran, so the record says it whether or not the rides were judged, and the report takes its composition from there.
 *
 * The job (`python -m pi_embodied_services.utils.controller_exec`) rides a controller program, Python text whose
 * `step(obs)` is called once per control tick, on a gymnasium environment made as the gym bridge makes one, with no
 * language model. The program is someone else's code: it runs in the services' sandbox (`rl/sandbox.py`), and the
 * job replays its actions outside it, so the returns, the ends and the limit counts of the account are not the
 * program's to report. It writes a directory: `controller.json`, `controller.py` (the program), `actions.npz` (the
 * actions that ran and where each came from) and the limits file when one held the actions. This module checks the
 * job's arguments before the interpreter starts, reads such a directory, whoever ran the job and wherever, and
 * refuses one whose files are not the ones `controller.json` names (their SHA-256 are checked against the bytes
 * beside it).
 */

import { existsSync, readFileSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import { isDeepStrictEqual } from "node:util";
import type { EvalReport } from "./eval-report.ts";
import type { JobComposition } from "./mpc.ts";
import { type Artifact, makeArtifact } from "./records.ts";
import { jobReport } from "./rl-report.ts";
import { type Evaluation, sha256 } from "./rl-train.ts";

/** What becomes of an answer that missed its deadline: it runs on the next free tick, or not at all. */
export const LATE = ["apply", "drop"] as const;
export const LIMIT_MODES = ["refuse", "clamp"] as const;
/** How a ride ends; the last three are the program's side of it and carry a reason. */
export const ENDS = ["terminated", "truncated", "max_steps", "error", "action", "limits"] as const;
const WITH_REASON: readonly unknown[] = ["error", "action", "limits"];

/**
 * What is wrong with how a ride is said to have ended, or undefined. `limitsMode` is the mode of the job's limits,
 * null without a limits file.
 *
 * The one statement of these rules on this side (`runError` holds every ride of an account to it). The job's
 * `end_error` in `utils/controller_exec.py` states the same for what it writes, and both are run on the cases of
 * `test/fixtures/controller-ends.json`, so the job writes no account this reader refuses.
 */
export function endError(ended: unknown, reason: unknown, limitsMode: unknown): string | undefined {
	if (!(ENDS as readonly unknown[]).includes(ended)) return `the end is not one of ${ENDS.join(", ")}`;
	if (reason !== null && !(typeof reason === "string" && reason !== "")) return "the reason is neither null nor text";
	// An end on the program's side is told with its reason; one the environment decided has none.
	if (WITH_REASON.includes(ended) === (reason === null)) return `the reason does not go with the end ${ended}`;
	if (ended === "limits" && limitsMode !== "refuse") return "the end is limits without limits that refuse";
	return undefined;
}
/** The longest program the job takes (the services' `rl/sandbox.py` PROGRAM_BYTES). */
export const PROGRAM_BYTES = 64 << 10;

/** Per ride, in seed order. */
const RIDE_COUNTS = ["late_ticks", "held_ticks", "overruns", "dropped", "clamped", "refused"] as const;
/** The totals the account sums, and the list each is the sum of. */
const TOTALS = ["late_ticks", "held_ticks", "clamped", "refused"] as const;

export type ControllerRun = {
	env: string;
	/** What the environment was made with (the gym bridge's `--kwargs`). */
	kwargs: Record<string, unknown>;
	imports: string[];
	/** The gym package the job loaded (`gymnasium 1.2.0`), or null when the environment brought none. */
	gym: string | null;
	/** `observation` is the space as it prints itself; `action` as the gym bridge reads it. */
	spaces: { observation: string; action: Record<string, unknown> };
	/** The program beside the account; `reset` says whether it defines `reset(obs)`. */
	controller: { file: string; sha256: string; reset: boolean };
	control: { hz: number; period_s: number; late: (typeof LATE)[number] };
	/** The limits file that held every action (`exec/safety`), copied beside the account; null without one. */
	limits: {
		file: string;
		sha256: string;
		mode: (typeof LIMIT_MODES)[number];
		bounds: Record<string, unknown>;
	} | null;
	seed: number;
	/** The step cap of a ride: `--max-steps`, else the environment's own limit. */
	max_steps: number;
	/** Per ride, in seed order, by the environment's own reward, from the replay outside the sandbox. */
	evaluation: Evaluation;
	success_from: "info" | null;
	/**
	 * Per ride: how it ended and why (a reason goes with `error`, `action` and `limits`), the ticks that ran no
	 * answer in time (`late_ticks`, of which `held_ticks` ran the previous action), the calls of `step` that took
	 * longer than the period, the late answers dropped, and what the limits did.
	 */
	rides: { ended: (typeof ENDS)[number][]; reasons: (string | null)[] } & Record<
		(typeof RIDE_COUNTS)[number],
		number[]
	>;
	totals: { ticks: number } & Record<(typeof TOTALS)[number], number>;
	/**
	 * Which isolation ran: the sandbox uid, or the waiver the operator set in its place. The sandbox does not cut
	 * the network (`network` is `open`). `timing` and `ride` say what is the sandboxed child's own word.
	 */
	isolation: {
		uid: number | null;
		waiver: string | null;
		network: "open";
		ride: "sandbox";
		evaluation: string;
		timing: "sandbox";
		seconds: number;
	};
	timing: {
		seconds: number;
		replay_seconds: number;
		step_calls: number;
		mean_step_seconds: number | null;
		max_step_seconds: number;
	};
	actions: { file: string; sha256: string };
	/** What ran, as the job wrote it from the fields above (`controllerComposition`). */
	composition: JobComposition;
};

const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const isNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const isCount = (v: unknown): v is number => Number.isSafeInteger(v) && (v as number) >= 0;
const isSha = (v: unknown) => typeof v === "string" && /^[0-9a-f]{64}$/.test(v);
const isFileName = (v: unknown) => typeof v === "string" && /^[\w.-]+$/.test(v) && !/^\.+$/.test(v);
const sum = (list: number[]) => list.reduce((a, b) => a + b, 0);

/** What is wrong with a `controller.json`'s content, or undefined. */
export function runError(r: unknown): string | undefined {
	if (!isObject(r)) return "not an object";
	if (typeof r.env !== "string" || !r.env) return "env is not a name";
	if (!isObject(r.kwargs)) return "kwargs is not a table";
	if (!Array.isArray(r.imports) || !r.imports.every((m) => typeof m === "string" && m))
		return "imports is not a list of module names";
	if (r.gym !== null && (typeof r.gym !== "string" || !r.gym)) return "gym is neither null nor a version";
	const sp = r.spaces;
	if (!isObject(sp) || typeof sp.observation !== "string" || !sp.observation)
		return "spaces.observation is not a description";
	if (!isObject(sp.action) || typeof sp.action.type !== "string" || !isCount(sp.action.size) || sp.action.size < 1)
		return "spaces.action is not a space with a type and a size";
	const c = r.controller;
	if (!isObject(c) || !isFileName(c.file)) return "controller.file is not a file name";
	if (!isSha(c.sha256)) return "controller.sha256 is not a SHA-256";
	if (typeof c.reset !== "boolean") return "controller.reset is not true or false";
	const k = r.control;
	if (!isObject(k) || !isNumber(k.hz) || k.hz <= 0) return "control.hz is not a rate above 0";
	// The period is the rate's own: a record must not name a deadline the ride was not held to.
	if (!isNumber(k.period_s) || Math.abs(k.period_s * k.hz - 1) > 1e-9) return "control.period_s is not 1 / control.hz";
	if (!(LATE as readonly unknown[]).includes(k.late)) return `control.late is not one of ${LATE.join(", ")}`;
	const lim = r.limits;
	if (lim !== null) {
		if (!isObject(lim) || !isFileName(lim.file)) return "limits is neither null nor a file's account";
		if (!isSha(lim.sha256)) return "limits.sha256 is not a SHA-256";
		if (!(LIMIT_MODES as readonly unknown[]).includes(lim.mode))
			return `limits.mode is not one of ${LIMIT_MODES.join(", ")}`;
		if (!isObject(lim.bounds) || Object.keys(lim.bounds).length === 0) return "limits.bounds sets no limit";
	}
	// Past 2^53 a JSON number is no longer the seed the job ran under.
	if (!isCount(r.seed)) return "seed is not a whole number from 0 to 2^53 - 1";
	if (!isCount(r.max_steps) || r.max_steps < 1) return "max_steps is not a count";
	const e = r.evaluation;
	if (!isObject(e) || !isCount(e.episodes) || e.episodes < 1) return "evaluation.episodes is not a count";
	if (!isNumber(e.mean_task_return)) return "evaluation.mean_task_return is not a number";
	if (e.success_rate !== null && !(isNumber(e.success_rate) && e.success_rate >= 0 && e.success_rate <= 1))
		return "evaluation.success_rate is neither null nor a rate";
	const perRide = (list: unknown, one: (v: unknown) => boolean): list is unknown[] =>
		Array.isArray(list) && list.length === e.episodes && list.every(one);
	if (!perRide(e.task_returns, isNumber)) return "evaluation.task_returns is not one value per episode";
	if (!perRide(e.lengths, (v) => isCount(v) && v <= (r.max_steps as number)))
		return "evaluation.lengths is not one count per episode, each within max_steps";
	if (!perRide(e.successes, (v) => v === null || typeof v === "boolean"))
		return "evaluation.successes is not one value per episode";
	const lengths = e.lengths as number[];
	if (r.success_from !== "info" && r.success_from !== null) return "success_from is not info or null";
	// The composition's judge is read from it, so it must say who judged exactly when someone did.
	if ((r.success_from === null) === e.successes.some((v) => v !== null))
		return "success_from does not name who judged exactly when an episode has a verdict";
	const rides = r.rides;
	if (!isObject(rides)) return "rides is not a table";
	if (!perRide(rides.ended, (v) => (ENDS as readonly unknown[]).includes(v)))
		return `rides.ended is not one of ${ENDS.join(", ")} per episode`;
	if (!perRide(rides.reasons, (v) => v === null || (typeof v === "string" && v !== "")))
		return "rides.reasons is not one reason or null per episode";
	for (const key of RIDE_COUNTS) if (!perRide(rides[key], isCount)) return `rides.${key} is not one count per episode`;
	const t = r.totals;
	if (!isObject(t)) return "totals is not a table";
	if (t.ticks !== sum(lengths)) return "totals.ticks is not the sum of evaluation.lengths";
	for (const key of TOTALS)
		if (t[key] !== sum(rides[key] as number[])) return `totals.${key} is not the sum of rides.${key}`;
	for (let i = 0; i < lengths.length; i++) {
		const of = (key: (typeof RIDE_COUNTS)[number]) => (rides[key] as number[])[i];
		const ended = rides.ended[i];
		if (of("late_ticks") > lengths[i]) return `rides.late_ticks[${i}] is more than the ride's ticks`;
		if (of("held_ticks") > of("late_ticks")) return `rides.held_ticks[${i}] is more than the ride's late ticks`;
		// A late tick follows a call that overran, and a dropped answer is such a call's.
		if (of("late_ticks") > 0 && of("overruns") === 0) return `rides.late_ticks[${i}] has no overrun behind it`;
		if (of("dropped") > of("overruns")) return `rides.dropped[${i}] is more than the ride's overruns`;
		if (of("dropped") > 0 && k.late !== "drop") return `rides.dropped[${i}] is not 0, though control.late is apply`;
		if (of("clamped") > lengths[i]) return `rides.clamped[${i}] is more than the ride's ticks`;
		if (of("clamped") > 0 && lim?.mode !== "clamp") return `rides.clamped[${i}] is not 0 without limits that clamp`;
		if (of("refused") !== (ended === "limits" ? 1 : 0))
			return `rides.refused[${i}] is not 1 exactly when the limits ended the ride`;
		const wrong = endError(ended, rides.reasons[i], lim?.mode ?? null);
		if (wrong) return `rides[${i}]: ${wrong}`;
		if (ended === "max_steps" && lengths[i] !== r.max_steps)
			return `rides.ended[${i}] is max_steps short of max_steps`;
	}
	const iso = r.isolation;
	if (!isObject(iso)) return "isolation is not a table";
	if (iso.uid !== null && !isCount(iso.uid)) return "isolation.uid is neither null nor a uid";
	if (iso.waiver !== null && (typeof iso.waiver !== "string" || !iso.waiver))
		return "isolation.waiver is neither null nor the waiver's name";
	// The program ran under a uid of its own or under a waiver: an account names the one it was.
	if ((iso.uid === null) === (iso.waiver === null)) return "isolation names neither or both of a uid and a waiver";
	if (iso.network !== "open") return "isolation.network is not open (the sandbox does not cut the network)";
	if (iso.ride !== "sandbox" || iso.timing !== "sandbox") return "isolation does not say the ride ran in the sandbox";
	if (typeof iso.evaluation !== "string" || !iso.evaluation) return "isolation.evaluation does not say where";
	if (!isNumber(iso.seconds) || iso.seconds < 0) return "isolation.seconds is not a time";
	const tm = r.timing;
	if (!isObject(tm) || !isNumber(tm.seconds) || !isNumber(tm.replay_seconds))
		return "timing is not the seconds of the ride and of its replay";
	if (!isCount(tm.step_calls)) return "timing.step_calls is not a count";
	if (tm.mean_step_seconds !== null && !isNumber(tm.mean_step_seconds))
		return "timing.mean_step_seconds is neither null nor a time";
	if (!isNumber(tm.max_step_seconds)) return "timing.max_step_seconds is not a time";
	if (!isObject(r.actions) || !isFileName(r.actions.file)) return "actions.file is not a file name";
	if (!isSha(r.actions.sha256)) return "actions.sha256 is not a SHA-256";
	// The account's own statement of what ran must be the one its fields give: a report is built from it as it is.
	if (!isDeepStrictEqual(r.composition, controllerComposition(r as Omit<ControllerRun, "composition">)))
		return "composition is not the one the other fields give";
	return undefined;
}

/**
 * A controller job's directory: its `controller.json` and the program beside it. Throws when `controller.json` is
 * missing or malformed, or when the program, the actions file or the limits file is not the one it names.
 */
export function readRun(dir: string): { run: ControllerRun; program: string } {
	const file = join(dir, "controller.json");
	if (!existsSync(file)) throw new Error(`${file}: no such file (the controller job writes it last)`);
	let run: ControllerRun;
	try {
		run = JSON.parse(readFileSync(file, "utf8"));
	} catch (e) {
		throw new Error(`${file}: ${e instanceof Error ? e.message : e}`);
	}
	const wrong = runError(run);
	if (wrong) throw new Error(`${file}: ${wrong}`);
	const named = (name: string, digest: string, what: string) => {
		const path = join(dir, name);
		if (!existsSync(path)) throw new Error(`${path}: no such file, though ${file} names it`);
		const bytes = readFileSync(path);
		if (sha256(bytes) !== digest) throw new Error(`${path} is not the ${what} ${file} names (its SHA-256 differs)`);
		return bytes;
	};
	named(run.actions.file, run.actions.sha256, "actions file");
	if (run.limits) named(run.limits.file, run.limits.sha256, "limits file");
	const program = named(run.controller.file, run.controller.sha256, "controller program").toString("utf8");
	return { run, program };
}

/** The rides as a `trajectories` record of `act/controller`. */
export function runRecord(dir: string, run: ControllerRun, parents: string[] = []): Artifact<ControllerRun> {
	return makeArtifact("trajectories", run, {
		pipeline: "act/controller",
		params: { ...run.control, seed: run.seed, max_steps: run.max_steps },
		run: resolve(dir),
		parents,
	});
}

/** The registry modules the job ran: the controller, and `exec/safety` only when a limits file held its actions. */
export const controllerModules = (r: Pick<ControllerRun, "limits">): string[] =>
	["act/controller", ...(r.limits === null ? [] : ["exec/safety"])].sort();

/**
 * What ran, from an account's own fields (the job's `composition()` in `utils/controller_exec.py` states the same
 * rule, and `runError` holds an account to it): the environment as the other jobs name it, the job, its rate, late
 * rule, step cap and seed, what the environment was made with, the limits by digest and mode, the judge (`env` for
 * the flag in `info`, null when no ride was judged) and the modules. The program is not in it, so two controllers
 * ridden alike have one composition and can be compared; its digest is in the record's body.
 */
export function controllerComposition(r: Omit<ControllerRun, "composition">): JobComposition {
	return {
		robot: `gym:${r.env}`,
		planner: "controller",
		params: {
			hz: r.control.hz,
			late: r.control.late,
			max_steps: r.max_steps,
			seed: r.seed,
			kwargs: r.kwargs,
			imports: r.imports,
			gym: r.gym,
			eval_episodes: r.evaluation.episodes,
			judge: r.success_from === null ? null : "env",
			limits: r.limits === null ? null : r.limits.sha256,
			limits_mode: r.limits === null ? null : r.limits.mode,
		},
		modules: controllerModules(r),
	};
}

/**
 * The rides as an `eval_report` (./rl-report.ts jobReport), one scored episode each, under the composition the
 * job's account carries, with the limits file that held the actions by its digest where a report names one
 * (`composition.limits`; null without a limits file). Throws when the environment did not say of every ride whether
 * it succeeded: such a job has returns and a composition, in its record, but no verdicts.
 */
export function controllerReport(r: ControllerRun): EvalReport {
	const flags = r.evaluation.successes ?? [];
	const judged = flags.filter((f) => typeof f === "boolean").length;
	if (judged !== r.evaluation.episodes)
		throw new Error(
			`${r.env} reported success on ${judged} of ${r.evaluation.episodes} rides: only rides the environment judged can be a report`,
		);
	return jobReport(r.composition, flags as boolean[], r.evaluation.lengths ?? null, r.limits?.sha256 ?? null);
}

/** The job in a few lines, for a terminal. */
export function runText(r: ControllerRun): string {
	const e = r.evaluation;
	const t = r.totals;
	const ends = [...new Set(r.rides.ended)].map((end) => `${r.rides.ended.filter((x) => x === end).length} ${end}`);
	const iso = r.isolation;
	return [
		`${r.env}: controller ${r.controller.sha256.slice(0, 12)} at ${r.control.hz} Hz (a late answer is ${r.control.late === "apply" ? "applied on the next tick" : "dropped"}), seed ${r.seed}, ${r.limits ? `limits ${r.limits.sha256.slice(0, 12)} (${r.limits.mode})` : "no limits file"}`,
		`${e.episodes} episodes: mean task return ${e.mean_task_return.toFixed(2)}${e.success_rate === null ? "" : `, success rate ${(100 * e.success_rate).toFixed(0)}%`}, ended ${ends.join(", ")}`,
		`${t.ticks} ticks: ${t.late_ticks} late (${t.held_ticks} held), ${t.clamped} clamped and ${t.refused} refused by the limits`,
		`ridden ${iso.uid === null ? `with isolation waived (${iso.waiver})` : `under uid ${iso.uid}`}, network open, ${r.timing.seconds.toFixed(1)} s`,
	].join("\n");
}

export type JobOptions = {
	env: string;
	controller?: string;
	hz?: string;
	late?: string;
	episodes?: string;
	"max-steps"?: string;
	seed?: string;
	kwargs?: string;
	limits?: string;
	"limits-mode"?: string;
	timeout?: string;
	import?: string[];
};

/**
 * The controller job's arguments for `dir`, checked before an interpreter starts: the job would refuse the same,
 * but only after importing numpy and the gym bridge.
 */
export function jobArgs(dir: string, o: JobOptions): string[] {
	if (!o.env.trim()) throw new Error("--env names no environment");
	if (o.controller === undefined) throw new Error("--controller <file> is required: the program to ride");
	if (!existsSync(o.controller) || !statSync(o.controller).isFile())
		throw new Error(`--controller ${o.controller}: no such file`);
	const bytes = readFileSync(o.controller);
	if (bytes.length > PROGRAM_BYTES)
		throw new Error(`--controller ${o.controller} is ${bytes.length} bytes; at most ${PROGRAM_BYTES} are taken`);
	// A top-level `def step(` starts a line: without one the job would refuse the program after its imports.
	if (!/^def[ \t]+step[ \t]*\(/m.test(bytes.toString("utf8")))
		throw new Error(
			`--controller ${o.controller} defines no step(obs) at its top level: a controller program is Python text whose step(obs) returns the action of one control tick`,
		);
	// Number() also reads 0x1, 0b11 and the empty string, which Python's float refuses: only plain decimal forms.
	const DECIMAL = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;
	const positive = (name: "hz" | "timeout") => {
		const v = o[name];
		if (v !== undefined && !(DECIMAL.test(v) && Number.isFinite(Number(v)) && Number(v) > 0))
			throw new Error(`--${name} must be a number above 0, not ${JSON.stringify(v)}`);
	};
	if (o.hz === undefined)
		throw new Error("--hz <rate> is required: the control rate one step of the environment stands for");
	positive("hz");
	positive("timeout");
	const late = o.late ?? "apply";
	if (!(LATE as readonly string[]).includes(late))
		throw new Error(`--late must be one of ${LATE.join(", ")}, not ${JSON.stringify(late)}`);
	const whole = (name: "episodes" | "max-steps" | "seed", least: number) => {
		const v = o[name];
		if (v === undefined) return;
		if (!/^\d+$/.test(v) || Number(v) < least)
			throw new Error(`--${name} must be a whole number >= ${least}, not ${JSON.stringify(v)}`);
		// A larger number is rounded when the account is read back, and the record would name one that did not run.
		if (!Number.isSafeInteger(Number(v)))
			throw new Error(
				`--${name} must be at most ${Number.MAX_SAFE_INTEGER}, the largest whole number a record keeps exactly, not ${JSON.stringify(v)}`,
			);
	};
	whole("episodes", 1);
	whole("max-steps", 1);
	whole("seed", 0);
	if (o.kwargs !== undefined) {
		let kwargs: unknown;
		try {
			kwargs = JSON.parse(o.kwargs);
		} catch (e) {
			throw new Error(`--kwargs is not JSON: ${e instanceof Error ? e.message : e}`);
		}
		if (!isObject(kwargs)) throw new Error("--kwargs must be a JSON object");
	}
	if (o.limits === undefined) {
		if (o["limits-mode"] !== undefined) throw new Error("--limits-mode needs --limits <file>");
	} else {
		if (!existsSync(o.limits) || !statSync(o.limits).isFile()) throw new Error(`--limits ${o.limits}: no such file`);
		const mode = o["limits-mode"];
		if (mode !== undefined && !(LIMIT_MODES as readonly string[]).includes(mode))
			throw new Error(`--limits-mode must be one of ${LIMIT_MODES.join(", ")}, not ${JSON.stringify(mode)}`);
	}
	const args = ["-m", "pi_embodied_services.utils.controller_exec", "--env", o.env, "--out", dir];
	args.push("--controller", o.controller, "--hz", o.hz, "--late", late);
	for (const k of ["episodes", "max-steps", "seed", "kwargs", "limits", "limits-mode", "timeout"] as const) {
		const v = o[k];
		if (v !== undefined) args.push(`--${k}`, v);
	}
	for (const m of o.import ?? []) args.push("--import", m);
	return args;
}
