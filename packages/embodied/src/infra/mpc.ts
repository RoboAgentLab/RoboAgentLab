/**
 * `exec/mpc` as records (./records.ts): a planning job's episodes are a `trajectories` record, under the `reward`
 * record of the operator's reward program when it planned under one, and their verdicts an `eval_report`. The
 * job's account names the composition that ran, so the `trajectories` record says it whether or not the environment
 * judged the episodes, and the report takes its composition from there.
 *
 * The job (`python -m pi_embodied_services.mpc.plan`) plans with MPPI or CEM on in-process copies of a gymnasium
 * environment, the true environment as the model, with no language model. It writes a directory: `mpc.json`,
 * `actions.npz` (the actions it executed) and `reward.py` when it planned under a program. This module checks the
 * job's arguments before the interpreter starts, reads such a directory, whoever ran the job and wherever, and
 * refuses one whose files are not the ones `mpc.json` names (their SHA-256 are checked against the bytes beside it).
 *
 * A reward program is loaded in the planning process, so it must be the operator's (the services' `rl/reward.py`
 * says so of the training job too). A `reward` record does not say who wrote its program: the reward loop and the
 * curriculum store a model's with the same fields as an operator's. `modelWritten` therefore reads the marks those
 * jobs leave: their account above the file, the isolated job's `train.json` beside it, or a checkpoint in the store
 * that the isolated job trained under the same program. Such a program is refused; running it in the sandbox
 * (`rl/sandbox.py`) is a later step.
 */

import { existsSync, readFileSync, statSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { isDeepStrictEqual } from "node:util";
import { type Assets, accountKwargsError, assetDigests, type Kwargs, kwargsParam, parseKwargs } from "./env-kwargs.ts";
import type { Composition, EvalReport } from "./eval-report.ts";
import { type Artifact, listArtifacts, makeArtifact } from "./records.ts";
import { jobReport } from "./rl-report.ts";
import { type Evaluation, sha256 } from "./rl-train.ts";

export const PLANNERS = ["mppi", "cem"] as const;
export type PlannerName = (typeof PLANNERS)[number];

export type Planning = {
	env: string;
	/** The keyword arguments both copies of the environment were made with (--kwargs) that named no file. */
	kwargs?: Kwargs;
	/** The --kwargs that named a file, by kwarg name: the path the environment was given, and the bytes' SHA-256. */
	assets?: Assets;
	imports: string[];
	gymnasium: string;
	/** `observation` is the space as gymnasium prints it (a Dict or Tuple space has no one shape to count). */
	spaces: { observation: string; act_dim: number; low: number[]; high: number[] };
	/** What the planner rolled its samples out on; `true_env` is copies of the environment itself. */
	model: string;
	reward_sha256: string | null;
	planner: PlannerName;
	/** `temperature` is MPPI's and `elites` CEM's (null for the other); `max_steps` null is the environment's limit. */
	settings: Record<string, number | null>;
	seed: number;
	/** Per planned episode, in seed order, scored by the environment's own reward (the training job's shape). */
	evaluation: Evaluation;
	/** Who said an episode succeeded: the environment's `info`, or its termination where the adapter reads it so. */
	success_from: "info" | "terminated" | null;
	/** The same episodes under uniformly random actions. */
	baseline: { policy: string; mean_task_return: number; task_returns: number[] };
	timing: { seconds: number; episode_seconds: number[]; model_steps: number };
	actions: { file: string; sha256: string };
	/** What ran, as the job wrote it from the fields above (`mpcComposition`); a report's composition is this one. */
	composition: JobComposition;
};

/**
 * The part of a report's composition a job without a language model fills in (./rl-report.ts jobReport). `assets` is
 * there only when the environment was given a file; a report's composition then names an empty table.
 */
export type JobComposition = Pick<Composition, "robot" | "planner" | "params" | "modules"> & {
	assets?: Composition["assets"];
};

const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const isNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const isSha = (v: unknown) => typeof v === "string" && /^[0-9a-f]{64}$/.test(v);
const SUCCESS_FROM = ["info", "terminated", null] as const;

/** What is wrong with an `mpc.json`'s content, or undefined. */
export function planningError(p: unknown): string | undefined {
	if (!isObject(p)) return "not an object";
	if (typeof p.env !== "string" || !p.env) return "env is not a name";
	if (!(PLANNERS as readonly unknown[]).includes(p.planner)) return `planner is not one of ${PLANNERS.join(", ")}`;
	if (typeof p.model !== "string" || !p.model) return "model is not a name";
	// Past 2^53 a JSON number is no longer the seed the job ran under.
	if (!Number.isSafeInteger(p.seed) || (p.seed as number) < 0) return "seed is not a whole number from 0 to 2^53 - 1";
	if (p.reward_sha256 !== null && !isSha(p.reward_sha256)) return "reward_sha256 is neither null nor a SHA-256";
	if (!isObject(p.settings) || !Object.values(p.settings).every((v) => v === null || isNumber(v)))
		return "settings is not a table of numbers";
	if (!isObject(p.actions) || typeof p.actions.file !== "string" || !/^[\w.-]+$/.test(p.actions.file))
		return "actions.file is not a file name";
	if (!isSha(p.actions.sha256)) return "actions.sha256 is not a SHA-256";
	const e = p.evaluation;
	if (!isObject(e) || !Number.isInteger(e.episodes) || (e.episodes as number) < 1)
		return "evaluation.episodes is not a count";
	if (!isNumber(e.mean_task_return)) return "evaluation.mean_task_return is not a number";
	if (e.success_rate !== null && !(isNumber(e.success_rate) && e.success_rate >= 0 && e.success_rate <= 1))
		return "evaluation.success_rate is neither null nor a rate";
	for (const k of ["task_returns", "lengths", "successes"]) {
		const list = e[k];
		const one = k === "successes" ? (v: unknown) => v === null || typeof v === "boolean" : isNumber;
		if (!Array.isArray(list) || list.length !== e.episodes || !list.every(one))
			return `evaluation.${k} is not one value per episode`;
	}
	if (!isObject(p.baseline) || !isNumber(p.baseline.mean_task_return))
		return "baseline.mean_task_return is not a number";
	if (!isObject(p.timing) || !isNumber(p.timing.seconds) || !Number.isInteger(p.timing.model_steps))
		return "timing is not seconds and a count of model steps";
	const perEpisode = (list: unknown) => Array.isArray(list) && list.length === e.episodes && list.every(isNumber);
	if (!perEpisode(p.baseline.task_returns)) return "baseline.task_returns is not one value per episode";
	if (!perEpisode(p.timing.episode_seconds)) return "timing.episode_seconds is not one value per episode";
	if (!Array.isArray(p.imports) || !p.imports.every((m) => typeof m === "string" && m))
		return "imports is not a list of module names";
	if (typeof p.gymnasium !== "string" || !p.gymnasium) return "gymnasium is not a version";
	const sp = p.spaces;
	if (!isObject(sp) || typeof sp.observation !== "string" || !sp.observation)
		return "spaces.observation is not a description";
	if (!Number.isInteger(sp.act_dim) || (sp.act_dim as number) < 1) return "spaces.act_dim is not a count";
	for (const k of ["low", "high"]) {
		const bounds = sp[k];
		if (!Array.isArray(bounds) || bounds.length !== sp.act_dim || !bounds.every(isNumber))
			return `spaces.${k} is not one bound per action dimension`;
	}
	if (!(SUCCESS_FROM as readonly unknown[]).includes(p.success_from))
		return "success_from is not info, terminated or null";
	// The composition's judge is read from it, so it must say who judged exactly when someone did.
	if ((p.success_from === null) === (e.successes as unknown[]).some((v) => v !== null))
		return "success_from does not name who judged exactly when an episode has a verdict";
	const kwargs = accountKwargsError(p);
	if (kwargs) return kwargs;
	// The account's own statement of what ran must be the one its fields give: a report is built from it as it is.
	if (!isDeepStrictEqual(p.composition, mpcComposition(p as Omit<Planning, "composition">)))
		return "composition is not the one the other fields give";
	return undefined;
}

/**
 * A planning job's directory: its `mpc.json`, and the reward program beside it when it planned under one. Throws
 * when `mpc.json` is missing or malformed, or when the actions file or the reward program is not the one it names.
 */
export function readPlanning(dir: string): { planning: Planning; reward: string | null } {
	const file = join(dir, "mpc.json");
	if (!existsSync(file)) throw new Error(`${file}: no such file (the planning job writes it last)`);
	let planning: Planning;
	try {
		planning = JSON.parse(readFileSync(file, "utf8"));
	} catch (e) {
		throw new Error(`${file}: ${e instanceof Error ? e.message : e}`);
	}
	const wrong = planningError(planning);
	if (wrong) throw new Error(`${file}: ${wrong}`);
	const actions = join(dir, planning.actions.file);
	if (!existsSync(actions)) throw new Error(`${actions}: no such file, though ${file} names it`);
	if (sha256(readFileSync(actions)) !== planning.actions.sha256)
		throw new Error(`${actions} is not the actions file ${file} names (its SHA-256 differs)`);
	if (planning.reward_sha256 === null) return { planning, reward: null };
	const program = join(dir, "reward.py");
	if (!existsSync(program)) throw new Error(`${program}: no such file, though ${file} planned under a reward program`);
	const reward = readFileSync(program, "utf8");
	if (sha256(reward) !== planning.reward_sha256)
		throw new Error(`${program} is not the reward program ${file} planned under (its SHA-256 differs)`);
	return { planning, reward };
}

/** The episodes as a `trajectories` record of `exec/mpc`; `parents` name the reward record it planned under. */
export function planningRecord(dir: string, planning: Planning, parents: string[] = []): Artifact<Planning> {
	return makeArtifact("trajectories", planning, {
		pipeline: "exec/mpc",
		params: { planner: planning.planner, seed: planning.seed, ...planning.settings },
		run: resolve(dir),
		parents,
	});
}

/** The registry modules the job ran: the planner, and `act/reward` only when a reward program steered it. */
export const mpcModules = (p: Pick<Planning, "planner" | "reward_sha256">): string[] =>
	[`exec/mpc:${p.planner}`, ...(p.reward_sha256 === null ? [] : ["act/reward"])].sort();

/**
 * What ran, from an account's own fields (the job's `composition()` in `mpc/plan.py` states the same rule, and
 * `planningError` holds an account to it): the environment as the training job names it, the planner, its settings
 * and seed, the judge (`env` for the flag in `info`, `env:terminated` for a verdict read from termination, null when
 * no episode was judged) and the modules. The reward program is not in it, so two programs planned alike can be
 * compared by the gate; whether one was used is, in `modules`. The environment's keyword arguments are among the
 * params and the files among them are `assets`, by digest (./env-kwargs.ts), each only when there are some: the
 * composition of a job given no kwargs is the one a job wrote before the job took any, so such an account still
 * reads, and its report composes with a later one.
 */
export function mpcComposition(p: Omit<Planning, "composition">): JobComposition {
	return {
		robot: `gym:${p.env}`,
		planner: "mpc",
		params: {
			planner: p.planner,
			settings: p.settings,
			model: p.model,
			seed: p.seed,
			imports: p.imports,
			gymnasium: p.gymnasium,
			eval_episodes: p.evaluation.episodes,
			judge: p.success_from === null ? null : p.success_from === "terminated" ? "env:terminated" : "env",
			...kwargsParam(p),
		},
		modules: mpcModules(p),
		...(Object.keys(p.assets ?? {}).length ? { assets: assetDigests(p) } : {}),
	};
}

/**
 * The planned episodes as an `eval_report` (./rl-report.ts jobReport), one scored episode each, under the
 * composition the job's account carries. Throws when the environment did not say of every episode whether it
 * succeeded: such a job has returns and a composition, in its record, but no verdicts.
 */
export function mpcReport(p: Planning): EvalReport {
	const flags = p.evaluation.successes ?? [];
	const judged = flags.filter((f) => typeof f === "boolean").length;
	if (judged !== p.evaluation.episodes)
		throw new Error(
			`${p.env} reported success on ${judged} of ${p.evaluation.episodes} planned episodes: only episodes the environment judged can be a report`,
		);
	return jobReport(p.composition, flags as boolean[], p.evaluation.lengths ?? null);
}

/** The planning in a few lines, for a terminal. */
export function planningText(p: Planning): string {
	const e = p.evaluation;
	const s = p.settings;
	return [
		`${p.env}: ${p.planner}, horizon ${s.horizon}, ${s.samples} samples, ${s.iterations} iterations, seed ${p.seed}, ${p.reward_sha256 ? `reward program ${p.reward_sha256.slice(0, 12)}` : "the environment's own reward"}`,
		`${e.episodes} episodes: mean task return ${e.mean_task_return.toFixed(2)} (random actions ${p.baseline.mean_task_return.toFixed(2)})${e.success_rate === null ? "" : `, success rate ${(100 * e.success_rate).toFixed(0)}%`}, ${p.timing.seconds.toFixed(1)} s`,
	].join("\n");
}

/** Why a model's program is not taken (the services' `mpc/plan.py` says the same). */
export const WHY_NOT =
	"model-written code must not load in the planning process, where it would run with the job's rights, and running it through rl/sandbox.py is a later step; --reward takes a program the operator wrote";

/** The accounts a reward loop and a curriculum keep at the top of their job directories. */
const LOOP_ACCOUNTS = ["loop.json", "curriculum.json"];

/**
 * Why the reward program in `file` counts as a model's, or undefined: an isolated job's `train.json` beside it, a
 * reward loop's or a curriculum's account in a directory above it, or (with a store) a checkpoint there that the
 * isolated job trained under the same program.
 */
export function modelWritten(file: string, store?: string): string | undefined {
	const path = resolve(file);
	const beside = join(dirname(path), "train.json");
	if (existsSync(beside)) {
		let train: unknown;
		try {
			train = JSON.parse(readFileSync(beside, "utf8"));
		} catch {
			// Not a job's account; it marks nothing.
		}
		if (isObject(train) && "isolation" in train)
			return `${beside} says it was trained in the sandbox, as a program from a model is`;
	}
	for (let above = dirname(path); ; above = dirname(above)) {
		for (const name of LOOP_ACCOUNTS)
			if (existsSync(join(above, name)))
				return `it lies in the job directory of ${join(above, name)}, whose programs a proposer wrote`;
		if (above === dirname(above)) break;
	}
	if (store) {
		const digest = sha256(readFileSync(path, "utf8"));
		for (const a of listArtifacts(store, "checkpoint")) {
			const body = a.body;
			if (isObject(body) && body.reward_sha256 === digest && "isolation" in body)
				return `the store ${store} holds ${a.id}, a checkpoint trained under it in the sandbox, as a program from a model is`;
		}
	}
	return undefined;
}

/** The text of the operator's reward program in `file`; throws for a record, or a program a model wrote. */
export function operatorReward(file: string, store?: string): string {
	if (!existsSync(file) || !statSync(file).isFile()) throw new Error(`--reward ${file}: no such file`);
	const source = readFileSync(file, "utf8");
	let record: unknown;
	try {
		record = JSON.parse(source);
	} catch {
		// Python text, as it should be.
	}
	if (isObject(record))
		throw new Error(
			`${file} is a record, not a reward program. A reward record does not say whether an operator or a model wrote its program, so none is taken: ${WHY_NOT}`,
		);
	const why = modelWritten(file, store);
	if (why) throw new Error(`${file} was written by a model (${why}): ${WHY_NOT}`);
	return source;
}

export type JobOptions = {
	env: string;
	planner?: string;
	horizon?: string;
	samples?: string;
	iterations?: string;
	noise?: string;
	temperature?: string;
	elites?: string;
	episodes?: string;
	"max-steps"?: string;
	seed?: string;
	reward?: string;
	import?: string[];
	kwargs?: string;
};

/**
 * The planning job's arguments for `dir`, checked before an interpreter starts: the job would refuse the same, but
 * only after importing numpy and gymnasium, and a reward program must be refused before anything could load it.
 */
export function jobArgs(dir: string, o: JobOptions, store?: string): string[] {
	if (!o.env.trim()) throw new Error("--env names no environment");
	const planner = o.planner ?? "mppi";
	if (!(PLANNERS as readonly string[]).includes(planner))
		throw new Error(`--planner must be one of ${PLANNERS.join(", ")}, not ${JSON.stringify(planner)}`);
	const whole = (name: keyof JobOptions, least: number) => {
		const v = o[name];
		if (v === undefined) return undefined;
		if (typeof v !== "string" || !/^\d+$/.test(v) || Number(v) < least)
			throw new Error(`--${name} must be a whole number >= ${least}, not ${JSON.stringify(v)}`);
		// A larger number is rounded when the account is read back, and the record would name one that did not run.
		if (!Number.isSafeInteger(Number(v)))
			throw new Error(
				`--${name} must be at most ${Number.MAX_SAFE_INTEGER}, the largest whole number a record keeps exactly, not ${JSON.stringify(v)}`,
			);
		return Number(v);
	};
	// Number() also reads 0x1, 0b11 and the empty string, which Python's float refuses: only plain decimal forms.
	const DECIMAL = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;
	const positive = (name: "noise" | "temperature") => {
		const v = o[name];
		if (v !== undefined && !(DECIMAL.test(v) && Number.isFinite(Number(v)) && Number(v) > 0))
			throw new Error(`--${name} must be a number above 0, not ${JSON.stringify(v)}`);
	};
	whole("horizon", 1);
	const samples = whole("samples", 2) ?? 64;
	whole("iterations", 1);
	whole("episodes", 1);
	whole("max-steps", 1);
	whole("seed", 0);
	positive("noise");
	positive("temperature");
	if (planner === "mppi" && o.elites !== undefined) throw new Error("--elites is CEM's: MPPI weighs every sample");
	if (planner === "cem" && o.temperature !== undefined)
		throw new Error("--temperature is MPPI's: CEM keeps its elites");
	if (o.elites !== undefined && !(/^\d+$/.test(o.elites) && Number(o.elites) >= 2 && Number(o.elites) <= samples))
		throw new Error(
			`--elites must be a whole number from 2 to --samples (${samples}), not ${JSON.stringify(o.elites)}`,
		);
	parseKwargs(o.kwargs);
	if (o.reward !== undefined) operatorReward(o.reward, store);
	const args = ["-m", "pi_embodied_services.mpc.plan", "--env", o.env, "--out", dir, "--planner", planner];
	for (const k of [
		"horizon",
		"samples",
		"iterations",
		"noise",
		"temperature",
		"elites",
		"episodes",
		"max-steps",
		"seed",
		"reward",
	] as const) {
		const v = o[k];
		if (v !== undefined) args.push(`--${k}`, v);
	}
	for (const m of o.import ?? []) args.push("--import", m);
	// As it was written: the job reads the same text, and decides there which kwargs are files.
	if (o.kwargs !== undefined) args.push("--kwargs", o.kwargs);
	return args;
}
