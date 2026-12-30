/**
 * `evo/weights`: rounds of collect -> admit -> export -> train -> serve -> evaluate -> gate, the next round starting
 * from the checkpoint the gate kept last. The rounds are a plan, a JSON file of command lines; the driver
 * (scripts/weights-rounds.mjs) runs them one after another and keeps the account.
 *
 *   {
 *     "rounds": 3,
 *     "start":    {"checkpoint": "checkpoint-<16 hex>"}  or  {"model": "<weights no record names>"},
 *     "collect":  ["bash", "collect.sh", "{served}", "{collect}"],          a command
 *     "admit":    ["trajectories", "--robot", "libero", "{collected}"],     arguments of admit.mjs
 *     "export":   ["python", "-m", "...", "{collected}", "{data}"],         a command
 *     "train":    ["--backend", "lerobot", "--data", "{data}", ...],        arguments of train.mjs
 *     "convert":  ["python", ..., "{trained}", "{converted}"],              a command: what is served and trained on next
 *     "serve":    {"command": [..., "{served}"], "ready": "http://127.0.0.1:8010/v1/models", "timeout_s": 600,
 *                  "for": ["collect", "evaluate"]},
 *     "evaluate": ["bash", "eval-parallel.sh", ..., "{eval}", ...],         a command
 *     "report":   ["--suite", "libero"],                                    arguments of eval-report.mjs
 *     "gate":     ["--gate", "parent_vs_candidate", "--episodes", "50", "--threshold", "0"],    of gate.mjs propose
 *     "first_gate": [...],        the gate of a round without a checkpoint to compare with
 *     "on_reject": "stop",        or "continue": the next round starts from the checkpoint kept before
 *     "test":     {"evaluate": [...], "report": [...]}      once, on the checkpoint kept at the end
 *   }
 *
 * A round starts from the kept checkpoint's files (their record is its `--parent`), unless `train` names a `--policy`
 * (every round from scratch) or an `--init` other than `{served}` (every round from the same weights): the record then
 * says so. RLinf's checkpoints need the `convert` step to be served or trained on.
 *
 * `rounds`, `train` and `gate` are needed; a step the plan leaves out is not run. The driver adds what ties the steps
 * together: the store, the records' ids and the directories. No command goes through a shell: a list is run as it is,
 * after `{name}` was replaced by its value (`PLACEHOLDERS`).
 */
import { join } from "node:path";
import { digestOf } from "./records.ts";

export const PLACEHOLDERS = {
	round: "the round's number, from 1",
	root: "the driver's directory",
	dir: "the round's directory",
	store: "the record store",
	served: "the directory of the checkpoint being served or collected with (start.model before there is one)",
	incumbent: "the record of the checkpoint kept so far",
	checkpoint: "the record of this round's checkpoint",
	dataset: "this round's dataset record",
	collect: "the directory this round collects into",
	collected: "those of this round and every round before, one argument each (alone in its argument)",
	data: "the directory this round exports into",
	trained: "the directory of this round's checkpoint as the trainer left it (convert)",
	converted: "the directory convert writes",
	eval: "the directory the evaluation writes",
} as const;
export type Values = Partial<Record<keyof typeof PLACEHOLDERS, string | string[]>>;

type Test = { evaluate: string[]; report: string[] };
export type RoundPlan = {
	rounds: number;
	start: { checkpoint?: string; model?: string };
	collect?: string[];
	admit?: string[];
	export?: string[];
	train: string[];
	convert?: string[];
	serve?: { command: string[]; ready: string; timeout_s: number; for: ("collect" | "evaluate")[] };
	evaluate?: string[];
	report: string[];
	gate: string[];
	first_gate?: string[];
	on_reject: "stop" | "continue";
	test?: Test;
};

const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const PLACE = /\{([a-z_]+)\}/g;

/** The value of an option in a list of arguments (`--gate x` or `--gate=x`), or undefined. */
export function optionOf(args: string[], name: string): string | undefined {
	const at = args.findIndex((a) => a === `--${name}` || a.startsWith(`--${name}=`));
	if (at < 0) return undefined;
	return args[at].includes("=") ? args[at].slice(args[at].indexOf("=") + 1) : args[at + 1];
}
const has = (args: string[], name: string) => args.some((a) => a === `--${name}` || a.startsWith(`--${name}=`));

/** Whether a gate reads the checkpoints' validation alone, and so needs no evaluation. */
const readsReports = (gate: string[]) => {
	const type = optionOf(gate, "gate");
	return type !== "none" && type !== "human" && (!has(gate, "validation") || has(gate, "episodes"));
};

/** The plan a file holds, checked before anything runs. */
export function parsePlan(v: unknown): RoundPlan {
	if (!isObject(v)) throw new Error("the plan is not an object");
	const known =
		"rounds start collect admit export train convert serve evaluate report gate first_gate on_reject test".split(" ");
	const stray = Object.keys(v).filter((k) => !known.includes(k));
	if (stray.length) throw new Error(`the plan has no ${stray.join(", ")}: it takes ${known.join(", ")}`);
	const line = (x: unknown, what: string): string[] => {
		if (!Array.isArray(x) || x.some((a) => typeof a !== "string")) throw new Error(`${what} is a list of arguments`);
		for (const a of x as string[])
			for (const [whole, name] of a.matchAll(PLACE)) {
				if (!Object.hasOwn(PLACEHOLDERS, name))
					throw new Error(
						`${what}: ${whole} is none of ${Object.keys(PLACEHOLDERS)
							.map((k) => `{${k}}`)
							.join(" ")}`,
					);
				if (name === "collected" && a !== whole)
					throw new Error(`${what}: {collected} stands alone in its argument`);
			}
		return x as string[];
	};
	const command = (x: unknown, what: string) => {
		const l = line(x, what);
		if (!l.length || !l[0]) throw new Error(`${what} names no program`);
		return l;
	};
	const own = (args: string[], what: string, names: string[]) => {
		const taken = names.filter((n) => has(args, n));
		if (taken.length) throw new Error(`${what}: the driver sets ${taken.map((n) => `--${n}`).join(", ")}`);
		return args;
	};
	if (!Number.isInteger(v.rounds) || (v.rounds as number) < 1)
		throw new Error("rounds is a whole number of at least 1");
	const start = v.start ?? {};
	if (!isObject(start) || Object.keys(start).some((k) => !["checkpoint", "model"].includes(k)))
		throw new Error("start is {checkpoint} or {model}");
	for (const x of Object.values(start)) if (typeof x !== "string" || !x) throw new Error("start's value is a text");
	if (start.checkpoint && start.model) throw new Error("start names a checkpoint record or a model, not both");
	const gated = (x: unknown, what: string) => {
		const args = own(line(x, what), what, ["kind", "candidate", "parent", "store", "evidence"]);
		if (!optionOf(args, "gate")) throw new Error(`${what} names no --gate`);
		if (has(args, "regressions-suite"))
			throw new Error(`${what}: the driver runs one evaluation a round, no regressions suite`);
		return args;
	};
	const report = (x: unknown, what: string) => own(line(x ?? [], what), what, ["parent", "store", "instances"]);
	const plan: RoundPlan = {
		rounds: v.rounds as number,
		start: start as RoundPlan["start"],
		train: own(line(v.train, "train"), "train", ["name", "out", "dataset", "parent", "store", "resume", "dry-run"]),
		report: report(v.report, "report"),
		gate: gated(v.gate, "gate"),
		on_reject: (v.on_reject ?? "stop") as "stop",
	};
	if (!["stop", "continue"].includes(plan.on_reject)) throw new Error("on_reject is stop or continue");
	if (v.collect !== undefined) plan.collect = command(v.collect, "collect");
	if (v.admit !== undefined)
		plan.admit = own(line(v.admit, "admit"), "admit", ["store", "out", "with-tasks", "check"]);
	if (v.export !== undefined) plan.export = command(v.export, "export");
	if (v.convert !== undefined) plan.convert = command(v.convert, "convert");
	if (optionOf(plan.train, "backend") === "rlinf" && !plan.convert && (plan.rounds > 1 || v.serve !== undefined))
		throw new Error("RLinf's checkpoint is neither served nor trained on as it is: the plan needs a convert step");
	if (v.evaluate !== undefined) plan.evaluate = command(v.evaluate, "evaluate");
	if (v.first_gate !== undefined) plan.first_gate = gated(v.first_gate, "first_gate");
	if (v.serve !== undefined) {
		const s = v.serve;
		if (!isObject(s)) throw new Error("serve is {command, ready, timeout_s, for}");
		const odd = Object.keys(s).filter((k) => !["command", "ready", "timeout_s", "for"].includes(k));
		if (odd.length) throw new Error(`serve has no ${odd.join(", ")}`);
		const ready = typeof s.ready === "string" && URL.canParse(s.ready) ? new URL(s.ready) : undefined;
		if (!ready || !/^https?:$/.test(ready.protocol))
			throw new Error("serve.ready is the http address that answers once it serves");
		const timeout_s = s.timeout_s ?? 600;
		if (typeof timeout_s !== "number" || !(timeout_s > 0)) throw new Error("serve.timeout_s is a number above 0");
		const use = s.for ?? ["collect", "evaluate"];
		if (!Array.isArray(use) || !use.length || use.some((u) => u !== "collect" && u !== "evaluate"))
			throw new Error("serve.for lists collect, evaluate or both");
		plan.serve = { command: command(s.command, "serve.command"), ready: ready.href, timeout_s, for: use };
	}
	if (v.test !== undefined) {
		const t = v.test;
		if (!isObject(t) || Object.keys(t).some((k) => k !== "evaluate" && k !== "report"))
			throw new Error("test is {evaluate, report}");
		plan.test = { evaluate: command(t.evaluate, "test.evaluate"), report: report(t.report, "test.report") };
	}
	const first = plan.start.checkpoint ? undefined : (plan.first_gate ?? plan.gate);
	if (first && optionOf(first, "gate") === "parent_vs_candidate")
		throw new Error(
			"the first round has no checkpoint to compare with: name start.checkpoint, or a first_gate of another type",
		);
	for (const g of [plan.gate, plan.first_gate])
		if (g && readsReports(g) && !plan.evaluate)
			throw new Error("the gate reads an eval report: the plan has no evaluate");
	if (plan.admit && !plan.collect && plan.admit.some((a) => a === "{collected}" || a.includes("{collect}")))
		throw new Error("admit reads what collect wrote: the plan has no collect");
	return plan;
}

/** A command line with its placeholders replaced; refused when one has no value here. */
export function fill(args: string[], values: Values): string[] {
	return args.flatMap((a) => {
		const value = (name: string) => {
			const x = values[name as keyof Values];
			if (x === undefined) throw new Error(`{${name}} has no value here (${a})`);
			return x;
		};
		if (a === "{collected}") return value("collected") as string[];
		return [a.replace(PLACE, (_, name) => String(value(name)))];
	});
}

export type Step = {
	/** `round-2/train`. */
	id: string;
	/** What it is run for: a command, or one of our scripts with its record of this kind on stdout. */
	run: "command" | "admit.mjs" | "train.mjs" | "eval-report.mjs" | "gate.mjs";
	argv: string[];
	/** The directory served while it runs. */
	serve?: string;
};

export type State = {
	/** The checkpoint kept last: its record, directory and eval report. */
	incumbent: { record: string | null; dir: string | null; report: string | null };
	round: number;
	dataset?: string;
	/** `dir` is what is served: the checkpoint's own files, or what `convert` made of them (`trained`). */
	checkpoint?: { record: string; dir: string; trained: string };
	report?: string;
	revision?: string;
};

/** The gate a round uses: the first when there is no checkpoint to compare with. */
export const gateOf = (plan: RoundPlan, s: State) => (s.incumbent.record ? plan.gate : (plan.first_gate ?? plan.gate));

/** Whether the incumbent must be evaluated before the first round: it was named by the plan, and a gate compares with it. */
export const needsBaseline = (plan: RoundPlan) =>
	!!plan.start.checkpoint && optionOf(plan.gate, "gate") === "parent_vs_candidate" && readsReports(plan.gate);

const roundDir = (root: string, r: number) => join(root, `round-${r}`);

function valuesOf(plan: RoundPlan, root: string, store: string, s: State, served: string | null): Values {
	const dir = roundDir(root, s.round);
	return {
		round: String(s.round),
		root,
		dir,
		store,
		...(served ? { served } : {}),
		...(s.incumbent.record ? { incumbent: s.incumbent.record } : {}),
		...(s.checkpoint ? { checkpoint: s.checkpoint.record } : {}),
		...(s.dataset ? { dataset: s.dataset } : {}),
		...(plan.collect
			? {
					collect: join(dir, "collect"),
					collected: Array.from({ length: s.round }, (_, i) => join(roundDir(root, i + 1), "collect")),
				}
			: {}),
		data: join(dir, "data"),
		...(s.checkpoint ? { trained: s.checkpoint.trained } : {}),
		converted: join(dir, "converted"),
		eval: join(dir, "eval"),
	};
}

/** The evaluation of one checkpoint and its report: a round's candidate, the baseline or the final test. */
export function evaluation(
	plan: RoundPlan,
	root: string,
	store: string,
	s: State,
	o: { id: string; record: string; dir: string; test?: boolean },
): Step[] {
	const own = o.id.startsWith("round-") ? join(roundDir(root, s.round), "eval") : join(root, o.id, "eval");
	const values = { ...valuesOf(plan, root, store, s, o.dir), checkpoint: o.record, eval: own };
	const [evaluate, report] =
		o.test && plan.test ? [plan.test.evaluate, plan.test.report] : [plan.evaluate as string[], plan.report];
	return [
		{
			id: `${o.id}/evaluate`,
			run: "command",
			argv: fill(evaluate, values),
			...(plan.serve?.for.includes("evaluate") ? { serve: o.dir } : {}),
		},
		{
			id: `${o.id}/report`,
			run: "eval-report.mjs",
			argv: [own, ...fill(report, values), "--parent", o.record, "--instances", "--store", store],
		},
	];
}

/** The steps of a round before its checkpoint is known. */
export function training(plan: RoundPlan, root: string, store: string, s: State): ((s: State) => Step)[] {
	const id = `round-${s.round}`;
	const from = s.incumbent.dir ?? plan.start.model ?? null;
	const values = (now: State) => valuesOf(plan, root, store, now, from);
	const steps: ((s: State) => Step)[] = [];
	if (plan.collect)
		steps.push((now) => ({
			id: `${id}/collect`,
			run: "command",
			argv: fill(plan.collect as string[], values(now)),
			...(plan.serve?.for.includes("collect") && from ? { serve: from } : {}),
		}));
	if (plan.admit)
		steps.push((now) => {
			const args = fill(plan.admit as string[], values(now));
			// Rollouts of unit tokens name no task (admit.mjs refuses the option for them).
			return {
				id: `${id}/admit`,
				run: "admit.mjs",
				argv: [...args, ...(args[0] === "units" ? [] : ["--with-tasks"]), "--store", store],
			};
		});
	if (plan.export)
		steps.push((now) => ({ id: `${id}/export`, run: "command", argv: fill(plan.export as string[], values(now)) }));
	const init = optionOf(plan.train, "init");
	const goesOn =
		!!s.incumbent.record && !optionOf(plan.train, "policy") && (init === undefined || init === "{served}");
	steps.push((now) => ({
		id: `${id}/train`,
		run: "train.mjs",
		argv: [
			"--name",
			id,
			"--out",
			join(roundDir(root, s.round), "train"),
			...fill(plan.train, values(now)),
			...(now.dataset ? ["--dataset", now.dataset] : []),
			...(goesOn ? ["--parent", now.incumbent.record as string] : []),
			...(goesOn && plan.convert && init === undefined ? ["--init", now.incumbent.dir as string] : []),
			"--store",
			store,
			"--resume",
		],
	}));
	return steps;
}

/** The step that makes a checkpoint servable, when the plan has one. */
export const converting = (plan: RoundPlan, root: string, store: string, s: State): Step | null =>
	plan.convert
		? {
				id: `round-${s.round}/convert`,
				run: "command",
				argv: fill(plan.convert, valuesOf(plan, root, store, s, null)),
			}
		: null;

/** The two commands of a round's gate: the proposal, then the decision on the reports (`revision` from the first). */
export function gating(plan: RoundPlan, root: string, store: string, s: State): [Step, (revision: string) => Step] {
	const id = `round-${s.round}`;
	const gate = gateOf(plan, s);
	const candidate = (s.checkpoint as { record: string }).record;
	const evidence = readsReports(gate)
		? [optionOf(gate, "gate") === "parent_vs_candidate" ? s.incumbent.report : null, s.report].filter(
				(x): x is string => !!x,
			)
		: [];
	return [
		{
			id: `${id}/propose`,
			run: "gate.mjs",
			argv: [
				"propose",
				"--kind",
				"weights",
				"--candidate",
				candidate,
				...(s.incumbent.record ? ["--parent", s.incumbent.record] : []),
				...fill(gate, valuesOf(plan, root, store, s, null)),
				"--store",
				store,
			],
		},
		(revision) => ({
			id: `${id}/decide`,
			run: "gate.mjs",
			argv: ["decide", revision, ...evidence.flatMap((e) => ["--evidence", e]), "--store", store],
		}),
	];
}

export const commandDigest = (step: Step) => digestOf({ run: step.run, argv: step.argv, serve: step.serve ?? null });
