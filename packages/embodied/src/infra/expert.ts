/**
 * `infra/gen_expert` on a robot's simulator: an expert is a code-mode program against the robot's code API at a named
 * tier, kept as an `expert` record. It is written by hand (a `--code-oracle` file), compiled from goals over the
 * platform's own grasp and motion primitives, or written by a model; it is verified by running it from start to end
 * over seeds, and replayed from the record without a model to collect demonstrations. Every run goes through
 * `--code-oracle` (../modes/code): the same sandbox, primitives and limits as a program a planner writes.
 *
 * The `expert` records of ./gen-task.ts (an `act(obs, step)` for a gymnasium environment) keep their form; the ones here
 * say `form`. This module holds the record, the goal compiler, the prompt and the verdict over seeds; the runs are
 * ../scripts/expert.mjs's.
 */
import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { basename, join } from "node:path";
import { loadOracle, manifestCodeTiers, renderPrimitives } from "../modes/code/index.ts";
import { loadManifest } from "../primitives/manifest.ts";
import { type CodeApiTier, codeEntries, codePrimitives } from "../primitives/registry.ts";
import { type Artifact, artifactError, makeArtifact } from "./records.ts";

type Json = Record<string, unknown>;

/**
 * The robots an expert runs on, with the task fields its eval.sh takes before the seeds. `records`: whose env server hands
 * a program's control steps back, so that a replay can be collected.
 */
export const EXPERT_ROBOTS: Record<string, { fields: readonly string[]; records: boolean }> = {
	libero: { fields: ["suite", "task"], records: true },
	robosuite: { fields: ["task"], records: true },
	metaworld: { fields: ["task"], records: false },
	maniskill: { fields: ["task"], records: false },
	genesis: { fields: ["task"], records: false },
};

/** The longest program a record takes. */
export const EXPERT_BYTES = 128 << 10;
/** The default share of the seeds an expert must solve to be usable. */
export const MIN_RATE = 0.8;

export type Goal = { pick: string } | { place: string; above_m?: number };
export type GoalBackend = "poses" | "grasp";

export type Verification = {
	/** Who judged: the simulator's own success signal. */
	judge: "environment";
	seeds: number[];
	successes: number;
	rate: number;
	min_rate: number;
	usable: boolean;
	/** The seeds it solved: what a replay with `--seeds kept` runs. */
	kept: number[];
	failures: { seed: number; reason: string }[];
	/** Whether the server ran every program under a uid of its own (null: a result did not say). */
	isolated: boolean | null;
};

export type ExpertBody = {
	form: "code" | "goals";
	language: "python";
	robot: string;
	/** The task it is written for: the robot's task fields without the seed. */
	task: Record<string, string>;
	/** The code tier it needs, as ../modes/code names it. */
	tier: string;
	/** It reads the simulator's state (a privileged tier). */
	privileged: boolean;
	/** Only when there are any: pi flags the task needs beside its fields (LIBERO's `--libero-type=standard`). */
	args?: string[];
	/** Only for form `goals`. */
	goals?: { backend: GoalBackend; list: Goal[] };
	sha256: string;
	source: string;
	/** Absent until it was run over seeds. */
	verification?: Verification;
};

const sha256 = (s: string) => createHash("sha256").update(s).digest("hex");
const isObject = (v: unknown): v is Json => !!v && typeof v === "object" && !Array.isArray(v);
export const isPrivileged = (tier: string) => tier === "privileged" || tier.endsWith("+privileged");

/** Flags this pipeline sets itself, or that would put another planner or another task in the program's place. */
const OWN_FLAGS = [
	"--code",
	"--code-api",
	"--code-oracle",
	"--code-rehearse",
	"--privileged",
	"--collect-flywheel-data",
	"--model",
	"--suite",
	"--task",
	"--seed",
	"--units",
	"--vla-alone",
	"--tier",
	"--preset",
	"--session-dir",
];

/** What is wrong with the pi flags of an expert, or undefined. */
export function argsError(args: readonly string[]): string | undefined {
	for (const a of args) {
		if (!/^--[a-z][a-z0-9-]*(=[^\n]*)?$/.test(a)) return `${a}: give a pi flag as --name=value`;
		if (OWN_FLAGS.includes(a.split("=")[0])) return `${a.split("=")[0]} is set by the expert's record`;
	}
	return undefined;
}

/** What is wrong with a robot, its task fields and a tier, or undefined. */
export function targetError(robot: string, task: Record<string, string>, tier: string): string | undefined {
	const known = Object.hasOwn(EXPERT_ROBOTS, robot) ? EXPERT_ROBOTS[robot] : undefined;
	if (!known) return `no experts on ${robot}; the robots are ${Object.keys(EXPERT_ROBOTS).join(", ")}`;
	const given = Object.keys(task).sort().join(", ");
	if (given !== [...known.fields].sort().join(", "))
		return `a ${robot} task is named by ${known.fields.join(" and ")}, not ${given || "nothing"}`;
	// One task: eval.sh reads a comma as a list, and LIBERO's a dash as a range.
	for (const [k, v] of Object.entries(task))
		if (!/^\w[\w.-]*$/.test(v) || (robot === "libero" && k === "task" && !/^\d+$/.test(v)))
			return `${k} ${JSON.stringify(v)} does not name one ${robot} ${k}`;
	const base = tier === "privileged" ? "high" : tier.replace(/\+privileged$/, "");
	const have = manifestCodeTiers(loadManifest(robot));
	if (!have.includes(base === "low-noexamples" ? "low" : base) || tier === "high+privileged")
		return `${robot} has no ${tier} tier; its tiers are ${have.join(", ")}, each also with +privileged (high: privileged)`;
	return undefined;
}

/** What is wrong with an `expert` record's body of this module's form, or undefined. */
export function expertError(v: unknown): string | undefined {
	if (!isObject(v)) return "not an object";
	const b = v as Partial<ExpertBody>;
	if (b.form !== "code" && b.form !== "goals") return "not a program for a robot's code API (no form)";
	if (typeof b.robot !== "string" || typeof b.tier !== "string" || !isObject(b.task)) return "no robot, task or tier";
	if (Object.values(b.task).some((x) => typeof x !== "string")) return "a task field is not text";
	const target = targetError(b.robot, b.task, b.tier);
	if (target) return target;
	if (b.privileged !== isPrivileged(b.tier)) return "privileged disagrees with the tier";
	if (typeof b.source !== "string" || !b.source.trim()) return "no program";
	if (Buffer.byteLength(b.source) > EXPERT_BYTES)
		return `the program is ${Buffer.byteLength(b.source)} bytes; at most ${EXPERT_BYTES} are taken`;
	if (b.sha256 !== sha256(b.source)) return "sha256 is not the program's";
	if (b.args !== undefined) {
		if (!Array.isArray(b.args) || !b.args.length || b.args.some((a) => typeof a !== "string"))
			return "args is not a list of flags";
		const bad = argsError(b.args);
		if (bad) return bad;
	}
	if ((b.form === "goals") !== (b.goals !== undefined)) return "goals and the form disagree";
	if (b.goals && compileGoals(b.goals.list, b.goals.backend) !== b.source) return "the program is not its goals'";
	const c = b.verification;
	if (c === undefined) return undefined;
	const whole = (x: unknown): x is number[] => Array.isArray(x) && x.every((n) => Number.isInteger(n) && n >= 0);
	if (!isObject(c) || c.judge !== "environment" || !whole(c.seeds) || !c.seeds.length || !whole(c.kept))
		return "the verification has no judge or seeds";
	if (!Array.isArray(c.failures) || c.failures.some((f) => !isObject(f) || typeof f.reason !== "string"))
		return "the verification's failures have no reasons";
	const all = [...c.kept, ...c.failures.map((f) => f.seed)].sort((x, y) => x - y);
	if (new Set(c.seeds).size !== c.seeds.length || String(all) !== String([...c.seeds].sort((x, y) => x - y)))
		return "the verification's kept and failed seeds are not its seeds";
	if (c.successes !== c.kept.length || c.rate !== c.kept.length / c.seeds.length)
		return "the verification's rate is not its seeds'";
	if (!(c.min_rate > 0 && c.min_rate <= 1) || c.usable !== c.rate >= c.min_rate)
		return "the verification's verdict is not its rate's";
	return undefined;
}

/** A body from its parts; throws on what expertError refuses. */
export function expertBody(
	o: Pick<ExpertBody, "robot" | "task" | "tier" | "source"> & { args?: string[]; goals?: ExpertBody["goals"] },
): ExpertBody {
	const body: ExpertBody = {
		form: o.goals ? "goals" : "code",
		language: "python",
		robot: o.robot,
		task: o.task,
		tier: o.tier,
		privileged: isPrivileged(o.tier),
		...(o.args?.length ? { args: o.args } : {}),
		...(o.goals ? { goals: o.goals } : {}),
		sha256: sha256(o.source),
		source: o.source,
	};
	const error = expertError(body);
	if (error) throw new Error(error);
	return body;
}

/**
 * A `--code-oracle` file as an expert: its tier and task fields from its header unless given, its prelude inlined. Throws
 * where the header and what was given disagree.
 */
export function expertFromFile(
	ref: string,
	dir: string,
	o: { robot: string; task: Record<string, string>; tier?: string; args?: string[] },
): { body: ExpertBody; name: string } {
	const file = loadOracle(ref, dir);
	const task = { ...o.task };
	for (const k of EXPERT_ROBOTS[o.robot]?.fields ?? []) {
		const says = file.header[k];
		if (says === undefined) continue;
		if (task[k] !== undefined && task[k] !== says)
			throw new Error(`${file.name} is written for ${k} ${says}, not ${task[k]}`);
		task[k] = says;
	}
	if (o.tier && file.header.tier && o.tier !== file.header.tier)
		throw new Error(`${file.name} is written for the ${file.header.tier} tier, not ${o.tier}`);
	const tier = o.tier ?? file.header.tier;
	if (!tier) throw new Error(`${file.name} names no tier: pass --tier`);
	return {
		body: expertBody({ robot: o.robot, task, tier, source: file.code, args: o.args }),
		name: basename(file.path),
	};
}

const GOAL_PROGRAMS: Record<GoalBackend, { needs: string[]; program: (goals: string) => string }> = {
	/** The perception (or, privileged, simulator) poses and the Cartesian motion of the high tier. */
	poses: {
		needs: ["sample_grasp_pose", "get_object_pose", "goto_pose", "open_gripper", "close_gripper"],
		program: (goals) => `import json
import numpy as np

GOALS = json.loads(${goals})
quat = np.array([0.0, 1.0, 0.0, 0.0])


def up(metres):
    return np.array([0.0, 0.0, metres])


for goal in GOALS:
    if "pick" in goal:
        pos, quat = sample_grasp_pose(goal["pick"])
        if pos is None:
            raise RuntimeError("no grasp pose for " + goal["pick"])
        pos = np.asarray(pos, dtype=float)
        open_gripper()
        goto_pose(pos, quat, z_approach=0.1)
        close_gripper()
        goto_pose(pos + up(0.2), quat)
    else:
        pos = get_object_pose(goal["place"])[0]
        if pos is None:
            raise RuntimeError("no pose for " + goal["place"])
        pos = np.asarray(pos, dtype=float) + up(goal.get("above_m", 0.05))
        goto_pose(pos, quat, z_approach=0.1)
        open_gripper()
        goto_pose(pos + up(0.1), quat)
`,
	},
	/** The deployment's grasp provider and its executors (obs/grasp), on the low tier. */
	grasp: {
		needs: ["plan_grasp", "execute_grasp", "plan_place", "execute_place"],
		program: (goals) => `import json

GOALS = json.loads(${goals})
held = None


def run(plan, execute, what):
    # A leg that stopped short moved the robot, so the plan is made again, once.
    for last in (False, True):
        planned = plan()
        done = execute(planned["active"])
        if not (done.get("error") or done.get("stalled")):
            return planned["active"]
        if last:
            raise RuntimeError(what + ": " + str(done.get("error") or "stopped short"))


for goal in GOALS:
    if "pick" in goal:
        held = run(lambda: plan_grasp(goal["pick"]), execute_grasp, "pick " + goal["pick"])
    else:
        run(lambda: plan_place(goal["place"], held), execute_place, "place " + goal["place"])
`,
	},
};

/** What is wrong with a list of goals, or undefined: picks and places in turn, a pick first. */
export function goalsError(goals: unknown): string | undefined {
	if (!Array.isArray(goals) || !goals.length) return "goals is a list of {pick} and {place, above_m?} objects";
	for (const [i, g] of goals.entries()) {
		const kind = i % 2 ? "place" : "pick";
		const what = isObject(g) ? g[kind] : undefined;
		if (typeof what !== "string" || !what.trim()) return `goal ${i} is not a ${kind}: picks and places take turns`;
		const extra = Object.keys(g as Json).filter((k) => k !== kind && !(k === "above_m" && kind === "place"));
		if (extra.length) return `goal ${i} has ${extra.join(", ")}, which a ${kind} does not take`;
		const above = (g as Json).above_m;
		if (above !== undefined && !(typeof above === "number" && above >= 0 && above <= 0.5))
			return `goal ${i}: above_m is a height from 0 to 0.5 m`;
	}
	return undefined;
}

/** The program that carries out `goals` over the primitives of `backend`. */
export function compileGoals(goals: Goal[], backend: GoalBackend): string {
	const error = goalsError(goals);
	if (error) throw new Error(error);
	if (!Object.hasOwn(GOAL_PROGRAMS, backend))
		throw new Error(`the goal backends are ${Object.keys(GOAL_PROGRAMS).join(", ")}`);
	if (backend === "grasp" && goals.some((g) => "above_m" in g))
		throw new Error("above_m is the poses backend's: the grasp provider plans the height itself");
	// The goals cross as a JSON text in a string literal: nothing of them is code.
	return GOAL_PROGRAMS[backend].program(JSON.stringify(JSON.stringify(goals)));
}

/** Goals as an expert, on the backend the robot has at that tier. */
export function expertFromGoals(o: {
	robot: string;
	task: Record<string, string>;
	tier: string;
	goals: Goal[];
	args?: string[];
}): ExpertBody {
	const wrong = targetError(o.robot, o.task, o.tier);
	if (wrong) throw new Error(wrong);
	const names = new Set(codeEntries(loadManifest(o.robot), o.tier as CodeApiTier, () => true).map((e) => e.name));
	const backend = (Object.keys(GOAL_PROGRAMS) as GoalBackend[]).find((b) =>
		GOAL_PROGRAMS[b].needs.every((n) => names.has(n)),
	);
	if (!backend)
		throw new Error(
			`${o.robot}'s ${o.tier} tier has neither goal backend's primitives (${Object.values(GOAL_PROGRAMS)
				.map((b) => b.needs.join(", "))
				.join("; or ")})`,
		);
	return expertBody({ ...o, source: compileGoals(o.goals, backend), goals: { backend, list: o.goals } });
}

/** A body as a record. `parents`: the unverified expert a verified one was made from. */
export function expertRecord(
	body: ExpertBody,
	o: { params?: Json; run?: string; parents?: string[] } = {},
): Artifact<ExpertBody> {
	const error = expertError(body);
	if (error) throw new Error(`not an expert: ${error}`);
	return makeArtifact("expert", body, {
		pipeline: "infra/gen_expert",
		params: o.params,
		run: o.run ?? null,
		parents: o.parents,
	});
}

/** What is wrong with a record as an expert this module can run, or undefined. */
export function expertRecordError(record: unknown): string | undefined {
	const bad = artifactError(record);
	if (bad) return bad;
	const r = record as Artifact;
	return r.kind === "expert" ? expertError(r.body) : `a ${r.kind} record, not an expert`;
}

/**
 * The file `--code-oracle` runs: a header that names the record, the tier and the task (which ../modes/code holds the episode
 * to), then the program. The blank line ends the header, so no comment of the program's own is read as one.
 */
export function programFile(record: Artifact<ExpertBody>): { name: string; text: string; sha256: string } {
	const b = record.body;
	const head = [
		`# expert: ${record.id}`,
		`# tier: ${b.tier}`,
		...Object.entries(b.task)
			.sort()
			.map(([k, v]) => `# ${k}: ${v}`),
	];
	const text = `${head.join("\n")}\n\n${b.source}`;
	return { name: `${record.id}.py`, text, sha256: sha256(text) };
}

/** Seeds as eval.sh takes them (`0-4,7`), each once, in the order given; throws on anything else. */
export function parseSeeds(text: string): number[] {
	const out = new Set<number>();
	for (const part of text.split(",")) {
		const m = /^(\d{1,9})(?:-(\d{1,9}))?$/.exec(part.trim());
		const [lo, hi] = m ? [Number(m[1]), Number(m[2] ?? m[1])] : [1, 0];
		if (hi < lo || hi - lo >= 10_000)
			throw new Error(`--seeds takes numbers and ranges (0-9,20), not ${JSON.stringify(text)}`);
		for (let s = lo; s <= hi; s++) out.add(s);
	}
	return [...out];
}

/** The line of eval.sh (and, after the robot's name, of eval-parallel.sh) that runs a program over seeds. */
export function evalArgs(body: ExpertBody, program: string, out: string, seeds: number[], collect: boolean): string[] {
	const api = body.tier === "privileged" ? "high" : body.tier.replace(/\+privileged$/, "");
	return [
		out,
		...EXPERT_ROBOTS[body.robot].fields.map((f) => body.task[f]),
		seeds.join(","),
		"--code=true",
		`--code-api=${api}`,
		...(body.privileged ? ["--privileged"] : []),
		`--code-oracle=${program}`,
		...(body.args ?? []),
		...(collect ? ["--collect-flywheel-data"] : []),
	];
}

/** One seed's run: `success` null when it has no verdict (the environment failed, or it did not run). */
export type SeedRun = {
	seed: number;
	success: boolean | null;
	reason: string | null;
	isolated: boolean | null;
	report: Json | null;
};

const read = (path: string): Json | null => {
	try {
		const v = JSON.parse(readFileSync(path, "utf8"));
		return isObject(v) ? v : null;
	} catch {
		return null;
	}
};

/** What the cells below `out` say of `seeds` for the program with this SHA-256 (programFile's). */
export function readSeeds(out: string, seeds: number[], programSha: string): SeedRun[] {
	const cells = existsSync(out)
		? readdirSync(out, { withFileTypes: true })
				.filter((d) => d.isDirectory())
				.map((d) => d.name)
		: [];
	return seeds.map((seed) => {
		const mine = cells.filter((c) => c.endsWith(`_s${seed}`));
		const none = (reason: string): SeedRun => ({ seed, success: null, reason, isolated: null, report: null });
		if (mine.length !== 1) return none(mine.length ? `several cells of seed ${seed}` : "it did not run");
		const r = read(join(out, mine[0], "result.json"));
		if (!r) return none("no result");
		if (r.status !== "success" && r.status !== "failure")
			return none(`${String(r.status)}${typeof r.error === "string" ? `: ${r.error.slice(0, 500)}` : ""}`);
		// A verdict on another program is none on this one.
		if (r.code_oracle_sha256 !== programSha) return none("the result is another program's");
		const run = read(join(out, mine[0], "code_oracle.json"))?.run;
		const report = isObject(run) ? run : null;
		const ended = report && report.status !== "ran" ? `the program ended with ${String(report.status)}${report.limit ? ` (${String(report.limit)})` : ""}: ${String(report.error ?? "no error given").slice(0, 500)}` : "the program ran to its end and the task was not solved"; // biome-ignore format: one line
		return {
			seed,
			success: r.status === "success",
			reason: r.status === "success" ? null : ended,
			isolated: typeof r.code_isolated === "boolean" ? r.code_isolated : null,
			report,
		};
	});
}

/** The verdict over seeds; throws while a seed has none (a rerun runs exactly those again). */
export function verify(runs: SeedRun[], minRate = MIN_RATE): Verification {
	if (!(minRate > 0 && minRate <= 1)) throw new Error("the least success rate is above 0 and at most 1");
	if (!runs.length) throw new Error("no seed was run");
	const open = runs.filter((r) => r.success === null);
	if (open.length)
		throw new Error(`${open.length} of ${runs.length} seeds have no verdict (${open.slice(0, 3).map((r) => `seed ${r.seed}: ${r.reason}`).join("; ")}); run it again to retry them`); // biome-ignore format: one line
	const kept = runs.filter((r) => r.success).map((r) => r.seed);
	const rate = kept.length / runs.length;
	return {
		judge: "environment",
		seeds: runs.map((r) => r.seed),
		successes: kept.length,
		rate,
		min_rate: minRate,
		usable: rate >= minRate,
		kept,
		failures: runs.filter((r) => !r.success).map((r) => ({ seed: r.seed, reason: r.reason ?? "no reason given" })),
		isolated: runs.some((r) => r.isolated === null) ? null : runs.every((r) => r.isolated),
	};
}

export type RawEpisode = { seed: number; path: string; space: string | null };

/**
 * The raw Flywheel episodes below `root` that the record's program left, one per seed: the last one, since a seed
 * whose run had no verdict is run again. An episode of another planner or another expert is not taken.
 */
export function rawEpisodes(root: string, robot: string, id: string, seeds: number[]): RawEpisode[] {
	const last = new Map<number, RawEpisode & { name: string }>();
	const walk = (dir: string, depth: number) => {
		if (!existsSync(dir) || depth > 5) return;
		for (const d of readdirSync(dir, { withFileTypes: true })) {
			if (!d.isDirectory() || d.name.endsWith(".partial")) continue;
			const path = join(dir, d.name);
			if (!d.name.startsWith("episode_")) {
				walk(path, depth + 1);
				continue;
			}
			const m = read(join(path, "episode.json"));
			const seed = m?.seed;
			if (m?.planner !== "expert" || m.expert !== id || typeof seed !== "number") continue;
			// The name begins with its time in UTC.
			if (d.name > (last.get(seed)?.name ?? ""))
				last.set(seed, { seed, path, name: d.name, space: typeof m.space === "string" ? m.space : null });
		}
	};
	walk(join(root, "raw", robot), 0);
	return seeds.flatMap((s) => {
		const e = last.get(s);
		return e ? [{ seed: e.seed, path: e.path, space: e.space }] : [];
	});
}

export const SYSTEM_PROMPT = [
	"You write a program that solves a robot task in simulation, start to end, without looking at anything it prints.",
	"The program is Python and runs once, in a sandbox. It may import numpy and the standard library's math and json. The functions listed are already defined: call them, define none of them. Nothing else reaches the robot.",
	"The object poses differ from one seed to the next, so read them through the functions; never write a coordinate you were not given.",
	"It is judged by the simulator's own success signal over several seeds. Raise an error where a step cannot go on, with what went wrong in its text.",
	"Reply with one fenced ```python``` block holding the whole program.",
].join("\n");

/** The first prompt: the task, the API of the tier, and reference programs of other tasks. */
export function expertPrompt(o: {
	robot: string;
	task: Record<string, string>;
	tier: string;
	instruction: string;
	have: string[];
	references: { name: string; source: string }[];
}): string {
	const api = codePrimitives(loadManifest(o.robot), o.tier as CodeApiTier, (c) => o.have.includes(c));
	if (!api.length)
		throw new Error(`${o.robot}'s ${o.tier} tier has no function without the capabilities left out (--have)`);
	return [
		`Task: ${o.instruction.trim()}`,
		`Robot: ${o.robot} (${Object.entries(o.task)
			.map(([k, v]) => `${k} ${v}`)
			.join(", ")})`,
		"",
		"# The functions",
		"```python",
		renderPrimitives(api),
		"```",
		...o.references.flatMap((r) => [
			"",
			`# A program for another task (${r.name})`,
			"```python",
			r.source.trim(),
			"```",
		]),
		"",
		"Write the program.",
	].join("\n");
}

/** The program in a reply (its last fenced Python block), or why there is none. */
export function extractProgram(reply: string): { source: string } | { error: string } {
	const blocks = [...reply.matchAll(/```[ \t]*([A-Za-z]*)[ \t]*\r?\n([\s\S]*?)```/g)].filter((m) =>
		["python", "py", ""].includes(m[1].toLowerCase()),
	);
	const source = blocks.at(-1)?.[2].trimEnd();
	if (!source?.trim()) return { error: "the reply holds no fenced Python block" };
	if (Buffer.byteLength(source) > EXPERT_BYTES) return { error: `the program is over ${EXPERT_BYTES} bytes` };
	return { source: `${source}\n` };
}

const tail = (v: unknown, n: number) => {
	const s = typeof v === "string" ? v.trim() : v === undefined || v === null ? "" : JSON.stringify(v);
	return s.length > n ? `...${s.slice(-n)}` : s;
};
/** How many failed seeds a correction shows. */
const SHOWN = 2;

/** What the runs showed of a program that did not hold: the seeds, and the reports of the first failed ones. */
export function runEvidence(runs: SeedRun[]): string {
	const failed = runs.filter((r) => r.success === false);
	return [
		`It solved ${runs.length - failed.length} of ${runs.length} seeds.`,
		...failed
			.slice(0, SHOWN)
			.flatMap((r) => [
				"",
				`Seed ${r.seed}: ${r.reason}`,
				...(r.report
					? [
							`calls (the last ones): ${tail(r.report.calls, 3000) || "none"}`,
							`printed: ${tail(r.report.stdout, 1500) || "nothing"}`,
							...(r.report.traceback ? [`traceback: ${tail(r.report.traceback, 1500)}`] : []),
						]
					: []),
			]),
	].join("\n");
}

/** The prompt that asks again: the first prompt, the last program, and why it did not stand. */
export const expertCorrection = (prompt: string, source: string | null, why: string): string =>
	[
		prompt,
		"",
		"# Your last program",
		...(source === null ? ["(There was none.)"] : ["```python", source.trim(), "```"]),
		"",
		`It did not stand. ${why}`,
		"",
		"Say in a few lines what the runs show, then write the whole program again. It will be run on other seeds than these.",
	].join("\n");
