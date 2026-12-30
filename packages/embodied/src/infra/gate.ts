/**
 * The revision gate (`evo/gate`): a candidate artifact (a memory snapshot, a skill, a checkpoint, a harness change)
 * replaces its parent only once its gate accepted it on stored evidence, and only accepted candidates are what
 * `current` hands to the run that reads that kind. The protocol of evaluating retained improvements, made executable.
 *
 *   Revision { id, kind, parent, candidate, feedback, gate: {type, suite, episodes, threshold, regressions_suite},
 *              allowed_diff, evidence, decision: pending | accepted | rejected, reason, decided, decided_by, used_by }
 *
 * Gates (`type`):
 * - `none`: accepted when decided, without evidence (a paper whose own gate is none is reproduced with none).
 * - `train_success`, `held_out`: the candidate's report on `suite` (its training tasks, or tasks it was not built on)
 *   reaches `threshold`.
 * - `parent_vs_candidate`: the reports of parent and candidate on `suite`, over the same episodes and under the same
 *   composition but for what the revision's kind changes (`ALLOWED_DIFF`, widened per revision by `allowed_diff`):
 *   accepted when the candidate's rate minus the parent's reaches `threshold`.
 * - `human`: a person decides (`judge`), never `decide`.
 * A threshold gate (`train_success`, `held_out`, `parent_vs_candidate`) may name a `metric` (`{name, better}`): then
 * it reads, in place of the rate, the mean of that number over the report's counted episodes (the scored ones, with a
 * suite those a split of it claims: a plain mean over episodes, whatever the suite's scoring rule). The number is one
 * of an episode's own (`env_steps`, `turns`, `tool_calls`, `cost_usd`) or one of its `metrics` (./eval-report.ts: an
 * eval cell's `metrics`, a training job's `task_return` and `x_displacement`). `threshold` is then in the metric's
 * unit: what the candidate's mean must reach (at least it when higher is better, at most it when lower is), or under
 * `parent_vs_candidate` the improvement (the candidate's mean minus the parent's when higher is better, the parent's
 * minus the candidate's when lower is). A counted episode without the number decides nothing. The sign test then
 * counts the episodes in which one of the two did strictly better. Success is then not compared (the reason states
 * both rates): a candidate that spends fewer steps because it gives up sooner passes, unless `max_lost` or a
 * `regressions_suite` holds it. A mean hides the spread: two candidates with the
 * same mean and very different worst episodes pass alike, and the sign test is the only test made.
 * `max_lost` (`parent_vs_candidate`, with or without a metric): the candidate is rejected when the parent solved more
 * than that many episodes the candidate did not (0: no success of the incumbent is lost).
 * With `regressions_suite` the candidate must also not score below its parent there (same checks; under a metric, its
 * mean there is not worse than the parent's). Every gate but
 * `held_out` may name no suite: then its reports are of episodes run without one (a robot with no suite file, or the
 * candidate's own training episodes).
 *
 * `evo/environment`: an `environment` revision whose candidate is a generated `task` or `scene` has no parent to
 * beat. Its gate is `train_success` without a suite: the report of a policy trained on the candidate (rl-report.mjs
 * --parent <task or scene>, which checks that the job ran on it) reaches `threshold` over at least `episodes`
 * episodes. The judge is the candidate's own (the task's checker, the scene environment's success flag): under a
 * threshold gate (`train_success`, `held_out`) a report that names another judge, or none, decides nothing, and the
 * reason of the decision names the judge. A report that names no judge is one eval-report.mjs wrote, which takes the
 * record it evaluated on trust: nothing checked that its episodes ran in the candidate. This is evidence that the
 * environment can be solved, not that it is a good one: a task that is too easy, or whose checker is wrong, passes.
 * One flow is left as it was: `parent_vs_candidate`, which compares the candidate with its parent on the same episodes
 * of a suite (a robot profile edited under an environment revision) and claims nothing about a policy trained on it.
 *
 * `evo/morphology`: a `morphology` revision's candidate is a body, an `asset` record of one (./asset.ts). It is decided
 * on reports of policies trained on a body (./morphology.ts, or rl-report.mjs --parent <asset>), either way a job on
 * the body's environment judged by that environment's own success flag (the body moved forward by at least the job's
 * `min_dx`). Without a parent the gate is `train_success` as for a scene, and the reason names the judge. Against a
 * parent body it is `parent_vs_candidate`: the two reports ran the same job, each on its own body, so the compositions
 * may differ in `assets` and nothing else. That difference is allowed only between two bodies whose reports each hold
 * their own body's model (BODY_DIFF), not by the revision's kind: ALLOWED_DIFF for `morphology` is empty. In both, a
 * report whose `assets.body` is not its body's `xml_sha256`, or that names another judge or none, decides nothing. Success is a threshold on a continuous fitness, so this shows
 * that a policy got the body to move that far, not that the body is a good one. An asset that is no body is read as
 * every other candidate is.
 *
 * `evo/harness`: a `harness` record is a folder (./harness.ts: a prompt section and the flags it needs), and a report of
 * one, the regressions pair's too, is of runs that read it: its composition names the record's digest (`harness`). What
 * two folders' reports may differ in is what the folders say, not ALLOWED_DIFF's list: `harness`, and where they declare
 * different flags, of `params` those flags and the fields such a flag can move (HARNESS_DIFF, HARNESS_FLAG_DIFF). Another
 * flag, or another version of the code, is a difference the candidate did not declare. The reason names what changed
 * (the prompt, each flag with both values, and for one a folder does not declare the regressions suite's value too
 * where that was another) and the fields the reports differ in. A `harness` record written by hand, without a
 * harness.json, is read as it was before there were such folders, and its reports do not compare with a folder's. The
 * gate compares two success rates and makes no statistical test: on few episodes their difference may be chance.
 *
 * `evo/tool`: a `tool` revision's candidate is a harness folder with tools (tools/<name>.py, which a code-mode program
 * calls), and it differs from its parent folder in tools/ alone: a folder that also changes the prompt or a flag is a
 * `harness` revision. Its reports are held to what a harness's are (each names its folder's digest, and they differ in
 * nothing else), and one thing more: the candidate's report on the gate's suite has a scored episode that called a
 * tool the candidate adds or changes, or nothing is decided, since a rate that no call of the tool went into says
 * nothing of it. A candidate that only removes tools has no such call to show. The reason lists each changed tool with
 * its calls and the episodes that made them; a `harness` revision whose folders differ in tools too lists them in the
 * same words and asks for no call. The calls are the sandboxed programs' own word (a lower bound), and a call is not
 * a use that mattered: a program may call a tool and ignore what it returns. Both kinds change the one record a run
 * reads, so `current` follows the accepted revisions of both as one line.
 *
 * `evo/weights`: a `weights` revision's candidate is a `checkpoint`. When the training front wrote it (./train.ts), two
 * things more are read from the record. `validation` (`{name, better, threshold}`) holds the trainer's own validation
 * number at the checkpoint's step to a threshold, or under `parent_vs_candidate` to an improvement on the parent's,
 * beside whatever the reports say: both must pass. It decides nothing unless both numbers are of the same kind and
 * were measured on the same data. A `parent_vs_candidate` gate that names a validation and nothing else reads no
 * report: a lower loss alone, which says nothing of success. And the counted episodes of the candidate's report are
 * compared with the task instances the checkpoint, and every checkpoint it started from, was trained on: under
 * `held_out`, or with `disjoint`, one episode in common decides nothing, and so does an episode or a training whose
 * instances are not known. The other gates state in the reason how many there are, or that it is not known.
 *
 * A report evaluated the record its `parents` name (eval-report.mjs --parent); for a memory or skill revision it must
 * also have run with that record's library (./libraries.ts: its composition names the record's digest, which the run
 * recorded at its start). A report with an invalid episode,
 * fewer scored episodes than the gate's `episodes`, or evaluating both or neither is no evidence: the revision stays
 * pending and the refusal says why. A decision is final; `used_by` lists the runs that used an accepted candidate.
 * Revisions live in the record store under `revisions/<id>.json`.
 */

import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { isBodyAsset } from "./asset.ts";
import { COMPARED, compositionDiff, type EvalReport, reportRate } from "./eval-report.ts";
import { isSceneTask } from "./gen-env.ts";
import { changedFlags, changedTools, type Harness, readHarnessRecord } from "./harness.ts";
import { overlap } from "./instances.ts";
import { GATES } from "./modules/index.ts";
import { canonical, hasArtifact, type Kind, kindOfId, readArtifact } from "./records.ts";
import { readTrained, trainedOn } from "./train.ts";

export const REVISION_KINDS = [
	"memory",
	"skill",
	"weights",
	"harness",
	"environment",
	"dataset",
	"reward",
	"tool",
	"morphology",
] as const;
export type RevisionKind = (typeof REVISION_KINDS)[number];
export type GateType = (typeof GATES)[number];
export type Decision = "pending" | "accepted" | "rejected";

/** The record kinds a revision of each kind may propose as its candidate (and name as its parent). */
export const CANDIDATE_KINDS: Record<RevisionKind, Kind[]> = {
	memory: ["memory"],
	skill: ["skill"],
	weights: ["checkpoint"],
	harness: ["harness"],
	environment: ["scene", "task", "asset", "checker", "expert"],
	dataset: ["dataset"],
	reward: ["reward"],
	tool: ["harness"],
	morphology: ["asset"],
};

/**
 * The composition fields a revision of each kind changes by its nature, so its parent's and candidate's reports may
 * differ there (eval-report.ts COMPARED, and `code`); the others must be the same unless the revision allows them.
 */
export const ALLOWED_DIFF: Record<RevisionKind, string[]> = {
	// A user's stored preferences are memory too: what a run reads of them (--preferences) may be what the revision
	// changes.
	memory: ["memory", "preferences"],
	skill: ["skills"],
	weights: ["model"],
	// A limits file is the harness's configuration, as its path among the flags is; so are the in-context examples, and
	// the speed caps a robot profile holds (the ROS 2 bridge's --ros-profile). Two harness folders say themselves what
	// they change, and may differ in no more than that: HARNESS_DIFF.
	harness: ["code", "params", "modules", "prompts", "code_api", "limits", "demos", "profile"],
	// A robot profile also holds the topics, the workspace box and the rate the robot runs in.
	environment: ["profile"],
	dataset: [],
	reward: [],
	// The folder's digest, which is all a changed tool moves; two folders' own terms (HARNESS_DIFF) say the same.
	tool: ["harness"],
	// Nothing by the kind alone: two bodies differ in `assets`, and that is allowed where both were checked (BODY_DIFF).
	morphology: [],
};
/**
 * What the reports of a parent body and a candidate body may differ in besides: the body is a file the job's
 * environment was given, so the two trainings differ in its digest. It is allowed only when both records are bodies
 * and each report passed `ownBody`, which is what ties a report's assets to its record. Two assets that are no bodies
 * have no such tie, and their reports must agree in `assets` as every other candidate's do.
 */
export const BODY_DIFF: readonly string[] = ["assets"];
/**
 * What the reports of two harness folders may differ in, in place of ALLOWED_DIFF.harness: the folder's digest, which
 * is all that a changed prompt moves.
 */
export const HARNESS_DIFF: readonly string[] = ["harness"];
/**
 * What they may differ in besides when the folders declare different flags: the fields such a flag can move, and of
 * `params` those flags alone. Not `code`, which no flag moves, and not the two whose flags are no harness's to declare
 * (./harness.ts): `profile`, the robot an episode runs on, and `limits`, the file an operator holds the actions to.
 */
export const HARNESS_FLAG_DIFF: readonly string[] = [
	"modules",
	"prompts",
	"code_api",
	"demos",
	"aux_models",
	"memory",
	"skills",
	"preferences",
	"planner",
];
const FIELDS: readonly string[] = [...COMPARED, "code"];

/** The composition field that names, by digest, the library a run read: for a revision of a library. */
export const LIBRARY_FIELD: Partial<Record<RevisionKind, "memory" | "skills">> = { memory: "memory", skill: "skills" };

export type Gate = {
	type: GateType;
	suite: string | null;
	episodes: number | null;
	threshold: number | null;
	regressions_suite: string | null;
	/** Only when given (so a gate without it keeps its bytes): the highest `chanceOf` a parent_vs_candidate gate accepts. */
	max_chance?: number;
	/**
	 * Only when given: the number the gate reads in place of the success rate, as the mean over the counted episodes,
	 * and whether more or less of it is better.
	 */
	metric?: Metric;
	/** Only when given: the most episodes the parent solved and the candidate did not that a parent_vs_candidate gate accepts. */
	max_lost?: number;
	/** Only when given (`weights`): the trainer's validation number the checkpoint must hold beside the reports. */
	validation?: Metric & { threshold: number };
	/** Only when given (`weights`): no counted episode may be one the checkpoint was trained on, whatever the gate's type. */
	disjoint?: true;
};

export type Metric = { name: string; better: "higher" | "lower" };

/** An episode's own numbers a gate's metric may name; any other name is one of the episode's `metrics`. */
export const EPISODE_NUMBERS = ["env_steps", "turns", "tool_calls", "cost_usd"] as const;

export type Revision = {
	id: string;
	kind: RevisionKind;
	parent: string | null;
	candidate: string;
	feedback: string[];
	gate: Gate;
	allowed_diff: string[];
	evidence: string[];
	decision: Decision;
	reason: string | null;
	decided: string | null;
	decided_by: string | null;
	used_by: string[];
	created: string;
};

export type Proposal = {
	kind: string;
	candidate: string;
	parent?: string | null;
	feedback?: string[];
	gate: Omit<Partial<Gate>, "type"> & { type: string };
	allowed_diff?: string[];
};

const dirOf = (store: string) => join(store, "revisions");
const pathOf = (store: string, id: string) => {
	if (!/^revision-[0-9a-f]{16}$/.test(id)) throw new Error(`${id} is not a revision id (revision-<16 hex>)`);
	return join(dirOf(store), `${id}.json`);
};

const METRIC_NAME = /^[a-z][a-z0-9_]{0,39}$/;

/** A `parent_vs_candidate` gate that names a validation and nothing an eval report decides: it reads no report. */
const validationAlone = (g: Omit<Partial<Gate>, "type"> & { type: string }) =>
	g.type === "parent_vs_candidate" &&
	!!g.validation &&
	(
		["suite", "episodes", "threshold", "regressions_suite", "max_chance", "metric", "max_lost", "disjoint"] as const
	).every((k) => g[k] === undefined || g[k] === null);

/** What is wrong with a gate for a revision with or without a parent, or undefined. */
export function gateError(
	g: Omit<Partial<Gate>, "type"> & { type: string },
	hasParent: boolean,
	suites?: string[],
): string | undefined {
	if (!(GATES as readonly string[]).includes(g.type)) return `gate ${g.type} is not one of ${GATES.join(", ")}`;
	const given = (k: keyof Gate) => g[k] !== undefined && g[k] !== null;
	if (g.type === "none" || g.type === "human") {
		const extra = (
			[
				"suite",
				"episodes",
				"threshold",
				"regressions_suite",
				"max_chance",
				"metric",
				"max_lost",
				"validation",
				"disjoint",
			] as const
		).filter(given);
		return extra.length ? `a ${g.type} gate takes no ${extra.join(", ")}` : undefined;
	}
	if (g.type === "parent_vs_candidate" && !hasParent) return "a parent_vs_candidate gate needs the parent";
	if (given("regressions_suite") && !hasParent)
		return "regressions_suite compares the candidate with its parent: name the parent";
	if (!given("suite") && g.type === "held_out") return "a held_out gate needs its suite (the tasks held out)";
	for (const s of [g.suite, g.regressions_suite])
		if (s !== undefined && s !== null && suites && !suites.includes(s))
			return `suite ${s} is not one of ${suites.join(", ")}`;
	if (given("disjoint") && g.disjoint !== true) return "disjoint is true or not given";
	if (given("validation")) {
		const v = g.validation as unknown;
		if (typeof v !== "object" || Array.isArray(v)) return "validation is {name, better, threshold}";
		const { name, better, threshold, ...rest } = v as Record<string, unknown>;
		if (typeof name !== "string" || !METRIC_NAME.test(name)) return "validation.name is not a metric's name";
		if (better !== "higher" && better !== "lower") return "validation.better is higher or lower";
		if (typeof threshold !== "number" || !Number.isFinite(threshold))
			return `validation.threshold is a number${g.type === "parent_vs_candidate" ? " (how much better the candidate's must be than the parent's)" : " (what the candidate's must reach)"}`;
		if (Object.keys(rest).length)
			return `validation takes name, better and threshold, not ${Object.keys(rest).join(", ")}`;
		if (validationAlone(g)) return undefined;
	}
	if (!Number.isInteger(g.episodes) || (g.episodes as number) < 1)
		return `a ${g.type} gate needs episodes, a whole number of at least 1`;
	const t = g.threshold;
	if (given("metric")) {
		const m = g.metric as unknown;
		if (typeof m !== "object" || Array.isArray(m)) return "metric is {name, better}";
		const { name, better, ...rest } = m as Record<string, unknown>;
		if (typeof name !== "string" || !METRIC_NAME.test(name))
			return `metric.name ${JSON.stringify(name)} is not a metric's name (a lower-case letter, then at most 39 lower-case letters, digits or _)`;
		if (better !== "higher" && better !== "lower") return "metric.better is higher or lower";
		if (Object.keys(rest).length) return `metric takes name and better, not ${Object.keys(rest).join(", ")}`;
		if (typeof t !== "number" || !Number.isFinite(t))
			return `a ${g.type} gate on a metric needs a threshold, a number in the metric's unit${g.type === "parent_vs_candidate" ? " (how much better the candidate's mean must be than the parent's)" : " (what the candidate's mean must reach)"}`;
	} else {
		const [lo, hi] = g.type === "parent_vs_candidate" ? [-1, 1] : [0, 1];
		if (typeof t !== "number" || !Number.isFinite(t) || t < lo || t > hi)
			return `a ${g.type} gate needs a threshold from ${lo} to ${hi}${g.type === "parent_vs_candidate" ? " (the candidate's rate minus the parent's)" : " (the candidate's rate)"}`;
	}
	if (given("max_lost")) {
		const m = g.max_lost;
		if (g.type !== "parent_vs_candidate")
			return `a ${g.type} gate takes no max_lost: it compares no episodes with a parent's`;
		if (!Number.isInteger(m) || (m as number) < 0) return "max_lost is a whole number of at least 0";
	}
	if (given("max_chance")) {
		const c = g.max_chance;
		if (g.type !== "parent_vs_candidate")
			return `a ${g.type} gate takes no max_chance: it compares no episodes with a parent's`;
		if (typeof c !== "number" || !(c > 0 && c < 1)) return "max_chance is a probability above 0 and below 1";
	}
	return undefined;
}

export function readRevision(store: string, id: string): Revision {
	const path = pathOf(store, id);
	if (!existsSync(path)) throw new Error(`${id}: no such revision in ${store}`);
	const r = JSON.parse(readFileSync(path, "utf8")) as Revision;
	if (r.id !== id) throw new Error(`${path} holds ${r.id}, not ${id}`);
	return r;
}

export function listRevisions(store: string): Revision[] {
	if (!existsSync(dirOf(store))) return [];
	return readdirSync(dirOf(store))
		.filter((f) => /^revision-[0-9a-f]{16}\.json$/.test(f))
		.map((f) => readRevision(store, f.slice(0, -5)))
		.sort((a, b) => (a.created === b.created ? (a.id < b.id ? -1 : 1) : a.created < b.created ? -1 : 1));
}

function save(store: string, r: Revision) {
	mkdirSync(dirOf(store), { recursive: true });
	const path = pathOf(store, r.id);
	const tmp = `${path}.${process.pid}.tmp`;
	writeFileSync(tmp, `${JSON.stringify(r, null, 2)}\n`);
	renameSync(tmp, path);
}

/** Run `f` holding the revision's lock (an exclusively created file): two gate commands never update one revision at once. */
function locked<T>(store: string, id: string, f: () => T): T {
	mkdirSync(dirOf(store), { recursive: true });
	const lock = `${pathOf(store, id)}.lock`;
	try {
		writeFileSync(lock, `${process.pid}\n`, { flag: "wx" });
	} catch (e) {
		if ((e as NodeJS.ErrnoException).code === "EEXIST")
			throw new Error(`${id}: another gate command holds ${lock} (remove it if none runs)`);
		throw e;
	}
	try {
		return f();
	} finally {
		rmSync(lock, { force: true });
	}
}

/** Store a pending revision; proposing the same one again returns it. */
export function propose(store: string, p: Proposal, o: { suites?: string[]; now?: string } = {}): Revision {
	if (!(REVISION_KINDS as readonly string[]).includes(p.kind))
		throw new Error(`kind ${p.kind} is not one of ${REVISION_KINDS.join(", ")}`);
	const kind = p.kind as RevisionKind;
	const parent = p.parent ?? null;
	for (const [role, id] of [
		["candidate", p.candidate],
		["parent", parent],
	] as const) {
		if (id === null) continue;
		const k = kindOfId(id);
		if (!k || !CANDIDATE_KINDS[kind].includes(k))
			throw new Error(
				`the ${role} ${id} is not a record of ${CANDIDATE_KINDS[kind].join(" or ")}, which a ${kind} revision changes`,
			);
		if (!hasArtifact(store, id)) throw new Error(`the ${role} ${id} is not in ${store}`);
	}
	if (parent === p.candidate) throw new Error("the candidate is its own parent");
	if (kind === "tool") {
		const to = readHarnessRecord(store, p.candidate);
		if (!to?.tools.length)
			throw new Error(
				`the candidate ${p.candidate} is no harness folder with tools (tools/<name>.py), which a tool revision changes`,
			);
		if (parent !== null) {
			if (!readHarnessRecord(store, parent))
				throw new Error(`the parent ${parent} is no harness folder, which a tool revision changes the tools of`);
			const rest = (id: string) => {
				const files = readArtifact<{ files: Record<string, string> }>(store, id).body.files;
				return Object.entries(files).filter(([rel]) => !rel.startsWith("tools/"));
			};
			const [a, b] = [new Map(rest(parent)), new Map(rest(p.candidate))];
			const other = [...new Set([...a.keys(), ...b.keys()])].filter((rel) => a.get(rel) !== b.get(rel)).sort();
			if (other.length)
				throw new Error(
					`${p.candidate} differs from its parent ${parent} in ${other.join(", ")}: a tool revision changes tools/ alone (propose a harness revision for the rest)`,
				);
		}
	}
	const gate: Gate = {
		type: p.gate.type as GateType,
		suite: p.gate.suite ?? null,
		episodes: p.gate.episodes ?? null,
		threshold: p.gate.threshold ?? null,
		regressions_suite: p.gate.regressions_suite ?? null,
		...(p.gate.max_chance === undefined || p.gate.max_chance === null ? {} : { max_chance: p.gate.max_chance }),
		...(p.gate.metric === undefined || p.gate.metric === null ? {} : { metric: p.gate.metric }),
		...(p.gate.max_lost === undefined || p.gate.max_lost === null ? {} : { max_lost: p.gate.max_lost }),
		...(p.gate.validation === undefined || p.gate.validation === null ? {} : { validation: p.gate.validation }),
		...(p.gate.disjoint === undefined || p.gate.disjoint === null ? {} : { disjoint: p.gate.disjoint }),
	};
	const bad = gateError(gate, parent !== null, o.suites);
	if (bad) throw new Error(bad);
	// Stored with its two fields alone and in one order, so the same metric always gives the same revision.
	if (gate.metric) gate.metric = { name: gate.metric.name, better: gate.metric.better };
	if ((gate.validation || gate.disjoint) && kind !== "weights")
		throw new Error(`a ${kind} revision takes no validation or disjoint: they read a checkpoint's record`);
	const allowed = [...new Set(p.allowed_diff ?? [])].sort();
	const unknown = allowed.filter((f) => !FIELDS.includes(f));
	if (unknown.length)
		throw new Error(`allowed_diff ${unknown.join(", ")}: the composition fields are ${FIELDS.join(", ")}`);
	const feedback = [...new Set(p.feedback ?? [])].sort();
	const key = { kind, parent, candidate: p.candidate, feedback, gate, allowed_diff: allowed };
	const id = `revision-${createHash("sha256").update(canonical(key)).digest("hex").slice(0, 16)}`;
	if (existsSync(pathOf(store, id))) return readRevision(store, id);
	const r: Revision = {
		id,
		...key,
		evidence: [],
		decision: "pending",
		reason: null,
		decided: null,
		decided_by: null,
		used_by: [],
		created: o.now ?? new Date().toISOString(),
	};
	save(store, r);
	return r;
}

export type Report = { id: string; report: EvalReport; evaluated: string };

/** The evidence's reports, each with the one record of the revision it evaluated. */
function evidenceOf(store: string, r: Revision, ids: string[]): Report[] {
	return [...new Set(ids)].map((id) => {
		if (kindOfId(id) !== "eval_report") throw new Error(`evidence ${id} is not an eval_report record`);
		const a = readArtifact<EvalReport>(store, id);
		const of = [r.candidate, r.parent].filter((x): x is string => x !== null && a.parents.includes(x));
		if (of.length !== 1)
			throw new Error(
				`evidence ${id} evaluated ${of.length ? "both the parent and the candidate" : "neither the parent nor the candidate"} (its parents: ${a.parents.join(", ") || "none"})`,
			);
		return { id, report: a.body, evaluated: of[0] };
	});
}

/** The one usable report of `record` on `suite` among the evidence. */
function reportOf(reports: Report[], record: string, suite: string | null, episodes: number, role: string): Report {
	const hits = reports.filter((x) => x.evaluated === record && x.report.suite === suite);
	const on = suite ? `on ${suite}` : "without a suite";
	if (hits.length !== 1)
		throw new Error(
			`the evidence holds ${hits.length ? "more than one report" : "no report"} of the ${role} ${record} ${on}`,
		);
	const t = hits[0].report.totals;
	const invalid = Object.entries(t.invalid);
	if (invalid.length)
		throw new Error(
			`${hits[0].id} (the ${role} ${on}) has invalid episodes (${invalid.map(([s, n]) => `${s} ${n}`).join(", ")}): rerun them first`,
		);
	if (t.scored < episodes)
		throw new Error(`${hits[0].id} (the ${role} ${on}) scored ${t.scored} episodes; the gate needs ${episodes}`);
	if (reportRate(hits[0].report) === null) throw new Error(`${hits[0].id} (the ${role} ${on}) has no rate`);
	return hits[0];
}

/**
 * A report of a library revision ran with the library of the record it evaluated: its composition names that record's
 * digest (./libraries.ts), which the run recorded at its start.
 */
function ranWith(store: string, r: Revision, x: Report, role: string) {
	const field = LIBRARY_FIELD[r.kind];
	if (!field) return;
	const want = readArtifact(store, x.evaluated).digest;
	const got = x.report.composition[field];
	if (got !== want)
		throw new Error(
			`${x.id} (the ${role}) ran with ${field} ${got ?? "unrecorded"}, not ${x.evaluated}'s ${want}: run it on a checkout of ${x.evaluated}`,
		);
}

/**
 * Who judged the report of an `environment` revision's generated candidate, as a clause of the decision's reason. A
 * training's report names its judge among its params (./rl-report.ts): for a `task` it must be the task's own checker,
 * for a `scene`, and for a `task` on a scene, whose goal its environment holds (./gen-env.ts), the environment's own
 * success flag, and a report judged otherwise decides nothing. Null for any other
 * candidate (only an `environment` revision takes a task or a scene: CANDIDATE_KINDS).
 *
 * A report that names no judge is of episodes an agent ran, stored by eval-report.mjs, whose --parent is taken on
 * trust: nothing checked that they ran in the candidate. Under a threshold gate it decides nothing, or any stored
 * report would keep the environment. `compared` is the one exception, a `parent_vs_candidate` gate: there the
 * candidate is set against its parent on a suite's episodes (an edited robot profile), which is no claim about a
 * policy trained on it, and such a report is read as it always was.
 */
function ownJudge(store: string, r: Revision, x: Report, compared: boolean): string | null {
	const kind = kindOfId(r.candidate);
	if (kind !== "task" && kind !== "scene") return null;
	const judge = x.report.composition.params?.judge;
	if (typeof judge !== "string") {
		if (compared) return null;
		throw new Error(
			`${x.id} (the candidate) names no judge: nothing checked that its episodes ran in the ${kind}. A ${kind} is decided on the report of a policy trained on it, which rl-report.mjs --parent ${r.candidate} writes once the job's account is that ${kind}'s`,
		);
	}
	const body = readArtifact<{ checker_sha256: string }>(store, r.candidate).body;
	const [want, what] =
		kind === "scene"
			? ["env", "the environment's own success flag"]
			: isSceneTask(body)
				? ["env", "the task's own goal"]
				: [`checker:${body.checker_sha256}`, "the task's own checker"];
	if (judge !== want) throw new Error(`${x.id} (the candidate) was judged by ${judge}, not by ${what} (${want})`);
	return `judged by ${what} (${want}): it shows the ${kind} can be solved, not that it is a good one`;
}

/**
 * The report of a body (`evo/morphology`: an `asset` record that is one) is of a policy trained on that body, as a
 * clause of the decision's reason; null for a record that is no body, which is read as it always was. The report's
 * composition must hold the body's own model (`assets.body` is its `xml_sha256`) and name the environment's success
 * flag as its judge: that is a report rl-report.ts wrote after checking the job's account against the body. Unlike a
 * scene's, this holds under `parent_vs_candidate` too: two bodies are compared by policies trained on each, never by
 * episodes a stored report took on trust.
 */
function ownBody(store: string, x: Report, role: string): string | null {
	if (kindOfId(x.evaluated) !== "asset") return null;
	const body = readArtifact(store, x.evaluated).body;
	if (!isBodyAsset(body)) return null;
	const at = `${x.id} (the ${role})`;
	const got: unknown = x.report.composition.assets?.body;
	if (got !== body.xml_sha256)
		throw new Error(
			`${at} did not run on the body ${x.evaluated}: its assets.body is ${typeof got === "string" ? got.slice(0, 12) : "not there"}, the body's model is ${body.xml_sha256.slice(0, 12)}`,
		);
	const judge = x.report.composition.params?.judge;
	if (judge !== "env")
		throw new Error(
			`${at} ${typeof judge === "string" ? `was judged by ${judge}, not by` : "names no judge: a body is decided on a report judged by"} the environment's own success flag (env), which rl-report.mjs --parent ${x.evaluated} writes once the job's account is that body's`,
		);
	const kwargs = x.report.composition.params?.kwargs as { min_dx?: unknown } | undefined;
	const far = typeof kwargs?.min_dx === "number" ? `${kwargs.min_dx} m` : "the environment's default distance";
	return `judged by the environment's own success flag (env): it shows a trained policy moved the body forward by at least ${far}, not that it is a good body`;
}

/**
 * A report of a harness folder (`evo/harness`) is of runs that read it: its composition names the record's digest, which
 * the run recorded at its start. Nothing is asked of a report whose record is no folder (`h` is null).
 */
function ownHarness(x: Report, role: string, h: Harness | null) {
	const got = x.report.composition.harness ?? null;
	if (h && got !== h.digest)
		throw new Error(
			`${x.id} (the ${role}) ran with ${got ? `harness ${got}` : "no harness"}, not ${x.evaluated}'s ${h.digest}: run it with the flags harness-flags.mjs prints for a checkout of ${x.evaluated}`,
		);
}

/**
 * What the reports of a parent and a candidate may differ in: composition fields, and of `params` the flags named.
 * `of` says whose terms they are when they are not the revision kind's (a clause of a refusal).
 */
type Terms = { fields: readonly string[]; flags: readonly string[]; of: string };

/** The terms of two harness folders, which replace the kind's: see HARNESS_DIFF. */
function harnessTerms(parent: Harness, candidate: Harness): Terms {
	const flags = changedFlags(parent, candidate);
	return flags.length
		? { fields: [...HARNESS_DIFF, ...HARNESS_FLAG_DIFF], flags, of: " of these two folders" }
		: { fields: HARNESS_DIFF, flags, of: " of two folders that declare the same flags" };
}

/**
 * What a harness revision of two folders changes, as a clause of its decision's reason: the prompt, and each flag they do
 * not declare alike with its value on both sides (one a folder does not declare: what its report, if any, ran with). Only
 * the reports of one suite are compared with each other, so a side may have run the regressions suite with another value
 * of a flag it does not declare: the reason then has both, and names the suite of the second.
 */
function harnessChange(
	[parent, candidate]: [Harness, Harness],
	flags: readonly string[],
	reports?: [Report, Report],
	regressions?: { suite: string; reports: [Report, Report] },
): string {
	const value = (h: Harness, f: string, side: 0 | 1) => {
		if (Object.hasOwn(h.flags, f)) return String(h.flags[f]) || '""';
		const ran = (of?: [Report, Report]) => {
			const v = of?.[side].report.composition.params?.[f] ?? null;
			return v === null ? null : String(v) || '""';
		};
		const [first, second] = [ran(reports), ran(regressions?.reports)];
		const other =
			regressions && second !== first
				? `${second ?? "unrecorded"} on the regressions suite ${regressions.suite}`
				: "";
		if (first === null) return `not declared${other && ` (${other})`}`;
		return `${first} (not declared${other && `, ${other}`})`;
	};
	const what = [
		...(parent.prompt === candidate.prompt ? [] : ["the prompt"]),
		...flags.map((f) => `--${f} ${value(parent, f, 0)} -> ${value(candidate, f, 1)}`),
	];
	return `the candidate changes ${what.join(", ") || "neither the prompt nor a flag"}`;
}

/** Whether `kind` changes a harness record: the two kinds whose folders, reports and accepted line are read alike. */
const ofHarness = (kind: RevisionKind) => kind === "harness" || kind === "tool";

/**
 * What a revision of two harness folders (`parent` null: of one, all of whose tools are new) changes in tools/, as a
 * clause of its reason, from the candidate's report on the gate's suite: each added or changed tool with its calls
 * and the scored episodes that made them, then the removed ones. Undefined when the folders hold the same tools.
 * `required` (a `tool` revision): a changed tool must have been called in a scored episode, or this throws.
 */
function toolChange(parent: Harness | null, candidate: Harness, cand: Report, required: boolean): string | undefined {
	const { changed, removed } = parent
		? changedTools(parent, candidate)
		: { changed: candidate.tools.map((tool) => tool.name), removed: [] };
	if (!changed.length && !removed.length) return undefined;
	const scored = cand.report.episodes.filter((e) => e.success !== null);
	const of = (name: string) => {
		const calls = scored.map((e) => e.tools?.[name] ?? 0);
		return { calls: calls.reduce((a, b) => a + b, 0), episodes: calls.filter((n) => n > 0).length };
	};
	if (required && changed.length && !changed.some((name) => of(name).calls > 0))
		throw new Error(
			`${cand.id} (the candidate) has no scored episode that called ${changed.join(", ")}: a tool revision is decided on runs that called a tool it adds or changes (their rows count the calls in code_tools)`,
		);
	const plural = (n: number, what: string) => `${n} ${what}${n === 1 ? "" : "s"}`;
	const what = [
		...changed.map((name) => {
			const { calls, episodes } = of(name);
			return `${name} (${plural(calls, "call")} in ${episodes} of ${plural(scored.length, "scored episode")})`;
		}),
		...(removed.length ? [`without ${removed.join(", ")}`] : []),
	];
	const none = required && !changed.length ? ": it only removes tools, so no call is asked of it" : "";
	return `the candidate's tools: ${what.join(", ")}${none}`;
}

/**
 * Parent and candidate reports of one suite: the same episodes, and the same composition but for what `terms` let
 * differ, which the revision's `allowed_diff` widens. Gives the fields that do differ.
 */
function comparable(r: Revision, p: Report, c: Report, terms: Terms): string[] {
	const ids = (x: Report) => canonical(x.report.episodes.map((e) => e.id).sort());
	if (ids(p) !== ids(c)) throw new Error(`${p.id} and ${c.id} ran different episodes`);
	const allowed = new Set([...terms.fields, ...r.allowed_diff]);
	const differ = Object.entries(compositionDiff(p.report.composition, c.report.composition, FIELDS));
	const refused = differ.flatMap(([f, what]) => {
		if (allowed.has(f)) return [];
		const rest = f === "params" ? what.filter((flag) => !terms.flags.includes(flag)) : what;
		if (what.length && !rest.length) return [];
		return [`${f}${rest.length ? ` (${rest.join(", ")})` : ""}`];
	});
	if (refused.length) {
		const flags = terms.flags.length && !allowed.has("params") ? [`params (${terms.flags.join(", ")})`] : [];
		throw new Error(
			`${p.id} and ${c.id} ran under different compositions: ${refused.join("; ")}; ${/^[aeiou]/.test(r.kind) ? "an" : "a"} ${r.kind} revision${terms.of} may differ in ${[...allowed, ...flags].join(", ") || "nothing"}`,
		);
	}
	return differ.map(([f]) => f);
}

const pct = (v: number) => `${(100 * v).toFixed(1)}%`;

/**
 * How often a fair coin gives `won` or more heads in `won + lost` throws: the one-sided sign test over the episodes
 * only one of the two solved. 1 when there is none.
 */
export function chanceOf(won: number, lost: number): number {
	const n = won + lost;
	// The logarithm of C(n, k) / 2^n, from k = n down: neither factor fits a number for a thousand episodes.
	let log = -n * Math.LN2;
	let sum = 0;
	for (let k = n; k >= won; k--) {
		sum += Math.exp(log);
		log += Math.log(k) - Math.log(n - k + 1);
	}
	return Math.min(1, sum);
}

/** The scored episodes (with a suite, those its splits claim) that only the candidate and only the parent solved. */
function split(p: Report, c: Report): { won: number; lost: number } {
	const parent = new Map(p.report.episodes.map((e) => [e.id, e.success]));
	const counted = c.report.episodes.filter((e) => c.report.suite === null || e.split !== null);
	return {
		won: counted.filter((e) => e.success === true && parent.get(e.id) === false).length,
		lost: counted.filter((e) => e.success === false && parent.get(e.id) === true).length,
	};
}

/** The episodes a gate counts: the scored ones, with a suite those its splits claim. */
const counted = (x: Report) =>
	x.report.episodes.filter((e) => e.success !== null && (x.report.suite === null || e.split !== null));

/** The metric's number in every counted episode of a report, by episode; throws on the first episode without it. */
function numbersOf(x: Report, m: Metric, role: string): Map<string, number> {
	const own = (EPISODE_NUMBERS as readonly string[]).includes(m.name);
	const out = new Map<string, number>();
	for (const e of counted(x)) {
		const v = own ? (e as unknown as Record<string, unknown>)[m.name] : e.metrics?.[m.name];
		if (typeof v !== "number" || !Number.isFinite(v))
			throw new Error(`${x.id} (the ${role}): the episode ${e.id} has no ${m.name}, the gate's metric`);
		out.set(e.id, v);
	}
	if (!out.size) throw new Error(`${x.id} (the ${role}) has no episode the gate counts`);
	return out;
}

/**
 * The trainer's validation numbers of a weights revision's checkpoints against the gate's `validation`: whether it is
 * held, and the clause that says so. Throws when a record has none or the two do not compare.
 */
function validated(store: string, r: Revision): { held: boolean; reason: string } {
	const want = r.gate.validation as NonNullable<Gate["validation"]>;
	const read = (id: string, role: string) => {
		const v = readTrained(store, id)?.body.validation;
		if (!v) throw new Error(`the ${role} ${id} holds no validation number of its training (infra/train)`);
		if (v.metric !== want.name || v.better !== want.better)
			throw new Error(
				`the ${role} ${id} was validated on ${v.metric} (${v.better} is better), not on ${want.name} (${want.better})`,
			);
		return v;
	};
	const cand = read(r.candidate, "candidate");
	const what = `validation ${want.name} (${want.better} is better) candidate ${shown(cand.value)}`;
	if (r.gate.type !== "parent_vs_candidate") {
		const held = want.better === "lower" ? cand.value <= want.threshold : cand.value >= want.threshold;
		return { held, reason: `${what}, ${held ? "within" : "short of"} the threshold ${shown(want.threshold)}` };
	}
	const par = read(r.parent as string, "parent");
	if (par.of !== cand.of)
		throw new Error(`the validations are of two kinds, ${par.of} and ${cand.of}: they do not compare`);
	if (par.data_sha256 !== cand.data_sha256)
		throw new Error(`${r.parent} and ${r.candidate} were validated on different data`);
	const gain = want.better === "lower" ? par.value - cand.value : cand.value - par.value;
	const held = gain >= want.threshold - 1e-12;
	return {
		held,
		reason: `${what} vs parent ${shown(par.value)}, ${held ? "at least" : "less than"} ${shown(want.threshold)} better`,
	};
}

/**
 * Whether the counted episodes of a checkpoint's report are ones it was trained on, as a clause of the reason. `must`
 * (a held-out gate, or `disjoint`): one in common throws, and so does an episode or a training whose instances are not
 * known, since a check that could not be made is no result. A checkpoint the training front did not write says
 * nothing of its data: null, and a refusal only when the gate asked for the check itself (`asked`).
 */
export function apart(store: string, x: Report, must: boolean, asked = false): string | null {
	if (kindOfId(x.evaluated) !== "checkpoint" || !readTrained(store, x.evaluated)) {
		if (asked)
			throw new Error(`${x.evaluated} was not written by the training front: what it was trained on is not known`);
		return null;
	}
	const { instances, unknown } = trainedOn(store, x.evaluated);
	const episodes = counted(x);
	const hit = overlap(instances, episodes);
	const some = (ids: string[]) => `${ids.slice(0, 3).join(", ")}${ids.length > 3 ? ", ..." : ""}`;
	if (hit.same.length) {
		const what = `${hit.same.length} of the ${episodes.length} episodes are ones ${x.evaluated} was trained on (${some(hit.same)})`;
		if (must) throw new Error(`${x.id}: ${what}`);
		return what;
	}
	const why =
		unknown ??
		(hit.unknown.length
			? `the task of ${hit.unknown.length} of the ${episodes.length} episodes (${some(hit.unknown)}) cannot be compared with them (eval-report.mjs --instances)`
			: null);
	if (why && must)
		throw new Error(`${x.id}: whether an episode is one the checkpoint was trained on is not known: ${why}`);
	return why
		? `whether an episode is one it was trained on is not known: ${why}`
		: `none of the ${episodes.length} episodes is one it was trained on`;
}

const meanOf = (v: Map<string, number>) => [...v.values()].reduce((a, b) => a + b, 0) / v.size;

/** A metric's value as a reason shows it: six significant digits. */
const shown = (v: number) => String(Number(v.toPrecision(6)));

/**
 * Decide a pending revision from the evidence (eval_report ids). Accepted or rejected, the decision, its reason and
 * the reports it read are stored and final; when the evidence cannot decide it, this throws and the revision stays
 * pending.
 */
export function decide(store: string, id: string, evidence: string[], o: { now?: string } = {}): Revision {
	return locked(store, id, () => {
		const r = readRevision(store, id);
		if (r.decision !== "pending") throw new Error(`${id} was ${r.decision} already (${r.reason})`);
		const g = r.gate;
		if (g.type === "human") throw new Error(`${id} has a human gate: a person decides it (judge)`);
		let accepted = true;
		const reasons: string[] = [];
		const used: string[] = [];
		if (g.type === "none") reasons.push("gate none: accepted without evaluation");
		else if (validationAlone(g)) reasons.push("no episode was run for this decision");
		else {
			const reports = evidenceOf(store, r, evidence);
			const n = g.episodes as number;
			const t = g.threshold as number;
			const folder = (record: string | null) =>
				ofHarness(r.kind) && record !== null ? readHarnessRecord(store, record) : null;
			const [from, to] = [folder(r.parent), folder(r.candidate)];
			const terms: Terms = from && to ? harnessTerms(from, to) : { fields: ALLOWED_DIFF[r.kind], flags: [], of: "" };
			if (r.kind === "tool" && !to?.tools.length)
				throw new Error(
					`the candidate ${r.candidate} is no harness folder with tools, which a tool revision changes`,
				);
			const pick = (record: string, suite: string | null, role: string) => {
				const x = reportOf(reports, record, suite, n, role);
				ranWith(store, r, x, role);
				ownHarness(x, role, record === r.candidate ? to : from);
				return x;
			};
			/**
			 * The first pair compared, the regressions suite's, and the fields the reports of any pair differ in: what a
			 * harness's reason names.
			 */
			let pair: [Report, Report] | undefined;
			let regressions: { suite: string; reports: [Report, Report] } | undefined;
			const differ = new Set<string>();
			const cand = pick(r.candidate, g.suite, "candidate");
			used.push(cand.id);
			const judge = ownJudge(store, r, cand, g.type === "parent_vs_candidate");
			const body = ownBody(store, cand, "candidate");
			const judged = judge ?? body;
			const trained =
				r.kind === "weights" ? apart(store, cand, g.type === "held_out" || g.disjoint === true, g.disjoint) : null;
			// Before anything is decided: a tool revision whose changed tools no scored episode called stays pending.
			const tools = to && (from || r.parent === null) ? toolChange(from, to, cand, r.kind === "tool") : undefined;
			const cr = reportRate(cand.report) as number;
			const on = g.suite ?? "without a suite";
			const m = g.metric;
			// How much better b is than a, by the metric's direction.
			const gain = (a: number, b: number) => (m?.better === "lower" ? a - b : b - a);
			const lostMost = (par: Report) => {
				if (g.max_lost === undefined) return;
				const { lost } = split(par, cand);
				const kept = lost <= g.max_lost;
				reasons.push(
					`the parent solved ${lost} the candidate did not, ${kept ? "at most" : "more than"} the ${g.max_lost} allowed`,
				);
				accepted &&= kept;
			};
			if (m && g.type === "parent_vs_candidate") {
				const par = pick(r.parent as string, g.suite, "parent");
				used.push(par.id);
				const bodies = ownBody(store, par, "parent") !== null && body !== null;
				pair = [par, cand];
				const may = bodies ? { ...terms, fields: [...terms.fields, ...BODY_DIFF] } : terms;
				for (const f of comparable(r, par, cand, may)) differ.add(f);
				const [pv, cv] = [numbersOf(par, m, "parent"), numbersOf(cand, m, "candidate")];
				const [pm, cm] = [meanOf(pv), meanOf(cv)];
				accepted = gain(pm, cm) >= t - 1e-12;
				reasons.push(
					`${on}: mean ${m.name} (${m.better} is better) candidate ${shown(cm)} vs parent ${shown(pm)}, ${accepted ? "at least" : "less than"} ${shown(t)} better`,
				);
				let [won, lost] = [0, 0];
				for (const [id, c] of cv) {
					const d = gain(pv.get(id) as number, c);
					if (d > 0) won++;
					else if (d < 0) lost++;
				}
				const chance = chanceOf(won, lost);
				const most = g.max_chance;
				const rare = most === undefined || chance <= most + 1e-12;
				reasons.push(
					`the candidate did better in ${won} episodes, the parent in ${lost} (by chance ${chance < 0.0005 ? "under 0.1%" : pct(chance)}${most === undefined ? "" : `, ${rare ? "at most" : "more than"} the ${pct(most)} allowed`})`,
				);
				accepted &&= rare;
				// The metric says nothing of success: a candidate may spend less because it gives up sooner.
				reasons.push(
					`success, which this gate does not compare: candidate ${pct(cr)} vs parent ${pct(reportRate(par.report) as number)}`,
				);
				lostMost(par);
			} else if (m) {
				const cm = meanOf(numbersOf(cand, m, "candidate"));
				accepted = m.better === "lower" ? cm <= t + 1e-12 : cm >= t - 1e-12;
				reasons.push(
					`${on} (${g.type}): mean ${m.name} (${m.better} is better) candidate ${shown(cm)}, ${accepted ? (m.better === "lower" ? "at most" : "at least") : m.better === "lower" ? "above" : "below"} the threshold ${shown(t)}`,
				);
			} else if (g.type === "parent_vs_candidate") {
				const par = pick(r.parent as string, g.suite, "parent");
				used.push(par.id);
				// Both reports were checked against their own bodies, or the difference in assets is not allowed.
				const bodies = ownBody(store, par, "parent") !== null && body !== null;
				pair = [par, cand];
				const may = bodies ? { ...terms, fields: [...terms.fields, ...BODY_DIFF] } : terms;
				for (const f of comparable(r, par, cand, may)) differ.add(f);
				const pr = reportRate(par.report) as number;
				accepted = cr - pr >= t - 1e-12;
				reasons.push(
					`${on}: candidate ${pct(cr)} vs parent ${pct(pr)}, ${accepted ? "at least" : "less than"} the margin ${t >= 0 ? "+" : ""}${pct(t)}`,
				);
				const { won, lost } = split(par, cand);
				const chance = chanceOf(won, lost);
				const most = g.max_chance;
				const rare = most === undefined || chance <= most + 1e-12;
				reasons.push(
					`only the candidate solved ${won}, only the parent ${lost} (by chance ${chance < 0.0005 ? "under 0.1%" : pct(chance)}${most === undefined ? "" : `, ${rare ? "at most" : "more than"} the ${pct(most)} allowed`})`,
				);
				accepted &&= rare;
				lostMost(par);
			} else {
				accepted = cr >= t - 1e-12;
				reasons.push(
					`${on} (${g.type}): candidate ${pct(cr)}, ${accepted ? "at least" : "below"} the threshold ${pct(t)}`,
				);
			}
			if (judged) reasons.push(judged);
			if (g.regressions_suite) {
				const par = pick(r.parent as string, g.regressions_suite, "parent");
				const cnd = pick(r.candidate, g.regressions_suite, "candidate");
				used.push(par.id, cnd.id);
				pair ??= [par, cnd];
				regressions = { suite: g.regressions_suite, reports: [par, cnd] };
				for (const f of comparable(r, par, cnd, terms)) differ.add(f);
				let held: boolean;
				if (m) {
					const [pm, cm] = [meanOf(numbersOf(par, m, "parent")), meanOf(numbersOf(cnd, m, "candidate"))];
					held = gain(pm, cm) >= -1e-12;
					reasons.push(
						`${g.regressions_suite} (regressions): mean ${m.name} candidate ${shown(cm)} vs parent ${shown(pm)}, ${held ? "no regression" : "a regression"}`,
					);
				} else {
					const [pr, cr2] = [reportRate(par.report) as number, reportRate(cnd.report) as number];
					held = cr2 >= pr - 1e-12;
					reasons.push(
						`${g.regressions_suite} (regressions): candidate ${pct(cr2)} vs parent ${pct(pr)}, ${held ? "no regression" : "a regression"}`,
					);
				}
				accepted &&= held;
			}
			if (from && to) {
				// Under a threshold gate the pair is the regressions suite's; the candidate has its report on the gate's too.
				reasons.push(harnessChange([from, to], terms.flags, pair && [pair[0], cand], regressions));
				if (pair) reasons.push(`the reports differ in ${[...differ].join(", ") || "nothing"}`);
			}
			if (tools) reasons.push(tools);
			if (trained) reasons.push(trained);
		}
		if (g.validation) {
			const { held, reason } = validated(store, r);
			accepted &&= held;
			reasons.push(reason);
		}
		const done: Revision = {
			...r,
			evidence: [...new Set(used)],
			decision: accepted ? "accepted" : "rejected",
			reason: reasons.join("; "),
			decided: o.now ?? new Date().toISOString(),
			decided_by: "gate",
		};
		save(store, done);
		return done;
	});
}

/** A person's decision of a pending revision with a human gate, with their name, reason and any reports they read. */
export function judge(
	store: string,
	id: string,
	j: { accept: boolean; by: string; reason: string; evidence?: string[] },
	o: { now?: string } = {},
): Revision {
	return locked(store, id, () => {
		const r = readRevision(store, id);
		if (r.decision !== "pending") throw new Error(`${id} was ${r.decision} already (${r.reason})`);
		if (r.gate.type !== "human") throw new Error(`${id} has a ${r.gate.type} gate: its evidence decides it (decide)`);
		if (!j.by.trim() || !j.reason.trim()) throw new Error("a person's decision needs their name and a reason");
		const evidence = [...new Set(j.evidence ?? [])];
		for (const e of evidence) readArtifact(store, e);
		const done: Revision = {
			...r,
			evidence,
			decision: j.accept ? "accepted" : "rejected",
			reason: j.reason.trim(),
			decided: o.now ?? new Date().toISOString(),
			decided_by: j.by.trim(),
		};
		save(store, done);
		return done;
	});
}

/** Record that `run` used the accepted candidate of revision `id`. */
export function markUsed(store: string, id: string, run: string): Revision {
	return locked(store, id, () => {
		const r = readRevision(store, id);
		if (r.decision !== "accepted") throw new Error(`${id} is ${r.decision}: only an accepted candidate is used`);
		if (r.used_by.includes(run)) return r;
		const done = { ...r, used_by: [...r.used_by, run] };
		save(store, done);
		return done;
	});
}

/**
 * The record of `kind` a run reads: from `root` (else from the accepted revisions without a parent) along accepted
 * revisions, child after parent. Where a record has more than one accepted child, the one decided last is taken and
 * the others are listed in `forks`. `root` itself when nothing was accepted on it; null with no root and no
 * accepted parentless revision.
 */
export function current(
	store: string,
	kind: RevisionKind,
	root?: string,
): { head: string | null; path: string[]; forks: string[] } {
	if (!(REVISION_KINDS as readonly string[]).includes(kind))
		throw new Error(`kind ${kind} is not one of ${REVISION_KINDS.join(", ")}`);
	// A `harness` and a `tool` revision change the same record: one line of both.
	const same = (k: RevisionKind) => k === kind || (ofHarness(k) && ofHarness(kind));
	const accepted = listRevisions(store).filter((r) => same(r.kind) && r.decision === "accepted");
	const latest = (rs: Revision[]) => [...rs].sort((a, b) => ((a.decided ?? "") < (b.decided ?? "") ? -1 : 1)).at(-1);
	const forks: string[] = [];
	const path: string[] = [];
	let head: string | null = root ?? null;
	const step = (rs: Revision[]) => {
		const next = latest(rs) as Revision;
		for (const x of rs) if (x !== next) forks.push(x.id);
		path.push(next.id);
		head = next.candidate;
	};
	if (head === null) {
		const roots = accepted.filter((r) => r.parent === null);
		if (!roots.length) return { head: null, path, forks };
		step(roots);
	}
	const seen = new Set<string>();
	for (;;) {
		const at = head as string;
		if (seen.has(at)) throw new Error(`the accepted ${kind} revisions loop at ${at}`);
		seen.add(at);
		const next = accepted.filter((r) => r.parent === at);
		if (!next.length) return { head, path, forks };
		step(next);
	}
}
