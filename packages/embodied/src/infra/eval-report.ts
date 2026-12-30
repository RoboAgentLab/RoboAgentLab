/**
 * `infra/eval`'s record: an eval dir (the cells an eval script wrote, each with its result.json) as one `eval_report`
 * (./records.ts). The report holds each episode's verdict and cost, the composition every episode ran under, the
 * totals, and with a suite (../infra/modules/suites.ts) the per-split rates and the suite's score.
 *
 * The verdict is the eval script's `status`: `success` and `failure` are scored, anything else (env_error,
 * planner_error, timeout, missing, duplicate_result, unstable) is an invalid episode, counted but not scored.
 * The composition is what must be the same in every episode, or the report is refused as the eval scripts' summaries
 * refuse a mixed out dir: the robot, the planner (model, thinking level, kind), the experiment flags (`params`, without
 * the cell's own and the deployment's), the modules, the auxiliary models, the code-mode API, the prompt templates, the
 * in-context examples' demos file by digest (`demos`), the libraries it read by digest (./libraries.ts: the memory
 * library, `memory`, and a Flash replay's program library, `skills`), the limits file the env server held the actions
 * to, by digest (`limits`: the gym bridge's --gym-limits or the ROS 2 bridge's --ros-limits, whose path alone is in
 * `params`), and the robot profile file the env server ran, by digest (`profile`: the ROS 2 bridge's --ros-profile,
 * whose name or path alone is in `params`), and the files a job's environment was made with, by kwarg name and digest
 * (`assets`: the `--kwargs` of the RL and MPC jobs that named a file, ./env-kwargs.ts; an eval dir's result rows name
 * none, so its report's `assets` is empty), and the user's preferences the prompt showed, by digest (`preferences`:
 * `context_version.preferences_digest` of a run with --preferences, null without the flag; a report written before
 * the field existed lacks it and compares as null, which is what its runs read: none), and the harness folder the run
 * read, by digest (`harness`: `context_version.harness_digest` of a run with --harness, null without the flag and in a
 * report written before the field existed; the folder's path is left out of `params`, so the same harness at another
 * path compares equal), and the scripted operator's answers, by digest (`operator_answers`:
 * `context_version.operator_answers_digest` of a run with --operator-answers; the field is written only for such runs,
 * so every other report keeps its bytes, and the file's path is left out of `params`), and the checks of --verify-checks
 * (`verify_checks`: `context_version.verify_checks_digest`), in the same way. Without --ros-limits the limits are the profile's own and the result's
 * `limits.sha256` is its `profile_sha256`: then `limits` is null, as `profile` names that file already, so an edit of
 * the profile differs in `profile` alone, and a switch to or from a --ros-limits file differs in `limits`. An exploring
 * run's library changes as it merges what it learnt, so its report names no memory library. Results written before
 * `demos` existed, and the reports built from them, do not compose with later ones: every later result records the
 * `demos-file` flag in `params`, and theirs lack it. A field a stored report lacks compares as null, so a training
 * job's report (./rl-report.ts), whose `params` hold no flags, composes with one written before `demos` existed.
 * A report written before `assets` existed lacks the field and compares as one with no assets (`ABSENT`), which is
 * what its job ran with: no job took a kwarg then. So it composes with a later report without assets, and not with
 * one that names any.
 * The code version (`context_version.git_commit`) is listed, not compared: a resumed eval may span commits. A cell the
 * run left no row in (only the eval script's status) is an invalid episode outside the composition.
 */

import { existsSync, readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative, resolve, sep } from "node:path";
import { cellInstance, type Instance } from "./instances.ts";
import { type Suite, score } from "./modules/suites.ts";
import { CELL_FLAGS, DEPLOYMENT, PI_FLAGS, RL_POLICY_OFF, SPATIAL_OFF, SPATIAL_PATHS } from "./params.ts";
import { type Artifact, canonical, makeArtifact } from "./records.ts";

export type Composition = {
	robot: string;
	model: string | null;
	thinking: string | null;
	planner: string | null;
	params: Record<string, unknown> | null;
	modules: string[] | null;
	aux_models: Record<string, unknown> | null;
	code_api: string | null;
	prompts: Record<string, unknown> | null;
	/** The memory library's digest at the start (`context_version.memory_digest`); null without one or when exploring. */
	memory: string | null;
	/**
	 * The program library a Flash replay read (`context_version.flash_plans_digest`), or the skill library a planner read
	 * (`skills_digest`, --skill-library), by digest; null without one.
	 */
	skills: string | null;
	/**
	 * The robot profile file the env server ran, by digest (the result's `profile_sha256`); null without one. It names
	 * the file of the limits too when they are the profile's own (`limits` is null then).
	 */
	profile: string | null;
	/**
	 * The limits file the env server held the actions to, by digest (the result's `limits.sha256`); null without one,
	 * and null for limits that are the robot profile's own, whose file `profile` names.
	 */
	limits: string | null;
	/** The demos file the prompt's examples came from, by digest (`context_version.demos_digest`); null without one. */
	demos: string | null;
	/**
	 * The files the environment was made with, by kwarg name: each one's SHA-256 (a job's `--kwargs` that named a file,
	 * ./env-kwargs.ts); empty without any. The paths are not here: the same bytes at another path compare equal.
	 */
	assets: Record<string, string>;
	/**
	 * The user's preferences the prompt showed, by digest (`context_version.preferences_digest`, as the start read the
	 * user's file); null without --preferences.
	 */
	preferences: string | null;
	/**
	 * The harness folder the run read, by digest (`context_version.harness_digest`, ./harness.ts); null without
	 * --harness.
	 */
	harness: string | null;
	/**
	 * Only for runs with --operator-answers: the scripted operator's answers, by digest
	 * (`context_version.operator_answers_digest`, ./operator-answers.ts).
	 */
	operator_answers?: string;
	/** Only for runs with --verify-checks: the checks, by digest (`context_version.verify_checks_digest`, ./verify-checks.ts). */
	verify_checks?: string;
	/**
	 * Only for runs with --recall or --retrieval dense | hybrid: the embedding model and the episode store they ranked
	 * with, by digest (`context_version.retrieval_digest`, ../capabilities/recall.ts).
	 */
	retrieval?: string;
	/**
	 * Only for runs with --detector: the provider, the models and the thresholds that found the objects
	 * (`context_version.detector_digest`, ../primitives/detector.ts).
	 */
	detector?: string;
	/**
	 * Only for runs with --spatial: what they kept of the camera views, with the loaded map and the known shapes by digest
	 * (`context_version.spatial_digest`, ../primitives/spatial.ts), in place of their paths.
	 */
	spatial?: string;
	/**
	 * Only for runs whose --roles file holds a team or a role with tools of its own: that file, by digest
	 * (`context_version.roles_digest`, ../planner/roles.ts). Its path is in `params`, as for any --roles file.
	 */
	roles?: string;
	/** The code versions the episodes ran (`<commit>` or `<commit>+dirty`), sorted; listed, not compared. */
	code: string[];
};

/** The fields one report's episodes must agree on (every field but `code`). */
export const COMPARED = [
	"robot",
	"model",
	"thinking",
	"planner",
	"params",
	"modules",
	"aux_models",
	"code_api",
	"prompts",
	"memory",
	"skills",
	"profile",
	"limits",
	"demos",
	"assets",
	"preferences",
	"harness",
	"operator_answers",
	"verify_checks",
	"retrieval",
	"detector",
	"spatial",
	"roles",
] as const;

/**
 * What a compared field counts as in a stored report that lacks it, where that is not null: a report written before
 * `assets` existed ran with no kwarg file.
 */
const ABSENT: Record<string, unknown> = { assets: {} };

export type Episode = {
	/** The cell's directory under the eval dir. */
	id: string;
	split: string | null;
	status: string;
	/** Whether a scored episode succeeded; null for an invalid one. */
	success: boolean | null;
	claimed: string | null;
	env_steps: number | null;
	turns: number | null;
	tool_calls: number | null;
	cost_usd: number | null;
	tokens: { input: number; output: number } | null;
	exit_code: number | null;
	/**
	 * Only for a run whose harness has tools (`evo/tool`): how often the episode's programs called each, by the programs'
	 * own word (the result's `code_tools.calls`), which is a lower bound.
	 */
	tools?: Record<string, number>;
	/**
	 * Only when the episode has any: its measurements by name (an eval cell's result `metrics`; a training job's
	 * `task_return` and `x_displacement`, ./rl-report.ts), which a gate may compare in place of success (./gate.ts).
	 */
	metrics?: Record<string, number>;
	/**
	 * Only with --instances: the task the cell's session names (./instances.ts), null when it names none. The gate
	 * compares it with what a checkpoint was trained on.
	 */
	instance?: Instance | null;
	/** Only when true: a person answered a question of the planner's in the episode (--ask-operator without a script). */
	person_answered?: true;
};

const METRIC_NAME = /^[a-z][a-z0-9_]{0,39}$/;

/**
 * A result row's `metrics`: finite numbers by name, or undefined without any. A name or value that is none is
 * refused, not dropped: a gate that compared the rest would take the episode for one measured.
 */
function metricsOf(id: string, v: unknown): Record<string, number> | undefined {
	if (v === undefined || v === null) return undefined;
	if (typeof v !== "object" || Array.isArray(v)) throw new Error(`${id}: metrics is not an object of numbers by name`);
	const out: Record<string, number> = {};
	for (const k of Object.keys(v).sort()) {
		const x = (v as Record<string, unknown>)[k];
		if (!METRIC_NAME.test(k))
			throw new Error(
				`${id}: metrics names ${JSON.stringify(k)}, which is no metric's name (a lower-case letter, then at most 39 lower-case letters, digits or _)`,
			);
		if (typeof x !== "number" || !Number.isFinite(x)) throw new Error(`${id}: metrics.${k} is not a finite number`);
		out[k] = x;
	}
	return Object.keys(out).length ? out : undefined;
}

export type EvalReport = {
	suite: string | null;
	composition: Composition;
	episodes: Episode[];
	totals: {
		episodes: number;
		scored: number;
		successes: number;
		rate: number | null;
		claimed_but_failed: number;
		invalid: Record<string, number>;
		cost_usd: number;
		tokens: { input: number; output: number };
		tool_calls: number;
		env_steps: number;
	};
	/** With a suite: each split's scored episodes and successes. */
	splits: Record<string, { episodes: number; successes: number; rate: number }>;
	/** With a suite: its score over the splits that ran; null without one or when nothing was scored. */
	score: number | null;
	/** With a suite: the scored episodes no split of it claims (not in `score`). */
	unassigned: string[];
};

const SCORED = new Set(["success", "failure"]);
const num = (v: unknown) => (typeof v === "number" && Number.isFinite(v) ? v : null);
const str = (v: unknown) => (typeof v === "string" ? v : null);

/** The cells under `out`: every result.json at most three levels down (RoboCasa nests `<split>/<cell>`), by path. */
export function readResults(out: string): { id: string; result: Record<string, unknown> }[] {
	const root = resolve(out);
	if (!existsSync(root) || !statSync(root).isDirectory()) throw new Error(`${out}: no such eval dir`);
	const found: { id: string; result: Record<string, unknown> }[] = [];
	const walk = (dir: string, depth: number) => {
		for (const e of readdirSync(dir, { withFileTypes: true }).sort((a, b) => (a.name < b.name ? -1 : 1))) {
			if (!e.isDirectory()) continue;
			const cell = join(dir, e.name);
			if (existsSync(join(cell, "result.json"))) {
				let result: unknown;
				try {
					result = JSON.parse(readFileSync(join(cell, "result.json"), "utf8"));
				} catch (err) {
					throw new Error(`${join(cell, "result.json")}: ${(err as Error).message}`);
				}
				if (!result || typeof result !== "object" || Array.isArray(result))
					throw new Error(`${join(cell, "result.json")}: not a result object`);
				found.push({ id: relative(root, cell).split(sep).join("/"), result: result as Record<string, unknown> });
			} else if (depth < 3) walk(cell, depth + 1);
		}
	};
	walk(root, 1);
	if (!found.length) throw new Error(`${out}: no result.json in any cell`);
	return found;
}

/**
 * The experiment flags of a result without the cell's own, pi's and the deployment's, and without --harness, --skill-library,
 * --operator-answers, --verify-checks, --map-load, --map-save and --object-models: their values are paths, and the digest of what is there is compared in its
 * place. --ask-operator, --text-actions, --calls-per-turn, --replan-every, --replan-on, --detector, --spatial and its other flags, the other --verify-*
 * flags, --skill-inbox and the retrieval flags are named only where they are not at their defaults. So a result written before these
 * flags existed has the same `params` as a later one without them.
 */
function experimentParams(r: Record<string, unknown>): Record<string, unknown> | null {
	const p = r.params;
	if (!p || typeof p !== "object") return null;
	return Object.fromEntries(
		Object.entries(p as Record<string, unknown>).filter(
			([k, v]) =>
				k !== "harness" &&
				k !== "skill-library" &&
				k !== "operator-answers" &&
				k !== "verify-checks" &&
				!(Object.hasOwn(VERIFY_OFF, k) && String(v ?? "") === VERIFY_OFF[k]) &&
				!(k === "ask-operator" && v !== true && v !== "true") &&
				!(Object.hasOwn(RETRIEVAL_OFF, k) && String(v ?? "") === RETRIEVAL_OFF[k]) &&
				!(k === "text-actions" && String(v ?? "").trim() === "") &&
				!(k === "calls-per-turn" && v === "many") &&
				!SPATIAL_PATHS.includes(k) &&
				!(Object.hasOwn(SPATIAL_OFF, k) && String(v ?? "").trim() === SPATIAL_OFF[k]) &&
				!(Object.hasOwn(RL_POLICY_OFF, k) && String(v ?? "").trim() === RL_POLICY_OFF[k]) &&
				!(k === "detector" && ["", "sam3"].includes(String(v ?? "").trim())) &&
				!(k === "replan-every" && ["", "result"].includes(String(v ?? "").trim())) &&
				!(k === "skill-inbox" && String(v ?? "").trim() === "") &&
				!(k === "replan-on" && String(v ?? "").trim() === "") &&
				!CELL_FLAGS.has(k) &&
				!PI_FLAGS.has(k) &&
				!DEPLOYMENT.has(k),
		),
	);
}

/** The flags of ../planner/verify.ts that change its checks, as a run without them records them. */
const VERIFY_OFF: Readonly<Record<string, string>> = {
	"verify-subgoals": "false",
	"verify-refusals": "1",
	"verify-evidence": "false",
};

/** The flags of ../capabilities/recall.ts as a run without them records them. */
const RETRIEVAL_OFF: Readonly<Record<string, string>> = {
	retrieval: "lexical",
	"retrieval-min-score": "",
	"embedding-model": "",
	recall: "false",
};

/** One result's composition; its `code` is the one version it ran. */
function compositionOf(r: Record<string, unknown>): Composition {
	const cv = (r.context_version ?? {}) as Record<string, unknown>;
	const commit = str(cv.git_commit);
	const profile = str(r.profile_sha256);
	const answers = str(cv.operator_answers_digest);
	const checks = str(cv.verify_checks_digest);
	const retrieval = str(cv.retrieval_digest);
	const detector = str(cv.detector_digest);
	const spatial = str(cv.spatial_digest);
	const roles = str(cv.roles_digest);
	const limits = str((r.limits as { sha256?: unknown } | null | undefined)?.sha256);
	return {
		robot: str(r.robot) ?? "",
		model: str(r.model),
		thinking: str(r.thinking),
		planner: str(r.planner),
		params: experimentParams(r),
		modules: Array.isArray(r.modules) ? [...(r.modules as string[])].sort() : null,
		aux_models: r.aux_models && typeof r.aux_models === "object" ? (r.aux_models as Record<string, unknown>) : null,
		code_api: str(cv.code_api_digest) ?? str(r.code_api_digest),
		prompts: cv.templates && typeof cv.templates === "object" ? (cv.templates as Record<string, unknown>) : null,
		memory: (r.params as { explore?: unknown } | undefined)?.explore === true ? null : str(cv.memory_digest),
		// A Flash replay reads a program library, a planner a skill library: a run has one of the two (the start refuses both).
		skills: str(cv.skills_digest) ?? str(cv.flash_plans_digest),
		profile,
		// Limits read from the profile file belong to the file `profile` names. Counted in `limits` too, an edit of the
		// profile would differ in both fields, and an environment revision, which may change the profile, would be
		// refused on `limits`.
		limits: limits === profile ? null : limits,
		demos: str(cv.demos_digest),
		// No result row names a kwarg's file: the gym bridge's kwargs are flags, in `params`.
		assets: {},
		preferences: str(cv.preferences_digest),
		harness: str(cv.harness_digest),
		...(answers ? { operator_answers: answers } : {}),
		...(checks ? { verify_checks: checks } : {}),
		...(retrieval ? { retrieval } : {}),
		...(detector ? { detector } : {}),
		...(spatial ? { spatial } : {}),
		...(roles ? { roles } : {}),
		code: [commit ? `${commit}${cv.git_dirty === true ? "+dirty" : ""}` : "unknown"],
	};
}

/** The keys whose values differ between two objects (one level), sorted. */
/** A table's own entry: a kwarg may be named `constructor` or `toString`, which every object inherits. */
const own = (o: Record<string, unknown> | null, k: string) => (o && Object.hasOwn(o, k) ? (o[k] ?? null) : null);
const differing = (a: Record<string, unknown> | null, b: Record<string, unknown> | null) =>
	[...new Set([...Object.keys(a ?? {}), ...Object.keys(b ?? {})])]
		.filter((k) => canonical(own(a, k)) !== canonical(own(b, k)))
		.sort();

/**
 * The fields where two compositions differ, each with what differs inside it (the flags of `params`, the modules,
 * the auxiliary roles, the templates); `code` is compared as the sorted list of versions.
 */
export function compositionDiff(a: Composition, b: Composition, fields: readonly string[] = [...COMPARED, "code"]) {
	const out: Record<string, string[]> = {};
	for (const f of fields) {
		const x = (a as Record<string, unknown>)[f] ?? ABSENT[f] ?? null;
		const y = (b as Record<string, unknown>)[f] ?? ABSENT[f] ?? null;
		if (canonical(x) === canonical(y)) continue;
		if (f === "modules" || f === "code") {
			const xs = new Set((x as string[] | null) ?? []);
			const ys = new Set((y as string[] | null) ?? []);
			out[f] = [
				...[...xs].filter((m) => !ys.has(m)).map((m) => `-${m}`),
				...[...ys].filter((m) => !xs.has(m)).map((m) => `+${m}`),
			];
		} else if (x && y && typeof x === "object" && typeof y === "object")
			out[f] = differing(x as Record<string, unknown>, y as Record<string, unknown>);
		else out[f] = [`${JSON.stringify(x)} -> ${JSON.stringify(y)}`];
	}
	return out;
}

/** A result's `code_tools.calls` as {tool: calls}, whole numbers of 0 or more only; undefined for a row without the field. */
function toolCalls(v: unknown): Record<string, number> | undefined {
	const calls = (v as { calls?: unknown } | null)?.calls;
	if (!calls || typeof calls !== "object" || Array.isArray(calls)) return undefined;
	const whole = Object.entries(calls).filter(([, n]) => Number.isSafeInteger(n) && (n as number) >= 0);
	return Object.fromEntries(whole.sort(([a], [b]) => (a < b ? -1 : 1))) as Record<string, number>;
}

/** The split of a suite an episode belongs to: the one whose id or selection is the result's suite or split. */
export function splitOf(suite: Suite, r: Record<string, unknown>): string | null {
	const names = [r.suite, r.split, r.evaluation_split].filter((v): v is string => typeof v === "string");
	const hit = suite.splits.find((p) => names.includes(p.id) || (p.select !== undefined && names.includes(p.select)));
	if (hit) return hit.id;
	return suite.splits.length === 1 ? suite.splits[0].id : null;
}

/** The report of an eval dir; refused when its episodes ran under different compositions, or on another robot than the suite's. */
export function buildReport(out: string, suite?: Suite, o: { instances?: boolean } = {}): EvalReport {
	const cells = readResults(out);
	// A cell the run left no row in (the eval script wrote its status alone: the robot refused to start, pi failed)
	// tells nothing of the composition: it is an invalid episode and no more.
	const rowed = cells.filter((c) => typeof c.result.robot === "string" && c.result.robot !== "");
	const basis = rowed.length ? rowed : cells;
	const comps = basis.map((c) => compositionOf(c.result));
	const mixed: string[] = [];
	for (const [i, c] of comps.entries())
		for (const [f, what] of Object.entries(compositionDiff(comps[0], c, COMPARED)))
			mixed.push(`${basis[i].id} differs from ${basis[0].id} in ${f}${what.length ? ` (${what.join(", ")})` : ""}`);
	if (mixed.length)
		throw new Error(
			`${out} mixes compositions: ${mixed.slice(0, 5).join("; ")}${mixed.length > 5 ? `; and ${mixed.length - 5} more` : ""}`,
		);
	const composition: Composition = { ...comps[0], code: [...new Set(comps.flatMap((c) => c.code))].sort() };
	if (suite && rowed.length && composition.robot !== suite.robot)
		throw new Error(
			`${out} ran ${composition.robot || "an unnamed robot"}, but the suite ${suite.id} is ${suite.robot}'s`,
		);

	const episodes: Episode[] = cells.map(({ id, result: r }) => {
		const status = str(r.status) ?? "missing";
		const tokens = r.planner_tokens as { input?: unknown; output?: unknown } | undefined;
		return {
			id,
			split: suite ? splitOf(suite, r) : null,
			status,
			success: SCORED.has(status) ? status === "success" : null,
			claimed: str(r.claimed),
			env_steps: num(r.env_steps),
			turns: num(r.turns),
			tool_calls: num(r.tool_calls),
			cost_usd: num(r.cost_usd),
			tokens:
				tokens && typeof tokens === "object"
					? { input: num(tokens.input) ?? 0, output: num(tokens.output) ?? 0 }
					: null,
			exit_code: num(r.exit_code),
			// Written only for such a row, so every other report keeps its bytes.
			...(toolCalls(r.code_tools) ? { tools: toolCalls(r.code_tools) } : {}),
			...(metricsOf(id, r.metrics) ? { metrics: metricsOf(id, r.metrics) } : {}),
			...(r.person_answered === true ? { person_answered: true as const } : {}),
			...(o.instances ? { instance: cellInstance(join(out, id)) } : {}),
		};
	});
	const scored = episodes.filter((e) => e.success !== null);
	const successes = scored.filter((e) => e.success).length;
	const invalid: Record<string, number> = {};
	for (const e of episodes) if (e.success === null) invalid[e.status] = (invalid[e.status] ?? 0) + 1;
	const sum = (f: (e: Episode) => number | null) => episodes.reduce((n, e) => n + (f(e) ?? 0), 0);
	const splits: EvalReport["splits"] = {};
	for (const e of scored) {
		if (e.split === null) continue;
		splits[e.split] ??= { episodes: 0, successes: 0, rate: 0 };
		const s = splits[e.split];
		s.episodes++;
		if (e.success) s.successes++;
	}
	for (const s of Object.values(splits)) s.rate = s.successes / s.episodes;
	return {
		suite: suite?.id ?? null,
		composition,
		episodes,
		totals: {
			episodes: episodes.length,
			scored: scored.length,
			successes,
			rate: scored.length ? successes / scored.length : null,
			claimed_but_failed: scored.filter((e) => !e.success && e.claimed === "success").length,
			invalid,
			cost_usd: Math.round(sum((e) => e.cost_usd) * 1e6) / 1e6,
			tokens: { input: sum((e) => e.tokens?.input ?? 0), output: sum((e) => e.tokens?.output ?? 0) },
			tool_calls: sum((e) => e.tool_calls),
			env_steps: sum((e) => e.env_steps),
		},
		splits,
		score: suite ? score(suite, splits) : null,
		unassigned: suite ? scored.filter((e) => e.split === null).map((e) => e.id) : [],
	};
}

/** The report as an `eval_report` record of the pipeline `infra/eval`; `parents` are the records it evaluated. */
export function reportRecord(out: string, report: EvalReport, parents: string[] = []): Artifact<EvalReport> {
	return makeArtifact("eval_report", report, {
		pipeline: "infra/eval",
		params: { suite: report.suite },
		run: resolve(out),
		parents,
	});
}

/** The rate a gate reads from a report: the suite's score when it has one, else the scored episodes' rate. */
export const reportRate = (r: EvalReport) => r.score ?? r.totals.rate;
