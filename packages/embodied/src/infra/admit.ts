/**
 * Data admission (`infra/admit`): which recorded episodes may become training data, and the `dataset` record that
 * says so.
 *
 * The rules are the services' (services/pi_embodied_services/admit: stages validity, outcome, quality, hygiene,
 * selection, dedup); the admit step runs there (`python -m pi_embodied_services.admit`) and this module stores what
 * it decided: every episode with `kept` or `excluded`, the stage and provider that excluded it and the reason, the
 * providers with their parameters, and as parents the records the episodes came from.
 *
 * The three outcome rules below are the ones the TypeScript readers of session files apply where they stand
 * (sessions_to_sft.ts, annotate.ts). They are the same functions as `claimed_success`, `result_success` and
 * `judged_failed` in admit/rules.py: test/fixtures/admit-golden.json is written by the Python side
 * (services/tests/test_admit_golden.py) and read by test/admit.test.ts, so neither side can change alone.
 */
import { type Instance, instancesError } from "./instances.ts";
import { type Artifact, artifactError, makeArtifact } from "./records.ts";

type Json = Record<string, unknown>;

/** The stages, in the order the admit step runs them (admit/rules.py STAGES). */
export const STAGES = ["validity", "outcome", "quality", "hygiene", "selection", "dedup"] as const;
export const SOURCES = ["sessions", "trajectories", "units"] as const;

/**
 * Whether the environment or the operator judged a run a failure: `success` (not where the row says it is not
 * known), `terminated` where a robot reports its success so (LIBERO), or an operator's verdict. A row without any
 * is not judged.
 */
export function judgedFailed(r: Json): boolean {
	const known = r.success_known !== false && typeof r.success === "boolean";
	if (known ? r.success === false : r.success === undefined && r.terminated === false) return true;
	return typeof r.operator_verdict === "string" && r.operator_verdict !== "success";
}

/**
 * The teacher-session rule: the result claims success, is not judged a failure, has no env or planner error, and
 * its planner's last reply held no tool call left unparsed in its text (such a reply is no sample to learn from).
 */
export function claimedSuccess(r: Json | undefined | null): boolean {
	return (
		!!r &&
		r.claimed === "success" &&
		!judgedFailed(r) &&
		r.env_error !== true &&
		!r.planner_error &&
		r.planner_unparsed_call !== true
	);
}

/** The rule for a session read alone: its result's own `success` is true. */
export const resultSuccess = (r: Json | undefined | null): boolean => !!r && r.success === true;

/** The rule for an evaluation's cell: the eval script's status is `success`. */
export const statusSuccess = (status: unknown): boolean => status === "success";

export interface Decision {
	id: string;
	digest: string | null;
	decision: "kept" | "excluded";
	stage: string | null;
	provider: string | null;
	reason: string | null;
	detail: string | null;
	/** Only with --with-tasks, of a kept episode: its task instance (./instances.ts), null when it recorded none. */
	task?: Instance | null;
}

/** A `dataset` record's body: the admit step's decisions. */
export interface Dataset {
	source: (typeof SOURCES)[number];
	stages: { stage: string; provider: string; params: Json }[];
	episodes: Decision[];
	totals: { episodes: number; kept: number; excluded: Record<string, number> };
}

const isObject = (v: unknown): v is Json => !!v && typeof v === "object" && !Array.isArray(v);
const textOrNull = (v: unknown) => v === null || typeof v === "string";

/** What is wrong with the decisions the admit job printed, or undefined. */
export function datasetError(d: unknown): string | undefined {
	if (!isObject(d)) return "not an object";
	if (!(SOURCES as readonly unknown[]).includes(d.source)) return `source is not one of ${SOURCES.join(", ")}`;
	if (!Array.isArray(d.stages) || !Array.isArray(d.episodes) || !isObject(d.totals))
		return "no stages, episodes or totals";
	let last = -1;
	for (const s of d.stages) {
		const at = isObject(s) ? (STAGES as readonly unknown[]).indexOf(s.stage) : -1;
		if (!isObject(s) || at < 0 || typeof s.provider !== "string" || !s.provider || !isObject(s.params))
			return "a stage without a known stage, a provider or parameters";
		if (at < last) return `stage ${s.stage} is out of order`;
		last = at;
	}
	const providers = new Set(d.stages.map((s) => (s as Json).provider));
	const ids = new Set<string>();
	const excluded: Record<string, number> = {};
	let kept = 0;
	for (const e of d.episodes) {
		if (!isObject(e) || typeof e.id !== "string" || !e.id) return "an episode without an id";
		if (ids.has(e.id)) return `episode ${e.id} is listed twice`;
		ids.add(e.id);
		if (!textOrNull(e.digest) || !textOrNull(e.detail)) return `episode ${e.id}: digest or detail is not text`;
		if (e.decision === "kept") {
			if (e.stage !== null || e.provider !== null || e.reason !== null || e.detail !== null)
				return `episode ${e.id} is kept with a reason`;
			if (e.task !== undefined && e.task !== null && instancesError([e.task]))
				return `episode ${e.id}: task is not an object of task fields`;
			kept++;
		} else if (e.decision === "excluded") {
			if (!(STAGES as readonly unknown[]).includes(e.stage)) return `episode ${e.id}: no stage excluded it`;
			if (typeof e.provider !== "string" || !providers.has(e.provider))
				return `episode ${e.id}: excluded by a provider that did not run`;
			if (typeof e.reason !== "string" || !e.reason) return `episode ${e.id} is excluded without a reason`;
			const key = `${e.stage}/${e.reason}`;
			excluded[key] = (excluded[key] ?? 0) + 1;
		} else return `episode ${e.id}: decision is neither kept nor excluded`;
	}
	// The totals are held to the episodes, so a reader of the counts reads what the list says.
	const t = d.totals;
	const want = JSON.stringify(Object.entries(excluded).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)));
	const have = isObject(t.excluded)
		? JSON.stringify(Object.entries(t.excluded).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0)))
		: "";
	if (t.episodes !== d.episodes.length || t.kept !== kept || have !== want)
		return "the totals do not match the episodes";
	return undefined;
}

/** The ids the decisions keep, in order. */
export const keptIds = (d: Dataset): string[] => d.episodes.filter((e) => e.decision === "kept").map((e) => e.id);

/**
 * The decisions as a `dataset` record. Its parameters are the providers that ran with theirs, so two admissions of
 * the same episodes under different rules are two records; `parents` are the records the episodes came from (a
 * `trajectories` record, an `annotations` record, an `eval_report`).
 */
export function datasetRecord(body: Dataset, opts: { parents?: string[]; run?: string } = {}): Artifact<Dataset> {
	const error = datasetError(body);
	if (error) throw new Error(`not an admit step's decisions: ${error}`);
	return makeArtifact("dataset", body, {
		pipeline: "infra/admit",
		params: { source: body.source, stages: body.stages },
		run: opts.run || null,
		parents: opts.parents ?? [],
	});
}

/** What is wrong with a record as the data a trainer is given, or undefined: a `dataset` record of the admit step that kept an episode. */
export function admittedError(record: unknown): string | undefined {
	const bad = artifactError(record);
	if (bad) return bad;
	if (!isObject(record) || record.kind !== "dataset") return "not a dataset record";
	const by = isObject(record.produced_by) ? record.produced_by.pipeline : undefined;
	if (by !== "infra/admit") return `written by ${typeof by === "string" ? by : "no pipeline"}, not by the admit step`;
	const error = datasetError(record.body);
	if (error) return error;
	return (record.body as Dataset).totals.kept > 0 ? undefined : "it keeps no episode";
}
