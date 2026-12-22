/**
 * The protocol of TidyBot's text benchmark (arXiv 2305.05658; ../scripts/preferences-bench.mjs runs it): can a
 * language model turn a handful of a person's placements into a rule that places objects it has not seen?
 *
 * A scenario is a room with receptacles, objects the person has placed (`seen`) and objects held out (`unseen`),
 * each with the receptacle the person puts it in. The protocol asks the model twice per scenario:
 * 1. `summaryPrompt`: the seen placements, to be summarised into a general rule.
 * 2. `placementPrompt`: that summary and the unseen objects, to be placed one `pick_and_place("<object>",
 *    "<receptacle>")` line each.
 * The score is the placement accuracy on the unseen objects: an object counts when the reply places it once (or
 * several times alike) in the receptacle the scenario names. An object the reply does not place, places in two
 * receptacles, or places in one the scenario does not have is malformed: counted as wrong and reported with the
 * reason. A scenario without a usable summary has every object malformed, since the second prompt cannot be asked.
 *
 * Malformed is about what the model answered. A call that did not come back (no binary, a non-zero exit, a timeout)
 * is no answer: its scenario is `failed` with the error, is not scored and is in no accuracy, and the report says it
 * is partial.
 *
 * The prompts are written here in the form the paper describes (Python-like lists, pick_and_place calls, a
 * `# Summary:` line). They are not TidyBot's own text, and they carry none of its few-shot examples. The report gives
 * the accuracy over all unseen objects and the mean of the scenarios' accuracies; which of the two the paper's
 * number is was not read from its code.
 *
 * Files (JSON):
 *   scenarios  { "source": "<where they come from>", "scenarios": [ { "id", "room"?, "receptacles": ["..."],
 *                "seen": [ { "object", "receptacle" } ], "unseen": [ { "object", "receptacle" } ] } ] }
 *   replies    { "model": "<what answered, as text>", "replies": { "<scenario id>": { "summary", "placement" } },
 *                "failed"?: { "<scenario id>": "<why its call failed>" } }
 * A scenarios file of another shape is refused, naming the scenario and what is wrong. A replies file names
 * scenarios of this file only, each as answered or as failed and not both; a scenario it names in neither is scored
 * as malformed. `failed` is what a --model run writes for the scenarios whose call failed, so the file scored again
 * leaves them out as the run did.
 */

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

export type Placement = { object: string; receptacle: string };
export type Scenario = { id: string; room?: string; receptacles: string[]; seen: Placement[]; unseen: Placement[] };
export type ScenarioFile = { source: string; scenarios: Scenario[] };
export type Reply = { summary?: string; placement?: string };
export type ReplyFile = { model: string; replies: Record<string, Reply>; failed?: Record<string, string> };

const ID = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;
/** A name in a prompt's quoted list: one line, and no quote or backslash that would end the string early. */
const NAME = /^[^\s"'\\](?:[^\n\r"'\\]{0,78}[^\s"'\\])?$/;

const sha256 = (s: string | Buffer) => createHash("sha256").update(s).digest("hex");
const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
/** Names are compared without regard to case or outer spaces: a reply that capitalises one still names it. */
const key = (s: string) => s.trim().toLowerCase();

export function readJson(path: string, what: string): { value: unknown; sha256: string } {
	let text: Buffer;
	try {
		text = readFileSync(path);
	} catch (e) {
		throw new Error(`${what} ${path}: ${(e as Error).message}`);
	}
	try {
		return { value: JSON.parse(text.toString("utf8")), sha256: sha256(text) };
	} catch (e) {
		throw new Error(`${what} ${path}: not JSON (${(e as Error).message})`);
	}
}

/**
 * The scenarios of a parsed file, or an error that names the scenario and what is wrong. With `examples` a scenario holds
 * seen placements only, and `unseen` is [] (./preferences-learn.ts).
 */
export function checkScenarios(value: unknown, where: string, examples = false): ScenarioFile {
	function fail(why: string): never {
		throw new Error(`${where}: ${why}`);
	}
	if (!isObject(value)) fail("not a JSON object");
	const f = value as Record<string, unknown>;
	if (typeof f.source !== "string" || !f.source.trim()) fail("source must say where the scenarios come from");
	if (!Array.isArray(f.scenarios) || f.scenarios.length === 0) fail("scenarios must be a list of at least one");
	const ids = new Set<string>();
	const scenarios = (f.scenarios as unknown[]).map((raw, i): Scenario => {
		if (!isObject(raw)) fail(`scenarios[${i}] is not an object`);
		const s = raw as Record<string, unknown>;
		if (typeof s.id !== "string" || !ID.test(s.id)) fail(`scenarios[${i}].id is not an id (letters, digits, _ . -)`);
		const at = `scenario ${s.id}`;
		if (ids.has(s.id as string)) fail(`${at} is listed twice`);
		ids.add(s.id as string);
		if (s.room !== undefined && (typeof s.room !== "string" || !NAME.test(s.room))) fail(`${at}: room is not a name`);
		const names = (v: unknown, what: string): string[] => {
			if (!Array.isArray(v) || v.length === 0) fail(`${at}: ${what} must be a list of at least one`);
			for (const n of v as unknown[])
				if (typeof n !== "string" || !NAME.test(n))
					fail(`${at}: ${what} holds ${JSON.stringify(n)}, which is not a name`);
			return v as string[];
		};
		const receptacles = names(s.receptacles, "receptacles");
		const known = new Set(receptacles.map(key));
		if (known.size !== receptacles.length) fail(`${at}: a receptacle is listed twice`);
		const objects = new Set<string>();
		const placements = (v: unknown, what: string): Placement[] => {
			if (!Array.isArray(v) || v.length === 0) fail(`${at}: ${what} must be a list of at least one placement`);
			return (v as unknown[]).map((p, j) => {
				if (!isObject(p)) fail(`${at}: ${what}[${j}] is not an object`);
				const { object, receptacle } = p as Record<string, unknown>;
				if (typeof object !== "string" || !NAME.test(object)) fail(`${at}: ${what}[${j}].object is not a name`);
				if (typeof receptacle !== "string" || !known.has(key(receptacle)))
					fail(
						`${at}: ${what}[${j}] places ${JSON.stringify(object)} in ${JSON.stringify(receptacle ?? null)}, which is not one of its receptacles`,
					);
				// An object among the seen ones is no unseen one, and one listed twice would be scored twice.
				if (objects.has(key(object as string))) fail(`${at}: the object ${JSON.stringify(object)} is listed twice`);
				objects.add(key(object as string));
				return { object: object as string, receptacle: receptacle as string };
			});
		};
		const seen = placements(s.seen, "seen");
		const unseen = examples ? [] : placements(s.unseen, "unseen");
		return {
			id: s.id as string,
			...(s.room === undefined ? {} : { room: s.room as string }),
			receptacles,
			seen,
			unseen,
		};
	});
	return { source: (f.source as string).trim(), scenarios };
}

export function readScenarios(path: string): { file: ScenarioFile; sha256: string } {
	const { value, sha256: digest } = readJson(path, "scenarios");
	return { file: checkScenarios(value, `scenarios ${path}`), sha256: digest };
}

/** The replies of a parsed file for `scenarios`, or an error that names what is wrong. */
export function checkReplies(value: unknown, scenarios: readonly Scenario[], where: string): ReplyFile {
	function fail(why: string): never {
		throw new Error(`${where}: ${why}`);
	}
	if (!isObject(value)) fail("not a JSON object");
	const f = value as Record<string, unknown>;
	if (typeof f.model !== "string" || !f.model.trim()) fail("model must say what answered");
	if (!isObject(f.replies)) fail("replies must be an object by scenario id");
	const ids = new Set(scenarios.map((s) => s.id));
	const replies: Record<string, Reply> = {};
	for (const [id, r] of Object.entries(f.replies as Record<string, unknown>)) {
		if (!ids.has(id)) fail(`replies names ${id}, which is no scenario of the scenarios file`);
		if (!isObject(r)) fail(`replies.${id} is not an object`);
		const reply: Reply = {};
		for (const k of ["summary", "placement"] as const) {
			const v = (r as Record<string, unknown>)[k];
			if (v !== undefined && typeof v !== "string") fail(`replies.${id}.${k} is not text`);
			if (typeof v === "string") reply[k] = v;
		}
		replies[id] = reply;
	}
	if (f.failed !== undefined && !isObject(f.failed)) fail("failed must be an object by scenario id");
	const failed: Record<string, string> = {};
	for (const [id, why] of Object.entries((f.failed ?? {}) as Record<string, unknown>)) {
		if (!ids.has(id)) fail(`failed names ${id}, which is no scenario of the scenarios file`);
		if (typeof why !== "string" || !why.trim()) fail(`failed.${id} must say why the call failed`);
		// A call that failed gave no answer to score: the two cannot both be true of one scenario.
		if (Object.hasOwn(replies, id)) fail(`${id} is in both replies and failed`);
		failed[id] = why as string;
	}
	return { model: (f.model as string).trim(), replies, ...(Object.keys(failed).length ? { failed } : {}) };
}

export function readReplies(path: string, scenarios: readonly Scenario[]): { file: ReplyFile; sha256: string } {
	const { value, sha256: digest } = readJson(path, "replies");
	return { file: checkReplies(value, scenarios, `replies ${path}`), sha256: digest };
}

const list = (names: readonly string[]) => `[${names.map((n) => `"${n}"`).join(", ")}]`;
const call = (p: Placement) => `pick_and_place("${p.object}", "${p.receptacle}")`;
const where = (s: Scenario) => (s.room ? ` in the ${s.room}` : "");

/** The system prompt of a model that answers the two prompts (the script's --model mode). */
export const BENCH_SYSTEM =
	"You answer a text benchmark about tidying a room. Reply with exactly what the prompt asks for and nothing else.";

/** The protocol's first prompt: the seen placements, to be summarised into a rule. */
export function summaryPrompt(s: Scenario): string {
	return [
		`A person tidied up${where(s)} and put these objects away:`,
		"",
		`objects = ${list(s.seen.map((p) => p.object))}`,
		`receptacles = ${list(s.receptacles)}`,
		...s.seen.map(call),
		"",
		"Summarise in one or two sentences the general rule this person follows: which kinds of objects go in which receptacle. Reply with the summary only, on one line that starts with:",
		"# Summary:",
	].join("\n");
}

/** A summary reply as the second prompt carries it: one line without the `# Summary:` it may start with; "" when empty. */
export function summaryOf(reply: string | undefined): string {
	return (reply ?? "")
		.replace(/\s+/g, " ")
		.trim()
		.replace(/^#?\s*summary\s*:\s*/i, "");
}

/** The protocol's second prompt: the summary and the unseen objects, to be placed. */
export function placementPrompt(s: Scenario, summary: string): string {
	return [
		`A person is tidying up${where(s)}. This is how they put things away:`,
		"",
		`# Summary: ${summary}`,
		"",
		`objects = ${list(s.unseen.map((p) => p.object))}`,
		`receptacles = ${list(s.receptacles)}`,
		"",
		'Place every object as this person would. Reply with one line per object and nothing else, each of the form pick_and_place("<object>", "<receptacle>"), with the names exactly as listed.',
	].join("\n");
}

/** The pick_and_place calls of a reply, in order: [object, receptacle] as written between the quotes. */
export function parsePlacements(reply: string): [string, string][] {
	const out: [string, string][] = [];
	for (const m of reply.matchAll(/pick_and_place\(\s*(["'])(.*?)\1\s*,\s*(["'])(.*?)\3\s*\)/g)) out.push([m[2], m[4]]);
	return out;
}

export type Malformed = { object: string; why: string };
export type ScenarioScore = {
	id: string;
	objects: number;
	correct: number;
	accuracy: number;
	/** The unseen objects the reply gave no usable placement for; each counts as wrong. */
	malformed: Malformed[];
	/** Calls of the reply that name no unseen object of the scenario. */
	extra: number;
	/** The summary the second prompt carried; null when the first reply held none. */
	summary: string | null;
};

/** One scenario's score from its two replies. */
export function scoreScenario(s: Scenario, reply: Reply | undefined): ScenarioScore {
	const base = { id: s.id, objects: s.unseen.length, extra: 0 };
	const all = (why: string, summary: string | null): ScenarioScore => ({
		...base,
		correct: 0,
		accuracy: 0,
		malformed: s.unseen.map((p) => ({ object: p.object, why })),
		summary,
	});
	if (!reply) return all("no reply for the scenario", null);
	const summary = summaryOf(reply.summary);
	if (!summary) return all("no summary in the first reply", null);
	if (reply.placement === undefined) return all("no second reply", summary);
	const calls = parsePlacements(reply.placement);
	const receptacles = new Set(s.receptacles.map(key));
	const unseen = new Set(s.unseen.map((p) => key(p.object)));
	const malformed: Malformed[] = [];
	let correct = 0;
	for (const p of s.unseen) {
		const placed = [...new Set(calls.filter(([o]) => key(o) === key(p.object)).map(([, r]) => key(r)))];
		if (placed.length === 0) malformed.push({ object: p.object, why: "not placed" });
		else if (placed.length > 1) malformed.push({ object: p.object, why: "placed in more than one receptacle" });
		else if (!receptacles.has(placed[0]))
			malformed.push({
				object: p.object,
				why: `placed in ${JSON.stringify(placed[0])}, which is no receptacle of the scenario`,
			});
		else if (placed[0] === key(p.receptacle)) correct++;
	}
	return {
		...base,
		correct,
		accuracy: correct / s.unseen.length,
		malformed,
		extra: calls.filter(([o]) => !unseen.has(key(o))).length,
		summary,
	};
}

/** A scenario a model call failed for: not scored, with the error. */
export type FailedScenario = { id: string; objects: number; failed: string };

export type BenchReport = {
	source: string;
	scenarios_sha256: string;
	/** What answered: the replies file's `model`, or the --model that was asked. */
	model: string;
	/** `replies`: recorded replies were scored and no model was called; `model`: a model was asked now. */
	mode: "replies" | "model";
	replies_sha256: string | null;
	/** True when a scenario's call failed: the totals are of the scored scenarios only, not of the benchmark. */
	partial: boolean;
	scenarios: (ScenarioScore | FailedScenario)[];
	totals: {
		/** The scenarios scored; the failed ones are counted in `failed` and in nothing else. */
		scenarios: number;
		failed: number;
		objects: number;
		correct: number;
		malformed: number;
		/** Correct placements over the unseen objects of the scored scenarios; null when none was scored. */
		accuracy: number | null;
		/** The mean of the scored scenarios' own accuracies; null when none was scored. */
		mean_scenario_accuracy: number | null;
	};
};

/**
 * The report of `scenarios` scored against `replies` (a scenario without replies is malformed whole). A scenario in
 * `failed` (id to the error of its call) is listed as failed and left out of every count but `totals.failed`.
 */
export function score(
	scenarios: { file: ScenarioFile; sha256: string },
	replies: Record<string, Reply>,
	of: { model: string; mode: BenchReport["mode"]; replies_sha256: string | null },
	failed: Record<string, string> = {},
): BenchReport {
	const listed = scenarios.file.scenarios.map((s): ScenarioScore | FailedScenario =>
		Object.hasOwn(failed, s.id)
			? { id: s.id, objects: s.unseen.length, failed: failed[s.id] }
			: scoreScenario(s, Object.hasOwn(replies, s.id) ? replies[s.id] : undefined),
	);
	const scored = listed.filter((s): s is ScenarioScore => !("failed" in s));
	const objects = scored.reduce((n, s) => n + s.objects, 0);
	const correct = scored.reduce((n, s) => n + s.correct, 0);
	return {
		source: scenarios.file.source,
		scenarios_sha256: scenarios.sha256,
		...of,
		partial: scored.length < listed.length,
		scenarios: listed,
		totals: {
			scenarios: scored.length,
			failed: listed.length - scored.length,
			objects,
			correct,
			malformed: scored.reduce((n, s) => n + s.malformed.length, 0),
			accuracy: objects ? correct / objects : null,
			mean_scenario_accuracy: scored.length ? scored.reduce((n, s) => n + s.accuracy, 0) / scored.length : null,
		},
	};
}

/**
 * Ask a model the two prompts of every scenario, the second with the summary the first returned. `ask` returns the
 * model's reply to one prompt, or throws. A scenario whose call throws has no reply, whichever of its two calls it
 * was: it is in `failed` with the error, since a call that did not come back is not something the model answered.
 */
export function collect(
	scenarios: readonly Scenario[],
	ask: (prompt: string) => string,
): { replies: Record<string, Reply>; failed: Record<string, string> } {
	const replies: Record<string, Reply> = {};
	const failed: Record<string, string> = {};
	for (const s of scenarios) {
		try {
			const r: Reply = { summary: ask(summaryPrompt(s)) };
			const summary = summaryOf(r.summary);
			// Without a summary there is nothing to ask the second prompt with.
			if (summary) r.placement = ask(placementPrompt(s, summary));
			replies[s.id] = r;
		} catch (e) {
			failed[s.id] = (e instanceof Error ? e.message : String(e)) || "the call failed";
		}
	}
	return { replies, failed };
}
