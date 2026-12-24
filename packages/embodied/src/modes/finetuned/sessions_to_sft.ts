/**
 * Teacher sessions -> SFT pairs for a student speaking the tools or code surface (./surfaces.ts).
 *
 *   node --experimental-strip-types packages/embodied/src/modes/finetuned/sessions_to_sft.ts \
 *     --surface tools|code --out <dir> [--robot R] [--vars arms=left,right,...] [--tools a,b] \
 *     [--code-api high|low|...] [--task T] [--include-failures] [--dry-run] <session.jsonl | dir>...
 *
 * Reads pi session files (a `.jsonl` named, read as given, or the session files pi wrote below a directory, named
 * `<time>_<id>.jsonl`: the report lists the other sessions a search passed over) of runs a planner model made
 * on a robot, keeps the successful ones (the `robot_result` entry claims success, the environment or
 * the operator did not judge otherwise, and it reports no env or planner error; `--include-failures`
 * keeps every run) and writes one sample per teacher step in LLaMA-Factory's Alpaca layout, as
 * Show-Harness's rollouts_to_alpaca.py writes the units samples: `<out>/sft.json` with `{instruction: "<image>" * k + prompt, input: "", output, images}`
 * and `<out>/images/<session>/<step>_<i>.png` (the observation's images as recorded).
 *
 * The student makes one call per step and sees the latest images and the result of the call before
 * (./index.ts), so a turn of several calls becomes one step per call, in order, and a result without
 * images (a pixel's position) is shown with the images from before it. The student stops at a call that
 * failed without images, so the teacher's call right after one is no step.
 *
 * - tools: a step is a call to one of the robot's tools (or finish) that did not fail; the prompt is
 *   the tools template over the robot's manifest tools as the session declared them to the teacher
 *   (`--tools` restricts them to those the student will be offered), the recent calls and the last result, exactly as the provider renders it; the
 *   output is the call as JSON.
 * - code: a step is a `run_code` call whose result ran (status ran, no error); the prompt is the code
 *   template over the tier's primitives (`--code-api`, else the session's recorded `code_api`; the
 *   `code_api` entry's available set bounds them), rendered as code mode renders them; the output is
 *   the program in a fenced block.
 *
 * What the robot fills into the manifest's `{{name}}` variables is read from the session: pi records the
 * tools with their filled descriptions, the `robot_system_prompt` entry the variables. `--vars` (e.g.
 * `arms=;image_size=512`) goes over them, and fills the manifest where a session holds neither (older
 * ones, in code mode); a prompt that would still show a variable unfilled is refused and names it.
 *
 * `--dry-run` prints the counts per session and in all, and writes nothing.
 */

import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { basename, join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { parseSessionEntries, type SessionEntry } from "@earendil-works/pi-coding-agent";
import { hasSessionHeader, isSessionFile } from "../../infra/session-files.ts";
import {
	loadManifest,
	type Manifest,
	type ManifestEntry,
	tools as manifestTools,
	toolDescription,
	toolSchema,
	type Vars,
} from "../../primitives/manifest.ts";
import { PROMPT_ENTRY, sessionPrimitives } from "../../primitives/prompt-primitives.ts";
import { CODE_API_ENTRY, type CodeApiTier, codeEntries, codePrimitives } from "../../primitives/registry.ts";
import { RESULT_ENTRY, TASK_ENTRY } from "../../robot.ts";
import { codeTier, renderPrimitives } from "../code/index.ts";
import { formatPrompt } from "./index.ts";
import {
	excerpt,
	FINISH_TOOL,
	fenced,
	RECENT_CALLS_MAX,
	recentCallsText,
	renderTools,
	SURFACE_PROMPTS,
	type SurfaceCall,
	type ToolSpec,
} from "./surfaces.ts";

type Json = Record<string, unknown>;
export type Sample = { instruction: string; input: string; output: string; images: string[] };
type Part = { type: string; text?: string; data?: string };
type Message = {
	role: string;
	content: Part[] | string;
	toolCallId?: string;
	toolName?: string;
	details?: Json;
	isError?: boolean;
};

/**
 * The session files under `root`, sorted: `root` itself when it is a file (read as given), else every session file
 * pi wrote below it; and apart, the sessions the search passed over: `.jsonl` files that begin with a session header
 * but are not ones pi wrote there (../../infra/session-files.ts: an exported, renamed or linked session).
 */
export function findSessions(root: string): { sessions: string[]; other: string[] } {
	if (statSync(root).isFile()) return { sessions: [root], other: [] };
	const found: { sessions: string[]; other: string[] } = { sessions: [], other: [] };
	for (const p of readdirSync(root)
		.map((d) => join(root, d))
		.sort()) {
		if (statSync(p).isDirectory()) {
			const below = findSessions(p);
			found.sessions.push(...below.sessions);
			found.other.push(...below.other);
		} else if (isSessionFile(p)) found.sessions.push(p);
		else if (p.endsWith(".jsonl") && hasSessionHeader(p)) found.other.push(p);
	}
	return found;
}

/** The session's custom entries of `type`, oldest first. */
const custom = (entries: SessionEntry[], type: string): Json[] =>
	entries.flatMap((e) => (e.type === "custom" && e.customType === type ? [(e.data ?? {}) as Json] : []));

/**
 * Whether the environment or the operator judged the run a failure: `success` (not where the row says it is not known),
 * `terminated` where a robot reports its success so (LIBERO), or an operator's verdict. A row without any is not judged.
 */
function judgedFailed(r: Json): boolean {
	const known = r.success_known !== false && typeof r.success === "boolean";
	if (known ? r.success === false : r.success === undefined && r.terminated === false) return true;
	return typeof r.operator_verdict === "string" && r.operator_verdict !== "success";
}

/**
 * Whether the run succeeded: its result claims success, is not judged a failure and has no env or planner error, and
 * its planner's last reply held no tool call left unparsed in its text (such a reply is no sample to learn from).
 */
export function succeeded(entries: SessionEntry[]): boolean {
	const r = custom(entries, RESULT_ENTRY).pop();
	return (
		!!r &&
		r.claimed === "success" &&
		!judgedFailed(r) &&
		r.env_error !== true &&
		!r.planner_error &&
		r.planner_unparsed_call !== true
	);
}

/** The task text as the provider words it: the robot_task entry's fields, `key value, ...`. */
export function taskText(entries: SessionEntry[]): { robot: string; task: string } {
	const t = custom(entries, TASK_ENTRY).pop() ?? {};
	const robot = String(t.robot ?? "");
	const task = Object.entries(t)
		.filter(([k]) => k !== "robot")
		.map(([k, v]) => `${k} ${v}`)
		.join(", ");
	return { robot, task };
}

/** `arms=left,right,max_move=0.2` as manifest variables (a value with commas is a list; a number a number). */
export function parseVars(spec: string): Vars {
	const vars: Vars = {};
	for (const pair of spec.split(/[;]/).filter(Boolean)) {
		const i = pair.indexOf("=");
		if (i < 0) throw new Error(`bad --vars ${pair}: use name=value or name=a,b,c (pairs separated by ;)`);
		const [k, v] = [pair.slice(0, i).trim(), pair.slice(i + 1).trim()];
		vars[k] = v.includes(",")
			? v
					.split(",")
					.map((s) => s.trim())
					.filter(Boolean)
			: v === ""
				? []
				: Number.isFinite(Number(v)) && v !== ""
					? Number(v)
					: v;
	}
	return vars;
}

/**
 * The manifest's tools as the provider offers them (schema and description from the manifest), plus
 * finish. The robot fills a list variable an enum names (`"values": "{{cameras}}"`) at run time from its
 * flags; one that is in neither the session nor `--vars` is refused, and every missing one is named.
 */
export function offeredTools(m: Manifest, vars: Vars, only?: readonly string[], privileged = false): ToolSpec[] {
	const all = manifestTools(m).filter((e) => !e.module && (!only || only.includes(e.name)));
	// Of a tool's two variants the robot registers one: the simulator's under --privileged, else the other.
	const rank = (e: ManifestEntry) => ((e.tier === "privileged") === privileged ? 0 : 1);
	const entries = all.filter((e) => !all.some((o) => o !== e && o.name === e.name && rank(o) < rank(e)));
	const lists = new Set<string>();
	for (const e of entries)
		for (const p of Object.values(e.params ?? {})) {
			const v = typeof p.values === "string" ? /^\{\{(\w+)\}\}$/.exec(p.values)?.[1] : undefined;
			if (v && !Array.isArray(vars[v])) lists.add(v);
		}
	// The missing lists read as empty here, so that one refusal names what else is missing.
	const known = { ...vars, ...Object.fromEntries([...lists].map((v) => [v, []])) };
	const list = entries.map((e) => ({
		name: e.name,
		description: toolDescription(e, known),
		parameters: toolSchema(e, known),
	}));
	const single = unfilled(JSON.stringify(list)).filter((v) => !lists.has(v));
	const missing = [
		...(lists.size ? [`the list variables ${[...lists].join(", ")} (an empty value drops the parameter)`] : []),
		...(single.length ? [`the variables ${single.join(", ")}`] : []),
	];
	if (missing.length)
		throw new Error(
			`the ${m.robot} manifest's tools take ${missing.join(" and ")}: pass --vars "${[...[...lists].map((v) => `${v}=a,b`), ...single.map((v) => `${v}=...`)].join(";")}" with what the robot fills in`,
		);
	return [...list, FINISH_TOOL];
}

/** The robot's prompt entry of a session: the last, or none. */
const promptEntry = (entries: SessionEntry[]): Json => custom(entries, PROMPT_ENTRY).pop() ?? {};

/**
 * The manifest's tools as the session declared them to the teacher (pi's transcript: name, filled description and
 * schema), in the manifest's order, plus finish; undefined for a session that declares none of them. A tool the
 * robot's requests left out at the end (the prompt entry's `tools`) was not on offer.
 */
export function declaredTools(entries: SessionEntry[], m: Manifest, only?: readonly string[]): ToolSpec[] | undefined {
	const shown = promptEntry(entries).tools;
	const declared = new Map<string, ToolSpec>();
	for (const e of messages(entries) as (Message & { toolsAdded?: ToolSpec[]; toolsRemoved?: { name: string }[] })[]) {
		if (e.role !== "system") continue;
		// With the robot's own list a tool removed when the session closed still counts as offered.
		if (!Array.isArray(shown)) for (const t of e.toolsRemoved ?? []) declared.delete(t.name);
		for (const { name, description, parameters } of e.toolsAdded ?? [])
			declared.set(name, { name, description, parameters });
	}
	const ours = new Set(manifestTools(m).flatMap((e) => (e.module ? [] : [e.name])));
	const list = [...ours]
		.filter((name) => !Array.isArray(shown) || shown.includes(name))
		.flatMap((name) => declared.get(name) ?? []);
	if (!list.length) return undefined;
	return [...list.filter((t) => !only || only.includes(t.name)), FINISH_TOOL];
}

/** The manifest variables a rendered text still shows as `{{name}}`, each once. */
const unfilled = (text: string) => [...new Set([...text.matchAll(/\{\{(\w+)\}\}/g)].map((x) => x[1]))];

/** The messages of a session in order (pi's message entries). */
const messages = (entries: SessionEntry[]): Message[] =>
	entries.flatMap((e) => (e.type === "message" ? [e.message as unknown as Message] : []));
const images = (m: Message) =>
	typeof m.content === "string" ? [] : m.content.flatMap((c) => (c.type === "image" && c.data ? [c.data] : []));
const texts = (m: Message) =>
	typeof m.content === "string" ? [m.content] : m.content.flatMap((c) => (c.type === "text" ? [c.text ?? ""] : []));
const calls = (m: Message) =>
	typeof m.content === "string"
		? []
		: (m.content as (Part & { name?: string; arguments?: Json })[]).filter((c) => c.type === "toolCall");

/** One call of the teacher as the student would come to make it: what it had seen, and the call's own result. */
type Step = { call: SurfaceCall; result?: Message; before?: { images: string[]; text: string } };

/**
 * The session's calls one by one, those of one turn in order. `before` is the latest images and the text of the result
 * just before the call; there is none before the first images, and none after a call without a result or one that
 * failed without images (the student stops there).
 */
function steps(entries: SessionEntry[]): Step[] {
	const ms = messages(entries);
	const out: Step[] = [];
	let view: string[] | undefined;
	let text: string | undefined;
	ms.forEach((m, i) => {
		if (m.role !== "assistant") return;
		const end = ms.findIndex((n, k) => k > i && n.role === "assistant");
		// Paired within the turn: a server may give the calls of different turns the same id.
		const results = ms.slice(i + 1, end < 0 ? undefined : end).filter((n) => n.role === "toolResult");
		for (const c of calls(m) as { id?: string; name?: string; arguments?: Json }[]) {
			const at = results.findIndex((r) => r.toolCallId === c.id);
			const result = at < 0 ? undefined : results.splice(at, 1)[0];
			out.push({
				call: { name: String(c.name), arguments: c.arguments ?? {} },
				...(result ? { result } : {}),
				...(view && text !== undefined ? { before: { images: view, text } } : {}),
			});
			if (result && images(result).length) view = images(result);
			const stops = !result || (result.isError === true && !images(result).length);
			text = stops ? undefined : (texts(result)[0] ?? "");
		}
	});
	return out;
}

/** Whether a call failed: an error result, or a result whose tool reports an error and did nothing. */
const failed = (r: Message) => r.isError === true || typeof (r.details?.result as Json | undefined)?.error === "string";

/**
 * The tools-surface samples of one session: for each call to an offered tool that did not fail, after
 * the first images, the prompt the provider would have rendered there and the call as JSON. `image`
 * stores a PNG and returns its path.
 */
export function toolSamples(
	entries: SessionEntry[],
	tools: ToolSpec[],
	task: string,
	image: (step: number, index: number, base64: string) => string,
): Sample[] {
	const names = new Set(tools.map((t) => t.name));
	const out: Sample[] = [];
	let recent: SurfaceCall[] = [];
	let seen = false;
	for (const { call: c, result, before } of steps(entries)) {
		if (before && result && names.has(c.name) && !failed(result)) {
			const prompt = formatPrompt(SURFACE_PROMPTS.tools, {
				task,
				recent_calls: recentCallsText(recent),
				last_result: excerpt(before.text),
				tools: renderTools(tools),
			});
			const views = before.images.map((data, i) => image(out.length, i, data));
			out.push({
				instruction: `${"<image>".repeat(views.length)}${prompt}`,
				input: "",
				output: JSON.stringify({ tool: c.name, arguments: c.arguments }),
				images: views,
			});
		}
		// The student's history starts after its opening observation, and holds its failed calls too.
		seen ||= before !== undefined;
		if (seen && names.has(c.name)) recent = [c, ...recent].slice(0, RECENT_CALLS_MAX);
	}
	return out;
}

/**
 * The code-surface samples of one session: for each `run_code` call whose result ran, after the first
 * images, the code prompt over `api` and the program fenced.
 */
export function codeSamples(
	entries: SessionEntry[],
	api: { tier: string; api: string },
	task: string,
	image: (step: number, index: number, base64: string) => string,
): Sample[] {
	const out: Sample[] = [];
	for (const { call: c, result: r, before } of steps(entries)) {
		const code = String(c.arguments.code ?? "");
		if (c.name !== "run_code" || !before || !code.trim()) continue;
		if (!r || r.isError || r.details?.status !== "ran") continue;
		const prompt = formatPrompt(SURFACE_PROMPTS.code, {
			task,
			last_report: excerpt(before.text),
			tier: api.tier,
			api: api.api,
		});
		const views = before.images.map((data, i) => image(out.length, i, data));
		out.push({
			instruction: `${"<image>".repeat(views.length)}${prompt}`,
			input: "",
			output: fenced(code),
			images: views,
		});
	}
	return out;
}

/**
 * The code API the session's programs saw: `--code-api` (else the result's `code_api`) over the manifest, bounded by the
 * primitives of the session's own system prompt. A session of another tier, or without that prompt, is bounded by the
 * `code_api` entry's available set, and only where that entry speaks: it is of one tier (the privileged one under
 * --privileged), and a primitive outside that tier is not absent for not being in it.
 */
export function sessionCodeApi(entries: SessionEntry[], m: Manifest, vars: Vars, explicit: string) {
	const result = custom(entries, RESULT_ENTRY).pop() ?? {};
	const recorded = custom(entries, CODE_API_ENTRY).pop();
	const tier = explicit || String(result.code_api ?? "") || codeTier("", m, false);
	const seen = tier === String(result.code_api ?? "") ? sessionPrimitives(entries) : null;
	const available = Array.isArray(recorded?.available) ? new Set(recorded.available as string[]) : undefined;
	const spoken = new Set(
		codeEntries(m, (recorded?.tier ?? undefined) as CodeApiTier | undefined, () => true).map((e) => e.name),
	);
	const had = (name: string) => (seen ? seen.has(name) : !available || available.has(name) || !spoken.has(name));
	const prims = codePrimitives(m, tier as CodeApiTier, () => true, vars).filter((p) => had(p.name));
	const api = renderPrimitives(prims) || "(none)";
	const missing = unfilled(api);
	if (missing.length)
		throw new Error(
			`the ${m.robot} manifest's primitives take the variables ${missing.join(", ")}: pass --vars "${missing.map((v) => `${v}=...`).join(";")}" with what the robot fills in`,
		);
	return { tier, api };
}

/** What the report says of a session a directory search passed over. */
const PASSED_OVER =
	"not a session file pi wrote (a regular file <time>_<session id>.jsonl, with that id in its first line): name the file to read it";

export function convert(o: {
	surface: "tools" | "code";
	sessions: string[];
	out: string;
	robot?: string;
	vars?: string;
	tools?: string;
	"code-api"?: string;
	task?: string;
	"include-failures"?: boolean;
	"dry-run"?: boolean;
}) {
	const given = parseVars(o.vars ?? "");
	const only = o.tools
		?.split(",")
		.map((s) => s.trim())
		.filter(Boolean);
	const samples: Sample[] = [];
	const report: { session: string; samples: number; skipped?: string }[] = [];
	const dry = o["dry-run"] === true;
	const found = o.sessions.map(findSessions);
	for (const file of found.flatMap((f) => f.sessions)) {
		const entries = parseSessionEntries(readFileSync(file, "utf8")) as SessionEntry[];
		const who = taskText(entries);
		const robot = o.robot ?? who.robot;
		const name = basename(file, ".jsonl");
		if (!robot) {
			report.push({ session: file, samples: 0, skipped: "no robot_task entry (pass --robot)" });
			continue;
		}
		if (!o["include-failures"] && !succeeded(entries)) {
			report.push({ session: file, samples: 0, skipped: "not a successful run" });
			continue;
		}
		const m = loadManifest(robot);
		const task = o.task ?? who.task;
		const privileged = custom(entries, RESULT_ENTRY).pop()?.privileged === true;
		const vars = { ...(promptEntry(entries).vars as Vars | undefined), ...given };
		const image = (step: number, i: number, data: string) => {
			const rel = join("images", name, `${String(step).padStart(4, "0")}_${i}.png`);
			if (!dry) {
				mkdirSync(join(o.out, "images", name), { recursive: true });
				writeFileSync(join(o.out, rel), Buffer.from(data, "base64"));
			}
			return rel;
		};
		const mine =
			o.surface === "tools"
				? toolSamples(
						entries,
						(o.vars ? undefined : declaredTools(entries, m, only)) ?? offeredTools(m, vars, only, privileged),
						task,
						image,
					)
				: codeSamples(entries, sessionCodeApi(entries, m, vars, o["code-api"] ?? ""), task, image);
		report.push({ session: file, samples: mine.length });
		samples.push(...mine);
	}
	for (const file of found.flatMap((f) => f.other)) report.push({ session: file, samples: 0, skipped: PASSED_OVER });
	if (!dry) {
		mkdirSync(o.out, { recursive: true });
		writeFileSync(join(o.out, "sft.json"), `${JSON.stringify(samples, null, 1)}\n`);
	}
	return {
		out: dry ? null : resolve(o.out, "sft.json"),
		surface: o.surface,
		samples: samples.length,
		sessions: report,
	};
}

if (process.argv[1] && resolve(process.argv[1]) === new URL(import.meta.url).pathname) {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			surface: { type: "string" },
			out: { type: "string" },
			robot: { type: "string" },
			vars: { type: "string" },
			tools: { type: "string" },
			"code-api": { type: "string" },
			task: { type: "string" },
			"include-failures": { type: "boolean" },
			"dry-run": { type: "boolean" },
		},
	});
	const surface = values.surface;
	if ((surface !== "tools" && surface !== "code") || !positionals.length || (!values.out && !values["dry-run"])) {
		console.error(
			"usage: sessions_to_sft.ts --surface tools|code --out <dir> [--robot R] [--vars k=v;k=a,b] [--tools a,b] [--code-api tier] [--task T] [--include-failures] [--dry-run] <session.jsonl | dir (the <time>_<id>.jsonl session files below it)>...",
		);
		process.exit(2);
	}
	console.log(
		JSON.stringify(
			convert({ ...values, surface, out: values.out ?? "", sessions: positionals.map((p) => resolve(p)) }),
			null,
			2,
		),
	);
	if (!existsSync(values.out ?? "") && !values["dry-run"]) process.exitCode = 1;
}
