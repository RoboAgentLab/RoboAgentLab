/**
 * Roles (`loop/roles`): a planner whose every turn is a fixed sequence of roles, each a model call with a prompt of its
 * own, the last of which acts. This is the shape most multi-agent works in the cards take (decompose → generate, an
 * analyst before an actor, a planner LLM above a coder LLM): a pipeline of prompts inside one decision. Agents with
 * contexts of their own, one per arm, are the other form of the file, `{"team": ..., "agents": [...]}` (./team.ts).
 *
 *   pi -p -e src/<robot> --model roles/<base> --roles <roles.json> ... "Solve the task."
 *
 * <roles.json> is `{"roles": [{"name", "prompt", "model"?, "when"?, "every"?, "tools"?}, ...]}`, one to eight roles in order:
 *
 * - `name`: lower-case letters, digits, `-` and `_`, unique; `prompt`: the role's instruction (at most 8000 characters);
 * - `model`: the role's `provider/id` (default the base of `roles/<base>`);
 * - `when`: `every_turn` (default) or `first_turn`: a first-turn role speaks once, on the session's first turn, and
 *   what it said is shown to the later roles of every turn after (a plan written once, then followed). The last role
 *   speaks every turn;
 * - `when: "at_boundary"` makes two levels of the sequence (`loop/hierarchy`): an upper role that sets a subgoal, on
 *   the first turn and again when the last role reports it done or failed, and a lower one, the last, that acts on it
 *   turn after turn. `every` (turns, at least 1; default none) also asks the upper role again after that many turns
 *   without a report. The last role reports with a line of its text, `SUBGOAL DONE` or `SUBGOAL FAILED: <reason>`
 *   (`reported`); the upper role reads the line in its note. A report without a tool call is answered in the same turn
 *   (the sequence runs again, at most MAX_PASSES times), since a turn without a call would end pi's loop; a report
 *   beside a call lets the call run, and the upper role speaks on the next turn. `finish` ends the
 *   episode, not the subgoal, so the last role does not call it alone: such a reply is held back (none of its calls
 *   runs), counts as a report, and the upper role says in the same turn whether the task is over. `finish` runs when
 *   the last role calls it, without a report line, after the upper role answered this turn, or on the turn's last pass.
 *   With --verify-subgoals (./verify.ts) a SUBGOAL DONE line is checked before the upper role hears of it: one judged
 *   not complete goes back to the last role with the reason, unless nothing was done since it was last refused or the turn has no
 *   pass to spare; the upper role then reads the report with what the check said. The line's entry has `check`.
 *
 * Each role is asked with the session's transcript (system prompt, tools, images) plus a user note: its name and place
 * in the sequence, its prompt, and what the roles before it said this turn (and the first-turn roles earlier). Only
 * the last role acts: its reply, tool calls included, is the turn. The roles before it answer in text for the roles
 * after them; a tool call one of them makes anyway does not run (`dropped_calls` counts them). Which tools the last
 * role may call is the session's tool set (--only-tools restricts it).
 *
 * `tools` gives a role a set of its own out of the session's tools. The last role is then held to it (and to `finish`).
 * An earlier role may name only tools that look at the robot's world without moving it (`RolesRun.looks`), and calls
 * them before it speaks: such a reply is a turn of the session, whose calls pi runs under the run's every rule, and the
 * next turn goes on with the same role, which sees the results; after MAX_LOOKS such replies it is offered none. A role
 * without `tools` is asked as before. A turn's entry then marks the reply that looked with `looked`, and `result()`
 * counts them (`looks`) and the calls held back (`refused_calls`). A start whose file names a tool the run does not
 * have, or an earlier role's that is no look, fails.
 *
 * A role that fails, or runs past `--roles-timeout` seconds (default 180; 0 = none; the last role is not timed, as no
 * planner turn is), fails the turn with its error, so pi's own retry judges it as usual; a first-turn role that failed
 * is asked again on the next turn. An abort ends the turn as aborted. Each turn writes a `planner_roles` entry {turn,
 * roles: [{name, model, ok, error?, text, dropped_calls, reused, cost_usd, tokens, ms, asked?, pass?}], cost_usd} with each role's
 * full text (`asked`: why an upper role spoke, `first`, `done`, `failed` or `every`; `pass`: the turn's second or later
 * run of the sequence); `result()` gives `roles` {names, models, turns, calls, failures, dropped_calls, cost_usd} for
 * the `robot_result` row, with an upper role also `subgoals` {first, done, failed, every}, how often it spoke for each.
 *
 * Cost follows ./ensemble.ts: the turn's message is the last role's reply with `usage.cost` replaced by the sum over
 * every call of the turn, its token counts the last role's own. A model that plays the session's own episode
 * (./ensemble.ts PLAYS_TURNS), directly or through a `fallback/...` delegate, cannot be a role: the turn fails with a
 * configuration error before any role is asked. The roles are asked one after another under the turn's single
 * `--max-api-concurrency` slot. At session start the session's model object is sized to the smallest role model's
 * contextWindow and maxTokens.
 */

import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import {
	type Api,
	type AssistantMessage,
	type AssistantMessageEvent,
	type AssistantMessageEventStream,
	createAssistantMessageEventStream,
	createProvider,
	type Message,
	type Model,
	type SimpleStreamOptions,
	type TranscriptContext,
	type Usage,
} from "@earendil-works/pi-ai";
import type { ExtensionAPI, ModelRegistry } from "@earendil-works/pi-coding-agent";
import { playsTurns } from "./ensemble.ts";
import { fallbackArgs } from "./fallback.ts";
import { answerAside, ownTurn, selfAmong } from "./fan-out.ts";
import { parseTeam, type Team, type TeamRun, teamError, teamPlay, withTools } from "./team.ts";
import type { SubgoalVerdict } from "./verify.ts";

/** The custom entry written for each roles turn. */
export const ROLES_ENTRY = "planner_roles";
export const MAX_ROLES = 8;
export const MAX_PROMPT = 8000;
/** Runs of the sequence one turn may take while the last role reports a subgoal's end without a tool call. */
export const MAX_PASSES = 3;
/** The replies with tool calls a role before the last may give before it has to speak. */
export const MAX_LOOKS = 4;
/** The earlier subgoals an upper role is reminded of. */
export const MAX_PAST = 12;
const NAME = /^[a-z][a-z0-9_-]{0,31}$/;

const WHEN = ["every_turn", "first_turn", "at_boundary"] as const;
export type Role = {
	name: string;
	prompt: string;
	model?: string;
	when: (typeof WHEN)[number];
	every?: number;
	tools?: string[];
};

/** What the run's robot tells the roles (../robot.ts): a team's needs, and which tools look and move nothing. */
export type RolesRun = TeamRun & { looks: (tool: string) => boolean };

/** `--model roles/<base>` from `argv` (the last --model, which pi uses). */
export function rolesArgs(argv: readonly string[]): { base?: string } {
	const i = argv.map((a) => a === "--model" || a.startsWith("--model=")).lastIndexOf(true);
	const model = i < 0 ? undefined : argv[i] === "--model" ? argv[i + 1] : argv[i].slice("--model=".length);
	return { base: model?.startsWith("roles/") ? model.slice("roles/".length) : undefined };
}

/** The roles a --roles file declares, checked; throws a sentence naming what to change. */
export function parseRoles(text: string, where = "--roles"): Role[] {
	let data: unknown;
	try {
		data = JSON.parse(text);
	} catch (err) {
		throw new Error(`roles: ${where} is not JSON: ${err instanceof Error ? err.message : err}`);
	}
	const list = (data as { roles?: unknown })?.roles;
	if (!Array.isArray(list) || list.length < 1 || list.length > MAX_ROLES)
		throw new Error(`roles: ${where} must be {"roles": [...]} with 1 to ${MAX_ROLES} roles`);
	const seen = new Set<string>();
	const roles = list.map((r, i): Role => {
		const at = `${where} role ${i + 1}`;
		if (!r || typeof r !== "object" || Array.isArray(r)) throw new Error(`roles: ${at} is not an object`);
		const extra = Object.keys(r).filter((k) => !["name", "prompt", "model", "when", "every", "tools"].includes(k));
		if (extra.length) throw new Error(`roles: ${at} has unknown keys: ${extra.join(", ")}`);
		const { name, prompt, model, when, every, tools } = r as Record<string, unknown>;
		if (typeof name !== "string" || !NAME.test(name))
			throw new Error(`roles: ${at} needs a name of lower-case letters, digits, - and _ (at most 32)`);
		if (seen.has(name)) throw new Error(`roles: ${at}: the name ${name} is used twice`);
		seen.add(name);
		if (typeof prompt !== "string" || !prompt.trim() || prompt.length > MAX_PROMPT)
			throw new Error(`roles: ${at} (${name}) needs a prompt of 1 to ${MAX_PROMPT} characters`);
		if (model !== undefined && (typeof model !== "string" || !/^[^/\s]+\/\S+$/.test(model)))
			throw new Error(`roles: ${at} (${name}): model must be provider/id`);
		if (when !== undefined && !(WHEN as readonly unknown[]).includes(when))
			throw new Error(`roles: ${at} (${name}): when must be ${WHEN.slice(0, -1).join(", ")} or ${WHEN.at(-1)}`);
		if (every !== undefined && when !== "at_boundary")
			throw new Error(`roles: ${at} (${name}): every goes with when at_boundary`);
		if (every !== undefined && !(Number.isInteger(every) && (every as number) >= 1))
			throw new Error(`roles: ${at} (${name}): every must be a whole number of turns, at least 1`);
		if (
			tools !== undefined &&
			!(Array.isArray(tools) && tools.length && tools.every((x) => typeof x === "string" && x.trim()))
		)
			throw new Error(`roles: ${at} (${name}): tools must be a list of tool names`);
		return {
			name,
			prompt: prompt.trim(),
			...(model ? { model } : {}),
			when: (when ?? "every_turn") as Role["when"],
			...(every === undefined ? {} : { every: every as number }),
			...(tools === undefined ? {} : { tools: tools as string[] }),
		};
	});
	const last = roles[roles.length - 1];
	if (last.when !== "every_turn") throw new Error(`roles: the last role (${last.name}) acts, so it speaks every turn`);
	return roles;
}

/** What a --roles file declares: a sequence of roles, or a team (./team.ts). */
export function parseSetup(text: string, where = "--roles"): Role[] | Team {
	let data: unknown;
	try {
		data = JSON.parse(text);
	} catch {}
	return data && typeof data === "object" && !Array.isArray(data) && "team" in data
		? parseTeam(data as Record<string, unknown>, where)
		: parseRoles(text, where);
}

/** Why the run must not start with these roles' tools, else undefined. */
export function rolesError(roles: Role[], active: readonly string[], run: RolesRun): string | undefined {
	for (const [i, r] of roles.entries()) {
		const strange = r.tools?.filter((t) => !active.includes(t)) ?? [];
		if (strange.length) return `roles: ${r.name}: not among the tools of this run: ${strange.join(", ")}`;
		const acts = i === roles.length - 1 ? [] : (r.tools?.filter((t) => !run.looks(t)) ?? []);
		if (acts.length)
			return `roles: ${r.name} speaks before the last role, so its tools may only look: not ${acts.join(", ")}`;
	}
	return undefined;
}

export type Said = { name: string; turn: number; text: string };

/** Why an upper role (`at_boundary`) is asked: the first subgoal, the last role's report on it, or `every` turns gone. */
export type Boundary = {
	why: "first" | "done" | "failed" | "every";
	line?: string;
	/** The call to `finish` that was held back, as `finish (<status>): <summary>`. */
	held?: string;
	/** What --verify-subgoals said of the report. */
	check?: string;
};
/** A subgoal an upper role set before, with how it ended. */
export type Subgoal = { text: string; end: string };

/** The end of a subgoal the last role reports in its text: the last such line of it. */
export function reported(text: string): Boundary | undefined {
	const lines = [...text.matchAll(/^[\s>*_`-]*SUBGOAL (DONE|FAILED)\b.*$/gm)];
	const last = lines.at(-1);
	return last && { why: last[1] === "DONE" ? "done" : "failed", line: last[0].trim() };
}

/** What an upper role is told about the subgoal it set. */
function boundaryNote(role: Role, actor: string, b: Boundary, past: Subgoal[]): string {
	// The transcript holds the last role's turns only: without this an upper role would not know what it had asked for.
	const before = past.length
		? `Your subgoals so far${past.length > MAX_PAST ? ` (the last ${MAX_PAST} of ${past.length})` : ""}:\n${past
				.slice(-MAX_PAST)
				.map((s) => `- ${s.text || "(no text)"}\n  ended: ${s.end}`)
				.join("\n")}\n`
		: "";
	if (b.why === "first") return `Set the first subgoal: the ${actor} acts on it, turn after turn, until it reports.`;
	if (b.why === "every")
		return `${before}The ${actor} has acted ${role.every} turn${role.every === 1 ? "" : "s"} on your last subgoal without reporting. Keep it or set another; if the task is complete, tell the ${actor} to finish it.`;
	const report = [
		...(b.line ? [`The ${actor} reported on your last subgoal: ${b.line}`] : []),
		...(b.held
			? [`The ${actor} called ${b.held}\nThat ends the whole episode, so none of the calls of that reply ran.`]
			: []),
		...(b.check ? [`A check of the report: ${b.check}`] : []),
	].join("\n");
	return `${before}${report}\nCheck the report against what you see, then set the next subgoal; if the task is complete, tell the ${actor} to finish it.`;
}

/**
 * The user note a role sees after the transcript; `boundary`: why an upper role is asked, `past`: its subgoals so far,
 * `refused`: why the last role's report was not passed on. `looks`: the replies with tool calls this role has left.
 */
export function roleNote(
	roles: Role[],
	i: number,
	said: Said[],
	turn: number,
	boundary?: Boundary,
	past: Subgoal[] = [],
	refused?: string,
	looks = MAX_LOOKS,
): string {
	const role = roles[i];
	const sequence = roles.map((r) => r.name).join(" → ");
	const last = i === roles.length - 1;
	const uppers = roles.filter((r) => r.when === "at_boundary").map((r) => r.name);
	const earlier = said.map(
		(s) => `<role name="${s.name}"${s.turn === turn ? "" : ` turn="${s.turn}"`}>\n${s.text || "(no text)"}\n</role>`,
	);
	return [
		`[roles] The next step is decided by a fixed sequence of roles: ${sequence}. You are the ${role.name}${last ? ", the last: you act" : ""}.`,
		role.prompt,
		...(boundary ? [boundaryNote(role, roles[roles.length - 1].name, boundary, past)] : []),
		...(earlier.length ? ["What the roles before you said:", ...earlier] : []),
		...(last && uppers.length
			? [
					`The subgoal is set by the ${uppers.join(" and the ")}, who speaks again only when you report. Once it is reached, reply with the line SUBGOAL DONE and no tool call; if it cannot be reached, with SUBGOAL FAILED: and the reason. You are then given the next subgoal. finish ends the whole episode, not the subgoal: call it, without a SUBGOAL line, only when the task itself is complete or cannot be done.`,
				]
			: []),
		...(last && refused !== undefined
			? [
					`Your report SUBGOAL DONE was not passed on: ${refused}. Work on the subgoal and report again, or report SUBGOAL FAILED: and the reason.`,
				]
			: []),
		last
			? "Reply as the assistant's next turn and make the tool calls yourself."
			: role.tools && looks > 0
				? `Look first if you need to: you may call ${role.tools.join(", ")}, in at most ${looks} more ${looks === 1 ? "reply" : "replies"}. Then reply in text only, for the roles after you: the ${roles[roles.length - 1].name} acts.`
				: `Reply in text only, for the roles after you. Do not call tools: none of your calls would run, the ${roles[roles.length - 1].name} acts.`,
	].join("\n\n");
}

type Outcome = { message: AssistantMessage; events: AssistantMessageEvent[]; ms: number };

const ZERO_COST = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 };
const USAGE: Usage = { ...ZERO_COST, totalTokens: 0, cost: { ...ZERO_COST, total: 0 } };
const brief = (s: string, n: number) => (s.length > n ? `${s.slice(0, n)}...` : s);
const textOf = (m: AssistantMessage) =>
	m.content
		.filter((c) => c.type === "text")
		.map((c) => c.text)
		.join("\n")
		.trim();
const ok = (m: AssistantMessage) => m.stopReason !== "error" && m.stopReason !== "aborted";
const usd = (m: AssistantMessage) => m.usage?.cost?.total ?? 0;

/** The check of a subgoal the last role reports done (--verify-subgoals, ./verify.ts); throws on an abort. */
export type SubgoalCheck = (subgoal: string, signal: AbortSignal | undefined) => Promise<SubgoalVerdict>;

/** Register `roles/<base>` when `argv` asks for it; returns `result()` for the robot's row, or undefined. */
export function roles(pi: ExtensionAPI, argv: readonly string[] = process.argv) {
	const { base } = rolesArgs(argv);
	if (!base) return undefined;
	pi.registerFlag("roles", {
		type: "string",
		description:
			'File of the roles for --model roles/<base>: {"roles": [{"name", "prompt", "model"?, "when"?, "every"?, "tools"?}]}, or of a team: {"team", "agents": [{"name", "prompt", "model"?, "arms"?, "tools"?}]}',
	});
	pi.registerFlag("roles-timeout", {
		type: "string",
		default: "180",
		description: "Seconds each role before the last may take before the turn fails (0 = no limit)",
	});

	let registry: ModelRegistry | undefined;
	/** What the first-turn roles said, kept for the session's later turns. */
	let kept: Said[] = [];
	/** An upper role's subgoal: the last role's turns on it, and the report that ended it. */
	const open = new Map<string, { turns: number; report?: Boundary }>();
	/** Each upper role's subgoals that ended. */
	const past = new Map<string, Subgoal[]>();
	/** --verify-subgoals: the check of a reported subgoal; undefined while none is made. */
	let checks: () => SubgoalCheck | undefined = () => undefined;
	/** Why the last role's latest report was refused, until that role has read it. */
	let refusal: string | undefined;
	const subgoals = { first: 0, done: 0, failed: 0, every: 0 };
	const counts = { turns: 0, calls: 0, failures: 0, dropped_calls: 0, cost_usd: 0 };
	const readText = (): { file: string; text: string } => {
		const file = String(pi.getFlag("roles") ?? "").trim();
		if (!file) throw new Error("roles: --model roles/<base> needs --roles <file>");
		let text: string;
		try {
			text = readFileSync(file, "utf8");
		} catch (err) {
			throw new Error(`roles: cannot read --roles ${file}: ${err instanceof Error ? err.message : err}`);
		}
		return { file, text };
	};
	/** A team, or roles with tools of their own, as the start read and checked it: a later edit of the file changes nothing. */
	let fixed: Role[] | Team | undefined;
	const special = (setup: Role[] | Team) => !Array.isArray(setup) || setup.some((r) => r.tools);
	const config = (): Role[] | Team => {
		if (fixed) return fixed;
		const { file, text } = readText();
		return parseSetup(text, file);
	};
	const modelOf = (r: { model?: string }) => r.model ?? base;
	let session: string | undefined;
	let robot: RolesRun | undefined;
	/** The file's digest when it holds a team or a role's tools; read at the start. */
	let digest: string | undefined;
	const seconds = () => Number(pi.getFlag("roles-timeout")) || 0;
	const team = teamPlay(pi, { registry: () => registry, ref: modelOf, timeout: seconds, run: () => robot });
	/** Where the sequence stands while a role before the last looks. */
	type Paused = { i: number; turn: number; pass: number; answered: boolean; said: Said[]; looks: number };
	let paused: Paused | undefined;
	/** The calls of the last reply that are not the role's, by id. */
	let denied = new Map<string, string>();
	const looked = { looks: 0, refused_calls: 0 };
	const find = (ref: string) => {
		const i = ref.indexOf("/");
		return i > 0 ? registry?.find(ref.slice(0, i), ref.slice(i + 1)) : undefined;
	};
	const errored = (model: { api: Api; provider: string; id: string }, err: unknown, aborted = false) =>
		({
			role: "assistant",
			content: [],
			api: model.api,
			provider: model.provider,
			model: model.id,
			usage: { ...USAGE, cost: { ...USAGE.cost } },
			stopReason: aborted ? "aborted" : "error",
			errorMessage: err instanceof Error ? err.message : String(err),
			timestamp: Date.now(),
		}) as AssistantMessage;

	/** One buffered call; with `seconds` > 0 it is aborted and reported as an error after that long. */
	async function call(
		model: Model<Api>,
		messages: Message[],
		options: SimpleStreamOptions,
		seconds = 0,
	): Promise<Outcome> {
		const started = Date.now();
		const events: AssistantMessageEvent[] = [];
		let message: AssistantMessage | undefined;
		const own = new AbortController();
		const outer = options.signal;
		const onAbort = () => own.abort();
		if (outer?.aborted) own.abort();
		else outer?.addEventListener("abort", onAbort, { once: true });
		let timedOut = false;
		const timer =
			seconds > 0
				? setTimeout(() => {
						timedOut = true;
						own.abort();
					}, seconds * 1000)
				: undefined;
		try {
			if (!registry) throw new Error("roles: no session");
			for await (const ev of registry.streamSimple(model, { messages }, { ...options, signal: own.signal })) {
				events.push(ev);
				if (ev.type === "done") message = ev.message;
				if (ev.type === "error") message = ev.error;
				if (message) break;
			}
		} catch (err) {
			message = errored(model, err, outer?.aborted);
		} finally {
			clearTimeout(timer);
			outer?.removeEventListener("abort", onAbort);
		}
		message ??= errored(model, new Error("stream ended without a result"));
		if (timedOut && !outer?.aborted) {
			const failed = errored(model, new Error(`timed out after ${seconds} s`));
			failed.usage = message.usage ?? failed.usage;
			message = failed;
		}
		return { message, events, ms: Date.now() - started };
	}

	async function run(
		context: TranscriptContext,
		options: SimpleStreamOptions | undefined,
		out: AssistantMessageEventStream,
	) {
		const end = (message: AssistantMessage) => {
			out.push({ type: "error", reason: message.stopReason === "aborted" ? "aborted" : "error", error: message });
			out.end();
		};
		const { apiKey: _apiKey, headers: _headers, env: _env, ...rest } = options ?? {};
		let list: Role[];
		let crew: Team | undefined;
		let models: Model<Api>[];
		try {
			const setup = config();
			crew = Array.isArray(setup) ? undefined : setup;
			list = Array.isArray(setup) ? setup : [];
			if (special(setup) && !fixed)
				throw new Error(
					robot
						? "roles: the file was given a team or a role's tools after the session's start: start a new one"
						: "roles: a team, and a role's tools, need a robot of this package",
				);
			// The base too: it answers the requests that are no turn.
			const itself = selfAmong([base!, ...(crew?.agents ?? list).map(modelOf)], argv, "roles");
			if (itself) throw new Error(`roles: ${itself.ref} would ask ${itself.asks}, this planner itself`);
			// pi gives a flag only to the extension that registered it: the backup is read as ./fallback.ts reads it.
			const backup = fallbackArgs(argv).fallback ?? "";
			for (const r of crew?.agents ?? list) {
				const played = playsTurns(modelOf(r), backup);
				if (played)
					throw new Error(
						`roles: a ${played} model plays the session's own episode and takes each request of the session for a turn of it, so it cannot be a role (${r.name})`,
					);
			}
			models = (crew?.agents ?? list).map((r) => {
				const m = find(modelOf(r));
				if (!m) throw new Error(`roles: unknown model ${modelOf(r)} (${r.name})`);
				return m;
			});
		} catch (err) {
			return end(errored(MODEL, err));
		}
		// pi's own summaries and other requests to the session's model are no turn, and must not move a team or a look on.
		if (fixed && !ownTurn(session, options))
			return answerAside(registry, MODEL, base!, context.messages, rest, out, "roles");
		if (crew) {
			const { message, events } = await team.turn(crew, models, MODEL, context.messages, rest);
			if (!events) return end(message);
			for (const ev of events) out.push(ev);
			return out.end();
		}
		denied = new Map();
		const from = paused;
		paused = undefined;
		const now = ++counts.turns;
		/** The turn the sequence began on. */
		const turn = from?.turn ?? now;
		const entry = { turn: now, roles: [] as Record<string, unknown>[], cost_usd: 0 };
		const asked: AssistantMessage[] = [];
		let said: Said[] = from?.said ?? [];
		const finish = (message: AssistantMessage, events?: AssistantMessageEvent[]) => {
			// One message carries the whole turn's cost; its tokens stay the last role's own.
			const cost = { ...USAGE.cost };
			for (const m of asked)
				for (const k of ["input", "output", "cacheRead", "cacheWrite", "total"] as const)
					cost[k] += m.usage?.cost?.[k] ?? 0;
			if (!asked.includes(message))
				for (const k of ["input", "output", "cacheRead", "cacheWrite", "total"] as const)
					cost[k] += message.usage?.cost?.[k] ?? 0;
			message.usage = { ...(message.usage ?? USAGE), cost };
			entry.cost_usd = Number(cost.total.toFixed(6));
			counts.cost_usd += cost.total;
			pi.appendEntry(ROLES_ENTRY, entry);
			if (!events) return end(message);
			for (const ev of events) out.push(ev);
			out.end();
		};
		/** Why an upper role speaks now; undefined while its subgoal stands. */
		const due = (role: Role): Boundary | undefined => {
			const o = open.get(role.name);
			if (!o) return { why: "first" };
			return o.report ?? (role.every !== undefined && o.turns >= role.every ? { why: "every" } : undefined);
		};
		let pass = from?.pass ?? 1;
		/** Whether an upper role spoke this turn on how its subgoal goes. */
		let answered = from?.answered ?? false;
		for (let i = from?.i ?? 0; i < list.length; i++) {
			const role = list[i];
			const last = i === list.length - 1;
			const boundary = role.when === "at_boundary" ? due(role) : undefined;
			if (role.when !== "every_turn" && !boundary) {
				const before = kept.find((s) => s.name === role.name);
				if (before) {
					said.push(before);
					entry.roles.push({
						name: role.name,
						model: modelOf(role),
						ok: true,
						text: before.text,
						dropped_calls: 0,
						reused: true,
						cost_usd: 0,
						tokens: 0,
						ms: 0,
					});
					continue;
				}
			}
			// The subgoal that ends now, if any, closes the list; it is kept once the role has set the next one.
			const before = kept.find((s) => s.name === role.name);
			const ended: Subgoal[] =
				boundary && boundary.why !== "first" && before
					? [
							...(past.get(role.name) ?? []),
							{
								text: before.text,
								end: `${boundary.line ?? boundary.held ?? "no report"}${boundary.check ? ` (${boundary.check})` : ""}`,
							},
						]
					: [];
			const looks = from?.i === i && from.pass === pass ? from.looks : 0;
			/** The sequence as it stands before this role is asked, which a look or a failed call after one goes back to. */
			const here = (n: number): Paused => ({ i, turn, pass, answered, said, looks: n });
			if (rest.signal?.aborted) return finish(errored(MODEL, new Error("aborted"), true));
			const may = !last && role.tools && looks < MAX_LOOKS ? role.tools : undefined;
			const messages = role.tools
				? withTools(context.messages, (t) =>
						last ? t === "finish" || role.tools!.includes(t) : may?.includes(t) === true,
					)
				: context.messages;
			const note: Message = {
				role: "user",
				content: [
					{ type: "text", text: roleNote(list, i, said, turn, boundary, ended, refusal, MAX_LOOKS - looks) },
				],
				timestamp: Date.now(),
			};
			const r = await call(models[i], [...messages, note], rest, last ? 0 : seconds());
			asked.push(r.message);
			counts.calls++;
			const looking = may !== undefined && ok(r.message) && r.message.content.some((c) => c.type === "toolCall");
			const dropped = last || looking ? 0 : r.message.content.filter((c) => c.type === "toolCall").length;
			counts.dropped_calls += dropped;
			entry.roles.push({
				name: role.name,
				model: modelOf(role),
				ok: ok(r.message),
				...(ok(r.message) ? {} : { error: brief(r.message.errorMessage ?? r.message.stopReason, 300) }),
				text: textOf(r.message),
				dropped_calls: dropped,
				reused: false,
				cost_usd: Number(usd(r.message).toFixed(6)),
				tokens: r.message.usage?.totalTokens ?? 0,
				ms: r.ms,
				...(boundary ? { asked: boundary.why } : {}),
				...(pass > 1 ? { pass } : {}),
				...(looking ? { looked: true } : {}),
			});
			if (role.tools && ok(r.message) && (last || looking))
				for (const c of r.message.content)
					if (c.type === "toolCall" && !role.tools.includes(c.name) && !(last && c.name === "finish")) {
						denied.set(
							c.id,
							`Not run: ${c.name} is not one of the ${role.name}'s tools (${role.tools.join(", ")}).`,
						);
						looked.refused_calls++;
					}
			if (looking) {
				looked.looks++;
				paused = here(looks + 1);
				return finish(r.message, r.events);
			}
			if (!ok(r.message)) {
				// A retry of the turn goes on where the look left the sequence.
				if (from) paused = here(looks);
				if (r.message.stopReason === "error") counts.failures++;
				if (!last) {
					const failed = errored(
						models[i],
						`${r.message.errorMessage ?? "no reply"} (roles: the ${role.name} failed)`,
						r.message.stopReason === "aborted",
					);
					return finish(failed);
				}
				return finish(r.message);
			}
			if (last) {
				refusal = undefined;
				const calls = r.message.content.filter((c) => c.type === "toolCall");
				const ends = open.size ? calls.find((c) => c.name === "finish") : undefined;
				let report = open.size ? reported(textOf(r.message)) : undefined;
				// `finish` ends the episode with the subgoal: the upper role, unless it just answered, is asked first.
				const held = ends !== undefined && pass < MAX_PASSES && (report !== undefined || !answered);
				if (held) {
					const { status, summary } = ends.arguments as { status?: unknown; summary?: unknown };
					report ??= { why: status === "success" ? "done" : "failed" };
					report.held = `finish (${status}): ${brief(String(summary ?? ""), 500)}`;
					counts.dropped_calls += calls.length;
					entry.roles[entry.roles.length - 1].dropped_calls = calls.length;
				}
				// A report without a call on the turn's last pass ends pi's loop whatever a check says: none is made.
				const check = report?.why === "done" && report.line && (calls.length || pass < MAX_PASSES) && checks();
				if (check && report) {
					// The subgoal is the nearest upper role's: the one the last role was told to reach.
					const upper = list.findLast((r) => r.when === "at_boundary");
					let v: SubgoalVerdict;
					try {
						v = await check(kept.find((s) => s.name === upper?.name)?.text ?? "", rest.signal);
					} catch (err) {
						return finish(errored(MODEL, err, rest.signal?.aborted));
					}
					entry.roles[entry.roles.length - 1].check = { refused: v.refused, says: v.says };
					// The turn keeps a pass for the upper role: refused on the last but one, the report goes up as it is.
					if (v.refused && !v.repeated && ((calls.length && !held) || pass < MAX_PASSES - 1)) {
						refusal = v.says;
						if (!calls.length || held) {
							// Nothing runs: the last role is asked again, and the upper one, whose subgoal stands, is not.
							pass++;
							i--;
							continue;
						}
						report = undefined;
					} else report.check = v.says;
				}
				for (const o of open.values()) {
					o.turns++;
					o.report = report;
				}
				if (!report || (calls.length && !held) || pass === MAX_PASSES) return finish(r.message, r.events);
				// The subgoal ended and nothing runs: the upper role sets the next one now.
				pass++;
				said = [];
				i = -1;
				continue;
			}
			const s = { name: role.name, turn, text: textOf(r.message) };
			said.push(s);
			if (role.when !== "every_turn") kept = [...kept.filter((k) => k.name !== role.name), s];
			if (boundary) {
				open.set(role.name, { turns: 0 });
				past.set(role.name, ended);
				subgoals[boundary.why]++;
				answered ||= boundary.why !== "first";
			}
		}
	}

	function streamSimple(_model: Model<Api>, context: TranscriptContext, options?: SimpleStreamOptions) {
		const out = createAssistantMessageEventStream();
		void run(context, options, out);
		return out;
	}

	const MODEL: Model<"roles"> = {
		id: base,
		name: `Roles: ${base}`,
		api: "roles",
		provider: "roles",
		baseUrl: "",
		reasoning: true,
		input: ["text", "image"],
		cost: ZERO_COST,
		contextWindow: 128_000,
		maxTokens: 16_384,
	};
	pi.registerProvider(
		createProvider({
			id: "roles",
			name: "Roles",
			auth: { apiKey: { name: "Roles", resolve: async () => ({ auth: {} }) } },
			models: [MODEL],
			api: { stream: streamSimple, streamSimple },
		}),
	);

	pi.on("session_start", (_event, ctx) => {
		registry = ctx.modelRegistry;
		session = ctx.sessionManager.getSessionId();
		fixed = digest = robot = undefined;
		team.start(ctx.sessionManager.getBranch());
		paused = undefined;
		denied = new Map();
		looked.looks = looked.refused_calls = 0;
		kept = [];
		open.clear();
		past.clear();
		refusal = undefined;
		subgoals.first = subgoals.done = subgoals.failed = subgoals.every = 0;
		counts.turns = counts.calls = counts.failures = counts.dropped_calls = counts.cost_usd = 0;
		if (ctx.model?.provider !== "roles") return;
		try {
			const setup = config();
			const all = (Array.isArray(setup) ? setup : setup.agents).map((r) => find(modelOf(r)));
			if (all.some((m) => !m)) return;
			ctx.model.contextWindow = Math.min(...all.map((m) => m!.contextWindow));
			ctx.model.maxTokens = Math.min(...all.map((m) => m!.maxTokens));
		} catch {}
	});

	// A person's new message starts the sequence over: what a role was looking at belongs to the request before it.
	pi.on("before_agent_start", () => {
		paused = undefined;
	});

	return {
		/**
		 * Why the run must not start with the file's team or role tools, else undefined; `active` are the run's tools. Any
		 * other mistake in the file is the first turn's error.
		 */
		startError(active: readonly string[], run: RolesRun): string | undefined {
			robot = run;
			digest = fixed = undefined;
			let setup: Role[] | Team;
			let text: string;
			try {
				text = readText().text;
				setup = parseSetup(text);
			} catch {
				return undefined;
			}
			if (!special(setup)) return undefined;
			fixed = setup;
			digest = createHash("sha256").update(text).digest("hex");
			return Array.isArray(setup) ? rolesError(setup, active, run) : teamError(setup, active, run);
		},
		/** Why a call of the last reply may not run: it is not of the role's tools, or not of the agent's arm. */
		refuse: (id: string): string | undefined => denied.get(id) ?? team.refuse(id),
		/** `context_version.roles_digest`; undefined for a file without a team and without a role's tools. */
		digest: () => digest,
		/** The tokens a team's agents spent beside the session's messages, since they were last asked for. */
		takeAside: () => team.takeAside(),
		/** What played this session, once a turn ran. */
		planned: () => (team.played() ? "team" : counts.turns > 0 ? "roles" : undefined),
		/** Whether an upper role set this session's subgoals (`loop/hierarchy`). */
		hierarchy: () => subgoals.first > 0,
		/** Whether the roles file has an upper role; false for a file that cannot be read. */
		upper: () => {
			try {
				const file = config();
				return Array.isArray(file) && file.some((r) => r.when === "at_boundary");
			} catch {
				return false;
			}
		},
		/** Check a subgoal reported done with what `read` gives at that moment. */
		check: (read: () => SubgoalCheck | undefined) => {
			checks = read;
		},
		result: (): Record<string, any> => {
			let setup: { names: string[]; models: string[] } | { error: string };
			let upper = false;
			let own = false;
			let tools: (string[] | null)[] = [];
			try {
				const file = config();
				if (!Array.isArray(file)) return team.result(file);
				const list = file;
				setup = { names: list.map((r) => r.name), models: list.map(modelOf) };
				upper = list.some((r) => r.when === "at_boundary");
				own = list.some((r) => r.tools);
				tools = list.map((r) => r.tools ?? null);
			} catch (err) {
				setup = { error: String(err) };
			}
			return {
				roles: {
					...setup,
					...counts,
					cost_usd: Number(counts.cost_usd.toFixed(6)),
					...(upper ? { subgoals: { ...subgoals } } : {}),
					...(own ? { tools, ...looked } : {}),
				},
			};
		},
	};
}

export default function rolesExtension(pi: ExtensionAPI) {
	roles(pi);
}
