/**
 * A team (`loop/roles:team`): two to eight planner agents, each with a context of its own, on one robot. The other form of
 * a --roles file (./roles.ts), and like it played by the `roles/<base>` model:
 *
 *   {"team": "hierarchical", "agents": [
 *     {"name": "lead", "prompt": "..."},
 *     {"name": "left", "prompt": "...", "arms": ["left"]},
 *     {"name": "right", "prompt": "...", "arms": ["right"], "model"?: "provider/id", "tools"?: ["move_to", ...]}]}
 *
 * The agents share one pi session, whose loop runs one reply's calls at a time, one after another, under the robot's one
 * lock. So one agent has the floor at a time, no motion starts beside another, and every rule of the run (its tools,
 * budgets, the operator's stop, the finish check, the env server's detection ids) holds for all of them as it does for
 * one planner. Several pi processes on one env server would each have a lock, a budget and a finish of their own.
 *
 * An agent's context is the session's transcript with its own replies and their results in full and, for what the
 * others did, one line a call with its outcome; then a note with its place, what was said to it and the newest camera
 * pictures when another's call made them. A reply without a tool call is a message, and gives up the floor. So does a
 * reply that moves the robot; one that only looks keeps it, for at most `replies` replies (default 4).
 *
 * - `hierarchical`: the first agent leads. It moves nothing, has the floor first in every cycle, and says what each
 *   worker does; when lines of its message start with `TO <name>:`, only the workers named get it and have the floor.
 *   A worker's message goes to the leader. Only the leader's `finish` counts: a worker's is passed on to it as a message.
 * - `decentralised`: no leader. A cycle starts with `rounds` rounds of messages (0 to 3, default 1), each agent in
 *   order, over as soon as the last message of every one has a line `AGREE`; then each has the floor. `finish` ends the
 *   episode once every other agent, asked in turn, answers `AGREE`; else it is held back and the objections are passed on.
 *
 * Arms: `arms` names the arms an agent moves (`"all"` for the whole robot), no arm twice; one without `arms` moves
 * nothing. An agent that does not have every arm moves only through tools that take an `arm`, and names one of its own;
 * a tool that moves the robot without saying which arm is refused to it. `tools` narrows an agent's tools further. Both
 * are held to at the call, whatever the model was offered.
 *
 * Two cycles in which nobody calls a tool end the turn with the last message (or with a `finish` that was held back),
 * as a reply without a call ends any planner's run.
 *
 * Records: a `planner_team` entry for each turn of the session (every call to a model: the agent, why it was asked, its
 * whole text, its tool calls, cost, tokens and time; and which agent's reply the turn is), from which a resumed session
 * knows whose reply is whose; the result's `team`, with each agent's counts and cost; `planner: "team"`, which is no
 * type the training exports take, since the session's transcript is no single agent's context.
 */

import type {
	Api,
	AssistantMessage,
	AssistantMessageEvent,
	ImageContent,
	Message,
	Model,
	SimpleStreamOptions,
	TextContent,
	Usage,
} from "@earendil-works/pi-ai";
import type { ExtensionAPI, ModelRegistry } from "@earendil-works/pi-coding-agent";
import { brief, call, errored, ok, USAGE } from "./fan-out.ts";

/** The custom entry written for each turn of a team. */
export const TEAM_ENTRY = "planner_team";
export const DESIGNS = ["hierarchical", "decentralised"] as const;
export const MAX_AGENTS = 8;
const MAX_PROMPT = 8000;
export const MAX_ROUNDS = 3;
export const REPLIES = 4;
/** Cycles without any tool call after which the turn ends. */
export const MAX_IDLE = 2;
/** The messages an agent is reminded of, and the characters of one it is shown. */
export const MAX_SAID = 24;
export const MAX_MESSAGE = 8000;
const NAME = /^[a-z][a-z0-9_-]{0,31}$/;

export type Agent = {
	name: string;
	prompt: string;
	model?: string;
	/** The arms it moves; none: it moves nothing. */
	arms: "all" | string[];
	tools?: string[];
};
export type Team = {
	design: (typeof DESIGNS)[number];
	rounds: number;
	replies: number;
	agents: Agent[];
};

const isNames = (v: unknown): v is string[] =>
	Array.isArray(v) &&
	v.length > 0 &&
	v.every((x) => typeof x === "string" && x.trim() !== "") &&
	new Set(v).size === v.length;

/** The team a --roles file declares, checked; throws a sentence naming what to change. */
export function parseTeam(data: Record<string, unknown>, where = "--roles"): Team {
	const strange = Object.keys(data).filter((k) => !["team", "rounds", "replies", "agents"].includes(k));
	if (strange.length) throw new Error(`roles: ${where} has keys no team has: ${strange.join(", ")}`);
	const design = data.team as Team["design"];
	if (!DESIGNS.includes(design)) throw new Error(`roles: ${where}: team must be ${DESIGNS.join(" or ")}`);
	const whole = (key: "rounds" | "replies", least: number, most: number, other: number) => {
		const v = data[key] ?? other;
		if (!Number.isInteger(v) || (v as number) < least || (v as number) > most)
			throw new Error(`roles: ${where}: ${key} must be a whole number from ${least} to ${most}`);
		return v as number;
	};
	if (data.rounds !== undefined && design !== "decentralised")
		throw new Error(`roles: ${where}: rounds goes with team decentralised`);
	const rounds = whole("rounds", 0, MAX_ROUNDS, 1);
	const replies = whole("replies", 1, 20, REPLIES);
	const list = data.agents;
	if (!Array.isArray(list) || list.length < 2 || list.length > MAX_AGENTS)
		throw new Error(`roles: ${where}: a team has agents: [...], 2 to ${MAX_AGENTS} of them`);
	const seen = new Set<string>();
	const agents = list.map((a, i): Agent => {
		const at = `${where} agent ${i + 1}`;
		if (!a || typeof a !== "object" || Array.isArray(a)) throw new Error(`roles: ${at} is not an object`);
		const extra = Object.keys(a).filter((k) => !["name", "prompt", "model", "arms", "tools"].includes(k));
		if (extra.length) throw new Error(`roles: ${at} has unknown keys: ${extra.join(", ")}`);
		const { name, prompt, model, arms, tools } = a as Record<string, unknown>;
		if (typeof name !== "string" || !NAME.test(name))
			throw new Error(`roles: ${at} needs a name of lower-case letters, digits, - and _ (at most 32)`);
		if (seen.has(name)) throw new Error(`roles: ${at}: the name ${name} is used twice`);
		seen.add(name);
		if (typeof prompt !== "string" || !prompt.trim() || prompt.length > MAX_PROMPT)
			throw new Error(`roles: ${at} (${name}) needs a prompt of 1 to ${MAX_PROMPT} characters`);
		if (model !== undefined && (typeof model !== "string" || !/^[^/\s]+\/\S+$/.test(model)))
			throw new Error(`roles: ${at} (${name}): model must be provider/id`);
		if (arms !== undefined && arms !== "all" && !isNames(arms))
			throw new Error(`roles: ${at} (${name}): arms must be "all" or a list of different arm names`);
		if (tools !== undefined && !isNames(tools))
			throw new Error(`roles: ${at} (${name}): tools must be a list of different tool names`);
		return {
			name,
			prompt: prompt.trim(),
			...(model ? { model } : {}),
			arms: (arms as Agent["arms"] | undefined) ?? [],
			...(tools ? { tools } : {}),
		};
	});
	const movers = agents.filter((a) => a.arms.length);
	if (!movers.length) throw new Error(`roles: ${where}: no agent has arms, so nobody could move the robot`);
	if (movers.length > 1 && movers.some((a) => a.arms === "all"))
		throw new Error(`roles: ${where}: arms "all" leaves no arm for another agent`);
	const owned = movers.flatMap((a) => (a.arms === "all" ? [] : a.arms));
	const twice = owned.find((arm, i) => owned.indexOf(arm) !== i);
	if (twice !== undefined) throw new Error(`roles: ${where}: the arm ${twice} is given to two agents`);
	if (design === "hierarchical" && agents[0].arms.length)
		throw new Error(
			`roles: ${where}: the first agent (${agents[0].name}) leads the team and moves nothing: give it no arms`,
		);
	return { design, rounds, replies, agents };
}

/** The messages with only the tools `keep` names declared; a system message that has nothing left to say is dropped. */
export function withTools(messages: Message[], keep: (tool: string) => boolean): Message[] {
	return messages.flatMap((m, i): Message[] => {
		if (m.role !== "system" || (!m.toolsAdded && !m.toolsRemoved)) return [m];
		const { toolsAdded, toolsRemoved, ...rest } = m;
		const added = toolsAdded?.filter((t) => keep(t.name));
		const removed = toolsRemoved?.filter((t) => keep(t.name));
		if (i > 0 && !added?.length && !removed?.length && !rest.content.length && !rest.sections) return [];
		return [
			{
				...rest,
				...(added?.length ? { toolsAdded: added } : {}),
				...(removed?.length ? { toolsRemoved: removed } : {}),
			},
		];
	});
}

/** What a run's robot tells a team (../robot.ts). */
export type TeamRun = {
	/** Whether a tool moves the robot. */
	moves: (tool: string) => boolean;
	/** Whether a tool takes an `arm`. */
	takesArm: (tool: string) => boolean;
	/** The arms this run's robot has; none for a robot that does not name its arm. */
	arms: () => readonly string[];
};

const everyArm = (a: Agent, run: TeamRun) =>
	a.arms === "all" || (run.arms().length > 0 && run.arms().every((arm) => a.arms.includes(arm)));

/** Why agent `a` may not make this call, else undefined. */
export function refuses(a: Agent, tool: string, args: unknown, run: TeamRun): string | undefined {
	if (tool === "finish") return undefined;
	if (a.tools && !a.tools.includes(tool))
		return `${tool} is not one of the ${a.name}'s tools (${a.tools.join(", ")}).`;
	if (!run.moves(tool) || everyArm(a, run)) return undefined;
	if (!a.arms.length) return `the ${a.name} moves nothing: ${tool} is for the agents that have an arm.`;
	const own = (a.arms as string[]).join(", ");
	if (!run.takesArm(tool))
		return `${tool} moves the robot without naming an arm, and the ${a.name} has only ${own}: use a tool that takes an arm.`;
	const arm = (args as { arm?: unknown } | null | undefined)?.arm;
	return typeof arm === "string" && a.arms.includes(arm)
		? undefined
		: `the ${a.name} moves only ${own}: ${arm === undefined ? `name it as ${tool}'s arm` : `${JSON.stringify(arm)} is not its arm`}.`;
}

/** Why the run must not start with this team, else undefined. */
export function teamError(team: Team, active: readonly string[], run: TeamRun): string | undefined {
	for (const a of team.agents) {
		const strange = a.tools?.filter((t) => !active.includes(t)) ?? [];
		if (strange.length) return `roles: ${a.name}: not among the tools of this run: ${strange.join(", ")}`;
		if (!a.arms.length) continue;
		const missing = a.arms === "all" ? [] : a.arms.filter((arm) => !run.arms().includes(arm));
		if (missing.length)
			return `roles: ${a.name}: this robot has no arm ${missing.join(", ")} (${run.arms().length ? `its arms: ${run.arms().join(", ")}` : 'it names none: give one agent arms "all"'})`;
		const arm = a.arms === "all" ? undefined : a.arms[0];
		if (!active.some((t) => run.moves(t) && refuses(a, t, { arm }, run) === undefined))
			return `roles: ${a.name} has ${a.arms === "all" ? "the robot" : a.arms.join(", ")} but no tool of this run that it could move ${a.arms === "all" ? "it" : "that arm"} with${a.arms === "all" ? "" : " (a tool that moves the robot and takes an arm)"}`;
	}
	return undefined;
}

/** A message of an agent: to everyone, or to the agents named. */
type Said = { from: string; to?: string[]; cycle: number; text: string };
/** Why an agent is asked. */
type Stage = "floor" | "talk" | "finish";

const textOf = (content: readonly { type: string; text?: string }[]) =>
	content
		.filter((c) => c.type === "text")
		.map((c) => c.text ?? "")
		.join("\n")
		.trim();
export const agrees = (text: string) => /^[\s>*_`-]*AGREE\b/m.test(text);

/** The workers a leader's message addresses with `TO <name>:` lines, in the team's order; none: everyone. */
export function addressed(text: string, workers: readonly string[]): string[] {
	const named = new Set([...text.matchAll(/^[\s>*_`-]*TO ([a-z][a-z0-9_-]*)\b/gim)].map((m) => m[1].toLowerCase()));
	return workers.filter((w) => named.has(w));
}

/** A key of an assistant message, which pi keeps as it is in the transcript and the session file. */
const keyOf = (m: { timestamp: number }) => String(m.timestamp);

/**
 * The transcript as `me` sees it: its own replies with their results, what the others called as one line each in their
 * place, and everything else as it is. `newest`: the last pictures, when they came back to another agent.
 */
export function contextOf(
	messages: Message[],
	me: string,
	owner: (m: AssistantMessage) => string | undefined,
): { messages: Message[]; newest?: { from: string; images: ImageContent[] } } {
	const out: Message[] = [];
	let lines: string[] = [];
	let at = 0;
	let other: string | undefined;
	let newest: { from: string; images: ImageContent[] } | undefined;
	let calls = new Map<string, string>();
	const flush = () => {
		if (lines.length)
			out.push({
				role: "user",
				content: [{ type: "text", text: `[team] Meanwhile:\n${lines.join("\n")}` }],
				timestamp: at,
			});
		lines = [];
	};
	for (const m of messages) {
		if (m.role === "assistant") {
			const from = owner(m);
			other = from === undefined || from === me ? undefined : from;
			if (other !== undefined) {
				at = m.timestamp;
				calls = new Map();
				const said = textOf(m.content);
				if (said) lines.push(`- ${other}: ${brief(said, 500)}`);
				for (const c of m.content)
					if (c.type === "toolCall")
						calls.set(c.id, `${c.name}(${brief(JSON.stringify(c.arguments ?? {}), 300)})`);
				continue;
			}
		}
		if (m.role === "toolResult") {
			const images = m.content.filter((c): c is ImageContent => c.type === "image");
			if (other !== undefined) {
				lines.push(
					`- ${other} called ${calls.get(m.toolCallId) ?? m.toolName}: ${m.isError ? "error: " : ""}${brief(textOf(m.content), 300) || "done"}`,
				);
				if (images.length) newest = { from: other, images };
				continue;
			}
			if (images.length) newest = undefined;
		}
		flush();
		out.push(m);
	}
	flush();
	return { messages: out, ...(newest ? { newest } : {}) };
}

/** The user note an agent sees after its context. */
export function agentNote(
	team: Team,
	i: number,
	stage: Stage,
	o: { said: Said[]; cycle: number; offered?: string; every: boolean; pictures?: string },
): string {
	const a = team.agents[i];
	const leader = team.design === "hierarchical" ? team.agents[0].name : undefined;
	const others = team.agents
		.filter((b) => b !== a)
		.map(
			(b) =>
				`${b.name} (${b.name === leader ? "leads" : b.arms === "all" ? "the whole robot" : b.arms.length ? `arm ${b.arms.join(", ")}` : "moves nothing"})`,
		);
	const heard = o.said
		.filter((s) => s.from === a.name || !s.to || s.to.includes(a.name))
		.slice(-MAX_SAID)
		.map(
			(s) =>
				`<message from="${s.from === a.name ? "you" : s.from}" cycle="${s.cycle}">\n${brief(s.text, MAX_MESSAGE) || "(no text)"}\n</message>`,
		);
	const mine =
		a.arms === "all" || o.every
			? "You move the whole robot."
			: a.arms.length
				? `You move only the arm ${a.arms.join(", ")}: name it in every call that moves the robot.`
				: "You move nothing: you may only look.";
	const floor =
		a.name === leader
			? "Look first if you need to. Then reply without a tool call to say what each worker does next: a line `TO <name>: ...` for each worker that is to act now (the others wait), or no such line to address all. Call finish yourself, and only when the task is complete or cannot be done: it ends the whole episode."
			: leader
				? `You have the floor. Do your part of what the ${leader} asked. Once a call of yours moved the robot the floor passes on. When your part is done, cannot be done, or should be done otherwise, reply without a tool call and say so: that message goes to the ${leader}. You do not end the episode.`
				: "You have the floor. Do your part. Once a call of yours moved the robot the floor passes on; to let the others go first, reply without a tool call: that is a message to them. Call finish only when the task itself is complete or cannot be done: it ends the episode if the others agree.";
	return [
		`[team] You are the ${a.name}, one of a team that controls one robot together. The others: ${others.join("; ")}. One of you acts at a time. This is cycle ${o.cycle}.`,
		a.prompt,
		mine,
		...(heard.length ? ["What was said:", ...heard] : []),
		...(o.pictures ? [`The pictures below are the newest, from the ${o.pictures}'s last call.`] : []),
		stage === "talk"
			? "Before anyone acts, talk it over. Reply in text only, no tool call: say what you will do next and what you need from the others, or answer them. When the plan suits you, add the line AGREE."
			: stage === "finish"
				? `The episode would end now: ${o.offered}. Check it against what you see. Reply in text only: the line AGREE if that is right, else what is missing.`
				: floor,
	].join("\n\n");
}

const ZERO = { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 };
const KEYS = ["input", "output", "cacheRead", "cacheWrite", "total"] as const;
const tokensIn = (u: Usage | undefined) => (u?.input ?? 0) + (u?.cacheRead ?? 0) + (u?.cacheWrite ?? 0);

export type Turn = { message: AssistantMessage; events?: AssistantMessageEvent[] };
/** A reply kept for the turn's end, with the agent that gave it. */
type Kept = Turn & { who: string };

/** The state of a session's team. `ref` names an agent's model, `timeout` the seconds of a reply that is only text. */
export function teamPlay(
	pi: ExtensionAPI,
	o: {
		registry: () => ModelRegistry | undefined;
		ref: (a: Agent) => string;
		timeout: () => number;
		run: () => TeamRun | undefined;
	},
) {
	/** Whose reply an assistant message is, by its key. */
	let owners = new Map<string, string>();
	let said: Said[] = [];
	let cycle = 1;
	/** Who has the floor in this cycle, in order, and where it is; `order` undefined: not decided yet. */
	let order: string[] | undefined;
	let at = 0;
	/** The replies the agent on the floor has had. */
	let used = 0;
	/** The message rounds of this cycle: how many messages were given. */
	let spoken = 0;
	let talked = false;
	/** Cycles that ended without a call, in a row, and whether this one had a call. */
	let idle = 0;
	let acted = false;
	/** The last reply that called tools moved the robot, or tried to. */
	let moved: boolean | undefined;
	/** The calls of the last reply that may not run, by id. */
	let denied = new Map<string, string>();
	let aside = { input: 0, output: 0 };
	const zero = () => ({
		turns: 0,
		calls: 0,
		messages: 0,
		looks: 0,
		motions: 0,
		refused: 0,
		cost_usd: 0,
		input: 0,
		output: 0,
	});
	let per = new Map<string, ReturnType<typeof zero>>();
	let totals = { turns: 0, calls: 0, failures: 0, dropped_calls: 0, held_finishes: 0, cost_usd: 0 };
	const count = (name: string) => {
		const c = per.get(name) ?? zero();
		per.set(name, c);
		return c;
	};

	function newCycle() {
		idle = acted ? 0 : idle + 1;
		cycle++;
		order = undefined;
		at = used = spoken = 0;
		talked = acted = false;
	}

	/** One turn of the session: agents are asked until one calls a tool, or nobody has for MAX_IDLE cycles. */
	async function turn(
		team: Team,
		models: Model<Api>[],
		own: Model<Api>,
		messages: Message[],
		options: SimpleStreamOptions,
	): Promise<Turn> {
		const run = o.run();
		if (!run) return { message: errored(own, new Error("roles: a team plays on a robot of this package only")) };
		denied = new Map();
		if (moved !== undefined) {
			used++;
			if (moved || used >= team.replies) {
				at++;
				used = 0;
			}
			moved = undefined;
		}
		totals.turns++;
		const entry = { turn: totals.turns, design: team.design, calls: [] as Record<string, unknown>[] };
		const asked: AssistantMessage[] = [];
		const names = team.agents.map((a) => a.name);
		let held: Kept | undefined;
		let last: Kept | undefined;
		idle = 0;

		const end = (t: Turn, who?: string): Turn => {
			// One message carries the turn's whole cost; its tokens stay its own, which pi sizes the context by.
			const cost = { ...ZERO };
			for (const m of new Set([...asked, t.message])) for (const k of KEYS) cost[k] += m.usage?.cost?.[k] ?? 0;
			for (const m of asked)
				if (m !== t.message) {
					aside.input += tokensIn(m.usage);
					aside.output += m.usage?.output ?? 0;
				}
			t.message.usage = { ...(t.message.usage ?? USAGE), cost };
			totals.cost_usd += cost.total;
			if (who !== undefined) {
				// The key of the message, so no two of the session may share it.
				while (owners.has(keyOf(t.message))) t.message.timestamp++;
				owners.set(keyOf(t.message), who);
			}
			pi.appendEntry(TEAM_ENTRY, {
				...entry,
				cycle,
				...(who !== undefined ? { agent: who, message: keyOf(t.message) } : {}),
				cost_usd: Number(cost.total.toFixed(6)),
			});
			return t;
		};

		const ask = async (i: number, stage: Stage, offered?: string): Promise<Turn> => {
			const a = team.agents[i];
			if (options.signal?.aborted) return { message: errored(own, new Error("aborted"), true) };
			const seen = contextOf(messages, a.name, (m) => owners.get(keyOf(m)));
			const worker = team.design === "hierarchical" && i > 0;
			const arm = a.arms === "all" ? undefined : a.arms[0];
			// Only what the agent could call is declared to it; `refuses` holds it to that whatever it calls.
			const kept = withTools(seen.messages, (t) =>
				t === "finish" ? !worker : refuses(a, t, { arm }, run) === undefined,
			);
			const content: (TextContent | ImageContent)[] = [
				{
					type: "text",
					text: agentNote(team, i, stage, {
						said,
						cycle,
						offered,
						every: everyArm(a, run),
						pictures: seen.newest?.from,
					}),
				},
				...(seen.newest?.images ?? []),
			];
			const r = await call(
				o.registry(),
				models[i],
				[...kept, { role: "user", content, timestamp: Date.now() }],
				options,
				stage === "floor" ? 0 : o.timeout(),
				"roles",
			);
			asked.push(r.message);
			const good = ok(r.message);
			const c = count(a.name);
			c.calls++;
			totals.calls++;
			if (r.message.stopReason === "error") totals.failures++;
			c.cost_usd += r.message.usage?.cost?.total ?? 0;
			c.input += tokensIn(r.message.usage);
			c.output += r.message.usage?.output ?? 0;
			const tools = r.message.content.flatMap((x) => (x.type === "toolCall" ? [x.name] : []));
			entry.calls.push({
				agent: a.name,
				stage,
				model: o.ref(a),
				ok: good,
				...(good ? {} : { error: brief(r.message.errorMessage ?? r.message.stopReason, 300) }),
				text: textOf(r.message.content),
				...(tools.length ? { tool_calls: tools } : {}),
				cost_usd: Number((r.message.usage?.cost?.total ?? 0).toFixed(6)),
				tokens: r.message.usage?.totalTokens ?? 0,
				ms: r.ms,
			});
			if (good) return { message: r.message, events: r.events };
			if (stage === "floor") return { message: r.message };
			return {
				message: errored(
					models[i],
					new Error(`${r.message.errorMessage ?? "no reply"} (roles: the ${a.name} failed)`),
					r.message.stopReason === "aborted",
				),
			};
		};
		/** Calls of a reply that is taken as a message: none runs. */
		const drop = (t: Turn) => {
			const n = t.message.content.filter((c) => c.type === "toolCall").length;
			totals.dropped_calls += n;
			if (n) entry.calls[entry.calls.length - 1].dropped = n;
		};
		const say = (from: string, text: string, to?: string[]) => {
			count(from).messages++;
			said = [...said, { from, ...(to ? { to } : {}), cycle, text }].slice(-MAX_SAID * MAX_AGENTS);
		};

		/** A reply whose calls are the session's turn: which of them may not run is settled here, before pi hears of them. */
		const play = (t: Turn, i: number): Turn => {
			const a = team.agents[i];
			acted = true;
			moved = false;
			const c = count(a.name);
			c.turns++;
			for (const x of t.message.content) {
				if (x.type !== "toolCall") continue;
				const why = refuses(a, x.name, x.arguments, run);
				if (why !== undefined) {
					denied.set(x.id, `Not run: ${why}`);
					c.refused++;
				} else if (run.moves(x.name)) {
					moved = true;
					c.motions++;
				} else if (x.name !== "finish") c.looks++;
			}
			return end(t, a.name);
		};

		for (;;) {
			if (order && at >= order.length) {
				newCycle();
				if (idle >= MAX_IDLE) {
					idle = 0;
					if (held) {
						totals.dropped_calls -= held.message.content.filter((c) => c.type === "toolCall").length;
						return play(held, names.indexOf(held.who));
					}
					if (last) return end(last, last.who);
				}
			}
			if (!talked && team.design === "decentralised") {
				// Kept over a failed call: a retried turn goes on with the agent that failed.
				while (spoken < team.rounds * names.length) {
					const i = spoken % names.length;
					const t = await ask(i, "talk");
					if (!ok(t.message)) return end(t);
					drop(t);
					say(names[i], textOf(t.message.content));
					spoken++;
					const latest = names.map((n) => said.findLast((s) => s.from === n && s.cycle === cycle));
					if (latest.every((s) => s && agrees(s.text))) break;
				}
			}
			talked = true;
			order ??= names;
			const i = names.indexOf(order[at]);
			const a = team.agents[i];
			const t = await ask(i, "floor");
			if (!ok(t.message)) return end(t);
			const calls = t.message.content.filter((c) => c.type === "toolCall");
			const text = textOf(t.message.content);
			const leads = team.design === "hierarchical" && i === 0;
			const over = calls.find((c) => c.name === "finish");
			const pass = () => {
				at++;
				used = 0;
			};
			if (over && !leads) {
				const { status, summary } = (over.arguments ?? {}) as { status?: unknown; summary?: unknown };
				const offered = `finish (${status}): ${brief(String(summary ?? ""), 500)}`;
				if (team.design === "hierarchical") {
					drop(t);
					totals.held_finishes++;
					say(a.name, [text, `I would end the episode: ${offered}`].filter(Boolean).join("\n"), [names[0]]);
					pass();
					continue;
				}
				let agreed = true;
				for (let j = 0; j < names.length; j++) {
					if (j === i) continue;
					const vote = await ask(j, "finish", `the ${a.name} called ${offered}`);
					if (!ok(vote.message)) return end(vote);
					drop(vote);
					const answer = textOf(vote.message.content);
					say(names[j], answer);
					agreed &&= agrees(answer);
				}
				if (!agreed) {
					totals.held_finishes++;
					totals.dropped_calls += calls.length;
					say(a.name, [text, `I would have ended the episode: ${offered}`].filter(Boolean).join("\n"));
					held = { ...t, who: a.name };
					pass();
					continue;
				}
			}
			if (!calls.length) {
				const workers = names.slice(1);
				const to = leads ? addressed(text, workers) : [];
				say(
					a.name,
					text,
					leads ? (to.length ? to : undefined) : team.design === "hierarchical" ? [names[0]] : undefined,
				);
				if (leads && to.length) order = [names[0], ...to];
				last = { ...t, who: a.name };
				pass();
				continue;
			}
			return play(t, i);
		}
	}

	return {
		turn,
		/** Why a call of the last reply may not run, else undefined. */
		refuse: (id: string): string | undefined => denied.get(id),
		/** The tokens of the calls no message of the session carries, since they were last taken. */
		takeAside() {
			const t = aside;
			aside = { input: 0, output: 0 };
			return t;
		},
		/** A session starts: whose reply is whose, from its entries. */
		start(entries: readonly { type: string; customType?: string; data?: unknown }[]) {
			owners = new Map();
			for (const e of entries) {
				const d =
					e.type === "custom" && e.customType === TEAM_ENTRY ? (e.data as Record<string, unknown>) : undefined;
				if (typeof d?.message === "string" && typeof d.agent === "string") owners.set(d.message, d.agent);
			}
			said = [];
			cycle = 1;
			order = moved = undefined;
			at = used = spoken = idle = 0;
			talked = acted = false;
			denied = new Map();
			aside = { input: 0, output: 0 };
			per = new Map();
			totals = { turns: 0, calls: 0, failures: 0, dropped_calls: 0, held_finishes: 0, cost_usd: 0 };
		},
		played: () => totals.turns > 0,
		result: (team: Team) => ({
			team: {
				design: team.design,
				...(team.design === "decentralised" ? { rounds: team.rounds } : {}),
				replies: team.replies,
				cycles: cycle,
				...totals,
				cost_usd: Number(totals.cost_usd.toFixed(6)),
				agents: team.agents.map((a) => {
					const { input, output, cost_usd, ...c } = count(a.name);
					return {
						name: a.name,
						model: o.ref(a),
						arms: a.arms,
						...(a.tools ? { tools: a.tools } : {}),
						...c,
						cost_usd: Number(cost_usd.toFixed(6)),
						tokens: { input, output },
					};
				}),
			},
		}),
	};
}
