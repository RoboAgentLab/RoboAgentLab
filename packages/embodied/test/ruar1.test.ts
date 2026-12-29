// ruar1/<provider>/<id> as the model of a real pi session over the real LIBERO robot, its env server ./sim-stub.ts's fake
// one and RUA-R1's checkpoint a fake chat-completions server: the conversation the model reads, as RPent's rollout
// writes it, what the robot is asked, the compaction of the history, and every way an episode ends.

import assert from "node:assert/strict";
import { mkdtempSync, realpathSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import ruar1, {
	assistantMessage,
	type Compaction,
	compact,
	estimateTokens,
	fileId,
	findSafeCutoff,
	IMAGE_OMITTED,
	imageTokens,
	imageTokensOf,
	type Logical,
	ONE_CALL,
	openingMessage,
	pyDumps,
	RUAR1_ENTRY,
	retryMessage,
	retryText,
	ruar1Base,
	splitInlineThinking,
	toolReturnMessage,
	unknownTool,
} from "../src/modes/ruar1/index.ts";
import { type Ruar1Brief, ruar1Args, ruar1Missing } from "../src/primitives/ruar1.ts";
import { RESULT_ENTRY } from "../src/robot.ts";
import libero from "../src/robots/libero/index.ts";
import { type SessionOptions, within, withSession } from "./helpers/pi-session.ts";
import { f32, fakeEnv, nd } from "./sim-stub.ts";

const NAMES = ["view_env", "segment", "back_project", "execute_actions"];
const TOOLS = NAMES.map((name) => ({
	type: "function" as const,
	function: { name, description: `${name}.`, parameters: { type: "object" } },
}));
const COMPACTION: Compaction = {
	strategy: "dynamic",
	max_tokens: 115000,
	keep_messages: 10,
	keep_recent_images: 4,
	keep_recent_thinking: 4,
	preserve_opening_images: true,
};
const CONFIG = {
	max_turns: 100,
	max_tokens: 8192,
	context_window: 131072,
	temperature: 0.6,
	top_p: 0.9,
	top_k: 20,
	thinking: true,
	max_parallel_read_calls: 1,
	max_output_retries: 1,
	compaction: COMPACTION,
};
const BRIEF: Ruar1Brief = {
	system: "You control a robot through tools.",
	user: "Solve the task.",
	tools: TOOLS,
	config: CONFIG,
	initial_observation: '{"task":"pick up the bowl","state":{"step":0}}',
	image_cameras: ["agentview", "wrist"],
};
const OPENING = ["agent0AA", "wrist0AA"];
const pic = (data: string) => ({ data, mimeType: "image/png" });

type Call = [name: string, args: object];
type Answer = number | { content?: string; reasoning?: string; calls?: Call[]; finish?: string; input?: number };
const act = (actions: object[], more: Partial<Exclude<Answer, number>> = {}): Answer => ({
	calls: [["execute_actions", { actions }]],
	...more,
});
const view = (camera = "all"): Answer => ({ calls: [["view_env", { camera }]] });
const MOVE = { action: "move_to", xyz: [50, 0, 30] };
const receipt = (n: number) => `{"status":"completed","executed_count":1,"final_state":{"step":${n}}}`;

/**
 * An episode with `-e robots/libero -e modes/ruar1 --ruar1 --model ruar1/lab/rua-r1`: each request to the model gets
 * the next of `answers`; the execute_actions call number `ends.at` ends the episode with `ends.flag`; a call whose
 * arguments have `bad` is answered as one the schema refused.
 */
async function episode(o: {
	answers: Answer[];
	ends?: { at: number; flag: "terminated" | "truncated" };
	brief?: object;
	flags?: Record<string, string | boolean>;
	refuse?: boolean;
	prompts?: number;
	env?: Record<string, unknown>;
	api?: string;
	options?: SessionOptions;
}) {
	const base = realpathSync(mkdtempSync(join(tmpdir(), "ruar1-session-")));
	const requests: any[] = [];
	const answers = [...o.answers];
	const server = createServer((req, res) => {
		let body = "";
		req.on("data", (c) => {
			body += c;
		});
		req.on("end", () => {
			requests.push({ ...JSON.parse(body), key: req.headers.authorization });
			const next = answers.shift() ?? act([MOVE]);
			if (typeof next === "number") {
				res.writeHead(next);
				res.end("{}");
				return;
			}
			res.writeHead(200, { "Content-Type": "text/event-stream" });
			const chunk = (delta: object, done: string | null) =>
				`data: ${JSON.stringify({ id: "c", object: "chat.completion.chunk", created: 1, model: "rua-r1", choices: [{ index: 0, delta, finish_reason: done }] })}\n\n`;
			if (next.reasoning) res.write(chunk({ role: "assistant", reasoning_content: next.reasoning }, null));
			const calls = (next.calls ?? []).map(([name, args], index) => ({
				index,
				id: `server_${requests.length}_${index}`,
				type: "function",
				function: { name, arguments: JSON.stringify(args) },
			}));
			res.write(
				chunk(
					{ ...(next.content ? { content: next.content } : {}), ...(calls.length ? { tool_calls: calls } : {}) },
					next.finish ?? (calls.length ? "tool_calls" : "stop"),
				),
			);
			res.write(
				`data: ${JSON.stringify({ id: "c", object: "chat.completion.chunk", created: 1, model: "rua-r1", choices: [], usage: { prompt_tokens: next.input ?? 900, completion_tokens: 70, total_tokens: (next.input ?? 900) + 70 } })}\n\n`,
			);
			res.end("data: [DONE]\n\n");
		});
	});
	await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
	let moved = 0;
	let looked = 0;
	const image = nd("uint8", [4, 4, 3], Buffer.alloc(48));
	const obs = { main_images: image, wrist_images: image, states: f32([0, 0, 1, 0, 0, 0, 0.02, -0.02]) };
	const env = await fakeEnv((c) => {
		if (c.method === "env.get_env_meta") return o.env ?? { ruar1: true };
		if (c.method === "env.reset") return [obs, {}];
		if (c.method === "env.get_task_language") return "pick up the bowl";
		if (c.method === "env.ruar1_brief") return { ...(o.brief ?? BRIEF), images: OPENING, done: false };
		if (c.method === "env.ruar1_call") {
			if (o.refuse) throw new Error("the worker died");
			const args = c.kwargs.arguments as Record<string, unknown>;
			if (args.bad)
				return {
					text: `Invalid tool arguments: ${args.bad}. No tool executed.`,
					invalid: "tool_arguments",
					images: [],
					steps_used: 0,
					transitions: [],
				};
			if (c.kwargs.name !== "execute_actions") {
				looked++;
				return {
					text: `{"camera":"${args.camera ?? "agentview"}","step":${moved}}`,
					images: c.kwargs.name === "view_env" ? [`agent${looked}BB`, `wrist${looked}BB`] : [],
				};
			}
			moved++;
			const flag = o.ends?.at === moved ? o.ends.flag : undefined;
			const ended = { terminated: flag === "terminated", truncated: flag === "truncated" };
			return {
				text: receipt(moved),
				images: [],
				steps_used: 30,
				...ended,
				transitions: Array.from({ length: 30 }, (_, i) => ({
					action: f32([0, 0, 0, 0, 0, 0, -1]),
					obs,
					reward: 0,
					terminated: ended.terminated && i === 29,
					truncated: ended.truncated && i === 29,
				})),
			};
		}
		if (c.method === "env.get_camera_meta")
			return {
				intrinsic_K: [
					[1, 0, 1],
					[0, 1, 1],
					[0, 0, 1],
				],
				extrinsic_cam2world: [
					[1, 0, 0, 0],
					[0, 1, 0, 0],
					[0, 0, 1, 0],
					[0, 0, 0, 1],
				],
			};
		if (c.method === "env.render_camera") {
			const n = c.kwargs.height as number;
			const rgb = nd("uint8", [n, n, 3], Buffer.alloc(n * n * 3));
			return c.kwargs.depth ? [rgb, nd("float32", [n, n], Buffer.alloc(n * n * 4))] : rgb;
		}
		if (c.method === "env.raw_obs") return { robot0_eef_pos: f32([0, 0, 1]) };
		return undefined;
	});
	const lab = (pi: ExtensionAPI) =>
		pi.registerProvider("lab", {
			baseUrl: `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`,
			apiKey: "lab-key",
			api: (o.api ?? "openai-completions") as "openai-completions",
			models: [
				{
					id: "rua-r1",
					name: "RUA-R1",
					reasoning: true,
					input: ["text", "image"],
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
					contextWindow: 131_072,
					maxTokens: 16_384,
				},
			],
		});
	try {
		return await withSession(
			base,
			[libero, lab, (pi) => ruar1(pi, "lab/rua-r1")],
			async ({ session, ctx, stderr }) => {
				for (let i = 0; i < (o.prompts ?? 1); i++)
					await within(20_000, session.prompt("Solve the task."), "the session's prompt");
				await session.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
				const entries = (type: string) =>
					(session.sessionManager.getEntries() as { type: string; customType?: string; data?: any }[]).flatMap(
						(e) => (e.type === "custom" && e.customType === type ? [e.data] : []),
					);
				const said = session.messages.filter((m) => m.role === "assistant");
				return {
					ctx: ctx(),
					stderr,
					requests,
					calls: said.flatMap((m) =>
						m.content.flatMap((c) => (c.type === "toolCall" ? [[c.name, c.arguments] as [string, any]] : [])),
					),
					last: said
						.at(-1)
						?.content.map((c) => (c.type === "text" ? c.text : ""))
						.join(""),
					error: said.at(-1)?.errorMessage,
					asked: env.calls
						.filter((c) => c.method === "env.ruar1_call")
						.map((c) => [c.kwargs.name, c.kwargs.arguments]),
					briefs: env.calls.filter((c) => c.method === "env.ruar1_brief").length,
					entries: entries(RUAR1_ENTRY),
					result: entries(RESULT_ENTRY).at(-1),
				};
			},
			{
				model: "ruar1/lab/rua-r1",
				deployment: { services: { vla: env.url, sam3: env.url } },
				...o.options,
				flags: {
					"memory-profile": "off",
					"env-url": env.url,
					ruar1: true,
					"output-dir": join(base, "out"),
					"step-history": "off",
					...o.flags,
				},
			},
		);
	} finally {
		env.close();
		server.closeAllConnections();
		server.close();
		rmSync(base, { recursive: true, force: true });
	}
}

const png = (data: string) => ({ type: "image_url", image_url: { url: `data:image/png;base64,${data}` } });
const text = (value: string) => ({ type: "text", text: value });
const id = (data: string) => fileId(pic(data));
const SYSTEM = { role: "system", content: BRIEF.system };
const OPENED = {
	role: "user",
	content: [
		text(`${BRIEF.user}\n\n${BRIEF.initial_observation}\n`),
		text(`<observation step="0" camera="agentview" file_id="${id("agent0AA")}">`),
		png("agent0AA"),
		text("</observation>"),
		text(`<observation step="0" camera="wrist" file_id="${id("wrist0AA")}">`),
		png("wrist0AA"),
		text("</observation>"),
	],
};
const wrote = (turn: number, name: string, args: object, more: object = {}) => ({
	role: "assistant",
	content: null,
	...more,
	tool_calls: [{ id: `call_${turn}_0`, type: "function", function: { name, arguments: JSON.stringify(args) } }],
});
const answered = (turn: number, said: string, files: string[] = []) => ({
	role: "tool",
	tool_call_id: `call_${turn}_0`,
	content: JSON.stringify([said, ...files.map((f) => `See file ${id(f)}.`)]),
});
const shown = (turn: number, name: string, files: string[]) => ({
	role: "user",
	content: [
		text("<tool_response>\n"),
		...files.flatMap((f) => [
			text(`<tool_result tool_name="${name}" tool_call_id="call_${turn}_0" file_id="${id(f)}">`),
			png(f),
			text("</tool_result>"),
		]),
		text("\n</tool_response>"),
	],
});
const retry = (feedback: string) => ({ role: "user", content: retryText(feedback) });

test("an episode: the conversation as RPent's rollout writes it, one call an answer, finish when the task is done", async () => {
	const r = await episode({
		answers: [view(), act([MOVE], { reasoning: " The bowl is ahead. ", content: " Moving. " }), act([MOVE])],
		ends: { at: 2, flag: "terminated" },
	});
	assert.deepEqual(
		r.calls.map(([name]) => name),
		["ruar1_brief", "ruar1_perceive", "ruar1_execute", "ruar1_execute", "finish"],
	);
	assert.equal(r.briefs, 1);
	assert.deepEqual(r.asked, [
		["view_env", { camera: "all" }],
		["execute_actions", { actions: [MOVE] }],
		["execute_actions", { actions: [MOVE] }],
	]);
	assert.equal(r.requests.length, 3);
	const [first, second, third] = r.requests;
	assert.deepEqual(first.messages, [SYSTEM, OPENED]);
	const looked = [
		wrote(0, "view_env", { camera: "all" }),
		answered(0, '{"camera":"all","step":0}', ["agent1BB", "wrist1BB"]),
	];
	assert.deepEqual(second.messages, [SYSTEM, OPENED, ...looked, shown(0, "view_env", ["agent1BB", "wrist1BB"])]);
	assert.deepEqual(third.messages.slice(5), [
		{
			...wrote(1, "execute_actions", { actions: [MOVE] }),
			content: "Moving.",
			reasoning_content: "The bowl is ahead.",
		},
		answered(1, receipt(1)),
	]);
	// The settings of RUA-R1's evaluation, with the four tools and no parallel calls.
	const { model, stream, stream_options: _o, messages: _m, key, ...sent } = first;
	assert.deepEqual(sent, {
		tools: TOOLS,
		parallel_tool_calls: false,
		max_tokens: 8192,
		temperature: 0.6,
		top_p: 0.9,
		top_k: 20,
		chat_template_kwargs: { enable_thinking: true, preserve_thinking: true },
	});
	assert.equal(model, "rua-r1");
	assert.equal(stream, true);
	assert.equal(key, "Bearer lab-key");
	assert.deepEqual(r.calls.at(-1), [
		"finish",
		{ status: "success", summary: "the robot reports the task done after 3 answers" },
	]);
	assert.deepEqual(
		r.entries.map((e) => [e.turn, e.call?.name, e.reasoning_chars]),
		[
			[1, "view_env", 0],
			[2, "execute_actions", 18],
			[3, "execute_actions", 0],
		],
	);
	assert.equal(r.result.planner, "ruar1");
	assert.equal(r.result.terminated, true);
});

test("a call that is not run is answered with the feedback and no tool message; a second in a row ends the episode", async () => {
	const bad: Answer = { calls: [["execute_actions", { bad: "actions: 'actions' is a required property" }]] };
	const said = "Invalid tool arguments: actions: 'actions' is a required property. No tool executed.";
	const r = await episode({
		answers: [
			bad,
			act([MOVE]),
			{
				calls: [
					["view_env", {}],
					["view_env", {}],
				],
			},
			{ calls: [["wave", {}]] },
		],
	});
	const last = r.requests.at(-1).messages;
	assert.deepEqual(last.slice(2), [
		wrote(0, "execute_actions", { bad: "actions: 'actions' is a required property" }),
		retry(said),
		wrote(1, "execute_actions", { actions: [MOVE] }),
		answered(1, receipt(1)),
		{
			role: "assistant",
			content: null,
			tool_calls: [0, 1].map((i) => ({
				id: `call_2_${i}`,
				type: "function",
				function: { name: "view_env", arguments: "{}" },
			})),
		},
		retry(ONE_CALL),
	]);
	// The robot saw the refused call and the run one; the two-call answer and the unknown tool never reached it.
	assert.equal(r.asked.length, 2);
	assert.deepEqual(r.calls.at(-1), [
		"finish",
		{ status: "failure", summary: `tool_name after 4 answers: ${unknownTool("wave")}` },
	]);
	assert.deepEqual(
		r.entries.map((e) => e.error),
		[undefined, undefined, "tool_parallel_violation", "tool_name"],
	);

	const twice = await episode({ answers: [bad, bad] });
	assert.deepEqual(twice.calls.at(-1), [
		"finish",
		{ status: "failure", summary: `tool_arguments after 2 answers: ${said}` },
	]);
	assert.equal(twice.requests.length, 2);
});

test("an episode ends undone: cut off by the step limit, an answer cut off, no tool call, out of answers", async () => {
	const cut = await episode({ answers: [act([MOVE])], ends: { at: 1, flag: "truncated" } });
	assert.deepEqual(cut.calls.at(-1), [
		"finish",
		{ status: "failure", summary: "environment_step_limit: the episode was cut off after 1 answers" },
	]);
	const length = await episode({ answers: [{ content: "thinking on", finish: "length" }] });
	assert.match(length.calls.at(-1)?.[1].summary, /^response_truncated after 1 answers/);
	assert.deepEqual(length.entries.at(-1).error, "response_truncated");
	const plain = await episode({ answers: [{ content: "All done." }] });
	assert.match(plain.calls.at(-1)?.[1].summary, /^planner_completed after 1 answers/);
	assert.equal(plain.asked.length, 0);
	const spent = await episode({ answers: [], flags: { "ruar1-max-turns": "2" } });
	assert.deepEqual(spent.calls.at(-1), [
		"finish",
		{ status: "failure", summary: "not done after 2 answers (--ruar1-max-turns)" },
	]);
	assert.equal(spent.requests.length, 2);
	assert.equal(spent.result.terminated, false);
});

test("a prompt past the trigger loses its old pictures and reasoning; one that leaves no room is cut to the last messages", async () => {
	const config = (compaction: Partial<Compaction>) => ({
		...BRIEF,
		config: { ...CONFIG, compaction: { ...COMPACTION, keep_messages: 2, keep_recent_images: 1, ...compaction } },
	});
	const r = await episode({
		answers: [view(), view(), { ...(view() as object), input: 115000 }, view(), act([MOVE])],
		ends: { at: 1, flag: "terminated" },
		brief: config({}),
	});
	const fourth = r.requests[3].messages;
	// Dynamic: the opening keeps its pictures, the last picture message keeps its own, the older ones are placeholders.
	assert.deepEqual(fourth[1], OPENED);
	const pictures = (m: any) =>
		Array.isArray(m.content) ? m.content.filter((p: any) => p.type === "image_url").length : 0;
	const omitted = (m: any) =>
		Array.isArray(m.content) ? m.content.filter((p: any) => p.text === IMAGE_OMITTED).length : 0;
	assert.deepEqual(fourth.slice(2).map(pictures), [0, 0, 0, 0, 0, 0, 0, 0, 2]);
	assert.deepEqual(fourth.slice(2).map(omitted), [0, 0, 2, 0, 0, 2, 0, 0, 0]);
	// The request before it was whole.
	assert.deepEqual(r.requests[2].messages.slice(2).map(pictures), [0, 0, 2, 0, 0, 2]);

	const tight = await episode({
		answers: [view(), view(), { ...(view() as object), input: 125000 }, act([MOVE])],
		ends: { at: 1, flag: "terminated" },
		brief: config({ max_tokens: 130000 }),
	});
	// Below this trigger, but 131072 - (125070 + what was added) < 8192: one forced compaction, and since the
	// placeholders alone leave it past the trigger the history is its opening and its last two messages.
	assert.deepEqual(
		tight.requests[3].messages.map((m: any) => m.role),
		["system", "user", "assistant", "tool", "user"],
	);
	assert.equal(tight.requests[3].messages[2].tool_calls[0].id, "call_2_0");
});

test("a refused call stops the planner, and a later prompt does not start it again", async () => {
	const r = await episode({ answers: [act([MOVE])], refuse: true, prompts: 2 });
	assert.match(r.last ?? "", /already ended|the robot refused/);
	assert.equal(r.requests.length, 1);
});

test("a model that is not served over chat completions is refused by name", async () => {
	const r = await episode({ answers: [], api: "openai-responses" });
	assert.match(r.error ?? "", /ruar1: lab\/rua-r1 is served over openai-responses/);
});

test("--ruar1-openai sends neither top_k nor chat_template_kwargs", async () => {
	const r = await episode({
		answers: [act([MOVE])],
		ends: { at: 1, flag: "terminated" },
		flags: { "ruar1-openai": true },
	});
	assert.equal("top_k" in r.requests[0], false);
	assert.equal("chat_template_kwargs" in r.requests[0], false);
	assert.equal(r.requests[0].top_p, 0.9);
});

test("without --ruar1, or on a server that has none, no episode starts", async () => {
	const off = await episode({ answers: [], flags: { ruar1: false } });
	assert.match(off.last ?? "", /needs a robot that serves RUA-R1's harness/);
	assert.equal(off.requests.length, 0);
	const server = await episode({ answers: [], env: {} });
	assert.match(
		server.stderr.join("\n"),
		/without the opening and the tools of RUA-R1's harness \(--ruar1 asks for them\)/,
	);
	assert.equal(server.requests.length, 0);
});

test("--ruar1 is the env server's argument and what an attached server must serve", () => {
	const pi = (on: boolean) => ({ getFlag: (name: string) => name === "ruar1" && on }) as unknown as ExtensionAPI;
	assert.deepEqual(ruar1Args(pi(true)), ["--ruar1"]);
	assert.deepEqual(ruar1Args(pi(false)), []);
	assert.equal(ruar1Missing(pi(true), { ruar1: true }), false);
	assert.equal(ruar1Missing(pi(false), {}), false);
	assert.match(String(ruar1Missing(pi(true), {})), /--ruar1 asks for them/);
});

test("the base model is read from --model ruar1/<provider>/<id> only", () => {
	assert.equal(ruar1Base(["node", "pi", "--model", "ruar1/lab/rua-r1"]), "lab/rua-r1");
	assert.equal(ruar1Base(["node", "pi", "--model=ruar1/lab/a/b"]), "lab/a/b");
	assert.equal(ruar1Base(["node", "pi", "--model", "prime/lab/x"]), undefined);
});

// ---- the conversation and its compaction, as robots/rl/protocol/conversation.py has them ----

const answer = (turn: number, thought?: string) =>
	assistantMessage(null, thought, [
		{ id: `call_${turn}_0`, type: "function", function: { name: "view_env", arguments: "{}" } },
	]);
const result = (turn: number, pictures = 1) =>
	toolReturnMessage(
		"view_env",
		`call_${turn}_0`,
		"{}",
		Array.from({ length: pictures }, (_, i) => pic(`pic${turn}${i}AA`)),
	);
const history = (turns: number, thought = "because") => [
	openingMessage(BRIEF, OPENING.map(pic)),
	...Array.from({ length: turns }, (_, t) => [answer(t, thought), result(t)]).flat(),
];
const kinds = (messages: Logical[]) => messages.map((m) => m.kind[0]).join("");

test("the wire messages: ids, the text of an empty answer, a result without pictures, inline thinking", () => {
	assert.equal(id("agent0AA").length, 6);
	assert.deepEqual(assistantMessage("  ", " why ", []).wire, [
		{ role: "assistant", content: null, reasoning_content: "why" },
	]);
	assert.deepEqual(toolReturnMessage("segment", "call_0_0", 'a "b" é', []).wire, [
		{ role: "tool", tool_call_id: "call_0_0", content: '["a \\"b\\" é"]' },
	]);
	assert.deepEqual(openingMessage(BRIEF, []).wire[1], {
		role: "user",
		content: `${BRIEF.user}\n\n${BRIEF.initial_observation}`,
	});
	assert.deepEqual(retryMessage("x").wire, [
		{ role: "user", content: "Validation feedback:\nx\n\nFix the errors and try again." },
	]);
	assert.deepEqual(splitInlineThinking("<think> a </think> b ", ""), ["b", "a"]);
	assert.deepEqual(splitInlineThinking("a </think>", undefined), [undefined, "a"]);
	assert.deepEqual(splitInlineThinking(" b ", " r "), ["b", "r"]);
	assert.deepEqual(splitInlineThinking("plain", null), ["plain", undefined]);
});

test("the token estimate: a quarter of the characters as Python serializes them, and Qwen's picture tokens", () => {
	assert.equal(pyDumps([{ a: 1, b: "x", c: [true, null] }]), '[{"a": 1, "b": "x", "c": [true, null]}]');
	assert.equal(imageTokensOf(512, 512), 256);
	assert.equal(imageTokensOf(64, 64), 64);
	assert.equal(imageTokensOf(1024, 768), 768);
	assert.equal(imageTokensOf(0, 5), 1);
	assert.equal(imageTokens(pic("AAAA")), 256);
	// A real PNG header of 256 x 128.
	const head = Buffer.concat([
		Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13]),
		Buffer.from("IHDR"),
		Buffer.from([0, 0, 1, 0, 0, 0, 0, 128]),
		Buffer.alloc(9),
	]);
	assert.equal(imageTokens(pic(head.toString("base64"))), imageTokensOf(256, 128));
	const m = [retryMessage("12345678")];
	assert.equal(estimateTokens(m), Math.ceil(retryText("12345678").length / 4));
	assert.equal(
		estimateTokens(m, TOOLS) - estimateTokens(m),
		Math.ceil((retryText("12345678").length + pyDumps(TOOLS).length) / 4) - estimateTokens(m),
	);
	const called = answer(0, "abcd");
	assert.equal(estimateTokens([called]), Math.ceil((4 + pyDumps(called.wire[0].tool_calls).length) / 4));
	assert.equal(
		estimateTokens([result(0, 2)]),
		Math.ceil(
			result(0, 2)
				.wire.flatMap((w) =>
					typeof w.content === "string"
						? [w.content]
						: (w.content as any[]).flatMap((p) => (p.type === "text" ? [p.text] : [])),
				)
				.join("").length / 4,
		) + 512,
	);
});

test("below the trigger nothing is compacted; past it the old pictures and reasoning go and the opening stays", () => {
	const messages = history(7);
	assert.equal(compact(messages, COMPACTION, TOOLS), undefined);
	assert.equal(compact(messages, COMPACTION, TOOLS, 115000), undefined);
	const out = compact(messages, COMPACTION, TOOLS, 115001) as Logical[];
	assert.equal(out.length, messages.length);
	assert.deepEqual(out[0], messages[0]);
	assert.deepEqual(
		out.map((m) => m.images),
		[2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1],
	);
	assert.deepEqual(
		out.map((m) => (m.kind === "assistant" ? Number("reasoning_content" in m.wire[0]) : "-")),
		["-", 0, "-", 0, "-", 0, "-", 1, "-", 1, "-", 1, "-", 1, "-"],
	);
	assert.deepEqual((out[2].wire[1].content as any[])[2], { type: "text", text: IMAGE_OMITTED });
	assert.equal(out[2].imageTokens, 0);
	// The tool message still names its file.
	assert.deepEqual(out[2].wire[0], messages[2].wire[0]);
	// The input is not changed.
	assert.equal(messages[2].images, 1);
});

test("when dropping pictures is not enough, or frees nothing under force, the history is cut behind the opening", () => {
	const messages = history(7);
	// Still past the trigger after the savings: the last ten messages behind the opening.
	const far = compact(messages, COMPACTION, TOOLS, 500000) as Logical[];
	assert.equal(kinds(far), "oatatatatat");
	assert.deepEqual(far[0], messages[0]);
	assert.equal(far[1].callIds[0], "call_2_0");
	// Nothing to strip and not forced: nothing happens even past the trigger... but the window still applies.
	const bare = history(3, "");
	assert.equal(kinds(compact(bare, { ...COMPACTION, keep_messages: 2 }, TOOLS, 115001) as Logical[]), "oat");
	assert.equal(compact(bare, COMPACTION, TOOLS, 115001), undefined);
	// Forced below the trigger with nothing saved: the window.
	assert.equal(kinds(compact(bare, { ...COMPACTION, keep_messages: 4 }, TOOLS, 10, true) as Logical[]), "oatat");
	// Forced with savings that bring it under the trigger: no cut.
	assert.equal((compact(messages, COMPACTION, TOOLS, 115500, true) as Logical[]).length, messages.length);
});

test("the cut never parts a tool result from its answer and never starts on a retry", () => {
	const m = [
		openingMessage(BRIEF, []),
		answer(0),
		result(0, 0),
		answer(1),
		retryMessage("x"),
		answer(2),
		result(2, 0),
	];
	assert.equal(findSafeCutoff(m, 10), 0);
	assert.equal(findSafeCutoff(m, 0), 0);
	assert.equal(findSafeCutoff(m, 2), 5);
	// One kept: the result's answer comes with it.
	assert.equal(findSafeCutoff(m, 1), 5);
	// Three kept would start on the retry: the answer before it comes too.
	assert.equal(findSafeCutoff(m, 3), 3);
	assert.equal(findSafeCutoff(m, 5), 1);
});
