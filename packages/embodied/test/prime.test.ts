// prime/<provider>/<id> as the model of a real pi session over the real LIBERO robot, its env server ./sim-stub.ts's fake
// one and PRIME's checkpoint a fake vLLM server: the conversation the model reads, as PRIME's runtime writes it, what
// the robot is asked, and every way an episode ends.

import assert from "node:assert/strict";
import { mkdtempSync, realpathSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import prime, {
	dropOldestTurn,
	invalidCall,
	OLD_IMAGE,
	PRIME_ENTRY,
	primeBase,
	pruneImages,
	refusal,
	truncationFeedback,
} from "../src/modes/prime/index.ts";
import { primeArgs, primeMissing } from "../src/primitives/prime.ts";
import { RESULT_ENTRY } from "../src/robot.ts";
import libero from "../src/robots/libero/index.ts";
import { type SessionOptions, within, withSession } from "./helpers/pi-session.ts";
import { f32, fakeEnv, nd } from "./sim-stub.ts";

const TOOLS = [
	{ type: "function", function: { name: "python_exec", parameters: { type: "object" } } },
	{ type: "function", function: { name: "finish", parameters: { type: "object" } } },
];
const BRIEF = {
	system: "Complete the task through the provided tools.",
	tools: TOOLS,
	config: {
		max_turns: 60,
		max_tokens: 8192,
		temperature: 0.2,
		thinking_token_budget: 4096,
		extra_body: { chat_template_kwargs: { enable_thinking: true, preserve_thinking: true, reasoning_effort: "low" } },
		image_history_limit: 3,
		history_window_tokens: 224000,
		max_total_tokens: 30000000,
	},
};
const state = (view: number) => `Current permitted observation:\n{"data": {"robot": {"view": ${view}}}}`;
const budget = (turn: number, tokens: unknown) => `Budget snapshot for model turn ${turn}. tokens ${tokens}`;
const done = (n: number) => `{"ok": true, "reason": "completed", "details": {"stdout": "run ${n}"}}`;
/** An answer: text, or the tool calls of one, optionally with reasoning and why the generation stopped. */
type Call = [name: string, args: object];
type Answer = number | { content?: string; reasoning?: string; calls?: Call[]; finish?: string; input?: number };
const py = (code: string, more: Partial<Exclude<Answer, number>> = {}): Answer => ({
	calls: [["python_exec", { code }]],
	...more,
});
const finish = (reason = "done"): Answer => ({ calls: [["finish", { reason }]] });

/**
 * An episode with `-e robots/libero -e modes/prime --prime --model prime/lab/prime-27b`: each request to the model gets
 * the next of `answers`; the program number `ends.at` ends the episode with `ends.flag`.
 */
async function episode(o: {
	answers: Answer[];
	ends?: { at: number; flag: "terminated" | "truncated" };
	shows?: Record<number, string[]>;
	brief?: object;
	flags?: Record<string, string | boolean>;
	refuse?: boolean;
	prompts?: number;
	env?: Record<string, unknown>;
	api?: string;
	cameras?: string[];
	options?: SessionOptions;
}) {
	const base = realpathSync(mkdtempSync(join(tmpdir(), "prime-session-")));
	const requests: any[] = [];
	const answers = [...o.answers];
	const server = createServer((req, res) => {
		let body = "";
		req.on("data", (c) => {
			body += c;
		});
		req.on("end", () => {
			requests.push({ ...JSON.parse(body), key: req.headers.authorization });
			const next = answers.shift() ?? finish();
			if (typeof next === "number") {
				res.writeHead(next);
				res.end("{}");
				return;
			}
			const answer = next;
			res.writeHead(200, { "Content-Type": "text/event-stream" });
			const chunk = (delta: object, done: string | null) =>
				`data: ${JSON.stringify({ id: "c", object: "chat.completion.chunk", created: 1, model: "prime-27b", choices: [{ index: 0, delta, finish_reason: done }] })}\n\n`;
			if (answer.reasoning) res.write(chunk({ role: "assistant", reasoning_content: answer.reasoning }, null));
			const calls = (answer.calls ?? []).map(([name, args], index) => ({
				index,
				id: `call_${requests.length}_${index}`,
				type: "function",
				function: { name, arguments: JSON.stringify(args) },
			}));
			res.write(
				chunk(
					{
						...(answer.content ? { content: answer.content } : {}),
						...(calls.length ? { tool_calls: calls } : {}),
					},
					answer.finish ?? (calls.length ? "tool_calls" : "stop"),
				),
			);
			res.write(
				`data: ${JSON.stringify({ id: "c", object: "chat.completion.chunk", created: 1, model: "prime-27b", choices: [], usage: { prompt_tokens: answer.input ?? 900, completion_tokens: 70, total_tokens: (answer.input ?? 900) + 70 } })}\n\n`,
			);
			res.end("data: [DONE]\n\n");
		});
	});
	await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
	let view = 0;
	const image = nd("uint8", [4, 4, 3], Buffer.alloc(48));
	const obs = { main_images: image, wrist_images: image, states: f32([0, 0, 1, 0, 0, 0, 0.02, -0.02]) };
	const env = await fakeEnv((c) => {
		if (c.method === "env.get_env_meta") return o.env ?? { prime: true };
		if (c.method === "env.reset") return [obs, {}];
		if (c.method === "env.get_task_language") return "pick up the bowl";
		if (c.method === "env.prime_brief") return o.brief ?? BRIEF;
		if (c.method === "env.prime_observe")
			return {
				observation: state(view),
				budget: budget(c.kwargs.turn as number, c.kwargs.total_tokens),
				frames: Object.fromEntries(
					(o.cameras ?? ["agentview", "wrist"]).map((n) => [n, `${n.slice(0, 5)}${view}AA`]),
				),
				terminated: false,
				truncated: false,
			};
		if (c.method === "env.prime_exec") {
			if (o.refuse) throw new Error("the worker died");
			view++;
			const flag = o.ends?.at === view ? o.ends.flag : undefined;
			const ended = { terminated: flag === "terminated", truncated: flag === "truncated" };
			return {
				result: done(view),
				images: o.shows?.[view] ?? [],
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
					id: "prime-27b",
					name: "PRIME",
					reasoning: true,
					input: ["text", "image"],
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
					contextWindow: 262_144,
					maxTokens: 16_384,
				},
			],
		});
	try {
		return await withSession(
			base,
			[libero, lab, (pi) => prime(pi, "lab/prime-27b")],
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
					programs: env.calls.filter((c) => c.method === "env.prime_exec").map((c) => c.kwargs.code),
					observes: env.calls.filter((c) => c.method === "env.prime_observe").map((c) => c.kwargs),
					briefs: env.calls.filter((c) => c.method === "env.prime_brief").length,
					entries: entries(PRIME_ENTRY),
					result: entries(RESULT_ENTRY).at(-1),
				};
			},
			{
				model: "prime/lab/prime-27b",
				// The skill servers' probes answered at once.
				deployment: { services: { vla: env.url, sam3: env.url } },
				...o.options,
				flags: {
					"memory-profile": "off",
					"env-url": env.url,
					prime: true,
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
const observed = (view: number, shown: string[] = []) => ({
	role: "user",
	content: [
		text(state(view)),
		text("Camera: agentview"),
		png(`agent${view}AA`),
		text("Camera: wrist"),
		png(`wrist${view}AA`),
		...shown.flatMap((s) => [text("Tool analysis image:"), png(s)]),
	],
});
const user = (content: string) => ({ role: "user", content });
const wrote = (request: number, code: string, more: object = {}) => ({
	role: "assistant",
	content: "",
	...more,
	tool_calls: [
		{
			id: `call_${request}_0`,
			type: "function",
			function: { name: "python_exec", arguments: JSON.stringify({ code }) },
		},
	],
});
const answered = (request: number, content: string, index = 0) => ({
	role: "tool",
	tool_call_id: `call_${request}_${index}`,
	content,
});
const SYSTEM = { role: "system", content: BRIEF.system };

test("an episode: one conversation as PRIME's runtime writes it, one program an answer, finish when the task is done", async () => {
	const r = await episode({
		answers: [py("move_tcp([0.5, 0, 0.3])", { reasoning: "The bowl is ahead." }), py("close_gripper()")],
		ends: { at: 2, flag: "terminated" },
		shows: { 1: ["plotAA"] },
	});
	assert.deepEqual(
		r.calls.map(([name]) => name),
		["prime_observe", "prime_exec", "prime_observe", "prime_exec", "finish"],
	);
	assert.deepEqual(r.programs, ["move_tcp([0.5, 0, 0.3])", "close_gripper()"]);
	assert.deepEqual(r.observes, [
		{ turn: 1, total_tokens: null },
		{ turn: 2, total_tokens: 970 },
	]);
	assert.equal(r.briefs, 1, "the prompt and settings are asked for once");
	const [first, second] = r.requests;
	assert.equal(r.requests.length, 2);
	assert.equal(first.key, "Bearer lab-key");
	assert.deepEqual(first.messages, [SYSTEM, observed(0), user(budget(1, null))]);
	assert.deepEqual(second.messages, [
		SYSTEM,
		observed(0),
		user(budget(1, null)),
		wrote(1, "move_tcp([0.5, 0, 0.3])", { reasoning_content: "The bowl is ahead." }),
		answered(1, done(1)),
		observed(1, ["plotAA"]),
		user(budget(2, 970)),
	]);
	// The request of PRIME's ChatModel.generate, with the settings the robot reported.
	const { model, stream, messages: _m, key: _k, stream_options: _s, ...rest } = first;
	assert.deepEqual([model, stream], ["prime-27b", true]);
	assert.deepEqual(rest, {
		tools: TOOLS,
		tool_choice: "auto",
		parallel_tool_calls: false,
		temperature: 0.2,
		max_tokens: 8192,
		chat_template_kwargs: { enable_thinking: true, preserve_thinking: true, reasoning_effort: "low" },
		thinking_token_budget: 4096,
	});
	assert.deepEqual(r.calls.at(-1)?.[1], {
		status: "success",
		summary: "the robot reports the task done after 2 answers",
	});
	assert.deepEqual(
		r.entries.map((e) => [e.turn, e.call.name, e.reasoning_chars, e.tokens]),
		[
			[1, "python_exec", 18, { input: 900, output: 70, cached: 0 }],
			[2, "python_exec", 0, { input: 900, output: 70, cached: 0 }],
		],
	);
	assert.equal(r.result.planner, "prime");
	assert.equal(r.result.terminated, true);
});

test("an answer that runs nothing is told so in the runtime's words, and the next turn observes again", async () => {
	const r = await episode({
		answers: [
			{ content: "I will look first." },
			{ reasoning: "thinking only" },
			{ content: "The plan is", finish: "length", calls: [["python_exec", { code: "x" }]] },
			{ calls: [["grasp", { object: "bowl" }]] },
			{ calls: [["python_exec", { code: "x", timeout: 3 }]] },
			{ calls: [["python_exec", {}]] },
			{ calls: [["finish", { reason: " " }]] },
			{
				calls: [
					["python_exec", { code: "a" }],
					["python_exec", { code: "b" }],
				],
			},
			py("wait(1)"),
			finish("the bowl is on the plate"),
		],
	});
	assert.deepEqual(r.programs, ["wait(1)"], "only the ninth answer reaches the robot");
	assert.equal(r.observes.length, 10, "every turn starts with an observation");
	const last = r.requests[9].messages;
	const between = (from: number, to: number) => last.slice(from, to);
	// turn 1: text without a call stays, with the host's sentence
	assert.deepEqual(between(3, 5), [
		{ role: "assistant", content: "I will look first." },
		user(
			"Your previous reply had no tool call. No tools were executed; the environment has not advanced. Return a tool call for the next action, or call finish to end the episode.",
		),
	]);
	// turn 2: thinking alone leaves no answer
	assert.deepEqual(between(7, 8), [
		user(
			"Your previous reply had no final text or tool call. No tools were executed; the environment has not advanced. Return a complete valid tool call for the next action, or call finish if you intend to end the episode.",
		),
	]);
	// turn 3: a cut-off answer keeps its visible text and loses its call
	assert.deepEqual(between(10, 12), [
		{ role: "assistant", content: "The plan is" },
		user(truncationFeedback(3, 8192)),
	]);
	const refused = last.filter((m: any) => m.role === "tool" && m.content.includes("invalid_tool_call"));
	assert.deepEqual(
		refused.map((m: any) => [m.tool_call_id, JSON.parse(m.content).details.error]),
		[
			["call_4_0", "Unknown tool: grasp"],
			["call_5_0", "Invalid arguments: unknown=['timeout'], missing=[]"],
			["call_6_0", "Invalid arguments: unknown=[], missing=['code']"],
			["call_7_0", "reason must be a nonempty string"],
			["call_8_0", "At most one robot-control tool call is allowed per model turn; no calls in this batch executed"],
			["call_8_1", "At most one robot-control tool call is allowed per model turn; no calls in this batch executed"],
		],
	);
	assert.equal(refused[0].content, invalidCall("Unknown tool: grasp"));
	assert.equal(
		invalidCall('a "b"'),
		'{"ok": false, "reason": "invalid_tool_call", "details": {"error": "a \\"b\\""}}',
	);
	assert.deepEqual(r.calls.at(-1), [
		"finish",
		{ status: "success", summary: "the model ended the attempt after 10 answers: the bowl is on the plate" },
	]);
	assert.deepEqual(
		r.entries.map((e) => e.error ?? e.call.name),
		[
			"text_without_tool_call",
			"empty_response",
			"truncated",
			"Unknown tool: grasp",
			"Invalid arguments: unknown=['timeout'], missing=[]",
			"Invalid arguments: unknown=[], missing=['code']",
			"reason must be a nonempty string",
			"At most one robot-control tool call is allowed per model turn; no calls in this batch executed",
			"python_exec",
			"finish",
		],
	);
	assert.equal(r.result.terminated, false, "the model's finish is a claim: the robot did not report the task done");
});

test("of several calls in one answer the first runs and the others are answered as not run", async () => {
	const r = await episode({
		answers: [
			{
				calls: [
					["python_exec", { code: "look()" }],
					["finish", { reason: "x" }],
				],
			},
			finish(),
		],
	});
	assert.deepEqual(r.programs, ["look()"]);
	const tools = r.requests[1].messages.filter((m: any) => m.role === "tool");
	assert.deepEqual(tools, [
		answered(1, invalidCall("Only the first tool call of a reply is executed; this call was not"), 1),
		answered(1, done(1)),
	]);
});

test("an episode ends undone: cut off, out of answers, out of tokens", async () => {
	const cut = await episode({ answers: [py("a")], ends: { at: 1, flag: "truncated" } });
	assert.deepEqual(cut.calls.at(-1), [
		"finish",
		{ status: "failure", summary: "the episode was cut off after 1 answers" },
	]);
	const turns = await episode({ answers: [{ content: "no" }, py("a"), py("b")], flags: { "prime-max-turns": "2" } });
	assert.deepEqual(turns.calls.at(-1), [
		"finish",
		{ status: "failure", summary: "not done after 2 answers (--prime-max-turns)" },
	]);
	assert.equal(turns.requests.length, 2);
	assert.deepEqual(turns.programs, ["a"]);
	const robot = await episode({
		answers: [py("a"), py("b")],
		brief: { ...BRIEF, config: { ...BRIEF.config, max_turns: 1 } },
	});
	assert.equal(robot.requests.length, 1, "without the flag the robot's own limit counts");
	const tokens = await episode({
		answers: [py("a"), py("b")],
		brief: { ...BRIEF, config: { ...BRIEF.config, max_total_tokens: 900 } },
	});
	assert.deepEqual(tokens.calls.at(-1), [
		"finish",
		{ status: "failure", summary: "not done after 1 answers: the token budget of 900 is spent" },
	]);
	await assert.rejects(
		episode({ answers: [], flags: { "prime-max-turns": "1.5" } }),
		/--prime-max-turns must be a whole number above 0, not 1.5/,
	);
});

test("the pictures of the last three observations stay; a prompt at the window drops the oldest turn", async () => {
	const r = await episode({
		answers: [py("p0"), py("p1"), py("p2"), py("p3", { input: 224000 }), py("p4"), py("p5")],
		ends: { at: 6, flag: "terminated" },
	});
	const shown = (request: number) =>
		r.requests[request].messages
			.filter((m: any) => Array.isArray(m.content))
			.map((m: any) => m.content.filter((p: any) => p.type === "image_url").length);
	assert.deepEqual(shown(2), [2, 2, 2]);
	assert.deepEqual(shown(3), [0, 2, 2, 2]);
	assert.deepEqual(r.requests[3].messages[1].content[2], text(OLD_IMAGE));
	// The fourth request's prompt reached the window: the fifth has lost the first answer and its result.
	const fifth = r.requests[4].messages;
	assert.deepEqual(fifth.slice(0, 4), [
		SYSTEM,
		{ ...observed(0), content: observed(0).content.map((p) => (p.type === "image_url" ? text(OLD_IMAGE) : p)) },
		user(budget(1, null)),
		wrote(2, "p1"),
	]);
	assert.equal(r.requests[5].messages[3].tool_calls[0].id, "call_3_0", "and the sixth the second");
	const messages = [
		{ role: "system" },
		{ role: "user" },
		{ role: "assistant", n: 1 },
		{ role: "tool" },
		{ role: "assistant", n: 2 },
	];
	assert.deepEqual(dropOldestTurn(messages), [{ role: "system" }, { role: "user" }, { role: "assistant", n: 2 }]);
	assert.equal(dropOldestTurn(messages.slice(0, 4)).length, 4, "the only answer stays");
	const batches = [observed(0), observed(1)];
	pruneImages(batches, 2);
	assert.deepEqual(batches, [observed(0), observed(1)]);
});

test("a refused program stops the planner, and a later prompt does not start it again", async () => {
	const r = await episode({ answers: [py("a"), py("b")], refuse: true, prompts: 2 });
	assert.equal(r.requests.length, 1);
	assert.match(r.last ?? "", /^The PRIME planner already ended this episode\.$/);
	assert.equal(r.calls.filter(([name]) => name === "finish").length, 0);
});

test("a server error is the turn's error, and the next prompt asks the same turn once more with one observation", async () => {
	const r = await episode({ answers: [500, 500, 500, py("a"), finish()], prompts: 2 });
	assert.deepEqual(r.requests.at(-2).messages, [SYSTEM, observed(0), user(budget(1, null))]);
	assert.deepEqual(r.programs, ["a"]);
});

test("a model that is not served over chat completions is refused by name", async () => {
	const r = await episode({ answers: [], api: "anthropic-messages" });
	assert.match(r.error ?? "", /prime: lab\/prime-27b is served over anthropic-messages; a PRIME model needs vLLM's/);
	assert.equal(r.requests.length, 0);
});

test("without --prime, or on a server that has none, no episode starts", async () => {
	const off = await episode({ answers: [], flags: { prime: false } });
	assert.match(off.last ?? "", /a PRIME model needs a robot that serves its observation and Python tool/);
	assert.equal(off.requests.length, 0);
	const server = await episode({ answers: [], env: {} });
	assert.match(
		server.stderr.join("\n"),
		/runs without the PRIME observation and Python tool \(--prime asks for them\)/,
	);
	assert.equal(server.requests.length, 0);
	const one = await episode({ answers: [py("a")], cameras: [] });
	assert.match(one.last ?? "", /an observation came without its pictures; the planner stops\./);
	assert.equal(one.requests.length, 0);
});

test("a call that is not one of PRIME's two is refused in its runtime's words", () => {
	assert.equal(refusal("python_exec", { code: "x" }), undefined);
	assert.equal(refusal("finish", { reason: "done" }), undefined);
	assert.equal(refusal("python_exec", { code: 3 }), "code must be a Python string of at most 100000 characters");
	assert.equal(
		refusal("python_exec", { code: "x".repeat(100_001) }),
		"code must be a Python string of at most 100000 characters",
	);
	assert.equal(refusal("python_exec", { code: "x".repeat(100_000) }), undefined);
	assert.equal(refusal("finish", { b: 1, a: 2 }), "Invalid arguments: unknown=['a', 'b'], missing=['reason']");
	assert.equal(refusal("wait", { seconds: 1 }), "Unknown tool: wait");
});

test("only the session's own turns are answered, and a resumed session's call ids go on", async () => {
	let made: any;
	const on: Record<string, (e: unknown, ctx: unknown) => void> = {};
	prime(
		{
			registerFlag: () => {},
			getFlag: () => undefined,
			getActiveTools: () => ["prime_observe", "prime_exec", "finish"],
			registerProvider: (p: unknown) => {
				made = p;
			},
			on: (name: string, fn: (e: unknown, ctx: unknown) => void) => {
				on[name] = fn;
			},
			appendEntry: () => {},
		} as unknown as ExtensionAPI,
		"lab/prime-27b",
	);
	const earlier = {
		type: "message",
		message: {
			role: "assistant",
			content: [{ type: "toolCall", id: "prime_7", name: "prime_observe", arguments: {} }],
		},
	};
	const start = (entries: unknown[]) =>
		on.session_start(
			{},
			{ modelRegistry: {}, sessionManager: { getSessionId: () => "s", getEntries: () => entries } },
		);
	start([earlier]);
	const turn = (options: object, messages: unknown[] = []) =>
		made.streamSimple({ api: "prime", provider: "prime", id: "x" }, { messages }, options).result();
	for (const options of [{}, { sessionId: "other" }, { sessionId: "s", cacheRetention: "none" }]) {
		const m = await turn(options);
		assert.equal(m.stopReason, "error");
		assert.match(m.errorMessage, /prime answers the episode's observations and no other request/);
	}
	const m = await turn({ sessionId: "s" });
	assert.deepEqual(
		m.content.map((c: any) => [c.id, c.name, c.arguments]),
		[["prime_8", "prime_observe", { turn: 1, brief: true }]],
	);
	const result = (toolCallId: string, toolName: string, details: object) => ({
		role: "toolResult",
		toolCallId,
		toolName,
		content: [{ type: "image", data: "AA", mimeType: "image/png" }],
		details: { prime: { steps_used: 0, terminated: false, truncated: false, ...details } },
	});
	const seen = { observation: { observation: state(0), budget: "b", cameras: ["agentview"] } };
	const said = async (messages: unknown[]) => (await turn({ sessionId: "s" }, messages)).content[0].text;
	assert.match(
		await said([result("prime_8", "prime_observe", { ...seen, brief: BRIEF }), result("other", "move_to", {})]),
		/another planner's calls \(move_to\) ran after prime_8/,
	);
	start([]);
	await turn({ sessionId: "s" });
	assert.match(
		await said([result("prime_1", "prime_observe", seen)]),
		/the first observation came without PRIME's prompt/,
	);
	start([]);
	await turn({ sessionId: "s" });
	assert.match(await said([result("prime_9", "prime_observe", seen)]), /no result for prime_1; the planner stops/);
});

test("--prime is the env server's argument and what an attached server must serve", () => {
	const pi = (on: boolean) => ({ getFlag: () => on }) as unknown as ExtensionAPI;
	assert.deepEqual(primeArgs(pi(true)), ["--prime"]);
	assert.deepEqual(primeArgs(pi(false)), []);
	assert.equal(primeMissing(pi(true), { prime: true }), false);
	assert.equal(primeMissing(pi(false), {}), false);
	assert.match(String(primeMissing(pi(true), {})), /without the PRIME observation and Python tool/);
});

test("the base model is read from --model prime/<provider>/<id> only", () => {
	assert.equal(primeBase(["--model", "prime/lab/prime-27b"]), "lab/prime-27b");
	assert.equal(primeBase(["--model=prime/lab/prime-27b"]), "lab/prime-27b");
	assert.equal(primeBase(["--model", "eta0/lab/eta0-27b"]), undefined);
	assert.equal(primeBase(["--aux-model", "prime/lab/x"]), undefined);
});
