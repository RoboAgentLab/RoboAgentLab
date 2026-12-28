// eta0/<provider>/<id> as the model of a real pi session over the real LIBERO robot, its env server ./sim-stub.ts's fake
// one and ETA0's checkpoint a fake vLLM server: the conversation the model reads, as ETA0's harness writes it, what the
// robot is asked, and every way an episode ends.

import assert from "node:assert/strict";
import { mkdtempSync, realpathSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import eta0, { ETA0_ENTRY, eta0Base, evicted, parseAction, SYSTEM } from "../src/modes/eta0/index.ts";
import { eta0Args, eta0Missing } from "../src/primitives/eta0.ts";
import { RESULT_ENTRY } from "../src/robot.ts";
import libero from "../src/robots/libero/index.ts";
import { type SessionOptions, within, withSession } from "./helpers/pi-session.ts";
import { f32, fakeEnv, nd } from "./sim-stub.ts";

const id = (view: number) => `view${view}-tick${view * 30}`;
const context = (view: number) => `{"task": "pick up the bowl", "observation_id": "${id(view)}"}`;
const move = (view: number, more: object = {}) =>
	JSON.stringify({
		stage: "move_to",
		observation_id: id(view),
		delta_position_mm: [0, 0, 50],
		delta_rotation_vector_deg: [0, 0, 0],
		gripper_command: "open",
		horizon_ticks: 30,
		...more,
	});
const finish = (view: number) => JSON.stringify({ stage: "finish", observation_id: id(view) });
/** An answer: its content, and optionally its reasoning and why the generation stopped. */
type Answer = string | number | { content: string; reasoning?: string; finish?: string };

/**
 * An episode with `-e robots/libero -e modes/eta0 --eta0 --model eta0/lab/eta0-27b`: each request to the model gets the
 * next of `answers`; the segment number `ends.at` ends the episode with `ends.flag`, and `reject` names the segments
 * (by call, from 1) the env server refuses.
 */
async function episode(o: {
	answers: Answer[];
	ends?: { at: number; flag: "terminated" | "truncated" };
	reject?: Record<number, string>;
	flags?: Record<string, string | boolean>;
	refuse?: boolean;
	prompts?: number;
	env?: Record<string, unknown>;
	api?: string;
	cameras?: string[];
	options?: SessionOptions;
}) {
	const base = realpathSync(mkdtempSync(join(tmpdir(), "eta0-session-")));
	const requests: any[] = [];
	const answers = [...o.answers];
	const server = createServer((req, res) => {
		let body = "";
		req.on("data", (c) => {
			body += c;
		});
		req.on("end", () => {
			requests.push({ ...JSON.parse(body), key: req.headers.authorization });
			const next = answers.shift() ?? finish(0);
			if (typeof next === "number") {
				res.writeHead(next);
				res.end("{}");
				return;
			}
			const answer = typeof next === "string" ? { content: next } : next;
			res.writeHead(200, { "Content-Type": "text/event-stream" });
			const chunk = (delta: object, done: string | null) =>
				`data: ${JSON.stringify({ id: "c", object: "chat.completion.chunk", created: 1, model: "eta0-27b", choices: [{ index: 0, delta, finish_reason: done }] })}\n\n`;
			if (answer.reasoning) res.write(chunk({ role: "assistant", reasoning_content: answer.reasoning }, null));
			res.write(chunk({ content: answer.content }, answer.finish ?? "stop"));
			res.write(
				`data: ${JSON.stringify({ id: "c", object: "chat.completion.chunk", created: 1, model: "eta0-27b", choices: [], usage: { prompt_tokens: 900, completion_tokens: 70, total_tokens: 970 } })}\n\n`,
			);
			res.end("data: [DONE]\n\n");
		});
	});
	await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
	let view = 0;
	let asked = 0;
	const image = nd("uint8", [4, 4, 3], Buffer.alloc(48));
	const obs = { main_images: image, wrist_images: image, states: f32([0, 0, 1, 0, 0, 0, 0.02, -0.02]) };
	const observation = () => ({
		observation_id: id(view),
		context: context(view),
		frames: Object.fromEntries(
			(o.cameras ?? ["external", "wrist_overlay"]).map((c) => [c, `${c.slice(0, 5)}${view}AA`]),
		),
		terminated: false,
		truncated: false,
	});
	const env = await fakeEnv((c) => {
		if (c.method === "env.get_env_meta") return o.env ?? { eta0: true };
		if (c.method === "env.reset") return [obs, {}];
		if (c.method === "env.get_task_language") return "pick up the bowl";
		if (c.method === "env.eta0_observe") return observation();
		if (c.method === "env.eta0_segment") {
			if (o.refuse) throw new Error("the worker died");
			const why = o.reject?.[++asked];
			if (why) return { rejected: why, steps_used: 0, terminated: false, truncated: false, transitions: [] };
			view++;
			const flag = o.ends?.at === view ? o.ends.flag : undefined;
			const done = { terminated: flag === "terminated", truncated: flag === "truncated" };
			return {
				execution: `{"execution": {"termination": "path_complete", "view": ${view}}}`,
				steps_used: 30,
				...done,
				...(flag ? {} : { observation: observation() }),
				transitions: Array.from({ length: 30 }, (_, i) => ({
					action: f32([0, 0, 0, 0, 0, 0, -1]),
					obs,
					reward: 0,
					terminated: done.terminated && i === 29,
					truncated: done.truncated && i === 29,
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
					id: "eta0-27b",
					name: "ETA0",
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
			[libero, lab, (pi) => eta0(pi, "lab/eta0-27b")],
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
					segments: env.calls.filter((c) => c.method === "env.eta0_segment").map((c) => c.kwargs.action),
					observes: env.calls.filter((c) => c.method === "env.eta0_observe").length,
					entries: entries(ETA0_ENTRY),
					result: entries(RESULT_ENTRY).at(-1),
				};
			},
			{
				model: "eta0/lab/eta0-27b",
				// The skill servers' probes answered at once.
				deployment: { services: { vla: env.url, sam3: env.url } },
				...o.options,
				flags: {
					"memory-profile": "off",
					"env-url": env.url,
					eta0: true,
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

const picture = (name: string, view: number) => ({
	type: "image_url",
	image_url: { url: `data:image/png;base64,${name}${view}AA` },
});
const observed = (view: number) => ({
	role: "user",
	content: [
		{ type: "text", text: "External RGB" },
		picture("exter", view),
		{ type: "text", text: "Wrist RGB with measured TCP overlay" },
		picture("wrist", view),
		{ type: "text", text: context(view) },
	],
});
const told = (said: string) => ({ role: "user", content: [{ type: "text", text: said }] });
const executed = (view: number) => told(`{"execution": {"termination": "path_complete", "view": ${view}}}`);

test("an episode: one conversation as ETA0's harness writes it, one segment an answer, finish when the task is done", async () => {
	const r = await episode({
		answers: [{ content: move(0), reasoning: "The soup is ahead." }, `\`\`\`json\n${move(1)}\n\`\`\``],
		ends: { at: 2, flag: "terminated" },
	});
	assert.deepEqual(
		r.calls.map(([name]) => name),
		["eta0_observe", "eta0_segment", "eta0_segment", "finish"],
	);
	assert.deepEqual(r.segments, [JSON.parse(move(0)), JSON.parse(move(1))]);
	assert.equal(r.observes, 1, "a segment's result carries the next observation");
	const [first, second] = r.requests;
	assert.equal(r.requests.length, 2);
	assert.equal(first.key, "Bearer lab-key");
	assert.deepEqual(first.messages, [{ role: "system", content: SYSTEM }, observed(0)]);
	assert.deepEqual(second.messages, [
		{ role: "system", content: SYSTEM },
		observed(0),
		{ role: "assistant", content: move(0), reasoning_content: "The soup is ahead." },
		executed(1),
		observed(1),
	]);
	// ExecutorPolicy's sampling, the seed one up with every answer.
	const { model, stream, messages: _m, key: _k, stream_options: _s, ...sampling } = first;
	assert.deepEqual([model, stream], ["eta0-27b", true]);
	assert.deepEqual(sampling, {
		seed: 1234,
		temperature: 0.8,
		top_p: 0.95,
		presence_penalty: 0,
		max_tokens: 16384,
		top_k: 20,
		repetition_penalty: 1.08,
		chat_template_kwargs: { enable_thinking: true, preserve_thinking: true },
	});
	assert.equal(second.seed, 1235);
	assert.deepEqual(r.calls.at(-1)?.[1], {
		status: "success",
		summary: "the robot reports the task done after 2 answers and 2 segments",
	});
	assert.deepEqual(
		r.entries.map((e) => [e.call, e.action.observation_id, e.reasoning_chars, e.tokens]),
		[
			[1, id(0), 18, { input: 900, output: 70, cached: 0 }],
			[2, id(1), 0, { input: 900, output: 70, cached: 0 }],
		],
	);
	assert.equal(r.result.planner, "eta0");
	assert.equal(r.result.terminated, true);
	assert.match(SYSTEM, /^You control a Franka robot from current external RGB/);
	assert.match(SYSTEM, /Up to 40 motion segments and 120 model calls are available\.$/);
});

test("an answer that is no action is told why and asked again, without a step", async () => {
	const r = await episode({
		answers: [
			"I will move up.",
			move(3),
			{ content: move(0), finish: "length" },
			JSON.stringify({ stage: "finish", observation_id: id(0), note: "done" }),
			"[1, 2]",
			move(0, { horizon_ticks: 99 }),
			move(0),
			finish(1),
		],
		reject: { 1: "horizon_ticks must be an integer from 1 to 60" },
	});
	// Five answers never reach the robot; the sixth does and is refused there; the seventh runs.
	assert.equal(r.segments.length, 2);
	assert.deepEqual(r.segments[1], JSON.parse(move(0)));
	const seventh = r.requests[6].messages;
	assert.deepEqual(
		seventh.slice(2).filter((m: any) => m.role === "user"),
		[
			told("Rejected: Unexpected token 'I', \"I will move up.\" is not valid JSON"),
			told("Rejected: stale or missing observation_id"),
			told("Rejected: incomplete generation"),
			told("Rejected: finish requires exactly stage and observation_id"),
			told("Rejected: one JSON object required"),
			told("Rejected: horizon_ticks must be an integer from 1 to 60"),
		],
	);
	assert.equal(seventh.filter((m: any) => m.content?.[0]?.text === "External RGB").length, 1, "one observation");
	assert.deepEqual(r.calls.at(-1), [
		"finish",
		{ status: "success", summary: "the model ended the attempt after 8 answers and 1 segments" },
	]);
	assert.deepEqual(
		r.entries.map((e) => e.error ?? e.action.stage),
		[
			"Unexpected token 'I', \"I will move up.\" is not valid JSON",
			"stale or missing observation_id",
			"incomplete generation",
			"finish requires exactly stage and observation_id",
			"one JSON object required",
			"move_to",
			"move_to",
			"finish",
		],
	);
	assert.equal(r.result.terminated, false, "the model's finish is a claim: the robot did not report the task done");
});

test("an episode ends undone: cut off, out of answers, out of segments", async () => {
	const cut = await episode({ answers: [move(0)], ends: { at: 1, flag: "truncated" } });
	assert.deepEqual(cut.calls.at(-1), [
		"finish",
		{ status: "failure", summary: "the episode was cut off after 1 answers and 1 segments" },
	]);
	const calls = await episode({ answers: ["no", "no", move(0)], flags: { "eta0-max-calls": "2" } });
	assert.deepEqual(calls.calls.at(-1), [
		"finish",
		{ status: "failure", summary: "not done after 2 answers and 0 segments (--eta0-max-calls)" },
	]);
	assert.equal(calls.requests.length, 2);
	const actions = await episode({ answers: [move(0), move(1), move(2)], flags: { "eta0-max-actions": "2" } });
	assert.deepEqual(actions.calls.at(-1), [
		"finish",
		{ status: "failure", summary: "not done after 2 answers and 2 segments (--eta0-max-actions)" },
	]);
	assert.equal(actions.requests.length, 2);
	for (const flag of ["eta0-max-calls", "eta0-max-actions"])
		await assert.rejects(
			episode({ answers: [], flags: { [flag]: "1.5" } }),
			new RegExp(`--${flag} must be a whole number above 0, not 1.5`),
		);
});

test("the pictures of the last eight observations stay; older ones become a line of text", async () => {
	const r = await episode({
		answers: Array.from({ length: 10 }, (_, i) => move(i)),
		ends: { at: 10, flag: "terminated" },
	});
	const tenth = r.requests[9].messages;
	const shown = tenth.filter((m: any) => m.content?.[0]?.text === "External RGB");
	assert.equal(shown.length, 10);
	const omitted = { type: "text", text: "[Older image omitted; text retained.]" };
	for (const [i, m] of shown.entries())
		assert.deepEqual(
			m.content,
			i < 2
				? [
						{ type: "text", text: "External RGB" },
						omitted,
						{ type: "text", text: "Wrist RGB with measured TCP overlay" },
						omitted,
						{ type: "text", text: context(i) },
					]
				: observed(i).content,
		);
	// The ninth request still had the second observation's pictures.
	assert.deepEqual(r.requests[8].messages.filter((m: any) => m.content?.[0]?.text === "External RGB")[1], observed(1));
	const conversation = [{ role: "system", content: "s" }, observed(0), told("x"), observed(1)];
	assert.deepEqual(evicted(conversation, [1, 3], 1)[3], observed(1));
	assert.equal((evicted(conversation, [1, 3], 1)[1].content as any[])[1].text, omitted.text);
	assert.deepEqual(evicted(conversation, [1, 3], 2), conversation);
});

test("a refused motion stops the planner, and a later prompt does not start it again", async () => {
	const r = await episode({ answers: [move(0), move(0)], refuse: true, prompts: 2 });
	assert.equal(r.requests.length, 1);
	assert.match(r.last ?? "", /^The ETA0 planner already ended this episode\.$/);
	assert.equal(r.calls.filter(([name]) => name === "finish").length, 0);
});

test("a server error is the turn's error, and the next prompt asks the same turn once more with one observation", async () => {
	const r = await episode({ answers: [500, 500, 500, move(0), finish(1)], prompts: 2 });
	const asked = r.requests.at(-2).messages;
	assert.deepEqual(asked, [{ role: "system", content: SYSTEM }, observed(0)]);
	assert.equal(r.segments.length, 1);
});

test("a model that is not served over chat completions is refused by name", async () => {
	const r = await episode({ answers: [], api: "anthropic-messages" });
	assert.match(r.error ?? "", /eta0: lab\/eta0-27b is served over anthropic-messages; an ETA0 model needs vLLM's/);
	assert.equal(r.requests.length, 0);
});

test("without --eta0, or on a server that has none, no episode starts", async () => {
	const off = await episode({ answers: [], flags: { eta0: false } });
	assert.match(off.last ?? "", /an ETA0 model needs a robot that serves its observation and segments/);
	assert.equal(off.requests.length, 0);
	const server = await episode({ answers: [], env: {} });
	assert.match(server.stderr.join("\n"), /runs without the ETA0 observation and segments \(--eta0 asks for them\)/);
	assert.equal(server.requests.length, 0);
	const one = await episode({ answers: [move(0)], cameras: ["external"] });
	assert.match(one.last ?? "", /an observation came without its two pictures; the planner stops\./);
	assert.equal(one.requests.length, 0);
});

test("an action is the answer's whole content as one JSON object, a fence around it left out", () => {
	assert.deepEqual(parseAction(' {"stage": "finish"}\n'), { stage: "finish" });
	assert.deepEqual(parseAction('```json\n{"stage": "finish"}\n```'), { stage: "finish" });
	assert.deepEqual(parseAction('```\n{"a": 1}```'), { a: 1 });
	assert.throws(() => parseAction('Here: {"stage": "finish"}'), /not valid JSON/);
	assert.throws(() => parseAction('{"a": 1} {"b": 2}'), /JSON/);
	for (const other of ["[1]", '"up"', "3", "null"])
		assert.throws(() => parseAction(other), /one JSON object required/);
	assert.throws(() => parseAction("``````"), /list index out of range/);
});

test("the base model is read from --model eta0/<provider>/<id> only", () => {
	assert.equal(eta0Base(["--model", "eta0/lab/eta0-27b"]), "lab/eta0-27b");
	assert.equal(eta0Base(["--model=eta0/lab/eta0-27b"]), "lab/eta0-27b");
	assert.equal(eta0Base(["--model", "spar/lab/spar-9b"]), undefined);
	assert.equal(eta0Base(["--aux-model", "eta0/lab/x"]), undefined);
});

test("only the session's own turns are answered, and a resumed session's call ids go on", async () => {
	let made: any;
	const on: Record<string, (e: unknown, ctx: unknown) => void> = {};
	eta0(
		{
			registerFlag: () => {},
			getFlag: () => undefined,
			getActiveTools: () => ["eta0_observe", "eta0_segment", "finish"],
			registerProvider: (p: unknown) => {
				made = p;
			},
			on: (name: string, fn: (e: unknown, ctx: unknown) => void) => {
				on[name] = fn;
			},
			appendEntry: () => {},
		} as unknown as ExtensionAPI,
		"lab/eta0-27b",
	);
	const earlier = {
		type: "message",
		message: {
			role: "assistant",
			content: [{ type: "toolCall", id: "eta0_7", name: "eta0_observe", arguments: {} }],
		},
	};
	on.session_start(
		{},
		{ modelRegistry: {}, sessionManager: { getSessionId: () => "s", getEntries: () => [earlier] } },
	);
	const turn = (options: object) =>
		made.streamSimple({ api: "eta0", provider: "eta0", id: "x" }, { messages: [] }, options).result();
	for (const options of [{}, { sessionId: "other" }, { sessionId: "s", cacheRetention: "none" }]) {
		const m = await turn(options);
		assert.equal(m.stopReason, "error");
		assert.match(m.errorMessage, /eta0 answers the episode's observations and no other request/);
	}
	const m = await turn({ sessionId: "s" });
	assert.deepEqual(
		m.content.map((c: any) => [c.id, c.name]),
		[["eta0_8", "eta0_observe"]],
	);
	// The result of that call with one picture missing, then another planner's call after it.
	const result = (toolCallId: string, toolName: string, images: number) => ({
		role: "toolResult",
		toolCallId,
		toolName,
		content: Array.from({ length: images }, () => ({ type: "image", data: "AA", mimeType: "image/png" })),
		details: {
			eta0: {
				observation: { observation_id: id(0), context: context(0), cameras: ["external", "wrist_overlay"] },
				steps_used: 0,
				terminated: false,
				truncated: false,
			},
		},
	});
	const said = async (messages: unknown[]) =>
		(await made.streamSimple({ api: "eta0", provider: "eta0", id: "x" }, { messages }, { sessionId: "s" }).result())
			.content[0].text;
	assert.match(
		await said([result("eta0_8", "eta0_observe", 2), result("other", "move_to", 0)]),
		/another planner's calls \(move_to\) ran after eta0_8/,
	);
	on.session_start({}, { modelRegistry: {}, sessionManager: { getSessionId: () => "s", getEntries: () => [] } });
	await turn({ sessionId: "s" });
	assert.match(await said([result("eta0_1", "eta0_observe", 1)]), /an observation came without its two pictures/);
	on.session_start({}, { modelRegistry: {}, sessionManager: { getSessionId: () => "s", getEntries: () => [] } });
	await turn({ sessionId: "s" });
	assert.match(await said([result("eta0_9", "eta0_observe", 2)]), /no result for eta0_1; the planner stops/);
});

test("--eta0 is the env server's argument and what an attached server must serve", () => {
	const pi = (on: boolean) => ({ getFlag: () => on }) as unknown as ExtensionAPI;
	assert.deepEqual(eta0Args(pi(true)), ["--eta0"]);
	assert.deepEqual(eta0Args(pi(false)), []);
	assert.equal(eta0Missing(pi(true), { eta0: true }), false);
	assert.equal(eta0Missing(pi(false), {}), false);
	assert.match(String(eta0Missing(pi(true), {})), /without the ETA0 observation and segments/);
});
