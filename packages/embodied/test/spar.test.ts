// spar/<provider>/<id> as the model of a real pi session over the real LIBERO robot, its env server ./sim-stub.ts's fake
// one and SPAR's checkpoint a fake vLLM server: the request the model reads, byte for byte as SPAR's own client writes
// it, what the robot is asked, and every way an episode ends.

import assert from "node:assert/strict";
import { mkdtempSync, realpathSync, rmSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import spar, { begun, parseAction, SPAR_ENTRY, sparBase, stateText, systemPrompt } from "../src/modes/spar/index.ts";
import { RESULT_ENTRY } from "../src/robot.ts";
import libero from "../src/robots/libero/index.ts";
import { type SessionOptions, within, withSession } from "./helpers/pi-session.ts";
import { f32, fakeEnv, nd } from "./sim-stub.ts";

const STATE = { arm: { x: 45, y: -0.04, z: 26.12, roll: -3.14, pitch: 0.021, yaw: 0 }, gripper: { width: 7.8 } };
const STATE_TEXT =
	'{"arm": {"x": 45.0, "y": 0.0, "z": 26.1, "roll": -3.14, "pitch": 0.02, "yaw": 0.0}, "gripper": {"width": 7.8}}';
const START = '```json\n{"arm": {"x":';
const zero = { x: 0, y: 0, z: 0, roll: 0, pitch: 0, yaw: 0 };
const block = (arm: object, width = 0) =>
	`\`\`\`json\n${JSON.stringify({ arm: { ...zero, ...arm }, gripper: { width } })}\n\`\`\``;
/** What the server returns for an action: the reply after the beginning the client wrote. */
const rest = (arm: Partial<typeof zero> & { x: number }, width = 0) =>
	` ${JSON.stringify({ arm: { ...zero, ...arm }, gripper: { width } }).slice(12)}\n\`\`\``;

/**
 * An episode with `-e robots/libero -e modes/spar --setpoints --model spar/lab/spar-9b`: each request to the model gets
 * the next of `answers`; `steps` is how many control steps an action takes, and the action number `ends.at` ends the
 * episode with `ends.flag`.
 */
async function episode(o: {
	answers: (string | number)[];
	ends?: { at: number; flag: "terminated" | "truncated" };
	steps?: number;
	budget?: number;
	flags?: Record<string, string>;
	refuse?: boolean;
	prompts?: number;
	env?: Record<string, unknown>;
	api?: string;
	options?: SessionOptions;
}) {
	const base = realpathSync(mkdtempSync(join(tmpdir(), "spar-session-")));
	const requests: any[] = [];
	const answers = [...o.answers];
	const server = createServer((req, res) => {
		let body = "";
		req.on("data", (c) => {
			body += c;
		});
		req.on("end", () => {
			requests.push({ ...JSON.parse(body), key: req.headers.authorization });
			const answer = answers.shift() ?? " no more";
			if (typeof answer === "number") {
				res.writeHead(answer);
				res.end("{}");
				return;
			}
			res.writeHead(200, { "Content-Type": "text/event-stream" });
			const chunk = (delta: object, finish: string | null) =>
				`data: ${JSON.stringify({ id: "c", object: "chat.completion.chunk", created: 1, model: "spar-9b", choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
			res.write(chunk({ role: "assistant", content: answer.slice(0, 5) }, null));
			res.write(chunk({ content: answer.slice(5) }, "stop"));
			res.write(
				`data: ${JSON.stringify({ id: "c", object: "chat.completion.chunk", created: 1, model: "spar-9b", choices: [], usage: { prompt_tokens: 700, completion_tokens: 60, total_tokens: 760 } })}\n\n`,
			);
			res.end("data: [DONE]\n\n");
		});
	});
	await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
	let moves = 0;
	const image = nd("uint8", [4, 4, 3], Buffer.alloc(48));
	const obs = { main_images: image, wrist_images: image, states: f32([0, 0, 1, 0, 0, 0, 0.02, -0.02]) };
	const observation = () => ({
		state: { ...STATE, arm: { ...STATE.arm, x: STATE.arm.x + moves } },
		frames: { agentview: `agent${moves}AA`, wrist: `wrist${moves}AA` },
		environment: "- agentview: a camera",
		instruction: "Pick up $& the right bowl",
		step_budget: o.budget ?? 220,
	});
	const env = await fakeEnv((c) => {
		if (c.method === "env.get_env_meta") return o.env ?? { setpoints: true };
		if (c.method === "env.reset") return [obs, {}];
		if (c.method === "env.get_task_language") return "pick up the left bowl";
		if (c.method === "env.setpoint_state") return observation();
		if (c.method === "env.setpoint_delta") {
			if (o.refuse) throw new Error("the worker died");
			moves++;
			const flag = o.ends?.at === moves ? o.ends.flag : undefined;
			const done = { terminated: flag === "terminated", truncated: flag === "truncated" };
			const steps = o.steps ?? 3;
			return {
				outcome: flag ? "ended" : "reached",
				steps_used: steps,
				...done,
				...(flag ? {} : { observation: observation() }),
				transitions: Array.from({ length: steps }, (_, i) => ({
					action: f32([0, 0, 0, 0, 0, 0, 0]),
					obs,
					reward: 0,
					terminated: done.terminated && i === steps - 1,
					truncated: done.truncated && i === steps - 1,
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
					id: "spar-9b",
					name: "SPAR",
					reasoning: true,
					input: ["text", "image"],
					cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
					contextWindow: 65_536,
					maxTokens: 4096,
				},
			],
		});
	try {
		return await withSession(
			base,
			[libero, lab, (pi) => spar(pi, "lab/spar-9b")],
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
					moves: env.calls.filter((c) => c.method === "env.setpoint_delta").map((c) => c.kwargs),
					entries: entries(SPAR_ENTRY),
					result: entries(RESULT_ENTRY).at(-1),
				};
			},
			{
				model: "spar/lab/spar-9b",
				// The skill servers' probes answered at once.
				deployment: { services: { vla: env.url, sam3: env.url } },
				...o.options,
				flags: {
					"memory-profile": "off",
					"env-url": env.url,
					setpoints: true,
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

test("an episode: one conversation as SPAR's client writes it, one motion an answer, finish when the task is done", async () => {
	const r = await episode({
		answers: [rest({ x: -1.5, z: 2 }, -3), rest({ x: 4 })],
		ends: { at: 2, flag: "terminated" },
	});
	assert.deepEqual(r.calls, [
		["setpoint_state", {}],
		["setpoint_delta", { ...zero, x: -1.5, z: 2, width: -3, max_steps: 100 }],
		["setpoint_delta", { ...zero, x: 4, width: 0, max_steps: 100 }],
		["finish", { status: "success", summary: "the robot reports the task done after 2 actions" }],
	]);
	assert.deepEqual(r.moves[0], { ...zero, x: -1.5, z: 2, width: -3, max_steps: 100, tool_call: true });
	const [first, second] = r.requests;
	const { messages, key, ...sampling } = first;
	assert.deepEqual(sampling, {
		model: "spar-9b",
		stream: true,
		stream_options: { include_usage: true },
		temperature: 0,
		max_tokens: 160,
		chat_template_kwargs: { enable_thinking: false },
		continue_final_message: true,
		add_generation_prompt: false,
		stop: ["```"],
		include_stop_str_in_output: true,
	});
	assert.equal(key, "Bearer lab-key");
	assert.deepEqual(messages, [
		{ role: "system", content: systemPrompt("- agentview: a camera", "Pick up $& the right bowl") },
		{
			role: "user",
			content: [
				{
					type: "text",
					text: `${STATE_TEXT}\n\nThe current camera frames follow. End your response with one json block containing the next action.`,
				},
				{ type: "text", text: "[agentview]" },
				{ type: "image_url", image_url: { url: "data:image/jpeg;base64,agent0AA" } },
				{ type: "text", text: "[wrist]" },
				{ type: "image_url", image_url: { url: "data:image/jpeg;base64,wrist0AA" } },
			],
		},
		{ role: "assistant", content: START },
	]);
	// The second request keeps the first turn whole, with its images, and the model's full answer.
	assert.deepEqual(second.messages.slice(0, 2), messages.slice(0, 2));
	assert.deepEqual(second.messages[2], { role: "assistant", content: START + rest({ x: -1.5, z: 2 }, -3) });
	assert.match(second.messages[3].content[0].text, /^\{"arm": \{"x": 46\.0/);
	assert.equal(second.messages[3].content[4].image_url.url, "data:image/jpeg;base64,wrist1AA");
	assert.deepEqual(second.messages[4], { role: "assistant", content: START });
	assert.equal(second.messages.length, 5);
	assert.deepEqual(
		r.entries.map((e) => [e.turn, e.action, e.tokens]),
		[
			[1, { arm: { ...zero, x: -1.5, z: 2 }, gripper: { width: -3 } }, { input: 700, output: 60, cached: 0 }],
			[2, { arm: { ...zero, x: 4 }, gripper: { width: 0 } }, { input: 700, output: 60, cached: 0 }],
		],
	);
	assert.equal(r.result.planner, "spar");
	assert.equal(r.result.terminated, true);
});

test("an episode ends undone: cut off, out of answers, out of control steps", async () => {
	const answers = Array.from({ length: 9 }, () => rest({ x: 1 }));
	const cut = await episode({ answers, ends: { at: 1, flag: "truncated" } });
	assert.deepEqual(cut.calls.at(-1), [
		"finish",
		{ status: "failure", summary: "the episode was cut off after 1 actions" },
	]);
	const turns = await episode({ answers, flags: { "spar-max-turns": "2" }, prompts: 2 });
	assert.deepEqual(turns.calls.at(-1), [
		"finish",
		{ status: "failure", summary: "not done after 2 actions (--spar-max-turns)" },
	]);
	assert.equal(turns.requests.length, 2);
	assert.equal(turns.last, "The SPAR planner already ended this episode.");
	const steps = await episode({ answers, steps: 60, budget: 150 });
	assert.deepEqual(
		steps.moves.map((m) => m.max_steps),
		[100, 90, 30],
		"the last motions get what is left of the budget",
	);
	assert.deepEqual(steps.calls.at(-1), [
		"finish",
		{ status: "failure", summary: "not done after 180 control steps, the episode's budget" },
	]);
	assert.equal(steps.result.terminated, false);
});

test("an answer that is no action ends the episode, and is kept", async () => {
	const r = await episode({ answers: [" 1, and that is all"] });
	assert.deepEqual(r.calls.at(-1), [
		"finish",
		{ status: "failure", summary: "answer 1 is no action: no fenced json block" },
	]);
	assert.equal(r.moves.length, 0);
	assert.match(r.entries[0].error, /no fenced json block/);
	assert.equal(r.entries[0].text, `${START} 1, and that is all`);
});

test("a refused motion stops the planner, and a later prompt does not start it again", async () => {
	const r = await episode({ answers: [rest({ x: 1 })], refuse: true, prompts: 2 });
	assert.deepEqual(
		r.calls.map(([name]) => name),
		["setpoint_state", "setpoint_delta"],
	);
	assert.equal(r.last, "The SPAR planner already ended this episode.");
	assert.equal(r.requests.length, 1);
});

test("a server error is the turn's error, and the next prompt asks the same turn once more", async () => {
	const r = await episode({ answers: [400, rest({ x: 1 })], prompts: 2, ends: { at: 1, flag: "terminated" } });
	assert.equal(r.requests.length, 2);
	assert.deepEqual(r.requests[1].messages, r.requests[0].messages, "the observation is in the conversation once");
	assert.equal(r.calls.at(-1)?.[1].status, "success");
});

test("a model that is not served over chat completions is refused by name", async () => {
	const r = await episode({ answers: [], api: "openai-responses" });
	assert.match(r.error ?? "", /lab\/spar-9b is served over openai-responses; a SPAR model needs/);
	assert.equal(r.requests.length, 0);
});

test("without --setpoints, or on a server that has none, no episode starts", async () => {
	const server = await episode({ answers: [], env: {} });
	assert.match(server.stderr.join("\n"), /runs without setpoints \(--setpoints asks for them\)/);
	assert.equal(server.requests.length, 0);
	const flag = await episode({ answers: [], flags: { setpoints: "" } });
	assert.equal(flag.requests.length, 0);
	assert.match(flag.last ?? "", /needs a robot that serves setpoints: LIBERO with --setpoints=true/);
	assert.deepEqual(flag.calls, []);
});

/** The provider on its own: `start(entries, flags)` starts a session, `turn(messages, options)` is one request. */
async function provider(limit = "35", entries: unknown[] = []) {
	let made: any;
	const on: Record<string, (e: unknown, ctx: unknown) => void> = {};
	const asked: unknown[] = [];
	spar(
		{
			registerFlag: () => {},
			getFlag: () => limit,
			getActiveTools: () => ["setpoint_state", "setpoint_delta", "finish"],
			registerProvider: (p: unknown) => {
				made = p;
			},
			on: (name: string, fn: (e: unknown, ctx: unknown) => void) => {
				on[name] = fn;
			},
			appendEntry: () => {},
		} as unknown as ExtensionAPI,
		"lab/spar-9b",
	);
	const modelRegistry = {
		find: () => ({ api: "openai-completions" }),
		async *streamSimple(_m: unknown, request: unknown) {
			asked.push(request);
			yield {
				type: "done",
				message: { content: [{ type: "text", text: rest({ x: 1 }) }], usage: { input: 1, output: 1 } },
			};
		},
	};
	on.session_start({}, { modelRegistry, sessionManager: { getSessionId: () => "s", getEntries: () => entries } });
	const turn = async (messages: unknown[], options: object = { sessionId: "s" }) =>
		made.streamSimple({ api: "spar", provider: "spar", id: "x" }, { messages }, options).result();
	return { turn, asked };
}
const seen = (toolCallId: string, toolName = "setpoint_state", images = 2) => ({
	role: "toolResult",
	toolCallId,
	toolName,
	isError: false,
	content: Array.from({ length: images }, () => ({ type: "image", data: "AA", mimeType: "image/jpeg" })),
	details: {
		setpoints: {
			steps_used: 0,
			terminated: false,
			truncated: false,
			observation: {
				state: STATE,
				environment: "",
				instruction: "x",
				step_budget: 220,
				cameras: ["agentview", "wrist"],
			},
		},
	},
});
const said = (m: any) => m.content.map((c: any) => c.text ?? `${c.id} ${c.name}`).join(" ");

test("only the session's own turns are answered", async () => {
	const p = await provider();
	for (const options of [{}, { sessionId: "other" }, { sessionId: "s", cacheRetention: "none" }]) {
		const m = await p.turn([], options);
		assert.equal(m.stopReason, "error");
		assert.match(m.errorMessage, /answers the episode's observations and no other request/);
	}
	assert.equal(said(await p.turn([])), "spar_1 setpoint_state", "none of them took a turn");
});

test("the planner reads its own call's result, and stops where another's follow or its pictures are missing", async () => {
	const ok = await provider();
	await ok.turn([]);
	assert.match(said(await ok.turn([seen("spar_1")])), /spar_2 setpoint_delta$/);
	const moved = await provider();
	await moved.turn([]);
	assert.match(
		said(await moved.turn([seen("spar_1"), seen("other", "move_to")])),
		/another planner's calls \(move_to\) ran after spar_1/,
	);
	const blind = await provider();
	await blind.turn([]);
	assert.match(said(await blind.turn([seen("spar_1", "setpoint_state", 1)])), /without its images/);
	const lost = await provider();
	await lost.turn([]);
	assert.match(said(await lost.turn([seen("spar_9")])), /no result for spar_1/);
	assert.deepEqual(
		[moved, blind, lost].map((p) => p.asked.length),
		[0, 0, 0],
	);
});

test("a session over a file with earlier calls goes on from their ids", async () => {
	const call = { type: "toolCall", id: "spar_7", name: "setpoint_state", arguments: {} };
	const p = await provider("35", [{ type: "message", message: { role: "assistant", content: [call] } }]);
	assert.equal(said(await p.turn([])), "spar_8 setpoint_state");
});

test("--spar-max-turns is a whole number above 0", async () => {
	for (const bad of ["0", "-1", "2.5", "many", ""])
		await assert.rejects(provider(bad), /must be a whole number above 0/);
});

test("the state as Python's json.dumps writes it, and the reply's beginning", () => {
	assert.equal(stateText(STATE), STATE_TEXT);
	assert.equal(begun(STATE), START);
	assert.equal(
		stateText({ arm: { yaw: -0.004, x: -0.04, y: 100.05 } }),
		'{"arm": {"yaw": 0.0, "x": 0.0, "y": 100.0}}',
	);
});

test("the system prompt names the scene and the task, and leaves an empty scene out", () => {
	const text = systemPrompt(" a table \n", " put $& away ");
	assert.match(text, /```json\n<action>\n```\n\n## ENVIRONMENT\n\na table\n\n## TASK\n\nput \$& away$/);
	assert.match(systemPrompt("", "x"), /<action>\n```\n\n## TASK\n\nx$/);
});

test("an action has exactly the state's parts and quantities, each a finite number; the last block counts", () => {
	assert.deepEqual(parseAction(`${block({ x: 1 })}\nno: ${block({ x: 2 })}`, STATE).arm.x, 2);
	const bad: [string, RegExp][] = [
		["x = 1", /no fenced json block/],
		['```json\n{"arm": }\n```', /JSON/],
		['```json\n{"arm": {}}\n```', /parts arm, not arm, gripper/],
		[block({ w: 1 }), /arm has not exactly/],
		['```json\n{"arm": null, "gripper": {"width": 0}}\n```', /arm has not exactly/],
		['```json\n{"arm": 3, "gripper": {"width": 0}}\n```', /arm has not exactly/],
		[block({ x: "1" }), /arm\.x is no finite number/],
		[block({ x: 0 }).replace('"x":0', '"x":1e999'), /arm\.x is no finite number/],
		[block({ x: null }), /arm\.x is no finite number/],
	];
	for (const [text, why] of bad) assert.throws(() => parseAction(text, STATE), why, text);
});

test("the base model is read from --model spar/<provider>/<id> only", () => {
	assert.equal(sparBase(["--model", "spar/lab/spar-9b"]), "lab/spar-9b");
	assert.equal(sparBase(["--model=spar/lab/a/b"]), "lab/a/b");
	assert.equal(sparBase(["--model", "lab/spar-9b"]), undefined);
	assert.equal(sparBase([]), undefined);
});
