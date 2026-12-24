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
import spar, {
	begun,
	parseAction,
	SPAR_CLOCK_ENTRY,
	SPAR_ENTRY,
	sparBase,
	stateText,
	systemPrompt,
} from "../src/modes/spar/index.ts";
import {
	blendOf,
	brakeSignal,
	type Forecast,
	noteFields,
	type Prediction,
	settle,
	type Timing,
	type Turn,
	targetOf,
	timingOf,
} from "../src/modes/spar/schedule.ts";
import type { MotionClock } from "../src/primitives/setpoints.ts";
import { RESULT_ENTRY } from "../src/robot.ts";
import libero from "../src/robots/libero/index.ts";
import { type SessionOptions, within, withSession } from "./helpers/pi-session.ts";
import { f32, fakeEnv, nd } from "./sim-stub.ts";

const STATE = { arm: { x: 45, y: -0.04, z: 26.12, roll: -3.14, pitch: 0.021, yaw: 0 }, gripper: { width: 7.8 } };
const STATE_TEXT =
	'{"arm": {"x": 45.0, "y": 0.0, "z": 26.1, "roll": -3.14, "pitch": 0.02, "yaw": 0.0}, "gripper": {"width": 7.8}}';
const START = '```json\n{"arm": {"x":';
const CLOCK: MotionClock = {
	execution_steps: 0,
	idle_steps: 0,
	provisional_steps: 0,
	braking_steps: 0,
	idle_before_ms: 0,
	idle_after_ms: 0,
};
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
	/** On a clock: what the motion reports of the time it was given, and how it ended. */
	clock?: (timing: Timing) => Partial<MotionClock>;
	outcome?: string;
	/** Milliseconds before each answer, and between its beginning and its end. */
	delay?: [number, number];
	/** The characters of an answer that come with its beginning (5). */
	cut?: number;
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
		req.on("end", async () => {
			requests.push({ ...JSON.parse(body), key: req.headers.authorization });
			const answer = answers.shift() ?? " no more";
			if (typeof answer === "number") {
				res.writeHead(answer);
				res.end("{}");
				return;
			}
			await new Promise((r) => setTimeout(r, o.delay?.[0] ?? 0));
			res.writeHead(200, { "Content-Type": "text/event-stream" });
			const chunk = (delta: object, finish: string | null) =>
				`data: ${JSON.stringify({ id: "c", object: "chat.completion.chunk", created: 1, model: "spar-9b", choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
			res.write(chunk({ role: "assistant", content: answer.slice(0, o.cut ?? 5) }, null));
			await new Promise((r) => setTimeout(r, o.delay?.[1] ?? 0));
			res.write(chunk({ content: answer.slice(o.cut ?? 5) }, "stop"));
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
		timed_step_budget: 330,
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
				outcome: flag ? "ended" : (o.outcome ?? "reached"),
				steps_used: steps,
				...(c.kwargs.timing
					? { clock: { ...CLOCK, execution_steps: steps, ...o.clock?.(c.kwargs.timing as any) } }
					: {}),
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
					clocks: entries(SPAR_CLOCK_ENTRY),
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
async function provider(limit = "", entries: unknown[] = [], schedule = "off") {
	let made: any;
	const on: Record<string, (e: unknown, ctx: unknown) => void> = {};
	const asked: unknown[] = [];
	spar(
		{
			registerFlag: () => {},
			getFlag: (name: string) =>
				name === "spar-max-turns" ? limit : name === "spar-schedule" ? schedule : undefined,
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
	for (const bad of ["0", "-1", "2.5", "many"]) await assert.rejects(provider(bad), /must be a whole number above 0/);
	await assert.rejects(provider("", [], "fast"), /--spar-schedule must be one of off, sync, async, not fast/);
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

test("--spar-schedule sync: the arm waits for every answer, and the episode's time is recorded", async () => {
	const r = await episode({
		answers: [rest({ x: 1 }), rest({ x: 2 })],
		flags: { "spar-schedule": "sync" },
		delay: [60, 0],
		clock: (t) => ({ idle_before_ms: t.idle_ms, idle_steps: 2 }),
		ends: { at: 2, flag: "terminated" },
	});
	assert.equal(r.requests.length, 2, "no forecast is asked for");
	const timings = r.moves.map((m) => m.timing as Timing & { budget: number });
	for (const [i, t] of timings.entries()) {
		assert.ok(t.update_ms >= 55 && t.update_ms < 5000, String(t.update_ms));
		assert.deepEqual(t, { idle_ms: t.update_ms, update_ms: t.update_ms, budget: 330 - 3 * i });
	}
	assert.equal(r.moves[0].max_steps, undefined);
	const waited = timings[0].idle_ms + timings[1].idle_ms;
	const [clock] = r.clocks;
	assert.ok(Math.abs(clock.idle_ms - waited) < 1e-6 && Math.abs(clock.episode_ms - waited - 300) < 1e-6);
	assert.deepEqual(
		[r.clocks.length, clock.schedule, clock.turns, clock.execution_steps, clock.idle_steps, clock.early_transitions],
		[1, "sync", 2, 6, 4, 0],
	);
	assert.equal(r.calls.at(-1)?.[1].status, "success");
});

test("--spar-schedule async: the forecast is asked at the expected state, starts the arm, and is not remembered", async () => {
	const r = await episode({
		answers: [rest({ x: 5 }, -3), rest({ x: 4 }), rest({ x: 4.5 }), rest({ x: 3 })],
		flags: { "spar-schedule": "async", "spar-max-turns": "2" },
		delay: [0, 30],
		clock: (t) => ({ idle_before_ms: t.idle_ms }),
		outcome: "early_transition",
	});
	const [first, ahead, second] = r.requests.map((q) => q.messages);
	assert.equal(r.requests.length, 3, "the last answer needs no forecast");
	// The forecast's request: the first turn and its answer, then the state at the target with the same images.
	assert.deepEqual(ahead.slice(0, 2), first.slice(0, 2));
	assert.equal(ahead[2].content, START + rest({ x: 5 }, -3));
	assert.match(ahead[3].content[0].text, /^\{"arm": \{"x": 50\.0, .*"gripper": \{"width": 0\.0\}\}/);
	assert.deepEqual(ahead[3].content.slice(1), first[1].content.slice(1));
	assert.equal(ahead.length, 5);
	assert.match(ahead[4].content, /"x":$/);
	assert.equal(second.length, 5, "the forecast's turn is not in the conversation");
	assert.match(second[3].content[0].text, /^\{"arm": \{"x": 46\.0/);
	// It started the second motion, towards the target it was made for: 50 + 4, seen from 46.
	const t = r.moves[1].timing as Timing;
	assert.equal(t.provisional?.arm.x, 8);
	assert.equal(t.provisional?.steps, Math.ceil(t.update_ms / 50));
	assert.deepEqual(r.entries[0].tokens, { input: 700, output: 60, cached: 0 }, "the answer's own");
	assert.equal(r.entries[0].forecast.text, START + rest({ x: 4 }));
	assert.equal(r.entries[1].forecast, undefined);
	assert.equal(r.clocks[0].early_transitions, 2);
	assert.match(r.calls.at(-1)?.[1].summary, /not done after 2 actions/);
});

test("a forecast that fails or is no action leaves the arm waiting", async () => {
	for (const bad of [400, " 1, and that is all"]) {
		const r = await episode({
			answers: [rest({ x: 5 }), bad, rest({ x: 4 })],
			flags: { "spar-schedule": "async", "spar-max-turns": "2" },
			clock: (t) => ({ idle_before_ms: t.idle_ms }),
		});
		assert.equal(r.requests.length, 3);
		assert.match(r.entries[0].forecast.error, /./);
		const t = r.moves[1].timing as Timing;
		assert.equal(t.provisional, undefined);
		assert.ok(t.idle_ms >= t.update_ms);
	}
});

test("an answer that leaves the forecast brakes the arm from the number on that does", async () => {
	const r = await episode({
		answers: [rest({ x: 5 }), rest({ x: 4 }), rest({ x: 8 }), rest({ x: 1 })],
		flags: { "spar-schedule": "async", "spar-max-turns": "2" },
		delay: [0, 300],
		cut: 12,
		clock: (t) => ({ idle_before_ms: t.idle_ms }),
	});
	const { provisional, update_ms } = r.moves[1].timing as Timing;
	assert.ok(provisional && provisional.steps <= 3 && provisional.braking >= 3, JSON.stringify(provisional));
	assert.equal(provisional.steps + provisional.braking, Math.ceil(update_ms / 50));
});

test("on a clock an episode has 100 answers, and an answer that is no action still took its time", async () => {
	const answers = [...Array.from({ length: 36 }, () => rest({ x: 1 })), " 1, and that is all"];
	const r = await episode({
		answers,
		flags: { "spar-schedule": "sync" },
		clock: (t) => ({ idle_before_ms: t.idle_ms }),
	});
	assert.equal(r.requests.length, 37);
	const all = r.entries.reduce((sum: number, e: { ms: number }) => sum + e.ms, 0);
	assert.ok(Math.abs(r.clocks[0].idle_ms - all) < 1e-6);
	assert.equal(r.clocks[0].turns, 37);
});

test("--spar-max-steps takes the place of the suite's budget", async () => {
	const answers = Array.from({ length: 9 }, () => rest({ x: 1 }));
	const off = await episode({ answers, steps: 60, flags: { "spar-max-steps": "100" } });
	assert.deepEqual(
		off.moves.map((m) => m.max_steps),
		[100, 40],
	);
	const sync = await episode({ answers, steps: 400, flags: { "spar-max-steps": "900", "spar-schedule": "sync" } });
	assert.deepEqual(
		sync.moves.map((m) => (m.timing as { budget: number }).budget),
		[900, 500, 100],
	);
	await assert.rejects(
		episode({ answers: [], flags: { "spar-max-steps": "-5" } }),
		/--spar-max-steps must be a whole number above 0, not -5/,
	);
});

test("--spar-time-scale plays the measured times as a faster server's", async () => {
	const answers = [rest({ x: 5 }), rest({ x: 4 }), rest({ x: 8 }), rest({ x: 1 })];
	const flags = { "spar-schedule": "async", "spar-max-turns": "2", "spar-time-scale": "0.1" };
	const r = await episode({
		answers,
		flags,
		delay: [300, 300],
		cut: 12,
		clock: (t) => ({ idle_before_ms: t.idle_ms }),
	});
	const { provisional, update_ms } = r.moves[1].timing as Timing;
	assert.ok(update_ms >= 59 && update_ms < 200, String(update_ms));
	assert.ok(provisional && provisional.steps === 1 && provisional.braking >= 1, JSON.stringify(provisional));
	assert.equal(r.clocks[0].time_scale, 0.1);
	await assert.rejects(
		episode({ answers: [], flags: { "spar-time-scale": "-1" } }),
		/--spar-time-scale must be a number above 0, not -1/,
	);
});

test("a forecast's tokens count for the turn that asked for it", async () => {
	const p = await provider("", [], "async");
	await p.turn([]);
	const m = await p.turn([seen("spar_1")]);
	assert.deepEqual([p.asked.length, m.usage.input, m.usage.output], [2, 2, 2]);
});

const act = (arm: object, width = 0) => ({ arm: { ...zero, ...arm }, gripper: { width } });
const said2 = (ms: number, arm: object, width = 0, fields: Prediction["fields"] = []): Prediction => ({
	action: act(arm, width),
	ms,
	fields,
});
const turnOf = (update: Prediction, forecast?: Forecast, next?: Prediction): Turn => ({
	state: STATE,
	update,
	forecast,
	next,
	target: targetOf(STATE, update.action as any),
});

test("the expected state wraps the angles, rounds as an observation and opens or closes the gripper fully", () => {
	const t = targetOf(STATE, act({ x: 1.26, y: 0.04, roll: -0.02 }, 0.1));
	assert.deepEqual([t.arm.x, t.arm.y, t.arm.roll, t.gripper.width], [46.3, 0, 3.12, 8]);
	assert.ok(Object.is(t.arm.y, 0));
	assert.equal(targetOf(STATE, act({}, -2)).gripper.width, 0);
	assert.equal(targetOf(STATE, act({})).gripper.width, 7.8);
	assert.equal(targetOf({ ...STATE, arm: { ...STATE.arm, roll: 0 } }, act({ roll: -Math.PI })).arm.roll, 3.14);
});

test("the brake: the first number out of tolerance, and a gripper that goes the other way", () => {
	const f = act({ x: 2, yaw: 0.1 }, -3);
	assert.equal(
		brakeSignal(f, [
			["x", 3, 10],
			["yaw", 0.14, 20],
			["width", -8, 30],
		]),
		Number.POSITIVE_INFINITY,
	);
	assert.equal(
		brakeSignal(f, [
			["x", 3.1, 10],
			["yaw", 0.3, 20],
		]),
		10,
	);
	assert.equal(
		brakeSignal(f, [
			["x", 2, 10],
			["yaw", 0.16, 20],
		]),
		20,
	);
	assert.equal(brakeSignal(f, [["width", 0, 30]]), 30);
	const late = turnOf(said2(320, { x: 5 }, 0, [["x", 5, 120]]), { prediction: said2(100, { x: 2 }), delay_ms: 40 });
	assert.deepEqual(timingOf(late), {
		idle_ms: 40,
		update_ms: 320,
		provisional: { arm: { ...zero, x: 2 }, steps: 3, braking: 4 },
	});
});

test("after an early switch the forecast keeps its own target, over the wrap of an angle too", () => {
	const anchor = { arm: { ...STATE.arm, x: 50, roll: -3.13 }, gripper: { width: 8 } };
	const turn = turnOf(said2(100, {}), { prediction: said2(90, { x: 2, roll: 0.02 }), delay_ms: 0, anchor });
	turn.state = { ...STATE, arm: { ...STATE.arm, x: 49, roll: 3.13 } };
	const arm = timingOf(turn).provisional?.arm;
	assert.equal(arm?.x, 3);
	assert.ok(Math.abs((arm?.roll ?? 9) - (0.02 + 2 * Math.PI - 6.26)) < 1e-9);
});

test("two moves blend when both are long, nearly straight and leave the gripper", () => {
	const at = targetOf(STATE, act({ x: 3 }));
	assert.deepEqual(blendOf(act({ x: 3 }), act({ x: 2, y: 3.4 }), at, 9), {
		target: at.arm,
		arm: { ...zero, x: 2, y: 3.4 },
		ready_ms: 9,
	});
	for (const [a, b] of [
		[act({ x: 3 }), act({ x: 2, y: 3.6 })],
		[act({ x: 1.9 }), act({ x: 3 })],
		[act({ x: 3 }, 1), act({ x: 3 })],
		[act({ x: 3 }), act({ x: 3 }, -1)],
		[act({ x: 3 }), act({ x: 3, yaw: -0.11 })],
	])
		assert.equal(blendOf(a, b, at, 9), undefined);
	assert.equal(timingOf(turnOf(said2(300, { x: 3 }), undefined, said2(200, { x: 3 }))).blend?.ready_ms, 500);
});

test("a request over two seconds stops the simulator: the clock counts it and nothing starts early", () => {
	const slow = turnOf(said2(2100, { x: 3 }), { prediction: said2(100, { x: 3 }), delay_ms: 30 }, said2(100, { x: 3 }));
	const t = timingOf(slow);
	assert.deepEqual(t, { idle_ms: 30, update_ms: 2100 });
	const done = settle(slow, t, { ...CLOCK, idle_before_ms: 30, execution_steps: 1 }, "early_transition", false);
	assert.deepEqual(done, {
		wait_ms: 2130,
		forecast: { prediction: slow.next, delay_ms: 50, anchor: slow.target },
	});
	const before = turnOf(said2(300, { x: 3 }), { prediction: { ms: 2500, fields: [] }, delay_ms: 700 });
	assert.equal(timingOf(before).idle_ms, 300);
	assert.equal(settle(before, timingOf(before), { ...CLOCK, idle_before_ms: 300 }, "reached", false).wait_ms, 1000);
});

test("what is left of the forecast after a motion, and an episode that ends while waiting", () => {
	const turn = turnOf(said2(300, { x: 3 }), { prediction: said2(100, { x: 3 }), delay_ms: 80 }, said2(400, { x: 1 }));
	const timing = timingOf(turn);
	const clock = { ...CLOCK, idle_before_ms: 80, idle_after_ms: 20, execution_steps: 9 };
	assert.deepEqual(settle(turn, timing, clock, "reached", false), {
		wait_ms: 100,
		forecast: { prediction: turn.next, delay_ms: 230 },
	});
	const long = settle(turn, timing, { ...clock, execution_steps: 20 }, "reached", false);
	assert.equal(long.forecast?.delay_ms, 0);
	assert.deepEqual(settle(turn, timing, clock, "ended", true), { wait_ms: 100 });
	assert.deepEqual(settle(turn, timing, { ...clock, idle_before_ms: 50 }, "ended", true), { wait_ms: 50 });
});

test("an answer's numbers are noted when complete, each once", () => {
	const fields: Prediction["fields"] = [];
	noteFields(`${START} 1`, fields, 10);
	assert.deepEqual(fields, []);
	noteFields(`${START} 1.5, "y": -2`, fields, 20);
	noteFields(`${START} 1.5, "y": -2e1, "z": 0}`, fields, 30);
	assert.deepEqual(fields, [
		["x", 1.5, 20],
		["y", -20, 30],
		["z", 0, 30],
	]);
});
