// MotorMind's monitor (`--mm-monitor`, ../src/modes/motormind/monitor.ts): its reply and the stops a measurement
// contradicts; which of an attempt's frames it judges; and, in real pi sessions (pi's loop, the robot base with a toy
// robot, its own MotorMind provider and executor, a base model whose replies the test gives), what a stop, an
// unreadable reply, a failed call and a late reply do to the attempt, what a look costs, and what the run records.
//
// Nothing here waits for time to pass: a held reply is a promise the test settles, and a call that is aborted settles
// by itself, as a model's does.

import assert from "node:assert/strict";
import { mkdtempSync, readdirSync, realpathSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import {
	type Api,
	type AssistantMessage,
	createAssistantMessageEventStream,
	createProvider,
	type Model,
	type SimpleStreamOptions,
	type TranscriptContext,
} from "@earendil-works/pi-ai";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import type { Deployment } from "../src/infra/config.ts";
import { INTRODUCED } from "../src/infra/params.ts";
import {
	type Ask,
	frameOf,
	missionClock,
	type RolePrompt,
	type RoleReply,
	type Subgoal,
} from "../src/modes/motormind/contract.ts";
import { IDENTITY } from "../src/modes/motormind/frames.ts";
import { MOTORMIND_EVENT, type MotorMindHandle } from "../src/modes/motormind/index.ts";
import {
	type Alert,
	contradicted,
	FINDINGS,
	LEVELS,
	type MonitorReply,
	noLooks,
	parseMonitor,
	stopReason,
	watchAttempt,
} from "../src/modes/motormind/monitor.ts";
import { PROMPT_NAMES, promptFile, promptHashes } from "../src/modes/motormind/prompts.ts";
import type { Segment } from "../src/modes/motormind/types.ts";
import apiGate from "../src/planner/api-gate.ts";
import { defineRobot, RESULT_ENTRY } from "../src/robot.ts";
import { mmCaps } from "./helpers/motormind-robot.ts";
import { at, type Session, within, withSession } from "./helpers/pi-session.ts";

type Json = Record<string, any>;

/** A look begins on the next turn of the event loop: after two, it has begun, or none will. */
const twoTurns = async () => {
	for (let i = 0; i < 2; i++) await new Promise((r) => setImmediate(r));
};

const JPEG = Buffer.from([0xff, 0xd8, 0xff, 0xd9]).toString("base64");
const VIEW = {
	width: 768,
	height: 768,
	intrinsic: [
		[927, 0, 384],
		[0, 927, 384],
		[0, 0, 1],
	],
	cam2base: [
		[1, 0, 0, 0],
		[0, 1, 0, 0],
		[0, 0, 1, 1],
		[0, 0, 0, 1],
	],
	marked768: JPEG,
	marked512: JPEG,
	raw512: JPEG,
};
type Seen = { images?: boolean; holding?: boolean | null; commanded?: "open" | "close" | "hold"; z?: number };
/** An observation as `env.mm_observe` returns one at `clock` s: jaws down, open and empty unless `o` says otherwise. */
const raw = (clock: number, o: Seen = {}): Json => ({
	obs_id: clock,
	frame_clock_s: clock,
	pose: {
		position_m: [0.45, 0, o.z ?? 0.2],
		rotation: [
			[1, 0, 0],
			[0, -1, 0],
			[0, 0, -1],
		],
	},
	base_pose: { position_m: [0, 0, 0], rotation: IDENTITY },
	caps: mmCaps(),
	table_z_m: 0,
	gripper: { opening_mm: 78, commanded: o.commanded ?? "open", moving: false },
	grasp: { holding: o.holding ?? null, reason: "" },
	camera_names: ["scene", "side", "wrist"],
	terminated: false,
	truncated: false,
	episode_over: false,
	degraded: {},
	config: {},
	...(o.images === false ? {} : { cameras: { scene: VIEW, side: VIEW, wrist: VIEW }, mosaic_jpeg: JPEG }),
});
const frame = (clock: number, o: Seen = {}) => frameOf({ ...raw(clock, o), raw: raw(clock, o) } as never)!;

const HOLD = { criterion: "the bowl is held", target: "the black bowl" };
const PLACE = { criterion: "the bowl rests on the plate, jaws open", target: "the black bowl" };
const STOP: MonitorReply = { level: "stop", finding: "wrong_direction", because: "it moves away from the bowl" };
const FINE: MonitorReply = { level: "fine", finding: "on_course", because: "it goes to the bowl" };

test("monitor: a reply is a level, a finding of the list and a reason, or it is no reply", () => {
	assert.deepEqual(
		parseMonitor({ level: "Stop", finding: "WRONG_OBJECT", because: " it holds a can ", identity: "" }),
		{
			level: "stop",
			finding: "wrong_object",
			because: "it holds a can",
		},
	);
	assert.deepEqual(parseMonitor({ ...FINE, identity: " it reads 'milk' " }), { ...FINE, identity: "it reads 'milk'" });
	for (const bad of [
		undefined,
		null,
		"stop",
		[STOP],
		{},
		{ ...STOP, level: "halt" },
		{ ...STOP, finding: "bored" },
		{ level: "stop", because: "no finding" },
		{ ...STOP, action: "go back" },
	])
		assert.equal(parseMonitor(bad), undefined, JSON.stringify(bad));
	assert.equal(
		stopReason({ ...STOP, because: "it moves away\n from the bowl." }),
		"the monitor stopped the attempt (wrong direction): it moves away from the bowl",
	);
	assert.equal(stopReason({ ...STOP, because: "" }), "the monitor stopped the attempt (wrong direction)");
});

test("monitor: the prompt asks for the levels, findings and keys the parser takes", () => {
	const asked = promptFile("monitor").text.match(/Return only: (\{.*\})/)?.[1] ?? "";
	const options = (key: string) => asked.match(new RegExp(`"${key}": ((?:"\\w+"(?: \\| )?)+)`))?.[1].match(/\w+/g);
	assert.deepEqual(options("level"), [...LEVELS]);
	assert.deepEqual(options("finding"), [...FINDINGS]);
	const keys = [...asked.matchAll(/"(\w+)": /g)].map((k) => k[1]);
	assert.deepEqual(keys, ["level", "finding", "because", "identity"]);
	assert.notEqual(
		parseMonitor(Object.fromEntries(keys.map((k) => [k, k === "level" ? "fine" : k === "finding" ? "unsure" : ""]))),
		undefined,
	);
	assert.equal(parseMonitor({ level: "fine", finding: "unsure", other: "" }), undefined);
});

test("monitor: a drop on a step that lets go, or after the jaws were told to open, and a wrong object in holding jaws without printing are contradicted by what was measured", () => {
	const closed = frame(1, { commanded: "close", holding: false });
	const holding = frame(1, { commanded: "close", holding: true });
	const dropped: MonitorReply = { level: "stop", finding: "dropped", because: "the bowl lies on the table" };
	const wrong: MonitorReply = { level: "stop", finding: "wrong_object", because: "it took the can" };
	assert.equal(contradicted(dropped, closed, HOLD), undefined);
	assert.equal(contradicted(dropped, closed, PLACE), "this step lets go of what it holds");
	for (const commanded of ["open", "hold"] as const)
		assert.equal(contradicted(dropped, frame(1, { commanded }), HOLD), "the jaws had been told to open");
	assert.equal(contradicted(wrong, holding, HOLD), "the gripper reads holding and no printing was read");
	assert.equal(contradicted({ ...wrong, identity: "it reads 'milk'" }, holding, HOLD), undefined);
	assert.equal(contradicted({ ...wrong, identity: "ORANGE JUICE" }, holding, HOLD), undefined, "quoted bare");
	// Printing is read when `identity` holds it, whatever `because` says of printing.
	for (const because of ["the label says milk", "there is no printed text, but by its shape it is the can"])
		assert.equal(
			contradicted({ ...wrong, because }, holding, HOLD),
			"the gripper reads holding and no printing was read",
		);
	assert.equal(contradicted(wrong, closed, HOLD), undefined);
	assert.equal(contradicted(STOP, holding, PLACE), undefined);
});

// ---------------------------------------------------------------------------
// one attempt's watch

type Call = { prompt: RolePrompt; images: number; signal: AbortSignal; answer: (r: unknown) => void };
/** A watch whose calls the test answers one by one: with a reply's JSON, a failure, or an Error to throw. */
function watched(step: Pick<Subgoal, "criterion" | "target"> = HOLD) {
	const calls = Array.from({ length: 6 }, () => Promise.withResolvers<Call>());
	let made = 0;
	const ask: Ask = (role, prompt, images, o) => {
		assert.equal(role, "monitor");
		const reply = Promise.withResolvers<RoleReply>();
		const answer = (r: unknown) => {
			const usage = { cost_usd: 0, tokens_in: 0, tokens_out: 0, latency_s: 0 };
			if (r instanceof Error) reply.reject(r);
			else if (r && typeof r === "object" && "error_kind" in r)
				reply.resolve({ ok: false, error: "", model: "m", usage, attempts: 1, ...r } as RoleReply);
			else reply.resolve({ ok: true, text: "", json: r, model: "m", usage, attempts: 1 });
		};
		calls[made++].resolve({ prompt, images: images.length, signal: o!.signal!, answer });
		return reply.promise;
	};
	const clock = missionClock();
	const counts = noLooks();
	const alerts: Alert[] = [];
	const watch = watchAttempt({
		ask,
		clock,
		task: "put the bowl on the plate",
		subgoal: { name: "take", subgoal: "Grasp the black bowl", ...step } as Subgoal,
		recent: () => ["[cycle] take: cycle 0: move down"],
		legend: () => "LEGEND",
		acting: () => true,
		counts,
		onAlert: (a) => alerts.push(a),
	});
	return { watch, clock, counts, alerts, made: () => made, call: (n: number) => calls[n].promise };
}
/** The two pictures of the scene camera a prompt lists: the start of the step and the newest. */
const pictures = (text: string) => [...text.matchAll(/- scene \((.*), frame (.*) s\)/g)].map((m) => `${m[1]} ${m[2]}`);

test("monitor: the frame an attempt starts from is compared against and not judged; a later frame with pictures is, one at a time and the newest next", async () => {
	const w = watched();
	w.watch.see(frame(1, { images: false }));
	w.watch.see(frame(2));
	w.watch.see(frame(2));
	w.watch.see(frame(3, { images: false }));
	await twoTurns();
	assert.equal(w.made(), 0, "nothing new to see yet");
	w.watch.see(frame(4));
	const first = await w.call(0);
	assert.deepEqual(pictures(first.prompt.text), ["at the start of the step 2.00", "newest 4.00"]);
	assert.equal(first.images, 6, "three cameras, both frames");
	assert.match(first.prompt.system, /^You monitor/);
	for (const part of ["put the bowl on the plate", "Grasp the black bowl", HOLD.criterion, HOLD.target, "LEGEND"])
		assert.ok(first.prompt.text.includes(part), part);
	assert.match(first.prompt.text, /ITS LAST ACTIONS, AS MEASURED:\n\[cycle\] take: cycle 0: move down\n/);
	assert.match(first.prompt.text, /Tool point at \[/);
	assert.doesNotMatch(first.prompt.text, /\{[a-z_]+\}/, "every slot is filled");
	// While that look is out: frame 5 is replaced by frame 6 before a look at it began, and frame 5 again is old.
	w.watch.see(frame(5));
	w.watch.see(frame(6));
	w.watch.see(frame(5));
	await twoTurns();
	assert.equal(w.made(), 1, "one look at a time");
	first.answer(FINE);
	const second = await w.call(1);
	assert.deepEqual(pictures(second.prompt.text), ["at the start of the step 2.00", "newest 6.00"]);
	second.answer(FINE);
	await twoTurns();
	assert.equal(w.made(), 2, "no frame is judged twice");
	assert.deepEqual(w.counts, { ...noLooks(), looks: 2, fine: 2, superseded: 1 });
	assert.deepEqual([w.watch.alert(), w.alerts, w.clock.cancelled()], [undefined, [], undefined]);
});

test("monitor: only a valid stop cancels; attention, a contradicted stop, an unreadable reply and a failed call are counted and the watch goes on", async () => {
	const w = watched();
	const answers: [unknown, keyof typeof w.counts, Seen?][] = [
		[{ level: "attention", finding: "obstacle", because: "close to the mug" }, "attention"],
		[{ level: "stop", finding: "dropped", because: "the bowl lies on the table" }, "attention"],
		// The jaws were open and empty when the step began: what counts is the frame the look judged.
		[
			{ level: "stop", finding: "wrong_object", because: "it took the can" },
			"attention",
			{ commanded: "close", holding: true },
		],
		[{ level: "halt" }, "invalid"],
		[{ error_kind: "no_json" }, "invalid"],
		[{ error_kind: "timeout" }, "failed"],
	];
	w.watch.see(frame(0));
	const counts = noLooks();
	for (const [i, [answer, counted, seen]] of answers.entries()) {
		w.watch.see(frame(i + 1, seen));
		(await w.call(i)).answer(answer);
		await twoTurns();
		counts.looks++;
		counts[counted]++;
		assert.deepEqual(w.counts, counts, JSON.stringify(answer));
		assert.equal(w.clock.cancelled(), undefined);
	}
	assert.deepEqual(
		w.alerts.map(({ latency_s, ...a }) => a),
		[
			{ level: "attention", finding: "obstacle", because: "close to the mug", frame_clock_s: 1, during_act: true },
			{
				level: "attention",
				finding: "dropped",
				because: "the bowl lies on the table",
				frame_clock_s: 2,
				during_act: true,
				contradicted_by: "the jaws had been told to open",
			},
			{
				level: "attention",
				finding: "wrong_object",
				because: "it took the can",
				frame_clock_s: 3,
				during_act: true,
				contradicted_by: "the gripper reads holding and no printing was read",
			},
		],
	);
	assert.equal(w.watch.alert(), w.alerts[2], "the verifier gets the last alert");

	const s = watched();
	s.watch.see(frame(0));
	s.watch.see(frame(1));
	const look = await s.call(0);
	s.watch.see(frame(2));
	look.answer(STOP);
	await twoTurns();
	assert.deepEqual(s.clock.cancelled(), { by: "monitor", reason: stopReason(STOP) });
	assert.equal(s.made(), 1, "a stop is the last look: the frame that waited is not judged");
	assert.deepEqual(s.counts, { ...noLooks(), looks: 1, stop: 1 });
	assert.equal(s.watch.alert()?.level, "stop");
});

test("monitor: the attempt's end cuts the look off, and what it answers after that cancels nothing; no look begins once the attempt is over, cancelled or aborted by pi, and none rejects", async () => {
	// A frame on which the attempt ends: the look had not begun, so none is paid for.
	const idle = watched();
	idle.watch.see(frame(0));
	idle.watch.see(frame(1));
	await idle.watch.end();
	await twoTurns();
	assert.deepEqual([idle.made(), idle.counts], [0, noLooks()]);

	// A stop that was on its way when the attempt ended.
	const late = watched();
	late.watch.see(frame(0));
	late.watch.see(frame(1));
	const look = await late.call(0);
	late.watch.see(frame(2));
	const ended = late.watch.end();
	assert.equal(look.signal.aborted, true);
	look.answer(STOP);
	await ended;
	assert.deepEqual([late.clock.cancelled(), late.watch.alert(), late.alerts], [undefined, undefined, []]);
	late.watch.see(frame(3));
	await twoTurns();
	assert.deepEqual([late.made(), late.counts], [1, { ...noLooks(), looks: 1, aborted: 1 }]);

	// A watchdog ended the attempt first.
	const other = watched();
	other.watch.see(frame(0));
	other.clock.cancel({ by: "grasp_watchdog", reason: "the grasp was lost" });
	other.watch.see(frame(1));
	await twoTurns();
	assert.equal(other.made(), 0);

	// The mission clock ran out while a look was out: its stop is counted and does not take the attempt over.
	const spent = watched();
	spent.watch.see(frame(0));
	spent.watch.see(frame(1));
	const overdue = await spent.call(0);
	spent.clock.deadline_at = Date.now() - 1;
	overdue.answer(STOP);
	await twoTurns();
	assert.equal(spent.clock.cancelled()?.by, "deadline");
	assert.deepEqual([spent.counts.stop, spent.alerts.length], [1, 1]);

	// pi aborted the call, not the attempt's end: the generator may never be resumed to end the watch.
	const cut = watched();
	cut.watch.see(frame(0));
	cut.watch.see(frame(1));
	const out = await cut.call(0);
	cut.watch.see(frame(2));
	out.answer({ error_kind: "aborted" });
	await twoTurns();
	assert.deepEqual([cut.made(), cut.counts], [1, { ...noLooks(), looks: 1, aborted: 1 }]);

	// A call that throws is a failed look like any other.
	const broken = watched();
	broken.watch.see(frame(0));
	broken.watch.see(frame(1));
	(await broken.call(0)).answer(new Error("no such socket"));
	await twoTurns();
	assert.deepEqual(broken.counts, { ...noLooks(), looks: 1, failed: 1 });
	await broken.watch.end();
});

// ---------------------------------------------------------------------------
// real pi sessions

type RoleOf = "plan" | "replan" | "verify" | "executor" | "locate" | "monitor";
/** The first words of each role's system prompt. */
const ROLES: [string, RoleOf][] = [
	["You plan", "plan"],
	["You replan", "replan"],
	["You judge", "verify"],
	["You choose", "executor"],
	["You describe", "locate"],
	["You monitor", "monitor"],
];
/** One call to the base model: `n` counts the calls of its role, `cost` is what it was billed at its end. */
type Asked = { role: RoleOf; n: number; text: string; images: number; model: string; cost: number };
/** What a call costs, by role; one that was cut off is still billed something. */
const COST = { plan: 0.04, replan: 0.04, verify: 0.03, executor: 0.02, locate: 0.002, monitor: 0.005, cut: 0.001 };

/**
 * The base model `priced/m`, and `priced/eye` beside it: `answer` gives each call's reply (an Error fails it, a string
 * is sent as it is, anything else as JSON) or a promise of one, which keeps the call out until it settles or the call
 * is aborted.
 */
const priced = (answer: (a: Asked) => unknown, asked: Asked[]) => (pi: ExtensionAPI) => {
	const model = (id: string): Model<Api> => ({
		id,
		name: id,
		api: "openai-completions",
		provider: "priced",
		baseUrl: "",
		reasoning: false,
		input: ["text", "image"],
		cost: { input: 1, output: 1, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 128_000,
		maxTokens: 16_384,
	});
	const streamSimple = (m: Model<Api>, context: TranscriptContext, options?: SimpleStreamOptions) => {
		const out = createAssistantMessageEventStream();
		void (async () => {
			const [system, user] = context.messages as { content: string | { type: string; text?: string }[] }[];
			const role = ROLES.find(([words]) => String(system.content).startsWith(words))?.[1] as RoleOf;
			const parts = user.content as { type: string; text?: string }[];
			const a: Asked = {
				role,
				n: asked.filter((x) => x.role === role).length,
				text: parts.map((p) => p.text ?? "").join(""),
				images: parts.filter((p) => p.type === "image").length,
				model: m.id,
				cost: 0,
			};
			asked.push(a);
			const cut = new Promise<"cut">((r) => {
				if (options?.signal?.aborted) r("cut");
				options?.signal?.addEventListener("abort", () => r("cut"), { once: true });
			});
			const value = await Promise.race([cut, answer(a)]);
			const total = value === "cut" ? COST.cut : COST[role];
			a.cost = total;
			const [input, output] = role === "monitor" ? [7, 3] : [100, 10];
			const message: AssistantMessage = {
				role: "assistant",
				content: [{ type: "text", text: typeof value === "string" ? value : JSON.stringify(value) }],
				api: m.api,
				provider: m.provider,
				model: m.id,
				usage: {
					input,
					output,
					cacheRead: 0,
					cacheWrite: 0,
					totalTokens: input + output,
					cost: { input: total, output: 0, cacheRead: 0, cacheWrite: 0, total },
				},
				stopReason: value === "cut" ? "aborted" : value instanceof Error ? "error" : "stop",
				...(value instanceof Error ? { errorMessage: value.message } : {}),
				timestamp: 1,
			};
			if (message.stopReason === "stop") out.push({ type: "done", reason: "stop", message });
			else out.push({ type: "error", reason: message.stopReason as "error" | "aborted", error: message });
			out.end();
		})();
		return out;
	};
	pi.registerProvider(
		createProvider({
			id: "priced",
			name: "priced",
			auth: { apiKey: { name: "priced", resolve: async () => ({ auth: {} }) } },
			models: [model("m"), model("eye")],
			api: { stream: streamSimple, streamSimple },
		}),
	);
};

type Play = {
	answer: (a: Asked) => unknown;
	/** Runs while the robot moves through its `n`-th segment, before the segment's reply. */
	moving?: (n: number) => Promise<unknown> | undefined;
	/** The robot heard a cancel. */
	onCancel?: (reason: string) => void;
	flags: Record<string, string>;
	deployment?: Deployment;
	extensions?: ((pi: ExtensionAPI) => void)[];
};
const ON = { "mm-monitor": "true" };
/** The toy robot: the real robot base with MotorMind mode on callbacks that move the tool exactly as asked. */
const toy = (o: Play) => (pi: ExtensionAPI) => {
	const s = { clock: 0, z: 0.2, moves: 0 };
	pi.events.on(MOTORMIND_EVENT, (h) => {
		const handle = h as MotorMindHandle;
		const cancel = handle.cancel;
		handle.cancel = (reason) => {
			cancel(reason);
			o.onCancel?.(reason);
		};
	});
	defineRobot(pi, {
		name: "toy",
		task: [],
		keepImages: 1,
		start: async () => ["finish"],
		result: () => ({}),
		status: () => ({ step: 0 }),
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
			result: (p: { status: string }) => ({ content: [{ type: "text" as const, text: p.status }], details: p }),
		},
		motormind: {
			observe: async () => raw(s.clock, { z: s.z }),
			runStep: async (seg: Segment, opt) => {
				await o.moving?.(s.moves++);
				s.clock++;
				s.z = seg.goal_position_m?.[2] ?? s.z;
				const obs = raw(s.clock, { z: s.z, images: opt.observe === "full" });
				return {
					outcome: "done",
					abort_reason: "",
					moved_m: seg.distance_m ?? 0,
					along_axis_m: seg.distance_m ?? 0,
					lateral_m: 0,
					turned_rad: 0,
					kind: seg.kind,
					ticks: 1,
					elapsed_s: 0.01,
					frame_clock_s: s.clock,
					pose_after: obs.pose,
					episode_over: false,
					terminated: false,
					observation: obs,
				};
			},
			task: () => "raise the gripper",
		},
	});
};

const MODEL = "motormind/priced/m";
/** One prompt of a session with the toy, and what is left of it. */
async function play(o: Play) {
	const dir = realpathSync(mkdtempSync(join(tmpdir(), "motormind-monitor-")));
	const asked: Asked[] = [];
	try {
		return await withSession(
			dir,
			[priced(o.answer, asked), toy(o), ...(o.extensions ?? [])],
			async ({ session, stderr }) => {
				await within(30_000, session.prompt("Solve the task."), "the prompt");
				const exitCode = process.exitCode;
				await session.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
				const entries = (type: string): Json[] =>
					(session.sessionManager.getEntries() as { customType?: string; data?: any }[]).flatMap((e) =>
						e.customType === type ? [e.data] : [],
					);
				const row = entries(RESULT_ENTRY).at(-1) as Json;
				const k = row?.motormind?.monitor;
				if (k)
					assert.equal(
						k.looks,
						k.fine + k.attention + k.stop + k.invalid + k.failed + k.aborted,
						"each look ends",
					);
				return {
					asked,
					/** The calls of a role. */
					of: (role: RoleOf) => asked.filter((a) => a.role === role),
					turns: session.messages.filter((m) => m.role === "assistant") as AssistantMessage[],
					/** Each mm_act's result, but for one pi cut off. */
					acts: actsOf(session),
					entries,
					row,
					exitCode,
					stderr,
				};
			},
			{
				flags: { mm: "true", ...o.flags },
				argv: ["--model", MODEL],
				deployment: o.deployment,
				model: MODEL,
			},
		);
	} finally {
		rmSync(dir, { recursive: true, force: true });
	}
}
const actsOf = (session: Session): Json[] =>
	session.messages.flatMap((m) =>
		m.role === "toolResult" && m.toolName === "mm_act" && !m.isError
			? [JSON.parse(m.content.map((c) => (c.type === "text" ? c.text : "")).join(""))]
			: [],
	);

const step = (name: string) => ({
	name,
	subgoal: "Move the gripper up",
	criterion: "the gripper is high above the table",
	target: "",
	target_boxes: {},
	clause: 0,
	max_cycles: 8,
});
const planOf = (...names: string[]) => ({
	clauses: ["the gripper is high above the table"],
	rationale: "up",
	subgoals: names.map(step),
});
/** The executor's reply: up by each of `mm`, one action each. */
const up = (mm: number[], done = false) => ({
	assessment: "a",
	done,
	command: mm.length ? { actions: mm.map((d) => ({ type: "move", direction: "up", distance_mm: d })) } : null,
	expect: "e",
	confidence: 0.9,
});
const DONE = up([], true);
const verdict = (status: "done" | "not_done" | "task_done") => ({
	status,
	because: `it is ${status}`,
	evidence: "the pictures",
	identity: "",
	replan: false,
	clauses: [{ index: 0, what: "the gripper is high above the table", met: status === "task_done", evidence: "" }],
});
/** Replies by role, in the order of its calls; a function is called when its call is made. No camera sees a target. */
const script =
	(replies: Partial<Record<RoleOf, unknown[]>>) =>
	(a: Asked): unknown => {
		if (a.role === "locate") return { objects: [], target: "", confusable: [], note: "" };
		const r = replies[a.role]?.[a.n];
		assert.notEqual(r, undefined, `no reply for ${a.role} #${a.n}`);
		return typeof r === "function" ? r(a) : r;
	};
/** `length` looks: the `n`-th gives `reply(n)` when asked, and `answered(n)` settles once the watch has taken it. */
function looksOf(length: number, reply: (n: number) => unknown) {
	const begun = Array.from({ length }, () => Promise.withResolvers<void>());
	return {
		replies: begun.map((b, n) => () => {
			b.resolve();
			return reply(n);
		}),
		begun: (n: number) => begun[n].promise,
		answered: (n: number) => begun[n].promise.then(twoTurns),
	};
}
/** Every call the model billed is in one turn's cost, and in the result's. */
function assertCosts(r: Awaited<ReturnType<typeof play>>) {
	const sum = (costs: number[]) => Number(costs.reduce((a, c) => a + c, 0).toFixed(6));
	const billed = sum(r.asked.map((a) => a.cost));
	assert.equal(sum(r.turns.map((m) => m.usage.cost.total)), billed);
	assert.equal(r.row.motormind.cost_usd, billed);
}

test("monitor: a stop while a 200 mm mm_act runs ends the attempt between two segments; the verifier gets the alert and pictures taken after the stop, the retry the monitor's sentence", async () => {
	const reply = Promise.withResolvers<unknown>();
	const looks = looksOf(1, () => reply.promise);
	const cancelled = Promise.withResolvers<void>();
	const reason = "the monitor stopped the attempt (wrong direction): it moves away from the bowl";
	const heard: string[] = [];
	const r = await play({
		answer: script({
			plan: [planOf("raise")],
			// The retry's one action is its last: it ends on the frame that action left, and pays for no look.
			executor: [up([40]), up([200]), up([40], true)],
			verify: [verdict("not_done"), verdict("task_done"), verdict("task_done")],
			monitor: looks.replies,
		}),
		// The stop comes while the first of the long move's four segments runs.
		moving: async (n) => {
			if (n !== 1) return;
			await looks.begun(0);
			reply.resolve(STOP);
			await cancelled.promise;
		},
		onCancel: (why) => {
			heard.push(why);
			cancelled.resolve();
		},
		flags: ON,
	});
	assert.deepEqual(heard, [reason]);
	const [first, long, retry] = r.acts;
	assert.deepEqual([first.cancelled, retry.cancelled], [undefined, undefined], "only the running attempt is stopped");
	assert.deepEqual(
		long.segments.map((s: Json) => s.outcome),
		["done", "skipped", "skipped", "skipped"],
	);
	assert.deepEqual({ ...long.cancelled, latency_s: 0 }, { reason, at_segment: 1, latency_s: 0 });
	assert.ok(long.cancelled.latency_s >= 0);

	// The look judged the frame the first action left, not the move it stopped.
	const [look] = r.of("monitor");
	assert.deepEqual(pictures(look.text), ["at the start of the step 0.00", "newest 1.00"]);
	assert.match(look.text, /move up 40\.0 mm \(base\) → measured: .*40 mm along/);
	const [alert] = r.entries("motormind_alert");
	assert.equal(typeof alert.latency_s, "number");
	assert.deepEqual(
		{ ...alert, latency_s: 0 },
		{ subgoal: "raise", attempt: 1, ...STOP, frame_clock_s: 1, latency_s: 0, during_act: true },
	);
	const judged = r.of("verify")[0].text;
	assert.match(judged, /LAST MONITOR ALERT: stop\/wrong_direction: it moves away from the bowl\n/);
	assert.match(judged, /- scene \(now, frame 2\.00 s\)/, "one segment ran after the frame that was judged");
	assert.ok(judged.includes(`ending: ${reason}.`), judged);
	assert.match(r.of("verify")[1].text, /LAST MONITOR ALERT: \(none\)/, "an attempt's alert is its own");
	assert.ok(r.of("executor")[2].text.includes(`It ended: ${reason}.`), "the retry's preface");
	assert.deepEqual(
		r.entries("motormind_cycle").map((c) => [c.ending, c.ending_text === reason]),
		[
			["CANCELLED", true],
			["DONE_AFTER_LAST", false],
		],
	);

	assert.equal(r.row.claimed, "success");
	assert.ok(r.row.modules.includes("loop/monitor"));
	assert.deepEqual(r.row.motormind.monitor, { ...noLooks(), looks: 1, stop: 1, stopped_attempts: 1 });
	assert.equal(r.row.motormind.prompts.monitor, promptFile("monitor").sha);
	assertCosts(r);
});

test("monitor: attention, a contradicted stop, an unreadable reply and a failed call let the attempt go on; each call is billed to one turn, whose tokens are the mission's own", async () => {
	const looks = looksOf(
		4,
		(n) =>
			[
				{ level: "attention", finding: "obstacle", because: "close to the mug" },
				"It looks fine to me.",
				new Error("no route to host"),
				{ level: "stop", finding: "dropped", because: "nothing is in the jaws" },
			][n],
	);
	const r = await play({
		answer: script({
			plan: [planOf("raise")],
			// Four moves in one reply: no model is asked between them.
			executor: [up([30, 30, 30, 30]), () => looks.answered(3).then(() => DONE)],
			verify: [verdict("task_done"), verdict("task_done")],
			monitor: looks.replies,
		}),
		// The look at the frame a move left ends while the next move runs, the last one while the executor is asked.
		moving: (n) => (n ? looks.answered(n - 1) : undefined),
		flags: { ...ON, "mm-role-models": "monitor=priced/eye" },
	});
	assert.deepEqual(
		r.acts.map((a) => a.segments[0].outcome),
		["done", "done", "done", "done"],
	);
	assert.deepEqual(
		r.entries("motormind_alert").map((a) => [a.level, a.finding, a.frame_clock_s, a.during_act, a.contradicted_by]),
		[
			["attention", "obstacle", 1, true, undefined],
			["attention", "dropped", 4, false, "the jaws had been told to open"],
		],
	);
	assert.match(r.of("verify")[0].text, /LAST MONITOR ALERT: attention\/dropped: nothing is in the jaws\n/);
	const mm = r.row.motormind;
	assert.deepEqual(mm.monitor, { ...noLooks(), looks: 4, attention: 2, invalid: 1, failed: 1 });
	assert.deepEqual(
		mm.subgoals.map((s: Json) => [s.ending, s.stopped_by_monitor]),
		[["MODEL_DONE", false]],
	);
	assert.deepEqual([mm.by_role.monitor.calls, mm.by_role.monitor.failures_by_kind], [4, { no_json: 1, transport: 1 }]);
	assert.deepEqual([...new Set(r.of("monitor").map((a) => a.model))], ["eye"], "--mm-role-models names its model");
	assert.deepEqual([...new Set(r.asked.filter((a) => a.role !== "monitor").map((a) => a.model))], ["m"]);

	assertCosts(r);
	// The third move's turn asked no model of its own: it reports the look that ended while the second one ran.
	const between = r.turns[3];
	assert.match(JSON.stringify(between.content), /\[motormind\] monitor → mm_act move up 30\.0 mm/);
	assert.deepEqual([between.usage.cost.total, between.usage.input, between.usage.output], [COST.monitor, 0, 0]);
});

test("monitor: a look still out when its attempt ends is cut off and stops neither that attempt nor the next; a stop that comes as an attempt ends by itself did not end it", async () => {
	// The first look is never answered: only the attempt's end settles it.
	const looks = looksOf(2, (n) => (n ? STOP : new Promise(() => {})));
	const r = await play({
		answer: script({
			plan: [planOf("raise", "raise_more")],
			executor: [up([40]), () => looks.begun(0).then(() => DONE), up([30, 30], true)],
			verify: [verdict("done"), verdict("task_done"), verdict("task_done")],
			monitor: looks.replies,
		}),
		// The second step's last action is one segment, and the stop comes while it runs: nothing is left to skip.
		moving: (n) => (n === 2 ? looks.answered(1) : undefined),
		flags: ON,
	});
	assert.deepEqual(
		r.acts.map((a) => [a.segments[0].outcome, a.cancelled]),
		[
			["done", undefined],
			["done", undefined],
			["done", undefined],
		],
	);
	assert.deepEqual(
		r.row.motormind.subgoals.map((s: Json) => [s.name, s.attempt, s.ending, s.stopped_by_monitor]),
		[
			["raise", 1, "MODEL_DONE", false],
			["raise_more", 1, "DONE_AFTER_LAST", false],
		],
	);
	assert.deepEqual(r.row.motormind.monitor, { ...noLooks(), looks: 2, stop: 1, aborted: 1 });
	assert.match(r.of("verify")[0].text, /LAST MONITOR ALERT: \(none\)/);
	assert.match(r.of("verify")[1].text, /LAST MONITOR ALERT: stop\/wrong_direction/, "the verifier still hears of it");
	assertCosts(r);
});

test("monitor: under --max-api-concurrency 1 a look waits for the slot its turn holds and takes it when the robot moves; one still waiting when the attempt ends is let go", async () => {
	const slots = realpathSync(mkdtempSync(join(tmpdir(), "motormind-slots-")));
	try {
		let held: string[] = [];
		const looks = looksOf(1, () => {
			held = readdirSync(slots);
			return FINE;
		});
		const r = await play({
			answer: script({
				plan: [planOf("raise")],
				// Each reply comes after the look at the last frame has asked for a slot, which this turn holds.
				executor: [up([40]), () => twoTurns().then(() => up([40])), () => twoTurns().then(() => DONE)],
				verify: [verdict("task_done"), verdict("task_done")],
				monitor: looks.replies,
			}),
			moving: (n) => (n === 1 ? looks.begun(0) : undefined),
			flags: { ...ON, "max-api-concurrency": "1" },
			deployment: { dirs: { api_slots: slots } },
			extensions: [apiGate],
		});
		assert.equal(r.row.claimed, "success");
		assert.deepEqual(held, ["slot-0"], "the look's own slot, while no turn runs");
		assert.deepEqual(readdirSync(slots), [], "given back");
		assert.equal(r.of("monitor").length, 1);
		assert.deepEqual(r.row.motormind.monitor, { ...noLooks(), looks: 2, fine: 1, aborted: 1 });
		assert.equal(r.row.motormind.by_role.monitor.calls, 1, "a look that got no slot made no call");
		assertCosts(r);
	} finally {
		rmSync(slots, { recursive: true, force: true });
	}
});

test("monitor: on a retry the look is shown that attempt's actions, not the earlier attempt's", async () => {
	const looks = looksOf(1, () => FINE);
	const r = await play({
		answer: script({
			plan: [planOf("raise")],
			// The first attempt's one action is its last, so it pays for no look; the retry's first is looked at.
			executor: [up([40], true), up([30]), () => looks.answered(0).then(() => DONE)],
			verify: [verdict("not_done"), verdict("task_done"), verdict("task_done")],
			monitor: looks.replies,
		}),
		flags: ON,
	});
	assert.equal(r.row.claimed, "success");
	const [look] = r.of("monitor");
	assert.match(look.text, /move up 30\.0 mm/);
	assert.doesNotMatch(look.text, /move up 40\.0 mm/);
});

test("monitor: an alert that lands after its mm_act returned, while the next turn waits for the slot the look holds, was not during an act", async () => {
	const slots = realpathSync(mkdtempSync(join(tmpdir(), "motormind-slots-")));
	try {
		const looks = looksOf(1, () =>
			new Promise((r) => setTimeout(r, 400)).then(() => ({
				level: "attention",
				finding: "obstacle",
				because: "close to the mug",
			})),
		);
		const r = await play({
			answer: script({
				plan: [planOf("raise")],
				// Two moves in one reply: no model is asked between them, so the look takes the slot during the second.
				executor: [up([40, 40]), DONE],
				verify: [verdict("task_done"), verdict("task_done")],
				monitor: looks.replies,
			}),
			moving: (n) => (n === 1 ? looks.begun(0) : undefined),
			flags: { ...ON, "max-api-concurrency": "1" },
			deployment: { dirs: { api_slots: slots } },
			extensions: [apiGate],
		});
		assert.equal(r.row.claimed, "success");
		assert.deepEqual(
			r.entries("motormind_alert").map((a) => [a.level, a.frame_clock_s, a.during_act]),
			[["attention", 1, false]],
		);
	} finally {
		rmSync(slots, { recursive: true, force: true });
	}
});

test("monitor: pi aborting the run cuts the look off; the result counts it and its cost, and no other look begins", async () => {
	const looks = looksOf(1, () => new Promise(() => {}));
	const r = await play({
		answer: script({ plan: [planOf("raise")], executor: [up([40]), up([40, 40])], monitor: looks.replies }),
		flags: ON,
		// The third call is the second move.
		extensions: [
			at("tool_execution_start", 3, async (ctx: ExtensionContext) => {
				await looks.begun(0);
				ctx.abort();
			}),
		],
	});
	assert.deepEqual(r.row.motormind.monitor, { ...noLooks(), looks: 1, aborted: 1 });
	assert.equal(r.of("monitor")[0].cost, COST.cut);
	assert.equal(r.row.motormind.cost_usd, Number(r.asked.reduce((sum, a) => sum + a.cost, 0).toFixed(6)));
	assert.equal(r.entries("motormind_end")[0].calls, r.asked.length);
});

test("monitor: off by default, when the other roles are asked what they were asked before and the result's variant list says that the monitor is off; a monitor that finds nothing changes no other prompt", async () => {
	// The second executor reply leaves a look at the frame of the first move the time it needs.
	const run = (flags: Record<string, string>, looks = looksOf(1, () => FINE)) =>
		play({
			answer: script({
				plan: [planOf("raise")],
				executor: [up([40]), () => (flags["mm-monitor"] ? looks.answered(0) : twoTurns()).then(() => DONE)],
				verify: [verdict("task_done"), verdict("task_done")],
				monitor: looks.replies,
			}),
			flags,
		});
	const [off, on] = [await run({}), await run(ON)];
	const others = (r: typeof on) => r.asked.filter((a) => a.role !== "monitor").map((a) => [a.role, a.text, a.images]);
	assert.deepEqual([off.of("monitor").length, on.of("monitor").length], [0, 1]);
	assert.deepEqual(others(off), others(on));
	assert.deepEqual(Object.keys(off.row.motormind.prompts), [...PROMPT_NAMES]);
	assert.deepEqual(off.row.motormind.prompts, promptHashes());
	assert.deepEqual(on.row.motormind.prompts, { ...promptHashes(), monitor: promptFile("monitor").sha });
	assert.deepEqual(
		[off.row.motormind.monitor, on.row.motormind.monitor],
		[undefined, { ...noLooks(), looks: 1, fine: 1 }],
	);
	assert.deepEqual(
		[off, on].map((r) => r.row.modules.includes("loop/monitor")),
		[false, true],
	);
	// The original runs its monitor: the run without it is the variant, though the flag's default is off.
	assert.deepEqual(off.row.motormind.variant, [{ flag: "mm-monitor", faithful: "true", actual: "false" }]);
	assert.deepEqual(on.row.motormind.variant, []);
	assert.equal(off.row.params_default["mm-monitor"], INTRODUCED["mm-monitor"].default);
	assert.equal(INTRODUCED["mm-monitor"].introduced, "false", "a result from before the flag had no monitor");
});

test("monitor: the module is the flag's, not a look's; a value that is neither true nor false fails closed", async () => {
	// No plan, so no attempt and nothing to watch.
	const none = await play({ answer: script({ plan: ["no", "no", "no"] }), flags: ON });
	assert.equal(none.row.motormind.status, "error");
	assert.deepEqual(none.row.motormind.monitor, noLooks());
	assert.ok(none.row.modules.includes("loop/monitor"));

	// Nor a mission: the monitor's model is not one pi knows, so the run fails closed.
	const unknown = await play({ answer: script({}), flags: { ...ON, "mm-role-models": "monitor=priced/nobody" } });
	assert.deepEqual([unknown.asked, unknown.exitCode, unknown.row.motormind.monitor], [[], 1, noLooks()]);

	const bad = await play({ answer: script({}), flags: { "mm-monitor": "on" } });
	const why = '--mm-monitor must be true or false, not "on"';
	assert.deepEqual([bad.asked, bad.exitCode], [[], 1]);
	assert.ok(bad.stderr.includes(`[motormind] ${why}`), bad.stderr.join("\n"));
	assert.deepEqual(
		bad.turns.map((m) => [m.stopReason, m.errorMessage]),
		[["error", why]],
	);
});
