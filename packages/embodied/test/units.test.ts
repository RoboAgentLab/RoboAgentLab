import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { validateToolArguments } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { gumi } from "../src/capabilities/gumi/index.ts";
import finetuned from "../src/modes/finetuned/index.ts";
import {
	type CustomUnit,
	compensate,
	finishMove,
	ground,
	latestTurn,
	type Move,
	RT_UNITS,
	STATE_ENTRY,
	UNITS_EVENT,
	type UnitsHandle,
	type UnitsSpec,
	VERIFY_ENTRY,
	VIDEO_REF_ENTRY,
} from "../src/modes/units/index.ts";
import { HELD_EVENT } from "../src/modes/units/types.ts";
import { parseVerdict, renderBrief, validateBrief } from "../src/modes/units/vlm.ts";
import { registerVerifier, verifierState } from "../src/planner/verify.ts";
import { defineRobot, RESULT_ENTRY } from "../src/robot.ts";
import dualFranka from "../src/robots/dual_franka/index.ts";
import franka from "../src/robots/franka/index.ts";
import { deployFlags } from "./helpers/deployment.ts";
import { fakePerception } from "./helpers/fake-perception.ts";
import { withFixtureManifests } from "./helpers/fixture-manifests.ts";

const SAM3 = await fakePerception();

type Handler = (event: any, ctx: any) => unknown;

/** A stub pi that runs handlers in registration order, like pi's runner; `vlm` answers side model calls in order. */
function fakePi(
	flagValues: Record<string, unknown> = {},
	vlm: (string | Error)[] = [],
	branch: any[] = [],
	aborted = false,
) {
	flagValues = deployFlags({ sam3: SAM3, ...flagValues });
	const handlers = new Map<string, Handler[]>();
	const flags: Record<string, unknown> = {};
	const tools = new Map<string, any>();
	let active: string[] = [];
	const emitted = new Map<string, unknown>();
	const listeners = new Map<string, ((data: unknown) => void)[]>();
	/** The provider an extension registered (the finetuned mode's). */
	let provider: any;
	const entries: { customType: string; data: any }[] = [];
	/** The side model calls: the model and the user message. */
	const asked: { model: string; content: any[] }[] = [];
	const pi = {
		on: (name: string, fn: Handler) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, o: { default?: unknown }) => {
			flags[name] = name in flagValues ? flagValues[name] : o.default;
		},
		getFlag: (name: string) => flags[name],
		registerTool: (t: any) => tools.set(t.name, t),
		getAllTools: () => [...tools.values()],
		registerCommand: () => {},
		registerProvider: (p: unknown) => {
			provider = p;
		},
		sendUserMessage: () => {},
		setActiveTools: (names: string[]) => {
			active = names;
		},
		getActiveTools: () => active,
		appendEntry: (customType: string, data: unknown) => {
			entries.push({ customType, data });
			branch.push({ type: "custom", customType, data });
		},
		getThinkingLevel: () => "low",
		events: {
			emit: (channel: string, data: unknown) => {
				emitted.set(channel, data);
				for (const fn of listeners.get(channel) ?? []) fn(data);
			},
			on: (channel: string, fn: (data: unknown) => void) => {
				listeners.set(channel, [...(listeners.get(channel) ?? []), fn]);
				return () => {};
			},
		},
	} as unknown as ExtensionAPI;
	const notes: string[] = [];
	const dir = realpathSync(mkdtempSync(join(tmpdir(), "units-")));
	const ctx = {
		hasUI: true,
		isIdle: () => true,
		cwd: dir,
		ui: {
			notify: (m: string) => notes.push(m),
			setWidget: () => {},
			select: async () => "done",
		},
		shutdown: () => {},
		signal: aborted ? AbortSignal.abort() : undefined,
		sessionManager: {
			getBranch: () => branch,
			getEntries: () => branch,
			getSessionDir: () => dir,
			getSessionFile: () => join(dir, "session.jsonl"),
			getSessionId: () => "session",
		},
		model: { provider: "relay", id: "planner" },
		modelRegistry: {
			find: (provider: string, id: string) => ({ provider, id }),
			streamSimple: (model: { provider: string; id: string }, context: { messages: { content: any[] }[] }) => ({
				result: async () => {
					asked.push({ model: `${model.provider}/${model.id}`, content: context.messages[0].content });
					const reply = vlm.shift() ?? "";
					if (reply instanceof Error) return { stopReason: "error", errorMessage: reply.message, content: [] };
					return { stopReason: "stop", content: [{ type: "text", text: reply }] };
				},
			}),
		},
	};
	async function emit(name: string, event: Record<string, unknown> = {}) {
		let result: any;
		for (const fn of handlers.get(name) ?? []) {
			const r: any = await fn({ type: name, ...event }, ctx);
			if (r !== undefined) result = r;
		}
		return result;
	}
	const run = async (name: string, params: unknown) =>
		(await tools.get(name).execute("id", params, undefined, undefined, ctx)) as any;
	/** A flag given on the command line: pi parses flags after the extensions load. */
	const setFlag = (name: string, value: unknown) => {
		flags[name] = value;
	};
	return {
		pi,
		emit,
		run,
		tools,
		notes,
		emitted,
		entries,
		asked,
		branch,
		setFlag,
		ctx,
		provider: () => provider,
		active: () => active,
	};
}

const VECTORS: UnitsSpec["vectors"] = {
	MV_FWD: [1, 0, 0],
	MV_BACK: [-1, 0, 0],
	MV_LEFT: [0, -1, 0],
	MV_RIGHT: [0, 1, 0],
	MV_UP: [0, 0, 1],
	MV_DOWN: [0, 0, -1],
};

/** A toy arm: `apply` integrates the moves (or not, when blocked); `onClose` decides the closed width. */
async function toyRobot(
	flags: Record<string, unknown>,
	o: {
		vlm?: (string | Error)[];
		branch?: any[];
		yaw?: number;
		onClose?: () => number;
		blocked?: boolean;
		prompt?: string;
		instruction?: string;
		maxYaw?: number;
		rt?: UnitsSpec["rt"];
		maxMove?: number;
		chains?: boolean;
		arms?: UnitsSpec["arms"];
		viewSelect?: boolean;
		/** The robot refuses the verifier's retreat (e.g. an episode that already ended). */
		refuseRetreat?: boolean;
		/** Every result reports the robot's success signal (terminated), as LIBERO does once solved. */
		latched?: boolean;
		reset?: () => Promise<Record<string, unknown>>;
		/** UnitsSpec.wrist (default: omitted, a wrist view). */
		wrist?: UnitsSpec["wrist"];
		/** UnitsSpec.gripper (default: omitted, a gripper). */
		gripper?: UnitsSpec["gripper"];
		/** Called by the robot's `start` (a configuration learnt from the server). */
		onStart?: () => void;
		/** The run was aborted (ctx.signal). */
		aborted?: boolean;
		/** UnitsSpec.point. */
		point?: UnitsSpec["point"];
		/** The robot has a motion tool of its own (`move_to`) beside `act`. */
		ownMove?: boolean;
		/** The robot's own Molmo tool is named `point`, as most robots name it (then give no units `point`). */
		molmoPoint?: boolean;
		/** The toy's manifest in ./fixtures/manifests/ (default: none). */
		manifest?: string;
	} = {},
) {
	// The Show-Harness step rules: fixed 2 cm steps unless a test turns variable_step on.
	const f = fakePi(
		{ units: true, "units-plugins": "recovery,auto_release,proprioception,plan,mem_text", ...flags },
		o.vlm,
		o.branch,
		o.aborted,
	);
	const moves: Move[] = [];
	const pos = [0.5, 0, 0.2];
	let width = 0.08;
	const spec: UnitsSpec = {
		vectors: VECTORS,
		stepM: 0.02,
		...(o.yaw ? { yawStepRad: o.yaw } : {}),
		...(o.maxYaw !== undefined ? { maxYawRad: () => o.maxYaw as number } : {}),
		...(o.rt ? { rt: o.rt } : {}),
		...(o.maxMove !== undefined ? { maxMoveM: () => o.maxMove as number } : {}),
		...(o.chains !== undefined ? { chains: () => o.chains as boolean } : {}),
		...(o.arms ? { arms: o.arms } : {}),
		...(o.viewSelect !== undefined ? { viewSelect: () => o.viewSelect as boolean } : {}),
		...(o.wrist !== undefined ? { wrist: o.wrist } : {}),
		...(o.gripper !== undefined ? { gripper: o.gripper } : {}),
		...(o.point ? { point: o.point } : {}),
		apply: async (move) => {
			if (move.retreat && o.refuseRetreat)
				return { content: [{ type: "text", text: "Episode already ended." }], details: { terminated: true } };
			moves.push(move);
			if (!o.blocked) for (let i = 0; i < 3; i++) pos[i] += move.delta[i];
			if (move.gripper === "open") width = 0.08;
			if (move.gripper === "close") width = o.onClose?.() ?? 0.03;
			return {
				content: [
					{ type: "text", text: "obs" },
					{ type: "image", data: `m${moves.length}`, mimeType: "image/png" },
				],
				details: o.latched ? { terminated: true } : {},
			};
		},
		state: async () => ({ eef_xyz: [...pos], gripper_width: width, table_z: 0 }),
		instruction: () => o.instruction ?? "put the cube in the bowl",
		emptyWidthM: 0.005,
	};
	const robot = (o.manifest ? withFixtureManifests(defineRobot) : defineRobot)(f.pi, {
		name: "toy",
		...(o.manifest ? { manifest: o.manifest } : {}),
		task: [],
		keepImages: 2,
		start: async () => {
			o.onStart?.();
			return [...(o.molmoPoint ? ["point"] : []), "move_to", "segment", "finish"];
		},
		...(o.prompt ? { prompt: () => o.prompt } : {}),
		...(o.reset ? { operator: { step: () => 0, reset: o.reset } } : {}),
		result: () => ({}),
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
			result: (p) => ({ content: [{ type: "text", text: p.status }], details: p }),
		},
		units: spec,
	});
	if (o.ownMove)
		robot.tool("move_to", "move", Type.Object({}), async () => ({
			content: [{ type: "text" as const, text: "moved" }],
			details: {},
		}));
	if (o.molmoPoint)
		robot.tool("point", "Molmo points at what a phrase names.", Type.Object({}), async () => ({
			content: [{ type: "text" as const, text: "pointed" }],
			details: {},
		}));
	await f.emit("session_start");
	const setWidth = (w: number) => {
		width = w;
	};
	return { ...f, moves, pos, setWidth };
}

const head = (r: any) => r.content[0].text as string;

test("units ground into base-frame moves; rotation only with a yaw step", () => {
	assert.deepEqual(ground({ vectors: VECTORS, stepM: 0.02 }, "MV_LEFT"), {
		delta: [0, -0.02, 0],
		yaw: 0,
		gripper: null,
	});
	assert.deepEqual(ground({ vectors: VECTORS, stepM: 0.02 }, "GRASP")?.gripper, "close");
	assert.deepEqual(ground({ vectors: VECTORS, stepM: 0.02 }, "RELEASE")?.gripper, "open");
	assert.deepEqual(ground({ vectors: VECTORS, stepM: 0.02 }, "STOP"), { delta: [0, 0, 0], yaw: 0, gripper: null });
	assert.equal(ground({ vectors: VECTORS, stepM: 0.02, yawStepRad: 0.15 }, "ROTATE_CCW")?.yaw, -0.15);
	assert.throws(() => ground({ vectors: VECTORS, stepM: 0.02 }, "ROTATE_CW"), /no yaw/);
	assert.equal(ground({ vectors: VECTORS, stepM: 0.02 }, "DONE"), undefined);
});

test("--units hides the robot's tools and swaps in the units prompt", async () => {
	const f = await toyRobot({});
	assert.deepEqual(f.active(), ["act", "plan", "finish"]);
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.match(prompt, /TASK: put the cube in the bowl/);
	assert.doesNotMatch(prompt, /ROTATE_CW/, "no rotation units without a yaw step");
	assert.doesNotMatch(prompt, /\[\/?\w+\]/, "no section markers left");
	const schema = JSON.stringify(f.tools.get("act").parameters);
	assert.doesNotMatch(schema, /ROTATE/);
	const withYaw = await toyRobot({ "units-plugins": "rotation" }, { yaw: 0.15 });
	assert.match(JSON.stringify(withYaw.tools.get("act").parameters), /ROTATE_CW/);
	assert.match(
		(await withYaw.emit("before_agent_start")).systemPrompt,
		/ROTATE_CW, ROTATE_CCW: turn the gripper about 9 degrees/,
	);
	assert.match(
		JSON.stringify((await toyRobot({ "units-plugins": "" }, { yaw: 0.15 })).tools.get("act").parameters),
		/ROTATE/,
		"a yaw step is enough for ROTATE_*",
	);
	const off = await toyRobot({ units: "false" });
	assert.deepEqual(off.active(), ["move_to", "segment", "finish"]);
	const both = await toyRobot({ units: "both" }, { prompt: "ROBOT PROMPT" });
	assert.deepEqual(both.active(), ["move_to", "segment", "finish", "act", "plan"]);
	const bothPrompt = (await both.emit("before_agent_start")).systemPrompt as string;
	assert.match(bothPrompt, /^ROBOT PROMPT\n\n# Action units\n/);
	assert.doesNotMatch(bothPrompt, /one `act` call per reply/);
});

test("act repeats a unit n times and reports proprioception", async () => {
	const f = await toyRobot({});
	const r = await f.run("act", { unit: "MV_LEFT", n: 3 });
	assert.equal(f.moves.length, 3);
	assert.deepEqual(f.moves[0], { delta: [0, -0.02, 0], yaw: 0, gripper: null, continuous: true });
	assert.deepEqual(
		f.moves.map((m) => m.continuous),
		[true, true, undefined],
		"continuous while the same MV_* unit runs next in this call",
	);
	assert.match(head(r), /^units: MV_LEFT x3\n/);
	assert.match(head(r), /20\.0 cm above the table; width 8\.0 cm, commanded OPEN/);
	assert.match(head(r), /Recent moves, newest first: MV_LEFT, MV_LEFT, MV_LEFT/);
	assert.equal(r.content[1].text, "obs", "the robot's observation follows the units block");
	const done = await f.run("act", { unit: "DONE" });
	assert.match(done.content[0].text, /call `finish`/);
	assert.equal(f.moves.length, 3, "DONE does not move");
});

test("a blocked move stops the repeat and says so", async () => {
	const f = await toyRobot({}, { blocked: true });
	const r = await f.run("act", { unit: "MV_DOWN", n: 4 });
	assert.equal(f.moves.length, 1);
	assert.match(head(r), /x1 of 4 \(stopped early\)/);
	assert.match(
		head(r),
		/Last MV_DOWN lowered 0\.0 of 2\.0 cm -> downward motion stalled; check for contact or a workspace limit before moving again/,
	);
});

test("recovery reopens a GRASP that closed on nothing", async () => {
	const f = await toyRobot({}, { onClose: () => 0.001 });
	const r = await f.run("act", { unit: "GRASP" });
	assert.deepEqual(
		f.moves.map((m) => m.gripper),
		["close", "open"],
	);
	assert.match(head(r), /Recovery: Empty close/);
	assert.match(head(r), /commanded OPEN/);
	// Without the plugin the empty close stays closed.
	const g = await toyRobot({ "units-plugins": "proprioception" }, { onClose: () => 0.001 });
	await g.run("act", { unit: "GRASP" });
	assert.deepEqual(
		g.moves.map((m) => m.gripper),
		["close"],
	);
	// A human's GRASP (GUMI teleop, through the units handle) stays closed even with the plugin on.
	const h = await toyRobot({}, { onClose: () => 0.001 });
	await (h.emitted.get(UNITS_EVENT) as UnitsHandle).run({ unit: "GRASP", operator: true }, undefined);
	assert.deepEqual(
		h.moves.map((m) => m.gripper),
		["close"],
	);
});

/** The model's `act` call as pi makes it: validated against act's schema, which keeps the keys the schema does not declare. */
async function modelCall(f: Pick<ReturnType<typeof fakePi>, "tools" | "run">, args: object) {
	const act = f.tools.get("act");
	return f.run("act", validateToolArguments(act, { type: "toolCall", id: "c", name: "act", arguments: { ...args } }));
}

test("the model's act takes neither the operator's nor the verifier's flag: pi passes arguments the schema does not offer", async () => {
	const f = await toyRobot({}, { onClose: () => 0.001 });
	const act = f.tools.get("act");
	assert.deepEqual(
		validateToolArguments(act, {
			type: "toolCall",
			id: "c",
			name: "act",
			arguments: { unit: "GRASP", operator: true },
		}),
		{
			unit: "GRASP",
			operator: true,
		},
	);
	// The model's GRASP with the operator's flag, as a boolean or as any other value, is still the agent's: recovery
	// reopens the empty close.
	await modelCall(f, { unit: "GRASP", operator: true });
	await modelCall(f, { unit: "GRASP", operator: "true" });
	assert.deepEqual(
		f.moves.map((m) => m.gripper),
		["close", "open", "close", "open"],
	);
	// retreat marks the verifier's lift, which a robot runs after its success signal; the model's move is no such lift,
	// with the flag as a boolean or as any other value.
	const before = f.moves.length;
	await modelCall(f, { unit: "MV_FWD", retreat: true });
	await modelCall(f, { unit: "MV_FWD", retreat: "true" });
	assert.deepEqual(
		f.moves.slice(before).map((m) => m.retreat),
		[undefined, undefined],
	);
	// The variable step is the agent's: the model's move with the flag takes it, the operator's the robot's step.
	const v = await toyRobot({ "units-plugins": "variable_step", "units-coarse-step": "0.05" });
	await modelCall(v, { unit: "MV_LEFT", operator: true });
	await (v.emitted.get(UNITS_EVENT) as UnitsHandle).run({ unit: "MV_LEFT", operator: true }, undefined);
	assert.deepEqual(
		v.moves.map((m) => m.delta),
		[
			[0, -0.05, 0],
			[0, -0.02, 0],
		],
	);
	// Past the last stage's step cap the model's units do not run, with the flag or without; the operator's do.
	const g = await toyRobot({ "units-stage-steps": "1" });
	await g.run("plan", { stages: [{ motion: "MOVE", target: "cube", completion: "above the cube" }] });
	await modelCall(g, { unit: "MV_LEFT" });
	// This call finds the stage's cap used, and no stage after it.
	await modelCall(g, { unit: "MV_LEFT" });
	assert.equal((await modelCall(g, { unit: "MV_LEFT", operator: true })).details.stage_cap_exceeded, true);
	assert.equal(g.moves.length, 1);
	await (g.emitted.get(UNITS_EVENT) as UnitsHandle).run({ unit: "MV_LEFT", operator: true }, undefined);
	assert.equal(g.moves.length, 2);
	// A custom vocabulary: after its terminal unit the model's units do not run, with the flag or without; the
	// operator's do.
	const h = await humanoid();
	await modelCall(h, { unit: "STOP" });
	assert.match(head(await modelCall(h, { unit: "WALK", operator: true })), /the episode already ended/);
	await (h.emitted.get(UNITS_EVENT) as UnitsHandle).run({ unit: "WALK", operator: true }, undefined);
	assert.deepEqual(
		h.ran.map(([u]) => u),
		["STOP", "WALK"],
	);
	// And past its last stage's step cap.
	const c = await humanoid({ "units-plugins": "plan,mem_text", "units-stage-steps": "1" });
	await c.run("plan", { stages: [{ motion: "FIND", target: "chair", completion: "chair in view" }] });
	await modelCall(c, { unit: "WALK" });
	await modelCall(c, { unit: "WALK" });
	assert.equal((await modelCall(c, { unit: "WALK", operator: true })).details.stage_cap_exceeded, true);
	assert.equal(c.ran.length, 1);
	await (c.emitted.get(UNITS_EVENT) as UnitsHandle).run({ unit: "WALK", operator: true }, undefined);
	assert.equal(c.ran.length, 2);
});

test("on the arm's units act and plan take only the robot's own arms: a one-arm robot's act refuses `arm`, which would key fresh guards", async () => {
	// pi passes a one-arm robot's act an `arm` its schema does not offer: a new name per call would start the turn
	// guards and the stage steps from zero, with the gripper recorded as open.
	const f = await toyRobot({ "units-plugins": "" }, { yaw: 0.15 });
	assert.equal("arm" in f.tools.get("act").parameters.properties, false);
	await assert.rejects(
		modelCall(f, { unit: "ROTATE_CW", n: 10, arm: "a0" }),
		/act: this robot has one arm; omit `arm`/,
	);
	// Any `arm`: an empty or null one too.
	for (const arm of ["", null])
		await assert.rejects(modelCall(f, { unit: "ROTATE_CW", arm }), /act: this robot has one arm; omit `arm`/);
	for (let i = 0; i < 3; i++) await modelCall(f, { unit: "ROTATE_CW", n: 10 });
	assert.equal(f.moves.length, 17, "the 150 deg accumulated-yaw cap holds");
	await assert.rejects(modelCall(f, { unit: "ROTATE_CW", arm: "a1" }), /one arm/);
	// The units handle (GUMI's path, which pi does not validate) is refused the same way.
	await assert.rejects(
		(f.emitted.get(UNITS_EVENT) as UnitsHandle).run({ unit: "ROTATE_CW", arm: "a2", operator: true }, undefined),
		/act: this robot has one arm; omit `arm`/,
	);
	assert.equal(f.moves.length, 17);
	// A plan stage names no arm on one arm either, whatever its motion: act takes none, so with recovery a GRASP stage
	// that named one could never be done. "" names none, as before.
	for (const motion of ["GRASP", "MOVE"])
		await assert.rejects(
			f.run("plan", { stages: [{ motion, target: "cube", completion: "done", arm: "left" }] }),
			/plan: this robot has one arm; omit a stage's `arm`/,
		);
	await f.run("plan", { stages: [{ motion: "MOVE", target: "cube", completion: "done", arm: "" }] });
	// Two arms: act's schema names them, and a plan stage names one of them or none: no unit of either arm would count
	// toward a stage of another name, so it would never reach its cap.
	const g = await toyRobot({ "units-stage-steps": "1" }, { arms: ["left", "right"] });
	await g.run("plan", { stages: [{ motion: "MOVE", target: "cube", completion: "above", arm: "left" }] });
	const planned = head(await g.run("plan", {}));
	await assert.rejects(
		g.run("plan", {
			stages: [
				{ motion: "MOVE", target: "cube", completion: "above", arm: "right" },
				{ motion: "PLACE", target: "bowl", completion: "in the bowl", arm: "both" },
			],
		}),
		/plan: unknown arm both \(left, right\); omit it for a stage of either arm/,
	);
	await assert.rejects(
		g.run("plan", { stages: [{ motion: "MOVE", target: "cube", completion: "above", arm: "Left" }] }),
		/plan: unknown arm Left \(left, right\)/,
	);
	assert.equal(head(await g.run("plan", {})), planned, "a refused plan leaves the plan as it was");
	await assert.rejects(g.run("act", { unit: "MV_LEFT", arm: "both" }), /act: unknown arm both \(left, right\)/);
	for (const arm of ["both", "Left"])
		await assert.rejects(
			(g.emitted.get(UNITS_EVENT) as UnitsHandle).run({ unit: "MV_LEFT", arm, operator: true }, undefined),
			new RegExp(`act: unknown arm ${arm} \\(left, right\\)`),
		);
	await g.run("act", { unit: "MV_LEFT", arm: "left" });
	await g.run("act", { unit: "MV_LEFT", arm: "left" });
	assert.equal((await g.run("act", { unit: "MV_LEFT", arm: "left" })).details.stage_cap_exceeded, true);
	assert.equal(g.moves.length, 1);
	// A stage arm of "" is a stage of either arm, as the stage code reads it: the right arm's unit counts toward it.
	await g.run("plan", { stages: [{ motion: "MOVE", target: "cube", completion: "above", arm: "" }] });
	await g.run("act", { unit: "MV_LEFT", arm: "right" });
	assert.equal((await g.run("act", { unit: "MV_LEFT", arm: "right" })).details.ran, 0, "the stage used its cap");
	assert.equal(g.moves.length, 2);
	// A refused plan changes nothing with `done` either: the current GRASP stage, whose hold slipped, is not checked,
	// so its gripper does not reopen.
	const d = await toyRobot({}, { arms: ["left", "right"] });
	await d.run("plan", {
		stages: [
			{ motion: "GRASP", target: "cube", completion: "held", arm: "left" },
			{ motion: "LIFT", target: "cube", completion: "lifted", arm: "left" },
		],
	});
	await d.run("act", { unit: "GRASP", arm: "left" });
	d.setWidth(0.001);
	const grasping = head(await d.run("plan", {}));
	await assert.rejects(
		d.run("plan", {
			done: true,
			stages: [{ motion: "PLACE", target: "bowl", completion: "in the bowl", arm: "both" }],
		}),
		/plan: unknown arm both/,
	);
	assert.equal(head(await d.run("plan", {})), grasping);
	assert.deepEqual(
		d.moves.map((m) => m.gripper),
		["close"],
	);
	// A robot whose arms are a function: act and plan take the arms it gives, and no others.
	const live = await toyRobot({}, { arms: () => ["left", "right"] });
	await live.run("plan", { stages: [{ motion: "MOVE", target: "cube", completion: "above", arm: "left" }] });
	await modelCall(live, { unit: "MV_LEFT", arm: "left" });
	await assert.rejects(
		live.run("plan", { stages: [{ motion: "MOVE", target: "cube", completion: "above", arm: "both" }] }),
		/plan: unknown arm both \(left, right\)/,
	);
	await assert.rejects(live.run("act", { unit: "MV_LEFT", arm: "both" }), /act: unknown arm both \(left, right\)/);
	assert.equal(live.moves.length, 1);
	// A robot's own vocabulary keys nothing by arm: its act ignores an `arm` (its units count toward the stage's cap
	// all the same, whatever arm they and the stage name), and a plan stage's arm only shows in the stage line.
	const h = await humanoid({ "units-plugins": "plan,mem_text", "units-stage-steps": "1" });
	await h.run("plan", { stages: [{ motion: "FIND", target: "chair", completion: "chair in view", arm: "left" }] });
	assert.match(
		head(await modelCall(h, { unit: "WALK", arm: "left" })),
		/^units: WALK\(normal\) x1\n[\s\S]*\[FIND\] \(left arm\)[\s\S]*step 1 of 1/,
	);
	assert.equal((await modelCall(h, { unit: "WALK", arm: "right" })).details.ran, 0, "the stage used its cap");
	assert.equal(h.ran.length, 1);
});

test("auto_release reopens a closed gripper whose object slipped out", async () => {
	const f = await toyRobot({});
	await f.run("act", { unit: "GRASP" });
	const held = await f.run("act", { unit: "MV_UP" });
	assert.doesNotMatch(head(held), /Recovery/);
	f.setWidth(0.0005);
	const r = await f.run("act", { unit: "MV_UP", n: 3 });
	assert.deepEqual(
		f.moves.map((m) => m.gripper),
		["close", null, null, "open"],
	);
	assert.match(head(r), /x1 of 3/);
	assert.match(head(r), /Recovery: Grasp lost/);
});

test("plan tracks the current stage in every act result", async () => {
	const f = await toyRobot({});
	await f.run("plan", {
		stages: [
			{ motion: "GRASP", target: "cube", completion: "cube between the fingers" },
			{ motion: "REASON", target: "bowls", description: "IF ... THEN ...", completion: "both bowls visible" },
		],
	});
	assert.match(
		head(await f.run("act", { unit: "STOP" })),
		/STAGE 1\/2 \[GRASP\]: target cube; DONE WHEN cube between/,
	);
	await f.run("act", { unit: "GRASP" });
	await f.run("plan", { done: true });
	const r = head(await f.run("act", { unit: "STOP" }));
	assert.match(r, /STAGE 2\/2 \[REASON\]/);
	// A completion the model already wrote as "DONE WHEN ..." is not prefixed twice.
	await f.run("plan", { stages: [{ motion: "LIFT", target: "cube", completion: "DONE WHEN: cube above the table" }] });
	assert.match(head(await f.run("act", { unit: "STOP" })), /; DONE WHEN cube above the table/);
	assert.match(r, /Decision point/);
});

test("--stateless keeps the task and the latest observation turn", async () => {
	const img = { type: "image", data: "", mimeType: "image/png" };
	const messages = [
		{ role: "user", content: "Solve the task." },
		{ role: "assistant", content: [{ type: "toolCall", name: "act" }] },
		{ role: "toolResult", content: [{ type: "text", text: "a" }, img] },
		{ role: "assistant", content: [{ type: "toolCall", name: "act" }] },
		{ role: "toolResult", content: [{ type: "text", text: "b" }, img] },
		{ role: "assistant", content: [{ type: "toolCall", name: "plan" }] },
		{ role: "toolResult", content: [{ type: "text", text: "plan" }] },
	];
	assert.deepEqual(latestTurn(messages), [messages[0], ...messages.slice(3)]);
	assert.equal(latestTurn(messages.slice(0, 3)), undefined, "nothing to prune");
	const f = await toyRobot({ stateless: true });
	const out = await f.emit("context", { messages });
	assert.equal(out.messages.length, 5);
	assert.match((await f.emit("before_agent_start")).systemPrompt, /Only your latest step stays in context/);
	const g = await toyRobot({});
	const kept = await g.emit("context", { messages });
	assert.ok(!kept || kept.messages.length === messages.length, "without --stateless the history stays");
});

test("Franka and dual Franka mount units on their move primitives, with the workspace flags", async () => {
	for (const [robot, box] of [
		[franka, "0.159,1.159,-0.456,0.544"],
		[dualFranka, "0.1,1.15,-0.85,0.85"],
	] as const) {
		const f = fakePi({ units: "true", "units-plugins": "rotation" });
		robot(f.pi);
		assert.equal(f.pi.getFlag("workspace-xy"), box);
		assert.equal(f.pi.getFlag("z-floor"), "");
		const schema = JSON.stringify(f.tools.get("act").parameters);
		assert.match(schema, /ROTATE_CW/);
		assert.equal(/"arm"/.test(schema), robot === dualFranka, "only the dual arm picks an arm");
		// Before the robot is up, a unit goes through the robot's own tool path and is refused.
		const r = await f.run("act", { unit: "MV_FWD", ...(robot === dualFranka ? { arm: "left" } : {}) });
		assert.match(r.content.at(-1).text, /robot not initialized/);
	}
});

test("variable_step: coarse for MV_UP, high above the table, or the target not in the wrist view", async () => {
	const f = await toyRobot({ "units-plugins": "variable_step", "units-coarse-step": "0.05" });
	assert.equal(f.pi.getFlag("units-coarse-step"), "0.05");
	// 20 cm above the table (> 8 cm): coarse even with the target in the wrist view.
	await f.run("act", { unit: "MV_LEFT", target_in_wrist: true });
	assert.deepEqual(f.moves.at(-1)?.delta, [0, -0.05, 0]);
	await f.run("act", { unit: "MV_DOWN", n: 3, target_in_wrist: true });
	// 5 cm above: fine with the target in view, coarse without it, and coarse for MV_UP.
	await f.run("act", { unit: "MV_FWD", target_in_wrist: true });
	assert.deepEqual(f.moves.at(-1)?.delta, [0.02, 0, 0]);
	await f.run("act", { unit: "MV_FWD", target_in_wrist: false });
	assert.deepEqual(f.moves.at(-1)?.delta, [0.05, 0, 0]);
	await f.run("act", { unit: "MV_UP", target_in_wrist: true });
	assert.deepEqual(f.moves.at(-1)?.delta, [0, 0, 0.05]);
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.match(prompt, /WRIST CHECK/);
	assert.match(prompt, /coarse \(~5 cm\) for MV_UP, while the gripper is more than 8 cm above the table/);
	const off = await toyRobot({});
	assert.ok(!("target_in_wrist" in off.tools.get("act").parameters.properties), "no wrist signal without its plugins");
});

test("action_chunk: a plan of distinct moves runs only while the target is not in the wrist view", async () => {
	const f = await toyRobot({ "units-plugins": "action_chunk" });
	const far = await f.run("act", { unit: "MV_FWD", target_in_wrist: false, plan: ["MV_FWD", "MV_LEFT", "MV_DOWN"] });
	assert.deepEqual(
		f.moves.map((m) => m.delta),
		[
			[0.02, 0, 0],
			[0, -0.02, 0],
			[0, 0, -0.02],
		],
	);
	assert.match(head(far), /^units: MV_FWD, MV_LEFT, MV_DOWN\n/);
	assert.ok(
		f.moves.every((m) => !m.continuous),
		"distinct moves do not chain",
	);
	const near = await f.run("act", { unit: "MV_LEFT", target_in_wrist: true, plan: ["MV_FWD", "MV_FWD"] });
	assert.equal(f.moves.length, 4, "near the target one unit runs");
	assert.deepEqual(f.moves.at(-1)?.delta, [0, -0.02, 0]);
	assert.match(head(near), /plan ignored/);
	assert.match((await f.emit("before_agent_start")).systemPrompt, /ACTION PLAN, only when `target_in_wrist` is false/);
});

test("rotation: wrist-judged moves follow the turned gripper; MV_UP while holding turns back first", async () => {
	assert.deepEqual(
		compensate([0.02, 0, 0], Math.PI / 2).map((v) => Number(v.toFixed(6))),
		[0, 0.02, 0],
	);
	const f = await toyRobot({ "units-plugins": "rotation" }, { yaw: Math.PI / 4 });
	await f.run("act", { unit: "ROTATE_CW", n: 2 });
	assert.deepEqual(
		f.moves.map((m) => m.yaw),
		[Math.PI / 4, Math.PI / 4],
	);
	// Judged in the wrist view (turned 90 deg): MV_FWD becomes base +y; judged in the agentview it stays +x.
	await f.run("act", { unit: "MV_FWD", target_in_wrist: true });
	assert.deepEqual(
		f.moves.at(-1)?.delta.map((v) => Number(v.toFixed(6))),
		[0, 0.02, 0],
	);
	await f.run("act", { unit: "MV_FWD", target_in_wrist: false });
	assert.deepEqual(f.moves.at(-1)?.delta, [0.02, 0, 0]);
	// The soft joint-travel guard (150 deg) refuses a third and fourth turn beyond it.
	await f.run("act", { unit: "ROTATE_CW" });
	const refused = await f.run("act", { unit: "ROTATE_CW" });
	assert.match(head(refused), /ROTATE_CW refused: the gripper is already turned 135 deg/);
	await f.run("act", { unit: "GRASP" });
	const up = await f.run("act", { unit: "MV_UP" });
	assert.deepEqual(f.moves.at(-1), { delta: [0, 0, 0], yaw: (-3 * Math.PI) / 4, gripper: null });
	assert.match(head(up), /MV_UP\(realign\)/);
	await f.run("act", { unit: "MV_UP" });
	assert.deepEqual(f.moves.at(-1)?.delta, [0, 0, 0.02], "back at the start heading, MV_UP lifts");
	await f.emit("session_start");
	await f.run("act", { unit: "MV_FWD", target_in_wrist: true });
	assert.deepEqual(f.moves.at(-1)?.delta, [0.02, 0, 0], "an episode reset clears the accumulated yaw");
});

test("rotation: no rotate command exceeds the robot's per-call limit; the realign runs in pieces", async () => {
	const f = await toyRobot({ "units-plugins": "rotation" }, { yaw: Math.PI / 4, maxYaw: 0.5 });
	await f.run("act", { unit: "ROTATE_CW", n: 3 });
	assert.equal(f.moves.length, 6, "each 45 deg unit runs as two 22.5 deg commands");
	await f.run("act", { unit: "GRASP" });
	const up = await f.run("act", { unit: "MV_UP" });
	assert.match(head(up), /MV_UP\(realign\)/);
	const turns = f.moves.map((m) => m.yaw).filter((y) => y !== 0);
	assert.ok(
		turns.every((y) => Math.abs(y) <= 0.5 + 1e-9),
		`every command within 0.5 rad: ${turns}`,
	);
	const back = turns.filter((y) => y < 0);
	assert.equal(back.length, 5);
	assert.ok(Math.abs(back.reduce((a, b) => a + b, 0) + (3 * Math.PI) / 4) < 1e-9, "the realign undoes the whole turn");
	await f.run("act", { unit: "MV_UP" });
	assert.deepEqual(f.moves.at(-1)?.delta, [0, 0, 0.02], "back at the start heading");
	// An invalid limit refuses the turn instead of sending it whole.
	const bad = await toyRobot({ "units-plugins": "" }, { yaw: 0.15, maxYaw: Number.NaN });
	assert.match(
		head(await bad.run("act", { unit: "ROTATE_CW" })),
		/ROTATE_CW refused: the robot's per-call rotation limit/,
	);
	assert.equal(bad.moves.length, 0);
});

test("the 150 deg accumulated-yaw cap holds without the rotation plugin", async () => {
	const f = await toyRobot({ "units-plugins": "" }, { yaw: 0.15 });
	for (let i = 0; i < 3; i++) await f.run("act", { unit: "ROTATE_CW", n: 10 });
	const total = f.moves.reduce((a, m) => a + m.yaw, 0);
	assert.ok(total <= (150 * Math.PI) / 180, `total ${total} rad`);
	assert.equal(f.moves.length, 17);
	const refused = await f.run("act", { unit: "ROTATE_CW" });
	assert.match(head(refused), /ROTATE_CW refused: the gripper is already turned 146 deg/);
	await f.run("act", { unit: "ROTATE_CCW", n: 2 });
	assert.equal(f.moves.length, 19, "turning back is allowed");
});

test("one act call travels at most the robot's per-call move limit in total", async () => {
	const f = await toyRobot({}, { maxMove: 0.05 });
	const r = await f.run("act", { unit: "MV_DOWN", n: 10 });
	assert.equal(f.moves.length, 2);
	assert.match(head(r), /MV_DOWN x2 of 10 \(stopped early\)/);
	assert.match(head(r), /MV_DOWN not run: one act call moves at most 0\.05 m in total/);
	const chunk = await toyRobot({ "units-plugins": "action_chunk" }, { maxMove: 0.03 });
	await chunk.run("act", { unit: "MV_FWD", target_in_wrist: false, plan: ["MV_FWD", "MV_LEFT", "MV_DOWN"] });
	assert.equal(chunk.moves.length, 1, "a chunk counts toward the same total");
	const nan = await toyRobot({}, { maxMove: Number.NaN });
	await nan.run("act", { unit: "MV_UP", n: 3 });
	assert.equal(nan.moves.length, 1, "an invalid limit stops the repeat (the robot refuses the first unit itself)");
});

test("a scene reset clears the units state (yaw, gripper, plan)", async () => {
	let fail = false;
	const f = await toyRobot(
		{ "units-plugins": "rotation,plan", operator: true },
		{
			yaw: Math.PI / 2,
			reset: async () => {
				if (fail) throw new Error("reset failed");
				return { ok: true };
			},
		},
	);
	await f.run("plan", { stages: [{ motion: "GRASP", target: "cube", completion: "held" }] });
	await f.run("act", { unit: "ROTATE_CW" });
	await f.run("act", { unit: "GRASP" });
	fail = true;
	await f.run("request_scene_reset", { reason: "retry" });
	await f.run("act", { unit: "MV_FWD", target_in_wrist: true });
	assert.deepEqual(
		f.moves.at(-1)?.delta.map((v) => Number(v.toFixed(6))),
		[0, 0.02, 0],
		"a failed reset keeps the state",
	);
	fail = false;
	const r = await f.run("request_scene_reset", { reason: "retry" });
	assert.match(r.content[0].text, /scene_reset_confirmed/);
	await f.run("act", { unit: "MV_FWD", target_in_wrist: true });
	assert.deepEqual(f.moves.at(-1)?.delta, [0.02, 0, 0], "yaw cleared");
	const up = await f.run("act", { unit: "MV_UP" });
	assert.doesNotMatch(head(up), /realign|STAGE/, "gripper and plan cleared");
	assert.deepEqual(f.moves.at(-1)?.delta, [0, 0, 0.02]);
});

test("Franka and dual Franka refuse to start without a valid Z floor and workspace box", async () => {
	for (const robot of [franka, dualFranka]) {
		for (const [flags, error] of [
			[{}, /--z-floor must be/],
			[{ "z-floor": "abc" }, /--z-floor must be/],
			[{ "z-floor": "0.14", "workspace-xy": "0.2,0.8,-0.4" }, /--workspace-xy must be/],
			[{ "z-floor": "0.14", "workspace-xy": "0.2,0.8,-0.4,nan" }, /--workspace-xy must be/],
			[{ "z-floor": "0.14", "workspace-xy": "0.8,0.2,-0.4,0.4" }, /--workspace-xy must be/],
		] as const) {
			const f = fakePi({ operator: true, python: "/nonexistent/python", ...flags });
			robot(f.pi);
			await f.emit("session_start");
			assert.match(f.notes.join("\n"), error, JSON.stringify(flags));
			assert.deepEqual(f.active(), []);
		}
		const ok = fakePi({ operator: true, python: "/nonexistent/python", "z-floor": "0.14" });
		robot(ok.pi);
		await ok.emit("session_start");
		assert.doesNotMatch(ok.notes.join("\n"), /--z-floor|--workspace-xy/, "valid limits pass the check");
	}
});

test("an operator's unit waits for the operator's scene confirmation, like the agent's act", async () => {
	let fail = true;
	const f = await toyRobot(
		{ operator: true },
		{
			reset: async () => {
				if (fail) throw new Error("reset failed");
				return { ok: true };
			},
		},
	);
	const handle = f.emitted.get(UNITS_EVENT) as UnitsHandle;
	assert.equal(handle.refuse(), undefined);
	// A reset that did not complete leaves the scene unconfirmed: the agent's act and the operator's units are refused.
	await f.run("request_scene_reset", { reason: "retry" });
	const refusal = "refused; request_scene_reset and obtain operator confirmation first";
	assert.equal((await f.emit("tool_call", { toolName: "act", input: { unit: "MV_FWD" } }))?.reason, refusal);
	assert.equal(handle.refuse(), refusal);
	fail = false;
	await f.run("request_scene_reset", { reason: "retry" });
	assert.equal(handle.refuse(), undefined);
});

test("mem_text: recent moves newest first, the history rules, and resets on empty grasps and stages", async () => {
	const f = await toyRobot({}, { onClose: () => 0.001 });
	await f.run("act", { unit: "MV_LEFT" });
	await f.run("act", { unit: "STOP" });
	const r = head(await f.run("act", { unit: "MV_FWD", n: 2 }));
	assert.match(r, /Recent moves, newest first: MV_FWD, MV_FWD, MV_LEFT\n/, "STOP is not a move");
	// An empty GRASP leaves only itself in the history, so the model sees it and does not grasp in place again.
	assert.match(head(await f.run("act", { unit: "GRASP" })), /Recent moves, newest first: GRASP\(empty\)\n/);
	for (let i = 0; i < 6; i++) await f.run("act", { unit: "MV_UP" });
	assert.match(head(await f.run("act", { unit: "STOP" })), /newest first: MV_UP, MV_UP, MV_UP, MV_UP, MV_UP\n/);
	await f.run("plan", { stages: [{ motion: "GRASP", target: "cube", completion: "held" }] });
	assert.match(head(await f.run("act", { unit: "STOP" })), /newest first: none\n/, "a new stage starts clean");
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.match(
		prompt,
		/If the recent moves show GRASP\(empty\) \(a GRASP that closed on nothing\), do not GRASP in place again/,
	);
	assert.match(
		prompt,
		/Do not undo the newest recent move \(MV_LEFT \/ MV_RIGHT, MV_FWD \/ MV_BACK\) unless the images show it overshot/,
	);
	assert.match(prompt, /units block: what ran, the recent moves \(newest first\), the gripper's height/);
	// Off: no move history anywhere.
	const off = await toyRobot({ "units-plugins": "proprioception" });
	assert.doesNotMatch(head(await off.run("act", { unit: "MV_LEFT" })), /Recent/);
	assert.doesNotMatch((await off.emit("before_agent_start")).systemPrompt, /undo the newest|recent moves/);
	// Stateless: the history lives in the observation, so it stays in the kept turn.
	const s = await toyRobot({ stateless: true });
	await s.run("act", { unit: "MV_LEFT" });
	assert.match(head(await s.run("act", { unit: "MV_BACK" })), /newest first: MV_BACK, MV_LEFT/);
	assert.match(
		(await s.emit("before_agent_start")).systemPrompt,
		/Do not undo the newest recent move[\s\S]*latest result \(task, stage, recent moves/,
	);
	assert.match(String(s.pi.getFlag("units-plugins")), /mem_text/);
	const defaults = fakePi({ units: "true" });
	franka(defaults.pi);
	assert.equal(defaults.pi.getFlag("units-plugins"), "auto", "the robot's default set");
	const auto = await toyRobot({ "units-plugins": "auto" });
	assert.match(
		head(await auto.run("act", { unit: "STOP" })),
		/Recent moves, newest first/,
		"on by default, as in Show-Harness",
	);
});

test("verifier: a success finish is checked once on the latest images; NOT complete refuses it once", async () => {
	const no = '```json\n{"complete": false, "reason": "the soup can is beside the basket"}\n```';
	const f = await toyRobot({ "units-verify": "true", "aux-model": "selfhost/muse" }, { vlm: [no, no] });
	await f.run("plan", { stages: [{ motion: "GRASP", target: "soup", completion: "held" }] });
	const obs = await f.run("act", { unit: "MV_LEFT" });
	await f.emit("tool_result", { toolName: "act", content: obs.content });
	await f.emit("tool_result", {
		toolName: "point",
		content: [{ type: "image", data: "marked", mimeType: "image/png" }],
	});
	const first = await f.emit("tool_call", { toolName: "finish", input: { status: "success", summary: "done" } });
	assert.equal(first?.block, true);
	assert.match(first.reason, /verifier judged the task NOT complete \(the soup can is beside the basket\)/);
	assert.match(first.reason, /send new stages with `plan`/);
	assert.equal(f.asked.length, 1);
	assert.equal(f.asked[0].model, "selfhost/muse");
	assert.match(f.asked[0].content[0].text, /TASK: put the cube in the bowl[\s\S]*Return JSON only/);
	// The retreat ran first: 5 MV_UP (10 cm in 2 cm steps) through apply, and the check saw its images.
	assert.deepEqual(
		f.moves.slice(1).map((m) => [m.delta[2], m.retreat]),
		Array(5).fill([0.02, true]),
	);
	assert.deepEqual(
		f.asked[0].content.slice(1).map((c: any) => c.data),
		["m6"],
		"the camera images after the retreat, not point's marked image",
	);
	const verified = f.entries.find((e) => e.customType === VERIFY_ENTRY);
	assert.ok(verified, "a units_verify entry");
	const [retreated] = verified.data.retreat;
	assert.equal(retreated.ran, "units: MV_UP x5");
	// The replan starts from a clean plan and history, and the reason stays in the observation.
	const r = head(await f.run("act", { unit: "MV_RIGHT" }));
	assert.doesNotMatch(r, /STAGE/);
	assert.match(r, /Verifier: the task is NOT complete: the soup can is beside the basket/);
	assert.match(r, /newest first: MV_RIGHT\n/);
	// The replan budget is one: the second NOT complete is recorded but lets finish through.
	assert.equal(
		await f.emit("tool_call", { toolName: "finish", input: { status: "success", summary: "done" } }),
		undefined,
	);
	const checks = f.entries.filter((e) => e.customType === VERIFY_ENTRY).map((e) => e.data);
	assert.deepEqual(
		checks.map((c) => [c.complete, c.refused, c.model]),
		[
			[false, true, "selfhost/muse"],
			[false, false, "selfhost/muse"],
		],
	);
	// A failure claim is not checked; without the flag nothing is checked.
	assert.equal(
		await f.emit("tool_call", { toolName: "finish", input: { status: "failure", summary: "x" } }),
		undefined,
	);
	assert.equal(f.asked.length, 2);
	const off = await toyRobot({}, { vlm: [no] });
	await off.emit("tool_result", { toolName: "act", content: obs.content });
	assert.equal(
		await off.emit("tool_call", { toolName: "finish", input: { status: "success", summary: "" } }),
		undefined,
	);
	assert.equal(off.asked.length, 0);
});

test("verifier: finish_verified is the let-through finish's: a NOT complete refusal leaves none, and a later hook that refuses the finish it let through puts back what was before", async () => {
	const no = '{"complete": false, "reason": "the soup can is beside the basket"}';
	const yes = '{"complete": true, "reason": "in"}';
	const f = await toyRobot({ "units-verify": "true", "aux-model": "selfhost/muse" }, { vlm: [no, yes, yes] });
	await f.emit("tool_result", { toolName: "act", content: (await f.run("act", { unit: "STOP" })).content });
	const claim = { toolName: "finish", input: { status: "success", summary: "" } };
	const state = () => f.entries.filter((e) => e.customType === STATE_ENTRY).pop()?.data;
	assert.equal((await f.emit("tool_call", claim))?.block, true);
	assert.equal(state().finishVerified, undefined);
	// The replan budget is spent: let through, then refused by a later hook (no finish ran).
	assert.equal(await f.emit("tool_call", claim), undefined);
	assert.equal(state().finishVerified, true);
	await f.emit("tool_execution_end", { toolName: "finish", isError: true, result: { content: [] } });
	assert.equal(state().finishVerified, undefined);
	// Let through and run: it stays.
	assert.equal(await f.emit("tool_call", claim), undefined);
	await f.emit("tool_execution_end", { toolName: "finish", isError: false, result: { content: [] } });
	assert.equal(state().finishVerified, true);
	// Another tool's end changes nothing.
	await f.emit("tool_execution_end", { toolName: "act", isError: true, result: { content: [] } });
	assert.equal(state().finishVerified, true);
});

test("verifier: an unparseable verdict accepts the finish; dual-arm robots verify by default", async () => {
	const f = await toyRobot({ "units-verify": "true" }, { vlm: ["I think it is done."] });
	const obs = await f.run("act", { unit: "STOP" });
	await f.emit("tool_result", { toolName: "act", content: obs.content });
	assert.equal(
		await f.emit("tool_call", { toolName: "finish", input: { status: "success", summary: "" } }),
		undefined,
	);
	const [check] = f.entries.filter((e) => e.customType === VERIFY_ENTRY).map((e) => e.data);
	assert.equal(check.complete, true);
	assert.equal(check.unavailable, true);
	assert.equal(check.refused, false);
	assert.equal(f.asked[0].model, "relay/planner", "the session's model by default");
	const none = await toyRobot(
		{ "units-verify": "true" },
		{ vlm: ['{"complete": false, "reason": "x"}'], refuseRetreat: true },
	);
	assert.equal(
		await none.emit("tool_call", { toolName: "finish", input: { status: "success", summary: "" } }),
		undefined,
	);
	assert.equal(none.entries.find((e) => e.customType === VERIFY_ENTRY)?.data.skipped, "no camera images yet");
	assert.deepEqual(parseVerdict('noise "complete": false, more'), {
		complete: false,
		reason: 'noise "complete": false, more',
		available: true,
	});
	// auto: dual-arm robots verify, single-arm ones do not; the toy robot has one arm.
	const img = [{ type: "image", data: "", mimeType: "image/png" }];
	const claim = { toolName: "finish", input: { status: "success", summary: "" } };
	const one = await toyRobot({}, { vlm: ['{"complete": false, "reason": "x"}'] });
	await one.emit("tool_result", { toolName: "act", content: img });
	assert.equal(await one.emit("tool_call", claim), undefined);
	assert.equal(one.asked.length, 0);
	assert.equal(one.pi.getFlag("units-verify"), "auto");
	const two = await toyRobot({}, { arms: ["left", "right"], vlm: ['{"complete": false, "reason": "x"}'] });
	await two.emit("tool_result", { toolName: "act", content: img });
	assert.equal((await two.emit("tool_call", claim))?.block, true);
	const off = await toyRobot({ "units-verify": "false" }, { arms: ["left", "right"], vlm: ["{}"] });
	await off.emit("tool_result", { toolName: "act", content: img });
	assert.equal(await off.emit("tool_call", claim), undefined);
	assert.equal(off.asked.length, 0);
});

test("verifier: a failed VLM call is retried once, then refuses the finish; past the cap the finish ends unverified", async () => {
	const claim = { toolName: "finish", input: { status: "success", summary: "" } };
	const noCredits = () => new Error("You have no credits remaining");
	// A transient failure: the retry answers and the verdict decides.
	const flaky = await toyRobot(
		{ "units-verify": "true" },
		{ vlm: [noCredits(), '{"complete": true, "reason": "in"}'] },
	);
	await flaky.emit("tool_result", { toolName: "act", content: (await flaky.run("act", { unit: "STOP" })).content });
	assert.equal(await flaky.emit("tool_call", claim), undefined);
	assert.equal(flaky.asked.length, 2);
	const [ok] = flaky.entries.filter((e) => e.customType === VERIFY_ENTRY).map((e) => e.data);
	assert.equal(ok.retried, "You have no credits remaining");
	assert.equal(ok.complete, true);
	assert.equal(ok.verifier_error, undefined);
	// A lasting failure: each finish asks twice and is refused (not the replan), twice; the third ends unverified.
	const f = await toyRobot({ "units-verify": "true" }, { vlm: Array.from({ length: 6 }, noCredits) });
	await f.emit("tool_result", { toolName: "act", content: (await f.run("act", { unit: "STOP" })).content });
	for (let i = 0; i < 2; i++) {
		const refused = await f.emit("tool_call", claim);
		assert.equal(refused?.block, true);
		assert.match(refused.reason, /verifier is unavailable \(You have no credits remaining\)/);
		assert.match(refused.reason, /Call `finish` again to retry/);
	}
	assert.equal(await f.emit("tool_call", claim), undefined, "the cap lets the episode end");
	assert.equal(f.asked.length, 6);
	const checks = f.entries.filter((e) => e.customType === VERIFY_ENTRY).map((e) => e.data);
	assert.deepEqual(
		checks.map((c) => [c.refused, c.unverified, c.verifier_error, c.complete]),
		Array.from({ length: 3 }, (_, i) => [i < 2, true, "You have no credits remaining", undefined]),
	);
	const state = f.entries.filter((e) => e.customType === STATE_ENTRY).pop()?.data;
	assert.equal(state.verifierErrors, 2);
	assert.equal(state.replans, 0, "not the verifier's replan");
	assert.equal(state.finishVerified, false);
	assert.equal(head(await f.run("act", { unit: "STOP" })).includes("NOT complete"), false);
	// The robot result marks the finish unverified.
	await f.run("finish", { status: "success", summary: "" });
	await f.emit("agent_start");
	await f.emit("agent_end");
	const result = f.entries.find((e) => e.customType === RESULT_ENTRY)?.data;
	assert.equal(result.finish_verified, false);
	assert.equal(result.verifier_error, "You have no credits remaining");
	// No verdict was given: the row holds none.
	assert.equal("verifier_complete" in result, false);
	assert.equal("verifier_reason" in result, false);
	assert.equal("verifier_refusals" in result, false);
	// A verified finish says so.
	const good = await toyRobot({ "units-verify": "true" }, { vlm: ['{"complete": true, "reason": "in"}'] });
	await good.emit("tool_result", { toolName: "act", content: (await good.run("act", { unit: "STOP" })).content });
	assert.equal(await good.emit("tool_call", claim), undefined);
	await good.run("finish", { status: "success", summary: "" });
	await good.emit("agent_start");
	await good.emit("agent_end");
	const verified = good.entries.find((e) => e.customType === RESULT_ENTRY)?.data;
	assert.equal(verified.finish_verified, true);
	assert.equal("verifier_error" in verified, false);
	assert.equal(verified.verifier_complete, true);
	assert.equal(verified.verifier_reason, "in");
	assert.equal("verifier_refusals" in verified, false);
});

test("verifier: --verify-refusals counts the refusals it announces, and --verify-evidence names the lift's pictures", async () => {
	const no = JSON.stringify({ complete: false, reason: "beside it" });
	const claim = { toolName: "finish", input: { status: "success", summary: "" } };
	const f = await toyRobot(
		{ "units-verify": "true", "verify-refusals": "3", "verify-evidence": true },
		{ vlm: [no, no, no, no] },
	);
	const said: string[] = [];
	for (let i = 0; i < 3; i++) said.push((await f.emit("tool_call", claim)).reason);
	assert.deepEqual(
		said.map((s) => /complete\. (.*)$/.exec(s)?.[1]),
		["The verifier may refuse 2 more times.", "The verifier may refuse 1 more time.", "This was the last refusal."],
	);
	assert.equal(await f.emit("tool_call", claim), undefined);
	const [entry] = f.entries.filter((e) => e.customType === VERIFY_ENTRY).map((e) => e.data);
	assert.equal(entry.views.length, 1);
	assert.deepEqual(Object.keys(entry.views[0]), ["sha256", "bytes", "mime", "retreat"]);
	assert.equal(entry.views[0].retreat, "arm");
});

test("verifier: --verify-checks reads nothing from before the lift, which moved the robot", async (t) => {
	const dir = mkdtempSync(join(tmpdir(), "units-checks-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const file = join(dir, "checks.json");
	writeFileSync(file, JSON.stringify({ checks: [{ claim: "finish", all: [{ value: "z", min: 1 }] }] }));
	const claim = { toolName: "finish", input: { status: "success", summary: "" } };
	const yes = '{"complete": true, "reason": "in"}';
	for (const refuseRetreat of [false, true]) {
		const f = await toyRobot({ "units-verify": "true", "verify-checks": file }, { vlm: [yes], refuseRetreat });
		await f.emit("tool_result", { toolName: "act", isError: false, content: [{ type: "text", text: '{"z":0}' }] });
		const r = await f.emit("tool_call", claim);
		const [entry] = f.entries.filter((e) => e.customType === VERIFY_ENTRY).map((e) => e.data);
		if (refuseRetreat) assert.match(r.reason, /NOT complete \(does not hold: z >= 1 \(read 0\)\)/);
		else assert.deepEqual([r, entry.judge, entry.readings[0].holds], [undefined, "model", null]);
	}
	const idle = await toyRobot({ "units-verify": "false", "verify-checks": file });
	assert.match(idle.notes.join("\n"), /--verify-checks: nothing is checked in this run/);
});

test("verifier: the row says what the verdict on the finish that ran was: a finish judged NOT complete twice runs checked, and not complete", async () => {
	const no = (why: string) => JSON.stringify({ complete: false, reason: why });
	const claim = { toolName: "finish", input: { status: "success", summary: "" } };
	const f = await toyRobot({ "units-verify": "true" }, { vlm: [no("beside the basket"), no("still beside it")] });
	await f.emit("tool_result", { toolName: "act", content: (await f.run("act", { unit: "STOP" })).content });
	const state = () => f.entries.filter((e) => e.customType === STATE_ENTRY).pop()?.data;
	// The first verdict refuses the finish: no finish ran, and the state holds no verdict of one.
	assert.equal((await f.emit("tool_call", claim))?.block, true);
	assert.equal(state().finishComplete, undefined);
	assert.equal(state().finishReason, undefined);
	// The second is NOT complete too, and the refusals are spent: the finish runs.
	assert.equal(await f.emit("tool_call", claim), undefined);
	assert.deepEqual(
		[state().finishVerified, state().finishComplete, state().finishReason],
		[true, false, "still beside it"],
	);
	// A later hook refuses it: what was before comes back, for the verdict too.
	await f.emit("tool_execution_end", { toolName: "finish", isError: true, result: { content: [] } });
	assert.deepEqual(
		[state().finishVerified, state().finishComplete, state().finishReason],
		[undefined, undefined, undefined],
	);
	// It runs.
	const g = await toyRobot({ "units-verify": "true" }, { vlm: [no("beside the basket"), no("still beside it")] });
	await g.emit("tool_result", { toolName: "act", content: (await g.run("act", { unit: "STOP" })).content });
	assert.equal((await g.emit("tool_call", claim))?.block, true);
	assert.equal(await g.emit("tool_call", claim), undefined);
	await g.run("finish", { status: "success", summary: "" });
	await g.emit("tool_execution_end", { toolName: "finish", isError: false, result: { content: [] } });
	await g.emit("agent_start");
	await g.emit("agent_end");
	const row = g.entries.find((e) => e.customType === RESULT_ENTRY)?.data;
	assert.equal(row.finish_verified, true);
	assert.equal(row.verifier_complete, false);
	assert.equal(row.verifier_reason, "still beside it");
	assert.equal(row.verifier_refusals, 1);
	// A finish the verifier refused once and then judged complete: complete, after one refusal.
	const h = await toyRobot(
		{ "units-verify": "true" },
		{ vlm: [no("beside the basket"), '{"complete": true, "reason": "in"}'] },
	);
	await h.emit("tool_result", { toolName: "act", content: (await h.run("act", { unit: "STOP" })).content });
	assert.equal((await h.emit("tool_call", claim))?.block, true);
	assert.equal(await h.emit("tool_call", claim), undefined);
	await h.run("finish", { status: "success", summary: "" });
	await h.emit("agent_start");
	await h.emit("agent_end");
	const later = h.entries.find((e) => e.customType === RESULT_ENTRY)?.data;
	assert.deepEqual(
		[later.finish_verified, later.verifier_complete, later.verifier_reason, later.verifier_refusals],
		[true, true, "in", 1],
	);
});

test("verifier: an aborted run propagates, without a retry or a refusal", async () => {
	const f = await toyRobot({ "units-verify": "true" }, { vlm: [new Error("aborted"), "{}"], aborted: true });
	await f.emit("tool_result", { toolName: "act", content: (await f.run("act", { unit: "STOP" })).content });
	await assert.rejects(
		f.emit("tool_call", { toolName: "finish", input: { status: "success", summary: "" } }),
		/aborted/,
	);
	assert.equal(f.asked.length, 1);
	// The entry says what the check did before the abort (its retreat), and holds no verdict and no refusal.
	const written = f.entries.filter((e) => e.customType === VERIFY_ENTRY).map((e) => e.data as Record<string, unknown>);
	assert.equal(written.length, 1);
	assert.equal(written[0].aborted, true);
	assert.ok(Array.isArray(written[0].retreat));
	assert.equal(written[0].refused, undefined);
	assert.equal(written[0].complete, undefined);
});

const hasFfmpeg = (() => {
	try {
		execFileSync("ffmpeg", ["-version"], { stdio: "ignore" });
		return true;
	} catch {
		return false;
	}
})();

test(
	"video_ref: uniform frames -> one analyst call -> the demo brief in the prompt",
	{ skip: !hasFfmpeg },
	async () => {
		const dir = realpathSync(mkdtempSync(join(tmpdir(), "video-ref-")));
		const mp4 = join(dir, "demo.mp4");
		execFileSync("ffmpeg", [
			"-v",
			"error",
			"-f",
			"lavfi",
			"-i",
			"testsrc=size=640x360:rate=20",
			"-frames:v",
			"30",
			mp4,
		]);
		const brief = JSON.stringify({
			task: "put the soup in the basket",
			operations: [
				{ action: "pick up", object: "red soup can", grasp: "body", destination: "-" },
				{ action: "place", object: "red soup can", grasp: "-", destination: "inside the basket" },
			],
		});
		const f = await toyRobot({ "units-video-ref": mp4 }, { vlm: [brief] });
		const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
		assert.match(prompt, /REFERENCE DEMO -- a demonstration video of this task was analyzed\. REPLICATE it\./);
		assert.match(prompt, /1\. pick up red soup can -- grasp body\n2\. place red soup can -> inside the basket\n/);
		assert.equal(f.asked.length, 1);
		const images = f.asked[0].content.filter((c: any) => c.type === "image");
		assert.equal(images.length, 8);
		assert.match(f.asked[0].content[0].text, /ROLE: DemoVideoAnalyst\nYou see 8 frames[\s\S]*performed by ONE arm/);
		assert.doesNotMatch(f.asked[0].content[0].text, /"arm"/);
		const width = Buffer.from(images[0].data, "base64").readUInt32BE(16);
		assert.equal(width, 512, "frames are downscaled to 512 px");
		const [entry] = f.entries.filter((e) => e.customType === VIDEO_REF_ENTRY).map((e) => e.data);
		assert.deepEqual(entry.sampled_indices, [0, 4, 8, 12, 17, 21, 25, 29]);
		// Once per video: the next prompt reuses the brief.
		await f.emit("before_agent_start");
		assert.equal(f.asked.length, 1);
		// Two unusable replies fail closed: act refuses and the error is shown.
		const bad = await toyRobot({ "units-video-ref": mp4 }, { vlm: ["no json", '{"task": ""}'] });
		await bad.emit("before_agent_start");
		assert.equal(bad.asked.length, 2);
		assert.match(bad.notes.join("\n"), /video_ref: could not extract a demo brief/);
		assert.match(head(await bad.run("act", { unit: "MV_LEFT" })), /video_ref failed/);
		assert.equal(bad.moves.length, 0);
		// A robot's own vocabulary refuses the same way (#26).
		const hum = await humanoid({ "units-video-ref": mp4 }, { vlm: ["no json", '{"task": ""}'] });
		await hum.emit("before_agent_start");
		assert.match(head(await hum.run("act", { unit: "WALK" })), /video_ref failed/);
		assert.equal(hum.ran.length, 0);
		const missing = await toyRobot({ "units-video-ref": join(dir, "nope.mp4") }, { vlm: [brief] });
		await missing.emit("before_agent_start");
		assert.equal(missing.asked.length, 0);
		assert.match(missing.notes.join("\n"), /could not extract/);
	},
);

test("video_ref: dual-arm briefs carry the arm and the cross-arm sequencing rule", () => {
	const b = validateBrief(
		{
			task: "t",
			operations: [
				{ arm: "LEFT", action: "hold", object: "box", grasp: "edge", destination: "-" },
				{ arm: "middle", action: "open", object: "lid" },
				"junk",
			],
		},
		["left", "right"],
	);
	assert.deepEqual(
		b.operations.map((o) => o.arm),
		["left", "both"],
	);
	const text = renderBrief(b, ["left", "right"]);
	assert.match(text, /1\. LEFT hold box -- grasp edge\n2\. BOTH open lid\n/);
	assert.match(text, /give this arm a WAIT stage first/);
	assert.throws(() => validateBrief({ task: "t", operations: [] }, []), /missing task\/operations/);
});

test("act's schema follows the plugins the flags enable, with string enums; disabled params are refused", async () => {
	// pi parses flags after load: the schema built from the defaults is rebuilt at session start.
	const f = fakePi({ units: "true" });
	franka(f.pi);
	const props = () => f.tools.get("act").parameters.properties;
	assert.ok(props().plan && props().target_in_wrist, "the default plugins offer plan and target_in_wrist");
	assert.equal(props().unit.type, "string");
	assert.ok(props().unit.enum.includes("ROTATE_CW"));
	assert.equal(props().unit.anyOf, undefined, "no anyOf literal unions");
	assert.deepEqual(props().plan.items.enum, ["MV_FWD", "MV_BACK", "MV_LEFT", "MV_RIGHT", "MV_UP", "MV_DOWN"]);
	f.setFlag("units-plugins", "proprioception");
	await f.emit("session_start");
	assert.equal(props().plan, undefined);
	assert.equal(props().target_in_wrist, undefined);
	const d = fakePi({ units: "true" });
	dualFranka(d.pi);
	assert.deepEqual(d.tools.get("act").parameters.properties.arm.enum, ["left", "right"]);
	const t = await toyRobot({ "units-plugins": "proprioception" });
	await assert.rejects(t.run("act", { unit: "MV_FWD", plan: ["MV_FWD"] }), /`plan` needs the action_chunk plugin/);
	await assert.rejects(
		t.run("act", { unit: "MV_FWD", target_in_wrist: true }),
		/`target_in_wrist` needs the variable_step, action_chunk or rotation plugin/,
	);
	assert.equal(t.moves.length, 0);
});

test("the units state is recorded, and a resumed or forked session is a new episode that starts fresh", async () => {
	const f = await toyRobot({ "units-plugins": "rotation,plan,mem_text,proprioception" }, { yaw: Math.PI / 4 });
	await f.run("plan", { stages: [{ motion: "LIFT", target: "cube", completion: "cube above the table" }] });
	await f.run("act", { unit: "ROTATE_CW", n: 2 });
	await f.run("act", { unit: "GRASP" });
	const states = f.entries.filter((e) => e.customType === STATE_ENTRY);
	assert.deepEqual(states.at(-1)?.data.yaw, { "": Math.PI / 2 });
	assert.deepEqual(states.at(-1)?.data.closed, { "": true });
	const count = states.length;
	await f.run("act", { unit: "STOP" });
	assert.equal(f.entries.filter((e) => e.customType === STATE_ENTRY).length, count, "unchanged state adds no entry");
	// Resume: a new process on the same branch. The robot reset its scene at session start, so the
	// wrist is straight, the gripper open and no plan or history carries over.
	const g = await toyRobot(
		{ "units-plugins": "rotation,plan,mem_text,proprioception" },
		{ yaw: Math.PI / 4, branch: [...f.branch] },
	);
	const r = head(await g.run("act", { unit: "MV_FWD", target_in_wrist: true }));
	assert.doesNotMatch(r, /Gripper turned|STAGE|commanded CLOSE/);
	assert.match(r, /newest first: MV_FWD$/m);
	assert.deepEqual(g.moves[0].delta, [0.02, 0, 0], "no compensation for a turn of the previous episode");
	assert.doesNotMatch(head(await g.run("act", { unit: "MV_UP" })), /realign/);
});

test("a chaining robot's continuous moves skip the stall check until the chain's last move", async () => {
	// A blocked arm: the robot that chains returns before settling, so only the last move is judged.
	const f = await toyRobot({}, { blocked: true, chains: true });
	const r = await f.run("act", { unit: "MV_DOWN", n: 3 });
	assert.deepEqual(
		f.moves.map((m) => m.continuous),
		[true, true, undefined],
	);
	assert.match(head(r), /MV_DOWN x3\n/);
	assert.match(head(r), /Last MV_DOWN lowered 0\.0 of 2\.0 cm -> downward motion stalled/);
	// A robot that settles every move is judged per move (Show-Harness keeps chaining off by default).
	const g = await toyRobot({}, { blocked: true, chains: false });
	await g.run("act", { unit: "MV_DOWN", n: 3 });
	assert.equal(g.moves.length, 1);
});

test("view_select: act's `view` reaches the robot as Move.view, only when the robot selects views", async () => {
	const f = await toyRobot({}, { viewSelect: true });
	assert.deepEqual(f.tools.get("act").parameters.properties.view.enum, ["WRIST", "FRONT"]);
	assert.equal((f.emitted.get(UNITS_EVENT) as UnitsHandle).viewSelect, true, "robots detect the hook on the handle");
	await f.run("act", { unit: "MV_FWD", view: "WRIST" });
	await f.run("act", { unit: "MV_LEFT" });
	assert.deepEqual(
		f.moves.map((m) => m.view),
		["WRIST", undefined],
	);
	await assert.rejects(f.run("act", { unit: "MV_FWD", view: "SIDE" }), /`view` needs the robot's view select/);
	const off = await toyRobot({}, { viewSelect: false });
	assert.equal(off.tools.get("act").parameters.properties.view, undefined);
	assert.equal((off.emitted.get(UNITS_EVENT) as UnitsHandle).viewSelect, false);
	await assert.rejects(off.run("act", { unit: "MV_FWD", view: "WRIST" }), /`view` needs the robot's view select/);
	assert.equal(off.moves.length, 0);
});

test("verifier retreat: before the VLM call; a closed gripper stays; a refused retreat still verifies, noted", async () => {
	const no = '{"complete": false, "reason": "x"}';
	// Holding: no lift (a held object would leave its destination); the check runs on the latest images.
	const held = await toyRobot({ "units-verify": "true" }, { vlm: [no] });
	await held.run("act", { unit: "GRASP" });
	const obs = await held.run("act", { unit: "STOP" });
	await held.emit("tool_result", { toolName: "act", content: obs.content });
	await held.emit("tool_call", { toolName: "finish", input: { status: "success", summary: "" } });
	assert.equal(held.moves.length, 2);
	const heldEntry = held.entries.find((e) => e.customType === VERIFY_ENTRY)?.data;
	assert.match(heldEntry.retreat[0].skipped, /gripper closed/);
	assert.equal(held.asked.length, 1);
	// Refused (the episode already ended): recorded, and the check uses the images at hand.
	const ended = await toyRobot({ "units-verify": "true" }, { vlm: [no], refuseRetreat: true });
	const last = await ended.run("act", { unit: "MV_LEFT" });
	await ended.emit("tool_result", { toolName: "act", content: last.content });
	assert.equal(
		(await ended.emit("tool_call", { toolName: "finish", input: { status: "success", summary: "" } }))?.block,
		true,
	);
	const endedEntry = ended.entries.find((e) => e.customType === VERIFY_ENTRY)?.data;
	assert.equal(endedEntry.retreat[0].refused, "Episode already ended.");
	assert.deepEqual(
		ended.asked[0].content.slice(1).map((c: any) => c.data),
		["m1"],
	);
	// A per-call travel limit shortens the lift; variable_step lifts in coarse steps.
	const short = await toyRobot(
		{ "units-verify": "true", "units-plugins": "variable_step,proprioception" },
		{ vlm: [no], maxMove: 0.08 },
	);
	await short.emit("tool_call", { toolName: "finish", input: { status: "success", summary: "" } });
	assert.deepEqual(
		short.moves.map((m) => m.delta[2]),
		[0.04, 0.04],
	);
	assert.match(short.entries.find((e) => e.customType === VERIFY_ENTRY)?.data.retreat[0].ran, /MV_UP x2 of 3/);
	// Two arms: each open gripper lifts, one arm after the other.
	const two = await toyRobot({ "units-verify": "true" }, { arms: ["left", "right"], vlm: [no] });
	await two.emit("tool_call", { toolName: "finish", input: { status: "success", summary: "" } });
	assert.deepEqual([...new Set(two.moves.map((m) => m.arm))], ["left", "right"]);
	assert.equal(two.moves.length, 10);
});

test("stage discipline: a success claim while holding is refused (not the replan); RELEASE and MV_UP then run past success", async () => {
	const yes = '{"complete": true, "reason": "the cube is in the bowl"}';
	const f = await toyRobot({ "units-verify": "true" }, { vlm: [yes], latched: true });
	await f.run("plan", {
		stages: [
			{ motion: "PLACE", target: "bowl", completion: "cube in the bowl" },
			{ motion: "RELEASE", target: "cube", completion: "fingers open" },
		],
	});
	await f.run("act", { unit: "GRASP" });
	const claim = { toolName: "finish", input: { status: "success", summary: "" } };
	const held = await f.emit("tool_call", claim);
	assert.equal(held?.block, true);
	assert.match(held.reason, /still closed on the object[\s\S]*RELEASE, then MV_UP/);
	assert.equal(f.asked.length, 0, "no verifier call and no retreat while holding");
	assert.equal(f.moves.length, 1);
	assert.deepEqual(f.entries.filter((e) => e.customType === VERIFY_ENTRY).at(-1)?.data.refused, "holding");
	// The finish sequence (open, lift straight up) is not halted by the latched success signal; it
	// needs no episode state, so a replay that skips the refused finish runs the same moves.
	await f.run("act", { unit: "RELEASE" });
	await f.run("act", { unit: "MV_UP", n: 2 });
	assert.deepEqual(
		f.moves.slice(1).map((m) => m.gripper ?? m.delta[2]),
		["open", 0.02, 0.02],
	);
	// Other units still stop at the success signal.
	await f.run("act", { unit: "MV_LEFT", n: 3 });
	assert.equal(f.moves.length, 5);
	// Released: the retreat lifts and the verifier decides; the holding refusal did not use the replan.
	assert.equal(await f.emit("tool_call", claim), undefined);
	assert.equal(f.asked.length, 1);
	const check = f.entries.filter((e) => e.customType === VERIFY_ENTRY).at(-1)?.data;
	assert.equal(check.replans, 0);
	assert.equal(check.retreat[0].ran, "units: MV_UP x5");
	// Without a placement plan, or after two holding refusals, the check runs as before.
	const noPlan = await toyRobot({ "units-verify": "true" }, { vlm: [yes] });
	const noPlanGrasp = await noPlan.run("act", { unit: "GRASP" });
	await noPlan.emit("tool_result", { toolName: "act", content: noPlanGrasp.content });
	assert.equal(await noPlan.emit("tool_call", claim), undefined);
	assert.equal(noPlan.asked.length, 1);
	const stubborn = await toyRobot({ "units-verify": "true" }, { vlm: [yes] });
	await stubborn.run("plan", { stages: [{ motion: "PLACE", target: "bowl", completion: "in" }] });
	const stubbornGrasp = await stubborn.run("act", { unit: "GRASP" });
	await stubborn.emit("tool_result", { toolName: "act", content: stubbornGrasp.content });
	assert.equal((await stubborn.emit("tool_call", claim))?.block, true);
	assert.equal((await stubborn.emit("tool_call", claim))?.block, true);
	assert.equal(await stubborn.emit("tool_call", claim), undefined);
	assert.equal(stubborn.asked.length, 1);
	// Off without the verifier.
	const off = await toyRobot({ "units-verify": "false" }, {});
	await off.run("plan", { stages: [{ motion: "PLACE", target: "bowl", completion: "in" }] });
	await off.run("act", { unit: "GRASP" });
	assert.equal(await off.emit("tool_call", claim), undefined);
});

test("RT_* turn about the robot's declared axes, only with --units-rt; a missing axis is refused", async () => {
	const deg = Math.PI / 180;
	const rt: UnitsSpec["rt"] = { stepRad: 10 * deg, axes: { roll: [1, 0, 0], yaw: [0, 0, 1] } };
	const g = ground({ vectors: VECTORS, stepM: 0.02, rt }, "RT_ROLL_RIGHT");
	assert.deepEqual(g?.rot, [-10 * deg, -0, -0]);
	assert.equal(ground({ vectors: VECTORS, stepM: 0.02, rt }, "RT_YAW_CW")?.rot?.[2], -10 * deg);
	assert.throws(() => ground({ vectors: VECTORS, stepM: 0.02, rt }, "RT_PITCH_FWD"), /about the pitch axis/);
	assert.throws(() => ground({ vectors: VECTORS, stepM: 0.02 }, "RT_ROLL_LEFT"), /about the roll axis/);

	// Off by default: not offered, and a call is refused with the flag to set.
	const off = await toyRobot({}, { rt });
	assert.doesNotMatch(JSON.stringify(off.tools.get("act").parameters), /RT_/);
	await assert.rejects(off.run("act", { unit: "RT_ROLL_LEFT" }), /--units-rt=true/);

	const f = await toyRobot({ "units-rt": "true", "units-plugins": "mem_text" }, { rt });
	const schema = JSON.stringify(f.tools.get("act").parameters);
	assert.match(schema, /RT_ROLL_LEFT/);
	assert.match(schema, /RT_YAW_CCW/);
	assert.doesNotMatch(schema, /RT_PITCH/, "no pitch axis, no pitch units");
	assert.ok((f.emitted.get(UNITS_EVENT) as UnitsHandle).vocabulary.includes("RT_ROLL_LEFT"));
	await assert.rejects(f.run("act", { unit: "RT_PITCH_FWD" }), /cannot turn its gripper about the pitch axis/);
	assert.match((await f.emit("before_agent_start")).systemPrompt, /RT_ROLL_LEFT .* about 10 degrees/);

	// Turns are motion (not the finish sequence) and enter the move history.
	const r = await f.run("act", { unit: "RT_ROLL_LEFT", n: 2 });
	assert.equal(f.moves.length, 2);
	assert.deepEqual(
		f.moves[0].rot?.map((v) => Number(v.toFixed(4))),
		[0.1745, 0, 0],
	);
	assert.match(head(r), /Recent moves, newest first: RT_ROLL_LEFT, RT_ROLL_LEFT/);
	assert.equal(finishMove(f.moves[0]), false);

	// The 90 deg roll cap: 9 units in all, the 10th is refused.
	const cap = await f.run("act", { unit: "RT_ROLL_LEFT", n: 10 });
	assert.equal(f.moves.length, 9);
	assert.match(head(cap), /RT_ROLL_LEFT refused: the gripper is already turned 90 deg about its roll axis/);
	const state = f.entries.filter((e) => e.customType === STATE_ENTRY).pop()?.data;
	assert.ok(Math.abs(state.roll[""] - Math.PI / 2) < 1e-9);

	// RT_YAW shares the yaw accumulator (and its 150 deg cap) with ROTATE_*, and splits by rt.maxRad.
	const s = await toyRobot({ "units-rt": "true", "units-plugins": "" }, { rt: { ...rt, maxRad: () => 0.1 } });
	await s.run("act", { unit: "RT_YAW_CCW" });
	assert.equal(s.moves.length, 2, "10 deg in two commands within 0.1 rad");
	assert.ok(Math.abs((s.moves[0].rot?.[2] ?? 0) - 5 * deg) < 1e-12);
	const yawed = s.entries.filter((e) => e.customType === STATE_ENTRY).pop()?.data;
	assert.ok(Math.abs(yawed.yaw[""] - 10 * deg) < 1e-12);
	const many = await s.run("act", { unit: "RT_YAW_CCW", n: 10 });
	assert.match(head(many), /units: RT_YAW_CCW x10/);
	const more = await s.run("act", { unit: "RT_YAW_CCW", n: 10 });
	assert.match(head(more), /refused: the gripper is already turned 150 deg about its yaw axis/);
});

test("--units-rt on a robot that declares no RT_* axis fails closed before the robot starts", async () => {
	const bare = await toyRobot({ "units-rt": "true" }, { yaw: 0.15 });
	assert.deepEqual(bare.active(), []);
	assert.match(bare.notes.join("\n"), /toy unavailable: --units-rt=true: this robot declares no RT_\* axis/);
	const empty = await toyRobot({ "units-rt": "true" }, { yaw: 0.15, rt: { stepRad: 0.1, axes: {} } });
	assert.deepEqual(empty.active(), []);
	// Without the flag it starts with ROTATE_*; with an axis it starts in RT mode.
	assert.ok((await toyRobot({}, { yaw: 0.15 })).active().includes("act"));
	const rt: UnitsSpec["rt"] = { stepRad: 0.1, axes: { yaw: [0, 0, 1] } };
	assert.ok((await toyRobot({ "units-rt": "true" }, { yaw: 0.15, rt })).active().includes("act"));
});

test("--units-rt swaps the turn vocabulary: ROTATE_* (v3) or RT_* (v5), never both", async () => {
	const rt: UnitsSpec["rt"] = { stepRad: Math.PI / 18, axes: { roll: [1, 0, 0], pitch: [0, 1, 0], yaw: [0, 0, 1] } };
	const v3 = await toyRobot({}, { yaw: 0.15, rt });
	const v3Act = v3.tools.get("act");
	assert.match(JSON.stringify(v3Act.parameters), /ROTATE_CW/);
	assert.match(v3Act.description, /ROTATE_\* turn it/);
	assert.match((await v3.emit("before_agent_start")).systemPrompt, /ROTATE_CW, ROTATE_CCW: turn/);
	assert.equal((v3.emitted.get(UNITS_EVENT) as UnitsHandle).rt, false);

	const v5 = await toyRobot({ "units-rt": "true", "units-plugins": "" }, { yaw: 0.15, rt });
	const act = v5.tools.get("act");
	const handle = v5.emitted.get(UNITS_EVENT) as UnitsHandle;
	assert.doesNotMatch(JSON.stringify(act.parameters), /ROTATE_/);
	assert.doesNotMatch(act.description, /ROTATE_/);
	assert.doesNotMatch((await v5.emit("before_agent_start")).systemPrompt, /ROTATE_/);
	// v5's 15 units: six moves, six turns, GRASP, RELEASE, DONE (and STOP, the harness's look).
	assert.deepEqual(
		handle.vocabulary.filter((u) => u !== "STOP"),
		["MV_FWD", "MV_BACK", "MV_LEFT", "MV_RIGHT", "MV_UP", "MV_DOWN", ...RT_UNITS, "GRASP", "RELEASE", "DONE"],
	);
	assert.equal(handle.rt, true);
	await assert.rejects(v5.run("act", { unit: "ROTATE_CW" }), /--units-rt replaces ROTATE_\* with the RT_\* turns/);
	await assert.rejects(handle.run({ unit: "ROTATE_CCW", operator: true }), /replaces ROTATE_/);
	assert.equal(v5.moves.length, 0);
	// The yaw cap is the one ROTATE_* use: 150 deg of RT_YAW_* in all.
	await v5.run("act", { unit: "RT_YAW_CW", n: 10 });
	const more = await v5.run("act", { unit: "RT_YAW_CW", n: 10 });
	assert.match(
		head(more),
		/RT_YAW_CW x5 of 10 \(stopped early\)\nRT_YAW_CW refused: .* turned -150 deg about its yaw axis/,
	);
});

/** Show-Harness's zero-shot plugin set (DEFAULT_PLUGINS). */
const ALL_PLUGINS = "recovery,auto_release,proprioception,variable_step,action_chunk,rotation,plan,mem_text";

test("no wrist view: variable_step and action_chunk off, rotation without compensation, no target_in_wrist, no wrist text", async () => {
	// --units-plugins auto: the robot's default set (Show-Harness's, all of ALL_PLUGINS) less what needs a wrist view.
	const f = await toyRobot({ "units-plugins": "auto" }, { yaw: Math.PI / 4, wrist: false });
	const props = f.tools.get("act").parameters.properties;
	assert.ok(!("target_in_wrist" in props), "act offers no target_in_wrist");
	assert.ok(!("plan" in props), "act offers no action_chunk plan");
	assert.match(
		f.notes.join("\n"),
		/no wrist view: variable_step, action_chunk off \(the robot's default plugins\), rotation keeps only its realign/,
	);
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.doesNotMatch(
		prompt.replaceAll("no wrist view", ""),
		/wrist|WRIST|ACTION PLAN|coarse/,
		"no wrist-view text beyond saying there is none, no variable_step / action_chunk rules",
	);
	assert.doesNotMatch(prompt, /\[\/?\w+\]/, "no section markers left");
	assert.match(prompt, /There is no wrist view: the third-person view is the only guide/);
	assert.match(prompt, /this robot has no wrist view\./, "the default views describe the third-person view alone");
	assert.match(prompt, /GRASP when the third-person view confirms the grasp point/);
	assert.match(prompt, /ROTATE_CW turns it counter-clockwise seen from above; ROTATE_CCW the opposite/);
	assert.match(prompt, /the first MV_UP turns the gripper back/, "rotation's realign stays");
	// 20 cm above the table with target_in_wrist false: still the fine step, and the ignored field is named.
	const r = await f.run("act", { unit: "MV_LEFT", target_in_wrist: false });
	assert.deepEqual(f.moves.at(-1)?.delta, [0, -0.02, 0]);
	assert.match(head(r), /target_in_wrist ignored: this robot has no wrist view/);
	assert.match(head(r), /each step moves ~2 cm\./, "no coarse step in the proprioception line");
	await f.run("act", { unit: "MV_UP" });
	assert.deepEqual(f.moves.at(-1)?.delta, [0, 0, 0.02], "MV_UP is not coarse either");
	await assert.rejects(
		f.run("act", { unit: "MV_FWD", plan: ["MV_FWD"] }),
		/action_chunk plugin, which is off: this robot has no wrist view/,
	);
	// A turned gripper: MV_* stay in the base frame (no wrist camera turned with it), holding MV_UP still realigns.
	await f.run("act", { unit: "ROTATE_CW", n: 2 });
	await f.run("act", { unit: "MV_FWD", target_in_wrist: true });
	assert.deepEqual(f.moves.at(-1)?.delta, [0.02, 0, 0]);
	await f.run("act", { unit: "GRASP" });
	assert.match(head(await f.run("act", { unit: "MV_UP" })), /MV_UP\(realign\)/);
	// The episode names what ran: every units_state entry and the robot result.
	const state = f.entries.filter((e) => e.customType === STATE_ENTRY).pop()?.data;
	assert.deepEqual(state.plugins, ["recovery", "auto_release", "proprioception", "rotation", "plan", "mem_text"]);
	assert.equal(state.wrist, false);
	await f.run("finish", { status: "failure", summary: "" });
	await f.emit("agent_start");
	await f.emit("agent_end");
	const result = f.entries.find((e) => e.customType === RESULT_ENTRY)?.data;
	assert.deepEqual(result.units_plugins, state.plugins);
	assert.equal(result.units_wrist_view, false);
	// The verifier is told the images carry no wrist view.
	const v = await toyRobot({ "units-verify": "true" }, { wrist: false, vlm: ['{"complete": true, "reason": "in"}'] });
	await v.emit("tool_result", { toolName: "act", content: (await v.run("act", { unit: "STOP" })).content });
	await v.emit("tool_call", { toolName: "finish", input: { status: "success", summary: "" } });
	const asked = JSON.stringify(v.asked[0]?.content ?? "");
	assert.match(asked, /third-person: this robot has no wrist view/);
});

test("no gripper (a stick): no GRASP / RELEASE units, recovery and auto_release off, no gripper text", async () => {
	const f = await toyRobot({ "units-plugins": ALL_PLUGINS }, { gripper: false, wrist: false });
	const units = f.tools.get("act").parameters.properties.unit.enum as string[];
	assert.ok(units.includes("MV_DOWN") && units.includes("DONE"));
	assert.ok(!units.includes("GRASP") && !units.includes("RELEASE"), "no gripper units");
	assert.match(f.tools.get("act").description, /\(this robot has no gripper\)/);
	assert.doesNotMatch(f.tools.get("act").description, /GRASP closes/);
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.doesNotMatch(prompt, /\[\/?\w+\]/, "no section markers left");
	assert.match(prompt, /This robot has NO gripper \(it holds a stick/);
	assert.doesNotMatch(prompt, /GRIPPER:|- GRASP: close the gripper|reopened automatically/);
	const state = f.entries.filter((e) => e.customType === STATE_ENTRY).pop()?.data;
	await f.run("act", { unit: "MV_DOWN" });
	const after = f.entries.filter((e) => e.customType === STATE_ENTRY).pop()?.data ?? state;
	assert.ok(!after.plugins.includes("recovery") && !after.plugins.includes("auto_release"));
	// A gripper robot keeps both units and the GRIPPER rules.
	const g = await toyRobot({ "units-plugins": ALL_PLUGINS });
	assert.ok((g.tools.get("act").parameters.properties.unit.enum as string[]).includes("GRASP"));
	assert.match((await g.emit("before_agent_start")).systemPrompt as string, /GRIPPER:\n- GRASP when/);
});

test("a wrist robot is unchanged: target_in_wrist, the wrist rules and every requested plugin", async () => {
	const f = await toyRobot({ "units-plugins": ALL_PLUGINS }, { yaw: Math.PI / 4 });
	const props = f.tools.get("act").parameters.properties;
	assert.ok("target_in_wrist" in props && "plan" in props);
	assert.equal(f.notes.length, 0, "no notice");
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.match(prompt, /WRIST CHECK/);
	assert.match(prompt, /Is the current step about grasping AND the target inside the wrist view\?/);
	assert.match(prompt, /GRASP when BOTH views confirm the grasp point/);
	assert.match(prompt, /so the scene turns clockwise in the wrist view/);
	assert.doesNotMatch(prompt, /no wrist view/);
	await f.run("act", { unit: "MV_LEFT", target_in_wrist: false });
	assert.deepEqual(f.moves.at(-1)?.delta, [0, -0.04, 0], "coarse while the target is not in the wrist view");
	const state = f.entries.filter((e) => e.customType === STATE_ENTRY).pop()?.data;
	assert.deepEqual(state.plugins, ALL_PLUGINS.split(","));
	assert.equal(state.wrist, true);
	// An explicit `wrist: true` is the default.
	const t = await toyRobot({ "units-plugins": ALL_PLUGINS }, { yaw: Math.PI / 4, wrist: () => true });
	assert.deepEqual(t.tools.get("act").parameters, f.tools.get("act").parameters);
});

test("the wrist view is read again once the robot started (a configuration the server reports)", async () => {
	let cameras = ["front", "wrist"];
	const f = await toyRobot(
		{ "units-plugins": "auto" },
		{
			wrist: () => cameras.includes("wrist"),
			onStart: () => {
				cameras = ["front"];
			},
		},
	);
	assert.ok(!("target_in_wrist" in f.tools.get("act").parameters.properties), "re-registered after the start");
	assert.match(f.notes.join("\n"), /no wrist view/);
	assert.doesNotMatch((await f.emit("before_agent_start")).systemPrompt, /WRIST CHECK/);
	// The next session's server streams a wrist camera again.
	const g = await toyRobot(
		{ "units-plugins": "auto" },
		{
			wrist: () => cameras.includes("wrist"),
			onStart: () => {
				cameras = ["front", "wrist"];
			},
		},
	);
	assert.ok("target_in_wrist" in g.tools.get("act").parameters.properties);
});

test("a wrist-view plugin named in --units-plugins on a robot without a wrist view refuses to start", async () => {
	for (const plugins of ["variable_step", "proprioception,action_chunk", ALL_PLUGINS]) {
		const f = await toyRobot({ "units-plugins": plugins }, { wrist: false });
		assert.deepEqual(f.active(), [], plugins);
		assert.match(
			f.notes.join("\n"),
			/unavailable: --units-plugins (variable_step|action_chunk)(, action_chunk)?: this robot configuration has no wrist view/,
		);
	}
	// Named without a wrist-view plugin, or on a robot with a wrist view, it starts.
	const turned = await toyRobot({ "units-plugins": "rotation,mem_text" }, { wrist: false, yaw: 0.15 });
	assert.deepEqual(turned.active(), ["act", "finish"]);
	assert.deepEqual((await toyRobot({ "units-plugins": "variable_step" })).active(), ["act", "finish"]);
});

test("mem_text's re-judge rule names the views the robot has", async () => {
	const rule = /re-judge the target's position from (.*) before moving again/;
	const wrist = (await (await toyRobot({})).emit("before_agent_start")).systemPrompt as string;
	assert.equal(rule.exec(wrist)?.[1], "both views");
	const none = (await (await toyRobot({}, { wrist: false })).emit("before_agent_start")).systemPrompt as string;
	assert.equal(rule.exec(none)?.[1], "the third-person view");
});

test("stage_control: a stage that used its step cap moves on; past the last stage no unit runs until a new plan", async () => {
	const f = await toyRobot({ "units-stage-steps": "3" });
	await f.run("plan", {
		stages: [
			{ motion: "MOVE", target: "cube", completion: "above the cube" },
			{ motion: "LIFT", target: "cube", completion: "cube lifted" },
		],
	});
	const r = head(await f.run("act", { unit: "MV_LEFT", n: 3 }));
	assert.match(r, /STAGE 1\/2 \[MOVE\].*; step 3 of 3/);
	const next = head(await f.run("act", { unit: "MV_LEFT", n: 5 }));
	assert.match(next, /STAGE 1 \[MOVE\] used its 3-step cap: the plan moves on/);
	assert.match(next, /used its 3-step cap: the plan moves on\.\nThat was the last planned stage/);
	assert.match(next, /x3 of 5 \(stopped early\)/);
	assert.equal(f.moves.length, 6);
	const refused = await f.run("act", { unit: "MV_UP" });
	assert.equal(refused.details.stage_cap_exceeded, true);
	assert.equal(f.moves.length, 6, "no unit runs past the last stage's cap");
	// A human's unit (GUMI, through the units handle) still runs, and a new plan resumes the agent.
	await (f.emitted.get(UNITS_EVENT) as UnitsHandle).run({ unit: "MV_UP", operator: true }, undefined);
	assert.equal(f.moves.length, 7);
	await f.run("plan", { stages: [{ motion: "PLACE", target: "bowl", completion: "cube in the bowl" }] });
	assert.match(head(await f.run("act", { unit: "MV_DOWN" })), /STAGE 3\/3 \[PLACE\].*step 1 of 3/);
	// 0 turns the cap off.
	const g = await toyRobot({ "units-stage-steps": "0" });
	await g.run("plan", { stages: [{ motion: "MOVE", target: "cube", completion: "above" }] });
	assert.doesNotMatch(head(await g.run("act", { unit: "MV_LEFT", n: 10 })), /cap|step \d+ of/);
});

test("stage_control: an empty or lost grasp rolls the plan back to its GRASP stage; an unverified GRASP done restarts it", async () => {
	let closeWidth = 0.001;
	const f = await toyRobot({}, { onClose: () => closeWidth });
	await f.run("plan", {
		stages: [
			{ motion: "GRASP", target: "cube", completion: "cube between the fingers" },
			{ motion: "LIFT", target: "cube", completion: "cube lifted" },
		],
	});
	// GRASP done without a hold: refused, the stage restarts.
	const refused = await f.run("plan", { done: true });
	assert.equal(refused.details.unverified_grasp, true);
	assert.match(refused.content[0].text, /done refused: stage 1 \[GRASP\] is not verified/);
	// An empty close: recovery reopens, and the plan stays at (or rolls back to) the GRASP stage.
	const empty = head(await f.run("act", { unit: "GRASP" }));
	assert.match(empty, /Plan rolled back to stage 1 \[GRASP\]/);
	closeWidth = 0.03;
	await f.run("act", { unit: "GRASP" });
	assert.match((await f.run("plan", { done: true })).content[0].text, /> 2\. \[LIFT\]/);
	// The object slips out during LIFT: auto_release reopens and the plan rolls back to GRASP.
	f.setWidth(0.0005);
	const lost = head(await f.run("act", { unit: "MV_UP" }));
	assert.match(lost, /Recovery: Grasp lost/);
	assert.match(lost, /Plan rolled back to stage 1 \[GRASP\]/);
	assert.match(lost, /STAGE 1\/2 \[GRASP\]/);
});

test("a paired act step drives both arms at once through applyPair, else one after the other", async () => {
	const pairs: Move[][] = [];
	const f = await toyRobot({ "units-plugins": "proprioception" }, { arms: ["left", "right"] });
	const schema = JSON.stringify(f.tools.get("act").parameters);
	assert.match(schema, /"other"/);
	const seq = head(await f.run("act", { unit: "MV_LEFT", arm: "left", other: "MV_UP", n: 2 }));
	assert.match(seq, /^units: L:MV_LEFT\+R:MV_UP x2\n/);
	assert.match(seq, /one after the other/);
	assert.deepEqual(
		f.moves.map((m) => [m.arm, m.delta]),
		[
			["left", [0, -0.02, 0]],
			["right", [0, 0, 0.02]],
			["left", [0, -0.02, 0]],
			["right", [0, 0, 0.02]],
		],
	);
	// STILL on the other arm is a one-arm step; both STILL is a hold.
	await f.run("act", { unit: "GRASP", arm: "right", other: "STILL" });
	assert.deepEqual(f.moves.at(-1), { delta: [0, 0, 0], yaw: 0, gripper: "close", arm: "right" });
	assert.match(head(await f.run("act", { unit: "STILL", arm: "left", other: "STILL" })), /STILL/);
	await assert.rejects(f.run("act", { unit: "DONE", arm: "left", other: "MV_UP" }), /cannot run in a paired step/);
	// With applyPair the pair is one command.
	const g = fakePi({ units: true, "units-plugins": "" });
	defineRobot(g.pi, {
		name: "pair",
		task: [],
		keepImages: 2,
		start: async () => ["finish"],
		result: () => ({}),
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
			result: (p) => ({ content: [{ type: "text", text: p.status }], details: p }),
		},
		units: {
			vectors: VECTORS,
			stepM: 0.02,
			arms: ["left", "right"],
			apply: async () => {
				throw new Error("apply must not run for a pair");
			},
			applyPair: async (moves) => {
				pairs.push(moves);
				return { content: [{ type: "text", text: "obs" }], details: {} };
			},
		},
	});
	await g.emit("session_start");
	const r = (await g.run("act", { unit: "MV_FWD", arm: "right", other: "RELEASE" })) as any;
	assert.match(r.content[0].text, /^units: R:MV_FWD\+L:RELEASE x1/);
	assert.deepEqual(
		pairs[0].map((m) => [m.arm, m.delta, m.gripper]),
		[
			["right", [0.02, 0, 0], null],
			["left", [0, 0, 0], "open"],
		],
	);
});

test("coords (experimental): DIRECTION and the attention rules in base-frame axis terms", async () => {
	const f = await toyRobot({ "units-plugins": "coords,mem_text" });
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.match(prompt, /DIRECTION:\nUse the robot's right-handed base coordinate system/);
	assert.match(prompt, /- MV_FWD -> move along \+x\n- MV_BACK -> move along -x\n- MV_LEFT -> move along -y/);
	assert.match(prompt, /After grasping, MV_UP \(\+z\) clear of the table BEFORE any horizontal move/);
	assert.doesNotMatch(prompt, /Is the current step about grasping/, "the image-direction rules are replaced");
	assert.match(prompt, /\nGRIPPER:\n/);
	const off = (await (await toyRobot({ "units-plugins": "mem_text" })).emit("before_agent_start")).systemPrompt;
	assert.doesNotMatch(off, /right-handed base coordinate system|move along \+x/);
});

test("mcq (experimental): act answers with an option letter, mapped back to its unit", async () => {
	const f = await toyRobot({ "units-plugins": "mcq,mem_text" });
	const unit = f.tools.get("act").parameters.properties.unit;
	const letters = (unit.enum ?? unit.anyOf?.map((o: any) => o.const)) as string[];
	assert.equal(letters[0], "A");
	assert.ok(!letters.includes("MV_LEFT"));
	assert.match(unit.description, /A\) MV_FWD {2}B\) MV_BACK {2}C\) MV_LEFT/);
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.match(prompt, /ANSWER BY LETTER: `act`'s `unit` is the option letter .*C\) MV_LEFT/);
	const r = await f.run("act", { unit: "C" });
	assert.deepEqual(f.moves[0].delta, [0, -0.02, 0]);
	assert.match(
		head(r),
		/^units: MV_LEFT x1\n[\s\S]*Recent moves, newest first: MV_LEFT/,
		"results keep the unit names",
	);
	await assert.rejects(f.run("act", { unit: "Z" }), /Z is not an option/);
	// mcq and a letters ablation both own the answer alphabet: refused before the robot starts.
	const both = await toyRobot({ "units-plugins": "mcq,action_ablation", "units-ablation": "letters" });
	assert.deepEqual(both.active(), []);
	assert.match(both.notes.join("\n"), /mcq and action_ablation letters modes/);
});

test("action_ablation (experimental): letters symbolizes the six directions everywhere the model reads", async () => {
	const f = await toyRobot({
		"units-plugins": "action_ablation,mem_text,proprioception",
		"units-ablation": "letters",
	});
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.doesNotMatch(prompt, /\bMV_(?:FWD|BACK|LEFT|RIGHT|UP|DOWN)\b/);
	assert.match(prompt, /ACT_C \/ ACT_D move toward the image left \/ right/, "letters keeps the explanations");
	const enumOf = (s: any) => (s.enum ?? s.anyOf?.map((o: any) => o.const)) as string[];
	const unit = enumOf(f.tools.get("act").parameters.properties.unit);
	assert.ok(unit.includes("ACT_A") && unit.includes("GRASP") && !unit.includes("MV_FWD"));
	assert.doesNotMatch(f.tools.get("act").description, /\bMV_FWD\b/);
	const r = head(await f.run("act", { unit: "ACT_E", n: 2 }));
	assert.deepEqual(f.moves[0].delta, [0, 0, 0.02]);
	assert.match(r, /^units: ACT_E x2\n/);
	assert.match(r, /Recent moves, newest first: ACT_E, ACT_E/);
	assert.equal(f.entries.filter((e) => e.customType === STATE_ENTRY).at(-1)?.data.ablation.mode, "letters");
	// A missing or unknown setting fails closed; a setting without the plugin too.
	for (const flags of [
		{ "units-plugins": "action_ablation" },
		{ "units-plugins": "action_ablation", "units-ablation": "shuffled" },
		{ "units-plugins": "mem_text", "units-ablation": "bare" },
	]) {
		const g = await toyRobot(flags);
		assert.deepEqual(g.active(), [], JSON.stringify(flags));
	}
});

test("action_ablation (experimental): bare drops every direction explanation and the pair hints, keeps the names", async () => {
	const f = await toyRobot({ "units-plugins": "action_ablation,mem_text", "units-ablation": "bare" });
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.match(prompt, /No description of what any movement unit does is provided/);
	assert.doesNotMatch(prompt, /toward the image|move the gripper about|Is the current step about grasping/);
	assert.doesNotMatch(prompt, /\(MV_LEFT \/ MV_RIGHT, MV_FWD \/ MV_BACK\)/);
	assert.match(prompt, /- MV_FWD, MV_BACK, MV_LEFT, MV_RIGHT, MV_UP, MV_DOWN: movement units/);
	await f.run("act", { unit: "MV_LEFT" });
	assert.deepEqual(f.moves[0].delta, [0, -0.02, 0]);
});

test("action_ablation (experimental): letters_blind reviews each blind move with its before frame and keeps the model's own table", async () => {
	const f = await toyRobot(
		{ "units-plugins": "action_ablation,mem_text,proprioception", "units-ablation": "letters_blind" },
		{},
	);
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.doesNotMatch(prompt, /\bMV_(?:FWD|BACK|LEFT|RIGHT|UP|DOWN)\b/, "no line names a direction");
	assert.match(prompt, /WHICH symbol is WHICH direction is NOT told/);
	assert.doesNotMatch(prompt, /If height >/);
	// The first act has no before frame: no review.
	const first = await f.run("act", { unit: "STOP" });
	assert.doesNotMatch(head(first), /REVIEW/);
	assert.match(head(first), /ACT_F: \(unknown\)/);
	const r = await f.run("act", { unit: "ACT_F" });
	assert.deepEqual(f.moves.at(-1)?.delta, [0, 0, -0.02]);
	assert.match(head(r), /REVIEW YOUR LAST ACTION: you just executed ACT_F/);
	assert.doesNotMatch(head(r), /If height >|MV_DOWN/);
	const images = r.content.filter((c: any) => c.type === "image").map((c: any) => c.data);
	assert.deepEqual(images, ["m2", "m1"], "the frame from before ACT_F rides last");
	// The robot's own text (its command, whose delta names the direction) never reaches the model (#26).
	assert.deepEqual(r.content.filter((c: any) => c.type === "text").length, 1, "only the funnelled units block");
	// GUMI still gets the robot's text (its labels and state JSON) through details.robot_text (U5).
	assert.deepEqual(r.details.robot_text, ["obs"]);
	// Only the reviewed symbol's note is recorded.
	const next = await f.run("act", {
		unit: "ACT_E",
		note: "NOTE[ACT_A]: guess. NOTE[ACT_F]: lowered the gripper. It went down a lot",
	});
	assert.match(head(next), /Recorded in your table: ACT_F: lowered the gripper\./);
	assert.match(head(next), /ACT_A: \(unknown\)/);
	const rec = f.entries.filter((e) => e.customType === STATE_ENTRY).at(-1)?.data.ablation;
	assert.deepEqual(rec.note_history, [{ symbol: "ACT_F", note: "lowered the gripper." }]);
	assert.equal(rec.symbols, undefined, "the blind record never carries the true mapping");
});

test("point: each mark is drawn alone, checked by a side VLM call and corrected, at most --units-point-verify rounds", async () => {
	const located: [number, number][][] = [];
	const point: UnitsSpec["point"] = {
		cameras: ["agentview"],
		locate: async (_camera, pts) => {
			located.push(pts);
			return { image: Buffer.from(`img${located.length}`), xyz: pts.map(([y, x]) => [x, y, 0]) };
		},
	};
	const f = await toyRobot(
		{ "units-plugins": "point" },
		{
			point,
			vlm: [
				// bowl rim: off, corrected; then on target.
				'{"present":true,"on_target":false,"why":"on the table","point":[420,610]}',
				'{"present":true,"on_target":true,"why":"on the rim","point":[420,610]}',
				// place spot: garbage keeps it.
				"no idea",
			],
		},
	);
	const r = await f.run("point", {
		camera: "agentview",
		points: [
			{ label: "bowl rim", yx: [400, 600] },
			{ label: "place spot", yx: [100, 200] },
		],
	});
	// Each check marks one point; the final call marks them all.
	assert.deepEqual(located, [
		[[0.4, 0.6]],
		[[0.42, 0.61]],
		[[0.1, 0.2]],
		[
			[0.42, 0.61],
			[0.1, 0.2],
		],
	]);
	assert.match(
		f.asked[0].content[0].text,
		/ROLE: AffordanceVerifier\nTASK: put the cube in the bowl\nINTENDED POINT: bowl rim/,
	);
	assert.equal(f.asked[0].content[1].data, Buffer.from("img1").toString("base64"));
	const [rim, spot] = r.details.points;
	assert.deepEqual(rim.point, [420, 610]);
	assert.deepEqual(rim.asked, [400, 600]);
	assert.equal(rim.verified, true);
	assert.equal(rim.check_calls, 2);
	assert.deepEqual(spot.point, [100, 200]);
	assert.equal(spot.verified, false);
	assert.equal(spot.check_calls, 1);
	// Two rounds at most: a point corrected twice keeps the last correction, unverified.
	const g = await toyRobot(
		{ "units-plugins": "point" },
		{
			point,
			vlm: [
				'{"present":true,"on_target":false,"why":"a","point":[10,10]}',
				'{"present":true,"on_target":false,"why":"b","point":[20,20]}',
				'{"present":true,"on_target":true,"why":"c","point":[20,20]}',
			],
		},
	);
	const two = await g.run("point", { camera: "agentview", points: [{ label: "cube", yx: [0, 0] }] });
	assert.deepEqual(two.details.points[0].point, [20, 20]);
	assert.equal(two.details.points[0].verified, false);
	assert.equal(g.asked.length, 2);
	// 0 turns the check off: one locate, no side call.
	located.length = 0;
	const h = await toyRobot({ "units-plugins": "point", "units-point-verify": "0" }, { point });
	const off = await h.run("point", { camera: "agentview", points: [{ label: "cube", yx: [500, 500] }] });
	assert.equal(located.length, 1);
	assert.equal(h.asked.length, 0);
	assert.equal(off.details.points[0].verified, undefined);
});

test("point: the way from the gripper to a mark is given in the arm's own units, and follows the gripper", async () => {
	const point: UnitsSpec["point"] = {
		cameras: ["agentview"],
		// The toy gripper starts at [0.5, 0, 0.2]; MV_LEFT is -y.
		locate: async (_camera, pts) => ({ xyz: pts.map(([y]) => (y > 0.9 ? null : [0.486, -0.071, 0.196])) }),
	};
	const f = await toyRobot({ "units-plugins": "proprioception,point", "units-point-verify": "0" }, { point });
	const r = await f.run("point", {
		camera: "agentview",
		points: [
			{ label: "can", yx: [500, 500] },
			{ label: "sky", yx: [950, 500] },
		],
	});
	assert.equal(r.details.points[0].from_gripper, "MV_BACK 1.4 cm, MV_LEFT 7.1 cm", "0.4 cm down is left out");
	assert.equal("from_gripper" in r.details.points[1], false, "no depth, no way");
	const moved = head(await f.run("act", { unit: "MV_LEFT", n: 4 }));
	assert.match(
		moved,
		/Point can .*xyz \[0\.486, -0\.071, 0\.196\] m; from the gripper: MV_BACK 1\.4 cm, MV_RIGHT 0\.9 cm$/m,
	);
	assert.match(moved, /Point sky .*: no depth$/m);
	const near = await toyRobot(
		{ "units-plugins": "point", "units-point-verify": "0" },
		{ point: { cameras: ["agentview"], locate: async () => ({ xyz: [[0.501, 0, 0.203]] }) } },
	);
	const at = await near.run("point", { camera: "agentview", points: [{ label: "cube", yx: [1, 1] }] });
	assert.equal(at.details.points[0].from_gripper, "within 0.5 cm");
});

test("the units' point records proposed keypoints and what the robot's locate provides, and no Molmo, which a robot's Molmo point records", async () => {
	// The shared manifest entry named point is Molmo's. LIBERO's manifest declares it because the units' point plugin
	// registers its tool under that name (LIBERO's Molmo is molmo_point); ./fixtures/manifests/toypoint.json does too.
	// The marks are the planner's; LIBERO's locate turns each into world xyz through its depth map, and says so.
	const point: UnitsSpec["point"] = {
		cameras: ["agentview"],
		locate: async () => ({ xyz: [] }),
		provides: ["obs/back_project"],
	};
	/**
	 * Whether the episode's tools had a point, and whether its result lists Molmo, the back-projection and the
	 * keypoint proposer; the last follows the result's units_plugins.
	 */
	const episode = async (f: Awaited<ReturnType<typeof toyRobot>>) => {
		const active = f.active().includes("point");
		await f.emit("agent_start");
		await f.emit("session_shutdown");
		const result = f.entries.find((e) => e.customType === RESULT_ENTRY)?.data;
		assert.equal(result.units_plugins.includes("point"), result.modules.includes("obs/keypoints:vlm"));
		assert.ok(!result.modules.includes("obs/keypoints"), "the implementation is named");
		return [
			active,
			...["obs/pointing:molmo", "obs/back_project", "obs/keypoints:vlm"].map((m) => result.modules.includes(m)),
		];
	};
	const pure = await episode(await toyRobot({ "units-plugins": "point" }, { point, manifest: "toypoint" }));
	const both = await episode(
		await toyRobot({ units: "both", "units-plugins": "point" }, { point, manifest: "toypoint" }),
	);
	// The plugin off: the spec is there, the tool is not.
	const off = await episode(await toyRobot({ "units-plugins": "" }, { point, manifest: "toypoint" }));
	// Molmo's point is mounted only when its server answers: the stand-in answers for it.
	const molmo = await episode(
		await toyRobot({ units: "both", "units-plugins": "", molmo: SAM3 }, { molmoPoint: true, manifest: "toypoint" }),
	);
	// point named for a robot with no point spec: the units mode drops it, and the run records no keypoints.
	const dropped = await episode(await toyRobot({ "units-plugins": "plan,point" }, { manifest: "toypoint" }));
	// A point spec that says nothing of its locate: the marks are proposed all the same.
	const bare = await episode(
		await toyRobot(
			{ "units-plugins": "point" },
			{ point: { cameras: point.cameras, locate: point.locate }, manifest: "toypoint" },
		),
	);
	// The side check is optional: with --units-point-verify 0 no side call is made, and the marks are the planner's
	// proposals all the same. Both runs record the same modules, and the rounds are in each one's params.
	const rounds = async (n: string) => {
		const f = await toyRobot(
			{ "units-plugins": "point", "units-point-verify": n },
			{
				point: { ...point, locate: async () => ({ image: Buffer.from("img"), xyz: [[0, 0, 0]] }) },
				manifest: "toypoint",
				vlm: ['{"present":true,"on_target":true,"why":"on the cube"}'],
			},
		);
		await f.run("point", { camera: "agentview", points: [{ label: "cube", yx: [500, 500] }] });
		await f.emit("agent_start");
		await f.emit("session_shutdown");
		const result = f.entries.find((e) => e.customType === RESULT_ENTRY)?.data;
		return {
			modules: result.modules as string[],
			verify: result.params["units-point-verify"],
			asked: f.asked.length,
		};
	};
	const [none, two] = [await rounds("0"), await rounds("2")];
	assert.deepEqual(none.modules, two.modules);
	assert.ok(none.modules.includes("obs/keypoints:vlm"));
	assert.deepEqual([none.asked, none.verify], [0, "0"]);
	assert.deepEqual([two.asked, two.verify], [1, "2"]);
	assert.deepEqual(
		[pure, both, off, molmo, dropped, bare],
		[
			[true, false, true, true],
			[true, false, true, true],
			[false, false, false, false],
			[true, true, false, false],
			[false, false, false, false],
			[true, false, false, true],
		],
	);
});

/** A fake humanoid with three units: WALK (enum speed), TURN (degrees, clamped), STOP (terminal). */
const HUMANOID: CustomUnit[] = [
	{
		name: "WALK",
		description: "walk forward 0.5 s",
		param: { name: "speed", kind: "enum", values: ["slow", "normal", "fast"], default: "normal" },
	},
	{
		name: "TURN",
		description: "turn in place, left positive",
		param: { name: "degree", kind: "number", min: -120, max: 120, unit: "deg" },
	},
	{ name: "STOP", description: "stand still and end the episode", terminal: true },
];
async function humanoid(flags: Record<string, unknown> = {}, o: { vlm?: (string | Error)[] } = {}) {
	const f = fakePi({ units: true, "units-plugins": "auto", ...flags }, o.vlm);
	const ran: [string, string | number | undefined][] = [];
	defineRobot(f.pi, {
		name: "humanoid",
		task: [],
		keepImages: 2,
		start: async () => ["navigate", "finish"],
		result: () => ({}),
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
			result: (p) => ({ content: [{ type: "text", text: p.status }], details: p }),
		},
		units: {
			views: "One first-person head camera image.",
			instruction: () => "find the chair and sit on it",
			state: async () => ({ position: [1, 2] }),
			vocabulary: {
				units: HUMANOID,
				run: async (unit, param) => {
					ran.push([unit, param]);
					return {
						content: [
							{ type: "text", text: "obs" },
							{ type: "image", data: `h${ran.length}`, mimeType: "image/png" },
						],
						details: unit === "STOP" ? { terminated: true } : {},
					};
				},
				keys: { KeyW: { unit: "WALK", param: "normal" }, KeyA: { unit: "TURN", param: 30 } },
			},
		},
	});
	await f.emit("session_start");
	return { ...f, ran };
}

test("custom vocabulary: act's schema, parameter checks (enum, clamp, default, required), n and the terminal unit", async () => {
	const f = await humanoid();
	const params = f.tools.get("act").parameters.properties;
	const names = (params.unit.enum ?? params.unit.anyOf?.map((o: any) => o.const)) as string[];
	assert.deepEqual(names, ["WALK", "TURN", "STOP"]);
	assert.match(
		params.param.description,
		/WALK speed: slow \| normal \| fast, default normal; TURN degree: -120\.\.120 deg/,
	);
	assert.equal(params.target_in_wrist, undefined);
	assert.match(head(await f.run("act", { unit: "WALK", param: "fast", n: 2 })), /^units: WALK\(fast\) x2\n/);
	const turned = await f.run("act", { unit: "TURN", param: 200 });
	assert.equal(turned.details.executed, "TURN(120)", "the unit as it ran, for GUMI's record");
	const clamped = head(turned);
	assert.match(clamped, /^units: TURN\(120\) x1\nTURN: degree 200 clamped to 120 deg \(-120\.\.120\)/);
	assert.match(head(await f.run("act", { unit: "WALK" })), /speed defaulted to normal/);
	assert.match(head(await f.run("act", { unit: "TURN(-45)" })), /^units: TURN\(-45\) x1/, "GUMI's NAME(param) form");
	assert.match(head(await f.run("act", { unit: "WALK" })), /State: \{"position":\[1,2\]\}/);
	await assert.rejects(f.run("act", { unit: "TURN" }), /TURN needs its degree/);
	await assert.rejects(f.run("act", { unit: "WALK", param: "run" }), /must be one of slow, normal, fast/);
	await assert.rejects(f.run("act", { unit: "STOP", n: 2 }), /cannot repeat/);
	await assert.rejects(f.run("act", { unit: "MV_FWD" }), /not a unit of this robot/);
	assert.deepEqual(f.ran, [
		["WALK", "fast"],
		["WALK", "fast"],
		["TURN", 120],
		["WALK", "normal"],
		["TURN", -45],
		["WALK", "normal"],
	]);
	const stop = head(await f.run("act", { unit: "STOP" }));
	assert.match(stop, /STOP ended the episode: call finish/);
	assert.match(head(await f.run("act", { unit: "WALK" })), /the episode already ended/);
	assert.equal(f.ran.length, 7);
	// mem_text keeps the units with their parameter.
	const states = f.entries.filter((e) => e.customType === STATE_ENTRY);
	assert.deepEqual(states.at(-1)?.data.recent.slice(-3), ["TURN(-45)", "WALK(normal)", "STOP"]);
});

test("custom vocabulary: arm plugins are off (named ones refuse to start); plan, verify, stateless and mem_text stay", async () => {
	const f = await humanoid();
	assert.deepEqual(f.active(), ["act", "plan", "finish"]);
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.match(prompt, /^You are the controller of a robot\. /);
	assert.match(prompt, /- WALK \(`param` speed: slow \| normal \| fast, default normal\): walk forward 0\.5 s\n/);
	assert.match(prompt, /- STOP: stand still and end the episode It ends the episode\./);
	assert.doesNotMatch(prompt, /MV_|GRASP:|the gripper about|DIRECTION:|GRIPPER:|Start with `act` STOP/);
	assert.match(prompt, /ATTENTION:\n- DONE only when/);
	assert.match(prompt, /VIEWS:\nOne first-person head camera image\./);
	assert.match(prompt, /PLAN \(`plan`\)/);
	for (const plugins of ["recovery", "point,plan", "variable_step", "action_chunk", "rotation", "coords"]) {
		const g = await humanoid({ "units-plugins": plugins });
		assert.deepEqual(g.active(), [], plugins);
		assert.match(g.notes.join("\n"), /declares its own action vocabulary/, plugins);
	}
	assert.deepEqual((await humanoid({ "units-rt": "true" })).active(), []);
	assert.deepEqual((await humanoid({ "units-plugins": "plan,mem_text", "units-ablation": "bare" })).active(), []);
	// The verifier checks without a gripper retreat.
	const v = await humanoid({ "units-verify": "true" }, { vlm: ['{"complete":true,"reason":"seated"}'] });
	await v.run("act", { unit: "WALK" });
	const r = await v.emit("tool_call", { toolName: "finish", input: { status: "success", summary: "sat" } });
	assert.equal(r, undefined, "a complete verdict lets finish through");
	assert.deepEqual(v.ran, [["WALK", "normal"]], "no MV_UP retreat");
	const entry = v.entries.find((e) => e.customType === VERIFY_ENTRY)?.data;
	assert.deepEqual(entry.retreat, [{ skipped: "the robot's own vocabulary: no gripper to lift" }]);
});

test("custom vocabulary: the units handle publishes the names and GUMI keys; teleop records the unit with its parameter", async () => {
	const f = await humanoid();
	const h = f.emitted.get(UNITS_EVENT) as UnitsHandle;
	assert.deepEqual(h.vocabulary, ["WALK", "TURN", "STOP"]);
	assert.deepEqual(h.keys, { KeyW: "WALK(normal)", KeyA: "TURN(30)" });
	const r = await h.run({ unit: "TURN(30)", operator: true });
	assert.match((r.content[0] as any).text, /^units: TURN\(30\) x1/);
	assert.deepEqual(f.ran.at(-1), ["TURN", 30]);
	// A robot without a vocabulary must declare the arm's fields.
	assert.throws(
		() =>
			defineRobot(fakePi({ units: true }).pi, {
				name: "broken",
				task: [],
				keepImages: 2,
				start: async () => [],
				result: () => ({}),
				finish: {
					description: "finish",
					parameters: Type.Object({}),
					result: () => ({ content: [], details: {} }),
				},
				units: { stepM: 0.02 },
			}),
		/either its own `vocabulary` or the arm's/,
	);
});

test("stage_control counts steps per arm: one arm's units do not use the other arm's stage cap (#27)", async () => {
	const f = await toyRobot({ "units-stage-steps": "2" }, { arms: ["left", "right"] });
	await f.run("plan", {
		stages: [
			{ motion: "MOVE", target: "cloth", completion: "done", arm: "left" },
			{ motion: "LIFT", target: "cloth", completion: "up", arm: "left" },
		],
	});
	await f.run("act", { unit: "MV_UP", arm: "right", n: 3 });
	const r = head(await f.run("act", { unit: "MV_UP", arm: "left" }));
	assert.match(r, /STAGE 1\/2 \[MOVE\] \(left arm\).*step 1 of 2/, "the right arm's units did not count");
	const next = head(await f.run("act", { unit: "MV_UP", arm: "left", n: 2 }));
	assert.match(next, /used its 2-step cap/);
});

test("reach keeps its target above the table and completes a REACH stage without grasping", async () => {
	const instruction = "Move the gripper to the floating red target, not the puck on the table.";
	const f = await toyRobot({}, { instruction });
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.ok(prompt.includes(`TASK: ${instruction}`));
	assert.match(prompt, /For reaching, plan REACH/);
	await f.run("plan", {
		stages: [{ motion: "REACH", target: "floating red target", completion: "gripper at target" }],
	});
	const r = head(await f.run("act", { unit: "MV_UP" }));
	assert.match(r, /22\.0 cm above the table/);
	assert.doesNotMatch(r, /MV_DOWN first|Holding an object/);
	assert.ok(r.includes(`TASK: ${instruction}`));
	await f.run("plan", { done: true });
	assert.match(head(await f.run("act", { unit: "STOP" })), /all planned stages are done/);
	assert.ok(f.moves.every((m) => m.gripper === null));
});

test("an empty close reports the command and measured width without claiming a hold", async () => {
	const f = await toyRobot({ "units-plugins": "proprioception" }, { onClose: () => 0.001 });
	const r = head(await f.run("act", { unit: "GRASP" }));
	assert.match(r, /width 0\.1 cm, commanded CLOSE/);
	assert.doesNotMatch(r, /Holding an object|descend only to place/);
});

test("a hold-at-goal plan finishes with the gripper closed and no release stage", async () => {
	const f = await toyRobot({}, { instruction: "Hold the cube at the green goal sphere and stay still." });
	const prompt = (await f.emit("before_agent_start")).systemPrompt as string;
	assert.match(prompt, /for holding at a goal, end with HOLD/);
	assert.match(prompt, /A close command and gripper width alone do not prove an object is held/);
	await f.run("plan", {
		stages: [{ motion: "HOLD", target: "goal sphere", completion: "cube centered at goal and still" }],
	});
	await f.run("act", { unit: "GRASP" });
	await f.run("plan", { done: true });
	assert.match(head(await f.run("act", { unit: "STOP" })), /all planned stages are done/);
	assert.ok(f.moves.every((m) => m.gripper !== "open"));
});

test("act says what ran: `executed` is the unit behind an mcq letter, `ran` the count, 0 and ` not run: ` when nothing moved (U1, U6)", async () => {
	const f = await toyRobot({ "units-plugins": "mcq,mem_text" });
	const r = await f.run("act", { unit: "C", n: 2 });
	assert.deepEqual([r.details.unit, r.details.executed, r.details.ran], ["MV_LEFT", "MV_LEFT", 2]);
	// A repeat cut short by a blocked move counts what ran, not what was asked.
	const b = await toyRobot({}, { blocked: true });
	const cut = await b.run("act", { unit: "MV_DOWN", n: 3 });
	assert.deepEqual([cut.details.executed, cut.details.ran], ["MV_DOWN", 1]);
	// A paired step or a chunk of different units has no single executed unit, only the count.
	const pair = await toyRobot({}, { arms: ["left", "right"] });
	const both = await pair.run("act", { unit: "MV_UP", arm: "left", other: "MV_DOWN" });
	assert.deepEqual([both.details.executed, both.details.ran], [undefined, 1]);
	// A robot's own vocabulary: the plan's last stage used its cap, so the next unit never reaches the
	// robot; the result says ` not run: ` (GUMI's halt marker) and carries no `executed`.
	const h = await humanoid({ "units-plugins": "plan,mem_text", "units-stage-steps": "1" });
	await h.run("plan", { stages: [{ motion: "FIND", target: "chair", completion: "chair in view" }] });
	const walked = await h.run("act", { unit: "WALK" });
	assert.deepEqual([walked.details.executed, walked.details.ran], ["WALK(normal)", 1]);
	const none = await h.run("act", { unit: "WALK" });
	assert.match(head(none), /^units: WALK\(normal\) not run: 0 of 1\n/);
	assert.doesNotMatch(head(none), /ended the episode/);
	assert.deepEqual([none.details.executed, none.details.ran], [undefined, 0]);
	assert.equal(h.ran.length, 1, "the robot was not asked to move");
	// The arm's units refused at the first tick say the same.
	const turned = await toyRobot({ "units-plugins": "" }, { yaw: 0.3 });
	await turned.run("act", { unit: "ROTATE_CW", n: 10 });
	const over = await turned.run("act", { unit: "ROTATE_CW", n: 10 });
	assert.match(head(over), /^units: ROTATE_CW not run: 0 of 10\n/);
	assert.deepEqual([over.details.executed, over.details.ran], [undefined, 0]);
});

// ---- the session's arms: a robot that knows them only after the load (a function over its task, as robosuite's) ----

const TWO = ["left", "right"];
const publishedArms = (f: { emitted: Map<string, unknown> }) => [...(f.emitted.get(UNITS_EVENT) as UnitsHandle).arms];
const actArms = (f: { tools: Map<string, any> }) => f.tools.get("act").parameters.properties.arm?.enum;

test("the published handle names the session's arms: the ones act's schema names, whatever the load knew", async () => {
	let arms: string[] | undefined;
	const f = await toyRobot({}, { arms: () => arms });
	assert.deepEqual([actArms(f), publishedArms(f)], [undefined, []]);
	// Further session starts on the same load (stricter than pi, which rebuilds the runtime for a new session): a
	// two-arm task, a one-arm task again, then two arms of other names.
	for (const next of [TWO, undefined, ["robot0", "robot1"]]) {
		arms = next;
		await f.emit("session_start");
		assert.deepEqual([actArms(f), publishedArms(f)], [next, next ?? []]);
	}
});

test("the finish check reads the session's arms: it names the arm that still holds, lifts each open gripper by name and asks about both arms", async () => {
	let arms: string[] | undefined;
	const yes = '{"complete": true, "reason": "the cube is in the bowl"}';
	const claim = { toolName: "finish", input: { status: "success", summary: "" } };
	const f = await toyRobot({}, { arms: () => arms, vlm: [yes, yes] });
	arms = TWO;
	await f.emit("session_start");
	await f.run("plan", { stages: [{ motion: "PLACE", target: "bowl", completion: "cube in the bowl", arm: "left" }] });
	const grasp = await f.run("act", { unit: "GRASP", arm: "left" });
	await f.emit("tool_result", { toolName: "act", content: grasp.content });
	// --units-verify auto is on for two arms: a success claim while the left gripper holds is refused, by name.
	const held = await f.emit("tool_call", claim);
	assert.equal(held?.block, true);
	assert.match(held.reason, /^finish refused: the gripper \(left arm\) is still closed on the object\./);
	assert.deepEqual([f.asked.length, f.moves.length], [0, 1], "no verifier call and no lift while holding");
	const refusal = f.entries.filter((e) => e.customType === VERIFY_ENTRY).at(-1)?.data;
	assert.deepEqual([refusal.refused, refusal.holding], ["holding", ["left"]]);
	// Released: each open gripper lifts under its own name, left then right, and the prompt speaks of two arms.
	await f.run("act", { unit: "RELEASE", arm: "left" });
	let before = f.moves.length;
	assert.equal(await f.emit("tool_call", claim), undefined);
	assert.deepEqual(
		f.moves.slice(before).map((m) => [m.arm, m.delta[2], m.retreat]),
		[...Array(5).fill(["left", 0.02, true]), ...Array(5).fill(["right", 0.02, true])],
	);
	assert.match(f.asked[0].content[0].text, /Both robot arms have finished their plans\./);
	assert.match(f.asked[0].content[0].text, /then the wrist views/);
	// No placement plan and the right gripper closed: no refusal for holding, and only the left arm lifts.
	await f.emit("session_start");
	const hold = await f.run("act", { unit: "GRASP", arm: "right" });
	await f.emit("tool_result", { toolName: "act", content: hold.content });
	before = f.moves.length;
	assert.equal(await f.emit("tool_call", claim), undefined);
	assert.deepEqual(
		f.moves.slice(before).map((m) => m.arm),
		Array(5).fill("left"),
	);
	const retreat = f.entries.filter((e) => e.customType === VERIFY_ENTRY).at(-1)?.data.retreat;
	assert.deepEqual(
		retreat.map((r: Record<string, unknown>) => [r.arm, Object.keys(r).filter((k) => k !== "arm")[0]]),
		[
			["left", "ran"],
			["right", "skipped"],
		],
	);
	// A one-arm session on the same load: auto leaves the check off there.
	arms = undefined;
	await f.emit("session_start");
	await f.run("act", { unit: "GRASP" });
	assert.equal(await f.emit("tool_call", claim), undefined);
	assert.equal(f.asked.length, 2, "no third verifier call");
	// Turned on there, it reads the one arm's gripper and names no arm.
	f.setFlag("units-verify", "true");
	await f.run("plan", { stages: [{ motion: "PLACE", target: "bowl", completion: "cube in the bowl" }] });
	const one = await f.emit("tool_call", claim);
	assert.match(one?.reason, /^finish refused: the gripper is still closed on the object\./);
});

test("the hold rule is per arm: a gripper must be open at a success claim only when a placement stage is that arm's, or names no arm", async () => {
	const yes = '{"complete": true, "reason": "handed over"}';
	const claim = { toolName: "finish", input: { status: "success", summary: "" } };
	/**
	 * Both arms grasp under `stages`, `open` release and the first `done` stages are marked done, then the success
	 * claim: the refusal, else the check's lifts.
	 */
	const claimed = async (stages: { motion: string; arm?: string }[], open: string[], done = 0) => {
		const f = await toyRobot({}, { arms: TWO, vlm: [yes] });
		await f.run("plan", { stages: stages.map((s) => ({ target: "hammer", completion: "visible", ...s })) });
		for (const arm of TWO) await f.run("act", { unit: "GRASP", arm });
		for (const arm of open) await f.run("act", { unit: "RELEASE", arm });
		for (let i = 0; i < done; i++) await f.run("plan", { done: true });
		const before = f.moves.length;
		const r = await f.emit("tool_call", claim);
		// A refusal's session entry lists the arms its text names.
		const entry = f.entries.filter((e) => e.customType === VERIFY_ENTRY).at(-1)?.data;
		if (r?.reason)
			assert.ok(r.reason.includes(`(${entry.holding.join(", ")} arm)`), `${entry.holding} in ${r.reason}`);
		return { reason: r?.reason as string | undefined, lifted: [...new Set(f.moves.slice(before).map((m) => m.arm))] };
	};
	const grasps = [
		{ motion: "GRASP", arm: "left" },
		{ motion: "GRASP", arm: "right" },
	];
	// A hand-over: left gives (its RELEASE stage), right receives and keeps holding. The claim reaches the check,
	// which lifts the open gripper and leaves the closed one.
	assert.deepEqual(await claimed([...grasps, { motion: "RELEASE", arm: "left" }], ["left"]), {
		reason: undefined,
		lifted: ["left"],
	});
	// The giver itself still closed: refused, by its name; so is the receiver once a PLACE stage is its own.
	const giver = await claimed([...grasps, { motion: "RELEASE", arm: "left" }], ["right"]);
	assert.match(giver.reason ?? "", /^finish refused: the gripper \(left arm\) is still closed on the object\./);
	const placing = await claimed(
		[...grasps, { motion: "RELEASE", arm: "left" }, { motion: "PLACE", arm: "right" }],
		["left"],
	);
	assert.match(placing.reason ?? "", /^finish refused: the gripper \(right arm\) is still closed on the object\./);
	// Both still closed under the hand-over plan (the giver has not let go yet): only the giver is named.
	const early = await claimed([...grasps, { motion: "RELEASE", arm: "left" }], []);
	assert.match(early.reason ?? "", /^finish refused: the gripper \(left arm\) is still closed on the object\./);
	// Both closed, both with a placement stage of their own: both are named.
	const both = await claimed([...grasps, { motion: "PLACE", arm: "left" }, { motion: "RETREAT", arm: "right" }], []);
	assert.match(both.reason ?? "", /^finish refused: the gripper \(left, right arm\) is still closed on the object\./);
	// A stage that names no arm is every arm's: the closed arm is refused, as before, and both are when both hold.
	const unnamed = await claimed([{ motion: "GRASP" }, { motion: "RELEASE" }], ["left"]);
	assert.match(unnamed.reason ?? "", /^finish refused: the gripper \(right arm\) is still closed on the object\./);
	const every = await claimed([{ motion: "GRASP" }, { motion: "RELEASE" }], []);
	assert.match(every.reason ?? "", /^finish refused: the gripper \(left, right arm\) is still closed on the object\./);
	// No placement stage at all (a two-arm lift): both may hold, and nothing lifts.
	assert.deepEqual(await claimed(grasps, []), { reason: undefined, lifted: [] });
	// A stage name counts in any case, as the plan tool takes it.
	const lower = await claimed([...grasps, { motion: "release", arm: "left" }], []);
	assert.match(lower.reason ?? "", /^finish refused: the gripper \(left arm\) is still closed on the object\./);
	// The plan is read whole: a placement stage that is already marked done still counts.
	const marked = await claimed([...grasps, { motion: "RELEASE", arm: "left" }], [], 3);
	assert.match(marked.reason ?? "", /^finish refused: the gripper \(left arm\) is still closed on the object\./);
});

test("GUMI drives both arms of a robot that knows them only after the load: both arms and their keys in its state, L:/R: steps, every unit under its arm's name", async () => {
	let arms: string[] | undefined;
	const f = await toyRobot({}, { arms: () => arms });
	const g = gumi(f.pi);
	arms = TWO;
	await f.emit("session_start");
	assert.deepEqual(g.state().arms, TWO);
	assert.deepEqual(g.state().keys.KeyI, ["right", "MV_FWD"], "the two-arm key table");
	const before = f.moves.length;
	const out = await g.step({ command: "L:w R:i" });
	assert.equal(out.executed, 1);
	assert.deepEqual(
		f.moves.slice(before).map((m) => [m.arm, m.delta]),
		[
			["left", [0.02, 0, 0]],
			["right", [0.02, 0, 0]],
		],
	);
	await g.step({ command: "R:u" });
	assert.equal(f.moves.at(-1)?.arm, "right", "a one-arm step names its arm");
	await assert.rejects(g.step({ command: "w" }), /prefix every group with an arm/);
	// robosuite's names: GUMI says that it does not drive them, and sends nothing.
	arms = ["robot0", "robot1"];
	await f.emit("session_start");
	const sent = f.moves.length;
	await assert.rejects(g.step({ command: "L:w R:i" }), {
		message: "GUMI drives two arms named left and right, and this robot's are robot0, robot1",
	});
	assert.equal(f.moves.length, sent);
	// The look stays, under the session's first arm.
	await g.look();
	assert.deepEqual(
		f.moves.slice(sent).map((m) => [m.arm, m.delta]),
		[["robot0", [0, 0, 0]]],
	);
});

test("one finish check reads the arms once: the lifts and the prompt follow the list the holding test read", async () => {
	const f = fakePi({}, ['{"complete": true, "reason": "handed over"}']);
	let reads = 0;
	let closed = false;
	const lifted: (string | undefined)[] = [];
	registerVerifier({
		pi: f.pi,
		check: verifierState(),
		// A list that changes under the check: only the first reading names two arms.
		arms: () => (reads++ ? [] : TWO),
		wrist: () => true,
		active: () => true,
		verifying: () => true,
		instruction: () => "hand the hammer over",
		isClosed: () => closed,
		placement: () => closed,
		liftStep: () => 0.02,
		act: async (p) => {
			lifted.push(p.arm);
			return { content: [{ type: "image", data: "m", mimeType: "image/png" }], details: {} };
		},
		replan: () => {},
		planning: () => true,
		save: () => {},
	});
	assert.equal(reads, 0, "not read before a check");
	assert.equal(
		await f.emit("tool_call", { toolName: "finish", input: { status: "success", summary: "" } }),
		undefined,
	);
	assert.deepEqual([reads, lifted], [1, ["left", "right"]]);
	assert.match(f.asked[0].content[0].text, /Both robot arms have finished their plans\./);
	// A refusal for holding words itself from the same reading.
	reads = 0;
	closed = true;
	const held = await f.emit("tool_call", { toolName: "finish", input: { status: "success", summary: "" } });
	assert.match(held.reason, /^finish refused: the gripper \(left, right arm\) is still closed/);
	assert.equal(reads, 1);
});

test("the finetuned mode sees the session's arms: a dual prompt opens both of left and right, a single-arm prompt is refused, and a pair of other names is refused by name", async () => {
	const first = async (prompt: string, names: string[], wrist = true) => {
		let arms: string[] | undefined;
		const f = await toyRobot({ "ft-prompt": prompt }, { arms: () => arms, ...(wrist ? {} : { wrist: () => false }) });
		f.ctx.model.provider = "finetuned";
		// Loaded after the robot, as its launchers do: its session_start runs once the robot started.
		finetuned(f.pi);
		arms = names;
		await f.emit("session_start");
		const p = f.provider();
		const turn = await p.streamSimple(p.getModels()[0], { messages: [] }, { sessionId: "session" }).result();
		return {
			notices: f.notes.filter((n) => n.startsWith("finetuned:")),
			calls: turn.content.filter((c: any) => c.type === "toolCall").map((c: any) => c.arguments),
		};
	};
	const dual = await first("v4-dual-once", TWO);
	assert.deepEqual(dual.notices, []);
	assert.deepEqual(dual.calls, [{ unit: "RELEASE", arm: "left", other: "RELEASE" }]);
	const single = await first("v3", TWO);
	assert.match(single.notices.join("\n"), /this robot has two arms: the single-arm prompt v3 cannot drive it/);
	assert.deepEqual(single.calls, [], "no act: not even the opening RELEASE");
	// The dual prompts name the arms by side: a pair called otherwise is refused at the start, not at its first act.
	const named = await first("v4-dual-once", ["robot0", "robot1"]);
	assert.match(
		named.notices.join("\n"),
		/--ft-prompt v4-dual-once names its two arms left and right, and this robot's are robot0, robot1/,
	);
	assert.deepEqual(named.calls, []);
	// The names reach the mode in the robot's own order: right, left is not the pair either.
	const swapped = await first("v4-dual-once", ["right", "left"]);
	assert.match(swapped.notices.join("\n"), /names its two arms left and right, and this robot's are right, left/);
	assert.deepEqual(swapped.calls, []);
	// A single-arm prompt there is told why no dual prompt fits either, and left and right without a wrist camera
	// (ManiSkill's panda_pair) are refused for the camera, with a single-arm prompt and with a dual one.
	const other = await first("v3", ["robot0", "robot1"]);
	assert.match(
		other.notices.join("\n"),
		/the single-arm prompt v3 cannot drive it, and the dual prompts name their arms left and right \(this robot's are robot0, robot1\)/,
	);
	assert.deepEqual(other.calls, []);
	for (const prompt of ["v3", "v4-dual-once"]) {
		const bare = await first(prompt, TWO, false);
		assert.match(bare.notices.join("\n"), /this robot configuration has no wrist camera/);
		assert.deepEqual(bare.calls, []);
	}
});

/** The latest finish check's lifts, as its entry records them. */
const lastRetreat = (f: { entries: { customType: string; data: any }[] }) =>
	f.entries.filter((e) => e.customType === VERIFY_ENTRY).at(-1)?.data.retreat as Record<string, string>[];
const claim = (f: { emit: (name: string, event: Record<string, unknown>) => Promise<any> }) =>
	f.emit("tool_call", { toolName: "finish", input: { status: "success", summary: "" } });

test("the finish check's lift passes the robot's gates like an act call: declined by the operator, while someone else holds the robot, or on a robot that is not up, the arm stays where it is and the entry says why; an approved lift is asked by its name and runs", async () => {
	const no = '{"complete": false, "reason": "x"}';
	const lifted = (f: { moves: Move[] }) => f.moves.filter((m) => m.retreat).length;
	// --approval human: the operator is asked about the lift, by its name, and declines.
	const asked: string[] = [];
	const declined = await toyRobot({ "units-verify": "true", approval: "human" }, { vlm: [no] });
	(declined.ctx.ui as any).confirm = async (title: string) => {
		asked.push(title);
		return false;
	};
	await claim(declined);
	assert.equal(lifted(declined), 0);
	assert.deepEqual(asked, ["Approve the finish check's lift (act MV_UP)?"]);
	assert.match(
		lastRetreat(declined)[0].refused,
		/^act was not approved by the operator: the operator declined this motion/,
	);
	// Approved: the lift runs as before.
	const approved = await toyRobot({ "units-verify": "true", approval: "human" }, { vlm: [no] });
	(approved.ctx.ui as any).confirm = async () => true;
	await claim(approved);
	assert.equal(lifted(approved), 5);
	assert.equal(lastRetreat(approved)[0].ran, "units: MV_UP x5");
	// Someone else holds the robot (an operator's takeover): no lift; handed back, the lift runs.
	const taken = await toyRobot({ "units-verify": "true" }, { vlm: [no, no] });
	let holder: string | undefined = "an operator has taken the robot over";
	taken.pi.events.emit(HELD_EVENT, () => holder);
	await claim(taken);
	assert.equal(lifted(taken), 0);
	assert.equal(lastRetreat(taken)[0].refused, "an operator has taken the robot over");
	holder = undefined;
	await claim(taken);
	assert.equal(lifted(taken), 5);
	// A robot that did not come up: nothing is lifted.
	const down = await toyRobot(
		{ "units-verify": "true" },
		{
			vlm: [no],
			onStart: () => {
				throw new Error("the env server did not answer");
			},
		},
	);
	await claim(down);
	assert.equal(lifted(down), 0);
	assert.equal(lastRetreat(down)[0].refused, "toy is not available.");
	// Someone takes the robot over while the operator is asked: the approval comes too late.
	const late = await toyRobot({ "units-verify": "true", approval: "human" }, { vlm: [no] });
	let lateHolder: string | undefined;
	late.pi.events.emit(HELD_EVENT, () => lateHolder);
	(late.ctx.ui as any).confirm = async () => {
		lateHolder = "an operator has taken the robot over";
		return true;
	};
	await claim(late);
	assert.equal(lifted(late), 0);
	assert.equal(lastRetreat(late)[0].refused, "an operator has taken the robot over");
	// With no gate in the way the lift is as it was.
	const plain = await toyRobot({ "units-verify": "true" }, { vlm: [no] });
	await claim(plain);
	assert.equal(lifted(plain), 5);
});

test("after a tool of the robot's own moved it, a gripper's state is unknown to the finish check until act commands that gripper again: the arm is not lifted, and the entry says so", async () => {
	const no = '{"complete": false, "reason": "x"}';
	const f = await toyRobot({ "units-verify": "true" }, { vlm: [no, no, no, no], ownMove: true });
	const lifted = () => f.moves.filter((m) => m.retreat).length;
	// A look-only tool of the robot's changes nothing: the open gripper is lifted.
	await f.emit("tool_result", { toolName: "segment", content: [{ type: "text", text: "seen" }] });
	await claim(f);
	assert.equal(lifted(), 5);
	// The robot's own motion tool ran (it may have closed the gripper on an object): no lift.
	await f.emit("tool_result", { toolName: "move_to", content: [{ type: "text", text: "moved" }] });
	await claim(f);
	assert.equal(lifted(), 5);
	assert.equal(lastRetreat(f)[0].skipped, "gripper state unknown after the robot's own tools: not lifted");
	// A unit that commands no gripper leaves it unknown; RELEASE through act makes it known again.
	await f.run("act", { unit: "MV_LEFT" });
	await claim(f);
	assert.equal(lifted(), 5);
	await f.run("act", { unit: "RELEASE" });
	await claim(f);
	assert.equal(lifted(), 10);
});

test("a scene reset leaves every gripper open and known to the finish check: the lift runs after it", async () => {
	const no = '{"complete": false, "reason": "x"}';
	const f = await toyRobot(
		{ "units-verify": "true", operator: true },
		{ vlm: [no, no], ownMove: true, reset: async () => ({}) },
	);
	const lifted = () => f.moves.filter((m) => m.retreat).length;
	await f.emit("tool_call", { toolName: "move_to", input: {} });
	await f.emit("tool_result", { toolName: "move_to", content: [{ type: "text", text: "moved" }] });
	await claim(f);
	assert.equal(lifted(), 0);
	// The operator's scene reset, as pi runs a call: its hook, its body, its result.
	await f.emit("tool_call", { toolName: "request_scene_reset", input: {} });
	const done = await f.run("request_scene_reset", { reason: "the cube fell" });
	await f.emit("tool_result", { toolName: "request_scene_reset", content: done.content });
	await claim(f);
	assert.equal(lifted(), 5, JSON.stringify(lastRetreat(f)));
});
