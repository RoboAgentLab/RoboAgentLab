import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { setImmediate as tick } from "node:timers/promises";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { buildReport, compositionDiff } from "../src/infra/eval-report.ts";
import { RpcClient } from "../src/infra/rpc.ts";
import { VLM_COST_EVENT } from "../src/modes/units/vlm.ts";
import { noLooks, type WatchFrames, watchFrames } from "../src/planner/monitor.ts";
import {
	EVERY_SIGNAL,
	lookPrompt,
	moved,
	parseEvery,
	parseOn,
	quatOf,
	REPLAN_ALERT_ENTRY,
	REPLAN_ENTRY,
	type ReplanOptions,
	type RobotState,
	replan,
	STALL_STEPS,
	STILL_GRIPPER,
	STILL_M,
	STILL_RAD,
	stallTracker,
} from "../src/planner/replan.ts";

/** A reply, an error the call throws, or HANG: no reply until the call's signal aborts. */
const HANG = Symbol("hang");
type Reply = string | Error | typeof HANG;
const says = (level: string, because = "it holds the wrong cup", finding = "wrong_object") =>
	`Here: ${JSON.stringify({ level, finding, because, identity: "" })}`;

function setup(values: Record<string, unknown>, replies: Reply[] = [], over: Partial<ReplanOptions> = {}) {
	const flags: Record<string, unknown> = {};
	const entries: { type: string; data: any }[] = [];
	const starts: (() => void)[] = [];
	const costs: number[] = [];
	const asked: { text: string; images: number; model: string }[] = [];
	const pi = {
		on: (_: string, fn: () => void) => starts.push(fn),
		registerFlag: (name: string, o: { default?: unknown }) => {
			flags[name] = name in values ? values[name] : o.default;
		},
		getFlag: (name: string) => (name in flags ? flags[name] : values[name]),
		getThinkingLevel: () => "off",
		appendEntry: (type: string, data: unknown) => entries.push({ type, data }),
		events: { emit: (c: string, v: number) => c === VLM_COST_EVENT && costs.push(v), on: () => () => {} },
	} as unknown as ExtensionAPI;
	const ctx = {
		model: { provider: "p", id: "session", reasoning: false, input: ["text", "image"] },
		signal: undefined as AbortSignal | undefined,
		modelRegistry: {
			find: (provider: string, id: string) =>
				id === "none"
					? undefined
					: { provider, id, reasoning: false, input: id === "blind" ? ["text"] : ["image"] },
			streamSimple: (m: { id: string }, c: any, o: { signal?: AbortSignal } = {}) => ({
				result: async () => {
					const content = c.messages[0].content as { type: string; text?: string }[];
					asked.push({
						text: content.map((x) => x.text ?? "").join(""),
						images: content.filter((x) => x.type === "image").length,
						model: m.id,
					});
					const r = replies.shift() ?? says("fine", "", "on_course");
					if (r instanceof Error) throw r;
					if (r === HANG)
						await new Promise((_, no) => o.signal?.addEventListener("abort", () => no(new Error("aborted"))));
					return { content: [{ type: "text", text: r }], usage: { cost: { total: 0.01 } }, stopReason: "stop" };
				},
			}),
		},
	};
	const rp = replan(pi, {
		tools: () => ({ pi0_pick: EVERY_SIGNAL, lerobot_act: {} }),
		program: () => undefined,
		motormind: () => false,
		task: () => "put the cup away",
		ctx: () => ctx as unknown as ExtensionContext,
		...over,
	});
	return { rp, entries, asked, costs, ctx, flags, restart: () => starts.forEach((f) => void f()) };
}

const at = (x: number, grip = 0.04, quat = [1, 0, 0, 0]): RobotState => ({
	poses: [{ xyz: [x, 0, 0], quat }],
	grippers: [grip],
});
const picture = () => [{ name: "agentview", image: { data: Buffer.alloc(12), shape: [2, 2, 3] } }];
/** Until `done`, or it never was. */
async function until(done: () => boolean) {
	for (let i = 0; i < 200 && !done(); i++) await tick();
	assert.ok(done(), "it happened");
}

test("--replan-every and --replan-on read their values and refuse the rest", () => {
	for (const v of ["", " ", "result", " result "]) assert.equal(parseEvery(v), undefined);
	assert.deepEqual(parseEvery("steps:20"), { unit: "steps", n: 20 });
	assert.deepEqual(parseEvery("chunks:3"), { unit: "chunks", n: 3 });
	for (const v of ["steps", "steps:0", "steps:-1", "steps:1.5", "steps:2:3", "turns:4", "20", "chunks:x"])
		assert.match(String(parseEvery(v)), /must be result, steps:<N> or chunks:<N>/, v);
	assert.equal(parseOn(""), undefined);
	assert.deepEqual(parseOn("stall"), { stall: STALL_STEPS, monitor: false });
	assert.deepEqual(parseOn("monitor, stall:12"), { stall: 12, monitor: true });
	for (const v of ["stall:0", "stall:", "stall,stall:3", "monitor,monitor", "steps:3", "stall,", "MONITOR"])
		assert.match(String(parseOn(v)), /must be stall, stall:<K>/, v);
	assert.match(setup({ "replan-every": "often" }).rp.configError() ?? "", /--replan-every often: must be/);
	assert.match(setup({ "replan-on": "often" }).rp.configError() ?? "", /--replan-on often: must be/);
});

test("motion is a move, a turn or a finger beyond the threshold", () => {
	assert.equal(moved(at(0), at(0)), false);
	assert.equal(moved(at(0), at(STILL_M * 0.99)), false);
	assert.equal(moved(at(0), at(STILL_M)), true);
	assert.equal(moved(at(0, 0.04), at(0, 0.04 - STILL_GRIPPER * 0.9)), false);
	assert.equal(moved(at(0, 0.04), at(0, 0.04 - STILL_GRIPPER * 1.1)), true);
	const turned = (a: number) => at(0, 0.04, quatOf([0, 0, a]));
	assert.equal(moved(at(0), turned(STILL_RAD * 0.9)), false);
	assert.equal(moved(at(0), turned(STILL_RAD * 1.1)), true);
	// The same turn as the opposite quaternion is no turn.
	assert.equal(moved(at(0), at(0, 0.04, [-1, 0, 0, 0])), false);
	assert.equal(
		moved({ poses: [{ xyz: [0, 0, 0] }], grippers: [] }, { poses: [{ xyz: [0, 0, 0] }], grippers: [] }),
		false,
	);
	assert.equal(moved({ poses: [], grippers: [] }, at(0)), true);
	// The second arm counts as the first.
	const two = (x: number): RobotState => ({ poses: [{ xyz: [0, 0, 0] }, { xyz: [x, 0, 0] }], grippers: [] });
	assert.equal(moved(two(0), two(0.1)), true);
	assert.deepEqual(quatOf([0, 0, 0]), [1, 0, 0, 0]);
	assert.ok(Math.abs(quatOf([0, 0, Math.PI])[3] - 1) < 1e-9);
});

test("a robot that trembles on the spot is stalled, one that creeps is not", () => {
	const tremble = stallTracker(20, at(0));
	assert.equal(tremble(10, at(0.005)), undefined);
	assert.equal(tremble(19, at(-0.005)), undefined);
	assert.equal(tremble(20, at(0.005)), 20);
	const creep = stallTracker(40, at(0));
	// 5 mm every ten steps: no two looks in a row are 12 mm apart, and it does get away.
	for (let n = 10; n <= 400; n += 10) assert.equal(creep(n, at(n * 0.0005)), undefined, `${n}`);
	const stops = stallTracker(20, at(0));
	assert.equal(stops(10, at(0.1)), undefined);
	assert.equal(stops(29, at(0.1)), undefined);
	assert.equal(stops(30, at(0.1)), 20);
});

test("without the flags nothing is watched and nothing is recorded", async () => {
	const s = setup({});
	assert.equal(s.rp.configError(), undefined);
	assert.equal(s.rp.startError([]), undefined);
	assert.equal(await s.rp.watch("pi0_pick", { instruction: "pick", state: () => assert.fail("not read") }), undefined);
	assert.deepEqual(s.rp.result(), {});
	assert.equal(s.rp.monitoring(), false);
	assert.equal(s.rp.programSteps(), undefined);
});

test("the flags are refused where nobody decides again, and where no active tool can be stopped as asked", () => {
	const mm = setup({ "replan-on": "monitor" }, [], { motormind: () => true });
	assert.match(mm.rp.configError() ?? "", /--replan-on cannot run in MotorMind mode.*--mm-monitor is its monitor/);
	for (const alone of ["vla-alone", "code-oracle"])
		assert.match(
			setup({ "replan-every": "steps:5", [alone]: "pi0" }).rp.configError() ?? "",
			new RegExp(`--replan-every cannot run with --${alone}`),
		);
	const start = (values: Record<string, unknown>, active: string[], over: Partial<ReplanOptions> = {}) =>
		setup(values, [], over).rp.startError(active) ?? "";
	assert.match(
		start({ "replan-every": "steps:5", "replan-on": "stall" }, ["move_to"]),
		/^--replan-every and --replan-on: no tool of this run can be stopped/,
	);
	assert.equal(start({ "replan-every": "steps:5" }, ["pi0_pick", "lerobot_act"]), "");
	assert.equal(start({ "replan-every": "chunks:5", "replan-on": "stall,monitor" }, ["pi0_pick"]), "");
	assert.match(
		start({ "replan-every": "chunks:5" }, ["pi0_pick", "lerobot_act"]),
		/--replan-every chunks cannot stop lerobot_act/,
	);
	assert.match(start({ "replan-on": "stall" }, ["lerobot_act"]), /--replan-on stall cannot stop lerobot_act/);
	assert.match(start({ "replan-on": "monitor" }, ["lerobot_act"]), /--replan-on monitor cannot stop lerobot_act/);
	const program = (counted: boolean) => ({ program: () => ({ tool: "run_code", counted }) });
	assert.equal(start({ "replan-every": "steps:5" }, ["run_code"], program(true)), "");
	assert.match(
		start({ "replan-every": "steps:5" }, ["run_code"], program(false)),
		/does not count the env steps of a program/,
	);
	// Code mode is mounted and off: it does not count.
	assert.equal(start({ "replan-every": "steps:5" }, ["pi0_pick"], program(false)), "");
	assert.match(start({ "replan-on": "stall" }, ["run_code", "pi0_pick"], program(true)), /stall cannot stop run_code/);
	assert.match(start({ "replan-every": "chunks:2" }, ["run_code"], program(true)), /chunks cannot stop run_code/);
	// The monitor's model must exist and read images.
	assert.match(start({ "replan-on": "monitor", "aux-model": "p/none" }, ["pi0_pick"]), /unknown model p\/none/);
	assert.match(start({ "replan-on": "monitor", "aux-model": "p/blind" }, ["pi0_pick"]), /p\/blind does not/);
	assert.equal(start({ "replan-on": "stall", "aux-model": "p/blind" }, ["pi0_pick"]), "");
});

test("steps, chunks and a stall end the call, each with its reason, once", async () => {
	const s = setup({ "replan-every": "steps:12" });
	const w = (await s.rp.watch("pi0_pick", { instruction: "pick" }))!;
	assert.equal(w.left(), 12);
	assert.equal(w.everyStep, false);
	assert.equal(await w.after(8, true), undefined);
	assert.deepEqual(w.fields(), {});
	assert.equal(w.left(), 4);
	const stop = await w.after(12, true);
	assert.deepEqual(stop, {
		trigger: "steps",
		reason: "12 env steps of this call have run (--replan-every steps:12)",
		env_steps: 12,
		chunks: 2,
	});
	assert.equal(await w.after(20, true), stop, "the first reason stands");
	await w.end();
	assert.deepEqual(w.fields(), { replan: stop });
	assert.deepEqual(s.entries, [{ type: REPLAN_ENTRY, data: { tool: "pi0_pick", ...stop } }]);
	assert.deepEqual(s.rp.result(), { replan_stops: { steps: 1, chunks: 0, stall: 0, monitor: 0 } });
	assert.equal(s.rp.monitoring(), false);
	s.restart();
	assert.deepEqual(s.rp.result(), { replan_stops: { steps: 0, chunks: 0, stall: 0, monitor: 0 } });

	const c = setup({ "replan-every": "chunks:2" });
	const cw = (await c.rp.watch("pi0_pick", { instruction: "pick" }))!;
	assert.equal(cw.left(), Number.POSITIVE_INFINITY);
	assert.equal(await cw.after(3), undefined, "a step inside a chunk ends none");
	assert.equal(await cw.after(5, true), undefined);
	assert.equal((await cw.after(10, true))?.trigger, "chunks");

	const st = setup({ "replan-on": "stall:10", "replan-every": "steps:10" });
	assert.equal(st.rp.monitoring(), true);
	let x = 0;
	const sw = (await st.rp.watch("pi0_pick", { instruction: "pick", state: () => at(x) }))!;
	x = 0.1;
	assert.equal(await sw.after(5), undefined);
	const both = await sw.after(15);
	assert.equal(both?.trigger, "stall", "the signal is named before the interval");
	assert.match(both?.reason ?? "", /has not moved for 10 env steps/);
	await assert.rejects(
		st.rp.watch("xpolicy_act", { instruction: "", state: () => ({ poses: [], grippers: [1] }) }),
		/needs the end effector's pose.*nothing moved/,
	);
});

test("the monitor's stop interrupts the chunk in flight on its server, and the call ends when that chunk answers", async (t) => {
	const heard: string[] = [];
	let release = () => {};
	const server = createServer((req, res) => {
		let body = "";
		req.on("data", (d) => {
			body += d;
		});
		req.on("end", () => {
			const { method } = JSON.parse(body);
			heard.push(method);
			if (method === "stop") {
				res.end(JSON.stringify({ ok: true, result: {} }));
				release();
			} else release = () => res.end(JSON.stringify({ ok: true, result: { steps: 3, cancelled: true } }));
		});
	});
	await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
	t.after(() => {
		server.closeAllConnections();
		server.close();
	});
	const rpc = new RpcClient(`http://127.0.0.1:${(server.address() as AddressInfo).port}`);
	const s = setup({ "replan-on": "monitor", "aux-model": "p/eyes" }, [says("stop")]);
	const w = (await s.rp.watch("openvla_act", { instruction: "pick the red cup", views: picture }))!;
	assert.equal(w.everyStep, true);
	assert.equal(s.asked.length, 0, "the first frame is only compared against");
	assert.equal(await w.after(8, true), undefined);
	const r = await w.running(rpc, () => rpc.call<{ steps: number }>("env.vla_step"));
	assert.deepEqual(heard, ["env.vla_step", "stop"]);
	assert.equal(r.steps, 3, "the stopped chunk's own answer, so its steps are known");
	assert.equal(w.halted(), true);
	const stop = await w.after(11, true);
	assert.deepEqual(stop, {
		trigger: "monitor",
		reason: "the monitor stopped the policy (wrong object): it holds the wrong cup",
		env_steps: 11,
		chunks: 2,
	});
	await w.end();
	assert.deepEqual(w.fields(), { replan: stop });
	assert.equal(s.asked.length, 1);
	assert.deepEqual([s.asked[0].model, s.asked[0].images], ["eyes", 2]);
	assert.match(s.asked[0].text, /TASK: put the cup away[\s\S]*pick the red cup[\s\S]*newest, after 8 env steps/);
	assert.deepEqual(s.costs, [0.01]);
	const out = s.rp.result() as any;
	assert.deepEqual(
		[out.replan_stops.monitor, out.replan_monitor.stop, out.replan_monitor.stopped_attempts],
		[1, 1, 1],
	);
	assert.equal(out.replan_monitor_cost_usd, 0.01);
	const alert = s.entries.find((e) => e.type === REPLAN_ALERT_ENTRY)?.data;
	assert.deepEqual([alert.tool, alert.level, alert.frame_clock_s, alert.during_act], ["openvla_act", "stop", 8, true]);
});

test("a stopped chunk returns only when its server has taken the stop, which could otherwise hit the next call", async () => {
	const s = setup({ "replan-on": "monitor" }, [says("stop")]);
	const w = (await s.rp.watch("openvla_act", { instruction: "pick", views: picture }))!;
	await w.after(1, true);
	const order: string[] = [];
	let taken = () => {};
	let stopSent = () => {};
	const asked = new Promise<void>((r) => {
		stopSent = r;
	});
	const rpc = {
		interrupt: () => {
			stopSent();
			return new Promise<void>((r) => {
				taken = () => {
					order.push("stop taken");
					r();
				};
			});
		},
	};
	const run = w.running(rpc, () => asked).then(() => order.push("returned"));
	await asked;
	for (let i = 0; i < 5; i++) await tick();
	taken();
	await run;
	assert.deepEqual(order, ["stop taken", "returned"]);
	await w.end();
});

test("a remark, a failed call and an unreadable reply never stop the policy; the last remark reaches the planner", async () => {
	const s = setup({ "replan-on": "monitor" }, [new Error("503"), "no idea", '{"level":"stop"}', says("attention")]);
	const w = (await s.rp.watch("pi0_pick", { instruction: () => Promise.resolve("told"), views: picture }))!;
	const counts = () => (s.rp.result() as any).replan_monitor;
	for (const [i, key] of (["failed", "invalid", "invalid", "attention"] as const).entries()) {
		const before = counts()[key];
		assert.equal(await w.after(i + 1), undefined);
		await until(() => counts()[key] === before + 1);
		assert.equal(w.halted(), false);
	}
	assert.match(s.asked[0].text, /WHAT THE POLICY WAS TOLD: told/);
	await w.end();
	assert.deepEqual(w.fields(), {
		monitor: { level: "attention", finding: "wrong_object", because: "it holds the wrong cup" },
	});
	assert.equal(counts().stop, 0);
	assert.deepEqual(s.rp.result().replan_stops, { steps: 0, chunks: 0, stall: 0, monitor: 0 });
});

test("a look still out when the call ends is cut off and counted, and stops nothing", async () => {
	const s = setup({ "replan-on": "monitor" }, [HANG]);
	const w = (await s.rp.watch("pi0_pick", { instruction: "pick", views: picture }))!;
	await w.after(1);
	await until(() => s.asked.length === 1);
	await w.after(2);
	await w.after(3);
	await w.end();
	const c = (s.rp.result() as any).replan_monitor;
	assert.deepEqual([c.looks, c.aborted, c.superseded, c.stop], [1, 1, 1, 0]);
	assert.equal(s.asked.length, 1, "the waiting frame is not asked about");
	assert.deepEqual(w.fields(), {});
	// Without a picture nothing is asked.
	const blind = (await s.rp.watch("pi0_pick", { instruction: "pick", views: () => [] }))!;
	await blind.after(1);
	await blind.end();
	assert.equal(s.asked.length, 1);
});

test("a program that spent its env steps is recorded as a stop", () => {
	const s = setup({ "replan-every": "steps:30" });
	assert.equal(s.rp.programSteps(), 30);
	assert.deepEqual(s.rp.programStopped("run_code", 34), {
		replan: {
			trigger: "steps",
			reason: "34 env steps of this call have run (--replan-every steps:30)",
			env_steps: 34,
			chunks: 0,
		},
	});
	assert.equal((s.rp.result() as any).replan_stops.steps, 1);
	assert.equal(setup({ "replan-every": "chunks:30" }).rp.programSteps(), undefined);
});

test("the look's prompt lists the pictures in the order they are sent", () => {
	const two = () => [...picture(), { name: "wrist", image: { data: Buffer.alloc(12), shape: [2, 2, 3] } }];
	const { prompt, images } = lookPrompt("t", "tool", "do it", { step: 0, views: two() }, { step: 9, views: two() });
	const text = (prompt.content[0] as { text: string }).text;
	assert.deepEqual(text.match(/^- .*$/gm), [
		"- agentview (at the start of the call)",
		"- wrist (at the start of the call)",
		"- agentview (newest, after 9 env steps)",
		"- wrist (newest, after 9 env steps)",
	]);
	assert.equal(images.length, 4);
});

test("the shared monitor: a measurement turns a stop into a remark, and a stop does not take over another ending", async () => {
	const watch = (over: Partial<WatchFrames<number>>) => {
		const seen: unknown[] = [];
		const counts = noLooks();
		const w = watchFrames<number>({
			clock: (f) => f,
			look: async () => ({ kind: "reply", json: { level: "stop", finding: "dropped", because: "" } }),
			over: () => false,
			acting: () => true,
			stop: () => seen.push("stop"),
			counts,
			onAlert: (a) => seen.push(a.contradicted_by ?? a.level),
			...over,
		});
		return { w, seen, counts };
	};
	const against = watch({ contradicted: () => "the jaws had been told to open" });
	against.w.see(1);
	against.w.see(1);
	assert.equal(against.counts.superseded, 0, "a frame no newer than the last is none");
	against.w.see(2);
	await until(() => against.seen.length > 0);
	assert.deepEqual(against.seen, ["the jaws had been told to open"]);
	assert.deepEqual([against.counts.attention, against.counts.stop], [1, 0]);
	let ended = false;
	const late = watch({
		over: () => ended,
		look: async () => {
			ended = true;
			return { kind: "reply", json: { level: "stop", finding: "dropped", because: "" } };
		},
	});
	late.w.see(1);
	late.w.see(2);
	await until(() => late.seen.length > 0);
	assert.deepEqual(late.seen, ["stop"], "the alert alone: nothing was stopped");
	assert.equal(late.counts.stop, 1);
});

test("reports and params-match tell the runs apart and keep the ones from before the flags", (t) => {
	const base = mkdtempSync(join(tmpdir(), "replan-"));
	t.after(() => rmSync(base, { recursive: true, force: true }));
	let n = 0;
	const composition = (params: Record<string, string>) => {
		const cell = join(base, `eval${n++}`, "cell");
		mkdirSync(cell, { recursive: true });
		const result = { status: "success", success: true, params: { units: "false", ...params } };
		writeFileSync(join(cell, "result.json"), JSON.stringify(result));
		return buildReport(join(cell, "..")).composition;
	};
	const old = composition({});
	assert.deepEqual(composition({ "replan-every": "result", "replan-on": "" }), old);
	for (const set of [{ "replan-every": "steps:5" }, { "replan-on": "stall" }] as Record<string, string>[])
		assert.deepEqual((compositionDiff(old, composition(set)) as any).params, Object.keys(set));
	const script = fileURLToPath(new URL("../src/scripts/params-match.mjs", import.meta.url));
	const file = join(base, "result.json");
	writeFileSync(file, JSON.stringify({ params: { "max-turns": "0" }, params_default: { "max-turns": "0" } }));
	const match = (args: string[]) =>
		spawnSync(process.execPath, [script, file], {
			encoding: "utf8",
			env: { ...process.env, PI_ARGS_JSON: JSON.stringify(args) },
		}).status;
	assert.equal(match([]), 0);
	assert.equal(match(["--replan-every", "result"]), 0);
	assert.equal(match(["--replan-every", "steps:5"]), 2);
	assert.equal(match(["--replan-on", "stall"]), 2);
});
