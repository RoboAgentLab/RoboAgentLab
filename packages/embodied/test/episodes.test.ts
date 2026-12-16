import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import {
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	rmSync,
	symlinkSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { demos } from "../src/capabilities/demos.ts";
import {
	checkStore,
	type Episode,
	episodeFromSession,
	MAX_CALLS,
	readEpisodes,
	renderDemos,
	retrieve,
	tokens,
	writeEpisode,
} from "../src/infra/episodes.ts";
import { runModules } from "../src/infra/modules/run.ts";
import { defineRobot, RESULT_ENTRY } from "../src/robot.ts";
import { deployFlags } from "./helpers/deployment.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/episodes.mjs", import.meta.url));

/** Runs `f` with HOME set to `home`, so that `~/.pi` is a temporary folder (never the real one). */
function withHome<T>(home: string, f: () => T): T {
	const was = process.env.HOME;
	process.env.HOME = home;
	try {
		return f();
	} finally {
		if (was === undefined) delete process.env.HOME;
		else process.env.HOME = was;
	}
}

function tmp(t: { after: (f: () => void) => void }) {
	const d = mkdtempSync(join(tmpdir(), "episodes-"));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
}

type Opts = {
	robot?: string;
	task?: Record<string, string>;
	success?: boolean;
	planner?: string;
	calls?: [string, unknown][];
	extra?: Record<string, unknown>;
	/** A call on an abandoned branch, which must not be in the episode. */
	abandoned?: boolean;
};

/** A pi session file's text: header, task entry, assistant calls and tool results, and the robot result. */
function session(o: Opts = {}): string {
	const robot = o.robot ?? "gym_bridge";
	const lines: any[] = [{ type: "session", version: 3, id: "s1", timestamp: "2026-12-16T10:00:00.000Z", cwd: "/" }];
	let n = 0;
	let parent: string | null = null;
	const add = (e: any) => {
		const id = `e${++n}`;
		lines.push({ ...e, id, parentId: parent, timestamp: "2026-12-16T10:00:01.000Z" });
		parent = id;
		return id;
	};
	add({
		type: "custom",
		customType: "robot_task",
		data: { robot, ...(o.task ?? { task: "CartPole-v1", seed: "0" }) },
	});
	add({ type: "message", message: { role: "user", content: [{ type: "text", text: "Solve the task." }] } });
	if (o.abandoned) {
		const fork = parent;
		add({
			type: "message",
			message: {
				role: "assistant",
				content: [{ type: "toolCall", id: "x", name: "abandoned_call", arguments: {} }],
			},
		});
		parent = fork;
	}
	for (const [i, [name, args]] of (
		o.calls ?? [
			["step", { action: [1] }],
			["finish", { status: "success", summary: "balanced" }],
		]
	).entries()) {
		add({
			type: "message",
			message: {
				role: "assistant",
				content: [
					{ type: "text", text: "go" },
					{ type: "toolCall", id: `c${i}`, name, arguments: args },
				],
			},
		});
		add({
			type: "message",
			message: { role: "toolResult", toolCallId: `c${i}`, toolName: name, content: [{ type: "text", text: "ok" }] },
		});
	}
	add({
		type: "custom",
		customType: "robot_result",
		data: {
			robot,
			success: o.success ?? true,
			planner: o.planner ?? "model",
			summary: "balanced",
			turns: 2,
			planner_models: ["selfhost/m"],
			...o.extra,
		},
	});
	return `${lines.map((l) => JSON.stringify(l)).join("\n")}\n`;
}

const ep = (o: Opts = {}) => {
	const got = episodeFromSession(session(o), "/runs/x/2026-12-16T10-00-00-000Z_s1.jsonl");
	assert.ok("episode" in got, JSON.stringify(got));
	return got.episode;
};

test("an episode is the robot, task, verdict, summary and the calls on the result's branch", () => {
	const e = ep({ abandoned: true });
	assert.match(e.id, /^gym_bridge-[0-9a-f]{16}$/);
	assert.deepEqual(
		{ ...e, id: undefined, source: { ...e.source, sha256: e.source.sha256.length } },
		{
			id: undefined,
			robot: "gym_bridge",
			task: { task: "CartPole-v1", seed: "0" },
			success: true,
			summary: "balanced",
			planner: "model",
			models: ["selfhost/m"],
			turns: 2,
			calls: [
				{ name: "step", arguments: '{"action":[1]}' },
				{ name: "finish", arguments: '{"status":"success","summary":"balanced"}' },
			],
			calls_omitted: 0,
			source: { file: "2026-12-16T10-00-00-000Z_s1.jsonl", sha256: 64 },
			created: "2026-12-16T10:00:00.000Z",
		},
	);
	assert.equal(ep({ abandoned: true }).id, e.id, "the same session is the same episode");
	const long = ep({
		calls: Array.from({ length: MAX_CALLS + 5 }, (_, i) => ["step", { action: [i % 2], pad: "x".repeat(400) }]),
	});
	assert.equal(long.calls.length, MAX_CALLS);
	assert.equal(long.calls_omitted, 5);
	assert.ok(long.calls[0].arguments.endsWith("...") && long.calls[0].arguments.length === 303);
});

test("sessions that are no model's evidence are skipped with their reason", () => {
	const skip = (text: string) => (episodeFromSession(text, "f") as { skip: string }).skip;
	assert.equal(skip("{}\n"), "not a pi session file (no session header)");
	assert.equal(skip(session().replace(/.*robot_result.*\n/, "")), "no robot result");
	assert.equal(skip(session({ extra: { env_error: true } })), "the environment failed");
	assert.equal(skip(session({ extra: { planner_error: "boom" } })), "the planner failed");
	for (const p of ["human", "flash", "replay"])
		assert.equal(skip(session({ planner: p })), `planned by ${p}, not a model`);
	for (const p of ["ensemble", "fallback", "roles", "score", "finetuned"])
		assert.ok("episode" in episodeFromSession(session({ planner: p }), "f"), p);
	assert.equal(skip(session().replace(/.*robot_task.*\n/, "")), "no robot_task entry on the result's branch");
	assert.equal(skip(`${session()}not json\n`), "a line is not JSON");
});

test("retrieval ranks by task text, leaves out the same instance and failures, and renders a bounded section", () => {
	const mk = (task: Record<string, string>, success = true, calls?: [string, unknown][]) =>
		ep({ task, success, calls });
	const all = [
		mk({ task: "put the red mug on the plate", seed: "0" }),
		mk({ task: "put the red mug on the plate", seed: "1" }),
		mk({ task: "open the top drawer", seed: "0" }),
		mk({ task: "put the blue bowl in the sink", seed: "0" }),
		mk({ task: "put the red mug in the sink", seed: "2" }, false),
	];
	const query = { task: "put the red mug on the plate", seed: "1" };
	const found = retrieve(all, query, 3);
	assert.deepEqual(
		found.map((r) => r.episode.task),
		[
			{ task: "put the red mug on the plate", seed: "0" },
			{ task: "put the blue bowl in the sink", seed: "0" },
		],
	);
	assert.equal(found[0].score, 1);
	assert.ok(found[1].score > 0 && found[1].score < 1);
	assert.equal(retrieve(all, query, 3, false).length, 3, "with failures too");
	assert.deepEqual(retrieve(all, { task: "zzz" }, 3), []);
	assert.deepEqual(tokens("PickCube-v1 libero_10: put the mug on the plate"), [
		"pick",
		"cube",
		"libero",
		"10",
		"put",
		"mug",
		"plate",
	]);
	const section = renderDemos(found);
	assert.match(section, /^# Earlier episodes\n/);
	assert.match(
		section,
		/## Episode 1: task=put the red mug on the plate, seed=0 \(succeeded, 2 tool calls\)\n1\. step \{"action":\[1\]\}\n2\. finish /,
	);
	assert.match(section, /Summary: balanced/);
	assert.equal(renderDemos([]), "");
	const huge = Array.from({ length: 40 }, (_, i) => ({
		episode: mk(
			{ task: `t${i}` },
			true,
			Array.from({ length: 50 }, () => ["step", { a: "y".repeat(200) }]),
		),
		score: 1,
	}));
	assert.ok(renderDemos(huge).length <= 12_000);
});

test("a store keeps one file per episode, never rewrites one, and is never under ~/.pi", (t) => {
	const d = tmp(t);
	const e = ep();
	assert.equal(writeEpisode(d, e), true);
	assert.equal(writeEpisode(d, e), false);
	assert.deepEqual(readdirSync(join(d, "gym_bridge")), [`${e.id}.json`]);
	assert.deepEqual(readEpisodes(d, "gym_bridge"), [e]);
	assert.deepEqual(readEpisodes(d, "libero"), []);
	assert.deepEqual(readEpisodes(d, "../x"), []);
	writeFileSync(join(d, "gym_bridge", "broken.json"), "{");
	assert.equal(readEpisodes(d, "gym_bridge").length, 1);
	const home = join(d, "home");
	withHome(home, () =>
		assert.throws(() => checkStore(join(home, ".pi", "episodes")), /a store is never under .*\.pi/),
	);
	assert.throws(() => writeEpisode(d, { ...e, robot: "../up" } as Episode), /is not a robot name/);
});

test("a store reached through a link into ~/.pi is refused before anything is written there", (t) => {
	const d = tmp(t);
	const home = join(d, "home");
	const pi = join(home, ".pi");
	mkdirSync(join(pi, "sub"), { recursive: true });
	mkdirSync(join(d, "elsewhere"));
	symlinkSync(join(pi, "sub"), join(d, "into-pi")); // a link to a folder in ~/.pi
	symlinkSync(join(pi, "later"), join(d, "dangling")); // a link to a folder in ~/.pi that does not exist yet
	symlinkSync(join(d, "elsewhere"), join(d, "out")); // a link to a folder outside it
	const e = ep();
	withHome(home, () => {
		for (const store of [
			join(d, "into-pi", "new"),
			join(d, "into-pi"),
			join(d, "dangling"),
			join(d, "dangling", "x"),
		]) {
			assert.throws(() => checkStore(store), /a store is never under .*\.pi/, store);
			assert.throws(() => writeEpisode(store, e), /a store is never under .*\.pi/, store);
		}
		assert.ok(!existsSync(join(pi, "sub", "new")) && !existsSync(join(pi, "later")), "nothing was created in ~/.pi");
		// A spelling that a volume folding case opens as ~/.pi.
		assert.throws(() => checkStore(join(home, ".PI", "x")), /never under/);
		// Through a link to a folder outside ~/.pi, the store is written where the link leads.
		assert.equal(writeEpisode(join(d, "out", "store"), e), true);
		assert.ok(existsSync(join(d, "elsewhere", "store", "gym_bridge", `${e.id}.json`)));
	});
	withHome(home, () => {
		// A robot folder that links into ~/.pi, in a store that does not.
		mkdirSync(join(pi, "agent"));
		mkdirSync(join(d, "plain"));
		symlinkSync(join(pi, "agent"), join(d, "plain", "gym_bridge"));
		assert.throws(() => writeEpisode(join(d, "plain"), e), /never under/);
		assert.throws(() => readEpisodes(join(d, "plain"), "gym_bridge"), /never under/);
		assert.deepEqual(readdirSync(join(pi, "agent")), [], "nothing was written through the robot folder");
		// As written inside ~/.pi, even where a link there leads outside it.
		symlinkSync(join(d, "elsewhere"), join(pi, "out"));
		assert.throws(() => checkStore(join(pi, "out", "x")), /never under/);
		// A sibling of ~/.pi is not ~/.pi.
		assert.equal(writeEpisode(join(home, ".pistore"), e), true);
		assert.equal(checkStore(join(home, ".pi-episodes")), join(home, ".pi-episodes"));
	});
	// Before ~/.pi exists, a case-folding volume would still create ~/.PI as ~/.pi.
	const fresh = join(d, "fresh-home");
	mkdirSync(fresh);
	withHome(fresh, () => assert.throws(() => checkStore(join(fresh, ".PI", "episodes")), /never under/));
	// A home the system cannot walk into (here a file): nothing can be under its .pi, so a store elsewhere is fine.
	writeFileSync(join(d, "home-file"), "");
	withHome(join(d, "home-file"), () => assert.equal(checkStore(join(d, "elsewhere")), join(d, "elsewhere")));
	// ~/.pi itself a link: a store where it leads is pi's state too.
	const home2 = join(d, "home2");
	mkdirSync(home2);
	mkdirSync(join(d, "pi-state"));
	symlinkSync(join(d, "pi-state"), join(home2, ".pi"));
	withHome(home2, () => assert.throws(() => checkStore(join(d, "pi-state", "episodes")), /never under/));
	const r = spawnSync(process.execPath, [SCRIPT, "add", join(d, "into-pi", "cli"), join(d, "elsewhere")], {
		encoding: "utf8",
		env: { ...process.env, HOME: home },
	});
	assert.equal(r.status, 1);
	assert.match(r.stderr, /never under/);
	assert.ok(!existsSync(join(pi, "sub", "cli")));
});

test("episodes.mjs add stores the sessions of a directory and skips the rest; search prints the retrieved episodes", (t) => {
	const d = tmp(t);
	const runs = join(d, "runs");
	mkdirSync(runs);
	const name = (i: number) => `2026-12-16T10-00-0${i}-000Z_s${i}.jsonl`;
	const write = (i: number, o: Opts) =>
		writeFileSync(join(runs, name(i)), session(o).replace('"id":"s1"', `"id":"s${i}"`));
	write(1, { task: { task: "CartPole-v1", seed: "0" } });
	write(2, { task: { task: "CartPole-v1", seed: "1" }, planner: "human" });
	write(3, { task: { task: "Acrobot-v1", seed: "0" }, success: false });
	writeFileSync(join(runs, "notes.jsonl"), session()); // not a name pi writes: not read from a directory
	const store = join(d, "store");
	const r = spawnSync(process.execPath, [SCRIPT, "add", store, runs], { encoding: "utf8" });
	assert.equal(r.status, 0, r.stderr);
	assert.deepEqual(JSON.parse(r.stdout), { sessions: 3, added: 2, already: 0, skipped: 1 });
	assert.match(r.stderr, /s2\.jsonl: skipped: planned by human, not a model/);
	const again = spawnSync(process.execPath, [SCRIPT, "add", store, join(runs, name(1))], { encoding: "utf8" });
	assert.deepEqual(JSON.parse(again.stdout), { sessions: 1, added: 0, already: 1, skipped: 0 });
	const s = spawnSync(
		process.execPath,
		[SCRIPT, "search", store, "--robot", "gym_bridge", "--task", '{"task":"CartPole-v1","seed":4}'],
		{ encoding: "utf8" },
	);
	assert.equal(s.status, 0, s.stderr);
	assert.deepEqual(
		JSON.parse(s.stdout).map((x: any) => [x.task.task, x.score]),
		[["CartPole-v1", 1]],
	);
	const same = spawnSync(
		process.execPath,
		[SCRIPT, "search", store, "--robot", "gym_bridge", "--task", '{"task":"CartPole-v1","seed":"0"}'],
		{ encoding: "utf8" },
	);
	assert.deepEqual(JSON.parse(same.stdout), [], "the same instance is never retrieved");
	const bad = spawnSync(process.execPath, [SCRIPT, "search", store, "--robot", "gym_bridge", "--task", "[1]"], {
		encoding: "utf8",
	});
	assert.equal(bad.status, 1);
	assert.match(bad.stderr, /--task must be a JSON object/);
	const home = join(d, "home");
	const pi = spawnSync(process.execPath, [SCRIPT, "add", join(home, ".pi", "e"), runs], {
		encoding: "utf8",
		env: { ...process.env, HOME: home },
	});
	assert.equal(pi.status, 1);
	assert.match(pi.stderr, /never under/);
});

/** A stub pi with flags and handlers, enough for the demos capability. */
function fakePi(flags: Record<string, unknown>) {
	const handlers = new Map<string, ((e: any) => any)[]>();
	const registered: Record<string, unknown> = {};
	const pi = {
		registerFlag: (name: string, o: { default?: unknown }) => {
			registered[name] = name in flags ? flags[name] : o.default;
		},
		getFlag: (name: string) => registered[name],
		on: (name: string, fn: any) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
	} as unknown as ExtensionAPI;
	const fire = (name: string, event: any = {}) => (handlers.get(name) ?? []).map((fn) => fn(event));
	return { pi, fire };
}

test("--demos adds the retrieved episodes to the prompt once per session and records them; off adds nothing", (t) => {
	const d = tmp(t);
	writeEpisode(d, ep({ task: { task: "CartPole-v1", seed: "0" } }));
	let task = { task: "CartPole-v1", seed: "5" };
	const f = fakePi({ demos: "2", "demos-dir": d });
	const dm = demos(f.pi, { robot: "gym_bridge", task: () => task });
	f.fire("session_start");
	const [first] = f.fire("before_agent_start", { systemPrompt: "ROBOT PROMPT" });
	assert.match(first.systemPrompt, /^ROBOT PROMPT\n\n# Earlier episodes\n/);
	task = { task: "Acrobot-v1", seed: "0" };
	const [second] = f.fire("before_agent_start", { systemPrompt: "ROBOT PROMPT" });
	assert.equal(second.systemPrompt, first.systemPrompt, "chosen once per session");
	const rec = dm.result().demos as any;
	assert.equal(rec.k, 2);
	assert.equal(rec.store_episodes, 1);
	assert.deepEqual(
		rec.retrieved.map((r: any) => [r.task.seed, r.score, r.success]),
		[["0", 1, true]],
	);
	assert.equal(dm.on(), true);
	// a new session chooses again: nothing is like Acrobot
	f.fire("session_start");
	assert.deepEqual(f.fire("before_agent_start", { systemPrompt: "P" }), [undefined]);
	assert.deepEqual((dm.result().demos as any).retrieved, []);
	// off
	const off = fakePi({});
	const dOff = demos(off.pi, { robot: "gym_bridge", task: () => task });
	assert.deepEqual(off.fire("before_agent_start", { systemPrompt: "P" }), [undefined]);
	assert.deepEqual(dOff.result(), {});
	assert.equal(dOff.on(), false);
	// no store named
	const none = fakePi({ demos: "1" });
	const dNone = demos(none.pi, { robot: "gym_bridge", task: () => task });
	assert.equal((dNone.result().demos as any).error, "--demos needs --demos-dir or dirs.episodes");
});

test("a run with --demos lists mem/episodes and mem/retrieval among its modules", () => {
	const base = {
		robot: "gym_bridge",
		units: false,
		vdm: false,
		privileged: false,
		anchored: false,
		xpolicy: false,
		motormind: false,
		verified: false,
		keepImages: 0,
		memory: false,
		planner: "model",
		requires: [],
		tools: [],
	};
	assert.ok(runModules({ ...base, demos: true }).includes("mem/episodes"));
	assert.ok(runModules({ ...base, demos: true }).includes("mem/retrieval"));
	assert.ok(!runModules(base).includes("mem/retrieval"));
	assert.ok(
		readFileSync(fileURLToPath(new URL("../src/infra/modules/registry.json", import.meta.url)), "utf8").includes(
			'"id": "mem/retrieval",\n\t\t\t"state": "partial"',
		),
	);
});

test("defineRobot mounts --demos: the robot's prompt gets the section after it, and the result row records demos and the modules", async (t) => {
	const d = tmp(t);
	writeEpisode(d, ep({ robot: "toy", task: { task: "stack", seed: "0" } }));
	const handlers = new Map<string, ((e: any, c: any) => any)[]>();
	const flags: Record<string, unknown> = {};
	const values: Record<string, unknown> = deployFlags({ demos: "1", "demos-dir": d, task: "stack", seed: "3" });
	const entries: { type: string; data: any }[] = [];
	const tools = new Map<string, any>();
	const pi = {
		on: (name: string, fn: any) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, o: { default?: unknown }) => {
			flags[name] = name in values ? values[name] : o.default;
		},
		// the toy robot registers no task flags of its own: they read as given on the command line
		getFlag: (name: string) => (name in flags ? flags[name] : values[name]),
		registerProvider: () => {},
		registerTool: (tool: any) => tools.set(tool.name, tool),
		registerCommand: () => {},
		setActiveTools: () => {},
		getActiveTools: () => [],
		appendEntry: (type: string, data: any) => entries.push({ type, data }),
		events: { emit: () => {}, on: () => () => {} },
	} as unknown as ExtensionAPI;
	const ctx = {
		hasUI: false,
		cwd: "/",
		ui: { notify: () => {} },
		model: undefined,
		sessionManager: { getBranch: () => [], getSessionId: () => "s" },
		abort: () => {},
	};
	defineRobot(pi, {
		name: "toy",
		task: ["task", "seed"],
		keepImages: 1,
		prompt: () => "TOY PROMPT",
		start: async () => ["finish"],
		result: () => ({}),
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
			result: (p) => ({ content: [{ type: "text", text: p.status }], details: p }),
		},
	});
	for (const fn of handlers.get("session_start") ?? []) await fn({ type: "session_start" }, ctx);
	// pi chains before_agent_start: each handler sees the prompt the ones before it returned.
	let prompt = "PI DEFAULT";
	for (const fn of handlers.get("before_agent_start") ?? []) {
		const r = await fn({ type: "before_agent_start", systemPrompt: prompt }, ctx);
		if (r?.systemPrompt) prompt = r.systemPrompt;
	}
	assert.match(
		prompt,
		/^TOY PROMPT\n\n[\s\S]*\n\n# Earlier episodes\n[\s\S]*## Episode 1: task=stack, seed=0 \(succeeded/,
	);
	for (const fn of handlers.get("agent_start") ?? []) await fn({ type: "agent_start" }, ctx);
	await tools.get("finish").execute("1", { status: "success", summary: "ok" });
	for (const fn of handlers.get("agent_end") ?? []) await fn({ type: "agent_end" }, ctx);
	const [result] = entries.filter((e) => e.type === RESULT_ENTRY).map((e) => e.data);
	assert.deepEqual(
		result.demos.retrieved.map((r: any) => r.task),
		[{ task: "stack", seed: "0" }],
	);
	assert.ok(result.modules.includes("mem/episodes") && result.modules.includes("mem/retrieval"));
});
