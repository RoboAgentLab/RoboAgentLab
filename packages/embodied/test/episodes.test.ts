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
	MAX_SECTION,
	readDemoFile,
	readEpisodes,
	renderDemos,
	renderExamples,
	retrieve,
	retrieveExamples,
	tokens,
	writeEpisode,
} from "../src/infra/episodes.ts";
import { type RunFacts, runModules } from "../src/infra/modules/run.ts";
import { canonical } from "../src/infra/records.ts";
import { CONTEXT_VERSION_ENTRY, sha256 } from "../src/planner/context-version.ts";
import { defineRobot, RESULT_ENTRY } from "../src/robot.ts";
import { deployFlags, useDeployment } from "./helpers/deployment.ts";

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
			// As robot.ts writes it: the planner's models are in the result's context version.
			context_version: { git_commit: "abc123", planner_models: ["selfhost/m"] },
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

test("an episode's models are the planner models its result's context version names", () => {
	// The fallback planner's own top-level planner_models counts the turns each model planned: it names no models.
	const fallback = ep({
		planner: "fallback",
		extra: {
			planner_models: { primary: 3, fallback: 1 },
			context_version: { planner_models: ["selfhost/a", "selfhost/b"] },
		},
	});
	assert.deepEqual(fallback.models, ["selfhost/a", "selfhost/b"]);
	// A top-level list counts only where the context version has none; neither, no models.
	assert.deepEqual(ep({ extra: { planner_models: ["selfhost/x"] } }).models, ["selfhost/m"]);
	assert.deepEqual(ep({ extra: { context_version: {}, planner_models: ["selfhost/x"] } }).models, ["selfhost/x"]);
	assert.deepEqual(ep({ extra: { context_version: {} } }).models, []);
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
	const { text: section, shown } = renderDemos(found);
	assert.match(section, /^# Earlier episodes\n/);
	assert.match(
		section,
		/## Episode 1: task=put the red mug on the plate, seed=0 \(succeeded, 2 tool calls\)\n1\. step \{"action":\[1\]\}\n2\. finish /,
	);
	assert.match(section, /Summary: balanced/);
	assert.deepEqual(
		shown,
		found.map((r) => r.episode.id),
	);
	assert.deepEqual(renderDemos([]), { text: "", shown: [] });
	const huge = Array.from({ length: 40 }, (_, i) => ({
		episode: mk(
			{ task: `t${i}` },
			true,
			Array.from({ length: 50 }, () => ["step", { a: "y".repeat(200) }]),
		),
		score: 1,
	}));
	const bounded = renderDemos(huge);
	assert.ok(bounded.text.length <= 12_000);
	// What the cap left out is not among the shown: those are the episodes in the section, in order.
	assert.ok(bounded.shown.length > 0 && bounded.shown.length < huge.length);
	assert.deepEqual(
		bounded.shown,
		huge.slice(0, bounded.shown.length).map((r) => r.episode.id),
	);
	assert.equal(bounded.text.split("\n## Episode ").length - 1, bounded.shown.length);
});

test("a store keeps one file per episode, never rewrites one, and is never under ~/.pi", (t) => {
	const d = tmp(t);
	const e = ep();
	assert.deepEqual(writeEpisode(d, e), { added: true, id: e.id });
	assert.deepEqual(writeEpisode(d, e), { added: false, id: e.id });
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
		assert.equal(writeEpisode(join(d, "out", "store"), e).added, true);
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
		assert.equal(writeEpisode(join(home, ".pistore"), e).added, true);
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
	const stored = ep({ task: { task: "CartPole-v1", seed: "0" } });
	writeEpisode(d, stored);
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
	// Since --demos-file: how they were chosen, how many the store holds, and the ids the section shows.
	assert.deepEqual(
		[rec.kind, rec.source, rec.dir, rec.examples, rec.shown],
		["retrieved", "store", d, 1, [stored.id]],
	);
	assert.deepEqual(dm.use(), { source: "store", kind: "retrieved" });
	assert.equal(dm.digest(), null, "a store is not versioned");
	assert.equal(dm.on(), true);
	// a new session chooses again: nothing is like Acrobot
	f.fire("session_start");
	assert.deepEqual(f.fire("before_agent_start", { systemPrompt: "P" }), [undefined]);
	assert.deepEqual((dm.result().demos as any).retrieved, []);
	assert.deepEqual((dm.result().demos as any).shown, []);
	// A store of four episodes, two of them retrieved: `examples` counts what the store holds, not what was shown.
	const many = join(d, "many");
	for (const e of [
		ep({ task: { task: "CartPole-v1", seed: "1" } }),
		ep({ task: { task: "CartPole-v1", seed: "2" } }),
		ep({ task: { task: "CartPole-v1", seed: "3" }, success: false }),
		ep({ task: { task: "Acrobot-v1", seed: "0" } }),
	])
		writeEpisode(many, e);
	const g = fakePi({ demos: "2", "demos-dir": many });
	const dMany = demos(g.pi, { robot: "gym_bridge", task: () => ({ task: "CartPole-v1", seed: "9" }) });
	g.fire("session_start");
	g.fire("before_agent_start", { systemPrompt: "P" });
	const four = dMany.result().demos as any;
	assert.deepEqual([four.store_episodes, four.examples, four.retrieved.length, four.shown.length], [4, 4, 2, 2]);
	// off
	const off = fakePi({});
	const dOff = demos(off.pi, { robot: "gym_bridge", task: () => task });
	assert.deepEqual(off.fire("before_agent_start", { systemPrompt: "P" }), [undefined]);
	assert.deepEqual(dOff.result(), {});
	assert.equal(dOff.on(), false);
	assert.equal(dOff.use(), undefined);
	// No store named (no --demos-dir, and a deployment without dirs.episodes): the start is refused, and a host that
	// prompts anyway records why.
	useDeployment({});
	const none = fakePi({ demos: "1" });
	const dNone = demos(none.pi, { robot: "gym_bridge", task: () => task });
	assert.equal(dNone.configError(), "--demos needs --demos-dir or dirs.episodes");
	assert.equal((dNone.result().demos as any).error, "--demos needs --demos-dir or dirs.episodes");
});

/**
 * The episode a store held for `e`'s session when episodes read the models from a top-level list, which robot.ts does
 * not write: no models, and an id of that content.
 */
function storedWithoutModels(e: Episode): Episode {
	const { id: _, ...body } = e;
	const old = { ...body, models: [] };
	return { id: `${e.robot}-${sha256(canonical(old)).slice(0, 16)}`, ...old };
}

/** `e` written into `store` as writeEpisode lays a file out, whatever the store holds already. */
function putEpisode(store: string, e: Episode) {
	mkdirSync(join(store, e.robot), { recursive: true });
	writeFileSync(join(store, e.robot, `${e.id}.json`), `${JSON.stringify(e, null, 2)}\n`);
}

test("a session stored under an earlier id is not stored again: add counts it as stored and names that id", (t) => {
	const d = tmp(t);
	const file = join(d, "2026-12-16T10-00-00-000Z_s1.jsonl");
	writeFileSync(file, session());
	const got = episodeFromSession(readFileSync(file, "utf8"), file);
	assert.ok("episode" in got);
	const before = storedWithoutModels(got.episode);
	assert.notEqual(before.id, got.episode.id, "the models are part of the content the id digests");
	const store = join(d, "store");
	putEpisode(store, before);
	const r = spawnSync(process.execPath, [SCRIPT, "add", store, file], { encoding: "utf8" });
	assert.equal(r.status, 0, r.stderr);
	assert.deepEqual(JSON.parse(r.stdout), { sessions: 1, added: 0, already: 1, skipped: 0 });
	assert.ok(r.stderr.split("\n").includes(`${file}: already stored ${before.id}`), r.stderr);
	assert.deepEqual(readdirSync(join(store, "gym_bridge")), [`${before.id}.json`]);
	// Adding the session again does not refresh what is stored: it keeps no models.
	assert.deepEqual(
		readEpisodes(store, "gym_bridge").map((e) => [e.id, e.models]),
		[[before.id, []]],
	);
	assert.deepEqual(writeEpisode(store, got.episode), { added: false, id: before.id });
	// Another session of the same task is another episode.
	const other = ep({ task: { task: "CartPole-v1", seed: "1" } });
	assert.deepEqual(writeEpisode(store, other), { added: true, id: other.id });
	// One add sees what it wrote itself: a renamed copy named after the session is the session stored already.
	const copy = join(d, "copy.jsonl");
	writeFileSync(copy, readFileSync(file));
	const fresh = join(d, "fresh");
	const both = spawnSync(process.execPath, [SCRIPT, "add", fresh, file, copy], { encoding: "utf8" });
	assert.equal(both.status, 0, both.stderr);
	assert.deepEqual(JSON.parse(both.stdout), { sessions: 2, added: 1, already: 1, skipped: 0 });
	assert.ok(both.stderr.split("\n").includes(`${copy}: already stored ${got.episode.id}`), both.stderr);
	assert.deepEqual(readdirSync(join(fresh, "gym_bridge")), [`${got.episode.id}.json`]);
});

test("a store holding one session under two ids shows it once, the first in id order: to retrieval, search, freeze and --demos", (t) => {
	const d = tmp(t);
	const store = join(d, "store");
	const now = ep({ task: { task: "CartPole-v1", seed: "0" } });
	const before = storedWithoutModels(now);
	for (const e of [now, before]) putEpisode(store, e);
	assert.equal(readdirSync(join(store, "gym_bridge")).length, 2);
	const first = [now, before].map((e) => e.id).sort()[0];
	const task = { task: "CartPole-v1", seed: "4" };
	assert.deepEqual(
		readEpisodes(store, "gym_bridge").map((e) => e.id),
		[first],
	);
	// Adding either of the pair again names the id the readers show it under.
	for (const e of [now, before]) assert.deepEqual(writeEpisode(store, e), { added: false, id: first });
	assert.equal(readdirSync(join(store, "gym_bridge")).length, 2);
	assert.deepEqual(
		retrieve(readEpisodes(store, "gym_bridge"), task, 3).map((r) => r.episode.id),
		[first],
	);
	const script = (...args: string[]) =>
		spawnSync(process.execPath, [SCRIPT, ...args, "--robot", "gym_bridge", "--task", JSON.stringify(task)], {
			encoding: "utf8",
		});
	const found = script("search", store);
	assert.equal(found.status, 0, found.stderr);
	assert.deepEqual(
		JSON.parse(found.stdout).map((x: Episode) => x.id),
		[first],
	);
	const frozen = script("freeze", store, "--out", join(d, "demos.json"));
	assert.equal(frozen.status, 0, frozen.stderr);
	assert.deepEqual(JSON.parse(frozen.stdout).examples, [first]);
	const f = fakePi({ demos: "3", "demos-dir": store });
	const dm = demos(f.pi, { robot: "gym_bridge", task: () => task });
	assert.equal(dm.configError(), undefined);
	f.fire("session_start");
	const [p] = f.fire("before_agent_start", { systemPrompt: "P" });
	assert.equal(p.systemPrompt.split("\n## Episode ").length - 1, 1);
	const rec = dm.result().demos as any;
	assert.deepEqual(
		[rec.store_episodes, rec.examples, rec.retrieved.map((r: any) => r.id), rec.shown],
		[1, 1, [first], [first]],
	);
});

test("--demos k refuses the start with a store under ~/.pi; an empty store, or one not made yet, runs with no examples", (t) => {
	const d = tmp(t);
	/** As robot.ts runs the capability: the start's check, its session_start, then the first prompt. */
	const run = (flags: Record<string, unknown>) => {
		const f = fakePi(flags);
		const dm = demos(f.pi, { robot: "gym_bridge", task: () => ({ task: "CartPole-v1", seed: "0" }) });
		const refused = dm.configError();
		f.fire("session_start");
		return { dm, refused, prompt: f.fire("before_agent_start", { systemPrompt: "P" }) };
	};
	const home = join(d, "home");
	const pi = join(home, ".pi");
	mkdirSync(join(pi, "agent"), { recursive: true });
	symlinkSync(pi, join(d, "pi-link"));
	mkdirSync(join(d, "linked"));
	symlinkSync(join(pi, "agent"), join(d, "linked", "gym_bridge")); // a store whose robot folder links into ~/.pi
	withHome(home, () => {
		const stores = [
			join(pi, "episodes"),
			join(d, "pi-link", "episodes"),
			join(home, ".PI", "episodes"),
			join(d, "linked"),
		];
		for (const dir of stores) {
			const r = run({ demos: "2", "demos-dir": dir });
			assert.match(r.refused ?? "", /^episodes: a store is never under .*\.pi \(pi's own state\)/, dir);
			// A host that prompts anyway gets no section, and the result names the reason.
			assert.deepEqual(r.prompt, [undefined], dir);
			assert.equal((r.dm.result().demos as any).error, r.refused, dir);
		}
		// The deployment's store is checked as --demos-dir is.
		useDeployment({ dirs: { episodes: join(pi, "episodes") } });
		try {
			assert.match(run({ demos: "2" }).refused ?? "", /^episodes: a store is never under/);
			// Off, no store is looked at.
			assert.equal(run({}).refused, undefined);
		} finally {
			useDeployment({});
		}
	});
	assert.deepEqual(readdirSync(pi), ["agent"], "nothing was made in ~/.pi");
	// A store that is empty, or not made yet, is no reason to refuse: the run records that it found nothing.
	mkdirSync(join(d, "empty"));
	for (const dir of [join(d, "empty"), join(d, "not-yet")]) {
		const r = run({ demos: "2", "demos-dir": dir });
		assert.equal(r.refused, undefined, dir);
		assert.deepEqual(r.prompt, [undefined], dir);
		assert.deepEqual(r.dm.result().demos, {
			kind: "retrieved",
			source: "store",
			k: 2,
			dir,
			store_episodes: 0,
			examples: 0,
			retrieved: [],
			shown: [],
		});
	}
	assert.ok(!existsSync(join(d, "not-yet")), "a run never writes its store");
});

test("a run with examples lists loop/demos, with mem/episodes for the store and mem/retrieval when retrieving", () => {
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
	const listed = (demos?: RunFacts["demos"]) =>
		runModules({ ...base, demos }).filter((m) => m.startsWith("loop/") || m.startsWith("mem/"));
	assert.deepEqual(listed({ source: "store", kind: "retrieved" }), [
		"loop/demos",
		"mem/episodes",
		"mem/history",
		"mem/retrieval",
	]);
	assert.deepEqual(listed({ source: "file", kind: "fixed" }), ["loop/demos", "mem/history"]);
	assert.deepEqual(listed({ source: "file", kind: "retrieved" }), ["loop/demos", "mem/history", "mem/retrieval"]);
	assert.deepEqual(listed(), ["mem/history"]);
	assert.ok(
		readFileSync(fileURLToPath(new URL("../src/infra/modules/registry.json", import.meta.url)), "utf8").includes(
			'"id": "mem/retrieval",\n\t\t\t"state": "partial"',
		),
	);
});

/**
 * The toy robot through defineRobot, with `values` as its command line. `prompt()` chains before_agent_start as pi
 * does (each handler sees the prompt the ones before it returned); `episode()` runs one that finishes at once and
 * returns the result row.
 */
function toyRobot(values: Record<string, unknown>, o: { hasUI?: boolean } = {}) {
	const handlers = new Map<string, ((e: any, c: any) => any)[]>();
	const flags: Record<string, unknown> = {};
	const given = deployFlags(values);
	const entries: { type: string; data: any }[] = [];
	const tools = new Map<string, any>();
	const notes: string[] = [];
	const pi = {
		on: (name: string, fn: any) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, o: { default?: unknown }) => {
			flags[name] = name in given ? given[name] : o.default;
		},
		// the toy robot registers no task flags of its own: they read as given on the command line
		getFlag: (name: string) => (name in flags ? flags[name] : given[name]),
		registerProvider: () => {},
		registerTool: (tool: any) => tools.set(tool.name, tool),
		registerCommand: () => {},
		setActiveTools: () => {},
		getActiveTools: () => [],
		appendEntry: (type: string, data: any) => entries.push({ type, data }),
		events: { emit: () => {}, on: () => () => {} },
	} as unknown as ExtensionAPI;
	const ctx = {
		hasUI: o.hasUI ?? false,
		cwd: "/",
		ui: { notify: (text: string) => notes.push(text) },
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
	const emit = async (name: string) => {
		for (const fn of handlers.get(name) ?? []) await fn({ type: name }, ctx);
	};
	const prompt = async () => {
		let text = "PI DEFAULT";
		for (const fn of handlers.get("before_agent_start") ?? []) {
			const r = await fn({ type: "before_agent_start", systemPrompt: text }, ctx);
			if (r?.systemPrompt) text = r.systemPrompt;
		}
		return text;
	};
	const result = () => entries.filter((e) => e.type === RESULT_ENTRY).map((e) => e.data)[0];
	const episode = async () => {
		await emit("agent_start");
		await tools.get("finish").execute("1", { status: "success", summary: "ok" });
		await emit("agent_end");
		return result();
	};
	const context = async (messages: any[]) => {
		let out = messages;
		for (const fn of handlers.get("context") ?? [])
			out = (await fn({ type: "context", messages: out }, ctx))?.messages ?? out;
		return out;
	};
	return { emit, prompt, episode, result, entries, notes, context };
}

test("defineRobot mounts --demos: the robot's prompt gets the section after it, and the result row records demos and the modules", async (t) => {
	const d = tmp(t);
	writeEpisode(d, ep({ robot: "toy", task: { task: "stack", seed: "0" } }));
	const toy = toyRobot({ demos: "1", "demos-dir": d, task: "stack", seed: "3" });
	await toy.emit("session_start");
	assert.match(
		await toy.prompt(),
		/^TOY PROMPT\n\n[\s\S]*\n\n# Earlier episodes\n[\s\S]*## Episode 1: task=stack, seed=0 \(succeeded/,
	);
	const result = await toy.episode();
	assert.deepEqual(
		result.demos.retrieved.map((r: any) => r.task),
		[{ task: "stack", seed: "0" }],
	);
	assert.ok(result.modules.includes("mem/episodes") && result.modules.includes("mem/retrieval"));
	// Since --demos-file, a store run lists loop/demos too, and records no file digest: a store is not versioned.
	assert.ok(result.modules.includes("loop/demos"));
	assert.equal(result.context_version.demos_digest, null);
	// No store named: the robot does not start, and says why.
	const none = toyRobot({ demos: "1", task: "stack", seed: "3" }, { hasUI: true });
	await none.emit("session_start");
	await none.emit("session_shutdown");
	assert.match(none.notes.join("\n"), /^toy unavailable: --demos needs --demos-dir or dirs\.episodes/);
	assert.deepEqual([none.result().env_error, none.result().demos], [true, undefined]);
	// A store not made yet: the robot starts, and its result records that the store held nothing.
	const later = toyRobot({ demos: "1", "demos-dir": join(d, "later"), task: "stack", seed: "3" });
	await later.emit("session_start");
	assert.doesNotMatch(await later.prompt(), /# Earlier episodes/);
	const ran = await later.episode();
	assert.deepEqual(
		[ran.env_error, ran.demos.store_episodes, ran.demos.shown, ran.modules.includes("mem/episodes")],
		[false, 0, [], true],
	);
});

const EXAMPLES = [
	{ id: "mug", task: { task: "put the red mug on the plate" }, text: "1. pick mug\n2. place plate" },
	{ task: { task: "open the top drawer", seed: 2 }, text: "1. pull drawer\n" },
	{ id: "bowl", task: { task: "put the blue bowl in the sink" }, text: "1. pick bowl\n2. place sink" },
];

/** A demos file in `dir` holding `examples`; its path. */
function demosFile(dir: string, examples: unknown[], name = "demos.json") {
	const file = join(dir, name);
	writeFileSync(file, `${JSON.stringify({ source: "written for this test", examples }, null, 2)}\n`);
	return file;
}

test("a demos file is read whole, with the digest of its bytes; one that does not hold its shape is refused, naming it", (t) => {
	const d = tmp(t);
	const file = demosFile(d, EXAMPLES);
	const { demos: got, sha256: digest } = readDemoFile(file);
	assert.equal(digest, sha256(readFileSync(file)));
	assert.equal(got.source, "written for this test");
	assert.deepEqual(
		got.examples.map((x) => [x.id, x.task, x.text]),
		[
			["mug", { task: "put the red mug on the plate" }, "1. pick mug\n2. place plate"],
			["#2", { task: "open the top drawer", seed: "2" }, "1. pull drawer\n"],
			["bowl", { task: "put the blue bowl in the sink" }, "1. pick bowl\n2. place sink"],
		],
	);
	const bad = join(d, "bad.json");
	const refused = (text: string, why: RegExp) => {
		writeFileSync(bad, text);
		assert.throws(
			() => readDemoFile(bad),
			(e: Error) => e.message.startsWith(`demos: ${bad}: `) && why.test(e.message),
			text,
		);
	};
	const shaped = (examples: unknown) => JSON.stringify({ source: "s", examples });
	refused("{", /: not JSON; a demos file is \{"source"/);
	refused("[1]", /: not \{"source"/);
	refused(JSON.stringify({ examples: EXAMPLES }), /: source must say where the examples come from$/);
	refused(JSON.stringify({ source: " ", examples: EXAMPLES }), /: source must say where the examples come from$/);
	refused(shaped([]), /: examples must be a list of at least one example$/);
	refused(shaped({ task: { task: "x" }, text: "t" }), /: examples must be a list/);
	refused(shaped([EXAMPLES[0], "x"]), /: example 2 is not \{"id"\?, "task", "text"\}$/);
	refused(shaped([{ task: { task: "x" } }]), /: example 1: text must be a non-empty string$/);
	refused(shaped([{ task: { task: "x" }, text: " \n" }]), /: example 1: text must be a non-empty string$/);
	// A list is no object of task fields, though its items would read as fields "0", "1", ...
	for (const task of ["x", ["x"], {}, { task: ["x"] }, { task: null }, { done: true }])
		refused(shaped([{ task, text: "t" }]), /: example 1: task must be an object of task fields/);
	refused(shaped([{ id: 3, task: { task: "x" }, text: "t" }]), /: example 1: id must be a non-empty string$/);
	refused(shaped([EXAMPLES[0], { ...EXAMPLES[2], id: "mug" }]), /: example 2: id "mug" is used twice$/);
	// An id written as another example's place names that example twice.
	refused(shaped([EXAMPLES[1], { ...EXAMPLES[0], id: "#1" }]), /: example 2: id "#1" is used twice$/);
	// The parser's own message can quote the file: it is not repeated.
	writeFileSync(bad, '{"source": "s", "examples": [token-x1y2z3]}');
	assert.throws(
		() => readDemoFile(bad),
		(e: Error) => /not JSON/.test(e.message) && !e.message.includes("x1y2z3"),
	);
	assert.throws(() => readDemoFile(join(d, "none.json")), /^Error: demos: .*none\.json: no such file$/);
	assert.throws(() => readDemoFile(d), /: not a file$/);
	// Never under ~/.pi: as written, or through a link into it; nothing there is read.
	const home = join(d, "home");
	mkdirSync(join(home, ".pi"), { recursive: true });
	const inPi = demosFile(join(home, ".pi"), EXAMPLES);
	symlinkSync(inPi, join(d, "into-pi.json"));
	withHome(home, () => {
		for (const f of [inPi, join(d, "into-pi.json"), join(home, ".PI", "demos.json")])
			assert.throws(
				() => readDemoFile(f),
				/^Error: demos: an examples file is never under .*\.pi \(pi's own state\)/,
				f,
			);
		// A sibling of ~/.pi is not ~/.pi.
		assert.equal(readDemoFile(demosFile(home, EXAMPLES, ".pi-demos.json")).demos.examples.length, 3);
	});
});

test("a demos file's examples render in order under the cap; retrieval from them ranks by task, ties in file order", (t) => {
	const d = tmp(t);
	const { demos: f } = readDemoFile(demosFile(d, EXAMPLES));
	const fixed = renderExamples(f.examples, "fixed");
	assert.equal(
		fixed.text,
		[
			"# Examples",
			"Worked examples, each with how its task was done.",
			"The scene now may differ from theirs, so check every step against what you observe.",
			"",
			"## Example 1: task=put the red mug on the plate",
			"1. pick mug",
			"2. place plate",
			"",
			"## Example 2: task=open the top drawer, seed=2",
			"1. pull drawer",
			"",
			"## Example 3: task=put the blue bowl in the sink",
			"1. pick bowl",
			"2. place sink",
		].join("\n"),
	);
	assert.deepEqual(fixed.shown, ["mug", "#2", "bowl"]);
	assert.match(
		renderExamples(f.examples, "retrieved").text,
		/^# Examples\nWorked examples of similar tasks, retrieved by task \(most similar first\)/,
	);
	assert.deepEqual(renderExamples([], "fixed"), { text: "", shown: [] });
	// The cap: the first example that does not fit ends the section.
	const big = Array.from({ length: 10 }, (_, i) => ({
		id: `e${i}`,
		task: { task: `t${i}` },
		text: "x".repeat(3_000),
		frames: [],
	}));
	const cut = renderExamples(big, "fixed");
	assert.ok(cut.text.length <= MAX_SECTION);
	assert.deepEqual(cut.shown, ["e0", "e1", "e2"]);
	assert.equal(cut.text.split("\n## Example ").length - 1, 3);
	// A short example after one that does not fit is not shown either, so the section's numbers have no gap.
	const after = renderExamples(
		[
			{ id: "fits", task: { task: "a" }, text: "1. a", frames: [] },
			{ id: "long", task: { task: "b" }, text: "x".repeat(MAX_SECTION), frames: [] },
			{ id: "short", task: { task: "c" }, text: "1. c", frames: [] },
		],
		"fixed",
	);
	assert.deepEqual(after.shown, ["fits"]);
	assert.deepEqual(
		[...after.text.matchAll(/^## Example (\d+)/gm)].map((m) => m[1]),
		["1"],
	);
	// The bound is the whole section's length: exactly MAX_SECTION characters is kept, one more is not.
	const sized = (n: number) =>
		renderExamples([{ id: "one", task: { task: "t" }, text: "x".repeat(n), frames: [] }], "fixed");
	const rest = sized(1).text.length - 1;
	assert.equal(sized(MAX_SECTION - rest).text.length, MAX_SECTION);
	assert.deepEqual(sized(MAX_SECTION - rest).shown, ["one"]);
	assert.deepEqual(sized(MAX_SECTION - rest + 1), { text: "", shown: [] });
	// Retrieval: by the task text (not the seed), best first; nothing alike, nothing; the same instance never.
	const found = retrieveExamples(f.examples, { task: "put the red mug on the plate", seed: "5" }, 2);
	assert.deepEqual(
		found.map((r) => r.example.id),
		["mug", "bowl"],
	);
	assert.equal(found[0].score, 1);
	assert.ok(found[1].score > 0 && found[1].score < 1);
	assert.deepEqual(retrieveExamples(f.examples, { task: "zzz" }, 3), []);
	assert.deepEqual(
		retrieveExamples(f.examples, { task: "open the top drawer", seed: "3" }, 3).map((r) => r.example.id),
		["#2"],
	);
	assert.deepEqual(retrieveExamples(f.examples, { task: "open the top drawer", seed: "2" }, 3), []);
	const twins = [
		{ id: "z", task: { task: "stack" }, text: "a", frames: [] },
		{ id: "a", task: { task: "stack" }, text: "b", frames: [] },
	];
	assert.deepEqual(
		retrieveExamples(twins, { task: "stack", seed: "0" }, 2).map((r) => r.example.id),
		["z", "a"],
	);
});

test("--demos-file puts every example of the file into the prompt in file order, once per session, and records its digest", (t) => {
	const d = tmp(t);
	const file = demosFile(d, EXAMPLES);
	const digest = sha256(readFileSync(file));
	const f = fakePi({ "demos-file": file });
	// The task is the second example's own instance: a fixed file is shown as written, that example too.
	const dm = demos(f.pi, { robot: "gym_bridge", task: () => ({ task: "open the top drawer", seed: "2" }) });
	assert.equal(dm.configError(), undefined);
	f.fire("session_start");
	const [first] = f.fire("before_agent_start", { systemPrompt: "ROBOT PROMPT" });
	assert.match(
		first.systemPrompt,
		/^ROBOT PROMPT\n\n# Examples\nWorked examples, each with how its task was done\.\n/,
	);
	// Every example in file order, not ranked by this task and none left out.
	assert.deepEqual(
		[...first.systemPrompt.matchAll(/^## Example (\d): task=([^,\n]+)/gm)].map((m) => [m[1], m[2]]),
		[
			["1", "put the red mug on the plate"],
			["2", "open the top drawer"],
			["3", "put the blue bowl in the sink"],
		],
	);
	assert.deepEqual(dm.result().demos, {
		kind: "fixed",
		source: "file",
		k: 0,
		file,
		sha256: digest,
		examples: 3,
		shown: ["mug", "#2", "bowl"],
	});
	assert.equal(dm.digest(), digest);
	assert.deepEqual(dm.use(), { source: "file", kind: "fixed" });
	assert.equal(dm.on(), true);
	// The file changes mid-session: the session keeps what it read.
	demosFile(d, [EXAMPLES[2]]);
	const [second] = f.fire("before_agent_start", { systemPrompt: "ROBOT PROMPT" });
	assert.equal(second.systemPrompt, first.systemPrompt, "chosen once per session");
	assert.equal(dm.digest(), digest);
	// A new session reads it again.
	f.fire("session_start");
	const [third] = f.fire("before_agent_start", { systemPrompt: "ROBOT PROMPT" });
	assert.match(
		third.systemPrompt,
		/\n\n## Example 1: task=put the blue bowl in the sink\n1\. pick bowl\n2\. place sink$/,
	);
	assert.equal(dm.digest(), sha256(readFileSync(file)));
	assert.notEqual(dm.digest(), digest);
	assert.deepEqual((dm.result().demos as any).shown, ["bowl"]);
});

test("--demos k with --demos-file takes the k examples of the file most like the task", (t) => {
	const d = tmp(t);
	const file = demosFile(d, EXAMPLES);
	const digest = sha256(readFileSync(file));
	let task = { task: "put the red mug on the plate", seed: "5" };
	const f = fakePi({ demos: "2", "demos-file": file });
	const dm = demos(f.pi, { robot: "gym_bridge", task: () => task });
	f.fire("session_start");
	const [p] = f.fire("before_agent_start", { systemPrompt: "P" });
	assert.match(
		p.systemPrompt,
		/^P\n\n# Examples\nWorked examples of similar tasks, retrieved by task \(most similar first\), each with how its task was done\.\n/,
	);
	assert.match(
		p.systemPrompt,
		/\n\n## Example 1: task=put the red mug on the plate\n1\. pick mug\n2\. place plate\n\n## Example 2: task=put the blue bowl in the sink\n1\. pick bowl\n2\. place sink$/,
	);
	const rec = dm.result().demos as any;
	assert.equal(rec.retrieved[0].score, 1);
	assert.ok(rec.retrieved[1].score > 0 && rec.retrieved[1].score < 1);
	assert.deepEqual(
		{ ...rec, retrieved: rec.retrieved.map((r: any) => [r.id, r.task]) },
		{
			kind: "retrieved",
			source: "file",
			k: 2,
			file,
			sha256: digest,
			examples: 3,
			retrieved: [
				["mug", { task: "put the red mug on the plate" }],
				["bowl", { task: "put the blue bowl in the sink" }],
			],
			shown: ["mug", "bowl"],
		},
	);
	assert.deepEqual(dm.use(), { source: "file", kind: "retrieved" });
	// Nothing in the file like the task: no section, but the run drew on the same file, which its digest names.
	task = { task: "zzz", seed: "0" };
	f.fire("session_start");
	assert.deepEqual(f.fire("before_agent_start", { systemPrompt: "P" }), [undefined]);
	assert.deepEqual(
		[(dm.result().demos as any).retrieved, (dm.result().demos as any).shown, dm.digest()],
		[[], [], digest],
	);
});

test("--demos k with --demos-file shows only the k most like the task, most similar first, whatever the file's order", (t) => {
	const d = tmp(t);
	const task = { task: "put the red mug on the plate", seed: "5" };
	// Four examples share words with the task, each scoring differently; the most similar is the file's last.
	const file = demosFile(d, [
		{ id: "drawer", task: { task: "open the top drawer" }, text: "1. pull drawer" },
		{ id: "bowl-sink", task: { task: "put the blue bowl in the sink" }, text: "1. pick bowl\n2. place sink" },
		{ id: "mug-shelf", task: { task: "put the red mug on the shelf" }, text: "1. pick mug\n2. place shelf" },
		{ id: "bowl-plate", task: { task: "put the bowl on the plate" }, text: "1. pick bowl\n2. place plate" },
		{ id: "mug-plate", task: { task: "put the red mug on the plate" }, text: "1. pick mug\n2. place plate" },
	]);
	assert.deepEqual(
		retrieveExamples(readDemoFile(file).demos.examples, task, 9).map((r) => r.example.id),
		["mug-plate", "mug-shelf", "bowl-plate", "bowl-sink"],
	);
	const f = fakePi({ demos: "2", "demos-file": file });
	const dm = demos(f.pi, { robot: "gym_bridge", task: () => task });
	f.fire("session_start");
	const [p] = f.fire("before_agent_start", { systemPrompt: "P" });
	assert.equal(
		p.systemPrompt,
		[
			"P",
			"",
			"# Examples",
			"Worked examples of similar tasks, retrieved by task (most similar first), each with how its task was done.",
			"The scene now may differ from theirs, so check every step against what you observe.",
			"",
			"## Example 1: task=put the red mug on the plate",
			"1. pick mug",
			"2. place plate",
			"",
			"## Example 2: task=put the red mug on the shelf",
			"1. pick mug",
			"2. place shelf",
		].join("\n"),
	);
	const rec = dm.result().demos as any;
	assert.deepEqual(
		[rec.examples, rec.retrieved.map((r: any) => r.id), rec.shown],
		[5, ["mug-plate", "mug-shelf"], ["mug-plate", "mug-shelf"]],
	);
	assert.ok(rec.retrieved[0].score > rec.retrieved[1].score);
});

test("a demos file that cannot be used refuses the start with the reason, as --demos-dir with it does", (t) => {
	const d = tmp(t);
	/** As robot.ts runs the capability: the start's check, its session_start, then the first prompt. */
	const run = (flags: Record<string, unknown>) => {
		const f = fakePi(flags);
		const dm = demos(f.pi, { robot: "gym_bridge", task: () => ({ task: "stack", seed: "0" }) });
		const refused = dm.configError();
		f.fire("session_start");
		return { dm, refused, prompt: f.fire("before_agent_start", { systemPrompt: "P" }) };
	};
	const broken = join(d, "broken.json");
	writeFileSync(broken, "{");
	const empty = join(d, "empty.json");
	writeFileSync(empty, JSON.stringify({ source: "s", examples: [] }));
	for (const [file, why] of [
		[broken, /: not JSON; a demos file is \{"source"/],
		[empty, /: examples must be a list of at least one example$/],
		[join(d, "none.json"), /: no such file$/],
		[d, /: not a file$/],
	] as const)
		for (const k of ["0", "2"]) {
			const r = run({ demos: k, "demos-file": file });
			assert.ok(
				r.refused?.startsWith(`demos: ${file}: `) && why.test(r.refused),
				`${file}, --demos ${k}: ${r.refused}`,
			);
			// A host that prompts anyway gets no section, and the result names the reason the check found.
			assert.deepEqual(r.prompt, [undefined], file);
			const rec = r.dm.result().demos as any;
			assert.equal(rec.error, r.refused);
			assert.deepEqual(
				[rec.kind, rec.source, rec.file, rec.sha256, rec.examples, rec.shown],
				[k === "0" ? "fixed" : "retrieved", "file", file, null, 0, []],
			);
			assert.equal(r.dm.digest(), null);
		}
	const good = demosFile(d, EXAMPLES);
	const twoSources =
		"--demos-file cannot run with --demos-dir: the examples come from the file (with --demos k, the k most like the task); drop one";
	for (const k of ["0", "2"]) {
		const both = run({ demos: k, "demos-file": good, "demos-dir": d });
		assert.equal(both.refused, twoSources);
		assert.deepEqual(both.prompt, [undefined]);
		assert.equal((both.dm.result().demos as any).error, twoSources);
		assert.equal(both.dm.digest(), null);
	}
	// Two sources are refused as such, before the file is read.
	assert.equal(run({ "demos-file": join(d, "none.json"), "demos-dir": d }).refused, twoSources);
	// The deployment's store is only --demos-dir's default: with --demos-file it is no second source.
	const was = process.env.PI_EMBODIED_DIRS_EPISODES;
	process.env.PI_EMBODIED_DIRS_EPISODES = d;
	try {
		const r = run({ "demos-file": good });
		assert.equal(r.refused, undefined);
		assert.match(r.prompt[0].systemPrompt, /# Examples/);
	} finally {
		if (was === undefined) delete process.env.PI_EMBODIED_DIRS_EPISODES;
		else process.env.PI_EMBODIED_DIRS_EPISODES = was;
	}
	// Under ~/.pi, as written, through a link or in another case: refused, never read.
	const home = join(d, "home");
	mkdirSync(join(home, ".pi"), { recursive: true });
	const inPi = demosFile(join(home, ".pi"), EXAMPLES);
	symlinkSync(inPi, join(d, "into-pi.json"));
	withHome(home, () => {
		for (const file of [inPi, join(d, "into-pi.json"), join(home, ".PI", "demos.json")]) {
			const r = run({ "demos-file": file });
			assert.match(r.refused ?? "", /^demos: an examples file is never under .*\.pi \(pi's own state\)/, file);
			assert.deepEqual(r.prompt, [undefined], file);
		}
	});
});

test("--demos-file is read by the start's check, and the session's section is that read, though the file changed since", (t) => {
	const d = tmp(t);
	const file = demosFile(d, EXAMPLES);
	const digest = sha256(readFileSync(file));
	const f = fakePi({ "demos-file": file });
	const dm = demos(f.pi, { robot: "gym_bridge", task: () => ({ task: "stack", seed: "0" }) });
	// In robot.ts's order: its start's check, this capability's session_start, then the first prompt.
	assert.equal(dm.configError(), undefined);
	f.fire("session_start");
	writeFileSync(file, "{");
	const [p] = f.fire("before_agent_start", { systemPrompt: "P" });
	assert.match(p.systemPrompt, /\n\n## Example 3: task=put the blue bowl in the sink\n1\. pick bowl\n2\. place sink$/);
	assert.deepEqual([(dm.result().demos as any).sha256, dm.digest()], [digest, digest]);
	// The next start checks the file again, and refuses it as it is now.
	assert.match(dm.configError() ?? "", /: not JSON/);
});

test("episodes.mjs freeze writes chosen episodes as a demos file that shows the calls --demos shows; a bad --out exits 1", (t) => {
	const d = tmp(t);
	const store = join(d, "store");
	const cart = ep({ task: { task: "CartPole-v1", seed: "0" } });
	const acro = ep({
		task: { task: "Acrobot-v1", seed: "1" },
		calls: [
			["step", { action: [0] }],
			["finish", { status: "success", summary: "up" }],
		],
	});
	const lost = ep({ task: { task: "CartPole-v1", seed: "2" }, success: false });
	for (const e of [cart, acro, lost]) writeEpisode(store, e);
	const freeze = (args: string[], env: NodeJS.ProcessEnv = process.env) =>
		spawnSync(process.execPath, [SCRIPT, "freeze", store, "--robot", "gym_bridge", ...args], {
			encoding: "utf8",
			env,
		});
	const out = join(d, "demos.json");
	const r = freeze(["--ids", `${acro.id},${lost.id}`, "--out", out]);
	assert.equal(r.status, 0, r.stderr);
	const { demos: file, sha256: digest } = readDemoFile(out);
	assert.deepEqual(JSON.parse(r.stdout), { out, sha256: digest, examples: [acro.id, lost.id] });
	assert.deepEqual(
		file.examples.map((x) => [x.id, x.task]),
		[
			[acro.id, acro.task],
			[lost.id, lost.task],
		],
	);
	// Round trip: below its verdict, a frozen episode's text is what renderDemos shows below the episode's heading.
	for (const [x, e, said] of [
		[file.examples[0], acro, "Succeeded, 2 tool calls:"],
		[file.examples[1], lost, "Did not succeed, 2 tool calls:"],
	] as const) {
		const [heading, ...shown] = renderDemos([{ episode: e, score: 1 }])
			.text.split("\n\n")[1]
			.split("\n");
		const [verdict, ...lines] = x.text.split("\n");
		assert.deepEqual(lines, shown);
		assert.equal(verdict, said);
		assert.ok(heading.endsWith(`(${said.slice(0, -1).toLowerCase()})`), heading);
	}
	assert.match(
		renderExamples(file.examples, "fixed").text,
		/\n\n## Example 1: task=Acrobot-v1, seed=1\nSucceeded, 2 tool calls:\n1\. step \{"action":\[0\]\}\n2\. finish \{"status":"success","summary":"up"\}\nSummary: balanced\n\n## Example 2: task=CartPole-v1, seed=2\nDid not succeed/,
	);
	// By task: the successful episodes --demos would retrieve, best first.
	const byTask = freeze(["--task", '{"task":"CartPole-v1","seed":"9"}', "--k", "3", "--out", join(d, "cart.json")]);
	assert.equal(byTask.status, 0, byTask.stderr);
	assert.deepEqual(JSON.parse(byTask.stdout).examples, [cart.id]);
	// --out is never rewritten, never under ~/.pi (as written or through a link), and nothing is left behind.
	const again = freeze(["--ids", cart.id, "--out", out]);
	assert.equal(again.status, 1);
	assert.match(again.stderr, /demos\.json exists; a frozen file is never rewritten/);
	assert.equal(readDemoFile(out).sha256, digest, "the file is as it was");
	const home = join(d, "home");
	mkdirSync(join(home, ".pi"), { recursive: true });
	symlinkSync(join(home, ".pi"), join(d, "pi-link"));
	for (const into of [join(home, ".pi", "demos.json"), join(d, "pi-link", "demos.json")]) {
		const inPi = freeze(["--ids", cart.id, "--out", into], { ...process.env, HOME: home });
		assert.equal(inPi.status, 1, into);
		assert.match(inPi.stderr, /an examples file is never under .*\.pi/);
	}
	assert.deepEqual(readdirSync(join(home, ".pi")), []);
	// Exactly one of --ids and --task, --k only with --task, and --out.
	const x = join(d, "x.json");
	for (const args of [
		["--ids", cart.id],
		["--ids", cart.id, "--task", "{}", "--out", x],
		["--out", x],
		["--ids", cart.id, "--k", "2", "--out", x],
		["--ids", cart.id, "--all", "--out", x],
	]) {
		const u = freeze(args);
		assert.equal(u.status, 1, args.join(" "));
		assert.match(u.stderr, /^episodes: usage: /, args.join(" "));
	}
	const unknown = freeze(["--ids", "gym_bridge-0000000000000000", "--out", x]);
	assert.equal(unknown.status, 1);
	assert.match(unknown.stderr, /holds no episode gym_bridge-0000000000000000 of gym_bridge/);
	const nothing = freeze(["--task", '{"task":"zzz"}', "--out", x]);
	assert.equal(nothing.status, 1);
	assert.match(nothing.stderr, /no successful episode of gym_bridge in .* is like \{"task":"zzz"\}/);
	// An id named twice is frozen once (a file holds each id once); no id at all is refused.
	const twice = freeze(["--ids", `${cart.id},${cart.id}`, "--out", join(d, "twice.json")]);
	assert.equal(twice.status, 0, twice.stderr);
	assert.deepEqual(JSON.parse(twice.stdout).examples, [cart.id]);
	const none = freeze(["--ids", ",", "--out", x]);
	assert.equal(none.status, 1);
	assert.match(none.stderr, /no episode id to freeze/);
	assert.ok(!existsSync(x));
	// add and search take no freeze options.
	for (const cmd of [
		["add", store, d, "--out", x],
		["search", store, "--robot", "gym_bridge", "--task", "{}", "--ids", cart.id],
	]) {
		const u = spawnSync(process.execPath, [SCRIPT, ...cmd], { encoding: "utf8" });
		assert.equal(u.status, 1, cmd.join(" "));
		assert.match(u.stderr, /usage: /);
	}
});

test("defineRobot mounts --demos-file: the examples follow the robot's prompt, the context version names the file, and a file it cannot use or --demos-dir with it fails the start", async (t) => {
	const d = tmp(t);
	const file = demosFile(d, [{ task: { task: "stack" }, text: "1. pick\n2. place" }]);
	const digest = sha256(readFileSync(file));
	const toy = toyRobot({ "demos-file": file, task: "stack", seed: "3" });
	await toy.emit("session_start");
	assert.match(
		await toy.prompt(),
		/^TOY PROMPT\n\n[\s\S]*\n\n# Examples\n[\s\S]*\n\n## Example 1: task=stack\n1\. pick\n2\. place/,
	);
	const result = await toy.episode();
	assert.deepEqual(result.demos, {
		kind: "fixed",
		source: "file",
		k: 0,
		file,
		sha256: digest,
		examples: 1,
		shown: ["#1"],
	});
	assert.equal(result.context_version.demos_digest, digest);
	assert.equal(toy.entries.find((e) => e.type === CONTEXT_VERSION_ENTRY)?.data.demos_digest, digest);
	// loop/demos alone: a file is no episode store, and nothing was retrieved by task.
	assert.deepEqual(
		result.modules.filter((m: string) => m.startsWith("loop/") || m.startsWith("mem/")),
		["loop/demos", "mem/history"],
	);
	// The start read the file: changed while the robot booted, the prompt still shows what the start checked.
	const booting = demosFile(d, [{ task: { task: "stack" }, text: "1. push" }], "booting.json");
	const checked = sha256(readFileSync(booting));
	const changed = toyRobot({ "demos-file": booting, task: "stack", seed: "3" });
	await changed.emit("session_start");
	writeFileSync(booting, "{");
	assert.match(await changed.prompt(), /\n\n## Example 1: task=stack\n1\. push$/);
	assert.equal((await changed.episode()).context_version.demos_digest, checked);
	// A file that cannot be used: the robot does not start, and says why, as with two sources.
	writeFileSync(join(d, "broken.json"), "{");
	const broken = toyRobot({ "demos-file": join(d, "broken.json"), task: "stack", seed: "3" }, { hasUI: true });
	await broken.emit("session_start");
	await broken.emit("session_shutdown");
	assert.match(broken.notes.join("\n"), /^toy unavailable: demos: .*broken\.json: not JSON/);
	assert.deepEqual([broken.result().env_error, broken.result().demos], [true, undefined]);
	assert.match(broken.result().error, /^demos: .*broken\.json: not JSON/);
	// Two sources named: the robot does not start, and says why.
	const both = toyRobot({ "demos-file": file, "demos-dir": d, task: "stack", seed: "3" }, { hasUI: true });
	await both.emit("session_start");
	await both.emit("session_shutdown");
	assert.match(both.notes.join("\n"), /^toy unavailable: --demos-file cannot run with --demos-dir/);
	assert.equal(both.result().env_error, true);
	assert.match(both.result().error, /^--demos-file cannot run with --demos-dir/);
});

test("defineRobot sends a demos file's pictures first, whatever --keep-images trims, and refuses them where the planner is shown none", async (t) => {
	const d = tmp(t);
	const bytes = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 1]);
	writeFileSync(join(d, "p.png"), bytes);
	const frames = [1, 2].map(() => ({ file: "p.png", sha256: sha256(bytes) }));
	const file = demosFile(d, [{ task: { task: "stack" }, text: "1. pick", frames }]);
	const flags = { "demos-file": file, task: "stack", seed: "3" };
	const toy = toyRobot(flags);
	await toy.emit("session_start");
	await toy.prompt();
	const shot = (id: string) => ({
		role: "toolResult",
		toolCallId: id,
		toolName: "observe",
		content: [{ type: "image", data: "eA==", mimeType: "image/png" }],
	});
	const sent = await toy.context([{ role: "user", content: "go" }, shot("a"), shot("b")]);
	const kinds = sent.map((m: any) => (typeof m.content === "string" ? "text" : m.content.map((c: any) => c.type)));
	// --keep-images 1 (the toy's) keeps the last camera frame, and both pictures of the example.
	assert.deepEqual(kinds, [["text", "text", "image", "text", "image"], "text", ["text"], ["image"]]);
	const blind = toyRobot({ ...flags, "keep-images": "0" }, { hasUI: true });
	await blind.emit("session_start");
	assert.match(blind.notes.join("\n"), /demos\.json has pictures, and --keep-images 0 shows the planner none/);
	const anchored = toyRobot({ ...flags, "keep-images": "0", "anchor-image": true }, { hasUI: true });
	await anchored.emit("session_start");
	assert.doesNotMatch(anchored.notes.join("\n"), /has pictures/);
});
