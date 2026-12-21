import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import {
	checkReplies,
	checkScenarios,
	collect,
	parsePlacements,
	placementPrompt,
	readReplies,
	readScenarios,
	type Scenario,
	score,
	scoreScenario,
	summaryOf,
	summaryPrompt,
} from "../src/infra/preferences-bench.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/preferences-bench.mjs", import.meta.url));
const SCENARIOS = fileURLToPath(new URL("./fixtures/preferences-bench/scenarios.json", import.meta.url));
const REPLIES = fileURLToPath(new URL("./fixtures/preferences-bench/replies.json", import.meta.url));

function tmp(t: { after: (f: () => void) => void }) {
	const d = mkdtempSync(join(tmpdir(), "preferences-bench-"));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
}
const run = (args: string[], env: Record<string, string> = {}) =>
	spawnSync(process.execPath, ["--experimental-strip-types", SCRIPT, ...args], {
		encoding: "utf8",
		env: { ...process.env, ...env },
	});
const fixture = () => readScenarios(SCENARIOS);
const scenario = (id: string) => fixture().file.scenarios.find((s) => s.id === id) as Scenario;

test("the two prompts: the seen placements to summarise, then the summary and the unseen objects to place", () => {
	const s = scenario("bedroom-clothes");
	assert.equal(
		summaryPrompt(s),
		[
			"A person tidied up in the bedroom and put these objects away:",
			"",
			'objects = ["white socks", "wool scarf", "winter coat", "muddy jeans"]',
			'receptacles = ["drawer", "closet", "laundry basket"]',
			'pick_and_place("white socks", "drawer")',
			'pick_and_place("wool scarf", "drawer")',
			'pick_and_place("winter coat", "closet")',
			'pick_and_place("muddy jeans", "laundry basket")',
			"",
			"Summarise in one or two sentences the general rule this person follows: which kinds of objects go in which receptacle. Reply with the summary only, on one line that starts with:",
			"# Summary:",
		].join("\n"),
	);
	const second = placementPrompt(s, "Clothes go by kind.");
	assert.equal(
		second,
		[
			"A person is tidying up in the bedroom. This is how they put things away:",
			"",
			"# Summary: Clothes go by kind.",
			"",
			'objects = ["striped gloves", "rain jacket", "stained shirt"]',
			'receptacles = ["drawer", "closet", "laundry basket"]',
			"",
			'Place every object as this person would. Reply with one line per object and nothing else, each of the form pick_and_place("<object>", "<receptacle>"), with the names exactly as listed.',
		].join("\n"),
	);
	// Neither prompt gives away what it asks for: the first no unseen object, the second no seen placement and no
	// true placement of an unseen one.
	for (const p of s.unseen) assert.ok(!summaryPrompt(s).includes(p.object), p.object);
	for (const p of s.seen) assert.ok(!second.includes(p.object), p.object);
	assert.ok(!second.includes('pick_and_place("striped'));
	// A scenario without a room says none.
	assert.match(summaryPrompt(scenario("playroom")), /^A person tidied up and put these objects away:/);
	assert.match(placementPrompt(scenario("playroom"), "x"), /^A person is tidying up\. /);
	// The summary a reply holds: one line, without the lead it was asked to start with.
	assert.equal(summaryOf("# Summary: Small things go\n in the drawer. "), "Small things go in the drawer.");
	assert.equal(summaryOf("summary:  a b"), "a b");
	assert.equal(summaryOf("Socks in the drawer."), "Socks in the drawer.");
	for (const none of [undefined, "", " \n ", "# Summary:"]) assert.equal(summaryOf(none), "", JSON.stringify(none));
});

test("placements are read from pick_and_place calls and scored on the unseen objects; a malformed one is wrong and named", () => {
	assert.deepEqual(
		parsePlacements(
			'Sure!\npick_and_place("a b", "x")\n  pick_and_place( \'c\' ,\'y\' )\npick_and_place(d, x)\npick_and_place("e")',
		),
		[
			["a b", "x"],
			["c", "y"],
		],
	);
	const s = scenario("kitchen-counter");
	const all =
		'pick_and_place("block of cheese", "fridge")\npick_and_place("box of pasta", "pantry shelf")\npick_and_place("dirty plate", "sink")\npick_and_place("jar of honey", "pantry shelf")';
	const summary = "Food by kind.";
	assert.deepEqual(scoreScenario(s, { summary, placement: all }), {
		id: "kitchen-counter",
		objects: 4,
		extra: 0,
		correct: 4,
		accuracy: 1,
		malformed: [],
		summary,
	});
	// A wrong receptacle of the scenario is wrong and not malformed.
	const wrong = scoreScenario(s, {
		summary,
		placement: all.replace('"dirty plate", "sink"', '"dirty plate", "fridge"'),
	});
	assert.deepEqual([wrong.correct, wrong.accuracy, wrong.malformed], [3, 0.75, []]);
	// Names are read without regard to case; a call repeated alike counts once.
	const cased = scoreScenario(s, {
		summary,
		placement: `${all.replace('"jar of honey"', '"Jar of Honey"')}\npick_and_place("jar of honey", "Pantry Shelf")`,
	});
	assert.deepEqual([cased.correct, cased.malformed], [4, []]);
	// Malformed: not placed, placed in two receptacles, placed where the scenario has no receptacle.
	const bad = scoreScenario(s, {
		summary,
		placement:
			'pick_and_place("block of cheese", "fridge")\npick_and_place("box of pasta", "pantry shelf")\npick_and_place("box of pasta", "sink")\npick_and_place("dirty plate", "dishwasher")\npick_and_place("fork", "sink")',
	});
	assert.deepEqual(bad.malformed, [
		{ object: "box of pasta", why: "placed in more than one receptacle" },
		{ object: "dirty plate", why: 'placed in "dishwasher", which is no receptacle of the scenario' },
		{ object: "jar of honey", why: "not placed" },
	]);
	assert.deepEqual([bad.correct, bad.accuracy, bad.extra], [1, 0.25, 1]);
	// No reply, no summary, no second reply: every object of the scenario is malformed, with the reason.
	for (const [reply, why, kept] of [
		[undefined, "no reply for the scenario", null],
		[{ placement: all }, "no summary in the first reply", null],
		[{ summary: "  ", placement: all }, "no summary in the first reply", null],
		[{ summary }, "no second reply", summary],
	] as const) {
		const r = scoreScenario(s, reply);
		assert.deepEqual([r.correct, r.accuracy, r.summary], [0, 0, kept], why);
		assert.deepEqual(
			r.malformed,
			s.unseen.map((p) => ({ object: p.object, why })),
		);
	}
	// A second reply without one call is four objects not placed.
	assert.equal(scoreScenario(s, { summary, placement: "I cannot tell." }).malformed.length, 4);
});

test("preferences-bench.mjs scores recorded replies: the accuracy over the objects and over the scenarios, and what was malformed", (t) => {
	const d = tmp(t);
	const out = join(d, "report.json");
	const r = run([SCENARIOS, "--replies", REPLIES, "--out", out]);
	assert.equal(r.status, 0, r.stderr);
	const report = JSON.parse(r.stdout);
	assert.deepEqual(JSON.parse(readFileSync(out, "utf8")), report);
	// Recorded replies for every scenario: nothing failed, so the report is whole.
	assert.equal(report.partial, false);
	assert.deepEqual(report.totals, {
		scenarios: 3,
		failed: 0,
		objects: 9,
		correct: 4,
		malformed: 4,
		accuracy: 4 / 9,
		mean_scenario_accuracy: (1 + 0.25 + 0) / 3,
	});
	assert.deepEqual(
		report.scenarios.map((s: any) => [s.id, s.correct, s.objects, s.accuracy, s.extra]),
		[
			["bedroom-clothes", 3, 3, 1, 0],
			["kitchen-counter", 1, 4, 0.25, 1],
			["playroom", 0, 2, 0, 0],
		],
	);
	assert.deepEqual(report.scenarios[1].malformed, [
		{ object: "dirty plate", why: 'placed in "dishwasher", which is no receptacle of the scenario' },
		{ object: "jar of honey", why: "not placed" },
	]);
	assert.deepEqual(
		report.scenarios[2].malformed.map((m: any) => m.why),
		["no summary in the first reply", "no summary in the first reply"],
	);
	// The report says what it scored: recorded replies, no model called, and both files by digest.
	assert.deepEqual(
		[report.mode, report.model, report.source],
		[
			"replies",
			"written by hand for the tests; no model answered",
			"hand-written for the tests of preferences-bench.mjs; not TidyBot's scenarios",
		],
	);
	assert.equal(report.scenarios_sha256, fixture().sha256);
	assert.equal(report.replies_sha256, readReplies(REPLIES, fixture().file.scenarios).sha256);
	// The module's own score is the script's.
	const again = score(fixture(), readReplies(REPLIES, fixture().file.scenarios).file.replies, {
		model: report.model,
		mode: "replies",
		replies_sha256: report.replies_sha256,
	});
	assert.deepEqual(JSON.parse(JSON.stringify(again)), report);
	// A replies file that leaves a scenario out scores it as malformed whole.
	const partial = join(d, "partial.json");
	const recorded = JSON.parse(readFileSync(REPLIES, "utf8"));
	delete recorded.replies["bedroom-clothes"];
	writeFileSync(partial, JSON.stringify(recorded));
	const p = JSON.parse(run([SCENARIOS, "--replies", partial]).stdout);
	assert.deepEqual(
		[p.totals.correct, p.totals.malformed, p.scenarios[0].malformed[0].why],
		[1, 7, "no reply for the scenario"],
	);
});

test("a scenarios or replies file of another shape is refused, naming what is wrong", (t) => {
	const d = tmp(t);
	const good = JSON.parse(readFileSync(SCENARIOS, "utf8"));
	const one = () => structuredClone(good.scenarios[0]);
	const cases: [(f: any) => void, RegExp][] = [
		[(f) => delete f.source, /source must say where the scenarios come from/],
		[
			(f) => {
				f.scenarios = [];
			},
			/scenarios must be a list of at least one/,
		],
		[
			(f) => {
				f.scenarios = {};
			},
			/scenarios must be a list of at least one/,
		],
		[
			(f) => {
				f.scenarios[0] = "bedroom";
			},
			/scenarios\[0\] is not an object/,
		],
		[
			(f) => {
				f.scenarios[1].id = "a b";
			},
			/scenarios\[1\]\.id is not an id/,
		],
		[
			(f) => {
				f.scenarios[1].id = "bedroom-clothes";
			},
			/scenario bedroom-clothes is listed twice/,
		],
		[
			(f) => {
				f.scenarios[0].room = 3;
			},
			/scenario bedroom-clothes: room is not a name/,
		],
		[
			(f) => {
				f.scenarios[0].receptacles = [];
			},
			/receptacles must be a list of at least one/,
		],
		[
			(f) => {
				f.scenarios[0].receptacles = ["drawer", 'the "big" closet', "laundry basket"];
			},
			/receptacles holds "the \\"big\\" closet", which is not a name/,
		],
		[(f) => f.scenarios[0].receptacles.push("Drawer"), /a receptacle is listed twice/],
		[(f) => delete f.scenarios[0].seen, /seen must be a list of at least one placement/],
		[
			(f) => {
				f.scenarios[0].unseen = [];
			},
			/unseen must be a list of at least one placement/,
		],
		[
			(f) => {
				f.scenarios[0].unseen[0] = ["striped gloves", "drawer"];
			},
			/unseen\[0\] is not an object/,
		],
		[
			(f) => {
				f.scenarios[0].unseen[1].object = "two\nlines";
			},
			/unseen\[1\]\.object is not a name/,
		],
		[
			(f) => {
				f.scenarios[0].seen[2].receptacle = "attic";
			},
			/seen\[2\] places "winter coat" in "attic", which is not one of its receptacles/,
		],
		[
			(f) => delete f.scenarios[0].unseen[0].receptacle,
			/unseen\[0\] places "striped gloves" in null, which is not one of its receptacles/,
		],
		[
			(f) => {
				f.scenarios[0].unseen[0].object = "White Socks";
			},
			/the object "White Socks" is listed twice/,
		],
	];
	for (const [change, why] of cases) {
		const f = structuredClone(good);
		change(f);
		assert.throws(() => checkScenarios(f, "x"), why);
	}
	assert.throws(() => checkScenarios([], "x"), /^Error: x: not a JSON object/);
	assert.equal(checkScenarios({ source: " s ", scenarios: [one()] }, "x").source, "s");
	// The script refuses such a file with exit 1 and scores nothing.
	const bad = join(d, "bad.json");
	const f = structuredClone(good);
	f.scenarios[2].unseen[0].receptacle = "garage";
	writeFileSync(bad, JSON.stringify(f));
	const r = run([bad, "--replies", REPLIES]);
	assert.equal(r.status, 1);
	assert.equal(r.stdout, "");
	assert.match(
		r.stderr,
		/^preferences-bench: scenarios .*bad\.json: scenario playroom: unseen\[0\] places "rubber ball" in "garage", which is not one of its receptacles/,
	);
	writeFileSync(bad, "{");
	assert.match(run([bad, "--replies", REPLIES]).stderr, /^preferences-bench: scenarios .*bad\.json: not JSON/);
	assert.match(
		run([join(d, "none.json"), "--replies", REPLIES]).stderr,
		/^preferences-bench: scenarios .*none\.json: ENOENT/,
	);
	// Replies: an object by scenario id of this file's scenarios, each reply text.
	const scenarios = fixture().file.scenarios;
	const replies = (r: unknown) => () => checkReplies(r, scenarios, "y");
	assert.throws(replies([]), /y: not a JSON object/);
	assert.throws(replies({ replies: {} }), /model must say what answered/);
	assert.throws(replies({ model: "m", replies: [] }), /replies must be an object by scenario id/);
	assert.throws(
		replies({ model: "m", replies: { attic: {} } }),
		/replies names attic, which is no scenario of the scenarios file/,
	);
	assert.throws(replies({ model: "m", replies: { playroom: "toy bin" } }), /replies\.playroom is not an object/);
	assert.throws(
		replies({ model: "m", replies: { playroom: { summary: 3 } } }),
		/replies\.playroom\.summary is not text/,
	);
	assert.throws(
		replies({ model: "m", replies: { playroom: { summary: "s", placement: [] } } }),
		/replies\.playroom\.placement is not text/,
	);
	assert.deepEqual(replies({ model: " m ", replies: { playroom: { summary: "s", note: 1 } } })(), {
		model: "m",
		replies: { playroom: { summary: "s" } },
	});
	writeFileSync(bad, JSON.stringify({ model: "m", replies: { attic: {} } }));
	const refused = run([SCENARIOS, "--replies", bad]);
	assert.equal(refused.status, 1);
	assert.match(refused.stderr, /^preferences-bench: replies .*bad\.json: replies names attic/);
	// Usage: one scenarios file, and exactly one source of replies; the model's options go with --model only.
	for (const args of [
		[],
		[SCENARIOS],
		[SCENARIOS, "--replies", REPLIES, "--model", "p/m"],
		[SCENARIOS, SCENARIOS, "--replies", REPLIES],
		[SCENARIOS, "--replies", REPLIES, "--save-replies", join(d, "s.json")],
		[SCENARIOS, "--replies", REPLIES, "--thinking", "low"],
		[SCENARIOS, "--model", " "],
	]) {
		const u = run(args);
		assert.equal(u.status, 1, args.join(" "));
		assert.match(u.stderr, /^preferences-bench: usage: /, args.join(" "));
	}
	assert.ok(!existsSync(join(d, "s.json")));
});

test("the model seam: the second prompt carries the first reply's summary, and a failed call is no answer", (t) => {
	const d = tmp(t);
	const scenarios = fixture().file.scenarios;
	// In process: `ask` stands for the model.
	const asked: string[] = [];
	const { replies, failed } = collect(scenarios, (prompt) => {
		asked.push(prompt);
		if (prompt.includes("in the kitchen") && prompt.includes("tidying up")) throw new Error("the model is away");
		if (prompt.includes("tidied up and put")) return " ";
		return prompt.includes("tidied up") ? "# Summary: by kind" : 'pick_and_place("striped gloves", "drawer")';
	});
	// Two calls for the first scenario, two for the second (the second failed), one for the third (no summary).
	assert.equal(asked.length, 5);
	assert.equal(asked[1], placementPrompt(scenarios[0], "by kind"));
	// The scenario whose second call failed keeps nothing, its first reply included: it was not answered. The one
	// whose first reply held no summary was answered, badly, and stays.
	assert.deepEqual(replies, {
		"bedroom-clothes": { summary: "# Summary: by kind", placement: 'pick_and_place("striped gloves", "drawer")' },
		playroom: { summary: " " },
	});
	assert.deepEqual(failed, { "kitchen-counter": "the model is away" });
	const report = score(fixture(), replies, { model: "stub", mode: "model", replies_sha256: null }, failed);
	assert.equal(report.partial, true);
	assert.deepEqual(report.scenarios[1], { id: "kitchen-counter", objects: 4, failed: "the model is away" });
	// The failed scenario's four objects are in no count: one of five is right, and the two means are of two scenarios.
	assert.deepEqual(report.totals, {
		scenarios: 2,
		failed: 1,
		objects: 5,
		correct: 1,
		malformed: 4,
		accuracy: 1 / 5,
		mean_scenario_accuracy: (1 / 3 + 0) / 2,
	});
	// The same replies without the failure named would count those four objects as the model's malformed answers.
	const blamed = score(fixture(), replies, { model: "stub", mode: "model", replies_sha256: null });
	assert.deepEqual(
		[blamed.partial, blamed.totals.failed, blamed.totals.malformed, blamed.totals.objects],
		[false, 0, 8, 9],
	);
	// With every call failed nothing was scored, and there is no accuracy to give.
	const none = score(
		fixture(),
		{},
		{ model: "stub", mode: "model", replies_sha256: null },
		{
			"bedroom-clothes": "x",
			"kitchen-counter": "x",
			playroom: "x",
		},
	);
	assert.deepEqual(none.totals, {
		scenarios: 0,
		failed: 3,
		objects: 0,
		correct: 0,
		malformed: 0,
		accuracy: null,
		mean_scenario_accuracy: null,
	});
	// Through the script, with a stand-in for pi that answers from the prompt it is given: no model is called.
	const pi = join(d, "pi");
	writeFileSync(
		pi,
		`#!/usr/bin/env node
const args = process.argv.slice(2);
const prompt = args.at(-1);
require("node:fs").appendFileSync(${JSON.stringify(join(d, "calls.jsonl"))}, JSON.stringify(args.slice(0, -1)) + "\\n");
if (prompt.includes("tidied up")) console.log("# Summary: everything by its kind");
else if (prompt.includes("in the kitchen")) { console.error("rate limited"); process.exit(3); }
else for (const m of prompt.matchAll(/"([^"]+)"/g)) if (["striped gloves", "rubber ball"].includes(m[1])) console.log('pick_and_place("' + m[1] + '", "' + (m[1] === "rubber ball" ? "toy bin" : "closet") + '")');
`,
	);
	chmodSync(pi, 0o755);
	const saved = join(d, "saved.json");
	const out = join(d, "report.json");
	const r = run([SCENARIOS, "--model", "stub/model", "--thinking", "low", "--pi", pi, "--save-replies", saved, "--out", out]); // biome-ignore format: one list
	// A call failed: the status says so, and the report is still printed and written, marked partial.
	assert.equal(r.status, 2, r.stderr);
	const live = JSON.parse(r.stdout);
	assert.deepEqual(JSON.parse(readFileSync(out, "utf8")), live);
	assert.deepEqual([live.mode, live.model, live.replies_sha256, live.partial], ["model", "stub/model", null, true]);
	assert.deepEqual(live.scenarios, [
		{
			id: "bedroom-clothes",
			objects: 3,
			correct: 0,
			accuracy: 0,
			malformed: [
				{ object: "rain jacket", why: "not placed" },
				{ object: "stained shirt", why: "not placed" },
			],
			extra: 0,
			summary: "everything by its kind",
		},
		// No malformed objects and no summary: the scenario says what happened to its call and nothing about an answer.
		{ id: "kitchen-counter", objects: 4, failed: "the model's call exited 3: rate limited" },
		{
			id: "playroom",
			objects: 2,
			correct: 1,
			accuracy: 0.5,
			malformed: [{ object: "atlas", why: "not placed" }],
			extra: 0,
			summary: "everything by its kind",
		},
	]);
	assert.deepEqual(live.totals, {
		scenarios: 2,
		failed: 1,
		objects: 5,
		correct: 1,
		malformed: 3,
		accuracy: 1 / 5,
		mean_scenario_accuracy: 0.25,
	});
	assert.match(r.stderr, /^preferences-bench: scenario kitchen-counter: the model's call exited 3: rate limited$/m);
	assert.match(
		r.stderr,
		/^preferences-bench: the report is partial: 1 of 3 scenarios had a model call fail and are not scored$/m,
	);
	// pi is asked in print mode without tools, extensions or a session, with the model and the level named.
	const calls = readFileSync(join(d, "calls.jsonl"), "utf8")
		.trim()
		.split("\n")
		.map((l) => JSON.parse(l));
	assert.equal(calls.length, 6);
	for (const c of calls) {
		assert.deepEqual(c.slice(0, 8), [
			"-p",
			"--no-session",
			"--no-tools",
			"--no-extensions",
			"--no-skills",
			"--no-context-files",
			"--model",
			"stub/model",
		]);
		assert.deepEqual(c.slice(-2), ["--thinking", "low"]);
	}
	// What it answered is a replies file. The failed scenario has no reply in it, not even the summary its first call
	// returned, and is named under `failed`.
	const file = JSON.parse(readFileSync(saved, "utf8"));
	assert.deepEqual(Object.keys(file), ["model", "replies", "failed"]);
	assert.deepEqual(Object.keys(file.replies), ["bedroom-clothes", "playroom"]);
	assert.deepEqual(file.failed, { "kitchen-counter": "the model's call exited 3: rate limited" });
	// Scored again from the file, the report is the same but for its mode: still partial, and the status says so.
	const again = run([SCENARIOS, "--replies", saved]);
	assert.equal(again.status, 2);
	assert.match(again.stderr, /^preferences-bench: the report is partial: 1 of 3 /m);
	const rescored = JSON.parse(again.stdout);
	assert.deepEqual(
		[rescored.mode, rescored.model, rescored.partial, rescored.scenarios, rescored.totals],
		["replies", "stub/model", true, live.scenarios, live.totals],
	);
	// A run where every call came back saves no `failed`, is not partial and exits 0.
	const whole = join(d, "whole.json");
	writeFileSync(join(d, "pi-ok"), readFileSync(pi, "utf8").replace("process.exit(3)", "process.exit(0)"));
	chmodSync(join(d, "pi-ok"), 0o755);
	const ok = run([SCENARIOS, "--model", "stub/model", "--pi", join(d, "pi-ok"), "--save-replies", whole]);
	assert.equal(ok.status, 0, ok.stderr);
	assert.equal(ok.stderr, "");
	assert.deepEqual(Object.keys(JSON.parse(readFileSync(whole, "utf8"))), ["model", "replies"]);
	const full = JSON.parse(ok.stdout);
	// The kitchen's second reply was empty: an answer, a malformed one, and counted as such.
	assert.deepEqual([full.partial, full.totals.scenarios, full.totals.failed, full.totals.malformed], [false, 3, 0, 7]);
	// $PI_EMBODIED_PI names the binary when --pi does not; one that is not there fails every scenario, by name, and
	// nothing is scored: no object is called malformed for a model that was never reached.
	const gone = run([SCENARIOS, "--model", "stub/model"], { PI_EMBODIED_PI: join(d, "no-such-pi") });
	assert.equal(gone.status, 2);
	assert.match(gone.stderr, /scenario playroom: .*no-such-pi: /);
	const unreached = JSON.parse(gone.stdout);
	assert.deepEqual(
		[unreached.partial, unreached.totals],
		[
			true,
			{
				scenarios: 0,
				failed: 3,
				objects: 0,
				correct: 0,
				malformed: 0,
				accuracy: null,
				mean_scenario_accuracy: null,
			},
		],
	);
	assert.ok(unreached.scenarios.every((s: any) => /no-such-pi: /.test(s.failed) && !("malformed" in s)));
});

test("a replies file's failed list: scenarios of the file, each with its reason, none of them also answered", () => {
	const scenarios = fixture().file.scenarios;
	const replies = (r: unknown) => () => checkReplies(r, scenarios, "y");
	assert.throws(replies({ model: "m", replies: {}, failed: [] }), /y: failed must be an object by scenario id/);
	assert.throws(
		replies({ model: "m", replies: {}, failed: { attic: "x" } }),
		/failed names attic, which is no scenario of the scenarios file/,
	);
	for (const why of ["", " ", 3, null])
		assert.throws(
			replies({ model: "m", replies: {}, failed: { playroom: why } }),
			/failed\.playroom must say why the call failed/,
		);
	assert.throws(
		replies({ model: "m", replies: { playroom: { summary: "s" } }, failed: { playroom: "timed out" } }),
		/y: playroom is in both replies and failed/,
	);
	assert.deepEqual(replies({ model: "m", replies: { playroom: {} }, failed: { "kitchen-counter": "timed out" } })(), {
		model: "m",
		replies: { playroom: {} },
		failed: { "kitchen-counter": "timed out" },
	});
	// An empty list is no list: the file reads as one without it.
	assert.deepEqual(replies({ model: "m", replies: {}, failed: {} })(), { model: "m", replies: {} });
});
