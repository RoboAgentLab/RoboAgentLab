import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { askPi } from "../src/infra/ask-pi.ts";
import { asker, count } from "../src/infra/asker.ts";
import { diagnose } from "../src/infra/diagnose.ts";
import {
	askChecked,
	callsText,
	gripperChanges,
	gripperOf,
	gripperStates,
	pickPictures,
	readEpisode,
	replyJson,
} from "../src/infra/episode-view.ts";
import {
	checkReading,
	folderOf,
	type Given,
	group,
	locate,
	type Origin,
	origins,
	originsText,
	question,
	readTaxonomy,
	system,
} from "../src/infra/failure-origin.ts";
import { artifactError } from "../src/infra/records.ts";
import { type C, png, writeSession } from "./helpers/episode.ts";
import { evalDir, result } from "./helpers/results.ts";

const SCRIPTS = fileURLToPath(new URL("../src/scripts/", import.meta.url));
const tmp = () => mkdtempSync(join(tmpdir(), "origin-"));
const run = (script: string, args: string[], env: NodeJS.ProcessEnv = {}) =>
	spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", join(SCRIPTS, script), ...args], {
		encoding: "utf8",
		env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "", PI_EMBODIED_PI: "", ...env },
	});
const view = (calls: C[]) => readEpisode(writeSession(tmp(), calls), "e");
const move = (x: number, o: Partial<C> = {}): C => ({ tool: "move_to", args: { x }, text: "ok", ...o });
const failure = { status: "failure", cause: "no_verdict" };

test("an episode's calls are numbered, with results, steps, errors and pictures", () => {
	const path = writeSession(
		tmp(),
		[
			{
				tool: "view_env_state",
				said: "First a look.",
				details: { step: 0, task_language: "stack them" },
				images: [png(1), png(2)],
			},
			move(1, { text: '{"step": 7}', images: [Buffer.from("not a picture")] }),
			move(2, { text: '{"state": {"step": 9}}', details: { error: "blocked" } }),
			move(3, { error: true, text: 'Validation failed for tool "move_to":\n x' }),
			{ tool: "finish", result: null },
		],
		{
			extra: [
				{ type: "message" },
				{ type: "message", message: { role: "toolResult", toolCallId: "nobody", content: [] } },
			],
		},
	);
	writeFileSync(path, `${readFileSync(path, "utf8")}not json\nnull\n`);
	const v = readEpisode(path, "cell/a");
	assert.equal(v.id, "cell/a");
	assert.equal(v.request, "Solve the task.");
	assert.equal(v.instruction, "stack them");
	assert.match(v.sha256, /^[0-9a-f]{64}$/);
	assert.deepEqual(
		v.calls.map((c) => [c.n, c.tool, c.acts, c.error, c.invalid, c.step, c.pictures.length]),
		[
			[1, "view_env_state", false, false, false, 0, 2],
			[2, "move_to", true, false, false, 7, 0],
			[3, "move_to", true, true, false, 9, 0],
			[4, "move_to", true, true, true, null, 0],
			[5, "finish", false, true, false, null, 0],
		],
	);
	assert.equal(v.calls[0].said, "First a look.");
	assert.equal(v.calls[4].result, null);
});

test("the gripper is read from what a result measured, words before widths", () => {
	assert.equal(gripperOf({ result: { gripper: "closed" }, gripper_cmd: 1 }), 1);
	assert.equal(gripperOf({ result: { gripper: "closed" } }), "closed");
	assert.equal(gripperOf({ state: { gripper: { width: 7.8 } } }), 7.8);
	assert.equal(gripperOf({ state: { gripper: { opening: 3 } } }), 3);
	assert.equal(gripperOf({ gripperless: 1, a: "gripper" }), null);
	assert.equal(gripperOf({ gripper: "close" }), "closed");
	assert.equal(gripperOf({ gripper: "?", state: { gripper_width: 0.04 } }), 0.04);
	const done = (o: number) => ({ action: "set_gripper", opening: o });
	assert.equal(gripperOf({ results: [done(1), done(0.03), { action: "move_to", opening: 7 }] }), 0.03);
	assert.equal(gripperOf({ a: { b: { gripper: 0.5 } } }, 2), null);
	assert.deepEqual(gripperStates([8, null, 5, 1, 3, 7]), ["open", "open", "open", "closed", "closed", "open"]);
	assert.deepEqual(gripperStates([0, 10, 5, 0, 5]), ["closed", "open", "open", "closed", "closed"]);
	assert.deepEqual(gripperStates([5, 5]), [null, null]);
	assert.deepEqual(gripperStates([null, "open", null, "closed"]), [null, "open", "open", "closed"]);
	// A result whose JSON is followed by a line of its own, as RUA-R1's is.
	const lined = [1, 0.8].map((o, i) =>
		move(i, { text: `${JSON.stringify({ results: [done(o)] }, null, 2)}\n{"terminated":false}` }),
	);
	assert.deepEqual(
		view([...lined, move(3, { text: "ok" })]).calls.map((c) => c.gripper),
		["open", "closed", "closed"],
	);
	// The first measurement is no change, and a picture too large to show is passed over.
	assert.deepEqual(gripperChanges(view([move(1), move(2, { details: { gripper: "open" } })]).calls), []);
	assert.deepEqual(view([move(1, { images: [png(1, 4 << 20)] })]).calls[0].pictures, []);
	const v = view([move(1, { details: { gripper: "open" } }), move(2, { details: { gripper: "closed" } }), move(3)]);
	assert.deepEqual(
		gripperChanges(v.calls).map((c) => c.n),
		[2],
	);
});

test("pictures come from around the failures first, then the ends, the gripper, subgoals and even spacing", () => {
	const calls = Array.from({ length: 12 }, (_, i) =>
		move(i, {
			images: i === 5 ? [] : [png(i), png(100 + i)],
			details: { gripper: i < 8 ? "open" : "closed" },
			subgoal: i === 2,
		}),
	);
	const v = view(calls);
	const why = (n: number, failures: number[] = [], bytes = 1e6) =>
		pickPictures(v, failures, { pictures: n, bytes }).map((s) => `${s.id} ${s.call}.${s.view}/${s.views} ${s.why}`);
	// Call 6 has no picture: the ones before and after it are shown.
	assert.deepEqual(why(4, [6]), ["F1 5.1/2 failure", "F2 5.2/2 failure", "F3 7.1/2 failure", "F4 7.2/2 failure"]);
	assert.deepEqual(
		pickPictures(v, [], { pictures: 9, bytes: 1e6 }).map((s) => [s.call, s.why]),
		[
			[1, "start"],
			[1, "start"],
			[3, "subgoal"],
			[3, "subgoal"],
			[9, "gripper"],
			[9, "gripper"],
			[12, "end"],
			[12, "end"],
		],
	);
	assert.deepEqual(
		pickPictures(v, [], { pictures: 14, bytes: 1e6 })
			.filter((s) => s.why === "even" && s.view === 1)
			.map((s) => s.call),
		[2, 7, 11],
	);
	assert.deepEqual(why(1), []);
	assert.equal(why(40).length, 22);
	const one = png(1).length;
	assert.equal(why(40, [], one * 5).length, 4);
	assert.deepEqual(pickPictures(view([move(1)]), [1], { pictures: 5, bytes: 1e6 }), []);
});

test("the calls' text holds every call asked for and says which are left out", () => {
	const v = view(Array.from({ length: 40 }, (_, i) => move(i, { text: "r".repeat(300) })));
	const all = callsText(v.calls, [], [], 1e6);
	assert.equal(all.listed.length, 40);
	assert.doesNotMatch(all.text, /left out/);
	const some = callsText(v.calls, [20], [8], 8000);
	assert.ok(Buffer.byteLength(some.text) <= 8000);
	for (const n of [8, 18, 19, 20, 21, 22, 36, 40]) assert.ok(some.listed.includes(n), String(n));
	assert.match(some.text, /\(calls \d+ to \d+ are left out\)/);
	assert.throws(() => callsText(v.calls, [20], [8], 500), /do not fit 500 bytes/);
	const near = callsText(v.calls.slice(0, 30), [2], [], 3250);
	assert.deepEqual(near.listed, [1, 2, 3, 4, 26, 27, 28, 29, 30]);
	assert.match(
		callsText(view([move(1, { result: null })]).calls, [], [], 1e4).text,
		/\[error\]\n {3}-> \(no result recorded\)/,
	);
});

test("the rules place a failure, and name a part only where the record leaves no other", () => {
	const of = (d: { status: string; cause: string }, calls: C[]) =>
		locate(d, view(calls)).map((f) => [f.rule, f.call, f.tool, f.part, f.step]);
	assert.deepEqual(locate({ status: "env_error", cause: "env_error" }, null), [
		{ rule: "environment", call: null, step: null, tool: null, part: "environment" },
	]);
	assert.deepEqual(locate({ status: "planner_error", cause: "planner_error" }, null), []);
	assert.deepEqual(of(failure, [{ tool: "view_env_state" }]), [["never_acted", null, null, "plan", null]]);
	assert.deepEqual(of({ status: "timeout", cause: "timeout" }, [{ tool: "view_env_state" }]), []);
	const invalid = { error: true, text: 'Validation failed for tool "move_to": x' };
	assert.deepEqual(of(failure, [move(1, { details: { step: 4 } }), move(2, invalid), move(3, invalid)]), [
		["refused_to_the_end", 2, "move_to", "call_arguments", 4],
		["first_error", 2, "move_to", null, 4],
	]);
	// One of them ran and failed: whose fault that is the record does not say.
	assert.deepEqual(of(failure, [move(1), move(2, invalid), move(3, { error: true })]), [
		["errors_to_the_end", 2, "move_to", null, null],
		["first_error", 2, "move_to", null, null],
	]);
	assert.deepEqual(of(failure, [move(1, { error: true }), move(2)]), [["first_error", 1, "move_to", null, null]]);
	// A look between the same calls does not end the run; another call does.
	const look: C = { tool: "view_env_state" };
	assert.deepEqual(of(failure, [move(9), move(1), look, move(1), move(1), look]), [
		["repeated_call", 2, "move_to", "plan", null],
	]);
	assert.deepEqual(of(failure, [move(1), move(1), move(1), move(2)]), [["repeated_call", 1, "move_to", null, null]]);
	assert.deepEqual(of(failure, [move(1), move(1), move(1), move(2), move(2), move(2)]), [
		["repeated_call", 4, "move_to", "plan", null],
	]);
	assert.deepEqual(of(failure, [move(1), move(1)]), []);
	assert.deepEqual(of({ status: "failure", cause: "false_success" }, [move(1), { tool: "finish" }]), [
		["wrong_finish", 2, "finish", null, null],
	]);
	assert.deepEqual(of({ status: "failure", cause: "false_success" }, [move(1)]), []);
});

test("a call the run's end cut off says nothing, and motions that move nothing are found", () => {
	const rules = (calls: C[]) => locate(failure, view(calls)).map((f) => [f.rule, f.call, f.part]);
	const cut = move(9, { error: true, text: "env.move_to: aborted; the server is still running it" });
	assert.deepEqual(rules([move(1), cut]), []);
	assert.deepEqual(rules([move(1), move(2, { error: true, text: "aborted" })]), [
		["errors_to_the_end", 2, null],
		["first_error", 2, null],
	]);
	const moved = (x: number, by: unknown, commanded: unknown = [0.1, 0, 0]) =>
		move(x, { details: { result: { commanded_m: commanded, moved_m: by } } });
	const still = [0, 0.009, 0];
	assert.deepEqual(rules([moved(1, [0.1, 0, 0]), moved(2, still), moved(3, still), moved(4, still)]), [
		["stuck_to_the_end", 2, null],
	]);
	assert.deepEqual(rules([moved(2, still), moved(3, still)]), []);
	assert.deepEqual(rules([moved(2, still), moved(3, still), moved(4, [0.02, 0, 0])]), []);
	// A motion of nothing, and one whose lengths are not both told, are not stuck.
	assert.deepEqual(rules([1, 2, 3].map((x) => moved(x, [0, 0, 0], [0, 0, 0]))), []);
	assert.deepEqual(rules([1, 2, 3].map((x) => moved(x, [0, 0, 0], [0.0009, 0, 0]))), []);
	assert.deepEqual(rules([1, 2, 3].map((x) => moved(x, undefined))), []);
	assert.deepEqual(rules([1, 2, 3].map((x) => moved(x, ["0"]))), []);
	// The same motion again and again of an arm that is held: not the plan's alone.
	assert.deepEqual(rules([moved(1, [0.1, 0, 0]), moved(2, still), moved(2, still), moved(2, still)]), [
		["stuck_to_the_end", 2, null],
		["repeated_call", 2, null],
	]);
	const text = move(1, { text: JSON.stringify({ result: { commanded_m: [0.1], moved_m: [0] } }) });
	assert.equal(view([text]).calls[0].stuck, true);
});

const answer = (o: Record<string, unknown> = {}) => ({
	failed: true,
	began: 2,
	part: "perception",
	what: "it took the wrong cube",
	evidence: { calls: [2, 1, 2], pictures: ["F1"] },
	suggestion: "look first",
	...o,
});

test("a reading must cite what it was given", () => {
	const v = view([move(1, { images: [png(1)], details: { step: 5 } }), move(2), move(3)]);
	const { given } = question(v, [], {});
	const g = (o: Partial<Given> = {}): Given => ({ ...given, ...o });
	const check = (o: Record<string, unknown>, over: Partial<Given> = {}) =>
		checkReading(JSON.stringify(answer(o)), v, g(over));
	const good = check({});
	assert.ok(typeof good !== "string");
	assert.deepEqual(good, {
		failed: true,
		began: 2,
		step: 5,
		tool: "move_to",
		part: "perception",
		kind: null,
		what: "it took the wrong cube",
		evidence: {
			calls: [1, 2],
			pictures: [{ id: "F1", call: 1, view: 1, views: 1, sha256: given.pictures[0].sha256 }],
		},
		suggestion: "look first",
	});
	const refused: [Record<string, unknown>, RegExp, Partial<Given>?][] = [
		[{ more: 1 }, /not asked for \(more\)/],
		[{ kind: "slip" }, /not asked for \(kind\)/],
		[{ failed: "yes" }, /"failed" is not true or false/],
		[{ failed: false, began: null, part: null }, /says that the episode failed/],
		[{ what: " " }, /"what" is not/],
		[{ what: "x".repeat(1001) }, /"what" is not/],
		[{ suggestion: "" }, /"suggestion" is not/],
		[{ suggestion: "x".repeat(1001) }, /"suggestion" is not/],
		[{ evidence: { calls: 3 } }, /"evidence" is not/],
		[{ evidence: { pictures: "F1" } }, /"evidence" is not/],
		[{ evidence: { calls: [4] } }, /cites call 4,/],
		[{ evidence: { calls: ["2"] } }, /cites call "2",/],
		[{ evidence: { pictures: ["F2"] } }, /cites picture "F2"/],
		[{ evidence: {} }, /cites no call and no picture/],
		[{ evidence: undefined }, /cites no call and no picture/],
		[{ began: 9 }, /"began" is 9/],
		[{ began: null }, /"began" is null/],
		[{ began: 2 }, /"began" is 2/, { calls: [1, 3] }],
		[{ part: "luck" }, /"part" is not one of perception, plan/],
		[{ part: "toString" }, /"part" is not one of/],
		[{}, /"kind" is not one of slip, miss/, { taxonomy: { slip: "a", miss: "b" } }],
		[{ kind: "drop" }, /"kind" is not one of slip, miss/, { taxonomy: { slip: "a", miss: "b" } }],
	];
	for (const [o, why, over] of refused) {
		// A call that is not listed must not be cited either; the last cases cite only call 1.
		const got = check(over?.calls ? { ...o, evidence: { calls: [1] } } : o, over);
		assert.match(typeof got === "string" ? got : "it was taken", why);
	}
	const kind = check({ kind: "slip" }, { taxonomy: { slip: "a", miss: "b" } });
	assert.ok(typeof kind !== "string" && kind.kind === "slip");
	const fine = { failed: false, began: null, part: null, suggestion: "" };
	const blind = check(fine, { told: false });
	assert.ok(typeof blind !== "string" && !blind.failed && blind.part === null && blind.evidence.calls.length === 2);
	for (const k of ["began", "part"])
		assert.match(
			check({ ...fine, [k]: answer()[k as "part"] }, { told: false }) as string,
			new RegExp(`"${k}" is not null`),
		);
	assert.match(checkReading("no", v, given) as string, /not JSON/);
});

test("a reply is one JSON object, bare or in one fence", () => {
	assert.deepEqual(replyJson('{"a": 1}'), { a: 1 });
	assert.deepEqual(replyJson('Here:\n```json\n{"a": 1}\n```\n'), { a: 1 });
	assert.match(replyJson("```\n{}\n```\n```\n{}\n```") as string, /more than one/);
	assert.match(replyJson("[1]") as string, /not a JSON object/);
	assert.match(replyJson("hm") as string, /not JSON/);
});

test("a refused answer is asked again with its reason, a bounded number of times", () => {
	const asked: string[] = [];
	const ask = (q: { prompt: string; attempt: number }) => {
		asked.push(q.prompt);
		return `reply ${q.attempt}`;
	};
	const q = { id: "e", prompt: "Q", images: [] };
	assert.deepEqual(
		askChecked(ask, q, (r) => (r === "reply 2" ? { r } : "it is wrong")),
		{ answer: { r: "reply 2" }, tries: 2 },
	);
	assert.equal(asked[0], "Q");
	assert.match(asked[1], /^Q\n\nYour last answer was refused: it is wrong\.\nIt was:\nreply 1\n/);
	asked.length = 0;
	assert.deepEqual(
		askChecked(ask, q, () => "never"),
		{ error: "never", tries: 3 },
	);
	assert.equal(asked.length, 3);
	assert.doesNotMatch(asked[2], /reply 1/);
});

test("a taxonomy is 2 to 64 names with meanings", () => {
	const file = join(tmp(), "t.json");
	const read = (v: unknown) => {
		writeFileSync(file, JSON.stringify(v));
		return readTaxonomy(file);
	};
	assert.deepEqual(read({ slip: "a", miss: "b" }), { slip: "a", miss: "b" });
	for (const bad of [
		{ slip: "a" },
		["a", "b"],
		null,
		{ slip: "", miss: "b" },
		{ "a b": "x", c: "y" },
		{ a: 1, b: "x" },
		{ a: "x".repeat(501), b: "y" },
	])
		assert.throws(() => read(bad), /a taxonomy is 2 to 64/);
	assert.throws(() => read(Object.fromEntries(Array.from({ length: 65 }, (_, i) => [`k${i}`, "x"]))), /2 to 64/);
	const s = system({ slip: "it slid", miss: "b" }, true);
	assert.match(s, /- slip: it slid/);
	assert.match(s, /"kind": <one of the kinds>/);
	assert.match(s, /the task was not done/);
	assert.match(system(null, false), /not told whether the task was done/);
	assert.doesNotMatch(system(null, false), /kind/);
});

/** Three failures (one the rules settle), one success, one that never ran. */
function dir() {
	const root = evalDir({
		"t0/a": result({ status: "failure", claimed: "failure", task: 0 }),
		"t0/b": result({ status: "failure", claimed: "success", task: 0 }),
		"t1/c": result({ status: "failure", claimed: null, task: 1 }),
		"t1/ok": result({ task: 1 }),
		"t1/down": result({ status: "env_error", claimed: null, task: 1 }),
	});
	const calls = [move(1, { images: [png(1)], details: { step: 5 } }), move(2, { images: [png(2)] })];
	writeSession(join(root, "t0/a"), calls);
	writeSession(join(root, "t0/b"), [...calls, { tool: "finish", args: { status: "success" } }]);
	writeSession(join(root, "t1/c"), [move(1), move(1), move(1)]);
	writeSession(join(root, "t1/ok"), calls);
	return root;
}

test("origins: the rules on every failure, a model on those they leave open", () => {
	const root = dir();
	const d = diagnose(root);
	const rules = origins(root, d);
	assert.deepEqual(
		rules.episodes.map((e) => [e.id, e.settled?.rule ?? null, e.reading, e.tries]),
		[
			["t0/a", null, null, 0],
			["t0/b", null, null, 0],
			["t1/c", "repeated_call", null, 0],
			["t1/down", "environment", null, 0],
		],
	);
	assert.deepEqual(rules.parts, { unknown: 2, environment: 1, plan: 1 });
	assert.deepEqual(rules.tasks, [
		{ task: "libero/libero_spatial/0", scored: 2, failed: 2 },
		{ task: "libero/libero_spatial/1", scored: 2, failed: 1 },
	]);
	const asked: string[] = [];
	const ask = (q: { id: string; prompt: string; images: string[] }) => {
		asked.push(q.id);
		assert.equal(q.images.length, q.id === "t1/c" ? 0 : 2);
		for (const f of q.images) assert.ok(existsSync(f));
		return JSON.stringify(answer(q.id === "t1/c" ? { evidence: { calls: [1] } } : {}));
	};
	const read = origins(root, d, { ask });
	assert.deepEqual(asked, ["t0/a", "t0/b"]);
	assert.deepEqual(read.parts, { perception: 2, environment: 1, plan: 1 });
	assert.deepEqual(
		read.groups.map((g) => [g.cause, g.part, g.rule, g.tool, g.count]),
		[
			["declared_failure", "perception", null, "move_to", 1],
			["env_error", "environment", "environment", null, 1],
			["false_success", "perception", null, "move_to", 1],
			["no_verdict", "plan", "repeated_call", "move_to", 1],
		],
	);
	assert.match(originsText(read), /t0\/a: call 2: it took the wrong cube/);
	asked.length = 0;
	origins(root, d, { ask, settled: true });
	assert.deepEqual(asked, ["t0/a", "t0/b", "t1/c"]);
});

test("origins: a blind reader gets the successes too, and nothing that tells the outcome", () => {
	const root = dir();
	const prompts: string[] = [];
	const ask = (q: { prompt: string }) => {
		prompts.push(q.prompt);
		return JSON.stringify(
			answer({ failed: false, began: null, part: null, suggestion: "", evidence: { calls: [1] } }),
		);
	};
	const o = origins(root, diagnose(root), { ask, told: false });
	assert.deepEqual(
		o.episodes.map((e) => [e.id, e.status, e.reading?.failed ?? null]),
		[
			["t0/a", "failure", false],
			["t0/b", "failure", false],
			["t1/c", "failure", false],
			["t1/down", "env_error", null],
			["t1/ok", "success", false],
		],
	);
	// Its "did not fail" does not take an episode out of the failures alike: the rules' finding stands.
	assert.deepEqual(o.parts, { unknown: 2, environment: 1, plan: 1 });
	for (const p of prompts) assert.doesNotMatch(p, /repeated|failed|verdict/);
	assert.match(originsText(o), /t1\/ok: did not fail/);
	// Nor does the choice of pictures: around the first error when it is told, evenly when not.
	const long = evalDir({ x: result({ status: "failure" }) });
	const calls = Array.from({ length: 20 }, (_, i) => move(i, { images: [png(i)], error: i === 12 }));
	writeSession(join(long, "x"), calls);
	const asked = (told: boolean) => {
		prompts.length = 0;
		origins(long, diagnose(long), { ask, told, tries: 1, pictures: 3 });
		return prompts[0].match(/F\d+: after call \d+/g);
	};
	assert.deepEqual(asked(true), ["F1: after call 12", "F2: after call 13", "F3: after call 14"]);
	assert.notDeepEqual(asked(false), asked(true));
	assert.ok(!asked(false)?.includes("F1: after call 12"));
});

test("origins: an episode without an answer says why, and the others go on", () => {
	const root = dir();
	const d = diagnose(root);
	let n = 0;
	const o = origins(root, d, {
		tries: 2,
		ask: () => {
			if (n++ === 0) throw new Error("no such model");
			return "hm";
		},
	});
	assert.match(o.episodes[0].unread ?? "", /could not be asked: no such model/);
	assert.match(o.episodes[1].unread ?? "", /not JSON/);
	assert.equal(o.episodes[1].tries, 2);
	assert.match(originsText(o), /t0\/b: no reading/);
	const bare = evalDir({ a: result({ status: "failure" }) });
	const none = origins(bare, diagnose(bare), { ask: () => assert.fail("asked") });
	assert.match(none.episodes[0].unread ?? "", /no session with a call/);
	assert.equal(none.parts.unknown, 1);
	assert.match(originsText(origins(evalDir({ a: result() }), { ...d, diagnosed: [] })), /nothing to place/);
});

test("groups are counted, most first", () => {
	const o = (id: string, over: Partial<Origin> = {}): Origin => ({
		id,
		status: "failure",
		findings: [],
		settled: null,
		reading: null,
		unread: null,
		tries: 0,
		...over,
	});
	const causes = new Map([
		["a", "x"],
		["b", "y"],
		["c", "y"],
	]);
	const g = group([o("a"), o("b"), o("c"), o("success")], causes);
	assert.deepEqual(
		g.groups.map((x) => [x.cause, x.count, x.episodes]),
		[
			["y", 2, ["b", "c"]],
			["x", 1, ["a"]],
		],
	);
	assert.deepEqual(g.parts, { unknown: 3 });
});

test("a kept question's folder stays inside the folder it is kept in", () => {
	assert.equal(folderOf("a/b"), "a%2Fb");
	assert.equal(folderOf(".."), "%2E%2E");
	assert.equal(folderOf("../x"), "..%2Fx");
});

/** A stand-in for pi: keeps its arguments and prints the reply its environment names. */
function standIn() {
	const at = tmp();
	const pi = join(at, "pi");
	writeFileSync(
		pi,
		`#!${process.execPath}\nconst fs = require("node:fs");\nconst a = process.argv.slice(2);\nfs.appendFileSync(${JSON.stringify(join(at, "argv.jsonl"))}, JSON.stringify({ a, there: a.filter((x) => x.startsWith("@")).every((x) => fs.existsSync(x.slice(1))) }) + "\\n");\nprocess.stdout.write(process.env.REPLY ?? "");\n`,
	);
	chmodSync(pi, 0o755);
	const calls = () =>
		readFileSync(join(at, "argv.jsonl"), "utf8")
			.trim()
			.split("\n")
			.map((l) => JSON.parse(l) as { a: string[]; there: boolean });
	return { pi, calls };
}

test("pi is given the pictures as files, before the prompt, and nothing more when there are none", () => {
	const { pi, calls } = standIn();
	askPi({ pi, model: "m/x", system: "S", prompt: "P", who: "it" });
	askPi({ pi, model: "m/x", system: "S", prompt: "P", who: "it", images: ["/a/F1.png", "b.png"] });
	const flags = ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills", "--no-context-files"];
	assert.deepEqual(calls()[0].a, [...flags, "--model", "m/x", "--system-prompt", "S", "P"]);
	assert.deepEqual(calls()[1].a.slice(-3), ["@/a/F1.png", `@${join(process.cwd(), "b.png")}`, "P"]);
});

test("diagnose.mjs: a model's readings are in the record, kept, and can be replayed", () => {
	const root = dir();
	const { pi, calls } = standIn();
	const keep = join(tmp(), "kept");
	const ran = run("diagnose.mjs", [root, "--model", "m/x", "--pi", pi, "--keep", keep, "--thinking", "low"], {
		REPLY: JSON.stringify(answer()),
	});
	assert.equal(ran.status, 0, ran.stderr);
	const record = JSON.parse(ran.stdout);
	assert.equal(artifactError(record), undefined);
	assert.deepEqual(record.produced_by.params, {
		repeats: 3,
		min_results: 4,
		origins: {
			by: { model: "m/x", thinking: "low" },
			pictures: 12,
			tries: 3,
			told: true,
			settled: false,
			taxonomy: null,
		},
	});
	assert.equal(record.body.origins.episodes[0].reading.part, "perception");
	assert.equal(calls().length, 2);
	assert.ok(calls().every((c) => c.there && c.a.filter((x) => x.startsWith("@")).length === 2));
	assert.deepEqual(readdirSync(join(keep, "t0%2Fa")).sort(), ["1.md", "F1.png", "F2.png", "prompt.md"]);
	const again = run("diagnose.mjs", [root, "--replies", keep]);
	assert.equal(again.status, 0, again.stderr);
	assert.deepEqual(JSON.parse(again.stdout).body, record.body);
	const text = run("diagnose.mjs", [root, "--replies", keep, "--text"]);
	assert.match(text.stdout, /4 of 5 episodes did not succeed[\s\S]*where they began: perception 2/);
	const none = run("diagnose.mjs", [root, "--replies", tmp()]);
	assert.equal(none.status, 1);
	assert.match(none.stderr, /no reading of 2 episodes: .*no such reply/);
});

test("diagnose.mjs: without the new options the record is what it was, and a stray option is refused", () => {
	const root = dir();
	const plain = JSON.parse(run("diagnose.mjs", [root]).stdout);
	assert.equal(plain.body.origins, undefined);
	assert.deepEqual(plain.produced_by.params, { repeats: 3, min_results: 4 });
	const located = JSON.parse(run("diagnose.mjs", [root, "--locate"]).stdout);
	assert.deepEqual(located.produced_by.params.origins, { by: null });
	assert.equal(located.body.origins.parts.plan, 1);
	const file = join(tmp(), "t.json");
	writeFileSync(file, '{"a": "x", "b": "y"}');
	for (const [args, why] of [
		[["--blind"], /for a model/],
		[["--settled"], /for a model/],
		[["--taxonomy", file], /for a model/],
		[["--keep", "x"], /--keep is for a model/],
		[["--model", "m", "--replies", "x"], /name one/],
		[["--replies", "x", "--thinking", "low"], /--thinking is the model's/],
		[["--replies", "x", "--tries", "6"], /--tries must be a whole number from 1 to 5/],
		[["--replies", "x", "--pictures", "1.5"], /--pictures must be/],
	] as [string[], RegExp][]) {
		const ran = run("diagnose.mjs", [root, ...args]);
		assert.equal(ran.status, 1);
		assert.match(ran.stderr, why);
	}
	assert.equal(count("n", undefined, 1, 2, 7), 7);
	assert.equal(asker({}, "", ""), null);
});

test("agree.mjs: readings against given labels, and a blind reader's against the verdicts", () => {
	const root = dir();
	const at = tmp();
	const save = (name: string, text: string) => {
		writeFileSync(join(at, name), text);
		return join(at, name);
	};
	const { pi } = standIn();
	const told = save(
		"told.json",
		run("diagnose.mjs", [root, "--model", "m", "--pi", pi], { REPLY: JSON.stringify(answer()) }).stdout,
	);
	const labels = save(
		"labels.json",
		JSON.stringify({
			labels: [
				{ id: "t0/a", part: "perception", began: 1 },
				{ id: "t0/b", part: "plan", began: 2 },
				{ id: "t1/c", part: "plan" },
				{ id: "z" },
			],
		}),
	);
	const scored = run("agree.mjs", [told, labels, "--tolerance", "1"]);
	assert.equal(scored.status, 0, scored.stderr);
	const s = JSON.parse(scored.stdout);
	assert.deepEqual(s.episodes, { compared: 2, unread: ["t1/c"], only_given: ["z"] });
	assert.deepEqual([s.part.agree, s.part.compared, s.part.kappa], [1, 2, 0]);
	assert.deepEqual(s.began, { compared: 2, within: 2, share: 1, mean_distance: 0.5 });
	assert.match(run("agree.mjs", [told]).stderr, /told that the episodes failed/);
	const reply = JSON.stringify(
		answer({ failed: false, began: null, part: null, suggestion: "", evidence: { calls: [1] } }),
	);
	const blind = save(
		"blind.json",
		run("diagnose.mjs", [root, "--model", "m", "--pi", pi, "--blind"], { REPLY: reply }).stdout,
	);
	const text = run("agree.mjs", [blind, "--text"]);
	assert.match(text.stdout, /4 episodes compared, tolerance 0\nfailed: 1 of 4 agree \(0\.250\), kappa 0\.000/);
	const plain = save("plain.json", run("diagnose.mjs", [root, "--locate"]).stdout);
	assert.match(run("agree.mjs", [plain]).stderr, /has no reading/);
	assert.match(run("agree.mjs", [join(at, "none")]).stderr, /no such file/);
	assert.match(run("agree.mjs", []).stderr, /usage/);
	const broken = save("broken.json", readFileSync(told, "utf8").replace("wrong cube", "right cube"));
	assert.match(run("agree.mjs", [broken, labels]).stderr, /digest/);
	assert.match(
		run("agree.mjs", [told, save("far.json", '{"labels": [{"id": "z"}]}')]).stderr,
		/no episode is on both sides/,
	);
});
