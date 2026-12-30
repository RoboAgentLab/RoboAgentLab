import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { type Diagnosed, diagnose, diagnosisRecord } from "../src/infra/diagnose.ts";
import { type Origin, origins } from "../src/infra/failure-origin.ts";
import { propose } from "../src/infra/gate.ts";
import { readHarness } from "../src/infra/harness.ts";
import { readLibraryRecord } from "../src/infra/libraries.ts";
import {
	chosen,
	excerpt,
	givenDiagnosis,
	MAX_CALLS,
	MAX_EPISODES,
	PROMPT_BYTES,
	parseReply,
	proposePrompt,
	requireParent,
	SECTION_BYTES,
	SYSTEM_PROMPT,
	writeCandidate,
} from "../src/infra/propose-harness.ts";
import { makeArtifact, readArtifact } from "../src/infra/records.ts";
import { result } from "./helpers/results.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/propose-harness.mjs", import.meta.url));

type T = { after: (fn: () => void) => void };
const temp = (t: T) => {
	const dir = mkdtempSync(join(tmpdir(), "propose-harness-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	return dir;
};
const TOOL = "def lift(h):\n    return h + 0.1\n";
/** A harness folder with a flag, a section and a tool. */
function harness(dir: string, prompt: string | null = "Look first.\n") {
	mkdirSync(join(dir, "tools"), { recursive: true });
	writeFileSync(join(dir, "harness.json"), '{"flags": {"max-turns": 100, "progress": true}}');
	if (prompt !== null) writeFileSync(join(dir, "prompt.md"), prompt);
	writeFileSync(join(dir, "tools", "lift.py"), TOOL);
	return readHarness(dir);
}
const call = (id: string, name: string, args: unknown, text = "") => ({
	role: "assistant",
	content: [
		...(text ? [{ type: "text", text }] : []),
		{ type: "thinking", thinking: "SECRET THOUGHT" },
		{ type: "toolCall", id, name, arguments: args },
	],
});
const answer = (id: string, text: string, isError = false) => ({
	role: "toolResult",
	toolCallId: id,
	isError,
	content: [
		{ type: "text", text },
		{ type: "image", data: "IMAGEBYTES", mimeType: "image/png" },
	],
});
const user = (text: string) => ({ role: "user", content: [{ type: "text", text }] });
function session(dir: string, messages: unknown[], stamp = "2026-12-23T00-00-00-000Z") {
	const path = join(dir, `${stamp}_s1.jsonl`);
	const lines = [
		{ type: "session", version: 3, id: "s1" },
		...messages.map((message) => ({ type: "message", message })),
	];
	writeFileSync(path, `${lines.map((l) => JSON.stringify(l)).join("\n")}\n{ cut off`);
	return path;
}
/** An eval dir whose cells ran with the harness of digest `digest`; each cell's result fields and session. */
function evaluation(
	dir: string,
	digest: string | null,
	cells: Record<string, { over?: object; messages?: unknown[] }>,
) {
	for (const [id, { over, messages }] of Object.entries(cells)) {
		const cell = join(dir, id);
		mkdirSync(cell, { recursive: true });
		const r = result({ status: "failure", terminated: false, claimed: "failure", max_turns: 30, ...over });
		const context_version = { ...(r.context_version as object), harness_digest: digest };
		writeFileSync(join(cell, "result.json"), JSON.stringify({ ...r, context_version }));
		if (messages) session(cell, messages);
	}
	return dir;
}
const reply = (section: string, reading = "It never looked.") =>
	`Here it is.\n<reading>\n${reading}\n</reading>\n<section>\n${section}\n</section>\n`;

test("excerpt: the request, the last calls with their own results, text only", (t) => {
	const dir = temp(t);
	const many = Array.from({ length: MAX_CALLS + 2 }, (_, i) => [
		call(`c${i}`, "move", { i }, i === 11 ? "one more" : ""),
		answer(`c${i}`, `moved ${i}`, i === 11),
	]).flat();
	const x = excerpt(session(dir, [user("pick the cube"), user("a later message"), ...many]));
	assert.equal(x.task, "pick the cube");
	assert.equal(x.earlier, 2);
	assert.equal(x.calls.length, MAX_CALLS);
	assert.deepEqual(x.calls[0], { said: null, tool: "move", input: '{"i":2}', error: false, result: "moved 2" });
	assert.deepEqual(x.calls.at(-1), {
		said: "one more",
		tool: "move",
		input: '{"i":11}',
		error: true,
		result: "moved 11",
	});
	assert.doesNotMatch(JSON.stringify(x), /SECRET|IMAGEBYTES/);
	// Two calls in one message, answered out of order; one never answered; long texts cut.
	const both = {
		role: "assistant",
		content: [
			{ type: "text", text: "both" },
			{ type: "toolCall", id: "a", name: "look", arguments: {} },
			{ type: "toolCall", id: "b", name: "grip", arguments: { code: "x".repeat(900) } },
			{ type: "toolCall", id: "z", name: "wait", arguments: {} },
		],
	};
	const y = excerpt(session(dir, [both, answer("b", "y".repeat(900)), answer("a", "seen"), answer("a", "again")]));
	assert.deepEqual(
		y.calls.map((c) => [c.said, c.tool, c.result?.slice(0, 4) ?? null]),
		[
			["both", "look", "seen"],
			[null, "grip", "yyyy"],
			[null, "wait", null],
		],
	);
	assert.ok(y.calls[1].input.length < 450 && (y.calls[1].result as string).includes("y ... (cut) ... y"));
	assert.equal(y.task, null);
	assert.deepEqual([x.language, y.language], [null, null]);
	// The task the first result states, read before the result is cut; the end of a result is kept.
	const long = `{"pad":"${"p".repeat(700)}","task_language":"put the \\"red\\" cube away","ended":"dropped"}`;
	const z = excerpt(
		session(dir, [
			call("1", "look", {}),
			answer("1", long),
			call("2", "look", {}),
			answer("2", '{"task_language":"other"}'),
		]),
	);
	assert.equal(z.language, 'put the "red" cube away');
	assert.match(z.calls[0].result as string, /^\{"pad":"p.*\.\.\. \(cut\) \.\.\. .*"ended":"dropped"\}$/);
});

test("chosen: every cause in turn, the most frequent first, and no episode that was not scored", () => {
	const e = (id: string, cause: string, status = "failure") => ({ id, cause, status }) as Diagnosed;
	const diagnosed = [
		...Array.from({ length: 9 }, (_, i) => e(`t${i}`, "turn_limit")),
		e("env", "env_error", "env_error"),
		e("d0", "declared_failure"),
	];
	const d = {
		episodes: 12,
		not_succeeded: 11,
		causes: { turn_limit: 9, declared_failure: 1, env_error: 1 },
		signals: {},
		diagnosed,
	};
	const ids = chosen(d).map((x) => x.id);
	assert.equal(ids.length, MAX_EPISODES);
	assert.deepEqual(ids.slice(0, 4), ["t0", "d0", "t1", "t2"]);
	assert.deepEqual(chosen({ ...d, diagnosed: [e("env", "env_error", "env_error")] }), []);
});

test("the prompt holds the section, the settings and the failures, and fits one argument", (t) => {
	const dir = temp(t);
	const h = harness(join(dir, "h"));
	const out = evaluation(join(dir, "eval"), h.digest, {
		ok: { over: { status: "success", claimed: "success" }, messages: [user("SUCCEEDED")] },
		a: {
			over: { summary: "I gave up", turns: 7, env_steps: 40 },
			messages: [
				user("pick the cube"),
				call("1", "move", { x: 1 }, "going"),
				answer("1", 'out of reach "task_language":"lift it"', true),
			],
		},
		b: { over: { status: "env_error" }, messages: [user("BROKEN SERVER")] },
		c: {},
	});
	// A cell that was resumed has two sessions: the last is the episode.
	session(join(out, "a"), [user("CUT SHORT")], "2026-12-22T00-00-00-000Z");
	const { prompt, shown } = proposePrompt(out, diagnose(out), h);
	assert.deepEqual(shown, ["a", "c"]);
	assert.match(prompt, /^2 of 4 episodes failed\. .*declared_failure 2, env_error 1\./);
	assert.match(prompt, /--max-turns=100 --progress=true/);
	assert.match(prompt, /programs may call.*: lift\n/);
	assert.match(prompt, /# The current section\nLook first\.\n/);
	assert.match(
		prompt,
		/Cause: declared_failure, 7 of 30 turns, 40 environment steps\nRequest: pick the cube\nTask: lift it\nPlanner: going\nCall: move\(\{"x":1\}\)\nError: out of reach .*\nThe planner's closing words: I gave up/,
	);
	assert.match(prompt, /\(no session was recorded\)/);
	assert.doesNotMatch(prompt, /SUCCEEDED|BROKEN SERVER|CUT SHORT/);
	assert.match(proposePrompt(out, diagnose(out), { ...h, prompt: null }).prompt, /\(none yet\)/);
	// The section's bytes count, not its characters; the last episodes are left out first.
	const room = PROMPT_BYTES - Buffer.byteLength(prompt) + Buffer.byteLength(h.prompt as string);
	const wide = (bytes: number) => ({ ...h, prompt: "é".repeat(bytes / 2) + "x".repeat(bytes % 2) });
	assert.deepEqual(proposePrompt(out, diagnose(out), wide(room)).shown, ["a", "c"]);
	const less = proposePrompt(out, diagnose(out), wide(room + 1));
	assert.deepEqual(less.shown, ["a"]);
	assert.match(less.prompt, /# Episodes \(1 of the 2 failed ones\)/);
	assert.ok(Buffer.byteLength(less.prompt) <= PROMPT_BYTES);
	assert.throws(() => proposePrompt(out, diagnose(out), wide(PROMPT_BYTES)), /leaves no room for an episode/);
	const fine = evaluation(join(dir, "fine"), h.digest, {
		ok: { over: { status: "success" } },
		b: { over: { status: "env_error" } },
	});
	assert.throws(() => proposePrompt(fine, diagnose(fine), h), /no scored episode failed/);
});

test("parseReply: one reading and one section, neither blank, not too long, not the parent's", (t) => {
	const h = harness(join(temp(t), "h"));
	assert.deepEqual(parseReply(reply("Look, then move."), h), {
		reading: "It never looked.",
		section: "Look, then move.\n",
	});
	const why = (text: string) => (parseReply(text, h) as { error: string }).error;
	assert.match(why("no parts"), /exactly one <reading>/);
	assert.match(why("<reading>r</reading>"), /exactly one <section>/);
	assert.match(why(`${reply("a")}${reply("b")}`), /exactly one <reading>/);
	assert.match(why("<reading>r</reading><section>a</section><section>"), /exactly one <section>/);
	assert.match(why("<reading>r</reading></section>a<section>"), /<section> is empty/);
	assert.match(why(reply("a", " ")), /<reading> is empty/);
	assert.match(why(reply("Look first.")), /the parent's, unchanged/);
	assert.ok(!("error" in parseReply(reply("x".repeat(SECTION_BYTES)), h)));
	assert.match(why(reply(`${"x".repeat(SECTION_BYTES - 1)}é`)), /8193 bytes: at most 8192/);
});

test("a candidate is the parent with another section: the same flags and the same tools", (t) => {
	const dir = temp(t);
	const h = harness(join(dir, "h"));
	const made = writeCandidate(join(dir, "0", "harness"), h, "New.\n");
	assert.deepEqual([made.flags, made.prompt], [h.flags, "New.\n"]);
	assert.deepEqual(made.tools, h.tools);
	assert.notEqual(made.digest, h.digest);
	assert.throws(() => writeCandidate(join(dir, "0", "harness"), h, "Other.\n"), /EEXIST/);
	const bare = writeCandidate(join(dir, "1", "harness"), { ...h, tools: [] }, "New.\n");
	assert.deepEqual(bare.tools, []);
	assert.throws(() => writeCandidate(join(dir, "1", "harness"), { ...h, tools: [] }, "Other.\n"), /EEXIST/);
});

test("requireParent: every run read this folder; a cell without a robot's row is passed over", (t) => {
	const h = harness(join(temp(t), "h"));
	const cell = (id: string, digest: unknown, robot = "libero") => ({
		id,
		result: { robot, context_version: { harness_digest: digest } },
	});
	requireParent([cell("a", h.digest), cell("b", null, "")], h);
	assert.throws(
		() => requireParent([cell("a", h.digest), cell("b", "other")], h),
		/1 of 2 episodes \(b\) did not run with the harness/,
	);
	assert.throws(() => requireParent([{ id: "a", result: { robot: "libero" } }], h), /1 of 1 episodes \(a\)/);
	assert.throws(() => requireParent([cell("a", null, "")], h), /the episodes did not run with/);
});

test("propose-harness.mjs: candidates as folders and records the gate takes, from replies or a model", (t) => {
	const dir = temp(t);
	const h = harness(join(dir, "h"));
	const out = evaluation(join(dir, "eval"), h.digest, {
		a: { messages: [user("pick")] },
		b: { over: { status: "success" } },
	});
	const store = join(dir, "store");
	const replies = join(dir, "replies");
	mkdirSync(replies);
	for (const [i, text] of [reply("Look twice."), "nothing", reply("Look twice."), reply("Look thrice.")].entries())
		writeFileSync(join(replies, `${i}.md`), text);
	const env = { ...process.env, PI_EMBODIED_DIRS_RECORDS: "", PI_EMBODIED_PI: "" };
	const run = (...args: string[]) => spawnSync(process.execPath, [SCRIPT, ...args], { encoding: "utf8", env });
	const base = [out, "--harness", h.dir];
	const made = run(...base, "--out", join(dir, "p"), "--replies", replies, "--samples", "5", "--store", store);
	assert.equal(made.status, 0, made.stderr);
	const a = JSON.parse(made.stdout);
	assert.deepEqual(JSON.parse(readFileSync(join(dir, "p", "propose.json"), "utf8")), a);
	assert.deepEqual([a.episodes, a.failed, a.shown], [2, 1, ["a"]]);
	assert.deepEqual(
		a.candidates.map((c: { status: string }) => c.status),
		["proposed", "refused", "refused", "proposed"],
	);
	assert.match(a.candidates[2].error, /the same harness as candidate 0/);
	const [first] = a.candidates;
	assert.equal(first.reading, "It never looked.");
	const folder = readHarness(join(dir, "p", first.harness));
	assert.deepEqual([folder.prompt, folder.digest], ["Look twice.\n", first.digest]);
	// The records: the candidate's parents are the harness and the diagnosis, whose report evaluated that harness.
	const candidate = readLibraryRecord(store, first.record);
	assert.deepEqual([candidate.digest, candidate.produced_by.pipeline], [first.digest, "evo/harness"]);
	assert.deepEqual([...candidate.parents].sort(), [a.parent.record, a.diagnosis].sort());
	assert.equal(readLibraryRecord(store, a.parent.record).digest, h.digest);
	const [report] = readArtifact(store, a.diagnosis).parents;
	assert.deepEqual(readArtifact(store, report).parents, [a.parent.record]);
	const revision = propose(store, {
		kind: "harness",
		parent: a.parent.record,
		candidate: first.record,
		gate: { type: "parent_vs_candidate", episodes: 5, threshold: 0.1 },
	});
	assert.deepEqual([revision.parent, revision.candidate], [a.parent.record, first.record]);
	assert.match(run(...base, "--out", join(dir, "p"), "--replies", replies).stderr, /already exists/);

	// A model, through pi in print mode: no tools, the platform's system prompt, the prompt as the last argument.
	const pi = join(dir, "pi");
	writeFileSync(pi, `#!/bin/sh\nfor a in "$@"; do printf '%s\\0' "$a"; done > "${dir}/argv"\ncat "${replies}/0.md"\n`);
	chmodSync(pi, 0o755);
	const asked = run(...base, "--out", join(dir, "m"), "--model", "p/m", "--thinking", "low", "--pi", pi, "--text");
	assert.equal(asked.status, 0, asked.stderr);
	assert.match(asked.stdout, /^1 of 2 episodes failed; 1 shown to the proposer\n {2}0: 0\/harness: It never looked\./);
	const argv = readFileSync(join(dir, "argv"), "utf8").split("\0").slice(0, -1);
	for (const f of ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills", "--no-context-files"])
		assert.ok(argv.includes(f), f);
	assert.equal(argv[argv.indexOf("--system-prompt") + 1], SYSTEM_PROMPT);
	assert.equal(argv[argv.indexOf("--thinking") + 1], "low");
	assert.equal(`${argv.at(-1)}\n`, readFileSync(join(dir, "m", "prompt.md"), "utf8"));
	const bare = JSON.parse(readFileSync(join(dir, "m", "propose.json"), "utf8"));
	assert.deepEqual([bare.parent.record, bare.diagnosis, bare.candidates[0].record], [null, null, null]);

	// Nothing usable: exit 1, with the account of why.
	writeFileSync(join(replies, "0.md"), "nothing");
	const none = run(...base, "--out", join(dir, "n"), "--replies", replies);
	assert.equal(none.status, 1);
	assert.match(none.stderr, /candidate 0: refused: the reply does not hold exactly one <reading>/);
	assert.ok(existsSync(join(dir, "n", "propose.json")));
	// Refused before anything is written.
	writeFileSync(join(h.dir, "prompt.md"), "Edited since.\n");
	const edited = run(...base, "--out", join(dir, "e"), "--replies", replies);
	assert.equal(edited.status, 1);
	assert.match(edited.stderr, /2 of 2 episodes \(a\) did not run with the harness .* as it is now/);
	assert.ok(!existsSync(join(dir, "e")));
	for (const [args, why] of [
		[["--out", "x"], /name one proposer/],
		[["--out", "x", "--replies", "r", "--model", "p/m"], /name one proposer/],
		[["--out", "x", "--replies", "r", "--thinking", "low"], /--thinking is the model's/],
		[["--out", "x", "--replies", "r", "--samples", "9"], /from 1 to 8, not 9/],
		[["--replies", "r"], /usage/],
	] as const) {
		const r = run(...base, ...args);
		assert.equal(r.status, 1);
		assert.match(r.stderr, why);
	}
});

test("a diagnosis given with its origins says where each failure began, and must be of these episodes", (t) => {
	const dir = temp(t);
	const h = harness(join(dir, "h"));
	const same = call("1", "move_to", { x: 1 });
	const out = evaluation(join(dir, "eval"), h.digest, {
		a: { messages: [user("pick"), call("1", "move_to", { x: 1 }), answer("1", "ok")] },
		b: { messages: [user("pick"), same, answer("1", "ok"), same, answer("1", "ok"), same, answer("1", "ok")] },
		c: { messages: [user("pick"), call("1", "move_to", { x: 1 }), answer("1", "ok")] },
	});
	const plain = diagnose(out);
	const read = { ...plain, origins: origins(out, plain) };
	const reading = {
		failed: true,
		began: 1,
		step: null,
		tool: "move_to",
		part: "perception",
		kind: "wrong_object",
		what: "It went to the other cube.",
		evidence: { calls: [1], pictures: [] },
		suggestion: "Look again.",
	} as const;
	const set = (id: string, o: Partial<Origin>) =>
		Object.assign(read.origins.episodes.find((e) => e.id === id) ?? {}, o);
	set("a", { reading: { ...reading, evidence: { calls: [1], pictures: [] } } });
	set("c", { reading: { ...reading, failed: false, began: null, evidence: { calls: [1], pictures: [] } } });
	const { prompt } = proposePrompt(out, read, h);
	assert.equal(prompt.match(/Another model's reading/g)?.length, 1);
	assert.match(
		prompt,
		/it began at call 1 \(move_to\), perception, wrong_object\. It went to the other cube\.\nIts suggestion: Look again\.\n/,
	);
	assert.match(prompt, /By rule \(repeated_call\): plan, from call 1 \(move_to\)\n/);
	// Without origins the prompt is what it was.
	assert.doesNotMatch(proposePrompt(out, plain, h).prompt, /By rule|Another model/);

	const file = join(dir, "d.json");
	const save = (x: unknown) => writeFileSync(file, JSON.stringify(x));
	const record = diagnosisRecord(out, read, [], { by: null });
	save(record);
	assert.deepEqual(givenDiagnosis(file, plain), record);
	assert.throws(
		() => givenDiagnosis(file, { ...plain, episodes: 9 }),
		/not a diagnosis of this eval dir as it is now/,
	);
	save({ ...record, digest: "0" });
	assert.throws(() => givenDiagnosis(file, plain), /digest 0/);
	save(makeArtifact("eval_report", {}, { pipeline: "x" }));
	assert.throws(() => givenDiagnosis(file, plain), /its kind is eval_report/);

	save(record);
	const replies = join(dir, "replies");
	mkdirSync(replies);
	writeFileSync(join(replies, "0.md"), reply("Look twice."));
	const store = join(dir, "store");
	const args = [
		SCRIPT,
		out,
		"--harness",
		h.dir,
		"--out",
		join(dir, "p"),
		"--replies",
		replies,
		"--store",
		store,
		"--diagnosis",
		file,
	];
	const ran = spawnSync(process.execPath, args, { encoding: "utf8" });
	assert.equal(ran.status, 0, ran.stderr);
	assert.match(readFileSync(join(dir, "p", "prompt.md"), "utf8"), /It went to the other cube/);
	const kept = readArtifact(store, JSON.parse(ran.stdout).diagnosis);
	assert.deepEqual(kept.produced_by.params, { repeats: 3, min_results: 4, origins: { by: null } });
	assert.deepEqual(kept.body, record.body);
});
