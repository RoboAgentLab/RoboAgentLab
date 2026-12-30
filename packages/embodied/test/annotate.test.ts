import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { acts, annotate, annotateSession, annotationsRecord, LABEL_CHARS } from "../src/infra/annotate.ts";
import { artifactError, makeArtifact, recordPath, writeArtifact } from "../src/infra/records.ts";
import { evalDir, result } from "./helpers/results.ts";

const SCRIPTS = fileURLToPath(new URL("../src/scripts/", import.meta.url));

type Line = Record<string, unknown>;
const custom = (customType: string, data: Line): Line => ({ type: "custom", customType, data });
const say = (text: string, ...calls: [string, string, unknown?][]): Line => ({
	type: "message",
	message: {
		role: "assistant",
		content: [
			...(text ? [{ type: "text", text }] : []),
			...calls.map(([id, name, args]) => ({ type: "toolCall", id, name, arguments: args })),
		],
	},
});
const back = (toolCallId: string, details: Line = {}, isError = false): Line => ({
	type: "message",
	message: { role: "toolResult", toolCallId, isError, details, content: [{ type: "text", text: "" }] },
});

/** A pi session file in `dir`; returns its path. */
function session(dir: string, lines: Line[], stamp = "2026-12-15T00-00-00-000Z", id = "s1") {
	const path = join(dir, `${stamp}_${id}.jsonl`);
	writeFileSync(path, `${[{ type: "session", version: 3, id }, ...lines].map((l) => JSON.stringify(l)).join("\n")}\n`);
	return path;
}

const EPISODE = (over: Line = {}): Line[] => [
	custom("robot_task", { robot: "nav_sim", task: "objectnav", seed: "0" }),
	{ type: "message", message: { role: "user", content: "Solve the task." } },
	say("I'll look first.", ["a", "view_env_state", {}]),
	back("a", { step: 0, task_language: " Find a Television. " }),
	say("  Turn to the open side.\n", ["b", "turn", { direction: "left" }]),
	back("b", { step: 1, result: { executed: 1 } }),
	// Two calls in one turn share its sentence; a reading call between them is counted, not kept.
	say("Go on, then check.", ["c", "move_ahead", { distance: 0.5 }], ["d", "view_map"], ["e", "move_ahead", {}]),
	back("c", { step: 3, result: { executed: 2 } }),
	back("d", {}),
	back("e", { step: 3, result: { error: "the episode is over" } }),
	say("", ["f", "stop_here"]),
	back("f", { step: 4 }, true),
	// A call that never came back, then the end.
	say("x".repeat(LABEL_CHARS + 20), ["g", "go_to", { right: 1, ahead: 2 }]),
	say("Done.", ["h", "finish", { status: "success" }]),
	back("h"),
	custom("robot_result", { robot: "nav_sim", success: true, claimed: "success", env_steps: 4, ...over }),
];

test("which calls act: every tool but the readers and the ones that close the episode", () => {
	for (const t of ["move_ahead", "turn", "go_to", "move_delta", "run_code", "policy_goal"])
		assert.equal(acts(t), true, t);
	for (const t of ["view_env_state", "view_map", "view_scene_graph", "get_object_pose"])
		assert.equal(acts(t), false, t);
	for (const t of ["finish", "request_operator_verdict", "write_audit"]) assert.equal(acts(t), false, t);
	// pi's file tools work on the memory library, not on the robot.
	for (const t of ["read", "grep", "find", "ls", "write", "edit"]) assert.equal(acts(t), false, t);
});

test("a preference written to the user's file is neither a segment nor an observation of the robot", () => {
	assert.equal(acts("remember_preference"), false);
	assert.equal(acts("ask_operator"), false);
	assert.equal(acts("recall"), false);
	for (const t of ["load_skill", "find_skills", "save_skill"]) assert.equal(acts(t), false, t);
	assert.equal(acts("use_skill"), true);
	const dir = mkdtempSync(join(tmpdir(), "annotate-"));
	const lines = (...between: Line[]): Line[] => [
		custom("robot_task", { robot: "nav_sim", task: "objectnav", seed: "0" }),
		say("I'll look first.", ["a", "view_env_state", {}]),
		back("a", { step: 0 }),
		...between,
		say("Turn to the open side.", ["b", "turn", { direction: "left" }]),
		back("b", { step: 1 }),
		custom("robot_result", { robot: "nav_sim", success: true }),
	];
	const plain = annotateSession(session(dir, lines(), undefined, "plain")).segments;
	assert.deepEqual([plain.length, plain[0].tool, plain[0].observations], [1, "turn", 1]);
	// The same episode with a preference stored on the way, alone in a turn and beside a look at the scene: the
	// segments are the ones it had, and the count is of the looks alone.
	const writing = annotateSession(
		session(
			dir,
			lines(
				say("Noted.", ["p", "remember_preference", { text: "books go on the shelf" }]),
				back("p", { stored: true, entries: 1 }),
				say("And again.", ["q", "remember_preference", { text: "mugs go in the sink" }], ["r", "view_map"]),
				back("q", { stored: true, entries: 2 }),
				back("r", {}),
			),
			undefined,
			"writing",
		),
	).segments;
	assert.deepEqual(
		writing.map((s) => [s.tool, s.observations, s.label]),
		[["turn", 2, "Turn to the open side."]],
	);
});

test("a session's episode: one segment per acting call, labelled with the planner's sentence", () => {
	const dir = mkdtempSync(join(tmpdir(), "annotate-"));
	const ep = annotateSession(session(dir, EPISODE()));
	assert.deepEqual(
		{ ...ep, segments: undefined },
		{
			id: "2026-12-15T00-00-00-000Z_s1.jsonl",
			robot: "nav_sim",
			task: { task: "objectnav", seed: "0" },
			instruction: "Find a Television.",
			success: true,
			claimed: "success",
			env_steps: 4,
			segments: undefined,
		},
	);
	assert.deepEqual(ep.segments, [
		{
			index: 0,
			label: "Turn to the open side.",
			tool: "turn",
			arguments: { direction: "left" },
			outcome: "ok",
			step_start: 0,
			step_end: 1,
			observations: 1,
		},
		{
			index: 1,
			label: "Go on, then check.",
			tool: "move_ahead",
			arguments: { distance: 0.5 },
			outcome: "ok",
			step_start: 1,
			step_end: 3,
			observations: 0,
		},
		{
			index: 2,
			label: "Go on, then check.",
			tool: "move_ahead",
			arguments: {},
			outcome: "error",
			step_start: 1,
			step_end: 3,
			observations: 1,
		},
		{
			index: 3,
			label: null,
			tool: "stop_here",
			arguments: {},
			outcome: "error",
			step_start: 3,
			step_end: 4,
			observations: 0,
		},
		{
			index: 4,
			label: "x".repeat(LABEL_CHARS),
			tool: "go_to",
			arguments: { right: 1, ahead: 2 },
			outcome: "error",
			step_start: 4,
			step_end: null,
			observations: 0,
		},
	]);
	// A session with no task, no result and no step counter still gives its segments.
	const bare = annotateSession(
		session(
			dir,
			[say("Lift.", ["a", "move_delta", { delta: [0, 0, 0.1] }]), back("a", { instruction: "lift it" })],
			"2026-12-15T00-00-01-000Z",
			"s2",
		),
		"mine",
	);
	assert.deepEqual(
		[bare.id, bare.robot, bare.task, bare.instruction, bare.success, bare.claimed, bare.env_steps],
		["mine", null, {}, "lift it", null, null, null],
	);
	assert.deepEqual(
		[bare.segments[0].label, bare.segments[0].outcome, bare.segments[0].step_start, bare.segments[0].step_end],
		["Lift.", "ok", null, null],
	);
	// The fine print of a turn and of the step counter.
	const fine = annotateSession(
		session(
			dir,
			[
				{
					type: "message",
					message: {
						role: "assistant",
						content: [
							{ type: "thinking", text: "private reasoning" },
							{ type: "text", text: "First part." },
							{ type: "text", text: "Second part.", name: "turn" },
							{ type: "toolCall", id: "a", name: "write_audit", arguments: {} },
							{ type: "toolCall", id: "r", name: "read", arguments: { path: "MEMORY.md" } },
							{ type: "toolCall", id: "b", name: "move_ahead", arguments: {} },
						],
					},
				},
				back("b", { step: 2 }),
				// A second result under the same id changes nothing.
				back("b", { step: 9 }, true),
				say("Look.", ["c", "view_map"]),
				back("c", {}),
				say("Again.", ["d", "move_ahead", {}]),
				back("d", {}),
			],
			"2026-12-15T00-00-03-000Z",
			"s4",
		),
	);
	assert.deepEqual(
		fine.segments.map((x) => [x.tool, x.label, x.outcome, x.step_start, x.step_end, x.observations]),
		[
			// Only the text parts make the label, joined; a part that is no call is none; closing the episode is no reading.
			["move_ahead", "First part. Second part.", "ok", null, 2, 0],
			// A result without a counter leaves the counter where it was, and the segment's end unknown.
			["move_ahead", "Again.", "ok", 9, null, 1],
		],
	);
	// Without a task entry the robot is the result's.
	const named = annotateSession(
		session(dir, [custom("robot_result", { robot: "libero", success: false })], "2026-12-15T00-00-02-000Z", "s3"),
	);
	assert.deepEqual([named.robot, named.success, named.segments], ["libero", false, []]);
});

test("files and eval dirs: successful episodes only unless asked, with what was left out and why", () => {
	const out = evalDir({
		a_ok: result(),
		b_failed: result({ status: "failure" }),
		c_none: result(),
		d_empty: result(),
		e_resumed: result(),
	});
	session(join(out, "a_ok"), EPISODE());
	session(join(out, "b_failed"), EPISODE({ success: false }));
	session(join(out, "d_empty"), [say("Nothing to do.", ["h", "finish", {}]), back("h")]);
	// A resumed cell: the last session is the episode's. Another .jsonl in the cell is not a session.
	session(join(out, "e_resumed"), EPISODE());
	session(
		join(out, "e_resumed"),
		[say("Only this.", ["a", "turn", { direction: "right" }]), back("a", { step: 1 })],
		"2026-12-15T01-00-00-000Z",
		"s2",
	);
	writeFileSync(join(out, "e_resumed", "recipe.jsonl"), `${JSON.stringify(say("no", ["z", "turn"]))}\n`);

	const kept = annotate([out]);
	assert.deepEqual(
		kept.episodes.map((e) => [e.id, e.segments.length]),
		[
			["a_ok", 5],
			["e_resumed", 1],
		],
	);
	assert.deepEqual(kept.skipped, [
		{ id: "b_failed", why: "not successful" },
		{ id: "c_none", why: "no session" },
		{ id: "d_empty", why: "no segment" },
	]);
	assert.deepEqual(kept.totals, { episodes: 2, segments: 6, labelled: 5, errors: 3 });
	const all = annotate([out], { includeFailures: true });
	assert.deepEqual(
		all.episodes.map((e) => e.id),
		["a_ok", "b_failed", "e_resumed"],
	);
	assert.deepEqual(
		all.skipped.map((s) => s.id),
		["c_none", "d_empty"],
	);

	// A named file is judged by its own result; a cell by the eval script's status, whatever the session says.
	const dir = mkdtempSync(join(tmpdir(), "annotate-"));
	const good = session(dir, EPISODE());
	const bad = session(dir, EPISODE({ success: false }), "2026-12-15T00-00-01-000Z", "s2");
	const two = annotate([good, bad, out]);
	assert.deepEqual(
		two.episodes.map((e) => e.id),
		["2026-12-15T00-00-00-000Z_s1.jsonl", "a_ok", "e_resumed"],
	);
	assert.deepEqual(two.skipped[0], { id: "2026-12-15T00-00-01-000Z_s2.jsonl", why: "not successful" });
	const judged = evalDir({ x: result({ status: "failure" }) });
	session(join(judged, "x"), EPISODE());
	assert.deepEqual(annotate([judged]).skipped, [{ id: "x", why: "not successful" }]);
	assert.throws(() => annotate([join(dir, "nowhere")]), /no such file or eval dir/);
	assert.throws(() => annotate([dir]), /no result\.json in any cell/);

	const record = annotationsRecord([out], kept, { parents: [] });
	assert.equal(artifactError(record), undefined);
	assert.deepEqual(
		[record.kind, record.produced_by.pipeline, record.produced_by.params, record.produced_by.run],
		[
			"annotations",
			"infra/annotate",
			{ provider: "planner", include_failures: false, label_chars: LABEL_CHARS },
			out,
		],
	);
	assert.equal(
		annotationsRecord([out, good], all, { includeFailures: true }).produced_by.params.include_failures,
		true,
	);
	assert.equal(annotationsRecord([out, good], all).produced_by.run, `${out}:${good}`);
});

test("annotate.mjs prints the record with its counts on stderr, stores it under its parents, and refuses an empty run", () => {
	const out = evalDir({ a_ok: result(), b_failed: result({ status: "failure" }) });
	session(join(out, "a_ok"), EPISODE());
	session(join(out, "b_failed"), EPISODE({ success: false }));
	const store = mkdtempSync(join(tmpdir(), "annotate-store-"));
	const run = (...args: string[]) =>
		spawnSync(process.execPath, [join(SCRIPTS, "annotate.mjs"), ...args], {
			encoding: "utf8",
			env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "" },
		});
	const printed = run(out);
	assert.equal(printed.status, 0, printed.stderr);
	assert.equal(printed.stderr, "1 episodes, 5 segments (4 labelled, 3 errors), 1 left out\n");
	const record = JSON.parse(printed.stdout);
	assert.equal(artifactError(record), undefined);
	assert.deepEqual([record.kind, record.parents, record.body.totals.episodes], ["annotations", [], 1]);
	const all = run(out, "--include-failures");
	assert.deepEqual(
		[JSON.parse(all.stdout).body.totals.episodes, JSON.parse(all.stdout).produced_by.params.include_failures],
		[2, true],
	);

	const parent = makeArtifact("trajectories", { cells: ["a_ok"] }, { pipeline: "infra/collect" });
	const missing = run(out, "--store", store, "--parent", parent.id);
	assert.equal(missing.status, 1);
	assert.match(missing.stderr, new RegExp(`parent ${parent.id} is not in`));
	writeArtifact(store, parent);
	const stored = run(out, "--store", store, "--parent", parent.id);
	assert.equal(stored.status, 0, stored.stderr);
	const kept = JSON.parse(stored.stdout);
	assert.deepEqual(kept.parents, [parent.id]);
	assert.match(stored.stderr, new RegExp(`\\nstored ${kept.id} in `));
	assert.equal(JSON.parse(readFileSync(recordPath(store, kept.id), "utf8")).id, kept.id);
	assert.match(run(out, "--store", store, "--parent", parent.id).stderr, /\nalready stored /);

	const failures = evalDir({ x: result({ status: "failure" }), y: result() });
	session(join(failures, "x"), EPISODE());
	const none = run(failures);
	assert.deepEqual([none.status, none.stdout], [1, ""]);
	assert.match(none.stderr, /^annotate: no episode to annotate \(2 left out: not successful, no session\)/);
	assert.match(run().stderr, /usage: annotate.mjs/);
	assert.equal(run().status, 1);
	assert.match(run(join(out, "nowhere")).stderr, /^annotate: .*no such file or eval dir/);
});
