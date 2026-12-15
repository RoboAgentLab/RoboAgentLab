import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
	CAUSES,
	causeOf,
	diagnose,
	diagnosisRecord,
	diagnosisText,
	MIN_RESULTS,
	REPEATS,
	SUMMARY_CHARS,
	sessionEvidence,
	signalsOf,
} from "../src/infra/diagnose.ts";
import { artifactError, readArtifact, recordPath } from "../src/infra/records.ts";
import { evalDir, result } from "./helpers/results.ts";

const SCRIPTS = fileURLToPath(new URL("../src/scripts/", import.meta.url));
const failed = (over: Record<string, unknown> = {}) =>
	result({ status: "failure", terminated: false, claimed: null, max_turns: 30, ...over });

/** A pi session file in `dir` with these messages; returns its path. */
function session(dir: string, messages: Record<string, unknown>[], stamp = "2026-12-15T00-00-00-000Z", id = "s1") {
	const path = join(dir, `${stamp}_${id}.jsonl`);
	const lines = [{ type: "session", version: 3, id }, ...messages.map((message) => ({ type: "message", message }))];
	writeFileSync(path, `${lines.map((l) => JSON.stringify(l)).join("\n")}\n`);
	return path;
}
const call = (name: string, args: unknown = {}) => ({
	role: "assistant",
	content: [
		{ type: "text", text: "next" },
		{ type: "toolCall", id: "c", name, arguments: args },
	],
});
const answer = (toolName: string, isError = false) => ({ role: "toolResult", toolCallId: "c", toolName, isError });

test("a failed episode's cause is the first its result shows, in the order of the list", () => {
	assert.deepEqual(CAUSES, [
		"false_success",
		"no_action",
		"budget_exhausted",
		"turn_limit",
		"declared_failure",
		"no_verdict",
	]);
	assert.equal(causeOf(failed()), "no_verdict");
	assert.equal(causeOf(failed({ claimed: "failure" })), "declared_failure");
	assert.equal(causeOf(failed({ turns: 30 })), "turn_limit");
	assert.equal(causeOf(failed({ turns: 31 })), "turn_limit");
	assert.equal(causeOf(failed({ turns: 29 })), "no_verdict");
	assert.equal(causeOf(failed({ turns: 30, claimed: "" })), "turn_limit", "an empty claim is none");
	// No limit, or none recorded: the turns say nothing.
	assert.equal(causeOf(failed({ turns: 30, max_turns: 0 })), "no_verdict");
	assert.equal(causeOf(failed({ turns: 30, max_turns: undefined })), "no_verdict");
	// A planner that said failure in its last turn declared it; the limit is a signal beside it.
	assert.equal(causeOf(failed({ turns: 30, claimed: "failure" })), "declared_failure");
	assert.equal(causeOf(failed({ planner_budget_exhausted: "tool calls" })), "budget_exhausted");
	assert.equal(causeOf(failed({ planner_budget_exhausted: null })), "no_verdict");
	assert.equal(causeOf(failed({ planner_budget_exhausted: false })), "no_verdict");
	assert.equal(
		causeOf(failed({ planner_budget_exhausted: "tokens", turns: 30, claimed: "failure" })),
		"budget_exhausted",
	);
	assert.equal(causeOf(failed({ env_steps: 0 })), "no_action");
	assert.equal(causeOf(failed({ env_steps: 0, planner_budget_exhausted: "tokens", claimed: "failure" })), "no_action");
	assert.equal(causeOf(failed({ env_steps: null })), "no_verdict");
	assert.equal(causeOf(failed({ claimed: "success" })), "false_success");
	assert.equal(causeOf(failed({ claimed: "success", env_steps: 0, turns: 30 })), "false_success");
});

test("a session's evidence: results, errors, the longest repeated call and the last tool", () => {
	const dir = mkdtempSync(join(tmpdir(), "diagnose-"));
	const path = session(dir, [
		{ role: "user", content: "Solve the task." },
		call("observe"),
		answer("observe"),
		call("move_delta", { delta: [0, 0, 0.1] }),
		answer("move_delta", true),
		// The same arguments in another key order are the same call; other arguments are not.
		call("move_delta", { delta: [0, 0, 0.1], frame: "base" }),
		answer("move_delta", true),
		call("move_delta", { frame: "base", delta: [0, 0, 0.1] }),
		answer("move_delta", true),
		call("move_delta", { frame: "base", delta: [0, 0, 0.1] }),
		answer("move_delta"),
		call("observe"),
		answer("observe"),
		{ role: "assistant", content: "plain text, not a list" },
		// Neither a tool result nor a call, whatever fields they carry.
		{ role: "bashExecution", toolName: "bash", isError: true },
		{ role: "assistant", content: [{ type: "text", name: "grasp", arguments: {} }] },
		{ role: "assistant", content: [{ type: "toolCall", id: "x" }] },
	]);
	// A line that is not JSON, or not a message, is passed over wherever it stands.
	const [header, ...rest] = readFileSync(path, "utf8").split("\n");
	writeFileSync(
		path,
		[header, "not json", ...rest, "", '{"type":"custom","data":{"role":"toolResult"}}', "null", ""].join("\n"),
	);
	assert.deepEqual(sessionEvidence(path), {
		tool_results: 6,
		tool_errors: 3,
		longest_repeat: { tool: "move_delta", times: 3 },
		last_tool: "observe",
	});
	const empty = session(dir, [], "2026-12-15T00-00-01-000Z", "s2");
	assert.deepEqual(sessionEvidence(empty), { tool_results: 0, tool_errors: 0, longest_repeat: null, last_tool: null });
	// Two calls in one message count as two.
	const batch = session(
		dir,
		[
			{
				role: "assistant",
				content: [
					{ type: "toolCall", id: "a", name: "turn", arguments: { direction: "left" } },
					{ type: "toolCall", id: "b", name: "turn", arguments: { direction: "left" } },
				],
			},
		],
		"2026-12-15T00-00-02-000Z",
		"s3",
	);
	assert.deepEqual(sessionEvidence(batch).longest_repeat, { tool: "turn", times: 2 });
});

test("signals: the turn limit from the result, repeats and error rates from the session", () => {
	const s = (over: object) => ({ tool_results: 0, tool_errors: 0, longest_repeat: null, last_tool: null, ...over });
	assert.deepEqual([REPEATS, MIN_RESULTS], [3, 4]);
	assert.deepEqual(signalsOf(failed(), null), []);
	assert.deepEqual(signalsOf(failed({ turns: 30 }), null), ["at_turn_limit"]);
	assert.deepEqual(signalsOf(failed({ turns: 29 }), null), []);
	assert.deepEqual(signalsOf(failed({ turns: 30, max_turns: 0 }), null), []);
	assert.deepEqual(signalsOf(failed(), s({ longest_repeat: { tool: "turn", times: 3 } })), ["repeated_call"]);
	assert.deepEqual(signalsOf(failed(), s({ longest_repeat: { tool: "turn", times: 2 } })), []);
	assert.deepEqual(signalsOf(failed(), s({ tool_results: 4, tool_errors: 2 })), ["tool_errors"]);
	assert.deepEqual(signalsOf(failed(), s({ tool_results: 5, tool_errors: 2 })), []);
	// Three results are too few to speak of a rate.
	assert.deepEqual(signalsOf(failed(), s({ tool_results: 3, tool_errors: 3 })), []);
	assert.deepEqual(
		signalsOf(failed({ turns: 30 }), s({ tool_results: 4, tool_errors: 4, longest_repeat: { tool: "x", times: 9 } })),
		["at_turn_limit", "repeated_call", "tool_errors"],
	);
});

test("an eval dir's diagnosis: every episode that did not succeed, with its cause, signals and evidence", () => {
	const out = evalDir({
		a_ok: result(),
		b_false: failed({ claimed: "success", summary: "x".repeat(SUMMARY_CHARS + 50), turns: 30 }),
		c_gave_up: failed({ claimed: "failure", summary: "The drawer would not open." }),
		d_env: result({ status: "env_error", claimed: null }),
		e_gave_up: failed({ claimed: "failure", planner_budget_exhausted: null }),
		f_none: { status: "missing" },
	});
	// The episode's session is the last pi wrote in the cell; another .jsonl there is not one.
	session(join(out, "c_gave_up"), [call("open_drawer"), answer("open_drawer")]);
	session(
		join(out, "c_gave_up"),
		[call("open_drawer"), answer("open_drawer", true), call("open_drawer"), answer("open_drawer", true)].concat([
			call("open_drawer"),
			answer("open_drawer", true),
			call("finish", { status: "failure" }),
			answer("finish"),
		]),
		"2026-12-15T00-10-00-000Z",
		"s2",
	);
	writeFileSync(
		join(out, "c_gave_up", "recipe.jsonl"),
		`${JSON.stringify({ type: "message", message: call("x") })}\n`,
	);
	const d = diagnose(out);
	assert.deepEqual([d.episodes, d.not_succeeded], [6, 5]);
	assert.deepEqual(
		d.diagnosed.map((x) => [x.id, x.status, x.cause]),
		[
			["b_false", "failure", "false_success"],
			["c_gave_up", "failure", "declared_failure"],
			["d_env", "env_error", "env_error"],
			["e_gave_up", "failure", "declared_failure"],
			["f_none", "missing", "missing"],
		],
	);
	// Most first, then by name.
	assert.deepEqual(Object.entries(d.causes), [
		["declared_failure", 2],
		["env_error", 1],
		["false_success", 1],
		["missing", 1],
	]);
	assert.deepEqual(d.signals, { at_turn_limit: 1, repeated_call: 1, tool_errors: 1 });
	const [b, c, , , f] = d.diagnosed;
	assert.deepEqual(b.signals, ["at_turn_limit"]);
	assert.equal(b.evidence.summary?.length, SUMMARY_CHARS);
	assert.equal(b.evidence.session, null);
	assert.deepEqual(c.signals, ["repeated_call", "tool_errors"]);
	assert.deepEqual(c.evidence, {
		claimed: "failure",
		env_steps: 100,
		turns: 5,
		max_turns: 30,
		tool_calls: 10,
		budget: null,
		summary: "The drawer would not open.",
		session: {
			tool_results: 4,
			tool_errors: 3,
			longest_repeat: { tool: "open_drawer", times: 3 },
			last_tool: "finish",
		},
	});
	assert.deepEqual(f.evidence, {
		claimed: null,
		env_steps: null,
		turns: null,
		max_turns: null,
		tool_calls: null,
		budget: null,
		summary: null,
		session: null,
	});
	const budget = (v: unknown) =>
		diagnose(evalDir({ x: failed({ planner_budget_exhausted: v }) })).diagnosed[0].evidence.budget;
	assert.deepEqual([budget("tokens"), budget(false), budget(null)], ["tokens", null, null]);
	assert.equal(
		diagnosisText(d),
		[
			"5 of 6 episodes did not succeed",
			"  declared_failure: 2 (c_gave_up, e_gave_up)",
			"  env_error: 1 (d_env)",
			"  false_success: 1 (b_false)",
			"  missing: 1 (f_none)",
			"  signal at_turn_limit: 1",
			"  signal repeated_call: 1",
			"  signal tool_errors: 1",
		].join("\n"),
	);
	const many = diagnose(evalDir(Object.fromEntries([1, 2, 3, 4, 5, 6, 7].map((i) => [`t${i}`, failed()]))));
	assert.match(diagnosisText(many), /no_verdict: 7 \(t1, t2, t3, t4, t5, and 2 more\)/);
	const clean = diagnose(evalDir({ a: result(), b: result({ task: 1 }) }));
	assert.deepEqual([clean.not_succeeded, clean.causes, clean.diagnosed], [0, {}, []]);
	assert.equal(diagnosisText(clean), "0 of 2 episodes did not succeed");
	assert.throws(() => diagnose(join(out, "nowhere")), /no such eval dir/);

	const record = diagnosisRecord(out, d, []);
	assert.equal(artifactError(record), undefined);
	assert.deepEqual(
		[record.kind, record.produced_by.pipeline, record.produced_by.params],
		["diagnosis", "infra/diagnose", { repeats: 3, min_results: 4 }],
	);
});

test("diagnose.mjs prints the record or its text, and with a store keeps it as the eval report's child", () => {
	const out = evalDir({
		libero_spatial_t0_s0: result(),
		libero_spatial_t1_s0: failed({ task: 1, claimed: "failure" }),
	});
	const store = mkdtempSync(join(tmpdir(), "diagnose-store-"));
	const run = (...args: string[]) =>
		spawnSync(process.execPath, [join(SCRIPTS, "diagnose.mjs"), ...args], {
			encoding: "utf8",
			env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "" },
		});
	const printed = run(out);
	assert.equal(printed.status, 0, printed.stderr);
	const record = JSON.parse(printed.stdout);
	assert.equal(artifactError(record), undefined);
	assert.deepEqual([record.kind, record.parents, record.body.causes], ["diagnosis", [], { declared_failure: 1 }]);
	assert.equal(printed.stderr, "");
	const text = run(out, "--text");
	assert.equal(text.stdout, "1 of 2 episodes did not succeed\n  declared_failure: 1 (libero_spatial_t1_s0)\n");

	const stored = run(out, "--suite", "libero", "--store", store);
	assert.equal(stored.status, 0, stored.stderr);
	const [reportLine, diagnosisLine] = stored.stderr.trim().split("\n");
	const reportId = /^stored (eval_report-[0-9a-f]{16}) in /.exec(reportLine)?.[1] as string;
	const kept = JSON.parse(stored.stdout);
	assert.match(diagnosisLine, new RegExp(`^stored ${kept.id} in `));
	assert.deepEqual(kept.parents, [reportId]);
	assert.deepEqual(kept.body, record.body);
	assert.notEqual(kept.id, record.id, "the same body under a parent is another record");
	assert.equal(JSON.parse(readFileSync(recordPath(store, kept.id), "utf8")).id, kept.id);
	assert.equal(readArtifact<{ suite: string }>(store, reportId).body.suite, "libero");
	assert.match(run(out, "--suite", "libero", "--store", store).stderr, /^already stored .*\nalready stored /);

	assert.match(run(out, "--suite", "nope").stderr, /--suite nope: the suites are libero/);
	assert.match(run().stderr, /usage: diagnose.mjs/);
	assert.equal(run().status, 1);
	const none = run(join(out, "nowhere"));
	assert.deepEqual([none.status, none.stdout], [1, ""]);
	assert.match(none.stderr, /^diagnose: .*no such eval dir/);
	// A dir that mixes compositions has no report to hang the diagnosis on: refused with a store, read without one.
	const mixed = evalDir({ a: failed(), b: failed({ model: "other/model" }) });
	assert.equal(run(mixed).status, 0);
	const refused = run(mixed, "--store", store);
	assert.equal(refused.status, 1);
	assert.match(refused.stderr, /mixes compositions/);
});
