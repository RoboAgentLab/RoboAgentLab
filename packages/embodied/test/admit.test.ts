import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import type { SessionEntry } from "@earendil-works/pi-coding-agent";
import {
	admittedError,
	claimedSuccess,
	type Dataset,
	datasetError,
	datasetRecord,
	judgedFailed,
	keptIds,
	resultSuccess,
	STAGES,
	statusSuccess,
} from "../src/infra/admit.ts";
import { artifactError, makeArtifact, readArtifact } from "../src/infra/records.ts";
import { succeeded } from "../src/modes/finetuned/sessions_to_sft.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/admit.mjs", import.meta.url));
const PYTHON = process.env.PYTHON ?? "python3";

type Json = Record<string, unknown>;
interface Case {
	result: Json;
	judged_failed: boolean;
	claimed_success: boolean;
	result_success: boolean;
}
const GOLDEN = JSON.parse(readFileSync(new URL("./fixtures/admit-golden.json", import.meta.url), "utf8")) as {
	stages: string[];
	cases: Case[];
};

test("the outcome rules are the services' (the fixture the Python side writes)", () => {
	assert.deepEqual(GOLDEN.stages, [...STAGES]);
	assert.ok(GOLDEN.cases.length > 400);
	for (const c of GOLDEN.cases) {
		const at = JSON.stringify(c.result);
		assert.equal(judgedFailed(c.result), c.judged_failed, `judged failed: ${at}`);
		assert.equal(claimedSuccess(c.result), c.claimed_success, `claimed success: ${at}`);
		assert.equal(resultSuccess(c.result), c.result_success, `result success: ${at}`);
	}
	assert.equal(claimedSuccess(undefined), false);
	assert.equal(resultSuccess(null), false);
	assert.deepEqual(
		[statusSuccess("success"), statusSuccess("failure"), statusSuccess(undefined)],
		[true, false, false],
	);
});

// sessions_to_sft.ts's rule as it stood before it read the shared one (main 3e91e4b88), verbatim.
function oldJudgedFailed(r: Json): boolean {
	const known = r.success_known !== false && typeof r.success === "boolean";
	if (known ? r.success === false : r.success === undefined && r.terminated === false) return true;
	return typeof r.operator_verdict === "string" && r.operator_verdict !== "success";
}
function oldSucceeded(entries: Json[]): boolean {
	const r = entries
		.flatMap((e) => (e.type === "custom" && e.customType === "robot_result" ? [(e.data ?? {}) as Json] : []))
		.pop();
	return (
		!!r &&
		r.claimed === "success" &&
		!oldJudgedFailed(r) &&
		r.env_error !== true &&
		!r.planner_error &&
		r.planner_unparsed_call !== true
	);
}

test("the session converter keeps the sessions it kept before", () => {
	const entry = (data: unknown): Json => ({ type: "custom", customType: "robot_result", data });
	let kept = 0;
	for (const c of GOLDEN.cases) {
		// The last result entry decides; an entry of another type does not.
		const entries = [
			entry({ claimed: "success" }),
			{ type: "custom", customType: "robot_task", data: {} },
			entry(c.result),
		];
		const now = succeeded(entries as unknown as SessionEntry[]);
		assert.equal(now, oldSucceeded(entries), JSON.stringify(c.result));
		kept += now ? 1 : 0;
	}
	assert.ok(kept > 20 && kept < GOLDEN.cases.length - 20);
	assert.equal(succeeded([]), false);
	assert.equal(succeeded([entry(undefined)] as unknown as SessionEntry[]), oldSucceeded([entry(undefined)]));
});

const BODY = (): Dataset => ({
	source: "sessions",
	stages: [
		{ stage: "validity", provider: "planner_session", params: { any_outcome: false } },
		{ stage: "dedup", provider: "content_digest", params: {} },
	],
	episodes: [
		{ id: "a", digest: "d1", decision: "kept", stage: null, provider: null, reason: null, detail: null },
		{
			id: "b",
			digest: "d2",
			decision: "excluded",
			stage: "outcome",
			provider: "planner_session",
			reason: "failure",
			detail: null,
		},
		{
			id: "c",
			digest: "d1",
			decision: "excluded",
			stage: "dedup",
			provider: "content_digest",
			reason: "duplicate",
			detail: "of a",
		},
	],
	totals: { episodes: 3, kept: 1, excluded: { "dedup/duplicate": 1, "outcome/failure": 1 } },
});

test("the dataset record holds every decision, the providers as its parameters and the parents", () => {
	const parent = makeArtifact("trajectories", { n: 1 }, { pipeline: "infra/collect" });
	const record = datasetRecord(BODY(), { parents: [parent.id], run: "/runs/x" });
	assert.equal(artifactError(record), undefined);
	assert.equal(record.kind, "dataset");
	assert.deepEqual(record.parents, [parent.id]);
	assert.deepEqual(record.produced_by, {
		pipeline: "infra/admit",
		params: { source: "sessions", stages: BODY().stages },
		run: "/runs/x",
	});
	assert.deepEqual(keptIds(record.body), ["a"]);
	assert.equal(admittedError(record), undefined);
	// Other rules over the same episodes are another record.
	const other = BODY();
	other.stages[0].params = { any_outcome: true };
	assert.notEqual(datasetRecord(other).id, datasetRecord(BODY()).id);
	assert.equal(datasetRecord(BODY()).produced_by.run, null);
});

test("decisions that do not hold together are refused", () => {
	const broken: [string, (b: Dataset) => void][] = [
		["source", (b) => Object.assign(b, { source: "videos" })],
		["a stage without", (b) => Object.assign(b.stages[0], { stage: "judge" })],
		["a stage without", (b) => Object.assign(b.stages[0], { provider: "" })],
		["out of order", (b) => b.stages.reverse()],
		["listed twice", (b) => Object.assign(b.episodes[1], { id: "a" })],
		["kept with a reason", (b) => Object.assign(b.episodes[0], { reason: "failure" })],
		["no stage excluded it", (b) => Object.assign(b.episodes[1], { stage: null })],
		["a provider that did not run", (b) => Object.assign(b.episodes[1], { provider: "judge" })],
		["without a reason", (b) => Object.assign(b.episodes[1], { reason: "" })],
		["neither kept nor excluded", (b) => Object.assign(b.episodes[1], { decision: "maybe" })],
		["digest or detail", (b) => Object.assign(b.episodes[0], { digest: 3 })],
		["totals", (b) => Object.assign(b.totals, { kept: 2 })],
		["totals", (b) => Object.assign(b.totals, { episodes: 4 })],
		["totals", (b) => Object.assign(b.totals, { excluded: { "outcome/failure": 2 } })],
		["an episode without an id", (b) => Object.assign(b.episodes[0], { id: "" })],
	];
	for (const [message, change] of broken) {
		const body = BODY();
		change(body);
		assert.match(datasetError(body) ?? "", new RegExp(message), message);
		assert.throws(() => datasetRecord(body), /not an admit step's decisions/);
	}
	assert.equal(datasetError(BODY()), undefined);
	assert.equal(datasetError([]), "not an object");
});

test("a trainer's record is a dataset record of the admit step that keeps an episode", () => {
	const record = datasetRecord(BODY());
	assert.equal(admittedError(record), undefined);
	const elsewhere = makeArtifact("dataset", BODY(), { pipeline: "infra/curate" });
	assert.match(admittedError(elsewhere) ?? "", /written by infra\/curate, not by the admit step/);
	assert.match(
		admittedError(makeArtifact("annotations", BODY(), { pipeline: "infra/admit" })) ?? "",
		/not a dataset record/,
	);
	const none = BODY();
	none.episodes[0] = { ...none.episodes[1], id: "a" };
	none.totals = { episodes: 3, kept: 0, excluded: { "dedup/duplicate": 1, "outcome/failure": 2 } };
	assert.match(admittedError(datasetRecord(none)) ?? "", /keeps no episode/);
	// A record whose body was edited after it was written no longer matches its digest.
	const edited = JSON.parse(JSON.stringify(record));
	edited.body.episodes[1].decision = "kept";
	assert.ok(admittedError(edited));
	assert.ok(admittedError({}));
});

const run = (args: string[], env: Record<string, string> = {}) =>
	spawnSync(process.execPath, ["--experimental-strip-types", SCRIPT, ...args], {
		encoding: "utf8",
		env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "", ...env },
	});
const python = spawnSync(PYTHON, ["-V"]).status === 0;

/** An eval episode's session in `dir/<name>`, with `result` as its robot_result. */
function session(dir: string, name: string, result: Json) {
	mkdirSync(join(dir, name), { recursive: true });
	const lines = [
		{ type: "session", version: 3, id: "0000abcd", cwd: "/" },
		{ type: "custom", customType: "robot_task", data: { robot: "toy", suite: "s", task: "1", seed: name } },
		{ type: "message", message: { role: "user", content: [{ type: "text", text: `Solve ${name}.` }] } },
		{ type: "custom", customType: "robot_result", data: { robot: "toy", ...result } },
	].map((l, i) => ({ id: `e${i}`, parentId: i ? `e${i - 1}` : null, ...l }));
	writeFileSync(
		join(dir, name, "2026-09-26T00-00-00-000Z_0000abcd.jsonl"),
		`${lines.map((l) => JSON.stringify(l)).join("\n")}\n`,
	);
}

test(
	"admit.mjs stores the decisions of the services' job as a dataset record and reads it back",
	{ skip: !python },
	() => {
		const dir = mkdtempSync(join(tmpdir(), "admit-"));
		const runs = join(dir, "runs");
		const store = join(dir, "records");
		session(runs, "ok", { success: true });
		session(runs, "fail", { success: false });
		session(runs, "truth", { success: true, modules: ["obs/gt_poses:sim"] });
		const made = run(["sessions", runs, "--store", store, "--python", PYTHON]);
		assert.equal(made.status, 0, made.stderr);
		const record = JSON.parse(made.stdout);
		assert.equal(artifactError(record), undefined);
		assert.match(made.stderr, /kept 1 of 3 episodes; hygiene\/ground_truth 1; outcome\/failure 1/);
		assert.match(made.stderr, new RegExp(`stored ${record.id} in`));
		assert.deepEqual(readArtifact(store, record.id), record);
		assert.deepEqual(
			record.body.episodes.map((e: Json) => [String(e.id).split("/")[0], e.decision, e.stage, e.reason]),
			[
				["fail", "excluded", "outcome", "failure"],
				["ok", "kept", null, null],
				["truth", "excluded", "hygiene", "ground_truth"],
			],
		);
		assert.equal(record.produced_by.pipeline, "infra/admit");
		assert.equal(record.produced_by.run, runs);
		assert.deepEqual(record.produced_by.params.stages, record.body.stages);

		// The same decision again is the same record; another rule is another one, with the first as its parent.
		const again = run(["sessions", runs, "--store", store]);
		assert.match(again.stderr, new RegExp(`already stored ${record.id}`));
		const wider = run(["sessions", runs, "--include-failures", `--parent=${record.id}`, "--store", store]);
		assert.equal(wider.status, 0, wider.stderr);
		const second = JSON.parse(wider.stdout);
		assert.notEqual(second.id, record.id);
		assert.deepEqual(second.parents, [record.id]);
		assert.equal(second.body.totals.kept, 2);

		// What a trainer asks of a record before it reads the data.
		const file = join(dir, "record.json");
		writeFileSync(file, made.stdout);
		for (const named of [
			["--check", file],
			["--check", record.id, "--store", store],
		]) {
			const checked = run(named);
			assert.equal(checked.status, 0, checked.stderr);
			assert.match(checked.stderr, /an admit step's record, 1 of 3 episodes kept/);
		}
		const viaEnv = run(["--check", record.id], { PI_EMBODIED_DIRS_RECORDS: store });
		assert.equal(viaEnv.status, 0, viaEnv.stderr);
		session(join(dir, "none"), "fail", { success: false });
		const empty = run(["sessions", join(dir, "none")]);
		assert.equal(empty.status, 0, empty.stderr);
		writeFileSync(file, empty.stdout);
		const refused = run(["--check", file]);
		assert.equal(refused.status, 1);
		assert.match(refused.stderr, /keeps no episode/);

		// Refusals: the job's own, this script's, and a record that is not there.
		const nothing = run(["sessions", join(dir, "nowhere")]);
		assert.equal(nothing.status, 1);
		assert.match(nothing.stderr, /no pi session found/);
		assert.match(run([]).stderr, /usage: admit\.mjs/);
		assert.match(run(["sessions", runs, "--out", file]).stderr, /--out is the job's own/);
		assert.match(run(["sessions", runs, "--parent"]).stderr, /--parent needs a value/);
		assert.match(run(["sessions", runs, "--parent", "dataset-0000000000000000", "--store", store]).stderr, /admit: /);
		assert.match(run(["--check", "dataset-0000000000000000"]).stderr, /no record store to look the id up in/);
		assert.match(run(["--check", file, "sessions"]).stderr, /usage: admit\.mjs/);
	},
);
