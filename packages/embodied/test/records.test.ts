import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { buildReport, type Composition, compositionDiff, readResults, reportRecord } from "../src/infra/eval-report.ts";
import { loadSuites, type Suite } from "../src/infra/modules/suites.ts";
import {
	artifactError,
	canonical,
	digestOf,
	listArtifacts,
	makeArtifact,
	readArtifact,
	recordPath,
	storeDir,
	writeArtifact,
} from "../src/infra/records.ts";
import { evalDir, result } from "./helpers/results.ts";

const suite = (id: string) => loadSuites().find((s) => s.id === id) as Suite;
const SCRIPTS = fileURLToPath(new URL("../src/scripts/", import.meta.url));
const tmp = () => mkdtempSync(join(tmpdir(), "records-"));

test("canonical JSON sorts every object's keys and refuses what is not JSON", () => {
	assert.equal(canonical({ b: [{ d: 1, c: 2 }], a: null }), '{"a":null,"b":[{"c":2,"d":1}]}');
	assert.equal(canonical({ b: 1, a: 2 }), canonical({ a: 2, b: 1 }));
	for (const bad of [undefined, Number.NaN, Number.POSITIVE_INFINITY, { a: undefined }, [() => 1]])
		assert.throws(() => canonical(bad), /is not JSON/);
});

test("a record's digest is its body's, its id its body's with its parents, and the store keeps the first of an id", () => {
	const store = tmp();
	const body = { files: { "a.md": "1" } };
	const a = makeArtifact("memory", body, { pipeline: "evo/memory", created: "2026-12-10T00:00:00.000Z" });
	assert.equal(a.digest, createHash("sha256").update('{"files":{"a.md":"1"}}').digest("hex"));
	assert.match(a.id, /^memory-[0-9a-f]{16}$/);
	assert.equal(artifactError(a), undefined);
	assert.deepEqual(writeArtifact(store, a), { record: a, existed: false });
	assert.ok(existsSync(join(store, "memory", `${a.id}.json`)));
	assert.equal(recordPath(store, a.id), join(store, "memory", `${a.id}.json`));
	// The same body again: the same id, and the first record (its time) stays.
	const again = makeArtifact(
		"memory",
		{ files: { "a.md": "1" } },
		{ pipeline: "other", created: "2027-01-01T00:00:00.000Z" },
	);
	assert.equal(again.id, a.id);
	assert.deepEqual(writeArtifact(store, again), { record: a, existed: true });
	// Another parent: the same digest, another record.
	const child = makeArtifact("memory", body, {
		pipeline: "evo/memory",
		parents: [a.id, a.id],
		created: "2026-12-11T00:00:00.000Z",
	});
	assert.deepEqual(child.parents, [a.id]);
	assert.equal(child.digest, a.digest);
	assert.notEqual(child.id, a.id);
	writeArtifact(store, child);
	assert.deepEqual(readArtifact(store, child.id), child);
	assert.deepEqual(
		listArtifacts(store).map((r) => r.id),
		[a.id, child.id],
	);
	assert.deepEqual(listArtifacts(store, "skill"), []);
});

test("a record that does not hold is refused: a missing parent, an edited body, a file under another id, an unknown kind", () => {
	const store = tmp();
	const orphan = makeArtifact("skill", { code: "x" }, { pipeline: "evo/skill", parents: ["memory-0123456789abcdef"] });
	assert.throws(() => writeArtifact(store, orphan), /parent memory-0123456789abcdef is not in/);
	const a = makeArtifact("skill", { code: "x" }, { pipeline: "evo/skill" });
	writeArtifact(store, a);
	const path = recordPath(store, a.id);
	writeFileSync(path, JSON.stringify({ ...a, body: { code: "y" } }));
	assert.throws(() => readArtifact(store, a.id), /digest .* is not its body's/);
	const b = makeArtifact("skill", { code: "z" }, { pipeline: "evo/skill" });
	writeFileSync(path, JSON.stringify(b));
	assert.throws(() => readArtifact(store, a.id), new RegExp(`holds ${b.id}, not ${a.id}`));
	assert.match(String(artifactError({ ...b, kind: "policy" })), /kind "policy" is not one of/);
	assert.match(String(artifactError({ ...b, id: "skill-0000000000000000" })), /id skill-0000000000000000 is not/);
	assert.match(String(artifactError({ ...b, produced_by: { params: {} } })), /needs a pipeline/);
	assert.throws(() => readArtifact(store, "skill-0000000000000000"), /no such record/);
	assert.throws(() => recordPath(store, "notes-0123"), /is not a record id/);
});

test("the store a script uses: --store, else PI_EMBODIED_DIRS_RECORDS; neither is refused", () => {
	const saved = process.env.PI_EMBODIED_DIRS_RECORDS;
	try {
		process.env.PI_EMBODIED_DIRS_RECORDS = "/env/store";
		assert.equal(storeDir("/flag/store"), "/flag/store");
		assert.equal(storeDir(undefined), "/env/store");
		delete process.env.PI_EMBODIED_DIRS_RECORDS;
		assert.throws(() => storeDir(" "), /no record store/);
	} finally {
		if (saved === undefined) delete process.env.PI_EMBODIED_DIRS_RECORDS;
		else process.env.PI_EMBODIED_DIRS_RECORDS = saved;
	}
});

test("an eval dir's report: verdicts, totals, the composition without the cell's flags, and the suite's splits and score", () => {
	const out = evalDir({
		libero_spatial_t0_s0: result(),
		libero_spatial_t1_s0: result({ task: 1, status: "failure", terminated: false, claimed: "success" }),
		libero_object_t0_s0: result({ suite: "libero_object", cost_usd: 0.02, planner_tokens: { input: 10, output: 1 } }),
		libero_object_t1_s0: result({
			suite: "libero_object",
			status: "failure",
			claimed: null,
			context_version: { git_commit: "def456", git_dirty: true, templates: { "closed-loop.md": "d89" } },
		}),
		libero_object_t2_s0: result({ suite: "libero_object", status: "env_error", env_steps: null }),
	});
	const r = buildReport(out, suite("libero"));
	assert.equal(r.suite, "libero");
	assert.deepEqual(r.composition, {
		robot: "libero",
		model: "selfhost/qwen3.5-4b",
		thinking: "low",
		planner: "model",
		params: { "max-turns": "30", "keep-images": "1" },
		modules: ["act/tools", "env/libero", "mem/history"],
		aux_models: { vdm: null, verify: null, attach: null },
		code_api: null,
		prompts: { "closed-loop.md": "d89" },
		memory: null,
		skills: null,
		// Another robot's results name no profile file (the ROS 2 bridge's profile_sha256).
		profile: null,
		limits: null,
		demos: null,
		// A result row names no kwarg's file.
		assets: {},
		// No result here ran with --preferences or --harness.
		preferences: null,
		harness: null,
		code: ["abc123", "def456+dirty"],
	});
	// A report stored before `assets` existed lacks the field: it ran with no kwarg file, and compares so.
	const { assets: _, ...rest } = r.composition;
	const before = rest as unknown as Composition;
	assert.deepEqual(compositionDiff(before, r.composition), {});
	assert.deepEqual(compositionDiff(r.composition, before), {});
	const withFile = { ...r.composition, assets: { scene: "a".repeat(64) } };
	assert.deepEqual(compositionDiff(before, withFile), { assets: ["scene"] });
	assert.deepEqual(compositionDiff(withFile, r.composition), { assets: ["scene"] });
	assert.deepEqual(
		compositionDiff(withFile, { ...withFile, assets: { scene: "b".repeat(64), robot: "c".repeat(64) } }),
		{
			assets: ["robot", "scene"],
		},
	);
	assert.deepEqual(compositionDiff(withFile, { ...withFile }), {});
	// A report stored before `preferences` existed lacks the field too: its runs read no user's preferences, and it
	// compares as one that says so (null), not with one whose runs read some.
	const { preferences: __, ...older } = r.composition;
	const unaware = older as unknown as Composition;
	assert.deepEqual(compositionDiff(unaware, r.composition), {});
	assert.deepEqual(compositionDiff(r.composition, unaware), {});
	const read = { ...r.composition, preferences: "p0" };
	assert.deepEqual(compositionDiff(unaware, read), { preferences: ['null -> "p0"'] });
	assert.deepEqual(compositionDiff(read, { ...read, preferences: "p1" }), { preferences: ['"p0" -> "p1"'] });
	assert.deepEqual(compositionDiff(read, { ...read }), {});
	// `harness` is read the same way, and the path --harness names is not among the flags: the same folder elsewhere
	// compares equal, and a result written before the flag existed as one that ran without it.
	const { harness: ___, ...oldest } = r.composition;
	assert.deepEqual(compositionDiff(oldest as unknown as Composition, r.composition), {});
	const ran = (path: string | undefined, digest?: string) => {
		const { params, context_version } = result() as Record<string, Record<string, unknown>>;
		const row = result({
			params: path === undefined ? params : { ...params, harness: path },
			context_version: digest === undefined ? context_version : { ...context_version, harness_digest: digest },
		});
		return buildReport(evalDir({ libero_spatial_t0_s0: row }), suite("libero")).composition;
	};
	assert.deepEqual(compositionDiff(ran(undefined), ran("")), {});
	assert.deepEqual([ran("/a", "h0").harness, ran("/a", "h0").params], ["h0", ran(undefined).params]);
	assert.deepEqual(compositionDiff(ran("/a", "h0"), ran("/b", "h0")), {});
	assert.deepEqual(compositionDiff(ran("/a", "h0"), ran("/a", "h1")), { harness: ['"h0" -> "h1"'] });
	assert.deepEqual(compositionDiff(ran(undefined), ran("/a", "h0")), { harness: ['null -> "h0"'] });
	// A kwarg may bear a name every object inherits: a side without it has no such file, not Object's own member.
	for (const name of ["constructor", "toString", "__proto__"]) {
		const named: Composition = { ...r.composition, assets: JSON.parse(`{"${name}": "${"a".repeat(64)}"}`) };
		assert.deepEqual(compositionDiff(named, r.composition), { assets: [name] });
		assert.deepEqual(compositionDiff(before, named), { assets: [name] });
		assert.deepEqual(compositionDiff(named, { ...named }), {});
	}
	assert.deepEqual(
		r.episodes.map((e) => [e.id, e.split, e.status, e.success]),
		[
			["libero_object_t0_s0", "libero_object", "success", true],
			["libero_object_t1_s0", "libero_object", "failure", false],
			["libero_object_t2_s0", "libero_object", "env_error", null],
			["libero_spatial_t0_s0", "libero_spatial", "success", true],
			["libero_spatial_t1_s0", "libero_spatial", "failure", false],
		],
	);
	assert.deepEqual(r.totals, {
		episodes: 5,
		scored: 4,
		successes: 2,
		rate: 0.5,
		claimed_but_failed: 1,
		invalid: { env_error: 1 },
		cost_usd: 0.06,
		tokens: { input: 4010, output: 401 },
		tool_calls: 50,
		env_steps: 400,
	});
	assert.deepEqual(r.splits, {
		libero_object: { episodes: 2, successes: 1, rate: 0.5 },
		libero_spatial: { episodes: 2, successes: 1, rate: 0.5 },
	});
	assert.equal(r.score, 0.5);
	assert.deepEqual(r.unassigned, []);
	// Without a suite: no splits, no score, the scored episodes' rate.
	const bare = buildReport(out);
	assert.deepEqual(
		[bare.suite, bare.score, bare.splits, bare.episodes[0].split, bare.totals.rate],
		[null, null, {}, null, 0.5],
	);
});

test("a report refuses an eval dir that mixes compositions, or ran another robot than the suite's", () => {
	const mixes = (over: Record<string, unknown>, what: RegExp) => {
		const out = evalDir({ a_t0_s0: result(), a_t1_s0: result({ task: 1, ...over }) });
		assert.throws(() => buildReport(out), what);
	};
	mixes(
		{ params: { ...(result().params as object), "max-turns": "40" } },
		/a_t1_s0 differs from a_t0_s0 in params \(max-turns\)/,
	);
	mixes({ modules: ["env/libero", "act/tools", "mem/history", "exec/vla"] }, /in modules \(\+exec\/vla\)/);
	mixes({ model: "selfhost/other" }, /in model/);
	mixes({ aux_models: { vdm: "x", verify: null, attach: null } }, /in aux_models \(vdm\)/);
	mixes(
		{ context_version: { git_commit: "abc123", templates: { "closed-loop.md": "e00" } } },
		/in prompts \(closed-loop.md\)/,
	);
	// The libraries read, by digest: another memory library, another program library.
	const cv = (more: Record<string, unknown>) => ({ ...(result().context_version as object), ...more });
	mixes({ context_version: cv({ memory_digest: "m1" }) }, /in memory/);
	mixes({ context_version: cv({ flash_plans_digest: "p1" }) }, /in skills/);
	const libs = buildReport(
		evalDir({ a: result({ context_version: cv({ memory_digest: "m1", flash_plans_digest: "p1" }) }) }),
	).composition;
	assert.deepEqual([libs.memory, libs.skills], ["m1", "p1"]);
	// The limits file the env server held the actions to, by digest: the same --gym-limits path may hold another file.
	const held = (sha256: string) => ({ limits: { mode: "refuse", sha256, clamped: 0, refused: 1 } });
	mixes(held("1".repeat(64)), /a_t1_s0 differs from a_t0_s0 in limits/);
	const both = evalDir({ a: result(held("2".repeat(64))), b: result({ task: 1, ...held("2".repeat(64)) }) });
	assert.equal(buildReport(both).composition.limits, "2".repeat(64));
	// The in-context examples, by the digest of their demos file: another file, or one against none.
	mixes({ context_version: cv({ demos_digest: "x1" }) }, /a_t1_s0 differs from a_t0_s0 in demos \(null -> "x1"\)/);
	const examples = (digest: string) => result({ context_version: cv({ demos_digest: digest }) });
	assert.throws(
		() => buildReport(evalDir({ a_t0_s0: examples("x1"), a_t1_s0: { ...examples("x2"), task: 1 } })),
		/in demos \("x1" -> "x2"\)/,
	);
	assert.equal(buildReport(evalDir({ a: examples("x1"), b: examples("x1") })).composition.demos, "x1");
	// An exploring run merges what it learnt between cells: its report names no memory library.
	const explore = (digest: string) =>
		result({
			params: { ...(result().params as object), explore: true },
			context_version: cv({ memory_digest: digest }),
		});
	assert.equal(buildReport(evalDir({ a: explore("m1"), b: explore("m2") })).composition.memory, null);
	// The cell's own flags and the deployment differ by design.
	const out = evalDir({
		a: result(),
		b: result({ params: { ...(result().params as object), task: "7", deployment: "other" } }),
	});
	assert.equal(buildReport(out).totals.episodes, 2);
	assert.throws(
		() => buildReport(evalDir({ a: result({ robot: "robocasa" }) }), suite("libero")),
		/ran robocasa, but the suite libero is libero's/,
	);
	// A cell the run left no row in (the robot refused to start): an invalid episode, outside the composition.
	const rowless = { status: "env_error", exit_code: 1, model: "selfhost/qwen3.5-4b", thinking: "low", max_turns: 30 };
	const some = buildReport(evalDir({ a: result(), b: rowless }), suite("libero"));
	assert.deepEqual([some.composition.robot, some.totals.invalid, some.totals.scored], ["libero", { env_error: 1 }, 1]);
	const none = buildReport(evalDir({ a: rowless, b: { ...rowless, exit_code: 2 } }), suite("libero"));
	assert.deepEqual([none.composition.robot, none.totals.invalid, none.totals.rate], ["", { env_error: 2 }, null]);
});

test("cells nested a level deeper are found, an episode's split comes from its suite or split field, and unclaimed episodes are unassigned", () => {
	const rc = evalDir({
		"atomic/PickPlace_s0": result({ robot: "robocasa", suite: undefined, evaluation_split: "atomic" }),
		"composite_seen/Make_s0": result({
			robot: "robocasa",
			suite: undefined,
			split: "composite_seen",
			status: "failure",
		}),
		"composite_seen/Make_s0/session": { not: "a cell" },
	});
	assert.deepEqual(
		readResults(rc).map((c) => c.id),
		["atomic/PickPlace_s0", "composite_seen/Make_s0"],
	);
	const r = buildReport(rc, suite("robocasa"));
	assert.deepEqual(
		r.episodes.map((e) => e.split),
		["atomic", "composite_seen"],
	);
	assert.equal(r.score, 0.5);
	const lost = buildReport(evalDir({ a: result(), b: result({ suite: "libero_unknown" }) }), suite("libero"));
	assert.deepEqual([lost.unassigned, lost.score, lost.totals.rate], [["b"], 1, 1]);
	// A suite scored by groups: the mean of the groups' rates.
	const dojo = evalDir({
		a: result({ robot: "robodojo", suite: undefined, split: "gen_standard", status: "failure" }),
		b: result({ robot: "robodojo", suite: undefined, split: "gen_random" }),
		c: result({ robot: "robodojo", suite: undefined, split: "gen_random" }),
		d: result({ robot: "robodojo", suite: undefined, split: "gen_standard" }),
		e: result({ robot: "robodojo", suite: undefined, split: "precision", status: "failure" }),
	});
	assert.equal(buildReport(dojo, suite("robodojo")).score, (3 / 4 + 0) / 2);
	// A suite of one split takes every episode.
	const rt = buildReport(
		evalDir({ a: result({ robot: "robotwin", suite: undefined, task_config: "x" }) }),
		suite("robotwin"),
	);
	assert.deepEqual([rt.episodes[0].split, rt.score], ["demo_randomized", 1]);
	assert.throws(() => readResults(tmp()), /no result.json in any cell/);
	const broken = evalDir({ a: result() });
	writeFileSync(join(broken, "a", "result.json"), "{");
	assert.throws(() => readResults(broken), /a\/result.json: /);
});

test("compositionDiff names what differs inside each field", () => {
	const base = buildReport(evalDir({ a: result() })).composition;
	const other: Composition = {
		...base,
		model: "selfhost/other",
		modules: ["env/libero", "mem/history", "exec/vla"],
		params: { ...(base.params as object), "keep-images": "2" },
		code: ["fff"],
	};
	assert.deepEqual(compositionDiff(base, other), {
		model: ['"selfhost/qwen3.5-4b" -> "selfhost/other"'],
		params: ["keep-images"],
		modules: ["-act/tools", "+exec/vla"],
		code: ["-abc123", "+fff"],
	});
	assert.deepEqual(compositionDiff(base, other, ["robot", "thinking"]), {});
});

test("eval-report.mjs prints the record, stores it once with --store, and refuses an unknown suite or a parent not stored", () => {
	const out = evalDir({
		libero_spatial_t0_s0: result(),
		libero_spatial_t1_s0: result({ task: 1, status: "failure" }),
	});
	const store = tmp();
	const run = (...args: string[]) =>
		spawnSync(process.execPath, [join(SCRIPTS, "eval-report.mjs"), ...args], {
			encoding: "utf8",
			env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "" },
		});
	const printed = run(out, "--suite", "libero");
	assert.equal(printed.status, 0, printed.stderr);
	const record = JSON.parse(printed.stdout);
	assert.equal(artifactError(record), undefined);
	assert.deepEqual(
		[record.kind, record.produced_by.pipeline, record.body.score, record.parents],
		["eval_report", "infra/eval", 0.5, []],
	);
	assert.equal(existsSync(join(store, "eval_report")), false);
	const stored = run(out, "--suite", "libero", "--store", store);
	assert.equal(stored.status, 0, stored.stderr);
	assert.match(stored.stderr, new RegExp(`^stored ${record.id} in `));
	assert.equal(JSON.parse(readFileSync(recordPath(store, record.id), "utf8")).id, record.id);
	assert.match(run(out, "--suite", "libero", "--store", store).stderr, /^already stored /);
	const m = makeArtifact("memory", { files: {} }, { pipeline: "evo/memory" });
	const missing = run(out, "--store", store, "--parent", m.id);
	assert.equal(missing.status, 1);
	assert.match(missing.stderr, new RegExp(`parent ${m.id} is not in`));
	writeArtifact(store, m);
	const linked = run(out, "--store", store, "--parent", m.id);
	assert.equal(linked.status, 0, linked.stderr);
	assert.deepEqual(JSON.parse(linked.stdout).parents, [m.id]);
	assert.match(run(out, "--suite", "nope").stderr, /--suite nope: the suites are libero, libero-pro/);
	assert.match(run().stderr, /usage: eval-report.mjs/);
	assert.equal(digestOf(record.body), record.digest);
	assert.deepEqual(reportRecord(out, record.body).body, record.body);
});
