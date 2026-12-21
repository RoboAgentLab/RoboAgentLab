import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, readdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { buildReport, type Composition, type EvalReport, reportRecord } from "../src/infra/eval-report.ts";
import {
	current,
	decide,
	judge,
	listRevisions,
	markUsed,
	type Proposal,
	propose,
	readRevision,
} from "../src/infra/gate.ts";
import { loadSuites, type Suite } from "../src/infra/modules/suites.ts";
import { type Kind, kindOfId, makeArtifact, readArtifact, writeArtifact } from "../src/infra/records.ts";
import { evalDir, result } from "./helpers/results.ts";

const SUITES = loadSuites();
const suite = (id: string) => SUITES.find((s) => s.id === id) as Suite;
const SUITE_IDS = SUITES.map((s) => s.id);
const GATE = fileURLToPath(new URL("../src/scripts/gate.mjs", import.meta.url));
const T = (n: number) => `2026-12-10T00:00:${String(n).padStart(2, "0")}.000Z`;

/** A store with records of `kind` named by their bodies' `n`. */
function store(kind: Kind = "memory", n = 3) {
	const dir = mkdtempSync(join(tmpdir(), "gate-"));
	const ids = Array.from({ length: n }, (_, i) => {
		const a = makeArtifact(kind, { n: i }, { pipeline: `evo/${kind}`, created: T(i) });
		writeArtifact(dir, a);
		return a.id;
	});
	return { dir, ids };
}

/** The context record of a run that read the library of record `id` (a memory or skill record), else the default one. */
function ranWith(dir: string, id: string | undefined) {
	const kind = id ? kindOfId(id) : undefined;
	const field = kind === "memory" ? "memory_digest" : kind === "skill" ? "flash_plans_digest" : undefined;
	const cv = result().context_version as Record<string, unknown>;
	return field ? { ...cv, [field]: readArtifact(dir, id as string).digest } : cv;
}

/**
 * An eval_report of `outcomes` (one LIBERO episode each, true = success) evaluating `of`, stored; its runs read the
 * library of the first of `of` that is a library record (unless `over` names their context record).
 */
function report(
	dir: string,
	of: string[],
	outcomes: (boolean | "env_error")[],
	o: { suite?: string | null; over?: Record<string, unknown>; ids?: string[] } = {},
) {
	const cv = ranWith(
		dir,
		of.find((id) => ["memory", "skill"].includes(kindOfId(id) ?? "")),
	);
	const out = evalDir(
		Object.fromEntries(
			outcomes.map((s, i) => [
				o.ids?.[i] ?? `libero_spatial_t${i}_s0`,
				result({
					task: i,
					status: s === "env_error" ? s : s ? "success" : "failure",
					context_version: cv,
					...o.over,
				}),
			]),
		),
	);
	const name = o.suite === undefined ? "libero" : o.suite;
	const a = reportRecord(out, buildReport(out, name ? suite(name) : undefined), of);
	writeArtifact(dir, a);
	return a.id;
}

const proposal = (candidate: string, gate: Proposal["gate"], more: Partial<Proposal> = {}): Proposal => ({
	kind: "memory",
	candidate,
	gate,
	...more,
});

test("a proposal names a candidate of its kind that is stored, and a gate with what its type needs", () => {
	const { dir, ids } = store();
	const [m0, m1] = ids;
	const refused = (p: Proposal, why: RegExp) => assert.throws(() => propose(dir, p, { suites: SUITE_IDS }), why);
	refused({ ...proposal(m1, { type: "none" }), kind: "policy" }, /kind policy is not one of memory, skill/);
	refused(
		proposal(m1, { type: "none" }, { kind: "skill" }),
		/is not a record of skill, which a skill revision changes/,
	);
	refused(proposal("memory-0123456789abcdef", { type: "none" }), /the candidate memory-0123456789abcdef is not in/);
	refused(proposal(m1, { type: "none" }, { parent: m1 }), /the candidate is its own parent/);
	refused(
		proposal(m1, { type: "parent_vs_candidate", suite: "libero", episodes: 2, threshold: 0 }),
		/needs the parent/,
	);
	refused(proposal(m1, { type: "held_out", episodes: 2, threshold: 0.5 }), /a held_out gate needs its suite/);
	refused(
		proposal(m1, { type: "held_out", episodes: 2, threshold: 0.5, suite: null }),
		/a held_out gate needs its suite/,
	);
	refused(proposal(m1, { type: "train_success", suite: "libero", threshold: 0.5 }), /needs episodes/);
	refused(
		proposal(m1, { type: "train_success", suite: "libero", episodes: 2, threshold: 1.5 }),
		/threshold from 0 to 1/,
	);
	refused(
		proposal(m1, { type: "train_success", suite: "libero", episodes: 2, threshold: -0.1 }),
		/threshold from 0 to 1/,
	);
	refused(
		proposal(m1, { type: "parent_vs_candidate", suite: "libero", episodes: 2, threshold: -1.1 }, { parent: m0 }),
		/threshold from -1 to 1/,
	);
	refused(
		proposal(m1, { type: "train_success", suite: "libero", episodes: 1.5, threshold: 0.5 }),
		/needs episodes, a whole number/,
	);
	refused(proposal(m1, { type: "held_out", suite: "nope", episodes: 2, threshold: 0.5 }), /suite nope is not one of/);
	refused(proposal(m1, { type: "none", suite: "libero" }), /a none gate takes no suite/);
	refused(proposal(m1, { type: "human", threshold: 1 }), /a human gate takes no threshold/);
	refused(proposal(m1, { type: "majority" }), /gate majority is not one of none, train_success/);
	refused(
		proposal(m1, {
			type: "train_success",
			suite: "libero",
			episodes: 2,
			threshold: 0.5,
			regressions_suite: "libero-pro",
		}),
		/regressions_suite compares the candidate with its parent/,
	);
	refused(
		proposal(m1, { type: "none" }, { allowed_diff: ["weather"] }),
		/allowed_diff weather: the composition fields are/,
	);
	const p = proposal(
		m1,
		{ type: "parent_vs_candidate", suite: "libero", episodes: 2, threshold: 0 },
		{ parent: m0, feedback: ["b", "a", "b"] },
	);
	const r = propose(dir, p, { suites: SUITE_IDS, now: T(9) });
	assert.match(r.id, /^revision-[0-9a-f]{16}$/);
	assert.deepEqual(
		[r.kind, r.parent, r.candidate, r.feedback, r.decision, r.evidence, r.used_by, r.created],
		["memory", m0, m1, ["a", "b"], "pending", [], [], T(9)],
	);
	assert.deepEqual(r.gate, {
		type: "parent_vs_candidate",
		suite: "libero",
		episodes: 2,
		threshold: 0,
		regressions_suite: null,
	});
	// The same proposal again is the same revision.
	assert.deepEqual(propose(dir, p, { now: T(10) }), r);
	assert.deepEqual(readdirSync(join(dir, "revisions")), [`${r.id}.json`]);
});

test("a none gate accepts without evidence, and a decision is final", () => {
	const { dir, ids } = store();
	const r = propose(dir, proposal(ids[1], { type: "none" }, { parent: ids[0] }));
	const d = decide(dir, r.id, [], { now: T(5) });
	assert.deepEqual(
		[d.decision, d.decided_by, d.decided, d.evidence, d.reason],
		["accepted", "gate", T(5), [], "gate none: accepted without evaluation"],
	);
	assert.deepEqual(readRevision(dir, r.id), d);
	assert.throws(() => decide(dir, r.id, []), /was accepted already/);
});

test("train_success and held_out: the candidate's rate on the gate's suite against the threshold", () => {
	const { dir, ids } = store();
	const [, m1] = ids;
	const rep = report(dir, [m1], [true, true, true, false]);
	const gate = (threshold: number, type = "train_success") =>
		propose(dir, proposal(m1, { type, suite: "libero", episodes: 4, threshold }));
	const yes = decide(dir, gate(0.75).id, [rep]);
	assert.deepEqual([yes.decision, yes.evidence], ["accepted", [rep]]);
	assert.equal(yes.reason, "libero (train_success): candidate 75.0%, at least the threshold 75.0%");
	const no = decide(dir, gate(0.8, "held_out").id, [rep]);
	assert.equal(no.decision, "rejected");
	assert.equal(no.reason, "libero (held_out): candidate 75.0%, below the threshold 80.0%");
	// train_success without a suite: the report of the candidate's own episodes, run without one.
	const own = report(dir, [m1], [true], { suite: null });
	const r = propose(dir, proposal(m1, { type: "train_success", episodes: 1, threshold: 1 }));
	assert.throws(() => decide(dir, r.id, [rep]), /no report of the candidate .* without a suite/);
	assert.equal(decide(dir, r.id, [own, rep]).decision, "accepted");
});

test("evidence that cannot decide leaves the revision pending and says why", () => {
	const { dir, ids } = store();
	const [m0, m1, m2] = ids;
	const r = propose(
		dir,
		proposal(m1, { type: "train_success", suite: "libero", episodes: 3, threshold: 0.5 }, { parent: m0 }),
	);
	const pending = () => assert.equal(readRevision(dir, r.id).decision, "pending");
	assert.throws(() => decide(dir, r.id, [m1]), /evidence memory-.* is not an eval_report record/);
	assert.throws(
		() => decide(dir, r.id, [report(dir, [m2], [true, true, true])]),
		/evaluated neither the parent nor the candidate/,
	);
	assert.throws(
		() => decide(dir, r.id, [report(dir, [m0, m1], [true, true, true])]),
		/evaluated both the parent and the candidate/,
	);
	assert.throws(() => decide(dir, r.id, [report(dir, [m1], [true, true])]), /scored 2 episodes; the gate needs 3/);
	assert.throws(
		() => decide(dir, r.id, [report(dir, [m1], [true, true, true, "env_error"])]),
		/has invalid episodes \(env_error 1\): rerun them first/,
	);
	const a = report(dir, [m1], [true, true, true]);
	const b = report(dir, [m1], [true, true, false]);
	assert.throws(() => decide(dir, r.id, [a, b]), /more than one report of the candidate/);
	assert.throws(
		() => decide(dir, r.id, [report(dir, [m1], [true, true, true], { suite: null })]),
		/no report of the candidate .* on libero/,
	);
	pending();
	// A leftover lock of another gate command refuses, and changes nothing.
	writeFileSync(join(dir, "revisions", `${r.id}.json.lock`), "1\n");
	assert.throws(() => decide(dir, r.id, [a]), /another gate command holds/);
	pending();
});

test("parent_vs_candidate: the same episodes under the same composition but for what the kind changes, by the margin", () => {
	const { dir, ids } = store();
	const [m0, m1] = ids;
	const parent = report(dir, [m0], [true, false, false, true]);
	const cand = report(dir, [m1], [true, true, false, true]);
	const gate = (threshold: number, more: Partial<Proposal> = {}) =>
		propose(
			dir,
			proposal(
				m1,
				{ type: "parent_vs_candidate", suite: "libero", episodes: 4, threshold },
				{ parent: m0, ...more },
			),
		);
	const yes = decide(dir, gate(0).id, [parent, cand]);
	assert.deepEqual([yes.decision, [...yes.evidence].sort()], ["accepted", [parent, cand].sort()]);
	assert.equal(yes.reason, "libero: candidate 75.0% vs parent 50.0%, at least the margin +0.0%");
	const no = decide(dir, gate(0.5).id, [parent, cand]);
	assert.equal(no.decision, "rejected");
	assert.equal(no.reason, "libero: candidate 75.0% vs parent 50.0%, less than the margin +50.0%");
	// Other episodes: no comparison.
	const elsewhere = report(dir, [m1], [true, true, true, true], { ids: ["a", "b", "c", "d"] });
	assert.throws(() => decide(dir, gate(-0.1).id, [parent, elsewhere]), /ran different episodes/);
	// Another composition: refused, unless the revision allows that field.
	const longer = report(dir, [m1], [true, true, true, true], {
		over: { params: { ...(result().params as object), "max-turns": "60" } },
	});
	assert.throws(
		() => decide(dir, gate(-0.2).id, [parent, longer]),
		/ran under different compositions: params \(max-turns\); a memory revision may differ in memory/,
	);
	assert.equal(decide(dir, gate(-0.2, { allowed_diff: ["params"] }).id, [parent, longer]).decision, "accepted");
	// The limits file the actions were held to, by digest, is no memory revision's.
	const held = report(dir, [m1], [true, true, true, true], {
		over: { limits: { mode: "refuse", sha256: "1".repeat(64), clamped: 0, refused: 0 } },
	});
	assert.throws(
		() => decide(dir, gate(-0.25).id, [parent, held]),
		/ran under different compositions: limits \(null -> "1{64}"\); a memory revision may differ in memory/,
	);
	// Without a suite: reports of episodes run without one, the same episodes on both sides.
	const bare = (of: string, ok: boolean[]) =>
		report(dir, [of], ok, {
			suite: null,
			ids: ok.map((_, i) => `PickCube-v1_s${i}`),
			over: { robot: "maniskill", suite: undefined },
		});
	const nb = propose(dir, proposal(m1, { type: "parent_vs_candidate", episodes: 2, threshold: 0 }, { parent: m0 }));
	assert.throws(() => decide(dir, nb.id, [parent, cand]), /no report of the candidate .* without a suite/);
	const nd = decide(dir, nb.id, [bare(m0, [false, true]), bare(m1, [true, true])]);
	assert.deepEqual(
		[nd.decision, nd.reason],
		["accepted", "without a suite: candidate 100.0% vs parent 50.0%, at least the margin +0.0%"],
	);
	// Another code version is a difference too.
	const later = report(dir, [m1], [true, true, true, true], {
		over: { context_version: { ...ranWith(dir, m1), git_commit: "fff" } },
	});
	assert.throws(() => decide(dir, gate(-0.3).id, [parent, later]), /code \(-abc123, \+fff\)/);
});

test("a weights revision may change the model; a harness revision the code, flags, modules, prompts and limits file", () => {
	const w = store("checkpoint", 2);
	const parent = report(w.dir, [w.ids[0]], [false, true]);
	const cand = report(w.dir, [w.ids[1]], [true, true], { over: { model: "finetuned/ckpt-2" } });
	const r = propose(w.dir, {
		kind: "weights",
		parent: w.ids[0],
		candidate: w.ids[1],
		gate: { type: "parent_vs_candidate", suite: "libero", episodes: 2, threshold: 0.5 },
	});
	assert.equal(decide(w.dir, r.id, [parent, cand]).decision, "accepted");
	const h = store("harness", 2);
	const hp = report(h.dir, [h.ids[0]], [false, true]);
	const hc = report(h.dir, [h.ids[1]], [true, true], {
		over: {
			modules: ["act/tools", "env/libero", "mem/history", "loop/critic"],
			context_version: { git_commit: "fff", templates: { "critic.md": "1" } },
		},
	});
	const hr = propose(h.dir, {
		kind: "harness",
		parent: h.ids[0],
		candidate: h.ids[1],
		gate: { type: "parent_vs_candidate", suite: "libero", episodes: 2, threshold: 0 },
	});
	assert.equal(decide(h.dir, hr.id, [hp, hc]).decision, "accepted");
	// The limits file the actions were held to is the harness's too (another digest at the same --gym-limits path).
	const limits = (sha256: string) => ({ limits: { mode: "refuse", sha256, clamped: 0, refused: 0 } });
	const hlp = report(h.dir, [h.ids[0]], [false, true], { over: limits("1".repeat(64)) });
	const hlc = report(h.dir, [h.ids[1]], [true, true], { over: limits("2".repeat(64)) });
	const hl = propose(h.dir, {
		kind: "harness",
		parent: h.ids[0],
		candidate: h.ids[1],
		gate: { type: "parent_vs_candidate", suite: "libero", episodes: 2, threshold: -0.5 },
	});
	assert.equal(decide(h.dir, hl.id, [hlp, hlc]).decision, "accepted");
	// ... but not the model.
	const hm = report(h.dir, [h.ids[1]], [true, true], { over: { model: "selfhost/other" } });
	const hr2 = propose(h.dir, {
		kind: "harness",
		parent: h.ids[0],
		candidate: h.ids[1],
		gate: { type: "parent_vs_candidate", suite: "libero", episodes: 2, threshold: -1 },
	});
	assert.throws(() => decide(h.dir, hr2.id, [hp, hm]), /different compositions: model/);
});

test("a harness revision may change the in-context examples (demos); another kind only when it names the field", () => {
	const gate = { type: "parent_vs_candidate", suite: "libero", episodes: 2, threshold: 0 };
	const h = store("harness", 2);
	const examples = (dir: string, of: string | undefined, digest: string) => ({
		context_version: { ...ranWith(dir, of), demos_digest: digest },
	});
	const hr = propose(h.dir, { kind: "harness", parent: h.ids[0], candidate: h.ids[1], gate });
	const hp = report(h.dir, [h.ids[0]], [false, true], { over: examples(h.dir, undefined, "d0") });
	const hc = report(h.dir, [h.ids[1]], [true, true], { over: examples(h.dir, undefined, "d1") });
	assert.equal(decide(h.dir, hr.id, [hp, hc]).decision, "accepted");
	// A memory revision's parent and candidate read the same examples, unless the revision allows them to differ.
	const { dir, ids } = store();
	const [m0, m1] = ids;
	const parent = report(dir, [m0], [false, true], { over: examples(dir, m0, "d0") });
	const cand = report(dir, [m1], [true, true], { over: examples(dir, m1, "d1") });
	const memory = (more: Partial<Proposal> = {}) => propose(dir, proposal(m1, gate, { parent: m0, ...more }));
	assert.throws(
		() => decide(dir, memory().id, [parent, cand]),
		/ran under different compositions: demos \("d0" -> "d1"\); a memory revision may differ in memory, preferences$/,
	);
	assert.equal(decide(dir, memory({ allowed_diff: ["demos"] }).id, [parent, cand]).decision, "accepted");
	// A report stored before `demos` existed: no `demos` in its composition, and its runs' params lack the
	// `demos-file` flag that every later result records. It does not compose with a later report.
	const flags = { ...(result().params as Record<string, unknown>), demos: "0", "demos-dir": "" };
	const out = evalDir({
		libero_spatial_t0_s0: result({ task: 0, status: "failure", params: flags, context_version: ranWith(dir, m0) }),
		libero_spatial_t1_s0: result({ task: 1, params: flags, context_version: ranWith(dir, m0) }),
	});
	const body = buildReport(out, suite("libero"));
	delete (body.composition as Partial<Composition>).demos;
	const before = reportRecord(out, body, [m0]);
	writeArtifact(dir, before);
	assert.equal("demos" in readArtifact<EvalReport>(dir, before.id).body.composition, false);
	const now = report(dir, [m1], [true, true], { over: { params: { ...flags, "demos-file": "" } } });
	assert.throws(
		() => decide(dir, memory({ gate: { ...gate, threshold: 0.5 } }).id, [before.id, now]),
		/ran under different compositions: params \(demos-file\); a memory revision may differ in memory, preferences$/,
	);
});

test("a memory revision may change the user's preferences the runs read; another kind only when it names the field", () => {
	const gate = { type: "parent_vs_candidate", suite: "libero", episodes: 2, threshold: 0 };
	// What a --preferences run records: the user among the flags, and the digest of what the start read.
	const read = (dir: string, of: string | undefined, digest: string) => ({
		params: { ...(result().params as object), preferences: "alice" },
		context_version: { ...ranWith(dir, of), preferences_digest: digest },
	});
	const { dir, ids } = store();
	const [m0, m1] = ids;
	const parent = report(dir, [m0], [false, true], { over: read(dir, m0, "p0") });
	const cand = report(dir, [m1], [true, true], { over: read(dir, m1, "p1") });
	assert.deepEqual(
		[parent, cand].map((id) => readArtifact<EvalReport>(dir, id).body.composition.preferences),
		["p0", "p1"],
	);
	const memory = propose(dir, proposal(m1, gate, { parent: m0 }));
	assert.equal(decide(dir, memory.id, [parent, cand]).decision, "accepted");
	// A harness revision's parent and candidate read the same preferences, unless the revision allows them to differ.
	const h = store("harness", 2);
	const hp = report(h.dir, [h.ids[0]], [false, true], { over: read(h.dir, undefined, "p0") });
	const hc = report(h.dir, [h.ids[1]], [true, true], { over: read(h.dir, undefined, "p1") });
	const harness = (more: Partial<Proposal> = {}) =>
		propose(h.dir, { kind: "harness", parent: h.ids[0], candidate: h.ids[1], gate, ...more });
	assert.throws(
		() => decide(h.dir, harness().id, [hp, hc]),
		/ran under different compositions: preferences \("p0" -> "p1"\); a harness revision may differ in /,
	);
	assert.equal(decide(h.dir, harness({ allowed_diff: ["preferences"] }).id, [hp, hc]).decision, "accepted");
	// A report stored before `preferences` existed lacks the field and compares as one whose runs read none: it
	// composes with a later report of runs without the flag, and not with one of runs that read a user's.
	const out = evalDir({
		libero_spatial_t0_s0: result({ task: 0, status: "failure" }),
		libero_spatial_t1_s0: result({ task: 1 }),
	});
	const body = buildReport(out, suite("libero"));
	assert.equal(body.composition.preferences, null);
	delete (body.composition as Partial<Composition>).preferences;
	const before = reportRecord(out, body, [h.ids[0]]);
	writeArtifact(h.dir, before);
	assert.equal("preferences" in readArtifact<EvalReport>(h.dir, before.id).body.composition, false);
	const without = report(h.dir, [h.ids[1]], [true, true]);
	const later = (threshold: number) => harness({ gate: { ...gate, threshold } }).id;
	assert.equal(decide(h.dir, later(0.25), [before.id, without]).decision, "accepted");
	const withSome = report(h.dir, [h.ids[1]], [true, true], {
		over: { context_version: { ...ranWith(h.dir, undefined), preferences_digest: "p1" } },
	});
	assert.throws(
		() => decide(h.dir, later(0.5), [before.id, withSome]),
		/ran under different compositions: preferences \(null -> "p1"\); a harness revision may differ in /,
	);
	// One eval dir whose cells read different preferences (a run that wrote between two cells) is no one report.
	const mixed = evalDir({
		libero_spatial_t0_s0: result({ task: 0, ...read(dir, undefined, "p0") }),
		libero_spatial_t1_s0: result({ task: 1, ...read(dir, undefined, "p1") }),
	});
	assert.throws(
		() => buildReport(mixed, suite("libero")),
		/mixes compositions: libero_spatial_t1_s0 differs from libero_spatial_t0_s0 in preferences \("p0" -> "p1"\)/,
	);
});

test("a memory or skill revision's reports ran with the library of the record each evaluated", () => {
	const { dir, ids } = store();
	const [m0, m1] = ids;
	const r = propose(
		dir,
		proposal(m1, { type: "parent_vs_candidate", suite: "libero", episodes: 2, threshold: 0 }, { parent: m0 }),
	);
	const parent = report(dir, [m0], [true, false]);
	// The candidate's episodes ran with the parent's library, or recorded none.
	const stale = report(dir, [m1], [true, true], { over: { context_version: ranWith(dir, m0) } });
	assert.throws(
		() => decide(dir, r.id, [parent, stale]),
		new RegExp(
			`\\(the candidate\\) ran with memory ${readArtifact(dir, m0).digest}, not ${m1}'s ${readArtifact(dir, m1).digest}`,
		),
	);
	const none = report(dir, [m1], [true, true], { over: { context_version: ranWith(dir, undefined) } });
	assert.throws(() => decide(dir, r.id, [parent, none]), /\(the candidate\) ran with memory unrecorded/);
	// The parent's episodes too: here they ran with the candidate's library.
	const swapped = report(dir, [m0], [true, false], { over: { context_version: ranWith(dir, m1) } });
	const cand0 = report(dir, [m1], [true, true]);
	assert.throws(() => decide(dir, r.id, [swapped, cand0]), /\(the parent\) ran with memory [0-9a-f]{64}, not memory-/);
	// Each ran with its own record's library: the reports differ in memory, which a memory revision changes.
	assert.equal(decide(dir, r.id, [parent, cand0]).decision, "accepted");
	// A skill revision: the program library a Flash replay read.
	const sk = store("skill", 2);
	const rs = propose(
		sk.dir,
		proposal(
			sk.ids[1],
			{ type: "parent_vs_candidate", suite: "libero", episodes: 1, threshold: 0 },
			{ kind: "skill", parent: sk.ids[0] },
		),
	);
	const sp = report(sk.dir, [sk.ids[0]], [false]);
	assert.throws(
		() =>
			decide(sk.dir, rs.id, [
				sp,
				report(sk.dir, [sk.ids[1]], [true], { over: { context_version: ranWith(sk.dir, sk.ids[0]) } }),
			]),
		/\(the candidate\) ran with skills .*, not skill-/,
	);
	assert.equal(decide(sk.dir, rs.id, [sp, report(sk.dir, [sk.ids[1]], [true])]).decision, "accepted");
	// Any other revision's reports must have read the same memory library.
	const h = store("harness", 2);
	const rh = propose(
		h.dir,
		proposal(
			h.ids[1],
			{ type: "parent_vs_candidate", suite: "libero", episodes: 1, threshold: 0 },
			{ kind: "harness", parent: h.ids[0] },
		),
	);
	const lib = (digest: string) => ({ context_version: { ...ranWith(h.dir, undefined), memory_digest: digest } });
	assert.throws(
		() =>
			decide(h.dir, rh.id, [
				report(h.dir, [h.ids[0]], [true], { over: lib("a") }),
				report(h.dir, [h.ids[1]], [true], { over: lib("b") }),
			]),
		/ran under different compositions: memory \("a" -> "b"\); a harness revision may differ in code/,
	);
});

test("a harness or environment revision may change the robot profile file, a memory revision may not, and reports that name none compose as before", () => {
	const gate = { type: "parent_vs_candidate", suite: "turtlesim-reach", episodes: 2, threshold: 0 };
	// ROS 2 bridge episodes held to one --ros-limits file, on a profile file of digest `profile`: whichever
	// turtlesim.json the env server ran, the flags and the limits are the same.
	const ros = (dir: string, of: string, ok: boolean[], profile: string) =>
		report(dir, [of], ok, {
			suite: "turtlesim-reach",
			ids: ok.map((_, i) => `turtlesim_s${i}`),
			over: {
				robot: "ros2_bridge",
				suite: undefined,
				params: { ...(result().params as object), "ros-profile": "turtlesim", "ros-limits": "limits.yaml" },
				limits: { mode: "refuse", sha256: "3".repeat(64), clamped: 0, refused: 0 },
				profile_sha256: profile,
			},
		});
	for (const kind of ["harness", "environment"] as const) {
		const s = store(kind === "harness" ? "harness" : "task", 2);
		const r = propose(s.dir, { kind, parent: s.ids[0], candidate: s.ids[1], gate });
		const d = decide(s.dir, r.id, [
			ros(s.dir, s.ids[0], [false, true], "1".repeat(64)),
			ros(s.dir, s.ids[1], [true, true], "2".repeat(64)),
		]);
		assert.equal(d.decision, "accepted", `${kind}: ${d.reason}`);
	}
	const { dir, ids } = store();
	const [m0, m1] = ids;
	const r = propose(dir, proposal(m1, gate, { parent: m0 }));
	assert.throws(
		() =>
			decide(dir, r.id, [ros(dir, m0, [false, true], "1".repeat(64)), ros(dir, m1, [true, true], "2".repeat(64))]),
		/ran under different compositions: profile \("1{64}" -> "2{64}"\); a memory revision may differ in memory, preferences$/,
	);
	// Another robot's results name no profile file, and a report stored before the field existed has none in its
	// composition: the two compose.
	const cv = ranWith(dir, m0);
	const out = evalDir({
		libero_spatial_t0_s0: result({ status: "failure", context_version: cv }),
		libero_spatial_t1_s0: result({ task: 1, context_version: cv }),
	});
	const body = buildReport(out, suite("libero"));
	assert.equal(body.composition.profile, null);
	delete (body.composition as Record<string, unknown>).profile;
	const before = reportRecord(out, body, [m0]);
	writeArtifact(dir, before);
	const lib = propose(dir, proposal(m1, { ...gate, suite: "libero" }, { parent: m0 }));
	assert.equal(decide(dir, lib.id, [before.id, report(dir, [m1], [true, true])]).decision, "accepted");
});

test("a profile's own limits are named by `profile` alone: an environment revision may edit the profile, not switch to or from a --ros-limits file", () => {
	const gate = { type: "parent_vs_candidate", suite: "turtlesim-reach", episodes: 2, threshold: 0 };
	// ROS 2 bridge episodes on a profile file of digest `profile`, held to that file's own limits (no --ros-limits, as
	// the suite runs: the result's limits name the profile file), or to a --ros-limits file of digest `limits`.
	const ros = (dir: string, of: string, ok: boolean[], profile: string, limits?: string) =>
		report(dir, [of], ok, {
			suite: "turtlesim-reach",
			ids: ok.map((_, i) => `turtlesim_s${i}`),
			over: {
				robot: "ros2_bridge",
				suite: undefined,
				params: {
					...(result().params as object),
					"ros-profile": "turtlesim",
					"ros-limits": limits ? "limits.yaml" : "",
				},
				limits: { mode: "refuse", sha256: limits ?? profile, clamped: 0, refused: 0 },
				profile_sha256: profile,
			},
		});
	/** A revision of `kind` decided on the parent's episodes and the candidate's, each run as `ros` is given. */
	const revision = (kind: "harness" | "environment", parent: [string, string?], candidate: [string, string?]) => {
		const s = store(kind === "harness" ? "harness" : "task", 2);
		const r = propose(s.dir, { kind, parent: s.ids[0], candidate: s.ids[1], gate });
		return decide(s.dir, r.id, [
			ros(s.dir, s.ids[0], [false, true], ...parent),
			ros(s.dir, s.ids[1], [true, true], ...candidate),
		]);
	};
	const [p1, p2, l] = ["1".repeat(64), "2".repeat(64), "3".repeat(64)];
	// An edit of the profile file: the limits are in it, so the reports differ in `profile` alone.
	const edited = revision("environment", [p1], [p2]);
	assert.equal(edited.decision, "accepted", edited.reason ?? "");
	// The same profile file, held to a --ros-limits file on the candidate's side only: the flags and `limits` differ,
	// which a harness revision may change and an environment revision may not.
	assert.equal(revision("harness", [p1], [p1, l]).decision, "accepted");
	assert.throws(
		() => revision("environment", [p1], [p1, l]),
		/ran under different compositions: params \(ros-limits\); limits \(null -> "3{64}"\); an environment revision may differ in profile$/,
	);
});

test("a regressions suite rejects a candidate that scores below its parent there", () => {
	const { dir, ids } = store();
	const [m0, m1] = ids;
	const reg = (of: string, ok: boolean[]) =>
		report(dir, [of], ok, {
			suite: "libero",
			ids: ok.map((_, i) => `libero_object_t${i}_s0`),
			over: { suite: "libero_object" },
		});
	// The regressions suite is a suite of its own: LIBERO-PRO here, so its reports carry that suite id.
	const pro = (of: string, ok: boolean[]) =>
		report(dir, [of], ok, { suite: "libero-pro", over: { suite: "libero_spatial_swap" } });
	const r = propose(
		dir,
		proposal(
			m1,
			{ type: "parent_vs_candidate", suite: "libero", episodes: 2, threshold: 0, regressions_suite: "libero-pro" },
			{ parent: m0 },
		),
		{ suites: SUITE_IDS },
	);
	const evidence = [reg(m0, [true, false]), reg(m1, [true, true]), pro(m0, [true, true]), pro(m1, [true, false])];
	assert.throws(() => decide(dir, r.id, evidence.slice(0, 3)), /no report of the candidate .* on libero-pro/);
	const d = decide(dir, r.id, evidence);
	assert.equal(d.decision, "rejected");
	assert.equal(
		d.reason,
		"libero: candidate 100.0% vs parent 50.0%, at least the margin +0.0%; libero-pro (regressions): candidate 50.0% vs parent 100.0%, a regression",
	);
	assert.deepEqual([...d.evidence].sort(), [...evidence].sort());
	// The same rate there is no regression.
	const tie = propose(
		dir,
		proposal(
			m1,
			{ type: "parent_vs_candidate", suite: "libero", episodes: 2, threshold: 0.5, regressions_suite: "libero-pro" },
			{ parent: m0 },
		),
	);
	const same = [evidence[0], evidence[1], pro(m0, [true, false]), evidence[3]];
	const t = decide(dir, tie.id, same);
	assert.equal(t.decision, "accepted", t.reason ?? "");
	assert.match(t.reason ?? "", /libero-pro \(regressions\): candidate 50.0% vs parent 50.0%, no regression$/);
});

test("a human gate is decided by a person with a name and a reason, never by evidence", () => {
	const { dir, ids } = store();
	const rep = report(dir, [ids[1]], [true]);
	const r = propose(dir, proposal(ids[1], { type: "human" }, { parent: ids[0] }));
	assert.throws(() => decide(dir, r.id, [rep]), /has a human gate: a person decides it/);
	assert.throws(() => judge(dir, r.id, { accept: true, by: " ", reason: "fine" }), /needs their name and a reason/);
	assert.throws(
		() =>
			judge(dir, r.id, {
				accept: true,
				by: "a reviewer",
				reason: "fine",
				evidence: ["eval_report-0123456789abcdef"],
			}),
		/no such record/,
	);
	const j = judge(
		dir,
		r.id,
		{ accept: false, by: "a reviewer", reason: "the notes contradict the task", evidence: [rep] },
		{ now: T(7) },
	);
	assert.deepEqual(
		[j.decision, j.decided_by, j.reason, j.evidence, j.decided],
		["rejected", "a reviewer", "the notes contradict the task", [rep], T(7)],
	);
	assert.throws(() => judge(dir, r.id, { accept: true, by: "x", reason: "y" }), /was rejected already/);
	const auto = propose(dir, proposal(ids[1], { type: "none" }));
	assert.throws(
		() => judge(dir, auto.id, { accept: true, by: "x", reason: "y" }),
		/has a none gate: its evidence decides it/,
	);
});

test("only an accepted candidate is used and is current; the last decided wins a fork", () => {
	const { dir, ids } = store("memory", 5);
	const [m0, m1, m2, m3, m4] = ids;
	assert.deepEqual(current(dir, "memory"), { head: null, path: [], forks: [] });
	const first = propose(dir, proposal(m0, { type: "none" }));
	assert.throws(() => markUsed(dir, first.id, "run-1"), /is pending: only an accepted candidate is used/);
	decide(dir, first.id, [], { now: T(1) });
	assert.equal(markUsed(dir, first.id, "run-1").used_by.length, 1);
	assert.deepEqual(markUsed(dir, first.id, "run-1").used_by, ["run-1"]);
	const r1 = propose(dir, proposal(m1, { type: "none" }, { parent: m0 }));
	decide(dir, r1.id, [], { now: T(2) });
	// A rejected child is not current; a pending one neither.
	const rep = report(dir, [m2], [false]);
	const r2 = propose(
		dir,
		proposal(m2, { type: "train_success", suite: "libero", episodes: 1, threshold: 1 }, { parent: m1 }),
	);
	assert.equal(decide(dir, r2.id, [rep], { now: T(3) }).decision, "rejected");
	propose(dir, proposal(m3, { type: "human" }, { parent: m1 }));
	assert.deepEqual(current(dir, "memory"), { head: m1, path: [first.id, r1.id], forks: [] });
	assert.deepEqual(current(dir, "memory", m1), { head: m1, path: [], forks: [] });
	assert.deepEqual(current(dir, "skill"), { head: null, path: [], forks: [] });
	assert.throws(() => current(dir, "policy" as "memory"), /kind policy is not one of/);
	// Two accepted children of m1: the one decided last.
	const a = propose(dir, proposal(m4, { type: "none" }, { parent: m1 }));
	decide(dir, a.id, [], { now: T(5) });
	const b = propose(dir, proposal(m2, { type: "none" }, { parent: m1 }));
	decide(dir, b.id, [], { now: T(4) });
	assert.deepEqual(current(dir, "memory"), { head: m4, path: [first.id, r1.id, a.id], forks: [b.id] });
	assert.equal(listRevisions(dir).length, 6);
});

test("gate.mjs proposes, decides with exit 0 accepted and 2 rejected, and refuses with exit 1", () => {
	const { dir, ids } = store();
	const [m0, m1] = ids;
	const parent = report(dir, [m0], [true, false]);
	const cand = report(dir, [m1], [true, true]);
	const gate = (...args: string[]) =>
		spawnSync(process.execPath, [GATE, ...args, "--store", dir], {
			encoding: "utf8",
			env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "" },
		});
	const p = (threshold: string) =>
		gate(
			"propose",
			"--kind",
			"memory",
			"--parent",
			m0,
			"--candidate",
			m1,
			"--gate",
			"parent_vs_candidate",
			"--suite",
			"libero",
			"--episodes",
			"2",
			"--threshold",
			threshold,
		);
	const a = JSON.parse(p("0").stdout);
	const accepted = gate("decide", a.id, "--evidence", parent, "--evidence", cand);
	assert.equal(accepted.status, 0, accepted.stderr);
	assert.equal(JSON.parse(accepted.stdout).decision, "accepted");
	const b = JSON.parse(p("0.6").stdout);
	const rejected = gate("decide", b.id, "--evidence", parent, "--evidence", cand);
	assert.equal(rejected.status, 2, rejected.stderr);
	assert.equal(JSON.parse(rejected.stdout).decision, "rejected");
	const again = gate("decide", b.id);
	assert.deepEqual(
		[again.status, again.stderr.trim()],
		[1, `gate: ${b.id} was rejected already (${JSON.parse(rejected.stdout).reason})`],
	);
	assert.match(p("x").stderr, /--threshold x is not a number/);
	assert.match(gate("propose", "--kind", "memory").stderr, /propose needs --kind, --candidate and --gate/);
	assert.deepEqual(JSON.parse(gate("current", "--kind", "memory").stdout).head, null);
	assert.deepEqual(JSON.parse(gate("current", "--kind", "memory", "--root", m0).stdout).head, m1);
	assert.deepEqual(
		JSON.parse(gate("list", "--decision", "accepted").stdout).map((r: { id: string }) => r.id),
		[a.id],
	);
	assert.deepEqual(JSON.parse(gate("used", a.id, "run-7").stdout).used_by, ["run-7"]);
	assert.match(gate("judge", a.id, "--accept", "--reject").stderr, /one of --accept and --reject/);
	assert.match(gate("fly").stderr, /the commands are propose, decide, judge, show, list, current, used, not fly/);
	const none = spawnSync(process.execPath, [GATE, "list"], {
		encoding: "utf8",
		env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "" },
	});
	assert.match(none.stderr, /no record store/);
	assert.equal(existsSync(join(dir, "revisions")), true);
});
