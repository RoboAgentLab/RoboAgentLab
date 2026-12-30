import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { articulatedAssetRecord, bodyAssetRecord } from "../src/infra/asset.ts";
import { buildReport, type Composition, type EvalReport, reportRecord } from "../src/infra/eval-report.ts";
import {
	ALLOWED_DIFF,
	BODY_DIFF,
	chanceOf,
	current,
	decide,
	HARNESS_DIFF,
	HARNESS_FLAG_DIFF,
	judge,
	listRevisions,
	markUsed,
	type Proposal,
	propose,
	readRevision,
} from "../src/infra/gate.ts";
import { snapshotLibrary } from "../src/infra/libraries.ts";
import { loadSuites, type Suite } from "../src/infra/modules/suites.ts";
import {
	type Artifact,
	digestOf,
	type Kind,
	kindOfId,
	makeArtifact,
	readArtifact,
	writeArtifact,
} from "../src/infra/records.ts";
import { rlReport } from "../src/infra/rl-report.ts";
import type { Training } from "../src/infra/rl-train.ts";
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
	o: {
		suite?: string | null;
		over?: Record<string, unknown>;
		each?: (i: number) => Record<string, unknown>;
		ids?: string[];
	} = {},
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
					...o.each?.(i),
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

test("a parent_vs_candidate decision counts the episodes only one side solved, and --max-chance rejects a likely accident", () => {
	const { dir, ids } = store();
	const [m0, m1] = ids;
	const [t, f] = [true, false];
	// Won 4, lost 1, and three both solved or both failed: 6 of the 32 ways five coins fall.
	const parent = report(dir, [m0], [f, f, f, f, t, t, f, f]);
	const cand = report(dir, [m1], [t, t, t, t, f, t, f, f]);
	const gate = (max_chance?: number, more: object = {}) =>
		propose(
			dir,
			proposal(
				m1,
				{ type: "parent_vs_candidate", suite: "libero", episodes: 8, threshold: 0.2, max_chance, ...more },
				{ parent: m0 },
			),
		);
	const said =
		"libero: candidate 62.5% vs parent 25.0%, at least the margin +20.0%; only the candidate solved 4, only the parent 1";
	const free = gate();
	assert.ok(!("max_chance" in free.gate));
	const plain = decide(dir, free.id, [parent, cand]);
	assert.deepEqual([plain.decision, plain.reason], ["accepted", `${said} (by chance 18.8%)`]);
	const strict = decide(dir, gate(0.05).id, [parent, cand]);
	assert.deepEqual(
		[strict.decision, strict.reason],
		["rejected", `${said} (by chance 18.8%, more than the 5.0% allowed)`],
	);
	// 0.1875 itself is allowed, and a margin that is not reached rejects whatever the chance.
	const loose = decide(dir, gate(0.1875).id, [parent, cand]);
	assert.deepEqual(
		[loose.decision, loose.reason],
		["accepted", `${said} (by chance 18.8%, at most the 18.8% allowed)`],
	);
	assert.equal(decide(dir, gate(0.9, { threshold: 0.5 }).id, [parent, cand]).decision, "rejected");
	// An episode no split of the suite claims is in neither rate, and in neither count.
	const stray = { each: (i: number) => (i === 7 ? { suite: "elsewhere", split: "elsewhere" } : {}) };
	const one = report(dir, [m0], [f, f, f, f, t, t, t, f], stray);
	const two = report(dir, [m1], [t, t, t, t, f, t, t, t], stray);
	assert.match(
		decide(dir, gate(0.3).id, [one, two]).reason ?? "",
		/; only the candidate solved 4, only the parent 1 /,
	);
	for (const bad of [0, 1, -0.1, Number.NaN]) assert.throws(() => gate(bad), /max_chance is a probability/);
	assert.throws(() => gate(0.05, { type: "train_success" }), /a train_success gate takes no max_chance/);
	assert.throws(
		() => propose(dir, proposal(m1, { type: "human", max_chance: 0.05 }, { parent: m0 })),
		/a human gate takes no max_chance/,
	);
});

test("chanceOf: the one-sided sign test, for as many episodes as an eval has", () => {
	const near = (a: number, b: number) => assert.ok(Math.abs(a - b) < 1e-9, `${a} is not ${b}`);
	near(chanceOf(0, 0), 1);
	near(chanceOf(0, 5), 1);
	near(chanceOf(1, 1), 0.75);
	near(chanceOf(5, 0), 1 / 32);
	near(chanceOf(10, 2), 79 / 4096);
	// Past where 2^n fits a number: half of the coins or more, a little over one half.
	const many = chanceOf(1000, 1000);
	assert.ok(many > 0.5 && many < 0.51, String(many));
	assert.ok(chanceOf(1200, 800) < 1e-15);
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
	assert.equal(
		yes.reason,
		"libero: candidate 75.0% vs parent 50.0%, at least the margin +0.0%; only the candidate solved 1, only the parent 0 (by chance 50.0%)",
	);
	const no = decide(dir, gate(0.5).id, [parent, cand]);
	assert.equal(no.decision, "rejected");
	assert.equal(
		no.reason,
		"libero: candidate 75.0% vs parent 50.0%, less than the margin +50.0%; only the candidate solved 1, only the parent 0 (by chance 50.0%)",
	);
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
		[
			"accepted",
			"without a suite: candidate 100.0% vs parent 50.0%, at least the margin +0.0%; only the candidate solved 1, only the parent 0 (by chance 50.0%)",
		],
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
		"libero: candidate 100.0% vs parent 50.0%, at least the margin +0.0%; only the candidate solved 1, only the parent 0 (by chance 50.0%); libero-pro (regressions): candidate 50.0% vs parent 100.0%, a regression",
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

// --- evo/environment: a generated task or scene, kept when a policy trained on it passes

const CHECKER = "c".repeat(64);
/** The report of a training job whose evaluation went as `wins`, stored as evaluating `of`. */
function trained(dir: string, of: string[], wins: boolean[], checker: string | null = null) {
	const t = {
		env: "PiScene-v0",
		imports: [],
		gymnasium: "1.2.0",
		spaces: { obs_dim: 6, kind: "box", act_dim: 2 },
		reward_sha256: null,
		trainer: "ppo-numpy",
		config: { steps: 600 },
		seed: 0,
		curve: [],
		evaluation: {
			episodes: wins.length,
			mean_task_return: 1,
			min_task_return: 0,
			mean_length: 10,
			success_rate: null,
			successes: wins,
		},
		checker: checker && { sha256: checker, horizon: 50, verdicts: wins, checker_rate: 0 },
		policy: { file: "policy.npz", sha256: "b".repeat(64) },
	} as Training;
	const a = reportRecord(join(dir, `job-${of.join("-")}-${wins.join("")}-${checker}`), rlReport(t), of);
	writeArtifact(dir, a);
	return a.id;
}
function environments() {
	const dir = mkdtempSync(join(tmpdir(), "gate-"));
	const put = (kind: Kind, body: Record<string, unknown>) => {
		const a = makeArtifact(kind, body, { pipeline: `infra/gen_${kind}` });
		writeArtifact(dir, a);
		return a.id;
	};
	return {
		dir,
		task: put("task", { env: "PiScene-v0", instruction: "Reach.", horizon: 50, checker_sha256: CHECKER }),
		scene: put("scene", { name: "table", xml_sha256: "d".repeat(64) }),
		other: put("scene", { name: "shelf", xml_sha256: "e".repeat(64) }),
	};
}
const W = (n: number, of = 10) => Array.from({ length: of }, (_, i) => i < n);

test("an environment revision keeps a task or scene when the policy trained on it reaches the threshold, judged by its own checker", () => {
	const { dir, task, scene, other } = environments();
	// A revision is decided once: each case proposes its own, told apart by its threshold or episode count.
	const rev = (candidate: string, threshold = 0.8, episodes = 5) =>
		propose(dir, { kind: "environment", candidate, gate: { type: "train_success", episodes, threshold } });
	const own = `judged by the task's own checker (checker:${CHECKER}): it shows the task can be solved, not that it is a good one`;
	// At the threshold: kept, and the reason names the judge.
	const kept = decide(dir, rev(task).id, [trained(dir, [task], W(8), CHECKER)]);
	assert.deepEqual(
		[kept.decision, kept.reason, kept.parent, kept.decided_by],
		[
			"accepted",
			`without a suite (train_success): candidate 80.0%, at least the threshold 80.0%; ${own}`,
			null,
			"gate",
		],
	);
	assert.deepEqual(current(dir, "environment"), { head: task, path: [kept.id], forks: [] });
	// Below it: rejected, with the same clause.
	const low = decide(dir, rev(task, 0.9).id, [trained(dir, [task], W(8), CHECKER)]);
	assert.deepEqual(
		[low.decision, low.reason],
		["rejected", `without a suite (train_success): candidate 80.0%, below the threshold 90.0%; ${own}`],
	);
	// Too few episodes decide nothing.
	const more = rev(task, 0.8, 11);
	assert.throws(
		() => decide(dir, more.id, [trained(dir, [task], W(10), CHECKER)]),
		/scored 10 episodes; the gate needs 11/,
	);
	assert.equal(readRevision(dir, more.id).decision, "pending");
	// A report of a policy trained on another environment is no evidence of this one.
	const sc = rev(scene, 0.7);
	assert.throws(
		() => decide(dir, sc.id, [trained(dir, [other], W(10))]),
		new RegExp(`evaluated neither the parent nor the candidate \\(its parents: ${other}\\)`),
	);
	// A report judged by something else than the candidate's own judge decides nothing.
	assert.throws(
		() => decide(dir, sc.id, [trained(dir, [scene], W(10), CHECKER)]),
		new RegExp(
			`\\(the candidate\\) was judged by checker:${CHECKER}, not by the environment's own success flag \\(env\\)$`,
		),
	);
	const t2 = rev(task, 0.7);
	assert.throws(
		() => decide(dir, t2.id, [trained(dir, [task], W(10))]),
		new RegExp(`was judged by env, not by the task's own checker \\(checker:${CHECKER}\\)$`),
	);
	assert.throws(
		() => decide(dir, t2.id, [trained(dir, [task], W(9), "0".repeat(64))]),
		/was judged by checker:0{64}, not by the task's own checker/,
	);
	assert.equal(readRevision(dir, t2.id).decision, "pending");
	const s = decide(dir, sc.id, [trained(dir, [scene], W(7))]);
	assert.equal(
		s.reason,
		"without a suite (train_success): candidate 70.0%, at least the threshold 70.0%; judged by the environment's own success flag (env): it shows the scene can be solved, not that it is a good one",
	);
	assert.equal(s.decision, "accepted");
});

test("a task on a scene is judged by its environment, which holds the task's goal", () => {
	const { dir } = environments();
	const made = makeArtifact("task", { env: "PiTask-v0", assets: { task: "d".repeat(64) }, instruction: "Lift.", horizon: 50, scene_sha256: "e".repeat(64) }, { pipeline: "infra/gen_task" }); // biome-ignore format: one line
	const task = writeArtifact(dir, made).record.id;
	const rev = (threshold: number) =>
		propose(dir, { kind: "environment", candidate: task, gate: { type: "train_success", episodes: 5, threshold } });
	const kept = decide(dir, rev(0.8).id, [trained(dir, [task], W(8))]);
	assert.deepEqual(
		[kept.decision, kept.reason],
		[
			"accepted",
			"without a suite (train_success): candidate 80.0%, at least the threshold 80.0%; judged by the task's own goal (env): it shows the task can be solved, not that it is a good one",
		],
	);
	const by = rev(0.7).id;
	assert.throws(
		() => decide(dir, by, [trained(dir, [task], W(10), CHECKER)]),
		new RegExp(`was judged by checker:${CHECKER}, not by the task's own goal \\(env\\)$`),
	);
	assert.equal(readRevision(dir, by).decision, "pending");
});

test("the judge's clause is an environment revision's alone: other decisions read as they did", () => {
	// A reward revision on a training's report (which names a judge): no clause.
	const { dir, ids } = store("reward", 2);
	const r = propose(dir, {
		kind: "reward",
		candidate: ids[1],
		gate: { type: "train_success", episodes: 5, threshold: 0.5 },
	});
	assert.equal(
		decide(dir, r.id, [trained(dir, [ids[1]], W(8))]).reason,
		"without a suite (train_success): candidate 80.0%, at least the threshold 50.0%",
	);
	// A task set against its parent on a suite's episodes (the flow a robot profile's edit takes): no judge is named,
	// none is asked for, and the reason is the comparison's alone.
	const tasks = store("task", 2);
	const cmp = propose(tasks.dir, {
		kind: "environment",
		parent: tasks.ids[0],
		candidate: tasks.ids[1],
		gate: { type: "parent_vs_candidate", suite: "libero", episodes: 2, threshold: 0 },
	});
	const compared = decide(tasks.dir, cmp.id, [
		report(tasks.dir, [tasks.ids[0]], [false, true]),
		report(tasks.dir, [tasks.ids[1]], [true, true]),
	]);
	assert.deepEqual(
		[compared.decision, compared.reason],
		[
			"accepted",
			"libero: candidate 100.0% vs parent 50.0%, at least the margin +0.0%; only the candidate solved 1, only the parent 0 (by chance 50.0%)",
		],
	);
	// An environment revision of a record that is no generated task or scene: no clause either.
	const assets = store("asset", 1);
	const a = propose(assets.dir, {
		kind: "environment",
		candidate: assets.ids[0],
		gate: { type: "train_success", episodes: 5, threshold: 0.5 },
	});
	assert.equal(
		decide(assets.dir, a.id, [trained(assets.dir, [assets.ids[0]], W(8))]).reason,
		"without a suite (train_success): candidate 80.0%, at least the threshold 50.0%",
	);
});

test("a task or scene is not kept on a report that names no judge: nothing checked that its episodes ran in it", () => {
	const { dir, task, scene } = environments();
	const refused = (candidate: string, gate: Proposal["gate"], evidence: string, kind: string) => {
		const r = propose(dir, { kind: "environment", candidate, gate });
		assert.throws(
			() => decide(dir, r.id, [evidence]),
			new RegExp(
				`^Error: ${evidence} \\(the candidate\\) names no judge: nothing checked that its episodes ran in the ${kind}\\. A ${kind} is decided on the report of a policy trained on it, which rl-report\\.mjs --parent ${candidate} writes once the job's account is that ${kind}'s$`,
			),
		);
		const after = readRevision(dir, r.id);
		assert.deepEqual([after.decision, after.reason, after.evidence], ["pending", null, []]);
	};
	// Episodes an agent ran, stored by eval-report.mjs --parent <the candidate>: with no suite, on a suite, held out.
	const loose = report(dir, [task], [true, true], { suite: null });
	refused(task, { type: "train_success", episodes: 1, threshold: 1 }, loose, "task");
	const onSuite = report(dir, [task], [true, true]);
	refused(task, { type: "train_success", suite: "libero", episodes: 1, threshold: 1 }, onSuite, "task");
	refused(task, { type: "held_out", suite: "libero", episodes: 1, threshold: 1 }, onSuite, "task");
	refused(scene, { type: "train_success", episodes: 2, threshold: 0.5 }, report(dir, [scene], [true, true], { suite: null }), "scene"); // biome-ignore format: one line
	assert.deepEqual(current(dir, "environment"), { head: null, path: [], forks: [] });
	// The same revision is decided once the training's own report is the evidence.
	const r = propose(dir, {
		kind: "environment",
		candidate: task,
		gate: { type: "train_success", episodes: 1, threshold: 1 },
	});
	assert.match(decide(dir, r.id, [trained(dir, [task], W(10), CHECKER)]).reason ?? "", /; judged by the task's own/);
});

// --- evo/morphology: a body, kept when a policy trained on it passes, alone or against a parent body

const BODY_PARAMS = { version: 1, family: "swimmer", links: [{}, {}, {}], joints: [{}, {}] };
const BODY_A = "a".repeat(64);
const BODY_B = "b".repeat(64);
/** An articulated object's record as gen-asset.mjs stores one (`infra/gen_asset`): an asset that is no body. */
const articulated = (name: string) => {
	const spec = { version: 1, name };
	const check = { version: 1, verdict: "verified" as const, thresholds: {}, readings: {}, not_applicable: [] };
	return articulatedAssetRecord(
		{ asset: "articulated", format: 1, name, mount: "standing", links: 2, joints: 1, spec, spec_sha256: digestOf(spec), xml_sha256: "d".repeat(64), compiler: 1, mujoco: "3.3.0", check },
		{ pipeline: "infra/gen_asset" },
	); // biome-ignore format: one call
};
function morphologies() {
	const dir = mkdtempSync(join(tmpdir(), "gate-"));
	const body = (xml: string) => {
		const a = bodyAssetRecord(
			{
				asset: "body",
				family: "swimmer",
				format: 1,
				params: BODY_PARAMS,
				params_sha256: digestOf(BODY_PARAMS),
				xml_sha256: xml,
				compiler: 1,
				mujoco: "3.3.0",
			},
			{ pipeline: "evo/morphology" },
		);
		writeArtifact(dir, a);
		return a.id;
	};
	const mesh = makeArtifact("asset", { n: 0 }, { pipeline: "infra/gen_asset" });
	writeArtifact(dir, mesh);
	return { dir, a: body(BODY_A), b: body(BODY_B), mesh: mesh.id };
}
/** The report of a training on PiSwimmer-v0 with the model `xml`, whose evaluation went as `wins`, evaluating `of`. */
function swum(dir: string, of: string, xml: string | null, wins: boolean[], over: Record<string, unknown> = {}) {
	const t = {
		env: "PiSwimmer-v0",
		imports: ["pi_embodied_services.rl.swimmer"],
		kwargs: { min_dx: 0.5 },
		assets: xml ? { body: { file: "/runs/body.xml", sha256: xml } } : {},
		gymnasium: "1.2.0",
		spaces: { obs_dim: 8, kind: "box", act_dim: 2 },
		reward_sha256: null,
		trainer: "ppo-numpy",
		config: { steps: 600 },
		seed: 0,
		curve: [],
		evaluation: {
			episodes: wins.length,
			mean_task_return: 1,
			min_task_return: 0,
			mean_length: 200,
			success_rate: null,
			successes: wins,
		},
		policy: { file: "policy.npz", sha256: "c".repeat(64) },
		...over,
	} as Training;
	const a = reportRecord(join(dir, `job-${of}-${xml}-${wins.join("")}-${JSON.stringify(over)}`), rlReport(t), [of]);
	writeArtifact(dir, a);
	return a.id;
}
const FLAG = (far: string) =>
	`judged by the environment's own success flag (env): it shows a trained policy moved the body forward by at least ${far}, not that it is a good body`;

test("a morphology revision keeps a body when the policy trained on it reaches the threshold, judged by the environment's flag", () => {
	const { dir, a, b } = morphologies();
	const rev = (candidate: string, threshold = 0.8, episodes = 5) =>
		propose(dir, { kind: "morphology", candidate, gate: { type: "train_success", episodes, threshold } });
	const kept = decide(dir, rev(a).id, [swum(dir, a, BODY_A, W(8))]);
	assert.deepEqual(
		[kept.decision, kept.reason, kept.parent, kept.decided_by],
		[
			"accepted",
			`without a suite (train_success): candidate 80.0%, at least the threshold 80.0%; ${FLAG("0.5 m")}`,
			null,
			"gate",
		],
	);
	assert.deepEqual(current(dir, "morphology"), { head: a, path: [kept.id], forks: [] });
	// Below the threshold: rejected, with the same clause; the distance is the one the job was given, or the default.
	const low = decide(dir, rev(a, 0.9).id, [swum(dir, a, BODY_A, W(8), { kwargs: { min_dx: 2 } })]);
	assert.deepEqual(
		[low.decision, low.reason],
		["rejected", `without a suite (train_success): candidate 80.0%, below the threshold 90.0%; ${FLAG("2 m")}`],
	);
	const plain = decide(dir, rev(a, 0.5).id, [swum(dir, a, BODY_A, W(8), { kwargs: {} })]);
	assert.match(plain.reason ?? "", /by at least the environment's default distance, not that it is a good body$/);
	// A report whose assets do not hold the body's model decides nothing: another body's, or none.
	const r = rev(b, 0.7);
	const refused = (evidence: string, why: RegExp) => {
		assert.throws(() => decide(dir, r.id, [evidence]), why);
		const after = readRevision(dir, r.id);
		assert.deepEqual([after.decision, after.reason, after.evidence], ["pending", null, []]);
	};
	refused(
		swum(dir, b, BODY_A, W(10)),
		new RegExp(
			`^Error: eval_report-[0-9a-f]{16} \\(the candidate\\) did not run on the body ${b}: its assets\\.body is aaaaaaaaaaaa, the body's model is bbbbbbbbbbbb$`,
		),
	);
	refused(
		swum(dir, b, null, W(10)),
		/did not run on the body .*: its assets\.body is not there, the body's model is b{12}$/,
	);
	// The model under another kwarg is not the body the environment loaded.
	refused(
		swum(dir, b, null, W(10), { assets: { scene: { file: "/runs/body.xml", sha256: BODY_B } } }),
		/its assets\.body is not there/,
	);
	// Episodes an agent ran, stored by eval-report.mjs --parent <the body>: nothing checked they ran on it.
	refused(report(dir, [b], [true, true, true, true, true], { suite: null }), /did not run on the body/);
	// Judged by a checker, the flag is not what counted the successes.
	refused(
		swum(dir, b, BODY_B, W(10), { checker: { sha256: CHECKER, horizon: 50, verdicts: W(10), checker_rate: 1 } }),
		new RegExp(
			`\\(the candidate\\) was judged by checker:${CHECKER}, not by the environment's own success flag \\(env\\), which rl-report\\.mjs --parent ${b} writes once the job's account is that body's$`,
		),
	);
	// A report of the other body is no evidence of this one.
	refused(
		swum(dir, a, BODY_A, W(10)),
		new RegExp(`evaluated neither the parent nor the candidate \\(its parents: ${a}\\)`),
	);
	assert.equal(decide(dir, r.id, [swum(dir, b, BODY_B, W(7))]).decision, "accepted");
});

test("a body names its judge: a report with the body's model but no judge decides nothing", () => {
	const { dir, a } = morphologies();
	// The composition of a training's report with its judge removed, as no script writes it.
	const from = readArtifact<EvalReport>(dir, swum(dir, a, BODY_A, W(10)));
	const body = structuredClone(from.body);
	delete (body.composition.params as Record<string, unknown>).judge;
	const bare = reportRecord(join(dir, "bare"), body, [a]);
	writeArtifact(dir, bare);
	const r = propose(dir, { kind: "morphology", candidate: a, gate: { type: "train_success", episodes: 5, threshold: 0.5 } }); // biome-ignore format: one line
	assert.throws(
		() => decide(dir, r.id, [bare.id]),
		new RegExp(
			`^Error: ${bare.id} \\(the candidate\\) names no judge: a body is decided on a report judged by the environment's own success flag \\(env\\), which rl-report\\.mjs --parent ${a} writes once the job's account is that body's$`,
		),
	);
	assert.equal(readRevision(dir, r.id).decision, "pending");
});

test("a body against its parent: the same job on each one's own model, compositions apart in assets alone", () => {
	const { dir, a, b } = morphologies();
	const rev = (threshold: number, more: Partial<Proposal> = {}) =>
		propose(dir, { kind: "morphology", parent: a, candidate: b, gate: { type: "parent_vs_candidate", episodes: 10, threshold }, ...more }); // biome-ignore format: one line
	const [pa, cb] = [swum(dir, a, BODY_A, W(5)), swum(dir, b, BODY_B, W(8))];
	const kept = decide(dir, rev(0.3).id, [pa, cb]);
	assert.deepEqual(
		[kept.decision, kept.reason, kept.evidence],
		[
			"accepted",
			`without a suite: candidate 80.0% vs parent 50.0%, at least the margin +30.0%; only the candidate solved 3, only the parent 0 (by chance 12.5%); ${FLAG("0.5 m")}`,
			[cb, pa],
		],
	);
	assert.deepEqual(current(dir, "morphology", a), { head: b, path: [kept.id], forks: [] });
	const low = decide(dir, rev(0.4).id, [pa, cb]);
	assert.deepEqual(
		[low.decision, low.reason],
		[
			"rejected",
			`without a suite: candidate 80.0% vs parent 50.0%, less than the margin +40.0%; only the candidate solved 3, only the parent 0 (by chance 12.5%); ${FLAG("0.5 m")}`,
		],
	);
	// Anything else that differs between the two jobs is refused: the seed, the budget, the distance that counts.
	const r = rev(0);
	const differs = (over: Record<string, unknown>, what: string) =>
		assert.throws(
			() => decide(dir, r.id, [pa, swum(dir, b, BODY_B, W(8), over)]),
			new RegExp(
				`ran under different compositions: params \\(${what}\\); a morphology revision may differ in assets$`,
			),
		);
	differs({ seed: 1 }, "seed");
	differs({ config: { steps: 6000 } }, "config");
	differs({ kwargs: { min_dx: 0.1 } }, "kwargs");
	// Each report holds its own body's model: the parent's report run on the candidate's body is no parent's.
	assert.throws(
		() => decide(dir, r.id, [swum(dir, a, BODY_B, W(5)), cb]),
		new RegExp(
			`\\(the parent\\) did not run on the body ${a}: its assets\\.body is b{12}, the body's model is a{12}$`,
		),
	);
	assert.throws(
		() => decide(dir, r.id, [pa, swum(dir, b, BODY_A, W(8))]),
		/\(the candidate\) did not run on the body/,
	);
	// Reports an agent's episodes were stored as are no comparison of bodies, on a suite or without one.
	const onSuite = propose(dir, { kind: "morphology", parent: a, candidate: b, gate: { type: "parent_vs_candidate", suite: "libero", episodes: 2, threshold: 0 } }); // biome-ignore format: one line
	assert.throws(
		() => decide(dir, onSuite.id, [report(dir, [a], [true, true]), report(dir, [b], [true, true])]),
		/\(the candidate\) did not run on the body/,
	);
	assert.equal(readRevision(dir, r.id).decision, "pending");
	assert.equal(decide(dir, r.id, [pa, cb]).decision, "accepted");
});

test("what a morphology revision may change is its alone, and an asset that is no body reads as before", () => {
	assert.deepEqual(ALLOWED_DIFF, {
		memory: ["memory", "preferences"],
		skill: ["skills"],
		weights: ["model"],
		harness: ["code", "params", "modules", "prompts", "code_api", "limits", "demos", "profile"],
		environment: ["profile"],
		dataset: [],
		reward: [],
		tool: ["harness"],
		morphology: [],
	});
	assert.deepEqual(BODY_DIFF, ["assets"]);
	// Two rewards trained on different files are still not compared.
	const rewards = store("reward", 2);
	const rw = propose(rewards.dir, { kind: "reward", parent: rewards.ids[0], candidate: rewards.ids[1], gate: { type: "parent_vs_candidate", episodes: 5, threshold: 0 } }); // biome-ignore format: one line
	assert.throws(
		() => decide(rewards.dir, rw.id, [swum(rewards.dir, rewards.ids[0], BODY_A, W(5)), swum(rewards.dir, rewards.ids[1], BODY_B, W(8))]), // biome-ignore format: one line
		/ran under different compositions: assets \(body\); a reward revision may differ in nothing$/,
	);
	// An asset that is no body, under a morphology or an environment revision: no clause, no check of its reports.
	const { dir, a, mesh } = morphologies();
	// An articulated object of infra/gen_asset is one like any other: the gate reads no field of it.
	const [cabinet, chest] = [articulated("cabinet"), articulated("chest")];
	for (const a of [cabinet, chest]) writeArtifact(dir, a);
	for (const candidate of [mesh, cabinet.id])
		for (const kind of ["morphology", "environment"]) {
			const r = propose(dir, { kind, candidate, gate: { type: "train_success", episodes: 5, threshold: 0.5 } });
			assert.equal(
				decide(dir, r.id, [trained(dir, [candidate], W(8))]).reason,
				"without a suite (train_success): candidate 80.0%, at least the threshold 50.0%",
			);
		}
	// Two assets that are no bodies, one against the other: nothing ties either report to its asset, so their reports
	// may not differ in assets. The refusal is the one the gate gave before there were bodies, word for word.
	const mesh2 = makeArtifact("asset", { n: 1 }, { pipeline: "infra/gen_asset" });
	writeArtifact(dir, mesh2);
	for (const [parent, candidate] of [
		[mesh, mesh2.id],
		[cabinet.id, chest.id],
	]) {
		const pair = propose(dir, { kind: "morphology", parent, candidate, gate: { type: "parent_vs_candidate", episodes: 5, threshold: 0 } }); // biome-ignore format: one line
		const [pm, cm] = [swum(dir, parent, BODY_A, W(5)), swum(dir, candidate, BODY_B, W(8))];
		assert.throws(
			() => decide(dir, pair.id, [pm, cm]),
			new RegExp(
				`^Error: ${pm} and ${cm} ran under different compositions: assets \\(body\\); a morphology revision may differ in nothing$`,
			),
		);
		assert.equal(readRevision(dir, pair.id).decision, "pending");
		// On the same file their reports compare as they always did, and the revision may still allow the field itself.
		assert.equal(decide(dir, pair.id, [pm, swum(dir, candidate, BODY_A, W(8))]).reason, "without a suite: candidate 80.0% vs parent 50.0%, at least the margin +0.0%; only the candidate solved 3, only the parent 0 (by chance 12.5%)"); // biome-ignore format: one line
		const allowed = propose(dir, { kind: "morphology", parent, candidate, allowed_diff: ["assets"], gate: { type: "parent_vs_candidate", episodes: 5, threshold: 0.1 } }); // biome-ignore format: one line
		assert.equal(decide(dir, allowed.id, [pm, cm]).decision, "accepted");
	}
	// One body and one asset that is no body are no pair of bodies either, whichever is the parent.
	for (const [parent, candidate, px, cx] of [
		[a, mesh, BODY_A, BODY_B],
		[mesh, a, BODY_B, BODY_A],
		[a, cabinet.id, BODY_A, BODY_B],
		[cabinet.id, a, BODY_B, BODY_A],
	]) {
		const mixed = propose(dir, { kind: "morphology", parent, candidate, gate: { type: "parent_vs_candidate", episodes: 5, threshold: 0 } }); // biome-ignore format: one line
		assert.throws(
			() => decide(dir, mixed.id, [swum(dir, parent, px, W(5)), swum(dir, candidate, cx, W(8))]),
			/ran under different compositions: assets \(body\); a morphology revision may differ in nothing$/,
		);
	}
	// A body is held to its own judge under an environment revision too: the record decides, not the revision's kind.
	const env = propose(dir, { kind: "environment", candidate: a, gate: { type: "train_success", episodes: 5, threshold: 0.5 } }); // biome-ignore format: one line
	assert.throws(() => decide(dir, env.id, [trained(dir, [a], W(8))]), /did not run on the body/);
	assert.match(
		decide(dir, env.id, [swum(dir, a, BODY_A, W(8))]).reason ?? "",
		/; judged by the environment's own success flag/,
	);
});

/** A harness folder (its flags, and its prompt when it has one) as a record of `dir`, made from `parent` when given. */
function folder(dir: string, flags: Record<string, unknown>, prompt?: string, parent?: Artifact) {
	const at = mkdtempSync(join(tmpdir(), "gate-harness-"));
	writeFileSync(join(at, "harness.json"), JSON.stringify({ flags }));
	if (prompt !== undefined) writeFileSync(join(at, "prompt.md"), prompt);
	return snapshotLibrary(dir, "harness", at, { parents: parent ? [parent.id] : [] }).record;
}

/**
 * What the runs with harness `h` recorded, for `report`: its digest and its path, `params` over the flags every run here
 * has (--max-turns 30, --keep-images 1), `cv` in the context version, and whatever else of the row.
 */
function ranOn(h: Artifact | undefined, o: object = {}) {
	const { params, cv, ...row } = o as { params?: object; cv?: object };
	const was = result() as { params: object; context_version: object };
	return {
		params: { ...was.params, harness: h ? `/checkouts/${h.id}` : "", ...params },
		context_version: { ...was.context_version, ...(h ? { harness_digest: h.digest } : {}), ...cv },
		...row,
	};
}

const PAIR = { type: "parent_vs_candidate", suite: "libero", episodes: 2, threshold: 0.5 };

test("a harness folder is kept on the reports of runs that read it, and the reason names what it changes", () => {
	const { dir } = store("harness", 0);
	const root = folder(dir, {});
	const next = folder(dir, { "max-turns": 100 }, "Push the cart toward the lean.\n", root);
	const r = propose(dir, { kind: "harness", parent: root.id, candidate: next.id, gate: PAIR });
	const parent = report(dir, [root.id], [false, true], { over: ranOn(root) });
	const cand = report(dir, [next.id], [true, true], { over: ranOn(next, { params: { "max-turns": "100" } }) });
	// A report whose runs read no harness, or the other record's, decides nothing, for either side.
	const refused = (evidence: string[], why: RegExp) => {
		assert.throws(() => decide(dir, r.id, evidence), why);
		assert.equal(readRevision(dir, r.id).decision, "pending");
	};
	const ran = (id: string, role: string, got: string, h: Artifact) =>
		new RegExp(
			`^Error: ${id} \\(the ${role}\\) ran with ${got}, not ${h.id}'s ${h.digest}: run it with the flags harness-flags\\.mjs prints for a checkout of ${h.id}$`,
		);
	const bare = report(dir, [next.id], [true, true], { over: ranOn(undefined, { params: { "max-turns": "100" } }) });
	refused([parent, bare], ran(bare, "candidate", "no harness", next));
	const swapped = report(dir, [next.id], [true, true], { over: ranOn(root) });
	refused([parent, swapped], ran(swapped, "candidate", `harness ${root.digest}`, next));
	const baseline = report(dir, [root.id], [false, true]);
	refused([baseline, cand], ran(baseline, "parent", "no harness", root));
	const other = report(dir, [root.id], [false, true], { over: ranOn(next) });
	refused([other, cand], ran(other, "parent", `harness ${next.digest}`, root));
	// The parent's report offered for the candidate evaluated the parent: there is none of the candidate.
	refused([parent], /the evidence holds no report of the candidate/);
	const d = decide(dir, r.id, [parent, cand]);
	assert.deepEqual([d.decision, d.evidence], ["accepted", [cand, parent]]);
	assert.equal(
		d.reason,
		"libero: candidate 100.0% vs parent 50.0%, at least the margin +50.0%; only the candidate solved 1, only the parent 0 (by chance 50.0%); the candidate changes the prompt, --max-turns 30 (not declared) -> 100; the reports differ in params, harness",
	);
	assert.equal(current(dir, "harness", root.id).head, next.id);
	// The same reports under a higher margin: rejected, with the same account of the change.
	const more = propose(dir, { kind: "harness", parent: root.id, candidate: next.id, gate: { ...PAIR, threshold: 0.75 } }); // biome-ignore format: one line
	const no = decide(dir, more.id, [parent, cand]);
	assert.equal(no.decision, "rejected");
	assert.match(
		no.reason ?? "",
		/less than the margin \+75\.0%; only the candidate solved 1, only the parent 0 \(by chance 50\.0%\); the candidate changes the prompt, --max-turns 30/,
	);
});

test("two harness folders' reports may differ in what the folders declare, and in nothing else", () => {
	const { dir } = store("harness", 0);
	const root = folder(dir, { "max-turns": 30 });
	const prompt = folder(dir, { "max-turns": "30" }, "Look twice.\n", root);
	const flags = folder(dir, { "max-turns": 30, "aux-model": "openai/x", verify: true }, undefined, root);
	let n = 0;
	/** Decides `to` against the root on reports that differ in `row`: a revision of its own each time (its feedback). */
	const decided = (to: Artifact, row: object, allowed_diff: string[] = []) => {
		const feedback = [`run-${n++}`];
		const r = propose(dir, {
			kind: "harness",
			parent: root.id,
			candidate: to.id,
			gate: PAIR,
			allowed_diff,
			feedback,
		});
		return () =>
			decide(dir, r.id, [
				report(dir, [root.id], [false, true], { over: ranOn(root) }),
				report(dir, [to.id], [true, true], { over: ranOn(to, row) }),
			]);
	};
	const declared = { "aux-model": "openai/x", verify: true };
	// What each compared field a declared flag can move looks like in a result row.
	const moved: Record<string, [object, string]> = {
		modules: [{ modules: ["act/tools", "env/libero", "loop/verifier", "mem/history"] }, "\\+loop/verifier"],
		prompts: [{ cv: { templates: { "closed-loop.md": "d90" } } }, "closed-loop\\.md"],
		code_api: [{ code_api_digest: "c1" }, 'null -> "c1"'],
		demos: [{ cv: { demos_digest: "d1" } }, 'null -> "d1"'],
		aux_models: [{ aux_models: { vdm: null, verify: "openai/x", attach: null } }, "verify"],
		memory: [{ cv: { memory_digest: "m1" } }, 'null -> "m1"'],
		skills: [{ cv: { flash_plans_digest: "s1" } }, 'null -> "s1"'],
		preferences: [{ cv: { preferences_digest: "p1" } }, 'null -> "p1"'],
		planner: [{ planner: "roles" }, '"model" -> "roles"'],
	};
	assert.deepEqual([HARNESS_DIFF, [...HARNESS_FLAG_DIFF].sort()], [["harness"], Object.keys(moved).sort()]);
	for (const [field, [row, what]] of Object.entries(moved)) {
		// The two folders declare the same flags ("30" and 30 are one value): only the prompt changed.
		assert.throws(
			decided(prompt, row),
			new RegExp(
				`ran under different compositions: ${field} \\(${what}\\); a harness revision of two folders that declare the same flags may differ in harness$`,
			),
		);
		assert.equal(decided(prompt, row, [field])().decision, "accepted", field);
		// Another flag declared may be what moved the field, and the reason names it.
		const d = decided(flags, { params: declared, ...row })();
		assert.equal(d.decision, "accepted", field);
		assert.match(
			d.reason ?? "",
			new RegExp(`; the reports differ in (?=.*\\bparams\\b)(?=.*\\b${field}\\b).*harness$`),
		);
	}
	// A prompt alone.
	assert.equal(
		decided(prompt, {})().reason,
		"libero: candidate 100.0% vs parent 50.0%, at least the margin +50.0%; only the candidate solved 1, only the parent 0 (by chance 50.0%); the candidate changes the prompt; the reports differ in harness",
	);
	// Of the flags, those declared differently and no other, whether the folders' flags differ or not.
	assert.throws(
		decided(prompt, { params: { "keep-images": "2" } }),
		/: params \(keep-images\); a harness revision of two folders that declare the same flags may differ in harness$/,
	);
	assert.throws(
		decided(flags, { params: { ...declared, "keep-images": "2" } }),
		/: params \(keep-images\); a harness revision of these two folders may differ in harness, modules, .*, planner, params \(aux-model, verify\)$/,
	);
	assert.equal(decided(flags, { params: { ...declared, "keep-images": "2" } }, ["params"])().decision, "accepted");
	// A revision that allows every flag names no flags in what it may differ in.
	assert.throws(
		decided(flags, { params: declared, model: "selfhost/other" }, ["params"]),
		/: model \(.*\); a harness revision of these two folders may differ in harness, modules, .*, planner, params$/,
	);
	// A flag one side records as null and the other not at all has no name in the difference, and is refused as it was.
	assert.throws(
		decided(prompt, { params: { "memory-profile": null } }),
		/ran under different compositions: params; a harness revision of two folders/,
	);
	// A field no declared flag moves: the code's version, the robot profile, the operator's limits file, the model.
	for (const [field, row] of [
		["code", { cv: { git_commit: "fff" } }],
		["profile", { profile_sha256: "2".repeat(64) }],
		["limits", { limits: { mode: "refuse", sha256: "3".repeat(64) } }],
		["model", { model: "selfhost/other" }],
	] as const)
		for (const [to, params] of [
			[prompt, {}],
			[flags, declared],
		] as const) {
			assert.throws(decided(to, { params, ...row }), new RegExp(`ran under different compositions: ${field} \\(`));
			assert.equal(decided(to, { params, ...row }, [field])().decision, "accepted", field);
		}
	// A flag the candidate no longer declares: the run had its default, which its report says.
	const fewer = folder(dir, {}, undefined, root);
	assert.match(
		decided(fewer, { params: { "max-turns": "0" } })().reason ?? "",
		/; the candidate changes --max-turns 30 -> 0 \(not declared\); the reports differ in params, harness$/,
	);
	// A record of the same flags and prompt in other bytes changes nothing a run reads.
	const same = folder(dir, { "max-turns": "30" }, undefined, root);
	assert.match(
		decided(same, {})().reason ?? "",
		/; the candidate changes neither the prompt nor a flag; the reports differ in harness$/,
	);
});

test("a harness revision's regressions pair is held to the folders too", () => {
	const { dir } = store("harness", 0);
	const root = folder(dir, {});
	const next = folder(dir, { "keep-images": 4, "demos-file": "" }, "Look twice.\n", root);
	const [was, now] = [ranOn(root), ranOn(next, { params: { "keep-images": "4", "demos-file": "" } })];
	const pro = (of: Artifact, ok: boolean[], row: object) =>
		report(dir, [of.id], ok, { suite: "libero-pro", over: { suite: "libero_spatial_swap", ...row } });
	const revision = (threshold: number, type = "parent_vs_candidate") =>
		propose(dir, { kind: "harness", parent: root.id, candidate: next.id, gate: { ...PAIR, type, threshold, regressions_suite: "libero-pro" } }).id; // biome-ignore format: one line
	const main = [
		report(dir, [root.id], [false, true], { over: was }),
		report(dir, [next.id], [true, true], { over: now }),
	];
	const kept = [pro(root, [true, false], was), pro(next, [true, true], now)];
	const why =
		'the candidate changes the prompt, --demos-file not declared -> "", --keep-images 1 (not declared) -> 4; the reports differ in params, harness';
	const d = decide(dir, revision(0.5), [...main, ...kept]);
	assert.deepEqual([d.decision, d.evidence.length], ["accepted", 4]);
	assert.equal(
		d.reason,
		`libero: candidate 100.0% vs parent 50.0%, at least the margin +50.0%; only the candidate solved 1, only the parent 0 (by chance 50.0%); libero-pro (regressions): candidate 100.0% vs parent 50.0%, no regression; ${why}`,
	);
	// A regression rejects it.
	const worse = [pro(root, [true, true], was), pro(next, [true, false], now)];
	assert.equal(decide(dir, revision(0.25), [...main, ...worse]).decision, "rejected");
	// The regressions reports are of runs that read the two folders as well, and differ in what the folders declare.
	const r = revision(0.4);
	assert.throws(
		() => decide(dir, r, [...main, pro(root, [true, false], ranOn(undefined)), kept[1]]),
		/\(the parent\) ran with no harness, not harness-/,
	);
	assert.throws(
		() => decide(dir, r, [...main, kept[0], pro(next, [true, true], was)]),
		new RegExp(`\\(the candidate\\) ran with harness ${root.digest}, not ${next.id}'s ${next.digest}`),
	);
	const more = ranOn(next, { params: { "keep-images": "4", "demos-file": "", "max-turns": "60" } });
	assert.throws(
		() => decide(dir, r, [...main, kept[0], pro(next, [true, true], more)]),
		/: params \(max-turns\); a harness revision of these two folders may differ in harness/,
	);
	assert.equal(readRevision(dir, r).decision, "pending");
	// Under a threshold gate the regressions pair is the one compared.
	const t = decide(dir, revision(0.5, "train_success"), [main[1], ...kept]);
	assert.equal(
		t.reason,
		`libero (train_success): candidate 100.0%, at least the threshold 50.0%; libero-pro (regressions): candidate 100.0% vs parent 50.0%, no regression; ${why}`,
	);
	// Without it no pair is: the values are the declared ones.
	const alone = propose(dir, { kind: "harness", parent: root.id, candidate: next.id, gate: { ...PAIR, type: "train_success" } }); // biome-ignore format: one line
	assert.match(
		decide(dir, alone.id, [main[1]]).reason ?? "",
		/ 50\.0%; the candidate changes the prompt, --demos-file not declared -> "", --keep-images not declared -> 4$/,
	);
});

test("the reason has both values of a flag a folder does not declare where the regressions suite ran with another", () => {
	const { dir } = store("harness", 0);
	const none = folder(dir, {});
	const four = folder(dir, { "keep-images": 4 }, undefined, none);
	/** A report of `h` whose runs had this --keep-images (undefined: their results do not say), on libero or on libero-pro. */
	const ran = (h: Artifact, keep: string | undefined, pro = false) =>
		report(dir, [h.id], [true, true], {
			...(pro ? { suite: "libero-pro" } : {}),
			over: { ...ranOn(h, { params: { "keep-images": keep } }), ...(pro ? { suite: "libero_spatial_swap" } : {}) },
		});
	const changes = (parent: Artifact, candidate: Artifact, evidence: string[], type = "parent_vs_candidate") => {
		const gate = { ...PAIR, type, threshold: 0, regressions_suite: "libero-pro" };
		const r = propose(dir, { kind: "harness", parent: parent.id, candidate: candidate.id, gate, feedback: evidence });
		const d = decide(dir, r.id, evidence);
		assert.equal(d.decision, "accepted");
		return /; the candidate changes (.*); the reports differ in params, harness$/.exec(d.reason ?? "")?.[1];
	};
	const kept = [ran(four, "4"), ran(four, "4", true)];
	// The two parents ran with different values, which neither folder declares for them.
	assert.equal(
		changes(none, four, [...kept, ran(none, "1"), ran(none, "2", true)]),
		"--keep-images 1 (not declared, 2 on the regressions suite libero-pro) -> 4",
	);
	// The same value on both suites is said once.
	assert.equal(
		changes(none, four, [...kept, ran(none, "2"), ran(none, "2", true)]),
		"--keep-images 2 (not declared) -> 4",
	);
	// A candidate that declares the flag no more, whose own runs had two values.
	const other = [ran(none, "1"), ran(none, "2", true)];
	const back = "--keep-images 4 -> 1 (not declared, 2 on the regressions suite libero-pro)";
	assert.equal(changes(four, none, [...kept, ...other]), back);
	// Results that do not say, on one suite or the other.
	assert.equal(
		changes(none, four, [...kept, ran(none, "1"), ran(none, undefined, true)]),
		"--keep-images 1 (not declared, unrecorded on the regressions suite libero-pro) -> 4",
	);
	assert.equal(
		changes(none, four, [...kept, ran(none, undefined), ran(none, "2", true)]),
		"--keep-images not declared (2 on the regressions suite libero-pro) -> 4",
	);
	// Under a threshold gate the parent ran the regressions suite alone, and the candidate both.
	assert.equal(changes(four, none, [kept[1], ...other], "train_success"), back);
	assert.equal(changes(none, four, [...kept, other[1]], "train_success"), "--keep-images 2 (not declared) -> 4");
});

test("a harness record that is no folder reads as before, and is not compared with one", () => {
	const { dir, ids } = store("harness", 2);
	const next = folder(dir, { "max-turns": 100 });
	const cand = report(dir, [next.id], [true, true], { over: ranOn(next, { params: { "max-turns": "100" } }) });
	const parent = report(dir, [ids[0]], [false, true], { over: ranOn(undefined) });
	const mixed = (allowed_diff: string[] = []) =>
		propose(dir, { kind: "harness", parent: ids[0], candidate: next.id, gate: PAIR, allowed_diff }).id;
	assert.throws(
		() => decide(dir, mixed(), [parent, cand]),
		new RegExp(
			`ran under different compositions: harness \\(null -> "${next.digest}"\\); a harness revision may differ in code, params, modules, prompts, code_api, limits, demos, profile$`,
		),
	);
	// The other way round, and with the field allowed: the reason is the one such records always had.
	const back = propose(dir, { kind: "harness", parent: next.id, candidate: ids[1], gate: { ...PAIR, threshold: -1 } });
	assert.throws(
		() => decide(dir, back.id, [cand, report(dir, [ids[1]], [true, true], { over: ranOn(undefined) })]),
		/ran under different compositions: harness \(".*" -> null\); a harness revision may differ in code/,
	);
	assert.equal(
		decide(dir, mixed(["harness"]), [parent, cand]).reason,
		"libero: candidate 100.0% vs parent 50.0%, at least the margin +50.0%; only the candidate solved 1, only the parent 0 (by chance 50.0%)",
	);
	// The folder's own report still has to be of runs that read it.
	const alone = propose(dir, { kind: "harness", candidate: next.id, gate: { ...PAIR, type: "train_success" } });
	const bare = report(dir, [next.id], [true, true], { over: ranOn(undefined) });
	assert.throws(() => decide(dir, alone.id, [bare]), /\(the candidate\) ran with no harness, not harness-/);
	assert.equal(
		decide(dir, alone.id, [cand]).reason,
		"libero (train_success): candidate 100.0%, at least the threshold 50.0%",
	);
	// A tool revision changes a folder's tools: a folder without any, or a record that is no folder, is none's candidate.
	for (const candidate of [next.id, ids[1]])
		assert.throws(
			() => propose(dir, { kind: "tool", candidate, gate: { ...PAIR, type: "train_success" } }),
			new RegExp(`^Error: the candidate ${candidate} is no harness folder with tools \\(tools/<name>\\.py\\), which a tool revision changes$`),
		); // biome-ignore format: one line
	// A record whose files are not all in the store cannot be read, so nothing is decided on it.
	const gone = makeArtifact("harness", { files: { "harness.json": "0".repeat(64) } }, { pipeline: "test" });
	writeArtifact(dir, gone);
	const lost = propose(dir, { kind: "harness", candidate: gone.id, gate: { ...PAIR, type: "train_success" } });
	assert.throws(
		() => decide(dir, lost.id, [report(dir, [gone.id], [true, true])]),
		/the bytes of harness\.json \(0{64}\) are not in/,
	);
	assert.equal(readRevision(dir, lost.id).decision, "pending");
});

const PY = (name: string, body = "return v") => `def ${name}(v):\n    """Doc."""\n    ${body}\n`;
/** A harness folder with these tools (name to source) as a record of `dir`. */
function tooled(dir: string, tools: Record<string, string>, o: { flags?: Record<string, unknown>; prompt?: string } = {}) {
	const at = mkdtempSync(join(tmpdir(), "gate-tools-"));
	writeFileSync(join(at, "harness.json"), JSON.stringify({ flags: o.flags ?? {} }));
	if (o.prompt !== undefined) writeFileSync(join(at, "prompt.md"), o.prompt);
	if (Object.keys(tools).length) mkdirSync(join(at, "tools"));
	for (const [name, source] of Object.entries(tools)) writeFileSync(join(at, "tools", `${name}.py`), source);
	return snapshotLibrary(dir, "harness", at).record;
} // biome-ignore format: one line
/** What the runs with tools recorded besides: how often their programs called each. */
const called = (calls: Record<string, number>, uncounted = 0) => ({ code_tools: { names: Object.keys(calls), calls, uncounted } }); // biome-ignore format: one line

test("a tool revision is kept on runs that read the folder and called a tool it changes", () => {
	const { dir } = store("harness", 0);
	const root = tooled(dir, { pole: PY("pole", "return 1"), gone: PY("gone") });
	const next = tooled(dir, { pole: PY("pole", "return -v"), aim: PY("aim") });
	const r = propose(dir, { kind: "tool", parent: root.id, candidate: next.id, gate: PAIR });
	assert.deepEqual(r.allowed_diff, []);
	const parent = report(dir, [root.id], [false, true], { over: ranOn(root, called({ gone: 4, pole: 4 })) });
	// A report of runs that did not read the candidate, and one whose programs never called what it changes.
	const bare = report(dir, [next.id], [true, true], { over: ranOn(undefined) });
	assert.throws(() => decide(dir, r.id, [parent, bare]), /\(the candidate\) ran with no harness, not harness-/);
	const idle = report(dir, [next.id], [true, true], { over: ranOn(next, called({ aim: 0, pole: 0 })) });
	const uncalled = new RegExp(
		`^Error: ${idle} \\(the candidate\\) has no scored episode that called aim, pole: a tool revision is decided on runs that called a tool it adds or changes`,
	);
	assert.throws(() => decide(dir, r.id, [parent, idle]), uncalled);
	// The parent's calls are the parent's: they say nothing of the candidate's tools.
	const silent = report(dir, [next.id], [true, true], { over: ranOn(next) });
	assert.throws(() => decide(dir, r.id, [parent, silent]), /has no scored episode that called aim, pole/);
	// A count that is no whole number of 0 or more is no count.
	for (const n of [0.5, -1, "3", null, 2 ** 60])
		assert.throws(
			() => decide(dir, r.id, [parent, report(dir, [next.id], [true, true], { over: ranOn(next, called({ pole: n as number })) })]),
			/has no scored episode that called aim, pole/,
			String(n),
		); // biome-ignore format: one line
	assert.equal(readRevision(dir, r.id).decision, "pending");
	const cand = report(dir, [next.id], [true, true], { over: ranOn(next, called({ aim: 0, pole: 3 })) });
	const done = decide(dir, r.id, [parent, cand]);
	assert.equal(done.decision, "accepted");
	assert.equal(
		done.reason,
		"libero: candidate 100.0% vs parent 50.0%, at least the margin +50.0%; only the candidate solved 1, only the parent 0 (by chance 50.0%); the candidate changes neither the prompt nor a flag; the reports differ in harness; the candidate's tools: aim (0 calls in 0 of 2 scored episodes), pole (6 calls in 2 of 2 scored episodes), without gone",
	);
	// The calls decide whether there is evidence, never the verdict: a candidate that called its tool and lost is rejected.
	const worse = tooled(dir, { pole: PY("pole", "return 0"), gone: PY("gone") });
	const lost = propose(dir, { kind: "tool", parent: root.id, candidate: worse.id, gate: PAIR });
	const low = report(dir, [worse.id], [false, false], { over: ranOn(worse, called({ gone: 1, pole: 1 })) });
	const no = decide(dir, lost.id, [parent, low]);
	assert.equal(no.decision, "rejected");
	assert.match(no.reason ?? "", /; the candidate's tools: pole \(2 calls in 2 of 2 scored episodes\)$/);
});

test("a tool revision changes tools/ alone, and one that only removes tools has no call to show", () => {
	const { dir, ids } = store("harness", 1);
	const root = tooled(dir, { pole: PY("pole"), gone: PY("gone") });
	const gate = PAIR;
	for (const [o, what] of [
		[{ prompt: "Lean.\n" }, "prompt\\.md"],
		[{ flags: { "max-turns": 100 } }, "harness\\.json"],
		[{ flags: { "max-turns": 100 }, prompt: "Lean.\n" }, "harness\\.json, prompt\\.md"],
	] as const) {
		const other = tooled(dir, { pole: PY("pole", "return -v") }, o);
		assert.throws(
			() => propose(dir, { kind: "tool", parent: root.id, candidate: other.id, gate }),
			new RegExp(`^Error: ${other.id} differs from its parent ${root.id} in ${what}: a tool revision changes tools/ alone \\(propose a harness revision for the rest\\)$`),
		); // biome-ignore format: one line
		// The same pair is a harness revision's.
		propose(dir, { kind: "harness", parent: root.id, candidate: other.id, gate });
	}
	assert.throws(
		() => propose(dir, { kind: "tool", parent: ids[0], candidate: root.id, gate }),
		new RegExp(`^Error: the parent ${ids[0]} is no harness folder, which a tool revision changes the tools of$`),
	);
	// A parent without tools is a folder all the same: every tool of the candidate is new.
	const empty = folder(dir, {});
	const first = propose(dir, { kind: "tool", parent: empty.id, candidate: root.id, gate });
	const before = report(dir, [empty.id], [false, false], { over: ranOn(empty) });
	const after = report(dir, [root.id], [true, false], { over: ranOn(root, called({ gone: 0, pole: 1 })) });
	assert.match(
		decide(dir, first.id, [before, after]).reason ?? "",
		/; the candidate's tools: gone \(0 calls in 0 of 2 scored episodes\), pole \(2 calls in 2 of 2 scored episodes\)$/,
	);
	// Only removals: no tool of the candidate's is new, so its runs are asked for none.
	const less = tooled(dir, { pole: PY("pole") });
	const drop = propose(dir, { kind: "tool", parent: root.id, candidate: less.id, gate: { ...gate, threshold: 0 } });
	const kept = report(dir, [less.id], [true, false], { over: ranOn(less, called({ pole: 0 })) });
	const done = decide(dir, drop.id, [after, kept]);
	assert.equal(done.decision, "accepted");
	assert.match(
		done.reason ?? "",
		/; the candidate's tools: without gone: it only removes tools, so no call is asked of it$/,
	);
	// Without a parent the gate is a threshold, and the candidate's own runs called its tools.
	const alone = propose(dir, { kind: "tool", candidate: root.id, gate: { ...gate, type: "train_success" } });
	const quiet = report(dir, [root.id], [true, true], { over: ranOn(root, called({ gone: 0, pole: 0 })) });
	assert.throws(() => decide(dir, alone.id, [quiet]), /has no scored episode that called gone, pole/);
	assert.match(
		decide(dir, alone.id, [after]).reason ?? "",
		/^libero \(train_success\): candidate 50\.0%, at least the threshold 50\.0%; the candidate's tools: gone \(0 calls in 0 of 2 scored episodes\), pole \(2 calls in 2 of 2 scored episodes\)$/,
	);
});

test("a harness revision whose folders differ in tools names them and asks for no call; current follows both kinds", () => {
	const { dir } = store("harness", 0);
	const root = tooled(dir, { pole: PY("pole") });
	const tools = tooled(dir, { pole: PY("pole", "return -v") });
	const both = tooled(dir, { pole: PY("pole", "return 2 * v") }, { prompt: "Lean.\n" });
	const one = propose(dir, { kind: "tool", parent: root.id, candidate: tools.id, gate: PAIR });
	const a = report(dir, [root.id], [false, false], { over: ranOn(root, called({ pole: 1 })) });
	const b = report(dir, [tools.id], [true, false], { over: ranOn(tools, called({ pole: 1 })) });
	decide(dir, one.id, [a, b], { now: T(1) });
	const two = propose(dir, { kind: "harness", parent: tools.id, candidate: both.id, gate: PAIR });
	const c = report(dir, [both.id], [true, true], { over: ranOn(both, called({ pole: 0 })) });
	assert.equal(
		decide(dir, two.id, [b, c], { now: T(2) }).reason,
		"libero: candidate 100.0% vs parent 50.0%, at least the margin +50.0%; only the candidate solved 1, only the parent 0 (by chance 50.0%); the candidate changes the prompt; the reports differ in harness; the candidate's tools: pole (0 calls in 0 of 2 scored episodes)",
	);
	// One line of both kinds, whichever the question names: a checkout asks with the record's kind.
	for (const kind of ["harness", "tool"] as const)
		assert.deepEqual(current(dir, kind, root.id), { head: both.id, path: [one.id, two.id], forks: [] });
	assert.deepEqual(current(dir, "memory", root.id), { head: root.id, path: [], forks: [] });
	// Two folders with the same tools say nothing of them.
	const same = tooled(dir, { pole: PY("pole", "return 2 * v") }, { prompt: "Lean more.\n" });
	const three = propose(dir, {
		kind: "harness",
		parent: both.id,
		candidate: same.id,
		gate: { ...PAIR, threshold: -1 },
	});
	const d = report(dir, [same.id], [true, true], { over: ranOn(same) });
	assert.doesNotMatch(decide(dir, three.id, [c, d]).reason ?? "", /tools/);
});

test("a gate on a metric: its name and direction, a threshold in its unit, and only where a rate would be read", () => {
	const { dir, ids } = store();
	const [m0, m1] = ids;
	const gate = (g: object, parent: string | null = m0) =>
		propose(
			dir,
			proposal(m1, { type: "parent_vs_candidate", suite: "libero", episodes: 2, threshold: 0, ...g }, { parent }),
			{ suites: SUITE_IDS },
		);
	// A gate without the new fields is stored as it was, and has the id it had.
	const plain = gate({});
	assert.deepEqual(Object.keys(plain.gate), ["type", "suite", "episodes", "threshold", "regressions_suite"]);
	assert.equal(gate({ metric: undefined, max_lost: undefined }).id, plain.id);
	assert.equal(gate({ metric: null, max_lost: null }).id, plain.id);
	const m = gate({ metric: { better: "lower", name: "env_steps" }, threshold: -250.5, max_lost: 0 });
	assert.deepEqual(m.gate.metric, { name: "env_steps", better: "lower" });
	assert.deepEqual(Object.keys(m.gate.metric ?? {}), ["name", "better"]);
	assert.equal(m.gate.max_lost, 0);
	assert.notEqual(m.id, plain.id);
	assert.deepEqual(readRevision(dir, m.id), m);
	// A threshold in the metric's unit is any finite number; a rate's is held to its range as before.
	assert.equal(gate({ metric: { name: "task_return", better: "higher" }, threshold: 37 }).gate.threshold, 37);
	assert.throws(() => gate({ threshold: 37 }), /threshold from -1 to 1/);
	for (const t of [Number.NaN, Number.POSITIVE_INFINITY, undefined])
		assert.throws(
			() => gate({ metric: { name: "task_return", better: "higher" }, threshold: t }),
			/on a metric needs a threshold, a number in the metric's unit \(how much better/,
		);
	assert.throws(
		() => gate({ type: "train_success", metric: { name: "x", better: "lower" }, threshold: Number.NaN }, null),
		/what the candidate's mean must reach/,
	);
	for (const name of ["", "Return", "9lives", "a-b", "a".repeat(41), 3, undefined])
		assert.throws(() => gate({ metric: { name, better: "higher" } }), /is not a metric's name/);
	assert.equal(gate({ metric: { name: "a".repeat(40), better: "higher" } }).gate.metric?.name.length, 40);
	for (const better of ["up", "", undefined, true])
		assert.throws(() => gate({ metric: { name: "x", better } }), /metric.better is higher or lower/);
	assert.throws(() => gate({ metric: { name: "x", better: "lower", weight: 2 } }), /not weight/);
	for (const bad of ["env_steps", ["env_steps"], 3])
		assert.throws(() => gate({ metric: bad }), /metric is \{name, better\}/);
	for (const type of ["none", "human"])
		assert.throws(
			() => propose(dir, proposal(m1, { type, metric: { name: "x", better: "lower" } }, { parent: m0 })),
			new RegExp(`a ${type} gate takes no metric`),
		);
	assert.throws(() => propose(dir, proposal(m1, { type: "none", max_lost: 0 })), /a none gate takes no max_lost/);
	for (const bad of [-1, 0.5, Number.NaN]) assert.throws(() => gate({ max_lost: bad }), /max_lost is a whole number/);
	assert.throws(
		() => gate({ type: "train_success", threshold: 0.5, max_lost: 1 }, null),
		/a train_success gate takes no max_lost/,
	);
	assert.throws(
		() => gate({ type: "held_out", threshold: 0.5, max_lost: 1 }, null),
		/a held_out gate takes no max_lost/,
	);
});

test("parent_vs_candidate on a metric: the means over the counted episodes, by its direction and the margin", () => {
	const { dir, ids } = store();
	const [m0, m1] = ids;
	const [t, f] = [true, false];
	const steps = (v: number[]) => ({ each: (i: number) => ({ env_steps: v[i], metrics: { err: v[i] / 100 } }) });
	// Fewer steps in three episodes, more in one, one tie: the candidate's mean is 30 lower.
	const parent = report(dir, [m0], [t, t, f, t, t], steps([100, 200, 300, 400, 500]));
	const cand = report(dir, [m1], [t, f, f, t, t], steps([50, 100, 300, 250, 650]));
	const gate = (g: object) =>
		propose(
			dir,
			proposal(
				m1,
				{
					type: "parent_vs_candidate",
					suite: "libero",
					episodes: 5,
					threshold: 30,
					metric: { name: "env_steps", better: "lower" },
					...g,
				},
				{ parent: m0 },
			),
		);
	const said = (how: string) =>
		`libero: mean env_steps (lower is better) candidate 270 vs parent 300, ${how} better; the candidate did better in 3 episodes, the parent in 1`;
	const ok = decide(dir, gate({}).id, [parent, cand]);
	assert.deepEqual(
		[ok.decision, ok.reason],
		[
			"accepted",
			`${said("at least 30")} (by chance 31.3%); success, which this gate does not compare: candidate 60.0% vs parent 80.0%`,
		],
	);
	assert.deepEqual(ok.evidence, [cand, parent]);
	const more = decide(dir, gate({ threshold: 30.5 }).id, [parent, cand]);
	assert.deepEqual(
		[more.decision, more.reason],
		[
			"rejected",
			`${said("less than 30.5")} (by chance 31.3%); success, which this gate does not compare: candidate 60.0% vs parent 80.0%`,
		],
	);
	// The same numbers read the other way: the candidate is 30 worse, and wins one episode to the parent's three.
	const up = decide(dir, gate({ metric: { name: "env_steps", better: "higher" }, threshold: -30 }).id, [parent, cand]);
	assert.deepEqual(
		[up.decision, up.reason],
		[
			"accepted",
			"libero: mean env_steps (higher is better) candidate 270 vs parent 300, at least -30 better; the candidate did better in 1 episodes, the parent in 3 (by chance 93.8%); success, which this gate does not compare: candidate 60.0% vs parent 80.0%",
		],
	);
	assert.equal(
		decide(dir, gate({ metric: { name: "env_steps", better: "higher" }, threshold: 0 }).id, [parent, cand]).decision,
		"rejected",
	);
	// The sign test under a metric, and a metric of the episodes' own `metrics`.
	const strict = decide(dir, gate({ max_chance: 0.05 }).id, [parent, cand]);
	assert.deepEqual(
		[strict.decision, strict.reason],
		[
			"rejected",
			`${said("at least 30")} (by chance 31.3%, more than the 5.0% allowed); success, which this gate does not compare: candidate 60.0% vs parent 80.0%`,
		],
	);
	const err = decide(dir, gate({ metric: { name: "err", better: "lower" }, threshold: 0.3 }).id, [parent, cand]);
	assert.match(
		err.reason ?? "",
		/^libero: mean err \(lower is better\) candidate 2\.7 vs parent 3, at least 0\.3 better; /,
	);
	assert.equal(err.decision, "accepted");
	// max_lost counts successes whatever the metric: the parent solved episode 1 and the candidate did not.
	const none = decide(dir, gate({ max_lost: 0 }).id, [parent, cand]);
	assert.deepEqual(
		[none.decision, none.reason],
		[
			"rejected",
			`${said("at least 30")} (by chance 31.3%); success, which this gate does not compare: candidate 60.0% vs parent 80.0%; the parent solved 1 the candidate did not, more than the 0 allowed`,
		],
	);
	const one = decide(dir, gate({ max_lost: 1 }).id, [parent, cand]);
	assert.match(one.reason ?? "", /; the parent solved 1 the candidate did not, at most the 1 allowed$/);
	assert.equal(one.decision, "accepted");
});

test("max_lost without a metric rejects a candidate that fails what its parent solved, whatever the rates", () => {
	const { dir, ids } = store();
	const [m0, m1] = ids;
	const [t, f] = [true, false];
	const parent = report(dir, [m0], [t, f, f, f]);
	const cand = report(dir, [m1], [f, t, t, t]);
	const gate = (max_lost?: number) =>
		propose(
			dir,
			proposal(
				m1,
				{ type: "parent_vs_candidate", suite: "libero", episodes: 4, threshold: 0, max_lost },
				{ parent: m0 },
			),
		);
	const said =
		"libero: candidate 75.0% vs parent 25.0%, at least the margin +0.0%; only the candidate solved 3, only the parent 1 (by chance 31.3%)";
	assert.deepEqual(decide(dir, gate().id, [parent, cand]).reason, said);
	const kept = decide(dir, gate(0).id, [parent, cand]);
	assert.deepEqual(
		[kept.decision, kept.reason],
		["rejected", `${said}; the parent solved 1 the candidate did not, more than the 0 allowed`],
	);
	const loose = decide(dir, gate(1).id, [parent, cand]);
	assert.deepEqual(
		[loose.decision, loose.reason],
		["accepted", `${said}; the parent solved 1 the candidate did not, at most the 1 allowed`],
	);
});

test("a metric gate decides nothing on an episode without the number, and counts what a rate counts", () => {
	const { dir, ids } = store();
	const [m0, m1] = ids;
	const [t, f] = [true, false];
	const gate = (g: object, parent: string | null = m0) =>
		propose(
			dir,
			proposal(
				m1,
				{
					type: "parent_vs_candidate",
					suite: "libero",
					episodes: 2,
					threshold: 0,
					metric: { name: "err", better: "lower" },
					...g,
				},
				{ parent },
			),
		);
	const err = (v: (number | null)[]) => ({ each: (i: number) => (v[i] === null ? {} : { metrics: { err: v[i] } }) });
	const parent = report(dir, [m0], [t, f, t], err([3, 2, 1]));
	const cand = report(dir, [m1], [t, t, t], err([1, null, 1]));
	const pending = (id: string, evidence: string[], why: RegExp) => {
		assert.throws(() => decide(dir, id, evidence), why);
		assert.equal(readRevision(dir, id).decision, "pending");
	};
	pending(
		gate({}).id,
		[parent, cand],
		new RegExp(`${cand} \\(the candidate\\): the episode libero_spatial_t1_s0 has no err, the gate's metric`),
	);
	const bare = report(dir, [m0], [t, f, t]);
	const full = report(dir, [m1], [t, t, t], err([1, 1, 1]));
	pending(
		gate({}).id,
		[bare, full],
		new RegExp(`${bare} \\(the parent\\): the episode libero_spatial_t0_s0 has no err`),
	);
	// An episode's own number that the run did not record is none either.
	const free = { each: () => ({ cost_usd: null }) };
	pending(
		gate({ metric: { name: "cost_usd", better: "lower" } }).id,
		[report(dir, [m0], [t, f, t], free), report(dir, [m1], [t, t, t])],
		/the episode libero_spatial_t0_s0 has no cost_usd, the gate's metric/,
	);
	// An episode no split of the suite claims is in neither mean, as it is in neither rate: its missing number is no matter.
	const stray = (v: (number | null)[]) => ({
		each: (i: number) => ({
			...(v[i] === null ? {} : { metrics: { err: v[i] } }),
			...(i === 2 ? { suite: "elsewhere", split: "elsewhere" } : {}),
		}),
	});
	const one = report(dir, [m0], [t, f, t], stray([3, 2, null]));
	const two = report(dir, [m1], [t, t, t], stray([1, 3, 100]));
	const d = decide(dir, gate({}).id, [one, two]);
	assert.deepEqual(
		[d.decision, d.reason],
		[
			"accepted",
			"libero: mean err (lower is better) candidate 2 vs parent 2.5, at least 0 better; the candidate did better in 1 episodes, the parent in 1 (by chance 75.0%); success, which this gate does not compare: candidate 100.0% vs parent 50.0%",
		],
	);
	// A threshold gate: the candidate's mean against the threshold, by the direction.
	const alone = (g: object) => gate({ type: "train_success", ...g }, null);
	const low = decide(dir, alone({ threshold: 1 }).id, [full]);
	assert.deepEqual(
		[low.decision, low.reason],
		["accepted", "libero (train_success): mean err (lower is better) candidate 1, at most the threshold 1"],
	);
	const lower = decide(dir, alone({ threshold: 0.9 }).id, [full]);
	assert.deepEqual(
		[lower.decision, lower.reason],
		["rejected", "libero (train_success): mean err (lower is better) candidate 1, above the threshold 0.9"],
	);
	const high = (threshold: number) =>
		decide(dir, alone({ type: "held_out", metric: { name: "err", better: "higher" }, threshold }).id, [full]);
	assert.deepEqual(
		high(1).reason,
		"libero (held_out): mean err (higher is better) candidate 1, at least the threshold 1",
	);
	const over = high(1.5);
	assert.deepEqual(
		[over.decision, over.reason],
		["rejected", "libero (held_out): mean err (higher is better) candidate 1, below the threshold 1.5"],
	);
	pending(alone({ threshold: 7 }).id, [cand], /the episode libero_spatial_t1_s0 has no err/);
});

test("a regressions suite under a metric: the candidate's mean there is not worse than its parent's", () => {
	const { dir, ids } = store();
	const [m0, m1] = ids;
	const err = (v: number[]) => ({ each: (i: number) => ({ metrics: { err: v[i] } }) });
	const on = (id: string, v: number[], suite: string) =>
		report(dir, [id], [true, true], {
			...err(v),
			suite,
			...(suite === "libero-pro" ? { over: { suite: "libero_spatial_swap" } } : {}),
		});
	const gate = () =>
		propose(
			dir,
			proposal(
				m1,
				{
					type: "parent_vs_candidate",
					suite: "libero",
					episodes: 2,
					threshold: 1,
					metric: { name: "err", better: "lower" },
					regressions_suite: "libero-pro",
				},
				{ parent: m0 },
			),
			{ suites: SUITE_IDS },
		);
	const main = [on(m0, [4, 4], "libero"), on(m1, [2, 2], "libero")];
	const held = decide(dir, gate().id, [...main, on(m0, [3, 3], "libero-pro"), on(m1, [3, 3], "libero-pro")]);
	assert.equal(held.decision, "accepted");
	assert.match(held.reason ?? "", /; libero-pro \(regressions\): mean err candidate 3 vs parent 3, no regression$/);
	const { dir: d2, ids: i2 } = store();
	const again = (id: string, v: number[], suite: string) =>
		report(d2, [id], [true, true], {
			...err(v),
			suite,
			...(suite === "libero-pro" ? { over: { suite: "libero_spatial_swap" } } : {}),
		});
	const r2 = propose(
		d2,
		proposal(
			i2[1],
			{
				type: "parent_vs_candidate",
				suite: "libero",
				episodes: 2,
				threshold: 1,
				metric: { name: "err", better: "lower" },
				regressions_suite: "libero-pro",
			},
			{ parent: i2[0] },
		),
	);
	const worse = decide(d2, r2.id, [
		again(i2[0], [4, 4], "libero"),
		again(i2[1], [2, 2], "libero"),
		again(i2[0], [3, 3], "libero-pro"),
		again(i2[1], [3, 3.5], "libero-pro"),
	]);
	assert.equal(worse.decision, "rejected");
	assert.match(worse.reason ?? "", /mean err candidate 3\.25 vs parent 3, a regression$/);
});

test("an eval cell's metrics are finite numbers by name, refused otherwise, and absent from a report without any", () => {
	const build = (metrics: unknown) =>
		buildReport(
			evalDir({ libero_spatial_t0_s0: result({ task: 0, ...(metrics === undefined ? {} : { metrics }) }) }),
		);
	assert.ok(!("metrics" in build(undefined).episodes[0]));
	assert.ok(!("metrics" in build(null).episodes[0]));
	assert.ok(!("metrics" in build({}).episodes[0]));
	assert.deepEqual(build({ b: 2, a: -0.5 }).episodes[0].metrics, { a: -0.5, b: 2 });
	assert.deepEqual(Object.keys(build({ b: 2, a: -0.5 }).episodes[0].metrics ?? {}), ["a", "b"]);
	assert.throws(() => build({ Err: 1 }), /libero_spatial_t0_s0: metrics names "Err", which is no metric's name/);
	assert.throws(() => build({ err: "1" }), /libero_spatial_t0_s0: metrics.err is not a finite number/);
	assert.throws(() => build({ err: null }), /metrics.err is not a finite number/);
	assert.throws(() => build([1]), /metrics is not an object of numbers by name/);
	assert.throws(() => build(3), /metrics is not an object of numbers by name/);
});

test("gate.mjs takes --metric with --better and --max-lost", () => {
	const { dir, ids } = store();
	const [m0, m1] = ids;
	const gate = (...args: string[]) =>
		spawnSync(process.execPath, [GATE, ...args, "--store", dir], {
			encoding: "utf8",
			env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "" },
		});
	const base = ["propose", "--kind", "memory", "--parent", m0, "--candidate", m1, "--gate", "parent_vs_candidate"];
	const p = (...more: string[]) => gate(...base, "--suite", "libero", "--episodes", "2", "--threshold", "25", ...more);
	const made = p("--metric", "env_steps", "--better", "lower", "--max-lost", "0");
	assert.equal(made.status, 0, made.stderr);
	const r = JSON.parse(made.stdout);
	assert.deepEqual(
		[r.gate.metric, r.gate.max_lost, r.gate.threshold],
		[{ name: "env_steps", better: "lower" }, 0, 25],
	);
	for (const half of [
		["--metric", "env_steps"],
		["--better", "lower"],
	]) {
		const bad = p(...half);
		assert.equal(bad.status, 1);
		assert.match(bad.stderr, /--metric and --better \(higher or lower\) go together/);
	}
	assert.match(p("--metric", "env_steps", "--better", "less").stderr, /metric.better is higher or lower/);
	assert.match(p("--max-lost", "x").stderr, /--max-lost x is not a number/);
	assert.match(p().stderr, /threshold from -1 to 1/);
	const steps = (v: number[]) => ({ each: (i: number) => ({ env_steps: v[i] }) });
	const parent = report(dir, [m0], [true, true], steps([100, 100]));
	const cand = report(dir, [m1], [true, true], steps([70, 80]));
	const d = gate("decide", r.id, "--evidence", parent, "--evidence", cand);
	assert.equal(d.status, 0, d.stderr);
	assert.match(
		JSON.parse(d.stdout).reason,
		/mean env_steps \(lower is better\) candidate 75 vs parent 100, at least 25 better/,
	);
});
