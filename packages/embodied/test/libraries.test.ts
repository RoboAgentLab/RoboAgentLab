import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
	chmodSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	rmSync,
	statSync,
	symlinkSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { decide, judge, propose } from "../src/infra/gate.ts";
import {
	checkoutLibrary,
	fileLibraryDigest,
	libraryDiff,
	libraryDigest,
	readLibraryRecord,
	snapshotLibrary,
} from "../src/infra/libraries.ts";
import { digestOf, makeArtifact, writeArtifact } from "../src/infra/records.ts";

const LIBRARY = fileURLToPath(new URL("../src/scripts/library.mjs", import.meta.url));
const sha = (s: string) => createHash("sha256").update(s).digest("hex");
const tmp = (p: string) => mkdtempSync(join(tmpdir(), p));

/** A directory holding `files` (path -> text). */
function tree(files: Record<string, string>, root = tmp("lib-")) {
	for (const [rel, text] of Object.entries(files)) {
		mkdirSync(dirname(join(root, rel)), { recursive: true });
		writeFileSync(join(root, rel), text);
	}
	return root;
}

const MEMORY = {
	"MEMORY.md": "# index\n",
	"global/bowl.md": "lift the bowl by its rim\n",
	"suite/spatial.md": "same\n",
	"task_only/t0_recipe.jsonl": '{"action":"pick"}\n',
	"_internal/inbox/t0/draft.md": "a draft\n",
};

test("a memory record holds every file but _internal/, by digest; its digest is the one a run records", () => {
	const store = tmp("store-");
	const lib = tree(MEMORY);
	const { record, existed } = snapshotLibrary(store, "memory", lib);
	assert.equal(existed, false);
	assert.deepEqual(record.body.files, {
		"MEMORY.md": sha("# index\n"),
		"global/bowl.md": sha("lift the bowl by its rim\n"),
		"suite/spatial.md": sha("same\n"),
		"task_only/t0_recipe.jsonl": sha('{"action":"pick"}\n'),
	});
	assert.equal(libraryDigest(lib, "memory"), record.digest);
	assert.equal(record.produced_by.pipeline, "snapshot");
	// Each content once in blobs/, under its digest.
	assert.deepEqual(readdirSync(join(store, "blobs")).sort(), Object.values(record.body.files).sort());
	// The explorer's working state is no content; a library file is.
	writeFileSync(join(lib, "_internal", "inbox", "t0", "draft.md"), "another draft\n");
	assert.equal(libraryDigest(lib, "memory"), record.digest);
	// Only the top-level _internal/ is: one inside a tier is content.
	mkdirSync(join(lib, "global", "_internal"));
	writeFileSync(join(lib, "global", "_internal", "kept.md"), "kept\n");
	assert.notEqual(libraryDigest(lib, "memory"), record.digest);
	rmSync(join(lib, "global", "_internal"), { recursive: true });
	assert.equal(libraryDigest(lib, "memory"), record.digest);
	writeFileSync(join(lib, "global", "bowl.md"), "lift the bowl by its base\n");
	assert.notEqual(libraryDigest(lib, "memory"), record.digest);
	// A program library has no such part; a missing library is an empty one.
	assert.notEqual(libraryDigest(lib, "skill"), libraryDigest(lib, "memory"));
	assert.equal(libraryDigest(join(lib, "nothing"), "memory"), digestOf({ files: {} }));
	// The same library again is the stored record; its child names it.
	writeFileSync(join(lib, "global", "bowl.md"), "lift the bowl by its rim\n");
	assert.equal(snapshotLibrary(store, "memory", lib).existed, true);
	writeFileSync(join(lib, "global", "plate.md"), "slide the plate\n");
	const child = snapshotLibrary(store, "memory", lib, { parents: [record.id], pipeline: "evo/memory" }).record;
	assert.deepEqual([child.parents, child.produced_by.pipeline], [[record.id], "evo/memory"]);
	assert.throws(
		() => snapshotLibrary(store, "memory", lib, { parents: ["memory-0000000000000000"] }),
		/parent memory-0000000000000000 is not in/,
	);
	assert.throws(() => snapshotLibrary(store, "memory", join(lib, "nothing")), /no such directory/);
	// The one file --flash-plan names is a one-file library.
	const plans = tree({ "t0_plan.json": "{}\n" });
	assert.equal(fileLibraryDigest(join(plans, "t0_plan.json")), snapshotLibrary(store, "skill", plans).record.digest);
});

test("a library holds files only: a link is refused by a snapshot and named in the digest", () => {
	const store = tmp("store-");
	const lib = tree({ "global/a.md": "a\n" });
	const plain = libraryDigest(lib, "memory");
	symlinkSync(join(lib, "global", "a.md"), join(lib, "global", "b.md"));
	assert.throws(
		() => snapshotLibrary(store, "memory", lib),
		/holds global\/b\.md \(link\): a memory record holds regular files only/,
	);
	const linked = libraryDigest(lib, "memory");
	assert.notEqual(linked, plain);
	assert.notEqual(linked, digestOf({ files: { "global/a.md": sha("a\n"), "global/b.md": sha("a\n") } }));
	assert.equal(existsSync(join(store, "memory")), false);
});

test("a checkout is the record's files: shared and read-only, verified when handed out again, or a writable copy", () => {
	const store = tmp("store-");
	const lib = tree(MEMORY);
	const { record } = snapshotLibrary(store, "memory", lib);
	const first = checkoutLibrary(store, record.id);
	assert.deepEqual(first, { dir: join(store, "checkouts", record.id), reused: false });
	assert.equal(libraryDigest(first.dir, "memory"), record.digest);
	assert.equal(existsSync(join(first.dir, "_internal")), false);
	assert.equal(statSync(join(first.dir, "global", "bowl.md")).mode & 0o222, 0);
	assert.deepEqual(checkoutLibrary(store, record.id), { ...first, reused: true });
	// A changed checkout is not handed out.
	chmodSync(join(first.dir, "global", "bowl.md"), 0o644);
	writeFileSync(join(first.dir, "global", "bowl.md"), "edited\n");
	writeFileSync(join(first.dir, "global", "new.md"), "new\n");
	symlinkSync(join(first.dir, "MEMORY.md"), join(first.dir, "suite", "index.md"));
	assert.throws(
		() => checkoutLibrary(store, record.id),
		/is not memory-[0-9a-f]{16} any more \(changed global\/bowl\.md; extra global\/new\.md; not a file: suite\/index\.md \(link\)\): remove it and check out again/,
	);
	assert.deepEqual(libraryDiff(first.dir, "memory", record.body.files), [
		"changed global/bowl.md",
		"extra global/new.md",
		"not a file: suite/index.md (link)",
	]);
	// A working copy: writable, in a new or empty directory only.
	const work = join(tmp("work-"), "copy");
	assert.deepEqual(checkoutLibrary(store, record.id, work), { dir: work, reused: false });
	assert.notEqual(statSync(join(work, "MEMORY.md")).mode & 0o200, 0);
	assert.equal(libraryDigest(work, "memory"), record.digest);
	assert.throws(() => checkoutLibrary(store, record.id, work), /exists and is not an empty directory/);
	const empty = tmp("empty-");
	assert.equal(checkoutLibrary(store, record.id, empty).dir, empty);
	assert.deepEqual(libraryDiff(empty, "memory", record.body.files), []);
});

test("a library record that leaves its directory, names _internal/, or lacks its bytes is not checked out", () => {
	const store = tmp("store-");
	const stored = (body: unknown, kind: "memory" | "skill" = "memory") => {
		const a = makeArtifact(kind, body, { pipeline: "test" });
		writeArtifact(store, a);
		return a.id;
	};
	const h = sha("x");
	for (const [body, why] of [
		[{ files: { "../escape.md": h } }, /"\.\.\/escape\.md" is no path inside a library/],
		[{ files: { "/abs.md": h } }, /is no path inside a library/],
		[{ files: { "a//b.md": h } }, /is no path inside a library/],
		[{ files: { "a\\b.md": h } }, /is no path inside a library/],
		[{ files: { "_internal/x.md": h } }, /_internal\/x\.md is no content of a memory library/],
		[{ files: { "a.md": "nothex" } }, /a\.md has no sha256 digest/],
		[{ notes: [] }, /its body has no files/],
	] as const) {
		const id = stored(body);
		assert.throws(() => checkoutLibrary(store, id), why);
		assert.throws(() => readLibraryRecord(store, id), why);
	}
	// A program library may hold an _internal/ of its own.
	assert.equal(readLibraryRecord(store, stored({ files: { "_internal/x.md": h } }, "skill")).kind, "skill");
	assert.throws(() => checkoutLibrary(store, stored({ n: 1 }, "memory")), /its body has no files/);
	const report = makeArtifact("eval_report", { n: 1 }, { pipeline: "test" });
	writeArtifact(store, report);
	assert.throws(() => checkoutLibrary(store, report.id), /is not a library record \(memory or skill or harness\)/);
	// Bytes missing or damaged: nothing is left behind.
	const missing = stored({ files: { "a.md": h } });
	assert.throws(() => checkoutLibrary(store, missing), /the bytes of a\.md \([0-9a-f]{64}\) are not in/);
	assert.equal(existsSync(join(store, "checkouts", missing)), false);
	const lib = tree({ "a.md": "a\n" });
	const { record } = snapshotLibrary(store, "memory", lib);
	const blob = join(store, "blobs", sha("a\n"));
	chmodSync(blob, 0o644);
	writeFileSync(blob, "b\n");
	assert.throws(() => checkoutLibrary(store, record.id), /does not hold the bytes its name says/);
	assert.deepEqual(readdirSync(join(store, "checkouts")), []);
	assert.throws(() => snapshotLibrary(store, "memory", lib), /does not hold the bytes its name says/);
});

test("library.mjs snapshots, checks out the current library of a root, digests and diffs", () => {
	const store = tmp("store-");
	const run = (...args: string[]) =>
		spawnSync(process.execPath, [LIBRARY, ...args], {
			encoding: "utf8",
			env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: store },
		});
	const lib = tree(MEMORY);
	const s0 = run("snapshot", lib, "--kind", "memory");
	assert.equal(s0.status, 0, s0.stderr);
	const root = JSON.parse(s0.stdout).id as string;
	assert.match(s0.stderr, new RegExp(`^stored ${root} in ${store}`));
	assert.match(run("snapshot", lib, "--kind", "memory").stderr, /^already stored/);
	// An explorer's working copy, changed, is the candidate; the gate accepts it.
	const work = join(tmp("work-"), "copy");
	const co = run("checkout", root, "--to", work);
	assert.equal(co.stdout.trim(), work, co.stderr);
	writeFileSync(join(work, "global", "plate.md"), "slide the plate\n");
	const s1 = run("snapshot", work, "--kind", "memory", "--parent", root, "--pipeline", "evo/memory");
	const cand = JSON.parse(s1.stdout).id as string;
	assert.deepEqual(JSON.parse(s1.stdout).parents, [root]);
	assert.equal(run("checkout", root, "--current").stdout.trim(), join(store, "checkouts", root));
	const r = propose(store, { kind: "memory", parent: root, candidate: cand, gate: { type: "none" } });
	decide(store, r.id, []);
	const cur = run("checkout", root, "--current");
	assert.equal(cur.status, 0, cur.stderr);
	assert.equal(cur.stdout.trim(), join(store, "checkouts", cand));
	assert.match(cur.stderr, new RegExp(`current memory: ${cand} \\(1 accepted revisions from ${root}\\)`));
	assert.equal(readFileSync(join(cur.stdout.trim(), "global", "plate.md"), "utf8"), "slide the plate\n");
	// What a run on it records, and how a directory differs from a record.
	assert.equal(run("digest", cur.stdout.trim(), "--kind", "memory").stdout.trim(), JSON.parse(s1.stdout).digest);
	assert.equal(run("diff", work, cand).status, 0);
	writeFileSync(join(work, "MEMORY.md"), "changed\n");
	const d = run("diff", work, cand);
	assert.deepEqual([d.status, d.stdout], [2, "changed MEMORY.md\n"]);
	// Refusals: exit 1 with the reason.
	for (const [args, why] of [
		[["snapshot", lib], /--kind must be memory or skill/],
		[["snapshot", lib, "--kind", "weights"], /--kind must be memory or skill/],
		[["checkout"], /usage: library\.mjs/],
		[["checkout", "eval_report-0000000000000000", "--current"], /is not a library record/],
		[["frobnicate"], /usage: library\.mjs/],
	] as const) {
		const x = run(...args);
		assert.equal(x.status, 1, x.stdout);
		assert.match(x.stderr, why);
	}
	const none = spawnSync(process.execPath, [LIBRARY, "snapshot", lib, "--kind", "memory"], {
		encoding: "utf8",
		env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "" },
	});
	assert.equal(none.status, 1);
	assert.match(none.stderr, /no record store/);
});

test("a harness's tools are checked out with it, and --current follows a tool revision as it does a harness one", () => {
	const store = mkdtempSync(join(tmpdir(), "lib-tools-"));
	const make = (body: string) => {
		const dir = mkdtempSync(join(tmpdir(), "lib-tools-h-"));
		writeFileSync(join(dir, "harness.json"), '{"flags": {}}');
		mkdirSync(join(dir, "tools"));
		writeFileSync(join(dir, "tools", "pole.py"), `def pole(o):\n    """Left or right."""\n    return ${body}\n`);
		return snapshotLibrary(store, "harness", dir).record;
	};
	const [root, next] = [make("1"), make("0")];
	const out = checkoutLibrary(store, next.id).dir;
	assert.equal(readFileSync(join(out, "tools", "pole.py"), "utf8"), 'def pole(o):\n    """Left or right."""\n    return 0\n');
	assert.equal(libraryDigest(out, "harness"), next.digest);
	const r = propose(store, { kind: "tool", parent: root.id, candidate: next.id, gate: { type: "human" } });
	judge(store, r.id, { accept: true, by: "a reviewer", reason: "read it" });
	const script = fileURLToPath(new URL("../src/scripts/library.mjs", import.meta.url));
	const cur = spawnSync(process.execPath, ["--experimental-strip-types", script, "checkout", root.id, "--current", "--store", store], { encoding: "utf8" });
	assert.equal(cur.status, 0, cur.stderr);
	assert.equal(cur.stdout.trim(), out);
	assert.match(cur.stderr, new RegExp(`^current harness: ${next.id} \\(1 accepted revisions from ${root.id}\\)`));
}); // biome-ignore format: long lines
