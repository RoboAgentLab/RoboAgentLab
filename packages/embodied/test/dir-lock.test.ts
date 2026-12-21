import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, utimesSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { mergeMemory } from "../src/capabilities/memory/corpus.ts";
import { locked } from "../src/infra/dir-lock.ts";
import { appendPreference, readPreferences } from "../src/infra/preferences.ts";

const MINUTE = 60_000;

function tmp(t: { after: (f: () => void) => void }) {
	const d = mkdtempSync(join(tmpdir(), "dir-lock-"));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
}

/** A lock directory at `path` as a holder that took it `minutes` ago left it. */
function heldSince(path: string, minutes: number) {
	mkdirSync(path);
	const then = new Date(Date.now() - minutes * MINUTE);
	utimesSync(path, then, then);
}

/**
 * Whether `work` settles within `ms`. One that does not is waiting on the lock at `lock`: the lock is removed so
 * that it ends, and the test does not hang on it.
 */
async function settles<T>(work: Promise<T>, lock: string, ms: number): Promise<boolean> {
	let timer: NodeJS.Timeout | undefined;
	const late = new Promise<false>((done) => {
		timer = setTimeout(() => done(false), ms);
	});
	const settled = await Promise.race([work.then(() => true as const), late]);
	clearTimeout(timer);
	if (!settled) {
		rmSync(lock, { recursive: true, force: true });
		await work;
	}
	return settled;
}

test("a lock its holder left over five minutes ago is taken over; a younger one is waited for", async (t) => {
	const d = tmp(t);
	const lock = join(d, "x.lock.d");
	// A holder that died: nobody will ever remove its lock, so a writer that only waited would wait for ever.
	heldSince(lock, 6);
	let ran = 0;
	assert.equal(
		await settles(
			locked(lock, () => ++ran),
			lock,
			5000,
		),
		true,
		"the stale lock was not taken over",
	);
	assert.equal(ran, 1);
	assert.ok(!existsSync(lock));
	// A holder four minutes in may still be working: its lock stands until it lets go.
	heldSince(lock, 4);
	assert.equal(
		await settles(
			locked(lock, () => ++ran),
			lock,
			700,
		),
		false,
		"a live lock was taken over",
	);
	assert.equal(ran, 2);
	// A stale lock goes with what its holder left in it.
	heldSince(lock, 6);
	writeFileSync(join(lock, "left"), "");
	const then = new Date(Date.now() - 6 * MINUTE);
	utimesSync(lock, then, then);
	assert.equal(
		await settles(
			locked(lock, () => ++ran),
			lock,
			5000,
		),
		true,
	);
	assert.deepEqual(readdirSync(d), []);
});

test("an append to a user's preferences goes through a lock a dead writer left, and waits for a live one", async (t) => {
	const d = tmp(t);
	const lock = join(d, "alice.json.lock.d");
	const add = (text: string) =>
		appendPreference(d, "alice", { text, added: "2026-12-21T10:00:00.000Z", source: "operator" });
	heldSince(lock, 6);
	assert.equal(await settles(add("books go on the shelf"), lock, 5000), true, "the stale lock was not taken over");
	assert.deepEqual(readdirSync(d), ["alice.json"]);
	heldSince(lock, 4);
	assert.equal(await settles(add("mugs go in the sink"), lock, 700), false, "a live lock was taken over");
	assert.equal(readPreferences(d, "alice").preferences.length, 2);
});

test("a merge into the memory library goes through a lock a dead merge left, and waits for a live one", async (t) => {
	const root = join(tmp(t), "library");
	const run = tmp(t);
	const lock = join(root, "_internal", "merge.lock.d");
	const draft = (cell: string) => {
		const inbox = join(root, "_internal", "inbox", cell);
		mkdirSync(inbox, { recursive: true });
		writeFileSync(
			join(inbox, `new_global_primitive_${cell}.md`),
			`---\nid: ${cell}\nscope: global\nkind: primitive\ntitle: Lift before carrying\napplies_when: "after pi0_pick: carry"\nconfidence: single-shot\nevidence:\n  cells: [${cell}]\n  attempts: 1\n---\n\nLift.\n`,
		);
	};
	draft("c1");
	heldSince(lock, 6);
	const first = mergeMemory(root, "c1", run, false);
	assert.equal(await settles(first, lock, 5000), true, "the stale lock was not taken over");
	assert.deepEqual([(await first).global, (await first).skipped], [1, []]);
	assert.ok(existsSync(join(root, "global", "c1.md")));
	assert.ok(!existsSync(lock));
	draft("c2");
	heldSince(lock, 4);
	const second = mergeMemory(root, "c2", run, false);
	// Nothing of the second cell is published while the other merge holds the lock.
	const waited = new Promise<boolean>((done) =>
		setTimeout(() => done(existsSync(join(root, "global", "c2.md"))), 500),
	);
	assert.equal(await waited, false);
	assert.equal(await settles(second, lock, 300), false, "a live lock was taken over");
	assert.equal((await second).global, 1);
});
