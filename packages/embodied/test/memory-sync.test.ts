import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
	chmodSync,
	closeSync,
	existsSync,
	lstatSync,
	mkdirSync,
	mkdtempSync,
	openSync,
	readdirSync,
	readFileSync,
	rmSync,
	symlinkSync,
	writeFileSync,
} from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { type TestContext, test } from "node:test";
import { syncMemory } from "../src/capabilities/memory/sync.ts";

const blob = (text: string) =>
	createHash("sha1")
		.update(`blob ${Buffer.byteLength(text)}\0`)
		.update(text)
		.digest("hex");

type Hub = { url: string; close: () => void; requested: string[] };

/**
 * A stand-in for the HF API: one revision (sha abc123, whatever revision is asked) listing `remote` (by default
 * `toy/MEMORY.md` and `toy/task_only/a.json`). A file is served after `delay` ms, or answers HTTP 500 when `fail`
 * names it; `served` runs before its bytes are sent. `requested` lists the files asked for, in order.
 */
async function fakeHub(
	remote: Record<string, string> = { "toy/MEMORY.md": "# memory\n", "toy/task_only/a.json": "{}\n" },
	o: { served?: (name: string) => void; fail?: string[]; delay?: (name: string) => number } = {},
): Promise<Hub> {
	const requested: string[] = [];
	const server = createServer((req, res) => {
		if (req.url?.startsWith("/api/datasets/")) {
			const siblings = Object.entries(remote).map(([rfilename, text]) => ({ rfilename, blobId: blob(text) }));
			res.end(JSON.stringify({ sha: "abc123", siblings }));
			return;
		}
		const name = decodeURIComponent(req.url?.split("/resolve/abc123/")[1] ?? "");
		requested.push(name);
		if (o.fail?.includes(name)) {
			res.writeHead(500).end();
			return;
		}
		if (!(name in remote)) {
			res.writeHead(404).end();
			return;
		}
		setTimeout(() => {
			o.served?.(name);
			res.end(remote[name]);
		}, o.delay?.(name) ?? 0);
	});
	await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
	return {
		url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
		close: () => {
			server.closeAllConnections();
			server.close();
		},
		requested,
	};
}

/**
 * The environment of a sync from `hub` into the library `toy` of a new directory, pinned to `revision` (true:
 * abc123) or not; the hub is closed and the environment restored after `t`.
 */
function useHub(t: TestContext, hub: Hub, revision: boolean | string) {
	const env = { ...process.env };
	t.after(() => {
		hub.close();
		process.env = env;
	});
	process.env.HF_ENDPOINT = hub.url;
	delete process.env.HF_HUB_OFFLINE;
	if (revision) process.env.PI_EMBODIED_MEMORY_REVISION = revision === true ? "abc123" : revision;
	else delete process.env.PI_EMBODIED_MEMORY_REVISION;
	const base = mkdtempSync(join(tmpdir(), "memsync-"));
	// Best effort: a test that locks a directory unlocks it in a later hook.
	t.after(() => {
		try {
			rmSync(base, { recursive: true, force: true });
		} catch {}
	});
	return { base, root: join(base, "toy") };
}

/** syncMemory's log lines for `root`. */
async function sync(root: string) {
	const logs: string[] = [];
	await syncMemory(root, (m) => logs.push(m), "RLinf/test");
	return logs;
}

/** What the entry at `path` is, a link not followed. */
const kind = (path: string) => {
	try {
		const e = lstatSync(path);
		if (e.isSymbolicLink()) return "link";
		return e.isDirectory() ? "directory" : e.isFile() ? "file" : e.isFIFO() ? "fifo" : "other";
	} catch {
		return "none";
	}
};

const notSynced = (root: string, n: number, links: string, files: string) =>
	`${n} file(s) of 'toy' not synced into ${root}: their way passes a link (${links}), and the sync writes nothing through one: ${files}`;
const removed = (root: string, n: number, links: string) =>
	`removed ${n} link(s) from ${root}, as revision abc123 has none there; nothing was removed through them: ${links}`;

for (const pinned of [true, false]) {
	const a = pinned ? "a pinned" : "an unpinned";
	test(`${a} sync ${pinned ? "removes" : "keeps"} files the revision lacks`, async (t) => {
		const { root } = useHub(t, await fakeHub(), pinned);
		mkdirSync(join(root, "results", "_internal"), { recursive: true });
		mkdirSync(join(root, "_internal", "inbox"), { recursive: true });
		writeFileSync(join(root, "results", "old.json"), "stale");
		// Neither a file nor a link: the clean-up leaves it.
		execFileSync("mkfifo", [join(root, "results", "pipe")]);
		writeFileSync(join(root, "results", "_internal", "old.json"), "stale, below a name only the top keeps");
		writeFileSync(join(root, "_internal", "inbox", "notes.md"), "local");
		assert.deepEqual(await sync(root), []);
		assert.equal(readFileSync(join(root, "MEMORY.md"), "utf8"), "# memory\n");
		assert.equal(existsSync(join(root, "task_only", "a.json")), true);
		assert.equal(existsSync(join(root, "results", "old.json")), !pinned);
		assert.equal(kind(join(root, "results", "pipe")), "fifo");
		assert.equal(existsSync(join(root, "results", "_internal", "old.json")), !pinned);
		assert.equal(existsSync(join(root, "_internal", "inbox", "notes.md")), true);
	});

	test(`${a} sync downloads only the files whose bytes differ`, async (t) => {
		const hub = await fakeHub();
		const { root } = useHub(t, hub, pinned);
		mkdirSync(join(root, "task_only"), { recursive: true });
		writeFileSync(join(root, "MEMORY.md"), "# memory\n");
		writeFileSync(join(root, "task_only", "a.json"), "stale");
		assert.deepEqual(await sync(root), []);
		assert.deepEqual(hub.requested, ["toy/task_only/a.json"]);
		assert.equal(readFileSync(join(root, "task_only", "a.json"), "utf8"), "{}\n");
	});

	test(`${a} sync writes and removes nothing through a link in the library`, async (t) => {
		const remote = {
			"toy/MEMORY.md": "# memory\n",
			"toy/linked/new.md": "published\n",
			"toy/linked/deeper/new.md": "published deeper\n",
		};
		const hub = await fakeHub(remote);
		const { base, root } = useHub(t, hub, pinned);
		// Someone's directories linked into the library: one under a name the revision has files below (one of them
		// with the very bytes the revision has), one aside; a link to a file and one that leads nowhere.
		const elsewhere = join(base, "elsewhere");
		const aside = join(base, "aside");
		mkdirSync(join(elsewhere, "deeper"), { recursive: true });
		mkdirSync(join(aside, "deeper"), { recursive: true });
		writeFileSync(join(elsewhere, "new.md"), "published\n");
		writeFileSync(join(elsewhere, "keep.md"), "not the library's\n");
		writeFileSync(join(elsewhere, "deeper", "keep.md"), "not the library's\n");
		writeFileSync(join(aside, "keep.md"), "not the library's\n");
		writeFileSync(join(aside, "deeper", "keep.md"), "not the library's\n");
		writeFileSync(join(base, "target.md"), "not the library's\n");
		mkdirSync(join(root, "global"), { recursive: true });
		writeFileSync(join(root, "global", "stale.md"), "left by another revision\n");
		symlinkSync(elsewhere, join(root, "linked"));
		symlinkSync(aside, join(root, "aside"));
		symlinkSync(join(base, "target.md"), join(root, "global", "file-link.md"));
		symlinkSync(join(base, "nowhere"), join(root, "global", "dangling.md"));
		const logs = await sync(root);
		// Nothing landed in, or went from, a linked directory at any depth, nor what the other links lead to.
		assert.equal(readFileSync(join(elsewhere, "new.md"), "utf8"), "published\n");
		assert.equal(readFileSync(join(elsewhere, "keep.md"), "utf8"), "not the library's\n");
		assert.equal(readFileSync(join(elsewhere, "deeper", "keep.md"), "utf8"), "not the library's\n");
		assert.equal(existsSync(join(elsewhere, "deeper", "new.md")), false);
		assert.equal(readFileSync(join(aside, "keep.md"), "utf8"), "not the library's\n");
		assert.equal(readFileSync(join(aside, "deeper", "keep.md"), "utf8"), "not the library's\n");
		assert.equal(readFileSync(join(base, "target.md"), "utf8"), "not the library's\n");
		assert.equal(readFileSync(join(root, "MEMORY.md"), "utf8"), "# memory\n");
		const links = ["linked", "aside", "global/file-link.md", "global/dangling.md"].map((l) => join(root, l));
		if (pinned) {
			// The revision has none of the links: each went itself (the dangling one no longer stops the clean-up),
			// and its files are the library's own.
			assert.deepEqual(links.map(kind), ["directory", "none", "none", "none"]);
			assert.equal(readFileSync(join(root, "linked", "new.md"), "utf8"), "published\n");
			assert.equal(readFileSync(join(root, "linked", "deeper", "new.md"), "utf8"), "published deeper\n");
			assert.equal(existsSync(join(root, "global", "stale.md")), false);
			assert.deepEqual(logs, [removed(root, 4, "aside, global/dangling.md, global/file-link.md, ...")]);
		} else {
			assert.deepEqual(links.map(kind), ["link", "link", "link", "link"]);
			assert.deepEqual(hub.requested, ["toy/MEMORY.md"]);
			assert.equal(existsSync(join(root, "global", "stale.md")), true);
			assert.deepEqual(logs, [notSynced(root, 2, "linked", "linked/deeper/new.md, linked/new.md")]);
		}
	});

	// a/b a link inside the library's own a; or a a link whose target holds a link b.
	for (const [layout, link] of [
		["deeper", "a/b"],
		["nested", "a"],
	] as const)
		test(`${a} sync goes through no link on a file's way, the first one taken (${layout})`, async (t) => {
			const { base, root } = useHub(t, await fakeHub({ "toy/a/b/x.md": "published\n" }), pinned);
			const outer = join(base, "outer");
			const inner = join(base, "inner");
			mkdirSync(outer);
			mkdirSync(inner);
			if (layout === "deeper") {
				mkdirSync(join(root, "a"), { recursive: true });
				symlinkSync(inner, join(root, "a", "b"));
			} else {
				mkdirSync(root);
				symlinkSync(outer, join(root, "a"));
				symlinkSync(inner, join(outer, "b"));
			}
			const logs = await sync(root);
			assert.deepEqual(readdirSync(inner), []);
			if (layout === "nested") assert.equal(kind(join(outer, "b")), "link");
			if (pinned) {
				assert.equal(kind(join(root, link)), "directory");
				assert.equal(readFileSync(join(root, "a", "b", "x.md"), "utf8"), "published\n");
				assert.deepEqual(logs, [removed(root, 1, link)]);
			} else {
				assert.equal(kind(join(root, link)), "link");
				assert.deepEqual(logs, [notSynced(root, 1, link, "a/b/x.md")]);
			}
		});

	for (const target of ["file", "directory", "fifo"])
		test(`${a} sync replaces a link to a ${target} where a file goes and reads nothing through it`, async (t) => {
			const { base, root } = useHub(t, await fakeHub(), pinned);
			// A file with the revision's very bytes (read through the link, the file would look synced), a directory,
			// a FIFO (opened through the link, the sync would wait for a writer).
			const there = join(base, "there");
			if (target === "file") writeFileSync(there, "# memory\n");
			else if (target === "directory") mkdirSync(there);
			else execFileSync("mkfifo", [there]);
			mkdirSync(root, { recursive: true });
			symlinkSync(there, join(root, "MEMORY.md"));
			assert.deepEqual(await sync(root), []);
			assert.equal(kind(join(root, "MEMORY.md")), "file");
			assert.equal(readFileSync(join(root, "MEMORY.md"), "utf8"), "# memory\n");
			assert.equal(kind(there), target);
			if (target === "file") assert.equal(readFileSync(there, "utf8"), "# memory\n");
			if (target === "directory") assert.deepEqual(readdirSync(there), []);
		});

	for (const writer of [false, true])
		test(`${a} sync replaces a FIFO where a file goes, ${writer ? "one a writer holds" : "with no writer"}, reading nothing from it`, async (t) => {
			const { root } = useHub(t, await fakeHub(), pinned);
			mkdirSync(root, { recursive: true });
			execFileSync("mkfifo", [join(root, "MEMORY.md")]);
			// Opened for reading and writing, the FIFO has a writer: a read waits, or fails at once when it would wait.
			const held = writer ? openSync(join(root, "MEMORY.md"), "r+") : undefined;
			t.after(() => held !== undefined && closeSync(held));
			assert.deepEqual(await sync(root), []);
			assert.equal(kind(join(root, "MEMORY.md")), "file");
			assert.equal(readFileSync(join(root, "MEMORY.md"), "utf8"), "# memory\n");
		});

	test(`${a} sync writes no download through a link at its temporary file's name`, async (t) => {
		const { base, root } = useHub(t, await fakeHub(), pinned);
		writeFileSync(join(base, "victim.md"), "not the library's\n");
		mkdirSync(root, { recursive: true });
		symlinkSync(join(base, "victim.md"), join(root, `MEMORY.md.${process.pid}.tmp`));
		assert.deepEqual(await sync(root), []);
		assert.equal(readFileSync(join(base, "victim.md"), "utf8"), "not the library's\n");
		assert.equal(kind(join(root, "MEMORY.md")), "file");
		assert.equal(readFileSync(join(root, "MEMORY.md"), "utf8"), "# memory\n");
		assert.equal(kind(join(root, `MEMORY.md.${process.pid}.tmp`)), "none");
	});

	test(`${a} sync looks at a file's way again after the download`, async (t) => {
		const remote = { "toy/MEMORY.md": "# memory\n", "toy/later/new.md": "published\n" };
		let base = "";
		let root = "";
		// The way changes while the file downloads: a link appears where its directory goes.
		const hub = await fakeHub(remote, {
			served: (name) => {
				if (name === "toy/later/new.md") symlinkSync(join(base, "elsewhere"), join(root, "later"));
			},
		});
		({ base, root } = useHub(t, hub, pinned));
		mkdirSync(join(base, "elsewhere"), { recursive: true });
		mkdirSync(root, { recursive: true });
		const logs = await sync(root);
		assert.deepEqual(readdirSync(join(base, "elsewhere")), []);
		if (pinned) {
			assert.equal(readFileSync(join(root, "later", "new.md"), "utf8"), "published\n");
			assert.deepEqual(logs, [removed(root, 1, "later")]);
		} else {
			assert.equal(kind(join(root, "later")), "link");
			assert.deepEqual(logs, [notSynced(root, 1, "later", "later/new.md")]);
		}
	});

	test(`${a} sync writes and removes nothing beside the library for a name with .. in the revision`, async (t) => {
		// What a client that folds the ".." would fetch is served too.
		const remote = {
			"toy/MEMORY.md": "# memory\n",
			"toy/../lnk/x.md": "outside\n",
			"toy/../outside.md": "outside\n",
			"lnk/x.md": "outside\n",
			"outside.md": "outside\n",
		};
		const hub = await fakeHub(remote);
		const { base, root } = useHub(t, hub, pinned);
		mkdirSync(join(base, "elsewhere"));
		symlinkSync(join(base, "elsewhere"), join(base, "lnk"));
		assert.deepEqual(await sync(root), []);
		assert.deepEqual(hub.requested, ["toy/MEMORY.md"]);
		assert.equal(kind(join(base, "lnk")), "link");
		assert.deepEqual(readdirSync(join(base, "elsewhere")), []);
		assert.equal(existsSync(join(base, "outside.md")), false);
	});
}

// The library reached through a link (the root itself, or a directory above it) is where the user keeps it.
for (const at of ["root", "parent"])
	test(`a pinned sync keeps the link the library is reached through (at its ${at})`, async (t) => {
		const { base, root } = useHub(t, await fakeHub(), true);
		const real = join(base, "real");
		mkdirSync(join(real, "toy"), { recursive: true });
		const link = at === "root" ? root : join(base, "home");
		symlinkSync(at === "root" ? join(real, "toy") : real, link);
		const library = at === "root" ? root : join(link, "toy");
		writeFileSync(join(real, "toy", "stale.md"), "left by another revision\n");
		assert.deepEqual(await sync(library), []);
		assert.equal(kind(link), "link");
		assert.equal(readFileSync(join(real, "toy", "MEMORY.md"), "utf8"), "# memory\n");
		assert.equal(existsSync(join(real, "toy", "stale.md")), false);
	});

test("a pinned clean-up leaves _internal alone in the case its directory is stored in", async (t) => {
	const { root } = useHub(t, await fakeHub(), true);
	mkdirSync(join(root, "_Internal", "inbox"), { recursive: true });
	writeFileSync(join(root, "_Internal", "inbox", "notes.md"), "local");
	assert.deepEqual(await sync(root), []);
	assert.equal(readFileSync(join(root, "_Internal", "inbox", "notes.md"), "utf8"), "local");
});

test("a pinned revision without this robot's files removes nothing", async (t) => {
	const { root } = useHub(t, await fakeHub({ "other/MEMORY.md": "# other\n" }), true);
	mkdirSync(join(root, "global"), { recursive: true });
	writeFileSync(join(root, "global", "kept.md"), "local\n");
	assert.deepEqual(await sync(root), []);
	assert.deepEqual(readdirSync(join(root, "global")), ["kept.md"]);
});

test("a file where the revision has a directory fails the sync at that directory, as before", async (t) => {
	const { root } = useHub(t, await fakeHub({ "toy/a/b/c.md": "published\n" }), true);
	mkdirSync(root, { recursive: true });
	writeFileSync(join(root, "a"), "a file\n");
	const logs = await sync(root);
	assert.equal(logs.length, 1);
	assert.match(
		logs[0],
		/^could not sync 'toy' from 'RLinf\/test'@abc123: ENOTDIR: not a directory, mkdir '.*\/a\/b'; continuing/,
	);
	assert.equal(readFileSync(join(root, "a"), "utf8"), "a file\n");
});

test("a directory where a file of the revision goes fails the sync and leaves no temporary file", async (t) => {
	const { root } = useHub(t, await fakeHub(), true);
	mkdirSync(join(root, "MEMORY.md"), { recursive: true });
	const logs = await sync(root);
	assert.equal(logs.length, 1);
	assert.match(logs[0], /^could not sync 'toy' from 'RLinf\/test'@abc123: EISDIR: illegal operation on a directory/);
	assert.deepEqual(
		readdirSync(root).filter((n) => n.endsWith(".tmp")),
		[],
	);
});

test(
	"a pinned clean-up that cannot list a directory fails with nothing removed",
	{ skip: process.getuid?.() === 0 && "root lists any directory" },
	async (t) => {
		const { root } = useHub(t, await fakeHub(), true);
		mkdirSync(join(root, "z_locked"), { recursive: true });
		writeFileSync(join(root, "a_stale.md"), "left by another revision\n");
		chmodSync(join(root, "z_locked"), 0);
		// Under node 22 the hub's own clean-up runs first and has removed the directory by then.
		t.after(() => {
			if (existsSync(join(root, "z_locked"))) chmodSync(join(root, "z_locked"), 0o755);
		});
		const logs = await sync(root);
		assert.equal(logs.length, 1);
		assert.match(
			logs[0],
			/^could not sync 'toy' from 'RLinf\/test'@abc123: EACCES: permission denied, scandir '.*z_locked'; continuing/,
		);
		assert.equal(existsSync(join(root, "a_stale.md")), true);
	},
);

test("a revision named explicitly is pinned, main included", async (t) => {
	const { root } = useHub(t, await fakeHub(), "main");
	mkdirSync(join(root, "results"), { recursive: true });
	writeFileSync(join(root, "results", "old.json"), "stale");
	assert.deepEqual(await sync(root), []);
	assert.equal(existsSync(join(root, "results", "old.json")), false);
});

test("a failed download ends the sync: nothing more is written or removed, then or after it returned", async (t) => {
	// The first file fails at once; the others answer later, the ones already asked for while the failure comes in.
	const remote: Record<string, string> = { "toy/a.md": "a\n" };
	for (let i = 1; i <= 20; i++) remote[`toy/f${String(i).padStart(2, "0")}.md`] = `${i}\n`;
	const hub = await fakeHub(remote, { fail: ["toy/a.md"], delay: () => 100 });
	const { root } = useHub(t, hub, true);
	mkdirSync(join(root, "global"), { recursive: true });
	writeFileSync(join(root, "global", "stale.md"), "left by another revision\n");
	const logs = await sync(root);
	await new Promise((r) => setTimeout(r, 400));
	assert.equal(logs.length, 1);
	assert.match(logs[0], /^could not sync 'toy' from 'RLinf\/test'@abc123: HTTP 500 for .*\/toy\/a\.md; continuing/);
	assert.deepEqual(readdirSync(root).sort(), ["global"]);
	assert.deepEqual(readdirSync(join(root, "global")), ["stale.md"]);
	assert.equal(hub.requested.length, 8);
});

// _internal is local state: no file of the revision goes there, nothing there goes, whichever entry is a link.
for (const linked of ["_internal", "_internal/inbox"])
	test(`a pinned sync leaves _internal alone, a link at ${linked} included`, async (t) => {
		const remote = {
			"toy/MEMORY.md": "# memory\n",
			"toy/_internal": "a file where the local state is\n",
			"toy/_internal/inbox/c1/x.md": "published draft\n",
			"toy/_INTERNAL/inbox/c1/x.md": "published draft\n",
			"toy/_internal-old/y.md": "published\n",
		};
		const hub = await fakeHub(remote);
		const { base, root } = useHub(t, hub, true);
		const state = join(base, "state");
		const draft = join(state, linked === "_internal" ? "inbox" : "", "c1", "x.md");
		mkdirSync(dirname(draft), { recursive: true });
		writeFileSync(draft, "local draft\n");
		mkdirSync(dirname(join(root, linked)), { recursive: true });
		symlinkSync(state, join(root, linked));
		// Only _internal (in any case) is local state, not a name that starts like it.
		mkdirSync(join(base, "old"));
		symlinkSync(join(base, "old"), join(root, "_internal-old"));
		assert.deepEqual(await sync(root), [removed(root, 1, "_internal-old")]);
		assert.deepEqual(hub.requested.sort(), ["toy/MEMORY.md", "toy/_internal-old/y.md"]);
		assert.equal(kind(join(root, linked)), "link");
		assert.equal(readFileSync(draft, "utf8"), "local draft\n");
		assert.deepEqual(readdirSync(root).sort(), ["MEMORY.md", "_internal", "_internal-old"]);
		assert.equal(readFileSync(join(root, "_internal-old", "y.md"), "utf8"), "published\n");
		assert.deepEqual(readdirSync(join(base, "old")), []);
	});
