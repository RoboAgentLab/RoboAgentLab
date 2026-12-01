/**
 * Plain-HTTPS memory sync (the equivalent of huggingface_hub.snapshot_download of the
 * dataset, `<robot>/**` only), so no Python is needed and HF mirrors work.
 */

import { createHash } from "node:crypto";
import {
	closeSync,
	constants,
	existsSync,
	fstatSync,
	lstatSync,
	mkdirSync,
	openSync,
	readdirSync,
	readFileSync,
	renameSync,
	rmSync,
	type Stats,
	unlinkSync,
	writeFileSync,
} from "node:fs";
import { basename, dirname, join, relative, resolve, sep } from "node:path";
import { hasFiles, message } from "./corpus.ts";

export const HF_REPO = "RLinf/RPent-memory";

type HfFile = { rfilename: string; blobId?: string; lfs?: { sha256?: string } };
const hash = (algo: string, ...parts: (string | Buffer)[]) => {
	const h = createHash(algo);
	for (const p of parts) h.update(p);
	return h.digest("hex");
};
const code = (e: unknown) => (e as NodeJS.ErrnoException).code;

/**
 * Whether `path` is a regular file holding the revision's bytes. It is opened without following a link there and
 * without waiting on a FIFO: a link, a FIFO, a socket, a directory or nothing there is not.
 */
function unchanged(path: string, f: HfFile): boolean {
	let fd: number;
	try {
		fd = openSync(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
	} catch (e) {
		// ELOOP: a link; ENXIO (Linux) and EOPNOTSUPP (macOS): a socket.
		if (["ENOENT", "ENOTDIR", "ELOOP", "ENXIO", "EOPNOTSUPP"].includes(code(e) ?? "")) return false;
		throw e;
	}
	try {
		if (!fstatSync(fd).isFile()) return false;
		const data = readFileSync(fd);
		return f.lfs?.sha256
			? hash("sha256", data) === f.lfs.sha256
			: hash("sha1", `blob ${data.length}\0`, data) === f.blobId;
	} finally {
		closeSync(fd);
	}
}

/** The entry at `path` itself (a link is not followed), or undefined when there is none (a file on the way included). */
function entry(path: string): Stats | undefined {
	try {
		return lstatSync(path);
	} catch (e) {
		if (code(e) === "ENOENT" || code(e) === "ENOTDIR") return undefined;
		throw e;
	}
}

/**
 * The first link on the way from `root` down to the directory of `path`, or undefined: what exists of that way
 * is the library's own (what does not exist yet is made as plain directories).
 */
function linkOnTheWay(root: string, path: string): string | undefined {
	let at = root;
	for (const name of relative(root, dirname(path)).split(sep)) {
		if (!name) continue;
		at = join(at, name);
		const e = entry(at);
		if (!e) return undefined;
		if (e.isSymbolicLink()) return at;
	}
	return undefined;
}

/**
 * `data` as the file `dest`, through a temporary file made new: an entry already at its name (left by a sync of this
 * process id, or a link) is removed first, never written through; the temporary file goes when the rename fails.
 */
function put(dest: string, data: Buffer) {
	const tmp = `${dest}.${process.pid}.tmp`;
	try {
		writeFileSync(tmp, data, { flag: "wx" });
	} catch (e) {
		if (code(e) !== "EEXIST") throw e;
		unlinkSync(tmp);
		writeFileSync(tmp, data, { flag: "wx" });
	}
	try {
		renameSync(tmp, dest);
	} catch (e) {
		rmSync(tmp, { force: true });
		throw e;
	}
}

const listed = (names: string[]) => `${names.sort().slice(0, 3).join(", ")}${names.length > 3 ? ", ..." : ""}`;

/**
 * Plain-HTTPS `snapshot_download(repo, repo_type="dataset", allow_patterns=["<robot>/**"])` into the
 * memory home. Honors HF_ENDPOINT, HF_TOKEN, HF_HUB_OFFLINE=1, PI_EMBODIED_MEMORY_REPO and
 * PI_EMBODIED_MEMORY_REVISION (a branch or commit, default main; evaluation protocols pin one); files whose
 * git blob hash already matches are skipped; with a pinned revision, files it does not have are removed;
 * failures fall back to whatever is on disk.
 *
 * A link below the library is an entry of it, not a way: nothing is compared, written or removed through one. With a
 * pinned revision, which has no links, the library's links go: one on a downloaded file's way once the file is in
 * hand, the others in the clean-up; without a pin such files are not synced and the links stay. Only a regular file
 * is compared; a link or another entry that is no directory, where a file of the revision goes, is replaced, as is an
 * entry at its temporary name. `_internal/` (local state) is left alone either way: no file of the revision is written
 * there and nothing is removed. Files not synced and the links the clean-up or a file's way lost are logged once every
 * download has ended (a link replaced by the file that goes there is not); once
 * one fails, nothing more is written or removed.
 */
export async function syncMemory(dir: string, log: (m: string) => void, remote = HF_REPO): Promise<void> {
	const root = resolve(dir);
	const robot = basename(root);
	const repo = process.env.PI_EMBODIED_MEMORY_REPO ?? remote;
	const revision = process.env.PI_EMBODIED_MEMORY_REVISION || "main";
	const pinned = !!process.env.PI_EMBODIED_MEMORY_REVISION;
	if (process.env.HF_HUB_OFFLINE === "1") {
		if (!hasFiles(root)) log(`HF_HUB_OFFLINE=1 but no local memory was found under ${root}`);
		return;
	}
	const endpoint = (process.env.HF_ENDPOINT || "https://huggingface.co").replace(/\/+$/, "");
	const headers: Record<string, string> = process.env.HF_TOKEN
		? { authorization: `Bearer ${process.env.HF_TOKEN}` }
		: {};
	const get = async (url: string) => {
		const res = await fetch(url, { headers, signal: AbortSignal.timeout(60_000) });
		if (!res.ok) throw new Error(`HTTP ${res.status} for ${url}`);
		return res;
	};
	/** Whether `path` is `_internal` or below it, the name in any case (a volume that folds case stores it under each). */
	const local = (path: string) => relative(root, path).split(sep)[0].toLowerCase() === "_internal";
	/** The files not synced for a link on their way, those links, and the links a pinned revision removed. */
	const passed: string[] = [];
	const links = new Set<string>();
	const removed: string[] = [];
	const pass = (dest: string, link: string) => {
		passed.push(relative(root, dest));
		links.add(relative(root, link));
	};
	let failed: { error: unknown } | undefined;
	try {
		const info = (await (
			await get(`${endpoint}/api/datasets/${repo}/revision/${encodeURIComponent(revision)}?blobs=true`)
		).json()) as {
			sha: string;
			siblings: HfFile[];
		};
		const files = info.siblings.filter((f) => f.rfilename.startsWith(`${robot}/`));
		/** One file of the revision, below the root and outside `_internal`, compared and written through no link. */
		const one = async (f: HfFile) => {
			const dest = resolve(dirname(root), f.rfilename);
			if (!dest.startsWith(root + sep) || local(dest)) return;
			const way = linkOnTheWay(root, dest);
			if (way && !pinned) return pass(dest, way);
			if (!way && unchanged(dest, f)) return;
			const url = `${endpoint}/datasets/${repo}/resolve/${info.sha}/${f.rfilename.split("/").map(encodeURIComponent).join("/")}`;
			const data = Buffer.from(await (await get(url)).arrayBuffer());
			if (failed) return;
			// Looked at again with the bytes in hand: the way may have changed while they downloaded.
			const link = linkOnTheWay(root, dest);
			if (link && !pinned) return pass(dest, link);
			if (link) {
				unlinkSync(link);
				removed.push(relative(root, link));
			}
			mkdirSync(dirname(dest), { recursive: true });
			put(dest, data);
		};
		let next = 0;
		const worker = async () => {
			while (!failed && next < files.length) {
				try {
					await one(files[next++]);
				} catch (error) {
					failed ??= { error };
				}
			}
		};
		await Promise.all(Array.from({ length: 8 }, worker));
		if (failed) throw failed.error;
		// A pinned revision is a snapshot, not a merge: files another revision left behind would be read
		// as this one's memory. Unpinned syncs keep local files (explore's merges publish into the tree).
		// The walk lists everything before it removes anything (a directory it cannot list fails the sync
		// with nothing removed) and goes through no link: a link is an entry like a file.
		if (pinned && files.length && existsSync(root)) {
			const wanted = new Set(files.map((f) => resolve(dirname(root), f.rfilename)));
			const stale: { path: string; link: boolean }[] = [];
			const todo = [root];
			for (let at = todo.pop(); at !== undefined; at = todo.pop())
				for (const e of readdirSync(at, { withFileTypes: true })) {
					const path = join(at, e.name);
					if (at === root && local(path)) continue;
					if (e.isDirectory()) todo.push(path);
					else if (!wanted.has(path) && (e.isFile() || e.isSymbolicLink()))
						stale.push({ path, link: e.isSymbolicLink() });
				}
			for (const s of stale) {
				unlinkSync(s.path);
				if (s.link) removed.push(relative(root, s.path));
			}
		}
	} catch (e) {
		const fallback = hasFiles(root)
			? `continuing with local memory under ${root}`
			: `no local memory was found under ${root}`;
		log(`could not sync '${robot}' from '${repo}'@${revision}: ${message(e)}; ${fallback}`);
	}
	if (passed.length)
		log(
			`${passed.length} file(s) of '${robot}' not synced into ${root}: their way passes a link (${listed([...links])}), and the sync writes nothing through one: ${listed(passed)}`,
		);
	if (removed.length)
		log(
			`removed ${removed.length} link(s) from ${root}, as revision ${revision} has none there; nothing was removed through them: ${listed(removed)}`,
		);
}
