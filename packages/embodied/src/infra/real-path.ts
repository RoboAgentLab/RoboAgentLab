/**
 * Paths as the system opens them, and the rule that keeps a store out of pi's own state.
 *
 * `resolveLinks` is the walk behind the memory guard's canonical path (../capabilities/memory/index.ts
 * `canonicalPath`, which first applies pi's tool path normalization): links are resolved one component at a time, as
 * the system does. A ".." applies to where the links before it lead (fs.realpathSync folds it into the text first),
 * and a dangling link is followed to its target, since a write through it lands there. From the first component that
 * does not exist the rest is taken as written; what exists is spelled as the system's realpath reports it (on macOS
 * the name the volume stores, which is one file under several spellings). It throws where the system would open
 * nothing: a link loop, a name below a file, a ".." behind a component that does not exist, and any component that
 * cannot be looked at. The error names the path and carries the system's `code` and the `component` it came from.
 *
 * `refuseUnderPi` is the episode store's check (./episodes.ts, on the store and on each robot folder it reads or
 * writes), for later stores of finished runs to share: the folder is never in `~/.pi`, by the path as written, by
 * where its links lead, or by a spelling a volume that folds case opens as the same folder. Checking where the links
 * lead matters for a folder that does not exist yet: a link above it into `~/.pi` would have the first write create
 * it there. The record store and the flywheel's raw episodes do not make this check.
 */

import { lstatSync, readlinkSync, realpathSync, type Stats } from "node:fs";
import { homedir } from "node:os";
import { dirname, join, parse, resolve, sep } from "node:path";

/** The path the system would open for `path` (absolute), every link in it resolved. */
export function resolveLinks(path: string): string {
	const lost = (code: string | undefined, component: string, what = "path does not resolve") =>
		Object.assign(new Error(`${what}: ${path}`), { code, component });
	/** The system's realpath of `at`, which the walk found to exist (a change since is no answer either). */
	const real = (at: string) => {
		try {
			return realpathSync.native(at);
		} catch (e) {
			throw lost((e as NodeJS.ErrnoException).code, at);
		}
	};
	// A link's target is split as the system reads it (on Windows either separator).
	const parts = (p: string) => p.split(sep === "/" ? sep : /[\\/]/);
	let at = parse(path).root; // what is resolved so far: it exists and no link is left in it
	let dir = true; // whether that is a directory
	const todo = path.slice(at.length).split(sep);
	for (let hops = 0; todo.length; ) {
		const name = todo.shift() as string;
		if (!dir) throw lost("ENOTDIR", at);
		if (!name || name === ".") continue;
		if (name === "..") {
			at = dirname(at);
			continue;
		}
		const next = join(at, name);
		let entry: Stats;
		try {
			entry = lstatSync(next);
		} catch (e) {
			const code = (e as NodeJS.ErrnoException).code;
			const rest = todo.filter((part) => part && part !== ".");
			if (code !== "ENOENT" || rest.includes("..")) throw lost(code, next);
			return join(real(at), [name, ...rest].join(sep));
		}
		if (!entry.isSymbolicLink()) {
			at = next;
			dir = entry.isDirectory();
		} else if (++hops > 40) throw lost("ELOOP", next, "too many symbolic links");
		else {
			let target: string;
			try {
				target = readlinkSync(next);
			} catch (e) {
				throw lost((e as NodeJS.ErrnoException).code, next);
			}
			if (!target) throw lost("ENOENT", next);
			// An absolute target starts again at its root (on Windows the root of its drive).
			const root = parse(target).root;
			if (root) at = parse(resolve(at, target)).root;
			todo.unshift(...parts(target.slice(root.length)));
		}
	}
	return real(at);
}

/** Case and Unicode form folded, so that a spelling a case-folding volume opens as `~/.pi` compares equal. */
const fold = (p: string) => p.normalize("NFC").toLowerCase();

/**
 * `path` resolved against the working directory, or an error when the system would open it inside `~/.pi`, through
 * a link or not. `what` starts the message ("episodes: a store").
 */
export function refuseUnderPi(path: string, what: string): string {
	const abs = resolve(path);
	const pi = resolve(homedir(), ".pi");
	const ours = [abs, resolveLinks(abs)].map(fold);
	// Where ~/.pi's own links lead. When the system cannot walk to it (a home that is a file, a link loop, a folder
	// that cannot be searched), nothing can be written under it either, and it is compared as written.
	let real = pi;
	try {
		real = resolveLinks(pi);
	} catch {}
	const theirs = [pi, real].map(fold);
	for (const p of ours)
		for (const q of theirs)
			if (p === q || p.startsWith(q.endsWith(sep) ? q : q + sep))
				throw new Error(`${what} is never under ${pi} (pi's own state): ${path}`);
	return abs;
}
