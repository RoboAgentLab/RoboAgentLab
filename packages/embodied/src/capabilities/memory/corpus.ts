/**
 * The memory corpus, in the on-disk layout of the published RLinf/RPent-memory dataset so it works as is:
 *
 *   <root>/MEMORY.md                                   index of global/ and suite/ (from frontmatter)
 *   <root>/global/<id>.md, <root>/suite/<id>.md        published leaves with YAML frontmatter
 *   <root>/task_only/<tag>.json + <tag>_recipe.jsonl   solved audit + recipe pairs
 *   <root>/_internal/{inbox/<tag>,merged/<tag>,conflicts}   exploration drafts, never read in evaluation
 *
 * Schema, merge, validate and index.
 */

import { randomUUID } from "node:crypto";
import {
	chmodSync,
	lstatSync,
	mkdirSync,
	readdirSync,
	readFileSync,
	realpathSync,
	renameSync,
	rmSync,
	type Stats,
	statSync,
	utimesSync,
	writeFileSync,
} from "node:fs";
import { basename, dirname, join, sep } from "node:path";
import { parseFrontmatter } from "@earendil-works/pi-coding-agent";

export const SCOPES = ["global", "suite"];
const KINDS = ["failure", "infra", "perception", "primitive", "strategy"];
const CONFIDENCE = ["single-shot", "probable", "verified"];
const PREFIXES = ["new_global_", "new_suite_", "new_", "suite_", ...KINDS.map((k) => `${k}_`)];

type Meta = Record<string, unknown>;
export type MergeResult = {
	cell: string;
	global: number;
	suite: number;
	task: number;
	evidence: number;
	conflicts: number;
	skipped: string[];
};

export const str = (v: unknown) => (typeof v === "string" ? v : "");
const isMap = (v: unknown): v is Meta => typeof v === "object" && v !== null && !Array.isArray(v);
const list = (v: unknown): unknown[] => (Array.isArray(v) ? v : []);
const oneOf = (v: unknown, xs: string[]) => typeof v === "string" && xs.includes(v);
const py = (xs: string[]) => `[${xs.map((x) => `'${x}'`).join(", ")}]`;
const repr = (v: unknown) => (typeof v === "string" ? `'${v}'` : v == null ? "None" : JSON.stringify(v));
export const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
const readText = (path: string) => readFileSync(path, "utf8").replace(/\r\n?/g, "\n");
// ---------------------------------------------------------------------------
// Leaves: frontmatter, schema, canonical id, rendering
// ---------------------------------------------------------------------------

export function splitFrontmatter(text: string): { meta: Meta; body: string } {
	if (!text.startsWith("---")) throw new Error("missing YAML frontmatter");
	const end = text.indexOf("\n---", 3);
	if (end < 0) throw new Error("unterminated YAML frontmatter");
	let meta: unknown = null;
	try {
		if (text.slice(3, end).trim()) meta = parseFrontmatter(text.slice(0, end + 4)).frontmatter;
	} catch (e) {
		throw new Error(`invalid YAML frontmatter: ${message(e)}`);
	}
	if (!isMap(meta)) throw new Error("frontmatter must be a mapping");
	return { meta, body: text.slice(end + 4) };
}

export function checkLeaf(m: Meta): void {
	if (!oneOf(m.scope, SCOPES)) throw new Error(`scope must be one of ${py(SCOPES)}, got ${repr(m.scope)}`);
	if (m.scope === "suite") {
		for (const f of ["suite", "regime", "task_id", "task_language"])
			if (m[f] == null || m[f] === "") throw new Error(`suite memory requires '${f}'`);
	} else {
		if (!oneOf(m.kind, KINDS)) throw new Error(`kind must be one of ${py(KINDS)}`);
		for (const f of ["title", "applies_when"])
			if (!String(m[f] ?? "").trim()) throw new Error(`global memory requires '${f}'`);
	}
	if (!oneOf(m.confidence, CONFIDENCE)) throw new Error(`confidence must be one of ${py(CONFIDENCE)}`);
	const evidence = m.evidence || {};
	if (!isMap(evidence)) throw new Error("evidence must be a mapping");
	if (!list(evidence.cells).length) throw new Error("evidence.cells must be a non-empty list");
}

export function canonicalId(file: string, m: Meta): string {
	if (m.scope === "suite") return `suite_${m.suite}_${m.regime}_t${m.task_id}`;
	let stem = basename(file)
		.replace(/\.[^.]*$/, "")
		.replace(/_draft$/, "");
	const prefix = PREFIXES.find((p) => stem.startsWith(p));
	if (prefix) stem = stem.slice(prefix.length);
	return String(m.id || stem).trim();
}

/** YAML that both PyYAML and `yaml` parse: block keys, flow values, JSON-quoted strings. */
function scalar(v: unknown): string {
	if (typeof v === "string")
		return /^[A-Za-z_][\w./-]*$/.test(v) && !/^(true|false|yes|no|on|off|null|y|n)$/i.test(v) ? v : JSON.stringify(v);
	if (Array.isArray(v)) return `[${v.map(scalar).join(", ")}]`;
	if (isMap(v))
		return `{${Object.entries(v)
			.map(([k, x]) => `${scalar(k)}: ${scalar(x)}`)
			.join(", ")}}`;
	return v == null ? "null" : String(v);
}

export function renderLeaf(m: Meta, body: string): string {
	const yaml = Object.entries(m).map(([k, v]) =>
		isMap(v) && Object.keys(v).length
			? `${scalar(k)}:\n${Object.entries(v)
					.map(([kk, x]) => `  ${scalar(kk)}: ${scalar(x)}\n`)
					.join("")}`
			: `${scalar(k)}: ${scalar(v)}\n`,
	);
	return `---\n${yaml.join("")}---${body}`;
}

const order = (a: unknown, b: unknown) =>
	typeof a === "number" && typeof b === "number" ? a - b : String(a) < String(b) ? -1 : String(a) > String(b) ? 1 : 0;
const union = (a: unknown, b: unknown) =>
	[...new Map([...list(a), ...list(b)].map((x) => [JSON.stringify(x), x])).values()].sort(order);
const int = (v: unknown) => Math.trunc(Number(v || 0)) || 0;
/** Attempt counts add up; the published corpus also has per-cell lists, which concatenate. */
const attempts = (a: unknown, b: unknown) =>
	Array.isArray(a) || Array.isArray(b)
		? [a, b].flatMap((v) => (Array.isArray(v) ? v : v == null ? [] : [v]))
		: int(a) + int(b);

/** Union the evidence of two versions of a leaf and recompute its confidence. */
export function mergeEvidence(old: Meta, draft: Meta): Meta {
	const o = isMap(old.evidence) ? old.evidence : {};
	const n = isMap(draft.evidence) ? draft.evidence : {};
	const cells = union(o.cells, n.cells);
	const evidence: Meta = { ...o, cells, attempts: attempts(o.attempts, n.attempts) };
	for (const k of ["solved_seeds", "failed_seeds", "contradicted_by"])
		if (k in o || k in n) evidence[k] = union(o[k], n[k]);
	const tasks = new Set(cells.map((c) => String(c).replace(/_s(?:(?!_s).)*$/, "")));
	const confidence =
		cells.length >= 3 && tasks.size >= 2 ? "verified" : cells.length >= 2 ? "probable" : "single-shot";
	return { ...old, evidence, confidence };
}

// ---------------------------------------------------------------------------
// Corpus operations (merge / validate / build-index / sync)
// ---------------------------------------------------------------------------

function mdFiles(dir: string): string[] {
	try {
		return readdirSync(dir, { withFileTypes: true })
			.filter((e) => !e.isDirectory() && e.name.endsWith(".md"))
			.map((e) => e.name)
			.sort();
	} catch {
		return [];
	}
}

/**
 * Whether `dir` holds a regular file at any depth. Linked directories are followed, each directory is
 * listed once (it is known by its device and inode, which ends link loops), and a subdirectory that
 * cannot be listed is skipped rather than emptying the tier. A link to a file is not counted: a library
 * made of such links alone is still missing.
 */
export function hasFiles(dir: string): boolean {
	const seen = new Set<string>();
	// The paths still to list, each as the walk came by it, so that the system resolves the links in it:
	// fs.realpathSync folds a ".." in a link's target before it resolves the links in front of it. A list
	// rather than recursion: however deep the directories go, no visit is cut short.
	const todo = [dir];
	for (let path = todo.pop(); path !== undefined; path = todo.pop()) {
		try {
			const at = statSync(path, { bigint: true });
			const id = `${at.dev}:${at.ino}`;
			if (!at.isDirectory() || seen.has(id)) continue;
			seen.add(id);
			for (const e of readdirSync(path, { withFileTypes: true })) {
				if (e.isFile()) return true;
				if (e.isDirectory() || e.isSymbolicLink()) todo.push(join(path, e.name));
			}
		} catch {
			// A directory that cannot be listed, or a link that leads nowhere: it holds nothing the walk can count.
		}
	}
	return false;
}

/**
 * A cell tag names files and directories of its own (`<tag>.json`, `_internal/inbox/<tag>`): word characters, `.`
 * and `-`, not dots alone.
 */
export const validTag = (tag: string) => /^[\w.-]+$/.test(tag) && !/^\.+$/.test(tag);

// ---------------------------------------------------------------------------
// Writes that stay where they were meant to land
// ---------------------------------------------------------------------------

/**
 * Write `text` as the file `path`, replacing the entry there: a link at `path` is replaced, not followed (a write
 * through it lands where it leads). A new file beside it, then a rename over the name.
 */
export function replaceFile(path: string, text: string) {
	// A name of its own length: the file's name may already be as long as a name can be.
	const fresh = join(dirname(path), `.${randomUUID()}.tmp`);
	// "wx": a name taken since (a link included) fails rather than being written through.
	writeFileSync(fresh, text, { flag: "wx" });
	try {
		renameSync(fresh, path);
	} catch (e) {
		rmSync(fresh, { force: true });
		throw e;
	}
}

/** Whether `path` is `real` or below it (both as the system resolves them). */
const under = (real: string, path: string) => path === real || path.startsWith(real.endsWith(sep) ? real : real + sep);

/**
 * The library's directory `parts` below its resolved root `real`, as the system resolves it, made where missing
 * (`make`); undefined where it leads out of the library (a link to elsewhere), is no directory or cannot be made.
 * Nothing is made through a link that leads out.
 */
function libraryDir(real: string, parts: string[], make = true): string | undefined {
	let at = real;
	for (const part of parts) {
		const next = join(at, part);
		try {
			lstatSync(next);
		} catch (e) {
			if ((e as NodeJS.ErrnoException).code !== "ENOENT" || !make) return undefined;
			try {
				mkdirSync(next);
			} catch (e) {
				if ((e as NodeJS.ErrnoException).code !== "EEXIST") return undefined;
			}
		}
		try {
			at = realpathSync.native(next);
			if (!under(real, at) || !statSync(at).isDirectory()) return undefined;
		} catch {
			return undefined;
		}
	}
	return at;
}

/**
 * The file `name` of a library directory `dir` (resolved): the regular file the system opens there, when that is in
 * the library (a link that stays in it is followed), or the name for a new file when nothing is there. Undefined for
 * anything else: a link out of the library or to nothing, a directory, a pipe or a device.
 */
function libraryFile(real: string, dir: string, name: string): { path: string; exists: boolean } | undefined {
	const path = join(dir, name);
	let entry: Stats;
	try {
		entry = lstatSync(path);
	} catch (e) {
		return (e as NodeJS.ErrnoException).code === "ENOENT" ? { path, exists: false } : undefined;
	}
	if (!entry.isSymbolicLink()) return entry.isFile() ? { path, exists: true } : undefined;
	try {
		const target = realpathSync.native(path);
		return under(real, target) && statSync(target).isFile() ? { path: target, exists: true } : undefined;
	} catch {
		return undefined;
	}
}

/** Write a library file `libraryFile` found: a new one only where nothing has taken the name since. */
const writeLibraryFile = (f: { path: string; exists: boolean }, data: string | Buffer) =>
	writeFileSync(f.path, data, f.exists ? undefined : { flag: "wx" });

/** Directory lock: merges from parallel cells serialize; a lock older than 5 min is stale. */
async function locked<T>(dir: string, fn: () => T): Promise<T> {
	const lock = join(dir, "merge.lock.d");
	for (;;) {
		try {
			mkdirSync(lock);
			break;
		} catch (e) {
			if ((e as NodeJS.ErrnoException).code !== "EEXIST") throw e;
			try {
				// The entry itself: a link there (one that leads nowhere too) is no lock and goes.
				const held = lstatSync(lock);
				if (!held.isDirectory() || Date.now() - held.mtimeMs > 300_000)
					rmSync(lock, { recursive: true, force: true });
			} catch {
				// another process removed it first
			}
			await new Promise((r) => setTimeout(r, 200));
		}
	}
	try {
		return fn();
	} finally {
		rmSync(lock, { recursive: true, force: true });
	}
}

/**
 * Publish one cell: inbox drafts merge into global/ and suite/ (differing prose is archived
 * under _internal/conflicts), a solved audit/recipe pair is copied to task_only/, and
 * MEMORY.md is rebuilt. The merge reads and writes the library alone: a draft, a tier, a leaf or an archive that a
 * link leads out of it (or that is no file or directory) is left as it is and named in `skipped`, and the pair is
 * copied only from regular files of `runDir`.
 */
export function mergeMemory(root: string, cell: string, runDir: string, solved: boolean): Promise<MergeResult> {
	// The cell names its inbox, its archive and its task pair: a name that leaves them names another place.
	if (!validTag(cell)) return Promise.reject(new Error(`invalid memory cell tag: ${cell}`));
	const result: MergeResult = { cell, global: 0, suite: 0, task: 0, evidence: 0, conflicts: 0, skipped: [] };
	const out = (what: string) =>
		`${what} leads out of the library or is no directory: nothing is read or written there`;
	let real: string;
	try {
		mkdirSync(root, { recursive: true });
		real = realpathSync.native(root);
	} catch (e) {
		result.skipped.push(`the library ${root} cannot be used: ${message(e)}`);
		return Promise.resolve(result);
	}
	const internal = libraryDir(real, ["_internal"]);
	if (!internal) {
		result.skipped.push(out("_internal/"));
		return Promise.resolve(result);
	}
	const tiers: Record<string, string | undefined> = {
		global: libraryDir(real, ["global"]),
		suite: libraryDir(real, ["suite"]),
		task: libraryDir(real, ["task_only"]),
	};
	const conflicts = libraryDir(real, ["_internal", "conflicts"]);
	const merged = libraryDir(real, ["_internal", "merged"]);
	const inboxes = libraryDir(real, ["_internal", "inbox"]);
	for (const [name, dir] of [
		["global/", tiers.global],
		["suite/", tiers.suite],
		["task_only/", tiers.task],
		["_internal/conflicts/", conflicts],
		["_internal/merged/", merged],
		["_internal/inbox/", inboxes],
	] as const)
		if (!dir) result.skipped.push(out(name));
	// The cell's inbox, when it has one: a link that leads it out of the library is named and not read.
	let inbox: string | undefined;
	try {
		if (inboxes && lstatSync(join(inboxes, cell))) {
			inbox = libraryDir(real, ["_internal", "inbox", cell], false);
			if (!inbox) result.skipped.push(out(`_internal/inbox/${cell}/`));
		}
	} catch {}
	const conflict = (id: string, meta: Meta, body: string) => {
		const name = `${id}__from_${cell}.md`;
		const file = conflicts && libraryFile(real, conflicts, name);
		if (!file) {
			result.skipped.push(`_internal/conflicts/${name} leads out of the library or is no file: not archived`);
			return;
		}
		writeLibraryFile(file, renderLeaf(meta, body));
		result.conflicts++;
	};
	return locked(internal, () => {
		let published = false;
		for (const name of inbox ? mdFiles(inbox) : []) {
			const file = libraryFile(real, inbox as string, name);
			if (!file?.exists) {
				result.skipped.push(`${name}: leads out of the library or is no file`);
				continue;
			}
			let draft: { meta: Meta; body: string };
			try {
				draft = splitFrontmatter(readText(file.path));
				checkLeaf(draft.meta);
			} catch (e) {
				result.skipped.push(`${name}: ${message(e)}`);
				continue;
			}
			const { meta, body } = draft;
			const scope = meta.scope as "global" | "suite";
			// A LIBERO-plus cell (`_plus_` in its tag) has its own suite notes, `suite: <family>_plus`: task 5 of
			// the plus suite is another scene than task 5 of the standard/pro one, whose names stay as they are.
			const plus = /(^|_)plus_/.test(cell);
			if (scope === "suite" && plus !== /_plus$/.test(str(meta.suite))) {
				result.skipped.push(
					`${name}: suite ${repr(meta.suite)} ${plus ? "must end with _plus for" : "must not carry _plus for"} cell ${cell}`,
				);
				continue;
			}
			const id = canonicalId(name, meta);
			if (!id || id.includes("/") || id.includes("\\") || id.startsWith(".")) {
				result.skipped.push(`${name}: id ${repr(id)} is not a file name`);
				continue;
			}
			meta.id = id;
			const tier = tiers[scope];
			const dest = tier && libraryFile(real, tier, `${id}.md`);
			if (!dest) {
				result.skipped.push(`${name}: ${scope}/${id}.md leads out of the library or is no file: left as it is`);
				continue;
			}
			published = true;
			if (!dest.exists) {
				writeLibraryFile(dest, renderLeaf(meta, body));
				result[scope]++;
				continue;
			}
			let old: { meta: Meta; body: string };
			try {
				old = splitFrontmatter(readText(dest.path));
			} catch {
				conflict(id, meta, body);
				result.skipped.push(`${name}: existing non-mergeable note ${id}.md left untouched`);
				continue;
			}
			if (list(isMap(old.meta.evidence) ? old.meta.evidence.cells : undefined).includes(cell)) continue;
			writeLibraryFile(dest, renderLeaf(mergeEvidence(old.meta, meta), old.body));
			result.evidence++;
			if (body.trim() !== old.body.trim()) conflict(id, meta, body);
		}
		if (published && inboxes && merged) {
			rmSync(join(merged, cell), { recursive: true, force: true });
			renameSync(join(inboxes, cell), join(merged, cell));
		}
		const pair = [`${cell}.json`, `${cell}_recipe.jsonl`];
		// The pair as the run left it: regular files (a link there would copy where it leads into the library).
		const sources = pair.map((f) => {
			try {
				return lstatSync(join(runDir, f));
			} catch {
				return undefined;
			}
		});
		if (solved && sources.every((s) => s !== undefined)) {
			const task = tiers.task;
			const dests = task ? pair.map((f) => libraryFile(real, task, f)) : [];
			if (!sources.every((s) => s?.isFile()))
				result.skipped.push(`the task pair in ${runDir} is not two regular files: not copied`);
			else if (!task || !dests.every((d) => d !== undefined))
				result.skipped.push("task_only/'s pair leads out of the library or is no file: not copied");
			else if (dests.every((d) => !d.exists)) {
				pair.forEach((f, i) => {
					const from = join(runDir, f);
					writeLibraryFile(dests[i], readFileSync(from));
					const at = sources[i] as Stats;
					chmodSync(dests[i].path, at.mode & 0o777);
					utimesSync(dests[i].path, at.atime, at.mtime);
				});
				result.task = 1;
			} else if (dests.some((d) => !d.exists)) result.skipped.push("incomplete existing task audit/recipe pair");
		}
		try {
			rebuildIndex(real);
		} catch (e) {
			result.skipped.push(message(e));
		}
		return result;
	});
}

/** The leaves of a tier of the library (resolved root `real`): files in it, through links that stay in it. */
function leaves(real: string, scope: string): { name: string; meta: Meta }[] {
	const dir = libraryDir(real, [scope], false);
	return (dir ? mdFiles(dir) : []).flatMap((name) => {
		const file = libraryFile(real, dir as string, name);
		if (!file?.exists) return [];
		try {
			return [{ name, meta: splitFrontmatter(readText(file.path)).meta }];
		} catch {
			return [];
		}
	});
}

/**
 * Regenerate MEMORY.md from global/ and suite/ frontmatter; nothing is written without leaves, nor through a
 * MEMORY.md that leads out of the library (an error).
 */
export function rebuildIndex(root: string): string | undefined {
	let real: string;
	try {
		real = realpathSync.native(root);
	} catch {
		return undefined;
	}
	const groups = { global: leaves(real, "global"), suite: leaves(real, "suite") };
	if (!groups.global.length && !groups.suite.length) return undefined;
	const lines = ["# Layered memory index", "", "Generated from memory leaf frontmatter."];
	for (const [scope, title] of [
		["global", "Global"],
		["suite", "Suite"],
	] as const) {
		lines.push("", `## ${title}`, "");
		if (!groups[scope].length) lines.push("_(none)_");
		for (const { name, meta } of groups[scope]) {
			const applies = meta.applies_when || "";
			lines.push(`- [${meta.title || meta.id || name}](${scope}/${name})${applies ? ` — ${applies}` : ""}`);
		}
	}
	const index = libraryFile(real, real, "MEMORY.md");
	if (!index) throw new Error(`${join(root, "MEMORY.md")} leads out of the library or is no file: not regenerated`);
	writeLibraryFile(index, `${lines.join("\n")}\n`);
	return join(root, "MEMORY.md");
}

/** Schema problems of frontmatter-bearing global/ and suite/ leaves (plain Markdown passes). */
export function validateMemory(root: string): string[] {
	const problems: string[] = [];
	const ids = new Map<string, string>();
	for (const scope of SCOPES) {
		for (const name of mdFiles(join(root, scope))) {
			const rel = `${scope}/${name}`;
			const text = readText(join(root, rel));
			if (!text.startsWith("---")) continue;
			let meta: Meta;
			try {
				meta = splitFrontmatter(text).meta;
				checkLeaf(meta);
			} catch (e) {
				problems.push(`${rel}: ${message(e)}`);
				continue;
			}
			const id = String(meta.id || "");
			if (id !== name.slice(0, -3)) problems.push(`${rel}: id ${repr(id)} does not match filename`);
			if (ids.has(id)) problems.push(`${rel}: duplicate id also in ${ids.get(id)}`);
			ids.set(id, rel);
		}
	}
	return problems;
}
