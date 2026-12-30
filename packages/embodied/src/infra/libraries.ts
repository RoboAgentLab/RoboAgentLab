/**
 * Library records: a memory library (`memory`: the cross-episode notes a run reads, `mem/lessons`), a program library
 * (`skill`: the plans Flash replays from `dirs.flash_plans`, or the skills a planner reads, `mem/skills`,
 * ./skill-library.ts) or a harness (`harness`: a prompt section and
 * the flags it needs, `evo/harness`, ./harness.ts) as a record of its files (./records.ts), so that the revision gate
 * (./gate.ts) compares two versions and a run reads the one it accepted.
 *
 * A library record's body is `{files: {"<path>": "<sha256>"}}`: every regular file under the library's directory, by
 * its `/`-separated path there, less what is no library content (a memory library's `_internal/`: the explorer's
 * inboxes, merge archives and conflicts, which the memory sync leaves alone too). The record's `digest` is then the
 * library's digest, which a run records at its start (`context_version.memory_digest`, `flash_plans_digest`,
 * `skills_digest`, `harness_digest`) and the eval report carries in its composition (`memory`, `skills`, `harness`). Each file's bytes are
 * kept once, by their digest, in the store's `blobs/`.
 *
 * A library holds files only: a snapshot refuses a symbolic link or any other entry, and the digest of a library that
 * has one names it, so that no record matches a run that read it.
 *
 * A checkout writes a record's files out: by default into the store's `checkouts/<id>/`, read-only and shared (a later
 * checkout verifies it before handing it out again, and refuses a changed one), or into a new directory (`to`),
 * writable: an explorer's working copy, whose next snapshot is a candidate.
 */

import { createHash } from "node:crypto";
import {
	existsSync,
	linkSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	renameSync,
	rmdirSync,
	rmSync,
	statSync,
	writeFileSync,
} from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { type Artifact, digestOf, kindOfId, makeArtifact, readArtifact, writeArtifact } from "./records.ts";

export const LIBRARY_KINDS = ["memory", "skill", "harness"] as const;
export type LibraryKind = (typeof LIBRARY_KINDS)[number];
export type Library = { files: Record<string, string> };

/** The top-level names of a library that are no content of it. */
export const NOT_CONTENT: Record<LibraryKind, readonly string[]> = { memory: ["_internal"], skill: [], harness: [] };

const HEX = /^[0-9a-f]{64}$/;
const sha256 = (b: Buffer) => createHash("sha256").update(b).digest("hex");

export const isLibraryKind = (k: unknown): k is LibraryKind => (LIBRARY_KINDS as readonly unknown[]).includes(k);

/** The regular files under `dir` by path (sorted), and every other entry (a link, a socket) by path with what it is. */
function walk(dir: string, skip: readonly string[]): { files: [string, string][]; other: string[] } {
	const files: [string, string][] = [];
	const other: string[] = [];
	const visit = (abs: string, rel: string) => {
		for (const e of readdirSync(abs, { withFileTypes: true })) {
			if (!rel && skip.includes(e.name)) continue;
			const r = rel ? `${rel}/${e.name}` : e.name;
			const a = join(abs, e.name);
			if (e.isDirectory()) visit(a, r);
			else if (e.isFile()) files.push([r, a]);
			else other.push(`${r} (${e.isSymbolicLink() ? "link" : "not a file"})`);
		}
	};
	if (existsSync(dir)) visit(dir, "");
	const byPath = (a: string, b: string) => (a < b ? -1 : a > b ? 1 : 0);
	return { files: files.sort((a, b) => byPath(a[0], b[0])), other: other.sort(byPath) };
}

/** The library under `dir` as a record body would hold it, with the entries a record cannot hold. */
export function readLibrary(dir: string, kind: LibraryKind): Library & { other: string[] } {
	const { files, other } = walk(dir, NOT_CONTENT[kind]);
	return { files: Object.fromEntries(files.map(([r, a]) => [r, sha256(readFileSync(a))])), other };
}

/**
 * The digest a run records for the library under `dir` (none there: an empty library): its record's digest when it
 * holds files only; with another entry, a digest no record has.
 */
export function libraryDigest(dir: string, kind: LibraryKind): string {
	const { files, other } = readLibrary(dir, kind);
	return digestOf(other.length ? { files, other } : { files });
}

/** The digest of the one-file library that holds `file` under its own name (a plan --flash-plan names). */
export function fileLibraryDigest(file: string): string {
	return digestOf({ files: { [basename(file)]: sha256(readFileSync(file)) } });
}

/** Store `bytes` under their digest in `<store>/blobs/`, once; a blob there with other bytes is refused. */
function putBlob(store: string, hash: string, bytes: Buffer) {
	const dir = join(store, "blobs");
	const path = join(dir, hash);
	const check = () => {
		if (sha256(readFileSync(path)) !== hash) throw new Error(`${path} does not hold the bytes its name says`);
	};
	if (existsSync(path)) return check();
	mkdirSync(dir, { recursive: true });
	const tmp = `${path}.${process.pid}.tmp`;
	try {
		writeFileSync(tmp, bytes, { flag: "wx", mode: 0o444 });
		linkSync(tmp, path);
	} catch (e) {
		if ((e as NodeJS.ErrnoException).code !== "EEXIST" || !existsSync(path)) throw e;
		check();
	} finally {
		rmSync(tmp, { force: true });
	}
}

/** The bytes of a record's file `rel` from `<store>/blobs/`, by the digest the record gives and checked against it. */
export function readBlob(store: string, rel: string, hash: string): Buffer {
	const blob = join(store, "blobs", hash);
	if (!existsSync(blob)) throw new Error(`the bytes of ${rel} (${hash}) are not in ${join(store, "blobs")}`);
	const bytes = readFileSync(blob);
	if (sha256(bytes) !== hash) throw new Error(`${blob} does not hold the bytes its name says`);
	return bytes;
}

/**
 * Record the library under `dir` as a `kind` record (its files' bytes into the store's blobs), with its `parents` (the
 * library it was made from, for one). The record of a library already stored is the stored one (`existed`).
 */
export function snapshotLibrary(
	store: string,
	kind: LibraryKind,
	dir: string,
	o: {
		pipeline?: string;
		parents?: string[];
		params?: Record<string, unknown>;
		run?: string | null;
		created?: string;
	} = {},
): { record: Artifact<Library>; existed: boolean } {
	if (!existsSync(dir) || !statSync(dir).isDirectory()) throw new Error(`${dir}: no such directory`);
	const { files, other } = walk(dir, NOT_CONTENT[kind]);
	if (other.length)
		throw new Error(
			`${dir} holds ${other.slice(0, 5).join(", ")}${other.length > 5 ? ` and ${other.length - 5} more` : ""}: a ${kind} record holds regular files only`,
		);
	const body: Library = { files: {} };
	for (const [rel, abs] of files) {
		// One read: the bytes stored are the bytes hashed.
		const bytes = readFileSync(abs);
		const hash = sha256(bytes);
		putBlob(store, hash, bytes);
		body.files[rel] = hash;
	}
	const record = makeArtifact(kind, body, {
		pipeline: o.pipeline || "snapshot",
		params: o.params,
		run: o.run,
		parents: o.parents,
		created: o.created,
	});
	return writeArtifact(store, record);
}

/** Why a library record's body cannot be checked out (a path that leaves its directory, a malformed digest), or undefined. */
export function libraryError(kind: LibraryKind, body: unknown): string | undefined {
	const files = (body as { files?: unknown } | null)?.files;
	if (!files || typeof files !== "object" || Array.isArray(files)) return "its body has no files";
	for (const [rel, hash] of Object.entries(files)) {
		const parts = rel.split("/");
		if (!rel || rel.includes("\\") || rel.includes("\0") || parts.some((p) => p === "" || p === "." || p === ".."))
			return `${JSON.stringify(rel)} is no path inside a library`;
		if (NOT_CONTENT[kind].includes(parts[0])) return `${rel} is no content of a ${kind} library`;
		if (typeof hash !== "string" || !HEX.test(hash)) return `${rel} has no sha256 digest`;
	}
	return undefined;
}

/** How the library under `dir` differs from `files` (a record's): paths missing, changed, extra, and other entries. */
export function libraryDiff(dir: string, kind: LibraryKind, files: Record<string, string>): string[] {
	const got = readLibrary(dir, kind);
	const out: string[] = [];
	for (const [rel, hash] of Object.entries(files))
		if (!(rel in got.files)) out.push(`missing ${rel}`);
		else if (got.files[rel] !== hash) out.push(`changed ${rel}`);
	for (const rel of Object.keys(got.files)) if (!(rel in files)) out.push(`extra ${rel}`);
	for (const o of got.other) out.push(`not a file: ${o}`);
	return out;
}

/** A library record of the store, checked as one. */
export function readLibraryRecord(store: string, id: string): Artifact<Library> & { kind: LibraryKind } {
	const kind = kindOfId(id);
	if (!isLibraryKind(kind)) throw new Error(`${id} is not a library record (${LIBRARY_KINDS.join(" or ")})`);
	const record = readArtifact<Library>(store, id);
	const bad = libraryError(kind, record.body);
	if (bad) throw new Error(`${id}: ${bad}`);
	return record as Artifact<Library> & { kind: LibraryKind };
}

/**
 * Write the files of library record `id` out, and give the directory. Without `to`, into the store's shared
 * `checkouts/<id>/` (files read-only): one already there is verified and handed out again (`reused`), one that changed
 * is refused. With `to`, into that new (or empty) directory, writable.
 */
export function checkoutLibrary(store: string, id: string, to?: string): { dir: string; reused: boolean } {
	const record = readLibraryRecord(store, id);
	const target = to ? resolve(to) : join(resolve(store), "checkouts", id);
	const verified = () => {
		const diff = libraryDiff(target, record.kind, record.body.files);
		if (diff.length)
			throw new Error(
				`${target} is not ${id} any more (${diff.slice(0, 5).join("; ")}${diff.length > 5 ? `; ${diff.length - 5} more` : ""}): remove it and check out again`,
			);
		return { dir: target, reused: true };
	};
	if (existsSync(target)) {
		if (!to) return verified();
		if (!statSync(target).isDirectory() || readdirSync(target).length)
			throw new Error(`${target} exists and is not an empty directory`);
	}
	mkdirSync(dirname(target), { recursive: true });
	const tmp = mkdtempSync(join(dirname(target), ".checkout-"));
	try {
		for (const [rel, hash] of Object.entries(record.body.files)) {
			const bytes = readBlob(store, rel, hash);
			const path = join(tmp, ...rel.split("/"));
			mkdirSync(dirname(path), { recursive: true });
			writeFileSync(path, bytes, { flag: "wx", mode: to ? 0o644 : 0o444 });
		}
		if (to && existsSync(target)) rmdirSync(target);
		renameSync(tmp, target);
	} catch (e) {
		rmSync(tmp, { recursive: true, force: true });
		// Another checkout of the same record won the rename: its directory is verified like any other.
		const code = (e as NodeJS.ErrnoException).code;
		if (!to && (code === "EEXIST" || code === "ENOTEMPTY") && existsSync(target)) return verified();
		throw e;
	}
	return { dir: target, reused: false };
}
