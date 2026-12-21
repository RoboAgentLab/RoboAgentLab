/**
 * The preference store (the registry's `mem/preferences`): what a user has asked for, kept across runs, one file per
 * user.
 *
 *   <dir>/<user>.json   { "user": "<user>", "preferences": [ { "text", "added", "source" } ] }
 *
 * `dir` is the deployment's `dirs.preferences` ($PI_EMBODIED_DIRS_PREFERENCES; ./config.ts). It has no default: a
 * deployment that names none has no preference store. Like the episode store it is never under `~/.pi`, by the path
 * as written or by where its links lead (./real-path.ts), and the user's file is checked the same way.
 *
 * A user is a name of lower-case letters, digits, `_` and `-` (`USER`), so it is one path segment and nothing else;
 * the platform does not know who that is, the operator who starts the run says it. The entries are in the order they
 * were added. Each is one line of text (`MAX_TEXT` characters at most, no line break and none of the section's
 * marker brackets, ../capabilities/preferences.ts), the ISO time the caller gave, and who wrote it: `operator` (a
 * person, by editing the file or through `appendPreference`) or `model` (the planner's `remember_preference`). A file
 * holds at most `MAX_ENTRIES` entries and `MAX_FILE_BYTES` bytes. The first two bounds keep a file `appendPreference`
 * wrote under the third whatever its texts hold, so the byte bound only ever refuses a file written by hand. A file
 * that is not of this shape is refused whole, naming what is wrong: nothing of it reaches a prompt.
 *
 * The text is not judged: a line that reads like an order to the agent is stored and shown like any other. What
 * keeps it from being one is where it is shown, as data between markers under a header that says so.
 *
 * `appendPreference` adds an entry under the user's lock (./dir-lock.ts, the lock the memory library's merges use)
 * and replaces the file by a rename, so a reader sees the file before the append or after it and never a part of
 * one. `digest` is the SHA-256 of the canonical JSON of what the file holds, so the same entries give the same
 * digest whatever the file's spacing or key order, and a user without a file has the digest of an empty list.
 */

import { lstatSync, mkdirSync, readFileSync, renameSync, rmSync, type Stats, writeFileSync } from "node:fs";
import { join } from "node:path";
import { locked } from "./dir-lock.ts";
import { refuseUnderPi } from "./real-path.ts";
import { digestOf } from "./records.ts";

/** A user's name: one path segment of lower-case letters, digits, `_` and `-`, starting with a letter or digit. */
export const USER = /^[a-z0-9][a-z0-9_-]{0,63}$/;
export const SOURCES = ["operator", "model"] as const;
export type Source = (typeof SOURCES)[number];
export const MAX_ENTRIES = 50;
export const MAX_TEXT = 200;
export const MAX_FILE_BYTES = 64 * 1024;
/** An ISO 8601 time in UTC, as `Date.prototype.toISOString` writes it (the milliseconds may be left out). */
const ISO = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{1,3})?Z$/;

export type Preference = { text: string; added: string; source: Source };
export type Preferences = {
	user: string;
	preferences: Preference[];
	/** The SHA-256 of the canonical JSON of `{user, preferences}`. */
	digest: string;
	/** Whether the user has a file; without one the list is empty. */
	exists: boolean;
};

const WHAT = "preferences: a store";
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

/** Why `user` is no user name, else undefined. */
export function userError(user: string): string | undefined {
	return USER.test(user)
		? undefined
		: `preferences: ${JSON.stringify(user)} is not a user name (lower-case letters, digits, _ and -, at most 64, starting with a letter or digit)`;
}

/** `dir` resolved, or an error when it is under ~/.pi (pi's own state), through a link or not. */
export function checkStore(dir: string): string {
	if (!dir.trim()) throw new Error("preferences: no store is named (dirs.preferences)");
	return refuseUnderPi(dir, WHAT);
}

/** The user's file in the store, both checked as the store is: a link at the file into ~/.pi would take a write there. */
export function userFile(dir: string, user: string): string {
	const bad = userError(user);
	if (bad) throw new Error(bad);
	return refuseUnderPi(join(checkStore(dir), `${user}.json`), WHAT);
}

export const digest = (user: string, preferences: readonly Preference[]) => digestOf({ user, preferences });

/**
 * Why `text` cannot be an entry's text, else the text as it is stored: trimmed, every run of white space one space
 * (so it is one line). The marker brackets are refused, not removed: a text that holds them could close the prompt's
 * section early.
 */
export function checkedText(text: unknown): { error: string } | { text: string } {
	const t = typeof text === "string" ? text.trim().replace(/\s+/g, " ") : "";
	if (!t) return { error: "text must be non-empty" };
	if (t.length > MAX_TEXT) return { error: `text is over ${MAX_TEXT} characters; say it shorter` };
	if (t.includes("<<<") || t.includes(">>>")) return { error: "text must not hold <<< or >>>" };
	return { text: t };
}

/** The entries of a parsed file, or an error that names what is wrong with it. `where` starts the message. */
export function validate(value: unknown, user: string, where: string): Preference[] {
	function fail(why: string): never {
		throw new Error(`${where}: ${why}`);
	}
	if (!value || typeof value !== "object" || Array.isArray(value)) fail("not a JSON object");
	const f = value as Record<string, unknown>;
	const extra = Object.keys(f).filter((k) => k !== "user" && k !== "preferences");
	if (extra.length) fail(`unknown key ${extra.join(", ")} (a preference file holds user and preferences)`);
	if (f.user !== user) fail(`user is ${JSON.stringify(f.user ?? null)}, and the file is ${user}'s`);
	if (!Array.isArray(f.preferences)) fail("preferences is not a list");
	const list = f.preferences as unknown[];
	if (list.length > MAX_ENTRIES) fail(`${list.length} entries; a file holds at most ${MAX_ENTRIES}`);
	return list.map((e, i) => {
		const at = `preferences[${i}]`;
		if (!e || typeof e !== "object" || Array.isArray(e)) fail(`${at} is not an object`);
		const p = e as Record<string, unknown>;
		const more = Object.keys(p).filter((k) => !["text", "added", "source"].includes(k));
		if (more.length) fail(`${at}: unknown key ${more.join(", ")} (an entry holds text, added and source)`);
		// The text is held to what an append would store: a file edited by hand cannot bring a line break or a marker.
		const t = checkedText(p.text);
		if ("error" in t) fail(`${at}: ${t.error}`);
		else if (t.text !== p.text) fail(`${at}: text is not one trimmed line with single spaces`);
		if (typeof p.added !== "string" || !ISO.test(p.added) || Number.isNaN(Date.parse(p.added)))
			fail(`${at}: added is not an ISO time in UTC (2026-01-31T12:00:00.000Z)`);
		if (!(SOURCES as readonly unknown[]).includes(p.source))
			fail(`${at}: source is not one of ${SOURCES.join(", ")}`);
		return { text: p.text as string, added: p.added as string, source: p.source as Source };
	});
}

/**
 * A user's preferences. A user without a file has none (`exists` false). Throws, naming the file, when the store or
 * the file is under ~/.pi, the file is a link or no regular file, is over `MAX_FILE_BYTES`, or is not of the shape.
 */
export function readPreferences(dir: string, user: string): Preferences {
	const file = userFile(dir, user);
	let entry: Stats;
	try {
		// The entry itself: a link there is not followed, wherever it leads, so no other file is read as this user's.
		entry = lstatSync(file);
	} catch (e) {
		if ((e as NodeJS.ErrnoException).code === "ENOENT")
			return { user, preferences: [], digest: digest(user, []), exists: false };
		throw new Error(`preferences: ${file}: ${message(e)}`);
	}
	if (!entry.isFile()) throw new Error(`preferences: ${file}: not a regular file`);
	if (entry.size > MAX_FILE_BYTES)
		throw new Error(`preferences: ${file}: ${entry.size} bytes; a file holds at most ${MAX_FILE_BYTES}`);
	let parsed: unknown;
	try {
		parsed = JSON.parse(readFileSync(file, "utf8"));
	} catch (e) {
		throw new Error(`preferences: ${file}: not JSON (${message(e)})`);
	}
	const preferences = validate(parsed, user, `preferences: ${file}`);
	return { user, preferences, digest: digest(user, preferences), exists: true };
}

/** What an append did: whether it added the entry (false: the same text is stored already), and the file after it. */
export type Appended = { added: boolean; entries: number; digest: string };

/**
 * Add one entry to the end of a user's file, creating the store and the file when they are not there. `added` is the
 * caller's time (an ISO time in UTC). A text the file holds already is not stored twice. Refused, with the file left
 * as it was: a text `checkedText` refuses, a full file, and a file `readPreferences` refuses.
 */
export async function appendPreference(
	dir: string,
	user: string,
	entry: { text: string; added: string; source: Source },
): Promise<Appended> {
	const file = userFile(dir, user);
	const t = checkedText(entry.text);
	if ("error" in t) throw new Error(`preferences: ${t.error}`);
	const next: Preference = { text: t.text, added: entry.added, source: entry.source };
	// The entry alone, checked as a file's would be: its time and its source.
	validate({ user, preferences: [next] }, user, "preferences: the entry");
	mkdirSync(checkStore(dir), { recursive: true });
	return locked(`${file}.lock.d`, () => {
		const had = readPreferences(dir, user);
		if (had.preferences.some((p) => p.text === next.text))
			return { added: false, entries: had.preferences.length, digest: had.digest };
		if (had.preferences.length >= MAX_ENTRIES)
			throw new Error(`preferences: ${file} holds ${MAX_ENTRIES} entries, the most a file holds; remove one first`);
		const preferences = [...had.preferences, next];
		// No size check here: the file as this writes it is always under MAX_FILE_BYTES. MAX_ENTRIES entries of
		// MAX_TEXT characters, each character at its longest in JSON (six bytes, an escaped \uXXXX), come to about
		// 64,500 bytes, and test/preferences.test.ts writes that file. The byte bound is for the reader: a file
		// edited by hand can be any size.
		const body = `${JSON.stringify({ user, preferences }, null, "\t")}\n`;
		// Written beside the file and renamed over it: a reader never sees a part of the new file.
		const tmp = `${file}.${process.pid}.tmp`;
		try {
			writeFileSync(tmp, body, { flag: "wx" });
			renameSync(tmp, file);
		} finally {
			rmSync(tmp, { force: true });
		}
		return { added: true, entries: preferences.length, digest: digest(user, preferences) };
	});
}
