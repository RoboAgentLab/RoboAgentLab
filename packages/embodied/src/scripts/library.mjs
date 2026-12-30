#!/usr/bin/env node
/**
 * library.mjs: memory and program libraries, and harnesses, as records (src/infra/libraries.ts).
 *
 *   library.mjs snapshot <dir> --kind memory|skill|harness [--parent <record id>]... [--pipeline <name>] [--store <dir>]
 *       Record the library under <dir> (its files' bytes go into the store's blobs/) and print the record. --parent
 *       names the library record it was made from: a candidate of the revision gate (gate.mjs propose) names its parent.
 *       A harness folder is read as a run would read it first (src/infra/harness.ts), and one no run could is refused; so
 *       is a skill library with a SKILL.md (src/infra/skill-library.ts), and any other is a program library.
 *   library.mjs checkout <id> [--current] [--to <dir>] [--store <dir>]
 *       Write record <id>'s files out and print the directory: the store's shared, read-only checkouts/<id>/, or with
 *       --to a new writable directory (a working copy to explore in). With --current, <id> is the root and the library
 *       checked out is the one its accepted revisions lead to (gate.mjs current).
 *   library.mjs digest <dir> --kind memory|skill|harness
 *       The digest a run records for the library under <dir> (context_version.memory_digest, flash_plans_digest,
 *       skills_digest, harness_digest).
 *   library.mjs diff <dir> <id> [--store <dir>]
 *       How the library under <dir> differs from record <id>: exit 0 when it does not, 2 when it does.
 *
 * The store is --store, else $PI_EMBODIED_DIRS_RECORDS. A run reads a checked-out memory library through dirs.memory
 * (PI_EMBODIED_DIRS_MEMORY) with --memory-profile local, a program library through dirs.flash_plans, a
 * skill library with --skill-library, and a harness with
 * the flags harness-flags.mjs prints for it. Exit 1 on an error.
 */
import { parseArgs } from "node:util";
import { current } from "../infra/gate.ts";
import { readHarness } from "../infra/harness.ts";
import {
	checkoutLibrary,
	isLibraryKind,
	LIBRARY_KINDS,
	libraryDiff,
	libraryDigest,
	readLibraryRecord,
	snapshotLibrary,
} from "../infra/libraries.ts";
import { kindOfId, storeDir } from "../infra/records.ts";
import { isSkillLibrary, libraryRunError, readSkillLibrary } from "../infra/skill-library.ts";

const USAGE = [
	"usage: library.mjs snapshot <dir> --kind memory|skill|harness [--parent <id>]... [--pipeline <name>] [--store <dir>]",
	"       library.mjs checkout <id> [--current] [--to <dir>] [--store <dir>]",
	"       library.mjs digest <dir> --kind memory|skill|harness",
	"       library.mjs diff <dir> <id> [--store <dir>]",
].join("\n");

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			kind: { type: "string" },
			parent: { type: "string", multiple: true },
			pipeline: { type: "string" },
			store: { type: "string" },
			to: { type: "string" },
			current: { type: "boolean" },
		},
	});
	const [command, ...args] = positionals;
	const kind = () => {
		if (!isLibraryKind(values.kind)) throw new Error(`--kind must be ${LIBRARY_KINDS.join(" or ")}\n${USAGE}`);
		return values.kind;
	};
	const want = (n) => {
		if (args.length !== n) throw new Error(USAGE);
	};
	if (command === "snapshot") {
		want(1);
		const store = storeDir(values.store);
		if (kind() === "harness") readHarness(args[0]);
		if (kind() === "skill" && isSkillLibrary(args[0])) {
			const why = libraryRunError(readSkillLibrary(args[0]).skills);
			if (why) throw new Error(`${args[0]}: ${why}`);
		}
		const { record, existed } = snapshotLibrary(store, kind(), args[0], {
			pipeline: values.pipeline,
			parents: values.parent ?? [],
		});
		console.error(`${existed ? "already stored" : "stored"} ${record.id} in ${store}`);
		console.log(JSON.stringify(record, null, 2));
	} else if (command === "checkout") {
		want(1);
		const store = storeDir(values.store);
		let id = args[0];
		if (values.current) {
			const k = kindOfId(id);
			if (!isLibraryKind(k)) throw new Error(`${id} is not a library record (${LIBRARY_KINDS.join(" or ")})`);
			const at = current(store, k, id);
			console.error(`current ${k}: ${at.head} (${at.path.length} accepted revisions from ${id})`);
			id = at.head;
		}
		const { dir, reused } = checkoutLibrary(store, id, values.to);
		console.error(`${reused ? "verified" : "checked out"} ${id} in ${dir}`);
		console.log(dir);
	} else if (command === "digest") {
		want(1);
		console.log(libraryDigest(args[0], kind()));
	} else if (command === "diff") {
		want(2);
		const record = readLibraryRecord(storeDir(values.store), args[1]);
		const diff = libraryDiff(args[0], record.kind, record.body.files);
		for (const d of diff) console.log(d);
		process.exitCode = diff.length ? 2 : 0;
	} else throw new Error(USAGE);
} catch (e) {
	console.error(`library: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
