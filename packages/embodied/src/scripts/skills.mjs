#!/usr/bin/env node
/**
 * skills.mjs: libraries of skills (src/infra/skill-library.ts), which a run reads with --skill-library.
 *
 *   skills.mjs check <library> [--python <exe>]
 *       Read the library as a run would, have the services check the form of its code and run every skill's cases.
 *       Prints what it holds; exit 2 when a case fails.
 *   skills.mjs admit <candidate> --library <library> --out <new folder> [--replace] [--untested] [--python <exe>]
 *       A new version of <library> with one candidate of an inbox in it (<inbox>/<id>, or its <name> folder), once the
 *       code of all of it checks and every case passes. A skill of the same name is replaced only with --replace, and
 *       code without a case is taken only with --untested. <library> is not changed, and nothing is adopted:
 *       `library.mjs snapshot <new folder> --kind skill --parent <id>` records the version, and gate.mjs (--kind skill)
 *       compares runs with each before it is the current one.
 *   skills.mjs import (--harness <folder> | --memory <library>) --out <new folder> [--python <exe>]
 *       A new library from the tools of a harness folder, or from the general notes (global/) of a memory library. The
 *       source is not changed.
 *   skills.mjs stats <library> [--evals <eval dir>]... [--root <record id> [--store <dir>]]
 *       For each skill: how it stands (verified: in the library the gate accepts now from --root, brought in by an
 *       accepted revision), and from the eval dirs' results how many runs had it, how often they loaded and called it,
 *       and how many of the runs that did succeeded.
 *
 * --python is the services' Python (else $PI_EMBODIED_PYTHON, else python3, with numpy). Code runs only in cases, and only
 * in the sandbox of code mode (utils/skill_cases.py): where the services would refuse a program, `check` and `admit`
 * refuse too. The store is --store, else $PI_EMBODIED_DIRS_RECORDS. Exit 1 on an error.
 */
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, renameSync, rmSync } from "node:fs";
import { basename, dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { splitFrontmatter } from "../capabilities/memory/corpus.ts";
import { readResults } from "../infra/eval-report.ts";
import { current, readRevision } from "../infra/gate.ts";
import { readHarness } from "../infra/harness.ts";
import { refuseUnderPi } from "../infra/real-path.ts";
import { storeDir } from "../infra/records.ts";
import {
	codeOf,
	draftOf,
	draftSkill,
	libraryRunError,
	readSkill,
	readSkillLibrary,
	readSkillRecord,
	skillFiles,
	skillOfLeaf,
	skillOfTool,
	standing,
	usable,
	usage,
	writeSkillFolder,
} from "../infra/skill-library.ts";

const USAGE = [
	"usage: skills.mjs check <library> [--python <exe>]",
	"       skills.mjs admit <candidate> --library <library> --out <new folder> [--replace] [--untested] [--python <exe>]",
	"       skills.mjs import (--harness <folder> | --memory <library>) --out <new folder> [--python <exe>]",
	"       skills.mjs stats <library> [--evals <eval dir>]... [--root <record id> [--store <dir>]]",
].join("\n");
const CASES = "pi_embodied_services.utils.skill_cases";
const services = fileURLToPath(new URL("../../../../services/", import.meta.url));

/** The services' descriptions of `tools` and what their cases gave; throws when the code is refused or no case can run. */
function servicesCheck(python, tools, cases = {}) {
	if (!tools.length) return { tools: [], cases: [] };
	const n = Object.values(cases).flat().length;
	const ran = spawnSync(python, ["-m", CASES], {
		cwd: services,
		encoding: "utf8",
		input: JSON.stringify({ tools, cases }),
		timeout: 60_000 + n * 30_000,
		maxBuffer: 64 * 1024 * 1024,
	});
	try {
		if (ran.status === 0 || ran.status === 1) return JSON.parse(ran.stdout);
	} catch {}
	throw new Error(ran.error?.message ?? ((ran.stderr || "").trim().slice(-800) || `${python} -m ${CASES}: exit ${ran.status ?? ran.signal}`));
}

/** Everything a run asks of a library, and its cases. */
function checked(python, library) {
	const why = libraryRunError(library.skills);
	if (why) throw new Error(`${library.dir}: ${why}`);
	const cases = Object.fromEntries(usable(library.skills).flatMap((s) => (s.cases.length ? [[s.code.name, s.cases]] : [])));
	return servicesCheck(python, codeOf(library.skills), cases);
}

/** Writes a new library at `out` through a folder beside it, so that `out` is a whole library or is not there. */
function build(out, fill) {
	const to = refuseUnderPi(out, "skills: a folder");
	if (existsSync(to)) throw new Error(`${out} already exists: a version never overwrites another`);
	mkdirSync(dirname(to), { recursive: true });
	const tmp = mkdtempSync(join(dirname(to), `.${basename(to)}-`));
	try {
		const result = fill(tmp);
		chmodSync(tmp, 0o755);
		renameSync(tmp, to);
		return result;
	} catch (e) {
		rmSync(tmp, { recursive: true, force: true });
		throw e;
	}
}

const copy = (library, s, to) =>
	writeSkillFolder(to, s.name, new Map(Object.keys(s.files).map((f) => [f, readFileSync(join(library.dir, s.name, f))])));

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			library: { type: "string" },
			out: { type: "string" },
			replace: { type: "boolean" },
			untested: { type: "boolean" },
			harness: { type: "string" },
			memory: { type: "string" },
			evals: { type: "string", multiple: true },
			root: { type: "string" },
			store: { type: "string" },
			python: { type: "string" },
		},
	});
	const [command, ...args] = positionals;
	const want = (n, ...options) => {
		const extra = Object.keys(values).filter((k) => !options.includes(k));
		if (args.length !== n || extra.length) throw new Error(USAGE);
	};
	const exe = values.python?.trim() || process.env.PI_EMBODIED_PYTHON?.trim() || "python3";
	const python = exe.includes("/") ? resolve(exe) : exe; // it is started in the services' folder
	const print = (o) => console.log(JSON.stringify(o, null, 2));
	if (command === "check") {
		want(1, "python");
		const library = readSkillLibrary(args[0]);
		const ran = checked(python, library);
		const failed = ran.cases.filter((c) => !c.ok);
		print({
			digest: library.digest,
			skills: library.skills.map((s) => ({
				name: s.name,
				...(s.status ? { status: s.status } : {}),
				sha256: s.sha256,
				signature: ran.tools.find((t) => t.name === s.code?.name)?.signature ?? null,
				cases: ran.cases.filter((c) => c.tool === s.code?.name).length,
			})),
			failed,
		});
		process.exitCode = failed.length ? 2 : 0;
	} else if (command === "admit") {
		want(1, "library", "out", "replace", "untested", "python");
		if (!values.library || !values.out) throw new Error(USAGE);
		const library = readSkillLibrary(values.library);
		let from = resolve(args[0]);
		if (!existsSync(join(from, "SKILL.md"))) {
			const inside = readdirSync(from);
			if (inside.length !== 1) throw new Error(`${args[0]} is no candidate: it holds ${inside.length} entries, not one skill`);
			from = join(from, inside[0]);
		}
		const candidate = readSkill(from);
		if (candidate.status === "deprecated") throw new Error(`${candidate.name} is deprecated: it is no candidate`);
		if (library.skills.some((s) => s.name === candidate.name) && !values.replace)
			throw new Error(`${values.library} has a skill named ${candidate.name}: --replace puts the candidate in its place`);
		if (candidate.code && !candidate.cases.length && !values.untested)
			throw new Error(`${candidate.name} has code and no cases.json, so nothing would test it: write one, or take it with --untested`);
		const made = build(values.out, (tmp) => {
			for (const s of library.skills) if (s.name !== candidate.name) copy(library, s, tmp);
			writeSkillFolder(tmp, candidate.name, skillFiles(draftOf(candidate)));
			const next = readSkillLibrary(tmp);
			const failed = checked(python, next).cases.filter((c) => !c.ok);
			if (failed.length)
				throw new Error(`a case fails: ${failed.map((c) => `${c.tool} ${c.case}: ${c.why}`).join("; ")}`);
			return next;
		});
		print({ library: resolve(values.out), digest: made.digest, admitted: candidate.name, parent: library.digest });
	} else if (command === "import") {
		want(0, "harness", "memory", "out", "python");
		if (!values.out || (values.harness === undefined) === (values.memory === undefined)) throw new Error(USAGE);
		let drafts;
		if (values.harness !== undefined) {
			const { tools } = readHarness(values.harness);
			if (!tools.length) throw new Error(`${values.harness} has no tools`);
			const docs = new Map(servicesCheck(python, tools).tools.map((t) => [t.name, t.doc]));
			drafts = tools.map((t) => skillOfTool(t, docs.get(t.name)));
		} else {
			const dir = join(refuseUnderPi(values.memory, "skills: a memory library"), "global");
			// Regular files only, as recall reads them: a link could lead out of the library.
			const files = readdirSync(dir, { withFileTypes: true }).filter((e) => e.isFile() && e.name.endsWith(".md"));
			if (!files.length) throw new Error(`${dir} holds no notes`);
			drafts = files.map((e) => {
				const { meta, body } = splitFrontmatter(readFileSync(join(dir, e.name), "utf8"));
				return skillOfLeaf(e.name, meta, body);
			});
		}
		const made = build(values.out, (tmp) => {
			for (const d of drafts) writeSkillFolder(tmp, draftSkill(d).name, skillFiles(d));
			const next = readSkillLibrary(tmp);
			const why = libraryRunError(next.skills);
			if (why) throw new Error(why);
			return next;
		});
		print({ library: resolve(values.out), digest: made.digest, skills: made.skills.map((s) => s.name) });
	} else if (command === "stats") {
		want(1, "evals", "root", "store");
		if (values.store !== undefined && values.root === undefined) throw new Error(`--store needs --root\n${USAGE}`);
		const library = readSkillLibrary(args[0]);
		const used = usage(library.skills, (values.evals ?? []).flatMap((dir) => readResults(dir).map((c) => c.result)));
		let path = [];
		const records = new Map();
		let read = () => null;
		if (values.root !== undefined) {
			const store = storeDir(values.store);
			path = current(store, "skill", values.root).path.map((id) => readRevision(store, id));
			read = (id) => {
				if (!records.has(id)) records.set(id, readSkillRecord(store, id));
				return records.get(id);
			};
		}
		print({
			digest: library.digest,
			skills: library.skills.map((s) => ({ name: s.name, sha256: s.sha256, ...standing(s, { path, read }), ...used.get(s.name) })),
		});
	} else throw new Error(USAGE);
} catch (e) {
	const why = e instanceof Error ? e.message : String(e);
	console.error(why.startsWith("skills: ") ? why : `skills: ${why}`);
	process.exit(1);
}
