/**
 * A library of skills as a folder (`mem/skills`), in the form of the Agent Skills directories: one folder per skill,
 *
 *   <library>/<name>/SKILL.md     frontmatter, then what the planner reads when it loads the skill
 *   <library>/<name>/skill.py     optional: one Python function, the name with `_` for `-`, that a program or
 *                                 `use_skill` calls; a first parameter `robot` gives it the primitives it names
 *   <library>/<name>/cases.json   optional, beside a skill.py: calls of it with canned answers
 *                                 (services' utils/skill_cases.py says what a case holds)
 *
 * The frontmatter is `name` (the folder's), `description` and `when` (one line each: what the prompt shows), and
 * optionally `license`, `compatibility`, `metadata` and `status`. A run reads the folder with `--skill-library`
 * (../capabilities/skill-library.ts), and ./libraries.ts stores it as a `skill` record, whose digest is `digest` here.
 *
 * `status` may be `candidate` (written by a run's save_skill and not admitted: no run takes a library that holds one) or
 * `deprecated` (kept, and neither shown nor called). It is never `verified`: a file cannot say that of itself. That is
 * read off the revision gate and the runs' results (`standing`, `usage`; ../scripts/skills.mjs stats).
 *
 * The folder holds these files only, so whatever is in the digest is something a run reads: an Agent Skills directory
 * with scripts/ or references/ is refused, and so are links, text that is no UTF-8 and more than the bounds below. The
 * form of a skill.py is the services' to check (`utils/tool_check.py`), as for a harness's tools (./harness.ts).
 */

import { createHash } from "node:crypto";
import { type Dirent, existsSync, lstatSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseFrontmatter } from "@earendil-works/pi-coding-agent";
import type { Revision } from "./gate.ts";
import { type HarnessTool, MAX_TOOL_BYTES, MAX_TOOLS } from "./harness.ts";
import { type Library, libraryError, readBlob } from "./libraries.ts";
import { refuseUnderPi } from "./real-path.ts";
import { digestOf, readArtifact } from "./records.ts";

export const MAX_SKILLS = 256;
export const MAX_SKILL_MD_BYTES = 32 * 1024;
export const MAX_CASES_BYTES = 32 * 1024;
export const MAX_CASES = 32;
export const MAX_LINE = 1024;
const FILES = ["SKILL.md", "skill.py", "cases.json"] as const;
const LIMIT: Record<string, number> = {
	"SKILL.md": MAX_SKILL_MD_BYTES,
	"skill.py": MAX_TOOL_BYTES,
	"cases.json": MAX_CASES_BYTES,
};
const HOLDS = `<name>/{${FILES.join(", ")}}`;
const KEYS = ["name", "description", "when", "status", "license", "compatibility", "metadata"];
export const STATUSES = ["candidate", "deprecated"] as const;
export type Status = (typeof STATUSES)[number];

export type Skill = {
	name: string;
	description: string;
	when: string;
	/** What the file says of itself; absent for a skill a run may use. */
	status?: Status;
	metadata: Record<string, unknown>;
	license?: string;
	compatibility?: string;
	/** SKILL.md after its frontmatter. */
	body: string;
	/** skill.py under its function's name. */
	code?: HarnessTool;
	cases: unknown[];
	/** The digest of the skill's own files: the same skill in two libraries has one. */
	sha256: string;
	files: Record<string, string>;
};
export type SkillLibrary = { skills: Skill[]; digest: string };
export type SkillFolder = SkillLibrary & { dir: string };

const hash = (b: Buffer | string) => createHash("sha256").update(b).digest("hex");
const decode = (bytes: Buffer) => new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes);
const isMap = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

/** A skill's Python function: its name as Python can write it. */
export const functionOf = (name: string) => name.replaceAll("-", "_");

/** Why `name` names no skill, or undefined: Agent Skills' rule, and a letter first, as a function's name has. */
export function nameError(name: string): string | undefined {
	return name.length <= 64 && /^[a-z][a-z0-9]*(-[a-z0-9]+)*$/.test(name)
		? undefined
		: `${JSON.stringify(name.slice(0, 80))} is no skill's name: lower-case letters, digits and single hyphens, a letter first, at most 64`;
}

function lineError(key: string, v: unknown): string | undefined {
	if (typeof v !== "string" || !v.trim()) return `SKILL.md needs a ${key}`;
	if (v.length > MAX_LINE) return `SKILL.md's ${key} is ${v.length} characters: at most ${MAX_LINE}`;
	return /[\p{Cc}\u2028\u2029]/u.test(v.trim()) ? `SKILL.md's ${key} must be one line` : undefined;
}

/** The skill of one folder's files; throws `bad(why)`. */
function parseSkill(name: string, files: ReadonlyMap<string, Buffer>, bad: (why: string) => Error): Skill {
	const wrong = nameError(name);
	if (wrong) throw bad(wrong);
	const at = (why: string) => bad(`${name}: ${why}`);
	for (const [file, bytes] of files)
		if (bytes.length > LIMIT[file]) throw at(`${file} is ${bytes.length} bytes: at most ${LIMIT[file]}`);
	const text = (file: string) => {
		const bytes = files.get(file);
		if (!bytes) return undefined;
		try {
			return decode(bytes);
		} catch {
			throw at(`${file} is not UTF-8 text`);
		}
	};
	const md = text("SKILL.md");
	if (md === undefined) throw at("it has no SKILL.md");
	let meta: unknown;
	let body = "";
	try {
		const split = parseFrontmatter(md);
		meta = split.frontmatter;
		body = split.body.trim();
	} catch {
		throw at("SKILL.md's frontmatter is not YAML");
	}
	if (!isMap(meta)) throw at("SKILL.md's frontmatter is no mapping");
	const extra = Object.keys(meta).filter((k) => !KEYS.includes(k));
	if (extra.length)
		throw at(`SKILL.md's frontmatter has ${extra.join(", ")}, which nothing here reads: it holds ${KEYS.join(", ")}`);
	if (meta.name !== name) throw at(`SKILL.md names ${JSON.stringify(meta.name ?? null)}, not its folder's name`);
	for (const key of ["description", "when"]) {
		const why = lineError(key, meta[key]);
		if (why) throw at(why);
	}
	if (meta.status === "verified")
		throw at("a SKILL.md cannot say `verified`: the revision gate decides that (skills.mjs stats shows it)");
	if (meta.status !== undefined && !(STATUSES as readonly unknown[]).includes(meta.status))
		throw at(`SKILL.md's status is ${STATUSES.join(" or ")}, or left out`);
	for (const key of ["license", "compatibility"])
		if (meta[key] !== undefined && typeof meta[key] !== "string") throw at(`SKILL.md's ${key} is no text`);
	if (meta.metadata !== undefined && !isMap(meta.metadata)) throw at("SKILL.md's metadata is no mapping");
	const source = text("skill.py");
	if (source === undefined && !body) throw at("it has no text and no skill.py: there is nothing to load or call");
	const cases = text("cases.json");
	if (cases !== undefined && source === undefined) throw at("cases.json is beside no skill.py");
	const code = source === undefined ? undefined : (files.get("skill.py") as Buffer);
	const digests = Object.fromEntries([...files].map(([file, bytes]) => [file, hash(bytes)]));
	return {
		name,
		description: (meta.description as string).trim(),
		when: (meta.when as string).trim(),
		...(meta.status ? { status: meta.status as Status } : {}),
		metadata: (meta.metadata as Record<string, unknown> | undefined) ?? {},
		...(meta.license ? { license: meta.license as string } : {}),
		...(meta.compatibility ? { compatibility: meta.compatibility as string } : {}),
		body,
		...(code ? { code: { name: functionOf(name), source: source as string, sha256: hash(code) } } : {}),
		cases: cases === undefined ? [] : parseCases(cases, at),
		sha256: digestOf({ files: digests }),
		files: digests,
	};
}

function parseCases(raw: string, at: (why: string) => Error): unknown[] {
	let v: unknown;
	try {
		v = JSON.parse(raw);
	} catch {
		throw at("cases.json is not JSON");
	}
	const cases = isMap(v) && Object.keys(v).length === 1 ? v.cases : undefined;
	if (!Array.isArray(cases) || !cases.length || cases.length > MAX_CASES || !cases.every(isMap))
		throw at(`cases.json is not {"cases": [{...}, ...]} with 1 to ${MAX_CASES} cases`);
	return cases;
}

/** What the files of a library (`<name>/<file>`) say. */
function parseLibrary(files: ReadonlyMap<string, Buffer>, bad: (why: string) => Error): SkillLibrary {
	const byName = new Map<string, Map<string, Buffer>>();
	for (const [rel, bytes] of files) {
		const [name, file, ...rest] = rel.split("/");
		if (!file || rest.length || !(FILES as readonly string[]).includes(file))
			throw bad(`it holds ${rel}: a skill library is ${HOLDS} only`);
		byName.set(name, (byName.get(name) ?? new Map()).set(file, bytes));
	}
	if (byName.size > MAX_SKILLS) throw bad(`it has ${byName.size} skills: at most ${MAX_SKILLS}`);
	const skills = [...byName].sort(([a], [b]) => (a < b ? -1 : 1)).map(([name, own]) => parseSkill(name, own, bad));
	return {
		skills,
		digest: digestOf({ files: Object.fromEntries([...files].map(([rel, bytes]) => [rel, hash(bytes)])) }),
	};
}

const code = (e: unknown) => (e as NodeJS.ErrnoException).code ?? String(e);

/** The files of one skill's folder, each read once; regular files only, their sizes looked at first. */
function readFiles(abs: string, name: string, bad: (why: string) => Error): Map<string, Buffer> {
	const at = join(abs, name);
	const out = new Map<string, Buffer>();
	let entries: Dirent[];
	try {
		// Not through a link: a skill is what its library holds.
		if (!lstatSync(at).isDirectory()) throw bad(`${name} is no folder: a skill library is ${HOLDS} only`);
		entries = readdirSync(at, { withFileTypes: true });
	} catch (e) {
		if (e instanceof Error && !("code" in e)) throw e;
		throw bad(`${name} cannot be read (${code(e)})`);
	}
	for (const e of entries) {
		if (!(FILES as readonly string[]).includes(e.name))
			throw bad(`it holds ${name}/${e.name}: a skill library is ${HOLDS} only`);
		if (!e.isFile()) throw bad(`${name}/${e.name} is not a regular file`);
		const size = lstatSync(join(at, e.name)).size;
		if (size > LIMIT[e.name]) throw bad(`${name}: ${e.name} is ${size} bytes: at most ${LIMIT[e.name]}`);
		out.set(e.name, readFileSync(join(at, e.name)));
	}
	return out;
}

/** The skill in folder `dir`, alone (an inbox entry holds one). */
export function readSkill(dir: string): Skill {
	const abs = refuseUnderPi(dir, "skills: a folder");
	const bad = (why: string) => new Error(`skills: ${dir}: ${why}`);
	const parts = resolve(abs).split("/");
	const name = parts.pop() as string;
	return parseSkill(name, readFiles(parts.join("/") || "/", name, bad), bad);
}

/**
 * The library in folder `dir`, each file read once, so that the text, the code and the digest are of the same bytes. An
 * empty folder is a library too: the first parent a candidate is compared with. Throws, naming the folder and the file.
 */
export function readSkillLibrary(dir: string): SkillFolder {
	const abs = refuseUnderPi(dir, "skills: a folder");
	const bad = (why: string) => new Error(`skills: ${dir}: ${why}`);
	let names: string[];
	try {
		names = readdirSync(abs).sort();
	} catch (e) {
		if (code(e) === "ENOENT") throw bad("no such folder");
		throw bad(code(e) === "ENOTDIR" ? "not a folder" : `cannot be read (${code(e)})`);
	}
	if (names.length > MAX_SKILLS) throw bad(`it has ${names.length} skills: at most ${MAX_SKILLS}`);
	const files = new Map<string, Buffer>();
	for (const name of names) {
		const own = readFiles(abs, name, bad);
		// A record holds files, so an empty folder would be a library whose record is another's.
		if (!own.size) throw bad(`${name} is an empty folder`);
		for (const [file, bytes] of own) files.set(`${name}/${file}`, bytes);
	}
	return { dir: abs, ...parseLibrary(files, bad) };
}

/** Whether `dir` is meant as a skill library and not a program library (Flash plans): a folder in it has a SKILL.md. */
export const isSkillLibrary = (dir: string) => readdirSync(dir).some((name) => existsSync(join(dir, name, "SKILL.md")));

/**
 * The library a stored `skill` record holds; null for a record of a program library (Flash plans), which has no
 * SKILL.md.
 */
export function readSkillRecord(store: string, id: string): SkillLibrary | null {
	const record = readArtifact<Library>(store, id);
	const why = libraryError("skill", record.body);
	if (why) throw new Error(`${id}: ${why}`);
	const rels = Object.keys(record.body.files);
	if (rels.length && !rels.some((rel) => rel.endsWith("/SKILL.md"))) return null;
	const bytes = Object.entries(record.body.files).map(([rel, h]) => [rel, readBlob(store, rel, h)] as const);
	return { ...parseLibrary(new Map(bytes), (w) => new Error(`${id}: ${w}`)), digest: record.digest };
}

/** The skills a run shows and calls. */
export const usable = (skills: readonly Skill[]) => skills.filter((s) => s.status === undefined);

/** Why no run may read this library, or undefined; `others`: the harness's tools the programs get beside it. */
export function libraryRunError(skills: readonly Skill[], others: readonly HarnessTool[] = []): string | undefined {
	const candidates = skills.filter((s) => s.status === "candidate").map((s) => s.name);
	if (candidates.length)
		return `it holds ${candidates.join(", ")} as candidates, which no run reads: skills.mjs admit makes a library with them, for the gate to compare`;
	const code = codeOf(skills);
	const twice = code.filter((c) => others.some((t) => t.name === c.name)).map((c) => c.name);
	if (twice.length) return `the harness has tools of the same name: ${twice.join(", ")}`;
	const all = [...code, ...others];
	if (all.length > MAX_TOOLS)
		return `its skills with code and the harness's tools are ${all.length}: a run has at most ${MAX_TOOLS}`;
	const bytes = all.reduce((n, t) => n + Buffer.byteLength(t.source), 0);
	if (bytes > MAX_TOOL_BYTES)
		return `its skills' code and the harness's tools are ${bytes} bytes together: a run has at most ${MAX_TOOL_BYTES}`;
	return undefined;
}

/** The functions of the usable skills, as the env server takes them. */
export const codeOf = (skills: readonly Skill[]): HarnessTool[] =>
	usable(skills).flatMap((s) => (s.code ? [s.code] : []));

export type SkillDraft = {
	name: string;
	description: string;
	when: string;
	body: string;
	status?: Status;
	metadata?: Record<string, unknown>;
	license?: string;
	compatibility?: string;
	source?: string;
	cases?: unknown[];
};

/** The files of a drafted skill. Every value of the frontmatter is written as JSON, which is YAML too. */
export function skillFiles(d: SkillDraft): Map<string, Buffer> {
	const head = [
		`name: ${JSON.stringify(d.name)}`,
		`description: ${JSON.stringify(d.description.trim())}`,
		`when: ${JSON.stringify(d.when.trim())}`,
		...(d.status ? [`status: ${d.status}`] : []),
		...(d.license ? [`license: ${JSON.stringify(d.license)}`] : []),
		...(d.compatibility ? [`compatibility: ${JSON.stringify(d.compatibility)}`] : []),
		...(d.metadata && Object.keys(d.metadata).length ? [`metadata: ${JSON.stringify(d.metadata)}`] : []),
	];
	const files = new Map([["SKILL.md", Buffer.from(`---\n${head.join("\n")}\n---\n\n${d.body.trim()}\n`)]]);
	if (d.source !== undefined) files.set("skill.py", Buffer.from(`${d.source.trim()}\n`));
	if (d.cases?.length) files.set("cases.json", Buffer.from(`${JSON.stringify({ cases: d.cases }, null, 2)}\n`));
	return files;
}

/** A draft as a run would read it back; throws what is wrong with it. */
export const draftSkill = (d: SkillDraft): Skill =>
	parseSkill(d.name, skillFiles(d), (why) => new Error(`skill ${why}`));

/** Writes a skill's files as the new folder `<library>/<name>`. */
export function writeSkillFolder(library: string, name: string, files: ReadonlyMap<string, Buffer>): string {
	const dir = join(library, name);
	mkdirSync(dir);
	for (const [file, bytes] of files) writeFileSync(join(dir, file), bytes, { flag: "wx" });
	return dir;
}

/** A skill read from a folder as a draft, without the status its file gives it. */
export const draftOf = ({
	name,
	description,
	when,
	body,
	metadata,
	license,
	compatibility,
	code,
	cases,
}: Skill): SkillDraft => ({
	name,
	description,
	when,
	body,
	metadata,
	...(license ? { license } : {}),
	...(compatibility ? { compatibility } : {}),
	...(code ? { source: code.source } : {}),
	cases,
});

/** A harness's tool (./harness.ts) as a skill: its docstring's first line says what it does. */
export function skillOfTool(tool: HarnessTool, doc: string): SkillDraft {
	const name = tool.name.replaceAll("_", "-");
	const line = doc.trim().split("\n")[0].trim().slice(0, MAX_LINE);
	return {
		name,
		description: line,
		when: "A step of the task needs what it does.",
		body: doc.trim(),
		source: tool.source,
		metadata: { from: "harness", sha256: tool.sha256 },
	};
}

/** A general note of a memory library (`global/<name>.md`, its frontmatter and body) as a skill without code. */
export function skillOfLeaf(file: string, meta: Record<string, unknown>, body: string): SkillDraft {
	const name = file
		.replace(/\.md$/, "")
		.toLowerCase()
		.replace(/[^a-z0-9]+/g, "-")
		.replace(/^-|-$/g, "")
		.slice(0, 64)
		.replace(/-$/, "");
	const line = (v: unknown) => (typeof v === "string" ? v.replace(/\s+/g, " ").trim().slice(0, MAX_LINE) : "");
	return {
		name,
		description: line(meta.title) || name.replaceAll("-", " "),
		when: line(meta.applies_when) || "The situation it describes comes up.",
		body,
		metadata: { from: "memory", file: `global/${file}` },
	};
}

export type Standing = "verified" | "unverified" | "candidate" | "deprecated";

/**
 * How a skill stands: `verified` when an accepted `skill` revision brought these very bytes in, and they are in the
 * library the gate accepts now (`path`, the accepted revisions from the root to it, gate.ts `current`); `unverified` for
 * one of the root, or of a library no revision accepted.
 */
export function standing(
	skill: Skill,
	accepted: {
		path: readonly Pick<Revision, "id" | "parent" | "candidate">[];
		read: (id: string) => SkillLibrary | null;
	},
): { standing: Standing; revision?: string } {
	if (skill.status) return { standing: skill.status };
	const has = (id: string | null) =>
		id !== null &&
		(accepted.read(id)?.skills.some((s) => s.name === skill.name && s.sha256 === skill.sha256) ?? false);
	const last = accepted.path.at(-1);
	if (!last || !has(last.candidate)) return { standing: "unverified" };
	// The latest revision that brought these bytes in: a skill taken out and put back came in twice.
	const by = [...accepted.path].reverse().find((r) => has(r.candidate) && !has(r.parent));
	return by ? { standing: "verified", revision: by.id } : { standing: "unverified" };
}

export type Usage = { runs: number; loaded: number; called: number; used: number; successes: number };

/**
 * How often each skill of `skills` was read and called in finished runs, from their results' `skill_library`, by the
 * skill's own digest: a run of another library that held the same skill counts, one of another version of it does not.
 * `used` is the runs that loaded or called it, `successes` those of them that succeeded: no proof that it helped.
 */
export function usage(skills: readonly Skill[], results: readonly Record<string, unknown>[]): Map<string, Usage> {
	const out = new Map(skills.map((s) => [s.name, { runs: 0, loaded: 0, called: 0, used: 0, successes: 0 }]));
	for (const r of results) {
		const l = r.skill_library;
		if (!isMap(l) || !Array.isArray(l.skills)) continue;
		for (const s of skills) {
			if (!l.skills.some((x) => isMap(x) && x.name === s.name && x.sha256 === s.sha256)) continue;
			const n = (v: unknown) => (isMap(v) && Number.isFinite(v[s.name]) ? Number(v[s.name]) : 0);
			const u = out.get(s.name) as Usage;
			const [loaded, called] = [n(l.loaded), n(l.calls)];
			u.runs++;
			u.loaded += loaded;
			u.called += called;
			if (loaded + called === 0) continue;
			u.used++;
			if (r.status === "success") u.successes++;
		}
	}
	return out;
}
