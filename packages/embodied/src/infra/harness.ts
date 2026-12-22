/**
 * A harness as a folder and as a record (`evo/harness`): a section of the planner's prompt and the platform flags it
 * needs, which a run reads with `--harness <folder>` (../capabilities/harness.ts) and ./libraries.ts stores, names by
 * digest and checks out.
 *
 *   harness.json   {"flags": {"<flag>": "<string>" | <number> | true | false}}
 *   prompt.md      the section, added to the prompt as written; left out by a harness that has none
 *
 * No flags and no prompt.md is a harness too: the root that stands for today's runs, which a first candidate is compared
 * with. A harness holds no code.
 *
 * The folder holds these files only, and harness.json this key only, so whatever is in its digest is something a run
 * reads. A flag that is not the harness's to choose is refused by name (`undeclarable`): the one that picks the episode,
 * judges it or ends it, or a harness could loosen what it is judged by; one that gives the planner the simulator's
 * answers; one that is the operator's to set; pi's own; a secret; and the deployment's, which says where things run (an
 * address, a port, a GPU) or where a machine keeps what its runs write. A file or folder that a run reads as its input
 * may be declared, by its path. `--tier` and `--preset` stand for other flags, which the gate (./gate.ts) compares one by
 * one, so those are declared. Whether a robot has a declared flag, and whether the run has its value, is what the robot
 * checks as it starts.
 */

import { createHash } from "node:crypto";
import { type Dirent, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { type Library, libraryError, readBlob } from "./libraries.ts";
import { CELL_FLAGS, DEPLOYMENT, EVALUATION_FLAGS, PI_FLAGS } from "./params.ts";
import { refuseUnderPi } from "./real-path.ts";
import { digestOf, readArtifact } from "./records.ts";

export type Harness = {
	flags: Record<string, string | number | boolean>;
	/** prompt.md's text as written; null without the file. */
	prompt: string | null;
	/** The digest of the folder's record, which a run records as `context_version.harness_digest`. */
	digest: string;
};
/** A harness read from a folder, with the folder's absolute path. */
export type HarnessFolder = Harness & { dir: string };

const FILES: readonly string[] = ["harness.json", "prompt.md"];
/** Says what harness.json holds, for the errors that refuse one. */
const SHAPE = '{"flags": {"<flag>": "<string>" | <number> | true | false}}';

const EXPANDS = "it stands for other flags: declare those (tier-flags.mjs prints them)";
const ANSWERS = "it gives the planner the simulator's answers";
const OPERATOR = "it is the operator's to set, not a harness's";
const DEPLOYED = "it says where things run, which is the deployment's";
const KEPT = "it says where a machine keeps what its runs write, which is the deployment's";
const SECRET = "it is a secret, and a harness is stored and recorded as written";
/** The flags a harness may not declare that are in no set of ./params.ts, each with why. */
const REFUSED: Readonly<Record<string, string>> = {
	harness: "it names the folder itself",
	tier: EXPANDS,
	preset: EXPANDS,
	privileged: ANSWERS,
	"nav-scene-graph": ANSWERS,
	"code-oracle": "it runs a reference program in place of the model",
	// Who confirms a motion, whose words the planner hears, who judges a real episode, which model stands in for a person
	// at the controls, and how far and where a real arm may go: in one call, in one program, and by a limits file, which
	// can take the place of a robot profile's own limits.
	approval: OPERATOR,
	"approval-large-move": OPERATOR,
	"approval-model": OPERATOR,
	"approval-timeout": OPERATOR,
	listen: OPERATOR,
	"listen-as": OPERATOR,
	"listen-wake": OPERATOR,
	"listen-wait": OPERATOR,
	operator: OPERATOR,
	"gumi-operator": OPERATOR,
	"gumi-operator-confidence": OPERATOR,
	"gumi-operator-max-steps": OPERATOR,
	"code-real": OPERATOR,
	"max-move": OPERATOR,
	"max-rotate": OPERATOR,
	"max-yaw": OPERATOR,
	"workspace-xy": OPERATOR,
	"z-floor": OPERATOR,
	"code-max-move": OPERATOR,
	"gym-limits": OPERATOR,
	"ros-limits": OPERATOR,
	// The deployment's, besides DEPLOYMENT. That set is left out of a run's `params`; the robot's own flags among these
	// stay in it, since another policy server or another store is another configuration.
	// An address or a port.
	xpolicy: DEPLOYED,
	"xpolicy-bridge": DEPLOYED,
	"lerobot-url": DEPLOYED,
	"viser-host": DEPLOYED,
	"viser-port": DEPLOYED,
	"dashboard-allowed-hosts": DEPLOYED,
	// What a machine starts beside a run, on which GPU, and a checkout it has.
	viser: DEPLOYED,
	"viser-interval": DEPLOYED,
	"serve-models": DEPLOYED,
	"serve-cuda-device": DEPLOYED,
	"serve-min-free": DEPLOYED,
	"serve-timeout": DEPLOYED,
	"lerobot-device": DEPLOYED,
	xpolicylab: DEPLOYED,
	"max-api-concurrency": "it says how many model calls a machine makes at once, which is the deployment's",
	"policy-store": KEPT,
	"object-memory-dir": KEPT,
	"gumi-record": KEPT,
	"ft-api-key": SECRET,
	"dashboard-token": SECRET,
};

/** Why a harness may not declare flag `name`, or undefined. */
export function undeclarable(name: string): string | undefined {
	if (!/^[a-z][a-z0-9-]*$/.test(name)) return "no flag has such a name";
	if (Object.hasOwn(REFUSED, name)) return REFUSED[name];
	if (CELL_FLAGS.has(name)) return "it picks the episode, which the evaluation does";
	if (EVALUATION_FLAGS.has(name))
		return "it belongs to the evaluation (what an episode is, how it is judged, when it ends): a harness could loosen what it is judged by";
	if (PI_FLAGS.has(name)) return "it is pi's own flag, which the run gives";
	if (DEPLOYMENT.has(name)) return DEPLOYED;
	return undefined;
}

function flagError(name: string, value: unknown): string | undefined {
	const why = undeclarable(name);
	if (why) return why;
	if (typeof value === "boolean" || (typeof value === "number" && Number.isFinite(value))) return undefined;
	if (typeof value !== "string") return "its value must be a string, a number, true or false";
	// eval-parallel.sh splits a variant's arguments at white space, and no argument can hold a NUL.
	return /[\s\p{Cc}]/u.test(value) ? "its value holds white space or a control character" : undefined;
}

/** The text of UTF-8 `bytes` as written, a byte order mark included; throws on bytes that are none. */
const decode = (bytes: Buffer) => new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(bytes);

/** Why these are not the file names of a harness, or undefined. */
function namesError(names: readonly string[]): string | undefined {
	const extra = names.filter((name) => !FILES.includes(name));
	return extra.length ? `it holds ${extra.join(", ")}: a harness is ${FILES.join(" and ")} only` : undefined;
}

/** What a harness's files say; throws `bad(why)`, naming the file, the key or the flags that are wrong. */
function parse(files: ReadonlyMap<string, Buffer>, bad: (why: string) => Error): Pick<Harness, "flags" | "prompt"> {
	const json = files.get("harness.json");
	if (!json) throw bad("it has no harness.json");
	let o: unknown;
	try {
		o = JSON.parse(decode(json));
	} catch {
		// The parser's message can quote the file: it is not repeated.
		throw bad(`harness.json is not JSON; it holds ${SHAPE}`);
	}
	if (!o || typeof o !== "object" || Array.isArray(o)) throw bad(`harness.json is not ${SHAPE}`);
	const { flags, ...rest } = o as { flags?: unknown };
	if (Object.keys(rest).length) throw bad(`harness.json has ${Object.keys(rest).join(", ")}: it holds ${SHAPE} only`);
	if (!flags || typeof flags !== "object" || Array.isArray(flags)) throw bad(`harness.json is not ${SHAPE}`);
	const wrong = Object.entries(flags).flatMap(([name, value]) => {
		const why = flagError(name, value);
		return why ? [`--${name}: ${why}`] : [];
	});
	if (wrong.length) throw bad(`harness.json cannot declare ${wrong.join("; ")}`);
	const text = files.get("prompt.md");
	let prompt: string | null = null;
	if (text) {
		try {
			prompt = decode(text);
		} catch {
			throw bad("prompt.md is not UTF-8 text");
		}
		if (!prompt.trim()) throw bad("prompt.md is blank: leave the file out for a harness without a prompt");
	}
	return { flags: flags as Harness["flags"], prompt };
}

/**
 * The harness in folder `dir`, each file read once, so that the text, the flags and the digest are of the same bytes.
 * Throws, naming the folder, when it holds no harness. A folder under ~/.pi is refused before it is read, as a demos
 * file is (./real-path.ts).
 */
export function readHarness(dir: string): HarnessFolder {
	const abs = refuseUnderPi(dir, "harness: a folder");
	const bad = (why: string) => new Error(`harness: ${dir}: ${why}`);
	const code = (e: unknown) => (e as NodeJS.ErrnoException).code ?? String(e);
	let entries: Dirent[];
	try {
		entries = readdirSync(abs, { withFileTypes: true });
	} catch (e) {
		if (code(e) === "ENOENT") throw bad("no such folder");
		throw bad(code(e) === "ENOTDIR" ? "not a folder" : `cannot be read (${code(e)})`);
	}
	const why = namesError(entries.map((e) => e.name));
	if (why) throw bad(why);
	const files = new Map<string, Buffer>();
	for (const e of entries) {
		// Regular files only, as a library record holds: a pipe would never end.
		if (!e.isFile()) throw bad(`${e.name} is not a regular file`);
		try {
			files.set(e.name, readFileSync(join(abs, e.name)));
		} catch (err) {
			throw bad(`${e.name} cannot be read (${code(err)})`);
		}
	}
	const sha256 = (b: Buffer) => createHash("sha256").update(b).digest("hex");
	return {
		dir: abs,
		...parse(files, bad),
		digest: digestOf({ files: Object.fromEntries([...files].map(([name, bytes]) => [name, sha256(bytes)])) }),
	};
}

/**
 * The harness a stored record holds, from its files' bytes in the store; null for a `harness` record that is no such
 * folder (one written by hand, without a harness.json), which nothing here can tie to a run.
 */
export function readHarnessRecord(store: string, id: string): Harness | null {
	const record = readArtifact<Library>(store, id);
	const files: unknown = (record.body as { files?: unknown } | null)?.files;
	if (!files || typeof files !== "object" || !Object.hasOwn(files, "harness.json")) return null;
	const why = libraryError("harness", record.body) ?? namesError(Object.keys(files));
	if (why) throw new Error(`${id}: ${why}`);
	const bytes = Object.entries(record.body.files).map(([rel, hash]) => [rel, readBlob(store, rel, hash)] as const);
	return { ...parse(new Map(bytes), (w) => new Error(`${id}: ${w}`)), digest: record.digest };
}

/** The flags two harnesses do not declare alike (one of them alone, or each at its own value), sorted. */
export function changedFlags(a: Harness, b: Harness): string[] {
	// As the command line gives them: 100 and "100" are one value.
	const declared = (h: Harness, f: string) => (Object.hasOwn(h.flags, f) ? String(h.flags[f]) : undefined);
	const names = new Set([...Object.keys(a.flags), ...Object.keys(b.flags)]);
	return [...names].filter((f) => declared(a, f) !== declared(b, f)).sort();
}

/**
 * The pi arguments of a run with this harness: the folder, then every declared flag as `--name=value`. A flag declared
 * false gives none: pi turns a switch on whatever value it is given. A folder whose path holds white space is refused,
 * as eval-parallel.sh splits a variant's arguments there.
 */
export function harnessArgs(h: HarnessFolder): string[] {
	if (/\s/.test(h.dir))
		throw new Error(
			`harness: ${h.dir}: the folder's path holds white space, where eval-parallel.sh splits a variant's arguments`,
		);
	const flags = Object.entries(h.flags).filter(([, value]) => value !== false);
	return [`--harness=${h.dir}`, ...flags.map(([name, value]) => `--${name}=${value}`)];
}
