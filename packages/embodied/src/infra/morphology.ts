/**
 * `evo/morphology`: a search over parametric swimmer bodies. Every round a proposer (a planner model, or a folder of
 * parameter files standing in for one) proposes bodies as numbers inside declared ranges; the body job
 * (`python -m pi_embodied_services.rl.bodies`) validates each and compiles it to MJCF; the training job
 * (`python -m pi_embodied_services.rl.train`, the numpy PPO) trains a policy on it in `PiSwimmer-v0`; and the body is
 * scored by how far the trained policy moves it, the evaluation's mean forward displacement. The best `--keep` bodies
 * so far are the elites (`mem/archive`, ./archive.ts), and the next round's prompt carries their parameters and
 * scores. This is RoboMorph's loop (Qiu et al., 2024) at a small scale: there a model writes a design in a robot
 * grammar and the elites are its few-shot context; here the design space is one family's numbers.
 *
 * A proposer's parameters are the only thing of its that reaches Python, and they are read there as JSON and held to
 * the bounds (`rl/bodies.py` states the format and is the authority on it; `paramsError` here is the little that
 * needs no interpreter). The compiler writes every element of the model. No program, no XML and no path of a
 * proposer's runs or is loaded, which is why the training needs no sandbox: it is the plain training job, not the
 * isolated one.
 *
 * With a record store a trained body is an `asset` record (./asset.ts), its policy a `checkpoint` and its evaluation
 * an `eval_report`, both children of the asset, and the revision gate keeps the body (`--kind morphology`, ./gate.ts)
 * when the report passes. The search's own selection (the elites) is no gate decision.
 */

import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { BodyAsset } from "./asset.ts";
import { bodyAssetRecord } from "./asset.ts";
import { type Artifact, digestOf } from "./records.ts";
import type { Training } from "./rl-train.ts";

/** The module's name: the search an `archive` record names, and the pipeline of a body's `asset` record. */
export const SEARCH = "evo/morphology";
/** The gymnasium environment that loads a compiled body, and the module whose import registers it. */
export const ENV_ID = "PiSwimmer-v0";
export const ENV_MODULE = "pi_embodied_services.rl.swimmer";
/** The kwarg the body's file is given under: a job's account names its digest as `assets.body`. */
export const BODY_KWARG = "body";
/** The parameter format, the family, and the bounds a prompt states: the services' numbers (`rl/bodies.py`). */
export const FORMAT = 1;
export const FAMILY = "swimmer";
export const PARAMS_BYTES = 16 << 10;
export const LINKS = [3, 6] as const;
export const LENGTH = [0.2, 2.0] as const;
export const RADIUS = [0.02, 0.2] as const;
export const RANGE = [0.2, 2.5] as const;
export const GEAR = [10, 300] as const;
export const TOTAL_LENGTH = 6;
/**
 * The forward displacement, in metres, that counts as an episode's success when the launcher is given none: the
 * environment's own default (`MIN_DX` in `rl/swimmer.py`). The launcher always names it among the kwargs, so a
 * job's account, and the report made of it, say which distance the successes were counted at.
 */
export const MIN_DX = 0.5;
/** The body job's exit status for parameters its validation refused. */
export const EXIT_REFUSED = 4;
/** What the bodies are ranked by, as an archive's ranking names it. */
export const SCORE = "mean_x_displacement";

const SHA = /^[0-9a-f]{64}$/;
const isObject = (v: unknown): v is Record<string, unknown> => !!v && typeof v === "object" && !Array.isArray(v);
const isNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
export const sha256 = (b: Buffer | string) => createHash("sha256").update(b).digest("hex");

export const SYSTEM_PROMPT = [
	"You design the body of a swimming robot: a planar chain of capsule links in a viscous fluid, with a motor at each joint. A policy is then trained to swim the body forward, and the body is scored by how far it gets.",
	"Reply with one fenced ```json block holding the body's parameters, and nothing else in it:",
	`{"version": ${FORMAT}, "family": "${FAMILY}", "links": [{"length": <m>, "radius": <m>}, ...], "joints": [{"range": <rad>, "gear": <torque>}, ...]}`,
	`links lists the ${LINKS[0]} to ${LINKS[1]} links from the head back; joints lists one joint between each two neighbours, so one fewer than the links.`,
	`A link's length is ${LENGTH[0]} to ${LENGTH[1]} m and its radius ${RADIUS[0]} to ${RADIUS[1]} m; the lengths add up to at most ${TOTAL_LENGTH} m.`,
	`A joint turns range radians either way, ${RANGE[0]} to ${RANGE[1]}, and its motor's gear (the torque at full command) is ${GEAR[0]} to ${GEAR[1]}.`,
	"Only these numbers are taken: any other key, a number outside its range, or anything that is not this one object is refused.",
].join("\n");

/** A body a prompt shows: its parameters and its score. */
export type Shown = { params: unknown; score: number };

/** Round `round`'s prompt: the elites so far, best first, with their scores, and what was refused or failed. */
export function roundPrompt(round: number, elites: Shown[], failed: { error: string }[]): string {
	const parts: string[] = [];
	if (round === 0 || !elites.length) parts.push("Propose a body.");
	else {
		parts.push(
			`The ${elites.length === 1 ? "best body" : `${elites.length} best bodies`} so far, best first, each with the metres its trained policy moved it forward in one episode (the mean over the evaluation):`,
		);
		for (const [i, e] of elites.entries())
			parts.push("", `Body ${i + 1} (${e.score.toFixed(3)} m):`, "```json", JSON.stringify(e.params), "```");
		parts.push("", "Propose a body that is not one of these and that should get further.");
	}
	if (failed.length) {
		parts.push("", "These proposals were refused or failed:");
		// The last few: an early mistake that was not repeated needs no place in every later prompt.
		for (const f of failed.slice(-5)) parts.push(`- ${f.error}`);
	}
	return parts.join("\n");
}

/** The parameters' text in a reply: its last fenced JSON block, or the whole reply when that is one JSON object. */
export function extractParams(reply: string): { text: string } | { error: string } {
	const blocks = [...reply.matchAll(/```[ \t]*([A-Za-z]*)[ \t]*\r?\n([\s\S]*?)```/g)].map((m) => ({
		lang: m[1].toLowerCase(),
		body: m[2],
	}));
	const json = blocks.filter((b) => b.lang === "json").at(-1);
	if (json) return { text: `${json.body.trim()}\n` };
	const whole = reply.trim();
	if (whole.startsWith("{") && whole.endsWith("}")) return { text: `${whole}\n` };
	return { error: "the reply holds no fenced JSON block with the body's parameters" };
}

/**
 * What is wrong with a parameter text that can be told without the services, or undefined. The body job's validation
 * is the authority and runs on every text that passes this: a body is never compiled on this check alone.
 */
export function paramsError(text: string | Buffer): string | undefined {
	const bytes = Buffer.byteLength(text);
	if (bytes > PARAMS_BYTES) return `the parameters are ${bytes} bytes; at most ${PARAMS_BYTES} are taken`;
	let v: unknown;
	try {
		v = JSON.parse(typeof text === "string" ? text : new TextDecoder("utf-8", { fatal: true }).decode(text));
	} catch {
		return "the parameters are not JSON";
	}
	if (!isObject(v)) return "the parameters must be an object";
	if (v.version !== FORMAT) return `version must be ${FORMAT}: the one format this reader takes`;
	if (v.family !== FAMILY) return `family must be "${FAMILY}": the one family of bodies there is`;
	if (!Array.isArray(v.links) || v.links.length < LINKS[0] || v.links.length > LINKS[1])
		return `links must be a list of ${LINKS[0]} to ${LINKS[1]} links`;
	if (!Array.isArray(v.joints) || v.joints.length !== v.links.length - 1)
		return `joints must be a list of ${v.links.length - 1} joints: one between each two of the ${v.links.length} links`;
	return undefined;
}

/** A body job's `body.json`, as the job writes it. */
export type BodyAccount = {
	format: number;
	family: string;
	links: number;
	params: { version: number; family: string; links: unknown[]; joints: unknown[] };
	source: { file: string; sha256: string };
	xml: { file: string; sha256: string };
	compiler: number;
	mujoco: string;
	loaded: { bodies: number; motors: number; mass: number };
	/**
	 * The stability audit the body passed (`rl/bodies.py` `audit`): the strokes it was simulated under, for how many
	 * seconds each, the speed that counts as unstable and the fastest any coordinate moved. A body that failed it has
	 * no account: the job refuses its parameters.
	 */
	audit?: { strokes: string[]; seconds: number; max_speed: number; peak_speed: number };
};

/** What is wrong with a `body.json`'s content, or undefined. */
export function accountError(t: unknown): string | undefined {
	const a = t as BodyAccount;
	if (!isObject(t)) return "not an object";
	if (a.format !== FORMAT) return `format is not ${FORMAT}`;
	if (a.family !== FAMILY) return `family is not ${FAMILY}`;
	if (!Number.isInteger(a.links) || a.links < LINKS[0] || a.links > LINKS[1]) return "links is not a count of links";
	const p = a.params;
	if (!isObject(p) || p.version !== a.format || p.family !== a.family || !Array.isArray(p.links))
		return "params are not the body's parameters";
	if (p.links.length !== a.links || !Array.isArray(p.joints) || p.joints.length !== a.links - 1)
		return "params do not hold the links the account counts, with a joint between each two";
	if (!isObject(a.source) || a.source.file !== "params.json" || !SHA.test(String(a.source.sha256)))
		return "source is not params.json with its SHA-256";
	if (!isObject(a.xml) || a.xml.file !== "body.xml" || !SHA.test(String(a.xml.sha256)))
		return "xml is not body.xml with its SHA-256";
	if (!Number.isInteger(a.compiler) || a.compiler < 1) return "compiler is not a version";
	if (typeof a.mujoco !== "string" || !/^[\w.+-]{1,40}$/.test(a.mujoco)) return "mujoco is not a version";
	const l = a.loaded;
	if (!isObject(l) || l.bodies !== a.links || l.motors !== a.links - 1 || !isNumber(l.mass) || l.mass <= 0)
		return "loaded is not the chain the account counts (its bodies, its motors and a mass)";
	return undefined;
}

/**
 * A body job's directory: `body.json` with the parameter file and the model it names. Throws when `body.json` is
 * missing or malformed, or when a file is not the one it names.
 */
export function readBody(dir: string): { account: BodyAccount; xml: string } {
	const file = join(dir, "body.json");
	if (!existsSync(file)) throw new Error(`${file}: no such file (the body job writes it last)`);
	let account: BodyAccount;
	try {
		account = JSON.parse(readFileSync(file, "utf8"));
	} catch (e) {
		throw new Error(`${file}: ${e instanceof Error ? e.message : e}`);
	}
	const wrong = accountError(account);
	if (wrong) throw new Error(`${file}: ${wrong}`);
	const read = (name: string, want: string, what: string) => {
		const p = join(dir, name);
		if (!existsSync(p)) throw new Error(`${p}: no such file, though ${file} names it`);
		const bytes = readFileSync(p);
		if (sha256(bytes) !== want) throw new Error(`${p} is not the ${what} ${file} names (its SHA-256 differs)`);
		return bytes;
	};
	const cheap = paramsError(read(account.source.file, account.source.sha256, "parameter file"));
	if (cheap) throw new Error(`${join(dir, account.source.file)}: ${cheap}`);
	return { account, xml: read(account.xml.file, account.xml.sha256, "model").toString("utf8") };
}

/** The `asset` body of a compiled body: what the account says of it, and nothing of how it scored. */
export const bodyAsset = (a: BodyAccount): BodyAsset => ({
	asset: "body",
	family: a.family,
	format: a.format,
	params: a.params,
	params_sha256: digestOf(a.params),
	xml_sha256: a.xml.sha256,
	compiler: a.compiler,
	mujoco: a.mujoco,
});

/** A compiled body as an `asset` record of this module; `params` say who proposed it. */
export function bodyRecord(dir: string, a: BodyAccount, params: Record<string, unknown> = {}): Artifact<BodyAsset> {
	return bodyAssetRecord(bodyAsset(a), {
		pipeline: SEARCH,
		params: { provider: "swimmer_params", ...params },
		run: dir,
	});
}

/** What a job that exited non-zero said last of itself (`rl.bodies: ...`, `rl.train: ...`), capped. */
export function jobReason(stderr: string, job: "rl.bodies" | "rl.train"): string {
	const lines = stderr.trim().split("\n").filter(Boolean);
	const own = lines.filter((l) => l.startsWith(`${job}: `)).at(-1);
	const text = (own ?? lines.at(-1) ?? "the job failed without a reason").slice(own ? job.length + 2 : 0);
	return text.length > 600 ? `${text.slice(0, 600)}...` : text;
}

/**
 * The arguments of the training job on a compiled body, after `-m pi_embodied_services.rl.train`. The kwargs are
 * written here from the model's path and the launcher's own `min_dx`: nothing of a proposer's is in them.
 */
export const trainArgs = (out: string, xml: string, minDx: number = MIN_DX): string[] => [
	"--env",
	ENV_ID,
	"--out",
	out,
	"--import",
	ENV_MODULE,
	"--kwargs",
	JSON.stringify({ [BODY_KWARG]: xml, min_dx: minDx }),
];

/**
 * A trained body's score: the evaluation's mean forward displacement, in metres. Throws when the job's account has
 * none (every evaluation episode of `PiSwimmer-v0` reports one, so a job without it did not run there).
 */
export function scoreOf(t: Training): number {
	const v = t.evaluation.mean_x_displacement;
	if (!isNumber(v)) throw new Error(`the evaluation names no ${SCORE}: the job did not evaluate on ${ENV_ID}`);
	return v;
}

/**
 * Why a trained body has no score: its policy drove the simulation unstable in an evaluation episode. Such an
 * episode reports 0 m, which would rank the body above every stable one that drifted backward. Null when every
 * episode was stable; an account that does not count them (an older job) is one too.
 */
export function unstableError(t: Training): string | null {
	const n = t.evaluation.unstable_episodes;
	if (n === undefined || n === 0) return null;
	return `the trained policy drove the body unstable in ${n} of ${t.evaluation.episodes} evaluation episodes: it has no score`;
}

/** What the account keeps of a trained body's evaluation: the numbers a reader ranks and judges by. */
export type Scored = {
	episodes: number;
	mean_x_displacement: number;
	success_rate: number | null;
	mean_task_return: number;
};
export const scoredOf = (t: Training): Scored => ({
	episodes: t.evaluation.episodes,
	mean_x_displacement: scoreOf(t),
	success_rate: t.evaluation.success_rate,
	mean_task_return: t.evaluation.mean_task_return,
});

export type Candidate = {
	round: number;
	index: number;
	/** The proposal's file name (a folder's), null for a model's reply. */
	source: string | null;
	status: "refused" | "failed" | "trained";
	/** Of the compiled model: what makes two proposals the same body. Null when nothing was compiled. */
	sha256: string | null;
	error: string | null;
	score: number | null;
	evaluation: Scored | null;
	body: { dir: string; links: number; params: unknown; mujoco: string } | null;
	train: string | null;
	records: { asset: string; checkpoint: string; report: string } | null;
};

/** The search's account (`morph.json`); `candidates`, `keep` and `archive` read as a reward loop's do (./archive.ts). */
export type Morph = {
	search: typeof SEARCH;
	env: string;
	proposer: { kind: "model"; model: string } | { kind: "files"; dir: string };
	rounds: number;
	samples: number;
	keep: number;
	min_dx: number;
	candidates: Candidate[];
	best: { round: number; index: number; sha256: string; score: number } | null;
	archive: { round: number; elites: string[]; record: string | null }[];
	/** The commands that put the best body to the gate, when the run stored records. */
	gate: string[] | null;
};

/** The account in a few lines, for a terminal. */
export function morphText(m: Morph): string {
	const lines = m.candidates.map(
		(c) =>
			`round ${c.round} body ${c.index}: ${c.status}${c.score === null ? "" : `, ${c.score.toFixed(3)} m`}${c.error ? ` (${c.error})` : ""}`,
	);
	lines.push(
		m.best
			? `best: round ${m.best.round} body ${m.best.index}, ${m.best.score.toFixed(3)} m forward (the mean over the evaluation)`
			: "no body was trained",
	);
	return lines.join("\n");
}
