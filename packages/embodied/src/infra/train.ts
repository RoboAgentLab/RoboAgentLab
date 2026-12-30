/**
 * `infra/train`: a training run of a planner or a policy, by a program the user installed, and the `checkpoint` record
 * it leaves (what `evo/weights` retains). The program is one of three, each in an environment of its own; this module
 * writes its command and configuration, reads what it wrote, and holds no training code:
 *
 * | back end       | stage                  | program                                                                |
 * | -------------- | ---------------------- | ---------------------------------------------------------------------- |
 * | `llamafactory` | `planner_sft`          | LLaMA-Factory (`python -m llamafactory.cli train <yaml>`)              |
 * | `rlinf`        | `planner_rl`           | RLinf's `examples/agent/rpent/train.py` (branch reproduce/rua-r1)      |
 * | `rlinf`        | `vla_sft`, `vla_rl`    | RLinf's `examples/sft/train_vla_sft.py`, `examples/embodiment/train_embodied_agent.py` |
 * | `lerobot`      | `policy_sft`           | LeRobot's trainer (`python -m lerobot.scripts.lerobot_train`): ACT, Diffusion Policy, its VLAs |
 *
 * Options, files and directories below were read in LLaMA-Factory@9ce6b663, RLinf@8b01da94 (`vla_*`) and @d45c347e
 * (`planner_rl`) and LeRobot v0.7.0@410c095e (all Apache-2.0). A run on another commit or version is refused unless
 * `--unpinned` says so, and the record then holds what it ran on.
 *
 * The record's body is content alone, no path and no time: the program, the recipe (settings, the configuration's
 * digest, the starting weights), the data by digest with the task instances it holds, the step, the files of the
 * checkpoint by SHA-256, and the trainer's own validation number at that step. Its parents are the `dataset` record it
 * was given and the checkpoint it started from. The command and the directories are in `produced_by`.
 */

import { createHash } from "node:crypto";
import { closeSync, existsSync, lstatSync, openSync, readdirSync, readFileSync, readSync, statSync } from "node:fs";
import { join, resolve } from "node:path";
import type { Dataset } from "./admit.ts";
import { type Instance, instancesError, sorted } from "./instances.ts";
import { type Artifact, digestOf, kindOfId, makeArtifact, readArtifact } from "./records.ts";

type Json = Record<string, unknown>;

export const PIPELINE = "infra/train";
export const TRAIN_STAGES = {
	llamafactory: ["planner_sft"],
	rlinf: ["planner_rl", "vla_sft", "vla_rl"],
	lerobot: ["policy_sft"],
} as const;
export type Backend = keyof typeof TRAIN_STAGES;
export type TrainStage = (typeof TRAIN_STAGES)[Backend][number];

/** What each program was read at: the commit, and for LeRobot the release a venv holds. */
export const PINS: Record<TrainStage, { program: string; commit: string; version?: string }> = {
	planner_sft: { program: "LLaMA-Factory", commit: "9ce6b663e9d87cd3c0cb42a1d3ff5cdfe292426d" },
	planner_rl: { program: "RLinf", commit: "d45c347e64c23febb91e6d3eb2de691830ae704f" },
	vla_sft: { program: "RLinf", commit: "8b01da94bbc1c8acf59c978791d86716fc2b1f0f" },
	vla_rl: { program: "RLinf", commit: "8b01da94bbc1c8acf59c978791d86716fc2b1f0f" },
	policy_sft: { program: "LeRobot", commit: "410c095eacc0011d998a73383eb94abed2715af0", version: "0.7.0" },
};

export type Program = { name: string; version: string | null; commit: string | null; modified: boolean | null };
export type Files = Record<string, { sha256: string; bytes: number }>;
export type Validation = {
	metric: string;
	better: "higher" | "lower";
	value: number;
	/** What the number was measured on, by digest: two values compare only when it is the same. */
	data_sha256: string;
	/** What kind of loss it is (`lerobot/act`): two kinds do not compare either. */
	of: string;
	history: { step: number; value: number }[];
};
/** How much of the data a person or an operator acted (GUMI's `src` and `dagger` marks), when its runs could be read. */
export type Corrections = { episodes: number; corrected: number; steps: number; human: number; dagger: number };

/** A `checkpoint` record's body. */
export type Trained = {
	stage: TrainStage;
	backend: Backend;
	program: Program;
	name: string;
	recipe: {
		config: { name: string; sha256: string | null } | null;
		settings: Record<string, string>;
		seed: number | null;
		init: { model: string; sha256: string | null };
	};
	data: {
		sha256: string | null;
		format: string | null;
		episodes: number | null;
		/** The task instances it was trained on (./instances.ts), those the trainer validated on among them; null: not known. */
		instances: Instance[] | null;
		corrections: Corrections | null;
	};
	step: number;
	files: Files;
	validation: Validation | null;
};

const isObject = (v: unknown): v is Json => !!v && typeof v === "object" && !Array.isArray(v);
const isHash = (v: unknown) => typeof v === "string" && /^[0-9a-f]{64}$/.test(v);
const isNumber = (v: unknown): v is number => typeof v === "number" && Number.isFinite(v);
const orNull = (v: unknown, ok: (v: unknown) => boolean) => v === null || ok(v);
const isText = (v: unknown) => typeof v === "string" && v !== "";
const isCount = (v: unknown) => Number.isInteger(v) && (v as number) >= 0;

/** What is wrong with a checkpoint record's body as this pipeline writes it, or undefined. */
export function trainedError(b: unknown): string | undefined {
	if (!isObject(b)) return "not an object";
	const stages = Object.hasOwn(TRAIN_STAGES, String(b.backend)) ? TRAIN_STAGES[b.backend as Backend] : undefined;
	if (!stages) return `backend ${JSON.stringify(b.backend)} is not one of ${Object.keys(TRAIN_STAGES).join(", ")}`;
	if (!(stages as readonly unknown[]).includes(b.stage)) return `${b.backend} has no stage ${JSON.stringify(b.stage)}`;
	if (!isText(b.name)) return "name is empty";
	const { program: p, recipe: r, data: d, validation: v, files: f } = b;
	if (!isObject(p) || !isText(p.name) || !orNull(p.version, isText) || !orNull(p.commit, isText))
		return "program needs a name, a version and a commit (or null)";
	if (!isObject(r) || !isObject(r.settings) || !isObject(r.init) || !isText(r.init.model))
		return "recipe needs settings and the model it started from";
	if (!orNull(r.init.sha256, isHash) || !orNull(r.seed, Number.isInteger))
		return "recipe.init or recipe.seed is wrong";
	if (!isObject(d) || !orNull(d.sha256, isHash) || !orNull(d.episodes, isCount)) return "data.sha256 or data.episodes";
	if (d.instances !== null) {
		const bad = instancesError(d.instances);
		if (bad) return `data.instances: ${bad}`;
	}
	if (!isCount(b.step)) return "step is not a whole number";
	if (!isObject(f) || !Object.keys(f).length) return "files: none";
	for (const [k, x] of Object.entries(f))
		if (!isObject(x) || !isHash(x.sha256) || !isCount(x.bytes)) return `files: ${k} has no SHA-256 or size`;
	if (v !== null) {
		if (!isObject(v) || !isText(v.metric) || !isNumber(v.value) || !isHash(v.data_sha256) || !isText(v.of))
			return "validation needs a metric, a value, what it is of and the digest of its data";
		if (v.better !== "higher" && v.better !== "lower") return "validation.better is higher or lower";
	}
	return undefined;
}

/** A checkpoint this pipeline wrote, or null for another pipeline's (`exec/rl_train`, a record made by hand). */
export function readTrained(store: string, id: string): Artifact<Trained> | null {
	const a = readArtifact<Trained>(store, id);
	if (a.kind !== "checkpoint" || a.produced_by.pipeline !== PIPELINE) return null;
	const bad = trainedError(a.body);
	if (bad) throw new Error(`${id}: ${bad}`);
	return a;
}

/**
 * The task instances a checkpoint was trained on, its own data's and those of every checkpoint it started from; or
 * why they are not known. The data of a model that no record names (a public base model) is not in it.
 */
export function trainedOn(store: string, id: string): { instances: Instance[]; unknown: string | null } {
	const list: Instance[] = [];
	const seen = new Set<string>();
	const missing: string[] = [];
	const walk = (at: string) => {
		if (seen.has(at)) return;
		seen.add(at);
		const a = readTrained(store, at);
		if (!a?.body.data.instances) missing.push(at);
		else list.push(...a.body.data.instances);
		for (const p of a?.parents ?? []) if (kindOfId(p) === "checkpoint") walk(p);
	};
	walk(id);
	return {
		instances: sorted(list),
		unknown: missing.length ? `the record of ${missing.join(", ")} names no task instances it was trained on` : null,
	};
}

/** A file's SHA-256, read in pieces: a checkpoint does not fit in memory. */
export function fileSha256(path: string): string {
	const hash = createHash("sha256");
	const fd = openSync(path, "r");
	try {
		const buffer = Buffer.allocUnsafe(1 << 22);
		for (let n = readSync(fd, buffer); n > 0; n = readSync(fd, buffer)) hash.update(buffer.subarray(0, n));
	} finally {
		closeSync(fd);
	}
	return hash.digest("hex");
}

/**
 * The files below a directory by path, each with its SHA-256 and size. Links are followed: a dataset may link its
 * images. A link back into a directory above it is refused.
 */
export function digestFiles(root: string, skip: (rel: string) => boolean = () => false): Files {
	const out: Files = {};
	const walk = (dir: string, rel: string, above: string[]) => {
		const s = statSync(dir);
		const at = `${s.dev}:${s.ino}`;
		if (above.includes(at)) throw new Error(`${dir} links to a directory it is in`);
		for (const name of readdirSync(dir).sort()) {
			const [path, r] = [join(dir, name), rel ? `${rel}/${name}` : name];
			if (skip(r)) continue;
			if (!existsSync(path)) throw new Error(`${path} is a link to nothing`);
			const f = statSync(path);
			if (f.isDirectory()) walk(path, r, [...above, at]);
			else if (f.isFile()) out[r] = { sha256: fileSha256(path), bytes: f.size };
		}
	};
	walk(root, "", []);
	return out;
}

/** The parts of a checkpoint that only continue a training; not what is served, so not in the record. */
const TRAINER_STATE = /^(optimizer|scheduler|rng_state|global_step|training_args\.bin|scaler)/;
export const weightFiles = (dir: string): Files => digestFiles(dir, (rel) => TRAINER_STATE.test(rel));

// --- the command -----------------------------------------------------------------------------------------------------

export type Request = {
	backend: Backend;
	stage: TrainStage;
	name: string;
	python: string;
	/** The run's directory: the program writes under `<out>/output`. */
	out: string;
	/** The RLinf checkout. */
	repo?: string;
	/** The training data's directory: a LeRobot dataset, or one with LLaMA-Factory's dataset_info.json. */
	data?: string;
	/** LLaMA-Factory: the entry of dataset_info.json to train on, and the one to validate on. */
	dataset?: string;
	evalDataset?: string;
	/** RLinf: the name of one of its configs. LLaMA-Factory: the text of a flat yaml. */
	config?: string;
	/** LeRobot: the policy type trained from scratch (act, diffusion, ...). */
	policy?: string;
	/** The weights it starts from: a directory, or a model's name on a hub. */
	init?: string;
	steps?: number;
	saveEvery?: number;
	/** The share of the data held out, and how often the loss on it is taken. */
	validationSplit?: number;
	validateEvery?: number;
	seed?: number;
	settings: [string, string][];
	/** Directories put in front of the program's import path. */
	path: string[];
	/** Go on from this checkpoint of the same run. */
	resume?: { step: number; dir: string };
};

export type Plan = {
	argv: string[];
	/** Environment variables set beside the caller's own. */
	env: Record<string, string>;
	cwd: string;
	/** Files written before the start. */
	files: { path: string; text: string }[];
	/** The directory whose children are the checkpoints. */
	checkpoints: string;
	/** Every setting given to the program that is no path of this run. */
	settings: Record<string, string>;
	config: { name: string; sha256: string | null } | null;
	/** The model it starts from when the configuration names it. */
	init: string | null;
	/** What the trainer's validation loss is measured on and of; null when it takes none. */
	validates: { data: Json; of: string } | null;
	notes: string[];
};

const NAME = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,79}$/;
const SECRET = /(^|[._-])(api_?key|token|passw(or)?d|passwd|secret|credentials?)$/i;
const TOKEN_VALUE = /(^|[^A-Za-z0-9])(hf_|sk-|ghp_|github_pat_)[A-Za-z0-9_-]{8,}/;

/** `key=value` settings the user adds: each once, no secret, and none this front end sets or refuses. */
export function settingsOf(given: string[]): [string, string][] {
	const seen = new Set<string>();
	return given.map((text) => {
		const at = text.indexOf("=");
		const [key, value] = [text.slice(0, at), text.slice(at + 1)];
		if (at < 1 || !/^\+{0,2}[A-Za-z_][A-Za-z0-9_.@/-]*$/.test(key))
			throw new Error(`--set takes key=value, not ${text}`);
		if (SECRET.test(key) || TOKEN_VALUE.test(value))
			throw new Error(
				`--set ${key}: a secret does not belong in a command and a record; give it in the environment`,
			);
		if (/[\r\n]/.test(value)) throw new Error(`--set ${key}: the value has a line break`);
		const bare = key.replace(/^\++/, "");
		if (seen.has(bare)) throw new Error(`--set ${bare} is given twice`);
		seen.add(bare);
		return [key, value];
	});
}

const refuseSettings = (r: Request, own: string[], refused: [RegExp, string][] = []) => {
	for (const [key] of r.settings) {
		const bare = key.replace(/^\++/, "");
		if (own.includes(bare)) throw new Error(`--set ${bare}: this is set by the options of train.mjs or by the run`);
		for (const [re, why] of refused) if (re.test(bare)) throw new Error(`--set ${bare}: ${why}`);
	}
};

const bare = (settings: [string, string][]) => Object.fromEntries(settings.map(([k, v]) => [k.replace(/^\++/, ""), v]));

function readJson(path: string): Json {
	let v: unknown;
	try {
		v = JSON.parse(readFileSync(path, "utf8"));
	} catch (e) {
		throw new Error(`${path}: ${(e as Error).message}`);
	}
	if (!isObject(v)) throw new Error(`${path}: not an object`);
	return v;
}

/** A LeRobot dataset's own account: its format version, its episodes, its name, and the flywheel's manifest when it has one. */
export function lerobotDataset(dir: string) {
	const path = join(dir, "meta/info.json");
	if (!existsSync(path)) throw new Error(`${dir} is no LeRobot dataset: no meta/info.json`);
	const info = readJson(path);
	const version = String(info.codebase_version ?? "");
	if (!/^v\d+\.\d+$/.test(version))
		throw new Error(`${path}: codebase_version ${JSON.stringify(info.codebase_version)}`);
	const own = join(dir, "meta/flywheel.json");
	const flywheel = existsSync(own) ? readJson(own) : null;
	return { version, episodes: isCount(info.total_episodes) ? (info.total_episodes as number) : null, flywheel };
}

/** The type a local LeRobot checkpoint's config names; a hub's checkpoint is not looked up. */
function policyType(init: string): string {
	const path = join(init, "config.json");
	const type = existsSync(path) ? readJson(path).type : undefined;
	return isText(type) ? String(type) : init;
}

function lerobotPlan(r: Request): Plan {
	refuseSettings(
		r,
		[
			"dataset.repo_id",
			"dataset.root",
			"dataset.eval_split",
			"output_dir",
			"job_name",
			"seed",
			"steps",
			"save_freq",
			"eval_steps",
			"resume",
			"config_path",
			"policy.type",
			"policy.path",
			"save_checkpoint",
		],
		[
			[/^policy\.(push_to_hub|repo_id)$|^save_checkpoint_to_hub$/, "the training front uploads nothing"],
			[/^trackio\.space_id$/, "the training front uploads nothing"],
			[/^job(\.|$)/, "the training runs on this machine"],
			[/discover_packages_path$/, "it imports a package into the trainer"],
			[/^reward_model(\.|$)/, "a reward model is no policy"],
			[/^checkpoint_format$/, "the policy server reads safetensors"],
		],
	);
	if (!r.data) throw new Error("lerobot needs --data <LeRobot dataset>");
	if (r.config) throw new Error("lerobot takes no --config: its settings are --set key=value");
	const ds = lerobotDataset(r.data);
	if (ds.version !== "v3.0") throw new Error(`${r.data} is LeRobot ${ds.version}; LeRobot 0.7.0 reads v3.0`);
	const output = join(r.out, "output");
	if (!!r.policy === !!r.init)
		throw new Error("lerobot needs one of --policy <type> (from scratch) and --init <checkpoint>");
	if (r.policy && !/^[a-z][a-z0-9_]*$/.test(r.policy)) throw new Error(`--policy ${r.policy} is no policy type`);
	const split = r.validationSplit ?? 0;
	const validate = split > 0 ? (r.validateEvery ?? r.saveEvery) : undefined;
	if (split > 0 && !validate) throw new Error("--validation-split needs --validate-every or --save-every");
	const settings: [string, string][] = [
		...(r.steps === undefined ? [] : [["steps", String(r.steps)] as [string, string]]),
		...(r.saveEvery === undefined ? [] : [["save_freq", String(r.saveEvery)] as [string, string]]),
		...(r.seed === undefined ? [] : [["seed", String(r.seed)] as [string, string]]),
		...(split > 0
			? ([
					["dataset.eval_split", String(split)],
					["eval_steps", String(validate)],
				] as [string, string][])
			: []),
		...r.settings.map(([k, v]) => {
			if (k.startsWith("+")) throw new Error(`--set ${k}: + is RLinf's (Hydra)`);
			return [k, v] as [string, string];
		}),
	];
	const flags = settings.map(([k, v]) => `--${k}=${v}`);
	const argv = [r.python, "-m", "lerobot.scripts.lerobot_train"];
	if (r.resume)
		// The rest of the configuration is the checkpoint's own; what is repeated here is what the caller may change.
		argv.push(
			`--config_path=${join(r.resume.dir, "train_config.json")}`,
			"--resume=true",
			"--policy.push_to_hub=false",
			...flags,
		);
	else
		argv.push(
			`--dataset.repo_id=${isText(ds.flywheel?.repo_id) ? ds.flywheel?.repo_id : `local/${r.name}`}`,
			`--dataset.root=${r.data}`,
			r.policy ? `--policy.type=${r.policy}` : `--policy.path=${r.init}`,
			// Its default is to upload the final model to the Hugging Face Hub.
			"--policy.push_to_hub=false",
			`--output_dir=${output}`,
			`--job_name=${r.name}`,
			...flags,
		);
	const all = bare(settings);
	return {
		argv,
		env: {},
		cwd: r.out,
		files: [],
		checkpoints: join(output, "checkpoints"),
		settings: { ...(r.policy ? { "policy.type": r.policy } : {}), ...all },
		config: null,
		init: r.policy ? `scratch:${r.policy}` : null,
		validates:
			split > 0
				? {
						data: {
							split: "the last episodes of each task",
							share: split,
							episodes: all["dataset.episodes"] ?? null,
							exclude: all["dataset.exclude_episodes"] ?? null,
							max_samples: all.max_eval_samples ?? null,
						},
						of: `lerobot/${r.policy ?? policyType(r.init as string)}`,
					}
				: null,
		notes:
			r.policy === "act" && all["policy.pretrained_backbone_weights"] === undefined
				? [
						"LeRobot's ACT downloads ImageNet weights for its backbone unless --set policy.pretrained_backbone_weights=null",
					]
				: [],
	};
}

/** A flat yaml's lines by key, comments dropped: what LLaMA-Factory's example configs are. A nested one is refused. */
export function flatYaml(text: string): Record<string, string> {
	const out: Record<string, string> = {};
	for (const [i, line] of text.split(/\r?\n/).entries()) {
		if (!line.trim() || /^\s*#/.test(line)) continue;
		const m = /^([A-Za-z_][A-Za-z0-9_]*):(?:\s+(.*))?$/.exec(line);
		const value = m?.[2]?.replace(/^("(?:[^"\\]|\\.)*"|'[^']*'|[^#]*?)\s*(?:#.*)?$/, "$1").trim() ?? "";
		if (!m || !value) throw new Error(`the config's line ${i + 1} is no \`key: value\`: ${line.trim()}`);
		if (Object.hasOwn(out, m[1])) throw new Error(`the config names ${m[1]} twice`);
		out[m[1]] = value;
	}
	return out;
}
/** A value as yaml: plain where yaml reads it as the same text, number or flag, else quoted (JSON's strings are yaml's). */
const yamlValue = (v: string) =>
	/^[A-Za-z0-9_./+-]+(,[A-Za-z0-9_./+-]+)*$/.test(v) || /^["'[]/.test(v) ? v : JSON.stringify(v);
const unquote = (v: string) => (/^".*"$/.test(v) ? (JSON.parse(v) as string) : v.replace(/^'(.*)'$/, "$1"));

/** The entry of a dataset directory LLaMA-Factory reads, when it is a local file. */
function sftEntry(dir: string, name?: string): { name: string; file: string } {
	const path = join(dir, "dataset_info.json");
	if (!existsSync(path)) throw new Error(`${dir} has no dataset_info.json (what export-planner writes)`);
	const info = readJson(path);
	const names = Object.keys(info);
	const pick = name ?? (names.length === 1 ? names[0] : undefined);
	if (!pick)
		throw new Error(`${path} holds ${names.length} datasets (${names.join(", ")}): name one with --dataset-name`);
	const e = info[pick];
	if (!isObject(e)) throw new Error(`${path} has no dataset ${pick}: it holds ${names.join(", ")}`);
	const remote = ["hf_hub_url", "ms_hub_url", "om_hub_url", "script_url", "cloud_file_name"].filter((k) => k in e);
	if (remote.length) throw new Error(`${path}: ${pick} is ${remote[0]}, not a local file`);
	if (!isText(e.file_name) || !existsSync(resolve(dir, String(e.file_name))))
		throw new Error(`${path}: ${pick}'s file ${e.file_name} is not there`);
	return { name: pick, file: resolve(dir, String(e.file_name)) };
}

function llamafactoryPlan(r: Request): Plan {
	const own =
		"dataset dataset_dir eval_dataset val_size output_dir run_name seed max_steps save_steps eval_steps eval_strategy";
	refuseSettings(
		r,
		`${own} model_name_or_path adapter_name_or_path resume_from_checkpoint stage do_train overwrite_output_dir`.split(
			" ",
		),
		[
			[/^push_to_hub|^hub_/, "the training front uploads nothing"],
			[/^report_to$/, "the training front reports to no service"],
			[/^media_dir$/, "the images are the dataset's own"],
		],
	);
	if (!r.data) throw new Error("llamafactory needs --data <directory with dataset_info.json>");
	if (!r.config) throw new Error("llamafactory needs --config <yaml>: the model's template and the LoRA settings");
	const base = flatYaml(r.config);
	const train = sftEntry(r.data, r.dataset);
	const held = r.evalDataset ? sftEntry(r.data, r.evalDataset) : undefined;
	if (held && r.validationSplit)
		throw new Error("--eval-dataset and --validation-split are two validations: give one");
	if (held?.name === train.name) throw new Error(`--eval-dataset ${held.name} is the training data`);
	const validate = held || r.validationSplit ? (r.validateEvery ?? r.saveEvery) : undefined;
	if ((held || r.validationSplit) && !validate) throw new Error("a validation needs --validate-every or --save-every");
	const adapter = !!r.init && existsSync(join(r.init, "adapter_config.json"));
	const output = join(r.out, "output");
	const set: Record<string, string> = {
		...base,
		...Object.fromEntries(
			r.settings.map(([k, v]) => {
				if (!/^[A-Za-z_][A-Za-z0-9_]*$/.test(k)) throw new Error(`--set ${k} is no key of LLaMA-Factory's`);
				return [k, yamlValue(v)];
			}),
		),
		stage: "sft",
		do_train: "true",
		dataset_dir: JSON.stringify(r.data),
		dataset: yamlValue(train.name),
		output_dir: JSON.stringify(output),
		run_name: yamlValue(r.name),
		report_to: "none",
		...(r.init && !adapter ? { model_name_or_path: JSON.stringify(r.init) } : {}),
		...(adapter ? { adapter_name_or_path: JSON.stringify(r.init) } : {}),
		...(r.seed === undefined ? {} : { seed: String(r.seed) }),
		...(r.steps === undefined ? {} : { max_steps: String(r.steps) }),
		...(r.saveEvery === undefined ? {} : { save_steps: String(r.saveEvery), save_strategy: "steps" }),
		...(held ? { eval_dataset: yamlValue(held.name) } : {}),
		...(r.validationSplit ? { val_size: String(r.validationSplit) } : {}),
		...(validate ? { eval_strategy: "steps", eval_steps: String(validate) } : {}),
		...(r.resume ? { resume_from_checkpoint: JSON.stringify(r.resume.dir) } : {}),
	};
	delete set.media_dir;
	if (!held && !r.validationSplit)
		for (const k of ["val_size", "eval_dataset", "eval_strategy", "eval_steps"]) delete set[k];
	else if (held) delete set.val_size;
	else delete set.eval_dataset;
	if (!set.model_name_or_path) throw new Error("the config names no model_name_or_path: pass --init <model>");
	const file = join(r.out, `${r.name}.yaml`);
	// On several GPUs LLaMA-Factory splits its own torchrun command at spaces.
	if (/\s/.test(file)) throw new Error(`${file}: LLaMA-Factory cannot start several processes on a path with a space`);
	const text = `${Object.entries(set)
		.map(([k, v]) => `${k}: ${v}`)
		.join("\n")}\n`;
	const paths = ["dataset_dir", "output_dir", "model_name_or_path", "adapter_name_or_path", "resume_from_checkpoint"];
	const settings = Object.fromEntries(Object.entries(set).filter(([k]) => !paths.includes(k)));
	const secret = Object.keys(set).find((k) => SECRET.test(k) || TOKEN_VALUE.test(set[k]));
	if (secret) throw new Error(`the config holds a secret (${secret}): give it in the environment`);
	return {
		argv: [r.python, "-m", "llamafactory.cli", "train", file],
		env: {},
		cwd: r.out,
		files: [{ path: file, text }],
		checkpoints: output,
		settings,
		config: { name: "yaml", sha256: digestOf(settings) },
		init: unquote(set.model_name_or_path),
		validates: held
			? { data: { file_sha256: fileSha256(held.file) }, of: `llamafactory/${settings.template ?? "sft"}` }
			: r.validationSplit
				? {
						data: { split: "rows by seed", share: r.validationSplit, seed: r.seed ?? settings.seed ?? null },
						of: `llamafactory/${settings.template ?? "sft"}`,
					}
				: null,
		notes: r.validationSplit
			? [
					"LLaMA-Factory's val_size splits rows, so steps of one episode are on both sides; --eval-dataset keeps episodes apart",
				]
			: [],
	};
}

/** A path or number as Hydra's override grammar reads it back: plain when it is a plain word, else quoted. */
function hydra(v: string): string {
	if (/^[A-Za-z0-9_./:@-]+$/.test(v)) return v;
	if (/[\\\r\n]|\$\{/.test(v)) throw new Error(`${v}: Hydra would not read this text as it stands`);
	return `'${v.replace(/'/g, "\\'")}'`;
}

const RLINF = {
	planner_rl: { script: "examples/agent/rpent/train.py", configs: "examples/agent/rpent/config" },
	vla_sft: { script: "examples/sft/train_vla_sft.py", configs: "examples/sft/config" },
	vla_rl: { script: "examples/embodiment/train_embodied_agent.py", configs: "examples/embodiment/config" },
} as const;

function rlinfPlan(r: Request, environ: Record<string, string | undefined>): Plan {
	const stage = r.stage as keyof typeof RLINF;
	const own = {
		planner_rl: ["runner.output_dir", "runner.experiment_name", "runner.logger.experiment_name"],
		vla_sft: ["runner.logger.experiment_name", "data.train_data_paths", "actor.model.model_path"],
		vla_rl: ["runner.logger.experiment_name", "actor.model.model_path", "rollout.model.model_path"],
	}[stage];
	refuseSettings(
		r,
		[...own, "runner.logger.log_path", "runner.max_steps", "runner.save_interval", "runner.resume_dir", "actor.seed"],
		[[/^hydra[./]/, "it moves the run's directory"]],
	);
	if (!r.repo) throw new Error("rlinf needs --repo <RLinf checkout> (or PI_EMBODIED_TRAIN_RLINF_REPO)");
	if (!r.config || !/^[A-Za-z0-9_.-]+$/.test(r.config))
		throw new Error("rlinf needs --config <name of one of its configs>");
	const { script, configs } = RLINF[stage];
	const file = join(r.repo, configs, `${r.config}.yaml`);
	if (!existsSync(file)) throw new Error(`${r.repo} has no config ${configs}/${r.config}.yaml`);
	if (!r.saveEvery) throw new Error("rlinf needs --save-every: many of its configs save no checkpoint");
	if (r.validationSplit || r.validateEvery || r.evalDataset)
		throw new Error(
			"rlinf writes its evaluation to TensorBoard alone, which is not read here: validate with an eval report",
		);
	const output = join(r.out, "output");
	const path = [...r.path];
	const env: Record<string, string> = {};
	const sets: [string, string][] = [["runner.save_interval", String(r.saveEvery)]];
	if (r.steps !== undefined) sets.push(["runner.max_steps", String(r.steps)]);
	const own2: [string, string][] = [];
	if (stage === "planner_rl") {
		if (r.data)
			throw new Error(
				"planner_rl takes no --data: its tasks are the config's jsonl files; name them with --instances",
			);
		// Read by the config (oc.env) for the task files, the model and the simulators' addresses.
		if (!environ.RPENT_ROOT?.trim())
			throw new Error("planner_rl needs RPENT_ROOT in the environment (its data, models and runs)");
		if (!r.path.length)
			throw new Error("planner_rl needs --path <RPent checkout> and --path <Megatron-LM>: its worker imports both");
		if (r.init) env.RPENT_MODEL_PATH = r.init;
		path.unshift(r.repo);
		// What the config gives its workers: without it they import the checkout under RPENT_ROOT, whatever --repo names.
		env.RPENT_PYTHONPATH = path.join(":");
		own2.push(["runner.output_dir", output], ["runner.experiment_name", r.name]);
		if (r.seed !== undefined) sets.push(["actor.seed", String(r.seed)], ["data.seed", String(r.seed)]);
	} else {
		env.EMBODIED_PATH = join(r.repo, configs, "..");
		env.REPO_PATH = r.repo;
		env.MUJOCO_GL = environ.MUJOCO_GL ?? "egl";
		env.PYOPENGL_PLATFORM = environ.PYOPENGL_PLATFORM ?? "egl";
		if (stage === "vla_rl") {
			if (r.data)
				throw new Error("vla_rl takes no --data: it collects its own episodes; name them with --instances");
			env.ROBOT_PLATFORM = environ.ROBOT_PLATFORM ?? "LIBERO";
			env.LIBERO_TYPE = environ.LIBERO_TYPE ?? "standard";
			env.TOKENIZERS_PARALLELISM = environ.TOKENIZERS_PARALLELISM ?? "false";
			sets.push(
				...(["ROBOT_PLATFORM", "LIBERO_TYPE"] as const).map((k) => [`env.${k}`, env[k]] as [string, string]),
			);
		} else {
			if (!r.data) throw new Error("vla_sft needs --data <LeRobot dataset>");
			const ds = lerobotDataset(r.data);
			if (!/^v2\.[01]$/.test(ds.version))
				throw new Error(
					`${r.data} is LeRobot ${ds.version}: RLinf reads v2.0 and v2.1 alone: write it as v2.1 first (python -m pi_embodied_services.flywheel.cli to-v21 <dataset> --output <dir>), or train it with --backend lerobot`,
				);
			own2.push(["data.train_data_paths", r.data]);
		}
		if (!r.init) throw new Error(`${stage} needs --init <model>: the config's own path is a placeholder`);
		own2.push(
			["runner.logger.log_path", output],
			["runner.logger.experiment_name", r.name],
			["actor.model.model_path", r.init],
		);
		// RLinf gives the rollout the actor's model only where a config names none: some of them do.
		if (stage === "vla_rl") own2.push(["++rollout.model.model_path", r.init]);
		if (r.seed !== undefined) sets.push(["actor.seed", String(r.seed)]);
		path.unshift(r.repo);
	}
	env.PYTHONPATH = [...path, environ.PYTHONPATH].filter(Boolean).join(":");
	if (r.resume) own2.push(["runner.resume_dir", r.resume.dir]);
	const given = sets.filter(([k]) => !k.startsWith("env."));
	return {
		argv: [
			r.python,
			join(r.repo, script),
			"--config-path",
			join(r.repo, configs),
			"--config-name",
			r.config,
			...[...own2, ...given].map(([k, v]) => `${k}=${hydra(v)}`),
			// The user's own are Hydra's to read: a list or a number stays one.
			...r.settings.map(([k, v]) => `${k}=${v}`),
		],
		env,
		cwd: stage === "planner_rl" ? r.repo : r.out,
		files: [],
		checkpoints: join(output, r.name, "checkpoints"),
		settings: { ...Object.fromEntries(sets), ...bare(r.settings) },
		config: { name: r.config, sha256: fileSha256(file) },
		init: null,
		validates: null,
		notes:
			stage === "planner_rl"
				? [
						"the simulator pools and SAM 3 are started separately (RPent's robots.rl.deploy.serve)",
						"its checkpoint is Megatron's: a server needs it converted first (RLinf's rlinf/utils/ckpt_convertor)",
					]
				: ["RLinf's checkpoint is a PyTorch state dict: what serves it is RLinf or its converter's output"],
	};
}

/** The command, configuration and directories of a run. Reads the data's and the configs' own files; writes nothing. */
export function planOf(r: Request, environ: Record<string, string | undefined> = process.env): Plan {
	if (!Object.hasOwn(TRAIN_STAGES, r.backend))
		throw new Error(`--backend ${r.backend} is not one of ${Object.keys(TRAIN_STAGES).join(", ")}`);
	if (!(TRAIN_STAGES[r.backend] as readonly string[]).includes(r.stage))
		throw new Error(`${r.backend} trains ${TRAIN_STAGES[r.backend].join(", ")}, not ${r.stage}`);
	if (!NAME.test(r.name)) throw new Error(`--name ${r.name}: letters, digits, _ . and -`);
	for (const [flag, v] of Object.entries({
		steps: r.steps,
		"save-every": r.saveEvery,
		"validate-every": r.validateEvery,
	}))
		if (v !== undefined && !(Number.isInteger(v) && v > 0)) throw new Error(`--${flag} is a whole number above 0`);
	if (r.seed !== undefined && !isCount(r.seed)) throw new Error("--seed is a whole number");
	if (r.validationSplit !== undefined && !(r.validationSplit > 0 && r.validationSplit < 1))
		throw new Error("--validation-split is a share above 0 and below 1");
	if (r.validateEvery && !r.validationSplit && !r.evalDataset)
		throw new Error("--validate-every needs --validation-split or --eval-dataset");
	const stray = (
		[
			["policy", r.backend === "lerobot"],
			["dataset", r.backend === "llamafactory"],
			["evalDataset", r.backend === "llamafactory"],
			["repo", r.backend === "rlinf"],
		] as const
	).filter(([k, ok]) => r[k] !== undefined && !ok);
	if (stray.length)
		throw new Error(
			`${r.backend} takes no ${stray.map(([k]) => ({ policy: "--policy", dataset: "--dataset-name", evalDataset: "--eval-dataset", repo: "--repo" })[k]).join(", ")}`,
		);
	const plan =
		r.backend === "lerobot"
			? lerobotPlan(r)
			: r.backend === "llamafactory"
				? llamafactoryPlan(r)
				: rlinfPlan(r, environ);
	if (r.path.length && r.backend !== "rlinf")
		plan.env.PYTHONPATH = [...r.path, environ.PYTHONPATH].filter(Boolean).join(":");
	return plan;
}

// --- what the program wrote ------------------------------------------------------------------------------------------

export type Found = { step: number; dir: string };

/** The complete checkpoints of a run, by step. One the program was still writing lacks the files named here. */
export function checkpointsOf(stage: TrainStage, dir: string): Found[] {
	if (!existsSync(dir)) return [];
	const shape: Record<TrainStage, { name: RegExp; at: string }> = {
		planner_sft: { name: /^checkpoint-(\d+)$/, at: "" },
		policy_sft: { name: /^(\d{6,})$/, at: "pretrained_model" },
		planner_rl: { name: /^global_step_(\d+)$/, at: "" },
		vla_sft: { name: /^global_step_(\d+)$/, at: "" },
		vla_rl: { name: /^global_step_(\d+)$/, at: "" },
	};
	const { name, at } = shape[stage];
	const has = (d: string, ...names: string[]) => names.some((n) => existsSync(join(d, n)));
	const model = ["model.safetensors", "model.safetensors.index.json", "adapter_model.safetensors"];
	const complete = (d: string) => {
		switch (stage) {
			case "planner_sft":
				return has(d, ...model) && has(d, "trainer_state.json");
			case "policy_sft":
				// LeRobot writes the training state after the model.
				return has(d, ...model) && has(d, "config.json") && has(d, "../training_state");
			case "planner_rl":
				return has(d, "actor") && has(d, "data/data.pt");
			default:
				return has(d, "actor") && readdirSync(join(d, "actor")).length > 0;
		}
	};
	return readdirSync(dir)
		.flatMap((n) => {
			const m = name.exec(n);
			const d = join(dir, n, at);
			if (!m || lstatSync(join(dir, n)).isSymbolicLink() || !complete(d)) return [];
			return [{ step: Number(m[1]), dir: d }];
		})
		.sort((a, b) => a.step - b.step);
}

/** The directory of a checkpoint that a server or a next training loads. */
export const servedDir = (stage: TrainStage, dir: string) =>
	stage.startsWith("planner_rl") || stage.startsWith("vla_") ? join(dir, "actor") : dir;

/** The validation losses a run left: LeRobot logs them, LLaMA-Factory's trainer keeps them in trainer_state.json. */
export function validationHistory(
	stage: TrainStage,
	o: { log?: string; checkpoint?: string },
): { step: number; value: number }[] {
	const by = new Map<number, number>();
	if (stage === "policy_sft" && o.log && existsSync(o.log)) {
		// `step 500: eval_loss=0.1234` (lerobot_train.py), the logger's prefix and terminal codes around it.
		for (const m of readFileSync(o.log, "utf8").matchAll(/\bstep (\d+): eval_loss=([0-9.eE+-]+|nan|inf)/g))
			by.set(Number(m[1]), Number(m[2]));
	} else if (stage === "planner_sft" && o.checkpoint) {
		const path = join(o.checkpoint, "trainer_state.json");
		const log = existsSync(path) ? readJson(path).log_history : undefined;
		if (Array.isArray(log))
			for (const e of log)
				if (isObject(e) && isNumber(e.eval_loss) && isCount(e.step)) by.set(e.step as number, e.eval_loss);
	}
	return [...by].map(([step, value]) => ({ step, value })).sort((a, b) => a.step - b.step);
}

/** Of the checkpoints, the last, the one of a step, or (`best`) the one with the lowest validation loss of its own. */
export function selectCheckpoint(found: Found[], select: string, history: { step: number; value: number }[]): Found {
	if (!found.length) throw new Error("the run left no complete checkpoint");
	if (select === "last") return found.at(-1) as Found;
	if (select === "best") {
		const at = new Map(history.filter((h) => Number.isFinite(h.value)).map((h) => [h.step, h.value]));
		const measured = found.filter((f) => at.has(f.step));
		if (!measured.length) throw new Error("--select best: no saved step has a validation loss");
		return measured.reduce((a, b) => ((at.get(b.step) as number) < (at.get(a.step) as number) ? b : a));
	}
	const hit = found.find((f) => String(f.step) === select);
	if (!hit) throw new Error(`--select ${select}: the run has checkpoints at ${found.map((f) => f.step).join(", ")}`);
	return hit;
}

/** The validation at a checkpoint's own step; null when the trainer took none there, or it is no number. */
export function validationAt(
	step: number,
	history: { step: number; value: number }[],
	validates: Plan["validates"],
	data_sha256: string | null,
): Validation | null {
	const at = history.find((h) => h.step === step);
	if (!validates || !at || !Number.isFinite(at.value)) return null;
	// A fixed validation file is what the loss is of, whatever the training data; a share of the data is of that data.
	const of = Object.hasOwn(validates.data, "file_sha256") ? validates.data : { ...validates.data, data_sha256 };
	return {
		metric: "loss",
		better: "lower",
		value: at.value,
		data_sha256: digestOf(of),
		of: validates.of,
		history: history.filter((h) => Number.isFinite(h.value)),
	};
}

/**
 * The instances of the episodes a dataset record keeps (admit.mjs --with-tasks), or null when one kept episode names
 * none: a list with a gap would read as "no overlap".
 */
export function datasetInstances(d: Dataset): Instance[] | null {
	const kept = d.episodes.filter((e) => e.decision === "kept");
	return kept.length && kept.every((e) => e.task) ? sorted(kept.map((e) => e.task as Instance)) : null;
}

/**
 * Who acted in GUMI runs (`actions.jsonl`: `src: "human"` for an operator's unit, `dagger` where they had taken over
 * from the running agent), over the runs at or below the directories given. Null when one is not there or holds no run: a
 * partial count would read as the whole.
 */
export function correctionsOf(roots: string[]): Corrections | null {
	const out: Corrections = { episodes: 0, corrected: 0, steps: 0, human: 0, dagger: 0 };
	const read = (path: string) => {
		out.episodes++;
		let dagger = false;
		for (const line of readFileSync(path, "utf8").split("\n")) {
			if (!line.trim()) continue;
			const step = JSON.parse(line) as Json;
			out.steps++;
			// A two-arm step holds one action per arm, each with who gave it.
			if ([step, ...Object.values(step).filter(isObject)].some((m) => m.src === "human")) out.human++;
			if (step.dagger) {
				out.dagger++;
				dagger = true;
			}
		}
		if (dagger) out.corrected++;
	};
	const walk = (dir: string): number => {
		const own = join(dir, "actions.jsonl");
		if (existsSync(own)) {
			read(own);
			return 1;
		}
		return readdirSync(dir)
			.sort()
			.map((n) => join(dir, n))
			.filter((d) => existsSync(d) && statSync(d).isDirectory())
			.reduce((n, d) => n + walk(d), 0);
	};
	for (const root of roots) if (!existsSync(root) || !statSync(root).isDirectory() || !walk(root)) return null;
	return roots.length ? out : null;
}

/** The checkpoint as a record. `dir` and the command go to `produced_by`, which is not part of the record's id. */
export function trainedRecord(
	body: Trained,
	o: { parents: string[]; run: string; dir: string; argv: string[] | null },
): Artifact<Trained> {
	const bad = trainedError(body);
	if (bad) throw new Error(`not a training's checkpoint: ${bad}`);
	return makeArtifact("checkpoint", body, {
		pipeline: PIPELINE,
		params: { stage: body.stage, dir: o.dir, command: o.argv },
		run: o.run,
		parents: o.parents,
	});
}

/** The directory of a checkpoint record, once its files were found to be the ones the record holds. */
export function checkpointDir(a: Artifact<Trained>, given?: string): string {
	const dir = given ?? (a.produced_by.params.dir as string);
	if (typeof dir !== "string" || !existsSync(dir)) throw new Error(`${a.id}: its files are not at ${dir}`);
	const now = weightFiles(dir);
	if (digestOf(now) !== digestOf(a.body.files))
		throw new Error(`${a.id}: the files in ${dir} are not the ones recorded`);
	return dir;
}
