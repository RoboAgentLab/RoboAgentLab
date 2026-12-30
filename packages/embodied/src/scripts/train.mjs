#!/usr/bin/env node
/**
 * train.mjs --backend lerobot|llamafactory|rlinf --name <name> --out <dir> [options]      train, then record
 * train.mjs record --backend <b> --name <name> --output <dir> [options]                    record a run made elsewhere
 * train.mjs verify <checkpoint record> [--dir <dir>] [--store <dir>]                       are its files the recorded ones
 *
 * `infra/train` (src/infra/train.ts): starts a trainer the user installed, in its own environment, and stores the
 * checkpoint it leaves as a `checkpoint` record. The record goes to stdout, and to the store with --store or
 * $PI_EMBODIED_DIRS_RECORDS.
 *
 *   --stage <stage>            rlinf: planner_rl, vla_sft or vla_rl (the others have one stage each)
 *   --python <exe>             the trainer's interpreter, else $PI_EMBODIED_LEROBOT_PYTHON,
 *                              $PI_EMBODIED_TRAIN_LLAMAFACTORY_PYTHON or $PI_EMBODIED_TRAIN_RLINF_PYTHON
 *   --repo <dir>               rlinf: its checkout, else $PI_EMBODIED_TRAIN_RLINF_REPO
 *   --path <dir>               put in front of the trainer's import path (repeatable; planner_rl: RPent, Megatron-LM)
 *   --unpinned                 run on another version or commit than the one the options were read at
 *   --data <dir>               the training data: a LeRobot dataset, or a directory with dataset_info.json
 *   --dataset <record>         its `dataset` record (admit.mjs), a parent of the checkpoint: an id, or a record file
 *   --dataset-name <name>      llamafactory: the entry of dataset_info.json; --eval-dataset <name> to validate on another
 *   --config <c>               rlinf: the name of one of its configs; llamafactory: a flat yaml
 *   --policy <type>            lerobot: train this policy from scratch (act, diffusion, ...)
 *   --init <model>             the weights to start from: a directory or a hub's name
 *   --parent <checkpoint>      the checkpoint record they are; without --init its own files are used, once verified
 *   --steps, --save-every, --seed <n>; --validation-split <share> --validate-every <n>
 *   --set <key>=<value>        any other setting, in the trainer's own names (repeatable)
 *   --select last|best|<step>  the checkpoint to record (best: the lowest validation loss of a saved step)
 *   --instances <file | dir>   the task instances trained on, where the dataset record has none (admit.mjs --with-tasks)
 *     --instance-fields a=b,.. a field of ours and its name in that file
 *   --held-out <file | dir>    refuse to train when the data holds one of these instances (repeatable: dev, test)
 *   --runs <dir>               the GUMI runs behind the data, to count an operator's corrections (repeatable)
 *   --resume                   go on with an interrupted run of this --out from its last checkpoint
 *   --dry-run                  print the command, the environment and the files; start and write nothing
 *
 * The run's account is <out>/train.json, its output <out>/train.log, the trainer's own files are under <out>/output.
 * Started again with the same options a finished run prints its record; another run in the same --out is refused. Exit 1 on a refusal
 * or a failed training, which leaves no record.
 */
import { spawn, spawnSync } from "node:child_process";
import { createWriteStream, existsSync, mkdirSync, readFileSync, renameSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { admittedError } from "../infra/admit.ts";
import { fieldMap, overlap, readInstances } from "../infra/instances.ts";
import { digestOf, readArtifact, writeArtifact } from "../infra/records.ts";
import {
	checkpointDir,
	checkpointsOf,
	correctionsOf,
	datasetInstances,
	digestFiles,
	flatYaml,
	lerobotDataset,
	PINS,
	planOf,
	readTrained,
	selectCheckpoint,
	servedDir,
	settingsOf,
	TRAIN_STAGES,
	trainedRecord,
	validationAt,
	validationHistory,
	weightFiles,
} from "../infra/train.ts";

const say = (text) => console.error(`train: ${text}`);
const number = (flag, v) => {
	if (v === undefined) return undefined;
	const n = Number(v);
	if (!String(v).trim() || !Number.isFinite(n)) throw new Error(`--${flag} ${v} is not a number`);
	return n;
};
const quote = (a) => (/^[A-Za-z0-9_./:=@%+,-]+$/.test(a) ? a : `'${a.replace(/'/g, `'\\''`)}'`);
const git = (dir, ...args) => {
	const r = spawnSync("git", ["-c", "core.fsmonitor=false", "-C", dir, ...args], { encoding: "utf8" });
	return r.status === 0 ? r.stdout.trim() : null;
};

/** What an interpreter holds of a module: its version, where it lies, and whether the modules it needs are there. */
const PROBE = `import json, sys
from importlib import metadata, util
module, *needs = sys.argv[1:]
spec = util.find_spec(module)
try:
    version = metadata.version(module)
except metadata.PackageNotFoundError:
    version = None
print(json.dumps({"found": spec is not None, "file": getattr(spec, "origin", None), "version": version,
                  "missing": [n for n in needs if util.find_spec(n) is None]}))`;
function probe(python, module, needs) {
	const r = spawnSync(python, ["-I", "-c", PROBE, module, ...needs], { encoding: "utf8" });
	if (r.error || r.status !== 0) throw new Error(`${python} did not start: ${(r.error?.message ?? r.stderr).trim()}`);
	return JSON.parse(r.stdout.trim().split("\n").at(-1));
}

/** The program a stage runs on: refused when it is not installed, or not the one its options were read at. */
function programOf(stage, python, repo, unpinned) {
	const pin = PINS[stage];
	const wrong = (is) =>
		new Error(`${pin.program} is ${is}; its options were read at ${pin.version ?? pin.commit}: --unpinned runs it all the same`);
	if (pin.program === "RLinf") {
		const [module, need] = stage === "planner_rl" ? ["megatron", "hydra"] : ["hydra", "ray"];
		const p = probe(python, need, module === "megatron" ? [] : ["ray"]);
		if (!p.found || p.missing.length) throw new Error(`${python} has no ${p.found ? p.missing.join(", ") : need}: RLinf's own environment is needed`);
		const commit = git(repo, "rev-parse", "HEAD");
		const modified = commit === null ? null : git(repo, "status", "--porcelain", "--untracked-files=no") !== "";
		if (!unpinned && commit !== pin.commit) throw wrong(commit === null ? "no git checkout" : `at ${commit}`);
		if (!unpinned && modified) throw wrong("modified");
		return { name: pin.program, version: null, commit, modified };
	}
	const [module, needs, install] =
		pin.program === "LeRobot"
			? ["lerobot", ["accelerate", "datasets"], "lerobot[training]==0.7.0"]
			: ["llamafactory", [], "finetuned/setup_llamafactory.sh"];
	const p = probe(python, module, needs);
	if (!p.found) throw new Error(`${python} has no ${module}: give the interpreter it is installed for (${install})`);
	if (p.missing.length) throw new Error(`${python} has ${module} without ${p.missing.join(", ")}: install ${install}`);
	// The commit only when the module's own file is tracked where it lies: a venv may stand inside another checkout.
	const at = p.file ? dirname(p.file) : null;
	const tracked = at !== null && git(at, "ls-files", "--error-unmatch", p.file) !== null;
	const commit = tracked ? git(at, "rev-parse", "HEAD") : null;
	const modified = tracked ? git(at, "status", "--porcelain", "--untracked-files=no") !== "" : null;
	if (!unpinned && pin.version && p.version !== pin.version) throw wrong(p.version ?? "of no known version");
	if (!unpinned && !pin.version && commit !== pin.commit) throw wrong(commit ? `at ${commit}` : `${p.version ?? "?"}, of no known commit`);
	return { name: pin.program, version: p.version, commit, modified };
}

function save(path, account) {
	writeFileSync(`${path}.tmp`, `${JSON.stringify(account, null, 2)}\n`);
	renameSync(`${path}.tmp`, path);
}
const alive = (pid) => {
	try {
		process.kill(pid, 0);
		return true;
	} catch (e) {
		return e.code === "EPERM";
	}
};

/** Runs the plan with its output in the log and on stderr; a signal to this script goes to the trainer's whole group. */
function run(plan, log, started) {
	return new Promise((done) => {
		const out = createWriteStream(log, { flags: "a" });
		const child = spawn(plan.argv[0], plan.argv.slice(1), {
			cwd: plan.cwd,
			env: { ...process.env, ...plan.env },
			stdio: ["ignore", "pipe", "pipe"],
			detached: true,
		});
		const signals = ["SIGINT", "SIGTERM", "SIGHUP"];
		let told = null;
		const pass = (signal) => {
			told = signal;
			try {
				process.kill(-child.pid, signal);
			} catch {}
		};
		for (const s of signals) process.on(s, pass);
		const end = (result) => {
			for (const s of signals) process.off(s, pass);
			out.end(() => done(result));
		};
		if (child.pid) started(child.pid);
		for (const stream of [child.stdout, child.stderr])
			stream?.on("data", (b) => {
				out.write(b);
				process.stderr.write(b);
			});
		child.on("error", (e) => end({ code: null, signal: null, error: e.message }));
		child.on("close", (code, signal) => child.pid && end({ code, signal: signal ?? told, error: null }));
	});
}

const OPTIONS = {
	backend: { type: "string" },
	stage: { type: "string" },
	name: { type: "string" },
	out: { type: "string" },
	output: { type: "string" },
	python: { type: "string" },
	repo: { type: "string" },
	path: { type: "string", multiple: true },
	unpinned: { type: "boolean" },
	data: { type: "string" },
	dataset: { type: "string" },
	"dataset-name": { type: "string" },
	"eval-dataset": { type: "string" },
	config: { type: "string" },
	policy: { type: "string" },
	init: { type: "string" },
	parent: { type: "string" },
	steps: { type: "string" },
	"save-every": { type: "string" },
	seed: { type: "string" },
	"validation-split": { type: "string" },
	"validate-every": { type: "string" },
	set: { type: "string", multiple: true },
	select: { type: "string" },
	instances: { type: "string" },
	"instance-fields": { type: "string" },
	"held-out": { type: "string", multiple: true },
	runs: { type: "string", multiple: true },
	resume: { type: "boolean" },
	"dry-run": { type: "boolean" },
	store: { type: "string" },
	dir: { type: "string" },
};
const PYTHONS = {
	lerobot: "PI_EMBODIED_LEROBOT_PYTHON",
	llamafactory: "PI_EMBODIED_TRAIN_LLAMAFACTORY_PYTHON",
	rlinf: "PI_EMBODIED_TRAIN_RLINF_PYTHON",
};
const local = (p) => (p !== undefined && existsSync(p) ? resolve(p) : p);

async function main() {
	const { values: o, positionals } = parseArgs({ allowPositionals: true, options: OPTIONS });
	const store = o.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim() || undefined;
	const command = positionals[0] ?? "train";
	if (command === "verify") {
		if (positionals.length !== 2 || !store) throw new Error("verify takes a checkpoint record's id and a --store");
		const a = readTrained(store, positionals[1]);
		if (!a) throw new Error(`${positionals[1]} is no record of the training front`);
		console.log(checkpointDir(a, o.dir));
		return;
	}
	if (!["train", "record"].includes(command) || positionals.length > 1)
		throw new Error(`the commands are record and verify (none: train), not ${positionals.join(" ")}`);
	const recording = command === "record";
	if (!o.backend || !Object.hasOwn(TRAIN_STAGES, o.backend))
		throw new Error(`--backend is one of ${Object.keys(TRAIN_STAGES).join(", ")}`);
	const stage = o.stage ?? (TRAIN_STAGES[o.backend].length === 1 ? TRAIN_STAGES[o.backend][0] : undefined);
	if (!stage || !TRAIN_STAGES[o.backend].includes(stage))
		throw new Error(`--stage of ${o.backend} is one of ${TRAIN_STAGES[o.backend].join(", ")}`);
	if (!o.name) throw new Error("--name <name> is needed");
	if (recording ? !o.output : !o.out) throw new Error(recording ? "record needs --output <the trainer's directory>" : "--out <dir> is needed");
	if ((o.dataset || o.parent) && !store) throw new Error("--dataset and --parent are records: name their --store");

	// The records it comes from.
	let dataset;
	if (o.dataset) {
		dataset = existsSync(o.dataset) ? JSON.parse(readFileSync(o.dataset, "utf8")) : readArtifact(store, o.dataset);
		const bad = admittedError(dataset);
		if (bad) throw new Error(`--dataset ${o.dataset}: ${bad}`);
	}
	const parent = o.parent ? readTrained(store, o.parent) : undefined;
	if (parent === null) throw new Error(`--parent ${o.parent} is no record of the training front`);
	if (parent && o.policy) throw new Error("--policy trains from scratch: a --parent would claim weights it did not start from");
	let init = local(o.init);
	if (parent && !recording) {
		// Its files are checked whether they are loaded as they are or were converted into --init's.
		const dir = checkpointDir(parent);
		if (!init && o.backend === "rlinf")
			throw new Error("RLinf's own checkpoint is not what its next training starts from: convert it and name it with --init");
		init ??= dir;
	}

	// The instances it is trained on, and those it must not hold.
	const fields = o["instance-fields"] ? fieldMap(o["instance-fields"]) : undefined;
	if (fields && !o.instances) throw new Error("--instance-fields needs --instances");
	let instances = dataset ? datasetInstances(dataset.body) : null;
	if (o.instances) {
		if (instances) throw new Error("the dataset record names its task instances already: --instances would replace them");
		instances = readInstances(o.instances, fields);
	}
	for (const held of o["held-out"] ?? []) {
		if (!instances)
			throw new Error(`--held-out ${held}: nothing names the task instances of the training data (admit.mjs --with-tasks, or --instances)`);
		const list = readInstances(held);
		const hit = overlap(instances, list.map((instance, i) => ({ id: String(i), instance })));
		if (hit.same.length)
			throw new Error(`the training data holds ${hit.same.length} of the ${list.length} instances of ${held}, e.g. ${JSON.stringify(list[Number(hit.same[0])])}`);
		if (hit.unknown.length)
			throw new Error(`${hit.unknown.length} of the ${list.length} instances of ${held} cannot be compared with the training data, e.g. ${JSON.stringify(list[Number(hit.unknown[0])])}`);
	}

	const data = local(o.data);
	if (data !== undefined && !existsSync(data)) throw new Error(`--data ${data}: no such directory`);
	const python = o.python?.trim() || process.env[PYTHONS[o.backend]]?.trim();
	if (!python && !recording && !o["dry-run"])
		throw new Error(`${o.backend} runs in its own environment: name its interpreter with --python or ${PYTHONS[o.backend]}`);
	const repo = o.backend === "rlinf" ? local(o.repo?.trim() || process.env.PI_EMBODIED_TRAIN_RLINF_REPO?.trim()) : o.repo;
	const out = recording ? undefined : resolve(o.out);
	const request = {
		backend: o.backend,
		stage,
		name: o.name,
		python: python?.includes("/") ? resolve(python) : (python ?? "<python>"),
		out,
		repo,
		data,
		dataset: o["dataset-name"],
		evalDataset: o["eval-dataset"],
		config: o.backend === "rlinf" || o.config === undefined ? o.config : readFileSync(o.config, "utf8"),
		policy: o.policy,
		init,
		steps: number("steps", o.steps),
		saveEvery: number("save-every", o["save-every"]),
		validationSplit: number("validation-split", o["validation-split"]),
		validateEvery: number("validate-every", o["validate-every"]),
		seed: number("seed", o.seed),
		settings: settingsOf(o.set ?? []),
		path: (o.path ?? []).map((p) => resolve(p)),
	};

	const hashData = () => (data ? digestOf(digestFiles(data)) : null);
	/** The checkpoint of a finished run as a record, stored when there is a store. */
	const record = ({ plan, checkpoints, log, program, run: ran, data_sha256 }) => {
		const found = checkpointsOf(stage, checkpoints);
		const last = found.at(-1);
		const history = validationHistory(stage, { log, checkpoint: last?.dir });
		const pick = selectCheckpoint(found, o.select ?? "last", history);
		const ds = data && existsSync(join(data, "meta/info.json")) ? lerobotDataset(data) : null;
		const kept = dataset?.body.totals.kept;
		if (ds?.episodes != null && kept !== undefined && ds.episodes > kept)
			throw new Error(`${data} holds ${ds.episodes} episodes and its dataset record keeps ${kept}: it is not the record's data`);
		const runs = o.runs?.map((p) => resolve(p)) ?? (ds?.flywheel?.source === "gumi" ? ds.flywheel.source_runs : undefined);
		const corrections = Array.isArray(runs) ? correctionsOf(runs) : null;
		if (Array.isArray(runs) && !corrections) say("not every GUMI run behind the data is there: its corrections are not counted");
		const dir = servedDir(stage, pick.dir);
		const model = init ?? plan.init ?? `config:${o.config}`;
		const artifact = trainedRecord(
			{
				stage,
				backend: o.backend,
				program,
				name: o.name,
				recipe: {
					config: plan.config,
					settings: plan.settings,
					seed: request.seed ?? null,
					init: {
						// A directory by its last names, not where this machine keeps it; its digest says what it is.
						model: existsSync(model) ? model.split("/").slice(-2).join("/") : model,
						sha256: existsSync(model) ? digestOf(weightFiles(model)) : null,
					},
				},
				data: {
					sha256: data_sha256,
					format: ds ? `lerobot-${ds.version}` : data && existsSync(join(data, "dataset_info.json")) ? "llamafactory" : null,
					episodes: ds?.episodes ?? null,
					instances,
					corrections,
				},
				step: pick.step,
				files: weightFiles(dir),
				validation: validationAt(pick.step, history, plan.validates, data_sha256),
			},
			{ parents: [dataset?.id, parent?.id].filter(Boolean), run: ran, dir, argv: plan.argv.length ? plan.argv : null },
		);
		if (!store) return artifact;
		if (dataset) writeArtifact(store, dataset);
		const { record: stored, existed } = writeArtifact(store, artifact);
		say(`${existed ? "already stored" : "stored"} ${stored.id} (step ${pick.step}) in ${store}`);
		return stored;
	};

	if (recording) {
		if (!instances) say("nothing names the task instances of the data: an evaluation of this checkpoint cannot be compared with them");
		// The settings are what its configuration says; how it was started is not known here.
		if (o.backend !== "llamafactory" || !o.config) throw new Error("record reads a LLaMA-Factory run: --backend llamafactory --config <its yaml>");
		const all = flatYaml(request.config);
		const paths = /^(dataset_dir|output_dir|media_dir|model_name_or_path|adapter_name_or_path|resume_from_checkpoint)$/;
		const settings = Object.fromEntries(Object.entries(all).filter(([k, v]) => !paths.test(k) && !/^"?[/~]/.test(v)));
		settingsOf(Object.entries(settings).map(([k, v]) => `${k}=${v}`));
		const val = all.val_size && Number(all.val_size) > 0 ? all.val_size : null;
		const plan = {
			argv: [],
			settings,
			config: { name: "yaml", sha256: digestOf(settings) },
			init: all.model_name_or_path ?? null,
			validates: val
				? { data: { split: "rows by seed", share: Number(val), seed: all.seed ?? null }, of: `llamafactory/${all.template ?? "sft"}` }
				: null,
		};
		const program = python
			? programOf(stage, python, repo, true)
			: { name: PINS[stage].program, version: null, commit: null, modified: null };
		const at = resolve(o.output);
		console.log(JSON.stringify(record({ plan, checkpoints: at, program, run: at, data_sha256: hashData() }), null, 2));
		return;
	}

	const account = join(out, "train.json");
	const log = join(out, "train.log");
	let plan = planOf(request);
	const key = digestOf({ argv: plan.argv, env: plan.env, files: plan.files, parent: o.parent ?? null });
	const asked = digestOf({ select: o.select ?? "last", instances, dataset: dataset?.id ?? null, runs: o.runs ?? null });
	if (o["dry-run"]) {
		const shell = [...Object.entries(plan.env).map(([k, v]) => `${k}=${quote(v)}`), ...plan.argv.map(quote)].join(" ");
		console.log(JSON.stringify({ command: `cd ${quote(plan.cwd)} && env ${shell}`, ...plan, account, log }, null, 2));
		return;
	}
	const before = existsSync(account) ? JSON.parse(readFileSync(account, "utf8")) : undefined;
	if (before && before.key !== key) throw new Error(`${out} holds another run: take another --out`);
	if (before?.status === "done" && before.asked === asked) {
		say(`${out} is a finished run`);
		console.log(JSON.stringify(before.record, null, 2));
		return;
	}
	const finish = (state) => {
		state.record = record({ plan: { ...plan, argv: state.command }, checkpoints: plan.checkpoints, log, program: state.program, run: out, data_sha256: state.data_sha256 });
		save(account, Object.assign(state, { status: "done", asked }));
		console.log(JSON.stringify(state.record, null, 2));
	};
	// Trained already, and its record was refused (a --select that names no checkpoint) or is asked for otherwise.
	if (before?.status === "trained" || before?.status === "done") return finish(before);
	if (before?.pid && alive(before.pid)) throw new Error(`${out}: process ${before.pid} still trains there`);
	if (before && !o.resume) throw new Error(`${out} holds a run that did not finish: --resume goes on with it`);
	const program = programOf(stage, request.python, repo, o.unpinned);
	// Before the start: what it is trained on, whatever becomes of the directory meanwhile.
	const data_sha256 = hashData();
	if (before && before.data_sha256 !== data_sha256) throw new Error(`${data} changed since the run started: take another --out`);
	if (before) {
		const last = checkpointsOf(stage, plan.checkpoints).at(-1);
		if (last) plan = planOf({ ...request, resume: last });
		else if (existsSync(join(out, "output"))) {
			let n = 1;
			while (existsSync(join(out, `output.unfinished-${n}`))) n++;
			renameSync(join(out, "output"), join(out, `output.unfinished-${n}`));
		}
		say(last ? `goes on from step ${last.step}` : "no checkpoint to go on from: starts again");
	} else if (existsSync(join(out, "output"))) throw new Error(`${out}/output is there without a train.json: take another --out`);
	mkdirSync(out, { recursive: true });
	for (const f of plan.files) writeFileSync(f.path, f.text);
	for (const n of plan.notes) say(n);
	const state = {
		key,
		status: "running",
		pid: null,
		stage,
		program,
		data_sha256,
		command: plan.argv,
		env: plan.env,
		cwd: plan.cwd,
		started: new Date().toISOString(),
		resumed_from: before ? [...(before.resumed_from ?? []), before.started] : [],
		ended: null,
		exit: null,
		record: null,
		asked: null,
	};
	save(account, state);
	const ended = await run(plan, log, (pid) => save(account, Object.assign(state, { pid })));
	Object.assign(state, { ended: new Date().toISOString(), exit: ended.code, signal: ended.signal, pid: null });
	// A trainer told to stop may leave with 0: it did not finish.
	if (ended.code !== 0 || ended.signal) {
		save(account, Object.assign(state, { status: "failed" }));
		throw new Error(`the training ${ended.error ? `did not start: ${ended.error}` : `ended with ${ended.signal ?? `exit ${ended.code}`}`} (${log})`);
	}
	save(account, Object.assign(state, { status: "trained" }));
	finish(state);
}

try {
	await main();
} catch (e) {
	console.error(`train: ${e instanceof Error ? e.message : e}`);
	process.exitCode = 1;
}
