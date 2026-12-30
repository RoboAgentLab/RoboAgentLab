import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import {
	chmodSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	symlinkSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { type Dataset, datasetError, datasetRecord } from "../src/infra/admit.ts";
import { compare, fieldMap, type Instance, overlap, readInstances } from "../src/infra/instances.ts";
import { type Artifact, writeArtifact } from "../src/infra/records.ts";
import {
	checkpointsOf,
	correctionsOf,
	digestFiles,
	flatYaml,
	PINS,
	planOf,
	type Request,
	selectCheckpoint,
	settingsOf,
	type Trained,
	trainedError,
	trainedOn,
	trainedRecord,
	validationHistory,
	weightFiles,
} from "../src/infra/train.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/train.mjs", import.meta.url));
const tmp = () => mkdtempSync(join(tmpdir(), "train-"));
function put(path: string, text: string | object) {
	mkdirSync(dirname(path), { recursive: true });
	writeFileSync(path, typeof text === "string" ? text : JSON.stringify(text));
	return path;
}

/** A LeRobot dataset's files as far as the front reads them. */
function lerobotData(version = "v3.0", manifest?: object) {
	const dir = tmp();
	put(join(dir, "meta/info.json"), { codebase_version: version, total_episodes: 2 });
	put(join(dir, "data/chunk-000/file-000.parquet"), "frames");
	if (manifest) put(join(dir, "meta/flywheel.json"), manifest);
	return dir;
}

/**
 * An interpreter of the test's own: a script that answers the version probe (`-I -c`), and stands in for the trainer
 * else. It writes what LeRobot 0.7.0 or LLaMA-Factory write, its arguments to argv.json.
 */
function fakePython(o: { version?: string; found?: boolean; missing?: string[]; body?: string } = {}) {
	const dir = tmp();
	const probe = { found: o.found ?? true, file: null, version: o.version ?? "0.7.0", missing: o.missing ?? [] };
	const path = put(
		join(dir, "python"),
		`#!${process.execPath}
const { mkdirSync, writeFileSync, readFileSync, appendFileSync, existsSync } = require("node:fs");
const { join } = require("node:path");
const argv = process.argv.slice(2);
if (argv[0] === "-I") { console.log(${JSON.stringify(JSON.stringify(probe))}); process.exit(0); }
appendFileSync(join(${JSON.stringify(dir)}, "runs.jsonl"), JSON.stringify({ argv, cwd: process.cwd(), env: { PYTHONPATH: process.env.PYTHONPATH } }) + "\\n");
const flag = (n) => argv.find((a) => a.startsWith("--" + n + "="))?.slice(n.length + 3);
const put = (p, t) => { mkdirSync(join(p, ".."), { recursive: true }); writeFileSync(p, t); };
const lerobot = (output, step, text = "weights") => {
	const at = join(output, "checkpoints", String(step).padStart(6, "0"));
	put(join(at, "pretrained_model/config.json"), JSON.stringify({ type: "act" }));
	put(join(at, "pretrained_model/train_config.json"), JSON.stringify({ output_dir: output }));
	put(join(at, "pretrained_model/model.safetensors"), text + step);
	put(join(at, "training_state/step.json"), "{}");
};
${
	o.body ??
	`const out = flag("output_dir");
for (const step of [100, 200, 300]) { lerobot(out, step); console.error("INFO 2026 step " + step + ": eval_loss=" + { 100: "0.5000", 200: "0.2000", 300: "0.3000" }[step]); }`
}
`,
	);
	chmodSync(path, 0o755);
	const runs = () =>
		existsSync(join(dir, "runs.jsonl"))
			? readFileSync(join(dir, "runs.jsonl"), "utf8")
					.trim()
					.split("\n")
					.map((l) => JSON.parse(l))
			: [];
	return { path, runs, dir };
}
const env = (over: Record<string, string> = {}) => {
	const e: NodeJS.ProcessEnv = { ...process.env, ...over };
	for (const k of ["PI_EMBODIED_DIRS_RECORDS", "PI_EMBODIED_LEROBOT_PYTHON"]) if (!over[k]) delete e[k];
	return e;
};
const cli = (args: string[], over: Record<string, string> = {}) =>
	spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", SCRIPT, ...args], {
		encoding: "utf8",
		env: env(over),
	});

const request = (over: Partial<Request> = {}): Request => ({
	backend: "lerobot",
	stage: "policy_sft",
	name: "act-1",
	python: "/venv/bin/python",
	out: "/runs/a",
	settings: [],
	path: [],
	...over,
});

/** An admission of `n` episodes, each with a task instance unless `tasks` is false. */
function dataset(instances: (Instance | null)[], tasks = true): Artifact<Dataset> {
	return datasetRecord({
		source: "trajectories",
		stages: [{ stage: "outcome", provider: "environment_success", params: {} }],
		episodes: instances.map((task, i) => ({
			id: `e${i}`,
			digest: null,
			decision: "kept" as const,
			stage: null,
			provider: null,
			reason: null,
			detail: null,
			...(tasks ? { task } : {}),
		})),
		totals: { episodes: instances.length, kept: instances.length, excluded: {} },
	});
}
const seed = (n: number): Instance => ({ robot: "libero", suite: "libero_10", task: "3", seed: String(n) });

test("two instances are the same, others, or cannot be told apart", () => {
	assert.equal(compare(seed(1), seed(1)), "same");
	assert.equal(compare({ ...seed(1), task: 3 }, seed(1)), "same", '3 and "3" are one value');
	assert.equal(compare(seed(1), seed(2)), "other");
	assert.equal(compare({ suite: "libero_10" }, seed(2)), "same", "an instance without a seed holds every seed");
	assert.equal(compare(seed(1), { robot: "libero", suite: "libero_10" }), "unknown");
	assert.equal(compare(seed(1), { env: "x" }), "unknown", "no field in common is no answer");
	assert.deepEqual(
		overlap(
			[seed(1), seed(2)],
			[{ id: "a", instance: seed(2) }, { id: "b", instance: seed(9) }, { id: "c", instance: null }, { id: "d" }],
		),
		{ same: ["a"], unknown: ["c", "d"] },
	);
});

test("instances are read from a list, from RLinf's task rows and from an eval dir's sessions", () => {
	const dir = tmp();
	const list = put(join(dir, "a.json"), [seed(2), seed(1), seed(2)]);
	assert.equal(readInstances(list).length, 2, "each once");
	const answer = { environment: "libero", suite: "libero_10", task: 3, seed: 7, init_state_id: 7 };
	const rows = put(join(dir, "train.jsonl"), `${JSON.stringify({ prompt: "p", answer: JSON.stringify(answer) })}\n`);
	assert.deepEqual(readInstances(rows, fieldMap("robot=environment,suite=suite,task=task,seed=init_state_id")), [
		{ robot: "libero", suite: "libero_10", task: 3, seed: 7 },
	]);
	assert.throws(() => readInstances(rows, fieldMap("seed=start")), /row 0 has no field start/);
	const id = "0198c0de-0000-7000-8000-000000000000";
	put(
		join(dir, "eval/t0/2026-12-31T00-00-00-000Z_".concat(id, ".jsonl")),
		[
			{ type: "session", id },
			{ type: "custom", customType: "robot_task", data: seed(5) },
		]
			.map((e) => JSON.stringify(e))
			.join("\n"),
	);
	assert.deepEqual(readInstances(join(dir, "eval")), [seed(5)]);
	assert.throws(() => readInstances(put(join(dir, "b.json"), [])), /not a list of task instances/);
	assert.throws(() => readInstances(put(join(dir, "c.json"), [{ seed: { a: 1 } }])), /is no text, number or flag/);
	mkdirSync(join(dir, "none"));
	assert.throws(() => readInstances(join(dir, "none")), /no session below it names a task/);
});

test("a dataset record may hold the kept episodes' tasks, and one with a wrong task is refused", () => {
	const d = dataset([seed(1)]).body;
	assert.equal(datasetError(d), undefined);
	assert.match(String(datasetError({ ...d, episodes: [{ ...d.episodes[0], task: [] }] })), /task is not an object/);
});

test("LeRobot's command names the data, uploads nothing and holds out episodes when asked", () => {
	const data = lerobotData("v3.0", { repo_id: "pi/libero-1" });
	const p = planOf(
		request({
			data,
			policy: "act",
			steps: 300,
			saveEvery: 100,
			seed: 7,
			validationSplit: 0.1,
			settings: [["batch_size", "4"]],
		}),
		{},
	);
	assert.deepEqual(p.argv, [
		"/venv/bin/python",
		"-m",
		"lerobot.scripts.lerobot_train",
		"--dataset.repo_id=pi/libero-1",
		`--dataset.root=${data}`,
		"--policy.type=act",
		"--policy.push_to_hub=false",
		"--output_dir=/runs/a/output",
		"--job_name=act-1",
		"--steps=300",
		"--save_freq=100",
		"--seed=7",
		"--dataset.eval_split=0.1",
		"--eval_steps=100",
		"--batch_size=4",
	]);
	assert.equal(p.validates?.of, "lerobot/act");
	assert.ok(!JSON.stringify(p.settings).includes(data), "the settings in the record hold no path of the run");
	const resumed = planOf(
		request({
			data,
			policy: "act",
			resume: { step: 100, dir: "/runs/a/output/checkpoints/000100/pretrained_model" },
		}),
		{},
	);
	assert.ok(resumed.argv.includes("--resume=true"));
	assert.ok(
		resumed.argv.includes("--config_path=/runs/a/output/checkpoints/000100/pretrained_model/train_config.json"),
	);
	const init = tmp();
	put(join(init, "config.json"), { type: "diffusion" });
	const tuned = planOf(request({ data, init, validationSplit: 0.1, saveEvery: 5 }), {});
	assert.ok(tuned.argv.includes(`--policy.path=${init}`));
	assert.equal(tuned.validates?.of, "lerobot/diffusion", "a policy trained on is validated as its type is");
});

test("LeRobot's plan refuses uploads, remote jobs, plugins, its own flags and another dataset format", () => {
	const data = lerobotData();
	const set =
		(...s: string[]) =>
		() =>
			planOf(request({ data, policy: "act", settings: settingsOf(s) }), {});
	assert.throws(set("policy.push_to_hub=true"), /uploads nothing/);
	assert.throws(set("policy.repo_id=a/b"), /uploads nothing/);
	assert.throws(set("save_checkpoint_to_hub=true"), /uploads nothing/);
	assert.throws(set("trackio.space_id=a/b"), /uploads nothing/);
	assert.throws(set("job.target=a10g"), /runs on this machine/);
	assert.throws(set("policy.discover_packages_path=evil"), /imports a package/);
	assert.throws(set("output_dir=/x"), /set by the options/);
	assert.throws(set("batch_size=1", "batch_size=2"), /given twice/);
	assert.throws(() => settingsOf(["trackio.api_key=x"]), /a secret does not belong/);
	assert.throws(() => settingsOf(["policy.note=hf_abcdefghijkl"]), /a secret does not belong/);
	assert.throws(() => settingsOf(["--x=1"]), /takes key=value/);
	assert.doesNotThrow(set("max_tokens=5", "tokenizer_name=x"));
	assert.throws(
		() => planOf(request({ data: lerobotData("v2.1"), policy: "act" }), {}),
		/is LeRobot v2.1.*reads v3.0/,
	);
	assert.throws(() => planOf(request({ data }), {}), /one of --policy/);
	assert.throws(() => planOf(request({ data, policy: "act", init: "x" }), {}), /one of --policy/);
	assert.throws(() => planOf(request({ data, policy: "act", validationSplit: 0.1 }), {}), /--validate-every/);
	assert.throws(() => planOf(request({ data, policy: "act", repo: "/x" }), {}), /lerobot takes no --repo/);
});

function sftData(info: object = { sessions: { file_name: "sessions.json" } }) {
	const dir = tmp();
	put(join(dir, "dataset_info.json"), info);
	put(join(dir, "sessions.json"), "[]");
	put(join(dir, "held.json"), "[1]");
	return dir;
}
const YAML =
	"### model\nmodel_name_or_path: Qwen/Qwen3.5-2B    # local\ntemplate: qwen3_5_nothink\nreport_to: wandb\nlora_rank: 64\nval_size: 0.1\n";

test("LLaMA-Factory gets a flat yaml with the run's own directories and no reporting", () => {
	const data = sftData({ sessions: { file_name: "sessions.json" }, held: { file_name: "held.json" } });
	const r = request({
		backend: "llamafactory",
		stage: "planner_sft",
		name: "sft",
		data,
		dataset: "sessions",
		config: YAML,
	});
	const p = planOf(
		{ ...r, steps: 30, saveEvery: 10, seed: 3, evalDataset: "held", settings: [["learning_rate", "1.0e-5"]] },
		{},
	);
	assert.deepEqual(p.argv, ["/venv/bin/python", "-m", "llamafactory.cli", "train", "/runs/a/sft.yaml"]);
	const y = flatYaml(p.files[0].text);
	assert.equal(y.dataset, "sessions");
	assert.equal(y.dataset_dir, JSON.stringify(data));
	assert.equal(y.output_dir, '"/runs/a/output"');
	assert.equal(y.report_to, "none");
	assert.equal(y.learning_rate, "1.0e-5");
	assert.equal(y.model_name_or_path, "Qwen/Qwen3.5-2B");
	assert.deepEqual([y.eval_dataset, y.eval_strategy, y.eval_steps, y.val_size], ["held", "steps", "10", undefined]);
	assert.equal(p.init, "Qwen/Qwen3.5-2B");
	assert.ok(!Object.values(p.settings).some((v) => v.includes("/runs/a")));
	assert.equal(
		flatYaml(planOf(r, {}).files[0].text).val_size,
		undefined,
		"the config's own validation is not taken over unseen",
	);
	const adapter = tmp();
	put(join(adapter, "adapter_config.json"), "{}");
	const on = flatYaml(planOf({ ...r, init: adapter }, {}).files[0].text);
	assert.equal(on.adapter_name_or_path, JSON.stringify(adapter));
	assert.equal(on.model_name_or_path, "Qwen/Qwen3.5-2B");
});

test("LLaMA-Factory's plan refuses remote datasets, scripts, nested yaml and a path it would split", () => {
	const r = (over: Partial<Request>) => () =>
		planOf(
			request({
				backend: "llamafactory",
				stage: "planner_sft",
				name: "sft",
				data: sftData(),
				config: YAML,
				...over,
			}),
			{},
		);
	assert.throws(r({ data: sftData({ a: { script_url: "x" } }) }), /script_url, not a local file/);
	assert.throws(r({ data: sftData({ a: { hf_hub_url: "x" } }) }), /hf_hub_url, not a local file/);
	assert.throws(r({ data: sftData({ a: { file_name: "gone.json" } }) }), /is not there/);
	assert.throws(
		r({ data: sftData({ a: { file_name: "held.json" }, b: { file_name: "held.json" } }) }),
		/holds 2 datasets/,
	);
	assert.throws(r({ config: "a:\n  - b\n" }), /line 1 is no/);
	assert.throws(r({ config: `${YAML}hub_token: abc\n` }), /holds a secret \(hub_token\)/);
	assert.throws(r({ out: "/runs/a b" }), /path with a space/);
	assert.throws(r({ settings: [["push_to_hub", "true"]] }), /uploads nothing/);
	assert.throws(r({ evalDataset: "sessions", saveEvery: 1 }), /is the training data/);
	assert.throws(r({ config: undefined }), /needs --config/);
});

function rlinf() {
	const repo = tmp();
	for (const [dir, config] of [
		["examples/agent/rpent/config", "planner"],
		["examples/sft/config", "libero_sft_openpi_pi05"],
		["examples/embodiment/config", "libero_spatial_ppo_openpi_pi05"],
	])
		put(join(repo, dir, `${config}.yaml`), "runner: {}\n");
	return repo;
}

test("RLinf's three stages get their script, config, overrides and environment", () => {
	const repo = rlinf();
	const at = { backend: "rlinf" as const, repo, name: "r1", steps: 20, saveEvery: 10, seed: 5 };
	const rl = planOf(
		request({ ...at, stage: "planner_rl", config: "planner", path: ["/x/RPent", "/x/Megatron-LM"], init: "/m/Qwen" }),
		{ RPENT_ROOT: "/x", PYTHONPATH: "/mine" },
	);
	assert.deepEqual(rl.argv, [
		"/venv/bin/python",
		join(repo, "examples/agent/rpent/train.py"),
		"--config-path",
		join(repo, "examples/agent/rpent/config"),
		"--config-name",
		"planner",
		"runner.output_dir=/runs/a/output",
		"runner.experiment_name=r1",
		"runner.save_interval=10",
		"runner.max_steps=20",
		"actor.seed=5",
		"data.seed=5",
	]);
	assert.equal(rl.env.PYTHONPATH, `${repo}:/x/RPent:/x/Megatron-LM:/mine`);
	assert.equal(rl.env.RPENT_PYTHONPATH, `${repo}:/x/RPent:/x/Megatron-LM`);
	assert.equal(rl.env.RPENT_MODEL_PATH, "/m/Qwen");
	assert.equal(rl.checkpoints, "/runs/a/output/r1/checkpoints");

	const data = lerobotData("v2.1");
	const sft = planOf(
		request({ ...at, stage: "vla_sft", config: "libero_sft_openpi_pi05", data, init: "/m/pi 05" }),
		{},
	);
	assert.deepEqual(sft.argv.slice(6, 10), [
		`data.train_data_paths=${data}`,
		"runner.logger.log_path=/runs/a/output",
		"runner.logger.experiment_name=r1",
		"actor.model.model_path='/m/pi 05'",
	]);
	assert.equal(sft.env.EMBODIED_PATH, join(repo, "examples/sft"));

	const vla = planOf(
		request({
			...at,
			stage: "vla_rl",
			config: "libero_spatial_ppo_openpi_pi05",
			init: "/m/pi05",
			settings: [["+algorithm.x", "[1,2]"]],
		}),
		{},
	);
	assert.equal(vla.argv.at(-1), "+algorithm.x=[1,2]");
	assert.ok(
		vla.argv.includes("++rollout.model.model_path=/m/pi05"),
		"the rollouts start from the recorded weights too",
	);
	assert.equal(vla.env.ROBOT_PLATFORM, "LIBERO");
	assert.equal(vla.settings["env.ROBOT_PLATFORM"], "LIBERO");
});

test("RLinf's plan refuses the flywheel's v3.0 data, a config it has not, and a run that saves nothing", () => {
	const repo = rlinf();
	const r =
		(over: Partial<Request>, e: Record<string, string> = {}) =>
		() =>
			planOf(
				request({
					backend: "rlinf",
					stage: "vla_sft",
					repo,
					config: "libero_sft_openpi_pi05",
					saveEvery: 1,
					init: "/m",
					...over,
				}),
				e,
			);
	assert.throws(r({ data: lerobotData("v3.0") }), /RLinf reads v2.0 and v2.1 alone/);
	assert.throws(r({ data: lerobotData("v2.1"), config: "gone" }), /has no config/);
	assert.throws(r({ data: lerobotData("v2.1"), config: "../x" }), /name of one of its configs/);
	assert.throws(r({ data: lerobotData("v2.1"), saveEvery: undefined }), /needs --save-every/);
	assert.throws(r({ data: lerobotData("v2.1"), init: undefined }), /needs --init/);
	assert.throws(r({ data: lerobotData("v2.1"), init: ["/m/$", "{oc.env:HOME}"].join("") }), /Hydra would not read/);
	assert.throws(r({ data: lerobotData("v2.1"), validationSplit: 0.1 }), /TensorBoard alone/);
	assert.throws(r({ stage: "planner_rl", config: "planner", path: ["/x"] }), /needs RPENT_ROOT/);
	assert.throws(r({ stage: "planner_rl", config: "planner" }, { RPENT_ROOT: "/x" }), /--path <RPent checkout>/);
	assert.throws(r({ stage: "policy_sft" }), /rlinf trains planner_rl, vla_sft, vla_rl/);
});

test("only complete checkpoints count, and the best is the lowest loss of a saved step", () => {
	const dir = tmp();
	const lora = (n: number, state = true) => {
		put(join(dir, `checkpoint-${n}/adapter_model.safetensors`), `w${n}`);
		if (state)
			put(join(dir, `checkpoint-${n}/trainer_state.json`), {
				log_history: [
					{ step: 10, eval_loss: 0.4 },
					{ step: 20, eval_loss: 0.6 },
					{ step: 20, loss: 1 },
				],
			});
	};
	lora(10);
	lora(20);
	lora(30, false);
	const found = checkpointsOf("planner_sft", dir);
	assert.deepEqual(
		found.map((f) => f.step),
		[10, 20],
	);
	const history = validationHistory("planner_sft", { checkpoint: found[1].dir });
	assert.deepEqual(history, [
		{ step: 10, value: 0.4 },
		{ step: 20, value: 0.6 },
	]);
	assert.equal(selectCheckpoint(found, "best", history).step, 10);
	assert.equal(selectCheckpoint(found, "last", history).step, 20);
	assert.equal(selectCheckpoint(found, "10", history).step, 10);
	assert.throws(() => selectCheckpoint(found, "30", history), /has checkpoints at 10, 20/);
	assert.throws(
		() => selectCheckpoint(found, "best", [{ step: 10, value: Number.NaN }]),
		/no saved step has a validation loss/,
	);
	assert.throws(() => selectCheckpoint([], "last", []), /left no complete checkpoint/);

	const rl = tmp();
	put(join(rl, "global_step_10/actor/x"), "a");
	put(join(rl, "global_step_10/data/data.pt"), "a");
	put(join(rl, "global_step_20/actor/x"), "a");
	assert.deepEqual(
		checkpointsOf("planner_rl", rl).map((f) => f.step),
		[10],
		"the data state is written last",
	);
	const le = tmp();
	put(join(le, "000100/pretrained_model/config.json"), "{}");
	put(join(le, "000100/pretrained_model/model.safetensors"), "w");
	assert.deepEqual(checkpointsOf("policy_sft", le), [], "without its training state it was cut off");
	put(join(le, "000100/training_state/x"), "{}");
	symlinkSync("000100", join(le, "last"));
	assert.deepEqual(
		checkpointsOf("policy_sft", le).map((f) => f.step),
		[100],
	);
});

test("a directory's digest follows links, stops at a loop, and leaves the trainer's own state out of the weights", () => {
	const dir = tmp();
	const other = tmp();
	put(join(other, "img.png"), "x");
	put(join(dir, "adapter_model.safetensors"), "w");
	put(join(dir, "optimizer.pt"), "o");
	symlinkSync(other, join(dir, "images"));
	assert.deepEqual(Object.keys(digestFiles(dir)).sort(), [
		"adapter_model.safetensors",
		"images/img.png",
		"optimizer.pt",
	]);
	assert.deepEqual(Object.keys(weightFiles(dir)).sort(), ["adapter_model.safetensors", "images/img.png"]);
	symlinkSync(dir, join(other, "back"));
	assert.throws(() => digestFiles(dir), /links to a directory it is in/);
});

test("an operator's corrections are counted from the runs, or not at all", () => {
	const root = tmp();
	const step = (o: object) => JSON.stringify(o);
	put(
		join(root, "a/actions.jsonl"),
		[step({ src: "agent" }), step({ src: "human", dagger: true }), step({ src: "human", dagger: true })].join("\n"),
	);
	put(join(root, "b/actions.jsonl"), step({ left: { src: "human" }, right: { src: "human" } }));
	assert.deepEqual(correctionsOf([root]), { episodes: 2, corrected: 1, steps: 4, human: 3, dagger: 2 });
	assert.equal(correctionsOf([root, join(root, "gone")]), null);
	assert.equal(correctionsOf([]), null);
});

const body = (over: Partial<Trained> = {}): Trained => ({
	stage: "policy_sft",
	backend: "lerobot",
	program: { name: "LeRobot", version: "0.7.0", commit: null, modified: null },
	name: "a",
	recipe: { config: null, settings: {}, seed: null, init: { model: "scratch:act", sha256: null } },
	data: { sha256: null, format: null, episodes: null, instances: [seed(1)], corrections: null },
	step: 1,
	files: { w: { sha256: "0".repeat(64), bytes: 1 } },
	validation: null,
	...over,
});

test("a checkpoint's body is checked, and its lineage holds what every checkpoint before it was trained on", () => {
	assert.equal(trainedError(body()), undefined);
	assert.match(String(trainedError(body({ files: {} }))), /files: none/);
	assert.match(String(trainedError(body({ stage: "planner_sft" }))), /lerobot has no stage/);
	assert.match(String(trainedError({ ...body(), backend: "constructor" })), /backend/);
	const store = tmp();
	const add = (b: Trained, parents: string[]) =>
		writeArtifact(store, trainedRecord(b, { parents, run: "r", dir: "d", argv: null })).record.id;
	const one = add(body(), []);
	const data = (instances: Instance[] | null) => ({ ...body().data, instances });
	const two = add(body({ step: 2, data: data([seed(2)]) }), [one]);
	assert.deepEqual(trainedOn(store, two), { instances: trainedOn(store, two).instances, unknown: null });
	assert.equal(trainedOn(store, two).instances.length, 2);
	const blind = add(body({ step: 3, data: data(null) }), []);
	const after = add(body({ step: 4 }), [blind]);
	assert.match(String(trainedOn(store, after).unknown), new RegExp(blind), "a gap in the lineage is told");
});

test("train.mjs trains, records the checkpoint under its dataset, and gives it again without training", () => {
	const [store, out, data] = [tmp(), join(tmp(), "run"), lerobotData()];
	const py = fakePython();
	const d = writeArtifact(store, dataset([seed(1), seed(2)])).record.id;
	const args = [
		"--backend",
		"lerobot",
		"--name",
		"act-1",
		"--out",
		out,
		"--python",
		py.path,
		"--data",
		data,
		"--dataset",
		d,
	];
	args.push("--policy", "act", "--steps", "300", "--save-every", "100", "--validation-split", "0.5", "--store", store);
	const r = cli([...args, "--select", "best"]);
	assert.equal(r.status, 0, r.stderr);
	const a = JSON.parse(r.stdout) as Artifact<Trained>;
	assert.deepEqual(a.parents, [d]);
	assert.equal(a.produced_by.pipeline, "infra/train");
	assert.equal(a.body.step, 200);
	assert.equal(a.body.validation?.value, 0.2);
	assert.equal(a.body.data.instances?.length, 2);
	assert.equal(a.body.data.episodes, 2);
	assert.ok(!JSON.stringify(a.body).includes(out), "the body names no directory of this machine");
	assert.equal(a.produced_by.params.dir, join(out, "output/checkpoints/000200/pretrained_model"));
	assert.equal(py.runs().length, 1);
	const account = JSON.parse(readFileSync(join(out, "train.json"), "utf8"));
	assert.equal(account.status, "done");
	assert.equal(account.exit, 0);

	assert.equal(JSON.parse(cli([...args, "--select", "best"]).stdout).id, a.id);
	const last = JSON.parse(cli(args).stdout) as Artifact<Trained>;
	assert.equal(last.body.step, 300, "another choice of checkpoint is another record");
	assert.equal(py.runs().length, 1, "and trains nothing");
	assert.match(cli([...args, "--seed", "4"]).stderr, /holds another run/);

	assert.equal(cli(["verify", a.id, "--store", store]).stdout.trim(), a.produced_by.params.dir);
	writeFileSync(join(a.produced_by.params.dir as string, "model.safetensors"), "changed");
	const changed = cli(["verify", a.id, "--store", store]);
	assert.equal(changed.status, 1);
	assert.match(changed.stderr, /are not the ones recorded/);
	const next = cli([
		...["--backend", "lerobot", "--name", "b", "--out", join(tmp(), "b"), "--python", py.path, "--data", data],
		...["--parent", a.id, "--store", store],
	]);
	assert.match(next.stderr, /are not the ones recorded/, "a parent whose files changed is not trained on");
	assert.equal(py.runs().length, 1);
});

test("a failed training leaves no record, and --resume goes on from its last checkpoint", () => {
	const [store, out, data] = [tmp(), join(tmp(), "run"), lerobotData()];
	const py = fakePython({
		body: `const from = flag("config_path");
if (!from) { lerobot(flag("output_dir"), 100); put(join(flag("output_dir"), "checkpoints/000200/pretrained_model/config.json"), "{}"); process.exit(7); }
lerobot(JSON.parse(readFileSync(from, "utf8")).output_dir, 300);`,
	});
	const args = [
		"--backend",
		"lerobot",
		"--name",
		"a",
		"--out",
		out,
		"--python",
		py.path,
		"--data",
		data,
		"--policy",
		"act",
		"--store",
		store,
	];
	const first = cli(args);
	assert.equal(first.status, 1);
	assert.match(first.stderr, /ended with exit 7/);
	assert.equal(first.stdout, "");
	assert.ok(!existsSync(join(store, "checkpoint")));
	assert.match(cli(args).stderr, /did not finish: --resume/);
	const again = cli([...args, "--resume"]);
	assert.equal(again.status, 0, again.stderr);
	assert.match(again.stderr, /goes on from step 100/);
	assert.equal(JSON.parse(again.stdout).body.step, 300);
	assert.ok(py.runs()[1].argv.some((a: string) => a.endsWith("000100/pretrained_model/train_config.json")));
});

test("a run cut off before its first checkpoint starts again, what it left is moved aside; changed data is refused", () => {
	const [out, data] = [join(tmp(), "run"), lerobotData()];
	const py = fakePython({
		body: `const at = flag("output_dir");
if (existsSync(at)) { console.error("output_dir exists"); process.exit(3); }
if (!existsSync(join(${"__dirname"}, "second"))) { put(join(__dirname, "second"), ""); put(join(at, "x"), ""); process.exit(1); }
lerobot(at, 5);`,
	});
	const args = [
		"--backend",
		"lerobot",
		"--name",
		"a",
		"--out",
		out,
		"--python",
		py.path,
		"--data",
		data,
		"--policy",
		"act",
		"--resume",
	];
	assert.equal(cli(args).status, 1);
	put(join(data, "data/more.parquet"), "x");
	assert.match(cli(args).stderr, /changed since the run started/);
	spawnSync("rm", [join(data, "data/more.parquet")]);
	const r = cli(args);
	assert.equal(r.status, 0, r.stderr);
	assert.ok(readdirSync(out).includes("output.unfinished-1"));
});

test("train.mjs refuses a missing or wrong trainer, and data that a held-out list names", () => {
	const [store, data] = [tmp(), lerobotData()];
	const base = (python?: string) => [
		...["--backend", "lerobot", "--name", "a", "--out", join(tmp(), "run"), "--data", data, "--policy", "act"],
		...(python ? ["--python", python] : []),
	];
	const refused = (args: string[], why: RegExp) => {
		const r = cli(args);
		assert.equal(r.status, 1);
		assert.match(r.stderr, why);
	};
	refused(base(), /PI_EMBODIED_LEROBOT_PYTHON/);
	refused(base("/nowhere/python"), /did not start/);
	refused(base(fakePython({ found: false }).path), /has no lerobot/);
	refused(base(fakePython({ missing: ["accelerate"] }).path), /without accelerate: install lerobot\[training\]/);
	const other = fakePython({ version: "0.6.0" });
	refused(base(other.path), /is 0.6.0; its options were read at 0.7.0/);
	assert.equal(other.runs().length, 0);
	const free = cli([...base(other.path), "--unpinned"]);
	assert.equal(JSON.parse(free.stdout).body.program.version, "0.6.0");

	const py = fakePython();
	const held = put(join(tmp(), "test.json"), [seed(2), seed(9)]);
	const with_ = (record: Artifact<Dataset>) => [
		"--dataset",
		writeArtifact(store, record).record.id,
		"--store",
		store,
		"--held-out",
		held,
	];
	refused([...base(py.path), ...with_(dataset([seed(1), seed(2)]))], /holds 1 of the 2 instances/);
	refused([...base(py.path), ...with_(dataset([seed(1)], false))], /nothing names the task instances/);
	refused([...base(py.path), ...with_(dataset([seed(1), null]))], /nothing names the task instances/);
	refused([...base(py.path), ...with_(dataset([{ env: "x" }]))], /cannot be compared/);
	assert.equal(py.runs().length, 0);
	assert.equal(cli([...base(py.path), ...with_(dataset([seed(1), seed(3)]))]).status, 0);
	refused(
		[...base(py.path), "--dataset", writeArtifact(store, dataset([seed(1)])).record.id, "--store", store],
		/holds 2 episodes and its dataset record keeps 1/,
	);
});

test("--dry-run prints the command and writes nothing; an RLinf checkout at another commit is refused", () => {
	const out = join(tmp(), "run");
	const r = cli([
		"--backend",
		"lerobot",
		"--name",
		"a",
		"--out",
		out,
		"--data",
		lerobotData(),
		"--policy",
		"act",
		"--dry-run",
	]);
	assert.equal(r.status, 0, r.stderr);
	assert.match(JSON.parse(r.stdout).command, /'<python>' -m lerobot\.scripts\.lerobot_train /);
	assert.ok(!existsSync(out));
	const repo = rlinf();
	const git = (...a: string[]) =>
		spawnSync("git", ["-C", repo, "-c", "user.name=t", "-c", "user.email=t@t", ...a], { encoding: "utf8" });
	git("init", "-q");
	git("add", ".");
	git("commit", "-qm", "x");
	const args = [
		"--backend",
		"rlinf",
		"--stage",
		"vla_sft",
		"--name",
		"v",
		"--out",
		out,
		"--repo",
		repo,
		"--config",
		"libero_sft_openpi_pi05",
	];
	args.push("--data", lerobotData("v2.1"), "--init", "/m", "--save-every", "5", "--python", fakePython().path);
	const wrong = cli(args);
	assert.equal(wrong.status, 1);
	assert.match(wrong.stderr, new RegExp(`RLinf is at [0-9a-f]{40}; its options were read at ${PINS.vla_sft.commit}`));
	assert.ok(!existsSync(out));
});

test("a signal reaches the trainer, and its run is a failed one", async () => {
	const out = join(tmp(), "run");
	const py = fakePython({
		body: `process.on("SIGTERM", () => { console.error("told to stop"); process.exit(0); }); console.error("training"); setInterval(() => {}, 1000);`,
	});
	const args = [
		"--backend",
		"lerobot",
		"--name",
		"a",
		"--out",
		out,
		"--data",
		lerobotData(),
		"--policy",
		"act",
		"--python",
		py.path,
	];
	const child = spawn(process.execPath, ["--experimental-strip-types", "--no-warnings", SCRIPT, ...args], {
		env: env(),
	});
	let err = "";
	await new Promise<void>((go) => {
		child.stderr.on("data", (b) => {
			err += b;
			if (err.includes("training")) go();
		});
	});
	child.kill("SIGTERM");
	const code = await new Promise((done) => child.on("close", done));
	assert.equal(code, 1);
	assert.match(err, /told to stop/);
	assert.equal(JSON.parse(readFileSync(join(out, "train.json"), "utf8")).status, "failed");
});

test("record reads a LLaMA-Factory run made elsewhere", () => {
	const [store, saves, rollouts] = [tmp(), tmp(), tmp()];
	const state = { log_history: [{ step: 10, eval_loss: 0.4 }] };
	put(join(saves, "checkpoint-10/adapter_model.safetensors"), "w");
	put(join(saves, "checkpoint-10/trainer_state.json"), state);
	put(join(rollouts, "task/rollout_000/actions.jsonl"), JSON.stringify({ src: "human", dagger: true }));
	const config = put(join(tmp(), "a.yaml"), YAML);
	const base = put(join(tmp(), "base/model.safetensors"), "base");
	const r = cli([
		...[
			"record",
			"--backend",
			"llamafactory",
			"--name",
			"a",
			"--output",
			saves,
			"--config",
			config,
			"--init",
			dirname(base),
		],
		...["--data", rollouts, "--runs", rollouts, "--store", store],
	]);
	assert.equal(r.status, 0, r.stderr);
	const a = JSON.parse(r.stdout) as Artifact<Trained>;
	assert.deepEqual(a.body.data.corrections, { episodes: 1, corrected: 1, steps: 1, human: 1, dagger: 1 });
	assert.equal(a.body.validation?.value, 0.4);
	assert.equal(a.body.recipe.settings.lora_rank, "64");
	assert.equal(a.body.program.commit, null, "without its interpreter nothing says which version ran");
	assert.match(r.stderr, /cannot be compared/);
});

test("finetuned/train.sh stores the adapter it trained when there is a store, and says nothing of it otherwise", () => {
	const sh = fileURLToPath(new URL("../../../services/pi_embodied_services/finetuned/train.sh", import.meta.url));
	const root = tmp();
	const harness = join(root, "harness");
	put(join(harness, "train/data_preparation/rollouts_to_alpaca.py"), "");
	put(join(harness, "train/data_preparation/register_dataset.py"), "");
	put(
		join(harness, "train/configs/qwen3_5_2b_sim.yaml"),
		"dataset: x\noutput_dir: x\nrun_name: x\nreport_to: wandb\ntemplate: qwen3_5_nothink\nlora_rank: 64\n",
	);
	// What stands in for the training: one checkpoint in the config's output_dir.
	put(
		join(harness, "train/scripts/train.sh"),
		`out="$(sed -n 's/^output_dir: //p' "$CONFIG")/checkpoint-30"\nmkdir -p "$out"\necho w > "$out/adapter_model.safetensors"\necho '{"log_history": []}' > "$out/trainer_state.json"\n`,
	);
	const rollouts = join(root, "pick");
	put(join(rollouts, "rollout_000/metadata.json"), { task_text: "pick" });
	put(join(rollouts, "rollout_000/actions.jsonl"), JSON.stringify({ src: "agent" }));
	const model = join(root, "model");
	put(join(model, "model.safetensors"), "base");
	const store = join(root, "store");
	const go = (over: Record<string, string>) =>
		spawnSync("bash", [sh, "--from-rollouts", rollouts], {
			encoding: "utf8",
			env: env({
				...{
					NAME: "pick",
					DATA: join(root, "data"),
					SH: harness,
					LF_VENV: join(root, "venv"),
					LOCK: "",
					MODEL_PATH: model,
				},
				...over,
			}),
		});
	const without = go({});
	assert.equal(without.status, 0, without.stderr);
	assert.match(without.stdout, /bash .*serve\.sh\n$/);
	assert.ok(!existsSync(join(root, "data/pick.checkpoint.json")));
	const d = writeArtifact(store, dataset([seed(1)])).record.id;
	const r = go({ PI_EMBODIED_DIRS_RECORDS: store, ADMIT: d });
	assert.equal(r.status, 0, r.stderr);
	const a = JSON.parse(readFileSync(join(root, "data/pick.checkpoint.json"), "utf8")) as Artifact<Trained>;
	assert.deepEqual(a.parents, [d]);
	assert.equal(a.body.step, 30);
	assert.deepEqual(a.body.data.instances, [seed(1)]);
	assert.equal(a.body.recipe.settings.lora_rank, "64");
	assert.ok(!JSON.stringify(a.body).includes(root));
	assert.ok(existsSync(join(store, "checkpoint")));
});
