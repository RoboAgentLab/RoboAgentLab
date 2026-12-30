import assert from "node:assert/strict";
import { spawn, spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { buildReport, reportRecord } from "../src/infra/eval-report.ts";
import { decide, type Proposal, propose } from "../src/infra/gate.ts";
import type { Instance } from "../src/infra/instances.ts";
import { loadSuites, type Suite } from "../src/infra/modules/suites.ts";
import { makeArtifact, writeArtifact } from "../src/infra/records.ts";
import { type Trained, trainedRecord, type Validation } from "../src/infra/train.ts";
import { fill, parsePlan } from "../src/infra/weights-rounds.ts";
import { evalDir, result } from "./helpers/results.ts";

const LIBERO = loadSuites().find((s) => s.id === "libero") as Suite;
const ROUNDS = fileURLToPath(new URL("../src/scripts/weights-rounds.mjs", import.meta.url));
const GATE = fileURLToPath(new URL("../src/scripts/gate.mjs", import.meta.url));
const tmp = () => mkdtempSync(join(tmpdir(), "rounds-"));
const at = (n: number): Instance => ({ robot: "libero", suite: "libero_spatial", task: String(n), seed: "0" });

/** A checkpoint record trained on `instances`, with a validation loss when `loss` is given. */
function checkpoint(
	store: string,
	o: {
		instances?: Instance[] | null;
		loss?: number;
		val?: Partial<Validation>;
		parents?: string[];
		step?: number;
	} = {},
) {
	const body: Trained = {
		stage: "policy_sft",
		backend: "lerobot",
		program: { name: "LeRobot", version: "0.7.0", commit: null, modified: null },
		name: "p",
		recipe: { config: null, settings: {}, seed: null, init: { model: "scratch:act", sha256: null } },
		data: { sha256: null, format: null, episodes: null, instances: o.instances ?? null, corrections: null },
		step: o.step ?? 1,
		files: { w: { sha256: "0".repeat(64), bytes: 1 } },
		validation:
			o.loss === undefined
				? null
				: {
						metric: "loss",
						better: "lower",
						value: o.loss,
						of: "lerobot/act",
						history: [],

						data_sha256: "a".repeat(64),
						...o.val,
					},
	};
	return writeArtifact(store, trainedRecord(body, { parents: o.parents ?? [], run: "r", dir: "d", argv: null })).record
		.id;
}
/** A report of one episode per outcome, on tasks 0, 1, ...; `named` false leaves their instances out. */
function report(store: string, of: string, outcomes: boolean[], named = true) {
	const out = evalDir(
		Object.fromEntries(outcomes.map((s, i) => [`t${i}`, result({ task: i, status: s ? "success" : "failure" })])),
	);
	const body = buildReport(out, LIBERO);
	if (named) for (const [i, e] of body.episodes.entries()) e.instance = at(i);
	return writeArtifact(store, reportRecord(out, body, [of])).record.id;
}
const weights = (candidate: string, gate: Proposal["gate"], parent?: string): Proposal => ({
	kind: "weights",
	candidate,
	gate,
	...(parent ? { parent } : {}),
});
const HELD = { type: "held_out", suite: "libero", episodes: 2, threshold: 0.5 };
const PAIR = { type: "parent_vs_candidate", suite: "libero", episodes: 2, threshold: 0 };
const LOSS = (threshold: number) => ({ validation: { name: "loss", better: "lower" as const, threshold } });

test("a held-out gate decides nothing on an episode the checkpoint, or one it came from, was trained on", () => {
	const store = tmp();
	const first = checkpoint(store, { instances: [at(1)] });
	const clean = checkpoint(store, { instances: [at(8)], step: 2 });
	const child = checkpoint(store, { instances: [at(9)], parents: [first], step: 3 });
	const blind = checkpoint(store, { step: 4 });
	const other = checkpoint(store, { instances: [at(8)], step: 5 });
	const on = (id: string, named = true) => {
		const r = propose(store, weights(id, HELD));
		return decide(store, r.id, [report(store, id, [true, true], named)]);
	};
	const good = on(clean);
	assert.equal(good.decision, "accepted");
	assert.match(good.reason as string, /none of the 2 episodes is one it was trained on/);
	assert.throws(() => on(first), /1 of the 2 episodes are ones checkpoint-\w+ was trained on \(t1\)/);
	assert.throws(() => on(child), /1 of the 2 episodes are ones/, "the parent's data counts");
	assert.throws(() => on(blind), /is not known/);
	assert.throws(() => on(other, false), /is not known: the task of 2 of the 2 episodes/);
});

test("other gates state the overlap, and refuse it only with disjoint", () => {
	const store = tmp();
	const a = checkpoint(store, { instances: [at(8)] });
	const b = checkpoint(store, { instances: [at(1)], parents: [a], step: 2 });
	const reports = [report(store, a, [true, false]), report(store, b, [true, true])];
	const said = decide(store, propose(store, weights(b, PAIR, a)).id, reports);
	assert.equal(said.decision, "accepted");
	assert.match(said.reason as string, /1 of the 2 episodes are ones checkpoint-\w+ was trained on/);
	const strict = propose(store, weights(b, { ...PAIR, disjoint: true }, a));
	assert.notEqual(strict.id, said.id);
	assert.throws(() => decide(store, strict.id, reports), /was trained on \(t1\)/);
});

test("a checkpoint the training front did not write is decided as before, and refused under disjoint", () => {
	const store = tmp();
	const other = makeArtifact("checkpoint", { x: 1 }, { pipeline: "elsewhere" });
	writeArtifact(store, other);
	const evidence = [report(store, other.id, [true, true], false)];
	const r = decide(store, propose(store, weights(other.id, HELD)).id, evidence);
	assert.equal(r.decision, "accepted");
	assert.doesNotMatch(r.reason as string, /trained on/);
	assert.throws(
		() => decide(store, propose(store, weights(other.id, { ...HELD, disjoint: true })).id, evidence),
		/not written by the training front/,
	);
});

test("a validation gate: better than the parent by the margin, on the same data, beside or in place of a report", () => {
	const store = tmp();
	const base = checkpoint(store, { loss: 0.5, instances: [at(8)] });
	const go = (o: Parameters<typeof checkpoint>[1], margin: number, evidence: string[] = [], gate: object = {}) => {
		const id = checkpoint(store, { instances: [at(8)], parents: [base], step: 2, ...o });
		const more = evidence.length ? [...evidence, report(store, id, [true, false])] : [];
		const type = { type: "parent_vs_candidate", ...gate, ...LOSS(margin) };
		return decide(store, propose(store, weights(id, type, base)).id, more);
	};
	const good = go({ loss: 0.4 }, 0.1);
	assert.equal(good.decision, "accepted", good.reason as string);
	assert.match(
		good.reason as string,
		/no episode was run for this decision.*candidate 0\.4 vs parent 0\.5, at least 0\.1 better/,
	);
	assert.equal(go({ loss: 0.45 }, 0.1).decision, "rejected");
	assert.equal(go({ loss: 0.6 }, 0).decision, "rejected");
	assert.throws(() => go({}, 0), /holds no validation number/);
	assert.throws(() => go({ loss: 0.1, val: { data_sha256: "b".repeat(64) } }, 0), /validated on different data/);
	assert.throws(() => go({ loss: 0.1, val: { of: "lerobot/diffusion" } }, 0), /two kinds/);
	assert.throws(() => go({ loss: 0.1, val: { metric: "accuracy" } }, 0), /was validated on accuracy/);
	// Beside a report both must hold.
	const parent = [report(store, base, [true, false])];
	assert.equal(go({ loss: 0.3 }, 0.1, parent, PAIR).decision, "accepted");
	const worse = go({ loss: 0.49 }, 0.1, parent, PAIR);
	assert.equal(worse.decision, "rejected");
	assert.match(worse.reason as string, /less than 0\.1 better/);
});

test("under a threshold gate the validation number must reach its threshold; the gate's fields are checked", () => {
	const store = tmp();
	const id = checkpoint(store, { loss: 0.4, instances: [at(8)] });
	const evidence = [report(store, id, [true, true])];
	const go = (threshold: number) =>
		decide(store, propose(store, weights(id, { ...HELD, ...LOSS(threshold) })).id, evidence).decision;
	assert.equal(go(0.4), "accepted");
	assert.equal(go(0.39), "rejected");
	const bad = (gate: object, why: RegExp) =>
		assert.throws(() => propose(store, weights(id, { ...HELD, ...gate })), why);
	bad({ validation: { name: "loss", better: "less", threshold: 1 } }, /higher or lower/);
	bad({ validation: { name: "loss", better: "lower" } }, /validation.threshold is a number/);
	bad({ validation: { name: "loss", better: "lower", threshold: 1, x: 1 } }, /not x/);
	bad({ disjoint: false }, /disjoint is true or not given/);
	assert.throws(() => propose(store, weights(id, { type: "none", ...LOSS(1) })), /none/);
	const memory = makeArtifact("memory", { n: 1 }, { pipeline: "evo/memory" });
	writeArtifact(store, memory);
	assert.throws(
		() => propose(store, { kind: "memory", candidate: memory.id, gate: { ...HELD, disjoint: true } }),
		/a memory revision takes no validation or disjoint/,
	);
	const plain = propose(store, weights(id, HELD));
	assert.deepEqual(Object.keys(plain.gate).sort(), ["episodes", "regressions_suite", "suite", "threshold", "type"]);
	const cli = spawnSync(
		process.execPath,
		[
			...[
				"--experimental-strip-types",
				GATE,
				"propose",
				"--kind",
				"weights",
				"--candidate",
				id,
				"--gate",
				"held_out",
			],
			...[
				"--suite",
				"libero",
				"--episodes",
				"2",
				"--threshold",
				"0.5",
				"--validation",
				"loss:lower:0.4",
				"--disjoint",
				"--store",
				store,
			],
		],
		{ encoding: "utf8" },
	);
	assert.equal(cli.status, 0, cli.stderr);
	assert.deepEqual(JSON.parse(cli.stdout).gate.validation, LOSS(0.4).validation);
	assert.equal(JSON.parse(cli.stdout).gate.disjoint, true);
});

/**
 * A plan whose programs are scripts of the test's: `collect` leaves a file, the trainer one LeRobot checkpoint whose
 * weights are the round's, `evaluate` an eval dir in which the round's checkpoint solves as many of 4 tasks as `wins`
 * says. Every program appends its name to `calls`.
 */
function setup(wins: number[], over: object = {}) {
	const dir = tmp();
	const calls = join(dir, "calls");
	const js = (name: string, text: string) => {
		writeFileSync(
			join(dir, name),
			`#!${process.execPath}
const { appendFileSync, existsSync, mkdirSync, readFileSync, writeFileSync } = require("node:fs");
const { join, dirname } = require("node:path");
const argv = process.argv.slice(2);
const put = (p, t) => { mkdirSync(dirname(p), { recursive: true }); writeFileSync(p, typeof t === "string" ? t : JSON.stringify(t)); };
const call = (...x) => appendFileSync(${JSON.stringify(calls)}, x.join(" ") + "\\n");
${text}
`,
		);
		chmodSync(join(dir, name), 0o755);
		return join(dir, name);
	};
	const python = js(
		"python",
		`if (argv[0] === "-I") { console.log(JSON.stringify({ found: true, file: null, version: "0.7.0", missing: [] })); process.exit(0); }
const flag = (n) => argv.find((a) => a.startsWith("--" + n + "="))?.slice(n.length + 3);
call("train", flag("job_name"), flag("policy.path") ? "from-weights" : "scratch");
const at = join(flag("output_dir"), "checkpoints/000010");
put(join(at, "pretrained_model/config.json"), { type: "act" });
put(join(at, "pretrained_model/model.safetensors"), flag("job_name"));
put(join(at, "training_state/x"), "{}");`,
	);
	const collect = js("collect", `call("collect", ...argv.slice(1)); put(join(argv[0], "episode"), "e" + argv[1]);`);
	const exporter = js(
		"export",
		`call("export", argv.length - 1); put(join(argv.at(-1), "meta/info.json"), { codebase_version: "v3.0", total_episodes: argv.length - 1 });`,
	);
	const evaluate = js(
		"evaluate",
		`const [out, weights] = argv;
const round = Number(readFileSync(join(weights, "model.safetensors"), "utf8").split("-")[1]);
call("evaluate", round);
if (existsSync(join(${JSON.stringify(dir)}, "broken"))) { console.error("the simulator fell over"); process.exit(9); }
const wins = ${JSON.stringify(wins)}[round - 1];
const base = ${JSON.stringify(result())};
for (let i = 0; i < 4; i++) put(join(out, "t" + i, "result.json"), { ...base, task: i, status: i < wins ? "success" : "failure" });`,
	);
	const plan = {
		rounds: wins.length,
		collect: [collect, "{collect}", "{round}"],
		export: [exporter, "{collected}", "{data}"],
		train: ["--backend", "lerobot", "--python", python, "--data", "{data}", "--set", "batch_size=1"],
		evaluate: [evaluate, "{eval}", "{served}"],
		report: ["--suite", "libero"],
		gate: ["--gate", "parent_vs_candidate", "--suite", "libero", "--episodes", "4", "--threshold", "0"],
		first_gate: ["--gate", "none"],
		...over,
	};
	const base = join(dir, "base");
	mkdirSync(base);
	writeFileSync(join(base, "config.json"), JSON.stringify({ type: "act" }));
	writeFileSync(join(base, "model.safetensors"), "round-0");
	const file = join(dir, "plan.json");
	const write = (p: object) => writeFileSync(file, JSON.stringify(p));
	write({
		...plan,
		start: { model: base },
		train: [...plan.train, "--init", "{served}"],
		...("train" in over ? over : {}),
	});
	const [root, store] = [join(dir, "rounds"), join(dir, "store")];
	const run = (...more: string[]) =>
		spawnSync(
			process.execPath,
			["--experimental-strip-types", "--no-warnings", ROUNDS, root, "--plan", file, "--store", store, ...more],
			{
				encoding: "utf8",
			},
		);
	const account = () => JSON.parse(readFileSync(join(root, "rounds.json"), "utf8"));
	const called = () => (existsSync(calls) ? readFileSync(calls, "utf8").trim().split("\n") : []);
	return { dir, root, store, file, write, js, run, account, called };
}

test("rounds go on from the checkpoint kept, over all that was collected, until one is rejected", () => {
	const s = setup([1, 3, 2, 4]);
	const r = s.run();
	assert.equal(r.status, 0, r.stderr);
	const out = JSON.parse(r.stdout);
	assert.deepEqual(
		out.rounds.map((x: { decision: string }) => x.decision),
		["accepted", "accepted", "rejected"],
	);
	assert.equal(out.status, "stopped: a round was rejected");
	assert.equal(out.incumbent.record, out.rounds[1].checkpoint, "the one before the rejected stays");
	assert.deepEqual(s.called(), [
		...["collect 1", "export 1", "train round-1 from-weights", "evaluate 1"],
		...["collect 2", "export 2", "train round-2 from-weights", "evaluate 2"],
		...["collect 3", "export 3", "train round-3 from-weights", "evaluate 3"],
	]);
	const steps = s.account().steps;
	for (const x of steps) {
		assert.equal(x.status, "done");
		assert.match(x.command_sha256, /^[0-9a-f]{64}$/);
		assert.match(x.output_sha256, /^[0-9a-f]{64}$/);
	}
	const train = steps.find((x: { id: string }) => x.id === "round-2/train");
	assert.equal(train.command[train.command.indexOf("--parent") + 1], out.rounds[0].checkpoint);
	const n = s.called().length;
	assert.equal(s.run().status, 0);
	assert.equal(s.called().length, n, "a finished account runs nothing");
	assert.ok(!existsSync(join(s.root, "rounds.lock")));
});

test("on_reject continue starts the next round from the checkpoint kept before", () => {
	const s = setup([3, 1, 4], { on_reject: "continue" });
	const r = s.run();
	assert.equal(r.status, 0, r.stderr);
	const out = JSON.parse(r.stdout);
	assert.deepEqual(
		out.rounds.map((x: { decision: string }) => x.decision),
		["accepted", "rejected", "accepted"],
	);
	const third = s.account().steps.find((x: { id: string }) => x.id === "round-3/train");
	assert.equal(third.command[third.command.indexOf("--parent") + 1], out.rounds[0].checkpoint);
});

test("a failed step stops the rounds, and the same command goes on from it", () => {
	const s = setup([1, 2]);
	writeFileSync(join(s.dir, "broken"), "");
	const r = s.run();
	assert.equal(r.status, 1);
	assert.match(r.stderr, /round-1\/evaluate ended with exit 9/);
	assert.equal(s.account().status, "failed");
	assert.deepEqual(s.called(), ["collect 1", "export 1", "train round-1 from-weights", "evaluate 1"]);
	assert.match(readFileSync(join(s.root, "round-1/evaluate.log"), "utf8"), /fell over/);
	rmSync(join(s.dir, "broken"));
	const again = s.run();
	assert.equal(again.status, 0, again.stderr);
	assert.deepEqual(s.called().slice(4, 6), ["evaluate 1", "collect 2"], "what was done is not done again");
	assert.equal(s.account().steps.find((x: { id: string }) => x.id === "round-1/evaluate").attempts, 2);
	const plan = JSON.parse(readFileSync(s.file, "utf8"));
	s.write({ ...plan, rounds: 5 });
	assert.match(s.run().stderr, /another plan/);
});

test("--dry-run prints every command of every round and writes nothing", () => {
	const s = setup([1, 1]);
	const r = s.run("--dry-run");
	assert.equal(r.status, 0, r.stderr);
	const ids = [...r.stdout.matchAll(/^# (\S+)$/gm)].map((m) => m[1]);
	const round = ["collect", "export", "train", "evaluate", "report", "propose", "decide"];
	assert.deepEqual(
		ids,
		[1, 2].flatMap((n) => round.map((x) => `round-${n}/${x}`)),
	);
	assert.match(r.stdout, /--parent '<round 1'\\''s checkpoint>'/);
	assert.ok(!existsSync(s.root) && !existsSync(s.store));
	assert.deepEqual(s.called(), []);
});

async function freePort() {
	const srv = createServer();
	await new Promise<void>((r) => srv.listen(0, "127.0.0.1", r));
	const { port } = srv.address() as { port: number };
	await new Promise((r) => srv.close(r));
	return port;
}

test("the server runs while its step does; one that dies, or an address in use, stops the rounds", async () => {
	const port = await freePort();
	const ready = `http://127.0.0.1:${port}/`;
	const s = setup([1]);
	const server = s.js(
		"serve",
		`call("serve", argv[0] === ${JSON.stringify(join(s.dir, "base"))} ? "start" : "trained");
if (existsSync(${JSON.stringify(join(s.dir, "no-server"))})) process.exit(4);
require("node:http").createServer((q, r) => r.end("ok")).listen(${port}, "127.0.0.1");`,
	);
	const plan = JSON.parse(readFileSync(s.file, "utf8"));
	s.write({ ...plan, serve: { command: [server, "{served}"], ready, timeout_s: 20 } });
	writeFileSync(join(s.dir, "no-server"), "");
	const dead = s.run();
	assert.equal(dead.status, 1);
	assert.match(dead.stderr, /round-1\/collect has no server: it ended with exit 4/);
	rmSync(join(s.dir, "no-server"));
	const r = s.run();
	assert.equal(r.status, 0, r.stderr);
	assert.deepEqual(s.called(), [
		"serve start",
		"serve start",
		"collect 1",
		"export 1",
		"train round-1 from-weights",
		"serve trained",
		"evaluate 1",
	]);
	await assert.rejects(fetch(ready), "the server was stopped");

	// The driver runs synchronously here, so what holds the address is another process.
	const t = setup([1]);
	t.write({
		...JSON.parse(readFileSync(t.file, "utf8")),
		serve: { command: [server, "{served}"], ready, timeout_s: 20 },
	});
	const holder = spawn(process.execPath, [
		"-e",
		`require("node:http").createServer((q, r) => r.end("ok")).listen(${port}, "127.0.0.1", () => console.log("up"))`,
	]);
	await new Promise((up) => holder.stdout.once("data", up));
	const taken = t.run();
	holder.kill();
	assert.equal(taken.status, 1);
	assert.match(taken.stderr, /answers already/);
	assert.deepEqual(t.called(), []);
});

test("a human gate waits for the person, and the test runs once on the checkpoint kept", () => {
	const s = setup([2]);
	const plan = JSON.parse(readFileSync(s.file, "utf8"));
	s.write({
		...plan,
		first_gate: ["--gate", "human"],
		test: { evaluate: plan.evaluate, report: ["--suite", "libero"] },
	});
	const r = s.run();
	assert.equal(r.status, 3);
	assert.equal(s.account().status, "waiting");
	const revision = (r.stderr.match(/gate\.mjs judge (\S+)/) as RegExpMatchArray)[1];
	assert.equal(s.run().status, 3);
	const j = spawnSync(
		process.execPath,
		[
			"--experimental-strip-types",
			GATE,
			"judge",
			revision,
			"--accept",
			"--by",
			"A",
			"--reason",
			"ok",
			"--store",
			s.store,
		],
		{ encoding: "utf8" },
	);
	assert.equal(j.status, 0, j.stderr);
	const done = s.run();
	assert.equal(done.status, 0, done.stderr);
	const out = JSON.parse(done.stdout);
	assert.equal(out.test.checkpoint, out.incumbent.record);
	assert.equal(out.test.rate, 0.5);
	assert.match(out.test.trained_on, /is not known/);
	assert.equal(s.called().filter((c) => c.startsWith("train")).length, 1);
});

test("a plan is checked before anything runs", () => {
	const ok = { rounds: 1, train: ["--backend", "lerobot"], evaluate: ["x"], gate: ["--gate", "held_out"] };
	assert.equal(parsePlan(ok).on_reject, "stop");
	const bad = (over: object, why: RegExp) => assert.throws(() => parsePlan({ ...ok, ...over }), why);
	bad({ colect: ["x"] }, /no colect/);
	bad({ rounds: 0 }, /rounds is/);
	bad({ collect: "bash x" }, /collect is a list/);
	bad({ collect: [] }, /names no program/);
	bad({ collect: ["x", "{nothing}"] }, /none of/);
	bad({ export: ["x", "--in={collected}"] }, /stands alone/);
	bad({ train: ["--out", "x"] }, /the driver sets --out/);
	bad({ gate: ["--gate=none", "--store=/x"] }, /the driver sets --store/);
	bad({ gate: ["--episodes", "3"] }, /names no --gate/);
	bad({ gate: ["--gate", "parent_vs_candidate"] }, /no checkpoint to compare with/);
	bad({ evaluate: undefined }, /has no evaluate/);
	bad({ serve: { command: ["x"], ready: "file:///x" } }, /http address/);
	bad({ train: ["--backend", "rlinf"], rounds: 2 }, /needs a convert step/);
	bad({ start: { checkpoint: "a", model: "b" } }, /not both/);
	assert.deepEqual(fill(["a{round}b", "{collected}"], { round: "2", collected: ["x", "y z"] }), ["a2b", "x", "y z"]);
	assert.throws(() => fill(["{served}"], {}), /has no value here/);
	assert.deepEqual(fill(["{round}"], { round: "{dir}", dir: "x" }), ["{dir}"], "a value is not read for placeholders");
});
