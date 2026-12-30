#!/usr/bin/env node
/**
 * weights-rounds.mjs <dir> --plan <plan.json> [--store <dir>] [--dry-run]
 *
 * `evo/weights`: rounds of collect, admit, export, train, convert, serve, evaluate and gate by the plan's command lines
 * (src/infra/weights-rounds.ts), each round from the checkpoint the gate kept last. <dir>/rounds.json is the account,
 * rewritten after every step: its command, the command's and the output's SHA-256, its times, its exit code and the
 * record it left. A step's output is <dir>/<round>/<step>.out and .log.
 *
 * It stops at the first step that fails (exit 1); the same command goes on from that step, and a finished step is not
 * run again. A plan that changed is refused. A human gate stops it (exit 3) until gate.mjs judge has decided. The
 * commands run in the plan's directory, with this environment; the server of `serve` is started for the steps that need
 * it and stopped after each.
 *
 * --dry-run prints every command of every round, as if each round's checkpoint were kept, with <...> for the ids that a
 * run would give; it starts and writes nothing.
 */
import { spawn } from "node:child_process";
import { closeSync, existsSync, mkdirSync, openSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { apart, readRevision } from "../infra/gate.ts";
import { digestOf, readArtifact, storeDir } from "../infra/records.ts";
import { checkpointDir, fileSha256, readTrained } from "../infra/train.ts";
import {
	commandDigest,
	converting,
	evaluation,
	fill,
	gateOf,
	gating,
	needsBaseline,
	optionOf,
	parsePlan,
	training,
} from "../infra/weights-rounds.ts";

const SCRIPTS = dirname(fileURLToPath(import.meta.url));
const say = (text) => console.error(`weights-rounds: ${text}`);
const quote = (a) => (/^[A-Za-z0-9_./:=@%+,-]+$/.test(a) ? a : `'${a.replace(/'/g, `'\\''`)}'`);
const lineOf = (step) =>
	(step.run === "command" ? step.argv : ["node", "--experimental-strip-types", join(SCRIPTS, step.run), ...step.argv]).map(quote).join(" ");
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
class Waits extends Error {}

const groups = new Set();
const kill = (pid, signal) => {
	try {
		process.kill(-pid, signal);
	} catch {}
};
let stopped = null;
for (const signal of ["SIGINT", "SIGTERM", "SIGHUP"])
	process.on(signal, () => {
		stopped = signal;
		for (const pid of groups) kill(pid, signal);
	});

/** Starts a command in a process group of its own, its output in two files. */
function start(argv, cwd, out, log) {
	const [o, l] = [openSync(out, "w"), openSync(log, "a")];
	const child = spawn(argv[0], argv.slice(1), { cwd, stdio: ["ignore", o, l], detached: true });
	closeSync(o);
	closeSync(l);
	if (child.pid) groups.add(child.pid);
	const ended = new Promise((done) => {
		child.on("error", (e) => done({ code: null, signal: null, error: e.message }));
		child.on("close", (code, signal) => {
			groups.delete(child.pid);
			done({ code, signal, error: null });
		});
	});
	return { child, ended };
}
const answers = async (url) => {
	try {
		return (await fetch(url, { signal: AbortSignal.timeout(2000) })).ok;
	} catch {
		return false;
	}
};

async function main() {
	const { values: o, positionals } = parseArgs({
		allowPositionals: true,
		options: { plan: { type: "string" }, store: { type: "string" }, "dry-run": { type: "boolean" } },
	});
	if (positionals.length !== 1 || !o.plan) throw new Error("usage: weights-rounds.mjs <dir> --plan <plan.json> [--store <dir>] [--dry-run]");
	const [root, planFile, store] = [resolve(positionals[0]), resolve(o.plan), resolve(storeDir(o.store))];
	const text = JSON.parse(readFileSync(planFile, "utf8"));
	const plan = parsePlan(text);
	const cwd = dirname(planFile);
	const first = { record: plan.start.checkpoint ?? null, dir: null, report: null };
	if (first.record) {
		const a = readTrained(store, first.record);
		if (!a) throw new Error(`${first.record} was not written by the training front`);
		if (plan.convert && !o["dry-run"]) throw new Error("start.checkpoint is served as it is, and this plan converts its checkpoints: start from a model");
		first.dir = checkpointDir(a);
	}

	if (o["dry-run"]) {
		const s = { round: 0, incumbent: { ...first } };
		const show = (step) => {
			if (step.serve) console.log(`# ${step.id}: served meanwhile\n${fill(plan.serve.command, { served: step.serve }).map(quote).join(" ")}`);
			console.log(`# ${step.id}\n${lineOf(step)}`);
		};
		if (needsBaseline(plan)) {
			for (const step of evaluation(plan, root, store, { ...s, round: 1 }, { id: "baseline", record: first.record, dir: first.dir })) show(step);
			s.incumbent.report = "<the start's report>";
		}
		for (let r = 1; r <= plan.rounds; r++) {
			Object.assign(s, { round: r, checkpoint: undefined, dataset: undefined });
			for (const make of training(plan, root, store, s)) {
				const step = make(s);
				show(step);
				if (step.id.endsWith("/admit")) s.dataset = `<round ${r}'s dataset>`;
			}
			s.checkpoint = { record: `<round ${r}'s checkpoint>`, dir: `<its directory>`, trained: "<its directory>" };
			const convert = converting(plan, root, store, s);
			if (convert) {
				show(convert);
				s.checkpoint.dir = join(root, `round-${r}`, "converted");
			}
			if (plan.evaluate) for (const step of evaluation(plan, root, store, s, { id: `round-${r}`, ...s.checkpoint })) show(step);
			s.report = `<round ${r}'s report>`;
			const [propose, decide] = gating(plan, root, store, s);
			show(propose);
			show(decide(`<round ${r}'s revision>`));
			s.incumbent = { record: s.checkpoint.record, dir: s.checkpoint.dir, report: s.report };
		}
		if (plan.test) for (const step of evaluation(plan, root, store, s, { id: "test", ...s.incumbent, test: true })) show(step);
		return;
	}

	mkdirSync(root, { recursive: true });
	const path = join(root, "rounds.json");
	const lock = join(root, "rounds.lock");
	try {
		writeFileSync(lock, `${process.pid}\n`, { flag: "wx" });
	} catch (e) {
		if (e.code === "EEXIST") throw new Error(`another run holds ${lock} (process ${readFileSync(lock, "utf8").trim()}); remove it if none does`);
		throw e;
	}
	try {
		const plan_sha256 = digestOf({ plan: text, store });
		const account = existsSync(path)
			? JSON.parse(readFileSync(path, "utf8"))
			: { plan_sha256, plan: text, store, status: "running", steps: [], rounds: [], incumbent: first, test: null };
		if (account.plan_sha256 !== plan_sha256) throw new Error(`${root} holds the rounds of another plan or store: take another directory`);
		const save = () => {
			writeFileSync(`${path}.tmp`, `${JSON.stringify(account, null, 2)}\n`);
			renameSync(`${path}.tmp`, path);
		};

		/** Runs a step, or takes the record it left when it is done; `accept` are the exit codes that are no failure. */
		const run = async (step, accept = [0]) => {
			const sha = commandDigest(step);
			const before = account.steps.find((x) => x.id === step.id);
			if (before?.status === "done") {
				if (before.command_sha256 !== sha) throw new Error(`${step.id} was run with another command than the plan gives now`);
				return before;
			}
			if (stopped) throw new Error(`stopped by ${stopped} before ${step.id}`);
			const files = join(root, step.id);
			mkdirSync(dirname(files), { recursive: true });
			const at = {
				id: step.id,
				status: "running",
				command: step.run === "command" ? step.argv : [step.run, ...step.argv],
				command_sha256: sha,
				started: new Date().toISOString(),
				ended: null,
				exit: null,
				output_sha256: null,
				record: null,
			};
			if (before) account.steps[account.steps.indexOf(before)] = { ...at, attempts: (before.attempts ?? 1) + 1 };
			else account.steps.push(at);
			const entry = account.steps.find((x) => x.id === step.id);
			account.status = "running";
			save();
			say(`${step.id}: ${lineOf(step)}`);
			const fail = (why) => {
				Object.assign(entry, { status: "failed", ended: new Date().toISOString() });
				account.status = "failed";
				save();
				throw new Error(`${step.id} ${why} (${files}.log)`);
			};
			let server;
			try {
				if (step.serve) {
					const command = fill(plan.serve.command, { served: step.serve, store, root });
					entry.server = command;
					if (await answers(plan.serve.ready)) fail(`was not started: ${plan.serve.ready} answers already, and would take its requests`);
					server = start(command, cwd, `${files}.server.out`, `${files}.server.log`);
					let gone;
					server.ended.then((e) => {
						gone = e;
					});
					const until = Date.now() + plan.serve.timeout_s * 1000;
					while (!(await answers(plan.serve.ready))) {
						if (gone) fail(`has no server: it ended with ${gone.error ?? gone.signal ?? `exit ${gone.code}`} (${files}.server.log)`);
						if (stopped) fail(`was stopped by ${stopped}`);
						if (Date.now() > until) fail(`has no server: ${plan.serve.ready} did not answer in ${plan.serve.timeout_s} s`);
						await sleep(200);
					}
				}
				const argv = step.run === "command" ? step.argv : [process.execPath, "--experimental-strip-types", "--no-warnings", join(SCRIPTS, step.run), ...step.argv];
				const ended = await start(argv, cwd, `${files}.out`, `${files}.log`).ended;
				entry.exit = ended.code;
				if (stopped) fail(`was stopped by ${stopped}`);
				if (!accept.includes(ended.code)) fail(ended.error ? `did not start: ${ended.error}` : `ended with ${ended.signal ?? `exit ${ended.code}`}`);
				entry.output_sha256 = fileSha256(`${files}.out`);
				if (step.run !== "command") {
					let printed;
					try {
						printed = JSON.parse(readFileSync(`${files}.out`, "utf8"));
					} catch {
						fail("printed no record");
					}
					entry.record = printed.id;
				}
			} finally {
				if (server?.child.pid) {
					kill(server.child.pid, "SIGTERM");
					const late = setTimeout(() => kill(server.child.pid, "SIGKILL"), 20_000);
					await server.ended;
					clearTimeout(late);
				}
			}
			Object.assign(entry, { status: "done", ended: new Date().toISOString() });
			save();
			return entry;
		};
		const measure = async (s, of) => {
			let record;
			for (const step of evaluation(plan, root, store, s, of)) record = (await run(step)).record;
			return record;
		};

		const s = { round: 1, incumbent: account.incumbent };
		if (needsBaseline(plan) && !s.incumbent.report) {
			s.incumbent.report = await measure(s, { id: "baseline", record: s.incumbent.record, dir: s.incumbent.dir });
			save();
		}
		let over = account.rounds.some((r) => r.decision === "rejected") && plan.on_reject === "stop";
		for (let r = account.rounds.length + 1; r <= plan.rounds && !over; r++) {
			Object.assign(s, { round: r, checkpoint: undefined, dataset: undefined, report: undefined });
			for (const make of training(plan, root, store, s)) {
				const step = make(s);
				const done = await run(step);
				if (step.run === "admit.mjs") {
					s.dataset = done.record;
					if (!readArtifact(store, done.record).body.totals.kept) throw new Error(`${step.id} kept no episode: nothing to train on`);
				}
				if (step.run === "train.mjs") {
					const trained = checkpointDir(readTrained(store, done.record));
					s.checkpoint = { record: done.record, dir: trained, trained };
				}
			}
			if (s.checkpoint.record === s.incumbent.record) throw new Error(`round ${r} trained the checkpoint it started from`);
			const convert = converting(plan, root, store, s);
			if (convert) {
				await run(convert);
				s.checkpoint.dir = join(root, `round-${r}`, "converted");
				if (!existsSync(s.checkpoint.dir)) throw new Error(`${convert.id} left no ${s.checkpoint.dir}`);
			}
			if (plan.evaluate) s.report = await measure(s, { id: `round-${r}`, record: s.checkpoint.record, dir: s.checkpoint.dir });
			const [propose, decide] = gating(plan, root, store, s);
			const revision = (await run(propose)).record;
			let decided = readRevision(store, revision);
			if (decided.decision === "pending") {
				if (optionOf(gateOf(plan, s), "gate") === "human") {
					account.status = "waiting";
					save();
					throw new Waits(`round ${r} waits for a person: gate.mjs judge ${revision} --accept|--reject --by <name> --reason <text> --store ${store}, then this command again`);
				}
				await run(decide(revision), [0, 2]);
				decided = readRevision(store, revision);
			}
			const { decision, reason } = decided;
			account.rounds.push({ round: r, dataset: s.dataset ?? null, checkpoint: s.checkpoint.record, report: s.report ?? null, revision, decision, reason });
			if (decision === "accepted") {
				s.incumbent = { record: s.checkpoint.record, dir: s.checkpoint.dir, report: s.report ?? null };
				account.incumbent = s.incumbent;
			} else if (plan.on_reject === "stop") over = true;
			save();
			say(`round ${r}: ${decision}: ${reason}`);
		}
		if (plan.test && !account.test) {
			if (s.incumbent.record) {
				const report = await measure(s, { id: "test", record: s.incumbent.record, dir: s.incumbent.dir, test: true });
				const body = readArtifact(store, report).body;
				// A test on what it was trained on is a number all the same: it is marked, and nothing is decided on it.
				account.test = { checkpoint: s.incumbent.record, report, rate: body.totals.rate, trained_on: apart(store, { id: report, report: body, evaluated: s.incumbent.record }, false) };
			} else say("no checkpoint was kept: nothing to test");
		}
		account.status = over ? "stopped: a round was rejected" : "done";
		save();
		console.log(JSON.stringify({ status: account.status, incumbent: account.incumbent, rounds: account.rounds, test: account.test }, null, 2));
	} finally {
		rmSync(lock, { force: true });
	}
}

try {
	await main();
} catch (e) {
	console.error(`weights-rounds: ${e instanceof Error ? e.message : e}`);
	process.exitCode = e instanceof Waits ? 3 : 1;
}
