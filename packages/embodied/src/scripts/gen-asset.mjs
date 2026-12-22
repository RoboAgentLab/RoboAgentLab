#!/usr/bin/env node
/**
 * gen-asset.mjs <dir> (--model <provider/id> --task <text> [--rounds 3] [--samples 1] | --proposals <dir> [--task <text>])
 *               [--timeout <s>] [--python <exe>] [--pi <exe>] [--thinking <level>] [--store <dir>] [--text]
 *
 * `infra/gen_asset` (src/infra/gen-asset.ts): a proposer writes articulated objects as JSON specs of links made of
 * primitive shapes and the hinges and slides between them (the format: services/pi_embodied_services/scenes/asset_spec.py),
 * and the asset job (`python -m pi_embodied_services.scenes.gen_asset`) validates each, compiles it to MJCF and checks it
 * in MuJoCo (scenes/asset_check.py). The verdict is `verified`, `partial` (sound at rest, but its joints or its prior
 * fail) or `failed`, with a named reason per failed test. The proposer is a folder of spec files (--proposals: every
 * `*.json` in it, in name order, one round) or a planner model (--model, asked for --task through pi in print mode without
 * tools, extensions, skills or context files: --pi, else $PI_EMBODIED_PI, else pi). A model is asked --samples times a
 * round, for --rounds rounds at most: a round's prompt carries the last round's proposals with what was wrong with them
 * (three of them at most, and a spec only up to 8000 characters), and the first round with a verified asset is the last.
 * The interpreter is --python, else $PI_EMBODIED_RL_PYTHON, else python3; it needs numpy and mujoco.
 *
 * A proposer's text reaches MuJoCo only as a validated spec through the compiler. A spec that is refused (here, by the
 * checks that need no interpreter, or by the job's validation), and an asset that is partial or failed, is in the account
 * with the reasons and is never stored. The job has --timeout seconds (300) for an asset and ends itself after them: most
 * take a second or two, and many shapes deep in each other, which the validation lets through, can take the simulator
 * many minutes. An asset whose job does not finish is refused.
 *
 * <dir> must not hold a gen.json yet; per proposal it gets `<k>/`, counted over the rounds, with `prompt.md` and `reply.md`
 * (a model's), `proposal.json` (the spec handed to the job) and the job's directory `<k>/asset/` (`asset.json`, `spec.json`,
 * and `asset.xml` or, not verified, `rejected.xml`). The job runs with `<k>/` as its working directory, so MuJoCo's
 * MUJOCO_LOG.TXT of a check that went unstable is beside the proposal and nothing is written where this was started.
 * gen.json is printed at the end (--text: one line per proposal). With a record store (--store, else
 * $PI_EMBODIED_DIRS_RECORDS) each verified asset is stored as an `asset` record, which a scene places by its id
 * (gen-scene.mjs). Exit 1 on a usage error, a proposer that does not answer, a job that cannot run, or no asset that was
 * verified.
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import {
	ASSET_BYTES,
	assetLine,
	assetPrompt,
	assetRecord,
	EXIT_REFUSED,
	extractSpec,
	readAsset,
	SYSTEM_PROMPT,
	specError,
	unfinished,
} from "../infra/gen-asset.ts";
import { jobReason } from "../infra/gen-scene.ts";
import { sha256 } from "../infra/morphology.ts";
import { writeArtifact } from "../infra/records.ts";
import { jobAt, jobPython } from "../infra/rl-train.ts";

const USAGE = "usage: gen-asset.mjs <dir> (--model <provider/id> --task <text> [--rounds 3] [--samples 1] | --proposals <dir>) ...";
const PROPOSE_MS = 10 * 60_000;
/** Seconds the checks of one asset may take, and the most --timeout can give them. */
const CHECK_S = 300;
const MAX_CHECK_S = 86_400;
/** Milliseconds after which a job that should have ended itself by then is killed. */
const GRACE_MS = 5000;
const count = (name, v, fallback) => {
	if (v === undefined) return fallback;
	if (!/^\d+$/.test(v) || Number(v) < 1) throw new Error(`--${name} must be a whole number >= 1, not ${v}`);
	return Number(v);
};

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			task: { type: "string" },
			model: { type: "string" },
			proposals: { type: "string" },
			rounds: { type: "string" },
			samples: { type: "string" },
			python: { type: "string" },
			pi: { type: "string" },
			thinking: { type: "string" },
			timeout: { type: "string" },
			store: { type: "string" },
			text: { type: "boolean" },
		},
	});
	if (positionals.length !== 1) throw new Error(USAGE);
	if ((values.model === undefined) === (values.proposals === undefined))
		throw new Error("name one proposer: --model <provider/id> or --proposals <dir>");
	for (const o of ["thinking", "rounds", "samples"])
		if (values[o] !== undefined && values.model === undefined) throw new Error(`--${o} is the model's: it needs --model`);
	const timeout = Number(values.timeout ?? CHECK_S);
	if (!(timeout > 0 && timeout <= MAX_CHECK_S))
		throw new Error(`--timeout must be a number of seconds in (0, ${MAX_CHECK_S}], not ${values.timeout}`);
	const task = values.task?.trim() || null;
	if (values.model !== undefined && !task) throw new Error("--model needs --task <text>: what the object is");
	const dir = resolve(positionals[0]);
	if (existsSync(join(dir, "gen.json"))) throw new Error(`${join(dir, "gen.json")} already exists: a run never overwrites another's`);
	let files = null;
	if (values.proposals !== undefined) {
		const from = resolve(values.proposals);
		if (!existsSync(from) || !statSync(from).isDirectory()) throw new Error(`--proposals ${values.proposals} is not a directory`);
		files = readdirSync(from).filter((f) => f.endsWith(".json") && statSync(join(from, f)).isFile()).sort(); // biome-ignore format: one chain
		if (!files.length) throw new Error(`--proposals ${values.proposals} holds no .json spec file`);
	}
	const rounds = files ? 1 : count("rounds", values.rounds, 3);
	const samples = files ? files.length : count("samples", values.samples, 1);
	// The asset job runs in its proposal's directory, so the interpreter and its import path may not be relative to this one.
	const { python, env } = jobAt(jobPython(values.python));
	const pi = values.pi?.trim() || process.env.PI_EMBODIED_PI?.trim() || "pi";
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();

	mkdirSync(dir, { recursive: true });
	const gen = {
		task,
		proposer: values.model ? { kind: "model", model: values.model } : { kind: "files", dir: resolve(values.proposals) },
		samples: [],
	};
	const save = () => writeFileSync(join(dir, "gen.json"), `${JSON.stringify(gen, null, 2)}\n`);
	let failed = []; // the last round's proposals that were not kept, for the next prompt
	let verified = 0;
	for (let r = 0; r < rounds && !verified; r++) {
		const prompt = assetPrompt(task ?? "", failed);
		failed = [];
		for (let i = 0; i < samples; i++) {
			const k = r * samples + i;
			const here = join(dir, String(k));
			mkdirSync(here, { recursive: true });
			const sample = { index: k, round: r, source: files ? files[k] : null, name: null, status: "refused", error: null, reasons: [], asset: null, record: null }; // biome-ignore format: one object
			let proposal;
			if (files) {
				const file = join(resolve(values.proposals), files[k]);
				// A file past the limit is not read: its size is the refusal.
				const size = statSync(file).size;
				if (size > ASSET_BYTES) sample.error = `the spec is ${size} bytes; at most ${ASSET_BYTES} are taken`;
				else proposal = readFileSync(file);
			} else {
				writeFileSync(join(here, "prompt.md"), `${prompt}\n`);
				const args = ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills", "--no-context-files",
					"--model", values.model, "--system-prompt", SYSTEM_PROMPT]; // biome-ignore format: one list
				if (values.thinking) args.push("--thinking", values.thinking);
				const asked = spawnSync(pi, [...args, prompt], { encoding: "utf8", timeout: PROPOSE_MS, maxBuffer: 16 << 20 });
				if (asked.error) throw new Error(`${pi}: ${asked.error.message}`);
				if (asked.status !== 0)
					throw new Error(`the proposer exited ${asked.status ?? asked.signal}: ${(asked.stderr || "").trim().slice(-400)}`);
				writeFileSync(join(here, "reply.md"), asked.stdout);
				const got = extractSpec(asked.stdout);
				if ("error" in got) sample.error = got.error;
				else proposal = Buffer.from(got.text);
			}
			if (proposal !== undefined) sample.error = specError(proposal) ?? null;
			if (proposal !== undefined && sample.error === null) {
				writeFileSync(join(here, "proposal.json"), proposal);
				const out = join(here, "asset");
				// In the proposal's directory: the checks step physics, and MuJoCo logs an unstable simulation into the working
				// directory (MUJOCO_LOG.TXT). That belongs with the asset it is of. The paths are absolute.
				const job = ["-m", "pi_embodied_services.scenes.gen_asset", "--spec", join(here, "proposal.json"), "--out", out, "--timeout", String(timeout)]; // biome-ignore format: one list
				const started = performance.now();
				const ran = spawnSync(python, job, { cwd: here, env, encoding: "utf8", maxBuffer: 16 << 20, timeout: Math.ceil(timeout * 1000) + GRACE_MS, killSignal: "SIGKILL" }); // biome-ignore format: one call
				// The job ends itself, since a kill would leave it running behind a wrapper around the interpreter. What is
				// seen of that here is a signal or a status of the wrapper's own, once its seconds are over.
				const late = performance.now() - started >= timeout * 1000 && ran.status !== 0 && ran.status !== EXIT_REFUSED;
				if (late || ran.error?.code === "ETIMEDOUT") sample.error = unfinished(proposal, timeout);
				else if (ran.error) throw new Error(`${python}: ${ran.error.message}`);
				else if (ran.status === EXIT_REFUSED) sample.error = jobReason(ran.stderr, "scenes.gen_asset");
				// Any other failure is the job's, not the spec's (no MuJoCo, a directory it cannot write): no later one would run.
				else if (ran.status !== 0)
					throw new Error(`the asset job exited ${ran.status ?? ran.signal}: ${jobReason(ran.stderr, "scenes.gen_asset")}`);
				else {
					const read = readAsset(out);
					// The account is of the bytes this run handed over, or it is no account of this proposal.
					if (read.account.spec.sha256 !== sha256(proposal))
						throw new Error(`${join(out, "asset.json")} is the account of another spec than ${join(here, "proposal.json")}`);
					const a = read.account;
					sample.name = a.name;
					sample.status = a.verdict;
					sample.reasons = a.check.reasons;
					sample.asset = { dir: join(String(k), "asset"), mount: a.mount, links: a.links, spec_sha256: a.spec.sha256, xml: a.xml.file, xml_sha256: a.xml.sha256, mujoco: a.mujoco }; // biome-ignore format: one object
					console.error(`proposal ${k}: ${assetLine(a)}`);
					if (a.verdict === "verified") {
						verified++;
						if (store) {
							const proposer = values.model ? { kind: "model", model: values.model } : { kind: "files", file: files[k] };
							const stored = writeArtifact(store, assetRecord(out, read, { proposer, ...(task ? { task } : {}) }));
							sample.record = stored.record.id;
							console.error(`${stored.existed ? "already stored" : "stored"} ${stored.record.id} in ${store}`);
						}
					}
				}
			}
			if (sample.status === "refused") console.error(`proposal ${k}: refused: ${sample.error}`);
			if (sample.status !== "verified")
				failed.push({ spec: proposal?.toString("utf8") ?? null, reasons: sample.error ? [sample.error] : sample.reasons });
			gen.samples.push(sample);
			save();
		}
	}
	console.log(
		values.text
			? gen.samples.map((s) => `${s.index} ${s.status}${s.name ? `: ${s.name}` : ""}${s.error ? ` (${s.error})` : ""}${s.reasons.length ? ` (${s.reasons.join("; ")})` : ""}`).join("\n") // biome-ignore format: one line
			: JSON.stringify(gen, null, 2),
	);
	if (!verified) process.exit(1);
} catch (e) {
	console.error(`gen-asset: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
