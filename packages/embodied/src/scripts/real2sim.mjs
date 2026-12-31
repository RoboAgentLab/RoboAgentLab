#!/usr/bin/env node
/**
 * real2sim.mjs <dir> --recording <dir> --things <list.json> --assets <dir> [--corrections <file.json>]
 *              [--sam3 <url>] [--sam3d <url>] [--gripper <name>=<gripper.json>]... [--rounds 1] [--seeds 2] [--keep 2]
 *              [--device cpu|cuda] [--workers 2] [--patience 1.0] [--until <stage>] [--again <stage>]
 *              [--settle <s>] [--penetration <m>] [--parent <scene record>] [--keep-partial] [--python <exe>]
 *              [--store <dir>] [--text]
 *
 * `infra/real2sim` (src/infra/real2sim.ts): a recording of things that somebody worked on becomes a scene of
 * reconstructed meshes. The recording is a folder of posed pictures, with depth where a camera measured it and with the
 * tracks of the grippers where there were some (services/pi_embodied_services/scenes/real2sim/capture.py states the
 * format); --things lists what the scene should hold (`things.py`), and --corrections what somebody who has looked at
 * the recording knows better than the list and the stages (`corrections.py`). The job (`python -m
 * pi_embodied_services.scenes.real2sim`, whose words the first three lines are, --assets being its --store) writes the
 * things' records and meshes to the asset store --assets and a scene spec that names them; the spec then goes to the
 * scene job of gen-scene.mjs, which alone decides whether the scene loads and stands (--settle, --penetration).
 *
 * The outlines come from SAM 3 (--sam3, components/sam3_server.py) and the shapes from SAM 3D Objects (--sam3d,
 * components/sam3d_server.py): start both first. The interpreter is --python, else $PI_EMBODIED_REAL2SIM_PYTHON (what
 * `services/setup.sh real2sim` exports), else that of every scene job ($PI_EMBODIED_RL_PYTHON, else python3).
 *
 * The job takes from minutes to hours and says on stderr what it is at. <dir>/reconstruction keeps what every stage
 * made, so this line goes on where it was stopped; --until ends after a stage and leaves the scene for later.
 *
 * The status is `passed` when the scene passed its audit and nothing came out badly, `partial` when it passed but a
 * thing is left out, does not fill its outlines, has a collider that is not its shape or is lost by the gripper it is
 * tied to, or when the recording's grippers were not driven through it (--until scene), `failed` when the audit failed
 * it, and `refused` when the recording, the list or the scene is refused. What friction alone holds is said, and
 * decides nothing. A scene that passed is kept, and with --keep-partial a partial one
 * too: the command that trains a policy on it goes to stderr, and with a record store (--store, else
 * $PI_EMBODIED_DIRS_RECORDS) it is stored as a `scene` record that says what it was made from. --parent names the record
 * of the scene the recording was made in, if that was one.
 *
 * <dir> gets `reconstruction/` (the job's), the scene job's directory `scene/`, and real2sim.json, which is printed at the
 * end (--text: the scene and a line per thing). A run that is refused is printed and leaves no real2sim.json. One that is
 * there is replaced only with --again, which has the scene made and audited anew, or --keep-partial. Exit 1 on a usage
 * error, a job that does not answer, or no scene that was kept.
 */
import { spawn } from "node:child_process";
import { existsSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { auditLine, EXIT_REFUSED, jobReason, readScene, sceneRecord, settleArgs, shellLine, trainArgs } from "../infra/gen-scene.ts"; // biome-ignore format: one line
import { readReconstruction, recordingOf, recordingText, shortfalls } from "../infra/real2sim.ts";
import { readArtifact, writeArtifact } from "../infra/records.ts";
import { jobAt, jobPython } from "../infra/rl-train.ts";

const USAGE = "usage: real2sim.mjs <dir> --recording <dir> --things <list.json> --assets <dir> ...";
/** The job's own words that go to it as they are. */
const JOB = ["sam3", "sam3d", "rounds", "seeds", "keep", "device", "workers", "patience", "until", "again"];

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			...Object.fromEntries(
				["recording", "things", "assets", "corrections", ...JOB, "settle", "penetration", "parent", "python", "store"].map((o) => [
					o,
					{ type: "string" },
				]),
			),
			gripper: { type: "string", multiple: true },
			"keep-partial": { type: "boolean" },
			text: { type: "boolean" },
		},
	});
	if (positionals.length !== 1) throw new Error(USAGE);
	for (const o of ["recording", "things", "assets"]) if (!values[o]?.trim()) throw new Error(`--${o} is missing: ${USAGE}`); // biome-ignore format: one line
	const audit = settleArgs(values);
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();
	const parent = values.parent?.trim();
	if (parent) {
		if (!store) throw new Error("--parent is a record: it needs --store");
		if (readArtifact(store, parent).kind !== "scene") throw new Error(`--parent ${parent} is no scene`);
	}
	const dir = resolve(positionals[0]);
	const summary = join(dir, "real2sim.json");
	if (existsSync(summary) && values.again === undefined && !values["keep-partial"])
		throw new Error(`${summary} already exists: --again <stage> makes the scene anew, and --keep-partial keeps a partial one`); // biome-ignore format: one line
	const { python, env } = jobAt(jobPython(values.python?.trim() || process.env.PI_EMBODIED_REAL2SIM_PYTHON));
	const assets = resolve(values.assets);
	const work = join(dir, "reconstruction");
	const out = join(dir, "scene");
	/** The reason a job refuses, and nothing when it is done. What it says on the way is passed on, and its end kept. */
	const job = (name, args) =>
		new Promise((done, failed) => {
			const ran = spawn(python, ["-m", `pi_embodied_services.${name}`, ...args], { cwd: dir, env, stdio: ["ignore", "ignore", "pipe"] }); // biome-ignore format: one line
			let said = "";
			ran.stderr.setEncoding("utf8").on("data", (text) => {
				process.stderr.write(text);
				said = (said + text).slice(-65536);
			});
			ran.on("error", (e) => failed(new Error(`${python}: ${e.message}`)));
			ran.on("close", (status, signal) => {
				if (status === 0) done(undefined);
				else if (status === EXIT_REFUSED) done(jobReason(said, name));
				else failed(new Error(`the ${name} job exited ${status ?? signal}: ${jobReason(said, name)}`));
			});
		});

	mkdirSync(dir, { recursive: true });
	// One word each, since a value may begin with a dash.
	const given = JOB.filter((o) => values[o] !== undefined).map((o) => `--${o}=${values[o]}`);
	const grippers = (values.gripper ?? []).map((g) => {
		const [name, file] = [g.slice(0, g.indexOf("=")), g.slice(g.indexOf("=") + 1)];
		if (!g.includes("=") || !name || !file) throw new Error(`--gripper ${g}: name the recording's gripper and its file, as right=gripper.json`); // biome-ignore format: one line
		return `--gripper=${name}=${resolve(file)}`;
	});
	const known = values.corrections?.trim() ? [`--corrections=${resolve(values.corrections)}`] : [];
	// What was said of the scene goes before it is made anew, so that a run that is stopped then goes on without --again.
	if (values.again !== undefined)
		for (const old of [summary, ...["scene.json", "scene.xml", "rejected.xml"].map((name) => join(out, name))])
			rmSync(old, { force: true });
	let error = await job("scenes.real2sim", [`--recording=${resolve(values.recording)}`, `--things=${resolve(values.things)}`, ...known, `--store=${assets}`, `--out=${work}`, ...given, ...grippers]); // biome-ignore format: one line
	if (!error && values.until !== undefined && !["scene", "replay"].includes(values.until)) {
		console.error(`${work} is done up to ${values.until}`);
		process.exit(0);
	}
	const read = error ? undefined : readReconstruction(work);
	// An audit that is there is of a run that was stopped after it; that it is of this spec is seen to below.
	if (read && !existsSync(join(out, "scene.json")))
		error = await job("scenes.gen", ["--spec", join(work, read.made.spec.file), "--out", out, "--store", assets, ...audit]); // biome-ignore format: one line
	const result = { status: "refused", error: error ?? null, reasons: [], recording: null, scene: null, record: null, train: null }; // biome-ignore format: one line
	if (read && !error) {
		const scene = readScene(out);
		const a = scene.account;
		// The account is of the spec the reconstruction accounts for, or it is no account of this scene.
		if (a.spec.sha256 !== read.made.spec.sha256)
			throw new Error(`${join(out, "scene.json")} is the account of another spec than ${join(work, read.made.spec.file)}: remove ${out} to have this one audited`); // biome-ignore format: one line
		result.reasons = a.passed ? shortfalls(read) : a.audit.reasons;
		result.status = !a.passed ? "failed" : result.reasons.length ? "partial" : "passed";
		result.recording = recordingOf(read, a);
		result.scene = { dir: "scene", name: a.name, assets: a.assets ?? 0, spec_sha256: a.spec.sha256, xml: a.xml.file, xml_sha256: a.xml.sha256, mujoco: a.mujoco, at_rest: a.audit.at_rest ?? null }; // biome-ignore format: one line
		console.error(`the audit: ${auditLine(a)}`);
		if (result.status === "passed" || (result.status === "partial" && values["keep-partial"])) {
			if (store) {
				const stored = writeArtifact(store, sceneRecord(out, scene, read.made.options, parent ? [parent] : [], result.recording)); // biome-ignore format: one line
				result.record = stored.record.id;
				console.error(`${stored.existed ? "already stored" : "stored"} ${stored.record.id} in ${store}`);
			}
			const trainer = fileURLToPath(new URL("./rl-train.mjs", import.meta.url));
			// Only an interpreter named on this line goes into the command: any other is what rl-train.mjs finds by itself.
			const named = values.python?.trim() || undefined;
			result.train = shellLine(["node", trainer, ...trainArgs(join(dir, "train"), join(out, a.xml.file), named)]);
			console.error(`train on it: ${result.train}`);
		}
	}
	if (result.status !== "refused") writeFileSync(summary, `${JSON.stringify(result, null, 2)}\n`);
	const why = [result.error, ...result.reasons].filter(Boolean);
	console.log(
		values.text
			? [`${result.status}${result.scene ? `: ${result.scene.name}` : ""}${why.length ? ` (${why.join("; ")})` : ""}`, ...(result.recording ? [recordingText(result.recording)] : [])].join("\n") // biome-ignore format: one line
			: JSON.stringify(result, null, 2),
	);
	if (result.train === null) process.exit(1);
} catch (e) {
	console.error(`real2sim: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
