#!/usr/bin/env node
/**
 * annotate.mjs <eval dir | session.jsonl>... [--include-failures] [--parent <record id>]... [--store <dir>]
 * annotate.mjs <input>... --provider rules [--robot <robot> [--space <s>] [--min-length <n>] [--pause <n>] [--python <exe>]]
 * annotate.mjs <input>... --provider model (--model <provider/id> | --replies <dir>) [--wordings <n>] [--keep-cuts]
 *              [--pictures 16] [--tries 3] [--thinking <level>] [--pi <exe>] [--keep <dir>] [...]
 *
 * Recorded episodes as language-labelled segments (src/infra/annotate.ts): each call that acted on the robot with the
 * sentence the planner wrote for it, its outcome and its step range, as one `annotations` record printed as JSON.
 * Only successful episodes are kept unless --include-failures. With a record store (--store, else
 * $PI_EMBODIED_DIRS_RECORDS) the record is stored there and its id goes to stderr; `--parent` names the records the
 * episodes belong to (a `trajectories` record, an `eval_report`). Exit 1 when an input is missing, an eval dir holds
 * no result, or no episode is left.
 *
 * That is the provider `planner`, the default. The other two divide the whole episode into subtasks with keyframes
 * (src/infra/subtasks.ts). `rules` cuts at the gripper's changes, and in raw episodes also where the primitive changes and
 * where the tool stands still. `model` shows a model the episode, its pictures and the rules' cuts, and checks its
 * segments, captions, keyframes and --wordings (0 to 10) other wordings of the instruction; --keep-cuts has it name the
 * rules' segments instead of cutting. The inputs are sessions, or with --robot raw Flywheel episodes (a directory of
 * episode_*), read by the services (`python -m pi_embodied_services.annotate`; --python, else $PI_EMBODIED_RL_PYTHON, else
 * python3; numpy, and pillow for a model's pictures). The pictures go to the model's provider. --keep and --replies are
 * diagnose.mjs's. An export takes the record with export-lerobot --annotations.
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { parseArgs } from "node:util";
import { annotate, annotationsRecord } from "../infra/annotate.ts";
import { ASK_OPTIONS, asker, count } from "../infra/asker.ts";
import { TRIES } from "../infra/episode-view.ts";
import { writeArtifact } from "../infra/records.ts";
import { jobEnv, jobPython } from "../infra/rl-train.ts";
import {
	annotateSubtasks,
	DEFAULT_PICTURES,
	MAX_WORDINGS,
	rawMaterial,
	sessionMaterials,
	subtaskSystem,
	subtasksRecord,
} from "../infra/subtasks.ts";

const USAGE =
	"usage: annotate.mjs <eval dir | session.jsonl | raw episodes>... [--provider planner|rules|model] [--include-failures] [--parent <record id>]... [--store <dir>] ...";
/** The options of the providers that cut subtasks, and those of raw episodes. */
const RAW = ["space", "min-length", "pause", "python"];

/** The raw episodes of `paths`, cut by the services' rules; `frames` is a folder for a model's pictures. */
function rawEpisodes(paths, values, frames, pictures) {
	const args = ["-m", "pi_embodied_services.annotate", "--robot", values.robot];
	for (const k of ["space", "min-length", "pause"]) if (values[k] !== undefined) args.push(`--${k}`, values[k]);
	if (values["include-failures"]) args.push("--include-failures");
	if (frames) args.push("--frames", frames, "--max-frames", String(pictures));
	const ran = spawnSync(jobPython(values.python), [...args, "--", ...paths], {
		env: jobEnv(),
		encoding: "utf8",
		maxBuffer: 1 << 30,
		stdio: ["ignore", "pipe", "inherit"],
	});
	if (ran.error) throw new Error(`the annotation job did not start: ${ran.error.message}`);
	if (ran.status !== 0) throw new Error(`the annotation job exited ${ran.status ?? ran.signal}`);
	return JSON.parse(ran.stdout);
}

function subtasks(paths, values) {
	const provider = values.provider;
	const wordings = count("wordings", values.wordings, 0, MAX_WORDINGS, 0);
	const keepCuts = values["keep-cuts"] === true;
	const unit = values.robot === undefined ? "call" : "step";
	const { model, replies, thinking, pi, tries, pictures, keep } = values;
	const by = asker({ model, replies, thinking, pi, tries, pictures, keep }, subtaskSystem(unit, { wordings, keepCuts }), "the annotator");
	if (provider === "model" && !by) throw new Error("--provider model needs --model <provider/id> or --replies <dir>");
	if (provider === "rules" && (by || wordings || keepCuts))
		throw new Error("--model, --replies, --wordings and --keep-cuts are --provider model's");
	const shown = count("pictures", pictures, 1, 40, DEFAULT_PICTURES);
	const asked = by && { ask: by.ask, tries: count("tries", tries, 1, 5, TRIES), wordings, keepCuts, keep };
	const includeFailures = values["include-failures"] === true;
	const frames = by && unit === "step" ? mkdtempSync(join(tmpdir(), "annotate-")) : null;
	try {
		let materials;
		let skipped;
		/** @type {Record<string, unknown>} */
		let rules = { include_failures: includeFailures };
		if (unit === "step") {
			const out = rawEpisodes(paths, values, frames && join(frames, "frames"), shown);
			materials = out.episodes.map(rawMaterial);
			({ skipped, params: rules } = out);
		} else ({ materials, skipped } = sessionMaterials(paths, { includeFailures, pictures: shown }));
		const body = annotateSubtasks(materials, skipped, asked);
		const how = asked ? { by: by.by, pictures: shown, tries: asked.tries, wordings, keep_cuts: keepCuts } : {};
		return { body, record: subtasksRecord(paths, body, { provider, unit, ...rules, ...how }, values.parent ?? []) };
	} finally {
		if (frames) rmSync(frames, { recursive: true, force: true });
	}
}

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			"include-failures": { type: "boolean" },
			parent: { type: "string", multiple: true },
			store: { type: "string" },
			provider: { type: "string", default: "planner" },
			robot: { type: "string" },
			space: { type: "string" },
			"min-length": { type: "string" },
			pause: { type: "string" },
			python: { type: "string" },
			wordings: { type: "string" },
			"keep-cuts": { type: "boolean" },
			...ASK_OPTIONS,
		},
	});
	if (!positionals.length) throw new Error(USAGE);
	if (!["planner", "rules", "model"].includes(values.provider)) throw new Error(`--provider is planner, rules or model, not ${values.provider}`);
	const planner = values.provider === "planner";
	const stray = planner
		? ["robot", ...RAW, "wordings", "keep-cuts", ...Object.keys(ASK_OPTIONS)].find((k) => values[k] !== undefined)
		: values.robot === undefined && RAW.find((k) => values[k] !== undefined);
	if (stray) throw new Error(planner ? `--${stray} is not the planner provider's: name --provider rules or model` : `--${stray} is for raw episodes: it needs --robot`);
	for (const p of positionals) if (!existsSync(p)) throw new Error(`${p}: no such file or eval dir`);
	const includeFailures = values["include-failures"] === true;
	let body;
	let record;
	if (planner) {
		body = annotate(positionals, { includeFailures });
		record = annotationsRecord(positionals, body, { includeFailures, parents: values.parent ?? [] });
	} else ({ body, record } = subtasks(positionals, values));
	if (!body.episodes.length)
		throw new Error(
			`no episode to annotate (${body.skipped.length} left out: ${[...new Set(body.skipped.map((s) => s.why))].join(", ") || "none read"})`,
		);
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();
	const t = body.totals;
	console.error(
		`${t.episodes} episodes, ${t.segments} segments (${t.labelled} labelled, ${"errors" in t ? `${t.errors} errors` : `${t.keyframes} keyframes`}), ${body.skipped.length} left out`,
	);
	if (store) {
		const { record: kept, existed } = writeArtifact(store, record);
		console.error(`${existed ? "already stored" : "stored"} ${kept.id} in ${store}`);
		console.log(JSON.stringify(kept, null, 2));
	} else console.log(JSON.stringify(record, null, 2));
} catch (e) {
	console.error(`annotate: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
