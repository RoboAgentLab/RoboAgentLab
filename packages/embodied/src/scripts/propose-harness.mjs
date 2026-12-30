#!/usr/bin/env node
/**
 * propose-harness.mjs <eval dir> --harness <folder> --out <dir> (--model <provider/id> | --replies <dir>)
 *                     [--samples 1] [--thinking <level>] [--pi <exe>] [--suite <id>] [--store <dir>] [--text]
 *                     [--diagnosis <file>]
 *
 * Harness candidates from failed episodes (src/infra/propose-harness.ts). <eval dir> holds the episodes of runs with
 * --harness <folder>; the proposer reads the failed ones and writes why they failed and a new prompt section, --samples
 * times (1 to 8). It is a planner model (--model, asked through pi in print mode without tools, extensions, skills or
 * context files: --pi, else $PI_EMBODIED_PI, else pi), or a folder of replies (--replies: `<k>.md`; for a replay, or a
 * run without a model). Every candidate is `<out>/<k>/harness/`, the parent's flags and tools with the new section; its
 * prompt and reply stand beside it. The episodes' text goes to the model's provider.
 *
 * --diagnosis is a record diagnose.mjs printed of the same eval dir, with --model or --locate: the prompt then also says
 * where each episode failed and whose failure it was. Without it the diagnosis is made here, without either.
 *
 * <out> must not hold a propose.json yet. That account is printed at the end (--text: a few lines). With a record store
 * (--store, else $PI_EMBODIED_DIRS_RECORDS) the parent harness, the dir's eval_report (--suite: the suite's), its
 * diagnosis and every candidate are records; a candidate's parents are the harness and the diagnosis. gate.mjs then
 * compares a candidate with its parent, on episodes that are not the ones shown here. Exit 1 on a usage error, an eval
 * dir whose runs did not read the folder, no failed episode, a proposer that does not answer, or no candidate at all.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { parseArgs } from "node:util";
import { askPi } from "../infra/ask-pi.ts";
import { diagnose, diagnosisRecord } from "../infra/diagnose.ts";
import { buildReport, readResults, reportRecord } from "../infra/eval-report.ts";
import { readHarness } from "../infra/harness.ts";
import { snapshotLibrary } from "../infra/libraries.ts";
import { loadSuites } from "../infra/modules/suites.ts";
import {
	givenDiagnosis,
	parseReply,
	promptDigest,
	proposePrompt,
	proposeText,
	requireParent,
	SYSTEM_PROMPT,
	writeCandidate,
} from "../infra/propose-harness.ts";
import { writeArtifact } from "../infra/records.ts";

const USAGE =
	"usage: propose-harness.mjs <eval dir> --harness <folder> --out <dir> (--model <provider/id> | --replies <dir>) [--samples 1] ...";

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			harness: { type: "string" },
			out: { type: "string" },
			model: { type: "string" },
			replies: { type: "string" },
			samples: { type: "string" },
			thinking: { type: "string" },
			pi: { type: "string" },
			suite: { type: "string" },
			diagnosis: { type: "string" },
			store: { type: "string" },
			text: { type: "boolean" },
		},
	});
	if (positionals.length !== 1 || !values.harness?.trim() || !values.out?.trim()) throw new Error(USAGE);
	if ((values.model === undefined) === (values.replies === undefined))
		throw new Error("name one proposer: --model <provider/id> or --replies <dir>");
	if (values.thinking !== undefined && values.model === undefined) throw new Error("--thinking is the model's: it needs --model");
	const samples = values.samples ?? "1";
	if (!/^[1-8]$/.test(samples)) throw new Error(`--samples must be a whole number from 1 to 8, not ${samples}`);
	let suite;
	if (values.suite !== undefined) {
		const suites = loadSuites();
		suite = suites.find((s) => s.id === values.suite);
		if (!suite) throw new Error(`--suite ${values.suite}: the suites are ${suites.map((s) => s.id).join(", ")}`);
	}
	const evalDir = positionals[0];
	const dir = resolve(values.out);
	const account = join(dir, "propose.json");
	if (existsSync(account)) throw new Error(`${account} already exists: a proposal never overwrites another's`);
	const pi = values.pi?.trim() || process.env.PI_EMBODIED_PI?.trim() || "pi";
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();

	const parent = readHarness(values.harness);
	requireParent(readResults(evalDir), parent);
	const fresh = diagnose(evalDir);
	const given = values.diagnosis === undefined ? null : givenDiagnosis(values.diagnosis, fresh);
	const body = given?.body ?? fresh;
	const { prompt, shown } = proposePrompt(evalDir, body, parent);
	let from = null;
	if (store) {
		const report = buildReport(evalDir, suite);
		const { record } = snapshotLibrary(store, "harness", parent.dir);
		if (record.digest !== parent.digest) throw new Error(`${parent.dir} changed while it was read`);
		const evaluated = writeArtifact(store, reportRecord(evalDir, report, [record.id]));
		const diagnosis = writeArtifact(store, diagnosisRecord(evalDir, body, [evaluated.record.id], given?.produced_by.params.origins));
		from = { parent: record.id, diagnosis: diagnosis.record.id };
	}
	mkdirSync(dir, { recursive: true });
	writeFileSync(join(dir, "prompt.md"), `${prompt}\n`);
	/** @type {import("../infra/propose-harness.ts").ProposeAccount} */
	const a = {
		eval: resolve(evalDir),
		parent: { dir: parent.dir, digest: parent.digest, record: from?.parent ?? null },
		proposer: values.model ? { kind: "model", model: values.model } : { kind: "files", dir: resolve(values.replies) },
		episodes: body.episodes,
		failed: body.diagnosed.filter((e) => e.status === "failure").length,
		shown,
		prompt_sha256: promptDigest(prompt),
		diagnosis: from?.diagnosis ?? null,
		candidates: [],
	};
	const save = () => writeFileSync(account, `${JSON.stringify(a, null, 2)}\n`);
	for (let k = 0; k < Number(samples); k++) {
		let reply;
		if (values.replies) {
			const file = join(resolve(values.replies), `${k}.md`);
			if (!existsSync(file)) {
				if (k === 0) throw new Error(`${file}: no such reply`);
				break;
			}
			reply = readFileSync(file, "utf8");
		} else {
			reply = askPi({ pi, model: values.model, system: SYSTEM_PROMPT, prompt, thinking: values.thinking, who: "the proposer" });
		}
		const here = join(dir, String(k));
		mkdirSync(here, { recursive: true });
		writeFileSync(join(here, "reply.md"), reply);
		/** @type {import("../infra/propose-harness.ts").Candidate} */
		const c = { index: k, status: "refused", error: null, reading: null, harness: null, digest: null, record: null };
		const got = parseReply(reply, parent);
		if ("error" in got) c.error = got.error;
		else {
			c.reading = got.reading;
			const made = writeCandidate(join(here, "harness"), parent, got.section);
			const same = a.candidates.find((x) => x.digest === made.digest);
			if (same) c.error = `the same harness as candidate ${same.index}`;
			else {
				Object.assign(c, { status: "proposed", harness: `${k}/harness`, digest: made.digest });
				if (from)
					c.record = snapshotLibrary(store, "harness", made.dir, {
						pipeline: "evo/harness",
						parents: [from.parent, from.diagnosis],
					}).record.id;
			}
		}
		a.candidates.push(c);
		save();
		console.error(`candidate ${k}: ${c.status}${c.error ? `: ${c.error}` : ""}`);
	}
	console.log(values.text ? proposeText(a) : JSON.stringify(a, null, 2));
	if (!a.candidates.some((c) => c.status === "proposed")) process.exit(1);
} catch (e) {
	console.error(`propose-harness: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
