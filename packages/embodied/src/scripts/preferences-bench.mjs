#!/usr/bin/env node
/**
 * preferences-bench.mjs <scenarios.json> (--replies <file> | --model <provider/id>) [--thinking <level>] [--pi <bin>]
 *                       [--save-replies <file>] [--out <file>]
 *
 * The protocol of TidyBot's text benchmark (src/infra/preferences-bench.ts): per scenario a model summarises a
 * person's seen placements into a rule, then places the unseen objects given that summary, and the script scores the
 * placement accuracy on the unseen objects. The report is printed as JSON (and written to --out).
 *
 * --replies scores recorded replies and calls no model. --model asks pi in print mode, two calls per scenario
 * (--pi, else $PI_EMBODIED_PI, else `pi`), and --save-replies writes what it answered as a replies file, so the same
 * answers can be scored again. A scenario whose call fails (no pi, a non-zero exit, a timeout) is not scored: a call
 * that did not come back is not an answer. The report lists it as failed with the error and says it is partial, and
 * the saved file names it under `failed` with no reply, so the file scored again leaves it out as well.
 *
 * Exit 1 on a usage error, a file of another shape, or a file that cannot be read or written; exit 2 when the report
 * is partial (it is still printed and written).
 */
import { writeFileSync } from "node:fs";
import { parseArgs } from "node:util";
import { askPi } from "../infra/ask-pi.ts";
import { BENCH_SYSTEM, collect, readReplies, readScenarios, score } from "../infra/preferences-bench.ts";

const USAGE =
	"usage: preferences-bench.mjs <scenarios.json> (--replies <file> | --model <provider/id>) [--thinking <level>] [--pi <bin>] [--save-replies <file>] [--out <file>]";
const ASK_S = 300;
try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			replies: { type: "string" },
			model: { type: "string" },
			thinking: { type: "string" },
			pi: { type: "string" },
			"save-replies": { type: "string" },
			out: { type: "string" },
		},
	});
	const model = values.model?.trim();
	if (positionals.length !== 1 || (values.replies === undefined) === (model === undefined || model === ""))
		throw new Error(USAGE);
	if (values.replies !== undefined && (values["save-replies"] || values.thinking || values.pi)) throw new Error(USAGE);
	const scenarios = readScenarios(positionals[0]);
	let report;
	if (values.replies !== undefined) {
		const recorded = readReplies(values.replies, scenarios.file.scenarios);
		report = score(
			scenarios,
			recorded.file.replies,
			{ model: recorded.file.model, mode: "replies", replies_sha256: recorded.sha256 },
			recorded.file.failed,
		);
	} else {
		const pi = values.pi?.trim() || process.env.PI_EMBODIED_PI?.trim() || "pi";
		const ask = (prompt) => askPi({ pi, model, system: BENCH_SYSTEM, prompt, thinking: values.thinking, who: "the model's call", seconds: ASK_S });
		const { replies, failed } = collect(scenarios.file.scenarios, ask);
		for (const [id, why] of Object.entries(failed)) console.error(`preferences-bench: scenario ${id}: ${why}`);
		if (values["save-replies"]) {
			const saved = { model, replies, ...(Object.keys(failed).length ? { failed } : {}) };
			writeFileSync(values["save-replies"], `${JSON.stringify(saved, null, "\t")}\n`);
		}
		report = score(scenarios, replies, { model, mode: "model", replies_sha256: null }, failed);
	}
	const text = JSON.stringify(report, null, 2);
	if (values.out) writeFileSync(values.out, `${text}\n`);
	console.log(text);
	if (report.partial) {
		const { failed, scenarios: scored } = report.totals;
		console.error(
			`preferences-bench: the report is partial: ${failed} of ${failed + scored} scenarios had a model call fail and are not scored`,
		);
		process.exitCode = 2;
	}
} catch (e) {
	console.error(`preferences-bench: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
