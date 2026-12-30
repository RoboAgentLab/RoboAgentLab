#!/usr/bin/env node
/**
 * eval-report.mjs <eval dir> [--suite <id>] [--parent <record id>]... [--instances] [--store <dir>]
 *
 * The eval dir an eval script wrote (its cells' result.json) as one `eval_report` record (src/infra/eval-report.ts),
 * printed as JSON. With a record store (--store, else $PI_EMBODIED_DIRS_RECORDS) it is also stored there and its id
 * goes to stderr. `--parent` names the record the episodes ran with (a memory snapshot, a skill, a harness, a
 * checkpoint): the revision gate (gate.mjs) takes a report as evidence for that record only. `--instances` adds the
 * task each cell's session names to its episode, which the gate compares with what a checkpoint was trained on. Exit 1
 * when the dir mixes compositions, ran another robot than the suite's, or holds no result.
 */
import { parseArgs } from "node:util";
import { buildReport, reportRecord } from "../infra/eval-report.ts";
import { loadSuites } from "../infra/modules/suites.ts";
import { writeArtifact } from "../infra/records.ts";

const USAGE = "usage: eval-report.mjs <eval dir> [--suite <id>] [--parent <record id>]... [--instances] [--store <dir>]";
try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			suite: { type: "string" },
			parent: { type: "string", multiple: true },
			instances: { type: "boolean" },
			store: { type: "string" },
		},
	});
	if (positionals.length !== 1) throw new Error(USAGE);
	let suite;
	if (values.suite !== undefined) {
		const suites = loadSuites();
		suite = suites.find((s) => s.id === values.suite);
		if (!suite) throw new Error(`--suite ${values.suite}: the suites are ${suites.map((s) => s.id).join(", ")}`);
	}
	const report = buildReport(positionals[0], suite, { instances: values.instances });
	const record = reportRecord(positionals[0], report, values.parent ?? []);
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();
	if (store) {
		const { record: kept, existed } = writeArtifact(store, record);
		console.error(`${existed ? "already stored" : "stored"} ${kept.id} in ${store}`);
		console.log(JSON.stringify(kept, null, 2));
	} else console.log(JSON.stringify(record, null, 2));
} catch (e) {
	console.error(`eval-report: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
