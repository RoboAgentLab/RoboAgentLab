#!/usr/bin/env node
/**
 * annotate.mjs <eval dir | session.jsonl>... [--include-failures] [--parent <record id>]... [--store <dir>]
 *
 * Recorded episodes as language-labelled segments (src/infra/annotate.ts): each call that acted on the robot with the
 * sentence the planner wrote for it, its outcome and its step range, as one `annotations` record printed as JSON.
 * Only successful episodes are kept unless --include-failures. With a record store (--store, else
 * $PI_EMBODIED_DIRS_RECORDS) the record is stored there and its id goes to stderr; `--parent` names the records the
 * episodes belong to (a `trajectories` record, an `eval_report`). Exit 1 when an input is missing, an eval dir holds
 * no result, or no episode is left.
 */
import { parseArgs } from "node:util";
import { annotate, annotationsRecord } from "../infra/annotate.ts";
import { writeArtifact } from "../infra/records.ts";

const USAGE =
	"usage: annotate.mjs <eval dir | session.jsonl>... [--include-failures] [--parent <record id>]... [--store <dir>]";
try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			"include-failures": { type: "boolean" },
			parent: { type: "string", multiple: true },
			store: { type: "string" },
		},
	});
	if (!positionals.length) throw new Error(USAGE);
	const includeFailures = values["include-failures"] === true;
	const body = annotate(positionals, { includeFailures });
	if (!body.episodes.length)
		throw new Error(
			`no episode to annotate (${body.skipped.length} left out: ${[...new Set(body.skipped.map((s) => s.why))].join(", ") || "none read"})`,
		);
	const record = annotationsRecord(positionals, body, { includeFailures, parents: values.parent ?? [] });
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();
	const t = body.totals;
	console.error(
		`${t.episodes} episodes, ${t.segments} segments (${t.labelled} labelled, ${t.errors} errors), ${body.skipped.length} left out`,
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
