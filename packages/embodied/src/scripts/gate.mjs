#!/usr/bin/env node
/**
 * gate.mjs: the revision gate (src/infra/gate.ts) over a record store (--store, else $PI_EMBODIED_DIRS_RECORDS).
 *
 *   gate.mjs propose --kind <kind> --candidate <record> [--parent <record>] --gate <type> [--suite <id>]
 *                    [--episodes <n>] [--threshold <x>] [--max-chance <p>] [--regressions-suite <id>] [--feedback <run>]...
 *                    [--allow <field>]... [--metric <name> --better higher|lower] [--max-lost <n>]
 *                    [--validation <name>:<higher|lower>:<threshold>] [--disjoint]
 *   gate.mjs decide <revision> [--evidence <eval_report>]...      exit 0 accepted, 2 rejected, 1 not decided
 *   gate.mjs judge <revision> (--accept | --reject) --by <name> --reason <text> [--evidence <record>]...
 *   gate.mjs show <revision>
 *   gate.mjs list [--kind <kind>] [--decision pending|accepted|rejected]
 *   gate.mjs current --kind <kind> [--root <record>]               the record a run of that kind reads
 *   gate.mjs used <revision> <run>
 *
 * A generated environment (`evo/environment`: a task or scene record) has no parent to beat: `propose --kind
 * environment --candidate <task or scene> --gate train_success --episodes <n> --threshold <rate>`, decided on the
 * report of a policy trained on it (rl-report.mjs --parent <task or scene>).
 *
 * A harness folder's tools (`evo/tool`): `propose --kind tool --parent <harness> --candidate <harness>` for two folders
 * that differ in tools/ alone, decided as a harness revision is, on reports of runs that read each folder; the
 * candidate's must hold a scored episode that called a tool it adds or changes. `current --kind tool` and `current
 * --kind harness` follow the accepted revisions of both kinds, as both change the one record a run reads.
 *
 * `--metric <name> --better higher|lower`: the gate reads the mean of that number over the episodes (env_steps, turns,
 * tool_calls, cost_usd, or one of the episodes' `metrics`, as a training job's task_return) in place of the success
 * rate, and --threshold is in its unit. `--max-lost <n>`: a parent_vs_candidate gate rejects a candidate that fails
 * more than n episodes its parent solved.
 *
 * `--validation loss:lower:0.01` (`--kind weights`, checkpoints of train.mjs): the trainer's validation number must also
 * reach the threshold, or under parent_vs_candidate be that much better than the parent's; alone, with no --episodes and
 * --threshold, it is all a parent_vs_candidate gate reads. `--disjoint`: an evaluation on a task instance the checkpoint
 * was trained on decides nothing (always so for held_out); both sides must name their instances (admit.mjs --with-tasks,
 * eval-report.mjs --instances).
 *
 * Each prints the revision (or list) as JSON; a refusal goes to stderr with exit 1.
 */
import { parseArgs } from "node:util";
import { current, decide, judge, listRevisions, markUsed, propose, readRevision } from "../infra/gate.ts";
import { loadSuites } from "../infra/modules/suites.ts";
import { storeDir } from "../infra/records.ts";

const number = (name, v) => {
	if (v === undefined) return undefined;
	const n = Number(v);
	if (v.trim() === "" || !Number.isFinite(n)) throw new Error(`--${name} ${v} is not a number`);
	return n;
};
const validation = (v) => {
	if (v === undefined) return undefined;
	const parts = v.split(":");
	if (parts.length !== 3) throw new Error(`--validation takes <name>:<higher|lower>:<threshold>, not ${v}`);
	return { name: parts[0], better: parts[1], threshold: number("validation", parts[2]) };
};
const print = (v) => console.log(JSON.stringify(v, null, 2));

try {
	const { values: o, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			store: { type: "string" },
			kind: { type: "string" },
			candidate: { type: "string" },
			parent: { type: "string" },
			gate: { type: "string" },
			suite: { type: "string" },
			episodes: { type: "string" },
			threshold: { type: "string" },
			"max-chance": { type: "string" },
			metric: { type: "string" },
			better: { type: "string" },
			"max-lost": { type: "string" },
			validation: { type: "string" },
			disjoint: { type: "boolean" },
			"regressions-suite": { type: "string" },
			feedback: { type: "string", multiple: true },
			allow: { type: "string", multiple: true },
			evidence: { type: "string", multiple: true },
			accept: { type: "boolean" },
			reject: { type: "boolean" },
			by: { type: "string" },
			reason: { type: "string" },
			decision: { type: "string" },
			root: { type: "string" },
		},
	});
	const [command, ...rest] = positionals;
	const store = storeDir(o.store);
	const one = () => {
		if (rest.length !== 1) throw new Error(`${command} takes one revision id`);
		return rest[0];
	};
	switch (command) {
		case "propose":
			if (!o.kind || !o.candidate || !o.gate) throw new Error("propose needs --kind, --candidate and --gate");
			if ((o.metric === undefined) !== (o.better === undefined))
				throw new Error("--metric and --better (higher or lower) go together");
			print(
				propose(
					store,
					{
						kind: o.kind,
						candidate: o.candidate,
						parent: o.parent ?? null,
						feedback: o.feedback,
						allowed_diff: o.allow,
						gate: {
							type: o.gate,
							suite: o.suite,
							episodes: number("episodes", o.episodes),
							threshold: number("threshold", o.threshold),
							max_chance: number("max-chance", o["max-chance"]),
							metric: o.metric === undefined ? undefined : { name: o.metric, better: o.better },
							max_lost: number("max-lost", o["max-lost"]),
							validation: validation(o.validation),
							disjoint: o.disjoint,
							regressions_suite: o["regressions-suite"],
						},
					},
					{ suites: loadSuites().map((s) => s.id) },
				),
			);
			break;
		case "decide": {
			const r = decide(store, one(), o.evidence ?? []);
			print(r);
			process.exitCode = r.decision === "accepted" ? 0 : 2;
			break;
		}
		case "judge":
			if (o.accept === o.reject) throw new Error("judge takes one of --accept and --reject");
			print(judge(store, one(), { accept: !!o.accept, by: o.by ?? "", reason: o.reason ?? "", evidence: o.evidence }));
			break;
		case "show":
			print(readRevision(store, one()));
			break;
		case "list":
			print(
				listRevisions(store).filter(
					(r) => (!o.kind || r.kind === o.kind) && (!o.decision || r.decision === o.decision),
				),
			);
			break;
		case "current":
			if (!o.kind) throw new Error("current needs --kind");
			print(current(store, o.kind, o.root));
			break;
		case "used":
			if (rest.length !== 2) throw new Error("used takes a revision id and a run");
			print(markUsed(store, rest[0], rest[1]));
			break;
		default:
			throw new Error(`the commands are propose, decide, judge, show, list, current, used${command ? `, not ${command}` : ""}`);
	}
} catch (e) {
	console.error(`gate: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
