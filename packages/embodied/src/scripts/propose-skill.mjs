#!/usr/bin/env node
/**
 * propose-skill.mjs <eval dir> --harness <folder> --out <dir> (--model <provider/id> | --replies <dir>)
 *                   [--kind skill|tool] [--samples 1] [--corrections 1] [--thinking <level>] [--pi <exe>] [--python <exe>]
 *                   [--suite <id>] [--store <dir>] [--text]
 *
 * Skills from episodes that succeeded (src/infra/propose-skill.ts). <eval dir> holds the episodes of code-mode runs with
 * --harness <folder>; the proposer reads the programs of the succeeded ones and writes one function that calls the
 * robot's primitives (--kind tool: one that only computes), --samples times (1 to 8). It is a planner model (--model, asked through pi in print mode without
 * tools, extensions, skills or context files: --pi, else $PI_EMBODIED_PI, else pi), or a folder of replies (--replies:
 * `<k>.md`; for a replay, or a run without a model). The services check the form of what it writes and never run it
 * (`utils/tool_check.py`; --python, else $PI_EMBODIED_PYTHON, else python3, with numpy). Every candidate is
 * `<out>/<k>/harness/`, the parent with the skill in tools/; its reply stands beside it, and a refused skill's text is
 * in that reply. The programs go to the model's provider.
 *
 * A reply that is refused (its form, its size, a primitive it may not call) goes back to the proposer with the reason,
 * --corrections times for each candidate (0 to 3); the replies are `<k>/reply.md`, `<k>/reply-1.md`, ... A folder of
 * replies holds a correction as `<k>-1.md`, ..., and none is no error.
 *
 * <out> must not hold a propose.json yet. That account is printed at the end (--text: a few lines). With a record store
 * (--store, else $PI_EMBODIED_DIRS_RECORDS) the parent harness, the dir's eval_report (--suite: the suite's) and every
 * candidate are records; a candidate's parents are the harness and the report. gate.mjs (--kind tool) then compares a
 * candidate with its parent, on episodes that are not the ones shown here. Exit 1 on a usage error, an eval dir whose
 * runs did not read the folder, no succeeded episode with a program, a proposer that does not answer, a Python that
 * cannot check a skill, or no candidate at all.
 */
import { spawnSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { parseArgs } from "node:util";
import { askPi } from "../infra/ask-pi.ts";
import { buildReport, readResults, reportRecord } from "../infra/eval-report.ts";
import { readHarness } from "../infra/harness.ts";
import { snapshotLibrary } from "../infra/libraries.ts";
import { loadSuites } from "../infra/modules/suites.ts";
import { requireParent } from "../infra/propose-harness.ts";
import { correctionPrompt, KINDS, parseSkill, promptDigest, skillError, skillPrompt, skillText, systemPrompt, writeSkill } from "../infra/propose-skill.ts";
import { writeArtifact } from "../infra/records.ts";

const USAGE =
	"usage: propose-skill.mjs <eval dir> --harness <folder> --out <dir> (--model <provider/id> | --replies <dir>) [--samples 1] ...";
const CHECK_MS = 60_000;
const CHECK = "pi_embodied_services.utils.tool_check";
const services = fileURLToPath(new URL("../../../../services/", import.meta.url));

/** The services' description of a skill, or why they refuse it. Its text is read in a folder of its own, and never run. */
function describe(python, tool) {
	const dir = mkdtempSync(join(tmpdir(), "propose-skill-"));
	try {
		writeFileSync(join(dir, `${tool.name}.py`), tool.source);
		const ran = spawnSync(python, ["-m", CHECK, dir], { cwd: services, encoding: "utf8", timeout: CHECK_MS });
		if (ran.status === 0) return JSON.parse(ran.stdout)[0];
		const why = (ran.stderr || "").trim();
		if (ran.status === 1 && why.startsWith("tool `")) return { error: why };
		throw new Error(`${python} -m ${CHECK}: ${ran.error?.message ?? (why.slice(-400) || `exit ${ran.status ?? ran.signal}`)}`);
	} finally {
		rmSync(dir, { recursive: true, force: true });
	}
}

try {
	const { values, positionals } = parseArgs({
		allowPositionals: true,
		options: {
			harness: { type: "string" },
			out: { type: "string" },
			kind: { type: "string" },
			model: { type: "string" },
			replies: { type: "string" },
			samples: { type: "string" },
			corrections: { type: "string" },
			thinking: { type: "string" },
			pi: { type: "string" },
			python: { type: "string" },
			suite: { type: "string" },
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
	const corrections = values.corrections ?? "1";
	if (!/^[0-3]$/.test(corrections)) throw new Error(`--corrections must be a whole number from 0 to 3, not ${corrections}`);
	const kind = values.kind ?? "skill";
	if (!KINDS.includes(kind)) throw new Error(`--kind is ${KINDS.join(" or ")}, not ${kind}`);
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
	const exe = values.python?.trim() || process.env.PI_EMBODIED_PYTHON?.trim() || "python3";
	const python = exe.includes("/") ? resolve(exe) : exe; // it is started in the services' folder
	const store = values.store?.trim() || process.env.PI_EMBODIED_DIRS_RECORDS?.trim();

	const parent = readHarness(values.harness);
	const cells = readResults(evalDir);
	requireParent(cells, parent);
	const { prompt, shown, primitives, succeeded } = skillPrompt(evalDir, cells, parent, kind);
	// Before a model is asked: a Python that cannot check a skill would waste its answer.
	const works = describe(python, { name: "probe", source: 'def probe(robot):\n    """Probe."""\n    robot.stop()\n' });
	if (works.uses?.[0] !== "stop") throw new Error(`${python} -m ${CHECK} does not know skills`);
	let from = null;
	if (store) {
		const report = buildReport(evalDir, suite);
		const { record } = snapshotLibrary(store, "harness", parent.dir);
		if (record.digest !== parent.digest) throw new Error(`${parent.dir} changed while it was read`);
		from = { parent: record.id, report: writeArtifact(store, reportRecord(evalDir, report, [record.id])).record.id };
	}
	mkdirSync(dir, { recursive: true });
	writeFileSync(join(dir, "prompt.md"), `${prompt}\n`);
	/** @type {import("../infra/propose-skill.ts").SkillAccount} */
	const a = {
		kind,
		eval: resolve(evalDir),
		parent: { dir: parent.dir, digest: parent.digest, record: from?.parent ?? null },
		proposer: values.model ? { kind: "model", model: values.model } : { kind: "files", dir: resolve(values.replies) },
		episodes: cells.length,
		succeeded,
		shown,
		primitives,
		prompt_sha256: promptDigest(prompt, kind),
		report: from?.report ?? null,
		candidates: [],
	};
	const save = () => writeFileSync(account, `${JSON.stringify(a, null, 2)}\n`);
	/** The proposer's reply to `ask`; `n` counts the corrections. Null where the folder of replies has none. */
	const answer = (ask, k, n) => {
		if (!values.replies)
			return askPi({ pi, model: values.model, system: systemPrompt(kind), prompt: ask, thinking: values.thinking, who: "the proposer" });
		const file = join(resolve(values.replies), n ? `${k}-${n}.md` : `${k}.md`);
		if (existsSync(file)) return readFileSync(file, "utf8");
		if (k === 0 && n === 0) throw new Error(`${file}: no such reply`);
		return null;
	};
	/** What a reply holds, and why it cannot be a candidate (`error`). */
	const judge = (reply) => {
		const got = parseSkill(reply, parent);
		if ("error" in got) return { error: got.error };
		const described = describe(python, got.tool);
		return {
			error: described.error ?? skillError(described.uses, primitives, kind) ?? null,
			reading: got.reading,
			skill: got.tool.name,
			uses: described.uses ?? null,
			replaces: parent.tools.some((t) => t.name === got.tool.name),
			tool: got.tool,
		};
	};
	for (let k = 0; k < Number(samples); k++) {
		let reply = answer(prompt, k, 0);
		if (reply === null) break;
		const here = join(dir, String(k));
		mkdirSync(here, { recursive: true });
		writeFileSync(join(here, "reply.md"), reply);
		let { tool, ...read } = judge(reply);
		const corrected = [];
		while (read.error && corrected.length < Number(corrections)) {
			const next = answer(correctionPrompt(prompt, reply, read.error), k, corrected.length + 1);
			if (next === null) break;
			corrected.push(read.error);
			reply = next;
			writeFileSync(join(here, `reply-${corrected.length}.md`), reply);
			({ tool, ...read } = judge(reply));
		}
		/** @type {import("../infra/propose-skill.ts").SkillCandidate} */
		const c = { index: k, status: "refused", error: null, corrected, reading: null, skill: null, uses: null, replaces: false, harness: null, digest: null, record: null, ...read }; // biome-ignore format: one record
		if (!c.error) {
			const made = writeSkill(join(here, "harness"), parent, tool);
			const same = a.candidates.find((x) => x.digest === made.digest);
			if (same) c.error = `the same harness as candidate ${same.index}`;
			else {
				Object.assign(c, { status: "proposed", harness: `${k}/harness`, digest: made.digest });
				if (from)
					c.record = snapshotLibrary(store, "harness", made.dir, {
						pipeline: `evo/${kind}`,
						parents: [from.parent, from.report],
					}).record.id;
			}
		}
		a.candidates.push(c);
		save();
		console.error(`candidate ${k}: ${c.status}${c.error ? `: ${c.error}` : ""}`);
	}
	console.log(values.text ? skillText(a) : JSON.stringify(a, null, 2));
	if (!a.candidates.some((c) => c.status === "proposed")) process.exit(1);
} catch (e) {
	console.error(`propose-skill: ${e instanceof Error ? e.message : e}`);
	process.exit(1);
}
