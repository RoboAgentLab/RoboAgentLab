import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import {
	chmodSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	rmSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { readResults } from "../src/infra/eval-report.ts";
import { propose } from "../src/infra/gate.ts";
import { changedTools, readHarness } from "../src/infra/harness.ts";
import { readLibraryRecord } from "../src/infra/libraries.ts";
import { PROMPT_BYTES } from "../src/infra/propose-harness.ts";
import {
	chosen,
	correctionPrompt,
	MAX_EPISODES,
	MAX_PROGRAMS,
	PROGRAM_BYTES,
	parseSkill,
	programs,
	promptDigest,
	SKILL_BYTES,
	skillError,
	skillPrompt,
	skillText,
	systemPrompt,
	writeSkill,
} from "../src/infra/propose-skill.ts";
import { sessionFiles } from "../src/infra/session-files.ts";
import { SYSTEM_PROMPT_ENTRY } from "../src/robot.ts";
import { result } from "./helpers/results.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/propose-skill.mjs", import.meta.url));

type T = { after: (fn: () => void) => void };
const temp = (t: T) => {
	const dir = mkdtempSync(join(tmpdir(), "propose-skill-test-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	return dir;
};
const TOOL = 'def lift(h):\n    """Higher."""\n    return h + 0.1\n';
function harness(dir: string, prompt: string | null = "Look first.\n") {
	mkdirSync(join(dir, "tools"), { recursive: true });
	writeFileSync(join(dir, "harness.json"), '{"flags": {"scripted": true}}');
	if (prompt !== null) writeFileSync(join(dir, "prompt.md"), prompt);
	writeFileSync(join(dir, "tools", "lift.py"), TOOL);
	return readHarness(dir);
}
const user = (text: string) => ({ role: "user", content: [{ type: "text", text }] });
const PICK = [{ name: "pick", args: [[0.1, 0, 0.8]], kwargs: { yaw: 0 }, ms: 5 }];
/** One run_code call and its answer. */
const ran = (id: string, code: string, details: object = {}, tool = "run_code") => [
	{ role: "assistant", content: [{ type: "toolCall", id, name: tool, arguments: { code } }] },
	{
		role: "toolResult",
		toolCallId: id,
		isError: false,
		content: [{ type: "text", text: `${tool}: {"task_language":"stack them"}` }],
		details: { status: "ran", run: { calls: PICK, result: { ok: true } }, ...details },
	},
];
function session(dir: string, messages: unknown[], stamp = "2026-12-23T00-00-00-000Z") {
	const path = join(dir, `${stamp}_s1.jsonl`);
	const lines = [
		{ type: "session", version: 3, id: "s1" },
		...messages.map((message) => ({ type: "message", message })),
	];
	writeFileSync(path, `${lines.map((l) => JSON.stringify(l)).join("\n")}\n{ cut off`);
	return path;
}
function evaluation(dir: string, digest: string, cells: Record<string, { over?: object; messages?: unknown[] }>) {
	for (const [id, { over, messages }] of Object.entries(cells)) {
		const cell = join(dir, id);
		mkdirSync(cell, { recursive: true });
		const r = result({ status: "success", claimed: "success", ...over });
		const context_version = { ...(r.context_version as object), harness_digest: digest };
		writeFileSync(join(cell, "result.json"), JSON.stringify({ ...r, context_version }));
		if (messages) session(cell, messages);
	}
	return dir;
}
const SKILL = 'def fetch(robot, p):\n    """Pick at p."""\n    return robot.pick(p)';
const reply = (skill = SKILL, name = "fetch", reading = "They all pick.") =>
	`<reading>\n${reading}\n</reading>\n<name> ${name} </name>\n<skill>\n${skill}\n</skill>\n`;

test("programs: the ones that ran, each with its own calls and result", (t) => {
	const failed = { calls: [{ name: "place", args: [1], error: "ValueError: too far" }], result: "r".repeat(900) };
	const path = session(temp(t), [
		user("go"),
		...ran("a", "one()"),
		...ran("b", "two()", { status: "error" }),
		...ran("c", "three()", { status: "timeout" }),
		...ran("d", "rehearsed()", {}, "rehearse_code"),
		...ran("e", "four()", { run: failed }),
		ran("f", "never answered()")[0],
	]);
	const got = programs(path);
	assert.deepEqual(got[0], {
		code: "one()",
		calls: [{ text: "pick([0.1,0,0.8], yaw=0)", name: "pick", ok: true }],
		result: '{"ok":true}',
	});
	assert.deepEqual(
		got.map((p) => p.code),
		["one()", "four()"],
	);
	assert.deepEqual(got[1].calls, [{ text: "place(1) failed: ValueError: too far", name: "place", ok: false }]);
	assert.match(got[1].result, /^"r{499} \.\.\. \(cut\)$/);
});

const PROMPT = `TASK: go

PRIMITIVES (low tier):
def look():
    Look.

def pick(p: number[]):
    Pick at p.

    Moves the robot.

def push():
    Push.

SKILLS (these):
def pick(other):
    Not a primitive.
`;

test("chosen: succeeded episodes with a program, one of each task in turn", (t) => {
	const dir = temp(t);
	const one = { messages: ran("a", "one()") };
	const out = evaluation(join(dir, "eval"), "d", {
		...Object.fromEntries(Array.from({ length: 8 }, (_, i) => [`a${i}`, one])),
		b0: { ...one, over: { task: "other" } },
		c0: { ...one, over: { status: "failure" } },
		d0: { messages: [user("tool mode")] },
		e0: {},
	});
	const ids = chosen(out, readResults(out)).map((e) => e.id);
	assert.equal(ids.length, MAX_EPISODES);
	assert.deepEqual(ids.slice(0, 4), ["a0", "b0", "a1", "a2"]);
	const four = Object.fromEntries(["a0", "a1", "b0", "b1", "c0", "c1", "d0", "d1"].map((id) => [id, { ...one, over: { task: id[0] } }])); // biome-ignore format: one line
	const wide = evaluation(join(dir, "wide"), "d", four);
	assert.deepEqual(chosen(wide, readResults(wide)).map((e) => e.id), ["a0", "b0", "c0", "d0", "a1", "b1"]); // biome-ignore format: one line
});

test("the prompt: whole programs, the primitives they called, the tools there are, and a size that fits", (t) => {
	const dir = temp(t);
	const h = harness(join(dir, "h"));
	const long = `x = "${"y".repeat(PROGRAM_BYTES)}"`;
	const failing = { run: { calls: [{ name: "place", args: [], error: "no" }], result: null } };
	const push = { run: { calls: [{ name: "push", args: [] }], result: null } };
	const out = evaluation(join(dir, "eval"), h.digest, {
		a: { messages: [user("Solve it."), ...ran("1", "first()"), ...ran("2", long), ...ran("3", "third()", failing)] },
		b: { over: { status: "failure" }, messages: ran("1", "FAILED()") },
		c: { messages: Array.from({ length: MAX_PROGRAMS + 1 }, (_, i) => ran(`${i}`, `step_${i}()`, push)).flat() },
	});
	session(join(out, "a"), ran("1", "CUT_SHORT()"), "2026-12-22T00-00-00-000Z");
	const cells = readResults(out);
	const { prompt, shown, primitives, succeeded } = skillPrompt(out, cells, h);
	assert.deepEqual([shown, primitives, succeeded], [["a", "c"], ["pick", "push"], 2]);
	assert.match(prompt, /^2 of 3 episodes succeeded\.\nPrimitives a skill may call: pick, push\n/);
	assert.match(prompt, /## lift\ndef lift\(h\):/);
	assert.match(
		prompt,
		/## Succeeded episode 1\nRequest: Solve it\.\nTask: stack them\n\(1 of its programs not shown\)\nProgram 1:\nfirst\(\)\nIts calls: pick\(\[0\.1,0,0\.8\], yaw=0\)\nIts RESULT: \{"ok":true\}\nProgram 2:\nthird\(\)\nIts calls: place\(\) failed: no\nIts RESULT: null\n/,
	);
	assert.doesNotMatch(prompt, /FAILED\(|CUT_SHORT|yyyy|step_0\(/);
	assert.match(prompt, /step_1\(/);
	assert.match(skillPrompt(out, cells, { ...h, tools: [] }).prompt, /\(none yet\)/);
	assert.match(
		skillPrompt(out, cells, h, "tool").prompt,
		/\nPrimitives the programs called, which a tool may not: pick, push\n[\s\S]*Write the reading, the name and the file of the tool\.$/,
	);
	assert.match(systemPrompt("skill"), /Its first parameter is `robot`/);
	assert.match(systemPrompt("tool"), /It only computes/);
	assert.doesNotMatch(systemPrompt("tool"), /robot\.<primitive>|read from the robot/);
	// The documentation of the primitives that were called, from the session's own system prompt; of no other.
	assert.doesNotMatch(prompt, /What the planner was told/);
	const told = { type: "custom", customType: SYSTEM_PROMPT_ENTRY, data: { text: PROMPT } };
	const [file] = sessionFiles(join(out, "c")).slice(-1);
	writeFileSync(file, `${readFileSync(file, "utf8")}\n${JSON.stringify(told)}\n`);
	const documented = skillPrompt(out, cells, h).prompt;
	assert.match(
		documented,
		/may call: pick, push\n\n# What the planner was told of these primitives\ndef pick\(p: number\[\]\):\n {4}Pick at p\.\n\n {4}Moves the robot\.\n\ndef push\(\):\n {4}Push\.\n\n# The functions/,
	);
	assert.doesNotMatch(documented, /def look|def pick\(other/);
	// A tool that fills the prompt leaves out the last episodes first, and then there is no prompt.
	const wide = (bytes: number) => ({ ...h, tools: [{ name: "w", source: "é".repeat(bytes / 2), sha256: "" }] });
	const room = PROMPT_BYTES - Buffer.byteLength(skillPrompt(out, cells, wide(2)).prompt) + 2;
	assert.deepEqual(skillPrompt(out, cells, wide(room - (room % 2))).shown, ["a", "c"]);
	const less = skillPrompt(out, cells, wide(room - (room % 2) + 2));
	// An episode that is not shown gives no primitive.
	assert.deepEqual([less.shown, less.primitives], [["a"], ["pick"]]);
	assert.ok(Buffer.byteLength(less.prompt) <= PROMPT_BYTES);
	assert.throws(() => skillPrompt(out, cells, wide(102_400)), /leave no room for an episode/);
	const none = evaluation(join(dir, "none"), h.digest, { a: { over: { status: "failure" } } });
	assert.throws(() => skillPrompt(none, readResults(none), h), /no episode succeeded: there is nothing/);
	const tools = evaluation(join(dir, "tools"), h.digest, { a: { messages: [user("tool mode")] } });
	assert.throws(() => skillPrompt(tools, readResults(tools), h), /none of the 1 succeeded episodes has a program/);
});

test("parseSkill: a reading, a name and a file, with or without a code fence", (t) => {
	const h = harness(join(temp(t), "h"));
	const got = parseSkill(reply(), h) as { reading: string; tool: { name: string; source: string } };
	assert.deepEqual([got.reading, got.tool.name, got.tool.source], ["They all pick.", "fetch", `${SKILL}\n`]);
	assert.deepEqual(parseSkill(reply(`\`\`\`python\n${SKILL}\n\`\`\``), h), got);
	const why = (text: string) => (parseSkill(text, h) as { error: string }).error;
	assert.match(why("nothing"), /exactly one <reading>/);
	assert.match(why("<reading>r</reading>"), /exactly one <name>/);
	assert.match(why("<reading>r</reading><name>n</name>"), /exactly one <skill>/);
	assert.match(why(reply(SKILL, "../up")), /the name \.\.\/up is no/);
	assert.match(why(reply(TOOL, "lift")), /the parent's lift, unchanged/);
	assert.ok(!("error" in parseSkill(reply("x".repeat(SKILL_BYTES - 1)), h)));
	assert.match(why(reply("x".repeat(SKILL_BYTES))), /8193 bytes: at most 8192/);
	assert.match(skillError(undefined, ["pick"]) as string, /no skill/);
	assert.match(skillError(["pick", "place"], ["pick"]) as string, /^it calls place, which no program shown/);
	assert.equal(skillError(["pick"], ["pick", "place"]), null);
});

test("a candidate is the parent with one more tool, or one replaced", (t) => {
	const dir = temp(t);
	const h = harness(join(dir, "h"), null);
	const { tool } = parseSkill(reply(), h) as { tool: { name: string; source: string; sha256: string } };
	const made = writeSkill(join(dir, "0"), h, tool);
	assert.deepEqual([made.flags, made.prompt], [h.flags, null]);
	assert.equal(readFileSync(join(made.dir, "harness.json"), "utf8"), '{"flags": {"scripted": true}}');
	assert.deepEqual(changedTools(h, made), { changed: ["fetch"], removed: [] });
	const over = writeSkill(join(dir, "1"), h, { ...tool, name: "lift" });
	assert.deepEqual([over.tools.map((x) => x.name), changedTools(h, over).changed], [["lift"], ["lift"]]);
	// `lift_b.py` sorts after `lift.py` by its file, and `lift2.py` too: the order they are read back in.
	const more = writeSkill(join(dir, "2"), writeSkill(join(dir, "3"), h, { ...tool, name: "lift2" }), { ...tool, name: "lift_b" }); // biome-ignore format: one line
	assert.deepEqual(more.tools.map((x) => x.name), ["lift", "lift2", "lift_b"]); // biome-ignore format: one line
	writeFileSync(join(h.dir, "harness.json"), '{"flags": {}}');
	assert.throws(() => writeSkill(join(dir, "4"), h, tool), /changed while it was read/);
});

test("propose-skill.mjs: candidates as folders and records the gate takes, from replies or a model", (t) => {
	const dir = temp(t);
	const h = harness(join(dir, "h"));
	const out = evaluation(join(dir, "eval"), h.digest, {
		a: { messages: [user("pick"), ...ran("1", "pick()")] },
		b: { over: { status: "failure" } },
	});
	const store = join(dir, "store");
	const replies = join(dir, "replies");
	mkdirSync(replies);
	const texts = [reply(), "nothing", reply(), reply("BAD"), reply("USES pick place"), reply("PLAIN"), reply("OTHER", "lift")]; // biome-ignore format: one line
	for (const [i, text] of texts.entries()) writeFileSync(join(replies, `${i}.md`), text);
	// The services' check, stood in for: this suite has no numpy. It throws unless it is started as that is.
	const python = join(dir, "python.mjs");
	writeFileSync(
		python,
		`#!${process.execPath}
import { existsSync, readdirSync, readFileSync } from "node:fs";
const [flag, module, folder] = process.argv.slice(2);
if (flag !== "-m" || module !== "pi_embodied_services.utils.tool_check" || !existsSync("pi_embodied_services")) throw new Error("started wrongly");
const [file] = readdirSync(folder);
const source = readFileSync(folder + "/" + file, "utf8");
const name = file.slice(0, -3);
if (source.includes("BAD")) { console.error("tool \`" + name + "\` does not parse"); process.exit(1); }
const uses = source.startsWith("USES") ? source.trim().split(" ").slice(1) : name === "probe" ? ["stop"] : ["pick"];
console.log(JSON.stringify([{ name, ...(source.includes("PLAIN") ? {} : { uses }) }]));
`,
	);
	chmodSync(python, 0o755);
	const env = { ...process.env, PI_EMBODIED_DIRS_RECORDS: "", PI_EMBODIED_PI: "", PI_EMBODIED_PYTHON: python };
	const run = (...args: string[]) => spawnSync(process.execPath, [SCRIPT, ...args], { encoding: "utf8", env });
	const base = [out, "--harness", h.dir];
	const made = run(...base, "--out", join(dir, "p"), "--replies", replies, "--samples", "8", "--store", store);
	assert.equal(made.status, 0, made.stderr);
	const a = JSON.parse(made.stdout);
	assert.deepEqual(JSON.parse(readFileSync(join(dir, "p", "propose.json"), "utf8")), a);
	assert.deepEqual([a.episodes, a.succeeded, a.shown, a.primitives], [2, 1, ["a"], ["pick"]]);
	assert.deepEqual(
		a.candidates.map((c: { status: string; replaces: boolean }) => [c.status, c.replaces]),
		[
			["proposed", false],
			["refused", false],
			["refused", false],
			["refused", false],
			["refused", false],
			["refused", false],
			["proposed", true],
		],
	);
	const errors = a.candidates.map((c: { error: string | null }) => c.error);
	assert.match(errors[2], /the same harness as candidate 0/);
	assert.match(errors[3], /^tool `fetch` does not parse$/);
	assert.match(errors[4], /it calls place, which no program shown/);
	assert.match(errors[5], /it is no skill/);
	assert.ok(!existsSync(join(dir, "p", "4", "harness")), "a refused skill is in no folder a run could read");
	const [first] = a.candidates;
	const folder = readHarness(join(dir, "p", first.harness));
	assert.deepEqual([folder.digest, folder.tools.map((x) => x.name)], [first.digest, ["fetch", "lift"]]);
	const candidate = readLibraryRecord(store, first.record);
	assert.deepEqual([candidate.digest, candidate.produced_by.pipeline], [first.digest, "evo/skill"]);
	assert.deepEqual([...candidate.parents].sort(), [a.parent.record, a.report].sort());
	const revision = propose(store, {
		kind: "tool",
		parent: a.parent.record,
		candidate: first.record,
		gate: { type: "parent_vs_candidate", episodes: 5, threshold: 0.1 },
	});
	assert.deepEqual([revision.parent, revision.candidate], [a.parent.record, first.record]);
	assert.match(run(...base, "--out", join(dir, "p"), "--replies", replies).stderr, /already exists/);

	const pi = join(dir, "pi");
	writeFileSync(pi, `#!/bin/sh\nfor a in "$@"; do printf '%s\\0' "$a"; done > "${dir}/argv"\ncat "${replies}/0.md"\n`);
	chmodSync(pi, 0o755);
	const asked = run(...base, "--out", join(dir, "m"), "--model", "p/m", "--thinking", "low", "--pi", pi, "--text");
	assert.equal(asked.status, 0, asked.stderr);
	assert.match(asked.stdout, /^1 of 2 episodes succeeded; 1 shown to the proposer\n {2}0: 0\/harness: adds fetch \(pick\): They all pick\./); // biome-ignore format: one line
	const argv = readFileSync(join(dir, "argv"), "utf8").split("\0").slice(0, -1);
	for (const f of ["-p", "--no-session", "--no-tools", "--no-extensions", "--no-skills", "--no-context-files"])
		assert.ok(argv.includes(f), f);
	assert.equal(argv[argv.indexOf("--system-prompt") + 1], systemPrompt("skill"));
	assert.equal(argv[argv.indexOf("--thinking") + 1], "low");
	assert.equal(`${argv.at(-1)}\n`, readFileSync(join(dir, "m", "prompt.md"), "utf8"));

	// Asked for a tool: another prompt, a function without `robot`, and a skill is refused.
	writeFileSync(join(replies, "0.md"), reply("PLAIN", "aim"));
	writeFileSync(join(replies, "1.md"), reply());
	const tool = run(...base, "--kind", "tool", "--out", join(dir, "t"), "--model", "p/m", "--pi", pi, "--store", store);
	assert.equal(tool.status, 0, tool.stderr);
	const told = readFileSync(join(dir, "argv"), "utf8").split("\0");
	assert.equal(told[told.indexOf("--system-prompt") + 1], systemPrompt("tool"));
	const b = JSON.parse(tool.stdout);
	assert.deepEqual([b.kind, b.candidates[0].uses, a.kind], ["tool", null, "skill"]);
	const asks = readFileSync(join(dir, "t", "prompt.md"), "utf8").slice(0, -1);
	assert.match(asks, /which a tool may not: pick\n/);
	assert.equal(b.prompt_sha256, promptDigest(asks, "tool"));
	assert.notEqual(promptDigest(asks, "tool"), promptDigest(asks, "skill"));
	assert.equal(readLibraryRecord(store, b.candidates[0].record).produced_by.pipeline, "evo/tool");
	const both = run(
		...base,
		"--kind",
		"tool",
		"--out",
		join(dir, "t2"),
		"--replies",
		replies,
		"--samples",
		"2",
		"--text",
	);
	assert.match(both.stdout, /0: 0\/harness: adds aim: They all pick\.\n {2}1: refused: it calls pick: it is a skill, and a tool was asked for/); // biome-ignore format: one line
	assert.match(
		run(...base, "--kind", "x", "--out", "x", "--replies", replies).stderr,
		/--kind is skill or tool, not x/,
	);

	// A refused reply goes back with the reason: once unless told otherwise, and the first good one ends it.
	const turns = join(dir, "turns");
	const inTurn = (...texts: string[]) => {
		rmSync(turns, { recursive: true, force: true });
		mkdirSync(turns);
		for (const [i, text] of texts.entries()) writeFileSync(join(turns, `r${i}`), text);
	};
	const pi2 = join(dir, "pi2");
	writeFileSync(pi2, `#!/bin/bash\ncd "${turns}"; n=$(ls | grep -c ^q); printf '%s' "\${@: -1}" > q$n; cat r$n\n`);
	chmodSync(pi2, 0o755);
	const fix = (name: string, ...more: string[]) => {
		const r = run(...base, "--out", join(dir, name), "--model", "p/m", "--pi", pi2, ...more);
		return { status: r.status, err: r.stderr, c: JSON.parse(readFileSync(join(dir, name, "propose.json"), "utf8")).candidates[0], asked: readdirSync(turns).filter((f) => f.startsWith("q")).length }; // biome-ignore format: one line
	};
	inTurn(reply("BAD"), reply(), "unused");
	const fixed = fix("c1", "--store", store);
	assert.deepEqual([fixed.status, fixed.c.status, fixed.c.corrected, fixed.asked], [0, "proposed", ["tool `fetch` does not parse"], 2]); // biome-ignore format: one line
	assert.equal(readFileSync(join(dir, "c1", "0", "reply.md"), "utf8"), reply("BAD"));
	assert.equal(readFileSync(join(dir, "c1", "0", "reply-1.md"), "utf8"), reply());
	assert.equal(fixed.c.digest, first.digest);
	const [q0, q1] = ["q0", "q1"].map((f) => readFileSync(join(turns, f), "utf8"));
	assert.equal(q1, correctionPrompt(q0, reply("BAD"), "tool `fetch` does not parse"));
	assert.ok(q1.startsWith(q0) && q1.includes(reply("BAD").trim()));
	assert.match(
		q1,
		/<\/skill>\n\nIt was refused\. Reason: tool `fetch` does not parse\nWrite all three parts again, [^\n]+$/,
	);
	const long = "x".repeat(16 * 1024 + 1);
	assert.ok(!correctionPrompt("p", long, "why").includes(long));
	inTurn(reply("BAD"), "nothing", reply());
	const still = fix("c2");
	assert.deepEqual([still.status, still.c.status, still.c.corrected.length, still.asked, still.c.skill], [1, "refused", 1, 2, null]); // biome-ignore format: one line
	assert.match(still.c.error, /exactly one <reading>/);
	inTurn(reply("BAD"), "nothing", reply());
	const more = fix("c3", "--corrections", "3", "--text");
	assert.deepEqual([more.c.status, more.c.corrected.length, more.asked], ["proposed", 2, 3]);
	inTurn(reply("BAD"), reply());
	assert.deepEqual([fix("c4", "--corrections", "0").c.corrected, readdirSync(turns).includes("q1")], [[], false]);
	assert.match(skillText({ ...a, candidates: [{ ...first, corrected: ["x", "y"] }] }), /0 \(after 2 corrections\): /);
	const folderOf = join(dir, "folder");
	mkdirSync(folderOf);
	writeFileSync(join(folderOf, "0.md"), reply("BAD"));
	writeFileSync(join(folderOf, "0-1.md"), reply());
	const replayed = run(...base, "--out", join(dir, "c5"), "--replies", folderOf, "--text");
	assert.match(replayed.stdout, /0 \(after 1 correction\): 0\/harness: adds fetch/);

	// A Python that cannot check is found before the model is asked, and nothing is written.
	rmSync(join(dir, "argv"));
	const blind = run(...base, "--out", join(dir, "x"), "--model", "p/m", "--pi", pi, "--python", join(dir, "nowhere"));
	assert.equal(blind.status, 1);
	assert.match(blind.stderr, /nowhere -m pi_embodied_services\.utils\.tool_check: /);
	assert.ok(!existsSync(join(dir, "argv")) && !existsSync(join(dir, "x")));
	writeFileSync(join(replies, "0.md"), "nothing");
	const none = run(...base, "--out", join(dir, "n"), "--replies", replies);
	assert.equal(none.status, 1);
	assert.match(none.stderr, /candidate 0: refused: the reply does not hold exactly one <reading>/);
	writeFileSync(join(h.dir, "prompt.md"), "Edited since.\n");
	assert.match(run(...base, "--out", join(dir, "e"), "--replies", replies).stderr, /did not run with the harness/);
	for (const [args, why] of [
		[["--out", "x"], /name one proposer/],
		[["--out", "x", "--replies", "r", "--model", "p/m"], /name one proposer/],
		[["--out", "x", "--replies", "r", "--thinking", "low"], /--thinking is the model's/],
		[["--out", "x", "--replies", "r", "--samples", "9"], /from 1 to 8, not 9/],
		[["--out", "x", "--replies", "r", "--corrections", "4"], /from 0 to 3, not 4/],
		[["--replies", "r"], /usage/],
	] as const) {
		const r = run(...base, ...args);
		assert.equal(r.status, 1);
		assert.match(r.stderr, why);
	}
});
