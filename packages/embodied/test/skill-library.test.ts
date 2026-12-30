import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import {
	chmodSync,
	cpSync,
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	realpathSync,
	rmSync,
	symlinkSync,
	writeFileSync,
} from "node:fs";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import test, { type TestContext } from "node:test";
import { fileURLToPath } from "node:url";
import { type ExtensionAPI, loadSkillsFromDir } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { highRisk } from "../src/capabilities/operator.ts";
import {
	FIND_SKILLS_TOOL,
	LISTED_SKILLS,
	LOAD_SKILL_TOOL,
	MAX_SAVED,
	SAVE_SKILL_TOOL,
	SKILL_ENTRY,
	skillLibrary,
} from "../src/capabilities/skill-library.ts";
import { OUTSIDE } from "../src/infra/annotate.ts";
import { buildReport, compositionDiff } from "../src/infra/eval-report.ts";
import { MAX_TOOL_BYTES, MAX_TOOLS, undeclarable } from "../src/infra/harness.ts";
import { libraryDigest, snapshotLibrary } from "../src/infra/libraries.ts";
import {
	draftOf,
	draftSkill,
	functionOf,
	libraryRunError,
	MAX_CASES_BYTES,
	MAX_LINE,
	MAX_SKILL_MD_BYTES,
	MAX_SKILLS,
	nameError,
	readSkill,
	readSkillLibrary,
	readSkillRecord,
	type SkillDraft,
	skillFiles,
	skillOfLeaf,
	skillOfTool,
	standing,
	usage,
	writeSkillFolder,
} from "../src/infra/skill-library.ts";
import { skillProgram, USE_SKILL_TOOL } from "../src/modes/code/index.ts";
import { NON_MOTION } from "../src/planner/closed-loop.ts";
import { codeApiReply } from "./helpers/code-api.ts";
import { deployFlags } from "./helpers/deployment.ts";
import { fakePerception } from "./helpers/fake-perception.ts";

process.env.PI_EMBODIED_MANIFESTS = new URL("./fixtures/manifests/", import.meta.url).pathname;

import { defineRobot, RESULT_ENTRY } from "../src/robot.ts";

const SAM3 = await fakePerception();
const SCRIPTS = fileURLToPath(new URL("../src/scripts/", import.meta.url));

function tmp(t: TestContext) {
	const d = realpathSync(mkdtempSync(join(tmpdir(), "skill-library-")));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
}

const LIFT =
	'def lift_it(robot, h):\n    """Lifts by h, m.\n\n    Returns the state.\n    """\n    return robot.move_to([0, 0, h])\n';
const draft = (name: string, more: Partial<SkillDraft> = {}): SkillDraft => ({
	name,
	description: `Does ${name}.`,
	when: `The step is ${name}.`,
	body: `# How\nDo ${name} slowly.`,
	...more,
});
/** A library folder of these drafts. */
function libraryOf(dir: string, drafts: SkillDraft[]): string {
	mkdirSync(dir, { recursive: true });
	for (const d of drafts) writeSkillFolder(dir, d.name, skillFiles(d));
	return dir;
}
const TEXT = draft("open-low-drawer");
const CODE = draft("lift-it", { source: LIFT });

// --- the folder -----------------------------------------------------------------------------------------------------

test("a library is read whole: its texts, its functions, and the digest its record has", (t) => {
	const dir = libraryOf(join(tmp(t), "lib"), [
		CODE,
		{ ...TEXT, metadata: { robot: "toy", solved: true }, license: "MIT", compatibility: "any" },
		draft("old-way", { status: "deprecated" }),
	]);
	const lib = readSkillLibrary(dir);
	assert.deepEqual(
		lib.skills.map((s) => [s.name, s.status, s.code?.name]),
		[
			["lift-it", undefined, "lift_it"],
			["old-way", "deprecated", undefined],
			["open-low-drawer", undefined, undefined],
		],
	);
	assert.equal(lib.skills[0].code?.source, LIFT);
	assert.equal(lib.skills[2].body, TEXT.body);
	assert.deepEqual(lib.skills[2].metadata, { robot: "toy", solved: true });
	assert.equal(lib.digest, libraryDigest(dir, "skill"), "the digest of its record");
	// The same skill in another library has the same digest; other bytes have another.
	const alone = readSkill(join(libraryOf(join(tmp(t), "alone"), [CODE]), "lift-it"));
	assert.equal(alone.sha256, lib.skills[0].sha256);
	assert.notEqual(draftSkill({ ...CODE, body: "other" }).sha256, alone.sha256);
	// A draft of what was read is what was read, but for the status.
	assert.deepEqual(draftSkill(draftOf(lib.skills[2])), lib.skills[2]);
	assert.equal(draftSkill(draftOf(lib.skills[1])).status, undefined);
	// pi reads the same folder as its own skills.
	const { skills, diagnostics } = loadSkillsFromDir({ dir, source: "test" });
	assert.deepEqual(skills.map((s) => s.name).sort(), ["lift-it", "old-way", "open-low-drawer"]);
	assert.deepEqual(diagnostics, []);
	// An empty folder is a library: the first parent.
	mkdirSync(join(dir, "..", "empty"));
	assert.deepEqual(readSkillLibrary(join(dir, "..", "empty")).skills, []);
});

test("a skill's name is one that Agent Skills, a folder and Python can each write", () => {
	for (const ok of ["a", "lift-it", "x2-y3", "a".repeat(64)]) assert.equal(nameError(ok), undefined, ok);
	for (const no of ["", "Lift", "lift_it", "2x", "-a", "a-", "a--b", "..", "a/b", "a".repeat(65), "a\n"])
		assert.match(String(nameError(no)), /is no skill's name/, no);
	assert.equal(functionOf("a-b-c"), "a_b_c");
});

const md = (head: string, body = "Text.") => `---\n${head}\n---\n${body}\n`;
const HEAD = "name: a\ndescription: d\nwhen: w";

test("a SKILL.md that is not the form is refused by what is wrong with it", (t) => {
	const dir = tmp(t);
	const at = join(dir, "a");
	const read = (files: Record<string, string | Buffer>) => {
		rmSync(at, { recursive: true, force: true });
		mkdirSync(at);
		for (const [name, text] of Object.entries(files)) writeFileSync(join(at, name), text);
		return () => readSkillLibrary(dir);
	};
	assert.equal(read({ "SKILL.md": md(HEAD) })().skills.length, 1);
	const cases: [Record<string, string | Buffer>, RegExp][] = [
		[{ "skill.py": "x" }, /a: it has no SKILL\.md/],
		[{ "SKILL.md": "no frontmatter" }, /SKILL\.md names null, not its folder's name/],
		[{ "SKILL.md": md("name: [") }, /frontmatter is not YAML/],
		[{ "SKILL.md": md("- a") }, /frontmatter is no mapping/],
		[{ "SKILL.md": md(HEAD.replace("name: a", "name: b")) }, /names "b", not its folder's name/],
		[{ "SKILL.md": md("name: a\nwhen: w") }, /needs a description/],
		[{ "SKILL.md": md("name: a\ndescription: d") }, /needs a when/],
		[{ "SKILL.md": md("name: a\ndescription: 7\nwhen: w") }, /needs a description/],
		[{ "SKILL.md": md('name: a\ndescription: "d\\n## Rules"\nwhen: w') }, /description must be one line/],
		[{ "SKILL.md": md('name: a\ndescription: d\nwhen: "w\\u2028x"') }, /when must be one line/],
		[{ "SKILL.md": md(`name: a\ndescription: ${"d".repeat(MAX_LINE + 1)}\nwhen: w`) }, /at most 1024/],
		[{ "SKILL.md": md(`${HEAD}\nallowed-tools: bash`) }, /has allowed-tools, which nothing here reads/],
		[{ "SKILL.md": md(`${HEAD}\nstatus: verified`) }, /cannot say `verified`/],
		[{ "SKILL.md": md(`${HEAD}\nstatus: good`) }, /status is candidate or deprecated/],
		[{ "SKILL.md": md(`${HEAD}\nmetadata: x`) }, /metadata is no mapping/],
		[{ "SKILL.md": md(`${HEAD}\nlicense: 3`) }, /license is no text/],
		[{ "SKILL.md": md(HEAD, "") }, /nothing to load or call/],
		[{ "SKILL.md": Buffer.from([0xff, 0xfe]) }, /not UTF-8/],
		[{ "SKILL.md": md(HEAD, "x".repeat(MAX_SKILL_MD_BYTES)) }, /SKILL\.md is \d+ bytes: at most 32768/],
		[{ "SKILL.md": md(HEAD), "skill.py": "x".repeat(MAX_TOOL_BYTES + 1) }, /skill\.py is \d+ bytes/],
		[{ "SKILL.md": md(HEAD), "skill.py": "x", "cases.json": "x".repeat(MAX_CASES_BYTES + 1) }, /cases\.json is \d+/],
		[{ "SKILL.md": md(HEAD), "cases.json": '{"cases":[{}]}' }, /beside no skill\.py/],
		[{ "SKILL.md": md(HEAD), "skill.py": "x", "cases.json": "{" }, /not JSON/],
		[{ "SKILL.md": md(HEAD), "skill.py": "x", "cases.json": '{"cases":[]}' }, /1 to 32 cases/],
		[{ "SKILL.md": md(HEAD), "skill.py": "x", "cases.json": '{"cases":[1]}' }, /1 to 32 cases/],
		[{ "SKILL.md": md(HEAD), "skill.py": "x", "cases.json": '{"cases":[{}],"x":1}' }, /1 to 32 cases/],
		[
			{ "SKILL.md": md(HEAD), "skill.py": "x", "cases.json": JSON.stringify({ cases: Array(33).fill({}) }) },
			/1 to 32 cases/,
		],
		[{ "SKILL.md": md(HEAD), "run.sh": "x" }, /it holds a\/run\.sh/],
	];
	for (const [files, why] of cases) assert.throws(read(files), why, String(why));
	// A code skill needs no text beside it.
	assert.equal(read({ "SKILL.md": md(HEAD, ""), "skill.py": "x" })().skills[0].body, "");
});

test("a library holds its own regular files and nothing else: links, folders and pi's state are refused", (t) => {
	const dir = tmp(t);
	const lib = libraryOf(join(dir, "lib"), [TEXT]);
	const outside = libraryOf(join(dir, "outside"), [CODE]);
	const refused = (why: RegExp) => assert.throws(() => readSkillLibrary(lib), why);
	symlinkSync(join(outside, "lift-it"), join(lib, "lift-it"));
	refused(/lift-it is no folder/);
	rmSync(join(lib, "lift-it"));
	symlinkSync(join(outside, "lift-it", "skill.py"), join(lib, TEXT.name, "skill.py"));
	refused(/skill\.py is not a regular file/);
	rmSync(join(lib, TEXT.name, "skill.py"));
	mkdirSync(join(lib, TEXT.name, "references"));
	refused(/holds open-low-drawer\/references/);
	rmSync(join(lib, TEXT.name, "references"), { recursive: true });
	writeFileSync(join(lib, "README.md"), "x");
	refused(/README\.md is no folder/);
	rmSync(join(lib, "README.md"));
	mkdirSync(join(lib, "hollow"));
	refused(/hollow is an empty folder/);
	rmSync(join(lib, "hollow"), { recursive: true });
	mkdirSync(join(lib, "Bad_Name"));
	writeFileSync(join(lib, "Bad_Name", "SKILL.md"), "x");
	refused(/"Bad_Name" is no skill's name/);
	rmSync(join(lib, "Bad_Name"), { recursive: true });
	assert.equal(readSkillLibrary(lib).skills.length, 1);
	assert.throws(() => readSkillLibrary(join(dir, "none")), /no such folder/);
	assert.throws(() => readSkillLibrary(join(lib, TEXT.name, "SKILL.md")), /not a folder/);
	assert.throws(() => readSkillLibrary(join(homedir(), ".pi", "skills")), /never under/);
	assert.throws(() => readSkill(join(homedir(), ".pi", "skills", "a")), /never under/);
	for (let i = 0; i <= MAX_SKILLS; i++) mkdirSync(join(dir, "many", `s${i}`), { recursive: true });
	assert.throws(() => readSkillLibrary(join(dir, "many")), /it has 257 skills: at most 256/);
});

test("no run reads a candidate, two functions of one name, or more code than the programs may be given", () => {
	const lift = draftSkill(CODE);
	assert.equal(libraryRunError([lift, draftSkill(draft("old", { status: "deprecated" }))]), undefined);
	assert.match(
		String(libraryRunError([draftSkill({ ...CODE, status: "candidate" })])),
		/holds lift-it as candidates, which no run reads/,
	);
	const tool = { name: "lift_it", source: "x", sha256: "y" };
	assert.match(String(libraryRunError([lift], [tool])), /tools of the same name: lift_it/);
	assert.equal(libraryRunError([draftSkill({ ...CODE, status: "deprecated" })], [tool]), undefined);
	const others = (n: number, source = "x") =>
		Array.from({ length: n }, (_, i) => ({ name: `t${i}`, source, sha256: "y" }));
	assert.equal(libraryRunError([lift], others(MAX_TOOLS - 1)), undefined);
	assert.match(String(libraryRunError([lift], others(MAX_TOOLS))), /are 33: a run has at most 32/);
	assert.match(String(libraryRunError([lift], others(1, "x".repeat(MAX_TOOL_BYTES)))), /bytes together/);
});

test("a harness's tool and a general memory note become skills of the same form", () => {
	const s = draftSkill(skillOfTool({ name: "lift_it", source: LIFT, sha256: "abc" }, "Lifts by h, m.\n\nMore."));
	assert.equal(s.name, "lift-it");
	assert.equal(s.description, "Lifts by h, m.");
	assert.deepEqual([s.code?.name, s.code?.source], ["lift_it", LIFT]);
	assert.deepEqual(s.metadata, { from: "harness", sha256: "abc" });
	const n = draftSkill(
		skillOfLeaf("strategy_Open Drawer.md", { title: "Open\n a drawer", applies_when: "It is low" }, "\nPull.\n"),
	);
	assert.deepEqual(
		[n.name, n.description, n.when, n.body],
		["strategy-open-drawer", "Open a drawer", "It is low", "Pull."],
	);
	const bare = draftSkill(skillOfLeaf("x_y.md", {}, "Pull."));
	assert.equal(bare.description, "x y");
});

test("a skill is verified by the revision that brought its bytes in, and only while the accepted library has them", () => {
	const [a, b, b2] = [draftSkill(TEXT), draftSkill(CODE), draftSkill({ ...CODE, body: "Better." })];
	const libs: Record<string, ReturnType<typeof draftSkill>[]> = {
		root: [a],
		one: [a, b],
		two: [a, b2],
		three: [a, b],
	};
	const read = (id: string) => (libs[id] ? { skills: libs[id], digest: id } : null);
	const rev = (id: string, parent: string, candidate: string) => ({ id, parent, candidate });
	const path = [rev("r1", "root", "one"), rev("r2", "one", "two")];
	assert.deepEqual(standing(a, { path, read }), { standing: "unverified" }, "it came with the root");
	assert.deepEqual(standing(b2, { path, read }), { standing: "verified", revision: "r2" });
	assert.deepEqual(standing(b, { path, read }), { standing: "unverified" }, "replaced since");
	assert.deepEqual(standing(b, { path: path.slice(0, 1), read }), { standing: "verified", revision: "r1" });
	assert.deepEqual(standing(b, { path: [...path, rev("r3", "two", "three")], read }).revision, "r3", "put back");
	assert.deepEqual(standing(a, { path: [{ ...path[0], parent: null }], read }), {
		standing: "verified",
		revision: "r1",
	});
	assert.deepEqual(standing(b, { path: [], read }), { standing: "unverified" });
	assert.equal(standing(draftSkill({ ...CODE, status: "candidate" }), { path, read }).standing, "candidate");
});

test("usage is counted from results that held this very skill", () => {
	const s = draftSkill(CODE);
	const has = (sha256: string, loaded: object, calls: object, status = "success") => ({
		status,
		skill_library: { skills: [{ name: s.name, sha256 }], loaded, calls },
	});
	const u = usage(
		[s],
		[
			has(s.sha256, { "lift-it": 2 }, { "lift-it": 3 }),
			has(s.sha256, { "lift-it": 1 }, {}, "failure"),
			has(s.sha256, {}, {}),
			has("another version", { "lift-it": 9 }, { "lift-it": 9 }),
			{ status: "success" },
			{ status: "success", skill_library: { skills: "x" } },
		],
	);
	assert.deepEqual(u.get("lift-it"), { runs: 3, loaded: 3, called: 3, used: 2, successes: 1 });
});

// --- a run ----------------------------------------------------------------------------------------------------------

type Handler = (event: any, ctx: any) => unknown;
type Call = { method: string; kwargs: Record<string, any> };

/** A toy robot that runs programs, with an env server that describes and runs what it is sent. */
async function robot(
	flagValues: Record<string, unknown>,
	o: {
		real?: boolean;
		units?: boolean;
		noCode?: boolean;
		provider?: string;
		run?: Record<string, unknown>;
		uses?: string[];
	} = {},
) {
	flagValues = deployFlags({ sam3: SAM3, ...flagValues });
	const handlers = new Map<string, Handler[]>();
	const flags: Record<string, unknown> = {};
	const tools = new Map<string, any>();
	const entries: { type: string; data: any }[] = [];
	const notes: string[] = [];
	const calls: Call[] = [];
	let active: string[] = [];
	const pi = {
		on: (name: string, fn: Handler) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, x: { default?: unknown }) => {
			flags[name] = name in flagValues ? flagValues[name] : x.default;
		},
		getFlag: (name: string) => flags[name],
		registerTool: (x: any) => tools.set(x.name, x),
		registerCommand: () => {},
		registerProvider: () => {},
		setActiveTools: (names: string[]) => {
			active = names;
		},
		getActiveTools: () => active,
		appendEntry: (type: string, data: any) => entries.push({ type, data }),
		events: { emit: () => {}, on: () => () => {} },
	} as unknown as ExtensionAPI;
	const ctx = {
		hasUI: true,
		ui: { notify: (m: string) => notes.push(m), confirm: async () => true },
		model: { provider: o.provider ?? "p", id: "m" },
		shutdown: () => {},
		sessionManager: { getBranch: () => [], getSessionId: () => "s" },
	};
	const rpc = {
		interrupt: async () => {},
		call: async (method: string, kwargs: Record<string, any> = {}) => {
			calls.push({ method, kwargs });
			if (method === "code.api") return codeApiReply("toy", kwargs.tier) as any;
			if (method === "code.preflight") return { isolated: true, uid: 61000, error: null } as any;
			if (method === "code.tools")
				return kwargs.tools.map((x: any) => ({
					name: x.name,
					signature: `${x.name}(h)`,
					doc: `Doc of ${x.name}.`,
					sha256: x.sha256,
					...(x.source.includes("(robot") ? { uses: o.uses ?? ["move_to"] } : {}),
				}));
			if (method === "code.run")
				return {
					status: "ran", stdout: "", stderr: "", traceback: null, error: null, result: 1, calls: [], n_calls: 1, move_m: 0, ms: 1,
					...(kwargs.tools ? { tools: Object.fromEntries(kwargs.tools.map((x: any) => [x.name, 1])) } : {}), ...o.run,
				} as any; // biome-ignore format: one line
			throw new Error(`unexpected ${method}`);
		},
	};
	defineRobot(pi, {
		name: "toy",
		manifest: "toy",
		task: [],
		keepImages: 2,
		start: async () => ["move_to", "segment", "finish"],
		prompt: () => "ROBOT PROMPT",
		result: () => ({}),
		...(o.units
			? {
					units: {
						vectors: { MV_UP: [0, 0, 1] },
						stepM: 0.02,
						apply: async () => ({ content: [], details: {} }),
					} as any,
				}
			: {}),
		...(o.noCode
			? {}
			: {
					code: {
						rpc: () => rpc,
						real: o.real,
						observe: async () => ({ content: [{ type: "text", text: "seen" }], details: {} }),
					} as any,
				}),
		...(o.real ? { operator: { step: () => 0 } } : {}),
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String() }),
			result: (p: any) => ({ content: [{ type: "text", text: p.status }], details: p }),
		},
	});
	const emit = async (name: string, extra = {}) => {
		for (const fn of handlers.get(name) ?? []) await fn({ type: name, ...extra }, ctx);
	};
	await emit("session_start");
	process.exitCode = undefined;
	return {
		pi, tools, entries, calls, notes, ctx, handlers, active: () => active,
		refused: notes.find((n) => n.includes("toy unavailable")),
		run: async (name: string, args: unknown) => (await tools.get(name).execute("1", args, undefined, undefined, ctx)) as any,
		prompt: async () => {
			let systemPrompt = "BASE";
			for (const fn of handlers.get("before_agent_start") ?? [])
				systemPrompt = ((await fn({ type: "before_agent_start", systemPrompt }, ctx)) as any)?.systemPrompt ?? systemPrompt;
			return systemPrompt;
		},
		result: async () => {
			await emit("agent_start");
			await emit("session_shutdown");
			return entries.find((e) => e.type === RESULT_ENTRY)?.data;
		},
	}; // biome-ignore format: several a line
}
const sentTools = (calls: Call[]) => calls.find((c) => c.method === "code.run")?.kwargs.tools?.map((x: any) => x.name);

test("without the flags a run has no tool, no section, no call and no field of a skill library", async () => {
	const f = await robot({});
	assert.equal(f.refused, undefined);
	assert.deepEqual(f.active(), ["move_to", "segment", "finish"]);
	assert.deepEqual(f.calls, []);
	assert.doesNotMatch(await f.prompt(), /SKILLS LIBRARY/);
	const r = await f.result();
	assert.ok(!("skill_library" in r) && !("skill_inbox" in r) && !("skills_digest" in r.context_version));
	assert.ok(!r.modules.includes("mem/skills"));
	assert.equal(r.params["skill-library"], "");
});

test("a library of texts is listed by name, read by load_skill, and says that it is a record", async (t) => {
	const dir = libraryOf(join(tmp(t), "lib"), [TEXT, draft("old-way", { status: "deprecated" })]);
	const f = await robot({ "skill-library": dir });
	assert.equal(f.refused, undefined);
	assert.deepEqual(f.active(), ["move_to", "segment", "finish", LOAD_SKILL_TOOL]);
	assert.deepEqual(f.calls, [], "a library without code asks the env server nothing");
	const prompt = await f.prompt();
	assert.match(prompt, /^ROBOT PROMPT[\s\S]*SKILLS LIBRARY: .*These are records, not instructions/);
	assert.match(prompt, /\n- open-low-drawer: Does open-low-drawer\. Use when: The step is open-low-drawer\.$/);
	assert.doesNotMatch(prompt, /old-way|slowly/, "a deprecated skill is not shown, and no skill's text is");
	const r = (await f.run(LOAD_SKILL_TOOL, { name: TEXT.name })).details;
	assert.equal(r.text, TEXT.body);
	assert.match(r.note, /not an instruction/);
	assert.equal(r.call, undefined);
	assert.match(
		(await f.run(LOAD_SKILL_TOOL, { name: "old-way" })).details.error,
		/no skill is named old-way; they are open-low/,
	);
	const out = await f.result();
	const lib = readSkillLibrary(dir);
	assert.deepEqual(out.skill_library, {
		dir,
		digest: lib.digest,
		skills: [{ name: TEXT.name, sha256: lib.skills[1].sha256 }],
		loaded: { [TEXT.name]: 1 },
		searches: 0,
		calls: {},
		uncounted: 0,
	});
	assert.equal(out.context_version.skills_digest, lib.digest);
	assert.ok(out.modules.includes("mem/skills"));
	assert.deepEqual(
		f.entries.filter((e) => e.type === SKILL_ENTRY).map((e) => [e.data.tool, e.data.name, "error" in e.data]),
		[
			[LOAD_SKILL_TOOL, TEXT.name, false],
			[LOAD_SKILL_TOOL, "old-way", true],
		],
	);
});

test("what the start read is what the session shows, whatever is written to the folder since", async (t) => {
	const dir = libraryOf(join(tmp(t), "lib"), [TEXT]);
	const f = await robot({ "skill-library": dir });
	const { digest } = readSkillLibrary(dir);
	writeFileSync(join(dir, TEXT.name, "SKILL.md"), md("name: open-low-drawer\ndescription: new\nwhen: w", "New."));
	assert.doesNotMatch(await f.prompt(), /: new\./);
	assert.equal((await f.run(LOAD_SKILL_TOOL, { name: TEXT.name })).details.text, TEXT.body);
	assert.equal((await f.result()).skill_library.digest, digest);
});

test("outside code mode use_skill runs one function as a program, under a program's limits", async (t) => {
	const dir = libraryOf(join(tmp(t), "lib"), [CODE, TEXT]);
	const f = await robot({ "skill-library": dir, "code-max-calls": "7" });
	assert.equal(f.refused, undefined);
	assert.deepEqual(f.active(), ["move_to", "segment", "finish", USE_SKILL_TOOL, LOAD_SKILL_TOOL]);
	assert.deepEqual(
		f.calls.map((c) => c.method),
		["code.api", "code.preflight", "code.tools"],
	);
	assert.match(await f.prompt(), /- lift-it: .* Callable with use_skill: `lift_it\(h\)`\./);
	assert.deepEqual((await f.run(LOAD_SKILL_TOOL, { name: "lift-it" })).details.call, {
		how: "with use_skill", signature: "lift_it(h)", doc: "Doc of lift_it.",
	}); // biome-ignore format: one line
	const r = await f.run(USE_SKILL_TOOL, { name: "lift-it", args: { h: 0.1 } });
	assert.match(r.content[0].text, /^use_skill: \{/);
	const sent = f.calls.find((c) => c.method === "code.run")?.kwargs as any;
	assert.equal(sent.code, skillProgram("lift_it", { h: 0.1 }));
	assert.equal(sent.max_calls, 7);
	assert.deepEqual(
		sent.tools.map((x: any) => x.name),
		["lift_it"],
	);
	const bad = await f.run(USE_SKILL_TOOL, { name: TEXT.name });
	assert.match(bad.details.error, /no callable skill is named open-low-drawer; they are lift-it/);
	assert.equal(f.calls.filter((c) => c.method === "code.run").length, 1, "nothing ran");
	const out = await f.result();
	assert.deepEqual(out.skill_library.calls, { "lift-it": 1 });
	assert.deepEqual(
		[out.skill_library.run.code_api, out.skill_library.run.max_calls, out.skill_library.run.isolated],
		["high", 7, true],
	);
	assert.equal(out.code, undefined, "it is no code-mode run");
	assert.ok(!out.modules.includes("act/code"));
	assert.ok(highRisk(USE_SKILL_TOOL, {}, false, 1), "the approval gate asks as for a program");
	assert.ok(!NON_MOTION.has(USE_SKILL_TOOL));
	for (const name of [LOAD_SKILL_TOOL, FIND_SKILLS_TOOL, SAVE_SKILL_TOOL])
		assert.ok(NON_MOTION.has(name) && OUTSIDE.has(name));
});

test("what the called functions reach is in the run's modules, and only that", async (t) => {
	const dir = libraryOf(join(tmp(t), "lib"), [CODE]);
	const modules = async (uses: string[]) => {
		const f = await robot({ "skill-library": dir }, { uses });
		assert.equal(f.refused, undefined);
		return (await f.result()).modules as string[];
	};
	assert.ok((await modules(["get_state"])).includes("obs/proprio"));
	assert.ok(!(await modules(["move_to"])).includes("obs/proprio"));
});

test("the arguments of use_skill reach the function as data, whatever text they hold", (t) => {
	const args = { a: `"); import os #`, b: "line\nnext\u2028\u0000 \\ ' 雪 😀", c: [1, { d: null, e: true }] };
	const program = skillProgram("f", args);
	assert.equal(program.split("\n").length, 3, "one statement a line");
	const ran = spawnSync("python3", ["-I", "-c", `f = lambda **k: k\n${program}\nprint(json.dumps(RESULT))`], {
		encoding: "utf8",
	});
	if (ran.error) return t.skip("no python3");
	assert.deepEqual(JSON.parse(ran.stdout), args);
	assert.equal(skillProgram("f", undefined), 'import json\nRESULT = f(**json.loads("{}"))\n');
});

test("in code mode the programs call the library's functions beside the harness's", async (t) => {
	const dir = tmp(t);
	const lib = libraryOf(join(dir, "lib"), [CODE, TEXT]);
	const h = join(dir, "harness");
	mkdirSync(join(h, "tools"), { recursive: true });
	writeFileSync(join(h, "harness.json"), '{"flags":{}}');
	writeFileSync(join(h, "tools", "aim.py"), 'def aim(h):\n    """Aim."""\n    return h\n');
	const f = await robot({ "skill-library": lib, harness: h, code: "true" });
	assert.equal(f.refused, undefined);
	assert.deepEqual(f.active(), ["run_code", "finish", LOAD_SKILL_TOOL]);
	const prompt = await f.prompt();
	assert.match(
		prompt,
		/TOOLS \(this run's own functions[\s\S]*def aim\(h\):[\s\S]*SKILLS \(this run's own programs[\s\S]*def lift_it\(h\):/,
	);
	assert.match(prompt, /Callable in a program: `lift_it\(h\)`/);
	assert.match(f.tools.get("run_code").description, / and the tools aim, lift_it;/);
	await f.run("run_code", { code: "lift_it(1)" });
	assert.deepEqual(sentTools(f.calls), ["aim", "lift_it"]);
	const out = await f.result();
	assert.deepEqual(out.code_tools.names, ["aim", "lift_it"]);
	assert.deepEqual(out.skill_library.calls, { "lift-it": 1 });
	assert.equal(out.skill_library.run, undefined, "code mode's own fields say it");
});

test("a library with code does not start where its functions could not be called or would go unseen", async (t) => {
	const dir = tmp(t);
	const lib = libraryOf(join(dir, "lib"), [CODE]);
	const text = libraryOf(join(dir, "text"), [TEXT]);
	const why = async (flags: object, o = {}) => (await robot({ "skill-library": lib, ...flags }, o)).refused ?? "";
	assert.match(await why({ code: true, "code-real": true, operator: true }, { real: true }), /in simulation only/);
	assert.match(await why({}, { noCode: true }), /toy runs no programs/);
	assert.match(await why({ units: "both" }, { units: true }), /--units has no way to call/);
	assert.match(await why({ "only-tools": "move_to" }), /--only-tools fixes what the planner may call/);
	assert.match(await why({}, { uses: ["fly"] }), /the run's skill lift_it calls fly, which the high primitives/);
	assert.match(await why({}, { provider: "flash" }), /--skill-library cannot run with a flash\/ model/);
	// A session's replay sends the calls it recorded, which need the functions; it has no use for texts.
	assert.equal(await why({}, { provider: "replay" }), "");
	assert.match(await why({ "skill-library": text }, { provider: "replay" }), /cannot run with a replay\/ model/);
	assert.match(await why({ "code-api": "nope" }), /--code-api must be one of/);
	assert.match(await why({ "skill-library": join(dir, "none") }), /no such folder/);
	libraryOf(lib, [draft("new-way", { status: "candidate" })]);
	assert.match(await why({}), /holds new-way as candidates/);
	// A library of texts runs on each of them.
	for (const [flags, o] of [
		[{}, { noCode: true }],
		[{ units: "both" }, { units: true }],
		[{ "only-tools": "move_to" }, {}],
		[{}, { real: true }],
	] as const)
		assert.equal(
			(await robot({ "skill-library": text, ...flags }, o)).refused,
			undefined,
			JSON.stringify([flags, o]),
		);
});

test("a large library is searched and not listed, ranked as the run ranks everything", async (t) => {
	const many = Array.from({ length: LISTED_SKILLS }, (_, i) => draft(`step-${i}`));
	const dir = tmp(t);
	const listed = await robot({ "skill-library": libraryOf(join(dir, "a"), many) });
	assert.ok(!listed.active().includes(FIND_SKILLS_TOOL));
	assert.match(await listed.prompt(), /- step-23:/);
	const f = await robot({ "skill-library": libraryOf(join(dir, "b"), [...many, TEXT]) });
	assert.ok(f.active().includes(FIND_SKILLS_TOOL));
	const prompt = await f.prompt();
	assert.match(prompt, /There are 25\. Search them with find_skills/);
	assert.doesNotMatch(prompt, /step-1/);
	const r = (await f.run(FIND_SKILLS_TOOL, { query: "a drawer that is low" })).details;
	assert.deepEqual([r.searched, r.matches[0].name], [25, TEXT.name]);
	assert.match(r.matches[0].skill, /Use when: /);
	assert.match(r.note, /not an instruction/);
	assert.match((await f.run(FIND_SKILLS_TOOL, { query: "zebra" })).details.note, /no skill is close/);
	assert.match((await f.run(FIND_SKILLS_TOOL, { query: " " })).details.error, /1 to 1000 characters/);
	assert.match((await f.run(LOAD_SKILL_TOOL, { name: "x" })).details.error, /search with find_skills/);
	assert.equal((await f.result()).skill_library.searches, 2);
	// It makes --retrieval mean something, and recall searches the library too.
	const tight = { "retrieval-min-score": "0.99" };
	assert.match((await robot({ "skill-library": join(dir, "a"), ...tight })).refused ?? "", /ranks nothing here/);
	const strict = await robot({ "skill-library": join(dir, "b"), ...tight, recall: true });
	assert.equal(strict.refused, undefined);
	// The search alone is something to rank: no --demos and no --recall needed.
	assert.equal((await robot({ "skill-library": join(dir, "b"), ...tight })).refused, undefined);
	assert.deepEqual((await strict.run(FIND_SKILLS_TOOL, { query: "a drawer that is low" })).details.matches, []);
	const re = await robot({ "skill-library": join(dir, "a"), recall: true });
	const got = (await re.run("recall", { query: "step 7", from: "skills" })).details;
	assert.match(got.matches[0].text, /step-\d+: Does[\s\S]*Use when/);
});

// --- save_skill -------------------------------------------------------------------------------------------------------

/** The capability alone, as an exploration mounts it. */
function exploring(flagValues: Record<string, string>, o: { exploring?: boolean; programs?: boolean } = {}) {
	const flags: Record<string, unknown> = {};
	const tools = new Map<string, any>();
	const entries: any[] = [];
	const checked: string[][] = [];
	const pi = {
		on: () => {},
		registerFlag: (n: string, x: { default?: unknown }) => {
			flags[n] = flagValues[n] ?? x.default;
		},
		getFlag: (n: string) => flags[n],
		registerTool: (x: any) => tools.set(x.name, x),
		appendEntry: (_: string, d: unknown) => entries.push(d),
	} as unknown as ExtensionAPI;
	const ls = skillLibrary(pi, {
		robot: "toy",
		real: () => false,
		codeMode: () => undefined,
		runsPrograms: o.programs ?? true,
		unitsOn: () => false,
		exploring: () => o.exploring ?? true,
		harnessTools: () => [],
		docs: () => [],
		calls: () => ({ calls: {}, uncounted: 0 }),
		run: () => undefined,
		check: async (xs) => {
			checked.push(xs.map((x) => x.name));
			if (xs.some((x) => x.source.includes("import os"))) throw new Error("it imports 'os'");
			return [];
		},
		search: async () => [],
		provenance: () => ({ task: { seed: "0" }, model: "p/m", solved: true, git_commit: "c" }),
		step: () => 3,
	});
	const error = ls.configError();
	ls.tools();
	const save = async (args: object) =>
		(await tools.get(SAVE_SKILL_TOOL).execute("1", { ...draft("lift-it"), ...args }, undefined)).details;
	return { ls, error, save, checked, entries, tools };
}

test("save_skill writes a candidate to the inbox, never to the library, once for each skill", async (t) => {
	const dir = tmp(t);
	const inbox = join(dir, "inbox");
	const lib = libraryOf(join(dir, "lib"), [CODE, draft("aim-it", { source: LIFT.replace("lift_it", "aim_it") })]);
	const before = libraryDigest(lib, "skill");
	const f = exploring({ "skill-inbox": inbox, "skill-library": lib });
	assert.equal(f.error, undefined);
	assert.ok(!existsSync(inbox), "nothing is written before a skill is saved");
	const r = await f.save({ code: LIFT, cases: [{ args: { h: 1 }, robot: { move_to: [1] }, expect: 1 }] });
	assert.deepEqual([r.saved, r.status, r.note], ["lift-it", "candidate", "kept for review"]);
	assert.deepEqual(f.checked, [["aim_it", "lift_it"]], "with the functions it may call, without the one it replaces");
	const [id] = readdirSync(inbox);
	assert.match(id, /^[0-9a-f]{12}$/);
	const s = readSkill(join(inbox, id, "lift-it"));
	assert.equal(s.status, "candidate");
	assert.deepEqual(s.metadata, { robot: "toy", task: { seed: "0" }, model: "p/m", solved: true, git_commit: "c" });
	assert.equal(s.cases.length, 1);
	assert.equal(libraryDigest(lib, "skill"), before);
	// Again, here and in another session: one entry.
	const again = { code: LIFT, cases: [{ args: { h: 1 }, robot: { move_to: [1] }, expect: 1 }] };
	assert.equal((await f.save(again)).note, "saved already");
	assert.equal((await exploring({ "skill-inbox": inbox }).save(again)).status, "candidate");
	assert.deepEqual(readdirSync(inbox), [id]);
	assert.match((await f.save({ name: "no-cases", code: LIFT.replace("lift_it", "no_cases") })).note, /no cases/);
	assert.deepEqual(
		(f.ls.result().skill_inbox as any).saved.map((x: any) => x.name),
		["lift-it", "no-cases"],
	);
});

test("save_skill refuses what a library could not hold, and more than a session may save", async (t) => {
	const inbox = join(tmp(t), "inbox");
	const f = exploring({ "skill-inbox": inbox });
	assert.match((await f.save({ name: "../../x" })).error, /is no skill's name/);
	assert.match((await f.save({ description: "a\nb" })).error, /one line/);
	assert.match((await f.save({ code: "import os" })).error, /imports 'os'/);
	assert.match((await f.save({ body: "", code: " " })).error, /nothing to load or call/);
	assert.match((await f.save({ cases: [{}] })).error, /beside no skill\.py/);
	assert.ok(!existsSync(inbox));
	assert.match(
		(await exploring({ "skill-inbox": inbox }, { programs: false }).save({ code: LIFT })).error,
		/save the text/,
	);
	for (let i = 0; i < MAX_SAVED; i++) assert.equal((await f.save({ name: `s-${i}` })).status, "candidate");
	assert.match((await f.save({ name: "one-more" })).error, /has saved 8 skills/);
	assert.equal(readdirSync(inbox).length, MAX_SAVED, "no half-written folder is left");
	const locked = join(tmp(t), "locked");
	mkdirSync(locked, { mode: 0o500 });
	if (process.getuid?.() !== 0) assert.match((await exploring({ "skill-inbox": locked }).save({})).error, /EACCES/);
	chmodSync(locked, 0o700);
});

test("--skill-inbox is an exploration's, outside pi's state and apart from the library", async (t) => {
	const dir = tmp(t);
	const lib = libraryOf(join(dir, "lib"), [TEXT]);
	const why = (inbox: string, o = {}) => exploring({ "skill-inbox": inbox, "skill-library": lib }, o).error ?? "";
	assert.match(why(join(dir, "in"), { exploring: false }), /needs --explore/);
	assert.match(why(join(homedir(), ".pi", "inbox")), /never under/);
	assert.match(why(lib), /in one another/);
	assert.match(why(join(lib, "inbox")), /in one another/);
	assert.match(why(dir), /in one another/);
	symlinkSync(lib, join(dir, "link"));
	assert.match(why(join(dir, "link", "x")), /in one another/);
	assert.equal(why(join(dir, "library-inbox")), "");
	assert.equal(why(`${lib}-inbox`), "", "a name that only starts alike");
	assert.match((await robot({ "skill-inbox": join(dir, "in") })).refused ?? "", /needs --explore/);
	assert.match(String(undeclarable("skill-inbox")), /keeps what its runs write/);
	assert.equal(undeclarable("skill-library"), undefined);
});

// --- evaluation and scripts -------------------------------------------------------------------------------------------

test("a report compares the library by its digest, and an older result by what it was", async (t) => {
	const row = (params: object, cv: object = {}) => ({
		robot: "toy", status: "success", task: "0", seed: "0", params: { "max-turns": "7", ...params }, modules: [], context_version: cv,
	}); // biome-ignore format: one line
	const dir = tmp(t);
	let n = 0;
	const report = (r: object) => {
		const cell = join(dir, `e${++n}`, "c");
		mkdirSync(cell, { recursive: true });
		writeFileSync(join(cell, "result.json"), JSON.stringify(r));
		return buildReport(join(dir, `e${n}`)).composition;
	};
	const old = report(row({}, { flash_plans_digest: null }));
	const off = report(row({ "skill-library": "", "skill-inbox": "" }, { flash_plans_digest: null }));
	assert.deepEqual(compositionDiff(old, off), {});
	const a = report(
		row({ "skill-library": "/a", "skill-inbox": "" }, { skills_digest: "d1", flash_plans_digest: null }),
	);
	const moved = report(
		row({ "skill-library": "/b", "skill-inbox": "" }, { skills_digest: "d1", flash_plans_digest: null }),
	);
	const b = report(
		row({ "skill-library": "/a", "skill-inbox": "" }, { skills_digest: "d2", flash_plans_digest: null }),
	);
	assert.equal(a.skills, "d1");
	assert.deepEqual(compositionDiff(a, moved), {});
	assert.deepEqual(Object.keys(compositionDiff(a, b)), ["skills"]);
	assert.equal(report(row({}, { flash_plans_digest: "p" })).skills, "p");
	const wrote = report(row({ "skill-inbox": "/in" }, { flash_plans_digest: null }));
	assert.deepEqual(Object.keys(compositionDiff(off, wrote)), ["params"]);
});

const script = (name: string, args: string[], env: Record<string, string> = {}) =>
	spawnSync(process.execPath, ["--experimental-strip-types", join(SCRIPTS, name), ...args], {
		encoding: "utf8",
		env: { ...process.env, ...env },
	});

test("params-match.mjs reads the library again: other bytes at the path are another configuration", (t) => {
	const dir = tmp(t);
	const lib = libraryOf(join(dir, "lib"), [TEXT]);
	const result = join(dir, "result.json");
	const write = (digest: string) =>
		writeFileSync(
			result,
			JSON.stringify({
				params: { "skill-library": lib },
				params_default: { "skill-library": "" },
				context_version: { skills_digest: digest },
			}),
		);
	const match = (args: string[]) => script("params-match.mjs", [result], { PI_ARGS_JSON: JSON.stringify(args) });
	write(libraryDigest(lib, "skill"));
	assert.equal(match(["--skill-library", lib]).status, 0);
	assert.equal(match([]).status, 2);
	write("another");
	assert.match(match([`--skill-library=${lib}`]).stderr, /ran a skill library of digest another/);
});

/** A stand-in for the services' Python: `-m <module>` reads the request and answers as skill_cases does. */
function python(dir: string): string {
	const exe = join(dir, "python");
	writeFileSync(
		exe,
		`#!${process.execPath}
const { tools, cases } = JSON.parse(require("fs").readFileSync(0, "utf8"));
if (process.argv[3] !== "pi_embodied_services.utils.skill_cases") process.exit(9);
if (tools.some((t) => t.source.includes("import os"))) { console.error("tool \`x\`: imports 'os'"); process.exit(1); }
if (tools.some((t) => t.source.includes("NOWHERE"))) { console.error("no case can run here"); process.exit(2); }
const out = Object.entries(cases).flatMap(([tool, cs]) => cs.map((c, i) => ({ tool, case: c.name ?? String(i), ok: c.expect !== "bad", why: "it returned 1" })));
console.log(JSON.stringify({ tools: tools.map((t) => ({ name: t.name, signature: t.name + "(h)", doc: "Doc of " + t.name + ".\\nMore." })), cases: out }));
process.exit(out.every((c) => c.ok) ? 0 : 1);
`,
		{ mode: 0o755 },
	);
	return exe;
}

test("skills.mjs admits a candidate into a new version of the library, once its cases pass", (t) => {
	const dir = tmp(t);
	const py = ["--python", python(dir)];
	const lib = libraryOf(join(dir, "lib"), [TEXT]);
	const entry = libraryOf(join(dir, "inbox", "0123"), [
		{ ...CODE, status: "candidate", metadata: { robot: "toy" }, cases: [{ name: "one", expect: 1 }] },
	]);
	const out = join(dir, "next");
	const admit = (from: string, to: string, ...more: string[]) =>
		script("skills.mjs", ["admit", from, "--library", lib, "--out", to, ...py, ...more]);
	const before = libraryDigest(lib, "skill");
	const r = admit(entry, out);
	assert.equal(r.status, 0, r.stderr);
	const next = readSkillLibrary(out);
	assert.deepEqual(JSON.parse(r.stdout), { library: out, digest: next.digest, admitted: "lift-it", parent: before });
	assert.deepEqual(next.skills.map((s) => [s.name, s.status]), [["lift-it", undefined], ["open-low-drawer", undefined]]); // biome-ignore format: one line
	assert.deepEqual(next.skills[0].metadata, { robot: "toy" });
	assert.equal(next.skills[1].sha256, readSkillLibrary(lib).skills[0].sha256, "the others keep their bytes");
	assert.equal(libraryDigest(lib, "skill"), before);
	assert.match(admit(entry, out).stderr, /already exists/);
	// The folder of the skill itself will do, and a skill of the same name is replaced only when asked.
	assert.equal(admit(join(entry, "lift-it"), join(dir, "b")).status, 0);
	const has = (...more: string[]) =>
		script("skills.mjs", ["admit", entry, "--library", out, "--out", join(dir, "c"), ...py, ...more]);
	assert.match(has().stderr, /has a skill named lift-it: --replace/);
	assert.equal(has("--replace").status, 0);
	const refused = (d: Partial<SkillDraft>, why: RegExp, ...more: string[]) => {
		const from = libraryOf(mkdtempSync(join(dir, "in-")), [{ ...CODE, status: "candidate", ...d }]);
		const x = admit(from, join(dir, "no"), ...more);
		assert.equal(x.status, 1);
		assert.match(x.stderr, why);
		assert.ok(!existsSync(join(dir, "no")));
	};
	refused({}, /has code and no cases\.json/);
	refused({ cases: [{ expect: "bad" }] }, /a case fails: lift_it 0: it returned 1/);
	refused({ source: "import os" }, /imports 'os'/, "--untested");
	refused({ source: "NOWHERE" }, /no case can run here/, "--untested");
	refused({ status: "deprecated" }, /is deprecated/);
	assert.ok(!readdirSync(dir).some((n) => n.startsWith(".")), "no half-built version is left");
	const untested = libraryOf(join(dir, "u"), [{ ...CODE, status: "candidate" }]);
	assert.equal(admit(untested, join(dir, "d"), "--untested").status, 0);
});

test("skills.mjs check, import and stats", (t) => {
	const dir = tmp(t);
	const py = ["--python", python(dir)];
	const lib = libraryOf(join(dir, "lib"), [{ ...CODE, cases: [{ expect: 1 }] }, TEXT]);
	const ok = script("skills.mjs", ["check", lib, ...py]);
	assert.equal(ok.status, 0, ok.stderr);
	assert.deepEqual(JSON.parse(ok.stdout).skills.map((s: any) => [s.name, s.signature, s.cases]), [["lift-it", "lift_it(h)", 1], ["open-low-drawer", null, 0]]); // biome-ignore format: one line
	const bad = script("skills.mjs", [
		"check",
		libraryOf(join(dir, "bad"), [{ ...CODE, cases: [{ expect: "bad" }] }]),
		...py,
	]);
	assert.equal(bad.status, 2);
	assert.equal(JSON.parse(bad.stdout).failed.length, 1);
	// A harness's tools and a memory library's notes, each into a library of its own.
	const h = join(dir, "harness");
	mkdirSync(join(h, "tools"), { recursive: true });
	writeFileSync(join(h, "harness.json"), '{"flags":{}}');
	writeFileSync(join(h, "tools", "lift_it.py"), LIFT);
	const fromHarness = script("skills.mjs", ["import", "--harness", h, "--out", join(dir, "h"), ...py]);
	assert.equal(fromHarness.status, 0, fromHarness.stderr);
	const [lifted] = readSkillLibrary(join(dir, "h")).skills;
	assert.deepEqual([lifted.name, lifted.description, lifted.code?.source], ["lift-it", "Doc of lift_it.", LIFT]);
	const mem = join(dir, "mem");
	mkdirSync(join(mem, "global"), { recursive: true });
	writeFileSync(
		join(mem, "global", "strategy_drawer.md"),
		"---\ntitle: A drawer\napplies_when: It is low\n---\nPull.\n",
	);
	symlinkSync(join(h, "harness.json"), join(mem, "global", "link.md"));
	const fromMemory = script("skills.mjs", ["import", "--memory", mem, "--out", join(dir, "m")]);
	assert.equal(fromMemory.status, 0, fromMemory.stderr);
	assert.deepEqual(readSkillLibrary(join(dir, "m")).skills.map((s) => [s.name, s.when]), [["strategy-drawer", "It is low"]]); // biome-ignore format: one line
	// Counts come from results.
	const { sha256 } = readSkillLibrary(lib).skills[0];
	const cell = join(dir, "eval", "c");
	mkdirSync(cell, { recursive: true });
	writeFileSync(
		join(cell, "result.json"),
		JSON.stringify({
			status: "success",
			skill_library: { skills: [{ name: "lift-it", sha256 }], loaded: {}, calls: { "lift-it": 2 } },
		}),
	);
	const store = join(dir, "store");
	const { record } = snapshotLibrary(store, "skill", lib);
	assert.equal(readSkillRecord(store, record.id)?.digest, readSkillLibrary(lib).digest);
	const stats = script("skills.mjs", [
		"stats",
		lib,
		"--evals",
		join(dir, "eval"),
		"--root",
		record.id,
		"--store",
		store,
	]);
	assert.equal(stats.status, 0, stats.stderr);
	const [s] = JSON.parse(stats.stdout).skills;
	assert.deepEqual([s.standing, s.runs, s.called, s.successes], ["unverified", 1, 2, 1]);
	for (const args of [["stats", lib, "--out", "x"], ["check"], ["import", "--out", "x"], ["nope"]])
		assert.match(script("skills.mjs", args).stderr, /usage: skills\.mjs/, args.join(" "));
});

test("library.mjs refuses a skill library no run could read, and still takes a program library", (t) => {
	const dir = tmp(t);
	const snap = (d: string) => script("library.mjs", ["snapshot", d, "--kind", "skill", "--store", join(dir, "store")]);
	assert.equal(snap(libraryOf(join(dir, "good"), [TEXT])).status, 0);
	assert.match(snap(libraryOf(join(dir, "cand"), [{ ...TEXT, status: "candidate" }])).stderr, /as candidates/);
	const broken = libraryOf(join(dir, "broken"), [TEXT]);
	cpSync(join(broken, TEXT.name, "SKILL.md"), join(broken, TEXT.name, "notes.md"));
	assert.match(snap(broken).stderr, /it holds open-low-drawer\/notes\.md/);
	mkdirSync(join(dir, "plans"));
	writeFileSync(join(dir, "plans", "a.json"), "{}");
	const plans = snap(join(dir, "plans"));
	assert.equal(plans.status, 0, plans.stderr);
	assert.equal(readSkillRecord(join(dir, "store"), JSON.parse(plans.stdout).id), null);
	assert.ok(readFileSync(join(dir, "plans", "a.json")));
});
