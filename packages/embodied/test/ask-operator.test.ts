import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test, { type TestContext } from "node:test";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { ASK_OPERATOR_TOOL, optionIndex } from "../src/capabilities/ask-operator.ts";
import { OPERATOR_ENTRY } from "../src/capabilities/operator.ts";
import { buildReport, compositionDiff } from "../src/infra/eval-report.ts";
import { undeclarable } from "../src/infra/harness.ts";
import { parseOperatorAnswers, readOperatorAnswers, scriptedAnswer } from "../src/infra/operator-answers.ts";
import { NON_MOTION } from "../src/planner/closed-loop.ts";
import { defineRobot, RESULT_ENTRY } from "../src/robot.ts";
import { deployFlags } from "./helpers/deployment.ts";

const NOT_RECORDED = ["ask-operator", "operator-answers"];

function tmp(t: TestContext) {
	const d = realpathSync(mkdtempSync(join(tmpdir(), "ask-operator-")));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
}
function put(dir: string, value: unknown, name = "answers.json") {
	const file = join(dir, name);
	writeFileSync(file, typeof value === "string" ? value : JSON.stringify(value));
	return file;
}

type Dialog = { kind: "select" | "input"; title: string; options?: string[]; signal: AbortSignal };
/**
 * A toy robot through defineRobot with a stand-in UI: `reply` answers each dialog (undefined: dismissed; "wait": never
 * answered). `operator`: the robot has the operator flow, as LIBERO and the real robots do.
 */
async function toy(
	values: Record<string, unknown>,
	o: { hasUI?: boolean; reply?: (d: Dialog) => string | undefined; operator?: boolean; provider?: string } = {},
) {
	const handlers = new Map<string, ((e: any, c: any) => any)[]>();
	const flags: Record<string, unknown> = {};
	const given = deployFlags(values);
	const entries: { type: string; data: any }[] = [];
	const tools = new Map<string, any>();
	const commands = new Map<string, any>();
	const dialogs: Dialog[] = [];
	const widgets: (string[] | undefined)[] = [];
	const notes: string[] = [];
	let active: string[] = [];
	const pi = {
		on: (name: string, fn: any) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, spec: { default?: unknown }) => {
			flags[name] = name in given ? given[name] : spec.default;
		},
		getFlag: (name: string) => (name in flags ? flags[name] : given[name]),
		registerProvider: () => {},
		registerTool: (tool: any) => tools.set(tool.name, tool),
		registerCommand: (name: string, c: any) => {
			assert.ok(!commands.has(name), `/${name} is registered once`);
			commands.set(name, c);
		},
		setActiveTools: (names: string[]) => {
			active = names;
		},
		getActiveTools: () => active,
		getThinkingLevel: () => "off",
		appendEntry: (type: string, data: any) => entries.push({ type, data }),
		events: { emit: () => {}, on: () => () => {} },
	} as unknown as ExtensionAPI;
	const show = (d: Dialog) => {
		dialogs.push(d);
		const answer = o.reply?.(d);
		return answer === "wait" ? new Promise<undefined>(() => {}) : Promise.resolve(answer);
	};
	const ctx = {
		hasUI: o.hasUI ?? true,
		cwd: "/",
		ui: {
			notify: (text: string) => notes.push(text),
			setWidget: (_key: string, lines?: string[]) => widgets.push(lines),
			select: (title: string, options: string[], opts: { signal: AbortSignal }) =>
				show({ kind: "select", title, options, signal: opts.signal }),
			input: (title: string, _text: string, opts: { signal: AbortSignal }) =>
				show({ kind: "input", title, signal: opts.signal }),
		},
		model: { provider: o.provider ?? "p", id: "m" },
		sessionManager: { getBranch: () => [], getSessionId: () => "s" },
		abort: () => {},
		shutdown: () => {},
		waitForIdle: async () => {},
	};
	const error = console.error;
	console.error = (...a: unknown[]) => notes.push(a.map(String).join(" "));
	try {
		defineRobot(pi, {
			name: "toy",
			task: ["task", "seed"],
			keepImages: 1,
			prompt: () => "TOY PROMPT",
			start: async () => ["finish"],
			result: () => ({}),
			...(o.operator ? { operator: { step: () => 7 } } : {}),
			finish: {
				description: "finish",
				parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
				result: (p) => ({ content: [{ type: "text", text: p.status }], details: p }),
			},
		});
		for (const fn of handlers.get("session_start") ?? []) await fn({ type: "session_start" }, ctx);
	} finally {
		console.error = error;
		process.exitCode = undefined;
	}
	const emit = async (name: string) => {
		for (const fn of handlers.get(name) ?? []) await fn({ type: name }, ctx);
	};
	const ask = async (args: Record<string, unknown>, signal?: AbortSignal): Promise<any> => {
		const r = await tools.get(ASK_OPERATOR_TOOL).execute("1", args, signal, undefined, ctx);
		assert.equal(r.content[0].text, JSON.stringify(r.details), "the planner reads the details as text");
		return r.details;
	};
	return {
		ask,
		emit,
		tools,
		commands,
		dialogs,
		widgets,
		notes,
		ctx,
		active: () => active,
		refused: notes.find((l) => l.includes("toy unavailable") || l.includes("[toy] unavailable")),
		asked: () => entries.filter((e) => e.type === OPERATOR_ENTRY).map((e) => e.data),
		result: async () => {
			await emit("agent_start");
			await emit("session_shutdown");
			return entries.find((e) => e.type === RESULT_ENTRY)?.data;
		},
	};
}
/** Until the open request shows its widget; returns the id in its hint. */
async function requestId(f: { widgets: (string[] | undefined)[] }) {
	for (let i = 0; i < 200 && !f.widgets.at(-1); i++) await new Promise((r) => setTimeout(r, 5));
	const id = /\/operator ([0-9a-f]{12}) <answer>/.exec(f.widgets.at(-1)?.[1] ?? "")?.[1];
	assert.ok(id, "the widget names the request");
	return id;
}

test("without --ask-operator a run is what it was: no tool, no command, no field, no module", async () => {
	const f = await toy({ task: "a", seed: "1" });
	assert.equal(f.refused, undefined);
	assert.ok(!f.tools.has(ASK_OPERATOR_TOOL) && !f.active().includes(ASK_OPERATOR_TOOL));
	assert.ok(!f.commands.has("operator"));
	const r = await f.result();
	for (const k of ["operator_questions", "person_answered", "extras"]) assert.ok(!(k in r), k);
	assert.ok(!("operator_answers_digest" in r.context_version));
	assert.ok(!r.modules.includes("loop/human"));
	assert.deepEqual([r.params["ask-operator"], r.params["operator-answers"]], [false, ""]);
});

test("a person answers: an open question, one of the options, and in their own words", async () => {
	const replies = ["  the red one ", "the blue mug", undefined];
	const f = await toy({ "ask-operator": true, task: "a", seed: "1" }, { reply: () => replies.shift() });
	assert.equal(f.refused, undefined, f.notes.join("\n"));
	assert.ok(f.active().includes(ASK_OPERATOR_TOOL));
	assert.deepEqual(await f.ask({ question: " Which\n mug? " }), { answer: "the red one" });
	const options = ["the red mug", "the blue mug"];
	assert.deepEqual(await f.ask({ question: "Which mug?", options }), { answer: "the blue mug", option_index: 1 });
	// Dismissed: the request stays open, and /operator answers it with something that is no option.
	const open = f.ask({ question: "Which mug?", options });
	const id = await requestId(f);
	await f.commands.get("operator").handler("000000000000 no", f.ctx);
	assert.match(f.notes.at(-1) ?? "", /No matching operator request/);
	await f.commands.get("operator").handler(`${id} neither, the green one`, f.ctx);
	assert.deepEqual(await open, { answer: "neither, the green one", option_index: null });
	assert.deepEqual(
		f.dialogs.map((d) => [d.kind, d.title, d.options]),
		[
			["input", "The agent asks: Which mug?", undefined],
			["select", "The agent asks: Which mug?", options],
			["select", "The agent asks: Which mug?", options],
		],
	);
	assert.ok(
		f.dialogs.every((d) => d.signal.aborted),
		"every dialog is closed with its request",
	);
	assert.equal(f.widgets.at(-1), undefined);
	const [first, second, third] = f.asked();
	assert.deepEqual(
		[first.kind, first.question, first.answer, first.source, "options" in first, "option_index" in first],
		["question", "Which mug?", "the red one", "person", false, false],
	);
	assert.deepEqual([second.options, second.option_index, third.option_index], [options, 1, null]);
	const r = await f.result();
	assert.deepEqual(r.operator_questions, { asked: 3, answered: 3, source: "person" });
	assert.equal(r.person_answered, true);
	assert.deepEqual(r.extras, ["ask-operator"]);
	assert.ok(r.modules.includes("loop/human"));
	assert.ok(!("operator_answers_digest" in r.context_version));
	// An answer is no verdict: nothing says that a person judged the run.
	for (const k of ["operator_verdict", "operator_finished", "verdict_source"]) assert.ok(!r[k], k);
});

test("a question that cannot be asked is refused before anyone is asked", async () => {
	const f = await toy({ "ask-operator": true, task: "a", seed: "1" });
	for (const [args, why] of [
		[{ question: "  " }, /question must be non-empty/],
		[{ question: "x".repeat(1001) }, /over 1000 characters/],
		[{ question: "q", options: [] }, /options must be 2 to 10/],
		[{ question: "q", options: ["a"] }, /options must be 2 to 10/],
		[{ question: "q", options: Array.from({ length: 11 }, (_, i) => `o${i}`) }, /options must be 2 to 10/],
		[{ question: "q", options: ["a", " "] }, /each option must be a text/],
		[{ question: "q", options: ["a", "x".repeat(201)] }, /each option must be a text/],
		[{ question: "q", options: ["The mug", "the  mug"] }, /options must differ/],
	] as const)
		assert.match((await f.ask(args as Record<string, unknown>)).error, why);
	assert.deepEqual([f.dialogs.length, f.asked().length], [0, 0]);
	const r = await f.result();
	assert.deepEqual([r.operator_questions.asked, r.person_answered], [0, false]);
	assert.ok(r.modules.includes("loop/human"), "the module is the configuration's, asked or not");
});

test("without a UI and without a script the call fails at once, and the run goes on", async () => {
	const f = await toy({ "ask-operator": true, task: "a", seed: "1" }, { hasUI: false });
	assert.equal(f.refused, undefined);
	assert.match(
		(await f.ask({ question: "Which mug?" })).error,
		/^no operator is here to answer \(the run has no UI\)/,
	);
	const [e] = f.asked();
	assert.equal(e.source, "none");
	assert.ok(!("answer" in e));
	const r = await f.result();
	assert.deepEqual(r.operator_questions, { asked: 1, answered: 0, source: "person" });
	assert.equal(r.person_answered, false);
});

test("an abort ends the wait, before it began too; one request is open at a time; the session's end leaves no wait", async () => {
	const f = await toy({ "ask-operator": true, task: "a", seed: "1" }, { reply: () => "wait" });
	await assert.rejects(f.ask({ question: "q" }, AbortSignal.abort()), /^Error: operator request cancelled$/);
	assert.equal(f.dialogs.length, 0);
	const stop = new AbortController();
	const open = f.ask({ question: "q" }, stop.signal);
	await requestId(f);
	await assert.rejects(f.ask({ question: "another" }), /another operator request is pending/);
	stop.abort();
	await assert.rejects(open, /^Error: operator request cancelled$/);
	assert.ok(f.dialogs[0].signal.aborted);
	const last = f.ask({ question: "q" });
	await requestId(f);
	await f.emit("session_shutdown");
	assert.match((await last).error, /the operator gave no answer/);
	assert.ok(f.asked().every((e) => e.source === "none" && typeof e.error === "string"));
	assert.equal(f.asked().length, 4);
});

test("a dialog that fails is the call's error, and the next question can be asked", async () => {
	let n = 0;
	const f = await toy(
		{ "ask-operator": true, task: "a", seed: "1" },
		{
			reply: () => {
				if (n++ === 0) throw new Error("the client is gone");
				return "yes";
			},
		},
	);
	await assert.rejects(f.ask({ question: "q" }), /the client is gone/);
	assert.deepEqual(await f.ask({ question: "q" }), { answer: "yes" });
	// Another session of the same process counts from none.
	await f.emit("session_start");
	assert.deepEqual((await f.result()).operator_questions, { asked: 0, answered: 0, source: "person" });
});

test("beside --operator: one /operator command, /done answers no question, and a terminal verdict ends the wait", async () => {
	const f = await toy(
		{ "ask-operator": true, operator: true, task: "a", seed: "1" },
		{ operator: true, reply: () => "wait" },
	);
	assert.equal(f.refused, undefined, f.notes.join("\n"));
	assert.ok(f.active().includes("request_operator_verdict") && f.active().includes(ASK_OPERATOR_TOOL));
	const open = f.ask({ question: "q" });
	// Handled here: the verdict below rejects it before it is awaited.
	const ended = assert.rejects(open, /operator submitted a terminal verdict/);
	await requestId(f);
	await f.commands.get("done").handler("", f.ctx);
	await f.commands.get("continue").handler("", f.ctx);
	assert.match(f.notes.at(-1) ?? "", /no pending verdict request/);
	await f.commands.get("failure").handler("", f.ctx);
	await ended;
	await assert.rejects(f.ask({ question: "q" }), /operator submitted a terminal verdict/);
	assert.equal(f.dialogs.length, 1);
	assert.equal(f.asked().find((e) => e.kind === "question").step, 7);
	const r = await f.result();
	assert.deepEqual([r.operator_verdict, r.person_answered], ["failure", false]);
});

test("a request_operator_verdict dialog goes through the same channel as before", async () => {
	const replies = ["success", " neatly done "];
	const f = await toy({ operator: true, task: "a", seed: "1" }, { operator: true, reply: () => replies.shift() });
	const r = await f.tools.get("request_operator_verdict").execute("1", {}, undefined, undefined, f.ctx);
	assert.deepEqual([r.details.status, r.details.operator_notes], ["success", "neatly done"]);
	assert.deepEqual(f.dialogs[0].options, ["success", "failure", "continue", "abort"]);
	assert.match(f.widgets[0]?.[1] ?? "", /; \/success, \/failure or \/abort ends\.$/);
});

const SCRIPT = {
	source: "hand-written",
	answers: [
		{ pattern: "which .*mug", answer: "the red mug" },
		{ question: "Which mug do you mean?", answer: "the blue mug", task: { task: "a" } },
		{ question: "Which mug do you mean?", answer: "the green mug", task: { task: "b", seed: 1 } },
	],
};

test("a script answers in the person's place, with a UI or without, and the person is never asked", async (t) => {
	const file = put(tmp(t), SCRIPT);
	for (const hasUI of [true, false]) {
		const f = await toy({ "ask-operator": true, "operator-answers": file, task: "a", seed: "1" }, { hasUI });
		assert.equal(f.refused, undefined, f.notes.join("\n"));
		const options = ["The Blue Mug", "the red mug"];
		// The exact question comes before the pattern listed first; the planner is not told that a script answered.
		assert.deepEqual(await f.ask({ question: "Which  mug do you mean?", options }), {
			answer: "the blue mug",
			option_index: 0,
		});
		assert.deepEqual(await f.ask({ question: "And WHICH of them is your mug?" }), { answer: "the red mug" });
		assert.match((await f.ask({ question: "Is the drawer open?" })).error, /^the operator has no answer/);
		assert.equal(f.dialogs.length, 0);
		assert.deepEqual(
			f.asked().map((e) => [e.source, e.rule, e.answer]),
			[
				["script", 1, "the blue mug"],
				["script", 0, "the red mug"],
				["none", undefined, undefined],
			],
		);
		const r = await f.result();
		assert.deepEqual(r.operator_questions, { asked: 3, answered: 2, source: "script" });
		assert.equal(r.person_answered, false);
		assert.equal(r.context_version.operator_answers_digest, readOperatorAnswers(file).digest);
	}
});

test("a script's entries: the task they are for, file order, the default", () => {
	const s = parseOperatorAnswers(SCRIPT, "s");
	const of = (task: Record<string, string>, q = "Which mug do you mean?") => scriptedAnswer(s, q, task);
	assert.deepEqual(of({ task: "a", seed: "9" }), { answer: "the blue mug", rule: 1 });
	assert.deepEqual(of({ task: "b", seed: "1" }), { answer: "the green mug", rule: 2 });
	assert.deepEqual(of({ task: "b", seed: "2" }), { answer: "the red mug", rule: 0 }, "both fields must agree");
	assert.equal(of({ task: "a" }, "Is it done?"), undefined);
	const d = parseOperatorAnswers({ answers: [], default: "I don't know" }, "s");
	assert.deepEqual(scriptedAnswer(d, "anything", {}), { answer: "I don't know", rule: "default" });
	// The digest is the answers', not the file's spelling; it moves with an answer, an order and the default.
	const digest = (v: unknown) => parseOperatorAnswers(v, "s").digest;
	const again = { answers: SCRIPT.answers.map((a) => ({ ...a })), source: "elsewhere" };
	assert.equal(digest(again), s.digest);
	assert.notEqual(digest({ ...SCRIPT, default: "no" }), s.digest);
	assert.notEqual(digest({ answers: [...SCRIPT.answers].reverse() }), s.digest);
	assert.equal(optionIndex(" The  RED mug ", ["a", "the red mug"]), 1);
	assert.equal(optionIndex("the red", ["a", "the red mug"]), null);
});

test("a script that is not of the shape is refused whole", () => {
	const one = (e: unknown) => ({ answers: [e] });
	for (const [value, why] of [
		[[], /not a JSON object/],
		[{ answers: {} }, /answers is not a list/],
		[{ answers: [] }, /no answer and no default/],
		[{ answers: [], default: " " }, /default is not a non-empty string/],
		[{ answers: [], defualt: "x" }, /unknown key defualt/],
		[{ answers: [], default: "x", source: 3 }, /source is not/],
		[one("x"), /answers\[0\] is not an object/],
		[one({ question: "q", answer: "a", when: 1 }), /answers\[0\]: unknown key when/],
		[one({ answer: "a" }), /must have either question .* or pattern/],
		[one({ question: "q", pattern: "q", answer: "a" }), /must have either question .* or pattern/],
		[one({ question: "q" }), /answers\[0\]\.answer is not/],
		[one({ question: "", answer: "a" }), /answers\[0\]\.question is not/],
		[one({ pattern: "(", answer: "a" }), /answers\[0\]\.pattern: Invalid regular expression/],
		[one({ question: "q", answer: "a", task: {} }), /task is not an object of task fields/],
		[one({ question: "q", answer: "a", task: { task: null } }), /task\.task is not a string or a number/],
		[
			{
				answers: [
					{ question: "q  r", answer: "a" },
					{ question: "q r", answer: "b" },
				],
			},
			/answers\[1\] asks what answers\[0\] does/,
		],
	] as const)
		assert.throws(() => parseOperatorAnswers(value, "f"), why, JSON.stringify(value));
});

test("the robot does not start with a script it cannot use, or where no planner would ask", async (t) => {
	const d = tmp(t);
	const file = put(d, SCRIPT);
	mkdirSync(join(d, "folder"));
	const on = { "ask-operator": true, task: "a", seed: "1" };
	for (const [flags, why, provider] of [
		[{ "operator-answers": file, task: "a" }, /--operator-answers needs --ask-operator/],
		[{ ...on, "operator-answers": join(d, "none.json") }, /none\.json: no such file/],
		[{ ...on, "operator-answers": join(d, "folder") }, /folder: not a file/],
		[{ ...on, "operator-answers": put(d, "{", "bad.json") }, /bad\.json: not JSON/],
		[
			{
				...on,
				"operator-answers": put(d, { answers: [{ question: "q", answer: "a", task: { scene: "1" } }] }, "f.json"),
			},
			/no task field of this robot: scene \(it has task, seed\)/,
		],
		[{ ...on, "vla-alone": "pi0" }, /--ask-operator cannot run with --vla-alone/],
		[{ ...on, "code-oracle": "lift" }, /--ask-operator cannot run with --code-oracle/],
		[{ ...on, units: "true" }, /--ask-operator cannot run in pure --units mode/],
		[{ ...on, mm: "true" }, /--ask-operator cannot run in MotorMind mode/],
		[on, /--ask-operator cannot run with a replay\/ model/, "replay"],
		[on, /--ask-operator cannot run with a finetuned\/ model/, "finetuned"],
	] as [Record<string, unknown>, RegExp, string?][])
		assert.match((await toy(flags, { provider })).refused ?? "", why, JSON.stringify(flags));
});

test("the flags are not a harness's, and the question moves nothing", () => {
	assert.match(undeclarable("ask-operator") ?? "", /^it is the operator's to set/);
	assert.match(undeclarable("operator-answers") ?? "", /^it belongs to the evaluation/);
	assert.ok(NON_MOTION.has(ASK_OPERATOR_TOOL));
});

/** An eval dir of one cell with this result. */
function evalDir(t: TestContext, r: Record<string, unknown>) {
	const out = tmp(t);
	mkdirSync(join(out, "cell"));
	writeFileSync(join(out, "cell", "result.json"), JSON.stringify(r));
	return out;
}

test("an eval report compares the script by digest, marks a person's answers, and keeps its bytes without the flags", async (t) => {
	const d = tmp(t);
	const run = async (flags: Record<string, unknown>, reply?: string) => {
		const f = await toy({ task: "a", seed: "1", ...flags }, { reply: () => reply });
		assert.equal(f.refused, undefined, f.notes.join("\n"));
		if (flags["ask-operator"]) await f.ask({ question: "Which mug do you mean?" });
		return { ...(await f.result()), status: "success" };
	};
	const plain = await run({});
	// A result written before the flags existed names neither: its report is the same, byte for byte.
	const params = Object.fromEntries(Object.entries(plain.params).filter(([k]) => !NOT_RECORDED.includes(k)));
	const report = (r: Record<string, unknown>) => buildReport(evalDir(t, r));
	assert.equal(JSON.stringify(report(plain)), JSON.stringify(report({ ...plain, params })));
	assert.ok(!("operator_answers" in report(plain).composition) && !("person_answered" in report(plain).episodes[0]));

	const asks = (name: string, value: unknown) =>
		run({ "ask-operator": true, "operator-answers": put(d, value, name) }).then(report);
	const [a, moved, other] = [
		await asks("a.json", SCRIPT),
		await asks("b.json", SCRIPT),
		await asks("c.json", { ...SCRIPT, default: "no" }),
	];
	assert.deepEqual(compositionDiff(a.composition, moved.composition), {}, "the same script at another path");
	assert.deepEqual(Object.keys(compositionDiff(a.composition, other.composition)), ["operator_answers"]);
	assert.ok(!("person_answered" in a.episodes[0]));
	const person = report(await run({ "ask-operator": true }, "the red one"));
	assert.equal(person.episodes[0].person_answered, true);
	assert.deepEqual(Object.keys(compositionDiff(a.composition, person.composition)), ["operator_answers"]);
	assert.deepEqual(compositionDiff(report(plain).composition, person.composition), {
		params: ["ask-operator"],
		modules: ["+loop/human"],
	});
});

test("params-match.mjs: another script, an edited one or none is another configuration", async (t) => {
	const d = tmp(t);
	const file = put(d, SCRIPT);
	const script = fileURLToPath(new URL("../src/scripts/params-match.mjs", import.meta.url));
	const kept = (r: Record<string, unknown>) => put(d, r, "result.json");
	const match = (r: Record<string, unknown>, args: string[]) =>
		spawnSync(process.execPath, [script, kept(r)], {
			encoding: "utf8",
			env: { ...process.env, PI_ARGS_JSON: JSON.stringify(args) },
		});
	const with_ = ["--ask-operator", "--operator-answers", file];
	const ran = {
		params: { "ask-operator": true, "operator-answers": file },
		params_default: { "ask-operator": false, "operator-answers": "" },
		context_version: { operator_answers_digest: readOperatorAnswers(file).digest },
	};
	assert.equal(match(ran, with_).status, 0, match(ran, with_).stderr);
	assert.equal(match(ran, ["--ask-operator"]).status, 2);
	// A result from before the flags asked nobody.
	const old = { params: { "max-turns": "0" }, params_default: { "max-turns": "0" } };
	assert.equal(match(old, []).status, 0);
	assert.match(match(old, ["--ask-operator"]).stderr, /--ask-operator ran "false" \(unrecorded/);
	put(d, { ...SCRIPT, default: "no" });
	const edited = match(ran, with_);
	assert.equal(edited.status, 2);
	assert.match(edited.stderr, /--operator-answers .* ran answers of digest [0-9a-f]{64}, now [0-9a-f]{64}/);
});
