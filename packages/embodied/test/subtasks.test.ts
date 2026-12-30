import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdtempSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import { failureAgreement, failureLabels, matched, same, segmentAgreement } from "../src/infra/agreement.ts";
import { artifactError, makeArtifact, recordPath, writeArtifact } from "../src/infra/records.ts";
import {
	annotateSubtasks,
	askSubtasks,
	checkSubtasks,
	divisionError,
	rawMaterial,
	type SubtaskEpisode,
	sessionMaterial,
	sessionMaterials,
	subtaskSystem,
} from "../src/infra/subtasks.ts";
import { type C, png, writeSession } from "./helpers/episode.ts";
import { evalDir, result } from "./helpers/results.ts";

const SCRIPTS = fileURLToPath(new URL("../src/scripts/", import.meta.url));
const tmp = () => mkdtempSync(join(tmpdir(), "subtasks-test-"));
const run = (script: string, args: string[], env: NodeJS.ProcessEnv = {}) =>
	spawnSync(process.execPath, ["--experimental-strip-types", "--no-warnings", join(SCRIPTS, script), ...args], {
		encoding: "utf8",
		env: { ...process.env, PI_EMBODIED_DIRS_RECORDS: "", PI_EMBODIED_PI: "", PI_EMBODIED_RL_PYTHON: "", ...env },
	});
const move = (gripper: string, said = "", i = 0): C => ({
	tool: "move_to",
	args: { i },
	said,
	text: "ok",
	details: { gripper, task_language: "stack them" },
	images: [png(i)],
});
const CALLS: C[] = [
	{ tool: "view_env_state", said: "A look.", details: { gripper: "open" } },
	move("open", '{"x": 1}', 1),
	move("closed", "Grasp the cube.", 2),
	move("closed", "", 3),
	move("open", "Let it go.", 4),
	move("open", "Back off.", 5),
	{ tool: "finish", args: { status: "success" } },
];
const at = (calls = CALLS) => sessionMaterial(writeSession(tmp(), calls), "e", true);
const bounds = (e: Pick<SubtaskEpisode, "segments">) => e.segments.map((s) => [s.start, s.end, s.ended_by, s.label]);

test("a session is cut where the gripper changed, and labelled with the planner's words", () => {
	const { episode } = at();
	assert.deepEqual(bounds(episode), [
		[1, 3, "gripper_closed", "Grasp the cube."],
		[4, 5, "gripper_opened", "Let it go."],
		[6, 7, "end", "Back off."],
	]);
	assert.deepEqual(episode.keyframes, [
		{ at: 1, why: "start" },
		{ at: 3, why: "gripper_closed" },
		{ at: 5, why: "gripper_opened" },
		{ at: 7, why: "end" },
	]);
	assert.deepEqual([episode.unit, episode.first, episode.last, episode.instruction], ["call", 1, 7, "stack them"]);
	// What follows the last act is no subtask, though its gripper is a keyframe.
	const last = at([CALLS[0], move("closed"), CALLS[6]]).episode;
	assert.deepEqual(bounds(last), [[1, 3, "end", null]]);
	assert.deepEqual(
		last.keyframes.map((k) => k.at),
		[1, 2, 3],
	);
	assert.deepEqual(bounds(at([move("open")]).episode), [[1, 1, "end", null]]);
	assert.deepEqual(at([move("open")]).episode.keyframes, [{ at: 1, why: "start" }]);
	assert.deepEqual(at([]).episode.segments, []);
});

test("an instruction no result states is the request", () => {
	assert.equal(at([{ tool: "move_to" }]).episode.instruction, "Solve the task.");
});

test("a division covers every position once, in order", () => {
	const err = (s: [number, number][]) =>
		divisionError(
			s.map(([start, end]) => ({ start, end })),
			1,
			9,
		);
	assert.equal(
		err([
			[1, 4],
			[5, 5],
			[6, 9],
		]),
		undefined,
	);
	assert.match(err([]) as string, /no segment/);
	assert.match(
		err([
			[1, 4],
			[6, 9],
		]) as string,
		/segment 2 \(6 to 9\) leaves a gap: it should start at 5/,
	);
	assert.match(
		err([
			[1, 4],
			[4, 9],
		]) as string,
		/overlaps/,
	);
	assert.match(
		err([
			[5, 9],
			[1, 4],
		]) as string,
		/gap/,
	);
	assert.match(err([[0, 9]]) as string, /starts before 1/);
	assert.match(err([[1, 10]]) as string, /past the last position, 9/);
	assert.match(err([[1, 8]]) as string, /end at 8, not at the last position, 9/);
	assert.match(
		err([
			[1, 4],
			[5, 4],
		]) as string,
		/ends before it starts/,
	);
	assert.match(err([[1, 4.5]]) as string, /no whole numbers/);
});

const seg = (start: number, end: number, o = {}) => ({
	start,
	end,
	label: `do ${start}`,
	caption: `it did ${start}`,
	...o,
});
const reply = (o = {}) => JSON.stringify({ segments: [seg(1, 4), seg(5, 7)], keyframes: [7, 4, 4], ...o });

test("a model's annotation is checked for order, coverage and range", () => {
	const e = at().episode;
	const good = checkSubtasks(reply(), e, {});
	assert.ok(typeof good !== "string");
	assert.deepEqual(bounds(good), [
		[1, 4, "model", "do 1"],
		[5, 7, "model", "do 5"],
	]);
	assert.deepEqual(good.keyframes, [
		{ at: 4, why: "model" },
		{ at: 7, why: "model" },
	]);
	const refused: [object, RegExp][] = [
		[{ more: 1 }, /not asked for \(more\)/],
		[{ instructions: [] }, /not asked for \(instructions\)/],
		[{ segments: {} }, /not a list of segments/],
		[{ segments: [null] }, /not a list of segments/],
		[{ segments: [seg(1, 3), seg(5, 7)] }, /leaves a gap/],
		[{ segments: Array.from({ length: 61 }, () => seg(1, 1)) }, /61 segments: at most 60/],
		[{ segments: [seg(1, 7, { label: " " })] }, /label of segment 1/],
		[{ segments: [seg(1, 7, { label: "x".repeat(121) })] }, /label of segment 1/],
		[{ segments: [seg(1, 7, { caption: 3 })] }, /caption of segment 1/],
		[{ keyframes: [] }, /"keyframes" is not/],
		[{ keyframes: 3 }, /"keyframes" is not/],
		[{ keyframes: [0] }, /keyframe 0 is not in 1 to 7/],
		[{ keyframes: [8] }, /keyframe 8 is not in/],
		[{ keyframes: ["3"] }, /keyframe "3" is not in/],
	];
	for (const [o, why] of refused) assert.match(checkSubtasks(reply(o), e, {}) as string, why);
	assert.match(checkSubtasks("hm", e, {}) as string, /not JSON/);
	assert.match(checkSubtasks(reply(), e, { keepCuts: true }) as string, /not the division it was to keep/);
	const kept = checkSubtasks(reply({ segments: [seg(1, 3), seg(4, 5), seg(6, 7)] }), e, { keepCuts: true });
	assert.ok(typeof kept !== "string");
	assert.deepEqual(
		kept.segments.map((s) => s.ended_by),
		["gripper_closed", "gripper_opened", "end"],
	);
});

test("other wordings are as many as asked, and none repeats", () => {
	const e = at().episode;
	const words = (instructions: unknown) => checkSubtasks(reply({ instructions }), e, { wordings: 2 });
	const good = words([" Put one on the other ", "Pile them up"]);
	assert.ok(typeof good !== "string");
	assert.deepEqual(good.instructions, ["Put one on the other", "Pile them up"]);
	assert.match(words(["a"]) as string, /exactly 2/);
	assert.match(words(undefined) as string, /exactly 2/);
	assert.match(words(["Stack them!", "b"]) as string, /wording 1 repeats/);
	assert.match(words(["b c", "B, C."]) as string, /wording 2 repeats/);
	assert.match(words(["", "b"]) as string, /wording 1 is not a text/);
	assert.match(subtaskSystem("step", { wordings: 2 }), /exactly 2 other wordings/);
	assert.doesNotMatch(subtaskSystem("step", {}), /instructions"/);
	assert.match(subtaskSystem("call", { keepCuts: true }), /Keep the division/);
});

test("the question shows the rules' cuts, the calls and the pictures it names", () => {
	const m = at();
	const asked: { prompt: string; images: string[] }[] = [];
	const got = askSubtasks(m, {
		ask: (q) => {
			asked.push(q);
			assert.ok(q.images.every((f) => existsSync(f)));
			return asked.length === 1 ? reply({ keyframes: [9] }) : reply();
		},
	});
	assert.ok("episode" in got && got.tries === 2);
	assert.equal(got.episode.source.sha256, m.episode.source.sha256);
	assert.match(asked[0].prompt, /1 to 3 \(gripper_closed\): Grasp the cube\./);
	assert.match(asked[0].prompt, /3\. move_to\(\{"i":2\}\) \[gripper closed\]/);
	assert.match(asked[0].prompt, /F1: after call 2\n/);
	assert.equal(asked[0].images.length, 5);
	assert.match(asked[1].prompt, /refused: keyframe 9 is not in 1 to 7/);
	assert.ok(asked[0].images.every((f) => !existsSync(f)));
	const failed = askSubtasks(m, {
		ask: () => {
			throw new Error("gone");
		},
	});
	assert.deepEqual(failed, { error: "it could not be asked: gone", tries: 1 });
	const body = annotateSubtasks([m, m], [{ id: "x", why: "y" }], { ask: () => "hm", tries: 1 });
	assert.equal(body.episodes.length, 0);
	assert.deepEqual(
		body.skipped.map((s) => s.why.slice(0, 13)),
		["y", "no annotation", "no annotation"],
	);
});

test("a raw episode is taken as the job printed it", () => {
	const m = rawMaterial({
		id: "episode_1",
		source: { file: "transitions.npz", sha256: "0" },
		unit: "step",
		first: 0,
		last: 9,
		instruction: "x",
		success: true,
		segments: [{ start: 0, end: 9, ended_by: "end", label: null }],
		keyframes: [{ at: 0, why: "start" }],
		frames: [{ at: 3, camera: "wrist", file: "/f/000003-wrist.png" }],
		trace: [{ at: 0, text: "x 1" }],
	});
	assert.deepEqual(m.episode.segments, [{ start: 0, end: 9, ended_by: "end", label: null, caption: null }]);
	assert.ok(!("frames" in m.episode) && !("trace" in m.episode));
	assert.deepEqual(m.show("unused"), {
		text: "after step 0: x 1",
		pictures: [{ file: "/f/000003-wrist.png", note: "000003-wrist.png: after step 3, wrist" }],
	});
});

function dir() {
	const root = evalDir({
		a: result(),
		b: result({ status: "failure" }),
		c: result(),
		d: result({ status: "timeout" }),
		e: result(),
	});
	writeSession(join(root, "a"), CALLS);
	writeSession(join(root, "b"), CALLS);
	writeSession(join(root, "d"), CALLS);
	writeSession(join(root, "e"), []);
	return root;
}

test("an eval dir's successes are annotated, the others left out with the reason", () => {
	const root = dir();
	const { materials, skipped } = sessionMaterials([root]);
	assert.deepEqual(
		materials.map((m) => m.episode.id),
		["a"],
	);
	assert.deepEqual(skipped, [
		{ id: "b", why: "not successful" },
		{ id: "c", why: "no session" },
		{ id: "d", why: "not successful" },
		{ id: "e", why: "no call" },
	]);
	const all = sessionMaterials([root], { includeFailures: true }).materials;
	assert.deepEqual(
		all.map((m) => [m.episode.id, m.episode.success]),
		[
			["a", true],
			["b", false],
			["d", null],
		],
	);
	assert.throws(() => sessionMaterials([root, root]), /two episodes are called a/);
	assert.throws(() => sessionMaterials([join(root, "none")]), /no such file/);
	const judged = { type: "custom", customType: "robot_result", data: { success: true } };
	const file = writeSession(tmp(), CALLS, { extra: [judged] });
	assert.equal(sessionMaterials([file]).materials.length, 1);
	assert.equal(sessionMaterials([writeSession(tmp(), CALLS)]).materials.length, 0);
});

/** A stand-in for pi or python that keeps its arguments and prints `out`. */
function standIn(out: string) {
	const folder = tmp();
	const exe = join(folder, "exe");
	const log = join(folder, "argv.json");
	writeFileSync(join(folder, "out"), out);
	writeFileSync(
		exe,
		`#!${process.execPath}\nconst fs = require("node:fs");\nfs.writeFileSync(${JSON.stringify(log)}, JSON.stringify(process.argv.slice(2)));\nprocess.stdout.write(fs.readFileSync(${JSON.stringify(join(folder, "out"))}));\n`,
	);
	chmodSync(exe, 0o755);
	return { exe, argv: () => JSON.parse(readFileSync(log, "utf8")) as string[] };
}

test("annotate.mjs: rules and model make records whose parents are the episodes' own", () => {
	const root = dir();
	const store = tmp();
	const parent = writeArtifact(store, makeArtifact("trajectories", { x: 1 }, { pipeline: "test" })).record.id;
	const before = readFileSync(join(root, "a", readdirSync(join(root, "a"))[0]), "utf8");
	const rules = run("annotate.mjs", [root, "--provider", "rules", "--store", store, "--parent", parent]);
	assert.equal(rules.status, 0, rules.stderr);
	const r = JSON.parse(rules.stdout);
	assert.equal(artifactError(r), undefined);
	assert.ok(existsSync(recordPath(store, r.id)));
	assert.deepEqual(r.parents, [parent]);
	assert.deepEqual(r.produced_by.params, { provider: "rules", unit: "call", include_failures: false });
	assert.deepEqual(r.body.totals, { episodes: 1, segments: 3, labelled: 3, keyframes: 4 });
	assert.match(rules.stderr, /1 episodes, 3 segments \(3 labelled, 4 keyframes\), 4 left out/);
	const { exe, argv } = standIn(reply({ instructions: ["one", "two"] }));
	const keep = join(tmp(), "kept");
	const model = run("annotate.mjs", [
		root,
		"--provider",
		"model",
		"--model",
		"m/x",
		"--pi",
		exe,
		"--wordings",
		"2",
		"--keep",
		keep,
	]);
	assert.equal(model.status, 0, model.stderr);
	const m = JSON.parse(model.stdout);
	assert.deepEqual(m.produced_by.params, {
		provider: "model",
		unit: "call",
		include_failures: false,
		by: { model: "m/x", thinking: null },
		pictures: 16,
		tries: 3,
		wordings: 2,
		keep_cuts: false,
	});
	assert.deepEqual(m.body.episodes[0].instructions, ["one", "two"]);
	assert.equal(argv().filter((a) => a.startsWith("@")).length, 5);
	const again = run("annotate.mjs", [root, "--provider", "model", "--replies", keep, "--wordings", "2"]);
	assert.deepEqual(JSON.parse(again.stdout).body, m.body);
	assert.equal(readFileSync(join(root, "a", readdirSync(join(root, "a"))[0]), "utf8"), before);
	const none = run("annotate.mjs", [root, "--provider", "model", "--replies", tmp()]);
	assert.equal(none.status, 1);
	assert.match(none.stderr, /no episode to annotate .*no such reply/);

	const at = tmp();
	for (const [name, text] of [
		["rules", rules.stdout],
		["model", model.stdout],
	])
		writeFileSync(join(at, name), text);
	const agreed = run("agree.mjs", [join(at, "model"), r.id, "--store", store, "--tolerance", "1", "--text"]);
	assert.equal(agreed.status, 0, agreed.stderr);
	assert.match(
		agreed.stdout,
		/^1 episodes compared, tolerance 1\nboundaries: precision 1\.000, recall 0\.500, F1 0\.667 \(1 matched, 1 made, 2 given\)/,
	);
	const planner = join(at, "planner");
	writeFileSync(planner, run("annotate.mjs", [root]).stdout);
	assert.match(run("agree.mjs", [join(at, "model"), planner]).stderr, /planner is no annotation with subtasks/);
	assert.match(run("agree.mjs", [join(at, "model")]).stderr, /usage/);
	assert.match(run("agree.mjs", [parent, r.id, "--store", store]).stderr, /is a trajectories record/);
});

test("annotate.mjs: raw episodes go through the services' job", () => {
	const raw = tmp();
	const episode = {
		id: "episode_1",
		source: { file: "transitions.npz", sha256: "0" },
		unit: "step",
		first: 0,
		last: 9,
		instruction: "x",
		success: true,
		segments: [{ start: 0, end: 9, ended_by: "end", label: null }],
		keyframes: [{ at: 0, why: "start" }],
	};
	const params = { robot: "libero", space: null, min_length: 10, pause: 5, include_failures: true };
	const { exe, argv } = standIn(JSON.stringify({ params, episodes: [episode], skipped: [] }));
	const ran = run("annotate.mjs", [
		raw,
		"--provider",
		"rules",
		"--robot",
		"libero",
		"--min-length",
		"10",
		"--include-failures",
		"--python",
		exe,
	]);
	assert.equal(ran.status, 0, ran.stderr);
	assert.deepEqual(argv(), [
		"-m",
		"pi_embodied_services.annotate",
		"--robot",
		"libero",
		"--min-length",
		"10",
		"--include-failures",
		"--",
		raw,
	]);
	const r = JSON.parse(ran.stdout);
	assert.deepEqual(r.produced_by.params, { provider: "rules", unit: "step", ...params });
	const keep = tmp();
	const answer = JSON.stringify({ segments: [seg(0, 9)], keyframes: [9] });
	const pi = standIn(answer);
	const asked = run("annotate.mjs", [
		raw,
		"--provider",
		"model",
		"--model",
		"m",
		"--pi",
		pi.exe,
		"--keep",
		keep,
		"--robot",
		"libero",
		"--python",
		exe,
		"--pictures",
		"8",
	]);
	assert.equal(asked.status, 0, asked.stderr);
	const at = argv().indexOf("--frames");
	assert.deepEqual(argv().slice(at + 2, at + 4), ["--max-frames", "8"]);
	assert.ok(!existsSync(argv()[at + 1]));
	assert.match(pi.argv().join("\n"), /numbered steps/);
	const broken = run("annotate.mjs", [raw, "--provider", "rules", "--robot", "libero", "--python", "/bin/false"]);
	assert.match(broken.stderr, /the annotation job (exited 1|did not start)/);
});

test("annotate.mjs: options of another provider are refused", () => {
	const root = dir();
	for (const [args, why] of [
		[["--provider", "me"], /--provider is planner, rules or model, not me/],
		[["--robot", "libero"], /--robot is not the planner provider's/],
		[["--model", "m"], /--model is not the planner provider's/],
		[["--keep-cuts"], /--keep-cuts is not the planner provider's/],
		[["--provider", "rules", "--pause", "3"], /--pause is for raw episodes/],
		[["--provider", "rules", "--model", "m"], /are --provider model's/],
		[["--provider", "rules", "--wordings", "2"], /are --provider model's/],
		[["--provider", "model"], /needs --model/],
		[["--provider", "model", "--replies", "x", "--wordings", "11"], /--wordings must be a whole number from 0 to 10/],
		[["--provider", "model", "--replies", "x", "--pictures", "0"], /--pictures must be/],
	] as [string[], RegExp][]) {
		const ran = run("annotate.mjs", [root, ...args]);
		assert.equal(ran.status, 1);
		assert.match(ran.stderr, why);
	}
	assert.match(run("annotate.mjs", ["/none", "--provider", "rules"]).stderr, /no such file/);
});

test("cuts are matched one to one, as many as can be", () => {
	assert.equal(matched([5, 10], [10, 5], 0), 2);
	assert.equal(matched([5, 6], [5], 1), 1);
	assert.equal(matched([4, 6], [5, 7], 1), 2);
	assert.equal(matched([1], [3], 1), 0);
	assert.equal(matched([], [3], 1), 0);
});

test("kappa takes out what chance alone would agree on", () => {
	const s = same([
		["a", "a"],
		["a", "a"],
		["b", "b"],
		["b", "a"],
	]);
	assert.equal(s.share, 0.75);
	assert.ok(Math.abs((s.kappa as number) - 0.5) < 1e-12);
	assert.deepEqual(same([["a", "a"]]), { compared: 1, agree: 1, share: 1, kappa: null });
	assert.deepEqual(same([]), { compared: 0, agree: 0, share: null, kappa: null });
});

const ep = (
	id: string,
	cuts: [number, number, string | null][],
	keys: number[] = [],
	o: Partial<SubtaskEpisode> = {},
): SubtaskEpisode => ({
	id,
	source: { file: "f", sha256: id },
	unit: "step",
	first: 0,
	last: 9,
	instruction: null,
	instructions: [],
	success: true,
	segments: cuts.map(([start, end, label]) => ({ start, end, ended_by: "x", label, caption: null })),
	keyframes: keys.map((at) => ({ at, why: "x" })),
	...o,
});
const body = (...episodes: SubtaskEpisode[]) => ({
	episodes,
	totals: { episodes: 0, segments: 0, labelled: 0, keyframes: 0 },
	skipped: [],
});

test("segments are scored by their cuts, their overlap, their labels and the keyframes", () => {
	const given = body(
		ep(
			"a",
			[
				[0, 4, "Grasp it."],
				[5, 9, "lift"],
			],
			[4, 9],
		),
		ep("only", [[0, 9, null]]),
	);
	const made = body(
		ep(
			"a",
			[
				[0, 5, "grasp it"],
				[6, 9, "place"],
			],
			[5],
		),
		ep("more", [[0, 9, null]]),
	);
	const s = segmentAgreement(made, given, 1);
	assert.deepEqual(s.episodes, { compared: 1, only_made: ["more"], only_given: ["only"] });
	assert.deepEqual(s.boundaries, { matched: 1, given: 1, made: 1, precision: 1, recall: 1, f1: 1 });
	assert.equal(segmentAgreement(made, given, 0).boundaries.f1, 0);
	assert.ok(Math.abs((s.overlap as number) - (5 / 6 + 4 / 5) / 2) < 1e-12);
	assert.deepEqual([s.labels.compared, s.labels.agree], [10, 5]);
	assert.deepEqual([s.keyframes.precision, s.keyframes.recall], [1, 0.5]);
	const exact = segmentAgreement(given, given, 0);
	assert.deepEqual([exact.boundaries.f1, exact.overlap, exact.labels.share, exact.keyframes.f1], [1, 1, 1, 1]);
	const unlabelled = segmentAgreement(body(ep("a", [[0, 9, null]])), given, 0);
	assert.equal(unlabelled.labels.compared, 0);
	assert.deepEqual([unlabelled.boundaries.precision, unlabelled.boundaries.recall], [null, 0]);
	assert.equal(segmentAgreement(body(), given, 0).overlap, null);
	for (const o of [{ last: 8 }, { first: 1 }, { unit: "call" as const }, { source: { file: "f", sha256: "z" } }])
		assert.throws(() => segmentAgreement(body(ep("a", [[0, 9, null]], [], o)), given, 0), /not the same recording/);
});

test("labels of failures are checked before they are compared", () => {
	for (const bad of [
		null,
		{},
		{ labels: [] },
		{ labels: [{}] },
		{ labels: [null] },
		{ labels: [{ id: "a", failed: 1 }] },
		{ labels: [{ id: "a", began: 1.5 }] },
		{ labels: [{ id: "a", part: 1 }] },
		{ labels: [{ id: "a", kind: 1 }] },
		{ labels: [{ id: "a", step: 1 }] },
	])
		assert.throws(() => failureLabels(bad), /label/);
	assert.throws(() => failureLabels({ labels: [{ id: "a" }, { id: "a" }] }), /a is labelled twice/);
	const reading = {
		failed: true,
		began: 5,
		step: null,
		tool: "t",
		part: "plan" as const,
		kind: "slip",
		what: "w",
		evidence: { calls: [5], pictures: [] },
		suggestion: "s",
	};
	const o = {
		episodes: [
			{ id: "a", status: "failure", findings: [], settled: null, reading, unread: null, tries: 1 },
			{
				id: "b",
				status: "success",
				findings: [],
				settled: null,
				reading: { ...reading, failed: false, began: null, part: null, kind: null },
				unread: null,
				tries: 1,
			},
		],
		groups: [],
		parts: {},
		tasks: [],
	};
	const s = failureAgreement(
		o,
		failureLabels({
			labels: [
				{ id: "a", failed: true, began: 8, kind: "slip" },
				{ id: "b", failed: false, began: 2 },
			],
		}),
		2,
	);
	assert.deepEqual([s.failed.share, s.failed.kappa], [1, 1]);
	assert.equal(s.part.compared, 0);
	assert.deepEqual([s.taxonomy.agree, s.taxonomy.compared], [1, 1]);
	assert.deepEqual(s.began, { compared: 1, within: 0, share: 0, mean_distance: 3 });
});
