import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import {
	existsSync,
	mkdirSync,
	mkdtempSync,
	readdirSync,
	readFileSync,
	rmSync,
	symlinkSync,
	writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { demos } from "../src/capabilities/demos.ts";
import {
	framesContent,
	framesFromSession,
	imageType,
	MAX_FRAME_BYTES,
	MAX_FRAMES,
	MAX_TOTAL_BYTES,
	readFrames,
	spaced,
} from "../src/infra/demo-frames.ts";
import { episodeFromSession, readDemoFile, renderExamples, writeEpisode } from "../src/infra/episodes.ts";
import { sha256 } from "../src/planner/context-version.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/episodes.mjs", import.meta.url));
const PNG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]);
/** Bytes with a PNG's (or a JPEG's) signature, told apart by `n`. */
const png = (n: number, size = 0) => Buffer.concat([PNG, Buffer.from(`picture ${n}`), Buffer.alloc(size)]);
const jpg = (n: number) => Buffer.concat([Buffer.from([0xff, 0xd8, 0xff, 0xe0]), Buffer.from(`picture ${n}`)]);

function tmp(t: { after: (f: () => void) => void }) {
	const d = mkdtempSync(join(tmpdir(), "demo-frames-"));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
}

/** Writes a picture into `dir` and names it as a demos file does. */
function picture(dir: string, file: string, bytes: Buffer, caption?: string) {
	writeFileSync(join(dir, file), bytes);
	return { file, sha256: sha256(bytes), ...(caption === undefined ? {} : { caption }) };
}

function demosFile(dir: string, examples: unknown[]) {
	const file = join(dir, "demos.json");
	writeFileSync(file, JSON.stringify({ source: "written for this test", examples }));
	return file;
}

function fakePi(flags: Record<string, unknown>) {
	const handlers = new Map<string, ((e: any) => any)[]>();
	const registered: Record<string, unknown> = {};
	const pi = {
		registerFlag: (name: string, o: { default?: unknown }) => {
			registered[name] = name in flags ? flags[name] : o.default;
		},
		getFlag: (name: string) => registered[name],
		on: (name: string, fn: any) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
	} as unknown as ExtensionAPI;
	const fire = (name: string, event: any = {}) => (handlers.get(name) ?? []).map((fn) => fn(event));
	return { pi, fire };
}

test("an example's pictures are read with their digest checked; one that cannot be shown is refused by its place", (t) => {
	const d = tmp(t);
	const a = picture(d, "a.png", png(1), "the start");
	const b = picture(d, "b.jpg", jpg(2));
	assert.deepEqual(readFrames(d, undefined), []);
	assert.deepEqual(readFrames(d, [a, b]), [
		{ ...a, data: png(1).toString("base64"), mimeType: "image/png" },
		{ ...b, data: jpg(2).toString("base64"), mimeType: "image/jpeg" },
	]);
	const refused = (frames: unknown, why: RegExp) => assert.throws(() => readFrames(d, frames), why);
	refused("a.png", /^Error: frames must be a list/);
	refused([a, "b.jpg"], /^Error: frame 2 is not \{"file"/);
	for (const file of ["", join(d, "a.png"), "../a.png", "x/../../a.png", "..\\a.png", 3])
		refused([{ ...a, file }], /^Error: frame 1: file must be a path inside the demos file's folder/);
	refused([{ file: "a.png" }], /^Error: frame 1: sha256 must be the picture's digest/);
	refused([{ ...a, caption: "x".repeat(301) }], /caption must be a string of at most 300/);
	refused([a, { ...a, file: "b.jpg" }], /^Error: frame 2 \(b\.jpg\): its bytes are not those of its sha256/);
	refused([{ ...a, file: "none.png" }], /^Error: frame 1 \(none\.png\): no such file/);
	mkdirSync(join(d, "folder.png"));
	refused([{ ...a, file: "folder.png" }], /\(folder\.png\): not a file/);
	refused([picture(d, "c.gif", Buffer.from("GIF89a..."))], /\(c\.gif\): neither a PNG nor a JPEG/);
	refused([picture(d, "big.png", png(3, MAX_FRAME_BYTES))], /\(big\.png\): \d+ bytes; at most 3750000/);
	refused(Array(MAX_FRAMES + 1).fill(a), /41 frames; a prompt shows at most 40/);
	assert.equal(readFrames(d, Array(MAX_FRAMES).fill(a)).length, MAX_FRAMES);
	assert.equal(imageType(Buffer.from([0xff, 0xd8])), undefined);
	// A link inside the folder that leads out of it, also to a folder whose name starts as this one's does.
	const outside = `${d}-other`;
	mkdirSync(outside);
	t.after(() => rmSync(outside, { recursive: true, force: true }));
	symlinkSync(join(outside, "o.png"), join(d, "out.png"));
	const o = picture(outside, "o.png", png(4));
	refused([{ ...o, file: "out.png" }], /\(out\.png\): it leads out of the folder/);
	// A demos file in the home directory does not open ~/.pi, which is inside it.
	const home = join(d, "home");
	mkdirSync(join(home, ".pi"), { recursive: true });
	const own = picture(join(home, ".pi"), "own.png", png(5));
	const was = process.env.HOME;
	process.env.HOME = home;
	try {
		assert.throws(() => readFrames(home, [{ ...own, file: ".pi/own.png" }]), /a picture is never under .*\.pi/);
	} finally {
		if (was === undefined) delete process.env.HOME;
		else process.env.HOME = was;
	}
});

test("a demos file names the example whose pictures it cannot use, and one with more bytes than a prompt shows", (t) => {
	const d = tmp(t);
	const a = picture(d, "a.png", png(1));
	const plain = { task: { task: "x" }, text: "t" };
	assert.throws(
		() => readDemoFile(demosFile(d, [plain, { ...plain, frames: [{ ...a, file: "gone.png" }] }])),
		/^Error: demos: .*demos\.json: example 2: frame 1 \(gone\.png\): no such file/,
	);
	const half = picture(d, "half.png", png(2, 3_600_000));
	const n = Math.floor(MAX_TOTAL_BYTES / 3_600_000);
	assert.equal(readDemoFile(demosFile(d, [{ ...plain, frames: Array(n).fill(half) }])).demos.examples.length, 1);
	assert.throws(
		() => readDemoFile(demosFile(d, [{ ...plain, frames: Array(n + 1).fill(half) }])),
		/example 1: its pictures hold more than the 12000000 bytes a prompt shows/,
	);
	// Together over the bound, by bytes or by count: the later example is left out with its text.
	const pair = readDemoFile(
		demosFile(
			d,
			[1, 2].map(() => ({ ...plain, frames: Array(2).fill(half) })),
		),
	);
	assert.deepEqual(renderExamples(pair.demos.examples, "fixed").shown, ["#1"]);
	const many = readDemoFile(
		demosFile(
			d,
			[20, 20, 1].map((k) => ({ ...plain, frames: Array(k).fill(a) })),
		),
	);
	assert.deepEqual(renderExamples(many.demos.examples, "fixed").shown, ["#1", "#2"]);
});

test("--demos-file with pictures: every request starts with those of the examples shown, and the result names them", (t) => {
	const d = tmp(t);
	const [a, b, c] = [
		picture(d, "a.png", png(1), "the start"),
		picture(d, "b.png", png(2)),
		picture(d, "c.jpg", jpg(3)),
	];
	mkdirSync(join(d, "long"));
	picture(join(d, "long"), "a.png", png(1));
	picture(join(d, "long"), "b.png", png(2));
	const file = demosFile(d, [
		{ id: "mug", task: { task: "put the mug on the plate" }, text: "1. pick", frames: [a, b] },
		{ id: "drawer", task: { task: "open the drawer" }, text: "1. pull" },
		{ id: "bowl", task: { task: "put the bowl on the plate" }, text: "1. pick bowl", frames: [c] },
	]);
	const run = (flags: Record<string, unknown>, task: string, noFrames?: () => string | undefined) => {
		const f = fakePi({ "demos-file": file, ...flags });
		const dm = demos(f.pi, { robot: "toy", task: () => ({ task }), noFrames });
		return { ...f, dm };
	};
	const fixed = run({}, "stack");
	assert.equal(fixed.dm.configError(), undefined);
	fixed.fire("session_start");
	const messages = [{ role: "user", content: "Solve it.", timestamp: 7 }];
	// Before the session's first prompt nothing was chosen, and nothing is added.
	assert.deepEqual(fixed.fire("context", { messages }), [undefined]);
	const [{ systemPrompt }] = fixed.fire("before_agent_start", { systemPrompt: "ROBOT PROMPT" });
	assert.match(systemPrompt, /1\. pick\n\(2 pictures of this example: see the first message of the conversation\.\)/);
	assert.match(systemPrompt, /1\. pull\n\n## Example 3/);
	assert.match(systemPrompt, /1\. pick bowl\n\(1 picture of this example: /);
	const [sent] = fixed.fire("context", { messages });
	assert.deepEqual(sent.messages.slice(1), messages);
	assert.equal(sent.messages[0].role, "custom");
	const content = sent.messages[0].content;
	assert.match(content[0].text, /show nothing of the scene now/);
	assert.deepEqual(
		content.slice(1).map((x: any) => (x.type === "image" ? [x.mimeType, x.data] : x.text)),
		[
			"Example 1, picture 1 of 2: the start",
			["image/png", png(1).toString("base64")],
			"Example 1, picture 2 of 2",
			["image/png", png(2).toString("base64")],
			"Example 3, picture 1 of 1",
			["image/jpeg", jpg(3).toString("base64")],
		],
	);
	// The next request starts with the same message, so that a provider's prefix cache holds it.
	const [next] = fixed.fire("context", { messages: [...messages, { role: "assistant", content: [] }] });
	assert.deepEqual(next.messages[0], sent.messages[0]);
	assert.deepEqual((fixed.dm.result().demos as any).frames, [
		{ example: "mug", file: "a.png", sha256: a.sha256 },
		{ example: "mug", file: "b.png", sha256: b.sha256 },
		{ example: "bowl", file: "c.jpg", sha256: c.sha256 },
	]);
	// Retrieved: the pictures are those of the examples taken, under their numbers in the section.
	const one = run({ demos: "1" }, "put the bowl on the plate now");
	one.fire("session_start");
	one.fire("before_agent_start", { systemPrompt: "P" });
	const [got] = one.fire("context", { messages });
	assert.deepEqual(got.messages[0].content.filter((x: any) => x.type === "text").slice(1), [
		{ type: "text", text: "Example 1, picture 1 of 1" },
	]);
	assert.deepEqual(
		(one.dm.result().demos as any).frames.map((x: any) => x.example),
		["bowl"],
	);
	// An example past the section's bound is not shown, nor are its pictures.
	const long = [
		{ id: "one", task: { task: "x" }, text: "x".repeat(8_000), frames: [a] },
		{ id: "two", task: { task: "y" }, text: "y".repeat(8_000), frames: [b] },
	];
	const cut = fakePi({ "demos-file": demosFile(join(d, "long"), long) });
	const cutDemos = demos(cut.pi, { robot: "toy", task: () => ({ task: "stack" }) });
	assert.equal(cutDemos.configError(), undefined);
	cut.fire("session_start");
	cut.fire("before_agent_start", { systemPrompt: "P" });
	assert.equal(cut.fire("context", { messages })[0].messages[0].content.length, 3);
	const cutRecord = cutDemos.result().demos as any;
	assert.deepEqual([cutRecord.shown, cutRecord.frames.map((x: any) => x.example)], [["one"], ["one"]]);
	// Examples without pictures add no message and no `frames`.
	const none = run({ demos: "1" }, "open the drawer");
	none.fire("session_start");
	none.fire("before_agent_start", { systemPrompt: "P" });
	assert.deepEqual(none.fire("context", { messages }), [undefined]);
	assert.ok(!("frames" in (none.dm.result().demos as any)));
	// A run whose planner is shown no picture refuses the file; one without pictures runs.
	const blind = () => "--keep-images 0 shows the planner none";
	assert.match(run({}, "stack", blind).dm.configError() ?? "", /demos\.json has pictures, and --keep-images 0 shows/);
	demosFile(d, [{ task: { task: "x" }, text: "t" }]);
	assert.equal(run({}, "stack", blind).dm.configError(), undefined);
	assert.equal(framesContent([{ n: 1, frames: [] }]), undefined);
});

/** A recorded session of `shots` calls, each result holding the pictures given; and an abandoned branch with one. */
function session(shots: Buffer[][], o: { id?: string; task?: string } = {}) {
	const lines: any[] = [
		{ type: "session", version: 3, id: o.id ?? "s", timestamp: "2026-12-22T10:00:00.000Z", cwd: "/" },
	];
	let parent: string | null = null;
	const add = (e: any) => {
		const id = `e${lines.length}`;
		lines.push({ ...e, id, parentId: parent });
		parent = id;
	};
	const call = (id: string, name: string, images: Buffer[]) => {
		add({
			type: "message",
			message: { role: "assistant", content: [{ type: "toolCall", id, name, arguments: {} }] },
		});
		const content = images.map((b) => ({ type: "image", mimeType: "image/png", data: b.toString("base64") }));
		add({ type: "message", message: { role: "toolResult", toolCallId: id, toolName: name, content } });
	};
	add({ type: "custom", customType: "robot_task", data: { robot: "toy", task: o.task ?? "stack", seed: "0" } });
	add({ type: "message", message: { role: "user", content: [{ type: "image", data: png(99).toString("base64") }] } });
	const fork = parent;
	call("left", "abandoned", [png(98)]);
	parent = fork;
	for (const [i, images] of shots.entries()) call(`c${i}`, i ? "move" : "observe", images);
	add({ type: "custom", customType: "robot_result", data: { robot: "toy", success: true, turns: shots.length } });
	return `${lines.map((l) => JSON.stringify(l)).join("\n")}\n`;
}

test("the pictures taken from a session are of evenly spaced tool results, captioned by the calls' numbers", () => {
	assert.deepEqual(spaced([0, 1, 2, 3, 4], 3), [0, 2, 4]);
	assert.deepEqual(spaced([0, 1, 2], 5), [0, 1, 2]);
	assert.deepEqual(spaced([0, 1, 2], 1), [2]);
	const messages = session([[png(0), png(10)], [], [png(2)], [png(3)], [jpg(4)]])
		.trim()
		.split("\n")
		.map((l) => JSON.parse(l))
		.filter((e) => e.type === "message" && !JSON.stringify(e).includes("left"))
		.map((e) => e.message);
	const taken = (n: number, calls = 60) => framesFromSession(messages, n, calls).map((x) => [x.caption, x.extension]);
	assert.deepEqual(taken(3), [
		["after call 1 (observe), view 1 of 2", "png"],
		["after call 1 (observe), view 2 of 2", "png"],
		["after call 4 (move)", "png"],
		["after call 5 (move)", "jpg"],
	]);
	// A result past the calls the example's text lists is left out: its number would name nothing there.
	assert.deepEqual(taken(9, 3).at(-1), ["after call 3 (move)", "png"]);
});

test("episodes.mjs freeze --frames writes each episode's pictures beside the file, from the session it came from", (t) => {
	const d = tmp(t);
	const [runs, store] = [join(d, "runs"), join(d, "store")];
	mkdirSync(runs);
	const file = join(runs, "2026-12-22T10-00-00-000Z_s.jsonl");
	writeFileSync(file, session([[png(0)], [png(1)], [png(2)]]));
	writeFileSync(join(runs, "2026-12-22T11-00-00-000Z_t.jsonl"), session([[]], { id: "t", task: "blind" }));
	const ids = readdirSync(runs)
		.sort()
		.map((name) => {
			const e = episodeFromSession(readFileSync(join(runs, name), "utf8"), name);
			assert.ok("episode" in e);
			return writeEpisode(store, e.episode).id;
		});
	const freeze = (...args: string[]) =>
		spawnSync(process.execPath, [SCRIPT, "freeze", store, "--robot", "toy", ...args], { encoding: "utf8" });
	const out = join(d, "demos.json");
	const r = freeze("--ids", ids[0], "--out", out, "--frames", "2", runs);
	assert.equal(r.status, 0, r.stderr);
	const read = readDemoFile(out);
	assert.deepEqual(JSON.parse(r.stdout), { out, sha256: read.sha256, examples: [ids[0]], frames: [2] });
	const frames = read.demos.examples[0].frames;
	assert.deepEqual(
		frames.map((f) => [f.file, f.caption, f.data]),
		[
			[`demos-frames/${ids[0]}-01.png`, "after call 1 (observe)", png(0).toString("base64")],
			[`demos-frames/${ids[0]}-02.png`, "after call 3 (move)", png(2).toString("base64")],
		],
	);
	assert.equal(readdirSync(join(d, "demos-frames")).length, 2);
	const fails = (why: RegExp, ...args: string[]) => {
		const x = freeze(...args);
		assert.equal(x.status, 1, args.join(" "));
		assert.match(x.stderr, why);
	};
	const other = join(d, "other.json");
	fails(/demos\.json exists; a frozen file is never rewritten/, "--ids", ids[0], "--out", out, "--frames", "1", runs);
	mkdirSync(join(d, "taken-frames"));
	const taken = join(d, "taken.json");
	fails(/taken-frames exists/, "--ids", ids[0], "--out", taken, "--frames", "1", runs);
	fails(/holds no picture/, "--ids", ids[1], "--out", other, "--frames", "1", runs);
	fails(
		/is not among those given/,
		"--ids",
		ids[0],
		"--out",
		other,
		"--frames",
		"1",
		join(runs, readdirSync(runs)[1]),
	);
	fails(/--frames must be a whole number/, "--ids", ids[0], "--out", other, "--frames", "0", runs);
	fails(/usage: /, "--ids", ids[0], "--out", other, "--frames", "1");
	fails(/usage: /, "--ids", ids[0], "--out", other, runs);
	fails(/gone does not exist/, "--ids", ids[0], "--out", other, "--frames", "1", join(d, "gone"));
	// More pictures, or more bytes of them, than a prompt shows would never be shown; one no request takes is left out.
	const add = (id: string, images: Buffer[][]) => {
		const at = join(runs, `2026-12-22T12-00-00-000Z_${id}.jsonl`);
		writeFileSync(at, session(images, { id }));
		const e = episodeFromSession(readFileSync(at, "utf8"), at);
		assert.ok("episode" in e);
		return writeEpisode(store, e.episode).id;
	};
	const views = add("views", [Array.from({ length: MAX_FRAMES + 1 }, (_, i) => png(i))]);
	fails(/41 pictures of episode .*; a prompt shows at most 40/, "--ids", views, "--out", other, "--frames", "1", runs);
	const heavy = add("heavy", [Array.from({ length: 4 }, (_, i) => png(i, 3_600_000))]);
	fails(/hold more than 12000000 bytes/, "--ids", heavy, "--out", other, "--frames", "1", runs);
	const huge = add("huge", [[png(1, MAX_FRAME_BYTES)]]);
	fails(/holds no picture/, "--ids", huge, "--out", other, "--frames", "1", runs);
	assert.ok(!existsSync(other) && !existsSync(join(d, "other-frames")) && !existsSync(taken));
});
