/**
 * --listen (src/observation/listen.ts): the operator's spoken clips from a spool folder, as text, over a stand-in for
 * the speech-recognition server (the services' components/asr_server.py) that returns the text the test gave each
 * clip. The clips are synthesized here (tones and silence); no recorded voice is in the repository.
 */

import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import {
	chmodSync,
	mkdirSync,
	mkdtempSync,
	realpathSync,
	renameSync,
	rmSync,
	truncateSync,
	writeFileSync,
} from "node:fs";
import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai/providers/faux";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { loadRegistry } from "../src/infra/modules/index.ts";
import { runModules } from "../src/infra/modules/run.ts";
import type { UnitsSpec } from "../src/modes/units/index.ts";
import {
	HEARD_ENTRY,
	LISTEN_TOOL,
	listen,
	MAX_CLIP_BYTES,
	SPEECH_MESSAGE,
	withoutWake,
} from "../src/observation/listen.ts";
import { NON_MOTION } from "../src/planner/closed-loop.ts";
import { EXTRAS, extrasInPureMode } from "../src/primitives/optional.ts";
import { defineRobot, RESULT_ENTRY } from "../src/robot.ts";
import { deployFlags } from "./helpers/deployment.ts";
import { within, withSession } from "./helpers/pi-session.ts";

type Handler = (event: any, ctx: any) => unknown;

/** A 16-bit PCM mono WAV of a tone (`hz` 0: silence); each frequency gives other bytes. */
function wav(hz: number, seconds = 0.5, rate = 16_000): Buffer {
	const n = Math.round(seconds * rate);
	const data = Buffer.alloc(n * 2);
	for (let i = 0; i < n; i++) data.writeInt16LE(Math.round(3000 * Math.sin((2 * Math.PI * hz * i) / rate)), i * 2);
	const h = Buffer.alloc(44);
	h.write("RIFF", 0);
	h.writeUInt32LE(36 + data.length, 4);
	h.write("WAVEfmt ", 8);
	h.writeUInt32LE(16, 16);
	h.writeUInt16LE(1, 20);
	h.writeUInt16LE(1, 22);
	h.writeUInt32LE(rate, 24);
	h.writeUInt32LE(rate * 2, 28);
	h.writeUInt16LE(2, 32);
	h.writeUInt16LE(16, 34);
	h.write("data", 36);
	h.writeUInt32LE(data.length, 40);
	return Buffer.concat([h, data]);
}

const digest = (b: Buffer) => createHash("sha256").update(b).digest("hex");

/** The speech-recognition server's stand-in: `say` gives a clip its text; `calls` are the clips it was sent. */
async function fakeAsr(service = "asr") {
	const texts = new Map<string, string>();
	const gated = new Set<string>();
	const slow = new Map<string, number>();
	const calls: string[] = [];
	const answers: string[] = [];
	const o = { delayMs: 0, fail: "" };
	const server = createServer((req, res) => {
		let body = "";
		req.on("data", (c) => {
			body += c;
		});
		req.on("end", async () => {
			const { method, kwargs } = JSON.parse(body || "{}") as { method?: string; kwargs?: { wav_base64?: string } };
			let reply: unknown;
			if (method === "healthz") reply = { ok: true, result: { status: "ok", service, pid: process.pid } };
			else if (method === "asr.transcribe") {
				const clip = digest(Buffer.from(String(kwargs?.wav_base64), "base64"));
				calls.push(clip);
				const wait = slow.get(clip) ?? o.delayMs;
				if (wait) await new Promise((r) => setTimeout(r, wait));
				// As the server answers: a gated clip names no model, any other the model that ran on it.
				reply = o.fail
					? { ok: false, error: o.fail }
					: gated.has(clip)
						? { ok: true, result: { text: "", segments: [], gated: true, model: null } }
						: {
								ok: true,
								result: { text: texts.get(clip) ?? "", segments: [], gated: false, model: "fake tiny.en" },
							};
				answers.push(clip);
			} else reply = { ok: false, error: `unexpected ${method}` };
			const text = JSON.stringify(reply);
			res.writeHead(200, { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(text) });
			res.end(text);
		});
	});
	await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
	server.unref();
	return {
		url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
		calls,
		o,
		say: (clip: Buffer, text: string) => texts.set(digest(clip), text),
		/** The server's silence gate fires on this clip. */
		gate: (clip: Buffer) => gated.add(digest(clip)),
		/** This clip's transcription takes `ms`. */
		slow: (clip: Buffer, ms: number) => slow.set(digest(clip), ms),
		sent: (clip: Buffer) => calls.filter((c) => c === digest(clip)).length,
		/** How often this clip's transcription was answered. */
		answered: (clip: Buffer) => answers.filter((c) => c === digest(clip)).length,
		close: () => server.close(),
	};
}

/** A spool folder and a recorder that writes each clip beside it and renames it in, as the protocol asks. */
function spool() {
	const root = mkdtempSync(join(tmpdir(), "pi-listen-"));
	const dir = join(root, "spool");
	const staging = join(root, "staging");
	mkdirSync(dir);
	mkdirSync(staging);
	return {
		dir,
		drop(name: string, bytes: Buffer) {
			writeFileSync(join(staging, name), bytes);
			renameSync(join(staging, name), join(dir, name));
		},
		cleanup: () => rmSync(root, { recursive: true, force: true }),
	};
}

/**
 * A stub pi: handlers in registration order, `input` as pi's runner chains it (a transform passes on, handled stops),
 * custom entries and messages on the session branch, and the messages sent with their options.
 */
function fakePi(values: Record<string, unknown> = {}, hasUI = false, model?: string) {
	values = deployFlags(values);
	const handlers = new Map<string, Handler[]>();
	const flags: Record<string, unknown> = {};
	const tools = new Map<string, any>();
	const entries: { type: string; data: any }[] = [];
	const messages: { message: any; options: any }[] = [];
	const branch: any[] = [];
	const notes: string[] = [];
	let active: string[] = [];
	let shutdowns = 0;
	const pi = {
		on: (name: string, fn: Handler) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, o: { default?: unknown }) => {
			flags[name] = name in values ? values[name] : o.default;
		},
		getFlag: (name: string) => flags[name],
		registerTool: (t: any) => tools.set(t.name, t),
		registerCommand: () => {},
		setActiveTools: (names: string[]) => {
			active = names;
		},
		getActiveTools: () => active,
		getThinkingLevel: () => "off",
		appendEntry: (type: string, data: any) => {
			entries.push({ type, data });
			branch.push({ type: "custom", customType: type, data });
		},
		sendMessage: async (message: any, options: any) => {
			messages.push({ message, options });
			branch.push({ type: "custom_message", ...message });
		},
		events: { emit: () => {}, on: () => () => {} },
	} as unknown as ExtensionAPI;
	const dir = mkdtempSync(join(tmpdir(), "pi-listen-session-"));
	const ctx = {
		hasUI,
		...(model
			? { model: { provider: model.slice(0, model.indexOf("/")), id: model.slice(model.indexOf("/") + 1) } }
			: {}),
		cwd: dir,
		ui: { notify: (text: string) => notes.push(text) },
		shutdown: () => {
			shutdowns++;
		},
		abort: () => {},
		sessionManager: {
			getBranch: () => branch,
			getEntries: () => branch,
			getSessionDir: () => dir,
			getSessionFile: () => undefined,
			getSessionId: () => "sess",
		},
	};
	async function emit(name: string, event: Record<string, unknown> = {}) {
		let result: any;
		for (const fn of handlers.get(name) ?? []) result = (await fn({ type: name, ...event }, ctx)) ?? result;
		return result;
	}
	async function input(text: string, streamingBehavior?: "steer" | "followUp") {
		let current = text;
		for (const fn of handlers.get("input") ?? []) {
			const r: any = await fn({ type: "input", text: current, source: "interactive", streamingBehavior }, ctx);
			if (r?.action === "handled") return { action: "handled" };
			if (r?.action === "transform") current = r.text;
		}
		return current === text ? { action: "continue" } : { action: "transform", text: current };
	}
	const heardEntries = () => entries.filter((e) => e.type === HEARD_ENTRY).map((e) => e.data);
	return {
		pi,
		flags,
		tools,
		entries,
		messages,
		notes,
		emit,
		input,
		heardEntries,
		active: () => active,
		shutdowns: () => shutdowns,
	};
}

/** The module alone over a stub pi, looking at the folder only when the test polls. */
function module(
	values: Record<string, unknown>,
	o: { hasUI?: boolean; live?: () => boolean; over?: () => boolean } = {},
) {
	const f = fakePi(values, o.hasUI);
	const ended: string[] = [];
	let step = 0;
	const lis = listen(f.pi, {
		robot: "toy",
		step: () => step,
		live: o.live ?? (() => true),
		over: o.over ?? (() => false),
		unavailable: (why) => ended.push(why),
		pollMs: 0,
	});
	return {
		...f,
		lis,
		ended,
		setStep: (n: number) => {
			step = n;
		},
		async start() {
			await f.emit("session_start");
			await lis.start();
		},
	};
}

/** Wait until `ok` holds (the robot's own watch looks every 250 ms). */
async function until(ok: () => boolean, what: string, ms = 10_000) {
	const end = Date.now() + ms;
	while (!ok()) {
		if (Date.now() > end) throw new Error(`timed out waiting for ${what}`);
		await new Promise((r) => setTimeout(r, 50));
	}
}

test("a new clip is one operator line that steers the running turn, heard once, also after a restart", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	// Said before the session: not this episode's.
	const before = wav(200);
	asr.say(before, "this was said before the robot listened");
	s.drop("0-before.wav", before);
	const m = module({ listen: s.dir, asr: asr.url });
	await m.start();
	const a = wav(300);
	asr.say(a, "pick up the red cup");
	// A part file and a hidden name are no clips yet; the recorder's rename makes one.
	writeFileSync(join(s.dir, "1-a.wav.part"), a);
	writeFileSync(join(s.dir, ".1-a.wav"), a);
	m.setStep(4);
	s.drop("1-a.wav", a);
	await m.lis.poll();
	assert.equal(m.messages.length, 1);
	const [{ message, options }] = m.messages;
	assert.deepEqual(options, { deliverAs: "steer" });
	assert.equal(message.customType, SPEECH_MESSAGE);
	assert.equal(message.display, true);
	assert.match(
		message.content,
		/^The operator said \(speech recognition, which can mishear words\): pick up the red cup$/,
	);
	assert.deepEqual({ ...message.details, t: 0 }, { text: "pick up the red cup", clip: "1-a.wav", step: 4, t: 0 });
	assert.equal(asr.sent(before), 0, "a clip in the folder at the start is never sent");
	// Looking again hears nothing new.
	await m.lis.poll();
	await m.lis.poll();
	assert.equal(m.messages.length, 1);
	assert.equal(asr.sent(a), 1);
	// A restart (a new session start on the same branch): what was heard is not heard again, also when the clip was
	// removed and the recorder writes its name again (the session's entries hold the name); a new clip is.
	rmSync(join(s.dir, "1-a.wav"));
	await m.start();
	const again = wav(350);
	asr.say(again, "a new clip under an old name");
	s.drop("1-a.wav", again);
	await m.lis.poll();
	assert.equal(m.messages.length, 1);
	assert.equal(asr.sent(again), 0);
	const b = wav(400);
	asr.say(b, "now the blue one");
	s.drop("2-b.wav", b);
	await m.lis.poll();
	assert.deepEqual(
		m.messages.map((x) => x.message.details.text),
		["pick up the red cup", "now the blue one"],
	);
	assert.equal(asr.sent(a), 1);
	// Clips that arrive together are heard oldest first, each once.
	const c = wav(500);
	const d = wav(600);
	asr.say(c, "slower");
	asr.say(d, "stop");
	s.drop("4-d.wav", d);
	await new Promise((r) => setTimeout(r, 20));
	s.drop("3-c.wav", c);
	await Promise.all([m.lis.poll(), m.lis.poll(), m.lis.poll()]);
	assert.deepEqual(
		m.messages.map((x) => x.message.details.text),
		["pick up the red cup", "now the blue one", "stop", "slower"],
	);
	assert.deepEqual(
		(m.lis.result() as any).heard.map((h: any) => [h.clip, h.text]),
		[
			["1-a.wav", "pick up the red cup"],
			["2-b.wav", "now the blue one"],
			["4-d.wav", "stop"],
			["3-c.wav", "slower"],
		],
	);
	assert.equal((m.lis.result() as any).listen_errors, 0);
	assert.equal(m.heardEntries().length, 4);
});

for (const as of ["correction", "instruction"] as const)
	test(`a clip that comes while the robot is starting is never sent or heard (${as}), nor is one after the episode ended`, async (t) => {
		const asr = await fakeAsr();
		const s = spool();
		t.after(() => {
			asr.close();
			s.cleanup();
		});
		let phase: "starting" | "live" | "over" = "starting";
		const m = module(
			{ listen: s.dir, asr: asr.url, "listen-as": as, "listen-wait": "1" },
			{ live: () => phase === "live", over: () => phase === "over" },
		);
		await m.start();
		// Renamed in after the session's start and before the robot is up: a remark about the cell before this one.
		const a = wav(300);
		asr.say(a, "that last one was wrong");
		s.drop("a.wav", a);
		await m.lis.poll();
		assert.equal(asr.sent(a), 0, "not before the robot is up");
		assert.deepEqual(
			m.heardEntries().map((e) => [e.clip, e.skipped, e.step, e.text, e.model]),
			[["a.wav", "before the robot was up", null, undefined, undefined]],
		);
		// The robot comes up: the clip is still in the folder, and is neither a line nor the request.
		phase = "live";
		await m.lis.poll();
		await m.lis.poll();
		if (as === "instruction") assert.deepEqual(await m.input("Solve the task."), { action: "handled" });
		assert.equal(asr.sent(a), 0, "nor once it is up");
		assert.equal(m.messages.length, 0);
		assert.equal(m.heardEntries().length, 1);
		assert.deepEqual((m.lis.result() as any).heard, []);
		// Nor after a restart: the session's entry holds the name.
		phase = "starting";
		await m.start();
		phase = "live";
		await m.lis.poll();
		assert.equal(asr.sent(a), 0);
		// After the episode ended nothing is sent and nothing more is recorded.
		phase = "over";
		const b = wav(400);
		asr.say(b, "go right");
		s.drop("b.wav", b);
		await m.lis.poll();
		assert.equal(asr.sent(b), 0);
		assert.equal(m.heardEntries().length, 1);
	});

test("a transcription out when the watch stops or the episode ends is dropped", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	let live = true;
	const m = module({ listen: s.dir, asr: asr.url }, { live: () => live, over: () => !live });
	await m.start();
	const a = wav(300);
	asr.say(a, "go left");
	s.drop("a.wav", a);
	asr.o.delayMs = 300;
	const out = m.lis.poll();
	await until(() => asr.sent(a) === 1, "the transcription request");
	m.lis.stop();
	await out;
	assert.equal(m.messages.length, 0);
	assert.deepEqual(m.heardEntries(), []);
	// The episode ends while a transcription is out: its text is dropped.
	await m.start();
	const c = wav(500);
	asr.say(c, "go back");
	s.drop("c.wav", c);
	const late = m.lis.poll();
	await until(() => asr.sent(c) === 1, "the transcription request");
	live = false;
	await late;
	assert.equal(m.messages.length, 0);
	assert.deepEqual(m.heardEntries(), []);
});

test("the wake word: only utterances with it count, as a whole word in any case, and it is taken out", async (t) => {
	assert.equal(withoutWake("Robot, pick up the cup.", "robot"), "pick up the cup.");
	assert.equal(withoutWake("hey ROBOT stop!", "robot"), "hey stop!");
	assert.equal(withoutWake("put it down, robot.", "robot"), "put it down");
	assert.equal(withoutWake("robots are everywhere", "robot"), undefined);
	assert.equal(withoutWake("the robot's arm is up", "robot"), undefined);
	assert.equal(withoutWake("a robot-arm", "robot"), undefined);
	// The left side is a boundary too: the word at the end of a longer one is not it.
	assert.equal(withoutWake("the minirobot stops", "robot"), undefined);
	assert.equal(withoutWake("a mini-robot stops", "robot"), undefined);
	assert.equal(withoutWake("Robot.", "robot"), "");
	assert.equal(withoutWake("Röbi, links", "röbi"), "links");

	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	const m = module({ listen: s.dir, asr: asr.url, "listen-wake": "Robot" });
	assert.equal(m.lis.configError(), undefined);
	await m.start();
	const said: [string, string][] = [
		["1.wav", "Robot, move to the left."],
		["2.wav", "the robots are slow"],
		["3.wav", "what a nice day"],
		["4.wav", "robot"],
		["5.wav", "OK ROBOT stop"],
		["6.wav", "the minirobot stops"],
	];
	for (const [i, [name, text]] of said.entries()) {
		const clip = wav(300 + 50 * i);
		asr.say(clip, text);
		s.drop(name, clip);
		await new Promise((r) => setTimeout(r, 10));
	}
	await m.lis.poll();
	assert.deepEqual(
		m.messages.map((x) => x.message.details.text),
		["move to the left.", "OK stop"],
	);
	// The skipped ones are recorded without their words.
	const skipped = m.heardEntries().filter((e) => e.skipped);
	assert.deepEqual(
		skipped.map((e) => [e.clip, e.skipped]),
		[
			["2.wav", "no wake word"],
			["3.wav", "no wake word"],
			["4.wav", "wake word only"],
			["6.wav", "no wake word"],
		],
	);
	for (const e of skipped) assert.equal(e.text, undefined);
	assert.match(
		module({ listen: s.dir, asr: asr.url, "listen-wake": "hey robot" }).lis.configError() ?? "",
		/one word/,
	);
});

test("listen returns what was heard since its last call and moves nothing", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	assert.ok(NON_MOTION.has(LISTEN_TOOL));
	const m = module({ listen: s.dir, asr: asr.url });
	await m.start();
	assert.deepEqual(m.lis.tools(), [LISTEN_TOOL]);
	const call = async () => (await m.tools.get(LISTEN_TOOL).execute("id", {})).details.heard;
	assert.deepEqual(await call(), []);
	for (const [i, text] of ["left", "a bit more"].entries()) {
		const clip = wav(300 + 100 * i);
		asr.say(clip, text);
		m.setStep(i + 1);
		s.drop(`${i}.wav`, clip);
		await m.lis.poll();
	}
	assert.deepEqual(await call(), [
		{ text: "left", step: 1 },
		{ text: "a bit more", step: 2 },
	]);
	assert.deepEqual(await call(), []);
	const late = wav(900);
	asr.say(late, "stop there");
	s.drop("9.wav", late);
	await m.lis.poll();
	const r = await m.tools.get(LISTEN_TOOL).execute("id", {});
	assert.deepEqual(r.details.heard, [{ text: "stop there", step: 2 }]);
	assert.deepEqual(JSON.parse(r.content[0].text), r.details);
	assert.deepEqual(await call(), []);
	// A restart: what was heard before is not new to the tool.
	await m.start();
	assert.deepEqual(await call(), []);
});

test("silence, a failed transcription and a clip too large to read are recorded without words, and nothing is delivered", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	const m = module({ listen: s.dir, asr: asr.url });
	await m.start();
	// The server's gate fired on the first (no model ran); its model ran on the second and found no words.
	const quiet = wav(0);
	asr.gate(quiet);
	s.drop("1-quiet.wav", quiet);
	await m.lis.poll();
	s.drop("1-wordless.wav", wav(650));
	await m.lis.poll();
	asr.o.fail = "WAV encoding IEEE float is not supported: only 16-bit PCM (mono or stereo)";
	s.drop("2-float.wav", wav(700));
	await m.lis.poll();
	asr.o.fail = "";
	const big = join(s.dir, "..", "staging", "3-big.wav");
	writeFileSync(big, "");
	truncateSync(big, MAX_CLIP_BYTES + 1);
	renameSync(big, join(s.dir, "3-big.wav"));
	await m.lis.poll();
	assert.equal(m.messages.length, 0);
	const e = m.heardEntries();
	assert.deepEqual(
		e.map((x) => [x.clip, x.skipped ?? null, x.model ?? null, typeof x.error]),
		[
			["1-quiet.wav", "silence", null, "undefined"],
			["1-wordless.wav", "no speech", "fake tiny.en", "undefined"],
			["2-float.wav", null, null, "string"],
			["3-big.wav", null, null, "string"],
		],
	);
	for (const x of e) assert.equal(x.text, undefined);
	assert.match(e[2].error, /^asr\.transcribe: WAV encoding IEEE float is not supported/);
	assert.match(e[3].error, /more than the 33554432 read/);
	assert.equal(asr.calls.length, 3, "the large clip is not sent");
	assert.deepEqual(m.lis.result(), { heard: [], listen_errors: 2 });
	assert.equal(m.notes.length, 0, "no UI: the errors go to stderr");
});

test("the spool folder is checked before anything is read: never under ~/.pi (a temporary HOME), and it must be a folder", async (t) => {
	const asr = await fakeAsr();
	const home = mkdtempSync(join(tmpdir(), "pi-listen-home-"));
	const saved = process.env.HOME;
	t.after(() => {
		process.env.HOME = saved;
		asr.close();
		rmSync(home, { recursive: true, force: true });
	});
	process.env.HOME = home;
	const underPi = join(home, ".pi", "agent", "spool");
	mkdirSync(underPi, { recursive: true });
	writeFileSync(join(underPi, "clip.wav"), wav(300));
	const refused = module({ listen: underPi, asr: asr.url });
	assert.match(refused.lis.configError() ?? "", /--listen: a spool folder is never under .*\.pi \(pi's own state\)/);
	// The session start does not even list it.
	await refused.emit("session_start");
	await refused.lis.start();
	await refused.lis.poll();
	assert.equal(asr.calls.length, 0);
	const link = join(home, "spool-link");
	spawnSync("ln", ["-s", underPi, link]);
	assert.match(module({ listen: link, asr: asr.url }).lis.configError() ?? "", /never under/);
	assert.match(module({ listen: join(home, "nope"), asr: asr.url }).lis.configError() ?? "", /no folder at/);
	writeFileSync(join(home, "file.wav"), wav(300));
	assert.match(module({ listen: join(home, "file.wav"), asr: asr.url }).lis.configError() ?? "", /is not a folder/);
	// A folder it may not list (root lists any).
	if (process.getuid?.() !== 0) {
		const locked = join(home, "locked");
		mkdirSync(locked);
		chmodSync(locked, 0o300);
		try {
			assert.match(
				module({ listen: locked, asr: asr.url }).lis.configError() ?? "",
				/spool folder .* cannot be read/,
			);
		} finally {
			chmodSync(locked, 0o700);
		}
	}
	assert.match(module({ listen: home, asr: "off" }).lis.configError() ?? "", /services\.asr is off/);
	assert.equal(module({ listen: home, asr: asr.url }).lis.configError(), undefined);
	assert.match(
		module({ listen: home, asr: asr.url, "listen-as": "command" }).lis.configError() ?? "",
		/--listen-as must be correction or instruction/,
	);
});

test("the start fails closed when the speech recognizer does not answer, or answers as another service", async (t) => {
	const s = spool();
	const other = await fakeAsr("sam3");
	t.after(() => {
		other.close();
		s.cleanup();
	});
	const down = module({ listen: s.dir, asr: "http://127.0.0.1:9" });
	await down.emit("session_start");
	await assert.rejects(
		down.lis.start(),
		/--listen: the speech recognition server \(services\.asr, .*\) does not answer/,
	);
	const wrong = module({ listen: s.dir, asr: other.url });
	await wrong.emit("session_start");
	await assert.rejects(wrong.lis.start(), /answers as "sam3", not as the speech recognition server/);
});

test("instruction mode: the first utterance becomes the request; with none in time a run without a UI ends, a UI is told", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	const m = module({ listen: s.dir, asr: asr.url, "listen-as": "instruction", "listen-wait": "20" });
	assert.equal(m.lis.mode(), "instruction");
	await m.start();
	m.lis.tools();
	const prompt = m.input("Solve the task.");
	const first = wav(300);
	const second = wav(400);
	asr.say(first, "bring me the green apple");
	asr.say(second, "the one on the left");
	s.drop("1.wav", first);
	await new Promise((r) => setTimeout(r, 20));
	s.drop("2.wav", second);
	await m.lis.poll();
	assert.deepEqual(await prompt, {
		action: "transform",
		text: "The operator's spoken request (speech recognition, which can mishear words): bring me the green apple",
	});
	// No operator line in this mode: the rest is the tool's.
	assert.equal(m.messages.length, 0);
	assert.deepEqual(
		m.heardEntries().map((e) => [e.clip, e.request ?? false]),
		[
			["1.wav", true],
			["2.wav", false],
		],
	);
	assert.deepEqual((await m.tools.get(LISTEN_TOOL).execute("id", {})).details.heard, [
		{ text: "bring me the green apple", step: 0 },
		{ text: "the one on the left", step: 0 },
	]);
	// A later prompt goes as typed; a prompt queued while the agent runs is never held.
	assert.deepEqual(await m.input("go on"), { action: "continue" });
	// After a restart the request has come already.
	await m.start();
	assert.deepEqual(await m.input("and then?"), { action: "continue" });

	// No request within --listen-wait: without a UI the episode cannot run.
	const quiet = module({ listen: s.dir, asr: asr.url, "listen-as": "instruction", "listen-wait": "1" });
	await quiet.start();
	assert.deepEqual(await quiet.input("Solve the task."), { action: "handled" });
	assert.deepEqual(quiet.ended, ["--listen-as instruction: no request was heard within 1 s"]);
	// With a UI the operator is told and may prompt again.
	const ui = module({ listen: s.dir, asr: asr.url, "listen-as": "instruction", "listen-wait": "1" }, { hasUI: true });
	await ui.start();
	assert.deepEqual(await ui.input("Solve the task."), { action: "handled" });
	assert.deepEqual(ui.ended, []);
	assert.match(ui.notes.at(-1) ?? "", /no request was heard within 1 s; nothing was sent to the model/);
	// Without the tool (pure units and code mode) nothing is heard after the request.
	const pure = module({ listen: s.dir, asr: asr.url, "listen-as": "instruction", "listen-wait": "20" });
	await pure.start();
	const asked = pure.input("Solve the task.");
	const req = wav(1100);
	asr.say(req, "open the drawer");
	s.drop("10.wav", req);
	await pure.lis.poll();
	assert.equal((await asked).action, "transform");
	const after = wav(1200);
	asr.say(after, "never read");
	s.drop("11.wav", after);
	await pure.lis.poll();
	assert.equal(asr.sent(after), 0);
	// The folder is not even looked at any more: the later clip leaves no entry.
	assert.deepEqual(
		pure.heardEntries().map((e) => e.clip),
		["10.wav"],
	);
});

test("off: the flags at their defaults register, read, write and record nothing", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	const clip = wav(300);
	asr.say(clip, "hello");
	const m = module({ asr: asr.url });
	assert.equal(m.flags.listen, "");
	assert.equal(m.lis.on(), false);
	assert.equal(m.lis.mode(), undefined);
	assert.equal(m.lis.configError(), undefined);
	await m.start();
	s.drop("a.wav", clip);
	await m.lis.poll();
	assert.deepEqual(m.lis.tools(), []);
	assert.equal(m.tools.size, 0);
	assert.deepEqual(m.lis.result(), {});
	assert.deepEqual(await m.input("Solve the task."), { action: "continue" });
	assert.deepEqual([m.entries, m.messages, asr.calls], [[], [], []]);
});

const UNITS: UnitsSpec = {
	vectors: {
		MV_FWD: [1, 0, 0],
		MV_BACK: [-1, 0, 0],
		MV_LEFT: [0, -1, 0],
		MV_RIGHT: [0, 1, 0],
		MV_UP: [0, 0, 1],
		MV_DOWN: [0, 0, -1],
	},
	stepM: 0.02,
	apply: async () => ({ content: [], details: {} }),
};

/** A toy robot (units mode mounted) over the stub pi, started; its stderr line when it refused to start. */
async function toy(
	values: Record<string, unknown>,
	hasUI = false,
	o: { model?: string; flags?: string[]; start?: () => Promise<void> } = {},
) {
	const f = fakePi(values, hasUI, o.model);
	// Flags a real robot's modules register (--vla-alone, --code-oracle): string flags, off by default.
	for (const name of o.flags ?? []) f.pi.registerFlag(name, { type: "string", default: "" });
	const error = console.error;
	const stderr: string[] = [];
	console.error = (...a: unknown[]) => stderr.push(a.map(String).join(" "));
	try {
		defineRobot(f.pi, {
			name: "toy",
			task: [],
			keepImages: 1,
			units: UNITS,
			start: async () => {
				await o.start?.();
				return [];
			},
			result: () => ({}),
			finish: {
				description: "finish",
				parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
				result: (p) => ({ content: [{ type: "text", text: p.status }], details: p }),
			},
		});
		await f.emit("session_start");
	} finally {
		console.error = error;
		process.exitCode = undefined;
	}
	const refused = stderr.find((l) => l.startsWith("[toy] unavailable: "))?.slice("[toy] unavailable: ".length);
	return { ...f, refused, stderr };
}

/** The robot_result entry once the episode ran and the session ends. */
async function result(f: Awaited<ReturnType<typeof toy>>, ran = true) {
	if (ran) await f.emit("agent_start");
	await f.emit("session_shutdown");
	return f.entries.find((e) => e.type === RESULT_ENTRY)?.data;
}

test("a robot run records what it heard, the listen extra and its modules; without --listen none of it", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	const r = await toy({ listen: s.dir, asr: asr.url });
	assert.equal(r.refused, undefined, r.stderr.join("\n"));
	assert.ok(r.active().includes(LISTEN_TOOL), String(r.active()));
	const clip = wav(300);
	asr.say(clip, "a little higher");
	s.drop("a.wav", clip);
	await until(() => r.messages.length === 1, "the operator line");
	const done = await result(r);
	assert.deepEqual(
		done.heard.map((h: any) => [h.text, h.clip, h.step]),
		[["a little higher", "a.wav", null]],
	);
	assert.equal(typeof done.heard[0].t, "number");
	assert.equal(done.listen_errors, 0);
	assert.deepEqual(done.extras, ["listen"]);
	assert.ok(done.modules.includes("obs/audio:asr") && done.modules.includes("loop/human"), String(done.modules));
	assert.equal(done.modules.includes("obs/audio"), false);
	assert.equal(done.params.listen, s.dir);
	assert.equal(done.params["listen-as"], "correction");
	// Nothing is heard once the session ended.
	const late = wav(400);
	asr.say(late, "too late");
	s.drop("b.wav", late);
	await new Promise((r) => setTimeout(r, 600));
	assert.equal(asr.sent(late), 0);

	// Instruction mode records the module without the person in the loop.
	const ins = await toy({ listen: s.dir, asr: asr.url, "listen-as": "instruction" });
	assert.deepEqual(
		(await result(ins)).modules.filter((m: string) => m.startsWith("obs/audio") || m === "loop/human"),
		["obs/audio:asr"],
	);

	// Without --listen: no tool, no field, no extra, no module, no entry.
	const off = await toy({ asr: asr.url });
	assert.equal(off.active().includes(LISTEN_TOOL), false);
	assert.equal(off.tools.has(LISTEN_TOOL), false);
	const plain = await result(off);
	assert.equal(plain.heard, undefined);
	assert.equal(plain.listen_errors, undefined);
	assert.equal(plain.extras, undefined);
	assert.equal(
		plain.modules.some((m: string) => m.startsWith("obs/audio") || m === "loop/human"),
		false,
	);
	assert.deepEqual(off.heardEntries(), []);
});

test("pure units mode keeps the operator lines without the tool; MotorMind mode refuses --listen", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	assert.ok((EXTRAS as readonly string[]).includes("listen"));
	const pure = await toy({ listen: s.dir, asr: asr.url, units: "true" });
	assert.equal(pure.refused, undefined, pure.stderr.join("\n"));
	assert.equal(pure.active().includes(LISTEN_TOOL), false, String(pure.active()));
	assert.ok(pure.active().includes("act"));
	const clip = wav(300);
	asr.say(clip, "turn back");
	s.drop("a.wav", clip);
	await until(() => pure.messages.length === 1, "the operator line");
	const done = await result(pure);
	assert.deepEqual(
		done.heard.map((h: any) => h.text),
		["turn back"],
	);
	assert.ok(done.modules.includes("obs/audio:asr") && done.modules.includes("act/units"), String(done.modules));

	// The check itself: --listen is on when it names a folder, and only MotorMind refuses it.
	const flags = (values: Record<string, unknown>) =>
		({ getFlag: (n: string) => values[n] }) as unknown as ExtensionAPI;
	assert.match(extrasInPureMode(flags({ listen: s.dir, mm: "true" })) ?? "", /^--listen cannot run in MotorMind mode/);
	assert.equal(extrasInPureMode(flags({ listen: s.dir, units: "true" })), undefined);
	assert.equal(extrasInPureMode(flags({ listen: s.dir, code: "true" })), undefined);
	assert.equal(extrasInPureMode(flags({ listen: "", mm: "true" })), undefined);
	assert.match(
		extrasInPureMode(flags({ listen: s.dir, progress: true, units: "true" })) ?? "",
		/^--progress cannot run in pure --units mode/,
	);
});

test("a robot in instruction mode takes the spoken request as the prompt; none in time is an env_error", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	const r = await toy({ listen: s.dir, asr: asr.url, "listen-as": "instruction" });
	assert.equal(r.refused, undefined, r.stderr.join("\n"));
	const prompt = r.input("Solve the task.");
	const clip = wav(300);
	asr.say(clip, "wipe the table");
	s.drop("a.wav", clip);
	assert.deepEqual(await prompt, {
		action: "transform",
		text: "The operator's spoken request (speech recognition, which can mishear words): wipe the table",
	});
	const done = await result(r);
	assert.deepEqual(
		done.heard.map((h: any) => h.text),
		["wipe the table"],
	);
	assert.equal(done.env_error, false);

	const quiet = await toy({ listen: s.dir, asr: asr.url, "listen-as": "instruction", "listen-wait": "1" });
	const error = console.error;
	console.error = () => {};
	try {
		assert.deepEqual(await quiet.input("Solve the task."), { action: "handled" });
	} finally {
		console.error = error;
		process.exitCode = undefined;
	}
	assert.equal(quiet.shutdowns(), 1);
	assert.deepEqual(quiet.active(), []);
	const failed = await result(quiet, false);
	assert.deepEqual(
		[failed.env_error, failed.error],
		[true, "--listen-as instruction: no request was heard within 1 s"],
	);
	assert.equal(failed.modules, undefined, "a run that never ran records no modules");
	// The wait is one to 86,400 seconds.
	for (const [wait, why] of [
		["0", /--listen-wait must be at least 1, got "0"/],
		["86401", /--listen-wait must be at most 86400, got "86401"/],
	] as const)
		assert.match(
			(await toy({ listen: s.dir, asr: asr.url, "listen-as": "instruction", "listen-wait": wait })).refused ?? "",
			why,
		);
});

test("params-match.mjs: a result written before --listen existed is another configuration than a run with it", async (t) => {
	const s = spool();
	const asr = await fakeAsr();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	const r = await result(await toy({ asr: asr.url }));
	const old = { ...r, params: { ...r.params }, params_default: { ...r.params_default } };
	for (const name of ["listen", "listen-as", "listen-wake", "listen-wait"]) {
		delete old.params[name];
		delete old.params_default[name];
	}
	const file = join(s.dir, "..", "result.json");
	writeFileSync(file, JSON.stringify(old));
	const match = (args: string[]) =>
		spawnSync(process.execPath, [new URL("../src/scripts/params-match.mjs", import.meta.url).pathname, file], {
			encoding: "utf8",
			env: { ...process.env, PI_ARGS_JSON: JSON.stringify(args) },
		});
	assert.equal(match([]).status, 0);
	const listening = match(["--listen", s.dir]);
	assert.equal(listening.status, 2);
	assert.match(listening.stderr, /--listen ran "" \(unrecorded: its default when introduced\), now ".*spool"/);
});

test("the registry and the module list: obs/audio is operator speech as text, recorded with its implementation", () => {
	const audio = loadRegistry().find((m) => m.id === "obs/audio");
	assert.deepEqual([audio?.state, audio?.title], ["partial", "operator speech as text (environment sounds planned)"]);
	const facts = {
		robot: "toy",
		units: false,
		vdm: false,
		privileged: false,
		anchored: false,
		xpolicy: false,
		motormind: false,
		verified: false,
		keepImages: 1,
		memory: false,
		planner: "model",
		requires: [],
		tools: [],
	};
	const audioOf = (listen?: "correction" | "instruction") =>
		runModules({ ...facts, listen }).filter((m) => m.startsWith("obs/audio") || m === "loop/human");
	assert.deepEqual(audioOf("correction"), ["loop/human", "obs/audio:asr"]);
	assert.deepEqual(audioOf("instruction"), ["obs/audio:asr"]);
	assert.deepEqual(audioOf(undefined), []);
});

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

test("instruction mode with the tool: what is said after the request is heard and returned by listen", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	const m = module({ listen: s.dir, asr: asr.url, "listen-as": "instruction", "listen-wait": "20" });
	await m.start();
	m.lis.tools();
	const prompt = m.input("Solve the task.");
	const first = wav(300);
	asr.say(first, "set the table");
	s.drop("1.wav", first);
	await m.lis.poll();
	assert.equal((await prompt).action, "transform");
	const call = async () => (await m.tools.get(LISTEN_TOOL).execute("id", {})).details.heard;
	assert.deepEqual(await call(), [{ text: "set the table", step: 0 }]);
	// The request is in: a later clip is still sent, taken, and the tool's next call returns it.
	const later = wav(400);
	asr.say(later, "forks on the left");
	s.drop("2.wav", later);
	await m.lis.poll();
	assert.equal(asr.sent(later), 1);
	assert.deepEqual(await call(), [{ text: "forks on the left", step: 0 }]);
	assert.deepEqual(
		m.heardEntries().map((e) => [e.clip, e.text, e.request ?? false]),
		[
			["1.wav", "set the table", true],
			["2.wav", "forks on the left", false],
		],
	);
	assert.equal(m.messages.length, 0, "no operator line in this mode");
});

test("instruction mode: a prompt queued while the agent runs is never held for the request", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	const m = module({ listen: s.dir, asr: asr.url, "listen-as": "instruction", "listen-wait": "20" });
	await m.start();
	// No request yet: a first prompt would wait 20 s, a steering or follow-up message goes on at once, as typed.
	for (const behavior of ["steer", "followUp"] as const)
		assert.deepEqual(await within(2_000, m.input("a little left", behavior), "the queued prompt"), {
			action: "continue",
		});
	assert.deepEqual(m.ended, []);
	assert.deepEqual(m.heardEntries(), []);
});

test("pure instruction mode hears nothing after the request: what was said behind it is not taken", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	// A robot in pure units mode: no listen tool, so nothing could carry a later utterance to the planner.
	const r = await toy({ listen: s.dir, asr: asr.url, units: "true", "listen-as": "instruction", "listen-wait": "20" });
	assert.equal(r.refused, undefined, r.stderr.join("\n"));
	assert.equal(r.active().includes(LISTEN_TOOL), false);
	const first = wav(300);
	const second = wav(400);
	asr.say(first, "open the drawer");
	asr.say(second, "the top one");
	// Two clips 15 ms apart, heard in one look at the folder, before the prompt takes the first as the request.
	s.drop("1.wav", first);
	await sleep(15);
	s.drop("2.wav", second);
	await until(() => asr.answered(second) === 1, "both transcriptions");
	await sleep(50);
	assert.deepEqual(await r.input("Solve the task."), {
		action: "transform",
		text: "The operator's spoken request (speech recognition, which can mishear words): open the drawer",
	});
	assert.deepEqual(
		r.heardEntries().map((e) => [e.clip, e.text, e.request ?? false, e.skipped, e.model]),
		[
			["1.wav", "open the drawer", true, undefined, "fake tiny.en"],
			["2.wav", undefined, false, "after the request", "fake tiny.en"],
		],
	);
	const done = await result(r);
	assert.deepEqual(
		done.heard.map((h: any) => h.text),
		["open the drawer"],
	);
});

test("pure instruction mode: a clip with the server when the request is taken is not heard, and none is sent after it", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	// The module without its tool mounted, as pure units and code mode leave it.
	const m = module({ listen: s.dir, asr: asr.url, "listen-as": "instruction", "listen-wait": "20" });
	await m.start();
	const first = wav(300);
	const second = wav(400);
	asr.say(first, "open the drawer");
	asr.say(second, "the top one");
	asr.slow(second, 300);
	s.drop("1.wav", first);
	await sleep(15);
	s.drop("2.wav", second);
	const look = m.lis.poll();
	await until(() => asr.sent(second) === 1, "the second clip's request");
	// The first is held, the second is with the server: the prompt takes the request now.
	assert.equal((await m.input("Solve the task.")).action, "transform");
	await look;
	assert.deepEqual(
		m.heardEntries().map((e) => [e.clip, e.text, e.skipped]),
		[
			["1.wav", "open the drawer", undefined],
			["2.wav", undefined, "after the request"],
		],
	);
	assert.deepEqual(
		(m.lis.result() as any).heard.map((h: any) => h.text),
		["open the drawer"],
	);

	// A prompt that is already waiting takes the request the moment the first clip is heard: the second, found in
	// the same look, is not sent.
	const w = module({ listen: s.dir, asr: asr.url, "listen-as": "instruction", "listen-wait": "20" });
	await w.start();
	const asked = w.input("Solve the task.");
	const third = wav(500);
	const fourth = wav(600);
	asr.say(third, "close it again");
	asr.say(fourth, "gently");
	s.drop("3.wav", third);
	await sleep(15);
	s.drop("4.wav", fourth);
	await w.lis.poll();
	assert.equal((await asked).action, "transform");
	await w.lis.poll();
	assert.equal(asr.sent(fourth), 0);
	assert.deepEqual(
		w.heardEntries().map((e) => [e.clip, e.text, e.skipped, e.model]),
		[
			["3.wav", "close it again", undefined, "fake tiny.en"],
			["4.wav", undefined, "after the request", undefined],
		],
	);
	assert.deepEqual(
		(w.lis.result() as any).heard.map((h: any) => h.text),
		["close it again"],
	);
});

test("--listen is refused where nothing would read the words: --vla-alone, --code-oracle and the planners that build their own requests", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	const on = { listen: s.dir, asr: asr.url };
	const flags = ["vla-alone", "code-oracle"];
	// One robot per refused mode, in both listening modes: none starts, and the reason names the mode.
	for (const as of ["correction", "instruction"]) {
		const alone = await toy({ ...on, "listen-as": as, "vla-alone": "pi0" }, false, { flags });
		assert.match(alone.refused ?? "", /^--listen cannot run with --vla-alone \(the VLA runs alone: no planner reads/);
		const oracle = await toy({ ...on, "listen-as": as, "code-oracle": "lift" }, false, { flags });
		assert.match(oracle.refused ?? "", /^--listen cannot run with --code-oracle \(the reference program runs/);
		for (const model of ["flash/replay", "replay/session", "finetuned/local", "humanclaw-psv/base"]) {
			const provider = model.slice(0, model.indexOf("/"));
			const recorded = await toy({ ...on, "listen-as": as }, false, { model, flags });
			assert.match(
				recorded.refused ?? "",
				new RegExp(`^--listen cannot run with a ${provider}/ model \\(.*: its requests carry no operator line\\)`),
				model,
			);
			assert.deepEqual(recorded.active(), []);
		}
	}
	// A language model reads the session: it starts, with the flags registered and off.
	const model = await toy(on, false, { model: "anthropic/some-model", flags });
	assert.equal(model.refused, undefined, model.stderr.join("\n"));
	// Without --listen none of these modes is refused here.
	for (const o of [
		{ values: { asr: asr.url, "vla-alone": "pi0" } },
		{ values: { asr: asr.url, "code-oracle": "lift" } },
		{ values: { asr: asr.url }, model: "replay/session" },
	])
		assert.equal((await toy(o.values, false, { model: o.model, flags })).refused, undefined);
	// The check itself.
	const pi = (values: Record<string, unknown>) => ({ getFlag: (n: string) => values[n] }) as unknown as ExtensionAPI;
	assert.match(extrasInPureMode(pi({ listen: s.dir, "vla-alone": "pi0" })) ?? "", /--vla-alone/);
	assert.match(extrasInPureMode(pi({ listen: s.dir, "code-oracle": "x" })) ?? "", /--code-oracle/);
	assert.match(extrasInPureMode(pi({ listen: s.dir }), "finetuned") ?? "", /finetuned\/ model/);
	assert.equal(extrasInPureMode(pi({ listen: s.dir, "vla-alone": " ", "code-oracle": "" }), "openai"), undefined);
	assert.equal(extrasInPureMode(pi({ listen: "", "vla-alone": "pi0" }), "replay"), undefined);
});

test("a line transcribed during a run is held to the end of its turn; after a turn that ran finish it is skipped, and heard and robot_heard agree", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	let live = true;
	const m = module({ listen: s.dir, asr: asr.url }, { live: () => live, over: () => !live });
	await m.start();
	const say = async (name: string, hz: number, text: string) => {
		const clip = wav(hz);
		asr.say(clip, text);
		s.drop(name, clip);
		await m.lis.poll();
	};
	const assistant = (tool: string) => ({ role: "assistant", content: [{ type: "toolCall", name: tool }] });
	const texts = () => m.messages.map((x) => x.message.details.text);
	const heard = () => (m.lis.result() as any).heard.map((h: any) => h.text);
	await m.emit("agent_start");
	// While a turn runs the line waits: not a message yet, and not heard yet.
	await say("1.wav", 300, "more to the left");
	assert.deepEqual([texts(), heard(), m.heardEntries()], [[], [], []]);
	// The turn ends without finish: the line steers the next one.
	await m.emit("turn_end", { message: assistant("move"), toolResults: [{ toolName: "move", isError: false }] });
	assert.deepEqual(texts(), ["more to the left"]);
	assert.deepEqual(m.messages[0].options, { deliverAs: "steer" });
	assert.deepEqual(heard(), ["more to the left"]);
	// A finish a hook refused ended nothing: the line of that turn is delivered too.
	await say("2.wav", 400, "not yet");
	await m.emit("turn_end", { message: assistant("finish"), toolResults: [{ toolName: "finish", isError: true }] });
	assert.deepEqual(texts(), ["more to the left", "not yet"]);
	// A line that came while the finish reply streamed: finish ran, so the line is not delivered.
	await say("3.wav", 500, "wait, the other cup");
	live = false;
	await m.emit("turn_end", { message: assistant("finish"), toolResults: [{ toolName: "finish", isError: false }] });
	await m.emit("agent_end");
	assert.deepEqual(texts(), ["more to the left", "not yet"]);
	assert.deepEqual(heard(), ["more to the left", "not yet"]);
	assert.deepEqual(
		m.heardEntries().map((e) => [e.clip, e.text, e.skipped, e.model]),
		[
			["1.wav", "more to the left", undefined, "fake tiny.en"],
			["2.wav", "not yet", undefined, "fake tiny.en"],
			["3.wav", undefined, "after finish", "fake tiny.en"],
		],
	);
	// The result's heard is exactly the entries with a text.
	assert.deepEqual(
		heard(),
		m.heardEntries().flatMap((e) => (typeof e.text === "string" ? [e.text] : [])),
	);

	// An episode that ended another way (the robot broke, and the finish of that turn was refused): the held line is
	// recorded as such.
	live = true;
	await m.start();
	await m.emit("agent_start");
	await say("4.wav", 600, "hurry");
	live = false;
	await m.emit("turn_end", { message: assistant("finish"), toolResults: [{ toolName: "finish", isError: true }] });
	assert.deepEqual(m.heardEntries().at(-1)?.skipped, "after the episode ended");
	// Between runs a line goes into the session at once, as before.
	live = true;
	await m.start();
	await m.emit("agent_start");
	await m.emit("agent_end");
	await say("5.wav", 700, "start over");
	assert.equal(texts().at(-1), "start over");
	// A run whose turn_end never came gives its line out at its end.
	await m.emit("agent_start");
	await say("6.wav", 800, "one more");
	assert.notEqual(texts().at(-1), "one more");
	await m.emit("agent_end");
	assert.equal(texts().at(-1), "one more");
});

/** A toy robot with `move` and `finish` in a real pi session, listening to the spool. */
const listening = (pi: ExtensionAPI) => {
	const r = defineRobot(pi, {
		name: "toy",
		task: [],
		keepImages: 1,
		start: async () => ["move", "finish"],
		result: () => ({}),
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
			result: (p: { status: string }) => ({ content: [{ type: "text" as const, text: p.status }], details: p }),
		},
	});
	r.tool("move", "move", Type.Object({}), async () => ({ content: [{ type: "text", text: "moved" }], details: {} }));
};
const custom = (session: any, type: string) =>
	session.sessionManager
		.getEntries()
		.flatMap((e: any) => (e.type === "custom" && e.customType === type ? [e.data] : []));

test("in a real session a line that arrives while the finish reply streams starts no further turn and no second finish", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	const base = realpathSync(mkdtempSync(join(tmpdir(), "listen-session-")));
	t.after(() => {
		asr.close();
		s.cleanup();
		rmSync(base, { recursive: true, force: true });
	});
	const late = wav(300);
	asr.say(late, "no, the other cup");
	await withSession(
		base,
		[listening],
		async ({ session, faux }) => {
			faux.setResponses([
				// The planner is answering with finish when the operator speaks: the clip is transcribed before the reply ends.
				async () => {
					s.drop("late.wav", late);
					await until(() => asr.answered(late) === 1, "the transcription");
					await sleep(150);
					return fauxAssistantMessage(
						[fauxToolCall("finish", { status: "success", summary: "the cup is on the plate" })],
						{
							stopReason: "toolUse",
						},
					);
				},
				// What a further turn would answer: another finish, with another claim.
				fauxAssistantMessage([fauxToolCall("finish", { status: "failure", summary: "the operator objected" })], {
					stopReason: "toolUse",
				}),
				fauxAssistantMessage("done"),
			]);
			await within(30_000, session.prompt("Solve the task."), "the episode");
			assert.equal(faux.state.callCount, 1, "no request after the turn that ran finish");
			assert.equal(session.messages.filter((m: any) => m.role === "assistant").length, 1);
			assert.equal(
				session.sessionManager
					.getEntries()
					.filter((e: any) => e.type === "custom_message" && e.customType === SPEECH_MESSAGE).length,
				0,
			);
			await session.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
			const [done] = custom(session, RESULT_ENTRY);
			assert.deepEqual([done.claimed, done.planner_error, done.heard, done.listen_errors], ["success", null, [], 0]);
			assert.deepEqual(
				custom(session, HEARD_ENTRY).map((e: any) => [e.clip, e.text, e.skipped, e.model]),
				[["late.wav", undefined, "after finish", "fake tiny.en"]],
			);
		},
		{ flags: { listen: s.dir }, deployment: { services: { asr: asr.url } } },
	);
});

test("in a real session a line that arrives during a turn is delivered at that turn's end and is in the next request", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	const base = realpathSync(mkdtempSync(join(tmpdir(), "listen-session-")));
	t.after(() => {
		asr.close();
		s.cleanup();
		rmSync(base, { recursive: true, force: true });
	});
	const clip = wav(300);
	asr.say(clip, "a little higher");
	const line = "The operator said (speech recognition, which can mishear words): a little higher";
	const inRequest = (context: any) => JSON.stringify(context.messages).includes(line);
	await withSession(
		base,
		[listening],
		async ({ session, faux }) => {
			const seen: boolean[] = [];
			const delivered = () =>
				session.sessionManager
					.getEntries()
					.some((e: any) => e.type === "custom_message" && e.customType === SPEECH_MESSAGE);
			let early: boolean | undefined;
			faux.setResponses([
				async (context) => {
					seen.push(inRequest(context));
					s.drop("a.wav", clip);
					await until(() => asr.answered(clip) === 1, "the transcription");
					await sleep(150);
					// Transcribed, and held: the turn is still running.
					early = delivered() || custom(session, HEARD_ENTRY).length > 0;
					return fauxAssistantMessage([fauxToolCall("move", {})], { stopReason: "toolUse" });
				},
				(context) => {
					seen.push(inRequest(context));
					return fauxAssistantMessage([fauxToolCall("finish", { status: "success", summary: "higher" })], {
						stopReason: "toolUse",
					});
				},
				fauxAssistantMessage("done"),
			]);
			await within(30_000, session.prompt("Solve the task."), "the episode");
			assert.equal(early, false, "nothing is delivered or recorded while the turn runs");
			assert.deepEqual(seen, [false, true], "the turn after the one it arrived in reads the line");
			assert.equal(faux.state.callCount, 2);
			await session.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
			const [done] = custom(session, RESULT_ENTRY);
			assert.deepEqual(
				done.heard.map((h: any) => [h.text, h.clip]),
				[["a little higher", "a.wav"]],
			);
			assert.deepEqual(
				custom(session, HEARD_ENTRY).map((e: any) => [e.clip, e.text, e.skipped]),
				[["a.wav", "a little higher", undefined]],
			);
			assert.equal(done.claimed, "success");
		},
		{ flags: { listen: s.dir }, deployment: { services: { asr: asr.url } } },
	);
});

/** An env server that answers healthz and exits with status 3 when asked to `die`. */
const DYING_SERVER = `
import { createServer } from "node:http";
const srv = createServer((req, res) => {
	let body = "";
	req.on("data", (c) => (body += c));
	req.on("end", () => {
		const { method } = JSON.parse(body || "{}");
		res.writeHead(200, { "Content-Type": "application/json" }).end(JSON.stringify({ ok: true, result: {} }));
		if (method === "die") setTimeout(() => process.exit(3), 10);
		if (method === "shutdown") setTimeout(() => process.exit(0), 10);
	});
});
srv.listen(0, "127.0.0.1", () => console.log("RPC server listening on http://127.0.0.1:" + srv.address().port));
process.stdin.on("end", () => process.exit(0));
process.stdin.resume();
`;

test("the wait for the spoken request ends when the env server exits, and the result names that exit, not the wait", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	const dir = mkdtempSync(join(tmpdir(), "pi-listen-env-"));
	t.after(() => {
		asr.close();
		s.cleanup();
		rmSync(dir, { recursive: true, force: true });
	});
	const script = join(dir, "server.mjs");
	writeFileSync(script, DYING_SERVER);
	const f = fakePi({ listen: s.dir, asr: asr.url, "listen-as": "instruction", "listen-wait": "30" });
	let rpc:
		| { call: (method: string, kwargs: Record<string, unknown>, timeoutMs: number) => Promise<unknown> }
		| undefined;
	const robot = defineRobot(f.pi, {
		name: "toy",
		task: [],
		keepImages: 1,
		start: async () => {
			rpc = await robot.serve({
				python: process.execPath,
				args: [script],
				cwd: dir,
				env: process.env,
				log: (port) => join(dir, `pi-embodied-env-toy-${port}.log`),
			});
			return [];
		},
		result: () => ({}),
		finish: {
			description: "finish",
			parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
			result: (p) => ({ content: [{ type: "text", text: p.status }], details: p }),
		},
	});
	const error = console.error;
	const stderr: string[] = [];
	console.error = (...a: unknown[]) => stderr.push(a.map(String).join(" "));
	try {
		await f.emit("session_start");
		assert.ok(rpc, stderr.join("\n"));
		const t0 = Date.now();
		const prompt = f.input("Solve the task.");
		await sleep(100);
		await rpc.call("die", {}, 5_000);
		// The wait is 30 s; the server's exit ends it.
		assert.deepEqual(await within(10_000, prompt, "the waiting prompt"), { action: "handled" });
		assert.ok(Date.now() - t0 < 10_000);
		assert.equal(f.shutdowns(), 1);
		await f.emit("session_shutdown");
		const done = f.entries.find((e) => e.type === RESULT_ENTRY)?.data;
		assert.equal(done.env_error, true);
		assert.match(done.error, /^env server exited \(3\); see .*pi-embodied-env-toy-\d+\.log$/);
		assert.doesNotMatch(done.error, /--listen/);
	} finally {
		console.error = error;
		process.exitCode = undefined;
		await f.emit("session_shutdown");
	}
});

test("a robot hears nothing that was said while it booted: the clip is recorded as skipped and never sent", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	// Evaluation cells share one spool: a remark about the last cell arrives while this one's simulator loads.
	const remark = wav(300);
	asr.say(remark, "that grasp was too low");
	const r = await toy({ listen: s.dir, asr: asr.url }, false, {
		start: async () => {
			s.drop("remark.wav", remark);
			await sleep(20);
		},
	});
	assert.equal(r.refused, undefined, r.stderr.join("\n"));
	// The robot is up, and its watch has looked more than once since.
	await sleep(700);
	assert.equal(asr.sent(remark), 0);
	assert.equal(r.messages.length, 0);
	assert.deepEqual(
		r.heardEntries().map((e) => [e.clip, e.skipped, e.text]),
		[["remark.wav", "before the robot was up", undefined]],
	);
	// What is said once it is up is heard.
	const line = wav(400);
	asr.say(line, "lower");
	s.drop("line.wav", line);
	await until(() => r.messages.length === 1, "the operator line");
	const done = await result(r);
	assert.deepEqual(
		done.heard.map((h: any) => h.text),
		["lower"],
	);
});

test("the wait for the spoken request ends with the episode, and says so: not that no request came in time", async (t) => {
	const asr = await fakeAsr();
	const s = spool();
	t.after(() => {
		asr.close();
		s.cleanup();
	});
	for (const hasUI of [false, true]) {
		let over = false;
		const m = module(
			{ listen: s.dir, asr: asr.url, "listen-as": "instruction", "listen-wait": "30" },
			{ hasUI, live: () => !over, over: () => over },
		);
		await m.start();
		const prompt = m.input("Solve the task.");
		await sleep(50);
		// The robot's fail(): the episode is over, and the waiting prompt is released.
		over = true;
		m.lis.ended();
		assert.deepEqual(await within(5_000, prompt, "the waiting prompt"), { action: "handled" });
		const why = "--listen-as instruction: the episode ended before a request was heard";
		// Without a UI the robot ends the run (and records its own error); an operator at the UI is told.
		assert.deepEqual(m.ended, hasUI ? [] : [why]);
		if (hasUI) assert.equal(m.notes.at(-1), `toy: ${why}; nothing was sent to the model.`);
		assert.deepEqual(m.heardEntries(), []);
	}
});
