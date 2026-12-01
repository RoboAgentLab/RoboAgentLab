import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { chmodSync, existsSync, mkdtempSync, readdirSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { NdArray } from "../src/infra/rpc.ts";
import { UNITS_EVENT } from "../src/modes/units/index.ts";
import {
	annotate,
	drawText,
	episodeVideo,
	FRAME_EVENT,
	NOTE_EVENT,
	type Note,
	noteLines,
} from "../src/observation/video.ts";
import { deployFlags } from "./helpers/deployment.ts";

const ffmpeg = (() => {
	try {
		execFileSync("ffmpeg", ["-version"], { stdio: "ignore" });
		return "ffmpeg";
	} catch {
		return undefined;
	}
})();

type Handler = (event: any, ctx: any) => unknown;

function fakePi(flagValues: Record<string, unknown>, sessionId = "sess") {
	flagValues = deployFlags(flagValues);
	const handlers = new Map<string, Handler[]>();
	const listeners = new Map<string, ((data: unknown) => void)[]>();
	const flags: Record<string, unknown> = {};
	const entries: { customType: string; data: any }[] = [];
	const pi = {
		on: (name: string, fn: Handler) => handlers.set(name, [...(handlers.get(name) ?? []), fn]),
		registerFlag: (name: string, o: { default?: unknown }) => {
			flags[name] = name in flagValues ? flagValues[name] : o.default;
		},
		getFlag: (name: string) => flags[name],
		appendEntry: (customType: string, data: unknown) => entries.push({ customType, data }),
		events: {
			emit: (channel: string, data: unknown) => {
				for (const fn of listeners.get(channel) ?? []) fn(data);
			},
			on: (channel: string, fn: (data: unknown) => void) => {
				listeners.set(channel, [...(listeners.get(channel) ?? []), fn]);
				return () => {};
			},
		},
	} as unknown as ExtensionAPI;
	const ctx = {
		hasUI: false,
		sessionManager: { getSessionFile: () => undefined, getSessionId: () => sessionId },
	};
	const emit = async (name: string, event: Record<string, unknown> = {}) => {
		for (const fn of handlers.get(name) ?? []) await fn(event, ctx);
	};
	return { pi, emit, entries };
}

const frame = (w: number, h: number, v = 200) => new NdArray("uint8", [h, w, 3], Buffer.alloc(w * h * 3, v));
const probe = (path: string) =>
	execFileSync(
		"ffprobe",
		[
			"-v",
			"error",
			"-count_frames",
			"-select_streams",
			"v:0",
			"-show_entries",
			"stream=width,height,nb_read_frames",
			"-of",
			"csv=p=0",
			path,
		],
		{
			encoding: "utf8",
		},
	).trim();

test("drawText draws known glyphs in the colour, clipped at the image edge", () => {
	const rgb = Buffer.alloc(12 * 8 * 3);
	drawText(rgb, 12, 8, 0, 0, "I1", [255, 0, 0]);
	// "I" row 0 is 01110: columns 1..3 lit, column 0 dark; the second glyph starts at x=6 and is cut at the edge.
	assert.deepEqual([...rgb.subarray(0, 3)], [0, 0, 0]);
	assert.deepEqual([...rgb.subarray(3, 6)], [255, 0, 0]);
	const lit = (x: number, y: number) => rgb[(y * 12 + x) * 3] === 255;
	assert.equal(lit(8, 0), true); // "1" row 0 is 00100
	assert.equal(lit(0, 7), false); // row 7 is spacing
});

test("noteLines and annotate: the action band on top, the rest of the frame untouched", () => {
	const note: Note = { n: 3, actor: "human", action: "MV_FWD", gripper: "CLOSED", width: 0.0123 };
	assert.deepEqual(noteLines(note, 42), ["#3 human MV_FWD", "gripper CLOSED 1.2 cm  frame 42"]);
	assert.deepEqual(noteLines(undefined, 0), ["-", "frame 0"]);
	assert.deepEqual(noteLines({ ...note, gripper: null, width: 0.078 }, 2)[1], "gripper 7.8 cm  frame 2");
	const f = frame(64, 48);
	const out = annotate(f, note, 42);
	assert.equal(out.length, f.data.length);
	assert.equal(f.data[0], 200); // the original is not modified
	assert.ok(out[0] < 100); // the band is darkened
	assert.equal(out[(40 * 64 + 10) * 3], 200); // below the band
	const band = out.subarray(0, 19 * 64 * 3);
	assert.ok(band.some((v, i) => i % 3 === 0 && v === 255)); // human = orange text (R 255)
});

test(
	"episodeVideo: plain episode.mp4 by default; --video-overlay adds the labelled copy",
	{ skip: !ffmpeg },
	async () => {
		for (const overlay of [false, true]) {
			const dir = mkdtempSync(join(tmpdir(), "video-"));
			const { pi, emit, entries } = fakePi({ "video-dir": dir, ffmpeg, "video-overlay": overlay });
			const seen: unknown[] = [];
			pi.events.on(FRAME_EVENT, (d) => seen.push(d));
			const video = episodeVideo(pi);
			await emit("session_start");
			let width = 0.08;
			pi.events.emit(UNITS_EVENT, { state: async () => ({ gripper_width: width }) });
			await emit("tool_execution_start", { toolName: "act", args: { unit: "GRASP" } });
			width = 0.01;
			for (let i = 0; i < 3; i++) video.frame(frame(64, 48, 50 * i));
			// A recovery reopened the gripper: the units header says so.
			await emit("tool_execution_end", {
				toolName: "act",
				result: { content: [{ type: "text", text: "width 8.0 cm, commanded OPEN." }] },
			});
			assert.ok(video.note === undefined);
			pi.events.emit(NOTE_EVENT, { actor: "human", action: "MV_UP" });
			assert.deepEqual(video.note, { n: 2, actor: "human", action: "MV_UP", gripper: "OPEN", width: null });
			video.frame(frame(64, 48));
			pi.events.emit(NOTE_EVENT, { actor: null });
			await emit("session_shutdown");
			assert.equal(seen.length, 4); // every frame is published for live views
			const [entry] = entries.filter((e) => e.customType === "episode_video");
			assert.equal(entry.data.frames, 4);
			assert.equal(probe(join(dir, "sess", "episode.mp4")), "64,48,4");
			assert.equal(existsSync(join(dir, "sess", "episode_overlay.mp4")), overlay);
			if (overlay) {
				assert.equal(entry.data.overlay, join(dir, "sess", "episode_overlay.mp4"));
				// Scaled up (nearest neighbour) to stay legible: 64 px -> 8x, capped at 4x.
				assert.equal(probe(entry.data.overlay), "256,192,4");
				// The agent's frames carry its colour (blue > red) in the band, the operator's orange (red > blue).
				const raw = execFileSync("ffmpeg", [
					"-v",
					"error",
					"-i",
					entry.data.overlay,
					"-f",
					"rawvideo",
					"-pix_fmt",
					"rgb24",
					"-",
				]);
				const size = 256 * 192 * 3;
				const tint = (k: number) => {
					let blue = 0;
					let red = 0;
					for (let i = k * size; i < k * size + 256 * 36 * 3; i += 3) {
						blue = Math.max(blue, raw[i + 2] - raw[i]);
						red = Math.max(red, raw[i] - raw[i + 2]);
					}
					return { blue, red };
				};
				assert.ok(tint(0).blue > 80 && tint(0).red < 40, JSON.stringify(tint(0)));
				assert.ok(tint(3).red > 80 && tint(3).blue < 40, JSON.stringify(tint(3)));
			} else assert.equal(entry.data.overlay, undefined);
		}
	},
);

/** A stand-in for ffmpeg in a new directory: it writes what it is piped to the path it is given last. */
function stubFfmpeg() {
	const base = mkdtempSync(join(tmpdir(), "video-names-"));
	const stub = join(base, "ffmpeg");
	writeFileSync(stub, '#!/bin/sh\nfor last; do :; done\ncat > "$last"\n');
	chmodSync(stub, 0o755);
	return { base, stub };
}

test("an action clip is named after its call's tool as one file name in the video dir, whatever name the call carried", async () => {
	const { base, stub } = stubFfmpeg();
	const dir = join(base, "runs", "video");
	const { pi, emit } = fakePi({ "video-dir": dir, ffmpeg: stub, "action-clips": true });
	const video = episodeVideo(pi);
	await emit("session_start");
	for (const toolName of ["move_to", "x/../../../planted", "..", "a\\b", "/abs", "gr00t_act", "mcp-tool.v2"]) {
		await emit("tool_execution_start", { toolName, args: {} });
		video.frame(frame(4, 4));
		await emit("tool_execution_end", { toolName, result: { content: [] } });
	}
	await emit("session_shutdown");
	assert.deepEqual(readdirSync(join(base, "runs")), ["video"]);
	assert.deepEqual(readdirSync(dir), ["sess"]);
	assert.deepEqual(readdirSync(join(dir, "sess")).sort(), [
		"action_001_move_to.mp4",
		"action_002_x_.._.._.._planted.mp4",
		"action_003__.mp4",
		"action_004_a_b.mp4",
		"action_005__abs.mp4",
		"action_006_gr00t_act.mp4",
		"action_007_mcp-tool.v2.mp4",
		"episode.mp4",
	]);
});

test("the video dir is named after the session's id as one file name, whatever id a session file gave", async (t) => {
	const ids = [
		["../../escaped", ".._.._escaped"],
		["..", "_"],
		["a/b", "a_b"],
		["a b:c\n\u00e9", "a_b_c__"],
		["", "_"],
		["019ac5e2-7d41-7c3b-9f00-1a2b3c4d5e6f", "019ac5e2-7d41-7c3b-9f00-1a2b3c4d5e6f"],
	];
	for (const [id, named] of ids) {
		const { base, stub } = stubFfmpeg();
		const dir = join(base, "runs", "video");
		const { pi, emit, entries } = fakePi({ "video-dir": dir, ffmpeg: stub }, id);
		const video = episodeVideo(pi);
		await emit("session_start");
		video.frame(frame(4, 4));
		await emit("session_shutdown");
		assert.deepEqual(readdirSync(base).sort(), ["ffmpeg", "runs"], id);
		assert.deepEqual(readdirSync(join(base, "runs")), ["video"], id);
		assert.deepEqual(readdirSync(dir), [named], id);
		assert.equal(entries.find((e) => e.customType === "episode_video")?.data.path, join(dir, named, "episode.mp4"));
	}
	// Without dirs.video (and no session file), under the temporary directory.
	const tmp = process.env.TMPDIR;
	t.after(() => {
		if (tmp === undefined) delete process.env.TMPDIR;
		else process.env.TMPDIR = tmp;
	});
	for (const [id, named] of ids) {
		const { base, stub } = stubFfmpeg();
		process.env.TMPDIR = join(base, "tmp");
		const { pi, emit } = fakePi({ ffmpeg: stub }, id);
		const video = episodeVideo(pi);
		await emit("session_start");
		video.frame(frame(4, 4));
		await emit("session_shutdown");
		assert.deepEqual(readdirSync(base).sort(), ["ffmpeg", "tmp"], id);
		assert.deepEqual(readdirSync(join(base, "tmp")), ["pi-embodied"], id);
		assert.deepEqual(readdirSync(join(base, "tmp", "pi-embodied")), [named], id);
	}
});

test("an agent call held and dropped during an operator takeover never labels the frames or sets the gripper", async () => {
	const { pi, emit } = fakePi({});
	const video = episodeVideo(pi);
	await emit("session_start");
	// pi announces the agent's GRASP; ../gumi's gate holds it while the operator drives.
	await emit("tool_execution_start", { toolName: "act", args: { unit: "GRASP" } });
	pi.events.emit(NOTE_EVENT, { actor: "human", action: "MV_UP" });
	video.frame(frame(8, 8));
	assert.deepEqual(video.note, { n: 1, actor: "human", action: "MV_UP", gripper: null, width: null });
	// The operator's batch ends: the held call has not run, so the frames are not relabelled as its.
	pi.events.emit(NOTE_EVENT, { actor: null });
	assert.equal(video.note, undefined);
	// Dropped as stale: blocked, no frames.
	await emit("tool_execution_end", {
		toolName: "act",
		result: { content: [{ type: "text", text: "... was not executed" }] },
	});
	pi.events.emit(NOTE_EVENT, { actor: "human", action: "MV_FWD" });
	assert.equal((video.note as Note | undefined)?.gripper, null);
	pi.events.emit(NOTE_EVENT, { actor: null });
	// An agent call that runs takes the label (and its gripper command) with its first frame.
	await emit("tool_execution_start", { toolName: "act", args: { unit: "GRASP" } });
	assert.equal(video.note, undefined);
	video.frame(frame(8, 8));
	assert.deepEqual(video.note, { n: 3, actor: "agent", action: "act GRASP", gripper: "CLOSED", width: null });
});
