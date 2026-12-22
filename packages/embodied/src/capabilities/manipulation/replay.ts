/** Re-run a dashboard export inside a fresh pi instance. Never attach to the current operator. */
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import type { NdArray } from "../../infra/rpc.ts";
import { writeMp4 } from "../../observation/video.ts";
import { openWithPi } from "./operator.ts";
import { oxs } from "./session.ts";
import { parseTrace, replayStep } from "./trace.ts";

const out = process.argv[3] === "--video" ? process.argv[4] : undefined;
if (process.argv.length !== 3 && (process.argv.length !== 5 || !out || !out.endsWith(".mp4")))
	throw new Error("Usage: node replay.ts TRACE.json [--video OUTPUT.mp4]");
if (out && existsSync(out)) throw new Error("Choose a new video file");
const frames: NdArray[] = [];
const { profile, seed, steps, interactive } = parseTrace(JSON.parse(readFileSync(process.argv[2], "utf8")));
const room = await openWithPi(profile, seed, out ? (image) => frames.push(image) : undefined, interactive);
try {
	for (const op of steps) {
		const s = await replayStep(room, op);
		const f = s.frame;
		console.log(
			JSON.stringify({
				profile: profile.id,
				seed,
				gui: op.gui,
				version: s.version,
				step: f.step,
				budget: f.budget,
				reward: f.reward,
				success: f.success,
				ended: f.ended,
			}),
		);
	}
} finally {
	await room.dispose();
}
if (out) {
	if (!frames.length) throw new Error("The trace did not advance the simulation");
	const binaries = join(oxs, "local/_ral-manipulation/media/imageio_ffmpeg/binaries");
	const bundled = existsSync(binaries) ? readdirSync(binaries).find((f) => f.startsWith("ffmpeg-macos-")) : undefined;
	await writeMp4(out, frames, process.env.RAL_FFMPEG || (bundled ? join(binaries, bundled) : "ffmpeg"));
	console.log(JSON.stringify({ video: out, frames: frames.length }));
}
