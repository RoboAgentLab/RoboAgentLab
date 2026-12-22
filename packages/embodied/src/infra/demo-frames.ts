/**
 * The pictures of a demos file's examples (`loop/demos`, ./episodes.ts): camera frames of a recorded demonstration,
 * shown to the planner beside the example's text.
 *
 * An example names them in `frames: [{file, sha256, caption?}]`, in the order they are shown. `file` is a path relative
 * to the demos file's folder and stays inside it, by the path as written and by where its links lead; it is a PNG or a
 * JPEG of at most MAX_FRAME_BYTES, never under ~/.pi (./real-path.ts). `sha256` is required: a run names its examples by the demos file's digest, which
 * covers the pictures only because the file holds theirs.
 *
 * framesFromSession takes the pictures of a recorded session for `episodes.mjs freeze --frames`.
 */

import { createHash } from "node:crypto";
import { readFileSync, realpathSync, statSync } from "node:fs";
import { isAbsolute, join, sep } from "node:path";
import type { ImageContent, TextContent } from "@earendil-works/pi-ai";
import { refuseUnderPi } from "./real-path.ts";

/** The most pictures a prompt shows, of all its examples together, and so the most one example may have. */
export const MAX_FRAMES = 40;
/** The largest picture, in bytes (the smallest limit of the providers' APIs). */
export const MAX_FRAME_BYTES = 3_750_000;
/** The most bytes of pictures a prompt shows: every request carries them, in base64, and providers bound a request. */
export const MAX_TOTAL_BYTES = 12_000_000;
export const MAX_CAPTION = 300;

/** A picture as a demos file names it. */
export type FrameRef = { file: string; sha256: string; caption?: string };
/** A picture as read: its reference, bytes in base64 and type. */
export type Frame = FrameRef & { data: string; mimeType: "image/png" | "image/jpeg" };

const sha256 = (b: Buffer) => createHash("sha256").update(b).digest("hex");

/** The type the bytes are, by their signature; undefined for anything but a PNG or a JPEG. */
export function imageType(b: Buffer): Frame["mimeType"] | undefined {
	if (b.subarray(0, 8).equals(Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a]))) return "image/png";
	if (b.length > 3 && b[0] === 0xff && b[1] === 0xd8 && b[2] === 0xff) return "image/jpeg";
	return undefined;
}

/**
 * The pictures `frames` (an example's field) names, read from `folder`, the demos file's own; [] when it is absent.
 * Throws the reason when the field does not hold its shape or a picture cannot be shown.
 */
export function readFrames(folder: string, frames: unknown): Frame[] {
	if (frames === undefined) return [];
	if (!Array.isArray(frames)) throw new Error('frames must be a list of {"file", "sha256", "caption"?}');
	if (frames.length > MAX_FRAMES) throw new Error(`${frames.length} frames; a prompt shows at most ${MAX_FRAMES}`);
	const root = realpathSync(folder);
	return frames.map((x: unknown, i): Frame => {
		const at = `frame ${i + 1}`;
		const f = x as { file?: unknown; sha256?: unknown; caption?: unknown };
		if (!f || typeof f !== "object" || Array.isArray(f))
			throw new Error(`${at} is not {"file", "sha256", "caption"?}`);
		if (typeof f.file !== "string" || !f.file || isAbsolute(f.file) || f.file.split(/[\\/]/).includes(".."))
			throw new Error(`${at}: file must be a path inside the demos file's folder, relative to it`);
		if (typeof f.sha256 !== "string" || !/^[0-9a-f]{64}$/.test(f.sha256))
			throw new Error(`${at}: sha256 must be the picture's digest, 64 hex digits`);
		if (f.caption !== undefined && (typeof f.caption !== "string" || f.caption.length > MAX_CAPTION))
			throw new Error(`${at}: caption must be a string of at most ${MAX_CAPTION} characters`);
		let bytes: Buffer;
		try {
			// The folder may be the home directory, whose .pi is inside it.
			const real = realpathSync(refuseUnderPi(join(folder, f.file), "demos: a picture"));
			if (!real.startsWith(root.endsWith(sep) ? root : root + sep)) throw new Error("it leads out of the folder");
			const st = statSync(real);
			// Before it is read: a FIFO would block the run.
			if (!st.isFile()) throw new Error("not a file");
			if (st.size > MAX_FRAME_BYTES) throw new Error(`${st.size} bytes; at most ${MAX_FRAME_BYTES}`);
			bytes = readFileSync(real);
		} catch (e) {
			const code = (e as NodeJS.ErrnoException).code;
			throw new Error(`${at} (${f.file}): ${code === "ENOENT" ? "no such file" : (code ?? (e as Error).message)}`);
		}
		if (sha256(bytes) !== f.sha256) throw new Error(`${at} (${f.file}): its bytes are not those of its sha256`);
		const mimeType = imageType(bytes);
		if (!mimeType) throw new Error(`${at} (${f.file}): neither a PNG nor a JPEG`);
		return {
			file: f.file,
			sha256: f.sha256,
			...(f.caption ? { caption: f.caption } : {}),
			data: bytes.toString("base64"),
			mimeType,
		};
	});
}

/** The bytes of some pictures. */
export const frameBytes = (frames: Frame[]) => frames.reduce((n, f) => n + Buffer.byteLength(f.data, "base64"), 0);

/**
 * What the planner is sent with the pictures of the examples shown, in the section's order (`n` is an example's number
 * there); undefined when none has any.
 */
export function framesContent(examples: { n: number; frames: Frame[] }[]): (TextContent | ImageContent)[] | undefined {
	const with_ = examples.filter((x) => x.frames.length);
	if (!with_.length) return undefined;
	return [
		{
			type: "text",
			text: "Pictures of the worked examples in the system prompt. They were taken in those episodes and show nothing of the scene now.",
		},
		...with_.flatMap(({ n, frames }) =>
			frames.flatMap((f, i): (TextContent | ImageContent)[] => [
				{
					type: "text",
					text: `Example ${n}, picture ${i + 1} of ${frames.length}${f.caption ? `: ${f.caption}` : ""}`,
				},
				{ type: "image", data: f.data, mimeType: f.mimeType },
			]),
		),
	];
}

/** `n` of `items`, evenly spaced, the first and the last among them (the last alone for n = 1). */
export function spaced<T>(items: T[], n: number): T[] {
	if (n >= items.length) return [...items];
	if (n <= 1) return items.slice(-1);
	return Array.from({ length: n }, (_, i) => items[Math.round((i * (items.length - 1)) / (n - 1))]);
}

/** A picture taken from a session: its bytes, its file's extension and what it shows. */
export type Taken = { bytes: Buffer; extension: "png" | "jpg"; caption: string };

/**
 * The pictures of `n` tool results of an episode, evenly spaced among those that carry any, the first and the last
 * with them. `messages` are the messages of the result's branch in order; the calls are numbered as the example's text
 * numbers them, and a result past the `calls` it lists is left out.
 */
export function framesFromSession(messages: any[], n: number, calls: number): Taken[] {
	const number = new Map<string, { at: number; name: string }>();
	const seen: { at: number; name: string; images: { data: Buffer; type: Frame["mimeType"] }[] }[] = [];
	let at = 0;
	for (const m of messages) {
		if (!Array.isArray(m?.content)) continue;
		if (m.role === "assistant") {
			for (const c of m.content)
				if (c?.type === "toolCall" && typeof c.name === "string")
					number.set(String(c.id), { at: ++at, name: c.name });
		} else if (m.role === "toolResult") {
			const call = number.get(String(m.toolCallId));
			if (!call || call.at > calls) continue;
			const images = m.content.flatMap((c: any) => {
				if (c?.type !== "image" || typeof c.data !== "string") return [];
				const data = Buffer.from(c.data, "base64");
				const type = imageType(data);
				return type && data.length <= MAX_FRAME_BYTES ? [{ data, type }] : [];
			});
			if (images.length) seen.push({ ...call, images });
		}
	}
	return spaced(seen, n).flatMap(({ at: call, name, images }) =>
		images.map(({ data, type }, j) => ({
			bytes: data,
			extension: type === "image/png" ? ("png" as const) : ("jpg" as const),
			caption: `after call ${call} (${name})${images.length > 1 ? `, view ${j + 1} of ${images.length}` : ""}`,
		})),
	);
}
