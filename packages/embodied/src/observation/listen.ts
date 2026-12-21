/**
 * The operator's speech as text (--listen, the registry's `obs/audio:asr`). A recorder (a push-to-talk button, a
 * voice-activity trigger) drops each utterance into a spool folder as one WAV file; the robot sends each new clip to
 * the speech-recognition server (`services.asr`: services/pi_embodied_services/components/asr_server.py,
 * faster-whisper) and takes its text once:
 * - `--listen-as correction` (the default): the text goes into the running session as an operator line, a steering
 *   message. While the planner runs, a line is held until the turn it arrived in has ended and is then given to the
 *   next turn, unless that turn ended the episode: a line that comes while the finish reply streams starts no further
 *   turn and is recorded as skipped (`after finish`). Between prompts it waits in the session for the next.
 * - `--listen-as instruction`: the first utterance becomes the episode's request. The prompt pi is given only starts
 *   the wait (at most `--listen-wait` seconds, before the --time-limit clock starts) and is replaced by the spoken
 *   request; no request in time ends a run without a UI as an env_error, and tells an operator at the UI, who may
 *   prompt again; the wait also ends when the episode breaks, and the result then carries the robot's own error.
 *   Later utterances reach the planner only through the tool: where the tool is left out (pure units and code mode)
 *   nothing more is heard after the request, and an utterance still on its way then is recorded as skipped.
 * - `--listen-wake <word>`: only an utterance with that word in it (any case, a whole word) counts, and the word is
 *   taken out of the text.
 * The `listen` tool returns what was heard since its last call. Pure units and code mode leave the tool out and keep
 * the operator lines and the request. A run nothing would read the words in refuses --listen (../primitives/optional.ts):
 * MotorMind mode, --vla-alone and --code-oracle (no planner), and the planners that build their own requests.
 *
 * The spool: a clip is a regular file whose name ends in `.wav` (any case) and does not start with a dot, and it must
 * be complete when it appears there. A recorder writes it elsewhere on the same file system, or in the folder under a
 * dot name or another extension, and renames it in: a rename is atomic, so no half-written clip is ever read (the
 * server refuses one whose data is cut short). Each clip needs a name of its own (a timestamp, a counter that does not
 * restart): a clip is identified by its name alone, and a name is heard once in a session, also across the robot's
 * restarts. Clips that are in the folder when the session starts are not its episode's and are never heard. A clip
 * that comes while the robot is still starting is never heard either: it is not sent to the server, and is recorded as
 * skipped (`before the robot was up`), so that evaluation cells sharing one spool do not take a remark about the last
 * cell as the next one's first line. After the episode ended nothing is heard and nothing more is recorded. The robot
 * only reads the folder (never under ~/.pi), and never moves or deletes a clip.
 *
 * Records: a `robot_heard` session entry per clip it took (the text, the robot's step, the time, the model that ran;
 * or why it was skipped, without the words: `before the robot was up`, `silence` (the server's gate fired and no model
 * ran, so none is named), `no speech` (the model ran and returned no text), `no wake word`, `wake word only`,
 * `after the request`, `after finish`, `after the episode ended`; or the error), the result's `heard` (the utterances
 * taken, in order: exactly the entries with a text) and `listen_errors`, and the run's modules
 * (../infra/modules/run.ts). The model is recorded per clip only; it is no part of the run's composition. Off, nothing
 * of this runs: no folder is read, no tool registered, no entry written.
 */

import { readdirSync, statSync } from "node:fs";
import { lstat, readdir, readFile } from "node:fs/promises";
import { join } from "node:path";
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { service } from "../infra/config.ts";
import { refuseUnderPi } from "../infra/real-path.ts";
import { parseEndpoint, RpcClient } from "../infra/rpc.ts";
import { extraOn } from "../primitives/optional.ts";

export const LISTEN_TOOL = "listen";
export const HEARD_ENTRY = "robot_heard";
/** The custom message an operator line is (correction mode). */
export const SPEECH_MESSAGE = "operator_speech";
export const LISTEN_AS = ["correction", "instruction"] as const;
export type ListenAs = (typeof LISTEN_AS)[number];
/** Milliseconds between two looks at the spool folder. */
export const POLL_MS = 250;
/** A larger clip is refused unread: 32 MiB holds minutes of 48 kHz stereo speech. */
export const MAX_CLIP_BYTES = 32 * 1024 * 1024;
/** One clip's transcription; small.en on a CPU is the slow case. */
const TRANSCRIBE_TIMEOUT_MS = 120_000;
const HEALTH_TIMEOUT_MS = 10_000;
/** A clip's name: `.wav`, and not hidden (a recorder's dot-named part file is no clip). */
const CLIP = /^[^.].*\.wav$/i;
/** One wake word: letters and digits, with inner apostrophes or hyphens. */
const WORD = /^[\p{L}\p{N}]+(?:['-][\p{L}\p{N}]+)*$/u;

/** One utterance the robot took: its text, the clip's file name, the robot's step then (null: none), when (Unix s). */
export type Heard = { text: string; clip: string; step: number | null; t: number };

export const LISTEN_TOOL_SCHEMA = {
	name: LISTEN_TOOL,
	description:
		"What the operator said since your last listen call (at the first call: since the robot started), oldest first, with the robot's step when it was heard. The words are speech recognition's text and can be misheard: when one matters and seems wrong, act on the clear part or ask. It moves nothing and waits for nothing: an empty list means nothing new was said.",
	parameters: Type.Object({}),
};

const said = (e: unknown) => (e instanceof Error ? e.message : String(e));

/**
 * `text` without the wake word when it holds the word (any case, a whole word: not part of a longer word, a
 * possessive or a hyphenated one), else undefined. Every occurrence goes with the punctuation right after it
 * ("Robot, stop." is "stop."), and so do the spaces and the stray punctuation left at either end.
 */
export function withoutWake(text: string, word: string): string | undefined {
	const escaped = word.replace(/[\\^$.*+?()[\]{}|/]/g, "\\$&");
	const re = new RegExp(`(?<![\\p{L}\\p{N}_'’-])${escaped}(?![\\p{L}\\p{N}_'’-])[,.;:!?]*`, "giu");
	if (!re.test(text)) return undefined;
	return text
		.replace(re, " ")
		.replace(/\s+/g, " ")
		.replace(/^[\s,.;:!?-]+|[\s,;:-]+$/g, "");
}

export type ListenOptions = {
	robot: string;
	/** The robot's step counter now; undefined when it has none or is not up. */
	step: () => number | undefined;
	/** The episode runs: the robot is up and its episode has not ended. */
	live: () => boolean;
	/** The episode is over: it ended or broke, or the robot failed to start. Not live and not over: still starting. */
	over: () => boolean;
	/**
	 * End an episode that cannot run: instruction mode heard no request and no one is there to prompt again, or the
	 * episode broke during the wait (the robot then records its own error instead of `why`).
	 */
	unavailable: (why: string, ctx: ExtensionContext) => void;
	/** Milliseconds between two looks at the folder; 0 looks only when `poll` is called (tests). */
	pollMs?: number;
};

export function listen(pi: ExtensionAPI, o: ListenOptions) {
	pi.registerFlag("listen", {
		type: "string",
		default: "",
		description:
			"Spool folder a recorder renames the operator's spoken clips into (complete 16-bit PCM WAV files): each new clip is transcribed by services.asr and taken once ('' = off)",
	});
	pi.registerFlag("listen-as", {
		type: "string",
		default: "correction",
		description:
			"What --listen hears: correction (each utterance goes into the running session as an operator line) or instruction (the first one is the episode's request)",
	});
	pi.registerFlag("listen-wake", {
		type: "string",
		default: "",
		description:
			"Only utterances with this word in them count (any case, a whole word), and the word is taken out ('' = every utterance)",
	});
	pi.registerFlag("listen-wait", {
		type: "string",
		default: "120",
		description: "With --listen-as instruction: seconds (1 to 86400) the first prompt waits for the spoken request",
	});
	const on = () => extraOn(pi, "listen");
	const as = () => String(pi.getFlag("listen-as") ?? "").trim();
	const wake = () => String(pi.getFlag("listen-wake") ?? "").trim();
	const pollMs = o.pollMs ?? POLL_MS;

	let session: ExtensionContext | undefined;
	let folder = "";
	/** Clip names this session will not hear: in the folder at its start, or taken (also before a restart). */
	let seen = new Set<string>();
	let heard: Heard[] = [];
	/** Where the tool's next call starts in `heard`. */
	let cursor = 0;
	/** Instruction mode: what was heard before a prompt took the first utterance as the request. */
	let held: { u: Heard; model?: string }[] = [];
	let requested = false;
	/** An agent run is in progress (between agent_start and agent_end). */
	let busy = false;
	/** Correction mode: lines transcribed during a run, held until the turn they arrived in has ended. */
	let pending: { u: Heard; model?: string }[] = [];
	/** The turn that ended last in this run ran `finish`. */
	let finished = false;
	let errors = 0;
	/** Bumped whenever the watch stops: a transcription that comes back later is dropped. */
	let generation = 0;
	let timer: ReturnType<typeof setInterval> | undefined;
	let rpc: RpcClient | undefined;
	let registered = false;
	/** The tool is among this session's tools (pure units and code mode leave it out). */
	let mounted = false;
	let unreadable = false;
	/** Prompts waiting for the request: woken when an utterance is held or the watch stops. */
	const waiting = new Set<() => void>();
	let running: Promise<void> | undefined;
	let queued: Promise<void> | undefined;

	const notify = (text: string) => {
		if (session?.hasUI) session.ui.notify(`${o.robot}: ${text}`, "warning");
		else console.error(`[${o.robot}] ${text}`);
	};
	const wakeAll = () => {
		for (const w of [...waiting]) w();
	};
	/** Nothing more is heard: an instruction run whose request came and that has no tool to read what follows. */
	const deaf = () => as() === "instruction" && requested && !mounted;

	/** The spool folder, absolute, and the clips in it now; throws why it cannot be one (under ~/.pi, missing, unreadable). */
	function spool(): { path: string; clips: string[] } {
		const path = refuseUnderPi(String(pi.getFlag("listen")).trim(), "--listen: a spool folder");
		let folderThere: boolean;
		try {
			folderThere = statSync(path).isDirectory();
		} catch {
			throw new Error(`--listen: there is no folder at ${path}`);
		}
		if (!folderThere) throw new Error(`--listen: ${path} is not a folder`);
		try {
			return { path, clips: readdirSync(path).filter((name) => CLIP.test(name)) };
		} catch (err) {
			throw new Error(`--listen: the spool folder ${path} cannot be read: ${said(err)}`);
		}
	}

	function take(u: Heard, also: { model?: string; request?: true }) {
		heard.push(u);
		pi.appendEntry(HEARD_ENTRY, { ...u, ...also });
	}

	/** Record a clip that was not taken, without its words; `model` only when a model ran on it. */
	function skip(u: { clip: string; step: number | null; t: number }, skipped: string, model?: string) {
		pi.appendEntry(HEARD_ENTRY, { clip: u.clip, step: u.step, t: u.t, skipped, ...(model ? { model } : {}) });
	}

	/** One operator line into the session: while the planner runs it steers the next turn, idle it waits there. */
	function deliver(u: Heard, model?: string) {
		pi.sendMessage(
			{
				customType: SPEECH_MESSAGE,
				content: `The operator said (speech recognition, which can mishear words): ${u.text}`,
				display: true,
				details: u,
			},
			{ deliverAs: "steer" },
		);
		take(u, model ? { model } : {});
	}

	/**
	 * The lines held during a turn, once it has ended. pi asks for steering messages right after its turn_end
	 * handlers, so a line delivered here is in the next turn's request. A turn that ended the episode gets none: pi
	 * would run one more turn for a steering message, after finish, and that turn could finish again.
	 */
	function flush() {
		const lines = pending;
		pending = [];
		for (const { u, model } of lines) {
			if (o.live()) deliver(u, model);
			else skip(u, finished ? "after finish" : "after the episode ended", model);
		}
	}

	/** Transcribe one clip and take its text, unless the watch stopped or the episode ended meanwhile. */
	async function hear(clip: string, gen: number, client: RpcClient): Promise<void> {
		let text = "";
		let model: string | undefined;
		let gated = false;
		try {
			const path = join(folder, clip);
			const size = (await lstat(path)).size;
			if (size > MAX_CLIP_BYTES) throw new Error(`the clip has ${size} bytes, more than the ${MAX_CLIP_BYTES} read`);
			const wav = await readFile(path);
			// The request came while the clip was read and no tool will return what follows: it is not sent.
			if (gen === generation && deaf()) {
				skip({ clip, step: o.step() ?? null, t: Date.now() / 1000 }, "after the request");
				return;
			}
			const r = await client.call<{ text?: unknown; model?: unknown; gated?: unknown } | null>(
				"asr.transcribe",
				{ wav_base64: wav.toString("base64") },
				TRANSCRIBE_TIMEOUT_MS,
			);
			text = typeof r?.text === "string" ? r.text.trim() : "";
			// The server's silence gate fired: no model ran on the clip, whatever the reply names.
			gated = r?.gated === true;
			model = !gated && typeof r?.model === "string" ? r.model : undefined;
		} catch (err) {
			if (gen !== generation || !o.live()) return;
			errors++;
			pi.appendEntry(HEARD_ENTRY, { clip, step: o.step() ?? null, t: Date.now() / 1000, error: said(err) });
			notify(`--listen: ${clip} was not transcribed: ${said(err)}`);
			return;
		}
		if (gen !== generation || !o.live()) return;
		const word = wake();
		const kept = word ? withoutWake(text, word) : text;
		const u = { clip, step: o.step() ?? null, t: Date.now() / 1000 };
		if (!kept) {
			const why = !text ? (gated ? "silence" : "no speech") : kept === undefined ? "no wake word" : "wake word only";
			skip(u, why, model);
			return;
		}
		const one: Heard = { text: kept, ...u };
		if (as() === "instruction") {
			// The request came while this clip was with the server and no tool will return it: nothing carries it on.
			if (deaf()) skip(u, "after the request", model);
			else if (requested) take(one, model ? { model } : {});
			else {
				// Taken (and recorded) by the prompt that makes it the request.
				held.push({ u: one, model });
				wakeAll();
			}
			return;
		}
		if (busy) pending.push({ u: one, model });
		else deliver(one, model);
	}

	/** One look at the folder: every new clip, oldest first (by modification time, then name), one after another. */
	async function scan(): Promise<void> {
		const gen = generation;
		const client = rpc;
		if (!client || !folder || o.over() || deaf()) return;
		// Read before the listing: what the folder holds then came while the robot was in this state.
		const up = o.live();
		let names: string[];
		try {
			names = (await readdir(folder, { withFileTypes: true }))
				.filter((d) => d.isFile() && CLIP.test(d.name) && !seen.has(d.name))
				.map((d) => d.name);
			unreadable = false;
		} catch (err) {
			if (!unreadable) notify(`--listen: the spool folder cannot be read: ${said(err)}`);
			unreadable = true;
			return;
		}
		if (!up) {
			// Said while the robot was starting: not this episode's. Never sent to the server, and never heard later.
			for (const name of names) {
				seen.add(name);
				skip({ clip: name, step: null, t: Date.now() / 1000 }, "before the robot was up");
			}
			return;
		}
		const clips: { name: string; at: number }[] = [];
		for (const name of names) {
			// A clip that went away between the listing and now is no clip.
			const at = await lstat(join(folder, name)).then(
				(s) => s.mtimeMs,
				() => undefined,
			);
			if (at !== undefined) clips.push({ name, at });
		}
		clips.sort((a, b) => a.at - b.at || (a.name < b.name ? -1 : a.name > b.name ? 1 : 0));
		for (const { name } of clips) {
			// A clip found in the look that brought the request is hear's to refuse: it is recorded, and not sent.
			if (gen !== generation || !o.live()) return;
			seen.add(name);
			await hear(name, gen, client);
		}
	}

	/** Look at the folder now; a look asked for during another one runs once after it. */
	function poll(): Promise<void> {
		if (!running) {
			running = scan().finally(() => {
				running = undefined;
			});
			return running;
		}
		queued ??= running.then(() => {
			queued = undefined;
			return poll();
		});
		return queued;
	}

	/** Stop looking: no later clip is heard, a transcription still out is dropped, a waiting prompt is released. */
	function stop() {
		generation++;
		clearInterval(timer);
		timer = undefined;
		rpc = undefined;
		pending = [];
		wakeAll();
	}

	/** Wait until an utterance is held, the watch stops, the episode is over, or `ms` passed. */
	async function arrival(ms: number): Promise<void> {
		const gen = generation;
		const until = Date.now() + ms;
		while (!held.length && !requested && gen === generation && !o.over() && Date.now() < until)
			await new Promise<void>((resolve) => {
				const done = () => {
					clearTimeout(late);
					waiting.delete(done);
					resolve();
				};
				const late = setTimeout(done, until - Date.now());
				waiting.add(done);
			});
	}

	pi.on("session_start", (_event, ctx: ExtensionContext) => {
		stop();
		session = ctx;
		folder = "";
		seen = new Set();
		heard = [];
		held = [];
		requested = false;
		busy = false;
		finished = false;
		errors = 0;
		mounted = false;
		unreadable = false;
		if (!on()) return;
		// This session's earlier entries (a resume, a restart): what was taken, and whether the request came.
		for (const e of ctx.sessionManager.getBranch()) {
			if (e.type !== "custom" || e.customType !== HEARD_ENTRY) continue;
			const d = (e.data ?? {}) as Record<string, unknown>;
			if (typeof d.clip !== "string") continue;
			seen.add(d.clip);
			if (typeof d.error === "string") errors++;
			else if (typeof d.text === "string" && typeof d.t === "number")
				heard.push({ text: d.text, clip: d.clip, step: typeof d.step === "number" ? d.step : null, t: d.t });
			if (d.request === true) requested = true;
		}
		cursor = heard.length;
		// What is in the folder now was said before this session: never heard. A folder the check refuses is not read
		// (and the robot does not start: configError says why).
		try {
			const now = spool();
			for (const name of now.clips) seen.add(name);
			folder = now.path;
		} catch {
			folder = "";
		}
	});
	// Before the robot's result is written at shutdown: nothing is taken after it.
	pi.on("session_shutdown", stop);

	pi.on("agent_start", () => {
		busy = true;
		finished = false;
	});
	pi.on("turn_end", (event) => {
		const results = (event as { toolResults?: { toolName?: string; isError?: boolean }[] }).toolResults ?? [];
		finished = results.some((r) => r.toolName === "finish" && !r.isError);
		flush();
	});
	// A run whose last turn_end did not come (pi could not place it) still gives its lines out, or records them.
	pi.on("agent_end", () => {
		busy = false;
		flush();
	});

	pi.on("input", async (event, ctx) => {
		if (!on() || as() !== "instruction" || requested || event.streamingBehavior !== undefined || !o.live())
			return undefined;
		// An empty value passes the numeric check (../infra/params.ts): it is the default.
		const wait = Number(pi.getFlag("listen-wait") || 120);
		const gen = generation;
		if (!held.length && ctx.hasUI)
			ctx.ui.notify(`${o.robot}: listening for the operator's request (${wait} s)`, "info");
		await arrival(wait * 1000);
		// Another prompt took the request meanwhile: this one goes as typed.
		if (requested) return undefined;
		if (gen !== generation) return { action: "handled" as const };
		if (o.over()) {
			// The episode broke or ended during the wait: there is nothing left to ask for, whatever was said.
			const why = "--listen-as instruction: the episode ended before a request was heard";
			if (ctx.hasUI) ctx.ui.notify(`${o.robot}: ${why}; nothing was sent to the model.`, "warning");
			else o.unavailable(why, ctx);
			return { action: "handled" as const };
		}
		const [first, ...rest] = held;
		if (!first) {
			const why = `--listen-as instruction: no request was heard within ${wait} s`;
			if (ctx.hasUI) ctx.ui.notify(`${o.robot}: ${why}; nothing was sent to the model.`, "warning");
			else o.unavailable(why, ctx);
			return { action: "handled" as const };
		}
		held = [];
		requested = true;
		take(first.u, { ...(first.model ? { model: first.model } : {}), request: true });
		// What was said behind the request: the tool returns it, and without the tool nothing carries it to the planner.
		for (const h of rest) {
			if (deaf()) skip(h.u, "after the request", h.model);
			else take(h.u, h.model ? { model: h.model } : {});
		}
		return {
			action: "transform" as const,
			text: `The operator's spoken request (speech recognition, which can mishear words): ${first.u.text}`,
		};
	});

	return {
		on,
		/** The run's listening mode, undefined without --listen. */
		mode: (): ListenAs | undefined => (on() ? LISTEN_AS.find((m) => m === as()) : undefined),
		/** Why the robot must not start with these flags, else undefined. */
		configError(): string | undefined {
			const m = as();
			if (!LISTEN_AS.find((x) => x === m))
				return `--listen-as must be correction or instruction, not ${JSON.stringify(m)}`;
			const word = wake();
			if (word && !WORD.test(word))
				return `--listen-wake must be one word of letters and digits, not ${JSON.stringify(word)}`;
			if (!on()) return undefined;
			if (!service(pi, "asr")) return "--listen needs the speech recognition server, and services.asr is off";
			try {
				spool();
			} catch (err) {
				return said(err);
			}
			return undefined;
		},
		/** The speech recognition server answers (else this throws, and the robot does not start); then the watch starts. */
		async start(): Promise<void> {
			if (!on()) return;
			const { url, token } = parseEndpoint(service(pi, "asr"));
			const client = new RpcClient(url);
			if (token) client.token = token;
			let health: { service?: unknown } | null;
			try {
				health = await client.call<{ service?: unknown } | null>("healthz", {}, HEALTH_TIMEOUT_MS);
			} catch (err) {
				throw new Error(
					`--listen: the speech recognition server (services.asr, ${url}) does not answer: ${said(err)}`,
				);
			}
			if (health?.service !== "asr")
				throw new Error(
					`--listen: services.asr (${url}) answers as ${JSON.stringify(health?.service ?? null)}, not as the speech recognition server`,
				);
			rpc = client;
			if (pollMs > 0) {
				// A look that throws (pi's session gone under it) must not end the process as an unhandled rejection.
				timer = setInterval(
					() => poll().catch((err) => console.error(`[${o.robot}] --listen: ${said(err)}`)),
					pollMs,
				);
				timer.unref();
			}
		},
		stop,
		poll,
		/** The episode broke or ended: a prompt waiting for the spoken request is released. */
		ended: wakeAll,
		/** The tool to activate (none without --listen); registered at the first start that has it on. */
		tools(): string[] {
			if (!on()) return [];
			mounted = true;
			if (!registered) {
				registered = true;
				pi.registerTool({
					...LISTEN_TOOL_SCHEMA,
					label: LISTEN_TOOL,
					executionMode: "sequential",
					async execute() {
						const r = { heard: heard.slice(cursor).map(({ text, step }) => ({ text, step })) };
						cursor = heard.length;
						return { content: [{ type: "text" as const, text: JSON.stringify(r) }], details: r };
					},
				});
			}
			return [LISTEN_TOOL];
		},
		/** The result's fields: the utterances taken, in order, and the clips that failed (none without --listen). */
		result: () => (on() ? { heard: heard.map((u) => ({ ...u })), listen_errors: errors } : {}),
	};
}
