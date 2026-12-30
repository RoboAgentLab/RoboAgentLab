/**
 * The execution monitor (`loop/monitor`): a vision model that watches a running action beside it and can stop it. The
 * one implementation, for two callers: MotorMind mode's subgoal attempts (`--mm-monitor`, ../modes/motormind/monitor.ts,
 * where it came from) and a policy skill's run under `--replan-on monitor` (./replan.ts). A caller brings what is its
 * own: the frames and their clock, the call to the model, the measurements that outrank a `stop`, and what a stop does.
 *
 * One look at a time, the newest frame next; a frame that a newer one replaced before its look began is counted. The
 * first frame is only compared against: a stop before anything moved would read as an action that never moved.
 *
 * Only a valid `stop` acts. `attention`, a failed call and an unreadable reply never stop the robot, and a `stop` that
 * a measurement contradicts is taken as `attention`.
 */

export const LEVELS = ["fine", "attention", "stop"] as const;
export const FINDINGS = [
	"on_course",
	"wrong_object",
	"wrong_direction",
	"dropped",
	"obstacle",
	"scene_changed",
	"unsure",
] as const;
export type MonitorReply = {
	level: (typeof LEVELS)[number];
	finding: (typeof FINDINGS)[number];
	because: string;
	/** The text the model read on the object, when it read any. */
	identity?: string;
};

/** What a look found when it was not `fine`. */
export type Alert = MonitorReply & {
	/** The clock of the frame judged (MotorMind: seconds of its frames; a policy skill: its env steps). */
	frame_clock_s: number;
	/** From the start of the look to its reply, the wait for an API slot included. */
	latency_s: number;
	/** Whether an action was running when the reply came; if not, a stop holds before the next one. */
	during_act: boolean;
	/** The measurement that turned a `stop` into this `attention`. */
	contradicted_by?: string;
};

export type MonitorCounts = {
	/** Looks begun; each ends as one of the next six. */
	looks: number;
	fine: number;
	/** The contradicted stops among them. */
	attention: number;
	stop: number;
	/** Replies that are not the object asked for. */
	invalid: number;
	/** Calls that failed: transport, timeout, no such model. */
	failed: number;
	/** Looks still out when the attempt, or pi's run, ended. */
	aborted: number;
	/** Frames a newer one replaced before their look began. */
	superseded: number;
	/** Attempts the monitor ended. Fewer than `stop` when an attempt ended by itself first. */
	stopped_attempts: number;
};
export const noLooks = (): MonitorCounts => ({
	looks: 0,
	fine: 0,
	attention: 0,
	stop: 0,
	invalid: 0,
	failed: 0,
	aborted: 0,
	superseded: 0,
	stopped_attempts: 0,
});

const KEYS: ReadonlySet<string> = new Set(["level", "finding", "because", "identity"]);

/** The reply as a `MonitorReply`, or undefined when it is not one (extra keys, unknown values). */
export function parseMonitor(json: unknown): MonitorReply | undefined {
	if (!json || typeof json !== "object" || Array.isArray(json)) return undefined;
	const o = json as Record<string, unknown>;
	if (Object.keys(o).some((k) => !KEYS.has(k))) return undefined;
	const level = LEVELS.find((l) => l === String(o.level ?? "").toLowerCase());
	const finding = FINDINGS.find((f) => f === String(o.finding ?? "").toLowerCase());
	if (!level || !finding) return undefined;
	const identity = String(o.identity ?? "").trim();
	return { level, finding, because: String(o.because ?? "").trim(), ...(identity ? { identity } : {}) };
}

/** A stop as one sentence without its full stop. `what` was stopped: "the attempt", "the policy". */
export function stopSentence(r: MonitorReply, what: string): string {
	const because = r.because.replace(/\s+/g, " ").replace(/\.$/, "");
	return `the monitor stopped ${what} (${r.finding.replaceAll("_", " ")})${because ? `: ${because}` : ""}`;
}

/** How a call to the model ended: its JSON, or why there is none. */
export type Look =
	| { kind: "reply"; json: unknown }
	/** An answer came, and no JSON object was in it. */
	| { kind: "unreadable" }
	| { kind: "failed" }
	/** Something else ended the call: no other look begins. */
	| { kind: "aborted" };

export type WatchFrames<F> = {
	/** The frame's clock, or undefined for one that has no pictures and is not looked at. */
	clock: (f: F) => number | undefined;
	/** Ask the model about `f`, next to the frame the action began with. A throw is a failed call. */
	look: (before: F, f: F, signal: AbortSignal) => Promise<Look>;
	/** The measurement against a `stop`, else undefined. */
	contradicted?: (r: MonitorReply, f: F) => string | undefined;
	/** The action has an ending already: no look begins. */
	over: () => boolean;
	/** Whether the action is running now. */
	acting: () => boolean;
	/** Stop the action; called before `onAlert`, unless it has an ending already. */
	stop: (r: MonitorReply) => void;
	counts: MonitorCounts;
	onAlert: (a: Alert) => void;
};
export type Watch<F> = {
	/** A frame the action left. */
	see(f: F): void;
	/** The last alert. A stop is always the last one: no look begins after it. */
	alert(): Alert | undefined;
	/** The action is over: cut off the look that is out and wait for its end. */
	end(): Promise<void>;
};

/** Watch one action. */
export function watchFrames<F>(o: WatchFrames<F>): Watch<F> {
	const own = new AbortController();
	const over = () => own.signal.aborted || o.over();
	let first: F | undefined;
	let waiting: { frame: F; clock: number } | undefined;
	/** The clock of the newest frame taken. */
	let newest = 0;
	let looking: Promise<void> | undefined;
	let alert: Alert | undefined;

	/** Look at the waiting frame until none is left. Nobody awaits this while the action runs, so it never rejects. */
	async function look(before: F): Promise<void> {
		try {
			// Let the caller take the frame first: the action is then in the evidence, and one that ends on this frame
			// (held, arrived) pays for no look.
			await new Promise((r) => setImmediate(r));
			while (waiting && !over()) {
				const next = waiting;
				waiting = undefined;
				await judge(before, next.frame, next.clock);
			}
		} catch {
			// An alert that could not be written down; the look itself is counted.
		} finally {
			looking = undefined;
		}
	}

	async function judge(before: F, f: F, clock: number): Promise<void> {
		const started = Date.now();
		o.counts.looks++;
		let reply: Look = { kind: "failed" };
		try {
			reply = await o.look(before, f, own.signal);
		} catch {
			// No reply: counted as failed below.
		}
		if (own.signal.aborted || reply.kind === "aborted") {
			o.counts.aborted++;
			// pi may have aborted the call, and then nothing ends this watch: it begins no other look.
			own.abort();
			return;
		}
		if (reply.kind !== "reply") {
			o.counts[reply.kind === "unreadable" ? "invalid" : "failed"]++;
			return;
		}
		const said = parseMonitor(reply.json);
		if (!said) {
			o.counts.invalid++;
			return;
		}
		const against = said.level === "stop" ? o.contradicted?.(said, f) : undefined;
		const level = against ? "attention" : said.level;
		o.counts[level]++;
		if (level === "fine") return;
		alert = {
			...said,
			level,
			frame_clock_s: clock,
			latency_s: Number(((Date.now() - started) / 1000).toFixed(3)),
			during_act: o.acting(),
			...(against ? { contradicted_by: against } : {}),
		};
		// Not when the action has an ending already (the deadline, a watchdog): a later stop does not take it over.
		if (level === "stop" && !o.over()) o.stop(said);
		o.onAlert(alert);
	}

	return {
		see(f) {
			const clock = o.clock(f);
			if (over() || clock === undefined) return;
			if (first !== undefined && !(clock > newest)) return;
			newest = clock;
			if (first === undefined) {
				first = f;
				return;
			}
			if (waiting) o.counts.superseded++;
			waiting = { frame: f, clock };
			looking ??= look(first);
		},
		alert: () => alert,
		async end() {
			own.abort();
			await looking;
		},
	};
}
