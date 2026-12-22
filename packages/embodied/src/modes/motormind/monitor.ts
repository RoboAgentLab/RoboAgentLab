/**
 * The monitor (`--mm-monitor=true`): a vision model that watches one subgoal attempt beside the executor and can stop
 * it. ./mission.ts hands it every frame the attempt sees; it looks at the frame an action left behind while the
 * executor goes on with the next one, and a `stop` cancels the attempt on the mission clock: the segment in flight
 * finishes, `mm_act` skips the rest, and the verifier judges what is there.
 *
 * What it cannot see: an action renders its pictures once, at its end, so a look that runs while an action moves the
 * arm judges the frame from before that action, never the move itself.
 *
 * One look at a time, the newest frame next; a frame that a newer one replaced before its look began is counted. There
 * is no timer: the robots with this mode are simulators that stand still between calls, so between two frames there is
 * nothing new to see. The frame the attempt starts from is only compared against: a stop before anything moved would
 * read as an attempt that never moved, which costs a replan.
 *
 * Only a valid `stop` acts. `attention`, a failed call and an unreadable reply never stop the robot, and a `stop` that
 * a measurement contradicts is taken as `attention`.
 */

import {
	type Ask,
	describeRobot,
	type Frame,
	hasImages,
	images,
	type MissionClock,
	type RoleReply,
	type Subgoal,
} from "./contract.ts";
import { wantsRelease } from "./planner.ts";
import { fill, promptFile } from "./prompts.ts";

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

/** What a look found when it was not `fine`, as the session's `motormind_alert` entry and the verifier get it. */
export type Alert = MonitorReply & {
	/** The clock of the frame judged. */
	frame_clock_s: number;
	/** From the start of the look to its reply, the wait for an API slot included. */
	latency_s: number;
	/** Whether an `mm_act` was running when the reply came; if not, a stop holds before the next action. */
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

/** What was measured against a `stop`, else undefined. The gripper outranks the pictures, as it does for the verifier. */
export function contradicted(
	r: MonitorReply,
	judged: Frame,
	step: Pick<Subgoal, "criterion" | "target">,
): string | undefined {
	if (r.finding === "dropped") {
		if (wantsRelease(step.criterion, step.target)) return "this step lets go of what it holds";
		if (judged.gripper.commanded !== "close") return "the jaws had been told to open";
	}
	// `identity` is the text the model read on the object, quoted as the prompt asks: none there, none read. What
	// `because` says of printing is not asked ("there is no printed text" speaks of it too).
	if (r.finding === "wrong_object" && judged.grasp.holding === true && !r.identity)
		return "the gripper reads holding and no printing was read";
	return undefined;
}

/** A stop as the attempt's ending: one sentence without its full stop, which the claim and the retry's preface add. */
export function stopReason(r: MonitorReply): string {
	const because = r.because.replace(/\s+/g, " ").replace(/\.$/, "");
	return `the monitor stopped the attempt (${r.finding.replaceAll("_", " ")})${because ? `: ${because}` : ""}`;
}

export type WatchInput = {
	ask: Ask;
	clock: MissionClock;
	task: string;
	subgoal: Subgoal;
	/** The attempt's last lines of evidence, read when a look begins. */
	recent: () => string[];
	legend: (f: Frame) => string;
	/** Whether an `mm_act` is running now. */
	acting: () => boolean;
	counts: MonitorCounts;
	onAlert: (a: Alert) => void;
};
export type Watch = {
	/** A frame the attempt saw. */
	see(f: Frame): void;
	/** The last alert. A stop is always the last one: no look begins after it. */
	alert(): Alert | undefined;
	/** The attempt is over: cut off the look that is out and wait for its end. */
	end(): Promise<void>;
};

/** Watch one attempt. */
export function watchAttempt(o: WatchInput): Watch {
	const own = new AbortController();
	const over = () => own.signal.aborted || o.clock.cancelled() !== undefined;
	let first: Frame | undefined;
	let waiting: Frame | undefined;
	/** The clock of the newest frame taken. */
	let newest = 0;
	let looking: Promise<void> | undefined;
	let alert: Alert | undefined;

	/** Look at the waiting frame until none is left. Nobody awaits this while the attempt runs, so it never rejects. */
	async function look(before: Frame): Promise<void> {
		try {
			// Let the executor take the frame first: the action is then in the evidence, and an attempt that ends on this
			// frame (held, arrived) pays for no look.
			await new Promise((r) => setImmediate(r));
			while (waiting && !over()) {
				const f = waiting;
				waiting = undefined;
				await judge(before, f);
			}
		} catch {
			// An alert that could not be written down; the look itself is counted.
		} finally {
			looking = undefined;
		}
	}

	async function judge(before: Frame, f: Frame): Promise<void> {
		const started = Date.now();
		o.counts.looks++;
		let reply: RoleReply | undefined;
		try {
			const p = promptFile("monitor");
			const text = fill(p.text, {
				task: o.task,
				subgoal: o.subgoal.subgoal,
				criterion: o.subgoal.criterion,
				target: o.subgoal.target || "(the step names nothing)",
				recent: o.recent().join("\n") || "(nothing yet)",
				robot: describeRobot(f),
				legend: o.legend(f),
				pictures: [...views(before, "at the start of the step"), ...views(f, "newest")].join("\n"),
			});
			reply = await o.ask(
				"monitor",
				{ system: p.system, text },
				[...images(before, "marked512"), ...images(f, "marked512")],
				{ signal: own.signal },
			);
		} catch {
			// No reply: counted as failed below.
		}
		if (own.signal.aborted || (reply && !reply.ok && reply.error_kind === "aborted")) {
			o.counts.aborted++;
			// pi may have aborted the call, and then nothing ends this watch: it begins no other look.
			own.abort();
			return;
		}
		if (!reply?.ok) {
			o.counts[reply?.error_kind === "no_json" || reply?.error_kind === "empty" ? "invalid" : "failed"]++;
			return;
		}
		const said = parseMonitor(reply.json);
		if (!said) {
			o.counts.invalid++;
			return;
		}
		const against = said.level === "stop" ? contradicted(said, f, o.subgoal) : undefined;
		const level = against ? "attention" : said.level;
		o.counts[level]++;
		if (level === "fine") return;
		alert = {
			...said,
			level,
			frame_clock_s: f.frame_clock_s,
			latency_s: Number(((Date.now() - started) / 1000).toFixed(3)),
			during_act: o.acting(),
			...(against ? { contradicted_by: against } : {}),
		};
		// Not when the attempt has an ending already (the deadline, a watchdog): a later stop does not take it over.
		if (level === "stop" && o.clock.cancelled() === undefined)
			o.clock.cancel({ by: "monitor", reason: stopReason(said) });
		o.onAlert(alert);
	}

	return {
		see(f) {
			if (over() || !hasImages(f)) return;
			if (first && !(f.frame_clock_s > newest)) return;
			newest = f.frame_clock_s;
			if (!first) {
				first = f;
				return;
			}
			if (waiting) o.counts.superseded++;
			waiting = f;
			looking ??= look(first);
		},
		alert: () => alert,
		async end() {
			own.abort();
			await looking;
		},
	};
}

/** The pictures of a frame as the prompt lists them, in the order they are sent. */
const views = (f: Frame, when: string) =>
	f.camera_names
		.filter((n) => f.cameras[n]?.marked512)
		.map((n) => `- ${n} (${when}, frame ${f.frame_clock_s.toFixed(2)} s)`);
