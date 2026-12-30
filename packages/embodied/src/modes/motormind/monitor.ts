/**
 * The monitor (`--mm-monitor=true`) of one subgoal attempt: ../../planner/monitor.ts, the platform's one monitor, with
 * MotorMind's frames, prompt and measurements. ./mission.ts hands it every frame the attempt sees; it looks at the frame
 * an action left behind while the executor goes on with the next one, and a `stop` cancels the attempt on the mission
 * clock: the segment in flight finishes, `mm_act` skips the rest, and the verifier judges what is there.
 *
 * What it cannot see: an action renders its pictures once, at its end, so a look that runs while an action moves the
 * arm judges the frame from before that action, never the move itself.
 *
 * There is no timer: the robots with this mode are simulators that stand still between calls, so between two frames
 * there is nothing new to see. A stop before anything moved would read as an attempt that never moved, which costs a
 * replan: the frame the attempt starts from is only compared against.
 */

import {
	type Alert,
	type MonitorCounts,
	type MonitorReply,
	stopSentence,
	type Watch as WatchOf,
	watchFrames,
} from "../../planner/monitor.ts";
import { type Ask, describeRobot, type Frame, hasImages, images, type MissionClock, type Subgoal } from "./contract.ts";
import { wantsRelease } from "./planner.ts";
import { fill, promptFile } from "./prompts.ts";

export {
	type Alert,
	FINDINGS,
	LEVELS,
	type MonitorCounts,
	type MonitorReply,
	noLooks,
	parseMonitor,
} from "../../planner/monitor.ts";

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
export const stopReason = (r: MonitorReply): string => stopSentence(r, "the attempt");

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
export type Watch = WatchOf<Frame>;

/** Watch one attempt. */
export function watchAttempt(o: WatchInput): Watch {
	return watchFrames<Frame>({
		clock: (f) => (hasImages(f) ? f.frame_clock_s : undefined),
		async look(before, f, signal) {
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
			const reply = await o.ask(
				"monitor",
				{ system: p.system, text },
				[...images(before, "marked512"), ...images(f, "marked512")],
				{ signal },
			);
			if (reply.ok) return { kind: "reply", json: reply.json };
			if (reply.error_kind === "aborted") return { kind: "aborted" };
			return { kind: reply.error_kind === "no_json" || reply.error_kind === "empty" ? "unreadable" : "failed" };
		},
		contradicted: (r, f) => contradicted(r, f, o.subgoal),
		over: () => o.clock.cancelled() !== undefined,
		acting: o.acting,
		stop: (r) => o.clock.cancel({ by: "monitor", reason: stopReason(r) }),
		counts: o.counts,
		onAlert: o.onAlert,
	});
}

/** The pictures of a frame as the prompt lists them, in the order they are sent. */
const views = (f: Frame, when: string) =>
	f.camera_names
		.filter((n) => f.cameras[n]?.marked512)
		.map((n) => `- ${n} (${when}, frame ${f.frame_clock_s.toFixed(2)} s)`);
