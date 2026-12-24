/**
 * When a SPAR model is asked and when the arm moves (`--spar-schedule`), on a clock that runs while the model thinks.
 *
 * AsyncRUA (arXiv 2612.35234) keeps the arm moving: while it carries out one command the model forecasts the next from
 * the latest images and the state expected at the command's end; the arm starts on the forecast while the model
 * answers the new observation, brakes when a number of that answer leaves the forecast's tolerance, and passes the
 * waypoint without stopping when both moves go on in nearly the same direction. The gripper waits for the answer.
 * `sync` is its baseline on the same clock: the arm waits for every answer.
 *
 * The simulator does not run while the model answers, so the measured request times are played as control steps by the
 * robot's motion (../../../../../services/pi_embodied_services/robots/libero/timed.py). This file decides what is played
 * (`timingOf`) and, from what the motion reports, what the wait was and what is left of the forecast (`settle`).
 *
 * Ported from github.com/SuhZhang/AsyncRUA @78eee8fa: schedules.py, command_correction.py, motion_blending.py and
 * speculative_forecasting.py (MIT License, Copyright (c) 2026 Shihua Zhang). Modified by pi-embodied: written in
 * TypeScript, the turn split where the robot's motion runs, and the forecast is not reused as a draft of the answer's
 * tokens, which needs AsyncRUA's own plugin in the inference engine and changes the speed only.
 */

import type { MotionClock, Setpoints } from "../../primitives/setpoints.ts";

export const SCHEDULES = ["off", "sync", "async"] as const;
export type Schedule = (typeof SCHEDULES)[number];
/** The answers AsyncRUA gives an episode. */
export const TIMED_TURNS = 100;

/** One control step on the clock (20 Hz). */
const STEP_MS = 50;
/** A request longer than this pauses the simulator: the clock counts it and nothing moves meanwhile. */
const TIMING_LIMIT_MS = 2000;
const ANGLES = ["roll", "pitch", "yaw"];
/** How far a number of the answer may be from the forecast's, in cm and rad. */
const TOLERANCE: Record<string, number> = { x: 1, y: 1, z: 1, roll: 0.05, pitch: 0.05, yaw: 0.05 };
const GRIPPER_SPAN_CM = 8;
const MIN_TRANSLATION_CM = 2;
const MAX_ROTATION_RAD = 0.1;
const MAX_TURN_DEG = 60;

/** One answer of the model: its action (none when it is no action), how long it took, and when each number was there. */
export type Prediction = { action?: Setpoints; ms: number; fields: [name: string, value: number, ms: number][] };
/** A forecast for the coming turn: the time still missing until it is there, and the target of an early switch. */
export type Forecast = { prediction: Prediction; delay_ms: number; anchor?: Setpoints };
export type Provisional = { arm: Record<string, number>; steps: number; braking: number };
export type Blend = { target: Record<string, number>; arm: Record<string, number>; ready_ms: number };
/** What the robot plays around one command (timed.py). */
export type Timing = { idle_ms: number; update_ms: number; provisional?: Provisional; blend?: Blend };
/** One turn: the observation's state, the answer to it, the forecast it started on and the one made for the next. */
export type Turn = { state: Setpoints; update: Prediction; forecast?: Forecast; next?: Prediction; target: Setpoints };

const wrapped = (angle: number) => {
	const turn = 2 * Math.PI;
	return ((((angle + Math.PI) % turn) + turn) % turn) - Math.PI;
};

/** The state expected where `action` ends, as an observation would show it. */
export function targetOf(state: Setpoints, action: Setpoints): Setpoints {
	const arm: Record<string, number> = {};
	for (const [k, now] of Object.entries(state.arm)) {
		const angle = ANGLES.includes(k);
		let v = now + action.arm[k];
		if (angle) {
			v = wrapped(v);
			if (v === -Math.PI) v = Math.PI;
		}
		arm[k] = Number(v.toFixed(angle ? 2 : 1)) + 0;
	}
	const change = action.gripper.width;
	return { arm, gripper: { width: change ? (change > 0 ? GRIPPER_SPAN_CM : 0) : state.gripper.width } };
}

/** When the answer first left the forecast, in ms of its request; Infinity when it never did. */
export function brakeSignal(forecast: Setpoints, fields: Prediction["fields"]): number {
	for (const [name, value, ms] of fields) {
		if (name === "width") {
			if (Math.sign(value) !== Math.sign(forecast.gripper.width)) return ms;
		} else if (Math.abs(value - forecast.arm[name]) > TOLERANCE[name]) return ms;
	}
	return Number.POSITIVE_INFINITY;
}

function provisionalOf(forecast: Setpoints, { update, state, forecast: held }: Turn): Provisional {
	const arm = { ...forecast.arm };
	// After an early switch the forecast's own target is kept, though the arm was seen short of its start.
	if (held?.anchor)
		for (const k of Object.keys(arm)) {
			const gap = held.anchor.arm[k] - state.arm[k];
			arm[k] += ANGLES.includes(k) ? wrapped(gap) : gap;
		}
	const steps = Math.ceil(Math.min(brakeSignal(forecast, update.fields), update.ms) / STEP_MS);
	return { arm, steps, braking: Math.ceil(update.ms / STEP_MS) - steps };
}

/** Whether the arm may go on to `next` without stopping where `action` ends; the robot checks how it gets there. */
export function blendOf(action: Setpoints, next: Setpoints, target: Setpoints, ready_ms: number): Blend | undefined {
	const moves: number[][] = [];
	for (const { arm, gripper } of [action, next]) {
		if (gripper.width || ANGLES.some((k) => Math.abs(arm[k]) > MAX_ROTATION_RAD)) return undefined;
		const move = [arm.x, arm.y, arm.z];
		if (Math.hypot(...move) < MIN_TRANSLATION_CM) return undefined;
		moves.push(move);
	}
	const [a, b] = moves;
	const cosine = a.reduce((sum, v, i) => sum + v * b[i], 0) / (Math.hypot(...a) * Math.hypot(...b));
	if ((Math.acos(Math.max(-1, Math.min(1, cosine))) * 180) / Math.PI > MAX_TURN_DEG) return undefined;
	return { target: target.arm, arm: next.arm, ready_ms };
}

const paused = (turn: Turn) => (turn.forecast?.prediction.ms ?? 0) > TIMING_LIMIT_MS;

/** What the robot plays for a turn whose answer is an action. */
export function timingOf(turn: Turn): Timing {
	const { update, forecast, next, target } = turn;
	let idle_ms = paused(turn) ? 0 : (forecast?.delay_ms ?? 0);
	let provisional: Provisional | undefined;
	let blend: Blend | undefined;
	if (update.ms <= TIMING_LIMIT_MS) {
		const ahead = forecast?.prediction.action;
		if (ahead) provisional = provisionalOf(ahead, turn);
		else idle_ms += update.ms;
		if (next?.action) blend = blendOf(update.action as Setpoints, next.action, target, update.ms + next.ms);
	}
	return { idle_ms, update_ms: update.ms, ...(provisional ? { provisional } : {}), ...(blend ? { blend } : {}) };
}

/** What a turn waited, and the forecast the next one starts on, from what the robot's motion reports. */
export function settle(
	turn: Turn,
	timing: Timing,
	clock: MotionClock,
	outcome: string | undefined,
	ended: boolean,
): { wait_ms: number; forecast?: Forecast } {
	const { update, next, target } = turn;
	const delay = turn.forecast?.delay_ms ?? 0;
	const waited = clock.idle_before_ms;
	const still = paused(turn);
	// The episode ended while the arm waited for the forecast.
	if (!still && waited < delay) return { wait_ms: waited };
	const wait = timing.provisional
		? clock.idle_after_ms
		: update.ms > TIMING_LIMIT_MS
			? update.ms
			: still
				? waited
				: waited - delay;
	if (!next || ended) return { wait_ms: delay + wait };
	const left = Math.max(0, update.ms + next.ms - wait - clock.execution_steps * STEP_MS);
	return {
		wait_ms: delay + wait,
		forecast: { prediction: next, delay_ms: left, ...(outcome === "early_transition" ? { anchor: target } : {}) },
	};
}

/** The time of the steps in which the arm was not waiting. */
export const executed = (clock: Pick<MotionClock, "execution_steps">) => clock.execution_steps * STEP_MS;

const FIELD = /"(\w+)":\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*[,}]/g;

/** The numbers that are complete in an answer so far, each once, with the time it was first seen. */
export function noteFields(text: string, fields: Prediction["fields"], ms: number) {
	for (const m of [...text.matchAll(FIELD)].slice(fields.length)) fields.push([m[1], Number(m[2]), ms]);
}
