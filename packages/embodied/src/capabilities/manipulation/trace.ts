/** Only complete, ordered operator traces from one seeded simulation can be replayed. */

import { compatible, nativeJoints, panels } from "./originals.ts";
import type { Connection } from "./server.ts";
import { type Body, catalog, type Frame } from "./session.ts";

function record(value: unknown): Body {
	if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Expected a trace object");
	return value as Body;
}

export function parseTrace(value: unknown) {
	const { profile, seed, operations, budget } = record(value);
	if (budget !== undefined && budget !== "adaptive" && budget !== "native") throw new Error("Invalid step budget");
	const { id, task } = record(profile);
	const target = catalog.find((p) => p.id === id && p.task === task);
	if (!target || typeof seed !== "number" || !Number.isInteger(seed) || seed < 0 || seed > 2147483647)
		throw new Error("Unknown simulation or seed");
	if (!Array.isArray(operations) || operations.length === 0) throw new Error("Empty trace");
	let end = 0;
	const steps = operations.map((entry: unknown, i) => {
		const op = record(entry);
		const { gui, action, from, to, version } = op;
		const command = record(action);
		if (command.type === "joints" && !nativeJoints(target.driver))
			throw new Error(`Task does not accept joint targets at operation ${i + 1}`);
		if (
			op.profile !== id ||
			op.task !== task ||
			op.seed !== seed ||
			typeof gui !== "string" ||
			!panels.some((p) => p.id === gui) ||
			!compatible(gui, target.driver, target.id)
		)
			throw new Error(`Mismatched profile or GUI at operation ${i + 1}`);
		if (version !== i + 1 || from !== end || typeof to !== "number" || !Number.isSafeInteger(to) || to < end)
			throw new Error(
				`Missing or reordered actions at operation ${i + 1}. Export an uninterrupted manual session starting at reset.`,
			);
		if (
			(op.reward !== null && (typeof op.reward !== "number" || !Number.isFinite(op.reward))) ||
			(op.success !== null && typeof op.success !== "boolean") ||
			(op.ended !== undefined && typeof op.ended !== "boolean")
		)
			throw new Error(`Missing native result at operation ${i + 1}`);
		for (const source of [op.before, op.after]) {
			const arms = Object.entries(record(source));
			if (!arms.length) throw new Error("Missing arms");
			for (const [name, data] of arms) {
				const pose = record(data);
				if (
					!["arm", "left", "right"].includes(name) ||
					!Array.isArray(pose.xyz) ||
					pose.xyz.length !== 3 ||
					!Array.isArray(pose.q) ||
					!pose.q.length ||
					![...pose.xyz, ...pose.q, pose.opening].every(Number.isFinite)
				)
					throw new Error(`Invalid ${name} pose at operation ${i + 1}`);
			}
		}
		end = to;
		return {
			gui,
			from,
			to,
			version,
			action: command,
			before: record(op.before),
			after: record(op.after),
			objects: record(op.objects),
			ended: op.ended,
			success: op.success,
			reward: op.reward,
			wide_wrist: op.wrist === 65,
		};
	});
	return { profile: target, seed, steps, interactive: budget === "adaptive" };
}

export function checkPose(expected: Body, observed: Frame["arms"]) {
	const sides = Object.keys(observed);
	if (Object.keys(expected).length !== sides.length) throw new Error("Different number of arms");
	for (const side of sides) {
		const arm = observed[side],
			ref = record(expected[side]);
		compareVector(ref.xyz, arm.xyz, 0.001, `${side} position (m)`);
		compareVector(ref.q, arm.q, 0.002, `${side} joints (rad)`);
		compareVector([ref.opening], [arm.opening], 0.005, `${side} opening`);
	}
}
export function compareVector(ref: unknown, target: number[], tolerance: number, label: string) {
	if (!Array.isArray(ref) || ref.length !== target.length) throw new Error(`Missing ${label}`);
	for (const [i, v] of target.entries()) {
		const n: unknown = ref[i];
		if (typeof n !== "number" || !Number.isFinite(n) || !Number.isFinite(v) || Math.abs(n - v) > tolerance)
			throw new Error(`Diverged at ${label} [${i}], expected ${n}, got ${v}`);
	}
}

/** The CLI and live dashboard check the same native state before and after each action. */
export async function replayStep(room: Connection, op: ReturnType<typeof parseTrace>["steps"][number], cloud = false) {
	const s = room.session.snapshot();
	if (s.version !== op.version - 1 || s.frame.step !== op.from) throw new Error("Unexpected episode revision");
	checkPose(op.before, s.frame.arms);
	const result = await room.execute({
		id: s.id,
		op: "action",
		action: op.action,
		version: s.version,
		wide_wrist: op.wide_wrist,
		cloud,
	});
	const f = result.frame;
	if (
		result.version !== op.version ||
		f.step !== op.to ||
		f.success !== op.success ||
		(op.ended !== undefined && f.ended !== op.ended)
	)
		throw new Error(`Unexpected result for ${op.gui} operation ${op.version}`);
	checkPose(op.after, f.arms);
	if (Object.keys(f.objects).length !== Object.keys(op.objects).length) throw new Error("Object count changed");
	for (const [key, point] of Object.entries(f.objects)) compareVector(op.objects[key], point, 0.001, `object ${key}`);
	if (f.reward !== null) compareVector([op.reward], [f.reward], 1e-4, "reward");
	else if (op.reward !== null) throw new Error("Missing reward");
	return result;
}
