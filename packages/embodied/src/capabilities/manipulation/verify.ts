/**
 * Reproducible transport + native motion checks. Browser input and benchmark success
 * are different checks. Run serially on the workstation, with one session per task.
 */
import { createHash } from "node:crypto";
import { openWithPi } from "./operator.ts";
import { compatible, panelPage, panels } from "./originals.ts";
import { type Body, catalog, type Frame, type Profile } from "./session.ts";

// Execute pick gestures last so they cannot consume a timed episode before the other panels.
const ordered = [...panels].sort(
	(a, b) => Number(["urai", "tidy"].includes(a.id)) - Number(["urai", "tidy"].includes(b.id)),
);
const args = process.argv.slice(2);
const checkJogs = args[0] === "--jogs";
if (checkJogs) args.shift();
if (args.some((arg) => !catalog.some((p) => p.id === arg))) throw new Error("Pass profile IDs from profiles.json");
const profiles = catalog.filter((p) => !args.length || args.includes(p.id));

function actionFor(id: string, profile: Profile, frame: Frame, arm: string): Body {
	const robot = frame.arms[arm];
	const dual = Boolean(frame.arms.left);
	const door = profile.id === "door";
	switch (id) {
		case "gumi":
			return { type: "gumi", command: dual ? "L:w R:k" : "w" };
		case "ui":
			return { type: "gumi", ...(dual ? { left: "MV_BACK", right: "MV_FWD" } : { unit: "MV_BACK" }), mm: 20 };
		case "bigym":
			return { type: "jog", arm, mm: [0, 0, 20] };
		case "roboclock":
			return dual
				? { type: "gumi", left: "MV_DOWN", right: "MV_DOWN", mm: 20 }
				: { type: "jog", arm, mm: [0, 0, -20] };
		case "sky":
			return { type: "jog", mm: [0, 20, 0], arm };
		case "touch":
			if (robot.pads.length !== 2) throw new Error("No tactile pair");
			return { type: "jog", mm: [0, -20, 0], arm };
		case "via":
		case "arc":
			return {
				type: "waypoint",
				arm,
				xyz: robot.xyz.map((v, i) => (i === 0 ? v + (id === "via" ? 0.022 : -0.022) : v)),
			};
		case "nebius":
			return { type: "jog", mm: [0, 0, -20], arm };
		case "rpent":
			return { type: "jog", mm: [0, 0, 20], arm };
		case "rss":
			return { type: "jog", mm: [25, 0, 0], arm };
		case "yam":
		case "insp":
		case "strands": {
			if (id === "yam" && !frame.controls.joints) return { type: "jog", mm: [0, 15, 0], arm };
			if (!frame.controls.joints) {
				const xyz = robot.xyz.slice();
				xyz[0] += id === "insp" ? -0.015 : 0.015;
				return { type: "waypoint", arm, xyz, settle: true };
			}
			const radians = robot.q.slice();
			radians[0] += id === "insp" ? -0.11 : 0.11;
			return { type: "joints", radians, arm };
		}
		case "moss":
			return { type: "skill", name: "lift", mm: 30, arm };
		case "urai":
			return { type: "pixel", uv: door ? [0.3, 0.63] : [0.48, 0.6], lift: 100, arm };
		case "butler":
			return { type: "pixel", uv: door ? [0.31, 0.61] : [0.47, 0.65], lift: 85, arm };
		case "tidy":
			return { type: "pixel", uv: door ? [0.345, 0.615] : [0.55, 0.63], lift: frame.controls.grip ? 68 : 22, arm };
		default:
			throw new Error("Missing representative command");
	}
}

function hash(frame: Frame) {
	return createHash("sha256").update(frame.rgb).digest("hex").slice(0, 16);
}
// Free-space precision at the seeded reset. A changing render or a falling
// object is insufficient evidence of a commanded 5 mm translation.
async function jogs(p: Profile) {
	const room = await openWithPi(p, 2);
	try {
		let s = room.session.snapshot();
		for (const arm of Object.keys(s.frame.arms)) {
			for (const sign of [1, -1]) {
				for (let axis = 0; axis < 3; axis++) {
					const from = s.frame.arms[arm].xyz;
					const mm = [0, 0, 0];
					mm[axis] = sign * 5;
					const start = s.frame.step;
					s = await room.execute({ id: s.id, op: "action", version: s.version, action: { type: "jog", arm, mm } });
					const actual = s.frame.arms[arm].xyz.map((x, i) => (x - from[i]) * 1000);
					const error = Math.hypot(...actual.map((x, i) => x - mm[i]));
					const ok = Number.isFinite(error) && error <= 1 && s.frame.step > start;
					console.log(JSON.stringify({ task: p.id, arm, mm, actual, error, ok, from: start, to: s.frame.step }));
					if (!ok) process.exitCode = 1;
				}
			}
		}
	} finally {
		await room.dispose();
	}
}

// Check the O3 reader against the live service, independently of the O1 action path.
async function checkPoses(room: Awaited<ReturnType<typeof openWithPi>>) {
	const version = room.session.snapshot().version;
	const truth = (await room.session.poses()) as {
		frame: string;
		poses: Record<string, { pos: number[]; quat_xyzw: number[] }>;
	};
	const names = Object.keys(truth.poses);
	if (truth.frame !== "world" || !names.length) throw new Error("Missing world poses");
	for (const [name, { pos, quat_xyzw }] of Object.entries(truth.poses)) {
		if (
			pos.length !== 3 ||
			quat_xyzw.length !== 4 ||
			![...pos, ...quat_xyzw].every(Number.isFinite) ||
			Math.abs(Math.hypot(...quat_xyzw) - 1) > 0.0001
		)
			throw new Error(`Invalid pose for ${name}`);
	}
	const selected = (await room.session.poses([names[0]])) as typeof truth;
	if (
		Object.keys(selected.poses).length !== 1 ||
		!selected.poses[names[0]] ||
		room.session.snapshot().version !== version
	)
		throw new Error("Reading one pose must be read-only and return exactly one body");
}

async function exercise(p: Profile) {
	let room = await openWithPi(p, 2);
	try {
		await checkPoses(room);
		let s = room.session.snapshot();
		const arm = Object.keys(s.frame.arms)[0];
		for (const { id } of ordered) {
			if (!compatible(id, p.driver, p.id)) continue;
			// A native horizon can be shorter than a pass through all surfaces.
			if (s.frame.ended) {
				await room.dispose();
				room = await openWithPi(p, 2);
				s = room.session.snapshot();
			}
			const base = { task: p.id, gui: id, session: room.session.id, seed: s.seed };
			try {
				const html = panelPage(id, !!s.frame.arms.left);
				if (/<script\b[^>]*\ssrc\s*=/i.test(html)) throw new Error("Layouts must inline pinned dependencies");
				if (!html.includes("RAL.observe") && !html.includes("RAL.ready")) throw new Error("Unbound layout");
				const before = s.frame;
				const action = actionFor(id, p, before, arm);
				const next = await room.execute({
					op: "action",
					id: s.id,
					version: s.version,
					action,
					cloud: ["via", "arc"].includes(id),
				});
				s = next;
				const after = s.frame;
				const old = before.arms[arm],
					current = after.arms[arm];
				const mm = 1000 * Math.hypot(...old.xyz.map((x, i) => x - current.xyz[i]));
				const qDelta = Math.hypot(...old.q.map((x, i) => x - current.q[i]));
				const changed = hash(before) !== hash(after);
				const ok = changed && after.step > before.step && Number.isFinite(mm) && (mm > 0.1 || qDelta > 0.001);
				console.log(
					JSON.stringify({
						...base,
						ok,
						action,
						from: before.step,
						to: after.step,
						mm,
						qDelta,
						first: hash(before),
						last: hash(after),
						success: after.success,
					}),
				);
				if (!ok) process.exitCode = 1;
			} catch (error) {
				console.log(JSON.stringify({ ...base, ok: false, error: String(error) }));
				process.exitCode = 1;
				s = await room.execute({ id: s.id, op: "observe" });
			}
		}
	} finally {
		await room.dispose();
	}
}
for (const profile of profiles) {
	try {
		if (checkJogs) await jogs(profile);
		else await exercise(profile);
	} catch (error) {
		console.error(profile.id, String(error));
		process.exitCode = 1;
	}
}
if (!args.length) console.error("Checked", profiles.length, "profiles and", panels.length, "panels.");
