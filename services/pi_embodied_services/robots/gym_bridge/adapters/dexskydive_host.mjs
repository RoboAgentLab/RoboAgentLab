// Copyright 2026 The pi-embodied Authors. Licensed under the Apache License, Version 2.0.
//
// DexSkydive's pen spinning behind a pipe, for adapters/dexskydive.py: it loads the modules of a clone's `wuji-pen/`
// (nothing of them is copied) and answers one JSON object per line on stdin with one on stdout.
//
//   {"op": "reset", "seed": 0}                         a new session, the hand holding the pen still
//   {"op": "window", "press": "Spin faster" | null,    press a button (its sentence), then run up to `ticks` control
//    "ticks": 50, "until_deg": 360}                    ticks; stops at the tick the pen drops or has turned that far
//
// A tick is the clone's own: the loop of `executor_core.mjs` (`run`), with its lookahead and its watchdog, over the
// curve model's library. A press goes the way of the page's buttons (`web/app.mjs`): the sentence through the text
// model to the new parameters, and from them to a plan.
import { writeSync } from "node:fs";
import { join, resolve } from "node:path";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";

// The pipe carries replies only: whatever a module of the clone prints goes to stderr.
console.log = console.info = console.debug = console.error;
const reply = (o) => {
	const bytes = Buffer.from(`${JSON.stringify(o)}\n`);
	for (let at = 0; at < bytes.length; ) {
		try {
			at += writeSync(1, bytes, at);
		} catch (e) {
			if (e.code !== "EAGAIN") throw e;
		}
	}
};

const root = resolve(process.argv[2]);
const from = async (file, ...names) => {
	const module = await import(pathToFileURL(join(root, file)).href);
	for (const name of names)
		if (typeof module[name] !== "function") throw new Error(`the clone's ${file} exports no function ${name}`);
	return module;
};

const GROUP = "02_continuous_single_axis"; // what the page starts in, and what its "Spin pen" asks for
const INIT = () => ({ motion: GROUP, hold: true, speed: 1, once: false, posture: { grip: 0, thumb: 0, index: 0 } });
/** `web/app.mjs`: parameters to a plan. */
const toPlan = (p) => {
	if (p.hold) return [{ hold: true, motion: p.motion, speed: p.speed, posture: p.posture }];
	const seg = { motion: p.motion, speed: p.speed, once: !!p.once, posture: p.posture };
	if (p.turns) seg.turns = p.turns;
	if (p.seconds) seg.seconds = p.seconds;
	return p.turns || p.seconds || p.once ? [seg, { hold: true, speed: p.speed }] : [seg];
};
/** `web/app.mjs`: what the next press starts from. */
const strip = ({ motion, hold, speed, once, posture }) => ({ motion, hold, speed, once, posture: { ...posture } });

const { createSim } = await from("sim.mjs", "createSim");
const { CONTROL_DT } = await from("sim_core.mjs");
const { loadFieldLibrary } = await from("field_lib.mjs", "loadFieldLibrary");
const { createController } = await from("controller.mjs", "createController");
const { createExecutorCore } = await from("executor_core.mjs", "createExecutorCore");
const { load } = await from("nn.mjs", "load");
const { predict } = await from("textmodel.mjs", "predict");
const { readFileSync } = await import("node:fs");

const text = load(JSON.parse(readFileSync(join(root, "models/text_params.json"), "utf8")));
const sim = await createSim();
const lib = loadFieldLibrary();
const core = createExecutorCore({ sim, lib, ctl: createController(sim) });
const clips = lib[GROUP].map((c) => c.id);

let session = null;
let params = INIT();
let k = 0;
let target = [];

function state(ticks) {
	const g = session.gen.state;
	return {
		ticks,
		time_s: k * CONTROL_DT,
		joint_angle: Array.from(sim.hand()),
		joint_target: Array.from(target),
		pen: Array.from(sim.penLocal()),
		spin_deg: session.ctl.state.spin,
		stopped: !!g.hold,
		stopping: !g.hold && !!params.hold,
		speed: g.speed,
		posture: Array.from(g.posture),
		rescues: session.rescues.filter((r) => r.action !== "none").length,
		lost: session.lostAt !== null,
		clip: g.ref.id,
		qpos: Array.from(sim.d.qpos),
	};
}

function reset({ seed }) {
	session = core.createSession({ startClip: clips[seed % clips.length] });
	params = INIT();
	k = 0;
	target = sim.hand();
	session.deliver([{ hold: true }], null, 0);
	return state(0);
}

function window({ press, ticks, until_deg }) {
	if (!session) throw new Error("window before reset");
	if (press !== null) {
		const next = predict(text, press, params).params;
		params = strip(next);
		session.deliver(toPlan(next), press, k * CONTROL_DT);
	}
	let run = 0;
	while (run < ticks && session.lostAt === null && Math.abs(session.ctl.state.spin) < until_deg) {
		const t = k * CONTROL_DT;
		session.pre(t);
		target = session.post(k, t).q;
		k++;
		run++;
	}
	return state(run);
}

reply({ ready: true, control_dt: CONTROL_DT, clips });
for await (const line of createInterface({ input: process.stdin })) {
	const { op, ...rest } = JSON.parse(line);
	try {
		if (op !== "reset" && op !== "window") throw new Error(`unknown op ${op}`);
		reply(op === "reset" ? reset(rest) : window(rest));
	} catch (e) {
		reply({ error: String(e?.stack ?? e) });
	}
}
