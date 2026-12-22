import assert from "node:assert/strict";
import { request } from "node:http";
import { test } from "node:test";
import { Script } from "node:vm";
import {
	entries,
	examples,
	families,
	gallery,
	goals,
	reviewData,
	shell,
} from "../src/capabilities/manipulation/gallery.ts";
import { compatible, panelPath, panels } from "../src/capabilities/manipulation/originals.ts";
import {
	practiceFrame,
	practicePage,
	practicePanels,
	practiceReady,
	practiceRoute,
	practiceTasks,
} from "../src/capabilities/manipulation/robopanda.ts";
import { catalogResponse, listen } from "../src/capabilities/manipulation/server.ts";
import { catalog, type Frame, translate, vocabulary } from "../src/capabilities/manipulation/session.ts";
import { checkPose, parseTrace } from "../src/capabilities/manipulation/trace.ts";
import { NON_MOTION } from "../src/planner/closed-loop.ts";

function observation(dual = false): Frame {
	const arm = { xyz: [0, 0, 0], q: [0, 0], opening: 0, pads: [] };
	return {
		arms: dual ? { left: arm, right: arm } : { arm },
		controls: { grip: true, rotation: false, joints: false },
		rgb: "",
		images: {},
		objects: {},
		step: 0,
		reward: null,
		ended: false,
		success: null,
	};
}

test("pi links open only compatible interfaces and preserve the exact task", () => {
	for (const task of catalogResponse().profiles) {
		for (const gui of [...panels.map((p) => p.id), "missing", "gumi&seed=8"]) {
			if (task.panels.includes(gui)) {
				const url = new URL(panelPath(task, gui), "http://127.0.0.1");
				assert.deepEqual(Object.fromEntries(url.searchParams), { profile: task.id, gui });
			} else {
				assert.throws(() => panelPath(task, gui), /unavailable/);
			}
		}
	}
});

test("every advertised combination has a unique GUI and task", () => {
	const { profiles } = catalogResponse();
	assert.equal(new Set(catalog.map((p) => p.id)).size, profiles.length);
	assert.equal(new Set(panels.map((p) => p.id)).size, panels.length);
	for (const panel of panels) {
		assert.ok(panel.repo);
		assert.ok(profiles.some((profile) => profile.panels.includes(panel.id)));
	}
	for (const profile of profiles) {
		assert.deepEqual(
			profile.panels,
			panels.map((p) => p.id),
		);
		assert.equal(profile.nativeJoints, ["act", "so101", "guided", "duo"].includes(profile.driver));
	}
	assert.equal(compatible("touch", "panda", "missing"), false);
	assert.equal(compatible("touch", "bullet", "bullet"), true);
	assert.equal(compatible("touch", "so101", "so-place"), true);
	assert.equal(compatible("touch", "panda", "panda"), true);
});

test("single, concurrent and locked commands share the GUMI grammar", () => {
	const frame = observation();
	assert.deepEqual(translate({ type: "gumi", command: "w*2", mm: 18 }, frame), {
		type: "units",
		steps: [{ arm: "MV_FWD" }, { arm: "MV_FWD" }],
		mm: 18,
		degrees: undefined,
	});
	const dual = observation(true);
	assert.deepEqual(translate({ type: "gumi", command: "L:w R:MV_DOWN" }, dual).steps, [
		{ left: "MV_FWD", right: "MV_DOWN" },
	]);
	assert.throws(() => translate({ type: "units", steps: [] }, frame));
	assert.throws(() => translate({ type: "gumi", command: "L:w R:MV_DOWN" }, frame));
	assert.throws(() => translate({ type: "gumi", command: "w" }, dual));
	assert.throws(() => translate({ type: "gumi", unit: "ROTATE_CW" }, frame));
	assert.ok(vocabulary(frame).includes("GRASP"));
	frame.controls.grip = false;
	assert.throws(() => translate({ type: "gumi", unit: "GRASP" }, frame));
	frame.controls.rotation = true;
	assert.ok(vocabulary(frame).includes("ROTATE_CW"));
	const command = { type: "pixel", uv: [0.3, 0.4], lift: 50 };
	assert.equal(translate(command, frame), command);
});

test("the simulator only accepts control from its own loopback origin", async (t) => {
	let opens = 0;
	const app = await listen(0, {
		mode: "manual",
		async open() {
			opens++;
			throw new Error("Unexpected launch");
		},
	});
	t.after(() => app.stop());
	const list = await fetch(`${app.url}/catalog`);
	assert.equal(list.status, 200);
	assert.equal(list.headers.get("Access-Control-Allow-Origin"), null);
	assert.equal((await list.json()).app, "RoboAgentLab");
	const post = (origin: string, body: string, custom = "sim") =>
		fetch(`${app.url}/control`, {
			method: "POST",
			headers: { origin, "X-RAL": custom, "content-type": "application/json" },
			body,
		});
	assert.equal((await post("https://example.org", "{}")).status, 403);
	assert.equal((await post("null", "{}")).status, 403);
	assert.equal((await post(app.url, "{}", "")).status, 403);
	assert.equal((await post(app.url, "[]")).status, 400);
	assert.equal((await post(app.url, "{")).status, 400);
	assert.equal((await post(app.url, JSON.stringify({ op: "start", profile: "../../../test" }))).status, 400);
	assert.equal((await post(app.url, JSON.stringify({ op: "current" }))).status, 400);
	assert.equal((await fetch(`${app.url}/panel?id=../test`)).status, 400);
	assert.equal((await fetch(`${app.url}/system`)).status, 404);
	for (const path of [
		"scenes/panda/missing.webp",
		"scenes/push/rp-xyz.webp",
		"scenes/panda/../secrets.txt",
		"scenes/panda/gumi.webp.js",
		"scenes/panda%2F../gumi.webp",
	]) {
		assert.equal((await fetch(`${app.url}/${path}`)).status, 404);
	}
	assert.equal((await fetch(`${app.url}/example?name=../gallery`)).status, 404);
	const coverage = new Set<string>();
	const ticks: Record<string, number> = {
		dual: 30,
		transfer: 338,
		lift: 81,
		"hil-pick": 44,
		sawyer: 251,
		one: 105,
		two: 113,
		"panda-goal": 32,
		"urai-pass": 33,
		picked: 27,
		stack: 145,
		sliders: 31,
		queue: 20,
		twopads: 71,
		boxes: 83,
		robipick: 30,
		degrees: 24,
	};
	for (const example of examples) {
		const sample = await fetch(`${app.url}/example?name=${example.id}`);
		assert.equal(sample.status, 200);
		const { profile, seed, steps } = parseTrace(await sample.json());
		assert.equal(seed, example.seed);
		assert.equal(profile.id, example.profile);
		assert.equal(steps.at(-1)?.to, ticks[example.id]);
		assert.deepEqual([...new Set(steps.map((op) => op.gui))], example.guis);
		for (const surface of example.guis) coverage.add(surface);
		assert.equal(
			steps.at(-1)?.success,
			[
				"transfer",
				"lift",
				"hil-pick",
				"sawyer",
				"one",
				"two",
				"panda-goal",
				"urai-pass",
				"stack",
				"robipick",
			].includes(example.id),
		);
		assert.equal(
			steps.at(-1)?.ended,
			["hil-pick", "sawyer", "one", "two", "panda-goal", "urai-pass", "robipick"].includes(example.id),
		);
	}
	assert.deepEqual(coverage, new Set(panels.map((p) => p.id)));
	assert.equal(opens, 0);
});

test("a same-task comparison exercises each supported interface from the same episode", async (t) => {
	const app = await listen(0, {
		mode: "manual",
		async open() {
			throw new Error("Reading saved operator inputs must not launch a simulation");
		},
	});
	t.after(() => app.stop());
	for (const task of catalogResponse().profiles) {
		assert.equal(task.comparison, `compare-${task.id}`);
		const result = await fetch(`${app.url}/example?name=${task.comparison}`);
		assert.equal(result.status, 200);
		const trace: { operations: { gesture: string }[] } = await result.json();
		const { profile, seed, steps } = parseTrace(trace);
		assert.ok(trace.operations.every((op) => typeof op.gesture === "string" && op.gesture.trim().length > 0));
		assert.equal(seed, 2);
		assert.equal(profile.id, task.id);
		assert.equal(steps.length, task.panels.length);
		assert.deepEqual(new Set(steps.map((step) => step.gui)), new Set(task.panels));
		assert.ok(steps.every((step) => step.to > step.from));
		assert.ok(steps.slice(0, -1).every((step) => !step.ended));
	}
	for (const name of ["compare-missing", "compare-../stack", "compare-", "compare-panda.json"]) {
		assert.equal((await fetch(`${app.url}/example?name=${encodeURIComponent(name)}`)).status, 404);
	}
});

test("the two review views use all real layouts and valid default tasks", () => {
	const data = catalogResponse();
	assert.deepEqual(
		entries.map((entry) => entry.id),
		data.panels.map((panel) => panel.id),
	);
	assert.deepEqual(
		entries,
		families.flatMap((family) => entries.filter((entry) => entry.family === family.id)),
	);
	for (const item of entries) {
		assert.ok(families.some((f) => f.id === item.family));
		assert.ok(data.profiles.find((p) => p.id === item.preview)?.panels.includes(item.id));
		assert.ok(item.ui.includes(item.commit));
		assert.ok(item.terms.includes(item.commit));
	}
	const markup = gallery(data, true);
	const { profiles, methods } = reviewData(data);
	assert.equal(markup.match(/data:image\/webp;base64,/g)?.length, methods.length);
	assert.equal(new Set(profiles.map((p) => p.id)).size, profiles.length);
	for (const item of methods) {
		assert.ok(profiles.find((p) => p.id === item.preview)?.panels.includes(item.id));
		assert.ok(item.ui.includes(item.commit));
	}
	assert.ok(!markup.includes("/*RAL_DATA*/"));
	assert.ok(markup.includes('id="picker"'));
	assert.deepEqual(new Set(Object.keys(goals)), new Set(catalog.map((p) => p.id)));
	for (const p of data.profiles) assert.ok(p.goal.trim(), p.id);
	const consolePage = shell("page");
	assert.ok(consolePage.includes('id="brief"'));
	for (const page of [
		markup,
		consolePage,
		practicePage(shell("practice"), new URLSearchParams("profile=rp-stack&gui=rp-xyz")),
	]) {
		assert.doesNotMatch(page, /<!--RAL_|\/\*RAL_/);
		for (const script of page.matchAll(/<script>([\s\S]*?)<\/script>/g)) {
			assert.doesNotThrow(() => new Script(script[1]));
		}
	}
});

test("each supported task and panel generates its own Skydive prompt from visible state", () => {
	const { profiles } = catalogResponse();
	const markup = shell("page");
	assert.doesNotMatch(markup, /\.busy\s+\.brand/);
	for (const html of [markup, shell("practice")]) {
		assert.match(html, /<a [^>]*href="\/gallery"/);
		const header = html.match(/<header>([\s\S]*?)<\/header>/)?.[1];
		assert.ok(header);
		for (const id of ["quickPrompt", "briefButton"]) {
			assert.ok(header.includes(`id="${id}"`));
			assert.equal(html.match(new RegExp(`id="${id}"`, "g"))?.length, 1);
		}
	}
	const code = markup.match(/<script>\s*(function controlGuide[\s\S]*?)<\/script>/)?.[1];
	assert.ok(code);
	type Prompt = (
		task: (typeof profiles)[number] | (typeof practiceTasks)[number],
		gui: { id: string; name: string },
		frame?: Frame,
		side?: string,
		goal?: string,
		guide?: boolean,
	) => string;
	const prompt: Prompt = new Script(`${code}\ncomposeBrief`).runInNewContext();
	const texts = new Set<string>();
	for (const task of [...profiles, ...practiceTasks]) {
		const practice = task.driver === "robopanda";
		const dual = ["act", "guided", "duo"].includes(task.driver);
		const frame = practice ? undefined : observation(dual);
		if (frame) {
			frame.controls.grip = !["push", "slide"].includes(task.id);
			frame.controls.joints = dual || task.driver === "so101";
		}
		for (const id of task.panels) {
			const gui = [...panels, ...practicePanels].find((p) => p.id === id);
			assert.ok(gui);
			const text = prompt(task, gui, frame, dual ? "left" : "arm");
			for (const info of [
				task.task,
				task.work,
				task.robot,
				gui.name,
				"goal" in task ? task.goal : task.label,
				"操作说明",
			]) {
				assert.ok(text.includes(info), `${task.id} ${gui.id} ${info}`);
			}
			assert.doesNotMatch(text, /undefined|NaN|按面板可用控件操作/);
			assert.ok(!texts.has(text), `${task.id} ${gui.id}`);
			texts.add(text);
			if (frame && !frame.controls.grip) assert.match(text, /夹爪已锁定/);
			if (id === "gumi" && dual) assert.match(text, /上排中间.*左腕和右腕.*COMMIT/);
			if (frame && ["insp", "strands"].includes(id)) {
				assert.match(text, frame.controls.joints ? /关节目标用弧度/ : /绝对位置，单位为毫米/);
			}
			if (frame && !dual && ["bigym", "roboclock"].includes(id)) assert.match(text, /单臂模式/);
			if (practice) assert.match(text, /结束并验收/);
		}
	}
	const task = profiles.find((p) => p.id === "panda");
	const gui = panels.find((p) => p.id === "gumi");
	assert.ok(task && gui);
	const frame = observation();
	frame.arms.arm.opening = 1;
	frame.step = 50;
	frame.budget = { adaptive: true, native: 50, limit: 500, extra: 0, successWithinLimit: false };
	frame.objects = { private_target: [9.111, 0, 0] };
	const live = prompt(task, gui, frame, "arm");
	assert.match(live, /STEP 50，夹爪开度 100.0%.*当前姿态.*自动续步/);
	assert.doesNotMatch(live, /private_target|9\.111/);
	const edited = prompt(task, gui, frame, "arm", "观察桌面。", false);
	assert.ok(edited.includes("观察桌面。") && !edited.includes(task.goal));
	assert.doesNotMatch(edited, /操作说明|GRIPPER/);
	frame.step = 70;
	frame.budget.extra = 20;
	frame.ended = frame.success = true;
	const done = prompt(task, gui, frame, "arm");
	assert.match(done, /练习成功/);
	assert.doesNotMatch(done, /原生判定成功|从当前姿态/);
	assert.match(prompt(task, gui, observation(), "arm"), /STEP 0，夹爪开度 0\.0%/);
	const puzzle = profiles.find((p) => p.id === "og-puzzle");
	const scene = profiles.find((p) => p.id === "og-scene");
	const cube = profiles.find((p) => p.id === "og-double");
	assert.ok(puzzle && scene && cube);
	const trial = observation();
	trial.assignment = {
		kind: "puzzle",
		pattern: [
			[1, 1, 0],
			[1, 0, 1],
			[0, 1, 1],
		],
	};
	assert.match(prompt(puzzle, gui, trial, "arm"), /蓝蓝红 \/ 蓝红蓝 \/ 红蓝蓝/);
	assert.doesNotMatch(prompt(puzzle, gui, trial, "arm", "只观察。"), /蓝蓝红/);
	trial.assignment = { kind: "scene", inDrawer: true, drawerOpen: false, windowOpen: false, unlocked: [true, false] };
	assert.match(prompt(scene, gui, trial, "arm"), /放入抽屉.*抽屉关闭.*白色.*窗户关闭.*红色/);
	trial.assignment = { kind: "cube", stack: true, swap: false };
	assert.match(prompt(cube, gui, trial, "arm"), /叠起来/);
	trial.assignment = { kind: "cube", stack: false, swap: true };
	assert.match(prompt(cube, gui, trial, "arm"), /互换两个方块/);
});

test("robo-panda practice pairs resolve to native controls only and never join pi sessions", () => {
	const ordinary = catalogResponse();
	const attached = reviewData({ ...ordinary, mode: "attached" });
	assert.deepEqual(attached.methods, entries);
	assert.deepEqual(attached.profiles, ordinary.profiles);
	const manual = reviewData(ordinary);
	assert.equal(manual.profiles.length, ordinary.profiles.length + (practiceReady() ? 48 : 0));
	assert.equal(manual.methods.length, panels.length + (practiceReady() ? 2 : 0));
	assert.equal(practiceTasks.length, 48);
	assert.equal(practicePanels.length, 2);
	for (const task of practiceTasks) {
		assert.equal(task.panels.length, 2);
		for (const gui of task.panels) {
			const q = new URLSearchParams({ gui, profile: task.id });
			const resolved = practiceRoute(q);
			assert.equal(resolved.task, task);
			assert.equal(resolved.panel.id, gui);
			const page = practicePage(shell("practice"), q);
			assert.ok(page.includes(`task=${task.task}&start=1&panel=${gui === "rp-xyz" ? "xyz" : "drag"}"`));
		}
	}
	for (const bad of ["profile=aloha&gui=rp-xyz", "profile=rp-tubes&gui=gumi", "profile=rp-other&gui=rp-xyz"]) {
		assert.throws(() => practiceRoute(new URLSearchParams(bad)));
	}
	const valid = new URLSearchParams("task=tubes&lang=zh&panel=xyz&practice=1&start=1");
	for (const [field, value] of Object.entries({
		task: "../tubes",
		panel: "gumi",
		practice: "0",
		start: "0",
		extra: "x",
	})) {
		const bad = new URLSearchParams(valid);
		bad.set(field, value);
		assert.throws(() => practiceFrame(bad), /robo-panda/);
	}
});

test("a practice URL serves only the pinned simulator in an isolated frame", async (t) => {
	const app = await listen(0, {
		mode: "manual",
		async open() {
			throw new Error("The practice simulator must not start a bridge");
		},
	});
	t.after(() => app.stop());
	const request = (path: string) => fetch(app.url + path);
	assert.equal((await request("/?profile=rp-tubes&gui=gumi")).status, 400);
	assert.equal((await request("/practice/sim.html?practice=0")).status, 400);
	assert.equal((await request("/scenes/rp-tubes/gumi.webp")).status, 404);
	if (!practiceReady()) return;
	const page = await request("/?profile=rp-tubes&gui=rp-drag&trial=1");
	assert.equal(page.status, 200);
	assert.match(await page.text(), /sandbox="allow-scripts allow-downloads"/);
	const frame = await request("/practice/sim.html?lang=zh&practice=1&task=tubes&start=1&panel=drag");
	assert.equal(frame.status, 200);
	const policy = frame.headers.get("content-security-policy") ?? "";
	assert.match(policy, /connect-src 'none'/);
	assert.doesNotMatch(policy, /allow-same-origin/);
	assert.match(await frame.text(), /type:'practice'/);
});

test("the replayer only accepts a continuous trace with matching state", () => {
	const profile = catalog.find((p) => p.id === "panda");
	assert.ok(profile);
	const { arms } = observation();
	const first = {
		gui: "gumi",
		profile: profile.id,
		task: profile.task,
		seed: 2,
		from: 0,
		to: 3,
		version: 1,
		before: arms,
		after: arms,
		objects: {},
		reward: null,
		success: null,
		action: { type: "gumi", command: "w" },
	};
	const data = { profile, seed: 2, operations: [first, { ...first, gui: "moss", from: 3, to: 5, version: 2 }] };
	assert.equal(parseTrace(data).steps.length, 2);
	assert.equal(parseTrace(data).interactive, false);
	assert.equal(parseTrace({ ...data, budget: "native" }).interactive, false);
	assert.equal(parseTrace({ ...data, budget: "adaptive" }).interactive, true);
	assert.throws(() => parseTrace({ ...data, budget: "unlimited" }), /Invalid step budget/);
	const ik = { ...first, gui: "yam", action: { type: "jog", arm: "arm", mm: [5, 0, 0] } };
	assert.equal(parseTrace({ ...data, operations: [ik] }).steps[0]?.gui, "yam");
	const xyz = { ...first, gui: "insp", action: { type: "waypoint", arm: "arm", xyz: [0, 0, 0.3], settle: true } };
	assert.equal(parseTrace({ ...data, operations: [xyz] }).steps[0]?.gui, "insp");
	for (const patch of [
		{ version: 2 },
		{ from: 1 },
		{ profile: "aloha" },
		{ gui: "insp", action: { type: "joints", arm: "arm", radians: [0, 0] } },
		{ gui: "yam", action: { type: "joints", arm: "arm", radians: [0, 0] } },
		{ gui: "other" },
		{ seed: 0 },
		{ success: "done" },
		{ ended: "true" },
		{ reward: "1" },
		{ after: { arm: { xyz: [0, 0, 0] } } },
	]) {
		assert.throws(() => parseTrace({ ...data, operations: [{ ...first, ...patch }] }));
	}
	assert.throws(() => parseTrace({ ...data, operations: [...data.operations].reverse() }));
	checkPose(arms, arms);
	assert.throws(() => checkPose({ arm: { ...arms.arm, xyz: [0.005, 0, 0] } }, arms));
	assert.throws(() => checkPose({ arm: { ...arms.arm, q: [0, NaN] } }, arms));
});

test("the simulator refuses a request that names another host", async (t) => {
	const app = await listen(0, {
		mode: "manual",
		async open() {
			throw new Error("Unexpected launch");
		},
	});
	t.after(() => app.stop());
	const { port } = new URL(app.url);
	const status = (host: string) =>
		new Promise<number>((resolve, reject) => {
			const req = request({ host: "127.0.0.1", port, path: "/catalog", headers: { Host: host } }, (res) => {
				res.resume();
				resolve(res.statusCode ?? 0);
			});
			req.on("error", reject);
			req.end();
		});
	assert.equal(await status(`127.0.0.1:${port}`), 200);
	assert.equal(await status(`example.com:${port}`), 403);
	assert.equal(await status(`localhost:${port}`), 403);
});

test("reading the scene is not a motion", () => {
	assert.ok(NON_MOTION.has("gui_observe"));
	assert.ok(!NON_MOTION.has("gui_action"));
});
