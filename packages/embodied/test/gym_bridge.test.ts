import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { chmodSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { delimiter, join, relative } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";
import { buildReport } from "../src/infra/eval-report.ts";
import { checkDeclared, ENV_DECLARED, loadRegistry } from "../src/infra/modules/index.ts";
import gymBridge, {
	BACKENDS,
	cellTag,
	EMBODIMENTS,
	LIMITS_MODES,
	parseKwargs,
	safeName,
	TOOLS,
} from "../src/robots/gym_bridge/index.ts";
import { codeApiReply } from "./helpers/code-api.ts";
import { type Call, checkSimExplore, fakeEnv, rgb, stubPi } from "./sim-stub.ts";

const SCRIPTS = fileURLToPath(new URL("../src/scripts/", import.meta.url));

const META = {
	task: "CartPole-v1",
	seed: 0,
	instruction: "balance the pole",
	action_space: { type: "discrete", n: 2, start: 0, size: 1 },
	action_doc: "one integer from 0 to 1 (Discrete 2)",
	cameras: ["render", "wrist"],
	state_keys: ["obs"],
	max_steps: null,
	env_max_steps: 500,
	success_rule: "auto",
	success_doc: "the episode's return (its total reward) reaching 475 when the episode ends: keep acting until it ends",
	reward_threshold: 475,
	embodiment: "arm",
	kwargs: {},
	imports: [],
	gym: "gymnasium 1.2.0",
};

/** A module the registry still marks planned, of a class an environment may declare (declared, it must be refused). */
const PLANNED = loadRegistry().find((m) => m.state === "planned" && /^(env|obs|exec)\//.test(m.id))?.id as string;

/** A limits file in a temporary directory, and its SHA-256 (what the env server reports of the file it read). */
function limitsFile(t: { after: (fn: () => void) => void }, text = "action_low: -1\naction_high: 1\n") {
	const dir = mkdtempSync(join(tmpdir(), "gym-bridge-limits-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const file = join(dir, "limits.yaml");
	writeFileSync(file, text);
	return { dir, file, sha256: createHash("sha256").update(text).digest("hex") };
}

/**
 * A fake gym bridge env server running CartPole-v1 at seed 0: each step adds a reward of 1; with `solveAt` the episode
 * succeeds at that step, with `endAt` it is truncated there. With `limits` (the server's counts, which the test reads)
 * it holds the first element of every action of a step or a chunk to [-1, 1] as --limits does in that mode: refused
 * with nothing of the call stepping, or stepped clamped and named in the reply. `hold` keeps env.step's reply back
 * until it settles (a call interrupted mid-flight).
 */
async function fakeBridge(
	o: {
		meta?: Record<string, unknown>;
		solveAt?: number;
		endAt?: number;
		limits?: { mode: string; clamped: number; refused: number };
		hold?: Promise<void>;
	} = {},
) {
	let steps = 0;
	const limit = (actions: number[][], chunk: boolean) => {
		const applied: { index: number; action: number[]; reason: string }[] = [];
		for (const [i, x] of actions.entries()) {
			const a = Number(x[0]);
			if (!o.limits || Math.abs(a) <= 1) continue;
			if (o.limits.mode === "refuse") {
				o.limits.refused++;
				const why = `action[0] = ${a} is outside the limits' [-1, 1] (--limits)`;
				throw new Error(chunk ? `actions[${i}]: ${why}; nothing stepped` : why);
			}
			o.limits.clamped++;
			applied.push({
				index: i,
				action: [Math.sign(a), ...x.slice(1)],
				reason: `clamped: action[0] = ${a} to ${Math.sign(a)} (the limits' [-1, 1])`,
			});
		}
		return applied.length ? { limits_applied: applied } : {};
	};
	const packet = () => ({
		state: { obs: [0.012345678, -0.5, 0, 1] },
		reward: steps ? 1 : null,
		return: steps,
		env_steps: steps,
		success: o.solveAt !== undefined && steps >= o.solveAt,
		success_known: true,
		terminated: false,
		truncated: o.endAt !== undefined && steps >= o.endAt,
		ended: o.endAt !== undefined && steps >= o.endAt ? "truncated" : null,
		info: { distance: 0.25 },
		...(o.limits ? { limits: { ...o.limits } } : {}),
		images: { render: rgb(4, 6), wrist: rgb(2, 2) },
	});
	return fakeEnv(async (c: Call) => {
		if (c.method === "env.get_env_meta") return { ...META, ...o.meta };
		if (c.method === "code.api") return codeApiReply("gym_bridge", c.kwargs.tier as string | undefined);
		if (c.method === "env.reset") {
			steps = 0;
			return [packet(), { seed: 0 }];
		}
		if (c.method === "env.step") {
			await o.hold;
			const applied = limit([c.kwargs.action as number[]], false);
			steps++;
			return [{ ...packet(), ...applied }, 1, false, false, {}];
		}
		if (c.method === "env.state") {
			const { images: _images, ...state } = packet();
			return state;
		}
		if (c.method === "env.chunk_step") {
			const applied = limit(c.kwargs.actions as number[][], true);
			const n = c.kwargs.actions.length;
			steps += n;
			return [
				{ ...packet(), ...applied },
				Array(n).fill(1),
				false,
				false,
				{ executed: n, info: {}, stopped: "success" },
			];
		}
		if (c.method === "code.run")
			return {
				status: "ran",
				steps: 3,
				success: true,
				result: null,
				calls: [],
				frames: [rgb(4, 6)],
				obs: { ...packet(), env_steps: 3, success: true },
			};
		return undefined;
	});
}

test("the flags: the environment, its arguments, its success rule and embodiment", () => {
	const s = stubPi();
	gymBridge(s.pi);
	for (const name of [
		"task",
		"seed",
		"gym-import",
		"gym-kwargs",
		"gym-success",
		"gym-max-steps",
		"gym-instruction",
		"gym-embodiment",
		"gym-render",
		"gym-backend",
		"gym-limits",
		"gym-limits-mode",
		"env-url",
	])
		assert.ok(name in s.flags, name);
	assert.equal(s.flags.task, "CartPole-v1");
	assert.equal(s.flags["gym-success"], "auto");
	assert.equal(s.flags["gym-backend"], "gym");
	// No limits unless a file names them; an action outside them is refused unless --gym-limits-mode clamp.
	assert.equal(s.flags["gym-limits"], "");
	assert.equal(s.flags["gym-limits-mode"], "refuse");
	assert.deepEqual(LIMITS_MODES, ["refuse", "clamp"]);
	assert.deepEqual(BACKENDS, ["gym", "isaaclab"]);
	assert.ok(EMBODIMENTS.includes("quadruped"));
	assert.equal(safeName("my_pkg.envs:make_env"), "my_pkg.envs_make_env");
	assert.equal(safeName("ALE/Pong-v5"), "ALE_Pong-v5");
	// The memory cell of a callable is named as eval.sh names its directory.
	assert.equal(cellTag("my_pkg.envs:make_env", "2"), "gym_my_pkg.envs_make_env_s2");
	assert.deepEqual(parseKwargs(' {"level": 2} '), { level: 2 });
	assert.deepEqual(parseKwargs(""), {});
	assert.throws(() => parseKwargs("[1]"), /must be a JSON object/);
	assert.throws(() => parseKwargs("{"), /is not JSON/);
});

test("step and chunk_step run the env server's methods; the observation, its images and the result", async (t) => {
	const env = await fakeBridge({ solveAt: 3 });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url });
	gymBridge(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	assert.deepEqual(
		TOOLS.filter((n) => !s.active().includes(n)),
		[],
	);
	const prompt = (await s.emit("before_agent_start", { systemPrompt: "base" })).systemPrompt as string;
	assert.match(prompt, /Task: balance the pole/);
	assert.match(
		prompt,
		/Environment: CartPole-v1\. .* Success: the episode's return \(its total reward\) reaching 475 when the episode ends: keep acting until it ends\. The task/,
	);
	assert.match(prompt, /An action is one integer from 0 to 1 \(Discrete 2\)/);
	assert.match(prompt, /\(at most 500 steps\)/);
	assert.match(prompt, /\(render, wrist\)/);
	assert.doesNotMatch(prompt, /\{\{\w+\}\}/);
	await s.emit("agent_start");

	const v = await s.run("view_env_state", {});
	assert.equal(v.details.step, 0);
	assert.deepEqual(v.details.images, ["render 6x4", "wrist 2x2"]);
	assert.deepEqual(
		v.content.map((c: { type: string }) => c.type),
		["text", "image", "image"],
	);
	// The planner's text rounds the numbers; nothing of the images is in it.
	assert.deepEqual(JSON.parse(v.content[0].text).observation.state.obs, [0.012346, -0.5, 0, 1]);
	assert.equal(JSON.parse(v.content[0].text).observation.images, undefined);

	const r = await s.run("step", { action: [1] });
	assert.deepEqual(env.calls.find((c) => c.method === "env.step")!.kwargs, { action: [1] });
	assert.equal(r.details.result.reward, 1);
	assert.equal(r.details.step, 1);
	assert.deepEqual(r.details.episode, { terminated: false, truncated: false, ended: null });
	// An argument the manifest does not declare never reaches the server.
	await assert.rejects(s.run("step", { action: [1], render: true }), /render/);
	assert.equal(env.calls.filter((c) => c.method === "env.step").length, 1);
	// All frames of a chunk are a program's option only.
	await assert.rejects(s.run("chunk_step", { actions: [[0]], return_all_frames: true }), /return_all_frames/);
	assert.equal(env.calls.filter((c) => c.method === "env.chunk_step").length, 0);

	const c = await s.run("chunk_step", { actions: [[0], [1]] });
	assert.deepEqual(env.calls.find((x) => x.method === "env.chunk_step")!.kwargs, { actions: [[0], [1]] });
	assert.equal(c.details.result.executed, 2);
	assert.equal(c.details.result.stopped, "success");
	assert.equal(c.details.success, true);
	assert.equal(c.details.terminated, true, "exploration's success signal is the environment's success");

	// Solved: both refuse and nothing reaches the server.
	const again = await s.run("step", { action: [0] });
	assert.match(again.details.result.error, /already solved/);
	assert.equal(env.calls.filter((x) => x.method === "env.step").length, 1);
	await s.run("finish", { status: "success", summary: "balanced" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(result.robot, "gym_bridge");
	assert.equal(result.task, "CartPole-v1");
	assert.equal(result.success, true);
	assert.equal(result.success_rule, "auto");
	assert.equal(result.env_steps, 3);
	assert.equal(result.return, 3);
	assert.equal(result.gym, "gymnasium 1.2.0");
	assert.ok(result.modules.includes("env/gym-bridge"), String(result.modules));
	assert.ok(!result.modules.includes("env/isaac-lab"), String(result.modules));
	assert.equal(result.limits, null, "no --gym-limits, no counts");
	assert.ok(!result.modules.includes("exec/safety"), "no limits held the actions");
});

test("--gym-limits: the server holds the flags' limits, and the result counts what they did", async (t) => {
	for (const mode of LIMITS_MODES) {
		const { file, sha256 } = limitsFile(t);
		const counts = { mode, clamped: 0, refused: 0 };
		const env = await fakeBridge({ meta: { limits: { mode, file, sha256 } }, limits: counts });
		t.after(env.close);
		const s = stubPi({ "env-url": env.url, "gym-limits": file, "gym-limits-mode": mode });
		gymBridge(s.pi);
		await s.emit("session_start");
		assert.equal(process.exitCode, undefined, mode);
		await s.emit("agent_start");
		const inside = await s.run("step", { action: [0.5] });
		assert.equal(inside.details.result.clamped, undefined, "an action inside the limits ran as asked");
		if (mode === "clamp") {
			const r = await s.run("step", { action: [1.5] });
			assert.equal(r.details.step, 2);
			assert.deepEqual(r.details.observation.limits, { mode, clamped: 1, refused: 0 });
			// What ran, in one line the planner reads; the episode's observation keeps no call's list.
			const line = "the action ran as [1] (clamped: action[0] = 1.5 to 1 (the limits' [-1, 1]))";
			assert.deepEqual(r.details.result.clamped, [line]);
			assert.ok(r.content[0].text.includes(JSON.stringify(line)), r.content[0].text);
			assert.equal(r.details.observation.limits_applied, undefined);
			const c = await s.run("chunk_step", { actions: [[0.2], [-1.25], [3]] });
			assert.deepEqual(c.details.result.clamped, [
				"actions[1] ran as [-1] (clamped: action[0] = -1.25 to -1 (the limits' [-1, 1]))",
				"actions[2] ran as [1] (clamped: action[0] = 3 to 1 (the limits' [-1, 1]))",
			]);
			const v = await s.run("view_env_state", {});
			assert.equal(v.details.observation.limits_applied, undefined, "the last call's list is not the state's");
			assert.equal(
				env.calls.filter((x) => x.method === "env.state").length,
				0,
				"a call that ran reads nothing again",
			);
		} else {
			// A refusal is the server's error and nothing steps: the episode's counts are read again from the server.
			await assert.rejects(s.run("step", { action: [1.5] }), /outside the limits' \[-1, 1\] \(--limits\)/);
			assert.equal(env.calls.filter((c) => c.method === "env.state").length, 1);
			const v = await s.run("view_env_state", {});
			assert.equal(v.details.step, 1);
			assert.deepEqual(v.details.observation.limits, { mode, clamped: 0, refused: 1 });
			assert.deepEqual(v.details.images, ["render 6x4", "wrist 2x2"], "the last observation keeps its images");
			// A chunk refused for one of its actions: nothing of it stepped, and the counts are read again too.
			await assert.rejects(
				s.run("chunk_step", { actions: [[0.2], [-1.25]] }),
				/actions\[1\]: action\[0\] = -1\.25 is outside the limits' \[-1, 1\] \(--limits\); nothing stepped/,
			);
			assert.equal(env.calls.filter((c) => c.method === "env.state").length, 2);
			const after = await s.run("view_env_state", {});
			assert.deepEqual([after.details.step, after.details.observation.limits.refused], [1, 2]);
		}
		await s.run("finish", { status: "failure", summary: "held" });
		await s.emit("agent_end", { messages: [] });
		const result = s.entries.find((e) => e.type === "robot_result")?.data;
		assert.deepEqual(
			result.limits,
			mode === "clamp" ? { mode, sha256, clamped: 3, refused: 0 } : { mode, sha256, clamped: 0, refused: 2 },
		);
		assert.equal(result.env_error, false);
		assert.equal(result.params["gym-limits"], file);
		assert.equal(result.params["gym-limits-mode"], mode);
		// The limits held the actions: the run used exec/safety.
		assert.ok(result.modules.includes("exec/safety"), String(result.modules));
	}
});

test("--gym-limits: a call interrupted mid-flight reads nothing again", async (t) => {
	const { file, sha256 } = limitsFile(t);
	let release = () => {};
	const hold = new Promise<void>((r) => {
		release = r;
	});
	const counts = { mode: "refuse", clamped: 0, refused: 0 };
	const env = await fakeBridge({ meta: { limits: { mode: "refuse", file, sha256 } }, limits: counts, hold });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, "gym-limits": file });
	gymBridge(s.pi);
	await s.emit("session_start");
	assert.equal(process.exitCode, undefined);
	await s.emit("agent_start");
	const ac = new AbortController();
	const call = s.run("step", { action: [0.5] }, ac.signal);
	while (!env.calls.some((c) => c.method === "env.step")) await new Promise((r) => setTimeout(r, 5));
	ac.abort();
	// The server answers the step it was running; the interrupted call is already over.
	release();
	await assert.rejects(call, /env\.step: aborted/);
	await new Promise((r) => setTimeout(r, 100));
	assert.equal(env.calls.filter((c) => c.method === "env.state").length, 0, "an interrupt is no refusal to count");
});

test("--gym-limits: the eval tooling tells two files at one path apart by their SHA-256", async (t) => {
	const { dir, file, sha256 } = limitsFile(t);
	const counts = { mode: "refuse", clamped: 0, refused: 0 };
	const env = await fakeBridge({ meta: { limits: { mode: "refuse", file, sha256 } }, limits: counts });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, "gym-limits": file });
	gymBridge(s.pi);
	await s.emit("session_start");
	await s.emit("agent_start");
	await s.run("finish", { status: "failure", summary: "nothing" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(result.limits.sha256, sha256);
	// eval.sh's check of a kept result (params-match.mjs): the same path, edited since, is another configuration.
	const kept = join(dir, "result.json");
	writeFileSync(kept, JSON.stringify(result));
	const match = () =>
		spawnSync(process.execPath, [join(SCRIPTS, "params-match.mjs"), kept], {
			encoding: "utf8",
			env: { ...process.env, PI_ARGS_JSON: JSON.stringify(["--gym-limits", file]) },
		});
	assert.equal(match().status, 0, match().stderr);
	writeFileSync(file, "action_low: -0.5\naction_high: 0.5\n");
	const edited = match();
	assert.equal(edited.status, 2);
	assert.match(
		edited.stderr,
		new RegExp(`--gym-limits \\S+limits\\.yaml ran a file of sha256 ${sha256}, now [0-9a-f]{64}`),
	);
	// A result written before --gym-limits existed ran without limits: not the configuration of a run with a file.
	const { "gym-limits": _path, "gym-limits-mode": _mode, ...olderParams } = result.params;
	const older = join(dir, "older.json");
	writeFileSync(older, JSON.stringify({ ...result, params: olderParams, limits: null }));
	const matchOlder = (args: string[]) =>
		spawnSync(process.execPath, [join(SCRIPTS, "params-match.mjs"), older], {
			encoding: "utf8",
			env: { ...process.env, PI_ARGS_JSON: JSON.stringify(args) },
		});
	const withFile = matchOlder(["--gym-limits", file]);
	assert.equal(withFile.status, 2, withFile.stderr);
	assert.match(withFile.stderr, /--gym-limits ran without a file \(the result predates the flag\)/);
	assert.doesNotMatch(withFile.stderr, /not compared: --gym-limits/);
	assert.equal(matchOlder([]).status, 0, matchOlder([]).stderr);
	// A report over two results with that path and different digests mixes compositions.
	const other = { ...result, limits: { ...result.limits, sha256: "0".repeat(64) } };
	const evalDir = (name: string, cells: Record<string, unknown>) => {
		for (const [cell, r] of Object.entries(cells)) {
			mkdirSync(join(dir, name, cell), { recursive: true });
			writeFileSync(join(dir, name, cell, "result.json"), JSON.stringify(r));
		}
		return join(dir, name);
	};
	assert.throws(
		() => buildReport(evalDir("mixed", { a_s0: result, a_s1: other })),
		/a_s1 differs from a_s0 in limits/,
	);
	assert.equal(buildReport(evalDir("one", { a_s0: result, a_s1: result })).composition.limits, sha256);
});

test("an Isaac Lab task: the run records env/isaac-lab under the bridge", async (t) => {
	const env = await fakeBridge({ meta: { task: "Isaac-Reach-Franka", backend: "isaaclab" }, solveAt: 1 });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, task: "Isaac-Reach-Franka", "gym-backend": "isaaclab" });
	gymBridge(s.pi);
	await s.emit("session_start");
	assert.equal(process.exitCode, undefined);
	await s.emit("agent_start");
	await s.run("step", { action: [1] });
	await s.run("finish", { status: "success", summary: "reached" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(result.success, true);
	assert.ok(
		result.modules.includes("env/isaac-lab") && result.modules.includes("env/gym-bridge"),
		String(result.modules),
	);
});

test("the modules an environment declares reach the run's modules, with its timing", async (t) => {
	const timing = { window_s: 0.4, guidance_hz: 50, clock: "simulated", between_calls: "paused" };
	const task = "pi_embodied_services.robots.gym_bridge.adapters.jev_drone:make";
	const env = await fakeBridge({
		meta: { task, embodiment: "drone", modules: ["exec/drone", "obs/lidar:depth_scan"], timing },
		solveAt: 1,
	});
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, task, "gym-embodiment": "drone" });
	gymBridge(s.pi);
	await s.emit("session_start");
	assert.equal(process.exitCode, undefined);
	await s.emit("agent_start");
	await s.run("step", { action: [0] });
	await s.run("finish", { status: "success", summary: "flown" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.deepEqual(
		result.modules.filter((m: string) => /^(env|exec|obs\/lidar)/.test(m)),
		["env/gym-bridge", "exec/drone", "obs/lidar:depth_scan"],
	);
	assert.deepEqual(result.timing, timing);
	// The registry has the module the drone adapter declares, as a provider must find it.
	assert.equal(loadRegistry().find((m) => m.id === "exec/drone")?.state, "partial");
	assert.deepEqual(checkDeclared(["exec/drone", "env/isaac-lab"], loadRegistry()), []);

	// An environment that declares none adds none, and its result has no timing; a server from before the
	// declarations still names its Isaac Lab backend (the test above).
	const plain = await fakeBridge({ meta: { modules: [], timing: null }, solveAt: 1 });
	t.after(plain.close);
	const p = stubPi({ "env-url": plain.url });
	gymBridge(p.pi);
	await p.emit("session_start");
	assert.equal(process.exitCode, undefined);
	await p.emit("agent_start");
	await p.run("step", { action: [1] });
	await p.run("finish", { status: "success", summary: "balanced" });
	await p.emit("agent_end", { messages: [] });
	const bare = p.entries.find((e) => e.type === "robot_result")?.data;
	assert.deepEqual(
		bare.modules.filter((m: string) => m.startsWith("env/") || m.startsWith("exec/")),
		["env/gym-bridge"],
	);
	assert.ok(!("timing" in bare));
	// The backend's own declaration wins over the old rule: an Isaac Lab server that declares it is recorded once.
	const isaac = await fakeBridge({ meta: { backend: "isaaclab", modules: ["env/isaac-lab"] }, solveAt: 1 });
	t.after(isaac.close);
	const i = stubPi({ "env-url": isaac.url, "gym-backend": "isaaclab" });
	gymBridge(i.pi);
	await i.emit("session_start");
	assert.equal(process.exitCode, undefined);
	await i.emit("agent_start");
	await i.run("step", { action: [1] });
	await i.run("finish", { status: "success", summary: "reached" });
	await i.emit("agent_end", { messages: [] });
	const lab = i.entries.find((e) => e.type === "robot_result")?.data;
	assert.deepEqual(
		lab.modules.filter((m: string) => m.startsWith("env/")),
		["env/gym-bridge", "env/isaac-lab"],
	);
});

test("a declared module the registry lacks, marks planned or cannot take from an environment is refused", () => {
	const registry = loadRegistry();
	const planned = PLANNED;
	assert.ok(planned, "the registry still has a planned module an environment could declare");
	assert.deepEqual(checkDeclared([planned, "exec/warp", `${planned}:x`], registry), [
		`the environment declares ${planned}, which the registry marks planned`,
		"the environment declares exec/warp, which is not in the module registry",
		`the environment declares ${planned}:x, which the registry marks planned`,
	]);
	// The state is the registry's, whichever module it is.
	const drone = registry.map((m) => (m.id === "exec/drone" ? { ...m, state: "planned" as const } : m));
	assert.deepEqual(checkDeclared(["exec/drone"], drone), [
		"the environment declares exec/drone, which the registry marks planned",
	]);
	assert.deepEqual(checkDeclared(["exec/drone"], registry), []);
	assert.deepEqual(checkDeclared("exec/drone", registry), ["the environment's modules are not a list of module ids"]);
	assert.deepEqual(checkDeclared(["Exec/Drone", 3, "exec/drone:"], registry), [
		'the environment declares "Exec/Drone", which is not a module id',
		"the environment declares 3, which is not a module id",
		'the environment declares "exec/drone:", which is not a module id',
	]);
	// What pi runs is pi's to record: an environment cannot add a loop or an action surface to the record.
	assert.deepEqual(ENV_DECLARED, ["env", "obs", "exec"]);
	assert.deepEqual(checkDeclared(["loop/verifier", "obs/proprio"], registry), [
		"the environment declares loop/verifier: an environment declares env, obs, exec modules only, the others are recorded from what pi ran",
	]);
});

test("after the episode ended, step and chunk_step refuse without calling the server", async (t) => {
	const env = await fakeBridge({ endAt: 1 });
	t.after(env.close);
	const s = stubPi({ "env-url": env.url });
	gymBridge(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	await s.run("step", { action: [1] });
	for (const [name, params] of [
		["step", { action: [1] }],
		["chunk_step", { actions: [[1]] }],
	] as const) {
		const r = await s.run(name, params);
		assert.match(r.details.result.error, /the episode is over \(truncated\); call finish/);
	}
	assert.equal(env.calls.filter((c) => c.method === "env.step").length, 1);
	assert.equal(env.calls.filter((c) => c.method === "env.chunk_step").length, 0);
});

test("a server that runs something else than the flags ask for, and bad flags, refuse the start", async (t) => {
	const { dir, file, sha256 } = limitsFile(t);
	const held = (mode: string, digest = sha256) => ({ limits: { mode, file: "/srv/limits.yaml", sha256: digest } });
	const cases: [Record<string, unknown>, Record<string, unknown>, RegExp][] = [
		[held("refuse"), {}, /runs --limits \/srv\/limits\.yaml, not what the flags ask for/],
		[{}, { "gym-limits": file }, /runs no --limits, not what the flags ask for/],
		// Another file's limits: the digests differ.
		[held("refuse", "0".repeat(64)), { "gym-limits": file }, /runs --limits \/srv\/limits\.yaml, not what/],
		[held("refuse"), { "gym-limits": file, "gym-limits-mode": "clamp" }, /runs --limits-mode refuse, not what/],
		[{}, { "gym-limits-mode": "clip" }, /unknown --gym-limits-mode clip; one of refuse, clamp/],
		[{}, { "gym-limits-mode": "clamp" }, /--gym-limits-mode clamp needs --gym-limits FILE/],
		[{}, { "gym-limits": join(dir, "missing.yaml") }, /--gym-limits .*missing\.yaml: ENOENT/],
		[{ task: "Pendulum-v1" }, {}, /runs the environment Pendulum-v1, not what the flags ask for/],
		[{ seed: 3 }, {}, /runs seed 3, not what the flags ask for/],
		[{ success_rule: "none" }, {}, /--gym-success none/],
		[{ kwargs: { level: 1 } }, { "gym-kwargs": '{"level": 2}' }, /--gym-kwargs \{"level":1\}/],
		[{ imports: ["a"] }, {}, /--gym-import a/],
		[{ embodiment: "quadruped" }, {}, /--gym-embodiment quadruped/],
		[{ max_steps: 5 }, {}, /--gym-max-steps 5/],
		[{}, { "gym-instruction": "swing up" }, /the instruction "balance the pole"/],
		[{}, { "gym-kwargs": "[]" }, /--gym-kwargs must be a JSON object/],
		[{}, { "gym-max-steps": "-1" }, /--gym-max-steps must be a whole number/],
		[{}, { "gym-embodiment": "boat" }, /unknown --gym-embodiment boat/],
		[{ backend: "isaaclab" }, {}, /runs --gym-backend isaaclab, not what the flags ask for/],
		// A server from before the backends serves gym environments only.
		[{}, { "gym-backend": "isaaclab" }, /runs --gym-backend gym, not what the flags ask for/],
		[{}, { "gym-backend": "mujoco" }, /unknown --gym-backend mujoco; one of gym, isaaclab/],
		// What the environment declares of itself is checked before anything is reset: a module the registry lacks,
		// one it marks planned, one that is not the environment's to declare.
		[
			{ modules: ["exec/drone", "exec/warp"] },
			{},
			/cannot start this run: the environment declares exec\/warp, which is not in the module registry/,
		],
		[
			{ modules: [PLANNED] },
			{},
			/cannot start this run: the environment declares \S+, which the registry marks planned/,
		],
		[{ modules: ["act/code"] }, {}, /declares act\/code: an environment declares env, obs, exec modules only/],
		[{ modules: "exec/drone" }, {}, /the environment's modules are not a list of module ids/],
		[{ modules: ["exec/safety"] }, {}, /declares exec\/safety, which a run records only when --gym-limits held/],
		// The same with an implementation named after the id: the registry has the module, so only this check stops it.
		[
			{ modules: ["exec/drone", "exec/safety:limits_file"] },
			{},
			/cannot start this run: the environment declares exec\/safety, which a run records only when --gym-limits held/,
		],
		[{}, { seed: "x" }, /--seed must be a number/],
	];
	for (const [meta, flags, why] of cases) {
		const env = await fakeBridge({ meta });
		t.after(env.close);
		const s = stubPi({ "env-url": env.url, ...flags });
		gymBridge(s.pi);
		const lines: string[] = [];
		const log = console.error;
		console.error = (line: string) => lines.push(String(line));
		try {
			await s.emit("session_start");
		} finally {
			console.error = log;
		}
		assert.deepEqual(s.active(), [], `${JSON.stringify(flags)} ${JSON.stringify(meta)}: no tools`);
		assert.equal(process.exitCode, 1);
		assert.ok(
			lines.some((l) => why.test(l)),
			`${why}: ${lines.join(" | ")}`,
		);
		assert.equal(env.calls.filter((c) => c.method === "env.reset").length, 0, "nothing was reset");
		process.exitCode = undefined;
	}
});

test("the env server starts in the environment's Python with the flags as its arguments", async (t) => {
	const dir = mkdtempSync(join(tmpdir(), "gym-bridge-py-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	// A Python that records how it was started, then exits: the robot's start fails closed.
	const py = join(dir, "python");
	writeFileSync(
		py,
		`#!/usr/bin/env bash\nprintf '%s\\n' "$@" > "${dir}/argv"\nprintf '%s\\n' "$PYTHONPATH" "\${MUJOCO_GL-unset}" > "${dir}/env"\nexit 3\n`,
	);
	chmodSync(py, 0o755);
	const saved = ["PI_EMBODIED_GYM_PYTHON", "PI_EMBODIED_GYM_PATH", "MUJOCO_GL"].map(
		(k) => [k, process.env[k]] as const,
	);
	t.after(() => {
		for (const [k, v] of saved) {
			if (v === undefined) delete process.env[k];
			else process.env[k] = v;
		}
	});
	process.env.PI_EMBODIED_GYM_PYTHON = py;
	process.env.PI_EMBODIED_GYM_PATH = ["/repo/src", "/repo/extra"].join(delimiter);
	delete process.env.MUJOCO_GL;
	const limits = limitsFile(t);
	const s = stubPi({
		task: "my_pkg.envs:make_env",
		seed: "3",
		"gym-import": " pkg_a, pkg_b ,",
		"gym-kwargs": '{"level": 2, "goal": [1, 2]}',
		"gym-success": "info:goal_reached",
		"gym-max-steps": "40",
		"gym-instruction": "reach the goal",
		"gym-embodiment": "quadruped",
		"gym-render": false,
		// Relative to pi's directory: the server, started in the services directory, gets it absolute.
		"gym-limits": relative(process.cwd(), limits.file),
		"gym-limits-mode": "clamp",
	});
	gymBridge(s.pi);
	const lines: string[] = [];
	const log = console.error;
	console.error = (line: string) => lines.push(String(line));
	try {
		await s.emit("session_start");
	} finally {
		console.error = log;
	}
	assert.deepEqual(s.active(), []);
	assert.ok(
		lines.some((l) => /env server exited \(3\)/.test(l)),
		lines.join(" | "),
	);
	process.exitCode = undefined;
	const argv = readFileSync(join(dir, "argv"), "utf8").trimEnd().split("\n");
	assert.deepEqual(argv.slice(0, argv.indexOf("--transport")), [
		...["-m", "pi_embodied_services.robots.gym_bridge.env_server"],
		...["--env", "my_pkg.envs:make_env", "--seed", "3", "--kwargs", '{"level":2,"goal":[1,2]}'],
		...["--import", "pkg_a", "--import", "pkg_b"],
		...["--success", "info:goal_reached", "--max-steps", "40", "--embodiment", "quadruped"],
		...["--instruction", "reach the goal", "--no-render"],
		...["--limits", limits.file, "--limits-mode", "clamp"],
	]);
	const [pythonPath, gl] = readFileSync(join(dir, "env"), "utf8").trimEnd().split("\n");
	assert.deepEqual(
		pythonPath.split(delimiter).slice(1),
		["/repo/src", "/repo/extra"],
		"the services tree, then the repository's",
	);
	assert.match(pythonPath.split(delimiter)[0], /services$/);
	assert.equal(gl, process.platform === "linux" ? "egl" : "unset", "MuJoCo renders through EGL on Linux");
});

test("--gym-backend isaaclab starts the env server in Isaac Lab's Python, its EULA accepted", async (t) => {
	const dir = mkdtempSync(join(tmpdir(), "gym-bridge-isaac-"));
	t.after(() => rmSync(dir, { recursive: true, force: true }));
	const py = join(dir, "python");
	writeFileSync(
		py,
		`#!/usr/bin/env bash\nprintf '%s\\n' "$@" > "${dir}/argv"\nprintf '%s\\n' "\${OMNI_KIT_ACCEPT_EULA-unset}" > "${dir}/env"\nexit 3\n`,
	);
	chmodSync(py, 0o755);
	const saved = ["PI_EMBODIED_GYM_PYTHON", "PI_EMBODIED_ISAACLAB_PYTHON", "OMNI_KIT_ACCEPT_EULA"].map(
		(k) => [k, process.env[k]] as const,
	);
	t.after(() => {
		for (const [k, v] of saved) {
			if (v === undefined) delete process.env[k];
			else process.env[k] = v;
		}
	});
	// The gym Python must not start an Isaac Lab task.
	process.env.PI_EMBODIED_GYM_PYTHON = join(dir, "no-such-python");
	process.env.PI_EMBODIED_ISAACLAB_PYTHON = py;
	delete process.env.OMNI_KIT_ACCEPT_EULA;
	const s = stubPi({ task: "Isaac-Reach-Franka", "gym-backend": "isaaclab", "gym-kwargs": '{"episode_length_s": 4}' });
	gymBridge(s.pi);
	const log = console.error;
	console.error = () => {};
	try {
		await s.emit("session_start");
	} finally {
		console.error = log;
	}
	assert.deepEqual(s.active(), []);
	process.exitCode = undefined;
	const argv = readFileSync(join(dir, "argv"), "utf8").trimEnd().split("\n");
	assert.deepEqual(argv.slice(0, argv.indexOf("--transport")), [
		...["-m", "pi_embodied_services.robots.gym_bridge.env_server"],
		...["--env", "Isaac-Reach-Franka", "--seed", "0", "--kwargs", '{"episode_length_s":4}'],
		...["--success", "auto", "--max-steps", "0", "--embodiment", "arm"],
		...["--backend", "isaaclab"],
	]);
	assert.equal(readFileSync(join(dir, "env"), "utf8").trim(), "YES");
});

test("memory and exploration: reset restarts the seeded start, the cell is gym_<env>_s<seed>", async (t) => {
	const env = await fakeBridge();
	t.after(env.close);
	await checkSimExplore({
		load: gymBridge,
		values: { "env-url": env.url, task: "CartPole-v1", seed: "0" },
		tag: "gym_CartPole-v1_s0",
		resets: () => env.calls.filter((c) => c.method === "env.reset").length,
		observe: "view_env_state",
		distil: true,
	});
});

test("--code=true: run_code runs on the env server; its observation becomes the state and the result's", async (t) => {
	const env = await fakeBridge();
	t.after(env.close);
	const s = stubPi({ "env-url": env.url, code: "true", "code-api": "low" });
	gymBridge(s.pi);
	await s.emit("session_start");
	process.exitCode = undefined;
	assert.ok(s.active().includes("run_code"), String(s.active()));
	await s.emit("agent_start");
	const r = await s.run("run_code", { code: "chunk_step([[1]] * 3)" });
	const run = env.calls.find((c) => c.method === "code.run")!;
	assert.equal(run.kwargs.tier, "low");
	assert.equal(r.details.success, true);
	assert.equal(r.details.step, 3, "the server's step count, from the run's observation");
	const again = await s.run("run_code", { code: "step([1])" });
	assert.match(again.content[0].text, /already solved/);
	assert.equal(env.calls.filter((c) => c.method === "code.run").length, 1);
	await s.run("finish", { status: "success", summary: "balanced" });
	await s.emit("agent_end", { messages: [] });
	const result = s.entries.find((e) => e.type === "robot_result")?.data;
	assert.equal(result.success, true);
	assert.equal(result.env_steps, 3);
	assert.equal(result.code, "true");
});
