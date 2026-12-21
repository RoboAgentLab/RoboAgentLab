import assert from "node:assert/strict";
import { spawnSync } from "node:child_process";
import { createHash } from "node:crypto";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
	type ControllerRun,
	controllerComposition,
	controllerModules,
	controllerReport,
	endError,
	jobArgs,
	PROGRAM_BYTES,
	readRun,
	runError,
	runRecord,
	runText,
} from "../src/infra/controller.ts";
import { loadRegistry, moduleOf } from "../src/infra/modules/index.ts";
import { artifactError, listArtifacts } from "../src/infra/records.ts";

const SCRIPT = fileURLToPath(new URL("../src/scripts/controller-run.mjs", import.meta.url));
const sha = (s: string | Buffer) => createHash("sha256").update(s).digest("hex");
const PROGRAM = "def step(obs):\n    return [2.0]\n";
const ACTIONS = "actions bytes";
const LIMITS = '{"action_low": -1, "action_high": 1}';
const WAIVER = "PI_EMBODIED_CODE_ALLOW_UNISOLATED=1";

/**
 * An account as the job writes one; its composition is the one its fields give unless `over` names another (none
 * where a field under test is too broken to read one from).
 */
const account = (over: Record<string, unknown> = {}): ControllerRun => {
	const r = fields(over);
	let composition = over.composition;
	if (!("composition" in over))
		try {
			composition = controllerComposition(r);
		} catch {}
	return { ...r, composition } as ControllerRun;
};
const fields = (over: Record<string, unknown>): Omit<ControllerRun, "composition"> =>
	({
		env: "Pendulum-v1",
		kwargs: { g: 9.81 },
		imports: [],
		gym: "gymnasium 1.2.0",
		spaces: {
			observation: "Box([-1. -1. -8.], [1. 1. 8.], (3,), float32)",
			action: { type: "box", shape: [1], size: 1, dtype: "float32", low: [-2], high: [2] },
		},
		controller: { file: "controller.py", sha256: sha(PROGRAM), reset: false },
		control: { hz: 20, period_s: 0.05, late: "apply" },
		limits: { file: "limits.json", sha256: sha(LIMITS), mode: "clamp", bounds: { action_low: -1, action_high: 1 } },
		seed: 3,
		max_steps: 200,
		evaluation: {
			episodes: 2,
			mean_task_return: -150.5,
			min_task_return: -180,
			mean_length: 120,
			success_rate: null,
			task_returns: [-121, -180],
			lengths: [200, 40],
			successes: [null, null],
		},
		success_from: null,
		rides: {
			ended: ["truncated", "error"],
			reasons: [null, "ZeroDivisionError: division by zero"],
			late_ticks: [3, 0],
			held_ticks: [2, 0],
			overruns: [1, 0],
			dropped: [0, 0],
			clamped: [7, 1],
			refused: [0, 0],
		},
		totals: { ticks: 240, late_ticks: 3, held_ticks: 2, clamped: 8, refused: 0 },
		isolation: {
			uid: null,
			waiver: WAIVER,
			network: "open",
			ride: "sandbox",
			evaluation: "replayed outside the sandbox",
			timing: "sandbox",
			seconds: 0.412,
		},
		timing: {
			seconds: 0.412,
			replay_seconds: 0.01,
			step_calls: 238,
			mean_step_seconds: 2e-6,
			max_step_seconds: 0.11,
		},
		actions: { file: "actions.npz", sha256: sha(ACTIONS) },
		...over,
	}) as Omit<ControllerRun, "composition">;
/** The same job on an environment that judges its rides, with no limits file. */
const judged = (over: Record<string, unknown> = {}) =>
	account({
		env: "rides:make",
		limits: null,
		evaluation: { ...account().evaluation, success_rate: 0.5, successes: [true, false] },
		success_from: "info",
		rides: { ...account().rides, ended: ["terminated", "terminated"], reasons: [null, null], clamped: [0, 0] },
		totals: { ...account().totals, clamped: 0 },
		...over,
	});

function tmp(t: { after: (f: () => void) => void }) {
	const d = mkdtempSync(join(tmpdir(), "controller-"));
	t.after(() => rmSync(d, { recursive: true, force: true }));
	return d;
}

/** A controller job's directory as the job leaves it; `files` replaces or removes (null) one of them. */
function jobDir(root: string, name: string, r: ControllerRun, files: Record<string, string | null> = {}) {
	const dir = join(root, name);
	mkdirSync(dir, { recursive: true });
	const all: Record<string, string | null> = {
		"controller.json": JSON.stringify(r),
		"controller.py": PROGRAM,
		"actions.npz": ACTIONS,
		"limits.json": r.limits ? LIMITS : null,
		...files,
	};
	for (const [file, text] of Object.entries(all)) if (text !== null) writeFileSync(join(dir, file), text);
	return dir;
}

test("a controller.json is checked field by field", () => {
	assert.equal(runError(account()), undefined);
	assert.equal(runError(judged()), undefined);
	const a = account();
	const e = a.evaluation;
	const rides = a.rides;
	const lim = a.limits;
	const refusing = { ...lim, mode: "refuse" };
	const unclamped = { rides: { ...rides, clamped: [0, 0] }, totals: { ...a.totals, clamped: 0 } };
	const ended = (how: string, why: string | null, more: Record<string, unknown> = {}) => ({
		rides: { ...rides, ended: ["truncated", how], reasons: [null, why], ...more },
	});
	for (const [over, why] of [
		[{ env: "" }, "env is not a name"],
		[{ kwargs: null }, "kwargs is not a table"],
		[{ kwargs: [] }, "kwargs is not a table"],
		[{ imports: "m" }, "imports is not a list of module names"],
		[{ imports: [""] }, "imports is not a list of module names"],
		[{ gym: "" }, "gym is neither null nor a version"],
		[{ gym: 1.2 }, "gym is neither null nor a version"],
		[{ gym: undefined }, "gym is neither null nor a version"],
		[{ spaces: undefined }, "spaces.observation is not a description"],
		[{ spaces: { ...a.spaces, observation: "" } }, "spaces.observation is not a description"],
		[{ spaces: { ...a.spaces, action: null } }, "spaces.action is not a space with a type and a size"],
		[
			{ spaces: { ...a.spaces, action: { type: "box", size: 0 } } },
			"spaces.action is not a space with a type and a size",
		],
		[{ spaces: { ...a.spaces, action: { size: 1 } } }, "spaces.action is not a space with a type and a size"],
		[{ controller: null }, "controller.file is not a file name"],
		[{ controller: { ...a.controller, file: "../controller.py" } }, "controller.file is not a file name"],
		[{ controller: { ...a.controller, file: ".." } }, "controller.file is not a file name"],
		[{ controller: { ...a.controller, sha256: "abc" } }, "controller.sha256 is not a SHA-256"],
		[{ controller: { ...a.controller, reset: undefined } }, "controller.reset is not true or false"],
		[{ control: null }, "control.hz is not a rate above 0"],
		[{ control: { ...a.control, hz: 0 } }, "control.hz is not a rate above 0"],
		[{ control: { ...a.control, hz: "20" } }, "control.hz is not a rate above 0"],
		// A period that is not the rate's: the deadline named would not be the one the ride was held to.
		[{ control: { ...a.control, period_s: 0.02 } }, "control.period_s is not 1 / control.hz"],
		[{ control: { ...a.control, period_s: undefined } }, "control.period_s is not 1 / control.hz"],
		[{ control: { ...a.control, late: "skip" } }, "control.late is not one of apply, drop"],
		[{ limits: undefined }, "limits is neither null nor a file's account"],
		[{ limits: { ...lim, file: "a/limits.json" } }, "limits is neither null nor a file's account"],
		[{ limits: { ...lim, sha256: sha("x").toUpperCase() } }, "limits.sha256 is not a SHA-256"],
		[{ limits: { ...lim, mode: "warn" } }, "limits.mode is not one of refuse, clamp"],
		[{ limits: { ...lim, bounds: {} } }, "limits.bounds sets no limit"],
		[{ seed: 1.5 }, "seed is not a whole number from 0 to 2^53 - 1"],
		[{ seed: -1 }, "seed is not a whole number from 0 to 2^53 - 1"],
		// 2^53: what JSON.parse makes of a seed of 2^53 + 1, which is not the seed that ran.
		[{ seed: 2 ** 53 }, "seed is not a whole number from 0 to 2^53 - 1"],
		[{ max_steps: 0 }, "max_steps is not a count"],
		[{ max_steps: "200" }, "max_steps is not a count"],
		[{ evaluation: null }, "evaluation.episodes is not a count"],
		[{ evaluation: { ...e, episodes: 0 } }, "evaluation.episodes is not a count"],
		[{ evaluation: { ...e, mean_task_return: "1" } }, "evaluation.mean_task_return is not a number"],
		[{ evaluation: { ...e, success_rate: 1.5 } }, "evaluation.success_rate is neither null nor a rate"],
		[{ evaluation: { ...e, task_returns: [-121] } }, "evaluation.task_returns is not one value per episode"],
		[
			{ evaluation: { ...e, lengths: [200, "40"] } },
			"evaluation.lengths is not one count per episode, each within max_steps",
		],
		[
			{ evaluation: { ...e, lengths: [201, 40] } },
			"evaluation.lengths is not one count per episode, each within max_steps",
		],
		[{ evaluation: { ...e, successes: [true, 1] } }, "evaluation.successes is not one value per episode"],
		[{ success_from: "terminated" }, "success_from is not info or null"],
		[{ success_from: undefined }, "success_from is not info or null"],
		[{ success_from: "info" }, "success_from does not name who judged exactly when an episode has a verdict"],
		[
			{ evaluation: { ...e, successes: [true, null] } },
			"success_from does not name who judged exactly when an episode has a verdict",
		],
		[{ rides: null }, "rides is not a table"],
		[
			{ rides: { ...rides, ended: ["truncated", "bored"] } },
			"rides.ended is not one of terminated, truncated, max_steps, error, action, limits per episode",
		],
		[{ rides: { ...rides, ended: ["truncated"] } }, /^rides\.ended is not one of /],
		[{ rides: { ...rides, reasons: [null, 3] } }, "rides.reasons is not one reason or null per episode"],
		[{ rides: { ...rides, reasons: [null, ""] } }, "rides.reasons is not one reason or null per episode"],
		...["late_ticks", "held_ticks", "overruns", "dropped", "clamped", "refused"].flatMap((key) =>
			[[1], [1, -1], [1, 0.5], [1, "0"], undefined].map(
				(v) => [{ rides: { ...rides, [key]: v } }, `rides.${key} is not one count per episode`] as [object, string],
			),
		),
		[{ totals: null }, "totals is not a table"],
		[{ totals: { ...a.totals, ticks: 239 } }, "totals.ticks is not the sum of evaluation.lengths"],
		...["late_ticks", "held_ticks", "clamped", "refused"].map(
			(key) =>
				[{ totals: { ...a.totals, [key]: 99 } }, `totals.${key} is not the sum of rides.${key}`] as [
					object,
					string,
				],
		),
		// How a ride ended and why go together.
		[ended("error", null), "rides[1]: the reason does not go with the end error"],
		[ended("action", null), "rides[1]: the reason does not go with the end action"],
		[ended("terminated", "it fell"), "rides[1]: the reason does not go with the end terminated"],
		[
			{ rides: { ...rides, reasons: ["why", rides.reasons[1]] } },
			"rides[0]: the reason does not go with the end truncated",
		],
		// The counts of one ride agree with each other and with its length.
		[
			{ rides: { ...rides, late_ticks: [3, 41] }, totals: { ...a.totals, late_ticks: 44 } },
			"rides.late_ticks[1] is more than the ride's ticks",
		],
		[
			{ rides: { ...rides, held_ticks: [4, 0] }, totals: { ...a.totals, held_ticks: 4 } },
			"rides.held_ticks[0] is more than the ride's late ticks",
		],
		[{ rides: { ...rides, overruns: [0, 0] } }, "rides.late_ticks[0] has no overrun behind it"],
		[
			{ control: { ...a.control, late: "drop" }, rides: { ...rides, dropped: [2, 0] } },
			"rides.dropped[0] is more than the ride's overruns",
		],
		[{ rides: { ...rides, dropped: [1, 0] } }, "rides.dropped[0] is not 0, though control.late is apply"],
		[
			{ rides: { ...rides, clamped: [7, 41] }, totals: { ...a.totals, clamped: 48 } },
			"rides.clamped[1] is more than the ride's ticks",
		],
		// What the limits did needs limits that do it.
		[{ limits: null }, "rides.clamped[0] is not 0 without limits that clamp"],
		[{ limits: refusing }, "rides.clamped[0] is not 0 without limits that clamp"],
		[
			{ rides: { ...rides, refused: [0, 1] }, totals: { ...a.totals, refused: 1 } },
			"rides.refused[1] is not 1 exactly when the limits ended the ride",
		],
		[ended("limits", "action[0] = 2 is outside"), "rides.refused[1] is not 1 exactly when the limits ended the ride"],
		[
			{ ...ended("limits", "action[0] = 2 is outside", { refused: [0, 1] }), totals: { ...a.totals, refused: 1 } },
			"rides[1]: the end is limits without limits that refuse",
		],
		[ended("max_steps", null), "rides.ended[1] is max_steps short of max_steps"],
		[{ isolation: null }, "isolation is not a table"],
		[{ isolation: { ...a.isolation, uid: -1 } }, "isolation.uid is neither null nor a uid"],
		[{ isolation: { ...a.isolation, uid: "0" } }, "isolation.uid is neither null nor a uid"],
		[{ isolation: { ...a.isolation, waiver: "" } }, "isolation.waiver is neither null nor the waiver's name"],
		// Which isolation ran is one of the two, never neither and never both.
		[{ isolation: { ...a.isolation, waiver: null } }, "isolation names neither or both of a uid and a waiver"],
		[{ isolation: { ...a.isolation, uid: 1500 } }, "isolation names neither or both of a uid and a waiver"],
		[
			{ isolation: { ...a.isolation, network: "cut" } },
			"isolation.network is not open (the sandbox does not cut the network)",
		],
		[{ isolation: { ...a.isolation, network: undefined } }, /^isolation\.network is not open/],
		[{ isolation: { ...a.isolation, ride: "here" } }, "isolation does not say the ride ran in the sandbox"],
		[{ isolation: { ...a.isolation, timing: "measured" } }, "isolation does not say the ride ran in the sandbox"],
		[{ isolation: { ...a.isolation, evaluation: "" } }, "isolation.evaluation does not say where"],
		[{ isolation: { ...a.isolation, seconds: -1 } }, "isolation.seconds is not a time"],
		[{ timing: null }, "timing is not the seconds of the ride and of its replay"],
		[{ timing: { ...a.timing, replay_seconds: "0" } }, "timing is not the seconds of the ride and of its replay"],
		[{ timing: { ...a.timing, step_calls: 1.5 } }, "timing.step_calls is not a count"],
		[{ timing: { ...a.timing, mean_step_seconds: "fast" } }, "timing.mean_step_seconds is neither null nor a time"],
		[{ timing: { ...a.timing, max_step_seconds: null } }, "timing.max_step_seconds is not a time"],
		[{ actions: null }, "actions.file is not a file name"],
		[{ actions: { ...a.actions, file: "../actions.npz" } }, "actions.file is not a file name"],
		[{ actions: { ...a.actions, sha256: "abc" } }, "actions.sha256 is not a SHA-256"],
		// The account's composition is held to its own fields: none, a stale one, or one with a module that did not run.
		[{ composition: undefined }, "composition is not the one the other fields give"],
		[
			{ composition: { ...a.composition, modules: ["act/controller"] } },
			"composition is not the one the other fields give",
		],
		[{ ...unclamped, limits: null, composition: a.composition }, "composition is not the one the other fields give"],
		[
			{ composition: { ...a.composition, robot: "gym:CartPole-v1" } },
			"composition is not the one the other fields give",
		],
		[{ composition: { ...a.composition, extra: 1 } }, "composition is not the one the other fields give"],
	] as [Record<string, unknown>, string | RegExp][]) {
		const got = runError(account(over));
		if (typeof why === "string") assert.equal(got, why, JSON.stringify(over));
		else assert.match(got ?? "", why, JSON.stringify(over));
	}
	// Each end with what goes with it.
	assert.equal(runError(account({ ...ended("action", "the action has 2 numbers") })), undefined);
	assert.equal(
		runError(
			account({
				limits: refusing,
				...unclamped,
				rides: { ...unclamped.rides, ended: ["truncated", "limits"], reasons: [null, "outside"], refused: [0, 1] },
				totals: { ...unclamped.totals, refused: 1 },
			}),
		),
		undefined,
	);
	assert.equal(runError(account({ max_steps: 200, rides: { ...rides, ended: ["max_steps", "error"] } })), undefined);
	assert.equal(
		runError(account({ control: { hz: 30, period_s: 1 / 30, late: "drop" }, rides: { ...rides, dropped: [1, 0] } })),
		undefined,
	);
	assert.equal(
		runError(account({ isolation: { ...a.isolation, uid: 1500, waiver: null }, gym: null, seed: 2 ** 53 - 1 })),
		undefined,
	);
	assert.equal(runError(account({ timing: { ...a.timing, mean_step_seconds: null, step_calls: 0 } })), undefined);
	for (const not of [null, [], "x", 3]) assert.equal(runError(not), "not an object");
});

test("how a ride ended is held to the rules the job's Python holds it to, case by case", () => {
	type Case = { ended: unknown; reason: unknown; limits_mode: "refuse" | "clamp" | null; wrong: string | null };
	const { cases } = JSON.parse(readFileSync(new URL("./fixtures/controller-ends.json", import.meta.url), "utf8")) as {
		cases: Case[];
	};
	assert.ok(cases.some((c) => c.wrong === null) && cases.some((c) => c.wrong !== null));
	const a = account();
	for (const c of cases) {
		assert.equal(endError(c.ended, c.reason, c.limits_mode) ?? null, c.wrong, JSON.stringify(c));
		// The same case as the second ride of an account that is in order under those limits but for it.
		const refused = c.ended === "limits" ? 1 : 0;
		const got = runError(
			account({
				limits: c.limits_mode === null ? null : { ...a.limits, mode: c.limits_mode },
				evaluation: { ...a.evaluation, lengths: [200, 200] },
				rides: { ...a.rides, ended: ["truncated", c.ended], reasons: [null, c.reason], clamped: [0, 0], refused: [0, refused] }, // biome-ignore format: one row
				totals: { ...a.totals, ticks: 400, clamped: 0, refused },
			}),
		);
		if (c.wrong === null) assert.equal(got, undefined, JSON.stringify(c));
		else if (/^the reason does not go|^the end is limits/.test(c.wrong))
			assert.equal(got, `rides[1]: ${c.wrong}`, JSON.stringify(c));
		// What is no end or no reason at all is refused before the two are held against each other.
		else assert.match(got ?? "", /^rides\.(ended|reasons) is not /, JSON.stringify(c));
	}
});

test("a job's directory is read only when its program, actions and limits file are the ones controller.json names", (t) => {
	const d = tmp(t);
	assert.deepEqual(readRun(jobDir(d, "a", account())), { run: account(), program: PROGRAM });
	// Without limits the file beside the account is not the job's, and is not read.
	assert.deepEqual(readRun(jobDir(d, "own", judged(), { "limits.json": "left behind" })).run, judged());
	mkdirSync(join(d, "none"));
	assert.throws(
		() => readRun(join(d, "none")),
		/controller\.json: no such file \(the controller job writes it last\)/,
	);
	assert.throws(() => readRun(jobDir(d, "b", account(), { "controller.json": "{" })), /controller\.json: .*JSON/);
	assert.throws(
		() => readRun(jobDir(d, "c", account({ seed: -1 }))),
		/controller\.json: seed is not a whole number from 0 to 2\^53 - 1$/,
	);
	for (const [file, what] of [
		["controller.py", "controller program"],
		["actions.npz", "actions file"],
		["limits.json", "limits file"],
	]) {
		const name = file.replace(".", "\\.");
		assert.throws(
			() => readRun(jobDir(d, `no-${file}`, account(), { [file]: null })),
			new RegExp(`${name}: no such file, though .*controller\\.json names it$`),
		);
		assert.throws(
			() => readRun(jobDir(d, `other-${file}`, account(), { [file]: "another file's bytes" })),
			new RegExp(`${name} is not the ${what} .*controller\\.json names \\(its SHA-256 differs\\)$`),
		);
	}
});

test("the composition names the environment, the job's settings and the modules that ran", () => {
	const a = account();
	assert.deepEqual(controllerComposition(a), {
		robot: "gym:Pendulum-v1",
		planner: "controller",
		params: {
			hz: 20,
			late: "apply",
			max_steps: 200,
			seed: 3,
			kwargs: { g: 9.81 },
			imports: [],
			gym: "gymnasium 1.2.0",
			eval_episodes: 2,
			judge: null,
			limits: sha(LIMITS),
			limits_mode: "clamp",
		},
		modules: ["act/controller", "exec/safety"],
	});
	// exec/safety only when a limits file held the actions; the judge only when the environment judged.
	assert.deepEqual(controllerModules(a), ["act/controller", "exec/safety"]);
	assert.deepEqual(controllerModules(judged()), ["act/controller"]);
	const c = controllerComposition(judged());
	assert.deepEqual([c.modules, c.params?.judge, c.params?.limits, c.params?.limits_mode, c.robot], [
		["act/controller"],
		"env",
		null,
		null,
		"gym:rides:make",
	]); // biome-ignore format: one row
	// The program is not in it: two controllers ridden alike have one composition.
	const other = account({ controller: { ...a.controller, sha256: sha("another program") } });
	assert.deepEqual(controllerComposition(other), controllerComposition(a));
	assert.ok(!JSON.stringify(controllerComposition(a)).includes(sha(PROGRAM)));
	// What changes the ride changes it.
	for (const over of [
		{ control: { hz: 50, period_s: 0.02, late: "apply" } },
		{ control: { ...a.control, late: "drop" } },
		{ seed: 4 },
		{ max_steps: 300 },
		{ kwargs: {} },
		{ imports: ["m"] },
		{ gym: null },
		{ env: "CartPole-v1" },
		{ limits: { ...a.limits, sha256: sha("other limits") } },
		{ limits: { ...a.limits, mode: "refuse" } },
		{ evaluation: { ...a.evaluation, episodes: 3 } },
	])
		assert.notDeepEqual(controllerComposition(fields(over)), controllerComposition(a), JSON.stringify(over));
	// What the job records is in the registry and no longer planned: the provider and the state change together.
	const state = new Map(loadRegistry().map((m) => [m.id, m.state]));
	for (const ref of controllerModules(a))
		assert.ok(["partial", "exists"].includes(state.get(moduleOf(ref)) ?? "missing"), ref);
});

test("the rides are a trajectories record of act/controller, a report when judged, and a few lines of text", () => {
	const a = account();
	const record = runRecord("some/dir", a);
	assert.equal(artifactError(record), undefined);
	assert.deepEqual(
		[record.kind, record.produced_by.pipeline, record.produced_by.run, record.parents, record.body],
		["trajectories", "act/controller", join(process.cwd(), "some/dir"), [], a],
	);
	assert.deepEqual(record.produced_by.params, { hz: 20, period_s: 0.05, late: "apply", seed: 3, max_steps: 200 });
	assert.deepEqual(runRecord("d", a, ["reward-0123456789abcdef"]).parents, ["reward-0123456789abcdef"]);

	const j = judged();
	const r = controllerReport(j);
	assert.deepEqual(
		r.episodes.map((e) => [e.id, e.status, e.success, e.env_steps]),
		[
			["eval-0", "success", true, 200],
			["eval-1", "failure", false, 40],
		],
	);
	assert.deepEqual([r.totals.scored, r.totals.successes, r.totals.rate], [2, 1, 0.5]);
	assert.deepEqual(
		[r.composition.robot, r.composition.planner, r.composition.model, r.composition.modules, r.composition.params],
		["gym:rides:make", "controller", null, ["act/controller"], j.composition.params],
	);
	// A report names the limits file that held the actions where a report does, by its digest; none without one.
	assert.equal(r.composition.limits, null);
	const held = controllerReport(judged({ limits: a.limits }));
	assert.equal(held.composition.limits, sha(LIMITS));
	assert.deepEqual([held.composition.modules, held.composition.params?.limits], [["act/controller", "exec/safety"], sha(LIMITS)]); // biome-ignore format: one row
	// The report's composition is the account's own, not one built a second time from its fields.
	const named = { ...j.composition, modules: ["act/controller:named-in-the-account"] };
	assert.deepEqual(controllerReport(judged({ composition: named })).composition.modules, named.modules);
	assert.throws(
		() => controllerReport(a),
		/^Error: Pendulum-v1 reported success on 0 of 2 rides: only rides the environment judged can be a report$/,
	);
	const half = { ...j.evaluation, success_rate: null, successes: [true, null] };
	assert.throws(() => controllerReport(judged({ evaluation: half })), /reported success on 1 of 2 rides/);

	assert.equal(
		runText(a),
		[
			`Pendulum-v1: controller ${sha(PROGRAM).slice(0, 12)} at 20 Hz (a late answer is applied on the next tick), seed 3, limits ${sha(LIMITS).slice(0, 12)} (clamp)`,
			"2 episodes: mean task return -150.50, ended 1 truncated, 1 error",
			"240 ticks: 3 late (2 held), 8 clamped and 0 refused by the limits",
			`ridden with isolation waived (${WAIVER}), network open, 0.4 s`,
		].join("\n"),
	);
	assert.equal(
		runText(
			judged({
				control: { hz: 20, period_s: 0.05, late: "drop" },
				isolation: { ...a.isolation, uid: 1500, waiver: null },
			}),
		),
		[
			`rides:make: controller ${sha(PROGRAM).slice(0, 12)} at 20 Hz (a late answer is dropped), seed 3, no limits file`,
			"2 episodes: mean task return -150.50, success rate 50%, ended 2 terminated",
			"240 ticks: 3 late (2 held), 0 clamped and 0 refused by the limits",
			"ridden under uid 1500, network open, 0.4 s",
		].join("\n"),
	);
});

test("the job's arguments are checked before any interpreter starts", (t) => {
	const d = tmp(t);
	const program = join(d, "c.py");
	writeFileSync(program, PROGRAM);
	const limits = join(d, "lim.json");
	writeFileSync(limits, LIMITS);
	const base = { env: "Pendulum-v1", controller: program, hz: "20" };
	const head = ["-m", "pi_embodied_services.utils.controller_exec", "--env", "Pendulum-v1", "--out", "out"];
	assert.deepEqual(jobArgs("out", base), [...head, "--controller", program, "--hz", "20", "--late", "apply"]);
	assert.deepEqual(
		jobArgs("out", {
			...base,
			hz: "2.5e1",
			late: "drop",
			episodes: "3",
			"max-steps": "100",
			seed: "9007199254740991",
			kwargs: '{"g": 9.81}',
			limits,
			"limits-mode": "clamp",
			timeout: "30",
			import: ["m1", "m2"],
		}),
		[...head, "--controller", program, "--hz", "2.5e1", "--late", "drop", "--episodes", "3", "--max-steps", "100",
			"--seed", "9007199254740991", "--kwargs", '{"g": 9.81}', "--limits", limits, "--limits-mode", "clamp",
			"--timeout", "30", "--import", "m1", "--import", "m2"], // biome-ignore format: one list
	);
	assert.deepEqual(jobArgs("out", { ...base, limits }).slice(-2), ["--limits", limits]);
	const noStep = join(d, "control.py");
	writeFileSync(noStep, "def control(state):\n    return 0\n\nclass C:\n    def step(obs):\n        pass\n");
	const big = join(d, "big.py");
	writeFileSync(big, `${PROGRAM}${"#".repeat(PROGRAM_BYTES)}`);
	const edge = join(d, "edge.py");
	writeFileSync(edge, `${PROGRAM}${"#".repeat(PROGRAM_BYTES - PROGRAM.length)}`);
	assert.equal(jobArgs("out", { ...base, controller: edge })[7], edge);
	for (const [over, why] of [
		[{ env: " " }, "--env names no environment"],
		[{ controller: undefined }, "--controller <file> is required: the program to ride"],
		[{ controller: join(d, "nowhere.py") }, `--controller ${join(d, "nowhere.py")}: no such file`],
		[{ controller: d }, `--controller ${d}: no such file`],
		[
			{ controller: big },
			`--controller ${big} is ${PROGRAM_BYTES + PROGRAM.length} bytes; at most ${PROGRAM_BYTES} are taken`,
		],
		[
			{ controller: noStep },
			`--controller ${noStep} defines no step(obs) at its top level: a controller program is Python text whose step(obs) returns the action of one control tick`,
		],
		[{ hz: undefined }, "--hz <rate> is required: the control rate one step of the environment stands for"],
		// Forms Number() reads and Python's float refuses, or reads as no number.
		...["hz", "timeout"].flatMap((k) =>
			[
				"0",
				"-1",
				"fast",
				" ",
				"0x1",
				"0X1p3",
				"0b11",
				"",
				"Infinity",
				"NaN",
				"1e",
				"1e400",
				"1e-400",
				".",
				"1,5",
				"1_0",
			].map((v) => [{ [k]: v }, `--${k} must be a number above 0, not ${JSON.stringify(v)}`] as [object, string]),
		),
		[{ late: "skip" }, '--late must be one of apply, drop, not "skip"'],
		[{ episodes: "0" }, '--episodes must be a whole number >= 1, not "0"'],
		[{ episodes: "two" }, '--episodes must be a whole number >= 1, not "two"'],
		[{ "max-steps": "0" }, '--max-steps must be a whole number >= 1, not "0"'],
		[{ "max-steps": "1.5" }, '--max-steps must be a whole number >= 1, not "1.5"'],
		[{ seed: "-1" }, '--seed must be a whole number >= 0, not "-1"'],
		[{ seed: "0x10" }, '--seed must be a whole number >= 0, not "0x10"'],
		[
			{ seed: "9007199254740992" },
			'--seed must be at most 9007199254740991, the largest whole number a record keeps exactly, not "9007199254740992"',
		],
		[{ kwargs: "{g: 1}" }, /^--kwargs is not JSON: /],
		[{ kwargs: "[1]" }, "--kwargs must be a JSON object"],
		[{ kwargs: "null" }, "--kwargs must be a JSON object"],
		[{ "limits-mode": "clamp" }, "--limits-mode needs --limits <file>"],
		[{ limits: join(d, "nowhere.json") }, `--limits ${join(d, "nowhere.json")}: no such file`],
		[{ limits, "limits-mode": "warn" }, '--limits-mode must be one of refuse, clamp, not "warn"'],
	] as [Record<string, string | undefined>, string | RegExp][])
		assert.throws(
			() => jobArgs("out", { ...base, ...over } as Parameters<typeof jobArgs>[1]),
			{ message: why },
			JSON.stringify(over),
		);
	assert.deepEqual(jobArgs("out", { ...base, seed: "0", hz: ".5", timeout: "1e3" }).slice(-4), ["--seed", "0", "--timeout", "1e3"]); // biome-ignore format: one row
	// A top-level def however it is spaced, and nothing else that mentions step.
	writeFileSync(noStep, "import math\ndef  step (obs):\n    return 0\n");
	assert.equal(jobArgs("out", { ...base, controller: noStep })[7], noStep);
	writeFileSync(noStep, "# def step(obs):\nx = 'def step('\n");
	assert.throws(() => jobArgs("out", { ...base, controller: noStep }), /defines no step\(obs\)/);
});

test("controller-run.mjs checks, runs the job, prints the trajectories record and stores it with the report", (t) => {
	const work = tmp(t);
	// Nothing of the job may land in the operator's own ~/.pi: the script runs under a home of its own.
	const home = join(work, "home");
	mkdirSync(home);
	const store = join(work, "store");
	const program = join(work, "c.py");
	writeFileSync(program, PROGRAM);
	const limits = join(work, "lim.json");
	writeFileSync(limits, LIMITS);
	// A stand-in interpreter: records how it was called and leaves what the job leaves.
	const python = join(work, "python");
	const stub = (from: string) =>
		`#!/bin/sh\nprintf '%s\\n' "$@" > "${work}/args"\nprintf '%s' "$PYTHONPATH" > "${work}/path"\nprintf '%s' "$PI_EMBODIED_CODE_ALLOW_UNISOLATED" > "${work}/waiver"\necho noise\n[ -n "$FAIL" ] && exit "$FAIL"\nfor a; do last=$prev; prev=$a; [ "$last" = --out ] && out=$a; done\nmkdir -p "$out" && cp "${from}"/* "$out"/\n`;
	writeFileSync(python, stub(jobDir(work, "made", judged())));
	chmodSync(python, 0o755);
	const run = (args: string[], env: Record<string, string> = {}) =>
		spawnSync(process.execPath, [SCRIPT, ...args], {
			encoding: "utf8",
			env: {
				...process.env,
				HOME: home,
				PI_EMBODIED_DIRS_RECORDS: "",
				PI_EMBODIED_RL_PYTHON: "",
				PI_EMBODIED_CODE_ALLOW_UNISOLATED: "",
				PYTHONPATH: "",
				...env,
			},
		});

	const dir = join(work, "a");
	const ran = run([dir, "--env", "rides:make", "--controller", program, "--hz", "20", "--seed", "3", "--import", "rides",
		"--python", python, "--store", store], { PI_EMBODIED_RL_PYTHON: join(work, "nowhere") }); // biome-ignore format: one call
	assert.equal(ran.status, 0, ran.stderr);
	assert.deepEqual(readFileSync(join(work, "args"), "utf8").trim().split("\n"), [
		"-m", "pi_embodied_services.utils.controller_exec", "--env", "rides:make", "--out", dir, "--controller", program,
		"--hz", "20", "--late", "apply", "--seed", "3", "--import", "rides",
	]); // biome-ignore format: one list
	const services = readFileSync(join(work, "path"), "utf8");
	assert.match(services, /\/services\/$/);
	assert.ok(
		readFileSync(join(services, "pi_embodied_services/utils/controller_exec.py"), "utf8").includes("--controller"),
	);
	// The launcher sets no waiver of its own: the job sees the operator's environment as it is.
	assert.equal(readFileSync(join(work, "waiver"), "utf8"), "");
	const record = JSON.parse(ran.stdout);
	assert.equal(artifactError(record), undefined);
	assert.deepEqual(
		[record.kind, record.parents, record.produced_by.pipeline, record.produced_by.run, record.body],
		["trajectories", [], "act/controller", dir, judged()],
	);
	const [report] = listArtifacts(store, "eval_report");
	assert.equal(ran.stderr, `stored ${record.id} in ${store}\nstored ${report.id} in ${store}\n`);
	assert.deepEqual([report.parents, report.body], [[record.id], controllerReport(judged())]);
	assert.equal(report.produced_by.pipeline, "infra/eval");

	// A job that already ran: the directory alone, the store from the environment, and nothing run.
	rmSync(join(work, "args"));
	const again = run([dir, "--text"], {
		PI_EMBODIED_DIRS_RECORDS: store,
		PI_EMBODIED_RL_PYTHON: join(work, "nowhere"),
	});
	assert.equal(again.status, 0, again.stderr);
	assert.deepEqual(
		again.stderr.split("\n").map((l) => l.slice(0, 14)),
		["already stored", "already stored", ""],
	);
	assert.equal(again.stdout, `${runText(judged())}\n`);
	assert.ok(!existsSync(join(work, "args")));
	const bare = run([dir]);
	assert.deepEqual([bare.status, bare.stderr, JSON.parse(bare.stdout).id], [0, "", record.id]);

	// The interpreter and the waiver from the environment, a limits file. No verdicts, so no report.
	writeFileSync(python, stub(jobDir(work, "own", account())));
	const store2 = join(work, "store2");
	const plain = run([join(work, "b"), "--env", "Pendulum-v1", "--controller", program, "--hz", "20", "--limits", limits,
		"--limits-mode", "clamp", "--kwargs", '{"g": 9.81}', "--store", store2],
		{ PI_EMBODIED_RL_PYTHON: python, PYTHONPATH: "/elsewhere", PI_EMBODIED_CODE_ALLOW_UNISOLATED: "1" }); // biome-ignore format: one call
	assert.equal(plain.status, 0, plain.stderr);
	assert.equal(readFileSync(join(work, "path"), "utf8"), `${services}:/elsewhere`);
	assert.equal(readFileSync(join(work, "waiver"), "utf8"), "1");
	assert.deepEqual(readFileSync(join(work, "args"), "utf8").trim().split("\n").slice(12), [
		"--kwargs", '{"g": 9.81}', "--limits", limits, "--limits-mode", "clamp",
	]); // biome-ignore format: one list
	// With no report, the stored record itself carries the composition.
	const [kept] = listArtifacts(store2, "trajectories");
	assert.deepEqual((kept.body as ControllerRun).composition, controllerComposition(account()));
	assert.deepEqual((kept.body as ControllerRun).composition.modules, ["act/controller", "exec/safety"]);
	assert.deepEqual(
		listArtifacts(store2).map((a) => a.kind),
		["trajectories"],
	);
	assert.equal(plain.stderr, `stored ${JSON.parse(plain.stdout).id} in ${store2}\n`);

	// Refusals: each before the interpreter is started, with nothing printed and nothing stored.
	rmSync(join(work, "args"));
	const refused = (args: string[], why: RegExp, env: Record<string, string> = {}) => {
		const r = run(args, env);
		assert.deepEqual([r.status, r.stdout], [1, ""], r.stderr);
		assert.match(r.stderr, why);
	};
	const job = [join(work, "c"), "--env", "X", "--controller", program, "--hz", "20", "--python", python];
	refused([], /^controller-run: usage: controller-run\.mjs <dir>/);
	refused([dir, dir], /usage: controller-run\.mjs/);
	for (const [
		flag,
		value,
	] of [["controller", program], ["hz", "20"], ["late", "drop"], ["episodes", "1"], ["max-steps", "9"], ["seed", "1"],
		["kwargs", "{}"], ["limits", limits], ["limits-mode", "clamp"], ["timeout", "9"], ["import", "m"],
		["python", python]]) // biome-ignore format: one list
		refused(
			[dir, `--${flag}`, value],
			new RegExp(`^controller-run: --${flag} is the controller job's: it needs --env\\n$`),
		);
	refused([join(work, "c"), "--env", "X", "--hz", "20"], /^controller-run: --controller <file> is required/);
	refused([join(work, "c"), "--env", "X", "--controller", program], /^controller-run: --hz <rate> is required/);
	refused([...job, "--hz", "0x14"], /^controller-run: --hz must be a number above 0, not "0x14"\n$/);
	refused([...job, "--late", "skip"], /^controller-run: --late must be one of apply, drop, not "skip"\n$/);
	refused([...job, "--seed", "9007199254740993"], /^controller-run: --seed must be at most 9007199254740991, /);
	refused([...job, "--kwargs", "[]"], /^controller-run: --kwargs must be a JSON object\n$/);
	refused([...job, "--limits-mode", "clamp"], /^controller-run: --limits-mode needs --limits <file>\n$/);
	refused([...job, "--controller", limits], /^controller-run: --controller .*lim\.json defines no step\(obs\)/);
	assert.ok(!existsSync(join(work, "args")), "no refusal reached the interpreter");
	assert.ok(!existsSync(join(work, "c")));

	// The job's own refusals: a host that cannot isolate the program, and any other failure.
	refused(job, /^controller-run: the controller job exited 3: this host cannot run the program isolated, and nothing of it ran/, { FAIL: "3" }); // biome-ignore format: one call
	refused(job, /^controller-run: the controller job exited 7\n$/, { FAIL: "7" });
	refused([...job.slice(0, 7), "--python", join(work, "nowhere")], /nowhere: .*ENOENT/);
	refused([join(work, "c")], /controller\.json: no such file/);
	refused([jobDir(work, "d", judged(), { "actions.npz": null })], /actions\.npz: no such file/);
	refused(
		[jobDir(work, "e", judged(), { "controller.py": "def step(obs):\n    return 0\n" })],
		/is not the controller program/,
	);
	assert.ok(!existsSync(join(home, ".pi")), "nothing was written under the home's .pi");
});
