// The replay extension as the planner of a real pi session over the real MetaWorld robot (../src/robots/metaworld) with
// its persistent policy (--policy-store, ../src/capabilities/policy), over a fake env server: a recorded policy_goal
// hands the goal to a policy that chooses each move with the session's model while it runs, and a replay runs none.

import assert from "node:assert/strict";
import { existsSync, mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fauxAssistantMessage, fauxToolCall } from "@earendil-works/pi-ai/providers/faux";
import replay from "../src/capabilities/replay/index.ts";
import { RESULT_ENTRY } from "../src/robot.ts";
import metaworld, { VIEW_SETUP } from "../src/robots/metaworld/index.ts";
import { withSession } from "./helpers/pi-session.ts";
import { f32, fakeEnv, rgb } from "./sim-stub.ts";

/** A fake reach-v3 server: solved after two moves (as ./policy-metaworld.test.ts's). */
async function fakeReach() {
	const world = { moves: 0 };
	const solved = () => world.moves >= 2;
	const obs = () => ({
		agentview: rgb(),
		wrist: rgb(),
		tcp_pos: f32([0, 0.6, 0.2]),
		gripper_width: 0.09,
		obs: f32([0]),
	});
	const env = await fakeEnv((c) => {
		if (c.method === "env.get_env_meta")
			return {
				task: "reach-v3",
				seed: 0,
				metaworld: "3.1.1",
				workspace: { min: [0, 0, 0], max: [1, 1, 1] },
				...VIEW_SETUP,
			};
		if (c.method === "env.reset") return [obs(), {}];
		if (c.method === "env.get_task_language") return "reach the goal";
		if (c.method === "env.render_camera") return rgb();
		if (c.method === "env.state")
			return {
				tcp_pos: [0, 0.6, 0.2],
				gripper_width: 0.09,
				gripper_command: "open",
				success_once: solved(),
				info: { success: solved() },
			};
		if (c.method === "env.move_delta") {
			world.moves++;
			const frame = { ...obs(), action: f32([0, 0, 0, 1]), success: solved() };
			return {
				ok: true,
				final_tcp_pos: [0, 0.6, 0.2],
				final_error_m: 0,
				moved_m: [0.02, 0, 0],
				gripper: "open",
				gripper_width: 0.09,
				steps_used: 2,
				frames: [frame, frame],
				info: { success: solved() },
			};
		}
		return undefined;
	});
	return { ...env, world };
}

/**
 * The requests to the session's model that are not turns of the session's own loop (another session id, as the
 * policy's), logged at the model registry every request of the session goes through.
 */
function outsideTheLoop(
	session: { sessionManager: { getSessionId(): string } },
	runtime: { streamSimple: (m: any, c: any, o: any) => unknown },
) {
	const outside: string[] = [];
	const own = session.sessionManager.getSessionId();
	const streamSimple = runtime.streamSimple.bind(runtime);
	runtime.streamSimple = (m: any, c: any, o: any) => {
		if (o?.sessionId !== own) outside.push(`${m.provider}/${m.id}`);
		return streamSimple(m, c, o);
	};
	return outside;
}

const GOAL = { goal_id: "reach-001", goal: "Complete the current MetaWorld reach task", event_id: "start" };

/**
 * A recorded MetaWorld session whose planner handed the task to the policy and then finished, shaped as a session of
 * the policy's own run: the policy moved twice inside policy_goal, and the goal succeeded.
 */
function record(dir: string) {
	const receipt = { receipt: { status: "completed" }, goal: { id: GOAL.goal_id, status: "success" }, actions: 2 };
	const turns = [
		{ name: "policy_goal", arguments: GOAL, text: JSON.stringify(receipt), details: receipt },
		{
			name: "finish",
			arguments: { status: "success", summary: "The policy reached the goal." },
			text: "Episode finished (success=true).",
			details: { status: "success", summary: "The policy reached the goal." },
		},
	];
	const lines: unknown[] = [
		{ type: "session", version: 3, id: "s", cwd: dir },
		{ type: "message", id: "u", parentId: null, message: { role: "user", content: "Solve." } },
	];
	let leaf = "u";
	turns.forEach((t, i) => {
		const call = { type: "toolCall", id: `rec_${i}`, name: t.name, arguments: t.arguments };
		lines.push({
			type: "message",
			id: `a${i}`,
			parentId: leaf,
			message: { role: "assistant", content: [call], stopReason: "toolUse", durationMs: 900 },
		});
		lines.push({
			type: "message",
			id: `r${i}`,
			parentId: `a${i}`,
			message: {
				role: "toolResult",
				toolCallId: call.id,
				toolName: t.name,
				content: [{ type: "text", text: t.text }],
				details: t.details,
				isError: false,
				durationMs: 5,
			},
		});
		leaf = `r${i}`;
	});
	const file = join(dir, "recorded.jsonl");
	writeFileSync(file, `${lines.map((l) => JSON.stringify(l)).join("\n")}\n`);
	return file;
}

test("a real session: a recorded policy_goal is not sent, the replay stops before it, nothing is claimed and the policy's store is left as it was", async () => {
	const env = await fakeReach();
	const base = realpathSync(mkdtempSync(join(tmpdir(), "replay-policy-")));
	const store = join(base, "reach.sqlite");
	try {
		const file = record(base);
		const out = await withSession(
			base,
			[metaworld, replay],
			async ({ session, runtime }) => {
				const outside = outsideTheLoop(session, runtime);
				const planner = runtime.getModel("replay", "session");
				assert.ok(planner, "the replay provider's model is registered");
				await session.setModel(planner);
				await session.prompt("Replay the session.");
				await session.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
				const texts = (m: { content: { type: string; text?: string }[] }) =>
					m.content.map((c) => (c.type === "text" ? c.text : "")).join("");
				return {
					outside,
					results: session.messages.flatMap((m) => (m.role === "toolResult" ? [m.toolName] : [])),
					said: session.messages.flatMap((m) => (m.role === "assistant" ? texts(m).split("\n") : [])),
					row: (session.sessionManager.getEntries() as { type: string; customType?: string; data?: any }[])
						.filter((e) => e.type === "custom" && e.customType === RESULT_ENTRY)
						.map((e) => e.data)
						.at(-1),
				};
			},
			{
				flags: {
					"env-url": env.url,
					task: "reach-v3",
					units: "false",
					code: "false",
					"policy-store": store,
					replay: file,
				},
			},
		);
		assert.deepEqual(out.results, []);
		assert.deepEqual(out.outside, [], "nothing asked the session's model outside its loop");
		assert.equal(
			out.said.at(-1),
			"Replay stopped at the recording's policy_goal: its policy chooses each move with the session's model while it runs, and a replay runs none; no further recorded motion is sent (0 of 2 turns replayed).",
		);
		assert.equal(env.world.moves, 0);
		assert.equal(env.calls.filter((c) => c.method === "env.move_delta").length, 0);
		assert.equal(out.row?.claimed, null);
		assert.equal(existsSync(store), false, "the policy's store was never opened");
	} finally {
		env.close();
		rmSync(base, { recursive: true, force: true });
	}
});

const call = (name: string, args: Parameters<typeof fauxToolCall>[1] = {}) =>
	fauxAssistantMessage(fauxToolCall(name, args), { stopReason: "toolUse" });

test("a real session: a policy's run, recorded and replayed with its own store, is not replayed as a claim: the replay stops before policy_goal", async () => {
	const base = realpathSync(mkdtempSync(join(tmpdir(), "replay-policy-")));
	const store = join(base, "reach.sqlite");
	const flags = { task: "reach-v3", units: "false", code: "false", "policy-store": store };
	try {
		// The recording: the planner hands the task to the policy, which moves twice and succeeds, then finishes.
		const recorded = await fakeReach();
		const file = await withSession(
			base,
			[metaworld],
			async ({ session, faux }) => {
				faux.setResponses([
					call("policy_goal", GOAL),
					call("policy_observe"),
					call("policy_act", { tool: "move_delta", arguments: { delta_xyz: [0.02, 0, 0] } }),
					call("policy_observe"),
					call("policy_act", { tool: "move_delta", arguments: { delta_xyz: [0.02, 0, 0] } }),
					call("policy_observe"),
					call("policy_finish", { status: "success", summary: "Reached." }),
					call("finish", { status: "success", summary: "The policy reached the goal." }),
				]);
				await session.prompt("Solve.");
				const path = join(base, "recorded.jsonl");
				const lines = [session.sessionManager.getHeader(), ...session.sessionManager.getEntries()];
				writeFileSync(path, `${lines.map((l) => JSON.stringify(l)).join("\n")}\n`);
				return path;
			},
			{ flags: { ...flags, "env-url": recorded.url } },
		).finally(recorded.close);
		assert.equal(recorded.world.moves, 2);
		// The replay, with the recorded run's store: the policy would answer the goal from it, with no move.
		const env = await fakeReach();
		const out = await withSession(
			base,
			[metaworld, replay],
			async ({ session, runtime }) => {
				const outside = outsideTheLoop(session, runtime);
				const planner = runtime.getModel("replay", "session");
				assert.ok(planner, "the replay provider's model is registered");
				await session.setModel(planner);
				await session.prompt("Replay the session.");
				await session.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
				return {
					outside,
					results: session.messages.flatMap((m) => (m.role === "toolResult" ? [m.toolName] : [])),
					said: session.messages.flatMap((m) =>
						m.role === "assistant"
							? m.content
									.map((c) => (c.type === "text" ? c.text : ""))
									.join("")
									.split("\n")
							: [],
					),
					row: (session.sessionManager.getEntries() as { type: string; customType?: string; data?: any }[])
						.filter((e) => e.type === "custom" && e.customType === RESULT_ENTRY)
						.map((e) => e.data)
						.at(-1),
				};
			},
			{ flags: { ...flags, "env-url": env.url, replay: file } },
		).finally(env.close);
		assert.deepEqual(out.results, []);
		assert.deepEqual(out.outside, [], "nothing asked the session's model outside its loop");
		assert.equal(
			out.said.at(-1),
			"Replay stopped at the recording's policy_goal: its policy chooses each move with the session's model while it runs, and a replay runs none; no further recorded motion is sent (0 of 2 turns replayed).",
		);
		assert.equal(env.world.moves, 0);
		assert.equal(out.row?.claimed, null);
	} finally {
		rmSync(base, { recursive: true, force: true });
	}
});
