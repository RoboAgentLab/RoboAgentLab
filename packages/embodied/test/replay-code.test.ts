// The replay extension as the planner of a real pi session over a toy robot in code mode (../src/modes/code): run_code
// returns a program it refused, before the program ran, as no error. A recorded program the operator declined never
// ran, so a replay does not send it; a program the robot refuses at replay, where the recorded one ran, stops the replay.

import assert from "node:assert/strict";
import { mkdtempSync, realpathSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import replay from "../src/capabilities/replay/index.ts";
import { defineRobot, RESULT_ENTRY } from "../src/robot.ts";
import { codeApiReply } from "./helpers/code-api.ts";
import { withSession } from "./helpers/pi-session.ts";

/** The toy robot's primitive manifests (./fixtures/manifests/toy.json), as ./code.test.ts reads them. */
const MANIFESTS = new URL("./fixtures/manifests/", import.meta.url).pathname;

const FINISH = {
	description: "finish",
	parameters: Type.Object({ status: Type.String(), summary: Type.String() }),
	result: (p: { status: string }) => ({ content: [{ type: "text" as const, text: p.status }], details: p }),
};

/** What the operator's refusal of a program says (../src/modes/code), as the recording holds it. */
const DECLINED = "the operator declined this program; it did not run";
/** What the toy robot refuses every program with when its episode has ended (code mode's `refuse`). */
const ENDED = "Episode already ended.";

type Recorded = { code: string; said: string; details: unknown } | "finish";
/** A recorded session of one call per turn, as pi writes one: each run_code with what its result said and its details. */
function record(dir: string, turns: Recorded[]) {
	const lines: unknown[] = [
		{ type: "session", version: 3, id: "s", cwd: dir },
		{ type: "message", id: "u", parentId: null, message: { role: "user", content: "Solve." } },
	];
	let leaf = "u";
	turns.forEach((t, i) => {
		const finishing = t === "finish";
		const call = finishing
			? { type: "toolCall", id: `rec_${i}`, name: "finish", arguments: { status: "success", summary: "done" } }
			: { type: "toolCall", id: `rec_${i}`, name: "run_code", arguments: { code: t.code } };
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
				toolName: call.name,
				content: [{ type: "text", text: finishing ? "success" : t.said }],
				details: finishing ? { status: "success", summary: "done" } : t.details,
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

/**
 * A toy robot in code mode over a fake env server; `runs` gets every program the server's code.run ran. With `ended`
 * the robot refuses every program, as a robot whose episode has ended does.
 */
const codeToy =
	(runs: string[], o: { ended?: boolean } = {}) =>
	(pi: ExtensionAPI) => {
		const rpc = {
			interrupt: async () => {},
			call: async <T>(
				method: string,
				kwargs: Record<string, unknown> = {},
				_timeoutMs?: number,
				_args?: unknown[],
				_signal?: AbortSignal,
				onSent?: () => void,
			): Promise<T> => {
				onSent?.();
				if (method === "code.api") return codeApiReply("toy", kwargs.tier as string | undefined) as T;
				if (method === "code.helpers") return [] as T;
				if (method === "code.preflight") return { isolated: true, error: null } as T;
				if (method === "code.run") {
					runs.push(String(kwargs.code));
					return {
						status: "ran",
						stdout: "",
						stderr: "",
						traceback: null,
						error: null,
						result: null,
						calls: [],
						n_calls: 1,
						move_m: 0.1,
						ms: 1,
					} as T;
				}
				throw new Error(`unexpected ${method}`);
			},
		};
		defineRobot(pi, {
			name: "toy",
			manifest: "toy",
			task: [],
			keepImages: 1,
			start: async () => ["move_to"],
			result: () => ({}),
			finish: FINISH,
			code: {
				rpc: () => rpc,
				instruction: () => "put the cube in the bowl",
				refuse: () => (o.ended ? ENDED : undefined),
				observe: async () => ({ content: [{ type: "text", text: '{"step": 1}' }], details: { step: 1 } }),
			},
		});
	};

/** Replay `turns` over the code-mode toy: the programs code.run ran, what the replay said, and the robot's result row. */
async function replayed(turns: Recorded[], o: { ended?: boolean } = {}) {
	const base = realpathSync(mkdtempSync(join(tmpdir(), "replay-code-")));
	const runs: string[] = [];
	// Set for this session only: a process shared with other test files keeps its own manifests.
	const manifests = process.env.PI_EMBODIED_MANIFESTS;
	process.env.PI_EMBODIED_MANIFESTS = MANIFESTS;
	try {
		const file = record(base, turns);
		return await withSession(
			base,
			[codeToy(runs, o), replay],
			async ({ session, runtime }) => {
				const planner = runtime.getModel("replay", "session");
				assert.ok(planner, "the replay provider's model is registered");
				await session.setModel(planner);
				await session.prompt("Replay the session.");
				await session.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
				const texts = (m: { content: { type: string; text?: string }[] }) =>
					m.content.map((c) => (c.type === "text" ? c.text : "")).join("");
				const rows = (session.sessionManager.getEntries() as { type: string; customType?: string; data?: any }[])
					.filter((e) => e.type === "custom" && e.customType === RESULT_ENTRY)
					.map((e) => e.data);
				return {
					runs,
					said: session.messages.flatMap((m) => (m.role === "assistant" ? texts(m).split("\n") : [])),
					row: rows.at(-1) as Record<string, unknown> | undefined,
				};
			},
			{ flags: { code: true, replay: file } },
		);
	} finally {
		if (manifests === undefined) delete process.env.PI_EMBODIED_MANIFESTS;
		else process.env.PI_EMBODIED_MANIFESTS = manifests;
		rmSync(base, { recursive: true, force: true });
	}
}

const ran = (code: string): Recorded => ({
	code,
	said: 'run_code: {"status": "ran"}',
	details: { step: 1, status: "ran", run: { status: "ran" } },
});

test("a real session in code mode: a recorded program the operator declined never ran, and the replay does not send it", async () => {
	const declined: Recorded = {
		code: "move_to([0.9, 0, 0.3])",
		said: DECLINED,
		details: { status: "error", error: DECLINED },
	};
	const out = await replayed([ran("move_to([0.1, 0, 0.3])"), declined, "finish"]);
	assert.deepEqual(out.runs, ["move_to([0.1, 0, 0.3])"]);
	assert.ok(
		out.said.includes(`replay: skipped run_code (it never ran in the recording: ${DECLINED})`),
		out.said.join("\n"),
	);
	assert.equal(out.row?.claimed, "success");
});

test("a real session in code mode: a program the robot refuses at replay, as no error, where the recorded one ran, stops the replay and nothing is claimed", async () => {
	const out = await replayed([ran("move_to([0.1, 0, 0.3])"), ran("move_to([0.2, 0, 0.3])"), "finish"], {
		ended: true,
	});
	assert.deepEqual(out.runs, []);
	assert.deepEqual(out.said.slice(-2), [
		`replay: run_code failed: ${ENDED}; it succeeded in the recording`,
		"Replay stopped: a call's outcome diverged from the recording's; no further recorded motion is sent (1 of 3 turns replayed).",
	]);
	assert.equal(out.row?.claimed, null);
});
