/**
 * The Mac simulation surface. Both a pi episode and the operator-only launcher
 * register this robot. Web inputs are manual primitive calls, serialized with
 * the agent's tools by defineRobot. In a planner's episode the page may move
 * the robot only while the agent is idle; each such move is marked in the
 * video, told to the agent as the dashboard's operator message, and counted
 * in the result (manual_steps).
 */
import type { ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { Type } from "typebox";
import { MANUAL_ENTRY } from "../../capabilities/dashboard/index.ts";
import { command } from "../../capabilities/manipulation/action.ts";
import { compatible, panelPath, panels } from "../../capabilities/manipulation/originals.ts";
import { type Connection, listen } from "../../capabilities/manipulation/server.ts";
import { type Body, catalog, type FrameSink, type Profile, Session } from "../../capabilities/manipulation/session.ts";
import { trackFlags } from "../../infra/params.ts";
import { NOTE_EVENT, type VideoNote } from "../../observation/video.ts";
import { defineRobot, PRIMITIVES_EVENT, type PrimitivesHandle } from "../../robot.ts";
import { StringEnum } from "../../string-enum.ts";

const OBSERVE = "gui_observe";
const ACTION = "gui_action";
type Config = {
	profile: Profile;
	seed: number;
	onFrame?: FrameSink;
	interactive?: boolean;
	onConnect: (connection: Connection) => void;
};
type State = ReturnType<Session["snapshot"]>;

function present(s: State) {
	const { frame: f, version, profile, seed } = s;
	const details = {
		version,
		task: profile.task,
		seed,
		step: f.step,
		budget: f.budget,
		success: f.success,
		ended: f.ended,
		reward: f.reward,
		arms: f.arms,
		controls: f.controls,
		available_units: s.vocabulary,
		image_order: ["head", ...Object.keys(f.images)],
		feedback: f.message || undefined,
	};
	return {
		content: [
			{ type: "text" as const, text: JSON.stringify(details) },
			...[f.rgb, ...Object.values(f.images)].map((url) => ({
				type: "image" as const,
				mimeType: "image/jpeg",
				data: url.split(",")[1],
			})),
		],
		details,
	};
}

export function mount(pi: ExtensionAPI, config?: Config) {
	trackFlags(pi);
	pi.registerFlag("task", {
		type: "string",
		default: config?.profile.id ?? "panda",
		description: `Local manipulation profile: ${catalog.map((p) => p.id).join(", ")}`,
	});
	pi.registerFlag("seed", {
		type: "string",
		default: String(config?.seed ?? 2),
		description: "Simulation reset seed",
	});
	pi.registerFlag("gui", {
		type: "string",
		default: "gumi",
		description: `Initial manipulation GUI: ${panels.map((p) => p.id).join(", ")}`,
	});
	const initialGui = () => String(pi.getFlag("gui") ?? "gumi");
	let session: Session | undefined;
	let handle: PrimitivesHandle | undefined;
	let dashboard: Awaited<ReturnType<typeof listen>> | undefined;
	/** The planner's session (undefined under the operator-only launcher) and the page's moves in it. */
	let agent: ExtensionContext | undefined;
	let manualSteps = 0;
	const name = "manipulation";
	pi.events.on(PRIMITIVES_EVENT, (data) => {
		const candidate = data as PrimitivesHandle;
		if (candidate.robot === name) handle = candidate;
	});
	function connected() {
		if (!session) throw new Error("No active simulation");
		return session;
	}
	function connection(active: Session): Connection {
		return {
			session: active,
			dispose: () => active.close(),
			async execute(input: Body) {
				if (active !== session || input.id !== active.id) throw new Error("Episode changed. Refresh the panel.");
				if (!handle) throw new Error("Robot is starting");
				if (input.op === "action") {
					if (agent && !agent.isIdle())
						throw new Error("The agent is running. Interrupt it before moving the robot.");
					const call = handle.prepare(ACTION, {
						version: input.version,
						action: input.action,
						cloud: input.cloud === true,
						wide_wrist: input.wide_wrist === true,
					});
					if (!agent) await call();
					else {
						pi.events.emit(NOTE_EVENT, { actor: "human", action: ACTION } satisfies VideoNote);
						let ok = true;
						try {
							await call();
						} catch (error) {
							ok = false;
							throw error;
						} finally {
							pi.events.emit(NOTE_EVENT, { actor: null } satisfies VideoNote);
							if (ok) manualSteps++;
							pi.sendMessage(
								{
									customType: MANUAL_ENTRY,
									content: `The operator called the robot tool ${ACTION} by hand on the page (${ok ? "ok" : "failed"}): ${JSON.stringify(input.action)}. Read ${OBSERVE} before the next motion.`,
									display: true,
									details: { name: ACTION, args: { action: input.action }, ok, timestamp: Date.now() / 1000 },
								},
								agent.isIdle() ? undefined : { deliverAs: "steer" },
							);
						}
					}
				} else if (input.op === "observe") {
					const args: Body = { cloud: input.cloud === true, wide_wrist: input.wide_wrist === true };
					if (input.sensor !== undefined) {
						args.sensor = input.sensor;
						args.version = input.version;
					}
					await handle.prepare(OBSERVE, args)();
				} else throw new Error("Unknown command");
				return active.snapshot();
			},
		};
	}
	const robot = defineRobot(pi, {
		name,
		manifest: name,
		task: ["task", "seed"],
		// One observation: the head view, up to two wrist or top views, and one more (a detail view or a second arm).
		keepImages: 4,
		video: true,
		groundTruth: (names) => connected().poses(names, robot.signal),
		async start(ctx) {
			const profile = catalog.find((p) => p.id === robot.task.task);
			if (!profile) throw new Error(`Unknown manipulation task ${robot.task.task}`);
			const path = config ? "" : panelPath(profile, initialGui());
			const seed = Number(robot.task.seed);
			agent = config ? undefined : ctx;
			manualSteps = 0;
			session = new Session(profile, seed, config ? config.onFrame : robot.video.frame);
			try {
				await session.start(robot.serve, config?.interactive);
				const room = connection(session);
				if (config) config.onConnect(room);
				else {
					dashboard = await listen(Number(process.env.RAL_GUI_PORT || 0), { mode: "attached", attached: room });
					const text = `Manipulation · ${dashboard.url}${path}`;
					if (ctx.hasUI) ctx.ui.notify(text, "info");
					else console.error(text);
				}
			} catch (e) {
				session.close();
				session = undefined;
				throw e;
			}
			return [OBSERVE, ACTION, "finish"];
		},
		async stop() {
			handle = undefined;
			await dashboard?.stop();
			dashboard = undefined;
			session?.close();
			session = undefined;
		},
		prompt: () =>
			"Control " +
			connected().profile.task +
			" in its native simulator. Read gui_observe first. Use only the returned control capabilities. Pass its version to gui_action. Stop when ended. Only the native simulator can report success.",
		status: () => {
			const s = connected();
			const f = s.lastFrame;
			return { language: s.profile.task, step: f?.step ?? 0, solved: f?.success === true };
		},
		result: () => {
			const f = session?.lastFrame;
			return {
				task: robot.task.task,
				seed: Number(robot.task.seed),
				native_task: session?.profile.task,
				env_steps: f?.step ?? 0,
				budget: f?.budget,
				success: f?.success ?? false,
				success_known: f?.success != null,
				// Whether the simulator reported success at any step (a task that does not end on success can lose it again).
				success_once: f?.successEver ?? null,
				manual_steps: manualSteps,
				ended: f?.ended ?? null,
			};
		},
		finish: {
			description: "Finish the episode. Your assessment is independent of the simulator's judgement.",
			parameters: Type.Object({ status: StringEnum(["success", "failure"] as const), summary: Type.String() }),
			result: (params) => ({ content: [{ type: "text", text: "Episode finished." }], details: params }),
		},
	});
	robot.tool(
		OBSERVE,
		"Read the current frame, robot pose, controls and observation version.",
		Type.Object({
			cloud: Type.Optional(Type.Boolean()),
			wide_wrist: Type.Optional(Type.Boolean()),
			sensor: Type.Optional(Type.String()),
			version: Type.Optional(Type.Integer()),
		}),
		async (params) => {
			const active = connected();
			return present(await active.send({ ...params, op: "observe", id: active.id }, robot.signal));
		},
	);
	robot.tool(
		ACTION,
		"Apply one GUI operation to this revision of the simulation. Read gui_observe for the next revision. Jog uses millimetres, waypoint uses metres.",
		Type.Object({
			version: Type.Integer({ minimum: 0 }),
			action: command,
			cloud: Type.Optional(Type.Boolean()),
			wide_wrist: Type.Optional(Type.Boolean()),
		}),
		async (params) => {
			const active = connected();
			return present(await active.send({ ...params, op: "action", id: active.id }, robot.signal));
		},
	);
	if (!config)
		pi.registerCommand("manipulation", {
			description: "Link to this episode’s GUI. Optionally provide a panel ID.",
			getArgumentCompletions(prefix) {
				const task = session?.profile;
				if (!task) return null;
				return panels
					.filter((p) => compatible(p.id, task.driver, task.id) && p.id.startsWith(prefix.trim()))
					.map((p) => ({ value: p.id, label: p.id, description: p.name }));
			},
			handler: async (args, ctx) => {
				if (!dashboard || !session) {
					ctx.ui.notify("No active manipulation task", "warning");
					return;
				}
				try {
					ctx.ui.notify(dashboard.url + panelPath(session.profile, args.trim() || initialGui()), "info");
				} catch (error) {
					ctx.ui.notify(error instanceof Error ? error.message : String(error), "warning");
				}
			},
		});
}

export default function manipulation(pi: ExtensionAPI) {
	mount(pi);
}
