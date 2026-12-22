// One isolated OXS process holds the live task for every manipulation panel.
import { randomUUID } from "node:crypto";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import type { NdArray, RpcClient } from "../../infra/rpc.ts";
import type { ServiceOptions } from "../../infra/service-process.ts";
import { loadManifest } from "../../primitives/manifest.ts";
import { ARM, DUAL, GRIPPERS, KEYS, MOVES, parseSteps, ROTATES } from "../gumi/index.ts";
import { oxs, type Profile, profilesAt } from "./profiles.ts";

export { oxs, type Profile };

export type Frame = {
	rgb: string;
	arms: Record<
		string,
		{ xyz: number[]; q: number[]; opening: number; pads: { force: number }[]; peakPads?: { force: number }[] }
	>;
	controls: { grip: boolean; rotation: boolean; joints: boolean };
	assignment?:
		| { kind: "puzzle"; pattern: number[][] }
		| { kind: "scene"; inDrawer: boolean; drawerOpen: boolean; windowOpen: boolean; unlocked: boolean[] }
		| { kind: "cube"; stack: boolean; swap: boolean };
	step: number;
	budget?: {
		adaptive: boolean;
		native: number;
		limit: number;
		extra: number;
		successWithinLimit: boolean | null;
	};
	reward: number | null;
	images: Record<string, string>;
	message?: string;
	objects: Record<string, number[]>;
	ended: boolean;
	success: boolean | null;
	/** Whether any step of this episode reported success. */
	successEver?: boolean;
};
export type Snapshot = { version: number; frame: Frame };
export type Body = Record<string, unknown>;

export const services = resolve(
	process.env.PI_EMBODIED_SERVICES || fileURLToPath(new URL("../../../../../services", import.meta.url)),
);
const sources = profilesAt(services);
export const { catalog, installed } = sources;

export function vocabulary(frame: Frame) {
	return [...MOVES, ...(frame.controls.grip ? GRIPPERS : []), ...(frame.controls.rotation ? ROTATES : [])];
}

export function translate(command: Body, frame: Frame) {
	if (command.type === "units") throw new Error("Send a GUMI command");
	if (command.type !== "gumi") return command;
	const arms = Object.keys(frame.arms);
	const steps = parseSteps(command, arms, vocabulary(frame));
	return { type: "units", steps, mm: command.mm, degrees: command.degrees };
}

export type FrameSink = (image: NdArray) => void;
export class Session {
	readonly id = randomUUID();
	readonly profile: Profile;
	readonly seed: number;
	private rpc?: RpcClient;
	private current?: Snapshot;
	private readonly record?: FrameSink;

	constructor(profile: Profile, seed: number, record?: FrameSink) {
		if (!catalog.includes(profile) || !installed(profile)) throw new Error("Local OXS profile unavailable");
		if (!Number.isInteger(seed) || seed < 0 || seed > 2147483647) throw new Error("Invalid seed");
		this.profile = profile;
		this.record = record;
		this.seed = seed;
	}

	// robot.serve owns the worker, RPC token, interrupts and shutdown.
	async start(serve: (options: ServiceOptions) => Promise<RpcClient>, interactive = false) {
		if (this.rpc) throw new Error("Already started");
		const { profile, seed } = this;
		const cmd = sources.command(profile);
		const rpc = await serve({
			python: cmd.python,
			args: [
				...cmd.args,
				"-m",
				"pi_embodied_services.robots.gym_bridge.manipulation.env_server",
				profile.id,
				String(seed),
				...(interactive ? ["--interactive"] : []),
			],
			cwd: oxs,
			env: { PATH: "/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin", LANG: "en_US.UTF-8" },
			log: (port) => join(tmpdir(), `pi-embodied-manipulation-${profile.id}-${port}.log`),
			readyMs: 90000,
		});
		const meta = await rpc.call<Profile & { seed: number }>("env.get_env_meta");
		if (
			meta.id !== profile.id ||
			meta.slug !== profile.slug ||
			meta.driver !== profile.driver ||
			meta.task !== profile.task ||
			meta.seed !== seed
		) {
			throw new Error("Task or seed does not match the requested simulation");
		}
		const desc = await rpc.call<{
			robot: string;
			manifest_digest: string;
			contract: { version: number; missing: string[] };
		}>("env.describe");
		if (
			desc.robot !== "manipulation" ||
			desc.manifest_digest !== loadManifest("manipulation").digest ||
			desc.contract.version !== 1 ||
			desc.contract.missing.length
		) {
			throw new Error("The local service and pi have incompatible manipulation manifests");
		}
		this.rpc = rpc;
		this.current = await rpc.call<Snapshot>("env.reset", { seed });
		return this.snapshot();
	}
	async poses(names?: string[], signal?: AbortSignal) {
		if (!this.rpc) throw new Error("No active simulation");
		return this.rpc.call("env.ground_truth_poses", { names: names ?? null }, 15000, [], signal);
	}

	get lastFrame() {
		return this.current?.frame;
	}
	snapshot() {
		const current = this.current;
		if (!current || !this.rpc) throw new Error("No active observation");
		const arms = Object.keys(current.frame.arms);
		return {
			...current,
			id: this.id,
			profile: this.profile,
			seed: this.seed,
			keys: arms.length === DUAL.length ? KEYS.dual : { [ARM]: KEYS.single },
			vocabulary: vocabulary(current.frame),
		};
	}

	async send(body: Body, signal?: AbortSignal) {
		const { rpc, current } = this;
		if (!rpc || !current || body.id !== this.id) throw new Error("Session changed. Refresh the panel.");
		let result: Snapshot;
		if (body.op === "observe") {
			const args: Body = { cloud: body.cloud === true, wide_wrist: body.wide_wrist === true };
			if (body.sensor !== undefined) {
				if (body.version !== current.version || typeof body.sensor !== "string")
					throw new Error("Sensor observation has changed");
				args.sensor = body.sensor;
				args.version = current.version;
			}
			result = await rpc.call<Snapshot>("env.gui_observe", args, 120000, [], signal);
		} else {
			if (body.op !== "action" || body.version !== current.version)
				throw new Error("Stale input. Refresh the panel.");
			if (!body.action || typeof body.action !== "object" || Array.isArray(body.action))
				throw new Error("Invalid command");
			const action = translate(body.action as Body, current.frame);
			result = await rpc.call<Snapshot>(
				"env.step",
				{
					version: current.version,
					action,
					record: !!this.record,
					cloud: body.cloud === true,
					wide_wrist: body.wide_wrist === true,
				},
				120000,
				[],
				signal,
			);
		}
		if (this.rpc !== rpc) throw new Error("Episode changed");
		this.current = result;
		if (this.record && body.op === "action") {
			// Bound each RPC response even for a long GUMI queue. Only the native
			// frames belong in the video, excluding camera changes and polls.
			const count = result.frame.step - current.frame.step;
			for (let offset = 0; offset < count; ) {
				const frames = await rpc.call<NdArray[]>(
					"env.gui_frames",
					{ version: result.version, offset },
					30000,
					[],
					signal,
				);
				if (!frames.length || offset + frames.length > count)
					throw new Error("Unexpected number of simulator video frames");
				for (const frame of frames) this.record(frame);
				offset += frames.length;
			}
		}
		return this.snapshot();
	}

	close() {
		this.rpc = undefined;
	}
}
