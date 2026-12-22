/**
 * Model-free SDK host for a manual session. No prompt is sent. Only the
 * manipulation robot loads. No personal configuration, tools or API keys.
 */
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import {
	type AgentSession,
	createAgentSession,
	DefaultResourceLoader,
	ModelRuntime,
	SessionManager,
	SettingsManager,
} from "@earendil-works/pi-coding-agent";
import { mount } from "../../robots/manipulation/index.ts";
import type { Connection } from "./server.ts";
import type { FrameSink, Profile } from "./session.ts";

export async function openWithPi(
	profile: Profile,
	seed: number,
	onFrame?: FrameSink,
	interactive = false,
): Promise<Connection> {
	const dir = mkdtempSync(join(tmpdir(), "ral-manipulation-"));
	let pi: AgentSession | undefined, attached: Connection | undefined;
	const dispose = async () => {
		try {
			if (pi) await pi.extensionRunner.emit({ type: "session_shutdown", reason: "quit" });
		} finally {
			pi?.dispose();
			pi = undefined;
			await attached?.dispose();
			attached = undefined;
			rmSync(dir, { recursive: true, force: true });
		}
	};
	try {
		const settingsManager = SettingsManager.inMemory();
		const options = { cwd: dir, agentDir: dir, settingsManager };
		const resourceLoader = new DefaultResourceLoader({
			...options,
			noSkills: true,
			noExtensions: true,
			noContextFiles: true,
			noPromptTemplates: true,
			noThemes: true,
			extensionFactories: [
				(api) =>
					mount(api, {
						profile,
						seed,
						onFrame,
						interactive,
						onConnect: (room) => {
							attached = room;
						},
					}),
			],
		});
		await resourceLoader.reload();
		const modelRuntime = await ModelRuntime.create({
			modelsPath: null,
			authPath: join(dir, "auth.json"),
			allowModelNetwork: false,
		});
		const result = await createAgentSession({
			...options,
			modelRuntime,
			resourceLoader,
			noTools: "builtin",
			sessionManager: SessionManager.inMemory(dir),
		});
		pi = result.session;
		let failure = "";
		await pi.bindExtensions({
			onError: (e) => {
				failure = e.error;
			},
		});
		if (!attached || !pi.getActiveToolNames().includes("gui_action"))
			throw new Error(failure || "pi could not activate the manipulation robot");
		return { ...attached, dispose };
	} catch (e) {
		await dispose();
		throw e;
	}
}
