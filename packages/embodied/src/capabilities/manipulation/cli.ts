// Run with Node's built-in TypeScript support; no model account or robot server.
import { execFile } from "node:child_process";
import { openWithPi } from "./operator.ts";
import { prepare } from "./originals.ts";
import { createDashboard, listen } from "./server.ts";
import type { Profile } from "./session.ts";

const launch = (profile: Profile, seed: number, interactive: boolean) =>
	openWithPi(profile, seed, undefined, interactive);

if (process.argv.includes("--prepare")) {
	await prepare();
	console.log("All pinned layout sources verified.");
} else if (process.argv[2] === "--socket") {
	// The local LaunchAgent checked this listening socket before handing it off.
	const fd = Number(process.argv[3]);
	if (process.platform !== "darwin" || !Number.isInteger(fd) || fd < 3) throw new Error("Invalid launchd socket");
	const app = createDashboard({ mode: "manual", open: launch });
	const idle = setTimeout(app.stop, 30 * 60_000);
	app.server.on("request", () => idle.refresh());
	app.server.once("close", () => clearTimeout(idle));
	app.server.listen({ fd });
	process.once("SIGINT", app.stop);
	process.once("SIGTERM", app.stop);
} else {
	const app = await listen(Number(process.env.RAL_GUI_PORT || 18741), { mode: "manual", open: launch });
	console.log(`RoboAgentLab · Manipulation   ${app.url}/gallery`);
	if (process.argv.includes("--open") && process.platform === "darwin")
		execFile("/usr/bin/open", [`${app.url}/gallery`], (err) => {
			if (err) console.warn(err.message);
		});
	process.once("SIGINT", app.stop);
	process.once("SIGTERM", app.stop);
}
