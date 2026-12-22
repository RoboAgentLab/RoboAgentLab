// Loopback-only simulator dashboard for the pi-embodied package.
import { existsSync, readFileSync } from "node:fs";
import { createServer, type IncomingMessage } from "node:http";
import { join } from "node:path";
import { examples, gallery, goals, shell } from "./gallery.ts";
import { compatible, credits, nativeJoints, panelPage, panels, previews } from "./originals.ts";
import { practiceFrame, practicePage, practiceTasks } from "./robopanda.ts";
import { type Body, catalog, installed, type Profile, type Session } from "./session.ts";

import { parseTrace, replayStep } from "./trace.ts";

// Only expose recordings listed by the extension or tied to a registered task.
const demoFiles = new Map(examples.map(({ id }) => [id, new URL(`./examples/${id}.json`, import.meta.url)]));
function comparison(profile: Profile) {
	const id = `compare-${profile.id}`;
	const file = new URL(`./examples/compare/${profile.id}.json`, import.meta.url);
	return existsSync(file) ? { id, file } : undefined;
}

async function payload(req: IncomingMessage, limit: number) {
	let body = "";
	req.setEncoding("utf8");
	for await (const chunk of req) {
		body += chunk;
		if (body.length > limit) throw new Error("Command too large");
	}
	const request: unknown = JSON.parse(body);
	if (!request || typeof request !== "object" || Array.isArray(request)) throw new Error("Invalid request");
	return request as Body;
}

export type Connection = {
	session: Session;
	execute: (command: Body) => Promise<ReturnType<Session["snapshot"]>>;
	dispose: () => void | Promise<void>;
};
type Source =
	| { mode: "manual"; open: (profile: Profile, seed: number, interactive: boolean) => Promise<Connection> }
	| { mode: "attached"; attached: Connection };
export const catalogResponse = (bound?: Session) => ({
	app: "RoboAgentLab",
	examples: bound ? [] : examples,
	mode: bound ? "attached" : "manual",
	seed: bound?.seed,
	panels,
	profiles: (bound ? [bound.profile] : catalog).map((p) => ({
		...p,
		goal: goals[p.id],
		installed: installed(p),
		nativeJoints: nativeJoints(p.driver),
		comparison: bound ? undefined : comparison(p)?.id,
		panels: panels.filter((item) => compatible(item.id, p.driver, p.id)).map((item) => item.id),
	})),
});
export function createDashboard(source: Source) {
	let active = source.mode === "attached" ? source.attached : undefined;
	let stopped = false;
	let pending: ReturnType<typeof parseTrace>["steps"] | undefined;
	let starting = false;
	let touched = Date.now();
	const release = async () => {
		if (source.mode === "attached") return;
		const item = active;
		active = undefined;
		pending = undefined;
		await item?.dispose();
	};
	const timer = setInterval(() => {
		if (!starting && Date.now() - touched > 30 * 60000) void release();
	}, 60000);
	timer.unref();
	const server = createServer(async (req, res) => {
		const host = `127.0.0.1:${req.socket.localPort}`;
		const origin = `http://${host}`;

		res.setHeader("Cache-Control", "no-store");
		res.setHeader("X-Content-Type-Options", "nosniff");
		res.setHeader("Referrer-Policy", "no-referrer");
		res.setHeader(
			"Content-Security-Policy",
			"default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; connect-src 'self'; img-src 'self' data: blob:; frame-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
		);
		const respond = (value: unknown, status = 200, kind = "application/json") => {
			res.writeHead(status, { "Content-Type": `${kind}; charset=utf-8` });
			res.end(kind === "application/json" ? JSON.stringify(value) : String(value));
		};
		try {
			const url = new URL(req.url || "/", origin);
			if (req.headers.host !== host || url.origin !== origin) return respond({ error: "Local access only" }, 403);
			if (req.method === "GET") {
				if (source.mode === "manual" && url.pathname === "/practice/sim.html") {
					const html = practiceFrame(url.searchParams);
					// The pinned Emscripten bindings generate functions. Only this offline
					// document has that capability, with an opaque origin and no network.
					res.setHeader(
						"Content-Security-Policy",
						"sandbox allow-scripts allow-downloads; default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline' 'unsafe-eval' blob:; img-src data: blob:; connect-src 'none'; base-uri 'none'; frame-ancestors 'self'; form-action 'none'",
					);
					return respond(html, 200, "text/html");
				}
				if (url.pathname === "/") {
					if (
						source.mode === "manual" &&
						(url.searchParams.get("gui")?.startsWith("rp-") || url.searchParams.get("profile")?.startsWith("rp-"))
					)
						return respond(practicePage(shell("practice"), url.searchParams), 200, "text/html");
					return respond(shell("page"), 200, "text/html");
				}
				if (url.pathname.startsWith("/scenes/")) {
					const match = /^\/scenes\/([a-z0-9-]+)\/([a-z0-9-]+)\.webp$/.exec(url.pathname);
					if (!match) return respond({ error: "Unknown preview" }, 404);
					const [, id, gui] = match;
					const task =
						source.mode === "attached" ? source.attached.session.profile : catalog.find((p) => p.id === id);
					const practice =
						source.mode === "manual" && practiceTasks.some((t) => t.id === id && t.panels.includes(gui));
					if (!practice && (task?.id !== id || !compatible(gui, task.driver, id)))
						return respond({ error: "Unknown preview" }, 404);
					const file = join(previews, id, `${gui}.webp`);
					if (!existsSync(file)) return respond({ error: "No cached preview" }, 404);
					const bytes = readFileSync(file);
					res.writeHead(200, { "Content-Type": "image/webp", "Content-Length": bytes.length });
					return res.end(bytes);
				}
				if (url.pathname === "/gallery")
					return respond(
						gallery(catalogResponse(source.mode === "attached" ? source.attached.session : undefined)),
						200,
						"text/html",
					);
				if (source.mode === "manual" && url.pathname === "/example") {
					const id = url.searchParams.get("name");
					const task = catalog.find((p) => `compare-${p.id}` === id);
					const file = task ? comparison(task)?.file : id && demoFiles.get(id);
					if (!file) return respond({ error: "Unknown example" }, 404);
					return respond(JSON.parse(readFileSync(file, "utf8")));
				}
				if (url.pathname === "/credits") return respond(credits(), 200, "text/plain");
				if (url.pathname === "/catalog")
					return respond(catalogResponse(source.mode === "attached" ? source.attached.session : undefined));
				if (url.pathname === "/panel") {
					const html = panelPage(url.searchParams.get("id") || "", url.searchParams.get("dual") === "1");
					res.setHeader(
						"Content-Security-Policy",
						"sandbox allow-scripts allow-downloads; default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src data: blob:; font-src data:; connect-src 'none'; base-uri 'none'; frame-ancestors 'self'; form-action 'none'",
					);
					return respond(html, 200, "text/html");
				}
			}
			if (req.method !== "POST" || url.pathname !== "/control") return respond({ error: "Not found" }, 404);
			if (
				req.headers.origin !== origin ||
				req.headers["x-ral"] !== "sim" ||
				req.headers["content-type"] !== "application/json"
			)
				return respond({ error: "Open the local dashboard" }, 403);
			const replay = url.search === "?replay=1" && source.mode === "manual";
			const input = await payload(req, replay ? 8 * 1024 * 1024 : 32768);
			if (replay && input.op !== "start") throw new Error("Expected a new replay");
			touched = Date.now();
			if (stopped) throw new Error("Dashboard stopped");
			if (starting) throw new Error("A task is loading");
			if (input.op === "start") {
				if (source.mode === "attached") throw new Error("Use /robot-task to reset this episode");
				const profile = catalog.find((p) => p.id === input.profile);
				if (!profile || !installed(profile)) throw new Error("This OXS installation is unavailable");
				const seed = input.seed ?? 2;
				if (typeof seed !== "number" || !Number.isInteger(seed) || seed < 0 || seed > 2147483647)
					throw new Error("Invalid seed");
				const plan = replay ? parseTrace(input.trace) : undefined;
				if (plan && (plan.profile.id !== profile.id || plan.seed !== seed))
					throw new Error("Replay task or seed mismatch");
				if (active && active.session.id !== input.id && input.replace !== true)
					throw new Error("Another tab has this session. Reset to take over.");
				starting = true;
				try {
					await release();
					active = await source.open(profile, seed, plan ? plan.interactive : input.budget !== "native");
					pending = plan?.steps;
					if (stopped) throw new Error("Dashboard stopped");
					return respond(active.session.snapshot());
				} catch (error) {
					await release();
					throw error;
				} finally {
					starting = false;
				}
			}
			if (!active) throw new Error("No active task. Reset to reconnect.");
			if (input.op === "revision") {
				const { id, version } = active.session.snapshot();
				return respond({ id, version });
			}
			if (input.op === "current") return respond(active.session.snapshot());
			if (input.op === "close" && input.id === active.session.id && source.mode === "manual") {
				await release();
				return respond({ closed: true });
			}
			if (input.op === "play") {
				const { version, id } = active.session.snapshot();
				const op = pending?.[version];
				if (source.mode !== "manual" || id !== input.id || version !== input.version || !op || op.gui !== input.gui)
					throw new Error("Replay is inactive or out of order");
				const steps = pending;
				try {
					const result = await replayStep(active, op, op.gui === "via" || op.gui === "arc");
					if (steps === pending && result.version === steps?.length) pending = undefined;
					return respond(result);
				} catch (error) {
					if (steps === pending) pending = undefined;
					throw error;
				}
			}
			if (input.op === "action") pending = undefined;
			return respond(await active.execute(input));
		} catch (e) {
			return respond({ error: e instanceof Error ? e.message : "Command failed" }, 400);
		}
	});
	server.once("close", () => {
		clearInterval(timer);
		void release();
	});
	return {
		server,
		stop() {
			stopped = true;
			clearInterval(timer);
			server.close();
			server.closeAllConnections();
			return release();
		},
	};
}

export async function listen(port: number, source: Source) {
	if (!Number.isInteger(port) || port < 0 || port > 65535) throw new Error("Invalid loopback port");
	const app = createDashboard(source);
	await new Promise<void>((resolve, reject) => {
		app.server.once("error", reject);
		app.server.listen(port, "127.0.0.1", () => {
			app.server.off("error", reject);
			resolve();
		});
	});
	const address = app.server.address();
	if (!address || typeof address === "string") throw new Error("Cannot open dashboard");
	return { url: `http://127.0.0.1:${address.port}`, stop: app.stop };
}
