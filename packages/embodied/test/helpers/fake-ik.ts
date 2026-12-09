/**
 * An ik service stand-in (services components/ik_server.py): answers `ik.robots` with the given backend and anything
 * else with an error, and keeps each call's method and token.
 */

import { createServer } from "node:http";
import type { AddressInfo } from "node:net";

export async function fakeIk(backend: unknown): Promise<{ url: string; calls: { method: string; token?: string }[] }> {
	const calls: { method: string; token?: string }[] = [];
	const server = createServer((req, res) => {
		let body = "";
		req.on("data", (c) => {
			body += c;
		});
		req.on("end", () => {
			const { method, token } = JSON.parse(body || "{}") as { method?: string; token?: string };
			calls.push({ method: String(method), ...(token ? { token } : {}) });
			const reply =
				method === "ik.robots"
					? { ok: true, result: { backend, robots: {} } }
					: { ok: false, error: `unexpected ${method}` };
			const text = JSON.stringify(reply);
			res.writeHead(200, { "Content-Type": "application/json", "Content-Length": Buffer.byteLength(text) });
			res.end(text);
		});
	});
	await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
	server.unref();
	return { url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`, calls };
}
