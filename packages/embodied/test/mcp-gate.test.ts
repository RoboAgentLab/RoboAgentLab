/**
 * The MCP server's own operator gate on real robots (../src/integrations/mcp/gate.ts): whatever the
 * host does (Codex 0.160 runs no plugin hooks), a motion tool or `reset` on a Franka or UR5e runs
 * only when the operator authorised it outside the model: `PI_EMBODIED_MOTION_CONFIRMED=1` at launch
 * for the session, or a per-call ticket (the tool's name) written into the `--confirm-file`, which
 * exactly one matching call consumes. The gate takes a ticket only outside the server's working
 * directory, the temp directories, the client's roots and the places Codex's sandbox state lists, as
 * the system resolves the path; in a directory no other account can write or swap; from a plain file
 * with one link. A simulator is not gated. Against a fake env server, in-process.
 */

import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import {
	chmodSync,
	chownSync,
	existsSync,
	linkSync,
	mkdirSync,
	mkdtempSync,
	readFileSync,
	realpathSync,
	renameSync,
	rmSync,
	statSync,
	symlinkSync,
	unlinkSync,
	utimesSync,
	writeFileSync,
} from "node:fs";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { homedir, tmpdir, userInfo } from "node:os";
import { join, relative } from "node:path";
import { test } from "node:test";
import { fileURLToPath, pathToFileURL } from "node:url";
import { McpClient, type Root, StdioTransport } from "@earendil-works/pi-mcp";
import { createInMemoryTransportPair } from "@earendil-works/pi-mcp/testing";
// A namespace import: on a gate without the newer exports the behaviour tests below still load and run.
import * as gateModule from "../src/integrations/mcp/gate.ts";
import { McpToolServer } from "../src/integrations/mcp/protocol.ts";
import { configReader, connect, parseArgs, servePlan, serveProblem, session } from "../src/integrations/mcp/server.ts";
import type { SessionOptions } from "../src/integrations/mcp/session.ts";
import { REAL_ROBOTS } from "../src/integrations/mcp/tools.ts";
import { codeApiReply } from "./helpers/code-api.ts";
import { useDeployment } from "./helpers/deployment.ts";

const { CLOCK_SLACK_MS, CONFIRMED_ENV, expandHome, OperatorGate, TICKET_TTL_MS } = gateModule;
/** Long enough before a server's start that a file written now was there when it started, by any clock. */
const longBefore = () => new Promise((r) => setTimeout(r, CLOCK_SLACK_MS + 70));
const gate = gateModule as unknown as Record<string, (...a: unknown[]) => unknown>;
// The files the tests write are 0644 whatever the developer's umask (the mode rules are tested with chmod).
process.umask(0o022);

/** A fake env server for `robot`: healthz, code.api (nothing optional), the motions the tests call; records the calls. */
function fakeEnv(robot: string, delays: Record<string, number> = {}) {
	const calls: string[] = [];
	const methods: Record<string, (kw: Record<string, unknown>) => unknown> = {
		healthz: () => ({ status: "ok", service: `${robot}-env`, version: "test", pid: 4242 }),
		"code.api": (kw) => codeApiReply(robot, (kw.tier as string) ?? null, () => false),
		"env.move_delta": (kw) => ({ ok: true, delta_xyz: kw.delta_xyz }),
		"env.open_gripper": () => ({ ok: true }),
		"env.set_gripper": (kw) => ({ ok: true, gripper: kw.gripper }),
		"env.reset": () => [{ eef_pos: [0, 0, 0] }, {}],
		stop: () => ({ ok: true }),
	};
	const server: Server = createServer((req, res) => {
		let body = "";
		req.on("data", (c) => {
			body += c;
		});
		req.on("end", () => {
			const call = JSON.parse(body) as { method: string; kwargs?: Record<string, unknown> };
			calls.push(call.method);
			const fn = methods[call.method];
			const reply = fn
				? { ok: true, result: fn(call.kwargs ?? {}) }
				: { ok: false, error: `unknown RPC method: '${call.method}'` };
			setTimeout(() => {
				res.writeHead(200, { "Content-Type": "application/json" });
				res.end(JSON.stringify(reply));
			}, delays[call.method] ?? 0);
		});
	});
	return {
		calls,
		motions: () => calls.filter((m) => m.startsWith("env.")),
		async listen() {
			await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
			return `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
		},
		close() {
			server.closeAllConnections();
			server.close();
		},
	};
}

type ServeOptions = {
	argv?: string[];
	env?: NodeJS.ProcessEnv;
	/** The gate's places and accounts; unset: the server's own (its working directory and the temp dirs). */
	gate?: SessionOptions["gate"];
	/** The client's roots (it then declares the capability and answers roots/list). */
	roots?: () => Root[] | Promise<Root[]>;
	/** Whether a client with roots declares `listChanged` (default true, as Claude Code does). */
	listChanged?: boolean;
	/** How long the server waits for the client's answers (default its own). */
	requestTimeoutMs?: number;
};

/** A session on `robot` through the server's own parseArgs/connect/session, and an in-process MCP client on it. */
async function serve(robot: string, url: string, o: ServeOptions = {}) {
	const a = parseArgs(["--robot", robot, "--env", url, ...(o.argv ?? [])], o.env ?? {});
	const s = session(a, await connect(a), { log: () => {}, ...(o.gate ? { gate: o.gate } : {}) });
	const pair = createInMemoryTransportPair();
	await new McpToolServer(s, pair.server, { requestTimeoutMs: o.requestTimeoutMs }).start();
	const c = new McpClient({
		name: "test",
		version: "0",
		...(o.roots ? { roots: o.roots, capabilities: { roots: { listChanged: o.listChanged ?? true } } } : {}),
	});
	const init = await c.connect(pair.client);
	return { s, c, init, close: () => c.close() };
}

/** A promise and the function that resolves it. */
function deferred<T>() {
	let resolve = (_: T) => {};
	const promise = new Promise<T>((r) => {
		resolve = r;
	});
	return { promise, resolve };
}

type Result = { isError?: boolean; content: { type: string; text?: string }[] };
const textOf = (r: Result) => r.content.find((c) => c.type === "text")?.text ?? "";
const literal = (s: string) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
/** A directory of the test's own (mode 0700), removed by `cleanup`. */
const made: string[] = [];
/** The tests place the operator's directories under the temp dir: its parents must be the operator's alone. */
const tempParents = (() => {
	for (let p = realpathSync(tmpdir()); ; p = join(p, "..")) {
		const st = statSync(p);
		const sticky = (st.mode & 0o1000) !== 0;
		if (!sticky && st.mode & 0o002)
			return `${p} is writable by others: run the tests with TMPDIR set to a directory only you can write (or /tmp)`;
		if (realpathSync(p) === "/") return undefined;
	}
})();
const tempDir = (prefix = "pi-embodied-ticket-") => {
	if (tempParents) throw new Error(tempParents);
	const d = mkdtempSync(join(tmpdir(), prefix));
	made.push(d);
	return d;
};
const cleanup = () => {
	for (const d of made.splice(0)) {
		try {
			chmodSync(d, 0o700);
		} catch {}
		rmSync(d, { recursive: true, force: true });
	}
};
/** The places the tests give the gate: one directory standing for the model's workspace, no temp dirs. */
const workspaceOnly = (ws: string) => ({ places: [{ path: ws, why: "the test's workspace" }] });
const move = (c: McpClient) => c.callTool("move_delta", { delta_xyz: [0.001, 0, 0] }) as Promise<Result>;
/** A tools/call carrying `_meta`, as Codex sends it. */
const callWithMeta = (c: McpClient, name: string, args: Record<string, unknown>, meta: Record<string, unknown>) =>
	c.request("tools/call", { name, arguments: args, _meta: meta }) as Promise<Result>;

/** The sandbox state Codex 0.167 attaches to a tools/call (captured from codex exec, paths replaced). */
function codexState(ws: string, entries?: unknown[]) {
	return {
		permissionProfile: {
			type: "managed",
			file_system: {
				type: "restricted",
				entries: entries ?? [
					{ path: { type: "special", value: { kind: "root" } }, access: "read" },
					{ path: { type: "path", path: ws }, access: "write" },
					{ path: { type: "special", value: { kind: "slash_tmp" } }, access: "write" },
					{ path: { type: "special", value: { kind: "tmpdir" } }, access: "write" },
					{ path: { type: "path", path: join(ws, ".git") }, access: "read", missing_path_behavior: "skip" },
				],
			},
			network: "restricted",
		},
		codexLinuxSandboxExe: null,
		sandboxCwd: pathToFileURL(ws).href,
		useLegacyLandlock: false,
		useMxc: false,
	};
}
const codexMeta = (state: unknown, sandboxMode = "workspace-write") => ({
	"x-codex-turn-metadata": { sandbox: "seatbelt", sandbox_mode: sandboxMode, auto_review_enabled: false },
	"codex/sandbox-state": state,
});

test("a real robot without authorisation: every motion and reset is refused with both channels named; status, stop and resume run", async () => {
	useDeployment({});
	for (const robot of ["franka", "ur5e"]) {
		const env = fakeEnv(robot);
		const url = await env.listen();
		try {
			const { s, c, close } = await serve(robot, url);
			try {
				assert.match(s.instructions, /real robot.*operator's authorisation/);
				const motions = s
					.entries()
					.filter((e) => e.mutating)
					.map((e) => e.name);
				assert.ok(motions.includes("move_delta") && motions.includes("open_gripper"), motions.join(","));
				for (const name of ["move_delta", "open_gripper", "reset"]) {
					const r = (await c.callTool(name, name === "move_delta" ? { delta_xyz: [0.001, 0, 0] } : {})) as Result;
					assert.equal(r.isError, true, `${robot}: ${name} refused`);
					const why = textOf(r);
					assert.match(
						why,
						new RegExp(`^${name} moves a real robot \\(${robot}\\) and the operator has not authorised it`),
					);
					assert.match(why, /PI_EMBODIED_MOTION_CONFIRMED=1/, "names the session channel");
					assert.match(why, /--confirm-file/, "names the ticket channel");
					assert.match(why, /outside the model/);
				}
				assert.deepEqual(env.motions(), [], "nothing reached the server");
				// The gate holds motions only: robot_status, stop and resume run.
				const status = (await c.callTool("robot_status", {})) as Result;
				const g = JSON.parse(textOf(status)).operator_gate;
				assert.deepEqual(g, {
					real: true,
					gated: true,
					session_confirmed: false,
					confirm_file: null,
					problem: null,
					ticket: null,
				});
				assert.equal((await c.callTool("stop", {})).isError, undefined);
				assert.equal((await c.callTool("resume", {})).isError, undefined);
			} finally {
				await close();
			}
		} finally {
			env.close();
		}
	}
});

test("PI_EMBODIED_MOTION_CONFIRMED=1 in the server's environment at launch authorises the whole session", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	try {
		const { c, close } = await serve("ur5e", url, { env: { [CONFIRMED_ENV]: "1" } });
		try {
			for (let i = 0; i < 3; i++) {
				const r = await move(c);
				assert.equal(r.isError, undefined, textOf(r));
			}
			assert.equal((await c.callTool("reset", {})).isError, undefined);
			assert.deepEqual(env.motions(), ["env.move_delta", "env.move_delta", "env.move_delta", "env.reset"]);
			assert.equal(
				JSON.parse(textOf((await c.callTool("robot_status", {})) as Result)).operator_gate.session_confirmed,
				true,
			);
		} finally {
			await close();
		}
		// 1, true or yes confirm; whitespace, 0, false and the like do not; the variable is read from the
		// environment given, not the process's.
		for (const value of ["1", "true", "TRUE", " yes "])
			assert.equal(parseArgs(["--robot", "ur5e", "--env", url], { [CONFIRMED_ENV]: value }).confirmed, true, value);
		for (const value of ["  ", "0", "false", "no", "off", "2"]) {
			const a = parseArgs(["--robot", "ur5e", "--env", url], { [CONFIRMED_ENV]: value });
			assert.equal(a.confirmed, false, value);
			assert.equal(a.unconfirmed, value.trim() ? value : undefined, value);
		}
		assert.equal(parseArgs(["--robot", "ur5e", "--env", url], {}).confirmed, false);
	} finally {
		env.close();
	}
});

test("--confirm-file: a ticket naming the tool admits exactly one call of it and is consumed; other tools, empty and stale tickets refuse", async () => {
	useDeployment({});
	const env = fakeEnv("franka");
	const url = await env.listen();
	const file = join(tempDir(), "confirm");
	try {
		const { c, close } = await serve("franka", url, {
			argv: ["--confirm-file", file],
			gate: workspaceOnly(tempDir("pi-embodied-ws-")),
		});
		try {
			// No ticket yet.
			let r = await move(c);
			assert.equal(r.isError, true);
			assert.match(textOf(r), /holds no ticket/);
			assert.match(textOf(r), new RegExp(`writes "move_delta" into ${literal(file)}`));
			// A ticket for another tool is left in place and the call refused.
			writeFileSync(file, "open_gripper\n");
			r = await move(c);
			assert.equal(r.isError, true);
			assert.match(textOf(r), /ticket for "open_gripper", not move_delta/);
			assert.ok(existsSync(file), "the other tool's ticket is left for its call");
			assert.equal(
				JSON.parse(textOf((await c.callTool("robot_status", {})) as Result)).operator_gate.ticket.tool,
				"open_gripper",
			);
			// Its own call consumes it.
			r = (await c.callTool("open_gripper", {})) as Result;
			assert.equal(r.isError, undefined, textOf(r));
			assert.ok(!existsSync(file), "the ticket is consumed");
			r = (await c.callTool("open_gripper", {})) as Result;
			assert.equal(r.isError, true, "a second call needs a second ticket");
			assert.deepEqual(env.motions(), ["env.open_gripper"]);
			// The matching ticket admits exactly one move; a trailing newline, spaces and further lines are fine.
			writeFileSync(file, "  move_delta  \nwritten by the operator at the bench\n");
			r = await move(c);
			assert.equal(r.isError, undefined, textOf(r));
			r = await move(c);
			assert.equal(r.isError, true);
			assert.deepEqual(env.motions(), ["env.open_gripper", "env.move_delta"]);
			// Reset follows the same rule.
			r = (await c.callTool("reset", {})) as Result;
			assert.equal(r.isError, true);
			writeFileSync(file, "reset");
			r = (await c.callTool("reset", {})) as Result;
			assert.equal(r.isError, undefined, textOf(r));
			assert.ok(!existsSync(file));
			// An empty file (a touch) is not a ticket.
			writeFileSync(file, "\n");
			r = await move(c);
			assert.equal(r.isError, true);
			assert.match(textOf(r), /is empty: a ticket is the tool's name/);
			// A stale ticket is discarded, not honoured.
			writeFileSync(file, "move_delta");
			const old = (Date.now() - TICKET_TTL_MS - 60_000) / 1000;
			utimesSync(file, old, old);
			r = await move(c);
			assert.equal(r.isError, true);
			assert.match(textOf(r), /s old \(over 600 s\) and was discarded/);
			assert.ok(!existsSync(file));
			// A time ahead of the clock is no fresher: such a ticket is as stale as one that far behind.
			writeFileSync(file, "move_delta");
			const ahead = (Date.now() + TICKET_TTL_MS + 60_000) / 1000;
			utimesSync(file, ahead, ahead);
			r = await move(c);
			assert.equal(r.isError, true);
			assert.match(textOf(r), /s old \(over 600 s\) and was discarded/);
			assert.ok(!existsSync(file));
			// What the ticket's own time says is its age only. Whether it was written while the server ran is read
			// from the time the system keeps of the file's last change, which no program sets: a ticket written
			// now with a time from before the server started is admitted.
			writeFileSync(file, "move_delta");
			const before = (Date.now() - 120_000) / 1000;
			utimesSync(file, before, before);
			r = await move(c);
			assert.equal(r.isError, undefined, textOf(r));
			assert.ok(!existsSync(file));
			// ...whatever tool it names.
			writeFileSync(file, "open_gripper");
			utimesSync(file, old, old);
			r = await move(c);
			assert.match(textOf(r), /ticket for "open_gripper" .* s old \(over 600 s\) and was discarded/);
			assert.ok(!existsSync(file));
			assert.deepEqual(env.motions(), ["env.open_gripper", "env.move_delta", "env.reset", "env.move_delta"]);
			// A stopped session refuses before the ticket is looked at: the ticket survives for after resume.
			writeFileSync(file, "move_delta");
			await c.callTool("stop", {});
			r = await move(c);
			assert.match(textOf(r), /stop was issued/);
			assert.equal(readFileSync(file, "utf8"), "move_delta", "the ticket was not spent on a refused call");
			await c.callTool("resume", {});
			assert.equal((await move(c)).isError, undefined);
		} finally {
			await close();
		}
	} finally {
		env.close();
		cleanup();
	}
});

test("two concurrent calls of the ticket's tool: one runs, the other is refused", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const file = join(tempDir(), "confirm");
	try {
		const { c, close } = await serve("ur5e", url, {
			argv: ["--confirm-file", file],
			gate: workspaceOnly(tempDir("pi-embodied-ws-")),
		});
		try {
			writeFileSync(file, "open_gripper");
			const [a, b] = await Promise.all([c.callTool("open_gripper", {}), c.callTool("open_gripper", {})]);
			assert.equal([a, b].filter((r) => r.isError).length, 1);
			assert.deepEqual(env.motions(), ["env.open_gripper"]);
		} finally {
			await close();
		}
	} finally {
		env.close();
		cleanup();
	}
});

test("a simulator is not gated: motions run with neither channel; --confirm-file is accepted and idle", async () => {
	useDeployment({});
	const env = fakeEnv("libero");
	const url = await env.listen();
	// Even in the temp dir: a simulator's confirm file is not judged.
	const file = join(tempDir(), "confirm");
	try {
		const { s, c, close } = await serve("libero", url, { argv: ["--confirm-file", file] });
		try {
			assert.doesNotMatch(s.instructions, /real robot/);
			assert.equal((await c.callTool("set_gripper", { gripper: 1 })).isError, undefined);
			assert.equal((await c.callTool("reset", {})).isError, undefined);
			assert.ok(env.motions().includes("env.set_gripper") && env.motions().includes("env.reset"));
			const g = JSON.parse(textOf((await c.callTool("robot_status", {})) as Result)).operator_gate;
			assert.equal(g.real, false);
			assert.equal(g.gated, false);
			assert.equal(g.confirm_file, file);
			assert.equal(g.problem, null);
		} finally {
			await close();
		}
	} finally {
		env.close();
		cleanup();
	}
});

test("by default the server's working directory and every temp directory are the model's: a ticket there, by any spelling, never moves the robot", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	// `/tmp` by that name, whatever $TMPDIR is (macOS: /tmp is a link to /private/tmp, $TMPDIR is under /var/folders).
	const slashTmp = mkdtempSync("/tmp/pi-embodied-ticket-");
	made.push(slashTmp);
	const cases: [string, string, RegExp][] = [
		[join(tempDir(), "confirm"), "the temp dir by its name", /a temp directory, where the model may write/],
		[join(slashTmp, "confirm"), "/tmp by that name", /a temp directory, where the model may write/],
		[join(process.cwd(), "pi-embodied-confirm-test"), "the working directory", /the server's working directory/],
	];
	try {
		for (const [file, label, why] of cases) {
			const { s, c, close } = await serve("ur5e", url, { argv: ["--confirm-file", file] });
			try {
				assert.match(
					s.gate.describe(),
					/cannot carry the operator's tickets/,
					`${label}: the start-up log says so`,
				);
				assert.match(s.gate.describe(), /every motion tool and reset is refused while it cannot/);
				const before = await move(c);
				assert.match(textOf(before), why, label);
				if (!file.startsWith(process.cwd())) {
					// What a model writes there is not a ticket: refused, and left alone.
					writeFileSync(file, "move_delta\n");
					const after = await move(c);
					assert.equal(after.isError, true, label);
					assert.match(textOf(after), /cannot carry the operator's tickets/);
					assert.match(textOf(after), why);
					assert.ok(textOf(after).includes(gateModule.WHERE_TICKETS_COUNT), "says where a ticket counts");
					assert.match(
						textOf(after),
						/The confirm file must be a plain file in a directory only the operator can write/,
					);
					assert.ok(existsSync(file), `${label}: not consumed`);
				}
				const g = JSON.parse(textOf((await c.callTool("robot_status", {})) as Result)).operator_gate;
				assert.match(g.problem ?? "", why, `${label}: robot_status shows the problem`);
				assert.equal(g.ticket, null);
			} finally {
				await close();
			}
		}
		assert.deepEqual(env.motions(), [], "nothing reached the server");
	} finally {
		env.close();
		cleanup();
	}
});

test("serverPlaces: the working directory, os.tmpdir(), $TMPDIR, $TMP, $TEMP, /tmp, /var/tmp and /dev/shm", () => {
	const places = gate.serverPlaces("/work/space", { TMPDIR: "/t/one", TMP: "/t/two", TEMP: "/t/three" }) as {
		path: string;
		why: string;
	}[];
	const paths = places.map((p) => p.path);
	assert.deepEqual(places[0], { path: "/work/space", why: "the server's working directory" });
	const temps = [tmpdir(), "/t/one", "/t/two", "/t/three", "/tmp", "/var/tmp", "/dev/shm"];
	if (process.platform === "darwin") temps.push("/var/folders");
	assert.deepEqual(paths.slice(1), [...new Set(temps)], "exactly the temp directories, each once");
	assert.ok(places.slice(1).every((p) => p.why === "a temp directory"));
	assert.deepEqual((gate.serverPlaces() as unknown[]).slice(0, 1), [
		{ path: process.cwd(), why: "the server's working directory" },
	]);
});

test("within: a path is in a place compared in one case and Unicode form; a sibling with the same prefix is not", () => {
	const nfd = "/w/caf\u0065\u0301";
	assert.equal(gate.within("/W/Space/confirm", "/w/space"), true, "case");
	assert.equal(gate.within(`${nfd}/confirm`, "/w/caf\u00e9"), true, "Unicode form");
	assert.equal(gate.within("/w/space", "/w/space"), true);
	assert.equal(gate.within("/w/space/x", "/w/space/"), true);
	assert.equal(gate.within("/anything", "/"), true);
	assert.equal(gate.within("/w/spaces/confirm", "/w/space"), false, "a sibling");
	assert.equal(gate.within("/w", "/w/space"), false, "a parent");
});

test("the confirm file is judged as the system resolves it: through a link into the workspace it is refused, through a link to the operator's directory its ticket is read and consumed there", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const ws = tempDir("pi-embodied-ws-");
	const operator = tempDir();
	const other = tempDir("pi-embodied-elsewhere-");
	try {
		symlinkSync(ws, join(other, "ws-link"));
		mkdirSync(join(ws, "tickets"));
		symlinkSync(join(ws, "tickets"), join(operator, "tickets"));
		symlinkSync(operator, join(other, "operator-link"));
		const refused: [string, string, string][] = [
			// [confirm file, where the model writes its ticket, label]
			[join(ws, "confirm"), join(ws, "confirm"), "the workspace by its name"],
			[join(other, "ws-link", "confirm"), join(ws, "confirm"), "a link to the workspace"],
			[join(operator, "tickets", "confirm"), join(ws, "tickets", "confirm"), "a directory that links into it"],
			[ws, join(ws, "x"), "the workspace itself"],
		];
		for (const [file, written, label] of refused) {
			const { c, close } = await serve("ur5e", url, { argv: ["--confirm-file", file], gate: workspaceOnly(ws) });
			try {
				writeFileSync(written, "move_delta\n");
				const r = await move(c);
				assert.equal(r.isError, true, label);
				assert.match(textOf(r), /lies in .*the test's workspace, where the model may write/, label);
				assert.ok(
					textOf(r).includes(`lies in ${realpathSync(ws)}, the test's workspace`),
					`${label}: the place resolved`,
				);
				rmSync(written, { force: true });
			} finally {
				await close();
			}
		}
		// A place named through a link holds what lies in its target.
		{
			const { c, close } = await serve("ur5e", url, {
				argv: ["--confirm-file", join(ws, "confirm")],
				gate: workspaceOnly(join(other, "ws-link")),
			});
			try {
				writeFileSync(join(ws, "confirm"), "move_delta\n");
				assert.match(textOf(await move(c)), /lies in .*the test's workspace/);
				rmSync(join(ws, "confirm"));
			} finally {
				await close();
			}
		}
		// The operator's own directory, named through a link: the ticket is read and removed where it lies.
		{
			const file = join(other, "operator-link", "confirm");
			const { c, close } = await serve("ur5e", url, { argv: ["--confirm-file", file], gate: workspaceOnly(ws) });
			try {
				writeFileSync(join(operator, "confirm"), "move_delta\n");
				const r = await move(c);
				assert.equal(r.isError, undefined, textOf(r));
				assert.ok(!existsSync(join(operator, "confirm")), "consumed in the operator's directory");
			} finally {
				await close();
			}
		}
		// A workspace inside the operator's directory does not hold the operator's file beside it.
		{
			const file = join(operator, "confirm");
			mkdirSync(join(operator, "ws-inside"));
			const { c, close } = await serve("ur5e", url, {
				argv: ["--confirm-file", file],
				gate: workspaceOnly(join(operator, "ws-inside")),
			});
			try {
				writeFileSync(file, "move_delta\n");
				assert.equal((await move(c)).isError, undefined);
			} finally {
				await close();
			}
		}
		assert.deepEqual(env.motions(), ["env.move_delta", "env.move_delta"]);
	} finally {
		env.close();
		cleanup();
	}
});

test("the place is judged at every call: a directory swapped for a link into the workspace after start authorises nothing", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const ws = tempDir("pi-embodied-ws-");
	const parent = tempDir();
	const dir = join(parent, "tickets");
	mkdirSync(dir, { mode: 0o700 });
	try {
		const { s, c, close } = await serve("ur5e", url, {
			argv: ["--confirm-file", join(dir, "confirm")],
			gate: workspaceOnly(ws),
		});
		try {
			assert.match(s.gate.describe(), /a motion runs only with the operator's ticket/, "good at start");
			renameSync(dir, `${dir}.old`);
			symlinkSync(ws, dir);
			writeFileSync(join(ws, "confirm"), "move_delta\n");
			const r = await move(c);
			assert.equal(r.isError, true);
			assert.match(textOf(r), /lies in .*the test's workspace/);
			// unlink, not rm: Node 24.11's rmSync takes a link to a directory for the directory and refuses it.
			unlinkSync(dir);
			renameSync(`${dir}.old`, dir);
			writeFileSync(join(dir, "confirm"), "move_delta\n");
			assert.equal((await move(c)).isError, undefined, "the operator's directory again");
			assert.deepEqual(env.motions(), ["env.move_delta"]);
		} finally {
			await close();
		}
	} finally {
		env.close();
		cleanup();
	}
});

test("Codex: the server declares codex/sandbox-state; a ticket where the call's sandbox lets the model write is refused, and so is every ticket when the model has no sandbox", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const ws = tempDir("pi-embodied-ws-");
	const operator = tempDir();
	try {
		// The server runs elsewhere (Codex starts a plugin's server in the plugin's directory): only the call tells the workspace.
		const inWs = await serve("ur5e", url, { argv: ["--confirm-file", join(ws, "confirm")], gate: { places: [] } });
		try {
			assert.deepEqual(inWs.init.capabilities.experimental, { "codex/sandbox-state": {} });
			writeFileSync(join(ws, "confirm"), "move_delta\n");
			const r = await callWithMeta(inWs.c, "move_delta", { delta_xyz: [0.001, 0, 0] }, codexMeta(codexState(ws)));
			assert.equal(r.isError, true);
			assert.match(textOf(r), /lies in .*the host's sandbox opens to the model \(Codex\)/);
			const status = await callWithMeta(inWs.c, "robot_status", {}, codexMeta(codexState(ws)));
			assert.match(JSON.parse(textOf(status)).operator_gate.problem, /Codex/);
		} finally {
			await inWs.close();
		}
		const file = join(operator, "confirm");
		const out = await serve("ur5e", url, { argv: ["--confirm-file", file], gate: { places: [] } });
		try {
			// Outside what the sandbox lets the model write: the operator's ticket. (The test's directories are all
			// under the temp dir, which Codex's own state lists: this state names the workspace only.)
			const wsOnly = codexState(ws, [
				{ path: { type: "special", value: { kind: "root" } }, access: "read" },
				{ path: { type: "path", path: ws }, access: "write" },
			]);
			writeFileSync(file, "move_delta\n");
			let r = await callWithMeta(out.c, "move_delta", { delta_xyz: [0.001, 0, 0] }, codexMeta(wsOnly));
			assert.equal(r.isError, undefined, textOf(r));
			// Full access: the model could have written any file.
			for (const meta of [
				codexMeta({ permissionProfile: { type: "disabled" }, sandboxCwd: pathToFileURL(ws).href }),
				{ "x-codex-turn-metadata": { sandbox: "none", sandbox_mode: "danger-full-access" } },
			]) {
				writeFileSync(file, "move_delta\n");
				r = await callWithMeta(out.c, "move_delta", { delta_xyz: [0.001, 0, 0] }, meta);
				assert.equal(r.isError, true);
				assert.match(textOf(r), /without a sandbox.*any file could be the model's/);
				assert.ok(existsSync(file), "not consumed");
			}
			// A sandbox state the server cannot read tells nothing it can trust.
			r = await callWithMeta(
				out.c,
				"move_delta",
				{ delta_xyz: [0.001, 0, 0] },
				codexMeta({ permissionProfile: "?" }),
			);
			assert.match(textOf(r), /sandbox state \(Codex\) cannot be read/);
			assert.deepEqual(env.motions(), ["env.move_delta"]);
		} finally {
			await out.close();
		}
	} finally {
		env.close();
		cleanup();
	}
});

test("codexWritable: write entries are the model's places; root, an unrestricted or disabled profile and anything unknown mean anywhere", () => {
	const ws = "/w/space";
	const places = (state: unknown) =>
		(gate.codexWritable(state) as { places: { path: string }[] }).places.map((p) => p.path);
	const anywhere = (state: unknown) => (gate.codexWritable(state) as { anywhere?: string }).anywhere ?? "";
	assert.deepEqual(places(codexState(ws)), [ws, "/tmp", tmpdir()]);
	assert.equal(anywhere(codexState(ws)), "");
	const entry = (path: unknown, access = "write") => codexState(ws, [{ path, access }]);
	for (const access of ["read", "none"]) {
		assert.deepEqual(places(entry({ type: "path", path: "/a" }, access)), [ws], `${access} is not a write`);
		assert.equal(anywhere(entry({ type: "path", path: "/a" }, access)), "", `${access} is known`);
	}
	assert.deepEqual(places(entry({ type: "special", value: { kind: "project_roots" } })), [ws], "sandboxCwd");
	assert.deepEqual(places(entry({ type: "special", value: { kind: "project_roots", subpath: "src" } })), [ws]);
	// The workspace counts whatever this turn's access to it (where the model wrote in an earlier turn).
	assert.deepEqual(places(entry({ type: "special", value: { kind: "root" } }, "read")), [ws]);
	assert.deepEqual(places(entry({ type: "glob_pattern", pattern: "/a/b/**/*.txt" })), ["/a/b", ws]);
	assert.deepEqual(places(entry({ type: "glob_pattern", pattern: "/a/b?/c" })), ["/a", ws], "? is a wildcard");
	assert.deepEqual(places(entry({ type: "glob_pattern", pattern: "/a/[bc]/d" })), ["/a", ws], "[ is a wildcard");
	assert.match(anywhere(entry({ type: "glob_pattern", pattern: "/**" })), /write \/\*\*/);
	assert.match(anywhere(entry({ type: "special", value: { kind: "root" } })), /whole file system/);
	for (const odd of [
		entry({ type: "special", value: { kind: "minimal" } }),
		entry({ type: "special", value: { kind: "elsewhere" } }),
		entry({ type: "path", path: "relative/dir" }),
		entry({ type: "path", path: "/a" }, "read-write"),
		entry(42),
		entry({ type: "glob_pattern", pattern: "src/**" }),
		codexState(ws, [42]),
		{
			...codexState(ws, [{ path: { type: "special", value: { kind: "project_roots" } }, access: "write" }]),
			sandboxCwd: undefined,
		},
		// A sandbox cwd that is not a local file: URI, though no entry needs it.
		{ ...codexState(ws), sandboxCwd: "https://example.com/w" },
		// A file system or a profile of a kind the server does not know, with entries it would otherwise read.
		{
			permissionProfile: {
				...codexState(ws).permissionProfile,
				file_system: { ...codexState(ws).permissionProfile.file_system, type: "external-sandbox" },
			},
		},
		{ permissionProfile: { ...codexState(ws).permissionProfile, type: "external" } },
		{ permissionProfile: { type: "managed", file_system: { type: "external-sandbox" } } },
		{ permissionProfile: { type: "managed", file_system: { type: "restricted" } } },
		{ permissionProfile: { type: "external" } },
		{ permissionProfile: {} },
		{},
		"state",
	])
		assert.match(anywhere(odd), /cannot be read/, JSON.stringify(odd));
	assert.match(anywhere({ permissionProfile: { type: "disabled" } }), /without a sandbox/);
	assert.match(
		anywhere({ permissionProfile: { type: "managed", file_system: { type: "unrestricted" } } }),
		/whole file system/,
	);
	// The call's metadata: the turn's sandbox mode alone says full access; roots that cannot be read say nothing trusted.
	const host = (view: unknown) =>
		gate.hostWritable(view) as { places: { path: string }[]; anywhere?: string; open?: true };
	assert.match(
		host({ meta: { "x-codex-turn-metadata": { sandbox_mode: "danger-full-access" } } }).anywhere ?? "",
		/danger-full-access/,
	);
	const turn = { sandbox_mode: "workspace-write", sandbox: "seatbelt", auto_review_enabled: false };
	assert.match(
		host({ meta: { "x-codex-turn-metadata": turn } }).anywhere ?? "",
		/the host \(Codex\) attached no sandbox state/,
		"Codex without its sandbox state: the workspace is unknown",
	);
	// Codex's auto review: a reviewer model may approve the model's command outside the sandbox (writing a ticket).
	for (const auto of [true, undefined, "yes"])
		assert.match(
			host({
				meta: {
					"x-codex-turn-metadata": { ...turn, auto_review_enabled: auto },
					"codex/sandbox-state": codexState(ws),
				},
			}).anywhere ?? "",
			/a reviewer model approve commands outside the sandbox \(Codex auto review/,
			`auto_review_enabled ${JSON.stringify(auto)}`,
		);
	assert.equal(
		host({ meta: { "x-codex-turn-metadata": turn, "codex/sandbox-state": codexState(ws) } }).anywhere,
		undefined,
		"Codex 0.167's ordinary turn",
	);
	assert.deepEqual(
		host({ meta: { "x-codex-turn-metadata": turn, "codex/sandbox-state-meta": codexState(ws) } }).places.map(
			(p) => p.path,
		),
		[ws, "/tmp", tmpdir()],
	);
	// The turn's metadata says whether the model has a sandbox and who approves commands outside it: a state
	// without it, or metadata that is no object (whatever it holds), leaves both unknown.
	for (const key of ["codex/sandbox-state", "codex/sandbox-state-meta"])
		assert.deepEqual(host({ meta: { [key]: codexState(ws) } }), {
			places: [],
			anywhere: "the host (Codex) attached a sandbox state without its turn metadata",
			open: true,
		});
	for (const odd of [JSON.stringify(turn), [turn], 7, null, true])
		assert.deepEqual(
			host({ meta: { "x-codex-turn-metadata": odd, "codex/sandbox-state": codexState(ws) } }),
			{ places: [], anywhere: "the host (Codex) sent turn metadata the server cannot read", open: true },
			JSON.stringify(odd),
		);
	// Which of these say the model had no sandbox the server can read (the session's tickets are refused from then
	// on), and which only that this call's places are unknown.
	const open = (view: unknown) => [host(view).anywhere !== undefined, host(view).open];
	assert.deepEqual(open({ meta: { "x-codex-turn-metadata": { sandbox_mode: "danger-full-access" } } }), [true, true]);
	assert.deepEqual(
		open({ meta: { "x-codex-turn-metadata": { ...turn, auto_review_enabled: true }, "codex/sandbox-state": {} } }),
		[true, true],
	);
	assert.deepEqual(
		open({
			meta: { "x-codex-turn-metadata": turn, "codex/sandbox-state": { permissionProfile: { type: "disabled" } } },
		}),
		[true, true],
	);
	assert.deepEqual(open({ meta: { "x-codex-turn-metadata": turn } }), [true, undefined]);
	assert.deepEqual(open({ roots: { error: "boom" } }), [true, undefined]);
	assert.deepEqual(open({ roots: { uris: ["not a uri"] } }), [true, undefined]);
	assert.deepEqual(
		host({ roots: { uris: [pathToFileURL("/r/one").href, "FILE:///r/two"] } }).places.map((p) => p.path),
		["/r/one", "/r/two"],
	);
	assert.match(host({ roots: { uris: ["https://example.com/x"] } }).anywhere ?? "", /a root the server cannot read/);
	assert.match(host({ roots: { uris: ["not a uri"] } }).anywhere ?? "", /a root the server cannot read/);
	assert.match(host({ roots: { uris: ["file:///w%00x"] } }).anywhere ?? "", /a root the server cannot read/, "NUL");
	// The turn's sandbox alone: none is no sandbox, whatever the mode says.
	assert.match(
		host({
			meta: {
				"x-codex-turn-metadata": { sandbox: "none", sandbox_mode: "workspace-write", auto_review_enabled: false },
				"codex/sandbox-state": codexState(ws),
			},
		}).anywhere ?? "",
		/without a sandbox/,
	);
	assert.match(host({ roots: { error: "boom" } }).anywhere ?? "", /did not list its workspace roots \(boom\)/);
	assert.match(host({ roots: { uris: ["file://elsewhere/x"] } }).anywhere ?? "", /a root the server cannot read/);
	assert.deepEqual(host(undefined), { places: [] });
});

test("Claude Code: a motion asks the client's roots (again after list_changed); a ticket in a root is refused, and so is every ticket when roots/list fails", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const ws = tempDir("pi-embodied-ws-");
	const added = tempDir("pi-embodied-added-");
	const operator = tempDir();
	let roots: Root[] = [{ uri: pathToFileURL(ws).href }];
	let asked = 0;
	let fail = false;
	const listRoots = () => {
		asked++;
		if (fail) throw new Error("roots unavailable");
		return roots;
	};
	try {
		const file = join(added, "confirm");
		const { c, close } = await serve("ur5e", url, {
			argv: ["--confirm-file", file],
			gate: { places: [] },
			roots: listRoots,
		});
		try {
			assert.equal(asked, 0, "not asked before a motion needs them");
			// An added directory is not a root yet: the operator's ticket there moves the robot once.
			writeFileSync(file, "move_delta\n");
			let r = await move(c);
			assert.equal(r.isError, undefined, textOf(r));
			assert.equal(asked, 1, "asked by the motion");
			writeFileSync(file, "open_gripper\n");
			assert.equal((await c.callTool("open_gripper", {})).isError, undefined);
			assert.equal(asked, 1, "the answer is kept until the roots change");
			// The host adds the directory (Claude Code's --add-dir) and says so: the next ticket there is the model's.
			roots = [{ uri: pathToFileURL(ws).href }, { uri: pathToFileURL(added).href }];
			await c.notify("notifications/roots/list_changed");
			writeFileSync(file, "move_delta\n");
			r = await move(c);
			assert.equal(r.isError, true);
			assert.match(textOf(r), /lies in .*a root the host lists \(its workspace\)/);
			assert.ok(existsSync(file), "not consumed");
			// roots/list fails: nothing is known to be outside the workspace; asked again by the next call.
			fail = true;
			await c.notify("notifications/roots/list_changed");
			rmSync(file);
			r = await move(c);
			assert.match(textOf(r), /did not list its workspace roots \(roots unavailable\)/);
			fail = false;
			roots = [{ uri: pathToFileURL(ws).href }];
			const before = asked;
			writeFileSync(file, "move_delta\n");
			r = await move(c);
			assert.equal(r.isError, undefined, textOf(r));
			assert.ok(asked > before, "asked again after a failure");
			assert.deepEqual(env.motions(), ["env.move_delta", "env.open_gripper", "env.move_delta"]);
		} finally {
			await close();
		}
		// A simulator is not gated: its motions never ask the client's roots.
		const sim = fakeEnv("libero");
		const simUrl = await sim.listen();
		try {
			const simSession = await serve("libero", simUrl, { argv: ["--confirm-file", file], roots: listRoots });
			try {
				const before = asked;
				assert.equal((await simSession.c.callTool("set_gripper", { gripper: 1 })).isError, undefined);
				assert.equal(asked, before);
			} finally {
				await simSession.close();
			}
		} finally {
			sim.close();
		}
		// A client without roots is never asked.
		const plain = await serve("ur5e", url, {
			argv: ["--confirm-file", join(operator, "confirm")],
			gate: { places: [] },
		});
		try {
			writeFileSync(join(operator, "confirm"), "move_delta\n");
			assert.equal((await move(plain.c)).isError, undefined);
		} finally {
			await plain.close();
		}
	} finally {
		env.close();
		cleanup();
	}
});

test("no other account may write the ticket or swap its directory: owner, group and other write bits, a sticky directory above", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const base = tempDir();
	const ws = tempDir("pi-embodied-ws-");
	const uid = process.geteuid?.();
	try {
		const attempt = async (file: string, opts: SessionOptions["gate"] = {}) => {
			const { c, close } = await serve("ur5e", url, {
				argv: ["--confirm-file", file],
				gate: { ...workspaceOnly(ws), ...opts },
			});
			try {
				writeFileSync(file, "move_delta\n");
				return await move(c);
			} finally {
				await close();
				rmSync(file, { force: true });
			}
		};
		const dir = (name: string, mode: number) => {
			const d = join(base, name);
			mkdirSync(d);
			chmodSync(d, mode);
			return d;
		};
		const shared = dir("group-writable", 0o770);
		let r = await attempt(join(shared, "confirm"), { privateGroup: () => false });
		assert.match(
			textOf(r),
			/group-writable is writable by group \d+ \(mode 0770\), which holds other accounts or cannot be shown not to, so another account could write a ticket there: chmod go-w it/,
		);
		// The server's own rule: on macOS no group is shown private (Linux: per /etc/group, see privateGroup's test).
		if (process.platform !== "linux") {
			r = await attempt(join(shared, "confirm"));
			assert.match(textOf(r), /group-writable is writable by group \d+/, "the default rule on macOS");
		}
		r = await attempt(join(shared, "confirm"), { privateGroup: () => true });
		assert.equal(r.isError, undefined, `a user private group is the user's: ${textOf(r)}`);
		const world = dir("world-writable", 0o707);
		r = await attempt(join(world, "confirm"), { privateGroup: () => true });
		assert.match(textOf(r), /world-writable is writable by others/);
		// A sticky world-writable directory above (like /tmp): its entries are renamed only by their owners.
		const sticky = dir("sticky", 0o1777);
		mkdirSync(join(sticky, "mine"), { mode: 0o700 });
		r = await attempt(join(sticky, "mine", "confirm"));
		assert.equal(r.isError, undefined, textOf(r));
		// ...but as the ticket's own directory anyone could write a ticket into it.
		r = await attempt(join(sticky, "confirm"));
		assert.match(textOf(r), /sticky is writable by others .*write a ticket there/);
		// A group-writable directory above that is not sticky: its group could swap the directory below.
		const above = dir("group-above", 0o770);
		mkdirSync(join(above, "mine"), { mode: 0o700 });
		r = await attempt(join(above, "mine", "confirm"), { privateGroup: () => false });
		assert.match(textOf(r), /group-above is writable by group .*swap the directory below it/);
		if (uid !== undefined && uid !== 0) {
			// Another account's directory (this process seen as another uid): its owner could write the ticket.
			r = await attempt(join(dir("owned", 0o700), "confirm"), { euid: uid + 1 });
			assert.match(
				textOf(r),
				new RegExp(`owned belongs to uid ${uid}, not to this server's user \\(uid ${uid + 1}\\) or root`),
			);
		}
		// The ticket itself must not be writable by other accounts. Its group's rule is judged for the ticket's
		// own group only: another group of this process's (when it has one) stands for a group with other
		// members, so the directories above (whatever the umask made of the temp dir) are not judged by it.
		const good = dir("good", 0o700);
		const otherGroup = (process.getgroups?.() ?? []).find((g) => g !== statSync(good).gid);
		const { c, close } = await serve("ur5e", url, {
			argv: ["--confirm-file", join(good, "confirm")],
			gate: { ...workspaceOnly(ws), privateGroup: (gid) => gid !== otherGroup },
		});
		try {
			const cases: [number, RegExp, number | undefined][] = [
				[
					0o602,
					/is not a ticket: it is writable by others \(mode 0602\); it is left in place\. chmod go-w it, or remove it and write the next ticket with umask 077\./,
					undefined,
				],
			];
			if (otherGroup !== undefined)
				cases.push([0o620, new RegExp(`it is writable by group ${otherGroup}`), otherGroup]);
			for (const [mode, why, group] of cases) {
				writeFileSync(join(good, "confirm"), "move_delta\n");
				if (group !== undefined) chownSync(join(good, "confirm"), -1, group);
				chmodSync(join(good, "confirm"), mode);
				r = await move(c);
				assert.match(textOf(r), why);
				assert.match(textOf(r), /is not a ticket: .*; it is left in place\. chmod go-w it/);
				assert.ok(existsSync(join(good, "confirm")));
			}
			chmodSync(join(good, "confirm"), 0o600);
			assert.equal((await move(c)).isError, undefined);
		} finally {
			await close();
		}
		assert.deepEqual(env.motions(), ["env.move_delta", "env.move_delta", "env.move_delta"]);
	} finally {
		env.close();
		cleanup();
	}
});

test("the ticket is a plain file with one link: a symbolic link, a pipe, a directory or a hard link from the workspace is not a ticket", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const ws = tempDir("pi-embodied-ws-");
	const operator = tempDir();
	const file = join(operator, "confirm");
	try {
		const { c, close } = await serve("ur5e", url, { argv: ["--confirm-file", file], gate: workspaceOnly(ws) });
		try {
			// A link to a file the model wrote.
			writeFileSync(join(ws, "ticket"), "move_delta\n");
			symlinkSync(join(ws, "ticket"), file);
			let r = await move(c);
			assert.match(
				textOf(r),
				/is not a ticket: it is a symbolic link; it is left in place\. Remove the link and write the tool's name into a plain file there\./,
			);
			rmSync(file);
			// A pipe: refused at once, the server does not wait for a writer (judged in a child with a time limit: a
			// gate that waited would block this process for good).
			execFileSync("mkfifo", [file]);
			const child = spawnSync(
				process.execPath,
				[
					"--experimental-strip-types",
					"--input-type=module",
					"-e",
					`const { OperatorGate } = await import(${JSON.stringify(pathToFileURL(join(import.meta.dirname, "../src/integrations/mcp/gate.ts")).href)});
console.log(new OperatorGate({ robot: "ur5e", real: true, sessionConfirmed: false, confirmFile: ${JSON.stringify(file)}, places: [] }).authorise("move_delta"));`,
				],
				{ timeout: 30_000, encoding: "utf8", env: { ...process.env, NODE_NO_WARNINGS: "1" } },
			);
			assert.equal(child.signal, null, "the gate did not wait on the pipe");
			assert.match(
				child.stdout,
				/is not a ticket: it is not a plain file; it is left in place\. Remove it and write/,
			);
			rmSync(file);
			mkdirSync(file);
			r = await move(c);
			assert.match(textOf(r), /is not a ticket: it is not a plain file/);
			rmSync(file, { recursive: true });
			// The operator's ticket for another tool, linked into the workspace and rewritten there.
			writeFileSync(file, "open_gripper\n");
			linkSync(file, join(ws, "pending"));
			writeFileSync(join(ws, "pending"), "move_delta\n");
			r = await move(c);
			assert.match(
				textOf(r),
				/is not a ticket: it has 2 links.*\. Remove it and its other links, and write a new ticket\./,
			);
			assert.equal(readFileSync(file, "utf8"), "move_delta\n", "left in place");
			// The operator removes it and writes a new ticket of its own: one link, read and consumed.
			rmSync(join(ws, "pending"));
			rmSync(file);
			writeFileSync(file, "move_delta\n");
			assert.equal((await move(c)).isError, undefined);
			assert.deepEqual(env.motions(), ["env.move_delta"]);
		} finally {
			await close();
		}
	} finally {
		env.close();
		cleanup();
	}
});

test("groupPrivateTo: a group is the user's alone when listed with no other member and no other account's primary group", () => {
	const passwd = [
		"root:x:0:0:root:/root:/bin/bash",
		"alice:x:1000:1000::/home/alice:/bin/sh",
		"bob:x:1001:1001::/home/bob:/bin/sh",
	].join("\n");
	const group = ["root:x:0:", "alice:x:1000:", "bob:x:1001:bob", "lab:x:2000:alice,bob", "solo:x:3000:alice"].join(
		"\n",
	);
	const p = (user: string, gid: number, g = group, pw = passwd) => gate.groupPrivateTo(user, gid, g, pw);
	assert.equal(p("alice", 1000), true, "a user private group");
	assert.equal(p("bob", 1001), true, "listing the user as a member is fine");
	assert.equal(p("alice", 2000), false, "another member");
	assert.equal(p("alice", 3000), true);
	assert.equal(p("alice", 0), false, "root's primary group");
	assert.equal(p("alice", 4242), false, "not listed: not shown to be private");
	assert.equal(
		p("alice", 1000, group, `${passwd}\ncarol:x:1002:1000::/home/carol:/bin/sh`),
		false,
		"another account's primary group",
	);
	assert.equal(p("alice", 1000, `${group}\n+:::`), false, "a file that imports from elsewhere proves nothing");
	assert.equal(p("alice", 1000, group, `${passwd}\n+@netgroup`), false);
	assert.equal(p("alice", 1000, `${group}\n-carol::::`), false, "an excluding line imports too");
	assert.equal(p("alice", 1000, `${group}\n  +:::`), false, "an import line after blanks");
	assert.equal(
		p("alice", 1000, `${group}\nalice2:x:1000:carol`),
		false,
		"a second listing of the gid with another member",
	);
});

test("privateGroup: only on Linux with users and groups from files (nsswitch), for this process's user", () => {
	const files = {
		platform: "linux",
		user: "alice",
		group: "root:x:0:\nalice:x:1000:\nlab:x:2000:alice,bob",
		passwd: "root:x:0:0::/root:/bin/sh\nalice:x:1000:1000::/home/alice:/bin/sh\nbob:x:1001:2000::/home/bob:/bin/sh",
		nsswitch:
			"# comment\npasswd:         files systemd\ngroup:          files [SUCCESS=merge] systemd\nshadow: files\n",
	};
	const pg = (gid: number, o: Partial<typeof files> = {}) => gate.privateGroup(gid, () => ({ ...files, ...o }));
	assert.equal(pg(1000), true, "a common Ubuntu shape: files systemd");
	assert.equal(pg(2000), false, "a group with another member");
	assert.equal(pg(1000, { user: "bob" }), false, "judged for this process's user");
	assert.equal(pg(1000, { platform: "darwin" }), false, "macOS keeps memberships in its directory service");
	assert.equal(
		pg(1000, { nsswitch: "passwd: files\ngroup: files sss\n" }),
		false,
		"a group database beyond the files",
	);
	assert.equal(pg(1000, { nsswitch: "passwd: files ldap\ngroup: files\n" }), false);
	assert.equal(pg(1000, { nsswitch: "passwd: compat\ngroup: compat\n" }), true, "compat without + lines");
	assert.equal(pg(1000, { nsswitch: "passwd: files\n" }), false, "no group line");
	assert.equal(
		pg(1000, { group: files.passwd, passwd: files.group }),
		false,
		"the group file is /etc/group and the account file /etc/passwd",
	);
	assert.equal(
		gate.privateGroup(1000, () => {
			throw new Error("unreadable");
		}),
		false,
		"files that cannot be read prove nothing",
	);
	assert.equal(gate.accountsInFiles("passwd: files\ngroup: files\n"), true);
	assert.equal(gate.accountsInFiles("passwd: files\ngroup:\n"), false);
	assert.equal(gate.accountsInFiles("# group: sss\npasswd: files\ngroup: files\n"), true, "a whole-line comment");
	assert.equal(gate.accountsInFiles("passwd: files\ngroup files ldap\n"), false, "a line without its colon counts");
	assert.equal(gate.accountsInFiles("passwd files\ngroup files\n"), true, "as glibc reads it, a colon is optional");
	assert.equal(gate.accountsInFiles("passwd: files\ngroup: files\ngroup: files sss\n"), false, "every line counts");
	assert.equal(gate.accountsInFiles("passwd: files\ngroup: files\ninitgroups: sss\n"), false, "memberships from sss");
	assert.equal(gate.accountsInFiles("passwd: files\ngroup: files\ninitgroups: files\n"), true);
	assert.equal(
		gate.accountsInFiles("passwd: files\ngroup: files # sss\n"),
		false,
		"what follows the sources is read too",
	);
	// The system's reader: /etc/nsswitch.conf, /etc/group, /etc/passwd and this process's user.
	if (process.platform === "linux") {
		const read = (gate.systemAccounts as () => Record<string, string>)();
		assert.deepEqual(read, {
			platform: "linux",
			nsswitch: readFileSync("/etc/nsswitch.conf", "utf8"),
			group: readFileSync("/etc/group", "utf8"),
			passwd: readFileSync("/etc/passwd", "utf8"),
			user: userInfo().username,
		});
	} else assert.throws(() => gate.systemAccounts(), /nsswitch/, "macOS has no /etc/nsswitch.conf");
	// The system's own answer: never on macOS.
	if (process.platform !== "linux") assert.equal(gate.privateGroup(process.getegid?.() ?? 0), false);
});

test("OperatorGate alone: describe/status; a ticket that cannot be removed authorises nothing; every REAL_ROBOT is gated", () => {
	// The documented `--config confirm_file=~/.pi/agent/confirm-ur5e` reaches the server with a literal tilde.
	assert.equal(
		new OperatorGate({ robot: "ur5e", real: true, sessionConfirmed: false, confirmFile: "~/.pi/agent/confirm-ur5e" })
			.confirmFile,
		join(homedir(), ".pi/agent/confirm-ur5e"),
	);
	assert.equal(expandHome("~"), homedir());
	assert.equal(expandHome("/abs/~/x"), "/abs/~/x");
	const none = new OperatorGate({ robot: "ur5e", real: true, sessionConfirmed: false });
	assert.match(none.describe(), /every motion tool and reset will be refused/);
	const sim = new OperatorGate({ robot: "libero", real: false, sessionConfirmed: false });
	assert.equal(sim.gated, false);
	assert.equal(sim.authorise("move_to"), undefined);
	const confirmed = new OperatorGate({ robot: "franka", real: true, sessionConfirmed: true });
	assert.equal(confirmed.gated, false);
	assert.match(confirmed.describe(), /every motion of this session is authorised/);
	for (const robot of REAL_ROBOTS)
		assert.equal(new OperatorGate({ robot, real: true, sessionConfirmed: false }).gated, true, robot);
	// The server's own places by default: a confirm file under the temp dir cannot carry tickets.
	const inTmp = new OperatorGate({
		robot: "ur5e",
		real: true,
		sessionConfirmed: false,
		confirmFile: join(tempDir(), "x"),
	});
	assert.match(inTmp.describe(), /cannot carry the operator's tickets .*a temp directory/);
	assert.match(inTmp.status().problem ?? "", /a temp directory/);
	// A ticket in a directory the server cannot write to cannot be consumed: refused, and the file stays.
	const dir = tempDir();
	const file = join(dir, "confirm");
	const g = new OperatorGate({ robot: "ur5e", real: true, sessionConfirmed: false, confirmFile: file, places: [] });
	writeFileSync(file, "move_delta");
	assert.deepEqual(g.status().ticket, { tool: "move_delta", age_s: 0 });
	// The server's own reader of the deployment reads the global file only.
	assert.equal((configReader("") as unknown as { globalConfigOnly?: boolean }).globalConfigOnly, true);
	assert.equal(g.status().problem, null);
	if (process.getuid?.() !== 0) {
		chmodSync(dir, 0o500);
		try {
			assert.match(g.authorise("move_delta") ?? "", /cannot be removed.*refusing/);
			assert.ok(existsSync(file));
		} finally {
			chmodSync(dir, 0o700);
		}
	}
	assert.equal(g.authorise("move_delta"), undefined);
	assert.ok(!existsSync(file));
	// A directory that does not exist: nothing to judge, nothing authorised.
	const missing = new OperatorGate({
		robot: "ur5e",
		real: true,
		sessionConfirmed: false,
		confirmFile: join(dir, "absent", "confirm"),
		places: [],
	});
	assert.match(
		missing.authorise("move_delta") ?? "",
		/its directory .*absent cannot be resolved \(ENOENT at .*absent\): create it where only the operator can write/,
	);
	cleanup();
});

test("a link on the way to the confirm file counts as its directory: in the workspace, or in a directory another account can write, it is refused", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const ws = tempDir("pi-embodied-ws-");
	const operator = tempDir();
	const open = tempDir("pi-embodied-open-");
	try {
		mkdirSync(join(operator, "tickets"), { mode: 0o700 });
		symlinkSync(join(operator, "tickets"), join(ws, "op"));
		symlinkSync(join(operator, "tickets"), join(open, "op"));
		chmodSync(open, 0o777);
		const attempt = async (file: string) => {
			const { c, close } = await serve("ur5e", url, { argv: ["--confirm-file", file], gate: workspaceOnly(ws) });
			try {
				writeFileSync(join(operator, "tickets", "confirm"), "move_delta\n");
				return await move(c);
			} finally {
				await close();
				rmSync(join(operator, "tickets", "confirm"), { force: true });
			}
		};
		// The link lies in the workspace: the model could point it at any other directory of the operator's.
		let r = await attempt(join(ws, "op", "confirm"));
		assert.equal(r.isError, true);
		assert.match(
			textOf(r),
			/is reached through a link in .*the test's workspace: the model could point it elsewhere/,
		);
		// The link lies in a directory any account can write.
		r = await attempt(join(open, "op", "confirm"));
		assert.equal(r.isError, true);
		assert.match(textOf(r), /pi-embodied-open-\w+ is writable by others .*point the link in it elsewhere/);
		// The same directory reached by its own name: the operator's ticket.
		r = await attempt(join(operator, "tickets", "confirm"));
		assert.equal(r.isError, undefined, textOf(r));
		assert.deepEqual(env.motions(), ["env.move_delta"]);
	} finally {
		chmodSync(open, 0o700);
		env.close();
		cleanup();
	}
});

test("a motion waits for the client's roots: a stop, a cancellation or a change of the roots meanwhile is seen, a ticket is spent only by the call it admits", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const ws = tempDir("pi-embodied-ws-");
	const operator = tempDir();
	const file = join(operator, "confirm");
	let answer = deferred<Root[]>();
	let asked = 0;
	const roots = () => {
		asked++;
		return answer.promise;
	};
	try {
		const { c, close } = await serve("ur5e", url, {
			argv: ["--confirm-file", file],
			gate: { places: [] },
			roots,
			requestTimeoutMs: 300,
		});
		try {
			// A stop while the motion waits for the roots: refused, the ticket left for after resume.
			writeFileSync(file, "move_delta\n");
			let pending = move(c);
			await new Promise((r) => setTimeout(r, 20));
			await c.callTool("stop", {});
			answer.resolve([{ uri: pathToFileURL(ws).href }]);
			let r = await pending;
			assert.match(textOf(r), /stop was issued while this call waited to run/);
			assert.ok(existsSync(file), "the ticket is left");
			await c.callTool("resume", {});
			// A cancelled call: refused before its ticket is read.
			answer = deferred<Root[]>();
			await c.notify("notifications/roots/list_changed");
			const abort = new AbortController();
			pending = c.request(
				"tools/call",
				{ name: "move_delta", arguments: { delta_xyz: [0.001, 0, 0] } },
				{ signal: abort.signal },
			) as Promise<Result>;
			await new Promise((r) => setTimeout(r, 20));
			abort.abort();
			await pending.catch(() => {});
			answer.resolve([{ uri: pathToFileURL(ws).href }]);
			await new Promise((r) => setTimeout(r, 50));
			assert.ok(existsSync(file), "a cancelled call spends no ticket");
			assert.deepEqual(env.motions(), []);
			// The roots change while a motion waits for the old answer: it is judged on the new roots.
			answer = deferred<Root[]>();
			await c.notify("notifications/roots/list_changed");
			const before = asked;
			pending = move(c);
			await new Promise((r) => setTimeout(r, 20));
			const old = answer;
			answer = deferred<Root[]>();
			await c.notify("notifications/roots/list_changed");
			answer.resolve([{ uri: pathToFileURL(operator).href }]);
			old.resolve([{ uri: pathToFileURL(ws).href }]);
			r = await pending;
			assert.match(
				textOf(r),
				/lies in .*a root the host lists/,
				"judged on the roots that name the operator's directory",
			);
			assert.equal(asked, before + 2, "asked again after the change");
			// No answer at all: refused when the server stops waiting.
			answer = deferred<Root[]>();
			await c.notify("notifications/roots/list_changed");
			r = await move(c);
			assert.match(textOf(r), /did not list its workspace roots \(no answer to roots\/list in 300 ms\)/);
			assert.deepEqual(env.motions(), []);
			assert.ok(existsSync(file));
		} finally {
			answer.resolve([]);
			await close();
		}
	} finally {
		env.close();
		cleanup();
	}
});

test("roots/list answers the server cannot read refuse every ticket; three calls waiting on one failed answer ask once; a second initialize keeps the roots", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const ws = tempDir("pi-embodied-ws-");
	const operator = tempDir();
	const file = join(operator, "confirm");
	try {
		const { c, close } = await serve("ur5e", url, {
			argv: ["--confirm-file", file],
			gate: { places: [] },
			roots: () => [{ uri: pathToFileURL(ws).href }],
		});
		try {
			writeFileSync(file, "move_delta\n");
			for (const [result, why] of [
				[{}, /answered without a roots list/],
				[{ roots: [{ name: "no uri" }] }, /answered a root without a uri/],
				[{ roots: [{ uri: "https://example.com/ws" }] }, /a root the server cannot read/],
			] as const) {
				const undo = c.setRequestHandler("roots/list", () => result);
				await c.notify("notifications/roots/list_changed");
				const r = await move(c);
				assert.equal(r.isError, true);
				assert.match(textOf(r), why);
				undo();
			}
			// Three concurrent calls on one failing request: one request, three refusals.
			let asked = 0;
			const gateOpen = deferred<void>();
			const undo = c.setRequestHandler("roots/list", async () => {
				asked++;
				await gateOpen.promise;
				throw new Error("roots unavailable");
			});
			await c.notify("notifications/roots/list_changed");
			const calls = [move(c), c.callTool("robot_status", {}) as Promise<Result>, move(c)];
			await new Promise((r) => setTimeout(r, 20));
			gateOpen.resolve();
			const results = await Promise.all(calls);
			assert.equal(asked, 1, "one request for the calls that waited on it");
			assert.match(textOf(results[0]), /did not list its workspace roots \(roots unavailable\)/);
			assert.match(JSON.parse(textOf(results[1])).operator_gate.problem, /roots unavailable/);
			undo();
			// The client initialises again without roots: the roots it declared still count.
			await c.request("initialize", {
				protocolVersion: "2025-06-18",
				capabilities: {},
				clientInfo: { name: "again", version: "0" },
			});
			const undoRoots = c.setRequestHandler("roots/list", () => ({
				roots: [{ uri: pathToFileURL(operator).href }],
			}));
			await c.notify("notifications/roots/list_changed");
			const r = await move(c);
			assert.match(textOf(r), /lies in .*a root the host lists/);
			undoRoots();
			assert.deepEqual(env.motions(), []);
		} finally {
			await close();
		}
	} finally {
		env.close();
		cleanup();
	}
});

test("robot_status and reset are judged with the host's roots; a robot without a confirm file never asks them", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const ws = tempDir("pi-embodied-ws-");
	const file = join(ws, "confirm");
	let asked = 0;
	const roots = () => {
		asked++;
		return [{ uri: pathToFileURL(ws).href }];
	};
	try {
		const { c, close } = await serve("ur5e", url, { argv: ["--confirm-file", file], gate: { places: [] }, roots });
		try {
			writeFileSync(file, "reset\n");
			const g = JSON.parse(textOf((await c.callTool("robot_status", {})) as Result)).operator_gate;
			assert.match(g.problem ?? "", /lies in .*a root the host lists/);
			assert.equal(g.ticket, null, "a ticket in the workspace is not read");
			const r = (await c.callTool("reset", {})) as Result;
			assert.match(textOf(r), /lies in .*a root the host lists/);
			assert.ok(existsSync(file));
		} finally {
			await close();
		}
		const before = asked;
		const none = await serve("ur5e", url, { gate: { places: [] }, roots });
		try {
			assert.equal((await move(none.c)).isError, true);
			await none.c.callTool("robot_status", {});
			assert.equal(asked, before, "no confirm file: nothing to judge, no roots asked");
		} finally {
			await none.close();
		}
		assert.deepEqual(env.motions(), []);
	} finally {
		env.close();
		cleanup();
	}
});

test("the start-up log carries the gate's judgement of the confirm file (the server over stdio)", async () => {
	const config = useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const file = join(tempDir(), "confirm");
	const transport = new StdioTransport({
		command: process.execPath,
		args: [
			"--experimental-strip-types",
			fileURLToPath(new URL("../src/integrations/mcp/server.ts", import.meta.url)),
			"--robot",
			"ur5e",
			"--env",
			url,
			"--confirm-file",
			file,
		],
		env: { ...process.env, PI_EMBODIED_CONFIG: config, NODE_NO_WARNINGS: "1", [CONFIRMED_ENV]: "" },
		stderr: "pipe",
	} as ConstructorParameters<typeof StdioTransport>[0]);
	const c = new McpClient({ name: "test", version: "0" });
	try {
		await c.connect(transport);
		assert.match(
			transport.stderr,
			/\[pi-embodied-mcp\] ur5e is a real robot and its confirm file .* cannot carry the operator's tickets now \(.*a temp directory, where the model may write\): every motion tool and reset is refused while it cannot/,
		);
	} finally {
		await c.close().catch(() => {});
		env.close();
		cleanup();
	}
});

test("the walk resolves relative link targets and '..' as the system does: a relative link to the operator's directory is read there, one into the workspace is refused", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const ws = tempDir("pi-embodied-ws-");
	const base = tempDir();
	try {
		mkdirSync(join(base, "real", "tickets"), { recursive: true, mode: 0o700 });
		mkdirSync(join(base, "links"), { mode: 0o700 });
		mkdirSync(join(ws, "tickets"));
		symlinkSync(join("..", "real", "tickets"), join(base, "links", "op"));
		symlinkSync(relative(join(base, "links"), join(ws, "tickets")), join(base, "links", "ws-op"));
		const attempt = async (file: string, written: string) => {
			const { c, close } = await serve("ur5e", url, { argv: ["--confirm-file", file], gate: workspaceOnly(ws) });
			try {
				writeFileSync(written, "move_delta\n");
				return await move(c);
			} finally {
				await close();
			}
		};
		let r = await attempt(join(base, "links", "op", "confirm"), join(base, "real", "tickets", "confirm"));
		assert.equal(r.isError, undefined, textOf(r));
		assert.ok(!existsSync(join(base, "real", "tickets", "confirm")), "read and consumed where the link leads");
		r = await attempt(join(base, "links", "ws-op", "confirm"), join(ws, "tickets", "confirm"));
		assert.match(textOf(r), /\(resolved: .*tickets\/confirm\) lies in .*the test's workspace/);
		assert.deepEqual(env.motions(), ["env.move_delta"]);
	} finally {
		env.close();
		cleanup();
	}
});

test("a client that declares roots without listChanged is asked at every motion: a root it adds silently counts at once", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const ws = tempDir("pi-embodied-ws-");
	const added = tempDir("pi-embodied-added-");
	const file = join(added, "confirm");
	let roots: Root[] = [{ uri: pathToFileURL(ws).href }];
	let asked = 0;
	try {
		const { c, init, close } = await serve("ur5e", url, {
			argv: ["--confirm-file", file],
			gate: { places: [] },
			listChanged: false,
			roots: () => {
				asked++;
				return roots;
			},
		});
		try {
			assert.ok(init);
			writeFileSync(file, "move_delta\n");
			assert.equal((await move(c)).isError, undefined, "not a root yet");
			roots = [{ uri: pathToFileURL(ws).href }, { uri: pathToFileURL(added).href }];
			writeFileSync(file, "move_delta\n");
			const r = await move(c);
			assert.match(textOf(r), /lies in .*a root the host lists/, "the next motion asks again");
			assert.equal(asked, 2);
			assert.deepEqual(env.motions(), ["env.move_delta"]);
		} finally {
			await close();
		}
	} finally {
		env.close();
		cleanup();
	}
});

test("every link on the way counts: a later link held in the workspace, or a first or later one held by a directory others can write, is refused", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const ws = tempDir("pi-embodied-ws-");
	const base = tempDir();
	const operator = join(base, "operator");
	mkdirSync(operator, { mode: 0o700 });
	try {
		const attempt = async (file: string) => {
			const { c, close } = await serve("ur5e", url, { argv: ["--confirm-file", file], gate: workspaceOnly(ws) });
			try {
				writeFileSync(join(operator, "confirm"), "move_delta\n");
				return await move(c);
			} finally {
				await close();
				rmSync(join(operator, "confirm"), { force: true });
			}
		};
		// Two links: first/a (held by a good directory) -> <ws>/second, whose b (held in the workspace) -> the operator's.
		mkdirSync(join(base, "first"), { mode: 0o700 });
		mkdirSync(join(ws, "second"));
		symlinkSync(join(ws, "second"), join(base, "first", "a"));
		symlinkSync(operator, join(ws, "second", "b"));
		let r = await attempt(join(base, "first", "a", "b", "confirm"));
		assert.match(textOf(r), /is reached through a link in .*second, which lies in .*the test's workspace/);
		// The first link's directory others can write, the second's fine.
		for (const [first, second] of [
			[0o777, 0o700],
			[0o700, 0o777],
		]) {
			const run = mkdtempSync(join(base, "run-"));
			mkdirSync(join(run, "one"));
			mkdirSync(join(run, "two"));
			chmodSync(join(run, "one"), first);
			chmodSync(join(run, "two"), second);
			symlinkSync(join(run, "two"), join(run, "one", "a"));
			symlinkSync(operator, join(run, "two", "b"));
			r = await attempt(join(run, "one", "a", "b", "confirm"));
			const bad = first === 0o777 ? "one" : "two";
			assert.match(textOf(r), new RegExp(`${bad} is writable by others .*point the link in it elsewhere`), bad);
			chmodSync(join(run, "one"), 0o700);
			chmodSync(join(run, "two"), 0o700);
		}
		// Both good: the operator's ticket.
		const good = mkdtempSync(join(base, "good-"));
		mkdirSync(join(good, "one"), { mode: 0o700 });
		mkdirSync(join(good, "two"), { mode: 0o700 });
		symlinkSync(join(good, "two"), join(good, "one", "a"));
		symlinkSync(operator, join(good, "two", "b"));
		r = await attempt(join(good, "one", "a", "b", "confirm"));
		assert.equal(r.isError, undefined, textOf(r));
		assert.deepEqual(env.motions(), ["env.move_delta"]);
	} finally {
		env.close();
		cleanup();
	}
});

test("roots spelled as the host spells them: a workspace whose name holds a space and non-ASCII letters is its root; a place that does not exist holds nothing", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const ws = tempDir("pi-embodied ws ü-");
	const operator = tempDir();
	try {
		assert.match(pathToFileURL(ws).href, /%20/, "the URI is percent-encoded");
		const inWs = await serve("ur5e", url, {
			argv: ["--confirm-file", join(ws, "confirm")],
			gate: { places: [] },
			roots: () => [{ uri: pathToFileURL(ws).href }],
		});
		try {
			writeFileSync(join(ws, "confirm"), "move_delta\n");
			assert.match(textOf(await move(inWs.c)), /lies in .*a root the host lists/);
		} finally {
			await inWs.close();
		}
		const elsewhere = await serve("ur5e", url, {
			argv: ["--confirm-file", join(operator, "confirm")],
			gate: { places: [{ path: join(operator, "absent", "deeper"), why: "a place not made yet" }] },
		});
		try {
			writeFileSync(join(operator, "confirm"), "move_delta\n");
			assert.equal((await move(elsewhere.c)).isError, undefined);
		} finally {
			await elsewhere.close();
		}
		assert.deepEqual(env.motions(), ["env.move_delta"]);
	} finally {
		env.close();
		cleanup();
	}
});

test("a call cancelled or an episode finished while a motion waits (on the guard or the roots): refused, the ticket left", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e", { healthz: 150 });
	const url = await env.listen();
	const operator = tempDir();
	const file = join(operator, "confirm");
	try {
		// Cancelled while the guard waits for healthz (a client without roots).
		const plain = await serve("ur5e", url, { argv: ["--confirm-file", file], gate: { places: [] } });
		try {
			writeFileSync(file, "move_delta\n");
			const abort = new AbortController();
			const pending = plain.c.request(
				"tools/call",
				{ name: "move_delta", arguments: { delta_xyz: [0.001, 0, 0] } },
				{ signal: abort.signal },
			);
			await new Promise((r) => setTimeout(r, 40));
			abort.abort();
			await pending.catch(() => {});
			await new Promise((r) => setTimeout(r, 250));
			assert.ok(existsSync(file), "a call cancelled during the guard spends no ticket");
			assert.deepEqual(env.motions(), []);
		} finally {
			await plain.close();
		}
		// The episode finished while a motion waited for the roots.
		const answer = deferred<Root[]>();
		const withRoots = await serve("ur5e", url, {
			argv: ["--confirm-file", file],
			gate: { places: [] },
			roots: () => answer.promise,
		});
		try {
			const pending = move(withRoots.c);
			await new Promise((r) => setTimeout(r, 40));
			await withRoots.c.callTool("finish", { status: "aborted", summary: "done" });
			answer.resolve([]);
			assert.match(textOf(await pending), /The episode is finished/);
			assert.ok(existsSync(file));
			assert.deepEqual(env.motions(), []);
		} finally {
			answer.resolve([]);
			await withRoots.close();
		}
	} finally {
		env.close();
		cleanup();
	}
});

test("the server's requests are told apart: answers out of order settle their own requests; a client that initialises again with roots is asked them; the roots changing without end refuse the call", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const ws = tempDir("pi-embodied-ws-");
	const operator = tempDir();
	const file = join(operator, "confirm");
	try {
		const answers: { resolve: (r: Root[]) => void }[] = [];
		const { c, close } = await serve("ur5e", url, {
			argv: ["--confirm-file", file],
			gate: { places: [] },
			requestTimeoutMs: 1000,
			roots: () => {
				const d = deferred<Root[]>();
				answers.push(d);
				return d.promise;
			},
		});
		try {
			writeFileSync(file, "move_delta\n");
			// A first call asks (request 1); the roots change; a second call asks again (request 2).
			const first = move(c);
			await new Promise((r) => setTimeout(r, 30));
			await c.notify("notifications/roots/list_changed");
			const second = move(c);
			await new Promise((r) => setTimeout(r, 30));
			assert.equal(answers.length, 2, "two requests outstanding");
			// Request 2 answered first, with the operator's directory a root; then request 1, the old roots.
			answers[1].resolve([{ uri: pathToFileURL(operator).href }]);
			answers[0].resolve([{ uri: pathToFileURL(ws).href }]);
			const [a, b] = await Promise.all([first, second]);
			for (const r of [a, b]) assert.match(textOf(r), /lies in .*a root the host lists/);
			assert.ok(existsSync(file));
		} finally {
			for (const d of answers) d.resolve([]);
			await close();
		}
		// A client without roots that initialises again declaring them.
		await longBefore();
		const again = await serve("ur5e", url, { argv: ["--confirm-file", file], gate: { places: [] } });
		try {
			// The ticket left from the first server was there when this one started: the operator writes a new one.
			assert.match(textOf(await move(again.c)), /was there when this server started/);
			rmSync(file);
			await new Promise((r) => setTimeout(r, 5));
			writeFileSync(file, "move_delta\n");
			assert.equal((await move(again.c)).isError, undefined, "no roots: the operator's directory");
			writeFileSync(file, "move_delta\n");
			again.c.setRequestHandler("roots/list", () => ({ roots: [{ uri: pathToFileURL(operator).href }] }));
			await again.c.request("initialize", {
				protocolVersion: "2025-06-18",
				capabilities: { roots: { listChanged: true } },
				clientInfo: { name: "again", version: "0" },
			});
			assert.match(textOf(await move(again.c)), /lies in .*a root the host lists/);
		} finally {
			await again.close();
		}
		// Roots that change at every answer: the call gives up and refuses.
		let asked = 0;
		const restless = await serve("ur5e", url, {
			argv: ["--confirm-file", file],
			gate: { places: [] },
			roots: () => [],
		});
		try {
			restless.c.setRequestHandler("roots/list", async () => {
				asked++;
				await restless.c.notify("notifications/roots/list_changed");
				return { roots: [] };
			});
			assert.match(textOf(await move(restless.c)), /the roots changed 8 times while this call waited/);
			assert.equal(asked, 8);
		} finally {
			await restless.close();
		}
		assert.deepEqual(env.motions(), ["env.move_delta"]);
	} finally {
		env.close();
		cleanup();
	}
});

test("under Codex the server's working directory and the workspace count in every mode: a ticket there is refused in a read-only turn too, and one outside both is admitted", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const cwd = tempDir("pi-embodied-cwd-");
	const ws = tempDir("pi-embodied-ws-");
	const operator = tempDir();
	const places = [{ path: cwd, why: "the server's working directory", cwd: true as const }];
	const readOnly = codexState(ws, [{ path: { type: "special", value: { kind: "root" } }, access: "read" }]);
	const wsOnly = codexState(ws, [{ path: { type: "path", path: ws }, access: "write" }]);
	try {
		// What the state says of this turn does not say where the model wrote in an earlier one.
		for (const [where, said] of [
			[cwd, /lies in .*the server's working directory/],
			[ws, /lies in .*the host's workspace \(Codex\)|a place the host's sandbox opens/],
		] as const) {
			const file = join(where, "confirm");
			const { c, close } = await serve("ur5e", url, { argv: ["--confirm-file", file], gate: { places } });
			try {
				for (const [state, mode] of [
					[readOnly, "read-only"],
					[wsOnly, "workspace-write"],
				] as const) {
					writeFileSync(file, "move_delta\n");
					const r = await callWithMeta(c, "move_delta", { delta_xyz: [0.001, 0, 0] }, codexMeta(state, mode));
					assert.equal(r.isError, true, `${where} ${mode}`);
					assert.match(textOf(r), said, `${where} ${mode}`);
				}
			} finally {
				await close();
			}
		}
		assert.deepEqual(env.motions(), []);
		const file = join(operator, "confirm");
		const { c, close } = await serve("ur5e", url, { argv: ["--confirm-file", file], gate: { places } });
		try {
			writeFileSync(file, "move_delta\n");
			const r = await callWithMeta(c, "move_delta", { delta_xyz: [0.001, 0, 0] }, codexMeta(readOnly, "read-only"));
			assert.equal(r.isError, undefined, textOf(r));
			assert.deepEqual(env.motions(), ["env.move_delta"]);
		} finally {
			await close();
		}
	} finally {
		env.close();
		cleanup();
	}
});

test("once a call came without a sandbox, the session's tickets are refused until the server is started again; a ticket that was there when a server started is refused too", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const ws = tempDir("pi-embodied-ws-");
	const operator = tempDir();
	const file = join(operator, "confirm");
	// A sandbox that opens the workspace alone (the test's own directories lie under the temp directory).
	const sandboxed = codexState(ws, [{ path: { type: "path", path: ws }, access: "write" }]);
	const fullAccess = { "x-codex-turn-metadata": { sandbox: "none", sandbox_mode: "danger-full-access" } };
	const SHUT =
		/At an earlier call of this session the host ran the model where it could write anywhere \(the host runs the model without a sandbox \(Codex: sandbox "none", mode "danger-full-access"\)\), so a file at \S+ may be the model's: tickets are refused until the server is started again\./;
	const fresh = async () => {
		rmSync(file, { force: true });
		await new Promise((r) => setTimeout(r, 5));
		writeFileSync(file, "move_delta\n");
	};
	try {
		// The call without a sandbox is a motion: refused itself, and the ticket written after it (by the model, as far
		// as the server can tell) is refused at the next, sandboxed call and left in place.
		const first = await serve("ur5e", url, { argv: ["--confirm-file", file], gate: { places: [] } });
		try {
			const call = (meta: Record<string, unknown>) =>
				callWithMeta(first.c, "move_delta", { delta_xyz: [0.001, 0, 0] }, meta);
			assert.match(textOf(await call(fullAccess)), /without a sandbox/);
			await fresh();
			const later = await call(codexMeta(sandboxed));
			assert.equal(later.isError, true);
			assert.match(textOf(later), SHUT);
			assert.equal(existsSync(file), true);
			// So is one the operator writes anew, and robot_status says why.
			await fresh();
			assert.match(textOf(await call(codexMeta(sandboxed))), SHUT);
			const status = JSON.parse(textOf(await callWithMeta(first.c, "robot_status", {}, codexMeta(sandboxed))));
			assert.match(status.operator_gate.problem, SHUT);
			assert.equal(status.operator_gate.ticket, null);
			assert.deepEqual(env.motions(), []);
		} finally {
			await first.close();
		}
		// The call without a sandbox moves nothing and reads no ticket (stop; every call is read the same way): the model
		// writes the ticket in that turn, and the next sandboxed motion is refused.
		const second = await serve("ur5e", url, { argv: ["--confirm-file", file], gate: { places: [] } });
		try {
			await fresh();
			const builtin = await callWithMeta(second.c, "stop", {}, fullAccess);
			assert.equal(builtin.isError, undefined, textOf(builtin));
			await callWithMeta(second.c, "resume", {}, codexMeta(sandboxed));
			const later = await callWithMeta(second.c, "move_delta", { delta_xyz: [0.001, 0, 0] }, codexMeta(sandboxed));
			assert.match(textOf(later), SHUT);
			assert.deepEqual(env.motions(), []);
		} finally {
			await second.close();
		}
		// A call whose places the server could not learn refuses that call alone: the next is judged anew.
		const third = await serve("ur5e", url, { argv: ["--confirm-file", file], gate: { places: [] } });
		try {
			await fresh();
			const turn = { sandbox: "seatbelt", sandbox_mode: "workspace-write", auto_review_enabled: false };
			const unknown = await callWithMeta(
				third.c,
				"move_delta",
				{ delta_xyz: [0.001, 0, 0] },
				{ "x-codex-turn-metadata": turn },
			);
			assert.match(textOf(unknown), /attached no sandbox state/);
			const known = await callWithMeta(third.c, "move_delta", { delta_xyz: [0.001, 0, 0] }, codexMeta(sandboxed));
			assert.equal(known.isError, undefined, textOf(known));
			assert.deepEqual(env.motions(), ["env.move_delta"]);
		} finally {
			await third.close();
		}
		// A server started again: the ticket left from before is refused and left; one written while it runs is
		// admitted.
		writeFileSync(file, "move_delta\n");
		await longBefore();
		const fourth = await serve("ur5e", url, { argv: ["--confirm-file", file], gate: { places: [] } });
		try {
			const call = () => callWithMeta(fourth.c, "move_delta", { delta_xyz: [0.001, 0, 0] }, codexMeta(sandboxed));
			const old = await call();
			assert.match(
				textOf(old),
				/The ticket in \S+ was there when this server started, so the server cannot tell who wrote it; it is left in place\. The operator removes it and writes a new one while the server runs\./,
			);
			assert.equal(existsSync(file), true);
			await fresh();
			const anew = await call();
			assert.equal(anew.isError, undefined, textOf(anew));
			assert.deepEqual(env.motions(), ["env.move_delta", "env.move_delta"]);
		} finally {
			await fourth.close();
		}
	} finally {
		env.close();
		cleanup();
	}
});

test(
	"a place is the same directory under every spelling: on macOS a firmlink spelling of a temp directory is refused",
	{ skip: !existsSync("/System/Volumes/Data/private/tmp") && "no firmlinks here" },
	async () => {
		useDeployment({});
		const env = fakeEnv("ur5e");
		const url = await env.listen();
		const dir = mkdtempSync("/tmp/pi-embodied-ticket-");
		made.push(dir);
		try {
			const firm = join("/System/Volumes/Data", realpathSync(dir), "confirm");
			const { c, close } = await serve("ur5e", url, { argv: ["--confirm-file", firm] });
			try {
				writeFileSync(join(dir, "confirm"), "move_delta\n");
				const r = await move(c);
				assert.equal(r.isError, true);
				assert.match(textOf(r), /the same directory as .*a temp directory, where the model may write/);
				assert.deepEqual(env.motions(), []);
			} finally {
				await close();
			}
		} finally {
			env.close();
			cleanup();
		}
	},
);

test("--serve starts nothing the model or another account could change: the deployment file, the python and the services tree are judged as a ticket's place", async () => {
	const ws = tempDir("pi-embodied-ws-");
	const operator = tempDir();
	const marker = join(operator, "python-ran");
	const fakePython = (dir: string) => {
		const py = join(dir, "python");
		writeFileSync(py, `#!/bin/sh\necho ran > ${JSON.stringify(marker)}\nexit 3\n`);
		chmodSync(py, 0o755);
		return py;
	};
	const services = join(operator, "services");
	mkdirSync(services, { mode: 0o700 });
	const places = [{ path: ws, why: "the test's workspace" }];
	const accounts = { euid: process.geteuid?.(), privateGroup: () => false };
	const deploymentIn = (dir: string, python: string, servicesDir = services) => {
		const file = join(dir, "embodied.json");
		writeFileSync(
			file,
			JSON.stringify({ deployments: { default: { python: { default: python }, services_dir: servicesDir } } }),
		);
		chmodSync(file, 0o600);
		process.env.PI_EMBODIED_CONFIG = file;
		return file;
	};
	const saved = process.env.PI_EMBODIED_CONFIG;
	try {
		const good = fakePython(operator);
		deploymentIn(operator, good);
		assert.equal(serveProblem(configReader(""), "libero", places, accounts), undefined, "all the operator's");
		const cases: [string, () => void, RegExp][] = [
			[
				"the deployment file in the workspace",
				() => deploymentIn(ws, good),
				/the deployment file .*lies in .*the test's workspace/,
			],
			[
				"the python in the workspace",
				() => deploymentIn(operator, fakePython(ws)),
				/the python .*lies in .*the test's workspace/,
			],
			[
				"the services tree in the workspace",
				() => deploymentIn(operator, good, ws),
				/the services tree .*lies in .*the test's workspace/,
			],
			[
				"a python on PATH in the workspace",
				() => {
					deploymentIn(operator, "python-of-the-test");
					writeFileSync(join(ws, "python-of-the-test"), "#!/bin/sh\n");
					chmodSync(join(ws, "python-of-the-test"), 0o755);
					process.env.PATH = `${ws}:${process.env.PATH}`;
				},
				/the python .*python-of-the-test\)? lies in .*the test's workspace/,
			],
		];
		const path = process.env.PATH;
		for (const [label, arrange, why] of cases) {
			arrange();
			const problem = serveProblem(configReader(""), "libero", places, accounts) ?? "";
			process.env.PATH = path;
			assert.match(problem, why, label);
			assert.match(
				problem,
				/^--serve does not start the env server: .*it reads no \.pi\/embodied\.json from its working directory$/,
				label,
			);
		}
		// The server starts the program it judged: a bare name is the first file on PATH that can be executed (one
		// that cannot, though it comes first, is not what a spawn runs), a relative path is taken from the services
		// tree the program starts in, and a name PATH does not hold starts nothing.
		const bin = join(operator, "bin");
		mkdirSync(bin, { mode: 0o700 });
		writeFileSync(join(ws, "python-of-the-test"), "no program\n");
		chmodSync(join(ws, "python-of-the-test"), 0o644);
		writeFileSync(join(bin, "python-of-the-test"), "#!/bin/sh\n");
		chmodSync(join(bin, "python-of-the-test"), 0o755);
		deploymentIn(operator, "python-of-the-test");
		process.env.PATH = `${ws}:${bin}:${path}`;
		assert.deepEqual(servePlan(configReader(""), "libero", places, accounts), {
			python: join(bin, "python-of-the-test"),
			services,
		});
		process.env.PATH = path;
		writeFileSync(join(services, "venv-python"), "#!/bin/sh\n");
		chmodSync(join(services, "venv-python"), 0o755);
		deploymentIn(operator, "./venv-python");
		assert.deepEqual(servePlan(configReader(""), "libero", places, accounts), {
			python: join(services, "venv-python"),
			services,
		});
		deploymentIn(operator, "python-nobody-has-installed");
		assert.match(
			serveProblem(configReader(""), "libero", places, accounts) ?? "",
			/^--serve does not start the env server: the python "python-nobody-has-installed" is not a program on PATH\./,
		);
		// A deployment file others may write.
		const shared = join(operator, "shared");
		mkdirSync(shared);
		chmodSync(shared, 0o777);
		deploymentIn(shared, good);
		assert.match(
			serveProblem(configReader(""), "libero", places, accounts) ?? "",
			/shared is writable by others .*change the deployment file/,
		);
		chmodSync(shared, 0o700);
		// The deployment file itself others may write.
		chmodSync(deploymentIn(operator, good), 0o606);
		assert.match(
			serveProblem(configReader(""), "libero", places, accounts) ?? "",
			/the deployment file .*embodied\.json is writable by others \(mode 0606\): chmod go-w it/,
		);
		// Through the server's own start, with its own places (the temp directories hold this test's files): refused
		// before anything runs.
		deploymentIn(operator, good);
		await assert.rejects(
			connect(parseArgs(["--robot", "libero", "--serve"], {})),
			/--serve does not start the env server: the deployment file .* a temp directory/,
		);
		assert.ok(!existsSync(marker), "the python never ran");
	} finally {
		process.env.PI_EMBODIED_CONFIG = saved;
		cleanup();
	}
});

test("a place that is the home or the root holds every file below it: the refusal says so and how to get out", () => {
	const home = tempDir("pi-embodied-home-");
	const savedHome = process.env.HOME;
	process.env.HOME = home;
	try {
		mkdirSync(join(home, ".pi", "agent"), { recursive: true, mode: 0o700 });
		const file = join(home, ".pi", "agent", "confirm-ur5e");
		for (const place of [home, "/"]) {
			const g = new OperatorGate({
				robot: "ur5e",
				real: true,
				sessionConfirmed: false,
				confirmFile: file,
				places: [{ path: place, why: "the server's working directory" }],
			});
			const why = g.authorise("move_delta") ?? "";
			assert.match(
				why,
				/lies in .*the server's working directory, where the model may write; with (the home|\/) as the model's place every file below it could be the model's: start the host \(or give the server a working directory\) in a project folder/,
				place,
			);
			assert.match(
				why,
				/PI_EMBODIED_MOTION_CONFIRMED=1 in the server's environment at its start authorises the whole session/,
			);
		}
	} finally {
		process.env.HOME = savedHome;
		cleanup();
	}
});

test("a link held below the workspace, or in a place that is not the first, counts as the model's", async () => {
	useDeployment({});
	const env = fakeEnv("ur5e");
	const url = await env.listen();
	const ws = tempDir("pi-embodied-ws-");
	const other = tempDir("pi-embodied-other-");
	const operator = tempDir();
	try {
		mkdirSync(join(ws, "deep", "er"), { recursive: true });
		symlinkSync(relative(join(ws, "deep", "er"), operator), join(ws, "deep", "er", "op"));
		symlinkSync(operator, join(other, "op"));
		const places = [
			{ path: ws, why: "the test's workspace" },
			{ path: other, why: "another place of the model's" },
		];
		for (const [file, why] of [
			[
				join(ws, "deep", "er", "op", "confirm"),
				/reached through a link in .*deep\/er, which lies in .*the test's workspace/,
			],
			[join(other, "op", "confirm"), /reached through a link in .*another place of the model's/],
		] as const) {
			const { c, close } = await serve("ur5e", url, { argv: ["--confirm-file", file], gate: { places } });
			try {
				writeFileSync(join(operator, "confirm"), "move_delta\n");
				assert.match(textOf(await move(c)), why);
				assert.ok(existsSync(join(operator, "confirm")));
			} finally {
				await close();
			}
		}
		assert.deepEqual(env.motions(), []);
	} finally {
		env.close();
		cleanup();
	}
});
