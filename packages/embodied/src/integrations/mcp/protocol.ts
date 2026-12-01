/**
 * A minimal MCP server over pi's MCP package (@earendil-works/pi-mcp, a client library: its JSON-RPC
 * types, protocol versions and `McpTransport` are reused here; the server side it does not have is
 * these two classes). `McpToolServer` answers `initialize`, `ping`, `tools/list` and `tools/call`
 * for one `ToolProvider` and honours `notifications/cancelled`; when the client declares `roots`, a call
 * that needs them asks `roots/list` and awaits the answer (`CallContext`, with the request's `_meta`):
 * a client that declares `roots.listChanged` is asked once, until `notifications/roots/list_changed` or
 * a failed answer; any other client at every such call, since nothing would tell of a change.
 * `StdioServerTransport` is the newline-delimited JSON-RPC stream on this process's stdin/stdout
 * (what `StdioTransport` speaks from the client side). Nothing else may write to stdout while it
 * runs: logs go to stderr.
 */

import {
	type CallToolResult,
	type ClientCapabilities,
	type InitializeResult,
	isJsonRpcNotification,
	isJsonRpcRequest,
	isJsonRpcResponse,
	JSON_RPC_ERROR_CODES,
	type JsonRpcId,
	type JsonRpcMessage,
	type JsonRpcRequest,
	type JsonRpcResponse,
	LATEST_PROTOCOL_VERSION,
	McpError,
	type McpTransport,
	type McpTransportCloseListener,
	type McpTransportErrorListener,
	type McpTransportMessageListener,
	parseJsonRpcMessage,
	type ServerCapabilities,
	SUPPORTED_PROTOCOL_VERSIONS,
	type Tool,
} from "@earendil-works/pi-mcp";

/** The client's answer to `roots/list`: its roots' URIs, or why there is none. */
export type RootsAnswer = { uris: string[] } | { error: string };

/** What the client told that one call may need. */
export type CallContext = {
	/** The `tools/call` request's `_meta` (Codex attaches the model's sandbox state there). */
	meta?: Record<string, unknown>;
	/** The client's current roots; undefined when it declares no `roots` capability. */
	roots(): Promise<RootsAnswer> | undefined;
};

/** What a server exposes: its identity, the tools, and how a call runs. */
export type ToolProvider = {
	info: { name: string; version: string; title?: string };
	instructions?: string;
	/** Capabilities declared beside `tools` (an experimental one, say). */
	capabilities?: ServerCapabilities;
	list(): Promise<Tool[]> | Tool[];
	/** Run a tool; an unknown tool throws `McpError` (a protocol error), a failed run returns `isError`. */
	call(
		name: string,
		args: Record<string, unknown>,
		signal: AbortSignal,
		context?: CallContext,
	): Promise<CallToolResult>;
};

/** How many changes of the client's roots one call waits through before it gives up. */
export const ROOTS_CHANGES_WAITED = 8;
/** How long the server waits for the client's answer to a request it sent (`roots/list`). */
export const CLIENT_REQUEST_TIMEOUT_MS = 10_000;

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);

/** The protocol version answered: the client's when this server knows it, else the latest. */
export const negotiate = (asked: unknown) =>
	typeof asked === "string" && (SUPPORTED_PROTOCOL_VERSIONS as readonly string[]).includes(asked)
		? asked
		: LATEST_PROTOCOL_VERSION;

export class McpToolServer {
	private readonly pending = new Map<JsonRpcId, AbortController>();
	/** The requests this server sent the client, by id, until answered. */
	private readonly outgoing = new Map<JsonRpcId, (response: JsonRpcResponse | Error) => void>();
	private nextId = 0;
	private closed = false;
	private readonly provider: ToolProvider;
	private readonly transport: McpTransport;
	/** The capabilities the client declared in its (first) `initialize`. */
	private client: ClientCapabilities | undefined;
	/** The latest `roots/list` asked (undefined: not asked yet, the roots changed, or the answer was an error). */
	private rootsAnswer: Promise<RootsAnswer> | undefined;
	/** Counts `notifications/roots/list_changed`: a call that waited across one asks again. */
	private rootsChanged = 0;
	private readonly requestTimeoutMs: number;

	constructor(provider: ToolProvider, transport: McpTransport, o: { requestTimeoutMs?: number } = {}) {
		this.provider = provider;
		this.transport = transport;
		this.requestTimeoutMs = o.requestTimeoutMs ?? CLIENT_REQUEST_TIMEOUT_MS;
	}

	async start(): Promise<void> {
		this.transport.onMessage((m) => void this.handle(m));
		this.transport.onClose(() => {
			this.closed = true;
			for (const c of this.pending.values()) c.abort();
			this.pending.clear();
			for (const settle of this.outgoing.values()) settle(new Error("the connection closed"));
			this.outgoing.clear();
		});
		await this.transport.start();
	}

	async close(): Promise<void> {
		await this.transport.close();
	}

	/** Send the client a request; its result, or a rejection with its error, the close or the timeout. */
	private request(method: string, params: Record<string, unknown>, timeoutMs: number): Promise<unknown> {
		const id = `pi-embodied-${++this.nextId}`;
		return new Promise<unknown>((resolve, reject) => {
			const timer = setTimeout(() => settle(new Error(`no answer to ${method} in ${timeoutMs} ms`)), timeoutMs);
			const settle = (response: JsonRpcResponse | Error) => {
				clearTimeout(timer);
				this.outgoing.delete(id);
				if (response instanceof Error) reject(response);
				else if ("error" in response) reject(new McpError(response.error.code, response.error.message));
				else resolve(response.result);
			};
			if (this.closed) return settle(new Error("the connection closed"));
			this.outgoing.set(id, settle);
			this.transport
				.send({ jsonrpc: "2.0", id, method, params })
				.catch((err: unknown) => settle(err instanceof Error ? err : new Error(String(err))));
		});
	}

	/** Ask the client for its roots (the caller keeps the answer). */
	private askRoots(): Promise<RootsAnswer> {
		return this.request("roots/list", {}, this.requestTimeoutMs).then(
			(result): RootsAnswer => {
				const roots = isObject(result) ? result.roots : undefined;
				if (!Array.isArray(roots)) return { error: "roots/list answered without a roots list" };
				const uris: string[] = [];
				for (const r of roots) {
					if (!isObject(r) || typeof r.uri !== "string")
						return { error: "roots/list answered a root without a uri" };
					uris.push(r.uri);
				}
				return { uris };
			},
			(err: unknown): RootsAnswer => ({ error: err instanceof Error ? err.message : String(err) }),
		);
	}

	/**
	 * The client's current roots. A client that tells of changes (`roots.listChanged`): the latest answer,
	 * asked now when there is none, and asked again when the roots changed while this call waited; an
	 * error goes to every call that waited for that answer and the next call asks again. Any other client
	 * is asked at every call.
	 */
	private async roots(): Promise<RootsAnswer> {
		if (this.client?.roots?.listChanged !== true) return this.askRoots();
		for (let rounds = 0; ; rounds++) {
			if (rounds === ROOTS_CHANGES_WAITED)
				return { error: `the roots changed ${rounds} times while this call waited` };
			const changed = this.rootsChanged;
			this.rootsAnswer ??= this.askRoots();
			const asked = this.rootsAnswer;
			const answer = await asked;
			if (changed !== this.rootsChanged) continue;
			if ("error" in answer && asked === this.rootsAnswer) this.rootsAnswer = undefined;
			return answer;
		}
	}

	private async handle(message: JsonRpcMessage): Promise<void> {
		if (isJsonRpcRequest(message)) return this.serve(message);
		if (isJsonRpcResponse(message)) {
			// The answer to a request this server sent (an unknown id is ignored).
			this.outgoing.get(message.id)?.(message);
			return;
		}
		if (isJsonRpcNotification(message)) {
			if (message.method === "notifications/cancelled") {
				const id = (message.params as { requestId?: JsonRpcId } | undefined)?.requestId;
				if (id !== undefined) this.pending.get(id)?.abort();
			} else if (message.method === "notifications/roots/list_changed") {
				this.rootsChanged++;
				this.rootsAnswer = undefined;
			}
		}
	}

	private async serve(message: JsonRpcRequest): Promise<void> {
		const controller = new AbortController();
		this.pending.set(message.id, controller);
		try {
			const result = await this.dispatch(message, controller.signal);
			await this.reply({ jsonrpc: "2.0", id: message.id, result });
		} catch (err) {
			const e =
				err instanceof McpError
					? { code: err.code, message: err.message, ...(err.data === undefined ? {} : { data: err.data }) }
					: {
							code: JSON_RPC_ERROR_CODES.internalError,
							message: err instanceof Error ? err.message : String(err),
						};
			await this.reply({ jsonrpc: "2.0", id: message.id, error: e });
		} finally {
			this.pending.delete(message.id);
		}
	}

	private async reply(message: JsonRpcMessage) {
		if (this.closed) return;
		await this.transport.send(message).catch(() => {});
	}

	private async dispatch(req: JsonRpcRequest, signal: AbortSignal): Promise<unknown> {
		const params = (req.params ?? {}) as Record<string, unknown>;
		switch (req.method) {
			case "initialize": {
				const declared = isObject(params.capabilities) ? (params.capabilities as ClientCapabilities) : {};
				// A client that initialises again keeps the roots either declaration names, asked at every call.
				if (this.client === undefined) this.client = declared;
				else {
					this.client = this.client.roots || declared.roots ? { ...declared, roots: {} } : declared;
					this.rootsAnswer = undefined;
				}
				const result: InitializeResult = {
					protocolVersion: negotiate(params.protocolVersion),
					capabilities: { ...this.provider.capabilities, tools: {} },
					serverInfo: this.provider.info,
					...(this.provider.instructions ? { instructions: this.provider.instructions } : {}),
				};
				return result;
			}
			case "ping":
				return {};
			case "tools/list":
				return { tools: await this.provider.list() };
			case "tools/call": {
				const name = params.name;
				if (typeof name !== "string")
					throw new McpError(JSON_RPC_ERROR_CODES.invalidParams, "tools/call: params.name must be a string");
				const args = params.arguments;
				if (args !== undefined && (typeof args !== "object" || args === null || Array.isArray(args)))
					throw new McpError(JSON_RPC_ERROR_CODES.invalidParams, "tools/call: params.arguments must be an object");
				const meta = isObject(params._meta) ? params._meta : undefined;
				return this.provider.call(name, (args ?? {}) as Record<string, unknown>, signal, {
					meta,
					roots: () => (this.client?.roots ? this.roots() : undefined),
				});
			}
			default:
				throw new McpError(JSON_RPC_ERROR_CODES.methodNotFound, `Method not found: ${req.method}`);
		}
	}
}

/** Listener bookkeeping (pi-mcp's `TransportEvents` is not exported; this is the same contract). */
class Listeners {
	message = new Set<McpTransportMessageListener>();
	error = new Set<McpTransportErrorListener>();
	close = new Set<McpTransportCloseListener>();
	closed = false;
	emitClose() {
		if (this.closed) return;
		this.closed = true;
		for (const l of this.close) l();
	}
}

/**
 * The server end of MCP's stdio transport: one JSON-RPC message per line on `input` (default
 * `process.stdin`), replies on `output` (default `process.stdout`). EOF on `input` closes it.
 */
export class StdioServerTransport implements McpTransport {
	private readonly l = new Listeners();
	private buffer = "";
	private readonly input: NodeJS.ReadableStream;
	private readonly output: NodeJS.WritableStream;

	constructor(o: { input?: NodeJS.ReadableStream; output?: NodeJS.WritableStream } = {}) {
		this.input = o.input ?? process.stdin;
		this.output = o.output ?? process.stdout;
	}

	async start(): Promise<void> {
		this.input.setEncoding?.("utf8");
		this.input.on("data", (chunk: string | Buffer) => this.feed(chunk.toString()));
		this.input.on("end", () => this.l.emitClose());
		this.input.on("error", (err: Error) => {
			for (const fn of this.l.error) fn(err);
		});
		this.input.resume?.();
	}

	private feed(text: string) {
		this.buffer += text;
		for (;;) {
			const at = this.buffer.indexOf("\n");
			if (at < 0) return;
			const line = this.buffer.slice(0, at).trim();
			this.buffer = this.buffer.slice(at + 1);
			if (!line) continue;
			let message: JsonRpcMessage;
			try {
				message = parseJsonRpcMessage(JSON.parse(line));
			} catch (err) {
				for (const fn of this.l.error) fn(err instanceof Error ? err : new Error(String(err)));
				continue;
			}
			for (const fn of this.l.message) fn(message);
		}
	}

	async send(message: JsonRpcMessage): Promise<void> {
		if (this.l.closed) throw new Error("stdio transport closed");
		await new Promise<void>((resolve, reject) =>
			this.output.write(`${JSON.stringify(message)}\n`, (err?: Error | null) => (err ? reject(err) : resolve())),
		);
	}

	async close(): Promise<void> {
		this.l.emitClose();
		this.input.pause?.();
	}

	onMessage(listener: McpTransportMessageListener): () => void {
		this.l.message.add(listener);
		return () => this.l.message.delete(listener);
	}

	onError(listener: McpTransportErrorListener): () => void {
		this.l.error.add(listener);
		return () => this.l.error.delete(listener);
	}

	onClose(listener: McpTransportCloseListener): () => void {
		this.l.close.add(listener);
		return () => this.l.close.delete(listener);
	}
}
