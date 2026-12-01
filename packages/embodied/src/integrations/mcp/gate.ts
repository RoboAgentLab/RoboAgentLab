/**
 * The operator gate the MCP server itself enforces on a real robot (./tools.ts `isReal`), whatever
 * the host: Codex 0.160 runs no plugin hooks (it lists `plugin_hooks` as a removed feature), so the
 * PreToolUse hook (./hook.ts) protects nothing there, and `codex exec --approve-for-me` lets the model
 * answer Codex's own tool approval itself. The hook stays a second layer for Claude Code; this is the
 * layer that does not depend on the host. On a real robot every motion tool and `reset` is refused
 * unless the operator authorised it through one of two channels meant to lie out of the model's reach:
 *
 *   PI_EMBODIED_MOTION_CONFIRMED=1   in the server's environment at launch (1, true or yes; any other
 *                                    value, 0 included, confirms nothing): the WHOLE SESSION is
 *                                    authorised (the model cannot change a running server's
 *                                    environment). For a bench with nobody in reach of the arm.
 *   --confirm-file <path>            a per-call ticket (recommended): the operator writes the tool's
 *                                    name into the file; the next call of that tool consumes it (the
 *                                    file is removed) and no other call does. A ticket for another
 *                                    tool is left in place and the call refused; an empty file, an
 *                                    unreadable one or a ticket older than TICKET_TTL_MS refuses too
 *                                    (a stale ticket is removed, whatever tool it names).
 *
 * The gate takes a ticket only from where its rules find that the model and other accounts could
 * not have written it. At every motion and `robot_status` call (and at start, for the log, with what
 * the server can judge without the host) the confirm file is judged as the system resolves it:
 *
 *   - its directory, and each directory holding a link on the way to it, must lie outside every
 *     place the model may write (compared in one case and Unicode form, as a volume that does not
 *     tell them apart would): the server's working directory and the temp directories
 *     (`os.tmpdir()`, $TMPDIR, $TMP, $TEMP, /tmp, /var/tmp, /dev/shm, and /var/folders on macOS),
 *     the roots the client lists (Claude Code lists its working directories; asked by a gated call
 *     that needs them, kept while a client that declares `roots.listChanged` says nothing changed,
 *     and the call waits for the answer) and the sandbox Codex attaches to each call
 *     (`_meta["codex/sandbox-state"]`, sent because the server declares that experimental
 *     capability: the paths the model may write in this turn, and its workspace whatever this
 *     turn's access to it, since the model may have written there in an earlier turn; the server's
 *     working directory counts beside them). A Codex call whose model runs without a sandbox (danger-full-access, a sandbox of
 *     none, a disabled or unrestricted profile) or under auto review (a reviewer model, not the
 *     operator, approves commands outside the sandbox), a Codex call without that state, or a
 *     sandbox state or roots answer the server cannot read (a root that is not a `file:` URI, say)
 *     mean the model may write anywhere: every ticket is refused (the session channel still works),
 *     at that call and, since a file may be the model's from then on, at every later call until the
 *     server is started again; a ticket that was there when the server started is refused too. The
 *     server judges what the host says of the calls that reach it, no more: see the README for what
 *     that leaves to the host;
 *   - no other account may change it: those directories and each directory above them belong to
 *     this user or root and are not writable by group or others (on Linux, with nsswitch reading
 *     users and groups from local sources, a group that holds no other account in /etc/group and
 *     /etc/passwd counts as the user's: a user private group; above a directory, a sticky one such
 *     as /tmp is fine, since only an entry's owner, the directory's owner or root renames entries);
 *   - the ticket itself is opened at that resolved place without following a link or waiting on a
 *     pipe, and must be a plain file with one link (another link could be written from elsewhere),
 *     this user's or root's, not writable by other accounts.
 *
 * A confirm file that fails is not read: the motion is refused with the reason and where the confirm
 * file must lie (`WHERE_TICKETS_COUNT`), and so is every motion while it fails; a file that is no
 * ticket is left in place, with its remedy.
 *
 * A ticket that cannot be removed does not authorise anything (it would authorise every call): fail
 * closed. Simulators are not gated here (the hosts' own approval still applies), and nothing here
 * replaces the env server's limits or the hardware E-stop.
 */

import {
	accessSync,
	closeSync,
	constants,
	fstatSync,
	lstatSync,
	openSync,
	readFileSync,
	readlinkSync,
	readSync,
	realpathSync,
	type Stats,
	statSync,
	unlinkSync,
} from "node:fs";
import { homedir, tmpdir, userInfo } from "node:os";
import { basename, dirname, isAbsolute, join, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";
import type { RootsAnswer } from "./protocol.ts";

/** The environment variable whose value 1, true or yes at launch authorises the whole session (`confirms`). */
export const CONFIRMED_ENV = "PI_EMBODIED_MOTION_CONFIRMED";
/** A ticket older than this is stale: the operator wrote it for a call that did not come. */
export const TICKET_TTL_MS = 10 * 60_000;
/** The experimental capability under which Codex attaches the model's sandbox to each `tools/call`. */
export const CODEX_SANDBOX_STATE = "codex/sandbox-state";
/**
 * How far behind this process's clock a file's change time may lie though the file was changed later: a kernel
 * stamps files from a coarser clock (Linux: the last timer tick, up to some milliseconds old).
 */
export const CLOCK_SLACK_MS = 50;
/** A ticket is the tool's name on its first line: only the file's first 4096 bytes are read. */
const TICKET_MAX_BYTES = 4096;
/** Where a ticket must lie, for the refusals. */
export const WHERE_TICKETS_COUNT =
	"The confirm file must be a plain file in a directory only the operator can write: outside the workspace, the temp directories and every directory the host lets the model write, not writable by other accounts, reached through no link the model or another account could change; the file itself not writable by group or others. The server refuses it wherever it finds otherwise, and every ticket once a call came under Codex's danger-full-access or auto review, until it is started again.";

/** Whether a `PI_EMBODIED_MOTION_CONFIRMED` value confirms the session: 1, true or yes, nothing else (not 0). */
export const confirms = (value: string | undefined) => /^(1|true|yes)$/i.test((value ?? "").trim());

/** A directory the model may write, and why the server counts it. */
export type Place = { path: string; why: string };

/** What the host told about one call: its `_meta` (Codex's sandbox state) and the client's roots. */
export type HostView = { meta?: Record<string, unknown>; roots?: RootsAnswer };

/**
 * Where the model may write: these places, or anywhere (the reason). `open`: anywhere because the host runs the
 * model without a sandbox the server can read, not because the server could not learn this call's places.
 */
export type Writable = { places: Place[]; anywhere?: string; open?: true };

/** The accounts the ownership rules compare with (tests name their own). */
export type Accounts = {
	/** This process's effective uid; undefined: no POSIX owners to judge (default `process.geteuid()`). */
	euid: number | undefined;
	/** Whether a group holds no account but this user (default `privateGroup`). */
	privateGroup: (gid: number) => boolean;
};

export type GateOptions = {
	robot: string;
	/** `isReal(robot)`: only a real robot is gated. */
	real: boolean;
	/** `PI_EMBODIED_MOTION_CONFIRMED` confirmed the session when the server started (`confirms`). */
	sessionConfirmed: boolean;
	/** `--confirm-file`: where the operator writes per-call tickets. */
	confirmFile?: string;
	/** The places the server itself knows the model may write (default `serverPlaces()`). */
	places?: readonly Place[];
	now?: () => number;
} & Partial<Accounts>;

/** What the confirm file holds right now (not consumed); a file that is no ticket comes with its remedy. */
export type Ticket = { tool: string; ageMs: number; changedMs: number } | { error: string; remedy: string } | undefined;

/** `~` or `~/x` as the operator's home; anything else unchanged. */
export function expandHome(path: string): string {
	return path === "~" ? homedir() : path.startsWith("~/") ? homedir() + path.slice(1) : path;
}

const isObject = (v: unknown): v is Record<string, unknown> => typeof v === "object" && v !== null && !Array.isArray(v);
// As ../../robot.ts `message`, here so that the hook (./hook.ts) can read `confirms` without loading the robot.
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
const code = (err: unknown) => (err as NodeJS.ErrnoException).code ?? message(err);

/** The places the server knows without the host: its working directory and the temp directories. */
export function serverPlaces(cwd: string = process.cwd(), env: NodeJS.ProcessEnv = process.env): Place[] {
	const temp = [tmpdir(), env.TMPDIR, env.TMP, env.TEMP, "/tmp", "/var/tmp", "/dev/shm"];
	if (process.platform === "darwin") temp.push("/var/folders");
	const seen = new Set<string>();
	const places: Place[] = [{ path: resolve(cwd), why: "the server's working directory" }];
	for (const t of temp)
		if (t && !seen.has(resolve(t))) {
			seen.add(resolve(t));
			places.push({ path: resolve(t), why: "a temp directory" });
		}
	return places;
}

/** The base directory of a glob (the components before the first wildcard), or undefined for none. */
function globBase(pattern: string): string | undefined {
	const parts = pattern.split("/");
	const i = parts.findIndex((p) => /[*?[\]{}]/.test(p));
	const base = (i < 0 ? parts : parts.slice(0, i)).join("/");
	return base && base !== "/" ? base : undefined;
}

/** The local path of a `file:` URI (as hosts send roots and Codex its sandbox cwd); throws for any other. */
function filePath(uri: string): string {
	const url = new URL(uri);
	if (url.protocol !== "file:") throw new Error(`not a file: URI: ${uri}`);
	const path = fileURLToPath(url);
	if (path.includes("\0")) throw new Error(`a NUL in ${uri}`);
	return path;
}

/**
 * Where Codex's sandbox state (what Codex 0.167 sends in `_meta["codex/sandbox-state"]`) lets the model
 * write: every entry whose access is not read or none, with `root` meaning the whole file system. A
 * profile, file system type, path kind or access the server does not know means it cannot tell, so
 * anywhere.
 */
export function codexWritable(state: unknown): Writable {
	const why = "a place the host's sandbox opens to the model (Codex)";
	const unread = (what: string): Writable => ({
		places: [],
		anywhere: `the host's sandbox state (Codex) cannot be read (${what}), so the model may write anywhere`,
	});
	if (!isObject(state)) return unread("not an object");
	const profile = state.permissionProfile;
	if (!isObject(profile)) return unread("no permissionProfile");
	if (profile.type === "disabled")
		return { places: [], anywhere: "the host runs the model without a sandbox (Codex: permission profile disabled)" };
	if (profile.type !== "managed") return unread(`permission profile ${JSON.stringify(profile.type)}`);
	const fs = profile.file_system;
	if (!isObject(fs)) return unread("no file_system");
	if (fs.type === "unrestricted")
		return { places: [], anywhere: "the host's sandbox lets the model write the whole file system (Codex)" };
	if (fs.type !== "restricted") return unread(`file system ${JSON.stringify(fs.type)}`);
	if (!Array.isArray(fs.entries)) return unread("no file system entries");
	let cwd: string | undefined;
	try {
		cwd = typeof state.sandboxCwd === "string" ? filePath(state.sandboxCwd) : undefined;
	} catch {
		return unread(`sandboxCwd ${JSON.stringify(state.sandboxCwd)}`);
	}
	const places: Place[] = [];
	for (const e of fs.entries) {
		if (!isObject(e)) return unread("an entry that is not an object");
		if (e.access === "read" || e.access === "none") continue;
		if (e.access !== "write") return unread(`access ${JSON.stringify(e.access)}`);
		const p = e.path;
		if (isObject(p) && p.type === "path" && typeof p.path === "string" && isAbsolute(p.path)) {
			places.push({ path: p.path, why });
			continue;
		}
		if (isObject(p) && p.type === "glob_pattern" && typeof p.pattern === "string" && isAbsolute(p.pattern)) {
			const base = globBase(p.pattern);
			if (!base) return { places: [], anywhere: `the host's sandbox lets the model write ${p.pattern} (Codex)` };
			places.push({ path: base, why });
			continue;
		}
		const kind = isObject(p) && p.type === "special" && isObject(p.value) ? p.value.kind : undefined;
		if (kind === "root")
			return { places: [], anywhere: "the host's sandbox lets the model write the whole file system (Codex)" };
		if (kind === "slash_tmp") places.push({ path: "/tmp", why });
		else if (kind === "tmpdir") places.push({ path: tmpdir(), why });
		else if (kind === "project_roots" && cwd) places.push({ path: cwd, why });
		else return unread(`a writable entry ${JSON.stringify(p)}`);
	}
	// The workspace counts whatever this turn's access to it: the state says where the model may write now, not
	// where it wrote in an earlier turn of the ticket's life.
	if (cwd && !places.some((p) => p.path === cwd)) places.push({ path: cwd, why: "the host's workspace (Codex)" });
	return { places };
}

/** Where the host says the model may write for this call: the client's roots and Codex's sandbox state. */
export function hostWritable(view: HostView | undefined): Writable {
	const places: Place[] = [];
	if (view?.roots) {
		if ("error" in view.roots)
			return { places, anywhere: `the host did not list its workspace roots (${view.roots.error})` };
		for (const uri of view.roots.uris) {
			try {
				places.push({ path: filePath(uri), why: "a root the host lists (its workspace)" });
			} catch {
				return { places, anywhere: `the host lists a root the server cannot read (${uri})` };
			}
		}
	}
	const meta = view?.meta;
	const turn = meta?.["x-codex-turn-metadata"];
	const state = meta?.[CODEX_SANDBOX_STATE] ?? meta?.[`${CODEX_SANDBOX_STATE}-meta`];
	// Codex's turn metadata says whether the model has a sandbox and who approves commands outside it: metadata
	// that is no object, or a sandbox state without it, leaves both unknown.
	if (turn !== undefined && !isObject(turn))
		return { places, anywhere: "the host (Codex) sent turn metadata the server cannot read", open: true };
	if (state !== undefined && turn === undefined)
		return { places, anywhere: "the host (Codex) attached a sandbox state without its turn metadata", open: true };
	if (isObject(turn) && (turn.sandbox_mode === "danger-full-access" || turn.sandbox === "none"))
		return {
			places,
			anywhere: `the host runs the model without a sandbox (Codex: sandbox ${JSON.stringify(turn.sandbox)}, mode ${JSON.stringify(turn.sandbox_mode)})`,
			open: true,
		};
	// Codex's auto review lets a reviewer model, not the operator, approve a command outside the sandbox; a
	// turn that does not say whether it is on cannot be told apart from one where it is.
	if (isObject(turn) && turn.auto_review_enabled !== false)
		return {
			places,
			anywhere: `the host lets a reviewer model approve commands outside the sandbox (Codex auto review: ${JSON.stringify(turn.auto_review_enabled)})`,
			open: true,
		};
	// Codex (its turn metadata) runs a plugin's server in the plugin's directory: without the state the
	// workspace is unknown.
	if (state === undefined && turn !== undefined)
		return { places, anywhere: "the host (Codex) attached no sandbox state to the call" };
	if (state !== undefined) {
		const codex = codexWritable(state);
		if (codex.anywhere) return { places, anywhere: codex.anywhere, open: true };
		return { places: [...places, ...codex.places] };
	}
	return { places };
}

/**
 * Whether group `gid` holds no account but `user` in these /etc/group and /etc/passwd texts (a user
 * private group): listed, with no other member and no other account's primary group. A file that
 * imports from elsewhere (a `+` or `-` line) proves nothing.
 */
export function groupPrivateTo(user: string, gid: number, group: string, passwd: string): boolean {
	const lines = (text: string) =>
		text
			.split("\n")
			.map((l) => l.trim())
			.filter((l) => l !== "" && !l.startsWith("#"));
	if ([...lines(group), ...lines(passwd)].some((l) => l.startsWith("+") || l.startsWith("-"))) return false;
	let listed = false;
	for (const line of lines(group)) {
		const f = line.split(":");
		if (f.length < 4 || f[2].trim() === "" || Number(f[2]) !== gid) continue;
		listed = true;
		if (
			f[3]
				.split(",")
				.map((m) => m.trim())
				.some((m) => m !== "" && m !== user)
		)
			return false;
	}
	if (!listed) return false;
	for (const line of lines(passwd)) {
		const f = line.split(":");
		if (f.length >= 4 && f[3].trim() !== "" && Number(f[3]) === gid && f[0] !== user) return false;
	}
	return true;
}

/**
 * Whether /etc/nsswitch.conf takes users and groups from local sources only (`files`, `compat` without
 * its `+` lines, `systemd`), whose members /etc/group and /etc/passwd list.
 */
export function accountsInFiles(nsswitch: string): boolean {
	const named = new Set<string>();
	for (const raw of nsswitch.split("\n")) {
		const line = raw.trim();
		if (line === "" || line.startsWith("#")) continue;
		// As glibc reads it: the database's name ends at a blank or ':'; any line naming it counts.
		const m = /^([^\s:]+)\s*:?(.*)$/.exec(line);
		const db = m?.[1] ?? "";
		if (!["passwd", "group", "initgroups"].includes(db)) continue;
		const sources = (m?.[2] ?? "")
			.replace(/\[[^\]]*\]/g, " ")
			.split(/\s+/)
			.filter(Boolean);
		if (sources.length === 0 || sources.some((x) => !["files", "compat", "systemd"].includes(x))) return false;
		named.add(db);
	}
	return named.has("passwd") && named.has("group");
}

/** What `privateGroup` reads: the platform, this process's user and the account files. */
export type AccountFiles = { platform: string; user: string; group: string; passwd: string; nsswitch: string };

/** The system's accounts: /etc/nsswitch.conf first (macOS has none, and nothing else is read there). */
export const systemAccounts = (): AccountFiles => ({
	platform: process.platform,
	nsswitch: readFileSync("/etc/nsswitch.conf", "utf8"),
	group: readFileSync("/etc/group", "utf8"),
	passwd: readFileSync("/etc/passwd", "utf8"),
	user: userInfo().username,
});

/**
 * `groupPrivateTo` for this process's user on Linux with the accounts in files; false elsewhere (macOS
 * keeps memberships in its directory service: /etc/group lists `everyone` with no member) and when the
 * files cannot be read.
 */
export function privateGroup(gid: number, read: () => AccountFiles = systemAccounts): boolean {
	try {
		const a = read();
		return a.platform === "linux" && accountsInFiles(a.nsswitch) && groupPrivateTo(a.user, gid, a.group, a.passwd);
	} catch {
		return false;
	}
}

/** Why `st`'s mode lets an account other than this user (or root) write it, else undefined. */
function othersWrite(st: Stats, accounts: Accounts): string | undefined {
	const mode = `mode ${modeOf(st)}`;
	if (st.mode & 0o002) return `writable by others (${mode})`;
	if (st.mode & 0o020 && !accounts.privateGroup(st.gid))
		return `writable by group ${st.gid} (${mode}), which holds other accounts or cannot be shown not to`;
	return undefined;
}

const modeOf = (st: Stats) => (st.mode & 0o7777).toString(8).padStart(4, "0");

/**
 * Why another account could place or swap a ticket in `dir` (resolved; `accounts.euid` set), or change a
 * link in it (`there` says which), else undefined.
 */
function accountsProblem(dir: string, accounts: Accounts, there = "write a ticket there"): string | undefined {
	for (let p = dir; ; p = dirname(p)) {
		let st: Stats;
		try {
			st = lstatSync(p);
		} catch (err) {
			return `${p} cannot be examined (${code(err)})`;
		}
		if (st.uid !== accounts.euid && st.uid !== 0)
			return `${p} belongs to uid ${st.uid}, not to this server's user (uid ${accounts.euid}) or root, so its owner could ${p === dir ? there : "swap the directory below it"}: the directories must belong to the account the server runs as, or to root`;
		const others = othersWrite(st, accounts);
		// Above the directory a sticky one is fine: only an entry's owner, the directory's owner (both this
		// user or root, as checked) or root renames its entries.
		if (others && (p === dir || !(st.mode & 0o1000)))
			return p === dir
				? `${p} is ${others}, so another account could ${there}: chmod go-w it, or choose a directory only the operator can write`
				: `${p} is ${others}, so another account could swap the directory below it: choose a directory under parents no other account can write, or have ${p} made sticky or not writable by others`;
		if (dirname(p) === p) return undefined;
	}
}

/**
 * `dir` resolved as the system resolves it, component by component, with the directory holding each
 * link followed on the way: whoever can write one of those can point the confirm file elsewhere.
 */
function walk(dir: string, label = "its directory"): { dir: string; holders: string[] } | { error: string } {
	const holders: string[] = [];
	const todo = dir.split(sep).filter((c) => c !== "" && c !== ".");
	let at: string = sep;
	for (let follows = 0; todo.length > 0; ) {
		const name = todo.shift() as string;
		if (name === "..") {
			at = dirname(at);
			continue;
		}
		const next = join(at, name);
		try {
			if (lstatSync(next).isSymbolicLink()) {
				if (++follows > 64) return { error: `${label} ${dir} cannot be resolved (too many links)` };
				const target = readlinkSync(next);
				holders.push(at);
				todo.unshift(...target.split(sep).filter((c) => c !== "" && c !== "."));
				if (isAbsolute(target)) at = sep;
				continue;
			}
		} catch (err) {
			const c = code(err);
			return {
				error: `${label} ${dir} cannot be resolved (${c} at ${next})${c === "ENOENT" && label === "its directory" ? ": create it where only the operator can write" : ""}`,
			};
		}
		at = next;
	}
	return { dir: at, holders };
}

/** A place as the system resolves it, or as written when it does not resolve (it does not exist, say). */
function resolved(path: string): string {
	try {
		return realpathSync.native(path);
	} catch {
		return resolve(path);
	}
}

/**
 * Whether `path` is `dir` or below it, compared in one case and Unicode form: on a volume that does not
 * tell them apart two spellings name one file (more refusals on one that does, never fewer).
 */
export function within(path: string, dir: string): boolean {
	const fold = (s: string) => s.normalize("NFC").toLowerCase();
	const [p, d] = [fold(path), fold(dir)];
	return p === d || p.startsWith(d.endsWith(sep) ? d : d + sep);
}

/**
 * Where the ticket of confirm file `file` is read now (its directory resolved by the system, links
 * included), or why the file cannot carry the operator's tickets: a place in `writable` holds it, the
 * model may write anywhere, or another account could write or swap it.
 */
export function ticketPlace(
	file: string,
	writable: Writable,
	accounts: Accounts,
): { path: string } | { problem: string } {
	if (writable.anywhere) return { problem: `${writable.anywhere}: any file could be the model's` };
	const walked = walk(dirname(file));
	if ("error" in walked) return { problem: walked.error };
	const { dir, holders } = walked;
	const path = join(dir, basename(file));
	const problem =
		placeProblem(file, path, [dir, ...holders], holders, writable) ??
		(accounts.euid === undefined
			? undefined
			: (accountsProblem(dir, accounts) ??
				holders
					.map((h) => accountsProblem(h, accounts, "point the link in it elsewhere"))
					.find((p) => p !== undefined)));
	return problem ? { problem } : { path };
}

/**
 * Why `subject`, resolved to `real` through links held in `holders`, lies where the model may write: in a place
 * of `writable` by its spelling, through a link held in one, or (`starts` and every directory above them) in the
 * same directory under another spelling (a macOS firmlink, a bind mount), compared by device and inode.
 */
function placeProblem(
	subject: string,
	real: string,
	starts: string[],
	holders: string[],
	writable: Writable,
): string | undefined {
	for (const place of writable.places) {
		const where = resolved(place.path);
		if (within(real, where))
			return `${real === subject ? subject : `${subject} (resolved: ${real})`} lies in ${where}, ${place.why}, where the model may write${broad(where)}`;
		const holder = holders.find((h) => within(h, where));
		if (holder !== undefined)
			return `${subject} is reached through a link in ${holder}${holder === where ? "" : `, which lies in ${where}`}, ${place.why}: the model could point it elsewhere${broad(where)}`;
	}
	const ids = new Map<string, string>();
	for (const place of writable.places)
		try {
			const st = statSync(resolved(place.path));
			ids.set(`${st.dev}:${st.ino}`, `${resolved(place.path)}, ${place.why}`);
		} catch {}
	for (const start of starts)
		for (let p = start; ; p = dirname(p)) {
			let st: Stats;
			try {
				st = lstatSync(p);
			} catch (err) {
				return `${p} cannot be examined (${code(err)})`;
			}
			const hit = ids.get(`${st.dev}:${st.ino}`);
			if (hit) return `${subject} lies in ${p}, the same directory as ${hit}, where the model may write`;
			if (dirname(p) === p) break;
		}
	return undefined;
}

/** For a place that is the home or the root: every file below it is the model's, and how to get out of that. */
function broad(where: string): string {
	if (where !== resolved(homedir()) && where !== sep) return "";
	return `; with ${where === sep ? "/" : "the home"} as the model's place every file below it could be the model's: start the host (or give the server a working directory) in a project folder`;
}

/**
 * Why a file or directory the server is to run from (`what`: the deployment file, the python, the services
 * tree) could be changed by the model or another account, judged as a ticket's place is, the path's own last
 * link included: outside every place of `writable`, it and the directories above it, and the directory of
 * every link on the way, not writable by other accounts; else undefined.
 */
export function changeableBy(
	what: string,
	path: string,
	kind: "file" | "dir",
	writable: Writable,
	accounts: Accounts,
): string | undefined {
	if (writable.anywhere) return `${writable.anywhere}: any file could be the model's`;
	const walked = walk(resolve(path), what);
	if ("error" in walked) return walked.error;
	const { dir: real, holders } = walked;
	const placed = placeProblem(`${what} ${path}`, real, [real, ...holders], holders, writable);
	if (placed || accounts.euid === undefined) return placed;
	const change = `change ${what}`;
	if (kind === "file") {
		const st = lstatSync(real);
		if (st.uid !== accounts.euid && st.uid !== 0)
			return `${what} ${real} belongs to uid ${st.uid}, not to this server's user (uid ${accounts.euid}) or root`;
		const others = othersWrite(st, accounts);
		if (others) return `${what} ${real} is ${others}: chmod go-w it`;
	}
	return (
		accountsProblem(kind === "file" ? dirname(real) : real, accounts, change) ??
		holders.map((h) => accountsProblem(h, accounts, "point the link in it elsewhere")).find((p) => p !== undefined)
	);
}

/**
 * The program a bare `name` runs, as a spawn finds it on `$PATH`: the first entry that is a file the server's user may
 * execute (relative entries from `from`, the directory the program is started in).
 */
export function onPath(name: string, env: NodeJS.ProcessEnv = process.env, from = process.cwd()): string | undefined {
	for (const d of (env.PATH ?? "").split(":")) {
		const candidate = resolve(from, d || ".", name);
		try {
			// The first entry a spawn would run: a file the server's user may execute.
			if (!statSync(candidate).isFile()) continue;
			accessSync(candidate, constants.X_OK);
			return candidate;
		} catch {}
	}
	return undefined;
}

export class OperatorGate {
	readonly real: boolean;
	readonly sessionConfirmed: boolean;
	readonly confirmFile: string | undefined;
	private readonly robot: string;
	private readonly now: () => number;
	private readonly places: readonly Place[];
	private readonly accounts: Accounts;
	/** When the server started (the clock `now`): a ticket that was there by then is nobody's the server can name. */
	private readonly startedMs: number;
	/**
	 * Why the model could write anywhere at a call of this session, from the first such call on: a ticket may be
	 * the model's from then until the server is started again.
	 */
	private open: string | undefined;

	constructor(o: GateOptions) {
		this.robot = o.robot;
		this.real = o.real;
		this.sessionConfirmed = o.sessionConfirmed;
		// A shell does not expand a quoted `~/…` (the documented --config confirm_file=~/… form): expand it here.
		this.confirmFile = o.confirmFile === undefined ? undefined : resolve(expandHome(o.confirmFile));
		this.places = o.places ?? serverPlaces();
		this.accounts = { euid: o.euid ?? process.geteuid?.(), privateGroup: o.privateGroup ?? privateGroup };
		this.now = o.now ?? Date.now;
		this.startedMs = this.now();
	}

	/**
	 * Where the host says the model may write for a call, any call of the session (./session.ts hands every
	 * `tools/call` over): once the host ran the model without a sandbox the server can read, the session's
	 * tickets are refused. A call whose places the server could not learn (no roots answer, no state) refuses
	 * that call's ticket only: where a ticket lies is judged again at the next.
	 */
	seen(view?: HostView): Writable {
		const host = hostWritable(view);
		if (host.anywhere && host.open) this.open ??= host.anywhere;
		return host;
	}

	/** Whether motions on this robot need the operator's authorisation per call. */
	get gated(): boolean {
		return this.real && !this.sessionConfirmed;
	}

	/**
	 * Where the ticket is read now, or why the confirm file cannot carry the operator's tickets, judged
	 * with the server's places and what the host told about this call (undefined: no confirm file).
	 */
	place(view?: HostView): { path: string } | { problem: string } | undefined {
		if (this.confirmFile === undefined) return undefined;
		const host = this.seen(view);
		// The server's own places count beside the host's, whatever the host's state says of this turn.
		return ticketPlace(
			this.confirmFile,
			{ places: [...this.places, ...host.places], anywhere: host.anywhere },
			this.accounts,
		);
	}

	/** One line for the server's log at start (the host's places are judged at each call). */
	describe(): string {
		if (!this.real)
			return `${this.robot} is a simulator: motions are not gated by the server (the host's approval applies)`;
		if (this.sessionConfirmed)
			return `${this.robot} is a real robot and ${CONFIRMED_ENV} is set: every motion of this session is authorised by the operator`;
		const place = this.place();
		if (place && "problem" in place)
			return `${this.robot} is a real robot and its confirm file ${this.confirmFile} cannot carry the operator's tickets now (${place.problem}): every motion tool and reset is refused while it cannot`;
		if (this.confirmFile)
			return `${this.robot} is a real robot: a motion runs only with the operator's ticket (its tool name written into ${this.confirmFile}; one call per ticket; where the host lets the model write is judged at each call)`;
		return `${this.robot} is a real robot and no authorisation channel was given: every motion tool and reset will be refused (start with ${CONFIRMED_ENV}=1 or --confirm-file <path>)`;
	}

	/** The ticket at `path` (a place from `place`), read without consuming it. */
	private peek(path: string): Ticket {
		let fd: number;
		try {
			// No link followed, no wait on a pipe: the file at the resolved place or nothing.
			fd = openSync(path, constants.O_RDONLY | constants.O_NOFOLLOW | constants.O_NONBLOCK);
		} catch (err) {
			const c = code(err);
			if (c === "ENOENT") return undefined;
			if (c === "ELOOP" || c === "EMLINK")
				return {
					error: "it is a symbolic link",
					remedy: "Remove the link and write the tool's name into a plain file there.",
				};
			return { error: message(err), remedy: "The server's user must be able to read it." };
		}
		try {
			const st = fstatSync(fd);
			const anew = "Remove it and write the tool's name into a new plain file there.";
			if (!st.isFile()) return { error: "it is not a plain file", remedy: anew };
			if (st.nlink !== 1)
				return {
					error: `it has ${st.nlink} links, and through another one it could be written from elsewhere`,
					remedy: "Remove it and its other links, and write a new ticket.",
				};
			const { euid } = this.accounts;
			if (euid !== undefined) {
				if (st.uid !== euid && st.uid !== 0)
					return {
						error: `it belongs to uid ${st.uid}, not to this server's user (uid ${euid}) or root`,
						remedy: anew,
					};
				const others = othersWrite(st, this.accounts);
				if (others)
					return {
						error: `it is ${others}`,
						remedy: "chmod go-w it, or remove it and write the next ticket with umask 077.",
					};
			}
			const head = Buffer.alloc(TICKET_MAX_BYTES);
			const tool = head
				.subarray(0, readSync(fd, head, 0, head.length, 0))
				.toString("utf8")
				.split(/\r?\n/)[0]
				.trim();
			// A time ahead of the clock is no fresher than one behind it. The change time is the kernel's: no
			// program sets it.
			return { tool, ageMs: Math.abs(this.now() - st.mtimeMs), changedMs: Math.floor(st.ctimeMs) };
		} catch (err) {
			return { error: message(err), remedy: "The server's user must be able to read it." };
		} finally {
			closeSync(fd);
		}
	}

	/**
	 * Why `tool` may not move the robot now, else undefined. On a gated robot a ticket naming `tool`
	 * is consumed (the file removed) and the call admitted; everything else refuses and says what the
	 * operator does about it (the two channels, or what is wrong with the file), so the model can tell the
	 * operator and nothing else. `view` is what the host told about this call (./session.ts): where its
	 * model may write.
	 */
	authorise(tool: string, view?: HostView): string | undefined {
		if (!this.gated) return undefined;
		const lead = `${tool} moves a real robot (${this.robot}) and the operator has not authorised it.`;
		const channels = this.confirmFile
			? `The operator writes "${tool}" into ${this.confirmFile} to authorise one call (the ticket is consumed), or starts the server with ${CONFIRMED_ENV}=1 to authorise the whole session.`
			: `Authorisation comes from outside the model: the server is started with ${CONFIRMED_ENV}=1 in its environment (the whole session) or with --confirm-file <path> (PI_EMBODIED_CONFIRM_FILE for the plugins), where the operator writes "${tool}" before each call.`;
		const place = this.place(view);
		if (!place) return `${lead} ${channels}`;
		if ("problem" in place)
			return `${lead} The confirm file ${this.confirmFile} cannot carry the operator's tickets: ${place.problem}. ${WHERE_TICKETS_COUNT} Until the confirm file passes, every motion and reset is refused; ${CONFIRMED_ENV}=1 in the server's environment at its start authorises the whole session.`;
		if (this.open !== undefined) return `${lead} ${this.shut(this.open)}`;
		const ticket = this.peek(place.path);
		if (ticket === undefined) return `${lead} ${this.confirmFile} holds no ticket. ${channels}`;
		if ("error" in ticket)
			return `${lead} ${this.confirmFile} is not a ticket: ${ticket.error}; it is left in place. ${ticket.remedy}`;
		if (!ticket.tool) return `${lead} ${this.confirmFile} is empty: a ticket is the tool's name. ${channels}`;
		// Not written while this server ran: the server saw no call of the time it was written in.
		if (ticket.changedMs < this.startedMs - CLOCK_SLACK_MS)
			return `${lead} The ticket in ${this.confirmFile} was there when this server started, so the server cannot tell who wrote it; it is left in place. The operator removes it and writes a new one while the server runs.`;
		if (ticket.ageMs > TICKET_TTL_MS) {
			const removed = this.consume(place.path);
			return `${lead} The ticket for "${ticket.tool}" in ${this.confirmFile} is ${Math.round(ticket.ageMs / 1000)} s old (over ${TICKET_TTL_MS / 1000} s) and was ${removed ? "discarded" : "left, as it could not be removed"}: the operator writes it again right before the call. ${channels}`;
		}
		if (ticket.tool !== tool)
			return `${lead} ${this.confirmFile} holds a ticket for "${ticket.tool}", not ${tool}; it is left in place. ${channels}`;
		if (!this.consume(place.path))
			return `${lead} The ticket for "${tool}" in ${this.confirmFile} cannot be removed, and a ticket that cannot be consumed would authorise every call: refusing. Make the file's directory writable by the server.`;
		return undefined;
	}

	/** Remove the ticket at `path`; false when it could not be removed (then nothing was authorised). */
	private consume(path: string): boolean {
		try {
			unlinkSync(path);
			return true;
		} catch {
			return false;
		}
	}

	/** Why the session's tickets are refused once the model could write anywhere (`why`) at one of its calls. */
	private shut(why: string): string {
		return `At an earlier call of this session the host ran the model where it could write anywhere (${why}), so a file at ${this.confirmFile} may be the model's: tickets are refused until the server is started again. The operator removes the confirm file if one is left and restarts the server under a host that sandboxes the model, or starts it with ${CONFIRMED_ENV}=1 for the whole session.`;
	}

	/** For `robot_status`: on a gated robot, the confirm file judged with what the host told about the call. */
	status(view?: HostView) {
		const judged = this.gated ? this.place(view) : undefined;
		const place = judged && "path" in judged && this.open !== undefined ? { problem: this.shut(this.open) } : judged;
		const ticket = place && "path" in place ? this.peek(place.path) : undefined;
		return {
			real: this.real,
			gated: this.gated,
			session_confirmed: this.sessionConfirmed,
			confirm_file: this.confirmFile ?? null,
			problem: place && "problem" in place ? place.problem : null,
			ticket:
				ticket === undefined
					? null
					: "error" in ticket
						? ticket
						: { tool: ticket.tool, age_s: Math.round(ticket.ageMs / 1000) },
		};
	}
}
