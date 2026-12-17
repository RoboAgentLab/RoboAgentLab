#!/usr/bin/env bash
# Run ROS 2 bridge episodes with pi in print mode and report the pose-judged success (`success`): `stop_here` within
# --ros-tolerance of the goal.
#   eval.sh <out-dir> <seeds> [pi args...]
#   eval.sh runs/turtlesim 0-19 --model <provider/model> --thinking low          (the turtlesim-reach suite)
#   eval.sh runs/turtlesim-clamp 0-19 --ros-limits-mode clamp --model <provider/model>
#
# The ROS graph runs outside this script and outside pi: start it first (for the turtlesim profile:
# services/pi_embodied_services/robots/ros2_bridge/setup_robostack.sh start). One graph is one robot, so the episodes
# run one after another, never in parallel. Each episode runs in <out>/<profile>_s<seed>/ (the profile's name, or its
# file's without .json; characters other than letters, digits, _ . - become _) and ends with a result.json taken from
# the session's `robot_result` entry; --ros-profile counts without the spaces around it, as the robot reads it, so
# " turtlesim " is turtlesim's cell. An episode is valid when the environment produced a result and the planner did
# not fail (`env_error`, `planner_error` and a missing result are invalid), whatever the outcome. Rerunning retries
# exactly the invalid episodes; valid ones are kept. Each result records the model, thinking level, --max-turns,
# --time-limit, the units mode (--units, --units-plugins, --stateless) and visual differencing (--vdm, --aux-model,
# --vdm-wrist, --vdm-video, --vdm-video-frames), and the summary covers only the requested cells and refuses to mix
# configurations.
# The fallback planner (--fallback-model, --fallback-after, --fallback-retry-primary; src/planner/fallback.ts) is part of the
# configuration too, and the summary totals the turns each planner model planned (planner_models).
# So is code mode (--code, --code-api, and --code-oracle, a reference program run instead of the model), e.g.
#   eval.sh runs/turtlesim-code 0-19 --code=true --code-api=low --model <provider/model>
# The robot's own flags (--ros-profile, --ros-goal, --ros-tolerance, --ros-max-steps, --ros-limits, --ros-limits-mode)
# are recorded params, which params-match.mjs compares (--ros-limits by its file's SHA-256 too). The profile goes by
# its file's SHA-256 as well (profile_sha256, the env server's digest): a kept result must have run the file the
# command names now (a bundled name's in the services tree pi runs the env server from, a path's from here), a result
# that names none is not kept, and the summary refuses results of two files, as an env server attached with --env-url
# can run another file than this tree's. So an out dir never mixes them either. --ros-url says where the graph runs,
# not how the episode runs: it is not compared.
set -uo pipefail
out=$1 seeds=$2
shift 2
here=$(cd "$(dirname "$0")" && pwd)
# Renamed flags and the ones the deployment config replaced stop here, before any cell runs.
. "$here/../../scripts/old-flags.sh"
old_flags "$@" || exit 2
PI=${PI:-pi}
expand() { for part in ${1//,/ }; do seq "${part%-*}" "${part#*-}"; done; }
# Common flags have one implementation; only robot-specific options live here.
source "$here/../../scripts/eval-options.sh"
eval_options_defaults
# The cells are named after the profile the episodes run (the robot's default: turtlesim). The deployment says which
# services tree holds a bundled profile.
profile=turtlesim deployment=""
eval_robot_option() {
	case $1 in
	--ros-profile) profile=${2:-} ;;
	--ros-profile=*) profile=${1#*=} ;;
	--deployment) deployment=${2:-} ;;
	--deployment=*) deployment=${1#*=} ;;
	esac
}
eval_parse_options "$@"
eval_normalize_options
# The robot reads the flag without the spaces around it (index.ts), so a padded spec names the same file: the cell and
# the profile check take it trimmed too.
profile=${profile#"${profile%%[![:space:]]*}"}
profile=${profile%"${profile##*[![:space:]]}"}

# --time-limit (default $TIME_LIMIT, 1800 s; 0 = none) ends the planner gracefully, as a failure;
# `timeout` is only the backstop for a hung process, and a killed episode is invalid.
[ -n "$limited" ] || set -- "$@" --time-limit "$limit"
backstop=()
[ "$limit" -gt 0 ] && command -v timeout >/dev/null && backstop=(timeout -k 30 $((limit + 900)))
mkdir -p "$out"
config=("$model" "$thinking" "$turns" "$limit" "$units" "$stateless" "$privileged" "$anchor" "$vdm" "$vdm_model" "$vdm_wrist" "$fallback_model" "$fallback_after" "$fallback_retry" "$approval" "$max_tool_calls" "$max_tokens" "$code" "$code_api" "$code_oracle" "$vdm_video" "$extras")
# The pi arguments of this run, for the generic comparison of recorded params (params-match.mjs).
export PI_ARGS_JSON=$(node -e 'console.log(JSON.stringify(process.argv.slice(1)))' -- "$@")

record() { # <dir> <exit code>: write result.json from the episode's session
	node "$here/../../scripts/robot-results.mjs" "$1" | node --input-type=module -e '
import { readFileSync, writeFileSync } from "node:fs";
const [dir, code, model, thinking, turns, limit, units, stateless, privileged, anchor, vdm, vdmModel, vdmWrist, fallbackModel, fallbackAfter, fallbackRetry, approval, maxToolCalls, maxTokens, codeMode, codeApi, codeOracle, vdmVideo] = process.argv.slice(1);
// The robot_result entries of the session files pi wrote in the cell dir (../../scripts/robot-results.mjs).
const results = JSON.parse(readFileSync(0, "utf8"));
// An oracle run (--code-oracle) asks no model, and pi writes no session
// file without an assistant message: the result line the robot prints on stderr is the result.
if (!results.length && codeOracle && codeMode !== "false")
	try {
		for (const line of readFileSync(`${dir}/stderr.log`, "utf8").split("\n"))
			if (line.startsWith("[ros2_bridge] {")) results.push(JSON.parse(line.slice("[ros2_bridge] ".length)));
	} catch {}
const last = results.length === 1 ? results[0] : undefined;
const status = Number(code) === 124 ? "timeout" : results.length > 1 ? "duplicate_result"
	: !last ? (Number(code) ? "env_error" : "missing")
	: last.env_error ? "env_error" : last.planner_error ? "planner_error" : last.success ? "success" : "failure";
const result = { ...(last ?? {}), status, exit_code: Number(code), model: model || null, thinking: thinking || null,
	max_turns: Number(turns), time_limit: Number(limit), units, anchor_image: anchor === "true", approval, max_tool_calls: Number(maxToolCalls), max_tokens: Number(maxTokens),
	vdm: vdm === "true", vdm_model: vdmModel || null, vdm_wrist: vdmWrist === "true", vdm_video: vdmVideo ? Number(vdmVideo) : null, stateless: stateless === "true",
	privileged: privileged === "true",
	fallback_model: fallbackModel || null, fallback_after: fallbackModel ? Number(fallbackAfter) : null, fallback_retry_primary: fallbackModel ? Number(fallbackRetry) : null,
	code: codeMode, code_api: codeMode === "false" ? null : codeApi || last?.code_api || null, code_api_auto: codeMode === "false" ? null : !codeApi, code_oracle: codeMode === "false" ? null : codeOracle || null };
writeFileSync(`${dir}/result.json`, `${JSON.stringify(result, null, 2)}\n`);
console.log(JSON.stringify({ status, success: result.success, claimed: result.claimed, distance_m: result.distance_m, env_steps: result.env_steps, ...(result.exit_code ? { exit_code: result.exit_code } : {}) }));
' "$1" "$2" "${config[@]}"
}

valid() { # <dir>: 0 = a valid result of this configuration, 2 = a valid result of another one, 1 = none
	node -e '
const [path, model, thinking, turns, limit, units, stateless, privileged, anchor, vdm, vdmModel, vdmWrist, fallbackModel, fallbackAfter, fallbackRetry, approval, maxToolCalls, maxTokens, codeMode, codeApi, codeOracle, vdmVideo, extras] = process.argv.slice(1);
const r = JSON.parse(require("fs").readFileSync(path, "utf8"));
if (r.status !== "success" && r.status !== "failure") process.exit(1);
const same = r.model === (model || null) && r.thinking === (thinking || null) && r.max_turns === Number(turns)
	&& r.time_limit === Number(limit) && r.units === units && r.stateless === (stateless === "true")
	&& (r.privileged ?? false) === (privileged === "true")
	// Results written before --anchor-image existed ran without it.
	&& (r.anchor_image ?? false) === (anchor === "true")
	// Results without an approval field ran with it off. "standard" results written before it confirmed high-risk motions ran unconfirmed: they are refused (another configuration).
	&& (r.approval ?? "off") === approval && (r.max_tool_calls ?? 0) === Number(maxToolCalls) && (r.max_tokens ?? 0) === Number(maxTokens)
	// Results written before --vdm existed ran without it.
	&& (r.vdm ?? false) === (vdm === "true") && (r.vdm_model ?? null) === (vdmModel || null)
	&& (r.vdm_wrist ?? false) === (vdmWrist === "true")
	// Results written before --vdm-video existed ran without it.
	&& (r.vdm_video ?? null) === (vdmVideo ? Number(vdmVideo) : null)
	// Results written before --fallback-model existed ran without a fallback planner.
	&& (r.fallback_model ?? null) === (fallbackModel || null) && (r.fallback_after ?? null) === (fallbackModel ? Number(fallbackAfter) : null)
	&& (r.fallback_retry_primary ?? null) === (fallbackModel ? Number(fallbackRetry) : null)
	// Results written before code mode existed here ran without it.
	&& (r.code ?? "false") === codeMode && (codeMode === "false" ? (r.code_api ?? null) === null : codeApi ? r.code_api === codeApi : r.code_api_auto === true || (r.code_api_auto === undefined && r.code_api === "high"))
	&& (r.code_oracle ?? null) === (codeMode === "false" ? null : codeOracle || null)
	// A code-mode result without its budget key predates the key: whether its helpers were on is unknown, so it is another configuration.
	&& (codeMode === "false" || r.code_budget_flags === process.env.CODE_BUDGET_FLAGS);
process.exit(same && [...(r.extras ?? [])].sort().join(",") === (extras ?? "") ? 0 : 2);
' "$1/result.json" "${config[@]}" 2>/dev/null || return $?
	# The profile's file, read now where the robot reads it: a path from here (index.ts), a bundled name from the
	# services tree pi starts the env server in. The same name or path may hold another file than the result ran
	# (profile_sha256, the server's digest), and a result without that digest ran a file nobody can name. A check that
	# fails (a deployment whose services_dir is no path, say) exits 2 as well: a failure here is no verdict on the
	# result, which exit 1 would delete and run again. A config file that cannot be read or parsed (loadConfig's problem)
	# leaves the tree of a bundled name unknown, so the check cannot tell either: it exits 2 naming the file and the
	# problem, and nothing is deleted or run, as the robot refuses to start under that file (configProblem) and no cell
	# could run.
	node --input-type=module -e '
import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
const [path, config, spec, deployment] = process.argv.slice(1);
try {
	const { loadConfig, servicesDirAt } = await import(pathToFileURL(config).href);
	const named = !spec.includes("/") && !spec.endsWith(".json");
	const { problem } = named ? loadConfig(process.cwd()) : {};
	if (problem) throw new Error(problem);
	const file = named
		? join(servicesDirAt(process.cwd(), deployment), "pi_embodied_services/robots/ros2_bridge/profiles", `${spec}.json`)
		: resolve(spec);
	let now;
	try {
		now = createHash("sha256").update(readFileSync(file)).digest("hex");
	} catch (e) {
		now = `unreadable (${e.code ?? e.message})`;
	}
	const ran = JSON.parse(readFileSync(path, "utf8")).profile_sha256 ?? null;
	if (ran !== now) {
		console.error(`${path}: another configuration: --ros-profile ${spec} ran a file of sha256 ${ran ?? "unrecorded"}, now ${now} (${file})`);
		process.exit(2);
	}
} catch (e) {
	console.error(`${path}: cannot tell which file --ros-profile ${spec} names now, so the result stays and nothing runs: ${e instanceof Error ? e.message : e}`);
	process.exit(2);
}
' "$1/result.json" "$here/../../infra/config.ts" "$profile" "$deployment" || return $?
	# Every experiment flag the robot recorded (params) against this run's (../../scripts/params-match.mjs).
	node "$here/../../scripts/params-match.mjs" "$1/result.json"
}

name=$(basename "$profile" .json)
cell=${name//[^A-Za-z0-9_.-]/_}
cells=()
for seed in $(expand "$seeds"); do
	cells+=("${cell}_s${seed}")
	dir="$out/${cell}_s${seed}"
	valid "$dir"
	case $? in
	0) continue ;;
	2) echo "$dir holds a result of another model, thinking level, --max-turns, --time-limit, units mode, code mode, vdm, fallback, --privileged, --anchor-image, --approval, --max-tool-calls, --max-tokens or bridge flags; use another out dir" >&2 && exit 1 ;;
	esac
	rm -rf "$dir" && mkdir -p "$dir"
	echo "== $name seed $seed"
	# The prompt precedes the user's args: a bare boolean flag at their end would take it as its value.
	${backstop[@]+"${backstop[@]}"} $PI -p --session-dir "$dir" -e "$here" --seed "$seed" "Solve the task." "$@" \
		</dev/null >"$dir/stdout.log" 2>"$dir/stderr.log"
	record "$dir" "$?"
done

node --input-type=module -e '
import { readFileSync } from "node:fs";
const [out, ...cells] = process.argv.slice(1);
const rows = cells.map((c) => {
	try {
		return JSON.parse(readFileSync(`${out}/${c}/result.json`, "utf8"));
	} catch {
		return { status: "missing" };
	}
});
// The profile file a result ran (profile_sha256) is part of its configuration: an env server attached with --env-url
// reads its own, which the kept-result check above cannot see.
const configs = new Set(rows.filter((r) => r.status === "success" || r.status === "failure")
	.map((r) => `${r.model}/${r.thinking}/turns=${r.max_turns}/limit=${r.time_limit}/units=${r.units}${r.units_wrist_view === false ? `/no-wrist:${(r.units_plugins ?? []).join("+")}` : ""}${r.stateless ? "/stateless" : ""}${r.anchor_image ? "/anchor" : ""}${(r.approval ?? "off") !== "off" ? `/approval=${r.approval}` : ""}${r.max_tool_calls ? `/tool_calls=${r.max_tool_calls}` : ""}${r.max_tokens ? `/tokens=${r.max_tokens}` : ""}${r.vdm ? `/vdm=${r.vdm_model ?? "default"}${r.vdm_wrist ? "+wrist" : ""}` : ""}${r.vdm_video ? `/vdm_video=${r.vdm_video}:${r.vdm_model ?? "default"}` : ""}${r.privileged ? "/privileged" : ""}${r.fallback_model ? `/fallback=${r.fallback_model}:${r.fallback_after}:${r.fallback_retry_primary}` : ""}${r.code && r.code !== "false" ? `/code=${r.code}:${r.code_api}${r.code_oracle ? `:oracle=${r.code_oracle}` : ""}` : ""}/profile_sha256=${r.profile_sha256 ?? "unrecorded"}`));
if (configs.size > 1) {
	console.log(`refusing to summarize: ${out} mixes configurations ${[...configs].join(", ")}`);
	process.exit(1);
}
const pm = rows.reduce((a, r) => r.planner_models ? { primary: a.primary + (r.planner_models.primary ?? 0), fallback: a.fallback + (r.planner_models.fallback ?? 0), rows: a.rows + 1 } : a, { primary: 0, fallback: 0, rows: 0 });
const planned = pm.rows ? `, planner_models primary=${pm.primary} fallback=${pm.fallback}` : "";
const n = (s) => rows.filter((r) => r.status === s).length;
const scored = n("success") + n("failure");
const lies = rows.filter((r) => r.status === "failure" && r.claimed === "success").length;
// Scored episodes whose pi exited with a code other than 0: a replay that stopped before the end of its recording does.
const short = rows.filter((r) => (r.status === "success" || r.status === "failure") && r.exit_code).length;
const rate = scored ? ((100 * n("success")) / scored).toFixed(1) : "-";
// The mean distance to the goal where the scored episodes ended (where the robot stopped, else its last pose).
const ended = rows.filter((r) => (r.status === "success" || r.status === "failure") && typeof r.distance_m === "number");
const distance = ended.length ? `${(ended.reduce((a, r) => a + r.distance_m, 0) / ended.length).toFixed(3)} m` : "-";
const invalid = rows.length - scored;
const tasks = [...new Set(cells.map((c) => c.replace(/_s\d+$/, "")))];
const per = tasks.length > 1 ? ` [${tasks.map((e) => {
	const mine = rows.filter((r, i) => cells[i].replace(/_s\d+$/, "") === e);
	return `${e} ${mine.filter((r) => r.status === "success").length}/${mine.filter((r) => r.status === "success" || r.status === "failure").length}`;
}).join(", ")}]` : "";
console.log(`${[...configs][0] ?? "-"}: success ${n("success")}/${scored} (${rate}%), mean final distance ${distance}${per}, claimed-but-failed ${lies}${short ? `, pi exit code not 0: ${short}` : ""}, invalid ${invalid} (env_error ${n("env_error")}, planner_error ${n("planner_error")}, timeout ${n("timeout")}, missing ${n("missing")}, duplicate ${n("duplicate_result")}) of ${rows.length}${planned}`);
if (invalid) process.exit(1);
' "$out" "${cells[@]}"
