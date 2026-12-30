/**
 * Who planned an episode, from the providers of its assistant messages: `human` (./human.ts) when
 * any turn was a person's, else the planner provider of the last turn (`ensemble`, `fallback`, `roles`, `score`,
 * `finetuned`, `spar`, `eta0`, `prime`, `ruar1`, `flash`, `motormind`, `replay`), else `model`. A roles, score or ensemble turn is in the name of the
 * model that answered it (the acting role, the chosen candidate, the synthesis model), so the robot base marks those
 * runs from the planner module that played them (../robot.ts), and a team of agents (./team.ts) `team`: its transcript is
 * no single model's context, so no export for training takes it. `vla` is no provider: a VLA-alone baseline
 * (./vla-alone.ts) asks no planner, and the robot base records it. Nor is `expert`, a program of an `expert` record
 * (../infra/expert.ts) run by `--code-oracle`: the robot base and the Flywheel's episode record it. The robot's result (`planner`), the memory recipe
 * sidecar (../capabilities/memory) and planner export (services flywheel/planner_export.py) read it, so a human or
 * replayed solve is never counted or trained on as a model's.
 */

export const PLANNERS = [
	"model",
	"human",
	"ensemble",
	"fallback",
	"roles",
	"team",
	"score",
	"finetuned",
	"spar",
	"eta0",
	"prime",
	"ruar1",
	"flash",
	"motormind",
	"replay",
	"vla",
	"expert",
] as const;
export type Planner = (typeof PLANNERS)[number];

export function plannerOf(providers: Iterable<string | undefined>): Planner {
	let last: Planner = "model";
	for (const p of providers) {
		if (p === "human") return "human";
		last = (PLANNERS as readonly string[]).includes(p ?? "") && p !== "model" ? (p as Planner) : "model";
	}
	return last;
}

/** The providers of a session branch's assistant messages, in order. */
export function branchProviders(entries: readonly { type: string; message?: { role?: string; provider?: string } }[]) {
	return entries
		.filter((e) => e.type === "message" && e.message?.role === "assistant")
		.map((e) => e.message?.provider);
}
