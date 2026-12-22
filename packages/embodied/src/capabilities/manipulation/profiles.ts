// The extension and /robot-check must start the same pinned interpreter.
// Resolve the service tree lazily. Other robots can run without OXS installed.
import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import { homedir } from "node:os";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

export type Profile = {
	id: string;
	work: string;
	slug: string;
	task: string;
	robot: string;
	label: string;
	driver: string;
};

export const oxs = resolve(process.env.OXS_SCENE_ROOT || join(homedir(), "workspace", "open-x-simulation-scene"));

export function profilesAt(services: string) {
	const catalog: Profile[] = JSON.parse(
		readFileSync(join(services, "pi_embodied_services/robots/gym_bridge/manipulation/profiles.json"), "utf8"),
	);
	const env = join(services, "pi_embodied_services/robots/gym_bridge/manipulation/env");
	const revisions = new Map(
		readFileSync(join(env, "revisions.tsv"), "utf8")
			.trim()
			.split("\n")
			.map((line) => {
				const [slug, version, , revision] = line.split("\t");
				const digest = createHash("sha256")
					.update(readFileSync(join(env, `${slug}.txt`)))
					.digest("hex");
				return [slug, { stamp: `${digest} ${version} ${revision}`, revision }] as const;
			}),
	);
	function runtime(profile: Profile) {
		return join(oxs, "local/_ral-manipulation/envs", profile.slug);
	}
	function installed(profile: Profile) {
		const pin = revisions.get(profile.slug);
		const folder = runtime(profile);
		if (!pin || !existsSync(join(oxs, "tools/local_run.sh")) || !existsSync(join(folder, "bin/python"))) return false;
		try {
			return (
				readFileSync(join(folder, ".ready"), "utf8").trim() === pin.stamp &&
				(pin.revision === "-" ||
					readFileSync(join(folder, "src", pin.revision, ".pinned"), "utf8").trim() === pin.revision)
			);
		} catch {
			return false;
		}
	}
	function command(profile: Profile) {
		if (!catalog.includes(profile) || !installed(profile)) throw new Error(`OXS profile unavailable: ${profile.id}`);
		return {
			python: join(oxs, "tools/local_run.sh"),
			args: [
				"_ral-manipulation",
				"nice",
				"-n",
				"15",
				"env",
				"OMP_NUM_THREADS=2",
				"MKL_NUM_THREADS=2",
				"OPENBLAS_NUM_THREADS=2",
				"XLA_FLAGS=--xla_force_host_platform_device_count=1",
				`PYTHONPATH=${services}:${join(oxs, "local/_ral-manipulation/media")}`,
				`PI_EMBODIED_MANIFESTS=${resolve(process.env.PI_EMBODIED_MANIFESTS || fileURLToPath(new URL("../../primitives/manifests", import.meta.url)))}`,
				join(runtime(profile), "bin/python"),
				"-B",
				"-u",
			],
		};
	}
	return { catalog, installed, command };
}

export function manipulationPython(services: string, task: string) {
	const source = profilesAt(services);
	const p = source.catalog.find((p) => p.id === task);
	if (!p) throw new Error(`Unknown manipulation task: ${task}`);
	return source.command(p);
}
