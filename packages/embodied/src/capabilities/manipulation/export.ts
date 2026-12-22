// Export the same simulation-only gallery shown by /gallery, including local test links.
import { copyFileSync, existsSync, mkdirSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { type entries, families, gallery, reviewData } from "./gallery.ts";
import { nativeJoints, previews } from "./originals.ts";
import { catalogResponse } from "./server.ts";

const folder = process.argv[2];
if (!folder) throw new Error("Pass the output directory for the review files");
const dest = resolve(folder);
const data = catalogResponse();
const { profiles, methods } = reviewData(data);
const active = profiles.filter((p) => p.installed);
if (!active.length) throw new Error("Prepare at least one local simulation before exporting.");
const included = methods.filter((e) => active.some((p) => p.panels.includes(e.id)));
const root = `http://127.0.0.1:${Number(process.env.RAL_GUI_PORT) || 18741}`;
// This checkout, single-quoted for the launcher's shell.
const repo = `'${fileURLToPath(new URL("../../../../../", import.meta.url))
	.replace(/\/$/, "")
	.replaceAll("'", "'\\''")}'`;
const link = (gui: string, profile: string) =>
	`${root}/?${new URLSearchParams({ gui, profile, ...(!gui.startsWith("rp-") && { seed: "2" }), trial: "1" })}`;
const control = (entry: (typeof entries)[number]) => (entry.rebuilt ? "布局重建" : "原版前端适配");
const fits = (item: (typeof entries)[number]) => active.filter((p) => p.panels.includes(item.id));
const family = (id: string) => families.find((f) => f.id === id)?.name ?? "";
const csv = (rows: string[][]) =>
	`\uFEFF${rows.map((r) => r.map((cell) => `"${cell.replaceAll('"', '""')}"`).join(",")).join("\r\n")}\r\n`;
const write = (name: string, value: string, mode = 0o644) => writeFileSync(join(dest, name), value, { mode });
const columns = ["工作", "GUI 操作方式", "主要观察", "动作表达", "License"];
const fields = (item: (typeof entries)[number]) => [
	item.title,
	item.input,
	item.observation,
	item.action,
	item.license,
];
const md: string[] = [
	"# RoboAgentLab 机械臂控制界面",
	"",
	`[打开本机图谱](${root}/gallery) · [组合矩阵](${root}/#matrix)`,
	"",
];
for (const f of families) {
	const group = included.filter((x) => x.family === f.id);
	if (!group.length) continue;
	md.push(`## ${f.name}`, "", f.reuse, "", `| ${columns.join(" | ")} |`, "| --- | --- | --- | --- | --- |");
	for (const e of group) {
		const cells = fields(e);
		cells[0] = `[${e.title}](${e.repo})`;
		cells[4] = `[${e.license}](${e.terms})`;
		md.push(`| ${cells.join(" | ")} |`);
	}
	md.push("");
}
const openRows = [
	["工作", "操作分类", "复现方式", "源码", "固定版本", "界面实现", "License", "许可来源"],
	...included.map((e) => [e.title, family(e.family), control(e), e.repo, e.commit, e.ui, e.license, e.terms]),
];
const layouts = [
	[...columns, "分组", "复现方式", "排布", "操作示例", "任务数", "默认组合", "界面源码", "许可来源"],
	...included.map((e) => {
		const tasks = fits(e);
		return [
			...fields(e),
			family(e.family),
			control(e),
			e.layout,
			e.how,
			String(tasks.length),
			link(e.id, tasks.find((p) => p.id === e.preview)?.id ?? tasks[0].id),
			e.ui,
			e.terms,
		];
	}),
];
const matrix = [
	[
		"工作",
		"操作分类",
		"GUI",
		"仿真项目",
		"原生任务",
		"机械臂",
		"引擎",
		"任务 ID",
		"本机测试",
		"复测此界面",
		"pi 命令（在项目根目录运行）",
	],
	...included.flatMap((e) =>
		fits(e).map((p) => [
			e.title,
			!nativeJoints(p.driver) && ["insp", "strands"].includes(e.id) ? "滑杆控制 · XYZ (mm)" : family(e.family),
			e.id,
			p.work,
			p.task,
			p.robot,
			p.driver === "bullet" ? "PyBullet" : "MuJoCo",
			p.id,
			link(e.id, p.id),
			p.comparison
				? `${root}/?${new URLSearchParams({ profile: p.id, gui: e.id, example: p.comparison, pause: e.id })}`
				: "",
			p.driver === "robopanda"
				? ""
				: `node packages/coding-agent/dist/cli.js --no-extensions -e ./packages/embodied/src/robots/manipulation --task ${p.id} --gui ${e.id} --seed 2`,
		]),
	),
];
mkdirSync(dest, { recursive: true });
for (const p of active) {
	for (const gui of p.panels) {
		const from = join(previews, p.id, `${gui}.webp`);
		if (!existsSync(from)) continue;
		const dir = join(dest, "scenes", p.id);
		mkdirSync(dir, { recursive: true });
		const to = join(dir, `${gui}.webp`);
		if (from !== to) copyFileSync(from, to);
	}
}
write("index.html", gallery(data, true));
write("GUI.md", md.join("\n"));
write("GUI.csv", csv([columns, ...included.map(fields)]));
write("open-source.csv", csv(openRows));
write("interfaces.csv", csv(layouts));
write("combinations.csv", csv(matrix));
write(
	"打开控制台.command",
	[
		"#!/bin/bash",
		"set -euo pipefail",
		'cd "$(dirname "$0")"',
		`repo=${repo}`,
		'exec "$repo/packages/embodied/src/robots/manipulation/run.sh"',
		"",
	].join("\n"),
	0o755,
);
console.log(
	`Exported ${included.length} interfaces × ${active.length} tasks, ${matrix.length - 1} supported combinations.`,
);
