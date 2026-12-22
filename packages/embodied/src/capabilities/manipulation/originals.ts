// Pinned upstream layouts stay in the user's cache, separate from executable simulator code.
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { catalog } from "./session.ts";

type Source = { repo: string; commit: string; files: Record<string, string> };
export const base = fileURLToPath(new URL(".", import.meta.url));
const cache = join(homedir(), "Library", "Caches", "RoboAgentLab", "manipulation");
export const previews = join(cache, "scenes");
const manifest: Record<string, Source> = JSON.parse(readFileSync(join(base, "sources.json"), "utf8"));

function hash(buffer: Uint8Array) {
	return createHash("sha256").update(buffer).digest("hex");
}

export async function prepare() {
	for (const [key, spec] of Object.entries(manifest)) {
		for (const [file, expected] of Object.entries(spec.files)) {
			const dest = join(cache, key, spec.commit, file);
			if (existsSync(dest) && hash(readFileSync(dest)) === expected) continue;
			const url = `https://raw.githubusercontent.com/${spec.repo}/${spec.commit}/${file}`;
			const response = await fetch(url, { signal: AbortSignal.timeout(30000) });
			if (!response.ok) throw new Error(`Source unavailable ${url}`);
			const bytes = new Uint8Array(await response.arrayBuffer());
			if (hash(bytes) !== expected) throw new Error(`Unexpected file digest ${url}`);
			mkdirSync(dirname(dest), { recursive: true });
			writeFileSync(dest, bytes);
		}
	}
}

export function source(key: string, suffix: string) {
	const spec = manifest[key];
	const path = Object.keys(spec.files).find((f) => f === suffix || f.endsWith(`/${suffix}`));
	if (!path) throw new Error(`Missing pinned asset ${key}/${suffix}`);
	const file = readFileSync(join(cache, key, spec.commit, path));
	if (hash(file) !== spec.files[path]) throw new Error("Unverified source. Run --prepare.");
	return file.toString("utf8");
}

export function credits() {
	return Object.entries(manifest)
		.map(([key, spec]) =>
			[
				`${spec.repo} @ ${spec.commit}`,
				`https://github.com/${spec.repo}/tree/${spec.commit}`,
				"Adapted for local simulations in RoboAgentLab. Robot transport, task views and available controls vary by backend.",
				...Object.keys(spec.files)
					.filter((s) => /(LICENSE|NOTICE(?:\.md)?|THIRD_PARTY_NOTICES\.md|licenses\/.+\.txt)$/.test(s))
					.map((s) => source(key, s)),
			].join("\n"),
		)
		.join("\n\n\n");
}

export function layoutPin(id: string) {
	const { repo, commit } = manifest[id];
	return { repo, commit };
}

export const panels = [
	["gumi", "GUMI", "Show-Harness", "按键与同步提交"],
	["ui", "UIverse", "ICLWorld", "双臂动作队列"],
	["sky", "Skydive", "Skydive in Robotics", "末端与关节微调"],
	["touch", "Skydive Touch", "Skydive GUI", "指尖接触与微调"],
	["nebius", "LeIsaac", "Nebius Physical AI", "键盘微调"],
	["bigym", "BiGym 2.0", "BiGym 2.0", "双摇杆与末端点动"],
	["roboclock", "RoboClock", "RoboClock", "双臂键盘遥操作"],
	["via", "VIA", "VIA", "点云航点"],
	["arc", "RoboARCade", "RoboARCade", "多臂航点"],
	["rss", "RoboSimStudio", "RoboSimStudio", "拖动目标"],
	["urai", "URAI", "URAI", "画线与目标点"],
	["tidy", "TidyBot", "TidyBot", "双点拾放"],
	["butler", "RobiButler", "RobiButler", "选点与动作按钮"],
	["moss", "MOSS × Jev", "MOSS × Jev", "参数化动作"],
	["rpent", "Lento", "RPent", "动作工具"],
	["yam", "YAM", "I2RT", "关节与末端拖动"],
	["insp", "InSpatio", "InSpatio-R2S2R", "关节面板"],
	["strands", "Strands", "Strands Robots", "关节面板"],
].map(([id, name, work, control]) => ({
	id,
	name,
	work,
	control,
	repo: manifest[id].repo,
	commit: manifest[id].commit,
}));

export function nativeJoints(driver: string) {
	return ["act", "so101", "guided", "duo"].includes(driver);
}

export function compatible(id: string, driver: string, task: string) {
	// All registered arm tasks provide XYZ motion. Availability of individual
	// controls still depends on the live frame (joints, fingers, rotation, arms).
	return panels.some((panel) => panel.id === id) && catalog.some((p) => p.id === task && p.driver === driver);
}

/** An attached panel changes the view of the current task, never its configuration. */
export function panelPath(task: { id: string; driver: string }, id: string) {
	if (!compatible(id, task.driver, task.id)) {
		const choices = panels.filter((p) => compatible(p.id, task.driver, task.id)).map((p) => p.id);
		throw new Error(`GUI ${id} unavailable for ${task.id}. Choose ${choices.join(", ")}.`);
	}
	return `/?${new URLSearchParams({ profile: task.id, gui: id })}`;
}

function part(text: string, pattern: RegExp) {
	const match = text.match(pattern);
	if (!match) throw new Error("Upstream markup changed");
	return match[1];
}

function local(name: string) {
	return readFileSync(join(base, "panels", `${name}.html`), "utf8");
}

function js(text: string) {
	return `<script>${text}</script>`;
}

export function panelPage(id: string, dual: boolean) {
	if (!panels.some((p) => p.id === id)) throw new Error("Unknown panel");
	const setup = local("bridge");
	let style = "",
		body = "",
		script = "";
	switch (id) {
		case "gumi": {
			const text = source(id, dual ? "web_teleop_dual/static/index.html" : "web_teleop/static/index.html");
			style = part(text, /<style>([\s\S]*?)<\/style>/);
			body = part(text, /<body[^>]*>([\s\S]*?)<script>/).replaceAll('src="/stream/', 'data-src="/stream/');
			script = local("gumi") + js(part(text, /<script>([\s\S]*?)<\/script>/));
			break;
		}
		case "ui": {
			style = source(id, "style.css");
			body = part(source(id, "index.html"), /<body[^>]*>([\s\S]*?)<\/body>/);
			body = body.replace('id="commit"', 'id="commit" aria-label="执行 Commit"');
			script =
				local("uiverse") +
				js(
					source(id, "app.js")
						.replace("new URLSearchParams(location.hash.slice(1)).get('token')", "'simulation'")
						.replace("state.max_actions-state.steps:0", "state.max_actions-state.steps:24")
						.replaceAll("isaac_camera_distance_to_image_plane", "native_camera_axial_depth")
						.replaceAll("Isaac Sim", "Simulation")
						.replaceAll(" / '+(Number.isInteger(state.max_actions)?state.max_actions:'—')+' 次物理动作", " 步"),
				);
			break;
		}
		case "sky":
		case "touch": {
			style =
				source(id, "src/style.css") +
				source(id, "src/focus.css") +
				(id === "touch" ? source(id, "tactile.css") : "");
			const page = source(id, "index.html");
			// Keep the controls, without the template's second simulator or
			// its relative script requests. The pinned UI libraries are inlined below.
			body = part(page, /<template id="simulator">([\s\S]*?)<\/template>/)
				.replace(/<script\s+src="[^"]+">\s*<\/script>/g, "")
				.replaceAll(
					"assets/github.svg",
					`data:image/svg+xml;base64,${Buffer.from(source(id, "github.svg")).toString("base64")}`,
				)
				.replaceAll(
					"assets/star.svg",
					`data:image/svg+xml;base64,${Buffer.from(source(id, "star.svg")).toString("base64")}`,
				);
			const icons = part(
				source(id, "ui.js"),
				/(const paths = [\s\S]*?document.querySelectorAll\('\[data-icon\]'\)[^\n]*)/,
			);
			script =
				js(`(()=>{${icons}})();`) +
				js(source(id, "vendor/three.min.js")) +
				js(source(id, "src/gizmo.js")) +
				(id === "touch" ? js(source(id, "src/tactile.js")) : "") +
				local("skydive");
			break;
		}
		case "bigym": {
			const text = source(id, "index.html");
			const controls = source(id, "app.js");
			// Reuse both original pads, stick deadzone and button dispatch. The OXS
			// arm tasks have no mobile base and supply their own camera frames.
			body = part(text, /<body>([\s\S]*?)<\/body>/)
				.replace(
					/<select id="taskSelect"[\s\S]*?<div class="screen-area">/,
					'<strong id="task"></strong><div id="status" role="status"></div><button id="zoom" class="key">Main only</button></div><div class="screen-area">',
				)
				.replace(
					/<img src="\/stream"[\s\S]*?<div id="outcome"/,
					'<div id="views" class="views onboard"></div><div id="outcome"',
				)
				.replace(
					/<section role="group" aria-label="Walk">[\s\S]*?(?=<section role="group" aria-label="Arm step)/,
					"",
				)
				.replace(/<div class="row fit">[\s\S]*?<\/div>/, "");
			style = source(id, "style.css");
			const prefix = part(controls, /^([\s\S]*?)const POLL_MS/);
			const sticks = part(controls, /(function setupStick[\s\S]*?)\$\('taskSelect'\).addEventListener/);
			script = local(id).replace("/*BI_CONTROLS*/", () => `${prefix}\n${sticks}`);
			break;
		}
		case "roboclock": {
			const text = source(id, "index.html");
			style = part(text, /<style>([\s\S]*?)<\/style>/);
			body = part(text, /<body>([\s\S]*?)<script>/);
			// Keep upstream bindings and camera placement. No socket, real-time
			// scheduler or benchmark score is implied by this discrete-step adapter.
			const bindings = part(text, /(const MOTION = [\s\S]*?)const held =/);
			const cameras = part(text, /(function camera\(name\)[\s\S]*?)function connect/);
			script = local(id).replace("/*CLOCK_CONTROLS*/", () => bindings + cameras);
			break;
		}
		case "nebius": {
			const text = source(id, "agent_ui.html");
			style = part(text, /<style>([\s\S]+?)<\/style>/);
			body = part(text, /(<div id="leisaacLiveGrid"[\s\S]*?)<div class="leisaac-head">/)
				.replace(/\$\{secondaryAvailable \? "leisaac-stage[^}]+\}/g, "leisaac-stage leisaac-secondary-stage")
				.replace(/\$\{[^}]+\}/g, "");
			script = local(id);
			break;
		}
		case "strands": {
			const text = source(id, "index.html");
			style = part(text, /<style>([\s\S]+?)<\/style>/);
			body = part(text, /<body>([\s\S]*?)<script type="module"/).replace(
				"./mark.svg",
				`data:image/svg+xml;base64,${Buffer.from(source(id, "mark.svg")).toString("base64")}`,
			);
			script = local(id) + local("joints");
			break;
		}
		case "rss":
			script = local("gizmo") + local(id);
			break;
		case "yam":
			script = local("gizmo") + local(id) + local("joints");
			break;
		case "urai":
		case "moss":
		case "rpent":
		case "insp": {
			style = source(id, id === "rpent" ? "dashboard.css" : id === "insp" ? "console.css" : "style.css");
			body = part(source(id, "index.html"), /<body[^>]*>([\s\S]*?)<\/body>/).replace(
				/<script\b[^>]*>[\s\S]*?<\/script>/g,
				"",
			);
			if (id === "rpent") script = js(source(id, "primitive_controls.js").replaceAll("export function", "function"));
			if (id === "urai") script = local("strokes");
			script += local(id);
			if (id === "insp") script += local("joints");
			break;
		}
		case "butler": {
			const text = source(id, "index_button.html");
			style = source(id, "style.css") + part(text, /<style>([\s\S]*?)<\/style>/);
			body = part(text, /(<div id="app">[\s\S]*?)<script src=/)
				.replace(
					/<img id="video"[\s\S]*?(?=<div id="button-container">)/,
					'<canvas id="video" aria-label="RobiButler"></canvas></div>',
				)
				.replace(/\s@click="(\w+)"/g, ' data-tool="$1"')
				.replace(
					/v-if="showSubButtons" id="sub-button-container">[\s\S]*?<\/div>/,
					'hidden id="sub-button-container"></div>',
				);
			script = local("strokes") + local(id);
			break;
		}
		case "tidy":
			script = local("strokes") + local(id);
			break;
		case "via":
		case "arc": {
			const via = id === "via";
			const html = source(id, via ? "template_index.html" : "index.html").replaceAll("%%", "%");
			body = part(html, /<body[^>]*>([\s\S]*?)<script/);
			style = part(html, /<style>([\s\S]*?)<\/style>/);
			let program = part(
				html,
				via ? /<script>\s*([\s\S]*?)<\/script>/ : /<script type="text\/plain" id="main-src">([\s\S]*?)<\/script>/,
			);
			if (via) {
				const args = [
					"1",
					"0",
					"new THREE.Vector3(...UI_CONFIG.fingertip_pos_ui)",
					"new THREE.Euler(0,0,0)",
					'"franka"',
					"UI_CONFIG.ui_z_offset",
				];
				program = program.replace(/%s/g, () => args.shift() ?? "");
				if (args.length) throw new Error("Missing VIA configuration");
			}
			program = program
				.replace(/msgpack\.decode\(new Uint8Array\((?:await )?e\.data(?:\.arrayBuffer\(\))?\)\)/g, "e.data")
				.replace(/vFrac\s*\*\s*info.img_size/g, "vFrac * info.img_height")
				.replace("new THREE.Vector3(7, 7, 0)", "new THREE.Vector3(8, 7, 0)");
			const grip = !via && dual ? "yam" : "franka";
			const assets = Object.fromEntries([grip, `${grip}_closed`].map((name) => [name, source(id, `${name}.obj`)]));
			const libs = ["three.min.js", "OBJLoader.js", "TransformControls.js"]
				.map((name) => js(source("arc", `vendor/${name}`)))
				.join("");
			program += `\nwindow.ralNudge=(i,d)=>{if(!selectedObject)return;selectedObject.position[["x","z","y"][i]]+=i===1?-d:d;${via ? "updateCurvePath();" : "needsRender=true;"}};setInterval(()=>window.ralPosition(selectedObject?.position),120);`;
			script =
				libs +
				js(`window.ralMeshes=${JSON.stringify(assets)}`) +
				'<script type="text/plain" id="ral-script">' +
				program +
				"</script>" +
				local("cloud");
			break;
		}
		default:
			script = local(id);
	}
	const header =
		"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>";
	return `${header}<style>${style}</style></head><body tabindex='-1'>${body}${setup}${script}</body></html>`;
}
