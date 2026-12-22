const $ = id => document.getElementById(id);
const digits = ["thumb", "index", "middle", "ring", "pinky"];
const names = ["拇指", "食指", "中指", "无名指", "小指"];
const labels = { side: "近景", top: "俯视", back: "手背", wide: "全身", x: "X 微距", y: "Y 微距" };
const compass = {top:"↑ X+　← Y+", x:"← X+　↑ Z+", y:"→ Y+　↑ Z+"};
const statuses = { running: "进行中", success: "任务成功", dropped: "物体掉落，回合结束", loading: "连接中", moving: "执行中", offline: "连接已断开" };
const slides = [];
const pads = [];
let state, busy = false, offline = true, initialized = false;
let view = "side", step = 40, digit = "thumb";
let toastTimer;

function element(tag, cls = "", text = "") {
  const el = document.createElement(tag);
  el.className = cls;
  el.textContent = text;
  return el;
}
function toast(message) {
  clearTimeout(toastTimer);
  $("toast").textContent = message;
  $("toast").hidden = false;
  toastTimer = setTimeout(() => { $("toast").hidden = true; }, 4200);
}
function press(id, key, choice) {
  for (const b of $(id).querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset[key] === String(choice)));
}
function status(key) {
  $("status").dataset.status = key;
  $("status").textContent = statuses[key];
}
function lock(value) {
  busy = value;
  const blocked = busy || offline;
  for (const key of ["task","seed","reset","copy","preview"]) $(key).disabled = blocked;
  for (const b of document.querySelectorAll("#views button,#modes button")) b.disabled = blocked;
  $("save").disabled = blocked || !state?.frame.step;
  for (const key of ["wrist","fingers","angles"]) $(key).disabled = blocked || state?.frame.outcome !== "running";
  $("retry").hidden = !offline || busy;
}
const photo = data => "data:image/jpeg;base64," + data;
function setView(next) {
  view = state.views[next] ? next : "side";
  for (const button of $("views").children) button.hidden = !state.views[button.dataset.view];
  press("views","view",view);
  $("camera").src = photo(state.views[view]);
  $("camera").alt = "Sharpa D01-S · " + labels[view] + " · " + state.settings.tasks[state.frame.task][0];
  $("compass").hidden = !compass[view];
  $("compass").textContent = compass[view] || "";
}
function showDigit(next) {
  digit = next;
  press("digits","digit",digit);
  for (const row of $("angles").children) row.hidden = row.dataset.finger !== digit;
}
function slider(parent, label, min, max, key, unit, action, joint) {
  const row = element("div", "slide" + (key === "all" ? " all" : ""));
  if (joint) {
    row.dataset.finger = joint.finger;
    row.title = joint.id;
  }
  const full = joint ? names[digits.indexOf(joint.finger)] + " " + label : label;
  const input = element("input");
  const number = element("input");
  input.id = "slider-" + key;
  input.type = "range";
  number.type = "number";
  number.placeholder = "—";
  const caption = element("label", "", label);
  caption.htmlFor = input.id;
  const entry = element("div","entry");
  entry.append(number,element("span","",unit));
  row.append(caption, input, entry);
  input.addEventListener("input", () => {
    number.value = input.value;
    row.classList.remove("blank");
  });
  for (const widget of [input, number]) {
    widget.setAttribute("aria-label", full + (widget === number ? "数值" : "滑块"));
    widget.min = String(min);
    widget.max = String(max);
    widget.step = "1";
    widget.addEventListener("change", () => {
      if (busy || offline || widget.matches(":disabled")) return;
      if (widget.value === "" || !widget.checkValidity()) {
        toast("请输入 " + min + " 到 " + max + " 之间的整数");
        paintHand();
        return;
      }
      move(action(widget.valueAsNumber));
    });
    if (widget === number) {
      widget.addEventListener("keydown", e => {
        if (e.key === "Enter") widget.blur();
        if (e.key === "Escape") { paintHand(); widget.blur(); }
      });
    }
  }
  const actual = element("span", "measured");
  if (joint) row.append(actual);
  parent.append(row);
  slides.push((target, measured) => {
    row.classList.toggle("blank", target == null);
    number.value = target == null ? "" : String(Math.round(target));
    input.value = target == null ? "0" : number.value;
    input.setAttribute("aria-valuetext", target == null ? "独立调整" : number.value + unit);
    if (joint) actual.textContent = measured.toFixed(1) + "°";
  });
}
function paintHand() {
  const f = state.frame;
  const pin = f.task === "insert";
  const subset = pin ? f.finger_targets.slice(0,3) : f.finger_targets;
  const common = subset.every(v => v === subset[0]) ? subset[0] : null;
  $("synergies").querySelector("label").textContent = pin ? "三指" : "整手";
  const noun = pin ? "三指" : "整手";
  $("slider-all").setAttribute("aria-label",noun + "滑块");
  $("synergies").querySelector("input[type=number]").setAttribute("aria-label",noun + "数值");
  const presets = pin ? ["放开","轻捏","捏合"] : ["张开","轻握","合握"];
  document.querySelectorAll(".presets button").forEach((b,i) => { b.firstChild.textContent = presets[i] + " "; });
  for (const b of document.querySelectorAll(".presets button")) b.setAttribute("aria-pressed", String(Number(b.dataset.percent) === common));
  slides[0](common);
  f.finger_targets.forEach((v,i) => slides[i + 1](v));
  f.target_deg.forEach((v,i) => slides[i + 6](v,f.measured_deg[i]));
  f.offset_mm.forEach((v,i) => {
    $("coords").children[i].textContent = "XYZ"[i] + " " + (v > 0 ? "+" : "") + v.toFixed(1) + " mm";
  });
}
function createPad(i) {
  const tile = element("div","pad");
  const map = element("canvas");
  map.width = map.height = 150;
  const title = element("b","",names[i]);
  const force = element("strong"), depth = element("small"), velocity = element("small", "speed");
  force.title = "当前指垫法向力";
  depth.title = "指尖最大压入深度";
  velocity.title = "指尖接触区最大切向相对速度";
  tile.append(map,title,force,depth,velocity);
  $("pads").append(tile);
  const ctx = map.getContext("2d");
  pads.push(s => {
    const data = atob(s.map);
    const n = state.frame.resolution;
    const w = map.width/n;
    ctx.clearRect(0,0,map.width,map.height);
    for (let i = 0; i < data.length; i++) {
      const sample = data.charCodeAt(i);
      if (sample === 0) continue;
      const color = sample === 1 ? "#d6e2f0" : sample < 83 ? "#26bed4" : sample < 166 ? "#fbc547" : "#ec572b";
      ctx.fillStyle = color;
      ctx.fillRect(i % n * w, Math.floor(i/n)*w, w - (sample === 1 ? .9 : 0), w - (sample === 1 ? .9 : 0));
    }
    force.textContent = s.force.toFixed(2) + " N";
    depth.textContent = s.depth.toFixed(2) + " mm";
    velocity.textContent = "滑速 " + s.speed.toFixed(1) + " mm/s";
    tile.classList.toggle("hit",s.force > .001);
    tile.classList.toggle("over",state.frame.task === "gentle" && s.force > 6);
    tile.title = names[i] + " · 本步峰值 " + s.peak.toFixed(2) + " N";
    map.setAttribute("aria-label",names[i] + "压入 " + depth.textContent);
  });
}
function paintSensors(data) {
  $("touch").hidden = !data;
  if (!data && pads.length) {
    $("pads").replaceChildren();
    pads.length = 0;
  }
  if (data && !pads.length) digits.forEach((_,i) => createPad(i));
  data?.forEach((s,i) => pads[i](s));
}
function init(settings) {
  $("task").replaceChildren();
  for (const [id, [name]] of Object.entries(settings.tasks)) $("task").add(new Option(name,id));
  ["all",...digits].forEach((finger,i) => {
    slider($("synergies"), i ? names[i-1] : "整手",0,100,finger,"%",percent => ({type:"curl",finger,percent}));
  });
  settings.joints.forEach((joint,index) => {
    slider($("angles"), joint.id.substring(joint.finger.length+1),joint.lo,joint.hi,joint.id,"°",degrees => ({type:"joint",index,degrees}),joint);
  });
  digits.forEach((finger,i) => {
    const b = element("button","", names[i]);
    b.dataset.digit = finger;
    b.addEventListener("click", () => showDigit(finger));
    $("digits").append(b);
  });
  showDigit(digit);
  initialized = true;
}
function update(next) {
  const resetEpisode = state?.frame.run_id !== next.frame.run_id;
  state = next;
  if (!initialized) init(next.settings);
  const f = next.frame;
  if (resetEpisode) {
    step = 40;
    view = "side";
    press("increments","mm",step);
    press("tabs","tab","curl");
    $("joints").hidden = true;
    $("fingers").hidden = false;
    showDigit("thumb");
  }
  for (const b of $("increments").children) b.hidden = f.task !== "insert" && Number(b.dataset.mm)<5;
  $("task").value = f.task;
  $("goal").textContent = next.settings.tasks[f.task][1];
  $("seed").value = f.seed;
  $("id").textContent = f.run_id;
  $("steps").textContent = "第 " + f.step + " 步";
  $("clock").textContent = (f.time_ms/1000).toFixed(3) + " s";
  press("modes","mode", f.mode);
  status(f.outcome);
  setView(view);
  paintSensors(f.tactile);
  paintHand();
  $("save").hidden = !!next.saved;
  $("playback").hidden = !next.saved;
  $("playback").href = "/saved/" + f.run_id + "/replay.html";
  $("playback").title = next.saved || "";
  $("save").title = "保存当前回合的录像与记录";
  $("save").setAttribute("aria-label", "保存录像");
  offline = false;
  lock(false);
}
async function refresh() {
  lock(true);
  try {
    const res = await fetch("/state", {cache:"no-store"});
    if (!res.ok) throw new Error(String(res.status));
    update(await res.json());
  } catch {
    offline = true;
    status("offline");
    lock(false);
  }
}
async function send(endpoint, data) {
  if (busy || !state || offline) return;
  const request = {...data, version:state.version, run_id:state.frame.run_id};
  lock(true);
  status("moving");
  $("toast").hidden = true;
  try {
    const response = await fetch(endpoint, {
      method:"POST",
      headers:{"Content-Type":"application/json","X-D01":"sim"},
      body: JSON.stringify(request)
    });
    if (!response.ok) throw new Error(String(response.status));
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "", current = null, error = "";
    for (;;) {
      const result = await reader.read();
      if (result.done) break;
      buffer += result.value;
      const lines = buffer.split("\n");
      buffer = lines.pop();
      for (const row of lines) {
        if (!row) continue;
        const message = JSON.parse(row);
        if (message.kind === "frame") {
          $("camera").src = photo(message.photo);
          $("clock").textContent = (message.time_ms/1000).toFixed(2) + " s";
          paintSensors(message.touch);
        } else if (message.kind === "state") current = message;
        else if (message.kind === "error") error = message.message;
      }
    }
    if (!current) throw new Error("Missing state");
    update(current);
    if (error) toast(error);
    else if (endpoint === "/save" && current.saved) toast("已保存到 " + current.saved);
  } catch {
    await refresh();
    toast(offline ? "请检查本地仿真服务。" : "连接中断后已重新读取画面。请核对步数。");
  }
}
const move = action => send("/move",{action,view});
function reset(task,mode,seed) {
  if (busy || !state) return;
  const f = state.frame;
  if ($("seed").value === "" || !$("seed").checkValidity()) {
    $("task").value = f.task;
    $("seed").value = f.seed;
    toast("Seed 需为 0 到 2147483647 的整数");
    return;
  }
  send("/reset",{task: task ?? f.task,mode:mode ?? f.mode,seed:seed ?? $("seed").valueAsNumber});
}
$("task").addEventListener("change", e => reset(e.target.value));
$("seed").addEventListener("change", () => reset());
$("seed").addEventListener("keydown", e => { if (e.key === "Enter") $("seed").blur(); });
$("reset").addEventListener("click", () => reset());
$("save").addEventListener("click", () => send("/save",{}));
$("retry").addEventListener("click", refresh);
$("wait").addEventListener("click", () => move({type:"wait"}));
for (const b of document.querySelectorAll("[data-mode]")) b.addEventListener("click", () => {
  if (b.dataset.mode !== state.frame.mode) reset(null,b.dataset.mode);
});
for (const b of document.querySelectorAll("[data-view]")) b.addEventListener("click", () => setView(b.dataset.view));
for (const b of document.querySelectorAll("[data-mm]")) b.addEventListener("click", () => {
  step = Number(b.dataset.mm);
  press("increments","mm",step);
});
for (const b of document.querySelectorAll("[data-axis]")) b.addEventListener("click", () => {
  const mm = [0,0,0];
  mm[Number(b.dataset.axis)] = Number(b.dataset.sign) * step;
  move({type:"jog",mm});
});
for (const b of document.querySelectorAll("[data-percent]")) b.addEventListener("click", () => {
  move({type:"curl",finger:"all",percent:Number(b.dataset.percent)});
});
for (const b of document.querySelectorAll("[data-tab]")) b.addEventListener("click", () => {
  const key = b.dataset.tab;
  press("tabs","tab",key);
  $("joints").hidden = key !== "joint";
  $("fingers").hidden = key !== "curl";
});
function promptText() {
  const f = state.frame;
  return [
    "你正在操作 RoboAgentLab 中的 Sharpa D01-S 仿真右手 W01。当前任务为「" + state.settings.tasks[f.task][0] + "」（Seed " + f.seed + "）。" + state.settings.tasks[f.task][1],
    "只用屏幕上可见的画面、鼠标和键盘完成本回合。不要读取 DOM、网络、源代码、日志或开发者工具。不要打开回放、图谱或其他页面，不要更换任务、切换观测模式、修改种子或重置。",
    "从当前画面判断手与物体的位置。近景看高度，俯视看平面位置，手背和全身可辅助查看遮挡。俯视时 X+ 向屏幕上方，Y+ 向屏幕左方，Z+ 抬手，负号反向。选择步长后点方向键一次移动相应毫米数。",
    f.task === "insert" ? "拇指、食指和中指共同捏握。用放开、轻捏、捏合或三指滑块调节。无名指和小指独立控制。销钉直径约 18.3 mm，孔的单侧间隙约 0.6 mm。竖直提起至少 60 mm。X 微距中向左为 X+，Y 微距中向右为 Y+。每个微距画面比较销尖和孔口的水平中心位置，最小步长 0.5 mm。" : "五指面板可点击张开、轻握或合握，滑块和数值框可控制整手或单指的弯曲百分比。可用杯口外径约 80 mm 估计画面比例。",
    "数值框输入后按回车提交。22 关节面板能按手指微调目标角度。握合百分比表示目标姿势，不代表力。",
    f.mode === "touch" ? "观察五个指垫的当前法向力（N）、最大压入深度（mm）、滑速（mm/s）和接触位置。触觉图颜色越暖表示压入越深。结合画面判断接触、滑动和松手。" : "本回合使用仅视觉模式。通过画面变化、手腕位移与关节读数判断抓握状态。",
    "每次只提交一个动作，等待执行结束并核对步数变化。每步结束后，切换视角或思考时仿真时间静止。需要等物体稳定或延长保持时间时，点「等待 0.5 s」。",
    "以页面显示「任务成功」为准。看到终态就停止操作，报告画面上的结果、总步数、仿真时间和运行编号。如果卡住，说明最后观察到的现象。"
  ].join("\n\n");
}
function showPrompt() {
  const area = $("prompt").querySelector("textarea");
  area.value = promptText();
  if (!$("prompt").open) $("prompt").showModal();
  area.select();
}
async function copyPrompt() {
  try {
    await navigator.clipboard.writeText(promptText());
    $("prompt").close();
    toast("已复制当前任务的 Skydive Prompt");
  } catch {
    showPrompt();
  }
}
$("copy").addEventListener("click",copyPrompt);
$("preview").addEventListener("click",showPrompt);
$("copyAgain").addEventListener("click",copyPrompt);
lock(true);
refresh();
