import * as THREE from "./vendor/three.module.min.js";

const $ = (id) => document.getElementById(id);
const IDLE_MS = 75_000;                       // back to the attract loop after this
let state = {}, info = null, mode = "mirror";

// ------------------------------------------------------------------ tabs + idle
function setMode(m, fromUser = true) {
  mode = m;
  document.body.dataset.mode = m;
  document.querySelectorAll(".tabs button").forEach((b) => b.classList.toggle("on", b.dataset.mode === m));
  if (fromUser) fetch("api/mode", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ mode: m }) });
  if (m === "mirror") resizeRobot();
  if (m !== "ask") narrate(false);
}
document.querySelectorAll(".tabs button").forEach((b) => b.addEventListener("click", () => setMode(b.dataset.mode)));

let lastTouch = Date.now();
function goIdle() { document.body.classList.add("idle"); setMode("mirror"); }
addEventListener("pointerdown", (e) => {
  lastTouch = Date.now();
  if (document.body.classList.contains("idle")) {
    document.body.classList.remove("idle");
    if (e.target.closest(".attract")) e.preventDefault();
  }
}, true);
setInterval(() => {
  const busy = state.game?.active || recording || narrating;
  if (busy) lastTouch = Date.now();
  if (!document.body.classList.contains("idle") && Date.now() - lastTouch > IDLE_MS) goIdle();
}, 2000);

// ------------------------------------------------------------------ live state
function connect() {
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws`);
  ws.onmessage = (ev) => { state = JSON.parse(ev.data); syncMode(); render(); };
  ws.onclose = () => setTimeout(connect, 1000);
}
// The station loads models for the tab it *thinks* is open. After a station restart (or
// another browser switching tabs) that can differ from what this screen shows, which left
// e.g. Generative AI waiting forever for a model that was never asked for. Re-assert it.
let lastSync = 0;
function syncMode() {
  if (!state.mode || state.mode === mode || Date.now() - lastSync < 1500) return;
  lastSync = Date.now();
  fetch("api/mode", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ mode }) });
}

// ------------------------------------------------------------------ live video
// Read the MJPEG stream ourselves instead of <img src="stream">: a plain <img> silently
// freezes forever if the connection drops (station restart, Wi-Fi blip, camera replug).
// Here every frame is counted, and the stream is reopened if none arrives for 3 s.
let lastFrame = 0, streamCtl = null, frameUrl = null, frames = 0, reconnects = 0;
async function openStream() {
  streamCtl?.abort();
  const ctl = (streamCtl = new AbortController());
  lastFrame = Date.now();
  try {
    const r = await fetch(`stream?t=${Date.now()}`, { signal: ctl.signal, cache: "no-store" });
    const rd = r.body.getReader();
    let buf = new Uint8Array(0);
    for (;;) {
      const { value, done } = await rd.read();
      if (done) break;
      const nb = new Uint8Array(buf.length + value.length); nb.set(buf); nb.set(value, buf.length); buf = nb;
      // complete JPEGs are FFD8 ... FFD9; show the newest one and drop older ones
      let end = -1;
      for (let i = buf.length - 2; i >= 1; i--) if (buf[i] === 0xff && buf[i + 1] === 0xd9) { end = i + 2; break; }
      if (end < 0) continue;
      let start = -1;
      for (let i = end - 3; i >= 0; i--) if (buf[i] === 0xff && buf[i + 1] === 0xd8 && buf[i + 2] === 0xff) { start = i; break; }
      if (start >= 0) {
        if (frameUrl) URL.revokeObjectURL(frameUrl);
        frameUrl = URL.createObjectURL(new Blob([buf.subarray(start, end)], { type: "image/jpeg" }));
        $("video").src = frameUrl;
        lastFrame = Date.now();
        frames++;
      }
      buf = buf.slice(end);
    }
  } catch { /* aborted or network error: the watchdog reopens */ }
}
// for diagnostics: how old is the newest video frame?
window.videoHealth = () => ({ frames, reconnects });
setInterval(() => {
  const camTab = ["ask", "pose", "detect", "mirror"].includes(mode);
  if (camTab && Date.now() - lastFrame > 3000) { $("camLoading").textContent = "Reconnecting camera…"; reconnects++; openStream(); }
}, 1000);

const STATUS_TEXT = {
  waiting: "waiting", loading: "loading model…", ready: "ready",
};
function statusMsg(key, label) {
  const s = state.status?.[key] || "waiting";
  if (s === "ready") return "";
  if (s.startsWith("error")) return `⚠ ${label}: ${s.slice(7)}`;
  return `⏳ ${label} ${s === "loading" ? "is loading onto the GPU…" : "loads when you open this tab"}`;
}

let gpuHist = [], powHist = [], echoT = 0;
function render() {
  const t = state.stats || {};
  $("tGpu").textContent = `${t.gpu ?? 0}%`;
  $("tPow").textContent = `${(t.power_w ?? 0).toFixed(1)} W`;
  $("tRam").textContent = t.ram_total ? `${(t.ram_used / 1024).toFixed(1)}/${(t.ram_total / 1024).toFixed(0)} GB` : "–";
  $("tTmp").textContent = `${Math.round(t.temp_c ?? 0)}°C`;
  const js = state.ros?.["/joint_states"];
  $("tRos").textContent = state.ros_on ? (js ? `${Math.round(js)} Hz` : "on") : "off";

  const cam = state.camera || {};
  const hud = [`<span><b>${state.fps ?? 0}</b> fps</span>`];
  if (state.infer_ms && ["pose", "mirror", "detect"].includes(mode)) hud.push(`<span>AI <b>${state.ai_fps}</b> fps · <b>${state.infer_ms}</b> ms</span>`);
  if (cam.kind === "realsense") hud.push(`<span>📷 ${cam.name} + depth</span>`);
  else if (cam.kind) hud.push(`<span>📷 ${cam.kind === "test" ? "no camera" : cam.name}</span>`);
  $("hud").innerHTML = hud.join("");
  const camKey = { pose: "pose", mirror: "pose", detect: "detect", ask: "vlm" }[mode];
  $("camLoading").textContent = camKey && mode !== "ask" ? statusMsg(camKey, camKey === "detect" ? "NanoOWL" : "Pose model") : "";

  if (mode === "pose") {
    $("poseCount").textContent = state.people ?? 0;
    $("poseMeta").textContent = info ? `${info.profile.pose_model} · TensorRT FP16 · ${state.infer_ms} ms per frame` : "";
    $("poseStatus").textContent = statusMsg("pose", "Pose model");
  }
  if (mode === "detect") renderDetect();
  if (mode === "ask") {
    $("askStatus").textContent = statusMsg("vlm", "Vision-language model") || statusMsg("speech", "Speech");
  }
  if (mode === "genai") $("genStatus").textContent = statusMsg("genai", "Image model") || (state.gen?.note ? `ℹ Using ${state.gen.model}: ${state.gen.note}` : "");
  if (mode === "mirror") renderMirror();
  if (mode === "platform") renderPlatform();
  gpuHist.push(t.gpu ?? 0); powHist.push(t.power_w ?? 0);
  if (gpuHist.length > 300) { gpuHist.shift(); powHist.shift(); }
}

// ------------------------------------------------------------------ AI Detect
const DET_CHIPS = ["a person, a phone, a bottle", "a robot", "a lanyard, a badge", "sunglasses, a watch",
  "a laptop, a keyboard", "a backpack, a cap", "a coffee cup", "a hand"];
DET_CHIPS.forEach((c) => addChip("detChips", c, () => setPrompt(c)));
function setPrompt(text) {
  $("detInput").value = text;
  fetch("api/detect/prompt", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ text }) });
}
$("detForm").onsubmit = (e) => { e.preventDefault(); setPrompt($("detInput").value); };
function renderDetect() {
  const d = state.dets || [];
  $("detList").innerHTML = d.length
    ? d.map((x) => `<li><span>${x.label.replace(/^an? /, "")} <small>${Math.round(x.score * 100)}%</small></span><b>${x.dist ? x.dist.toFixed(2) + " m" : ""}</b></li>`).join("")
    : `<li><span style="color:var(--dim)">Looking for: ${state.prompt || "…"}</span></li>`;
  $("detStatus").textContent = statusMsg("detect", "NanoOWL");
}

// ------------------------------------------------------------------ voice capture
let recording = false;
async function recordWhileHeld(button, label, onText) {
  let stream, rec, chunks = [];
  const start = async (e) => {
    e.preventDefault();
    if (recording) return;
    try { stream = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true } }); }
    catch { label("🎙 Microphone blocked (use localhost or HTTPS)"); return; }
    recording = true; chunks = [];
    rec = new MediaRecorder(stream);
    rec.ondataavailable = (ev) => chunks.push(ev.data);
    rec.onstop = async () => {
      stream.getTracks().forEach((t) => t.stop());
      button.classList.remove("rec");
      label("Transcribing…");
      const fd = new FormData();
      fd.append("audio", new Blob(chunks, { type: rec.mimeType }), "q.webm");
      try {
        const r = await (await fetch("api/stt", { method: "POST", body: fd })).json();
        label(null);
        if (r.text) onText(r.text); else label("Didn’t catch that. Hold and speak again.");
      } catch { label("Speech service unavailable"); }
      recording = false;
    };
    rec.start();
    button.classList.add("rec");
    label("Listening… release to send");
  };
  const stop = () => { if (rec && rec.state === "recording") rec.stop(); };
  button.addEventListener("pointerdown", start);
  ["pointerup", "pointerleave", "pointercancel"].forEach((ev) => button.addEventListener(ev, stop));
}

// ------------------------------------------------------------------ Ask the Camera
const ASK_CHIPS = ["What am I holding?", "Describe what you see", "How many people are there?",
  "What colour is my shirt?", "Read any text you can see", "Is anyone smiling?"];
ASK_CHIPS.forEach((c) => addChip("askChips", c, () => ask(c)));
$("askForm").onsubmit = (e) => { e.preventDefault(); if ($("askInput").value.trim()) ask($("askInput").value.trim()); $("askInput").value = ""; };
recordWhileHeld($("micBtn"), (t) => { $("micTxt").textContent = t ?? "Hold to ask"; }, (text) => ask(text));

const audio = new Audio();
let asking = false;
async function ask(question, isNarration = false) {
  if (asking) return;
  asking = true;
  $("askQ").textContent = isNarration ? "🎙 narrating…" : `“${question}”`;
  $("askA").textContent = "…";
  const t0 = performance.now();
  let first = 0, text = "";
  try {
    const r = await fetch("api/ask", { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ question, narrate: isNarration }) });
    if (!r.ok) throw new Error((await r.json()).error);
    const rd = r.body.getReader(), dec = new TextDecoder();
    for (;;) {
      const { value, done } = await rd.read();
      if (done) break;
      if (!first) first = performance.now();
      text += dec.decode(value, { stream: true });
      $("askA").textContent = text;
    }
    const v = state.vlm_last || {};
    $("askMeta").textContent = `${info?.profile.vlm} · first word in ${Math.round(first - t0)} ms · ${v.tok_s ?? "–"} tokens/s`;
    await say(text);
  } catch (e) {
    $("askA").textContent = `Not ready yet: ${e.message}`;
  }
  asking = false;
}
async function say(text) {
  try {
    const r = await fetch("api/tts", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ text }) });
    if (r.status !== 200) return;
    audio.src = URL.createObjectURL(await r.blob());
    await audio.play();
    await new Promise((res) => { audio.onended = res; audio.onerror = res; });
  } catch { /* autoplay blocked or no voice: text answer is enough */ }
}
let narrating = false;
function narrate(on) {
  narrating = on; $("narrate").checked = on;
  if (on) (async function loop() {
    while (narrating && mode === "ask") { await ask("", true); await new Promise((r) => setTimeout(r, 1500)); }
  })();
}
$("narrate").onchange = (e) => narrate(e.target.checked);

// ------------------------------------------------------------------ Generative AI
const GEN_CHIPS = ["a friendly robot barista making masala chai, watercolor",
  "a rover exploring a neon jungle on Mars, cinematic", "a robot arm painting the Taj Mahal, oil painting",
  "a cute robot dog wearing sunglasses, 3d render", "futuristic Bengaluru skyline at dusk, synthwave",
  "a tiny robot reading a book in a library, studio ghibli style"];
const SURPRISE = ["an astronaut cat riding a robot through Mumbai traffic, comic book",
  "a humanoid robot doing yoga on a beach at sunrise, photo", "a steampunk owl made of circuit boards, macro photo",
  "an origami robot army on a desk, tilt shift", "a robot DJ at a festival, colorful lights, 35mm photo",
  "a GPU chip shaped like a castle, fantasy art", "a robot chef flipping dosas, pixar style"];
GEN_CHIPS.forEach((c) => addChip("genChips", c.split(",")[0], () => generate(c)));
$("genForm").onsubmit = (e) => { e.preventDefault(); generate($("genInput").value || GEN_CHIPS[0]); };
$("genSurprise").onclick = () => generate(SURPRISE[Math.floor(Math.random() * SURPRISE.length)]);
recordWhileHeld($("genMic"), (t) => { $("genMic").textContent = t ?? "🎙 Say it"; }, (text) => generate(text));
let generating = false;
async function generate(prompt) {
  if (generating) return;
  generating = true;
  $("genInput").value = prompt;
  $("genSpin").classList.add("on");
  try {
    let r;
    // the image model may still be loading onto the GPU (~10 s after opening the tab on
    // an 8 GB board): wait for it instead of failing the visitor's first prompt
    for (let tries = 0; ; tries++) {
      r = await fetch("api/genai", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ prompt }) });
      if (r.status !== 503 || tries >= 45 || mode !== "genai") break;
      $("genMeta").textContent = "⏳ Loading the image model onto the GPU… your image is next";
      syncMode();
      await new Promise((res) => setTimeout(res, 1000));
    }
    if (!r.ok) throw new Error((await r.json()).error);
    const url = URL.createObjectURL(await r.blob());
    $("genImg").src = url;
    $("genPh").style.display = "none";
    const steps = r.headers.get("X-Gen-Steps"), secs = (r.headers.get("X-Gen-Ms") / 1000).toFixed(1);
    $("genMeta").textContent = `${r.headers.get("X-Gen-Model")} · ${steps} step${steps === "1" ? "" : "s"} · ${r.headers.get("X-Gen-Size")} px · ${secs} s on the GPU · ${(state.gen_count ?? 0) + 1} images today`;
    const th = document.createElement("img"); th.src = url; th.title = prompt; th.onclick = () => { $("genImg").src = url; };
    $("genStrip").prepend(th);
    while ($("genStrip").children.length > 8) $("genStrip").lastChild.remove();
  } catch (e) {
    $("genMeta").textContent = `Not ready: ${e.message}`;
  }
  $("genSpin").classList.remove("on");
  generating = false;
}

// ------------------------------------------------------------------ Robot Mirror (three.js)
const canvas = $("robot");
const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 20);
camera.position.set(0, 1.15, 3.9);
camera.lookAt(0, 0.88, 0);
scene.add(new THREE.HemisphereLight(0xc8c0ff, 0x221133, 1.1));
const key = new THREE.DirectionalLight(0xffffff, 2.6); key.position.set(1.5, 3, 3.5); scene.add(key);
const rim = new THREE.DirectionalLight(0xf08a24, 1.4); rim.position.set(-2, 2, -2); scene.add(rim);
const floor = new THREE.Mesh(new THREE.CircleGeometry(1.4, 64), new THREE.MeshStandardMaterial({ color: 0x1b1626, roughness: .9 }));
floor.rotation.x = -Math.PI / 2; scene.add(floor);
const ring = new THREE.Mesh(new THREE.RingGeometry(0.42, 0.46, 64), new THREE.MeshBasicMaterial({ color: 0x76b900 }));
ring.rotation.x = -Math.PI / 2; ring.position.y = 0.002; scene.add(ring);

function buildRobot(D, ghost = false) {
  const mat = (c, e = 0) => ghost
    ? new THREE.MeshBasicMaterial({ color: 0x76b900, transparent: true, opacity: 0.22, depthWrite: false })
    : new THREE.MeshStandardMaterial({ color: c, metalness: .25, roughness: .45, emissive: e ? c : 0x000000, emissiveIntensity: e });
  const body = mat(0xb9bcc6), accent = mat(0x76b900, 0.25), jointM = mat(0xa3268f, 0.2), dark = mat(0x3a3d46);
  const cyl = (r0, r1, len, m) => { const c = new THREE.Mesh(new THREE.CylinderGeometry(r0, r1, len, 20), m); c.position.y = -len / 2; return c; };
  const ball = (r, m) => new THREE.Mesh(new THREE.SphereGeometry(r, 20, 14), m);
  const R = { root: new THREE.Group(), arms: {}, legs: {}, hands: {} };

  // pelvis + legs (legs hang from the root so turning the torso doesn't twist them)
  const pelvis = new THREE.Mesh(new THREE.BoxGeometry(D.hip_width + 0.12, 0.12, 0.18), dark);
  pelvis.position.y = D.base_height; R.root.add(pelvis);
  for (const [side, s] of [["left", 1], ["right", -1]]) {
    const L = {};
    L.pitch = new THREE.Group(); L.pitch.position.set(s * D.hip_width / 2, D.base_height, 0); R.root.add(L.pitch);
    L.pitch.add(ball(0.065, jointM));
    L.roll = new THREE.Group(); L.pitch.add(L.roll);
    L.roll.add(cyl(0.065, 0.055, D.thigh, body));
    L.knee = new THREE.Group(); L.knee.position.y = -D.thigh; L.roll.add(L.knee);
    L.knee.add(ball(0.058, jointM));
    L.knee.add(cyl(0.05, 0.042, D.shin, accent));
    const foot = new THREE.Mesh(new THREE.BoxGeometry(0.1, 0.05, D.foot), dark);
    foot.position.set(0, -D.shin - 0.035, D.foot / 2 - 0.05); L.knee.add(foot);
    R.legs[side] = { L, s };
  }

  R.torso = new THREE.Group(); R.torso.position.y = D.base_height + 0.06; R.root.add(R.torso);
  const chest = new THREE.Mesh(new THREE.BoxGeometry(D.shoulder_width - 0.08, D.torso_height, 0.22), body);
  chest.position.y = D.torso_height / 2; R.torso.add(chest);
  const logo = new THREE.Mesh(new THREE.BoxGeometry(0.16, 0.06, 0.01), accent);
  logo.position.set(0, D.torso_height * 0.62, 0.115); R.torso.add(logo);
  R.neck = new THREE.Group(); R.neck.position.y = D.torso_height + D.neck; R.torso.add(R.neck);
  const neckM = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.05, D.neck, 16), dark);
  neckM.position.y = -D.neck / 2; R.neck.add(neckM);
  R.head = new THREE.Group(); R.neck.add(R.head);
  const head = new THREE.Mesh(new THREE.BoxGeometry(0.24, D.head, 0.2), body);
  head.position.y = D.head / 2; R.head.add(head);
  const visor = new THREE.Mesh(new THREE.BoxGeometry(0.2, 0.06, 0.02), ghost ? accent : mat(0x22d3ee, 1.2));
  visor.position.set(0, D.head * 0.58, 0.1); R.head.add(visor);

  for (const [side, s] of [["left", 1], ["right", -1]]) {
    const A = {};
    A.pitch = new THREE.Group(); A.pitch.position.set(s * D.shoulder_width / 2, D.torso_height - 0.04, 0); R.torso.add(A.pitch);
    A.pitch.add(ball(0.07, jointM));
    A.roll = new THREE.Group(); A.pitch.add(A.roll);
    A.yaw = new THREE.Group(); A.roll.add(A.yaw);
    A.yaw.add(cyl(0.045, 0.05, D.upper_arm, body));
    A.elbow = new THREE.Group(); A.elbow.position.y = -D.upper_arm; A.yaw.add(A.elbow);
    A.elbow.add(ball(0.055, jointM));
    A.elbow.add(cyl(0.035, 0.042, D.forearm, accent));
    // hand on a 2-DOF wrist: roll about the forearm, then flex towards the palm.
    // At zero the palm faces the body (-x for the left hand), thumb forward (+z).
    const H = { fingers: {} };
    H.roll = new THREE.Group(); H.roll.position.y = -D.forearm; A.elbow.add(H.roll);
    H.pitch = new THREE.Group(); H.roll.add(H.pitch);
    H.pitch.add(ball(0.03, jointM));
    const palm = new THREE.Mesh(new THREE.BoxGeometry(0.025, D.palm, 0.075), dark);
    palm.position.y = -D.palm / 2 - 0.02; H.pitch.add(palm);
    const fingerZ = { index: 0.027, middle: 0.009, ring: -0.009, pinky: -0.027 };
    for (const f of ["index", "middle", "ring", "pinky"]) {
      const len = f === "pinky" ? D.finger * 0.8 : D.finger;
      const prox = new THREE.Group(), dist = new THREE.Group();
      prox.position.set(0, -D.palm - 0.02, fingerZ[f]); H.pitch.add(prox);
      prox.add(cyl(0.008, 0.008, len * 0.55, dark));
      dist.position.y = -len * 0.55; prox.add(dist);
      dist.add(cyl(0.008, 0.007, len * 0.45, accent));
      H.fingers[f] = { prox, dist };
    }
    // thumb: base on the front edge near the wrist; spread swings it away from the
    // fingers (in the palm plane), curl folds it across the palm
    H.thumbSpread = new THREE.Group(); H.thumbSpread.position.set(-s * 0.005, -0.035, 0.04); H.pitch.add(H.thumbSpread);
    const tp = new THREE.Group(), td = new THREE.Group();
    H.thumbSpread.add(tp);
    tp.add(cyl(0.009, 0.009, D.finger * 0.5, dark));
    td.position.y = -D.finger * 0.5; tp.add(td);
    td.add(cyl(0.009, 0.008, D.finger * 0.4, accent));
    H.fingers.thumb = { prox: tp, dist: td, thumb: true };
    R.arms[side] = { A, s }; R.hands[side] = H;
  }
  return R;
}
// Joint conventions must match station/pose.py (arm_fk / leg_ik) and station/robot.py (URDF)
function pose(R, q) {
  if (!q) return;
  const g = (k) => q[k] ?? 0;
  R.torso.rotation.y = g("torso_yaw");
  R.neck.rotation.y = g("head_yaw");
  R.head.rotation.x = g("head_pitch");
  for (const side of ["left", "right"]) {
    const { A, s } = R.arms[side];
    A.pitch.rotation.x = -g(`${side}_shoulder_pitch`);
    A.roll.rotation.z = s * g(`${side}_shoulder_roll`);
    A.yaw.rotation.y = s * g(`${side}_shoulder_yaw`);
    A.elbow.rotation.x = -g(`${side}_elbow`);
    const { L } = R.legs[side];
    L.pitch.rotation.x = -g(`${side}_hip_pitch`);
    L.roll.rotation.z = s * g(`${side}_hip_roll`);
    L.knee.rotation.x = g(`${side}_knee`);
    const H = R.hands[side];
    H.roll.rotation.y = s * g(`${side}_wrist_roll`);
    H.pitch.rotation.z = -s * g(`${side}_wrist_pitch`);
    H.thumbSpread.rotation.x = -(q[`${side}_thumb_spread`] ?? 0.35);   // swing forward, away from the fingers
    for (const [f, F] of Object.entries(H.fingers)) {
      const c = q[`${side}_${f}`] ?? 0.37;              // relaxed hand by default
      F.prox.rotation.z = -s * c * 0.6;                 // curl into the palm
      F.dist.rotation.z = -s * c * (F.thumb ? 0.5 : 0.7);
    }
  }
}
let robot = null, ghost = null, shown = null;
function resizeRobot() {
  const r = canvas.parentElement.getBoundingClientRect();
  if (!r.width) return;
  renderer.setSize(r.width, r.height, false);
  camera.aspect = r.width / r.height; camera.updateProjectionMatrix();
}
addEventListener("resize", resizeRobot);
// time-based easing between 30 Hz joint updates, so motion is smooth at any refresh rate
let lastDraw = performance.now();
function lerpQ(target) {
  const now = performance.now(), dt = Math.min(0.1, (now - lastDraw) / 1000);
  lastDraw = now;
  const a = 1 - Math.exp(-dt * 24);           // server already smooths; this only hides the frame steps
  shown = shown || { ...target };
  for (const k in target) shown[k] = (shown[k] ?? target[k]) + (target[k] - (shown[k] ?? target[k])) * a;
  return shown;
}
// ?demo=wave poses the robot without a visitor (posters, screenshots, testing the model)
const DEMO_POSES = {
  wave: { left_shoulder_roll: 1.35, left_shoulder_yaw: 1.5, left_elbow: 1.6, left_wrist_roll: 0, left_thumb_spread: 1.0,
          left_thumb: 0, left_index: 0, left_middle: 0, left_ring: 0, left_pinky: 0,
          right_shoulder_roll: 0.15, right_elbow: 0.25, head_yaw: 0.15 },
};
const demoPose = DEMO_POSES[new URLSearchParams(location.search).get("demo")];
(function loop() {
  requestAnimationFrame(loop);
  if (mode !== "mirror" || !robot) return;
  if (demoPose) pose(robot, demoPose);
  else if (state.q) pose(robot, lerpQ(state.q));
  robot.root.rotation.y = 0;                     // never move on its own: only mirror the visitor
  ghost.root.visible = !!state.game?.active;
  if (state.game?.target) pose(ghost, state.game.target);
  ghost.root.rotation.y = robot.root.rotation.y;
  renderer.render(scene, camera);
})();

function renderMirror() {
  const b = $("trackBadge");
  b.classList.toggle("ok", !!state.tracking);
  b.textContent = state.tracking
    ? `Copying you · ${state.depth3d ? "3-D depth" : "2-D"}${state.hands_seen?.left || state.hands_seen?.right ? " · ✋ fingers" : ""}${state.legs ? " · 🦵 legs" : ""}`
    : (statusMsg("pose", "Pose model") || "Step in front of the camera and raise your arms");
  const g = state.game || {};
  $("gameHud").classList.toggle("on", !!g.active);
  $("gFlash").classList.toggle("on", !!g.flash);
  if (g.active) {
    $("gPose").textContent = `Match: ${g.pose}`;
    $("gMatch").style.width = `${Math.round((g.match || 0) * 100)}%`;
    $("gTime").textContent = Math.ceil(g.left);
    $("gScore").textContent = g.score;
  }
  $("gameBtn").disabled = !!g.active;
  $("gameBtn").textContent = g.active ? `★ ${g.score} in play…` : (g.best?.length ? `▶ Play again (last: ${lastScore(g)})` : "▶ Strike the Pose: 45 s challenge");
  $("board").innerHTML = (g.best || []).map(([s, t]) => `<li><b>${s}</b> poses <small style="color:var(--dim)">at ${t}</small></li>`).join("") || "<li style='color:var(--dim)'>Be the first!</li>";
  $("gTotal").textContent = g.total ? `${g.total} poses matched today` : "";
  if (performance.now() - echoT > 200 && state.q) {
    echoT = performance.now();
    const now = Date.now() / 1000;
    const names = Object.keys(state.q);
    $("echo").textContent = `$ ros2 topic echo /joint_states\n---\nheader:\n  stamp:\n    sec: ${Math.floor(now)}\n    nanosec: ${Math.floor((now % 1) * 1e9)}\n  frame_id: ''\nname:\n${names.map((n) => `- ${n}`).join("\n")}\nposition:\n${names.map((n) => `- ${state.q[n].toFixed(4)}`).join("\n")}`;
  }
}
let prevActive = false, lastRound = null;
function lastScore(g) { return lastRound ?? g.best?.[0]?.[0] ?? 0; }
setInterval(() => {
  const a = !!state.game?.active;
  if (prevActive && !a) lastRound = state.game.score;
  prevActive = a;
}, 200);
$("gameBtn").onclick = () => fetch("api/challenge/start", { method: "POST" });

// ------------------------------------------------------------------ Platform
const SPECS = [
  { test: (m, g) => /thor/i.test(m) && g > 80, name: "Jetson AGX Thor", s: [["AI performance", "up to 2070 FP4 TFLOPS"], ["GPU", "2560-core Blackwell · 96 Tensor cores"], ["CPU", "14-core Arm Neoverse-V3AE"], ["Memory", "128 GB LPDDR5X · 273 GB/s"], ["Networking", "4× 25 GbE (QSFP28)"], ["Power", "40–130 W configurable"]] },
  { test: (m) => /thor/i.test(m), name: "Jetson Thor T4000", s: [["AI performance", "up to 1200 FP4 TFLOPS"], ["GPU", "1536-core Blackwell"], ["CPU", "12-core Arm Neoverse-V3AE"], ["Memory", "64 GB LPDDR5X · 273 GB/s"], ["Size", "Jetson Thor module"], ["Power", "40–70 W configurable"]] },
  { test: (m, g) => /agx/i.test(m) && g > 40, name: "Jetson AGX Orin 64GB", s: [["AI performance", "up to 275 TOPS (INT8)"], ["GPU", "2048-core Ampere · 64 Tensor cores"], ["CPU", "12-core Arm Cortex-A78AE"], ["Memory", "64 GB LPDDR5 · 204.8 GB/s"], ["Accelerators", "2× NVDLA v2"], ["Power", "15–60 W configurable"]] },
  { test: (m) => /agx/i.test(m), name: "Jetson AGX Orin 32GB", s: [["AI performance", "up to 200 TOPS (INT8)"], ["GPU", "1792-core Ampere · 56 Tensor cores"], ["CPU", "8-core Arm Cortex-A78AE"], ["Memory", "32 GB LPDDR5 · 204.8 GB/s"], ["Accelerators", "2× NVDLA v2"], ["Power", "15–40 W configurable"]] },
  { test: (m, g) => /nx/i.test(m) && g > 12, name: "Jetson Orin NX 16GB", s: [["AI performance", "up to 157 TOPS (Super)"], ["GPU", "1024-core Ampere · 32 Tensor cores"], ["CPU", "8-core Arm Cortex-A78AE"], ["Memory", "16 GB LPDDR5 · 102.4 GB/s"], ["Accelerators", "2× NVDLA v2"], ["Power", "10–40 W configurable"]] },
  { test: (m) => /nx/i.test(m), name: "Jetson Orin NX 8GB", s: [["AI performance", "up to 117 TOPS (Super)"], ["GPU", "1024-core Ampere · 32 Tensor cores"], ["CPU", "6-core Arm Cortex-A78AE"], ["Memory", "8 GB LPDDR5 · 102.4 GB/s"], ["Accelerators", "1× NVDLA v2"], ["Power", "10–40 W configurable"]] },
  { test: (m, g) => g < 5, name: "Jetson Orin Nano 4GB", s: [["AI performance", "up to 34 TOPS (Super)"], ["GPU", "512-core Ampere · 16 Tensor cores"], ["CPU", "6-core Arm Cortex-A78AE"], ["Memory", "4 GB LPDDR5 · 51 GB/s"], ["Size", "palm-sized module"], ["Power", "7–25 W configurable"]] },
  { test: () => true, name: "Jetson Orin Nano Super", s: [["AI performance", "up to 67 TOPS (INT8)"], ["GPU", "1024-core Ampere · 32 Tensor cores"], ["CPU", "6-core Arm Cortex-A78AE"], ["Memory", "8 GB LPDDR5 · 102 GB/s"], ["Size", "palm-sized module"], ["Power", "7–25 W configurable"]] },
];
function spec() {
  const m = info?.profile.module || "", g = info?.profile.mem_gb || 8;
  return SPECS.find((x) => x.test(m, g));
}
function renderPlatform() {
  if (!info) return;
  const sp = spec(), p = info.profile, st = state.status || {};
  $("platTitle").textContent = `The platform: NVIDIA ${sp.name}`;
  $("specs").innerHTML = sp.s.map(([k, v]) => `<div><span>${k}</span><b>${v}</b></div>`).join("");
  const rows = [["Ask the Camera", "c-ask", `${p.vlm} + whisper ${p.whisper}`, st.vlm], ["Generative AI", "c-gen", state.gen?.model || p.sd_model.split("/")[1], st.genai],
    ["Pose", "c-pose", `${p.pose_model} TensorRT`, st.pose], ["AI Detect", "c-det", "NanoOWL OWL-ViT B/32 TensorRT", st.detect],
    ["Robot Mirror", "c-mir", `${p.pose_model} + depth IK + MediaPipe hands → ROS 2`, st.hands === "ready" ? st.pose : st.hands]];
  $("models").innerHTML = rows.map(([n, c, m, s]) => `<div class="${c}"><span>${n}</span><code>${m}</code><small class="${s === "ready" ? "ready" : ""}">${s === "ready" ? "● loaded" : s || "waiting"}</small></div>`).join("");
  spark($("spGpu"), gpuHist, 100, "#76b900");
  spark($("spPow"), powHist, Math.max(10, ...powHist), "#f08a24");
}
function spark(c, data, max, color) {
  const w = (c.width = c.clientWidth * devicePixelRatio), h = (c.height = c.clientHeight * devicePixelRatio);
  const x = c.getContext("2d");
  x.clearRect(0, 0, w, h);
  x.beginPath();
  data.forEach((v, i) => x[i ? "lineTo" : "moveTo"]((i / 299) * w, h - (v / max) * (h - 4) - 2));
  x.strokeStyle = color; x.lineWidth = 2 * devicePixelRatio; x.stroke();
  x.fillStyle = color; x.font = `${14 * devicePixelRatio}px sans-serif`;
  x.fillText(String(data.at(-1) ?? ""), w - 50 * devicePixelRatio, 18 * devicePixelRatio);
}

// ------------------------------------------------------------------ helpers + boot
function addChip(id, text, fn) {
  const b = document.createElement("button"); b.type = "button"; b.textContent = text; b.onclick = fn; $(id).appendChild(b);
}
(async function boot() {
  info = await (await fetch("api/info")).json();
  $("modLabel").textContent = spec().name.replace(/ \d+GB$/, "");
  $("foot").textContent = `▶ Every demo here runs on this one ${spec().name}, fully offline.`;
  robot = buildRobot(info.dims); scene.add(robot.root);
  ghost = buildRobot(info.dims, true); scene.add(ghost.root);
  // ?tab=genai opens a tab directly (no attract banner); default is the attract loop
  const tab = new URLSearchParams(location.search).get("tab");
  setMode(tab || "mirror");
  resizeRobot();
  connect();
  openStream();
  if (!tab) goIdle();
})();
