import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";

const $ = (id) => document.getElementById(id);
let current = null;     // scan being shown
let selected = null;    // object id in the viewer
let pollTimer = null;
let cfg = { rigging: false };
const RIG_LABEL = { humanoid: "Person (humanoid)", quadruped: "Four-legged animal" };
const RIG_STATUS = { queued: "Rig queued…", rigging: "Rigging + animating…", done: "Rigged", failed: "Rig failed" };

// ---------- API ----------
async function api(path, opts) {
  const r = await fetch(path, opts);
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText);
  return r.json();
}

async function upload(file) {
  const fd = new FormData();
  fd.append("file", file);
  $("scan-status").textContent = "Uploading…";
  try {
    showScan(await api("/api/scans", { method: "POST", body: fd }));
    loadHistory();
  } catch (e) { alert(e.message); }
}

async function refresh() {
  if (!current) return;
  showScan(await api(`/api/scans/${current.id}`));
}

function busy(scan) {
  return ["queued", "detecting"].includes(scan.status) ||
    scan.objects.some((o) => ["queued", "generating", "cleaning"].includes(o.status) ||
                             ["queued", "rigging"].includes(o.rig_status));
}

// ---------- scan view ----------
function showScan(scan) {
  const changedScan = !current || current.id !== scan.id;
  const prev = current;
  current = scan;
  $("empty").hidden = true;
  $("scan").hidden = false;
  if (changedScan) { $("photo").src = scan.photo_url; selected = null; $("viewer-panel").hidden = true; }

  const s = { queued: "Waiting…", detecting: "Finding objects…", failed: `Failed: ${scan.error}`,
              ready: `${scan.objects.length} object(s) found. Pick one to turn into 3D.` }[scan.status];
  $("scan-status").textContent = s;
  drawBoxes(scan);
  drawObjects(scan);

  // Auto-open a model the moment it finishes.
  for (const o of scan.objects) {
    const before = prev && prev.id === scan.id && prev.objects[o.id];
    if (o.status === "done" && before && before.status !== "done") openModel(o);
    if (o.rig_status === "done" && before && before.rig_status !== "done") openModel(o);
  }

  clearTimeout(pollTimer);
  if (busy(scan)) pollTimer = setTimeout(refresh, 1500);
  document.querySelectorAll("#history li").forEach((li) => li.classList.toggle("active", li.dataset.id === scan.id));
}

function drawBoxes(scan) {
  const img = $("photo"), wrap = $("boxes");
  const draw = () => {
    wrap.innerHTML = "";
    const k = img.clientWidth / img.naturalWidth;
    if (!k || scan.objects.length < 2) return;   // a single box around everything is noise
    for (const o of scan.objects) {
      const [x0, y0, x1, y1] = o.bbox;
      const b = document.createElement("div");
      b.className = "box";
      Object.assign(b.style, { left: `${x0 * k}px`, top: `${y0 * k}px`, width: `${(x1 - x0) * k}px`, height: `${(y1 - y0) * k}px` });
      b.innerHTML = `<span>${o.id + 1}. ${o.label}</span>`;
      wrap.appendChild(b);
    }
  };
  img.complete ? draw() : (img.onload = draw);
  window.onresize = draw;
}

const STATUS = { detected: "Not generated", queued: "Queued…", generating: "Generating 3D…",
                 cleaning: "Cleaning in Blender…", done: "Ready", failed: "Failed" };

function drawObjects(scan) {
  const box = $("objects");
  box.innerHTML = "";
  for (const o of scan.objects) {
    const el = document.createElement("div");
    el.className = "obj" + (o.id === selected ? " selected" : "");
    const working = ["queued", "generating", "cleaning"].includes(o.status);
    const pct = o.score < 1 ? `${Math.round(o.score * 100)}%` : "";
    el.innerHTML = `
      <img src="${o.cutout_url}" alt="${o.label}">
      <div class="row"><strong>${o.id + 1}. ${o.label}</strong><span class="muted small">${pct}</span></div>
      <div class="status ${o.status}">${STATUS[o.status]}${o.seconds ? ` in ${o.seconds}s` : ""}</div>
      ${o.error ? `<div class="error">${escapeHtml(o.error)}</div>` : ""}
      <div class="row"></div>`;
    const row = el.lastElementChild;
    const rigging = ["queued", "rigging"].includes(o.rig_status);
    if (o.status === "done") {
      row.append(button("View", () => openModel(o)), button("Redo", () => generate(o), true, rigging));
      if (cfg.rigging) el.appendChild(rigRow(o, rigging));
    } else {
      row.append(button(o.status === "failed" ? "Retry" : "Generate 3D", () => generate(o), false, working));
    }
    box.appendChild(el);
  }
}

function rigRow(o, rigging) {
  const wrap = document.createElement("div");
  const r = document.createElement("div");
  r.className = "rig";
  const sel = document.createElement("select");
  sel.title = "Skeleton type";
  for (const t of cfg.rig_types) sel.add(new Option(RIG_LABEL[t] || t, t));
  sel.value = o.rig_type || o.suggested_rig || "humanoid";
  sel.disabled = rigging;
  const label = o.rig_status === "done" ? "Re-rig" : "Rig";
  r.append(sel, button(label, () => rig(o, sel.value), o.rig_status === "done", rigging));
  wrap.appendChild(r);
  if (o.rig_status) {
    const st = document.createElement("div");
    st.className = "status " + (o.rig_status === "done" ? "done" : o.rig_status === "failed" ? "failed" : "");
    st.textContent = RIG_STATUS[o.rig_status] + (o.rig_info ? ` · ${o.rig_info.animations.length} animations` : "");
    wrap.appendChild(st);
  }
  if (o.rig_error) {
    const er = document.createElement("div");
    er.className = "error";
    er.textContent = o.rig_error;
    wrap.appendChild(er);
  }
  if (!o.rig_status && !o.suggested_rig) {
    const hint = document.createElement("div");
    hint.className = "muted small";
    hint.textContent = "Rigging is for people and four-legged animals.";
    wrap.appendChild(hint);
  }
  return wrap;
}

async function rig(o, type) {
  try {
    showScan(await api(`/api/scans/${current.id}/objects/${o.id}/rig`, {
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ rig_type: type }) }));
  } catch (e) { alert(e.message); }
}

function button(label, onClick, secondary = false, disabled = false) {
  const b = document.createElement("button");
  b.textContent = label;
  b.disabled = disabled;
  if (secondary) b.className = "secondary";
  b.onclick = onClick;
  return b;
}

const escapeHtml = (s) => s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function generate(o) {
  showScan(await api(`/api/scans/${current.id}/objects/${o.id}/generate`, { method: "POST" }));
}

// ---------- history ----------
async function loadHistory() {
  const scans = await api("/api/scans");
  $("history").innerHTML = "";
  for (const s of scans) {
    const li = document.createElement("li");
    li.dataset.id = s.id;
    const done = s.objects.filter((o) => o.status === "done").length;
    li.innerHTML = `<img src="${s.photo_url}" alt="" onerror="this.style.visibility='hidden'">
      <div><div class="small">${new Date(s.created * 1000).toLocaleString()}</div>
      <div class="muted small">${s.objects.length} objects · ${done} models</div></div>`;
    li.onclick = () => showScan(s);
    $("history").appendChild(li);
  }
}

// ---------- 3D viewer ----------

const viewer = { renderer: null, scene: null, camera: null, controls: null, model: null,
                 mixer: null, clips: [], action: null, skeleton: null, clock: new THREE.Clock() };

function initViewer() {
  const el = $("viewer");
  const renderer = new THREE.WebGLRenderer({ antialias: true });
  renderer.setPixelRatio(devicePixelRatio);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  el.appendChild(renderer.domElement);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x2a2a28);
  scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
  const sun = new THREE.DirectionalLight(0xffffff, 1.2);
  sun.position.set(2, 4, 3);
  scene.add(sun, new THREE.GridHelper(4, 20, 0x555555, 0x3a3a38));
  const camera = new THREE.PerspectiveCamera(40, 4 / 3, 0.01, 100);
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  Object.assign(viewer, { renderer, scene, camera, controls });

  const resize = () => {
    const w = el.clientWidth, h = el.clientHeight;
    renderer.setSize(w, h, false);
    renderer.domElement.style.width = "100%";
    renderer.domElement.style.height = "100%";
    camera.aspect = w / h; camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(el);
  renderer.setAnimationLoop(() => {
    viewer.mixer?.update(viewer.clock.getDelta());
    if (viewer.model && $("spin").checked) viewer.model.rotation.y += 0.006;
    controls.update();
    renderer.render(scene, camera);
  });
  $("wire").onchange = () => setWire($("wire").checked);
  $("bones").onchange = () => viewer.skeleton && (viewer.skeleton.visible = $("bones").checked);
}

function setWire(on) {
  viewer.model?.traverse((n) => { if (n.isMesh) [].concat(n.material).forEach((m) => (m.wireframe = on)); });
}

function playClip(name) {
  viewer.action?.stop();
  const clip = viewer.clips.find((c) => c.name === name);
  viewer.action = clip ? viewer.mixer.clipAction(clip).play() : null;
  if (!clip) viewer.mixer?.stopAllAction();
  document.querySelectorAll("#clips button").forEach((b) => b.classList.toggle("on", b.textContent === (name || "Rest pose")));
}

function link(label, href) {
  const a = document.createElement("a");
  a.className = "button"; a.textContent = label; a.href = href; a.download = "";
  return a;
}

function openModel(o) {
  selected = o.id;
  drawObjects(current);
  const rigged = o.rig_status === "done";
  const url = rigged ? o.rigged_glb_url : o.glb_url;
  $("viewer-panel").hidden = false;
  $("viewer-title").textContent = `${o.id + 1}. ${o.label}` + (rigged ? " · rigged" : "");
  const dl = $("downloads");
  dl.innerHTML = "";
  dl.append(link("Model .glb", o.glb_url));
  if (rigged) dl.append(link("Rigged + animated .glb", o.rigged_glb_url), link("Rigged + animated .fbx", o.rigged_fbx_url));
  if (!viewer.renderer) initViewer();
  new GLTFLoader().load(`${url}?t=${o.seconds}-${o.rig_info?.seconds}`, (gltf) => {
    if (viewer.model) viewer.scene.remove(viewer.model);
    viewer.mixer?.stopAllAction();
    const model = gltf.scene;
    model.traverse((n) => {
      if (n.isMesh) [].concat(n.material).forEach((m) => (m.side = THREE.DoubleSide));
      if (n.isSkinnedMesh) n.frustumCulled = false;   // animated bounds differ from rest bounds
    });
    // Fit to ~1 unit tall, standing on the grid.
    const box = new THREE.Box3().setFromObject(model);
    const size = box.getSize(new THREE.Vector3());
    const k = 1 / Math.max(size.x, size.y, size.z);
    model.scale.setScalar(k);
    const c = box.getCenter(new THREE.Vector3()).multiplyScalar(k);
    model.position.set(-c.x, -box.min.y * k, -c.z);
    const pivot = new THREE.Group();
    pivot.add(model);
    viewer.scene.add(pivot);
    viewer.model = pivot;
    setWire($("wire").checked);

    viewer.clips = gltf.animations;
    viewer.mixer = new THREE.AnimationMixer(model);
    viewer.skeleton = null;
    if (rigged) {
      viewer.skeleton = new THREE.SkeletonHelper(model);
      viewer.skeleton.visible = $("bones").checked;
      pivot.add(viewer.skeleton);   // helper uses world matrices; parenting keeps it in the scene graph
    }
    $("bones-toggle").hidden = !rigged;
    $("anim-bar").hidden = !gltf.animations.length;
    const clips = $("clips");
    clips.innerHTML = "";
    for (const name of [null, ...gltf.animations.map((a) => a.name)])
      clips.append(button(name || "Rest pose", () => playClip(name), true));
    $("rig-info").textContent = o.rig_info
      ? `${o.rig_info.bones} bones · joints from ${o.rig_info.method} · ${o.rig_info.weights} weights` : "";
    playClip(gltf.animations.find((a) => a.name === "Walk") ? "Walk" : null);

    viewer.camera.position.set(1.2, 0.9, 1.6);
    viewer.controls.target.set(0, size.y * k / 2, 0);
  }, undefined, (e) => alert("Could not load model: " + e.message));
}

// ---------- wiring ----------
$("file").onchange = (e) => e.target.files[0] && upload(e.target.files[0]);
const drop = $("drop");
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); e.dataTransfer.files[0] && upload(e.dataTransfer.files[0]); };

api("/api/config").then((c) => {
  cfg = c;
  if (current) drawObjects(current);
  $("engine").textContent = `detector: ${c.segmenter} · 3D model: ${c.generator}${c.blender_cleanup ? " · Blender cleanup on" : ""}${c.rigging ? " · rigging on" : ""}`;
});
loadHistory();
window.snap3dViewer = viewer;   // handy for debugging from the browser console
