const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

const state = {
  meta: null,
  pair: null,
  method: null,
  view: "wipe",
  reference: null,
  busy: false,
  lastRun: null,
  allRows: null,
};

const GROUP_COLOR = {
  tone: "#ff3d9a",
  deconvolve: "#2be0ff",
  sharpen: "#ffc24b",
  smooth: "#b8ff4d",
  combined: "#9b8cff",
};

// Full-width of the MSE bar (0 at 1200 and up). A display scale only.
const MSE_BAR_SCALE = 1200;

/* ------------------------------------------------------------------ utils */
function fmt(v, d = 2) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return Number(v).toFixed(d);
}
function signed(v, d = 2, unit = "") {
  if (v === null || v === undefined) return "—";
  const s = v >= 0 ? "+" : "−";
  return s + Math.abs(v).toFixed(d) + unit;
}
function toast(msg) {
  const t = $("#toast");
  t.textContent = msg;
  t.classList.add("on");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => t.classList.remove("on"), 1900);
}
function status(text, busy) {
  const c = $("#statusChip");
  c.querySelector("span").textContent = text;
  c.classList.toggle("busy", !!busy);
}
function countTo(el, target, decimals) {
  const from = parseFloat(el.dataset.v || "0");
  const t0 = performance.now();
  const dur = 520;
  function step(t) {
    const k = Math.max(0, Math.min(1, (t - t0) / dur));
    const e = 1 - Math.pow(1 - k, 3);
    const v = from + (target - from) * e;
    el.textContent = fmt(v, decimals);
    if (k < 1) requestAnimationFrame(step);
    else { el.dataset.v = String(target); }
  }
  if (!Number.isFinite(target)) { el.textContent = "—"; return; }
  requestAnimationFrame(step);
}

/* ------------------------------------------------------------------- init */
async function init() {
  const res = await fetch("/api/meta");
  state.meta = await res.json();
  buildPairs();
  buildMethods();
  buildLadder();
  buildNumbers();
  const first = state.meta.pairs.find(p => p.name === "grab1227.jpg") || state.meta.pairs[0];
  await loadPair(first.id);
  await runMethod("clahe", true);
  if (location.hash === "#numbers") $("#numbers").classList.add("on");
  if (state.meta.dataset.available) {
    toast("LPBlur dataset found — " + state.meta.dataset.pairs.length + "+ pairs available");
  }
}

function buildPairs() {
  const sel = $("#pairSelect");
  sel.innerHTML = "";
  const groups = {};
  state.meta.pairs.forEach(p => {
    (groups[p.condition || "plate"] = groups[p.condition || "plate"] || []).push(p);
  });
  Object.keys(groups).forEach(g => {
    const og = document.createElement("optgroup");
    og.label = g.toUpperCase();
    groups[g].forEach(p => {
      const o = document.createElement("option");
      o.value = p.id;
      o.textContent = p.name;
      og.appendChild(o);
    });
    sel.appendChild(og);
  });
  if (state.meta.dataset.available) {
    const og = document.createElement("optgroup");
    og.label = "LPBLUR DATASET";
    state.meta.dataset.pairs.forEach(n => {
      const o = document.createElement("option");
      o.value = "dataset:" + n;
      o.textContent = n;
      og.appendChild(o);
    });
    sel.appendChild(og);
  }
  if (state.hasUpload) {
    const og = document.createElement("optgroup");
    og.label = "YOUR OWN FILE";
    const o = document.createElement("option");
    o.value = "upload:plate";
    o.textContent = state.uploadName || "uploaded plate";
    og.appendChild(o);
    sel.appendChild(og);
  }
}

function buildMethods() {
  const list = $("#mlist");
  list.innerHTML = "";
  state.meta.methods.forEach((m, i) => {
    const el = document.createElement("div");
    el.className = "m";
    el.dataset.key = m.key;
    el.style.setProperty("--accent", GROUP_COLOR[m.group] || "#2be0ff");
    el.innerHTML =
      '<div class="idx">' + String(i + 1).padStart(2, "0") + "</div>" +
      '<div><div class="nm">' + (m.short || m.label) + '</div><div class="pm">' + m.params + "</div></div>" +
      '<div class="val">' +
      (m.evaluated ? signed(m.test_dpsnr) : "n/a") + "</div>";
    el.title = m.evaluated
      ? "Test split: PSNR " + fmt(m.test_psnr) + " dB, SSIM " + fmt(m.test_ssim, 4) +
        " — click to run on the loaded plate"
      : "Implemented and runnable, but the project has no test-split row for it " +
        "(adaptive PSF variant added after the evaluation) — click to run it on the loaded plate";
    el.onclick = () => runMethod(m.key);
    list.appendChild(el);
  });
}

/* ------------------------------------------------------------------- pair */
async function loadPair(id) {
  const p = state.meta.pairs.find(x => x.id === id) ||
    (id.startsWith("dataset:") ? { id, name: id.split(":")[1], condition: "dataset" } : { id, name: "uploaded plate", condition: "uploaded" });
  state.pair = p;
  $("#pairSelect").value = id;
  $("#pairName").textContent = p.name;
  const tag = $("#pairCond");
  tag.textContent = p.condition || "plate";
  tag.classList.toggle("normal", (p.condition || "").indexOf("normal") >= 0);
  state.reference = null;
}

/* -------------------------------------------------------------------- run */
async function runMethod(key, silent) {
  if (state.busy) return;
  const m = state.meta.methods.find(x => x.key === key);
  state.method = key;
  $$(".m").forEach(el => el.classList.toggle("on", el.dataset.key === key));
  highlightLadder();
  $("#lblAfter").textContent = m ? m.label : key;
  $("#lblParams").textContent = m ? m.params : "";
  $("#traceFoot").textContent = "running " + (m ? m.label : key) + " …";
  state.busy = true;
  status("processing", true);
  $("#scanline").classList.add("on");
  $("#frames").innerHTML = "";

  try {
    const r = await fetch("/api/run?pair=" + encodeURIComponent(state.pair.id) + "&method=" + encodeURIComponent(key));
    const data = await r.json();
    if (data.error) throw new Error(data.error);
    state.lastRun = data;
    $("#imgBefore").src = data.before;
    if (data.reference) state.reference = data.reference;

    // frames appear one by one, exactly in pipeline order
    const frames = data.frames;
    for (let i = 0; i < frames.length; i++) {
      await new Promise(res => setTimeout(res, i === 0 ? 120 : 190));
      const f = frames[i];
      addFrame(f, i === frames.length - 1, i);
      $("#imgAfter").src = f.img;
    }
    $("#imgAfter").src = data.after;
    setAspect(data.after);
    const els = $$("#frames .fr");
    els.forEach((el, i) => el.classList.toggle("on", i === frames.length - 2));
    showMetrics(data);
    $("#traceFoot").textContent = data.label + " · " + fmt(data.runtime_ms, 1) + "\u00a0ms";
    $("#traceFoot").title = data.params;
  } catch (err) {
    toast("Could not run: " + err.message);
    $("#traceFoot").textContent = "error";
  } finally {
    state.busy = false;
    status("ready", false);
    $("#scanline").classList.remove("on");
  }
}

function addFrame(f, last, i) {
  const box = $("#frames");
  $$(".fr").forEach(el => el.classList.remove("on"));
  const el = document.createElement("div");
  el.className = "fr on";
  el.innerHTML = '<img src="' + f.img + '" alt=""><span>' + f.label + "</span>";
  el.title = f.note;
  box.appendChild(el);
  el.scrollIntoView({ block: "nearest", inline: "end", behavior: "smooth" });
}

function setAspect(src) {
  const img = new Image();
  img.onload = () => {
    if (!img.naturalWidth || !img.naturalHeight) return;
    const plate = $("#plate");
    plate.style.aspectRatio = img.naturalWidth + " / " + img.naturalHeight;
    const stage = document.querySelector(".stagecol");
    const availW = stage.clientWidth - 6;
    const availH = stage.clientHeight - 128;  // caption + histogram + gaps
    const aspect = img.naturalWidth / img.naturalHeight;
    const byHeight = Math.max(220, availH * aspect);
    const w = Math.min(availW, img.naturalWidth * 2, byHeight);
    plate.style.width = w + "px";
    $("#histcard").style.width = w + "px";
    const scale = w / img.naturalWidth;
    plate.classList.toggle("px2", scale >= 1.98 && scale <= 2.02);
    $("#capSize").textContent = img.naturalWidth + " × " + img.naturalHeight + " px";
    $("#capScale").textContent = (scale >= 1.98 && scale <= 2.02 ? "2× pixel view" : fmt(scale, 1) + "× display");
  };
  img.src = src;
}

function showMetrics(data) {
  const m = data.metrics || {};
  const b = data.input_metrics || {};
  const noRef = data.no_reference;

  if (noRef) {
    setMetric("#mPsnr", null, null, "no reference loaded");
    setMetric("#mSsim", null, null, "no reference loaded");
    setMetric("#mMse", null, null, "no reference loaded");
  } else {
    setMetric("#mPsnr", m.psnr, m.psnr - b.psnr, "", " dB", 2);
    setMetric("#mSsim", m.ssim, m.ssim - b.ssim, "", "", 4);
    setMetric("#mMse", m.mse, m.mse - b.mse, "", "", 1, true);
  }

  const edge = $("#mEdge");
  edge.querySelector(".value").textContent = fmt(m.grad);
  edge.querySelector(".delta").textContent = "input " + fmt(b.grad);

  const time = $("#mTime");
  time.querySelector(".value").textContent = fmt(data.runtime_ms, 1) + " ms";

  const badges = $("#badges");
  badges.innerHTML = "";
  if (!noRef) {
    badges.appendChild(badge("PSNR", fmt(m.psnr) + " dB", ""));
    badges.appendChild(badge("SSIM", fmt(m.ssim, 4), ""));
    badges.appendChild(badge("MSE", fmt(m.mse, 1), ""));
    badges.appendChild(badge("edge", fmt(m.grad), ""));
  } else {
    badges.appendChild(badge("edge", fmt(m.grad), ""));
    badges.appendChild(badge("sharpness", fmt(m.lapvar, 0), ""));
  }
  renderHist(data.hist);
  markCardDeltas();
}

function renderHist(hist) {
  if (!hist) return;
  const W = 300, H = 62;
  const pts = (arr) => {
    const n = arr.length;
    let d = "";
    for (let i = 0; i < n; i++) {
      const x = (i / (n - 1)) * W;
      const y = H - 2 - Math.pow(arr[i], 0.7) * (H - 6);
      d += (i ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1);
    }
    return d;
  };
  const fill = pts(hist.input) + "L" + W + " " + H + "L0 " + H + "Z";
  let svg = '<svg viewBox="0 0 ' + W + " " + H + '" preserveAspectRatio="none">';
  svg += '<path d="' + fill + '" fill="rgba(121,133,154,.16)"/>';
  svg += '<path d="' + pts(hist.input) + '" fill="none" stroke="#79859a" stroke-width="1.2" stroke-opacity=".85"/>';
  svg += '<path d="' + pts(hist.result) + '" fill="none" stroke="#2be0ff" stroke-width="1.5"/>';
  svg += '<line x1="0" y1="' + (H - 2) + '" x2="' + W + '" y2="' + (H - 2) + '" stroke="rgba(126,150,180,.2)"/>';
  svg += "</svg>";
  $("#histo").innerHTML = svg;
}

function badge(label, value, cls) {
  const d = document.createElement("div");
  d.className = "badge " + cls;
  d.innerHTML = "<span>" + label + "</span><b>" + value + "</b>";
  return d;
}

function setMetric(sel, value, delta, deltaLabel, unit, decimals, lowerBetter) {
  const card = $(sel);
  const v = card.querySelector(".value");
  const d = card.querySelector(".delta");
  const bar = card.querySelector(".track i");
  if (value === null || value === undefined) {
    v.textContent = "—"; v.dataset.v = "0";
    d.textContent = deltaLabel || "—"; d.className = "delta mono";
    bar.style.width = "0%";
    return;
  }
  countTo(v, value, decimals === undefined ? 2 : decimals);
  if (delta !== null && delta !== undefined && Number.isFinite(delta)) {
    const good = lowerBetter ? delta < 0 : delta > 0;
    d.textContent = signed(delta, decimals === undefined ? 2 : decimals, unit || "") + " " + (deltaLabel || "");
    d.className = "delta mono " + (Math.abs(delta) < 1e-9 ? "" : (good ? "pos" : "neg"));
  } else {
    d.textContent = deltaLabel || "";
    d.className = "delta mono";
  }
  let pct = 0;
  if (sel === "#mPsnr") pct = ((value - 15) / 15) * 100;
  else if (sel === "#mSsim") pct = value * 100;
  else pct = Math.max(0, 100 - (value / MSE_BAR_SCALE) * 100);  // MSE bar scale, not a sample size
  bar.style.width = Math.max(2, Math.min(100, pct)) + "%";
}

/* --------------------------------------------------------------- run all */
async function runAll() {
  if (state.busy) return;
  const btn = $("#runAll");
  btn.disabled = true;
  btn.textContent = "running…";
  status("sweeping 14", true);
  $("#scanline").classList.add("on");
  try {
    const r = await fetch("/api/runall?pair=" + encodeURIComponent(state.pair.id));
    const data = await r.json();
    if (data.error) throw new Error(data.error);
    state.allRows = data;
    markCardDeltas();
    openGallery(data);
  } catch (err) {
    toast("Sweep failed: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Run all 14";
    status("ready", false);
    $("#scanline").classList.remove("on");
  }
}

function markCardDeltas() {
  if (!state.allRows || !state.allRows.has_reference) return;
  const base = state.allRows.input;
  $("#deltaHdr").textContent = "ΔPSNR plate";
  state.allRows.rows.forEach(row => {
    const el = $('.m[data-key="' + row.key + '"]');
    if (!el) return;
    const val = el.querySelector(".val");
    const d = row.psnr - base.psnr;
    val.textContent = signed(d);
    val.className = "val " + (d > 0 ? "pos" : d < 0 ? "neg" : "");
    el.title = "This plate: PSNR " + fmt(row.psnr) + " dB (" + signed(d) + "), SSIM " +
      fmt(row.ssim, 4) + ", " + fmt(row.runtime_ms, 1) + " ms";
  });
}

/* ---------------------------------------------------------------- gallery */
function openGallery(data) {
  $("#galName").textContent = data.pair.name;
  const grid = $("#galgrid");
  grid.innerHTML = "";
  const base = data.input;
  const tiles = [];
  tiles.push({ label: "Blurred input", img: data.input_thumb, abs: base ? fmt(base.psnr) + " dB" : "", note: "" });
  if (data.has_reference) tiles.push({ label: "Sharp reference", img: data.reference_thumb, note: "ground truth" });
  data.rows.forEach(r => {
    tiles.push({
      label: r.label, img: r.thumb, group: r.group,
      abs: data.has_reference ? fmt(r.psnr) + " dB" : "",
      note: data.has_reference ? signed(r.psnr - base.psnr) : "",
      cls: data.has_reference ? (r.psnr - base.psnr > 0 ? "pos" : "neg") : "",
    });
  });
  tiles.forEach(t => {
    const el = document.createElement("div");
    el.className = "gal";
    const dot = t.group ? '<i style="background:' + (GROUP_COLOR[t.group] || "#79859a") + '"></i>' : "";
    el.innerHTML = '<img src="' + t.img + '" alt=""><div class="cap"><b>' + dot + t.label +
      '</b><span><span class="abs">' + (t.abs || "") + '</span><span class="' + (t.cls || "") + '">' +
      (t.note || "") + "</span></span></div>";
    grid.appendChild(el);
  });
  const withRef = data.has_reference ? data.rows : [];
  if (withRef.length) {
    const best = withRef.reduce((a, b) => (a.psnr > b.psnr ? a : b));
    const over = withRef.filter(r => r.psnr > data.input.psnr).length;
    $("#galSub").textContent = "14 operators · input " + fmt(data.input.psnr) + " dB · best "
      + best.label + " " + fmt(best.psnr) + " dB · " + (over ? over + " beat the input" : "none beats the input on PSNR");
  } else {
    $("#galSub").textContent = "14 operators · no sharp reference loaded, so full-reference metrics are hidden";
  }
  $("#gallery").classList.add("on");
}

/* ----------------------------------------------------------------- ladder */
function buildLadder() {
  const rows = state.meta.methods.filter(m => m.test_dpsnr !== null);
  const box = $("#ladder");
  box.innerHTML = "";
  const maxAbs = Math.max(...rows.map(r => Math.abs(r.test_dpsnr)), 1);
  rows.forEach(r => {
    const el = document.createElement("div");
    el.className = "lrow";
    el.dataset.key = r.key;
    const d = r.test_dpsnr;
    const pct = Math.max(1.2, Math.sqrt(Math.abs(d) / maxAbs) * 100);
    const col = d > 0.005 ? "#4dffb8" : d < -0.005 ? "#ff6b8b" : "#8b97ab";
    const bar = '<i style="right:0;width:' + pct + "%;background:" + col + ';opacity:.8"></i>' +
      '<b style="position:absolute;right:0;top:-1px;bottom:-1px;width:1px;background:rgba(255,255,255,.35)"></b>';
    el.innerHTML = '<div class="ln">' + (r.short || r.label) + '</div><div class="lb">' + bar +
      '</div><div class="lv">' + signed(d) + "</div>";
    el.title = r.label + " — PSNR " + fmt(r.test_psnr) + " dB, SSIM " + fmt(r.test_ssim, 4) +
      ", edge energy " + fmt(r.test_grad) + " (" + state.meta.protocol.test + " test pairs)";
    el.onclick = () => runMethod(r.key);
    box.appendChild(el);
  });
  const evaluated = state.meta.methods.filter(m => m.evaluated).length;
  $("#chartNote").textContent = state.meta.protocol.test + " pairs · " + evaluated + " of " +
    state.meta.methods.length;
  highlightLadder();
}

/* --------------------------------------------------------------- numbers */
// The project's own results table (results/summary.csv) and the tuned
// parameters behind it, so the slider and the numbers sit side by side.
function buildNumbers() {
  const meta = state.meta;
  const rows = meta.methods.slice().sort((a, b) =>
    (b.evaluated ? b.test_dpsnr : -1e9) - (a.evaluated ? a.test_dpsnr : -1e9));
  const p = meta.protocol;
  const box = $("#restable");
  const head = '<div class="rrow head"><span class="nm">Operator</span><span>Tuned parameters</span>' +
    '<span class="r">PSNR dB</span><span class="r">SSIM</span><span class="r">MSE</span>' +
    '<span class="r">Edge</span><span class="r">ΔPSNR</span><span class="r">Wins</span>' +
    '<span class="r">ms/img</span></div>';
  const base = meta.baseline;
  let html = head + '<div class="rrow base"><span class="nm">Blurred input</span>' +
    '<span class="pm">no operator</span>' +
    '<span class="r">' + fmt(base.psnr) + '</span>' +
    '<span class="r">' + fmt(base.ssim, 4) + '</span>' +
    '<span class="r">' + fmt(base.mse, 1) + '</span>' +
    '<span class="r">' + fmt(base.grad) + '</span>' +
    '<span class="r mut">—</span><span class="r mut">—</span>' +
    '<span class="r mut">0</span></div>';
  rows.forEach(m => {
    if (!m.evaluated) {
      html += '<div class="rrow na"><span class="nm">' + m.label + '</span>' +
        '<span class="pm">' + m.params + '</span>' +
        '<span class="wide mut">implemented, no test-split row</span></div>';
      return;
    }
    const d = m.test_dpsnr;
    const cls = d > 0.005 ? "pos" : d < -0.005 ? "neg" : "mut";
    html += '<div class="rrow"><span class="nm">' + m.label + '</span>' +
      '<span class="pm">' + m.params + '</span>' +
      '<span class="r">' + fmt(m.test_psnr) + '</span>' +
      '<span class="r">' + fmt(m.test_ssim, 4) + '</span>' +
      '<span class="r">' + fmt(m.test_mse, 1) + '</span>' +
      '<span class="r">' + fmt(m.test_grad) + '</span>' +
      '<span class="r ' + cls + '">' + signed(d) + '</span>' +
      '<span class="r">' + m.test_wins + '/' + m.test_n + '</span>' +
      '<span class="r mut">' + fmt(m.test_ms, 1) + '</span></div>';
  });
  box.innerHTML = html;
  $("#resSub").textContent = p.drawn.toLocaleString() + " pairs drawn (seed " + p.seed + ") from the " +
    p.release_pairs.toLocaleString() + " in the release · " + p.tuning + " for tuning · " +
    p.test + " held out for testing · means over the test split, from the project's summary.csv";
  $("#resParams").textContent = paramsText(meta.params);
}

// results/params.json, one line per operator: the exact values the pipeline runs.
function paramsText(params) {
  return Object.keys(params).map(key => {
    const fields = Object.keys(params[key]);
    const body = fields.length
      ? fields.map(f => {
          const v = params[key][f];
          return f + " " + (Array.isArray(v) ? v.join("/") : v);
        }).join("  ·  ")
      : "no parameters";
    return key + "\n    " + body;
  }).join("\n");
}

function openNumbers(open) {
  const el = $("#numbers");
  el.classList.toggle("on", open);
  if (!history.replaceState) return;
  history.replaceState(null, "", open ? "#numbers" : location.pathname);
}

function highlightLadder() {
  $$(".lrow").forEach(el => el.classList.toggle("on", el.dataset.key === state.method));
}

/* ------------------------------------------------------------------ view */
function setView(v) {
  state.view = v;
  $$(".segmented button").forEach(b => b.classList.toggle("on", b.dataset.view === v));
  const layer = $("#afterLayer");
  const after = $("#imgAfter");
  const before = $("#imgBefore");
  document.querySelector(".tagline.left").style.visibility = "visible";
  $("#badges").style.visibility = "visible";
  if (v === "wipe") {
    layer.style.clipPath = "inset(0 0 0 " + $("#wipe").value + "%)";
    after.style.cssText = "";
    before.style.cssText = "";
    if (state.lastRun) $("#imgAfter").src = state.lastRun.after;
    $("#handle").style.display = "block";
  } else if (v === "side") {
    layer.style.clipPath = "none";
    $("#handle").style.display = "none";
    after.style.cssText = "";
    before.style.cssText = "";
    const fr = state.lastRun && state.lastRun.frames[state.lastRun.frames.length - 1];
    document.querySelector(".tagline.left").style.visibility = "hidden";
    $("#badges").style.visibility = "hidden";
    if (fr) { $("#imgAfter").src = fr.img; $("#lblAfter").textContent = "Δ added ×3"; $("#lblParams").textContent = "result minus input"; }
  } else {
    layer.style.clipPath = "none";
    $("#handle").style.display = "none";
    after.style.cssText = "";
    before.style.cssText = "";
    $("#badges").style.visibility = "visible";
    if (state.reference) {
      $("#imgAfter").src = state.reference;
      $("#lblAfter").textContent = "Sharp reference";
      $("#lblParams").textContent = "ground truth";
      if (state.lastRun && state.lastRun.input_metrics) {
        const b = state.lastRun.input_metrics;
        $("#badges").innerHTML = "";
        $("#badges").appendChild(badge("input vs ref", fmt(b.psnr) + " dB", ""));
        $("#badges").appendChild(badge("SSIM", fmt(b.ssim, 4), ""));
        $("#badges").appendChild(badge("MSE", fmt(b.mse, 1), ""));
      }
    }
    else if (state.lastRun) { $("#imgAfter").src = state.lastRun.after; }
  }
}

/* ----------------------------------------------------------------- events */
function wire() {
  $("#pairSelect").onchange = async (e) => {
    await loadPair(e.target.value);
    await runMethod(state.method || "clahe");
  };
  $("#wipe").oninput = (e) => {
    const v = e.target.value;
    $("#wipeVal").textContent = v + "%";
    $("#afterLayer").style.clipPath = "inset(0 0 0 " + v + "%)";
    $("#handle").style.left = v + "%";
  };
  $$(".segmented button").forEach(b => b.onclick = () => setView(b.dataset.view));
  $("#runAll").onclick = runAll;
  $("#closeGallery").onclick = () => $("#gallery").classList.remove("on");
  $("#numbersBtn").onclick = () => openNumbers(true);
  $("#closeNumbers").onclick = () => openNumbers(false);
  $("#randomBtn").onclick = async () => {
    const pool = state.meta.dataset.available
      ? state.meta.dataset.pairs.map(n => "dataset:" + n)
      : state.meta.pairs.map(p => p.id);
    const id = pool[Math.floor(Math.random() * pool.length)];
    await loadPair(id);
    await runMethod(state.method || "clahe");
  };
  $("#uploadBtn").onclick = () => $("#fileInput").click();
  $("#fileInput").onchange = (e) => upload(e.target.files[0]);

  const wrap = $("#platewrap");
  ["dragenter", "dragover"].forEach(ev => wrap.addEventListener(ev, e => {
    e.preventDefault(); wrap.classList.add("drag");
  }));
  ["dragleave", "drop"].forEach(ev => wrap.addEventListener(ev, e => {
    e.preventDefault(); wrap.classList.remove("drag");
  }));
  wrap.addEventListener("drop", e => {
    const f = e.dataTransfer.files[0];
    if (f) upload(f);
  });

  // drag the wipe
  const plate = $("#plate");
  let dragging = false;
  const move = (e) => {
    if (!dragging) return;
    const r = plate.getBoundingClientRect();
    const x = Math.max(0, Math.min(1, ((e.touches ? e.touches[0].clientX : e.clientX) - r.left) / r.width));
    const v = Math.round(x * 100);
    $("#wipe").value = v;
    $("#wipeVal").textContent = v + "%";
    $("#afterLayer").style.clipPath = "inset(0 0 0 " + v + "%)";
    $("#handle").style.left = v + "%";
  };
  plate.addEventListener("mousedown", (e) => { dragging = true; move(e); });
  window.addEventListener("mousemove", move);
  window.addEventListener("mouseup", () => { dragging = false; });

  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    const keys = state.meta.methods.map(m => m.key);
    const i = keys.indexOf(state.method);
    if (e.key === "ArrowDown") { e.preventDefault(); runMethod(keys[Math.min(keys.length - 1, i + 1)]); }
    if (e.key === "ArrowUp") { e.preventDefault(); runMethod(keys[Math.max(0, i - 1)]); }
    if (e.key === "r" || e.key === "R") $("#randomBtn").click();
    if (e.key === "g" || e.key === "G") { if (state.allRows) openGallery(state.allRows); else runAll(); }
    if (e.key === "n" || e.key === "N") openNumbers(true);
    if (e.key === "Escape") { $("#gallery").classList.remove("on"); openNumbers(false); }
  });
}

async function upload(file) {
  if (!file) return;
  status("uploading", true);
  try {
    const buf = await file.arrayBuffer();
    const r = await fetch("/api/upload?role=blur&name=" + encodeURIComponent(file.name), {
      method: "POST", body: buf,
    });
    const j = await r.json();
    if (j.error) throw new Error(j.error);
    state.hasUpload = true;
    state.uploadName = file.name;
    buildPairs();
    await loadPair("upload:plate");
    state.reference = null;
    await runMethod(state.method || "clahe");
    toast("Loaded " + file.name + " — no sharp reference, so PSNR/SSIM are hidden");
  } catch (err) {
    toast("Upload failed: " + err.message);
  } finally {
    status("ready", false);
  }
}

wire();
init();
