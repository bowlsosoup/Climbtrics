"use strict";
const $ = id => document.getElementById(id);
const S = {sessions: [], id: "", sensorLog: "", meta: null, frame: null, index: 0, selected: "left_wrist", chunks: new Map(), generation: 0, playing: false, time: 0, speed: 1, window: 10, busy: false};
const placementNames = {left_forearm: "Left arm", right_forearm: "Right arm", left_calf: "Left leg", right_calf: "Right leg", waist: "Waist"};
const emgSegments = {"left_elbow:left_wrist": "left_forearm", "right_elbow:right_wrist": "right_forearm", "left_knee:left_ankle": "left_calf", "right_knee:right_ankle": "right_calf"};
const axisColors = ["#ff7b8b", "#68e3bd", "#70b5ff"];
function node(tag, text, cls) { const el = document.createElement(tag); if (text !== undefined) el.textContent = text; if (cls) el.className = cls; return el; }
function numeric(value) { return typeof value === "number" && Number.isFinite(value); }
function fmt(value, digits = 2) { return numeric(value) ? value.toFixed(digits) : "—"; }
function clock(value) { const t = Math.max(0, value || 0); return `${Math.floor(t / 60)}:${(t % 60).toFixed(3).padStart(6, "0")}`; }
function pretty(value) { return value.replaceAll("_", " "); }
function message(text, error = false) { $("message").hidden = !text; $("message").textContent = text || ""; $("message").classList.toggle("error", error); }
async function api(path, query = {}, options = {}) {
  const url = new URL(path, location.origin); for (const [key, value] of Object.entries(query)) if (value !== "") url.searchParams.set(key, value);
  const response = await fetch(url, options); const body = await response.json(); if (!response.ok) throw new Error(body.error || `Request failed (${response.status})`); return body;
}
function query() { return {id: S.id, sensor: S.sensorLog, review: "1"}; }
function recordingLabel(name) { const match = name.match(/(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})/); return match ? `${match[1]}-${match[2]}-${match[3]} · ${match[4]}:${match[5]}:${match[6]}` : name; }
function renderSessions() {
  const list = $("sessions"); list.replaceChildren(); const filter = $("filter").value.toLowerCase();
  for (const item of S.sessions.filter(item => item.name.toLowerCase().includes(filter))) {
    const button = node("button", undefined, "session-item" + (S.id === item.id ? " active" : ""));
    button.append(node("span", recordingLabel(item.name), "session-date"), node("span", `${item.reprocessed ? "Reprocessed · " : "Recorded · "}${(item.bytes / 1048576).toFixed(1)} MB`, "session-meta"));
    button.title = item.name; button.addEventListener("click", () => loadSession(item.id)); list.append(button);
  }
  if (!list.children.length) list.append(node("p", "No recordings found.", "muted"));
}
async function refresh() {
  try {
    const [sessions, logs, videos] = await Promise.all([api("/api/sessions"), api("/api/wearables"), api("/api/videos")]);
    const videoSelect = $("video-file"), selectedVideo = videoSelect.value; videoSelect.replaceChildren(new Option("No video · wireframe only", "")); for (const video of videos) videoSelect.add(new Option(video.name, video.id)); videoSelect.value = selectedVideo; S.sessions = sessions.filter(item => !item.id.startsWith("reprocessed/")); renderSessions();
    const select = $("wearable"); select.replaceChildren(new Option("Recorded sensor data only", ""));
    for (const log of logs) select.add(new Option(log.name, log.id)); select.value = S.sensorLog;
  } catch (error) { message(error.message, true); }
}
async function loadSession(id, keepTime = false) {
  pause(); $("review-video").pause(); $("review-video").removeAttribute("src"); $("review-results").hidden = true; S.reviewReady = false; const generation = ++S.generation; const oldTime = keepTime ? S.time : 0;
  S.id = id; S.meta = null; S.frame = null; S.chunks = new Map(); renderSessions();
  $("workspace").hidden = true; $("toggle-wireframe").hidden = true; $("empty").hidden = false;  $("download").classList.add("disabled"); message("Loading recording and synchronized signals…");
  try {
    while (true) {
      const status = await api("/api/prepare", {id});
      if (generation !== S.generation) return;
      if (status.status === "error") throw new Error(status.error);
      if (status.status === "complete") { id = status.session; S.id = id; break; }
      message(status.status === "recording" ? "Recording in progress. Review will be ready after recording finishes." : (status.stage || "Preparing your session automatically…"));
      await new Promise(resolve => setTimeout(resolve, 1500));
    }
    const meta = await api("/api/session", query()); if (generation !== S.generation) return;
    S.meta = meta; const report = await api("/api/review", {id}); if (generation !== S.generation) return; showReport(report); $("title").textContent = meta.name; $("subtitle").textContent = `${meta.frames.toLocaleString()} frames · ${clock(meta.duration)} · Synchronized wireframe and wearable signals`;
    $("width").value = meta.width; $("height").value = meta.height;
    $("duration").textContent = clock(meta.duration); $("timeline").max = Math.max(meta.duration, .001);
    $("state").textContent = meta.name.includes("reprocessed") ? "Reprocessed" : "Recorded";
    $("scale-note").textContent = meta.scale_source + " Green → yellow → red. Gray segments have no RMS data.";
    $("download").href = "/api/download?" + new URLSearchParams({id}); $("download").classList.remove("disabled"); 
    message(meta.warnings.join(" ")); $("empty").hidden = true; $("workspace").hidden = true; $("toggle-wireframe").hidden = false; $("toggle-wireframe").textContent = "Show wireframe & sensor data";
    await seek(Math.max(oldTime, meta.timeline[0][1])); const next = Math.floor(S.index / 240) * 240 + 240; if (next < meta.frames) chunk(next).catch(() => {});
  } catch (error) { if (generation === S.generation) message(error.message, true); }
}
async function chunk(index) {
  const start = Math.floor(index / 240) * 240, cache = S.chunks;
  if (!cache.has(start)) {
    const pending = api("/api/frames", {...query(), start, count: 240}).catch(error => { cache.delete(start); throw error; }); cache.set(start, pending);
    while (cache.size > 4) { const oldest = cache.keys().next().value; if (oldest === start) break; cache.delete(oldest); }
  }
  const frames = await cache.get(start); return frames[index - start];
}
function indexAt(t) { let lo = 0, hi = S.meta.timeline.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (S.meta.timeline[mid][1] <= t) lo = mid + 1; else hi = mid; } return Math.max(0, lo - 1); }
async function seek(t, fromPlayback = false, exactIndex = null) {
  if (!S.meta) return; if (!fromPlayback) pause(); S.time = Math.max(S.meta.timeline[0][1], Math.min(S.meta.duration, t)); const index = exactIndex === null ? indexAt(S.time) : Math.max(0, Math.min(S.meta.frames - 1, exactIndex)); S.index = index;
  $("timeline").value = S.time; $("time").textContent = clock(S.time); $("frame-number").value = S.meta.timeline[index][0];
  const generation = S.generation;
  try { const frame = await chunk(index); if (generation !== S.generation || index !== S.index) return; S.frame = frame; render();
    const nextChunk = (Math.floor(index / 240) + 1) * 240; if (index % 240 > 180 && nextChunk < S.meta.frames) chunk(nextChunk).catch(() => {});
  } catch (error) { if (generation === S.generation) { pause(); message(error.message, true); } }
}
function pause() { S.playEpoch = (S.playEpoch || 0) + 1; S.playing = false; $("play").textContent = "Play wireframe"; }
function toggle() {
  if (!S.meta || S.meta.duration <= 0 || S.busy) return;  if (S.playing) { pause(); return; }
  if (S.time >= S.meta.duration) { seek(0).then(toggle); return; }
  S.playing = true; const epoch = S.playEpoch = (S.playEpoch || 0) + 1; $("play").textContent = "Pause wireframe"; let previous = performance.now();
  function tick(now) {
    if (!S.playing || epoch !== S.playEpoch) return; let next = Math.min(S.meta.duration, S.time + (now - previous) / 1000 * S.speed); previous = now; const i = indexAt(next); if (i + 1 < S.meta.frames && S.meta.timeline[i + 1][1] - S.meta.timeline[i][1] > .25) next = S.meta.timeline[i + 1][1];
    if (indexAt(next) !== S.index) seek(next, true); else { S.time = next; $("timeline").value = next; $("time").textContent = clock(next); }
    if (next >= S.meta.duration) { pause(); return; } requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
}
function step(direction) { if (S.meta) { const index = Math.max(0, Math.min(S.meta.frames - 1, S.index + direction)); seek(S.meta.timeline[index][1], false, index); } }
function canvasContext(id) {
  const canvas = $(id), box = canvas.getBoundingClientRect(), dpr = window.devicePixelRatio || 1;
  const width = Math.max(1, box.width), height = Math.max(1, box.height);
  if (canvas.width !== Math.round(width * dpr) || canvas.height !== Math.round(height * dpr)) { canvas.width = Math.round(width * dpr); canvas.height = Math.round(height * dpr); }
  const ctx = canvas.getContext("2d"); ctx.setTransform(dpr, 0, 0, dpr, 0, 0); ctx.clearRect(0, 0, width, height); return {canvas, ctx, width, height};
}
function dot(ctx, p, radius, color, outline = false) { if (!p) return; ctx.beginPath(); ctx.arc(p[0], p[1], radius, 0, Math.PI * 2); ctx[outline ? "strokeStyle" : "fillStyle"] = color; ctx.lineWidth = 2; outline ? ctx.stroke() : ctx.fill(); }
function activationColor(value, scale) {
  if (!numeric(value) || !numeric(scale) || scale <= 0) return "#50677a";
  const t = Math.max(0, Math.min(1, value / scale)); const colors = [[88, 223, 156], [245, 214, 108], [255, 101, 123]];
  const a = t < .5 ? colors[0] : colors[1], b = t < .5 ? colors[1] : colors[2], k = t < .5 ? t * 2 : (t - .5) * 2;
  return `rgb(${a.map((v, i) => Math.round(v + (b[i] - v) * k)).join(",")})`;
}
function renderFusionTable() {
  $("fusion-table-panel").hidden = !$("fusion-table").checked;
  const rows = $("fusion-rows"); rows.replaceChildren();
  if (!S.frame || !$("fusion-table").checked) return;
  for (const [name, joint] of Object.entries(S.frame.joints)) {
    const row = node("tr");
    for (const value of [pretty(name), fmt(joint.visibility, 3), fmt(joint.presence, 3), (joint.fusion || {}).source || "—", (joint.fusion || {}).decision || "—"]) row.append(node("td", value));
    rows.append(row);
  }
}
function drawWire() {
  renderFusionTable();
  const {ctx, width, height} = canvasContext("wire"); S.wirePoints = []; const frame = S.frame; if (!frame) return;
  const iw = Number($("width").value) || S.meta.width, ih = Number($("height").value) || S.meta.height;
  const scale = Math.min((width - 48) / iw, (height - 64) / ih), ox = (width - iw * scale) / 2, oy = (height - ih * scale) / 2;
  const point = p => p ? [ox + p[0] * scale, oy + p[1] * scale] : null;
  if (frame.label !== "good" && !frame.calibrating) { if (frame.center) dot(ctx, point(frame.center), 7, "#ff7b8b"); else { ctx.fillStyle = "#91a7ba"; ctx.textAlign = "center"; ctx.fillText("Tracking unavailable", width / 2, height / 2); } return; }
  const joints = frame.joints, positions = {}; for (const [name, joint] of Object.entries(joints)) positions[name] = point(frame.calibrating ? joint.position : joint.drawn);
  for (const [a, b] of S.meta.connections) {
    if (!positions[a] || !positions[b]) continue;
    const limb = emgSegments[`${a}:${b}`], emg = frame.emg[limb];
    ctx.strokeStyle = frame.calibrating ? "#df9ce8" : $("color-emg").checked && limb ? activationColor(emg && emg.rms, emg && emg.scale) : "#52728c";
    ctx.lineWidth = limb ? 5 : 2; ctx.lineCap = "round"; ctx.beginPath(); ctx.moveTo(...positions[a]); ctx.lineTo(...positions[b]); ctx.stroke();
  }
  if ($("fused").checked) {
    for (const [a, b] of S.meta.connections) {
      const pa = point(joints[a] && joints[a].fused_position), pb = point(joints[b] && joints[b].fused_position);
      if (pa && pb) { ctx.strokeStyle = "#35e5ee"; ctx.lineWidth = 3; ctx.beginPath(); ctx.moveTo(...pa); ctx.lineTo(...pb); ctx.stroke(); }
    }
  }
  for (const [name, joint] of Object.entries(joints)) {
    const p = positions[name]; if (!p) continue;
    if ($("fused").checked && joint.fused_position) dot(ctx, point(joint.fused_position), 6, "#35e5ee", true);
    dot(ctx, p, joint.short || joint.rejected ? 5 : 3.5, frame.calibrating ? "#df9ce8" : joint.short ? "#f5d66c" : joint.rejected ? "#70b5ff" : "#edf4fb");
    S.wirePoints.push({name, point: p});

    if (frame.calibrating) continue;
    if ($("raw").checked && joint.position && (joint.short || joint.rejected)) dot(ctx, point(joint.position), joint.short ? 5 : 7, joint.short ? "#c084fc" : "#ff7b8b", !joint.short);
    if ($("averages").checked && joint.average) { const p = point(joint.average); ctx.strokeStyle = "#68e3bd"; ctx.lineWidth = 1; ctx.strokeRect(p[0] - 5, p[1] - 5, 10, 10); }
    if ($("short-averages").checked && joint.short_average) { const p = point(joint.short_average); ctx.strokeStyle = "#c084fc"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(p[0], p[1] - 6); ctx.lineTo(p[0] + 6, p[1]); ctx.lineTo(p[0], p[1] + 6); ctx.lineTo(p[0] - 6, p[1]); ctx.closePath(); ctx.stroke(); }
    if ($("predictions").checked && joint.check && joint.check.predicted_position) { const p = point(joint.check.predicted_position); ctx.strokeStyle = "#ffba52"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(p[0] - 6, p[1]); ctx.lineTo(p[0] + 6, p[1]); ctx.moveTo(p[0], p[1] - 6); ctx.lineTo(p[0], p[1] + 6); ctx.stroke(); }
  }
}
function boundsAt(series, start, end) { let lo = 0, hi = series.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (series[mid][0] < start) lo = mid + 1; else hi = mid; } let finish = lo; while (finish < series.length && series[finish][0] <= end) finish++; return series.slice(Math.max(0, lo - 1), Math.min(series.length, finish + 1)); }
function latest(series, time, maxAge = 1) { const points = boundsAt(series, time - maxAge, time); const p = [...points].reverse().find(p => p[0] <= time && time - p[0] <= maxAge); return p || null; }
function plot(id, series, colors, channels, phases = null) {
  const {canvas, ctx, width, height} = canvasContext(id); const time = S.frame ? S.frame.time : S.time;
  const start = Math.max(0, Math.min(time - S.window / 2, Math.max(0, S.meta.duration - S.window))), end = Math.max(start + .001, Math.min(S.meta.duration, start + S.window));
  canvas.plotRange = [start, end]; const data = boundsAt(series, start, end), l = 46, r = width - 18, t = 12, b = height - 24;
  const values = data.flatMap(p => channels.map(channel => p[channel])).filter(numeric);
  ctx.font = "11px system-ui"; ctx.fillStyle = "#91a7ba";
  if (!values.length) { ctx.textAlign = "center"; ctx.fillText("No synchronized data for this sensor", width / 2, height / 2); return; }
  let low = values.reduce((a,b) => Math.min(a,b), Infinity), high = values.reduce((a,b) => Math.max(a,b), -Infinity), pad = Math.max((high - low) * .15, high === low ? 1 : .05); low -= pad; high += pad; if (id === "euler-chart") { low = 0; high = 360; }
  const x = time => l + (time - start) / (end - start) * (r - l), y = value => b - (value - low) / (high - low) * (b - t);
  ctx.lineWidth = 1; ctx.textAlign = "right";
  for (let i = 0; i <= 2; i++) { const value = low + (high - low) * i / 2, pos = y(value); ctx.strokeStyle = "#22384b"; ctx.beginPath(); ctx.moveTo(l, pos); ctx.lineTo(r, pos); ctx.stroke(); ctx.fillStyle = "#91a7ba"; ctx.fillText(value.toFixed(1), l - 6, pos + 4); }
  ctx.save(); ctx.beginPath(); ctx.rect(l, t, r - l, b - t); ctx.clip();
  channels.forEach((channel, i) => {
    ctx.strokeStyle = colors[i]; ctx.lineWidth = 1.5; ctx.beginPath(); let previous = null;
    for (const p of data) { if (!numeric(p[channel])) { previous = null; continue; } if (!previous || p[0] - previous[0] > .5 || (id === "euler-chart" && Math.abs(p[channel] - previous[channel]) > 180)) ctx.moveTo(x(p[0]), y(p[channel])); else ctx.lineTo(x(p[0]), y(p[channel])); previous = p; } ctx.stroke();
    const phase = phases && phases["XYZ"[i]]; if (phase && numeric(phase.average)) { ctx.globalAlpha = .4; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(l, y(phase.average)); ctx.lineTo(r, y(phase.average)); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1; for (const event of phase.events || []) if (event.time >= start && event.time <= end && numeric(event.value)) dot(ctx, [x(event.time), y(event.value)], 3, colors[i]); }
  });
  ctx.strokeStyle = "#edf4fb"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x(time), t); ctx.lineTo(x(time), b); ctx.stroke(); ctx.restore();
  ctx.fillStyle = "#91a7ba"; ctx.textAlign = "left"; ctx.fillText(clock(start).slice(0, -4), l, height - 5); ctx.textAlign = "right"; ctx.fillText(clock(end).slice(0, -4), r, height - 5);
}
function renderSensors() {
  if (!S.meta || !S.frame) return; const limb = $("sensor").value, values = S.meta.sensors[limb] || {rms: [], raw_emg: [], acceleration: []}; const emg = S.frame.emg[limb];
  $("rms-value").textContent = emg ? fmt(emg.rms) : "—";
  $("activation-value").textContent = emg && numeric(emg.rms) ? `${Math.min(100, emg.rms / emg.scale * 100).toFixed(0)}%` : "—";
  const accel = latest(values.acceleration, S.frame.time, .5); $("accel-values").textContent = accel ? `X ${fmt(accel[1])} · Y ${fmt(accel[2])} · Z ${fmt(accel[3])} m/s²` : "X — · Y — · Z — m/s²";
  const angles = latest(values.euler || [], S.frame.time, .5); $("euler-values").textContent = angles ? `Roll ${fmt(angles[1])} · Pitch ${fmt(angles[2])} · Yaw ${fmt(angles[3])} °` : "Roll — · Pitch — · Yaw — ° (no recorded orientation)";
  plot("euler-chart", values.euler || [], axisColors, [1, 2, 3]);
  const phases = S.frame.phases[limb]; $("phase").textContent = phases ? Object.entries(phases).map(([axis, info]) => `${axis}: ${info.phase}`).join(" · ") : "Waveform phases were not recorded for this sensor.";
  plot("rms-chart", values.rms, ["#68e3bd"], [1]); plot("accel-chart", values.acceleration, axisColors, [1, 2, 3], phases); plot("raw-chart", values.raw_emg, ["#b6a0ed"], [1]);
}
function render() { if (!S.frame) return; $("frame-status").textContent = `Frame ${S.frame.number} · ${clock(S.frame.time)} · ${S.frame.label.toUpperCase()}`; drawWire(); renderSensors(); }
$("refresh").addEventListener("click", refresh); $("filter").addEventListener("input", renderSessions); $("wearable").addEventListener("change", () => { S.sensorLog = $("wearable").value; if (S.id) loadSession(S.id, true); });
$("play").addEventListener("click", toggle); $("prev").addEventListener("click", () => step(-1)); $("next").addEventListener("click", () => step(1)); $("timeline").addEventListener("input", event => seek(Number(event.target.value))); $("speed").addEventListener("change", event => { S.speed = Number(event.target.value); });
$("jump-form").addEventListener("submit", event => { event.preventDefault(); if (!S.meta) return; const n = Number($("frame-number").value), index = S.meta.timeline.findIndex(row => Number(row[0]) === n); if (index >= 0) seek(S.meta.timeline[index][1], false, index); else message("That frame number is not in this recording.", true); });
$("tracking-start").addEventListener("click", () => { if (S.meta) { const entry = S.meta.timeline.find(row => row[2] === "good"); if (entry) seek(entry[1]); } });
$("sensor").addEventListener("change", renderSensors); $("window").addEventListener("change", event => { S.window = Number(event.target.value); renderSensors(); });
for (const id of ["color-emg", "raw", "averages", "short-averages", "predictions", "fused", "fusion-table", "width", "height"]) $(id).addEventListener("change", drawWire);
new ResizeObserver(() => { if (S.frame) { drawWire(); renderSensors(); } }).observe($("workspace"));
refresh();

function showReport(report) {
  $("review-results").hidden = !report; if (!report) return;
  const container = $("report-content"); container.replaceChildren();
  const intro = node("div", undefined, "feedback-intro");
  intro.append(node("h3", "Your climbing feedback"), node("p", "Review the main patterns from this session. Select a timestamp to revisit a coaching cue."));
  container.append(intro);
  const summary = node("div", undefined, "feedback-summary");
  const groups = [["improvements", "Areas to improve", "Focus on these coaching cues in your next session."], ["strengths", "Observed strengths", "No matching warning detected during assessable movement."], ["unassessed", "Not assessed", "More reliable tracking or sensor data is needed."]];
  for (const [key, title] of groups) {
    const item = node("div", undefined, `feedback-stat ${key}`);
    item.append(node("span", String(report[key].length), "feedback-stat-value"), node("span", title, "feedback-stat-label")); summary.append(item);
  }
  container.append(summary);
  for (const [key, title, description] of groups) {
    const group = node("section", undefined, `feedback-group ${key}`);
    const heading = node("div", undefined, "feedback-group-heading");
    heading.append(node("h4", title), node("p", description)); group.append(heading);
    const cards = node("div", undefined, "feedback-cards");
    if (!report[key].length) cards.append(node("p", key === "improvements" ? "No supported improvement cues found." : "No categories available for this session.", "feedback-empty"));
    for (const category of report[key]) {
      const card = node("article", undefined, "feedback-card");
      card.append(node("h5", category.category), node("p", category.detail, "feedback-description"));
      if ((category.events || []).length) {
        const events = node("div", undefined, "feedback-events");
        events.append(node("span", "REVIEW MOMENTS", "feedback-events-label"));
        for (const event of category.events) {
          const button = node("button", undefined, "feedback-event");
          button.append(node("span", `${clock(event.start)} – ${clock(event.end)}`, "feedback-event-time"), node("span", event.instruction.toLowerCase().replace(/^./, letter => letter.toUpperCase()), "feedback-event-instruction"));
          button.addEventListener("click", () => { if (S.reviewReady) { $("review-video").pause(); $("review-video").currentTime = Math.max(0, event.start - Number($("video-offset").value)); } else { $("workspace").hidden = false; $("toggle-wireframe").textContent = "Hide wireframe & sensor data"; drawWire(); seek(event.start); } }); events.append(button);
        }
        card.append(events);
      }
      cards.append(card);
    }
    group.append(cards); container.append(group);
  }
  container.append(node("p", report.note, "feedback-method"));
  S.reviewReady = !!report.video; $("video-panel").hidden = !report.video;
  if (report.video) { $("review-video").src = "/api/video?" + new URLSearchParams({id: report.video}); $("review-video").style.aspectRatio = "auto"; }
}
$("review-video").addEventListener("timeupdate", () => { if (S.reviewReady && S.meta) {
  const video = $("review-video"), offset = Number($("video-offset").value), t = video.currentTime + offset;
  if (t > S.meta.duration) { video.pause(); return; }
  const i = indexAt(t), next = S.meta.timeline[i + 1];
  if (t < S.meta.timeline[0][1]) { video.currentTime = Math.max(0, S.meta.timeline[0][1] - offset); return; }
  if (next && next[1] - S.meta.timeline[i][1] > .25 && t > S.meta.timeline[i][1] + .06) { video.currentTime = Math.max(0, next[1] - offset); return; }

} });
setInterval(refresh, 10000);

$("toggle-wireframe").addEventListener("click", () => {
  const workspace = $("workspace"); workspace.hidden = !workspace.hidden;
  $("toggle-wireframe").textContent = workspace.hidden ? "Show wireframe & sensor data" : "Hide wireframe & sensor data";
  if (workspace.hidden) pause(); else { drawWire(); renderSensors(); }
});

for (const id of ["rms-chart", "accel-chart", "euler-chart", "raw-chart"]) $(id).addEventListener("click", event => {
  const canvas = $(id); if (!canvas.plotRange || !S.meta) return;
  const rect = canvas.getBoundingClientRect(), fraction = Math.max(0, Math.min(1, (event.clientX - rect.left - 46) / Math.max(1, rect.width - 64)));
  seek(canvas.plotRange[0] + fraction * (canvas.plotRange[1] - canvas.plotRange[0]));
});
