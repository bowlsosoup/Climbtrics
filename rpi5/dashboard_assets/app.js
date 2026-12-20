"use strict";
const $ = id => document.getElementById(id);
const reviewVideo = $("review-video");
const S = {sessions: [], id: "", meta: null, frame: null, index: 0, selected: "left_wrist", chunks: new Map(), generation: 0, playing: false, pendingSeek: null, videoOffset: 0, time: 0, speed: 1, window: 10, busy: false};
const placementNames = {left_forearm: "Left arm", right_forearm: "Right arm", left_calf: "Left leg", right_calf: "Right leg", waist: "Waist"};
const emgSegments = {"left_elbow:left_wrist": "left_forearm", "right_elbow:right_wrist": "right_forearm", "left_knee:left_ankle": "left_calf", "right_knee:right_ankle": "right_calf"};
const axisColors = ["#ff7b8b", "#68e3bd", "#70b5ff"];
function node(tag, text, cls) { const el = document.createElement(tag); if (text !== undefined) el.textContent = text; if (cls) el.className = cls; return el; }
function numeric(value) { return typeof value === "number" && Number.isFinite(value); }
function fmt(value, digits = 2) { return numeric(value) ? value.toFixed(digits) : "—"; }
function clock(value) { const t = Math.max(0, value || 0); return `${Math.floor(t / 60)}:${(t % 60).toFixed(3).padStart(6, "0")}`; }
function message(text, error = false) { $("message").hidden = !text; $("message").textContent = text || ""; $("message").classList.toggle("error", error); }
async function api(path, query = {}, options = {}) {
  const url = new URL(path, location.origin); for (const [key, value] of Object.entries(query)) if (value !== "") url.searchParams.set(key, value);
  const response = await fetch(url, options); const body = await response.json(); if (!response.ok) throw new Error(body.error || `Request failed (${response.status})`); return body;
}
function query() { return {id: S.id, review: "1"}; }
function recordingLabel(name, modified) {
  const match = name.match(/(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})/);
  if (match) return `${match[1]}-${match[2]}-${match[3]} · ${match[4]}:${match[5]}:${match[6]}`;
  return numeric(modified) ? new Date(modified * 1000).toLocaleString() : "Recording";
}
function renderSessions() {
  const list = $("sessions"); list.replaceChildren(); const filter = $("filter").value.toLowerCase();
  for (const item of S.sessions.filter(item => item.name.toLowerCase().includes(filter))) {
    const button = node("button", undefined, "session-item" + (S.id === item.id ? " active" : ""));
    button.append(node("span", recordingLabel(item.name, item.modified), "session-date"), node("span", `${item.reprocessed ? "Reprocessed · " : "Recorded · "}${(item.bytes / 1048576).toFixed(1)} MB`, "session-meta"));
    button.title = item.name; button.addEventListener("click", () => loadSession(item.id)); list.append(button);
  }
  if (!list.children.length) list.append(node("p", "No recordings found.", "muted"));
}
async function refresh() {
  try {
    const [sessions, videos] = await Promise.all([api("/api/sessions"), api("/api/videos")]);
    const videoSelect = $("video-file"), selectedVideo = videoSelect.value; videoSelect.replaceChildren(new Option("No video · wireframe only", "")); for (const video of videos) videoSelect.add(new Option(video.name, video.id)); videoSelect.value = selectedVideo; S.sessions = sessions.filter(item => !item.id.startsWith("reprocessed/")); renderSessions();
  } catch (error) { message(error.message, true); }
}
async function loadSession(id) {
  const recording = S.sessions.find(item => item.id === id);
  const title = recordingLabel(recording?.name || id, recording?.modified);
  pause(); S.pendingSeek = null; reviewVideo.classList.remove("syncing-video"); S.reviewReady = false; reviewVideo.removeAttribute("src"); reviewVideo.load(); $("review-results").hidden = true; const generation = ++S.generation;
  S.id = id; S.meta = null; S.frame = null; S.chunks = new Map(); renderSessions();
  $("workspace").hidden = true; $("empty").hidden = false;  $("download").classList.add("disabled"); message("Loading recording and synchronized signals…");
  try {
    while (true) {
      const status = await api("/api/prepare", {id});
      if (generation !== S.generation) return;
      if (status.status === "error") throw new Error(status.error);
      if (status.status === "complete") { id = status.session; S.id = id; break; }
      const progress = {
        recording: "Recording in progress. Review will be ready after recording finishes.",
        pending: "Queued for preparation. Waiting for the current session to finish.",
        waiting: "Waiting for the current preparation to finish.",
      };
      message(status.stage || progress[status.status] || "Preparing your session automatically…");
      await new Promise(resolve => setTimeout(resolve, 1500));
    }
    const meta = await api("/api/session", query()); if (generation !== S.generation) return;
    S.meta = meta; const report = await api("/api/review", {id}); if (generation !== S.generation) return;
    showReport(report); $("title").textContent = title;
    $("width").value = meta.width; $("height").value = meta.height;
    $("scale-note").textContent = meta.scale_source + " Green → yellow → red. Gray segments have no RMS data.";
    $("download").href = "/api/download?" + new URLSearchParams({id}); $("download").classList.remove("disabled"); 
    message(meta.review_notice); $("empty").hidden = true; $("workspace").hidden = false;
    await seek(meta.timeline[0][1]);
  } catch (error) { if (generation === S.generation) message(error.message, true); }
}
const chunkSize = 240;
function chunkStart(index) {
  return Math.floor(index / chunkSize) * chunkSize;
}
function loadChunk(index) {
  const start = chunkStart(index), cache = S.chunks;
  if (!cache.has(start)) {
    const pending = api("/api/frames", {...query(), start, count: chunkSize}).then(frames => {
      if (cache.get(start) === pending) cache.set(start, frames);
      return frames;
    }).catch(error => {
      if (cache.get(start) === pending) cache.delete(start);
      throw error;
    });
    cache.set(start, pending);
    while (cache.size > 4) cache.delete(cache.keys().next().value);
  }
  return cache.get(start);
}
function indexAt(t) { let lo = 0, hi = S.meta.timeline.length; while (lo < hi) { const mid = (lo + hi) >> 1; if (S.meta.timeline[mid][1] <= t) lo = mid + 1; else hi = mid; } return Math.max(0, lo - 1); }

function playbackBounds() {
  const first = S.meta.timeline[0][1];
  if (!S.reviewReady || !numeric(reviewVideo.duration)) return {start: first, end: S.meta.duration};
  const start = Math.max(first, S.videoOffset);
  return {start, end: Math.max(start, Math.min(S.meta.duration, S.videoOffset + reviewVideo.duration))};
}

function updateTransport(time) {
  const {start, end} = playbackBounds();
  const length = end - start;
  const elapsed = Math.max(0, Math.min(length, time - start));
  $("time").textContent = clock(elapsed);
  $("duration").textContent = clock(length);
  for (const id of ["timeline", "video-timeline"]) {
    const slider = $(id);
    slider.max = length;
    slider.value = elapsed;
    slider.disabled = length <= 0 || id === "video-timeline" && !numeric(reviewVideo.duration);
  }
  $("video-time").textContent = `${clock(Math.floor(elapsed)).slice(0, -4)} / ${clock(Math.floor(length)).slice(0, -4)}`;
  $("video-timeline").setAttribute("aria-valuetext", $("video-time").textContent);
  $("play").disabled = $("video-play").disabled = length <= 0 || S.reviewReady && !numeric(reviewVideo.duration);
}

function showFrame(time, index, frame) {
  S.time = time;
  S.index = index;
  if (S.frame !== frame) {
    S.frame = frame;
    $("frame-number").value = S.meta.timeline[index][0];
    render();
  }
  updateTransport(time);
  const next = chunkStart(index) + chunkSize;
  if (next < S.meta.frames && next - index <= 80 && !S.chunks.has(next)) {
    loadChunk(next).catch(() => {});
  }
}

async function seek(time, exactIndex = null, resume = false) {
  if (!S.meta) return;
  pause();
  const {start, end} = playbackBounds();
  const target = Math.max(start, Math.min(end, time));
  const index = exactIndex !== null && target === time ? exactIndex : indexAt(target);
  const pending = {time: target, index, resume, frame: null};
  S.pendingSeek = pending;
  if (S.reviewReady) reviewVideo.classList.add("syncing-video");
  updateTransport(target);
  try {
    const frames = await loadChunk(index);
    if (pending !== S.pendingSeek) return;
    pending.frame = frames[index - chunkStart(index)];
    if (!pending.frame) throw new Error("The selected wireframe could not be loaded.");
    if (S.reviewReady) {
      if (!numeric(reviewVideo.duration)) return;
      const mediaTime = target - S.videoOffset;
      if (Math.abs(reviewVideo.currentTime - mediaTime) > .000001) reviewVideo.currentTime = mediaTime;
    }
    finishSeek();
  } catch (error) {
    if (pending === S.pendingSeek) playbackError(error.message);
  }
}

function finishSeek() {
  const pending = S.pendingSeek;
  if (!pending?.frame || S.reviewReady && (!numeric(reviewVideo.duration) || reviewVideo.seeking)) return;
  S.pendingSeek = null;
  showFrame(pending.time, pending.index, pending.frame);
  reviewVideo.classList.remove("syncing-video");
  if (pending.resume) startPlayback();
}

function showPlaybackButton(id, subject, playing) {
  const button = $(id);
  button.toggleAttribute("data-playing", playing);
  button.setAttribute("aria-label", `${playing ? "Pause" : "Play"} ${subject}`);
}
function setPlaying(playing) {
  S.playing = playing;
  showPlaybackButton("play", "wireframe", playing);
  showPlaybackButton("video-play", "video", playing);
}
function pause() {
  S.playEpoch = (S.playEpoch || 0) + 1;
  if (S.pendingSeek) S.pendingSeek.resume = false;
  setPlaying(false);
  if (!reviewVideo.paused) reviewVideo.pause();
}
function playbackError(text) {
  pause();
  S.pendingSeek = null;
  message(text, true);
}
function toggle() {
  if (!S.meta || S.busy || S.reviewReady && !numeric(reviewVideo.duration)) return;
  if (S.playing && S.reviewReady) {
    seek(S.time, S.index);
    return;
  }
  if (S.playing || S.pendingSeek?.resume) { pause(); return; }
  const {start, end} = playbackBounds();
  if (end <= start) return;
  if (S.pendingSeek) { S.pendingSeek.resume = true; return; }
  if (!S.frame || S.time >= end) { seek(start, null, true); return; }
  startPlayback();
}
function startPlayback() {
  if (S.time >= playbackBounds().end || document.hidden) return;
  const epoch = S.playEpoch = (S.playEpoch || 0) + 1;
  setPlaying(true);
  let previous = performance.now();
  function scheduleFrame() {
    if (S.reviewReady && reviewVideo.requestVideoFrameCallback) {
      reviewVideo.requestVideoFrameCallback(tick);
    } else {
      requestAnimationFrame(tick);
    }
  }
  function tick(now, videoFrame) {
    if (!S.playing || epoch !== S.playEpoch) return;
    if (S.reviewReady && (reviewVideo.paused || reviewVideo.seeking)) {
      scheduleFrame();
      return;
    }
    const {start, end} = playbackBounds();
    const time = S.reviewReady ? (videoFrame?.mediaTime ?? reviewVideo.currentTime) + S.videoOffset : S.time + (now - previous) / 1000 * S.speed;
    previous = now;
    if (time >= end) { seek(end); return; }
    if (time < start) { scheduleFrame(); return; }
    const index = indexAt(time);
    const position = S.meta.timeline[index][1];
    const next = S.meta.timeline[index + 1]?.[1];
    if (next <= end && next - position > .25 && time - position > .06) {
      seek(next, index + 1, true);
      return;
    }
    const frames = S.chunks.get(chunkStart(index));
    if (!Array.isArray(frames)) { seek(time, index, true); return; }
    showFrame(time, index, frames[index - chunkStart(index)]);
    scheduleFrame();
  }
  if (S.reviewReady) {
    reviewVideo.playbackRate = S.speed;
    reviewVideo.play().catch(error => {
      if (epoch === S.playEpoch) playbackError(error.message);
    });
  }
  scheduleFrame();
}
function step(direction) {
  if (!S.meta) return;
  const index = Math.max(0, Math.min(S.meta.frames - 1, (S.pendingSeek?.index ?? S.index) + direction));
  seek(S.meta.timeline[index][1], index);
}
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
function drawWire() {
  const {ctx, width, height} = canvasContext("wire"); S.wirePoints = []; const frame = S.frame; if (!frame) return;
  const iw = Number($("width").value) || S.meta.width, ih = Number($("height").value) || S.meta.height;
  const scale = Math.min((width - 48) / iw, (height - 64) / ih), ox = (width - iw * scale) / 2, oy = (height - ih * scale) / 2;
  const point = p => p ? [ox + p[0] * scale, oy + p[1] * scale] : null;
  if (frame.label !== "good" && !frame.calibrating) { if (frame.center) dot(ctx, point(frame.center), 7, "#ff7b8b"); else { ctx.fillStyle = "#91a7ba"; ctx.textAlign = "center"; ctx.fillText("Tracking unavailable", width / 2, height / 2); } return; }
  const joints = frame.joints, positions = {}; for (const [name, joint] of Object.entries(joints)) positions[name] = point(frame.calibrating ? joint.position : joint.drawn);
  for (const [a, b] of S.meta.connections) {
    if (!positions[a] || !positions[b]) continue;
    const limb = emgSegments[`${a}:${b}`], emg = frame.emg[limb];
    ctx.strokeStyle = frame.calibrating ? "#df9ce8" : limb ? activationColor(emg && emg.rms, emg && emg.scale) : "#52728c";
    ctx.lineWidth = limb ? 5 : 2; ctx.lineCap = "round"; ctx.beginPath(); ctx.moveTo(...positions[a]); ctx.lineTo(...positions[b]); ctx.stroke();
  }
  for (const [name, joint] of Object.entries(joints)) {
    const p = positions[name]; if (!p) continue;
    dot(ctx, p, joint.short || joint.rejected ? 5 : 3.5, frame.calibrating ? "#df9ce8" : joint.short ? "#f5d66c" : joint.rejected ? "#70b5ff" : "#edf4fb");
    S.wirePoints.push({name, point: p});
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
  let low = values.reduce((a,b) => Math.min(a,b), Infinity), high = values.reduce((a,b) => Math.max(a,b), -Infinity), pad = Math.max((high - low) * .15, high === low ? 1 : .05); low -= pad; high += pad;
  const x = time => l + (time - start) / (end - start) * (r - l), y = value => b - (value - low) / (high - low) * (b - t);
  ctx.lineWidth = 1; ctx.textAlign = "right";
  for (let i = 0; i <= 2; i++) { const value = low + (high - low) * i / 2, pos = y(value); ctx.strokeStyle = "#22384b"; ctx.beginPath(); ctx.moveTo(l, pos); ctx.lineTo(r, pos); ctx.stroke(); ctx.fillStyle = "#91a7ba"; ctx.fillText(value.toFixed(1), l - 6, pos + 4); }
  ctx.save(); ctx.beginPath(); ctx.rect(l, t, r - l, b - t); ctx.clip();
  channels.forEach((channel, i) => {
    ctx.strokeStyle = colors[i]; ctx.lineWidth = 1.5; ctx.beginPath(); let previous = null;
    for (const p of data) { if (!numeric(p[channel])) { previous = null; continue; } if (!previous || p[0] - previous[0] > .5) ctx.moveTo(x(p[0]), y(p[channel])); else ctx.lineTo(x(p[0]), y(p[channel])); previous = p; } ctx.stroke();
    const phase = phases && phases["XYZ"[i]]; if (phase && numeric(phase.average)) { ctx.globalAlpha = .4; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(l, y(phase.average)); ctx.lineTo(r, y(phase.average)); ctx.stroke(); ctx.setLineDash([]); ctx.globalAlpha = 1; for (const event of phase.events || []) if (event.time >= start && event.time <= end && numeric(event.value)) dot(ctx, [x(event.time), y(event.value)], 3, colors[i]); }
  });
  ctx.strokeStyle = "#edf4fb"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(x(time), t); ctx.lineTo(x(time), b); ctx.stroke(); ctx.restore();
  ctx.fillStyle = "#91a7ba"; ctx.textAlign = "left"; ctx.fillText(clock(start).slice(0, -4), l, height - 5); ctx.textAlign = "right"; ctx.fillText(clock(end).slice(0, -4), r, height - 5);
}
function renderSensors() {
  if (!S.meta || !S.frame) return; const limb = $("sensor").value, values = S.meta.sensors[limb] || {rms: [], acceleration: []}; const emg = S.frame.emg[limb];
  $("rms-value").textContent = emg ? fmt(emg.rms) : "—";
  $("activation-value").textContent = emg && numeric(emg.rms) ? `${Math.min(100, emg.rms / emg.scale * 100).toFixed(0)}%` : "—";
  const accel = latest(values.acceleration, S.frame.time, .5); $("accel-values").textContent = accel ? `X ${fmt(accel[1])} · Y ${fmt(accel[2])} · Z ${fmt(accel[3])} m/s²` : "X — · Y — · Z — m/s²";
  const phases = S.frame.phases[limb];
  plot("rms-chart", values.rms, ["#68e3bd"], [1]); plot("accel-chart", values.acceleration, axisColors, [1, 2, 3], phases);
}
function render() { if (!S.frame) return; $("frame-status").textContent = `Frame ${S.frame.number}`; drawWire(); renderSensors(); }
$("refresh").addEventListener("click", refresh); $("filter").addEventListener("input", renderSessions);
$("play").addEventListener("click", toggle); $("video-play").addEventListener("click", toggle); $("prev").addEventListener("click", () => step(-1)); $("next").addEventListener("click", () => step(1));
for (const id of ["timeline", "video-timeline"]) {
  $(id).addEventListener("input", event => {
    if (S.meta) seek(playbackBounds().start + event.target.valueAsNumber);
  });
}
$("speed").addEventListener("change", event => {
  S.speed = Number(event.target.value);
  reviewVideo.playbackRate = S.speed;
});
$("frame-number").addEventListener("input", event => {
  if (!S.meta) return;
  pause();
  const index = S.meta.timeline.findIndex(row => Number(row[0]) === event.target.valueAsNumber);
  if (index >= 0) seek(S.meta.timeline[index][1], index);
});
$("frame-number").addEventListener("blur", event => {
  if (S.meta) event.target.value = S.meta.timeline[S.pendingSeek?.index ?? S.index][0];
});
$("tracking-start").addEventListener("click", () => { if (S.meta) { const entry = S.meta.timeline.find(row => row[2] === "good"); if (entry) seek(entry[1]); } });
$("sensor").addEventListener("change", renderSensors); $("window").addEventListener("change", event => { S.window = Number(event.target.value); renderSensors(); });
document.addEventListener("keydown", event => {
  if (!S.meta || $("workspace").hidden || event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
  if (event.target.closest?.("input, select, textarea, [contenteditable], [role=separator]")) return;
  if (event.key === "ArrowLeft" || event.key === "ArrowRight") {
    event.preventDefault();
    step(event.key === "ArrowLeft" ? -1 : 1);
  } else if (event.key === " " && !event.target.closest?.("button, a")) {
    event.preventDefault();
    if (!event.repeat) toggle();
  }
});
new ResizeObserver(() => { if (S.frame) { drawWire(); renderSensors(); } }).observe($("workspace"));

const sidebar = $("recordings-sidebar");
const sidebarResize = $("sidebar-resize");
const minSidebarWidth = 200;
const maxSidebarWidth = () => Math.round(window.innerWidth * .45);
function resizeSidebar(width) {
  const bounded = Math.max(minSidebarWidth, Math.min(maxSidebarWidth(), width));
  sidebar.parentElement.style.setProperty("--sidebar-width", `${bounded}px`);
}
let sidebarDrag;
sidebarResize.addEventListener("pointerdown", event => {
  if (event.button !== 0 || sidebarDrag) return;
  sidebarDrag = {id: event.pointerId, x: event.clientX, width: sidebar.offsetWidth};
  sidebarResize.setPointerCapture(event.pointerId);
});
sidebarResize.addEventListener("pointermove", event => {
  if (event.pointerId !== sidebarDrag?.id) return;
  resizeSidebar(sidebarDrag.width + event.clientX - sidebarDrag.x);
});
sidebarResize.addEventListener("lostpointercapture", event => {
  if (event.pointerId === sidebarDrag?.id) sidebarDrag = undefined;
});
sidebarResize.addEventListener("keydown", event => {
  const widths = {
    ArrowLeft: sidebar.offsetWidth - 20, ArrowRight: sidebar.offsetWidth + 20,
    Home: minSidebarWidth, End: maxSidebarWidth()
  };
  if (!numeric(widths[event.key])) return;
  event.preventDefault();
  resizeSidebar(widths[event.key]);
});
new ResizeObserver(() => {
  sidebarResize.setAttribute("aria-valuemin", minSidebarWidth);
  sidebarResize.setAttribute("aria-valuemax", maxSidebarWidth());
  sidebarResize.setAttribute("aria-valuenow", sidebar.offsetWidth);
}).observe(sidebar);
refresh();

function showReport(report) {
  $("review-results").hidden = !report; if (!report) return;
  const container = $("report-content"); container.replaceChildren();
  const intro = node("div", undefined, "feedback-intro");
  intro.append(node("h3", "Your climbing feedback"));
  container.append(intro);
  const summary = node("div", undefined, "feedback-summary");
  const groups = [["improvements", "Areas to improve", "Focus on these coaching cues in your next session."], ["strengths", "Observed strengths", "No matching warning detected during assessable movement."]];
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
        events.append(node("span", "Select a cue to jump to that moment", "feedback-events-label"));
        const start = S.meta.timeline[0][1];
        for (const event of category.events) {
          const button = node("button", undefined, "feedback-event");
          button.append(node("span", `${clock(event.start - start)} – ${clock(event.end - start)}`, "feedback-event-time"), node("span", event.instruction.toLowerCase().replace(/^./, letter => letter.toUpperCase()), "feedback-event-instruction"));
          button.addEventListener("click", () => {
            seek(event.start);
            if (S.reviewReady) {
              $("video-panel").scrollIntoView({block: "nearest"});
            } else {
              $("workspace").scrollIntoView({block: "start"});
            }
          });
          events.append(button);
        }
        card.append(events);
      }
      cards.append(card);
    }
    group.append(cards); container.append(group);
  }
  S.videoOffset = numeric(report.video_start_csv_s) ? report.video_start_csv_s : 0;
  S.reviewReady = !!report.video; $("video-panel").hidden = !report.video;
  if (report.video) {
    reviewVideo.classList.remove("crop-status-panel");
    $("video-play").disabled = $("video-timeline").disabled = true;
    $("video-timeline").max = $("video-timeline").value = 0;
    $("video-time").textContent = "0:00 / 0:00";
    reviewVideo.src = "/api/video?" + new URLSearchParams({id: report.video});
  }
}
reviewVideo.addEventListener("loadedmetadata", () => {
  if (!S.reviewReady || !S.meta) return;
  // Assist recordings append a 280px or 350px panel to the 640×480 camera frame.
  reviewVideo.classList.toggle("crop-status-panel",
    reviewVideo.videoWidth === 640 && (reviewVideo.videoHeight === 760 || reviewVideo.videoHeight === 830));
  seek(S.pendingSeek?.time ?? S.time);
});
reviewVideo.addEventListener("seeked", finishSeek);
reviewVideo.addEventListener("pause", () => {
  if (S.playing && S.reviewReady && reviewVideo.paused && !reviewVideo.ended) pause();
});
reviewVideo.addEventListener("ended", () => {
  if (S.playing && S.reviewReady) seek(playbackBounds().end);
});
reviewVideo.addEventListener("error", () => {
  if (S.reviewReady) playbackError("The paired video could not be loaded.");
});
document.addEventListener("visibilitychange", () => {
  if (document.hidden) pause();
});
setInterval(refresh, 10000);

const bluetoothToggle = $("bluetooth-toggle");
const bluetoothPanel = $("bluetooth-panel");
const bluetoothPicker = $("bluetooth-device");
let audioDevices = [];
let audioBusy = false;

function showAudioDevices() {
  const selected = bluetoothPicker.value;
  bluetoothPicker.replaceChildren(...audioDevices.map(device =>
    new Option(device.name + (device.connected ? " (connected)" : ""), device.address)));
  if (audioDevices.some(device => device.address === selected)) bluetoothPicker.value = selected;
  if (!audioDevices.length) bluetoothPicker.append(new Option("No audio devices found", ""));
  updateAudioButtons();
}

function updateAudioButtons() {
  const selected = audioDevices.find(device => device.address === bluetoothPicker.value);
  bluetoothPicker.disabled = audioBusy || !audioDevices.length;
  $("bluetooth-scan").disabled = audioBusy;
  $("bluetooth-connect").disabled = audioBusy || !selected;
  $("bluetooth-connect").textContent = selected?.connected ? "Use for audio" : "Connect";
  $("bluetooth-disconnect").hidden = !selected?.connected;
  $("bluetooth-disconnect").disabled = audioBusy;
}

async function requestAudio(action) {
  if (audioBusy) return;
  audioBusy = true;
  updateAudioButtons();
  const address = bluetoothPicker.value;
  const status = $("bluetooth-status");
  const activity = {scan: "Scanning for Bluetooth Classic audio…", connect: "Connecting audio…", disconnect: "Disconnecting audio…"};
  status.textContent = activity[action] || "Checking Bluetooth audio…";
  try {
    const options = action ? {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action, address}),
    } : {};
    const response = await api("/api/bluetooth", {}, options);
    audioDevices = response.devices;
    showAudioDevices();
    const device = audioDevices.find(item => item.address === address);
    status.textContent = action === "connect" && device
      ? `Pi audio is routed to ${device.name}.`
      : action === "disconnect" ? "Audio device disconnected."
      : "Put your headphones in pairing mode, then scan.";
  } catch (error) {
    status.textContent = error.message;
    if (action) {
      try {
        audioDevices = (await api("/api/bluetooth")).devices;
        showAudioDevices();
      } catch {
        // Keep the original operation error visible.
      }
    }
  } finally {
    audioBusy = false;
    updateAudioButtons();
  }
}

function setAudioPanel(open) {
  bluetoothPanel.hidden = !open;
  bluetoothToggle.setAttribute("aria-expanded", open);
  if (open) requestAudio();
}

bluetoothToggle.addEventListener("click", () => setAudioPanel(bluetoothPanel.hidden));
bluetoothPicker.addEventListener("change", updateAudioButtons);
for (const action of ["scan", "connect", "disconnect"]) {
  $("bluetooth-" + action).addEventListener("click", () => requestAudio(action));
}
document.addEventListener("keydown", event => {
  if (event.key === "Escape" && !bluetoothPanel.hidden) {
    setAudioPanel(false);
    bluetoothToggle.focus();
  }
});

const captureToggle = $("capture-toggle");
const captureStatus = $("capture-status");
let captureState = "unknown";
let captureRequest = 0;
let changingCapture = false;

function showCapture({state, error}) {
  const previous = captureState;
  captureState = state;
  const labels = {
    stopped: "Capture stopped", starting: "Starting capture…",
    running: "Capture running", stopping: "Finishing recording…",
  };
  captureStatus.textContent = error || labels[state] || "Capture status unavailable";
  captureToggle.textContent = state === "running" || state === "starting" ? "Stop Capture" : "Start Capture";
  captureToggle.disabled = state === "unknown" || state === "stopping";
  if (previous !== state && previous !== "unknown" && state === "stopped") refresh();
}

async function refreshCapture() {
  if (changingCapture || document.hidden) return;
  const request = ++captureRequest;
  try {
    const state = await api("/api/capture");
    if (request === captureRequest) showCapture(state);
  } catch (error) {
    if (request === captureRequest) showCapture({state: "unknown", error: error.message});
  }
}

captureToggle.addEventListener("click", async () => {
  changingCapture = true;
  captureRequest++;
  captureToggle.disabled = true;
  try {
    showCapture(await api("/api/capture", {}, {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({action: captureState === "stopped" ? "start" : "stop"}),
    }));
  } catch (error) {
    message(error.message, true);
    showCapture({state: captureState});
  } finally {
    changingCapture = false;
  }
});
refreshCapture();
setInterval(refreshCapture, 2000);

for (const id of ["rms-chart", "accel-chart"]) $(id).addEventListener("click", event => {
  const canvas = $(id); if (!canvas.plotRange || !S.meta) return;
  const rect = canvas.getBoundingClientRect(), fraction = Math.max(0, Math.min(1, (event.clientX - rect.left - 46) / Math.max(1, rect.width - 64)));
  seek(canvas.plotRange[0] + fraction * (canvas.plotRange[1] - canvas.plotRange[0]));
});
