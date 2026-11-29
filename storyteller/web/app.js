// Story Pictures: records the parent's voice in short chunks, sends each chunk
// to the server, and shows pictures as the server pushes them back.
"use strict";

// Chunks end at a natural pause so words aren't cut in half.
const MIN_CHUNK_MS = 4000;   // never cut before this
const MAX_CHUNK_MS = 9000;   // always cut by this
const PAUSE_MS = 350;        // this much quiet after MIN_CHUNK_MS ends a chunk
const QUIET_LEVEL = 0.02;    // RMS below this counts as quiet
const SPEECH_LEVEL = 0.035;  // a chunk must reach this somewhere or it's skipped as silence

const $ = (id) => document.getElementById(id);
const ui = {
  stage: document.querySelector(".stage"),
  picA: $("picA"), picB: $("picB"), caption: $("caption"),
  strip: $("strip"), status: $("status"), mic: $("micBtn"),
  wordsBtn: $("wordsBtn"), words: $("words"), transcript: $("transcript"),
  typeForm: $("typeForm"), typeInput: $("typeInput"), newBtn: $("newBtn"), toast: $("toast"),
};

let sessionId = null;
let events = null;
let stream = null;
let audioCtx = null;
let analyser = null;
let recording = false;
let wakeLock = null;
let frontPic = ui.picA;
let pictures = [];
let viewing = null; // null = follow the newest picture

// ---------------------------------------------------------------- session + events

async function login() {
  const code = prompt("Enter the access code for this app:");
  if (code === null) throw new Error("No access code");
  const res = await fetch("/api/login", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ code }),
  });
  if (!res.ok) { toast("That code didn't work."); throw new Error("Wrong access code"); }
}

async function ensureSession() {
  if (sessionId) return sessionId;
  let res = await fetch("/api/sessions", { method: "POST" });
  if (res.status === 401) {
    await login();
    res = await fetch("/api/sessions", { method: "POST" });
  }
  if (!res.ok) throw new Error("Could not start a story session");
  sessionId = (await res.json()).id;
  connectEvents();
  return sessionId;
}

function connectEvents() {
  if (events) events.close();
  events = new EventSource(`/api/sessions/${sessionId}/events`);
  events.onmessage = (e) => handleEvent(JSON.parse(e.data));
  // EventSource reconnects by itself; the "hello" event re-syncs pictures.
}

function handleEvent(ev) {
  switch (ev.type) {
    case "hello":
      for (const p of ev.pictures) if (!pictures.some((q) => q.number === p.number)) addPicture(p, false);
      break;
    case "picture": addPicture(ev, true); break;
    case "transcript": addTranscript(ev.text); break;
    case "status": setStatus(ev.state); break;
    case "error": toast(ev.message); break;
  }
}

// ---------------------------------------------------------------- pictures

function addPicture(p, animate) {
  pictures.push(p);
  const thumb = document.createElement("button");
  thumb.type = "button";
  thumb.dataset.number = p.number;
  thumb.setAttribute("aria-label", `Picture ${p.number}${p.caption ? ": " + p.caption : ""}`);
  const img = document.createElement("img");
  img.src = p.url; img.alt = "";
  thumb.append(img);
  thumb.addEventListener("click", () => {
    const newest = pictures[pictures.length - 1].number;
    viewing = p.number === newest ? null : p.number;
    showPicture(p);
  });
  ui.strip.append(thumb);
  if (viewing === null) {
    showPicture(p);
    thumb.scrollIntoView({ behavior: animate ? "smooth" : "auto", inline: "end", block: "nearest" });
  }
}

function showPicture(p) {
  const back = frontPic === ui.picA ? ui.picB : ui.picA;
  back.onload = () => {
    back.classList.add("show");
    frontPic.classList.remove("show");
    frontPic = back;
    ui.stage.classList.add("has-pic");
  };
  back.alt = p.caption || "Story picture";
  back.src = p.url;
  ui.caption.classList.remove("show");
  if (p.caption) {
    setTimeout(() => { ui.caption.textContent = p.caption; ui.caption.classList.add("show"); }, 400);
  }
  for (const b of ui.strip.children) b.setAttribute("aria-current", String(Number(b.dataset.number) === p.number));
}

// ---------------------------------------------------------------- transcript + status

function addTranscript(text) {
  const para = document.createElement("p");
  para.textContent = text;
  ui.transcript.append(para);
  ui.transcript.scrollTop = ui.transcript.scrollHeight;
}

const STATUS_TEXT = { listening: "Listening", thinking: "Listening…", drawing: "Drawing…" };
function setStatus(state) {
  if (!recording && state === "listening") { ui.status.hidden = true; return; }
  ui.status.hidden = false;
  ui.status.dataset.state = state;
  ui.status.textContent = STATUS_TEXT[state] || state;
}

let toastTimer = null;
function toast(msg) {
  ui.toast.textContent = msg;
  ui.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (ui.toast.hidden = true), 3500);
}

// ---------------------------------------------------------------- microphone

function pickMime() {
  const options = ["audio/mp4", "audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus"];
  return options.find((m) => window.MediaRecorder && MediaRecorder.isTypeSupported(m)) || "";
}

function extFor(mime) {
  if (mime.includes("mp4")) return "mp4";
  if (mime.includes("ogg")) return "ogg";
  return "webm";
}

function currentLevel(buf) {
  analyser.getFloatTimeDomainData(buf);
  let sum = 0;
  for (let i = 0; i < buf.length; i++) sum += buf[i] * buf[i];
  return Math.sqrt(sum / buf.length);
}

async function startRecording() {
  await ensureSession();
  stream = await navigator.mediaDevices.getUserMedia({
    audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true },
  });
  audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  await audioCtx.resume();
  analyser = audioCtx.createAnalyser();
  analyser.fftSize = 1024;
  audioCtx.createMediaStreamSource(stream).connect(analyser);

  recording = true;
  ui.mic.classList.add("on");
  ui.mic.setAttribute("aria-label", "Stop the story");
  setStatus("listening");
  requestWakeLock();
  recordChunk();
}

function recordChunk() {
  if (!recording) return;
  const mime = pickMime();
  const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
  const parts = [];
  const buf = new Float32Array(analyser.fftSize);
  const started = performance.now();
  let quietSince = null;
  let peak = 0;

  rec.ondataavailable = (e) => { if (e.data && e.data.size) parts.push(e.data); };
  rec.onstop = () => {
    clearInterval(timer);
    ui.mic.style.setProperty("--level", 1);
    recordChunk(); // start the next chunk immediately to keep gaps tiny
    if (peak >= SPEECH_LEVEL && parts.length) {
      const type = rec.mimeType || mime || "audio/mp4";
      upload(new Blob(parts, { type }), type);
    }
  };

  const timer = setInterval(() => {
    const level = currentLevel(buf);
    peak = Math.max(peak, level);
    ui.mic.style.setProperty("--level", (1 + Math.min(level * 6, 0.35)).toFixed(3));
    const now = performance.now();
    quietSince = level < QUIET_LEVEL ? quietSince ?? now : null;
    const elapsed = now - started;
    const pauseHere = elapsed > MIN_CHUNK_MS && quietSince !== null && now - quietSince > PAUSE_MS;
    if (!recording || elapsed > MAX_CHUNK_MS || pauseHere) {
      if (rec.state !== "inactive") rec.stop();
    }
  }, 50);

  rec.start();
}

async function upload(blob, type) {
  const form = new FormData();
  form.append("audio", blob, `chunk.${extFor(type)}`);
  try {
    const res = await fetch(`/api/sessions/${sessionId}/audio`, { method: "POST", body: form });
    if (!res.ok) throw new Error(res.status);
  } catch {
    toast("Connection hiccup. Still listening.");
  }
}

function stopRecording() {
  recording = false; // the running chunk finishes, uploads, and no new one starts
  ui.mic.classList.remove("on");
  ui.mic.setAttribute("aria-label", "Start the story");
  setTimeout(() => {
    if (stream) stream.getTracks().forEach((t) => t.stop());
    if (audioCtx) audioCtx.close();
    stream = audioCtx = analyser = null;
  }, 200);
  releaseWakeLock();
  setStatus("listening");
}

// Keep the screen awake during the story.
async function requestWakeLock() {
  try { wakeLock = await navigator.wakeLock?.request("screen"); } catch { /* not supported */ }
}
function releaseWakeLock() { wakeLock?.release?.(); wakeLock = null; }
document.addEventListener("visibilitychange", () => {
  if (document.visibilityState === "visible" && recording) requestWakeLock();
});

// ---------------------------------------------------------------- controls

ui.mic.addEventListener("click", async () => {
  if (recording) return stopRecording();
  if (!navigator.mediaDevices?.getUserMedia) {
    toast("The microphone needs a secure (https) connection. See the README.");
    return;
  }
  try {
    await startRecording();
  } catch (err) {
    recording = false;
    ui.mic.classList.remove("on");
    if (String(err.message).includes("access code")) return; // login() already explained
    toast(err.name === "NotAllowedError" ? "Please allow the microphone to tell a story." : "Couldn't start the microphone.");
  }
});

ui.wordsBtn.addEventListener("click", () => {
  const open = ui.words.hidden;
  ui.words.hidden = !open;
  ui.wordsBtn.setAttribute("aria-expanded", String(open));
});

ui.typeForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const text = ui.typeInput.value.trim();
  if (!text) return;
  ui.typeInput.value = "";
  await ensureSession();
  await fetch(`/api/sessions/${sessionId}/text`, {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ text }),
  });
});

ui.newBtn.addEventListener("click", () => {
  if (pictures.length && !confirm("Start a new story? These pictures will be cleared.")) return;
  if (recording) stopRecording();
  if (events) events.close();
  sessionId = null; events = null; pictures = []; viewing = null;
  ui.strip.replaceChildren(); ui.transcript.replaceChildren();
  ui.picA.classList.remove("show"); ui.picB.classList.remove("show");
  ui.caption.classList.remove("show");
  ui.stage.classList.remove("has-pic");
});
