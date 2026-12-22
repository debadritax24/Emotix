const video = document.getElementById("webcam");
const previewImg = document.getElementById("preview-img");
const idleOverlay = document.getElementById("idle-overlay");
const faceBox = document.getElementById("face-box");
const reticleFrame = document.getElementById("reticle-frame");
const canvas = document.getElementById("snapshot-canvas");
const btnStart = document.getElementById("btn-start-cam");
const btnStop = document.getElementById("btn-stop-cam");
const btnSnap = document.getElementById("btn-snap");
const btnSnapLabel = document.getElementById("btn-snap-label");
const btnReset = document.getElementById("btn-reset");
const btnAudioToggle = document.getElementById("btn-audio-toggle");
const btnToggleSupport = document.getElementById("btn-toggle-support");
const errorBanner = document.getElementById("error-banner");
const fileInput = document.getElementById("file-input");

let stream = null;
let autoTimer = null;
let lastUploadedFile = null;
let currentEmotion = "Neutral";
let supportManuallyOpened = false;

// Lightweight Web Audio mood synthesizer
let audioCtx = null;
let synthTimer = null;
let isPlayingSynth = false;

const MOOD_SCALES = {
  Happy: { notes: [261.63, 329.63, 392.0, 523.25], stepMs: 420 },
  Sad: { notes: [220.0, 261.63, 329.63, 293.66], stepMs: 900 },
  Angry: { notes: [196.0, 233.08, 293.66, 261.63], stepMs: 750 },
  Fear: { notes: [246.94, 293.66, 369.99, 329.63], stepMs: 820 },
  Surprise: { notes: [293.66, 369.99, 440.0, 587.33], stepMs: 460 },
  Disgust: { notes: [220.0, 277.18, 329.63, 440.0], stepMs: 680 },
  Neutral: { notes: [261.63, 293.66, 392.0, 440.0], stepMs: 700 },
};

function showError(msg) {
  errorBanner.textContent = msg;
  errorBanner.classList.remove("hidden");
}

function clearError() {
  errorBanner.textContent = "";
  errorBanner.classList.add("hidden");
}

btnStart.addEventListener("click", async () => {
  clearError();
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    showError("Camera API unavailable here. Use localhost/HTTPS or click 'Upload Photo'.");
    return;
  }
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true });
    lastUploadedFile = null;
    previewImg.classList.add("hidden");
    video.classList.remove("hidden");
    idleOverlay.classList.add("hidden");
    faceBox.classList.add("hidden");
    video.srcObject = stream;
    btnStart.classList.add("hidden");
    btnStop.classList.remove("hidden");
    document.getElementById("status-text").textContent = "Scanning Live Feed";

    video.onloadeddata = () => {
      captureAndPredict();
    };
    if (autoTimer) clearInterval(autoTimer);
    autoTimer = setInterval(captureAndPredict, 1500);
  } catch (err) {
    showError("Could not access camera (" + err.message + "). You can still use 'Upload Photo'.");
  }
});

btnStop.addEventListener("click", () => {
  if (autoTimer) clearInterval(autoTimer);
  if (stream) stream.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  btnStop.classList.add("hidden");
  btnStart.classList.remove("hidden");
  idleOverlay.classList.remove("hidden");
  faceBox.classList.add("hidden");
  document.getElementById("status-text").textContent = "Scanner Paused";
});

btnSnap.addEventListener("click", async () => {
  clearError();
  if (stream && video.videoWidth) {
    await captureAndPredict();
    return;
  }
  if (lastUploadedFile) {
    await uploadAndPredict(lastUploadedFile);
    return;
  }
  fileInput.click();
});

btnReset.addEventListener("click", async () => {
  clearError();
  await fetch("/api/reset", { method: "POST" });
  document.getElementById("wellness-summary").textContent = "Window samples: 0/10 · Distress ratio: 0%";
  document.getElementById("wellness-badge").textContent = "Balanced";
  document.getElementById("distress-fill").style.width = "0%";
  document.getElementById("distress-fill").style.background = "var(--mint)";
  document.getElementById("recent-chips").innerHTML = "";
  supportManuallyOpened = false;
  document.getElementById("wellness-alert").classList.add("hidden");
});

btnToggleSupport.addEventListener("click", () => {
  const alertBox = document.getElementById("wellness-alert");
  supportManuallyOpened = alertBox.classList.contains("hidden");
  alertBox.classList.toggle("hidden");
  btnToggleSupport.textContent = supportManuallyOpened
    ? "Hide Support Resources"
    : "View Support Resources";
});

btnAudioToggle.addEventListener("click", () => {
  if (isPlayingSynth) {
    stopMoodSynth();
  } else {
    startMoodSynth();
  }
});

fileInput.addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  clearError();
  lastUploadedFile = file;

  if (autoTimer) clearInterval(autoTimer);
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    video.srcObject = null;
    btnStop.classList.add("hidden");
    btnStart.classList.remove("hidden");
  }

  previewImg.src = URL.createObjectURL(file);
  previewImg.classList.remove("hidden");
  video.classList.add("hidden");
  idleOverlay.classList.add("hidden");
  faceBox.classList.add("hidden");

  await uploadAndPredict(file);
});

async function uploadAndPredict(file) {
  btnSnapLabel.textContent = "Analyzing...";
  try {
    const form = new FormData();
    form.append("image", file);
    const res = await fetch("/api/predict", { method: "POST", body: form });
    const data = await res.json();
    if (!res.ok) {
      showError(data.error || "Prediction failed.");
      return;
    }
    renderResult(data, previewImg.naturalWidth, previewImg.naturalHeight);
  } catch (err) {
    showError("Network error while analyzing image: " + err.message);
  } finally {
    btnSnapLabel.textContent = "Analyze Frame";
  }
}

async function captureAndPredict() {
  if (!video.videoWidth || !video.videoHeight) return;
  btnSnapLabel.textContent = "Analyzing...";
  try {
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    const image_base64 = canvas.toDataURL("image/jpeg", 0.85);

    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image_base64 }),
    });
    const data = await res.json();
    if (!res.ok) {
      showError(data.error || "Frame analysis failed.");
      return;
    }
    renderResult(data, video.videoWidth, video.videoHeight);
  } catch (err) {
    showError("Network error while analyzing frame: " + err.message);
  } finally {
    btnSnapLabel.textContent = "Analyze Frame";
  }
}

function renderFaceBox(face, srcW, srcH) {
  if (!face || !srcW || !srcH) {
    faceBox.classList.add("hidden");
    return;
  }
  const boxW = reticleFrame.clientWidth;
  const boxH = reticleFrame.clientHeight;
  const scale = Math.max(boxW / srcW, boxH / srcH);
  const offsetX = (boxW - srcW * scale) / 2;
  const offsetY = (boxH - srcH * scale) / 2;

  faceBox.style.left = `${face.x * scale + offsetX}px`;
  faceBox.style.top = `${face.y * scale + offsetY}px`;
  faceBox.style.width = `${face.width * scale}px`;
  faceBox.style.height = `${face.height * scale}px`;
  faceBox.classList.remove("hidden");
}

function renderResult(data, srcW, srcH) {
  const { prediction, actions } = data;
  currentEmotion = prediction.emotion;
  const pctText = `${(prediction.confidence * 100).toFixed(1)}%`;

  document.getElementById("status-text").textContent = "Emotion Matched";
  document.getElementById("pred-confidence").textContent = pctText;
  document.getElementById("pred-emoji").textContent = prediction.emoji;
  document.getElementById("pred-emotion").textContent = prediction.emotion;
  document.getElementById("pred-mode").textContent = `Mode: ${prediction.mode}`;

  renderFaceBox(prediction.face, srcW, srcH);

  ["step-face", "step-cnn", "step-sync"].forEach((id) => {
    document.getElementById(id).classList.add("done");
  });
  document.getElementById("step-face-sub").textContent = "Completed";
  document.getElementById("step-cnn-sub").textContent = "Completed";
  document.getElementById("step-sync-sub").textContent = "Completed";

  document.querySelectorAll(".bar-row").forEach((row) => {
    const label = row.dataset.label;
    const pct = ((prediction.probabilities[label] || 0) * 100).toFixed(1);
    row.querySelector(".bar-fill").style.width = `${pct}%`;
    row.querySelector(".bar-pct").textContent = `${pct}%`;
  });

  // Update Music Engine
  const music = actions.recommended_music;
  document.getElementById("music-genre").textContent = music.genre;
  document.getElementById("music-vibe").textContent = music.vibe;
  const trackList = document.getElementById("track-list");
  trackList.innerHTML = "";
  music.tracks.forEach((t) => {
    const q = encodeURIComponent(`${t.title} ${t.artist}`);
    const li = document.createElement("li");
    li.innerHTML = `
      <span><strong>${t.title}</strong> — ${t.artist}</span>
      <span class="track-actions">
        <span class="bpm-tag">${t.bpm} BPM</span>
        <a class="track-link" href="https://music.youtube.com/search?q=${q}" target="_blank" rel="noopener noreferrer">Play ↗</a>
      </span>`;
    trackList.appendChild(li);
  });

  if (isPlayingSynth) {
    stopMoodSynth();
    startMoodSynth();
  }

  // Update Wellness Monitor
  const wm = actions.wellness_monitor;
  const cap = wm.window_capacity || 10;
  const ratioPct = Math.round(wm.distress_ratio * 100);
  document.getElementById("wellness-summary").textContent =
    `Window samples: ${wm.window_samples}/${cap} · Distress ratio: ${ratioPct}%`;

  const fill = document.getElementById("distress-fill");
  fill.style.width = `${ratioPct}%`;
  fill.style.background =
    wm.alert_triggered ? "var(--danger)" : ratioPct >= 40 ? "var(--amber)" : "var(--mint)";

  const badge = document.getElementById("wellness-badge");
  badge.textContent = wm.alert_triggered
    ? "Check-In Active"
    : ratioPct >= 40
    ? "Elevated"
    : "Balanced";

  const chips = document.getElementById("recent-chips");
  chips.innerHTML = "";
  (wm.recent_emotions || []).forEach((emo) => {
    const span = document.createElement("span");
    const isDistress = ["Sad", "Fear", "Angry"].includes(emo);
    span.className = "chip" + (isDistress ? " is-distress" : "");
    span.textContent = emo;
    chips.appendChild(span);
  });

  const alertBox = document.getElementById("wellness-alert");
  if (wm.alert_triggered && wm.support) {
    alertBox.classList.remove("hidden");
    document.getElementById("alert-title").textContent = wm.support.title;
    document.getElementById("alert-message").textContent = wm.support.message;
    document.getElementById("alert-breathing").textContent = wm.support.breathing_prompt;
    const helplines = document.getElementById("alert-helplines");
    helplines.innerHTML = "";
    wm.support.helplines.forEach((h) => {
      const li = document.createElement("li");
      li.textContent = `${h.region}: ${h.contact}`;
      helplines.appendChild(li);
    });
  } else if (!supportManuallyOpened) {
    alertBox.classList.add("hidden");
  }
}

function startMoodSynth() {
  const AudioContext = window.AudioContext || window.webkitAudioContext;
  if (!AudioContext) {
    showError("Web Audio is not supported in this browser.");
    return;
  }
  if (!audioCtx) audioCtx = new AudioContext();
  if (audioCtx.state === "suspended") audioCtx.resume();

  const scale = MOOD_SCALES[currentEmotion] || MOOD_SCALES.Neutral;
  let step = 0;

  const playNote = () => {
    const now = audioCtx.currentTime;
    const osc = audioCtx.createOscillator();
    const gain = audioCtx.createGain();
    osc.type = "sine";
    osc.frequency.setValueAtTime(scale.notes[step % scale.notes.length], now);
    gain.gain.setValueAtTime(0.001, now);
    gain.gain.exponentialRampToValueAtTime(0.07, now + 0.08);
    gain.gain.exponentialRampToValueAtTime(0.001, now + scale.stepMs / 1000);
    osc.connect(gain);
    gain.connect(audioCtx.destination);
    osc.start(now);
    osc.stop(now + scale.stepMs / 1000 + 0.02);
    step++;
  };

  playNote();
  synthTimer = setInterval(playNote, scale.stepMs);
  isPlayingSynth = true;
  btnAudioToggle.textContent = `■ Stop (${currentEmotion})`;
}

function stopMoodSynth() {
  if (synthTimer) clearInterval(synthTimer);
  synthTimer = null;
  isPlayingSynth = false;
  btnAudioToggle.textContent = "▶ Play Mood Synth";
}
