const tabCamera = document.getElementById("tab-camera");
const tabUpload = document.getElementById("tab-upload");
const panelCamera = document.getElementById("panel-camera");
const panelUpload = document.getElementById("panel-upload");

const video = document.getElementById("webcam");
const canvas = document.getElementById("snapshot-canvas");
const btnStart = document.getElementById("btn-start-cam");
const btnStop = document.getElementById("btn-stop-cam");
const btnSnap = document.getElementById("btn-snap");
const btnReset = document.getElementById("btn-reset");
const fileInput = document.getElementById("file-input");
const previewImg = document.getElementById("preview-img");

let stream = null;
let autoTimer = null;

tabCamera.addEventListener("click", () => {
  tabCamera.classList.add("active");
  tabUpload.classList.remove("active");
  panelCamera.classList.remove("hidden");
  panelUpload.classList.add("hidden");
});

tabUpload.addEventListener("click", () => {
  tabUpload.classList.add("active");
  tabCamera.classList.remove("active");
  panelUpload.classList.remove("hidden");
  panelCamera.classList.add("hidden");
});

btnStart.addEventListener("click", async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: true });
    video.srcObject = stream;
    btnStart.disabled = true;
    btnStop.disabled = false;
    btnSnap.disabled = false;
    autoTimer = setInterval(captureAndPredict, 1500);
  } catch (err) {
    alert("Could not access camera: " + err.message);
  }
});

btnStop.addEventListener("click", () => {
  if (autoTimer) clearInterval(autoTimer);
  if (stream) stream.getTracks().forEach((t) => t.stop());
  video.srcObject = null;
  btnStart.disabled = false;
  btnStop.disabled = true;
  btnSnap.disabled = true;
});

btnSnap.addEventListener("click", captureAndPredict);

btnReset.addEventListener("click", async () => {
  await fetch("/api/reset", { method: "POST" });
  document.getElementById("wellness-summary").textContent = "Window samples: 0 | Distress ratio: 0%";
  document.getElementById("wellness-alert").classList.add("hidden");
});

fileInput.addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  previewImg.src = URL.createObjectURL(file);
  previewImg.classList.remove("hidden");

  const form = new FormData();
  form.append("image", file);
  const res = await fetch("/api/predict", { method: "POST", body: form });
  const data = await res.json();
  if (res.ok) renderResult(data);
});

async function captureAndPredict() {
  if (!video.videoWidth) return;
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
  if (res.ok) renderResult(data);
}

function renderResult(data) {
  const { prediction, actions } = data;
  document.getElementById("pred-emoji").textContent = prediction.emoji;
  document.getElementById("pred-emotion").textContent = prediction.emotion;
  document.getElementById("pred-meta").textContent =
    `Confidence: ${(prediction.confidence * 100).toFixed(1)}% | Mode: ${prediction.mode}`;

  document.querySelectorAll(".bar-row").forEach((row) => {
    const label = row.dataset.label;
    const pct = ((prediction.probabilities[label] || 0) * 100).toFixed(1);
    row.querySelector(".bar-fill").style.width = `${pct}%`;
    row.querySelector(".bar-pct").textContent = `${pct}%`;
  });

  const music = actions.recommended_music;
  document.getElementById("music-vibe").textContent = `${music.vibe} (${music.genre})`;
  const trackList = document.getElementById("track-list");
  trackList.innerHTML = "";
  music.tracks.forEach((t) => {
    const li = document.createElement("li");
    li.innerHTML = `<span><strong>${t.title}</strong> — ${t.artist}</span><span>${t.bpm} BPM</span>`;
    trackList.appendChild(li);
  });

  const wm = actions.wellness_monitor;
  document.getElementById("wellness-summary").textContent =
    `Window samples: ${wm.window_samples} | Distress ratio: ${(wm.distress_ratio * 100).toFixed(0)}%`;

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
  } else {
    alertBox.classList.add("hidden");
  }
}
