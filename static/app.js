(() => {
  "use strict";

  const EMOTIONS = [
    "Angry",
    "Disgust",
    "Fear",
    "Happy",
    "Neutral",
    "Sad",
    "Surprise",
  ];

  const EXPRESSION_COLORS = {
    Angry: "#E26D75",
    Disgust: "#87BF6F",
    Fear: "#A78BFA",
    Happy: "#5FD6A3",
    Neutral: "#8696A0",
    Sad: "#6CA0DC",
    Surprise: "#E5B567",
  };

  const PREFS_STORAGE_KEY = "emotix.prefs.v1";

  const VIEW_META = {
    overview: {
      title: "Overview",
      subtitle: "Workspace summary, model readiness, and direct launchers for optical facial-expression analysis",
    },
    upload: {
      title: "Image Analysis",
      subtitle: "Static portrait and frame inspection with Haar ROI detection and 7-class CNN scoring",
    },
    live: {
      title: "Live Detection",
      subtitle: "Consent-gated webcam analysis with transient in-memory frame evaluation",
    },
    analytics: {
      title: "Session Analytics",
      subtitle: "Observed predictions, confidence progression, and on-disk model telemetry",
    },
    settings: {
      title: "Settings",
      subtitle: "Client preferences, camera permissions, and read-only inference specification",
    },
  };

  const state = {
    activeView: "overview",
    stream: null,
    pollTimer: null,
    isPaused: false,
    isPredictingLive: false,
    cameraConsentGranted: false,
    uploadedFile: null,
    uploadObjectUrl: null,
    galleryObjectUrls: [],
    lastUploadPrediction: null,
    lastLiveFace: null,
    lastHealth: null,
    lastStats: null,
    toastTimer: null,
  };

  // Shared DOM references
  const navButtons = document.querySelectorAll(".nav-item[data-view]");
  const views = document.querySelectorAll(".view");
  const pageTitle = document.getElementById("page-title");
  const pageSubtitle = document.getElementById("page-subtitle");
  const sideNav = document.getElementById("side-nav");
  const mobileMenuBtn = document.getElementById("btn-mobile-menu");
  const toastEl = document.getElementById("app-toast");

  const prefConsent = document.getElementById("pref-consent");
  const prefInterval = document.getElementById("pref-interval");
  const prefBbox = document.getElementById("pref-bbox");
  const toggleBboxLive = document.getElementById("toggle-bbox-live");

  function showToast(message, tone = "neutral") {
    if (!toastEl) return;
    if (state.toastTimer) clearTimeout(state.toastTimer);
    toastEl.textContent = message;
    toastEl.className = "toast";
    if (tone === "success") toastEl.classList.add("is-success");
    if (tone === "error") toastEl.classList.add("is-error");
    state.toastTimer = setTimeout(() => {
      toastEl.classList.add("hidden");
    }, 3200);
  }

  async function parseJsonSafe(res) {
    try {
      return await res.json();
    } catch {
      return null;
    }
  }

  // Preferences persistence
  function loadPrefs() {
    try {
      const raw = window.localStorage.getItem(PREFS_STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw);
      if (typeof parsed.consent === "boolean") prefConsent.checked = parsed.consent;
      if (["1000", "1500", "2500"].includes(String(parsed.interval))) {
        prefInterval.value = String(parsed.interval);
      }
      if (typeof parsed.bbox === "boolean") {
        prefBbox.checked = parsed.bbox;
        toggleBboxLive.checked = parsed.bbox;
      }
    } catch {
      // Ignore storage errors in private browsing modes
    }
  }

  function savePrefs() {
    try {
      window.localStorage.setItem(
        PREFS_STORAGE_KEY,
        JSON.stringify({
          consent: prefConsent.checked,
          interval: prefInterval.value,
          bbox: prefBbox.checked,
        })
      );
    } catch {
      // Ignore storage errors
    }
  }

  function syncBboxPreference(checked) {
    prefBbox.checked = checked;
    toggleBboxLive.checked = checked;
    savePrefs();
    redrawOverlays();
  }

  prefBbox.addEventListener("change", () => syncBboxPreference(prefBbox.checked));
  toggleBboxLive.addEventListener("change", () => syncBboxPreference(toggleBboxLive.checked));

  // Navigation & Views
  function switchView(viewName) {
    if (!VIEW_META[viewName]) viewName = "overview";
    const previousView = state.activeView;
    if (previousView === "live" && viewName !== "live" && state.stream) {
      stopCamera();
      showToast("Webcam stream stopped on navigation.");
    }

    state.activeView = viewName;
    navButtons.forEach((btn) =>
      btn.classList.toggle("active", btn.dataset.view === viewName)
    );
    views.forEach((v) => v.classList.toggle("active", v.id === `view-${viewName}`));
    pageTitle.textContent = VIEW_META[viewName].title;
    pageSubtitle.textContent = VIEW_META[viewName].subtitle;

    if (window.location.hash !== `#${viewName}`) {
      history.replaceState(null, "", `#${viewName}`);
    }
    if (window.innerWidth <= 860) {
      sideNav.classList.add("collapsed");
      mobileMenuBtn.setAttribute("aria-expanded", "false");
    }
    requestAnimationFrame(redrawOverlays);
  }

  navButtons.forEach((btn) =>
    btn.addEventListener("click", () => switchView(btn.dataset.view))
  );
  document.querySelectorAll("[data-jump]").forEach((btn) =>
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      switchView(btn.dataset.jump);
    })
  );
  mobileMenuBtn.addEventListener("click", () => {
    const isCollapsed = sideNav.classList.toggle("collapsed");
    mobileMenuBtn.setAttribute("aria-expanded", String(!isCollapsed));
  });

  // System Health Polling (stateless readiness check)
  const systemDot = document.getElementById("system-dot");
  const systemStatusText = document.getElementById("system-status-text");

  async function refreshHealth() {
    try {
      const res = await fetch("/api/health", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await parseJsonSafe(res);
      if (!data) throw new Error("Invalid health payload");
      state.lastHealth = data;
      systemDot.className = "status-dot online";
      systemStatusText.textContent = "System Online";
    } catch {
      systemDot.className = "status-dot offline";
      systemStatusText.textContent = "System Unavailable";
    }
  }

  window.addEventListener("online", refreshHealth);
  window.addEventListener("offline", () => {
    systemDot.className = "status-dot offline";
    systemStatusText.textContent = "Browser Offline";
  });

  // Genuine Haar Face ROI Overlay
  function drawFaceOverlay(canvas, mediaEl, face) {
    const ctx = canvas.getContext("2d");
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    canvas.width = Math.round(rect.width);
    canvas.height = Math.round(rect.height);
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    if (!face || !prefBbox.checked) return;

    const srcW = mediaEl.videoWidth || mediaEl.naturalWidth;
    const srcH = mediaEl.videoHeight || mediaEl.naturalHeight;
    if (!srcW || !srcH) return;

    // object-fit: contain projection
    const scale = Math.min(canvas.width / srcW, canvas.height / srcH);
    const offsetX = (canvas.width - srcW * scale) / 2;
    const offsetY = (canvas.height - srcH * scale) / 2;

    const x = face.x * scale + offsetX;
    const y = face.y * scale + offsetY;
    const w = face.width * scale;
    const h = face.height * scale;

    ctx.strokeStyle = "rgba(95, 214, 163, 0.45)";
    ctx.lineWidth = 1;
    ctx.strokeRect(x, y, w, h);

    // Optical corner brackets
    const corner = Math.min(14, w * 0.22, h * 0.22);
    ctx.strokeStyle = "#5FD6A3";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(x, y + corner); ctx.lineTo(x, y); ctx.lineTo(x + corner, y);
    ctx.moveTo(x + w - corner, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + corner);
    ctx.moveTo(x, y + h - corner); ctx.lineTo(x, y + h); ctx.lineTo(x + corner, y + h);
    ctx.moveTo(x + w - corner, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - corner);
    ctx.stroke();

    // Compact pixel ROI label
    const tag = `ROI ${face.width}x${face.height}`;
    ctx.font = '600 11px "JetBrains Mono", monospace';
    const textW = ctx.measureText(tag).width;
    const boxY = y > 22 ? y - 20 : y + 4;
    ctx.fillStyle = "rgba(9, 13, 16, 0.85)";
    ctx.fillRect(x, boxY, textW + 10, 16);
    ctx.fillStyle = "#5FD6A3";
    ctx.fillText(tag, x + 5, boxY + 12);
  }

  function clearCanvas(canvas) {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  // Shared Ranked Probability Bar Renderer
  function computeMargin(probabilities, topEmotion) {
    const entries = EMOTIONS.map((label) => ({
      label,
      prob: Number(probabilities[label] || 0),
    })).sort((a, b) => b.prob - a.prob);
    const runnerUp = entries.find((item) => item.label !== topEmotion) || entries[1];
    const topScore = Number(probabilities[topEmotion] || entries[0]?.prob || 0);
    const diffPts = ((topScore - (runnerUp ? runnerUp.prob : 0)) * 100).toFixed(1);
    return { entries, runnerUp, diffPts };
  }

  function renderRankedProbabilityBars(containerId, attrKey, pred) {
    const container = document.getElementById(containerId);
    if (!container) return;

    const rowMap = new Map();
    container.querySelectorAll(`[${attrKey}]`).forEach((row) => {
      rowMap.set(row.getAttribute(attrKey), row);
    });

    const probs = pred ? pred.probabilities || {} : {};
    const ordered = pred
      ? [...EMOTIONS].sort((a, b) => (probs[b] || 0) - (probs[a] || 0))
      : EMOTIONS;

    ordered.forEach((label) => {
      const row = rowMap.get(label);
      if (!row) return;
      const pctNum = pred ? (probs[label] || 0) * 100 : 0;
      row.classList.toggle("is-top", Boolean(pred && label === pred.emotion));
      row.querySelector(".bar-fill").style.width = `${pctNum.toFixed(1)}%`;
      row.querySelector(".bar-val").textContent = `${pctNum.toFixed(1)}%`;
      container.appendChild(row);
    });
  }

  // Live Detection Controls
  const liveStage = document.getElementById("live-stage");
  const liveVideo = document.getElementById("live-video");
  const liveOverlay = document.getElementById("live-overlay");
  const liveCapture = document.getElementById("live-capture");
  const liveConsentGate = document.getElementById("live-consent-gate");
  const liveStatusOverlay = document.getElementById("live-status-overlay");
  const liveOverlayTitle = document.getElementById("live-overlay-title");
  const liveOverlayDesc = document.getElementById("live-overlay-desc");
  const btnRetryCam = document.getElementById("btn-retry-camera");
  const liveNoFaceBanner = document.getElementById("live-noface-banner");
  const liveStatePill = document.getElementById("live-state-pill");
  const btnCamStart = document.getElementById("btn-cam-start");
  const btnCamPause = document.getElementById("btn-cam-pause");
  const btnCamStop = document.getElementById("btn-cam-stop");
  const btnCamOnce = document.getElementById("btn-cam-once");
  const btnGrantCam = document.getElementById("btn-grant-camera");

  function setLiveOverlay(title, desc, showRetry = false) {
    liveOverlayTitle.textContent = title;
    liveOverlayDesc.textContent = desc;
    btnRetryCam.classList.toggle("hidden", !showRetry);
    liveStatusOverlay.classList.remove("hidden");
  }

  function setLiveBadge(text, stateClass = "") {
    liveStatePill.textContent = text;
    liveStatePill.className = stateClass ? `inline-status ${stateClass}` : "inline-status";
    const ovBadge = document.getElementById("ov-cam-badge");
    if (ovBadge) {
      ovBadge.textContent = text === "Idle" ? "Camera Idle" : `Camera ${text}`;
      ovBadge.className = stateClass ? `inline-status ${stateClass}` : "inline-status";
    }
  }

  async function startCamera() {
    if (prefConsent.checked && !state.cameraConsentGranted) {
      liveConsentGate.classList.remove("hidden");
      return;
    }
    liveConsentGate.classList.add("hidden");
    liveNoFaceBanner.classList.add("hidden");
    setLiveBadge("Initializing");
    setLiveOverlay("Initializing Camera...", "Requesting browser camera access.", false);

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      setLiveBadge("Unavailable", "is-warn");
      setLiveOverlay(
        "Camera API Unavailable",
        "Use localhost, 127.0.0.1, or HTTPS to allow webcam capture.",
        false
      );
      return;
    }

    try {
      const acquiredStream = await navigator.mediaDevices.getUserMedia({ video: true });
      if (state.activeView !== "live") {
        acquiredStream.getTracks().forEach((t) => t.stop());
        setLiveBadge("Idle");
        return;
      }
      state.stream = acquiredStream;
      state.isPaused = false;
      liveVideo.srcObject = state.stream;
      await liveVideo.play().catch(() => {});
      liveStatusOverlay.classList.add("hidden");
      setLiveBadge("Streaming", "is-active");

      btnCamStart.disabled = true;
      btnCamPause.disabled = false;
      btnCamPause.textContent = "Pause";
      btnCamStop.disabled = false;
      btnCamOnce.disabled = false;

      if (liveVideo.readyState >= 2) {
        captureLiveFrame();
      } else {
        liveVideo.addEventListener("loadeddata", () => captureLiveFrame(), { once: true });
      }
      restartLivePolling();
      checkCameraPermission();
    } catch (err) {
      const denied = err.name === "NotAllowedError" || err.name === "PermissionDeniedError";
      setLiveBadge(denied ? "Denied" : "Error", "is-warn");
      setLiveOverlay(
        denied ? "Camera Permission Denied" : "Could Not Access Camera",
        denied
          ? "Allow camera permission in your browser site settings, then select Retry Camera."
          : err.message,
        true
      );
      checkCameraPermission();
    }
  }

  function togglePauseCamera() {
    if (!state.stream) return;
    if (!state.isPaused) {
      state.isPaused = true;
      if (state.pollTimer) clearInterval(state.pollTimer);
      state.pollTimer = null;
      liveVideo.pause();
      btnCamPause.textContent = "Resume";
      setLiveBadge("Paused", "is-warn");
      document.getElementById("live-pred-summary").textContent =
        "Live polling paused. Inspect the frozen frame or select Resume.";
    } else {
      state.isPaused = false;
      liveVideo.play().catch(() => {});
      btnCamPause.textContent = "Pause";
      setLiveBadge("Streaming", "is-active");
      captureLiveFrame();
      restartLivePolling();
    }
  }

  function stopCamera() {
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = null;
    state.isPaused = false;
    state.lastLiveFace = null;
    if (state.stream) {
      state.stream.getTracks().forEach((t) => t.stop());
    }
    state.stream = null;
    liveVideo.srcObject = null;
    clearCanvas(liveOverlay);
    liveNoFaceBanner.classList.add("hidden");
    liveStatusOverlay.classList.add("hidden");
    if (prefConsent.checked && !state.cameraConsentGranted) {
      liveConsentGate.classList.remove("hidden");
    }
    setLiveBadge("Idle");
    document.getElementById("live-face-status").textContent = "Face: —";
    document.getElementById("live-latency").textContent = "Latency: -- ms";

    btnCamStart.disabled = false;
    btnCamPause.disabled = true;
    btnCamPause.textContent = "Pause";
    btnCamStop.disabled = true;
    btnCamOnce.disabled = true;
  }

  function restartLivePolling() {
    if (state.pollTimer) clearInterval(state.pollTimer);
    if (!state.stream || state.isPaused) return;
    const ms = Number(prefInterval.value || 1500);
    state.pollTimer = setInterval(captureLiveFrame, ms);
  }

  async function captureLiveFrame() {
    const requestStream = state.stream;
    if (!requestStream || !liveVideo.videoWidth || state.isPredictingLive) return;
    state.isPredictingLive = true;
    try {
      const maxW = 480;
      const scale = liveVideo.videoWidth > maxW ? maxW / liveVideo.videoWidth : 1;
      liveCapture.width = Math.round(liveVideo.videoWidth * scale);
      liveCapture.height = Math.round(liveVideo.videoHeight * scale);
      liveCapture.getContext("2d").drawImage(liveVideo, 0, 0, liveCapture.width, liveCapture.height);
      const image_base64 = liveCapture.toDataURL("image/jpeg", 0.78);

      const res = await fetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_base64,
          source: "camera",
          require_face: true,
        }),
      });
      if (state.stream !== requestStream) return;
      const data = await parseJsonSafe(res);
      if (!res.ok || !data) {
        setLiveBadge(res.status === 429 ? "Rate Limited" : "API Error", "is-warn");
        return;
      }

      document.getElementById("live-latency").textContent = `Latency: ${data.processing_ms} ms`;
      if (!state.isPaused && state.stream) {
        setLiveBadge("Streaming", "is-active");
      }

      if (!data.face_detected || !data.prediction) {
        state.lastLiveFace = null;
        clearCanvas(liveOverlay);
        liveNoFaceBanner.classList.remove("hidden");
        document.getElementById("live-face-status").textContent = "Face: Not detected";
        document.getElementById("live-pred-label").textContent = "No Face Detected";
        document.getElementById("live-pred-conf").textContent = "--%";
        document.getElementById("live-pred-margin").textContent = "Margin: —";
        document.getElementById("live-pred-summary").textContent =
          "No frontal face bounding box found in frame. Adjust lighting or camera angle.";
        renderRankedProbabilityBars("live-prob-bars", "data-live-label", null);
        if (data.session_stats) renderSessionStats(data.session_stats);
        return;
      }

      liveNoFaceBanner.classList.add("hidden");
      const pred = data.prediction;
      state.lastLiveFace = {
        face: pred.face,
        width: liveCapture.width,
        height: liveCapture.height,
      };
      drawFaceOverlay(
        liveOverlay,
        { videoWidth: liveCapture.width, videoHeight: liveCapture.height },
        pred.face
      );
      renderLivePrediction(pred);
      if (data.session_stats) renderSessionStats(data.session_stats);
    } catch {
      setLiveBadge("Offline", "is-warn");
    } finally {
      state.isPredictingLive = false;
    }
  }

  function renderLivePrediction(pred) {
    const { runnerUp, diffPts } = computeMargin(pred.probabilities, pred.emotion);
    document.getElementById("live-mode-chip").textContent = pred.mode;
    document.getElementById("live-pred-label").textContent = pred.emotion;
    document.getElementById("live-pred-conf").textContent = `${(pred.confidence * 100).toFixed(1)}%`;
    document.getElementById("live-pred-margin").textContent =
      runnerUp ? `+${diffPts} pts vs ${runnerUp.label}` : "Margin: —";
    document.getElementById("live-face-status").textContent = pred.face
      ? `ROI: ${pred.face.width}×${pred.face.height} px`
      : "Face: Detected";
    document.getElementById("live-pred-summary").textContent = runnerUp
      ? `Primary visible expression ${pred.emotion} leads ${runnerUp.label} by ${diffPts} percentage points.`
      : `Detected visible expression: ${pred.emotion}.`;

    renderRankedProbabilityBars("live-prob-bars", "data-live-label", pred);
    updateOverviewPreview(pred, "Live Camera");
  }

  btnGrantCam.addEventListener("click", () => {
    state.cameraConsentGranted = true;
    startCamera();
  });
  btnCamStart.addEventListener("click", () => {
    if (!prefConsent.checked) state.cameraConsentGranted = true;
    startCamera();
  });
  btnCamPause.addEventListener("click", togglePauseCamera);
  btnCamStop.addEventListener("click", stopCamera);
  btnCamOnce.addEventListener("click", captureLiveFrame);
  btnRetryCam.addEventListener("click", startCamera);
  prefInterval.addEventListener("change", () => {
    savePrefs();
    restartLivePolling();
  });
  prefConsent.addEventListener("change", () => {
    savePrefs();
    if (!prefConsent.checked) liveConsentGate.classList.add("hidden");
  });
  window.addEventListener("pagehide", () => {
    stopCamera();
    revokeGalleryUrls();
  });

  // Image Analysis (Drag-and-drop, Paste, Preview + Haar ROI Overlay)
  const dropzone = document.getElementById("dropzone");
  const uploadInput = document.getElementById("upload-input");
  const dropzonePrompt = document.getElementById("dropzone-prompt");
  const uploadPreviewWrap = document.getElementById("upload-preview-wrap");
  const uploadPreview = document.getElementById("upload-preview");
  const uploadOverlay = document.getElementById("upload-overlay");
  const uploadError = document.getElementById("upload-error");
  const uploadNoFaceNote = document.getElementById("upload-noface-note");
  const uploadFileMeta = document.getElementById("upload-file-meta");
  const btnAnalyzeImage = document.getElementById("btn-analyze-image");
  const upAnalyzeSpinner = document.getElementById("up-analyze-spinner");
  const upAnalyzeLabel = document.getElementById("up-analyze-label");
  const btnUploadClear = document.getElementById("btn-upload-clear");
  const btnUploadAnother = document.getElementById("btn-upload-another");

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes)) return "";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function revokeGalleryUrls() {
    while (state.galleryObjectUrls.length) {
      URL.revokeObjectURL(state.galleryObjectUrls.pop());
    }
  }

  function revokeUploadUrl() {
    if (state.uploadObjectUrl) {
      URL.revokeObjectURL(state.uploadObjectUrl);
      state.uploadObjectUrl = null;
    }
  }

  function setUploadFile(file) {
    if (!file) return;
    if (file.type && !file.type.startsWith("image/")) {
      uploadError.textContent = "Unsupported file type. Select a PNG, JPG, or WebP image.";
      uploadError.classList.remove("hidden");
      return;
    }

    revokeUploadUrl();
    state.uploadedFile = file;
    state.lastUploadPrediction = null;
    state.uploadObjectUrl = URL.createObjectURL(file);

    uploadError.classList.add("hidden");
    uploadNoFaceNote.classList.add("hidden");
    clearCanvas(uploadOverlay);

    uploadPreview.onload = () => {
      const dims = uploadPreview.naturalWidth && uploadPreview.naturalHeight
        ? `${uploadPreview.naturalWidth}×${uploadPreview.naturalHeight} px · `
        : "";
      uploadFileMeta.textContent = `${file.name || "image"} · ${dims}${formatBytes(file.size)}`;
    };
    uploadPreview.onerror = () => {
      uploadError.textContent = "Could not decode image preview in browser.";
      uploadError.classList.remove("hidden");
      btnAnalyzeImage.disabled = true;
    };
    uploadPreview.src = state.uploadObjectUrl;

    dropzonePrompt.classList.add("hidden");
    uploadPreviewWrap.classList.remove("hidden");
    dropzone.classList.add("has-image");

    btnAnalyzeImage.disabled = false;
    btnUploadClear.disabled = false;
    document.getElementById("upload-face-dims").textContent = "ROI: —";
    document.getElementById("upload-latency").textContent = "Latency: -- ms";
    document.getElementById("up-pred-label").textContent = "Ready to Analyze";
    document.getElementById("up-pred-conf").textContent = "--%";
    document.getElementById("up-pred-margin").textContent = "Margin: —";
    document.getElementById("up-pred-summary").textContent =
      "Select Analyze Expression to run OpenCV face detection and 7-class CNN scoring.";
    renderRankedProbabilityBars("upload-prob-bars", "data-up-label", null);
  }

  function clearUpload() {
    revokeUploadUrl();
    state.uploadedFile = null;
    state.lastUploadPrediction = null;
    uploadInput.value = "";
    uploadPreview.onload = null;
    uploadPreview.onerror = null;
    uploadPreview.removeAttribute("src");
    clearCanvas(uploadOverlay);

    uploadPreviewWrap.classList.add("hidden");
    dropzonePrompt.classList.remove("hidden");
    dropzone.classList.remove("has-image");
    uploadError.classList.add("hidden");
    uploadNoFaceNote.classList.add("hidden");

    btnAnalyzeImage.disabled = true;
    btnUploadClear.disabled = true;
    uploadFileMeta.textContent = "No file selected";
    document.getElementById("upload-face-dims").textContent = "ROI: —";
    document.getElementById("upload-latency").textContent = "Latency: -- ms";
    document.getElementById("up-pred-label").textContent = "Awaiting Image";
    document.getElementById("up-pred-conf").textContent = "--%";
    document.getElementById("up-pred-margin").textContent = "Margin: —";
    document.getElementById("up-pred-summary").textContent =
      "Upload a face image and run analysis to inspect 7-class CNN probability scores.";
    renderRankedProbabilityBars("upload-prob-bars", "data-up-label", null);
  }

  async function analyzeUploadedImage() {
    const requestFile = state.uploadedFile;
    if (!requestFile) return;
    uploadError.classList.add("hidden");
    uploadNoFaceNote.classList.add("hidden");
    btnAnalyzeImage.disabled = true;
    upAnalyzeSpinner.classList.remove("hidden");
    upAnalyzeLabel.textContent = "Analyzing...";

    try {
      const form = new FormData();
      form.append("image", requestFile);
      form.append("source", "upload");
      form.append("require_face", "false");
      const saveToggle = document.getElementById("pref-save-uploads");
      const apiToken = getApiToken();
      const shouldSave = Boolean(saveToggle && saveToggle.checked && apiToken);
      form.append("save_to_db", shouldSave ? "true" : "false");

      const headers = apiToken ? { Authorization: `Bearer ${apiToken}` } : {};
      const res = await fetch("/api/predict", { method: "POST", headers, body: form });
      const data = await parseJsonSafe(res);
      if (state.uploadedFile !== requestFile) return;
      if (!res.ok || !data) {
        uploadError.textContent = (data && data.error) || `Image analysis failed (HTTP ${res.status}).`;
        uploadError.classList.remove("hidden");
        return;
      }

      const pred = data.prediction;
      state.lastUploadPrediction = pred;
      const { runnerUp, diffPts } = computeMargin(pred.probabilities, pred.emotion);

      document.getElementById("upload-latency").textContent = `Latency: ${data.processing_ms} ms`;
      document.getElementById("upload-mode-chip").textContent = pred.mode;
      document.getElementById("up-pred-label").textContent = pred.emotion;
      document.getElementById("up-pred-conf").textContent = `${(pred.confidence * 100).toFixed(1)}%`;
      document.getElementById("up-pred-margin").textContent =
        runnerUp ? `+${diffPts} pts vs ${runnerUp.label}` : "Margin: —";

      if (!pred.face_detected || !pred.face) {
        uploadNoFaceNote.classList.remove("hidden");
        document.getElementById("upload-face-dims").textContent = "ROI: Full frame";
        document.getElementById("up-pred-summary").textContent = runnerUp
          ? `Full-frame CNN classification: ${pred.emotion} leads ${runnerUp.label} by ${diffPts} percentage points.`
          : `Full-frame CNN classification: ${pred.emotion}.`;
        clearCanvas(uploadOverlay);
      } else {
        document.getElementById("upload-face-dims").textContent =
          `ROI: (${pred.face.x}, ${pred.face.y}) ${pred.face.width}×${pred.face.height}`;
        document.getElementById("up-pred-summary").textContent = runnerUp
          ? `Haar face crop (${pred.face.width}×${pred.face.height} px) classified as ${pred.emotion}, ahead of ${runnerUp.label} by ${diffPts} percentage points.`
          : `Haar face crop classified as ${pred.emotion}.`;
        drawFaceOverlay(uploadOverlay, uploadPreview, pred.face);
      }

      renderRankedProbabilityBars("upload-prob-bars", "data-up-label", pred);
      updateOverviewPreview(pred, "Image Upload");
      if (data.session_stats) renderSessionStats(data.session_stats);
      if (data.saved_id) refreshStoredUploads();
    } catch (err) {
      uploadError.textContent = `Request error: ${err.message}`;
      uploadError.classList.remove("hidden");
    } finally {
      btnAnalyzeImage.disabled = !state.uploadedFile;
      upAnalyzeSpinner.classList.add("hidden");
      upAnalyzeLabel.textContent = "Analyze Expression";
    }
  }

  dropzone.addEventListener("click", () => {
    if (!state.uploadedFile) uploadInput.click();
  });
  dropzone.addEventListener("keydown", (e) => {
    if ((e.key === "Enter" || e.key === " ") && !state.uploadedFile) {
      e.preventDefault();
      uploadInput.click();
    }
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("dragover");
    if (e.dataTransfer.files[0]) setUploadFile(e.dataTransfer.files[0]);
  });
  uploadInput.addEventListener("change", (e) => {
    if (e.target.files[0]) setUploadFile(e.target.files[0]);
  });
  document.addEventListener("paste", (e) => {
    if (state.activeView !== "upload") return;
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    for (const item of items) {
      if (item.type && item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          setUploadFile(file);
          showToast("Image pasted from clipboard.");
          break;
        }
      }
    }
  });

  btnAnalyzeImage.addEventListener("click", analyzeUploadedImage);
  btnUploadClear.addEventListener("click", clearUpload);
  btnUploadAnother.addEventListener("click", () => uploadInput.click());

  function redrawOverlays() {
    if (state.lastUploadPrediction && state.lastUploadPrediction.face && !uploadPreviewWrap.classList.contains("hidden")) {
      drawFaceOverlay(uploadOverlay, uploadPreview, state.lastUploadPrediction.face);
    } else if (!prefBbox.checked) {
      clearCanvas(uploadOverlay);
    }

    if (state.lastLiveFace && state.stream) {
      drawFaceOverlay(
        liveOverlay,
        { videoWidth: state.lastLiveFace.width, videoHeight: state.lastLiveFace.height },
        state.lastLiveFace.face
      );
    } else if (!prefBbox.checked) {
      clearCanvas(liveOverlay);
    }
  }

  if (typeof ResizeObserver !== "undefined") {
    const observer = new ResizeObserver(redrawOverlays);
    observer.observe(uploadPreviewWrap);
    observer.observe(liveStage);
  }
  window.addEventListener("resize", redrawOverlays);

  // Overview & Analytics Rendering (Strictly Observed Session Data)
  function updateOverviewPreview(pred, sourceLabel) {
    document.getElementById("ov-last-symbol").textContent = `${(pred.confidence * 100).toFixed(0)}%`;
    document.getElementById("ov-last-label").textContent = pred.emotion;
    document.getElementById("ov-last-meta").textContent =
      `${sourceLabel} · Confidence ${(pred.confidence * 100).toFixed(1)}% · ${pred.mode}`;
  }

  function hydrateLatestFromHistory(stats) {
    const recent = stats && stats.recent_sessions;
    if (recent && recent.length > 0) {
      const latest = recent[0];
      const confPct = ((latest.confidence || 0) * 100).toFixed(1);
      document.getElementById("ov-last-symbol").textContent = `${Math.round((latest.confidence || 0) * 100)}%`;
      document.getElementById("ov-last-label").textContent = String(latest.expression || "—");
      document.getElementById("ov-last-meta").textContent =
        `${latest.source || "session"} · Confidence ${confPct}% · ${latest.mode || ""}`;
    } else {
      document.getElementById("ov-last-symbol").textContent = "—";
      document.getElementById("ov-last-label").textContent = "No predictions recorded yet";
      document.getElementById("ov-last-meta").textContent =
        "Run Image Analysis or Live Detection to observe visible expression scores.";
    }
  }

  function renderSessionStats(stats) {
    state.lastStats = stats;
    const total = Number(stats.total_predictions || 0);
    const counts = stats.counts || {};
    const avgConfPct = total ? (Number(stats.avg_confidence || 0) * 100).toFixed(1) : "0.0";
    const dominant = stats.dominant_expression || "—";
    const avgMs = stats.avg_processing_ms ?? 0;

    // Overview telemetry strip
    document.getElementById("ov-total").textContent = String(total);
    document.getElementById("ov-latency").textContent = `${avgMs} ms`;
    document.getElementById("ov-dominant").textContent = `Top: ${dominant}`;
    document.getElementById("ov-avg-conf").textContent = `Avg conf: ${avgConfPct}%`;

    // Overview distribution bars
    const maxCount = Math.max(1, ...EMOTIONS.map((e) => counts[e] || 0));
    document.querySelectorAll("[data-ov-label]").forEach((row) => {
      const label = row.dataset.ovLabel;
      const c = counts[label] || 0;
      const width = total > 0 ? Math.round((c / maxCount) * 100) : 0;
      row.classList.toggle("is-top", Boolean(total > 0 && label === dominant));
      row.querySelector(".bar-fill").style.width = `${width}%`;
      row.querySelector(".bar-val").textContent = String(c);
    });
    const ovEmpty = document.getElementById("ov-dist-empty");
    if (ovEmpty) ovEmpty.textContent = total > 0 ? `${total} total` : "No samples yet";

    // Analytics strip & donut
    document.getElementById("an-total").textContent = String(total);
    document.getElementById("an-dominant").textContent = dominant;
    document.getElementById("an-conf").textContent = `${avgConfPct}%`;
    document.getElementById("an-latency").textContent = `${avgMs} ms`;
    document.getElementById("an-dist-n").textContent = String(total);
    document.getElementById("an-empty-msg").classList.toggle("hidden", total > 0);
    renderDonut(counts, total);

    const sessions = stats.recent_sessions || [];
    renderConfidenceTrend(sessions);

    // Recent Overview table (compact: 5 columns, max 6 rows)
    const ovBody = document.getElementById("ov-recent-body");
    ovBody.textContent = "";
    const ovSlice = sessions.slice(0, 6);
    if (!ovSlice.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 5;
      td.className = "table-empty";
      td.textContent = "No predictions recorded in this session yet.";
      tr.appendChild(td);
      ovBody.appendChild(tr);
    } else {
      ovSlice.forEach((s) => {
        const tr = document.createElement("tr");
        const cells = [
          { text: String(s.timestamp || "").replace("T", " ").replace("+00:00", ""), cls: "mono" },
          { text: String(s.source || "") },
          { text: String(s.expression || ""), bold: true },
          { text: `${((s.confidence || 0) * 100).toFixed(1)}%`, cls: "mono" },
          { text: `${s.processing_ms ?? 0} ms`, cls: "mono" },
        ];
        cells.forEach((c) => {
          const td = document.createElement("td");
          if (c.cls) td.className = c.cls;
          if (c.bold) {
            const strong = document.createElement("strong");
            strong.textContent = c.text;
            td.appendChild(strong);
          } else {
            td.textContent = c.text;
          }
          tr.appendChild(td);
        });
        ovBody.appendChild(tr);
      });
    }

    // Full Analytics table (7 columns)
    const anBody = document.getElementById("an-log-body");
    anBody.textContent = "";
    if (!sessions.length) {
      const tr = document.createElement("tr");
      const td = document.createElement("td");
      td.colSpan = 7;
      td.className = "table-empty";
      td.textContent = "No session history recorded yet.";
      tr.appendChild(td);
      anBody.appendChild(tr);
    } else {
      sessions.forEach((s) => {
        const tr = document.createElement("tr");
        const cells = [
          { text: String(s.timestamp || "").replace("T", " ").replace("+00:00", ""), cls: "mono" },
          { text: String(s.source || "") },
          { text: String(s.expression || ""), bold: true },
          { text: `${((s.confidence || 0) * 100).toFixed(1)}%`, cls: "mono" },
          { text: s.face_detected ? "Yes" : "No (full frame)" },
          { text: String(s.mode || ""), cls: "mono" },
          { text: `${s.processing_ms ?? 0} ms`, cls: "mono" },
        ];
        cells.forEach((c) => {
          const td = document.createElement("td");
          if (c.cls) td.className = c.cls;
          if (c.bold) {
            const strong = document.createElement("strong");
            strong.textContent = c.text;
            td.appendChild(strong);
          } else {
            td.textContent = c.text;
          }
          tr.appendChild(td);
        });
        anBody.appendChild(tr);
      });
    }
  }

  function renderDonut(counts, total) {
    const svg = document.getElementById("an-donut");
    const legend = document.getElementById("an-legend");
    const radius = 54;
    const circumference = 2 * Math.PI * radius;

    svg.textContent = "";
    legend.textContent = "";

    const bgCircle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    bgCircle.setAttribute("cx", "80");
    bgCircle.setAttribute("cy", "80");
    bgCircle.setAttribute("r", String(radius));
    bgCircle.setAttribute("fill", "none");
    bgCircle.setAttribute("stroke", "#1E2830");
    bgCircle.setAttribute("stroke-width", "14");
    svg.appendChild(bgCircle);

    let offset = 0;
    EMOTIONS.forEach((emo) => {
      const val = counts[emo] || 0;
      const frac = total > 0 ? val / total : 0;
      const color = EXPRESSION_COLORS[emo];

      if (frac > 0) {
        const seg = document.createElementNS("http://www.w3.org/2000/svg", "circle");
        seg.setAttribute("cx", "80");
        seg.setAttribute("cy", "80");
        seg.setAttribute("r", String(radius));
        seg.setAttribute("fill", "none");
        seg.setAttribute("stroke", color);
        seg.setAttribute("stroke-width", "14");
        seg.setAttribute("stroke-dasharray", `${frac * circumference} ${circumference}`);
        seg.setAttribute("stroke-dashoffset", String(-offset));
        seg.setAttribute("transform", "rotate(-90 80 80)");
        svg.appendChild(seg);
        offset += frac * circumference;
      }

      const row = document.createElement("div");
      row.className = "legend-row";

      const left = document.createElement("span");
      left.className = "legend-left";
      const swatch = document.createElement("span");
      swatch.className = "legend-swatch";
      swatch.style.background = color;
      const nameSpan = document.createElement("span");
      nameSpan.textContent = emo;
      left.appendChild(swatch);
      left.appendChild(nameSpan);

      const right = document.createElement("span");
      right.className = "mono";
      right.textContent = `${val} (${total ? Math.round(frac * 100) : 0}%)`;

      row.appendChild(left);
      row.appendChild(right);
      legend.appendChild(row);
    });

    const centerText = document.createElementNS("http://www.w3.org/2000/svg", "text");
    centerText.setAttribute("x", "80");
    centerText.setAttribute("y", "85");
    centerText.setAttribute("text-anchor", "middle");
    centerText.setAttribute("fill", "#ECF2EF");
    centerText.setAttribute("font-size", "18");
    centerText.setAttribute("font-weight", "600");
    centerText.textContent = String(total);
    svg.appendChild(centerText);
  }

  function renderConfidenceTrend(sessions) {
    const svg = document.getElementById("an-trend-svg");
    const emptyEl = document.getElementById("an-trend-empty");
    const metaEl = document.getElementById("an-trend-meta");
    if (!svg || !emptyEl || !metaEl) return;

    svg.textContent = "";
    const ordered = [...sessions].reverse();
    metaEl.textContent = `${ordered.length} sample${ordered.length === 1 ? "" : "s"}`;

    const w = 420;
    const h = 150;
    const padX = 28;
    const padY = 18;
    const plotW = w - padX * 2;
    const plotH = h - padY * 2;

    // Horizontal reference guides (100%, 50%, 0%)
    [0, 0.5, 1].forEach((level) => {
      const y = padY + (1 - level) * plotH;
      const line = document.createElementNS("http://www.w3.org/2000/svg", "line");
      line.setAttribute("x1", String(padX));
      line.setAttribute("x2", String(w - padX));
      line.setAttribute("y1", String(y));
      line.setAttribute("y2", String(y));
      line.setAttribute("stroke", "#1E2830");
      line.setAttribute("stroke-width", "1");
      svg.appendChild(line);

      const label = document.createElementNS("http://www.w3.org/2000/svg", "text");
      label.setAttribute("x", "4");
      label.setAttribute("y", String(y + 3));
      label.setAttribute("fill", "#5C6D77");
      label.setAttribute("font-size", "9");
      label.textContent = `${Math.round(level * 100)}%`;
      svg.appendChild(label);
    });

    if (ordered.length < 2) {
      emptyEl.classList.remove("hidden");
      return;
    }

    emptyEl.classList.add("hidden");
    const points = ordered.map((entry, idx) => {
      const x = padX + (idx / (ordered.length - 1)) * plotW;
      const conf = Math.max(0, Math.min(1, Number(entry.confidence || 0)));
      const y = padY + (1 - conf) * plotH;
      return { x, y, entry };
    });

    const poly = document.createElementNS("http://www.w3.org/2000/svg", "polyline");
    poly.setAttribute(
      "points",
      points.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(" ")
    );
    poly.setAttribute("fill", "none");
    poly.setAttribute("stroke", "#5FD6A3");
    poly.setAttribute("stroke-width", "1.8");
    svg.appendChild(poly);

    points.forEach((p) => {
      const dot = document.createElementNS("http://www.w3.org/2000/svg", "circle");
      dot.setAttribute("cx", p.x.toFixed(1));
      dot.setAttribute("cy", p.y.toFixed(1));
      dot.setAttribute("r", "3");
      dot.setAttribute("fill", "#5FD6A3");
      dot.setAttribute("stroke", "#0B1014");
      dot.setAttribute("stroke-width", "1.2");
      svg.appendChild(dot);
    });
  }

  // Session Reset with Inline Confirmation
  async function resetSession() {
    try {
      const res = await fetch("/api/reset", { method: "POST" });
      if (!res.ok) {
        showToast("Could not reset session data.", "error");
        return;
      }
      const data = await parseJsonSafe(res);
      if (data && data.session_stats) {
        renderSessionStats(data.session_stats);
        hydrateLatestFromHistory(data.session_stats);
      }
      showToast("Session statistics cleared.", "success");
    } catch {
      showToast("Network error while clearing session.", "error");
    }
  }

  document.querySelectorAll("[data-confirm-scope]").forEach((scope) => {
    const trigger = scope.querySelector("[data-reset-trigger]");
    const confirmBox = scope.querySelector("[data-reset-confirm]");
    const yesBtn = scope.querySelector("[data-reset-yes]");
    const noBtn = scope.querySelector("[data-reset-no]");

    trigger.addEventListener("click", () => {
      trigger.classList.add("hidden");
      confirmBox.classList.remove("hidden");
    });
    noBtn.addEventListener("click", () => {
      confirmBox.classList.add("hidden");
      trigger.classList.remove("hidden");
    });
    yesBtn.addEventListener("click", async () => {
      confirmBox.classList.add("hidden");
      trigger.classList.remove("hidden");
      await resetSession();
    });
  });

  document.getElementById("btn-export-json").addEventListener("click", () => {
    const payload = state.lastStats || { total_predictions: 0, recent_sessions: [] };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "emotix-session-analytics.json";
    a.click();
    URL.revokeObjectURL(url);
    showToast("Exported session JSON.");
  });

  // Camera Permission Inspector
  async function checkCameraPermission() {
    const badge = document.getElementById("perm-badge");
    if (!navigator.permissions || !navigator.permissions.query) {
      badge.textContent = "Prompt on Use";
      badge.className = "inline-status";
      return;
    }
    try {
      const status = await navigator.permissions.query({ name: "camera" });
      badge.textContent = status.state;
      badge.className =
        status.state === "granted"
          ? "inline-status is-active"
          : status.state === "denied"
          ? "inline-status is-warn"
          : "inline-status";
    } catch {
      badge.textContent = "Prompt on Use";
      badge.className = "inline-status";
    }
  }

  document.getElementById("btn-check-perm").addEventListener("click", checkCameraPermission);

  // Stored Uploads (active only when EMOTIX_ENABLE_UPLOAD_DB=true)
  function getApiToken() {
    const input = document.getElementById("pref-api-token");
    return input ? input.value.trim() : "";
  }

  function authHeaders() {
    const tok = getApiToken();
    return tok ? { Authorization: `Bearer ${tok}` } : {};
  }

  async function refreshStoredUploads() {
    const gallery = document.getElementById("uploads-gallery");
    const countBadge = document.getElementById("db-upload-count");
    if (!gallery || !countBadge) return;
    revokeGalleryUrls();
    const tok = getApiToken();
    if (!tok) {
      countBadge.textContent = "Auth Required";
      gallery.textContent = "";
      const note = document.createElement("p");
      note.className = "empty-note";
      note.textContent = "Enter your API token in Settings to view or store your uploads.";
      gallery.appendChild(note);
      return;
    }

    try {
      const res = await fetch("/api/uploads?limit=24", {
        cache: "no-store",
        headers: authHeaders(),
      });
      if (!res.ok) {
        countBadge.textContent = res.status === 401 ? "Unauthorized" : "Disabled";
        return;
      }
      const data = await parseJsonSafe(res);
      if (!data) return;
      countBadge.textContent = `${data.count || 0} Stored`;
      gallery.textContent = "";

      if (!data.uploads || !data.uploads.length) {
        const note = document.createElement("p");
        note.className = "empty-note";
        note.textContent = "No uploaded images stored for your account yet.";
        gallery.appendChild(note);
        return;
      }

      data.uploads.forEach((item) => {
        const card = document.createElement("div");
        card.className = "upload-card";

        const img = document.createElement("img");
        img.className = "upload-thumb";
        img.alt = String(item.filename || "uploaded image");
        img.loading = "lazy";
        if (typeof item.image_url === "string" && item.image_url.startsWith("/api/uploads/")) {
          fetch(item.image_url, { headers: authHeaders() })
            .then((r) => (r.ok ? r.blob() : null))
            .then((blob) => {
              if (blob) {
                const url = URL.createObjectURL(blob);
                state.galleryObjectUrls.push(url);
                img.src = url;
              }
            })
            .catch(() => {});
        }

        const body = document.createElement("div");
        body.className = "upload-card-body";

        const top = document.createElement("div");
        top.className = "upload-card-top";
        const exprEl = document.createElement("strong");
        exprEl.textContent = String(item.expression || "");
        const confEl = document.createElement("span");
        confEl.className = "mono muted-xs";
        confEl.textContent = `${((item.confidence || 0) * 100).toFixed(1)}%`;
        top.appendChild(exprEl);
        top.appendChild(confEl);

        const nameEl = document.createElement("div");
        nameEl.className = "upload-card-name";
        nameEl.title = String(item.filename || "");
        nameEl.textContent = String(item.filename || "");

        const timeEl = document.createElement("div");
        timeEl.className = "muted-xs mono";
        timeEl.textContent = String(item.created_at || "").replace("T", " ").replace("+00:00", "");

        const actions = document.createElement("div");
        actions.className = "upload-card-actions";
        const delBtn = document.createElement("button");
        delBtn.className = "btn btn-ghost btn-xs";
        delBtn.type = "button";
        delBtn.textContent = "Delete";
        delBtn.addEventListener("click", async () => {
          const delRes = await fetch(`/api/uploads/${encodeURIComponent(item.id)}`, {
            method: "DELETE",
            headers: authHeaders(),
          });
          if (!delRes.ok) {
            showToast("Failed to delete uploaded item.", "error");
            return;
          }
          refreshStoredUploads();
        });
        actions.appendChild(delBtn);

        body.appendChild(top);
        body.appendChild(nameEl);
        body.appendChild(timeEl);
        body.appendChild(actions);

        card.appendChild(img);
        card.appendChild(body);
        gallery.appendChild(card);
      });
    } catch {
      // Ignore transient offline errors
    }
  }

  async function clearStoredUploads() {
    if (!getApiToken()) return;
    const res = await fetch("/api/uploads/clear", { method: "POST", headers: authHeaders() });
    if (!res.ok) {
      showToast("Failed to clear stored uploads.", "error");
      return;
    }
    refreshStoredUploads();
  }

  const btnRefreshUploads = document.getElementById("btn-refresh-uploads");
  const btnClearUploads = document.getElementById("btn-clear-uploads");
  const btnSetClearDb = document.getElementById("btn-set-clear-db");
  const prefApiToken = document.getElementById("pref-api-token");
  if (btnRefreshUploads) btnRefreshUploads.addEventListener("click", refreshStoredUploads);
  if (btnClearUploads) btnClearUploads.addEventListener("click", clearStoredUploads);
  if (btnSetClearDb) btnSetClearDb.addEventListener("click", clearStoredUploads);
  if (prefApiToken) prefApiToken.addEventListener("change", refreshStoredUploads);

  // Hydrate initial session state from embedded server snapshot
  function bootstrapSessionStats() {
    const el = document.getElementById("initial-session-stats");
    if (!el) return;
    try {
      const stats = JSON.parse(el.textContent || "{}");
      renderSessionStats(stats);
      hydrateLatestFromHistory(stats);
    } catch {
      // Fallback safely if JSON snapshot cannot be parsed
    }
  }

  // Boot
  loadPrefs();
  bootstrapSessionStats();
  const initialHash = window.location.hash.replace("#", "");
  if (VIEW_META[initialHash]) switchView(initialHash);
  refreshHealth();
  refreshStoredUploads();
  checkCameraPermission();
  setInterval(refreshHealth, 15000);
})();
