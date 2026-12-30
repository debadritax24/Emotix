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
    Angry: "#F07178",
    Disgust: "#8CC265",
    Fear: "#B48EAD",
    Happy: "#65E6B1",
    Neutral: "#899AA6",
    Sad: "#6CA0DC",
    Surprise: "#F5B963",
  };

  const VIEW_META = {
    overview: {
      title: "Overview Dashboard",
      subtitle: "Real-time CNN facial-expression recognition telemetry",
    },
    live: {
      title: "Live Detection",
      subtitle: "Consent-based webcam stream with face detection and 7-class scoring",
    },
    upload: {
      title: "Image Analysis",
      subtitle: "Transient in-memory expression analysis for uploaded images",
    },
    analytics: {
      title: "Session Analytics",
      subtitle: "Observed predictions and stored model telemetry (no synthetic data)",
    },
    settings: {
      title: "Console Settings",
      subtitle: "Camera permissions, inference telemetry, and privacy controls",
    },
  };

  const state = {
    activeView: "overview",
    stream: null,
    pollTimer: null,
    isPredictingLive: false,
    cameraConsentGranted: false,
    uploadedFile: null,
    lastHealth: null,
    lastStats: null,
  };

  // Navigation & Views
  const navButtons = document.querySelectorAll(".nav-item[data-view]");
  const views = document.querySelectorAll(".view");
  const pageTitle = document.getElementById("page-title");
  const pageSubtitle = document.getElementById("page-subtitle");
  const sideNav = document.getElementById("side-nav");

  function switchView(viewName) {
    if (!VIEW_META[viewName]) viewName = "overview";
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
    if (window.innerWidth <= 820) sideNav.classList.add("collapsed");
  }

  navButtons.forEach((btn) =>
    btn.addEventListener("click", () => switchView(btn.dataset.view))
  );
  document.querySelectorAll("[data-jump]").forEach((btn) =>
    btn.addEventListener("click", () => switchView(btn.dataset.jump))
  );
  document.getElementById("btn-mobile-menu").addEventListener("click", () => {
    sideNav.classList.toggle("collapsed");
  });

  // System Online/Offline & Health Polling
  const systemDot = document.getElementById("system-dot");
  const systemStatusText = document.getElementById("system-status-text");

  async function refreshHealth() {
    try {
      const res = await fetch("/api/health", { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      state.lastHealth = data;
      systemDot.className = "status-dot online";
      systemStatusText.textContent = "System Online";
      if (data.session_stats) renderSessionStats(data.session_stats);
    } catch {
      systemDot.className = "status-dot offline";
      systemStatusText.textContent = "System Offline";
    }
  }

  window.addEventListener("online", refreshHealth);
  window.addEventListener("offline", () => {
    systemDot.className = "status-dot offline";
    systemStatusText.textContent = "Browser Offline";
  });

  // Bounding Box & Optional Facial Landmark Overlay
  function drawFaceOverlay(canvas, mediaEl, face, showLandmarks) {
    const ctx = canvas.getContext("2d");
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    canvas.width = rect.width;
    canvas.height = rect.height;
    ctx.clearRect(0, 0, canvas.width, canvas.height);

    const showBox = document.getElementById("pref-bbox").checked;
    if (!face || !showBox) return;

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

    ctx.strokeStyle = "#65E6B1";
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, w, h);

    // Corner accents
    const c = Math.min(16, w * 0.2, h * 0.2);
    ctx.lineWidth = 3;
    ctx.beginPath();
    ctx.moveTo(x, y + c); ctx.lineTo(x, y); ctx.lineTo(x + c, y);
    ctx.moveTo(x + w - c, y); ctx.lineTo(x + w, y); ctx.lineTo(x + w, y + c);
    ctx.moveTo(x, y + h - c); ctx.lineTo(x, y + h); ctx.lineTo(x + c, y + h);
    ctx.moveTo(x + w - c, y + h); ctx.lineTo(x + w, y + h); ctx.lineTo(x + w, y + h - c);
    ctx.stroke();

    if (showLandmarks) {
      const pts = [
        [x + w * 0.32, y + h * 0.36],
        [x + w * 0.68, y + h * 0.36],
        [x + w * 0.50, y + h * 0.54],
        [x + w * 0.35, y + h * 0.72],
        [x + w * 0.50, y + h * 0.76],
        [x + w * 0.65, y + h * 0.72],
        [x + w * 0.22, y + h * 0.26],
        [x + w * 0.78, y + h * 0.26],
      ];
      ctx.strokeStyle = "rgba(101, 230, 177, 0.45)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(pts[6][0], pts[6][1]); ctx.lineTo(pts[0][0], pts[0][1]);
      ctx.lineTo(pts[2][0], pts[2][1]); ctx.lineTo(pts[1][0], pts[1][1]);
      ctx.lineTo(pts[7][0], pts[7][1]);
      ctx.moveTo(pts[0][0], pts[0][1]); ctx.lineTo(pts[3][0], pts[3][1]);
      ctx.lineTo(pts[4][0], pts[4][1]); ctx.lineTo(pts[5][0], pts[5][1]);
      ctx.lineTo(pts[1][0], pts[1][1]);
      ctx.stroke();

      ctx.fillStyle = "#EAF2F0";
      pts.forEach(([px, py]) => {
        ctx.beginPath();
        ctx.arc(px, py, 2.3, 0, Math.PI * 2);
        ctx.fill();
      });
    }
  }

  function clearCanvas(canvas) {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  // Live Detection Controls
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
  const btnCamStop = document.getElementById("btn-cam-stop");
  const btnCamOnce = document.getElementById("btn-cam-once");
  const btnGrantCam = document.getElementById("btn-grant-camera");
  const toggleLandmarks = document.getElementById("toggle-landmarks");
  const prefConsent = document.getElementById("pref-consent");
  const prefInterval = document.getElementById("pref-interval");

  function setLiveOverlay(title, desc, showRetry = false) {
    liveOverlayTitle.textContent = title;
    liveOverlayDesc.textContent = desc;
    btnRetryCam.classList.toggle("hidden", !showRetry);
    liveStatusOverlay.classList.remove("hidden");
  }

  async function startCamera() {
    if (prefConsent.checked && !state.cameraConsentGranted) {
      liveConsentGate.classList.remove("hidden");
      return;
    }
    liveConsentGate.classList.add("hidden");
    liveNoFaceBanner.classList.add("hidden");
    liveStatePill.textContent = "Initializing";
    setLiveOverlay("Initializing Camera...", "Requesting browser camera access.", false);

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      liveStatePill.textContent = "Unavailable";
      setLiveOverlay(
        "Camera API Unavailable",
        "Access this console via http://127.0.0.1:5000, localhost, or HTTPS to enable webcam capture.",
        false
      );
      return;
    }

    try {
      state.stream = await navigator.mediaDevices.getUserMedia({ video: true });
      liveVideo.srcObject = state.stream;
      liveStatusOverlay.classList.add("hidden");
      liveStatePill.textContent = "Streaming";
      liveStatePill.className = "chip chip-accent";
      document.getElementById("ov-cam-badge").textContent = "Camera Active";
      document.getElementById("ov-cam-badge").className = "chip chip-accent";

      btnCamStart.disabled = true;
      btnCamStop.disabled = false;
      btnCamOnce.disabled = false;

      liveVideo.onloadeddata = () => captureLiveFrame();
      restartLivePolling();
      checkCameraPermission();
    } catch (err) {
      const denied = err.name === "NotAllowedError" || err.name === "PermissionDeniedError";
      liveStatePill.textContent = denied ? "Permission Denied" : "Camera Error";
      liveStatePill.className = "chip chip-warn";
      setLiveOverlay(
        denied ? "Camera Permission Denied" : "Could Not Access Camera",
        denied
          ? "Allow camera permissions in your browser site settings, then click Retry Camera."
          : err.message,
        true
      );
      checkCameraPermission();
    }
  }

  function stopCamera() {
    if (state.pollTimer) clearInterval(state.pollTimer);
    state.pollTimer = null;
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
    liveStatePill.textContent = "Idle";
    liveStatePill.className = "chip";
    document.getElementById("ov-cam-badge").textContent = "Camera Idle";
    document.getElementById("ov-cam-badge").className = "chip";

    btnCamStart.disabled = false;
    btnCamStop.disabled = true;
    btnCamOnce.disabled = true;
  }

  function restartLivePolling() {
    if (state.pollTimer) clearInterval(state.pollTimer);
    if (!state.stream) return;
    const ms = Number(prefInterval.value || 1500);
    state.pollTimer = setInterval(captureLiveFrame, ms);
  }

  async function captureLiveFrame() {
    if (!state.stream || !liveVideo.videoWidth || state.isPredictingLive) return;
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
      const data = await res.json();
      if (!res.ok) {
        liveStatePill.textContent = "API Error";
        liveStatePill.className = "chip chip-warn";
        return;
      }

      document.getElementById("live-latency").textContent = `Latency: ${data.processing_ms} ms`;

      if (!data.face_detected || !data.prediction) {
        clearCanvas(liveOverlay);
        liveNoFaceBanner.classList.remove("hidden");
        document.getElementById("live-pred-label").textContent = "No Face Detected";
        document.getElementById("live-pred-conf").textContent = "Confidence: --";
        document.getElementById("live-pred-emoji").textContent = "◌";
        return;
      }

      liveNoFaceBanner.classList.add("hidden");
      const pred = data.prediction;
      drawFaceOverlay(
        liveOverlay,
        { videoWidth: liveCapture.width, videoHeight: liveCapture.height },
        pred.face,
        toggleLandmarks.checked
      );
      renderLivePrediction(pred);
      if (data.session_stats) renderSessionStats(data.session_stats);
    } catch {
      liveStatePill.textContent = "Offline";
      liveStatePill.className = "chip chip-warn";
    } finally {
      state.isPredictingLive = false;
    }
  }

  function renderLivePrediction(pred) {
    document.getElementById("live-pred-emoji").textContent = pred.emoji;
    document.getElementById("live-pred-label").textContent = pred.emotion;
    document.getElementById("live-pred-conf").textContent =
      `Confidence: ${(pred.confidence * 100).toFixed(1)}%`;
    document.getElementById("live-mode-chip").textContent = pred.mode;

    document.querySelectorAll("[data-live-label]").forEach((row) => {
      const label = row.dataset.liveLabel;
      const pct = ((pred.probabilities[label] || 0) * 100).toFixed(1);
      row.querySelector(".bar-fill").style.width = `${pct}%`;
      row.querySelector(".bar-val").textContent = `${pct}%`;
    });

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
  btnCamStop.addEventListener("click", stopCamera);
  btnCamOnce.addEventListener("click", captureLiveFrame);
  btnRetryCam.addEventListener("click", startCamera);
  prefInterval.addEventListener("change", restartLivePolling);
  prefConsent.addEventListener("change", () => {
    if (!prefConsent.checked) liveConsentGate.classList.add("hidden");
  });

  // Image Analysis (Drag-and-drop + Preview + Explicit Analyze Button)
  const dropzone = document.getElementById("dropzone");
  const uploadInput = document.getElementById("upload-input");
  const dropzonePrompt = document.getElementById("dropzone-prompt");
  const uploadPreviewWrap = document.getElementById("upload-preview-wrap");
  const uploadPreview = document.getElementById("upload-preview");
  const uploadOverlay = document.getElementById("upload-overlay");
  const uploadError = document.getElementById("upload-error");
  const uploadNoFaceNote = document.getElementById("upload-noface-note");
  const btnAnalyzeImage = document.getElementById("btn-analyze-image");
  const btnUploadClear = document.getElementById("btn-upload-clear");
  const btnUploadAnother = document.getElementById("btn-upload-another");

  function setUploadFile(file) {
    if (!file) return;
    state.uploadedFile = file;
    uploadError.classList.add("hidden");
    uploadNoFaceNote.classList.add("hidden");
    clearCanvas(uploadOverlay);

    uploadPreview.src = URL.createObjectURL(file);
    dropzonePrompt.classList.add("hidden");
    uploadPreviewWrap.classList.remove("hidden");
    btnAnalyzeImage.disabled = false;
    btnUploadClear.disabled = false;
    document.getElementById("up-pred-label").textContent = "Ready to Analyze";
    document.getElementById("up-pred-conf").textContent = "Click 'Analyze Expression'";
  }

  function clearUpload() {
    state.uploadedFile = null;
    uploadInput.value = "";
    uploadPreview.src = "";
    clearCanvas(uploadOverlay);
    uploadPreviewWrap.classList.add("hidden");
    dropzonePrompt.classList.remove("hidden");
    uploadError.classList.add("hidden");
    uploadNoFaceNote.classList.add("hidden");
    btnAnalyzeImage.disabled = true;
    btnUploadClear.disabled = true;
    document.getElementById("upload-latency").textContent = "Latency: -- ms";
    document.getElementById("up-pred-emoji").textContent = "◰";
    document.getElementById("up-pred-label").textContent = "No Image Analyzed";
    document.getElementById("up-pred-conf").textContent = "Confidence: --";
    document.querySelectorAll("[data-up-label]").forEach((row) => {
      row.querySelector(".bar-fill").style.width = "0%";
      row.querySelector(".bar-val").textContent = "0.0%";
    });
  }

  async function analyzeUploadedImage() {
    if (!state.uploadedFile) return;
    uploadError.classList.add("hidden");
    uploadNoFaceNote.classList.add("hidden");
    btnAnalyzeImage.disabled = true;
    btnAnalyzeImage.textContent = "Analyzing...";

    try {
      const form = new FormData();
      form.append("image", state.uploadedFile);
      form.append("source", "upload");
      form.append("require_face", "false");
      const saveToggle = document.getElementById("pref-save-uploads");
      const apiToken = getApiToken();
      const shouldSave = Boolean(saveToggle && saveToggle.checked && apiToken);
      form.append("save_to_db", shouldSave ? "true" : "false");

      const headers = apiToken ? { Authorization: `Bearer ${apiToken}` } : {};
      const res = await fetch("/api/predict", { method: "POST", headers, body: form });
      const data = await res.json();
      if (!res.ok) {
        uploadError.textContent = data.error || "Image analysis failed.";
        uploadError.classList.remove("hidden");
        return;
      }

      const pred = data.prediction;
      document.getElementById("upload-latency").textContent = `Latency: ${data.processing_ms} ms`;
      document.getElementById("upload-mode-chip").textContent = pred.mode;
      document.getElementById("up-pred-emoji").textContent = pred.emoji;
      document.getElementById("up-pred-label").textContent = pred.emotion;
      document.getElementById("up-pred-conf").textContent =
        `Confidence: ${(pred.confidence * 100).toFixed(1)}%`;

      if (!pred.face_detected) {
        uploadNoFaceNote.classList.remove("hidden");
        clearCanvas(uploadOverlay);
      } else {
        drawFaceOverlay(uploadOverlay, uploadPreview, pred.face, false);
      }

      document.querySelectorAll("[data-up-label]").forEach((row) => {
        const label = row.dataset.upLabel;
        const pct = ((pred.probabilities[label] || 0) * 100).toFixed(1);
        row.querySelector(".bar-fill").style.width = `${pct}%`;
        row.querySelector(".bar-val").textContent = `${pct}%`;
      });

      updateOverviewPreview(pred, "Image Upload");
      if (data.session_stats) renderSessionStats(data.session_stats);
      if (data.saved_id) refreshStoredUploads();
    } catch (err) {
      uploadError.textContent = `Request error: ${err.message}`;
      uploadError.classList.remove("hidden");
    } finally {
      btnAnalyzeImage.disabled = false;
      btnAnalyzeImage.textContent = "Analyze Expression";
    }
  }

  dropzone.addEventListener("click", () => uploadInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") uploadInput.click();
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
  btnAnalyzeImage.addEventListener("click", analyzeUploadedImage);
  btnUploadClear.addEventListener("click", clearUpload);
  btnUploadAnother.addEventListener("click", () => uploadInput.click());

  // Overview & Analytics Rendering (Strictly Real Session Data)
  function updateOverviewPreview(pred, sourceLabel) {
    document.getElementById("ov-last-emoji").textContent = pred.emoji;
    document.getElementById("ov-last-label").textContent = pred.emotion;
    document.getElementById("ov-last-meta").textContent =
      `${sourceLabel} · Confidence ${(pred.confidence * 100).toFixed(1)}% · ${pred.mode}`;
  }

  function renderSessionStats(stats) {
    state.lastStats = stats;
    const total = stats.total_predictions || 0;
    const counts = stats.counts || {};

    // Overview KPIs
    document.getElementById("ov-total").textContent = total;
    document.getElementById("ov-latency").textContent = `${stats.avg_processing_ms || 0} ms`;
    document.getElementById("ov-dominant").textContent = stats.dominant_expression || "—";
    document.getElementById("ov-avg-conf").textContent =
      `Avg confidence: ${total ? (stats.avg_confidence * 100).toFixed(1) : 0}%`;

    // Overview distribution bars
    const maxCount = Math.max(1, ...EMOTIONS.map((e) => counts[e] || 0));
    document.querySelectorAll("[data-ov-label]").forEach((row) => {
      const label = row.dataset.ovLabel;
      const c = counts[label] || 0;
      const width = total > 0 ? Math.round((c / maxCount) * 100) : 0;
      row.querySelector(".bar-fill").style.width = `${width}%`;
      row.querySelector(".bar-val").textContent = c;
    });
    document.getElementById("ov-dist-empty").classList.toggle("hidden", total > 0);

    // Analytics KPIs & Donut
    document.getElementById("an-total").textContent = total;
    document.getElementById("an-dominant").textContent = stats.dominant_expression || "—";
    document.getElementById("an-conf").textContent =
      `${total ? (stats.avg_confidence * 100).toFixed(1) : "0.0"}%`;
    document.getElementById("an-latency").textContent = `${stats.avg_processing_ms || 0} ms`;
    document.getElementById("an-empty-msg").classList.toggle("hidden", total > 0);
    renderDonut(counts, total);

    // Session tables (safe DOM construction only)
    const renderRows = (tbody) => {
      tbody.textContent = "";
      const sessions = stats.recent_sessions || [];
      if (!sessions.length) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 7;
        td.className = "table-empty";
        td.textContent = "No session history recorded yet.";
        tr.appendChild(td);
        tbody.appendChild(tr);
        return;
      }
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
        tbody.appendChild(tr);
      });
    };

    renderRows(document.getElementById("ov-recent-body"));
    renderRows(document.getElementById("an-log-body"));
  }

  function renderDonut(counts, total) {
    const svg = document.getElementById("an-donut");
    const legend = document.getElementById("an-legend");
    const radius = 56;
    const circumference = 2 * Math.PI * radius;

    svg.textContent = "";
    legend.textContent = "";

    const bgCircle = document.createElementNS("http://www.w3.org/2000/svg", "circle");
    bgCircle.setAttribute("cx", "80");
    bgCircle.setAttribute("cy", "80");
    bgCircle.setAttribute("r", String(radius));
    bgCircle.setAttribute("fill", "none");
    bgCircle.setAttribute("stroke", "#22313D");
    bgCircle.setAttribute("stroke-width", "16");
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
        seg.setAttribute("stroke-width", "16");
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
    centerText.setAttribute("fill", "#EAF2F0");
    centerText.setAttribute("font-size", "18");
    centerText.setAttribute("font-weight", "700");
    centerText.textContent = String(total);
    svg.appendChild(centerText);
  }

  // Session Reset & Export
  async function resetSession() {
    const res = await fetch("/api/reset", { method: "POST" });
    if (res.ok) {
      const data = await res.json();
      if (data.session_stats) renderSessionStats(data.session_stats);
      document.getElementById("ov-last-emoji").textContent = "◎";
      document.getElementById("ov-last-label").textContent = "No scans recorded yet";
      document.getElementById("ov-last-meta").textContent =
        "Start Live Detection or analyze an image to view predictions.";
    }
  }

  ["btn-ov-reset", "btn-an-clear", "btn-set-reset"].forEach((id) =>
    document.getElementById(id).addEventListener("click", resetSession)
  );

  document.getElementById("btn-export-json").addEventListener("click", () => {
    const payload = state.lastStats || { total_predictions: 0, recent_sessions: [] };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "emotix-session-analytics.json";
    a.click();
    URL.revokeObjectURL(url);
  });

  // Camera Permission Inspector
  async function checkCameraPermission() {
    const badge = document.getElementById("perm-badge");
    if (!navigator.permissions || !navigator.permissions.query) {
      badge.textContent = "Prompt on Use";
      return;
    }
    try {
      const status = await navigator.permissions.query({ name: "camera" });
      badge.textContent = status.state;
      badge.className =
        status.state === "granted"
          ? "chip chip-accent"
          : status.state === "denied"
          ? "chip chip-warn"
          : "chip";
    } catch {
      badge.textContent = "Prompt on Use";
    }
  }

  document.getElementById("btn-check-perm").addEventListener("click", checkCameraPermission);

  // Stored Uploads (only active when EMOTIX_ENABLE_UPLOAD_DB=true and authenticated)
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
      const data = await res.json();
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
              if (blob) img.src = URL.createObjectURL(blob);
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
        confEl.className = "mono muted-text";
        confEl.textContent = `${((item.confidence || 0) * 100).toFixed(1)}%`;
        top.appendChild(exprEl);
        top.appendChild(confEl);

        const nameEl = document.createElement("div");
        nameEl.className = "upload-card-name";
        nameEl.title = String(item.filename || "");
        nameEl.textContent = String(item.filename || "");

        const timeEl = document.createElement("div");
        timeEl.className = "muted-text mono";
        timeEl.textContent = String(item.created_at || "").replace("T", " ").replace("+00:00", "");

        const actions = document.createElement("div");
        actions.className = "upload-card-actions";
        const delBtn = document.createElement("button");
        delBtn.className = "btn btn-ghost btn-sm";
        delBtn.type = "button";
        delBtn.textContent = "Delete";
        delBtn.addEventListener("click", async () => {
          await fetch(`/api/uploads/${encodeURIComponent(item.id)}`, {
            method: "DELETE",
            headers: authHeaders(),
          });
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
    await fetch("/api/uploads/clear", { method: "POST", headers: authHeaders() });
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

  // Boot
  const initialHash = window.location.hash.replace("#", "");
  if (VIEW_META[initialHash]) switchView(initialHash);
  refreshHealth();
  refreshStoredUploads();
  checkCameraPermission();
  setInterval(refreshHealth, 15000);
})();
