"use strict";

(() => {
  const preview = document.getElementById("camera-preview");
  const stateOverlay = document.getElementById("camera-state");
  const stateLabel = document.getElementById("camera-state-label");
  const stateDetail = document.getElementById("camera-state-detail");
  const stateSpinner = document.getElementById("camera-state-spinner");
  const controls = document.getElementById("camera-controls");
  const cameraInfo = document.getElementById("camera-info");
  const settingsToggle = document.getElementById("camera-settings-toggle");
  const recordingToggle = document.getElementById("recording-toggle");
  const recordingActionLabel = document.getElementById("recording-action-label");
  const recordingDuration = document.getElementById("recording-duration");
  const settingsClose = document.getElementById("camera-settings-close");
  const settingsPanel = document.getElementById("camera-settings-panel");
  const settingsForm = document.getElementById("camera-settings-form");
  const resolutionPreset = document.getElementById("camera-resolution-preset");
  const widthInput = document.getElementById("camera-width");
  const heightInput = document.getElementById("camera-height");
  const fpsPreset = document.getElementById("camera-fps-preset");
  const fpsInput = document.getElementById("camera-fps");
  const customFpsField = document.getElementById("camera-custom-fps-field");
  const applyButton = document.getElementById("camera-settings-apply");
  const feedback = document.getElementById("camera-settings-feedback");
  const requestedSummary = document.getElementById("camera-requested-summary");
  const actualSummary = document.getElementById("camera-actual-summary");
  const activeResolution = document.getElementById("camera-active-resolution");
  const activeFps = document.getElementById("camera-active-fps");
  const measuredFps = document.getElementById("camera-measured-fps");
  const showCameraInfoInput = document.getElementById("show-camera-info");
  const laneDetectionInput = document.getElementById("lane-detection-enabled");
  const laneCorrectionInput = document.getElementById("lane-correction-enabled");
  const laneOverlayInput = document.getElementById("lane-overlay-enabled");
  const laneModel = document.getElementById("lane-model");
  const laneStatus = document.getElementById("lane-status");
  const laneModelLoad = document.getElementById("lane-model-load");
  const laneWarmup = document.getElementById("lane-warmup");
  const lanePreprocessing = document.getElementById("lane-preprocessing");
  const laneInference = document.getElementById("lane-inference");
  const lanePostprocessing = document.getElementById("lane-postprocessing");
  const laneCorrectionTime = document.getElementById("lane-correction-time");
  const laneTracks = document.getElementById("lane-tracks");
  const laneOverlayTime = document.getElementById("lane-overlay-time");
  const laneProcessing = document.getElementById("lane-processing");
  const laneFps = document.getElementById("lane-fps");
  const laneStatusDetail = document.getElementById("lane-status-detail");
  const recordingSettingsForm = document.getElementById("recording-settings-form");
  const recordingWidth = document.getElementById("recording-width");
  const recordingHeight = document.getElementById("recording-height");
  const recordingFps = document.getElementById("recording-fps");
  const recordingSegmentSeconds = document.getElementById("recording-segment-seconds");
  const recordingQueueSize = document.getElementById("recording-queue-size");
  const recordingOutputDirectory = document.getElementById("recording-output-directory");
  const recordingSettingsApply = document.getElementById("recording-settings-apply");
  const recordingFeedback = document.getElementById("recording-feedback");
  const recordingStatusLabel = document.getElementById("recording-status");
  const recordingMode = document.getElementById("recording-mode");
  const recordingFilename = document.getElementById("recording-filename");
  const recordingFrames = document.getElementById("recording-frames");
  const recordingDrops = document.getElementById("recording-drops");
  const recordingBytes = document.getElementById("recording-bytes");
  const originalStreamPath = preview.dataset.streamSrc;
  const laneStreamPath = preview.dataset.laneStreamSrc;
  const CAMERA_INFO_STORAGE_KEY = "shsnavi.cameraView.showCameraInfo";
  const LANE_OVERLAY_STORAGE_KEY = "shsnavi.cameraView.laneOverlay";

  let latestStatus = null;
  let latestSettings = null;
  let streamAttached = false;
  let streamLoaded = false;
  let retryAfter = 0;
  let applying = false;
  let formInitialized = false;
  let showCameraInfo = readCameraInfoPreference();
  let laneOverlay = readLaneOverlayPreference();
  let latestLaneStatus = null;
  let laneUpdating = false;
  let activeStreamPath = originalStreamPath;
  let laneStreamFailedUntil = 0;
  let latestRecordingStatus = null;
  let recordingUpdating = false;
  let recordingSettingsUpdating = false;

  function readCameraInfoPreference() {
    try {
      const stored = window.localStorage.getItem(CAMERA_INFO_STORAGE_KEY);
      if (stored === "true") return true;
      if (stored === "false") return false;
    } catch (error) {
      // Storage can be unavailable in privacy-restricted browser contexts.
    }
    return false;
  }

  function storeCameraInfoPreference(value) {
    try {
      window.localStorage.setItem(CAMERA_INFO_STORAGE_KEY, String(value));
    } catch (error) {
      // Keep the in-page preference even when persistence is unavailable.
    }
  }

  function readLaneOverlayPreference() {
    try {
      const stored = window.localStorage.getItem(LANE_OVERLAY_STORAGE_KEY);
      if (stored === "true") return true;
      if (stored === "false") return false;
    } catch (error) {
      // Storage can be unavailable in privacy-restricted browser contexts.
    }
    return false;
  }

  function storeLaneOverlayPreference(value) {
    try {
      window.localStorage.setItem(LANE_OVERLAY_STORAGE_KEY, String(value));
    } catch (error) {
      // Keep the browser-local choice for this page lifetime.
    }
  }

  function renderCameraInfoPreference() {
    cameraInfo.hidden = !showCameraInfo;
    showCameraInfoInput.checked = showCameraInfo;
  }

  function positiveNumber(value) {
    const number = Number(value);
    return Number.isFinite(number) && number > 0 ? number : null;
  }

  function formatFps(value) {
    const number = positiveNumber(value);
    if (number === null) return "—";
    return Number.isInteger(number) ? String(number) : number.toFixed(2).replace(/0+$/, "").replace(/\.$/, "");
  }

  function formatMilliseconds(value) {
    if (value === null || value === undefined || value === "") return "—";
    const number = Number(value);
    return Number.isFinite(number) && number >= 0 ? `${number.toFixed(1)} ms` : "—";
  }

  function formatDuration(value) {
    const totalSeconds = Math.max(0, Math.floor(Number(value) || 0));
    const hours = Math.floor(totalSeconds / 3600);
    const minutes = Math.floor((totalSeconds % 3600) / 60);
    const seconds = totalSeconds % 60;
    return hours > 0
      ? `${String(hours).padStart(2, "0")}:${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`
      : `${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
  }

  function formatBytes(value) {
    const bytes = Math.max(0, Number(value) || 0);
    if (bytes < 1024) return `${Math.round(bytes)} B`;
    if (bytes < 1024 ** 2) return `${(bytes / 1024).toFixed(1)} KiB`;
    if (bytes < 1024 ** 3) return `${(bytes / (1024 ** 2)).toFixed(1)} MiB`;
    return `${(bytes / (1024 ** 3)).toFixed(2)} GiB`;
  }

  function completeSettings(settings) {
    return positiveNumber(settings?.width) !== null
      && positiveNumber(settings?.height) !== null
      && positiveNumber(settings?.fps) !== null;
  }

  function formatSettings(settings) {
    const width = positiveNumber(settings?.width);
    const height = positiveNumber(settings?.height);
    if (width === null || height === null) return "—";
    return `${width} × ${height} @ ${formatFps(settings?.fps)} FPS`;
  }

  function settingsMatch(requested, actual) {
    if (!completeSettings(requested) || !completeSettings(actual)) return false;
    return Number(requested.width) === Number(actual.width)
      && Number(requested.height) === Number(actual.height)
      && Math.abs(Number(requested.fps) - Number(actual.fps)) < 0.01;
  }

  function showState(label, detail = "", spinning = false) {
    stateLabel.textContent = label;
    stateDetail.textContent = detail;
    stateSpinner.hidden = !spinning;
    stateOverlay.hidden = false;
  }

  function showPreview() {
    preview.hidden = false;
    stateOverlay.hidden = true;
  }

  function detachStream() {
    if (streamAttached) preview.removeAttribute("src");
    streamAttached = false;
    streamLoaded = false;
    preview.hidden = true;
  }

  function attachStream() {
    if (streamAttached || !activeStreamPath || Date.now() < retryAfter) return;
    streamAttached = true;
    streamLoaded = false;
    preview.hidden = true;
    preview.src = `${activeStreamPath}?view=${Date.now()}`;
  }

  function selectStream(path) {
    if (!path || path === activeStreamPath) return;
    detachStream();
    activeStreamPath = path;
    retryAfter = 0;
    if (latestStatus?.opened) attachStream();
  }

  function updateApplyState() {
    applyButton.disabled = applying || !latestStatus?.opened;
    applyButton.textContent = applying ? "Applying…" : "Apply";
  }

  function selectResolutionPreset() {
    const value = `${widthInput.value}x${heightInput.value}`;
    resolutionPreset.value = Array.from(resolutionPreset.options).some((option) => option.value === value)
      ? value
      : "custom";
  }

  function selectFpsPreset() {
    const value = formatFps(fpsInput.value);
    fpsPreset.value = ["15", "24", "30", "60"].includes(value) ? value : "custom";
    customFpsField.hidden = fpsPreset.value !== "custom";
  }

  function fillSettingsForm(settings) {
    if (!completeSettings(settings)) return;
    widthInput.value = String(Number(settings.width));
    heightInput.value = String(Number(settings.height));
    fpsInput.value = formatFps(settings.fps);
    selectResolutionPreset();
    selectFpsPreset();
    formInitialized = true;
  }

  function renderSettings(settings, { syncInputs = false } = {}) {
    latestSettings = settings;
    const requested = settings?.requested || {};
    const actual = settings?.actual || {};
    requestedSummary.textContent = formatSettings(requested);
    actualSummary.textContent = formatSettings(actual);
    activeResolution.textContent = positiveNumber(actual.width) !== null && positiveNumber(actual.height) !== null
      ? `${Number(actual.width)} × ${Number(actual.height)}`
      : "— × —";
    activeFps.textContent = `${formatFps(actual.fps)} FPS`;

    if (syncInputs || !formInitialized) {
      if (completeSettings(requested)) fillSettingsForm(requested);
      else if (completeSettings(actual)) fillSettingsForm(actual);
    }
  }

  function renderStatus(status) {
    latestStatus = status;
    const opened = Boolean(status?.opened);
    const error = status?.last_error;
    const hasFrame = Number(status?.frame_sequence || 0) > 0 && Boolean(status?.last_frame_at);
    renderSettings(status?.settings || latestSettings || {}, { syncInputs: !formInitialized });
    measuredFps.textContent = `Capture ${formatFps(status?.capture_fps ?? status?.measured_fps ?? status?.actual_fps)} FPS`;
    updateApplyState();

    if (!opened) {
      detachStream();
      if (status?.recovering) showState("Recovering camera...", error || "Waiting for camera", true);
      else if (error) showState("Camera error", error);
      else showState("Camera stopped");
      return;
    }

    attachStream();
    if (error) {
      preview.hidden = true;
      showState("Camera error", error);
    } else if (!hasFrame || !streamLoaded) {
      preview.hidden = true;
      showState("Waiting for camera frame...", "", true);
    } else {
      showPreview();
    }
  }

  function laneStateLabel(state) {
    return {
      disabled: "Disabled",
      no_camera: "No camera",
      model_missing: "Model missing",
      loading: "Loading",
      running: "Running",
      error: "Error",
    }[state] || "Unknown";
  }

  function renderLaneStatus(status) {
    latestLaneStatus = status;
    const enabled = Boolean(status?.enabled);
    const state = String(status?.state || "disabled");
    const overlayReady = enabled
      && state === "running"
      && Boolean(status?.overlay_available)
      && Date.now() >= laneStreamFailedUntil;

    laneDetectionInput.checked = enabled;
    laneDetectionInput.disabled = laneUpdating;
    laneCorrectionInput.checked = Boolean(status?.correction_enabled);
    laneCorrectionInput.disabled = laneUpdating || !enabled;
    laneOverlayInput.checked = laneOverlay;
    laneModel.textContent = status?.model || status?.model_id || "—";
    laneStatus.textContent = laneStateLabel(state);
    laneStatus.dataset.state = state;
    laneModelLoad.textContent = formatMilliseconds(status?.model_load_ms);
    laneWarmup.textContent = formatMilliseconds(status?.warmup_ms);
    lanePreprocessing.textContent = formatMilliseconds(status?.preprocessing_ms);
    laneInference.textContent = formatMilliseconds(status?.inference_ms);
    lanePostprocessing.textContent = formatMilliseconds(status?.postprocessing_ms);
    laneCorrectionTime.textContent = formatMilliseconds(status?.correction_ms);
    laneTracks.textContent = String(Math.max(0, Number(status?.tracks) || 0));
    laneOverlayTime.textContent = formatMilliseconds(status?.overlay_ms);
    laneProcessing.textContent = formatMilliseconds(status?.processing_ms);
    laneFps.textContent = positiveNumber(status?.fps) === null
      ? "—"
      : `${Number(status.fps).toFixed(1)} FPS`;

    const detail = status?.error || status?.model_error;
    if (detail) laneStatusDetail.textContent = detail;
    else if (laneOverlay && !overlayReady) {
      laneStatusDetail.textContent = "Showing original stream until lane overlay is available.";
    } else laneStatusDetail.textContent = "";

    selectStream(laneOverlay && overlayReady ? laneStreamPath : originalStreamPath);
  }

  function setRecordingSettingsDisabled(disabled) {
    [recordingWidth, recordingHeight, recordingFps, recordingSegmentSeconds, recordingQueueSize]
      .forEach((input) => { input.disabled = disabled; });
    recordingSettingsApply.disabled = disabled || recordingSettingsUpdating;
    recordingSettingsApply.textContent = recordingSettingsUpdating
      ? "Saving…"
      : "Save recording settings";
  }

  function renderRecordingSettings(settings) {
    if (!settings) return;
    recordingWidth.value = String(settings.width ?? "");
    recordingHeight.value = String(settings.height ?? "");
    recordingFps.value = formatFps(settings.fps);
    recordingSegmentSeconds.value = String(settings.segment_seconds ?? 300);
    recordingQueueSize.value = String(settings.queue_size ?? 4);
    recordingOutputDirectory.value = String(settings.output_directory || "recordings");
  }

  function renderRecordingStatus(status) {
    latestRecordingStatus = status;
    const state = String(status?.state || "idle");
    const active = Boolean(status?.recording);
    const sourceDrops = Math.max(0, Number(status?.frames_dropped_source_gap) || 0);
    const queueDrops = Math.max(0, Number(status?.frames_dropped_queue) || 0);

    recordingToggle.dataset.state = state;
    recordingToggle.disabled = recordingUpdating || state === "starting" || state === "stopping";
    recordingToggle.setAttribute("aria-pressed", String(active));
    recordingToggle.title = active ? "Stop raw camera recording" : "Start raw camera recording";
    recordingActionLabel.textContent = {
      idle: "Start Recording",
      starting: "Starting…",
      recording: "REC",
      waiting_for_camera: "REC",
      stopping: "Stopping…",
      error: "REC Error",
    }[state] || "Start Recording";
    recordingDuration.textContent = formatDuration(status?.duration_seconds);
    recordingStatusLabel.textContent = {
      idle: "Idle",
      starting: "Starting",
      recording: "Recording",
      waiting_for_camera: "Waiting for camera",
      stopping: "Stopping",
      error: "Error",
    }[state] || state;
    recordingMode.textContent = status?.resolution
      ? `${status.resolution.width} × ${status.resolution.height} @ ${formatFps(status.fps)} FPS`
      : "—";
    recordingFilename.textContent = status?.filename || status?.path || "—";
    recordingFrames.textContent = `${Math.max(0, Number(status?.frames_written) || 0)} written`;
    recordingDrops.textContent = `${sourceDrops + queueDrops} (${sourceDrops} source, ${queueDrops} queue)`;
    recordingBytes.textContent = formatBytes(status?.bytes_written);
    if (status?.last_error) {
      recordingFeedback.textContent = status.last_error;
      recordingFeedback.classList.add("error");
    }
    setRecordingSettingsDisabled(active || state === "starting" || state === "stopping");
  }

  async function refreshStatus() {
    try {
      const response = await fetch("/api/camera/status", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      renderStatus(await response.json());
    } catch (error) {
      latestStatus = null;
      updateApplyState();
      showState("Connecting...", "Waiting for Vehicle Server", true);
    }
  }

  async function refreshLaneStatus() {
    try {
      const response = await fetch("/api/perception/lane/status", { cache: "no-store" });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      renderLaneStatus(await response.json());
    } catch (error) {
      renderLaneStatus({
        enabled: false,
        state: "error",
        error: "Unable to load lane detection status",
      });
    }
  }

  async function refreshRecordingStatus() {
    try {
      const response = await fetch("/api/camera/recording/status", { cache: "no-store" });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload?.detail?.message || `HTTP ${response.status}`);
      renderRecordingStatus(payload);
    } catch (error) {
      recordingFeedback.textContent = "Unable to load recording status";
      recordingFeedback.classList.add("error");
    }
  }

  async function refreshRecordingSettings() {
    const response = await fetch("/api/camera/recording/settings", { cache: "no-store" });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload?.detail?.message || `HTTP ${response.status}`);
    renderRecordingSettings(payload);
    return payload;
  }

  async function refreshSettings(syncInputs = false) {
    const response = await fetch("/api/camera/settings", { cache: "no-store" });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload?.detail?.message || `HTTP ${response.status}`);
    renderSettings(payload, { syncInputs });
    return payload;
  }

  function setPanelOpen(open) {
    settingsPanel.hidden = !open;
    settingsToggle.setAttribute("aria-expanded", String(open));
    if (open) {
      feedback.textContent = "";
      feedback.classList.remove("error");
      refreshSettings(true).catch((error) => {
        feedback.textContent = error.message || "Unable to load camera settings";
        feedback.classList.add("error");
      });
      refreshLaneStatus();
      refreshRecordingSettings().catch((error) => {
        recordingFeedback.textContent = error.message || "Unable to load recording settings";
        recordingFeedback.classList.add("error");
      });
    }
  }

  resolutionPreset.addEventListener("change", () => {
    if (resolutionPreset.value === "custom") {
      widthInput.focus();
      return;
    }
    const [width, height] = resolutionPreset.value.split("x");
    widthInput.value = width;
    heightInput.value = height;
  });

  widthInput.addEventListener("input", selectResolutionPreset);
  heightInput.addEventListener("input", selectResolutionPreset);

  fpsPreset.addEventListener("change", () => {
    const custom = fpsPreset.value === "custom";
    customFpsField.hidden = !custom;
    if (custom) fpsInput.focus();
    else fpsInput.value = fpsPreset.value;
  });

  fpsInput.addEventListener("input", selectFpsPreset);

  showCameraInfoInput.addEventListener("change", () => {
    showCameraInfo = showCameraInfoInput.checked;
    renderCameraInfoPreference();
    storeCameraInfoPreference(showCameraInfo);
  });

  laneOverlayInput.addEventListener("change", () => {
    laneOverlay = laneOverlayInput.checked;
    storeLaneOverlayPreference(laneOverlay);
    renderLaneStatus(latestLaneStatus || { enabled: false, state: "disabled" });
  });

  laneDetectionInput.addEventListener("change", async () => {
    if (laneUpdating) return;
    laneUpdating = true;
    laneDetectionInput.disabled = true;
    laneStatusDetail.textContent = laneDetectionInput.checked
      ? "Enabling lane detection…"
      : "Disabling lane detection…";
    try {
      const response = await fetch("/api/perception/lane/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: laneDetectionInput.checked }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload?.detail?.message || `HTTP ${response.status}`);
      renderLaneStatus(payload);
    } catch (error) {
      laneStatusDetail.textContent = error.message || "Unable to update lane detection";
      await refreshLaneStatus();
    } finally {
      laneUpdating = false;
      renderLaneStatus(latestLaneStatus || { enabled: false, state: "disabled" });
    }
  });

  laneCorrectionInput.addEventListener("change", async () => {
    if (laneUpdating) return;
    laneUpdating = true;
    laneCorrectionInput.disabled = true;
    laneStatusDetail.textContent = laneCorrectionInput.checked
      ? "Enabling lane correction…"
      : "Disabling lane correction…";
    try {
      const response = await fetch("/api/perception/lane/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ correction_enabled: laneCorrectionInput.checked }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload?.detail?.message || `HTTP ${response.status}`);
      renderLaneStatus(payload);
    } catch (error) {
      laneStatusDetail.textContent = error.message || "Unable to update lane correction";
      await refreshLaneStatus();
    } finally {
      laneUpdating = false;
      renderLaneStatus(latestLaneStatus || { enabled: false, state: "disabled" });
    }
  });

  recordingToggle.addEventListener("click", async () => {
    if (recordingUpdating) return;
    recordingUpdating = true;
    recordingToggle.disabled = true;
    recordingFeedback.textContent = latestRecordingStatus?.recording
      ? "Finalizing recording…"
      : "Starting raw camera recording…";
    recordingFeedback.classList.remove("error");
    const action = latestRecordingStatus?.recording ? "stop" : "start";
    try {
      const response = await fetch(`/api/camera/recording/${action}`, { method: "POST" });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload?.detail?.message || `HTTP ${response.status}`);
      renderRecordingStatus(payload);
      recordingFeedback.textContent = action === "start"
        ? "Recording started from the raw camera feed."
        : `Recording finalized${payload.path ? ` in ${payload.path}` : ""}.`;
    } catch (error) {
      recordingFeedback.textContent = error.message || `Unable to ${action} recording`;
      recordingFeedback.classList.add("error");
    } finally {
      recordingUpdating = false;
      await refreshRecordingStatus();
    }
  });

  recordingSettingsForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (recordingSettingsUpdating || !recordingSettingsForm.reportValidity()) return;
    recordingSettingsUpdating = true;
    setRecordingSettingsDisabled(true);
    recordingFeedback.textContent = "Saving recording settings…";
    recordingFeedback.classList.remove("error");
    const request = {
      width: Number(recordingWidth.value),
      height: Number(recordingHeight.value),
      fps: Number(recordingFps.value),
      codec: "mp4v",
      container: "mp4",
      segment_seconds: Number(recordingSegmentSeconds.value),
      queue_size: Number(recordingQueueSize.value),
    };
    try {
      const response = await fetch("/api/camera/recording/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload?.detail?.message || `HTTP ${response.status}`);
      renderRecordingSettings(payload);
      recordingFeedback.textContent = "Recording settings saved.";
    } catch (error) {
      recordingFeedback.textContent = error.message || "Unable to save recording settings";
      recordingFeedback.classList.add("error");
    } finally {
      recordingSettingsUpdating = false;
      renderRecordingStatus(latestRecordingStatus || { state: "idle", recording: false });
    }
  });

  settingsForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    if (applying || !settingsForm.reportValidity()) return;

    applying = true;
    updateApplyState();
    feedback.textContent = "Applying camera settings…";
    feedback.classList.remove("error");
    const request = {
      width: Number(widthInput.value),
      height: Number(heightInput.value),
      fps: Number(fpsInput.value),
    };

    try {
      const response = await fetch("/api/camera/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(request),
      });
      const payload = await response.json();
      if (!response.ok) {
        if (payload?.detail?.settings) renderSettings(payload.detail.settings);
        throw new Error(payload?.detail?.message || `HTTP ${response.status}`);
      }
      renderSettings(payload, { syncInputs: true });
      feedback.textContent = settingsMatch(payload.requested, payload.actual)
        ? "Settings applied."
        : "Settings applied with camera fallback; see Active values.";
      await refreshStatus();
    } catch (error) {
      feedback.textContent = error.message || "Unable to apply camera settings";
      feedback.classList.add("error");
      await refreshStatus();
    } finally {
      applying = false;
      updateApplyState();
    }
  });

  settingsToggle.addEventListener("click", () => setPanelOpen(settingsPanel.hidden));
  settingsClose.addEventListener("click", () => setPanelOpen(false));
  document.addEventListener("click", (event) => {
    if (!settingsPanel.hidden && !controls.contains(event.target)) setPanelOpen(false);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !settingsPanel.hidden) setPanelOpen(false);
  });

  preview.addEventListener("load", () => {
    streamLoaded = true;
    if (latestStatus?.opened && !latestStatus?.last_error) showPreview();
  });

  preview.addEventListener("error", () => {
    const failedLaneStream = activeStreamPath === laneStreamPath;
    detachStream();
    retryAfter = Date.now() + 1500;
    if (failedLaneStream) {
      laneStreamFailedUntil = Date.now() + 5000;
      activeStreamPath = originalStreamPath;
      retryAfter = 0;
      if (latestStatus?.opened) attachStream();
      if (latestLaneStatus) renderLaneStatus(latestLaneStatus);
      return;
    }
    if (latestStatus?.opened) {
      showState(
        latestStatus.last_error ? "Camera error" : "Waiting for camera frame...",
        latestStatus.last_error || "",
        !latestStatus.last_error,
      );
    }
  });

  renderCameraInfoPreference();
  renderLaneStatus({ enabled: false, state: "disabled" });
  refreshStatus();
  refreshLaneStatus();
  refreshRecordingStatus();
  window.setInterval(refreshStatus, 1000);
  window.setInterval(refreshLaneStatus, 1000);
  window.setInterval(refreshRecordingStatus, 1000);
})();
