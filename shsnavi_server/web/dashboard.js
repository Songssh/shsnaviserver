"use strict";

const state = {
  status: null,
  capture: null,
  events: new Map(),
  socket: null,
  reconnectTimer: null,
  serverClockReceivedAt: 0,
  captureRequestPending: false,
  navigation: null,
  camera: null,
  cameraDevices: [],
  cameraRequestPending: false,
  cameraStreamActive: false,
  cameraSelectionDirty: false,
};

const $ = (id) => document.getElementById(id);

function text(id, value) {
  $(id).textContent = value ?? "\u2014";
}

function eventType(event) {
  const message = event?.message;
  if (message && typeof message === "object" && !Array.isArray(message)) {
    return typeof message.type === "string" ? message.type : "json.object";
  }
  return `json.${message === null ? "null" : typeof message}`;
}

function formatDurationClock(totalSeconds) {
  if (!Number.isFinite(totalSeconds)) return "\u2014";
  const seconds = Math.max(0, Math.floor(totalSeconds));
  const days = Math.floor(seconds / 86400);
  const hours = Math.floor((seconds % 86400) / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const remainder = seconds % 60;
  const clock = [hours, minutes, remainder].map((part) => String(part).padStart(2, "0")).join(":");
  return days ? `${days}d ${clock}` : clock;
}

function formatTime(value, includeDate = false) {
  if (!value) return "\u2014";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  return new Intl.DateTimeFormat(undefined, {
    ...(includeDate ? { month: "short", day: "2-digit" } : {}),
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
    hour12: false,
  }).format(date);
}

function ageSeconds(value) {
  if (!value) return null;
  const parsed = new Date(value).getTime();
  return Number.isNaN(parsed) ? null : Math.max(0, (Date.now() - parsed) / 1000);
}

function timeAgo(value) {
  const seconds = ageSeconds(value);
  if (seconds === null) return "\u2014";
  if (seconds < 60) return `${seconds.toFixed(1)}s ago`;
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`;
  if (seconds < 86400) return `${Math.floor(seconds / 3600)}h ago`;
  return `${Math.floor(seconds / 86400)}d ago`;
}

function formatBytes(bytes) {
  const value = Number(bytes || 0);
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KB`;
  return `${(value / (1024 * 1024)).toFixed(1)} MB`;
}

function setPill(id, className, label) {
  const badge = $(id);
  badge.className = `status-pill ${className}`;
  const labelNode = badge.lastChild;
  if (labelNode) labelNode.textContent = label;
}

function renderStatus(status) {
  state.status = status;
  state.serverClockReceivedAt = Date.now();
  const server = status.server || {};
  const android = status.android || {};
  const device = android.device || {};

  text("server-version", server.version);
  text("protocol-version", server.protocol_version ? `v${server.protocol_version}` : "\u2014");
  text("server-message-count", Number(server.total_received_messages || 0).toLocaleString());
  text("server-uptime", formatDurationClock(server.uptime_seconds));
  text("server-time", formatTime(server.current_time, true));

  const connected = Boolean(android.connected);
  setPill("android-status", connected ? "online" : "disconnected", connected ? "CONNECTED" : "DISCONNECTED");
  text("socket-state", android.socket_state || (connected ? "CONNECTED" : "DISCONNECTED"));
  $("socket-state").className = connected ? "state-connected" : "state-disconnected";

  text("device-name", device.device_name || (connected ? "Unknown Android device" : "No device connected"));
  text("device-manufacturer", device.manufacturer);
  text("device-model", device.model);
  text("android-version", device.android_version);
  text("app-version", device.app_version);
  text("remote-ip", android.remote_ip);
  text("session-id", android.session_id);
  text("android-message-count", Number(android.messages_received || 0).toLocaleString());
  renderCapabilities(android.capabilities);
  renderLiveTimes();
}

function renderCapabilities(capabilities) {
  const container = $("capabilities-list");
  container.replaceChildren();
  if (!capabilities) {
    const empty = document.createElement("em");
    empty.textContent = "Not reported";
    container.append(empty);
    return;
  }
  const actions = Array.isArray(capabilities.actions) ? capabilities.actions : [];
  if (!actions.length) {
    const empty = document.createElement("em");
    empty.textContent = "No actions reported";
    container.append(empty);
    return;
  }
  for (const action of actions) {
    const chip = document.createElement("code");
    chip.textContent = action;
    container.append(chip);
  }
}

function dashboardDestination(value) {
  if (typeof value === "string") return value;
  if (!value || typeof value !== "object") return "\u2014";
  return value.name || value.address || value.provider_place_id || "\u2014";
}

function renderNavigation(snapshot) {
  state.navigation = snapshot;
  const navigation = snapshot?.navigation_state;
  const data = navigation?.data || {};
  const route = snapshot?.current_route;
  text("dashboard-navigation-mode", data.mode);
  text("dashboard-navigation-guidance", data.guidance_active === true ? "ACTIVE" : data.guidance_active === false ? "INACTIVE" : "\u2014");
  text("dashboard-navigation-destination", dashboardDestination(data.destination || route?.destination));
  text("dashboard-navigation-route", route?.selected_route_id);
  text("dashboard-location-updated", timeAgo(snapshot?.latest_location?.received_at));
}

function currentHealth(android) {
  if (!android.connected) return "DISCONNECTED";
  const reference = android.last_heartbeat_at || android.connected_at;
  const age = ageSeconds(reference) ?? 0;
  const healthy = Number(android.heartbeat_healthy_seconds || 10);
  const stale = Number(android.heartbeat_stale_after_seconds || 30);
  if (age <= healthy) return "HEALTHY";
  if (age <= stale) return "STALE";
  return "UNRESPONSIVE";
}

function renderLiveTimes() {
  const status = state.status;
  if (!status) return;
  const server = status.server || {};
  const android = status.android || {};
  const elapsed = Math.max(0, (Date.now() - state.serverClockReceivedAt) / 1000);
  text("server-uptime", formatDurationClock(Number(server.uptime_seconds || 0) + elapsed));
  if (server.current_time) {
    text("server-time", formatTime(new Date(server.current_time).getTime() + elapsed * 1000, true));
  }

  text("connected-time", timeAgo(android.connected_at));
  text("last-message", timeAgo(android.last_message_at));
  text("last-heartbeat", timeAgo(android.last_heartbeat_at));

  const health = currentHealth(android);
  const healthClass = health.toLowerCase();
  text("health-state", health);
  $("health-state").className = `state-${healthClass}`;
  $("heartbeat-health").className = `heartbeat-health ${healthClass}`;

  let healthLabel;
  if (health === "DISCONNECTED") healthLabel = "Waiting for Android connection";
  else if (!android.last_heartbeat_at) healthLabel = `No heartbeat yet \u00b7 connected ${timeAgo(android.connected_at)}`;
  else healthLabel = `${health} \u00b7 heartbeat ${timeAgo(android.last_heartbeat_at)}`;
  text("heartbeat-health-label", healthLabel);
}

function renderCapture(capture) {
  state.capture = capture;
  const recording = Boolean(capture?.recording);
  setPill("capture-status", recording ? "recording" : "idle", recording ? "RECORDING" : "IDLE");
  text("capture-started", recording ? formatTime(capture.started_at) : "\u2014");
  text("capture-events", Number(capture?.event_count || 0).toLocaleString());
  text("capture-size", formatBytes(capture?.bytes_written));
  $("capture-start-button").disabled = recording || state.captureRequestPending;
  $("capture-stop-button").disabled = !recording || state.captureRequestPending;
}

function cameraFeedback(message, isError = false) {
  text("camera-feedback", message || "");
  $("camera-feedback").classList.toggle("error", isError);
}

function formatCameraFps(actual, reported) {
  const actualText = actual !== null && actual !== undefined && Number.isFinite(Number(actual)) ? Number(actual).toFixed(1) : "\u2014";
  const reportedText = reported !== null && reported !== undefined && Number.isFinite(Number(reported)) ? Number(reported).toFixed(1) : "\u2014";
  return `${actualText} / ${reportedText}`;
}

function stopCameraPreview() {
  const preview = $("camera-preview");
  preview.removeAttribute("src");
  preview.hidden = true;
  state.cameraStreamActive = false;
  $("camera-preview-placeholder").hidden = false;
}

function startCameraPreview() {
  if (state.cameraStreamActive) return;
  const preview = $("camera-preview");
  const placeholder = $("camera-preview-placeholder");
  placeholder.hidden = false;
  placeholder.querySelector("strong").textContent = "Waiting for camera frame";
  placeholder.querySelector("small").textContent = "The server owns the camera and is preparing the MJPEG preview.";
  preview.hidden = true;
  preview.src = `/api/camera/stream?t=${Date.now()}`;
  state.cameraStreamActive = true;
}

function renderCameraStatus(camera) {
  state.camera = camera;
  const opened = Boolean(camera?.opened);
  const error = camera?.last_error || "";
  const selected = camera?.selected_device;
  setPill("camera-status", opened ? "online" : error ? "disconnected" : "idle", opened ? "OPEN" : error ? "ERROR" : "STOPPED");

  text("camera-device-name", selected?.name);
  text("camera-resolution", camera?.width && camera?.height ? `${camera.width} \u00d7 ${camera.height}` : "\u2014");
  text("camera-fps", formatCameraFps(camera?.actual_fps, camera?.reported_fps));
  text("camera-frame-age", camera?.last_frame_age_seconds !== null && camera?.last_frame_age_seconds !== undefined && Number.isFinite(Number(camera.last_frame_age_seconds)) ? `${Number(camera.last_frame_age_seconds).toFixed(2)} s` : "\u2014");
  text("camera-error", error);

  if (!state.cameraSelectionDirty && selected?.id && $("camera-device").querySelector(`option[value="${CSS.escape(selected.id)}"]`)) {
    $("camera-device").value = selected.id;
  }

  const hasDevices = state.cameraDevices.length > 0;
  const selectedValue = $("camera-device").value;
  const alreadyOpen = opened && selectedValue === selected?.id;
  $("camera-device").disabled = !hasDevices || state.cameraRequestPending;
  $("camera-refresh-button").disabled = state.cameraRequestPending;
  $("camera-start-button").disabled = !hasDevices || !selectedValue || state.cameraRequestPending || alreadyOpen;
  $("camera-start-button").textContent = opened && !alreadyOpen ? "Switch Camera" : "Start / Open";
  $("camera-stop-button").disabled = !opened || state.cameraRequestPending;

  if (opened) {
    startCameraPreview();
  } else {
    stopCameraPreview();
    const placeholder = $("camera-preview-placeholder");
    placeholder.querySelector("strong").textContent = error ? "Camera unavailable" : "Camera preview stopped";
    placeholder.querySelector("small").textContent = error || "Select a device and open the camera to start preview.";
  }
}

function renderCameraDevices(payload) {
  const select = $("camera-device");
  const previous = state.cameraSelectionDirty ? select.value : state.camera?.selected_device?.id || select.value;
  state.cameraDevices = Array.isArray(payload?.devices) ? payload.devices : [];
  select.replaceChildren();

  if (!state.cameraDevices.length) {
    const option = document.createElement("option");
    option.value = "";
    option.textContent = "No camera devices detected";
    select.append(option);
  } else {
    for (const device of state.cameraDevices) {
      const option = document.createElement("option");
      option.value = device.id;
      option.textContent = `${device.name} (${device.backend_name})`;
      select.append(option);
    }
    if (state.cameraDevices.some((device) => device.id === previous)) select.value = previous;
    else state.cameraSelectionDirty = false;
  }

  $("camera-empty").hidden = state.cameraDevices.length > 0;
  select.disabled = !state.cameraDevices.length || state.cameraRequestPending;
  text("camera-error", payload?.last_error || state.camera?.last_error || "");
}

async function refreshCameraDevices(force = false) {
  if (state.cameraRequestPending) return;
  state.cameraRequestPending = true;
  renderCameraStatus(state.camera || {});
  cameraFeedback("Searching for frame-producing camera devices...");
  try {
    const response = await fetch(`/api/camera/devices${force ? "?refresh=true" : ""}`, { cache: "no-store" });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail?.message || `HTTP ${response.status}`);
    renderCameraDevices(payload);
    cameraFeedback(payload.count ? `${payload.count} camera device${payload.count === 1 ? "" : "s"} detected` : "No camera devices detected", Boolean(payload.last_error));
  } catch (error) {
    cameraFeedback(error.message || "Camera device refresh failed", true);
  } finally {
    state.cameraRequestPending = false;
    await refreshCameraStatus();
  }
}

async function refreshCameraStatus() {
  try {
    const response = await fetch("/api/camera/status", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    renderCameraStatus(await response.json());
  } catch (error) {
    console.warn("Camera status refresh failed", error);
  }
}

async function changeCamera(action) {
  if (state.cameraRequestPending) return;
  const deviceId = $("camera-device").value;
  if (action === "select" && !deviceId) return;
  state.cameraRequestPending = true;
  renderCameraStatus(state.camera || {});
  cameraFeedback(action === "select" ? "Opening camera..." : "Stopping camera...");
  try {
    const response = await fetch(`/api/camera/${action}`, {
      method: "POST",
      headers: action === "select" ? { "Content-Type": "application/json" } : undefined,
      body: action === "select" ? JSON.stringify({ device_id: deviceId }) : undefined,
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail?.message || `HTTP ${response.status}`);
    if (action === "select") state.cameraSelectionDirty = false;
    renderCameraStatus(payload);
    cameraFeedback(action === "select" ? `${payload.selected_device?.name || "Camera"} opened` : "Camera stopped");
  } catch (error) {
    cameraFeedback(error.message || "Camera request failed", true);
    await refreshCameraStatus();
  } finally {
    state.cameraRequestPending = false;
    renderCameraStatus(state.camera || {});
  }
}

function captureFeedback(message, isError = false) {
  text("capture-feedback", message || "");
  $("capture-feedback").classList.toggle("error", isError);
}

async function changeCapture(action) {
  if (state.captureRequestPending) return;
  state.captureRequestPending = true;
  renderCapture(state.capture || { recording: false });
  captureFeedback(action === "start" ? "Starting capture..." : "Finalizing capture...");
  try {
    const response = await fetch(`/api/capture/${action}`, { method: "POST" });
    const payload = await response.json();
    if (!response.ok) {
      const detail = payload.detail;
      throw new Error(detail?.message || `HTTP ${response.status}`);
    }
    renderCapture(payload);
    captureFeedback(action === "start" ? `Recording to ${payload.path}` : `Capture saved \u00b7 ${payload.event_count} events`);
  } catch (error) {
    captureFeedback(error.message || "Capture request failed", true);
  } finally {
    state.captureRequestPending = false;
    renderCapture(state.capture || { recording: false });
  }
}

function addEvent(event) {
  if (!event || !Number.isFinite(Number(event.id))) return;
  state.events.set(Number(event.id), event);
  if (state.events.size > 1000) state.events.delete(state.events.keys().next().value);
  renderActivity();
}

function renderActivity() {
  const container = $("recent-activity");
  const recent = [...state.events.values()].slice(-8).reverse();
  container.replaceChildren();
  if (!recent.length) {
    const empty = document.createElement("p");
    empty.className = "empty-state";
    empty.textContent = "Waiting for Android activity...";
    container.append(empty);
    return;
  }

  for (const event of recent) {
    const row = document.createElement("div");
    row.className = "activity-item";
    const eventTime = document.createElement("span");
    eventTime.className = "activity-time";
    eventTime.textContent = formatTime(event.received_at);
    const type = document.createElement("span");
    type.className = "activity-type";
    type.textContent = eventType(event);
    const kind = document.createElement("span");
    kind.className = "activity-kind";
    kind.textContent = event.kind || "message";
    row.append(eventTime, type, kind);
    container.append(row);
  }
}

function setSocketState(connected) {
  $("live-indicator").classList.toggle("offline", !connected);
  text("live-label", connected ? "Live updates" : "Reconnecting");
}

function connectSocket() {
  clearTimeout(state.reconnectTimer);
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${scheme}://${location.host}/ws/debug`);
  state.socket = socket;
  socket.addEventListener("open", () => setSocketState(true));
  socket.addEventListener("message", ({ data }) => {
    try {
      const packet = JSON.parse(data);
      if (packet.event === "snapshot") {
        renderStatus(packet.data.status);
        renderCapture(packet.data.capture || { recording: false });
        renderNavigation(packet.data.navigation);
        state.events.clear();
        for (const event of packet.data.messages || []) state.events.set(Number(event.id), event);
        renderActivity();
      } else if (packet.event === "status") renderStatus(packet.data);
      else if (packet.event === "navigation_snapshot") renderNavigation(packet.data);
      else if (packet.event === "message") addEvent(packet.data);
      else if (packet.event === "capture_status") renderCapture(packet.data);
    } catch (error) {
      console.warn("Invalid debug WebSocket payload", error);
    }
  });
  socket.addEventListener("close", () => {
    setSocketState(false);
    state.reconnectTimer = setTimeout(connectSocket, 1500);
  });
  socket.addEventListener("error", () => socket.close());
}

async function refreshStatus() {
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    renderStatus(await response.json());
  } catch (error) {
    console.warn("Status refresh failed", error);
  }
}

async function refreshCapture() {
  try {
    const response = await fetch("/api/capture/status", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    renderCapture(await response.json());
  } catch (error) {
    console.warn("Capture status refresh failed", error);
  }
}

async function refreshNavigation() {
  try {
    const response = await fetch("/api/navigation/snapshot", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    renderNavigation(await response.json());
  } catch (error) {
    console.warn("Navigation snapshot refresh failed", error);
  }
}

$("capture-start-button").addEventListener("click", () => changeCapture("start"));
$("capture-stop-button").addEventListener("click", () => changeCapture("stop"));
$("camera-refresh-button").addEventListener("click", () => refreshCameraDevices(true));
$("camera-start-button").addEventListener("click", () => changeCamera("select"));
$("camera-stop-button").addEventListener("click", () => changeCamera("stop"));
$("camera-device").addEventListener("change", () => {
  state.cameraSelectionDirty = true;
  renderCameraStatus(state.camera || {});
});
$("camera-preview").addEventListener("load", () => {
  $("camera-preview").hidden = false;
  $("camera-preview-placeholder").hidden = true;
});
$("camera-preview").addEventListener("error", () => {
  state.cameraStreamActive = false;
  $("camera-preview").removeAttribute("src");
  $("camera-preview").hidden = true;
  $("camera-preview-placeholder").hidden = false;
  if (state.camera?.opened) setTimeout(startCameraPreview, 1000);
});
connectSocket();
refreshStatus();
refreshCapture();
refreshNavigation();
refreshCameraDevices();
setInterval(renderLiveTimes, 250);
setInterval(refreshStatus, 5000);
setInterval(refreshCapture, 3000);
setInterval(refreshNavigation, 5000);
setInterval(refreshCameraStatus, 1000);
