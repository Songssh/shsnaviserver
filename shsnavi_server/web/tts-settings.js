"use strict";

const state = { payload: null, dirty: false, loading: false, generating: false, timer: null };
const $ = (id) => document.getElementById(id);

function display(value, fallback = "—") {
  return value === null || value === undefined || value === "" ? fallback : String(value);
}

function cloneModeLabel(mode) {
  return mode === "audio_only" ? "Reference Audio Only" : mode === "audio_text" ? "Reference Audio + Text" : display(mode);
}

function setConnection(mode, label) {
  const node = $("settings-state");
  node.className = `registry-state ${mode || ""}`.trim();
  node.lastChild.textContent = label;
}

function selectedMode() {
  return document.querySelector('input[name="voice-clone-mode"]:checked')?.value || "";
}

function selectedModel() {
  return document.querySelector('input[name="tts-model"]:checked')?.value || "";
}

function modelName(modelId) {
  return state.payload?.available_models?.find((model) => model.id === modelId)?.name || display(modelId);
}

function makeModelChoice(model) {
  const label = document.createElement("label");
  label.className = "choice-card";
  const input = document.createElement("input");
  input.type = "radio";
  input.name = "tts-model";
  input.value = model.id;
  input.disabled = model.available !== true;
  input.checked = model.id === state.payload.model_id;
  input.addEventListener("change", markDirty);
  const copy = document.createElement("span");
  const title = document.createElement("strong");
  title.textContent = model.name;
  const detail = document.createElement("small");
  detail.textContent = model.available
    ? model.id
    : `${model.error || "Model is not installed."} Download this model from Models first.`;
  copy.append(title, detail);
  const badge = document.createElement("span");
  badge.className = `choice-status ${model.status}`;
  badge.textContent = String(model.status || "missing").toUpperCase();
  label.append(input, copy, badge);
  return label;
}

function renderModels() {
  $("model-options").replaceChildren(...(state.payload?.available_models || []).map(makeModelChoice));
}

function renderRuntime(runtime = {}) {
  const runtimeState = String(runtime.state || "unknown").toLowerCase();
  const badge = $("runtime-state");
  badge.className = `runtime-badge ${runtimeState}`;
  badge.textContent = runtimeState.toUpperCase();
  $("selected-model").textContent = modelName(runtime.selected_model_id || state.payload?.model_id);
  $("loaded-model").textContent = runtime.loaded_model_id ? modelName(runtime.loaded_model_id) : "Not loaded";
  $("runtime-clone-mode").textContent = cloneModeLabel(runtime.voice_clone_mode || state.payload?.voice_clone_mode);
  $("runtime-device").textContent = display(runtime.device || runtime.configured_device);
  $("switch-pending").textContent = runtime.switch_pending ? "YES" : "NO";
  const error = runtime.last_error || runtime.error;
  $("runtime-error").hidden = !error;
  $("runtime-error").textContent = error || "";
}

function voiceUsable(voice, mode = selectedMode() || state.payload?.voice_clone_mode) {
  return mode === "audio_only" ? voice.usable_audio_only : voice.usable_audio_text;
}

function renderVoices() {
  const voices = state.payload?.voice_profiles || [];
  const currentValue = $("test-voice").value;
  const options = voices.map((voice) => {
    const option = document.createElement("option");
    option.value = voice.id;
    option.disabled = !voiceUsable(voice);
    option.textContent = `${voice.name} · ${voiceUsable(voice) ? "AVAILABLE" : "UNAVAILABLE"}`;
    return option;
  });
  $("test-voice").replaceChildren(...options);
  const preferred = options.find((option) => option.value === currentValue && !option.disabled)
    || options.find((option) => option.value === "default" && !option.disabled)
    || options.find((option) => !option.disabled);
  if (preferred) $("test-voice").value = preferred.value;

  const summary = voices.map((voice) => {
    const row = document.createElement("div");
    row.className = "voice-summary-item";
    const name = document.createElement("span");
    name.textContent = voice.name;
    name.title = voice.id;
    const status = document.createElement("strong");
    const usable = voiceUsable(voice);
    status.className = usable ? "" : "unavailable";
    status.textContent = usable ? "AVAILABLE" : "UNAVAILABLE";
    row.append(name, status);
    return row;
  });
  $("voice-summary").replaceChildren(...summary);
  $("generate-test").disabled = state.generating || state.dirty || !preferred;
}

function renderSettings(payload, { preserveForm = false } = {}) {
  state.payload = payload;
  if (!preserveForm) {
    renderModels();
    const mode = document.querySelector(`input[name="voice-clone-mode"][value="${payload.voice_clone_mode}"]`);
    if (mode) mode.checked = true;
  }
  renderRuntime(payload.runtime || {});
  renderVoices();
  $("apply-settings").disabled = state.loading || state.generating || !selectedModel() || !selectedMode();
}

function markDirty() {
  state.dirty = true;
  $("apply-feedback").textContent = "Unsaved changes";
  renderVoices();
}

async function apiRequest(path, options = {}) {
  const response = await fetch(path, { cache: "no-store", ...options });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload?.detail?.message || `HTTP ${response.status}`);
  return payload;
}

async function loadSettings({ quiet = false } = {}) {
  if (state.loading) return;
  state.loading = true;
  if (!quiet) $("settings-feedback").textContent = "Refreshing TTS runtime settings…";
  try {
    const payload = await apiRequest("/api/tts/settings");
    renderSettings(payload, { preserveForm: state.dirty });
    $("settings-feedback").className = "registry-feedback";
    $("settings-feedback").textContent = "Runtime settings are available. Model loading remains lazy.";
    setConnection("online", "RUNTIME ONLINE");
  } catch (error) {
    $("settings-feedback").className = "registry-feedback error";
    $("settings-feedback").textContent = error.message || "Unable to load TTS settings";
    setConnection("error", "RUNTIME ERROR");
  } finally {
    state.loading = false;
    if (state.payload) $("apply-settings").disabled = state.generating || !selectedModel() || !selectedMode();
  }
}

async function applySettings(event) {
  event.preventDefault();
  $("apply-settings").disabled = true;
  $("apply-feedback").className = "";
  $("apply-feedback").textContent = "Saving settings…";
  try {
    const payload = await apiRequest("/api/tts/settings", {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model_id: selectedModel(), voice_clone_mode: selectedMode() }),
    });
    state.dirty = false;
    renderSettings(payload);
    $("apply-feedback").textContent = "Settings applied. The next synthesis uses this selection.";
  } catch (error) {
    $("apply-feedback").className = "error";
    $("apply-feedback").textContent = error.message || "Unable to apply settings";
  } finally {
    $("apply-settings").disabled = state.generating || !selectedModel() || !selectedMode();
  }
}

function addResultFact(label, value) {
  const row = document.createElement("div");
  const term = document.createElement("dt");
  term.textContent = label;
  const data = document.createElement("dd");
  data.textContent = display(value);
  data.title = display(value);
  row.append(term, data);
  $("result-facts").append(row);
}

function markResultUnavailable(status = "EXPIRED") {
  $("result-audio-status").className = "runtime-badge unavailable";
  $("result-audio-status").textContent = status;
  $("result-audio").hidden = true;
  $("open-result").hidden = true;
  $("download-result").hidden = true;
  $("result-expired").hidden = false;
  $("result-expired").textContent = status === "EXPIRED"
    ? "Temporary audio is no longer available."
    : "Temporary audio could not be loaded.";
}

async function resolveResultAudioFailure(url) {
  try {
    const response = await fetch(url, { cache: "no-store", headers: { Range: "bytes=0-0" } });
    if (response.status === 404) markResultUnavailable("EXPIRED");
    else if (!response.ok) markResultUnavailable("UNAVAILABLE");
  } catch (_error) {
    markResultUnavailable("UNAVAILABLE");
  }
}

function renderResult(result) {
  $("test-result").hidden = false;
  $("result-facts").replaceChildren();
  addResultFact("Model", modelName(result.model_id));
  addResultFact("Clone Mode", cloneModeLabel(result.voice_clone_mode));
  addResultFact("Voice", result.voice_profile_id);
  addResultFact("Generation", `${result.generation_ms} ms`);
  addResultFact("Audio", result.audio_duration_seconds === null ? "—" : `${result.audio_duration_seconds} s`);
  $("result-text").textContent = result.text;
  const url = `/api/tts/audio/${encodeURIComponent(result.audio_id)}`;
  const audio = $("result-audio");
  audio.hidden = false;
  audio.preload = "none";
  audio.src = url;
  audio.onerror = () => resolveResultAudioFailure(url);
  $("open-result").hidden = false;
  $("open-result").href = url;
  $("download-result").hidden = false;
  $("download-result").href = url;
  $("download-result").download = `tts-${result.audio_id}.wav`;
  $("result-expired").hidden = true;
  $("result-audio-status").className = "runtime-badge ready";
  $("result-audio-status").textContent = "AVAILABLE";
}

async function generateTest(event) {
  event.preventDefault();
  if (state.generating) return;
  state.generating = true;
  $("generate-test").disabled = true;
  $("apply-settings").disabled = true;
  $("test-feedback").className = "test-feedback";
  $("test-feedback").textContent = "Generating with the current server settings…";
  try {
    const result = await apiRequest("/api/tts/test", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ voice_profile_id: $("test-voice").value, text: $("test-text").value.trim() }),
    });
    renderResult(result);
    $("test-feedback").textContent = `Generated in ${result.generation_ms} ms.`;
  } catch (error) {
    $("test-feedback").className = "test-feedback error";
    $("test-feedback").textContent = error.message || "Test TTS generation failed";
  } finally {
    state.generating = false;
    await loadSettings({ quiet: true });
    renderVoices();
  }
}

document.querySelectorAll('input[name="voice-clone-mode"]').forEach((input) => input.addEventListener("change", markDirty));
$("settings-form").addEventListener("submit", applySettings);
$("test-form").addEventListener("submit", generateTest);
loadSettings();
state.timer = window.setInterval(() => loadSettings({ quiet: true }), 4000);
