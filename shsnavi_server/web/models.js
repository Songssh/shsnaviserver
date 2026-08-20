"use strict";

const state = {
  loading: false,
  models: [],
  voices: [],
  voicesAvailable: false,
  ollama: null,
  ttsSettings: null,
  laneStatus: null,
  refreshTimer: null,
};

const $ = (id) => document.getElementById(id);

function textElement(tag, className, value) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  element.textContent = value;
  return element;
}

function display(value, fallback = "—") {
  return value === null || value === undefined || value === "" ? fallback : String(value);
}

function runtimeLabel(runtime) {
  const labels = { torchscript: "TorchScript", transformers: "Transformers" };
  return labels[String(runtime || "").toLowerCase()] || display(runtime);
}

function setRegistryState(mode, label) {
  const indicator = $("registry-state");
  indicator.className = `registry-state ${mode || ""}`.trim();
  indicator.lastChild.textContent = label;
}

function addFact(list, label, value) {
  const row = document.createElement("div");
  row.append(textElement("dt", "", label));
  const data = document.createElement("dd");
  data.textContent = display(value);
  data.title = display(value);
  row.append(data);
  list.append(row);
}

function createDetails(model) {
  const details = document.createElement("details");
  details.className = "model-details";
  const summary = document.createElement("summary");
  summary.textContent = "View path and metadata";
  details.append(summary);

  const pathBlock = document.createElement("div");
  pathBlock.className = "detail-block";
  pathBlock.append(textElement("strong", "", "Model path"));
  pathBlock.append(textElement("code", "", display(model.path)));
  details.append(pathBlock);

  const metadataBlock = document.createElement("div");
  metadataBlock.className = "detail-block";
  metadataBlock.append(textElement("strong", "", "Metadata"));
  metadataBlock.append(textElement("pre", "", JSON.stringify(model.metadata || {}, null, 2)));
  details.append(metadataBlock);
  return details;
}

function modelDisplayStatus(model) {
  const job = model.download_job;
  if (job && ["queued", "downloading"].includes(job.status)) return "downloading";
  if (!model.available && job?.status === "failed") return "download_failed";
  return ["available", "missing", "invalid"].includes(model.status) ? model.status : "invalid";
}

function registryStatusLabel(status) {
  if (status === "available") return "FILES AVAILABLE";
  return String(status || "invalid").replace("_", " ").toUpperCase();
}

function downloadMessage(job) {
  if (!job) return "";
  if (job.progress !== null && job.progress !== undefined && Number.isFinite(Number(job.progress))) {
    return `${job.message || "Downloading..."} ${Number(job.progress).toFixed(1)}%`;
  }
  return job.message || "Downloading...";
}

function createDownloadControl(model) {
  if (!model.download || model.available) return null;
  const job = model.download_job;
  const active = job && ["queued", "downloading"].includes(job.status);
  const container = document.createElement("div");
  container.className = "download-control";
  if (active) {
    container.append(textElement("p", "download-status", downloadMessage(job)));
    return container;
  }
  if (job?.status === "failed") {
    container.append(textElement("p", "download-status error", job.error || "Download failed"));
  }
  const button = textElement(
    "button",
    "action-button",
    job?.status === "failed" ? "Retry Download" : "Download Model",
  );
  button.type = "button";
  button.addEventListener("click", () => startModelDownload(model.id, button));
  container.append(button);
  return container;
}

function createModelCard(model) {
  const status = modelDisplayStatus(model);
  const card = document.createElement("article");
  card.className = `model-card ${status}`;

  const heading = document.createElement("div");
  heading.className = "card-heading";
  const title = document.createElement("div");
  title.append(textElement("h3", "", display(model.name)));
  title.append(textElement("code", "model-id", display(model.id)));
  heading.append(title);
  heading.append(textElement("span", `status-badge ${status}`, registryStatusLabel(status)));
  card.append(heading);

  card.append(textElement(
    "p",
    "model-meta",
    `${display(model.type)} · ${runtimeLabel(model.runtime)} · v${display(model.version)}`,
  ));
  card.append(textElement("p", "description", display(model.description, "No description")));

  const facts = document.createElement("dl");
  facts.className = "model-facts";
  addFact(facts, "Type", model.type);
  addFact(facts, "Runtime", model.runtime);
  addFact(facts, "Version", model.version);
  addFact(facts, "Entrypoint", model.entrypoint);
  addFact(
    facts,
    "Registry",
    model.available ? "Manifest + entrypoint ready" : registryStatusLabel(status),
  );
  let deploymentError = null;
  if (String(model.type || "").toLowerCase() === "lane") {
    const selected = state.laneStatus?.model_id === model.id;
    if (!selected) addFact(facts, "Deployment", "Not selected / not checked");
    else if (state.laneStatus?.available === true) addFact(facts, "Deployment", "Valid contract");
    else {
      addFact(facts, "Deployment", "Invalid or missing contract");
      deploymentError = state.laneStatus?.model_error || state.laneStatus?.error;
    }
  }
  card.append(facts);

  const activeDownload = model.download_job && ["queued", "downloading"].includes(model.download_job.status);
  if (activeDownload) {
    card.append(textElement("p", "model-download-message", downloadMessage(model.download_job)));
  } else if (model.error) {
    card.append(textElement("p", "model-error", model.error));
  }
  if (deploymentError && deploymentError !== model.error) {
    card.append(textElement("p", "model-error", deploymentError));
  }

  const downloadControl = createDownloadControl(model);
  if (downloadControl) card.append(downloadControl);

  if (String(model.type || "").toLowerCase() === "tts") {
    const availableVoices = state.voices.filter(
      (voice) => voice.available === true && voice.status === "available",
    ).length;
    const summary = document.createElement("a");
    summary.className = "voice-profile-summary";
    summary.href = "/voices";
    summary.append(textElement("strong", "", "Voice Profiles"));
    summary.append(textElement(
      "span",
      "",
      state.voicesAvailable
        ? `${availableVoices} available · ${state.voices.length} total`
        : "Registry unavailable",
    ));
    card.append(summary);

    const settings = document.createElement("a");
    settings.className = "voice-profile-summary";
    settings.href = "/tts/settings";
    settings.append(textElement("strong", "", "TTS Runtime"));
    settings.append(textElement(
      "span",
      "",
      state.ttsSettings?.model_id === model.id
        ? "Configured for TTS"
        : "Open settings",
    ));
    card.append(settings);
  }

  card.append(createDetails(model));
  return card;
}

function renderModels(models, voices = [], voicesAvailable = false, ttsSettings = null, laneStatus = null) {
  state.models = Array.isArray(models) ? models : [];
  state.voices = Array.isArray(voices) ? voices : [];
  state.voicesAvailable = voicesAvailable;
  state.ttsSettings = ttsSettings;
  state.laneStatus = laneStatus;
  const available = state.models.filter((model) => model.available === true && model.status === "available").length;
  const errors = state.models.length - available;
  $("model-count").textContent = String(state.models.length);
  $("available-count").textContent = String(available);
  $("error-count").textContent = String(errors);

  const groups = $("model-groups");
  groups.replaceChildren();
  $("empty-registry").hidden = state.models.length !== 0;
  if (!state.models.length) return;

  const byType = new Map();
  for (const model of state.models) {
    const type = display(model.type, "unknown");
    if (!byType.has(type)) byType.set(type, []);
    byType.get(type).push(model);
  }

  for (const type of [...byType.keys()].sort((left, right) => left.localeCompare(right))) {
    const section = document.createElement("section");
    section.className = "model-group";
    const heading = document.createElement("div");
    heading.className = "group-heading";
    heading.append(textElement("h2", "", type));
    heading.append(textElement("span", "group-count", String(byType.get(type).length)));
    section.append(heading);

    const grid = document.createElement("div");
    grid.className = "model-grid";
    for (const model of byType.get(type)) grid.append(createModelCard(model));
    section.append(grid);
    groups.append(section);
  }
}

function renderOllama(payload) {
  state.ollama = payload && typeof payload === "object" ? payload : null;
  const online = state.ollama?.online === true;
  const badge = $("ollama-state");
  badge.className = `status-badge ${online ? "available" : "invalid"}`;
  badge.textContent = online ? "ONLINE" : "OFFLINE";
  $("ollama-base-url").textContent = display(state.ollama?.base_url);
  $("ollama-configured-model").textContent = display(state.ollama?.configured_model, "not configured");
  $("ollama-configured-status").textContent = display(state.ollama?.configured_model_status, "not configured");
  $("ollama-error").hidden = online;
  $("ollama-error").textContent = online ? "" : (state.ollama?.error || "Ollama service is not reachable.");

  const installed = $("ollama-model-list");
  installed.replaceChildren();
  const models = Array.isArray(state.ollama?.models) ? state.ollama.models : [];
  $("ollama-model-count").textContent = `${models.length} installed`;
  if (!models.length) {
    installed.append(textElement("p", "empty-console", online ? "No Ollama models installed." : "Installed models unavailable."));
  } else {
    for (const model of models) {
      const row = document.createElement("div");
      row.className = "ollama-model-row";
      row.append(textElement("code", "", display(model.name || model.model)));
      const details = model.details || {};
      row.append(textElement("span", "", [details.parameter_size, details.quantization_level].filter(Boolean).join(" · ") || "—"));
      installed.append(row);
    }
  }

  const job = state.ollama?.pull_job;
  const active = job && ["queued", "downloading"].includes(job.status);
  $("pull-model").disabled = Boolean(active);
  $("ollama-model-input").disabled = Boolean(active);
  const progress = $("ollama-pull-status");
  progress.className = `download-status ${job?.status === "failed" ? "error" : ""}`.trim();
  progress.textContent = job
    ? (job.status === "failed" ? job.error : downloadMessage(job))
    : "";
}

async function apiRequest(path, options = {}) {
  const response = await fetch(path, { cache: "no-store", ...options });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(payload?.detail?.message || `HTTP ${response.status}`);
  }
  return payload;
}

async function startModelDownload(modelId, button) {
  button.disabled = true;
  try {
    await apiRequest(`/api/models/${encodeURIComponent(modelId)}/download`, { method: "POST" });
    $("registry-feedback").textContent = `Download queued for ${modelId}`;
  } catch (error) {
    $("registry-feedback").className = "registry-feedback error";
    $("registry-feedback").textContent = error.message || "Unable to start model download";
  } finally {
    await loadModels();
  }
}

async function pullOllamaModel(event) {
  event.preventDefault();
  const input = $("ollama-model-input");
  const model = input.value.trim();
  if (!model) return;
  $("pull-model").disabled = true;
  try {
    await apiRequest("/api/ollama/models/pull", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ model }),
    });
    $("ollama-pull-status").className = "download-status";
    $("ollama-pull-status").textContent = "Pull queued...";
  } catch (error) {
    $("ollama-pull-status").className = "download-status error";
    $("ollama-pull-status").textContent = error.message || "Unable to start model pull";
  } finally {
    await loadModels();
  }
}

function hasActiveDownload() {
  return state.models.some((model) => ["queued", "downloading"].includes(model.download_job?.status))
    || ["queued", "downloading"].includes(state.ollama?.pull_job?.status);
}

function scheduleRefresh() {
  window.clearTimeout(state.refreshTimer);
  state.refreshTimer = window.setTimeout(loadModels, hasActiveDownload() ? 1500 : 10000);
}

async function loadModels() {
  if (state.loading) return;
  state.loading = true;
  $("refresh-models").disabled = true;
  $("registry-feedback").className = "registry-feedback";
  $("registry-feedback").textContent = "Refreshing model registry…";
  setRegistryState("", "REFRESHING");
  try {
    const [modelResult, voiceResult, ollamaResult, ttsSettingsResult, laneStatusResult] = await Promise.allSettled([
      apiRequest("/api/models"),
      apiRequest("/api/voices"),
      apiRequest("/api/ollama/status"),
      apiRequest("/api/tts/settings"),
      apiRequest("/api/perception/lane/status"),
    ]);
    if (modelResult.status === "rejected") throw modelResult.reason;
    const payload = modelResult.value;

    const voices = voiceResult.status === "fulfilled" ? voiceResult.value.voices : [];
    renderModels(
      payload.models,
      voices,
      voiceResult.status === "fulfilled",
      ttsSettingsResult.status === "fulfilled" ? ttsSettingsResult.value : null,
      laneStatusResult.status === "fulfilled" ? laneStatusResult.value : null,
    );
    renderOllama(ollamaResult.status === "fulfilled" ? ollamaResult.value : {
      online: false,
      status: "unavailable",
      error: ollamaResult.reason?.message || "Ollama service is not reachable.",
      models: [],
    });
    $("registry-feedback").textContent = payload.count
      ? `${payload.count} model manifest${payload.count === 1 ? "" : "s"} discovered`
      : "Registry is available; no manifests were discovered.";
    setRegistryState("online", "REGISTRY ONLINE");
  } catch (error) {
    $("registry-feedback").className = "registry-feedback error";
    $("registry-feedback").textContent = error.message || "Unable to query model registry";
    setRegistryState("error", "REGISTRY ERROR");
  } finally {
    state.loading = false;
    $("refresh-models").disabled = false;
    scheduleRefresh();
  }
}

$("refresh-models").addEventListener("click", loadModels);
$("ollama-pull-form").addEventListener("submit", pullOllamaModel);
loadModels();
