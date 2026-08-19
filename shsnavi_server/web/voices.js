"use strict";

const state = { loading: false, voices: [] };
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

function createDetails(voice) {
  const details = document.createElement("details");
  details.className = "model-details";
  const summary = document.createElement("summary");
  summary.textContent = "View path and metadata";
  details.append(summary);

  const pathBlock = document.createElement("div");
  pathBlock.className = "detail-block";
  pathBlock.append(textElement("strong", "", "Profile path"));
  pathBlock.append(textElement("code", "", display(voice.path)));
  details.append(pathBlock);

  const metadataBlock = document.createElement("div");
  metadataBlock.className = "detail-block";
  metadataBlock.append(textElement("strong", "", "Metadata"));
  metadataBlock.append(textElement("pre", "", JSON.stringify(voice.metadata || {}, null, 2)));
  details.append(metadataBlock);
  return details;
}

function createVoiceCard(voice) {
  const status = ["available", "missing", "invalid"].includes(voice.status) ? voice.status : "invalid";
  const card = document.createElement("article");
  card.className = `model-card voice-card ${status}`;

  const heading = document.createElement("div");
  heading.className = "card-heading";
  const title = document.createElement("div");
  title.append(textElement("h3", "", display(voice.name)));
  title.append(textElement("code", "model-id", display(voice.id)));
  heading.append(title);
  heading.append(textElement("span", `status-badge ${status}`, status.toUpperCase()));
  card.append(heading);

  card.append(textElement("p", "model-meta", "VOICE PROFILE · REFERENCE AUDIO"));
  card.append(textElement("p", "description", display(voice.description, "No description")));

  const facts = document.createElement("dl");
  facts.className = "model-facts";
  addFact(facts, "Voice ID", voice.id);
  addFact(facts, "Status", voice.status);
  addFact(facts, "Reference", voice.reference_audio);
  addFact(facts, "Language", voice.language);
  addFact(facts, "Reference text", voice.reference_text);
  card.append(facts);

  if (voice.error) card.append(textElement("p", "model-error", voice.error));
  card.append(createDetails(voice));
  return card;
}

function renderVoices(voices) {
  state.voices = Array.isArray(voices) ? voices : [];
  const available = state.voices.filter(
    (voice) => voice.available === true && voice.status === "available",
  ).length;
  $("voice-count").textContent = String(state.voices.length);
  $("available-count").textContent = String(available);
  $("error-count").textContent = String(state.voices.length - available);

  const grid = $("voice-grid");
  grid.replaceChildren(...state.voices.map(createVoiceCard));
  $("empty-registry").hidden = state.voices.length !== 0;
}

async function loadVoices() {
  if (state.loading) return;
  state.loading = true;
  $("refresh-voices").disabled = true;
  $("registry-feedback").className = "registry-feedback";
  $("registry-feedback").textContent = "Refreshing voice profile registry…";
  setRegistryState("", "REFRESHING");
  try {
    const response = await fetch("/api/voices", { cache: "no-store" });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload?.detail?.message || `HTTP ${response.status}`);
    renderVoices(payload.voices);
    $("registry-feedback").textContent = payload.count
      ? `${payload.count} voice profile${payload.count === 1 ? "" : "s"} discovered`
      : "Registry is available; no profiles were discovered.";
    setRegistryState("online", "REGISTRY ONLINE");
  } catch (error) {
    $("registry-feedback").className = "registry-feedback error";
    $("registry-feedback").textContent = error.message || "Unable to query voice profile registry";
    setRegistryState("error", "REGISTRY ERROR");
  } finally {
    state.loading = false;
    $("refresh-voices").disabled = false;
  }
}

$("refresh-voices").addEventListener("click", loadVoices);
loadVoices();
window.setInterval(loadVoices, 10000);
