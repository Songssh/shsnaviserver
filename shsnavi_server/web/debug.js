"use strict";

const Guided = globalThis.SHSNaviGuidedTesting;
if (!Guided) throw new Error("Guided Testing helpers failed to load.");

const KNOWN_ACTIONS = [
  "places.search",
  "navigation.plan_route",
  "navigation.start_guidance",
  "navigation.stop_guidance",
  "navigation.clear_route",
  "navigation.get_state",
];

const ACTION_DEFINITIONS = {
  "places.search": {
    description: "Search places through the Android client.",
    fields: [
      { path: "query", label: "Query", type: "string", required: true, default: "서울역", full: true },
      { path: "limit", label: "Limit", type: "integer", required: true, default: 5, min: 1 },
      { path: "present_ui", label: "Present Android UI", type: "boolean", default: false },
    ],
  },
  "navigation.plan_route": {
    description: "Plan a route and update the server-owned current route context.",
    fields: [
      { group: "Destination" },
      { path: "destination.name", label: "Name", type: "string" },
      { path: "destination.address", label: "Address", type: "string" },
      { path: "destination.provider", label: "Provider", type: "string" },
      { path: "destination.provider_place_id", label: "Provider Place ID", type: "string" },
      { path: "destination.latitude", label: "Latitude", type: "number", step: "any" },
      { path: "destination.longitude", label: "Longitude", type: "number", step: "any" },
      { path: "strategy", label: "Strategy", type: "string", required: true, default: "recommended" },
      { path: "present_ui", label: "Present Android UI", type: "boolean", default: false },
    ],
  },
  "navigation.start_guidance": {
    description: "Start guidance for an explicit route reference; blank fields resolve from Current Route.",
    fields: [
      { path: "route_session_id", label: "Route Session ID", type: "string", full: true, hint: "Leave both fields blank to use the server-owned Current Route." },
      { path: "route_id", label: "Route ID", type: "string", full: true },
    ],
  },
  "navigation.stop_guidance": {
    description: "Stop active Android guidance.",
    fields: [],
  },
  "navigation.clear_route": {
    description: "Clear the Android route and server-owned current route context.",
    fields: [],
  },
  "navigation.get_state": {
    description: "Request current navigation state and refresh the server snapshot.",
    fields: [],
  },
};

const state = {
  status: null,
  navigation: null,
  voiceEvents: [],
  ttsJobs: [],
  ttsStatus: null,
  ttsAudioStates: new Map(),
  protocolVersion: 1,
  capabilitiesReported: false,
  supportedActions: new Set(),
  selectedAction: "places.search",
  previewIdentity: null,
  previewPayload: null,
  sendingCommand: false,
  lastExecution: null,
  executionView: "request",
  activeTab: "command",
  socket: null,
  reconnectTimer: null,
  rawSending: false,
  testContext: {
    sessionId: undefined,
    selectedDestination: null,
    lastSearchQuery: null,
    lastSearchResults: [],
    fieldSources: {},
  },
  logs: {
    page: 1,
    limit: 50,
    total: 0,
    totalPages: 1,
    retained: 0,
    items: [],
    selected: null,
    commandId: null,
    newCount: 0,
    requestSequence: 0,
    refreshTimer: null,
    searchTimer: null,
  },
};

const $ = (id) => document.getElementById(id);
const pretty = (value) => JSON.stringify(value, null, 2);

function uuid() {
  return globalThis.crypto?.randomUUID?.() || `debug-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function freshIdentity() {
  return { messageId: uuid(), commandId: uuid(), timestamp: new Date().toISOString() };
}

function buildCommandPayload(action, params, identity = freshIdentity()) {
  return {
    version: state.protocolVersion,
    id: identity.messageId,
    type: "command.request",
    timestamp: identity.timestamp,
    source: "vehicle_server",
    data: {
      command_id: identity.commandId,
      action,
      params,
    },
  };
}

function setPath(target, path, value) {
  const parts = path.split(".");
  let cursor = target;
  for (let index = 0; index < parts.length - 1; index += 1) {
    if (!cursor[parts[index]] || typeof cursor[parts[index]] !== "object") cursor[parts[index]] = {};
    cursor = cursor[parts[index]];
  }
  cursor[parts.at(-1)] = value;
}

function getPath(target, path) {
  return path.split(".").reduce((cursor, key) => cursor?.[key], target);
}

function defaultParams(action) {
  const definition = ACTION_DEFINITIONS[action];
  if (!definition) return {};
  const params = {};
  for (const field of definition.fields) {
    if (!field.path || field.default === undefined) continue;
    setPath(params, field.path, field.default);
  }
  return params;
}

function genericDefinition(action) {
  return {
    description: `${action} is advertised by Android without Debug Console field metadata. Edit its params object directly.`,
    fields: [{ path: "__params__", label: "Params (JSON object)", type: "json", default: {}, full: true }],
  };
}

function actionDefinition(action) {
  return ACTION_DEFINITIONS[action] || genericDefinition(action);
}

function sourceBadge(path) {
  const source = state.testContext.fieldSources[path];
  if (!source) return null;
  const badge = document.createElement("small");
  badge.className = "parameter-source";
  badge.dataset.source = source;
  badge.textContent = source;
  return badge;
}

function createField(field, values) {
  if (field.group) {
    const heading = document.createElement("div");
    heading.className = "parameter-group";
    heading.textContent = field.group;
    return heading;
  }

  const wrapper = document.createElement("label");
  wrapper.className = `field${field.full ? " full-width" : ""}`;
  const label = document.createElement("span");
  label.append(document.createTextNode(`${field.label}${field.required ? " *" : ""}`));
  const badge = sourceBadge(field.path);
  if (badge) label.append(badge);

  if (field.type === "boolean") {
    wrapper.className = `boolean-field${field.full ? " full-width" : ""}`;
    const input = document.createElement("input");
    input.type = "checkbox";
    input.dataset.path = field.path;
    input.dataset.type = field.type;
    input.dataset.label = field.label;
    input.checked = Boolean(getPath(values, field.path));
    wrapper.append(label, input);
    return wrapper;
  }

  let input;
  if (field.type === "json") {
    input = document.createElement("textarea");
    input.rows = 12;
    input.spellcheck = false;
    input.value = pretty(getPath(values, field.path) ?? {});
  } else {
    input = document.createElement("input");
    input.type = field.type === "number" || field.type === "integer" ? "number" : "text";
    if (field.step) input.step = field.step;
    if (field.min !== undefined) input.min = String(field.min);
    input.value = getPath(values, field.path) ?? "";
    input.autocomplete = "off";
  }
  input.dataset.path = field.path;
  input.dataset.type = field.type;
  input.dataset.label = field.label;
  if (field.required) input.required = true;
  wrapper.append(label, input);
  if (field.hint) {
    const hint = document.createElement("small");
    hint.textContent = field.hint;
    wrapper.append(hint);
  }
  return wrapper;
}

function renderParameterForm(values = defaultParams(state.selectedAction), sources = {}) {
  const form = $("parameter-form");
  const definition = actionDefinition(state.selectedAction);
  state.testContext.fieldSources = { ...sources };
  form.replaceChildren();
  $("parameter-count").textContent = `${definition.fields.filter((field) => field.path).length} fields`;
  if (!definition.fields.length) {
    const empty = document.createElement("div");
    empty.className = "parameter-empty";
    empty.textContent = "This action sends an empty params object.";
    form.append(empty);
  } else {
    for (const field of definition.fields) form.append(createField(field, values));
  }
  renderPreview();
}

function paramsFromForm() {
  const definition = actionDefinition(state.selectedAction);
  let params = {};
  const inputs = $("parameter-form").querySelectorAll("[data-path]");
  for (const input of inputs) {
    input.removeAttribute("aria-invalid");
    const path = input.dataset.path;
    const type = input.dataset.type;
    if (type === "boolean") {
      setPath(params, path, input.checked);
      continue;
    }
    const raw = input.value.trim();
    if (!raw) {
      if (input.required) {
        input.setAttribute("aria-invalid", "true");
        throw new Error(`${input.dataset.label || path} is required.`);
      }
      continue;
    }
    if (type === "number" || type === "integer") {
      const value = Number(raw);
      if (!Number.isFinite(value) || (type === "integer" && !Number.isInteger(value))) {
        input.setAttribute("aria-invalid", "true");
        throw new Error(`${path} must be ${type === "integer" ? "an integer" : "a number"}.`);
      }
      const field = definition.fields.find((candidate) => candidate.path === path);
      if (field?.min !== undefined && value < field.min) {
        input.setAttribute("aria-invalid", "true");
        throw new Error(`${path} must be at least ${field.min}.`);
      }
      setPath(params, path, value);
      continue;
    }
    if (type === "json") {
      let value;
      try { value = JSON.parse(raw); }
      catch (error) {
        input.setAttribute("aria-invalid", "true");
        throw new Error(`Params JSON is invalid: ${error.message}`);
      }
      if (!value || typeof value !== "object" || Array.isArray(value)) {
        input.setAttribute("aria-invalid", "true");
        throw new Error("Params must be a JSON object.");
      }
      params = value;
      continue;
    }
    setPath(params, path, raw);
  }

  if (state.selectedAction === "navigation.plan_route" && !Object.keys(params.destination || {}).length) {
    throw new Error("Enter at least one destination field.");
  }
  if (state.selectedAction === "navigation.start_guidance") {
    const hasSession = Boolean(params.route_session_id);
    const hasRoute = Boolean(params.route_id);
    if (hasSession !== hasRoute) throw new Error("route_session_id and route_id must be provided together.");
    if (!hasSession) {
      const current = state.navigation?.current_route;
      if (!current?.route_session_id || !current?.selected_route_id) {
        throw new Error("No Current Route is available. Plan a route or enter both route IDs.");
      }
      params = {
        route_session_id: current.route_session_id,
        route_id: current.selected_route_id,
      };
    }
  }
  return params;
}

function renderPreview() {
  if (!state.previewIdentity) state.previewIdentity = freshIdentity();
  try {
    state.previewPayload = buildCommandPayload(state.selectedAction, paramsFromForm(), state.previewIdentity);
    $("request-preview").textContent = pretty(state.previewPayload);
    if ($("command-feedback").dataset.source === "validation") {
      setFeedback("command-feedback", "");
      delete $("command-feedback").dataset.source;
    }
  } catch (error) {
    state.previewPayload = null;
    $("request-preview").textContent = pretty({ error: error.message });
    setFeedback("command-feedback", error.message, true);
    $("command-feedback").dataset.source = "validation";
  }
  updateCommandAvailability();
}

function currentGuidedContext() {
  return {
    selectedDestination: state.testContext.selectedDestination,
    lastSearchQuery: state.testContext.lastSearchQuery,
    currentRoute: state.navigation?.current_route || null,
    guidanceActive: state.navigation?.navigation_state?.data?.guidance_active,
  };
}

function preparedFormSetup(action) {
  return Guided.formSetup(action, currentGuidedContext(), defaultParams(action));
}

function selectAction(action, { reset = true, values, sources } = {}) {
  state.selectedAction = action;
  $("action-select").value = action;
  $("action-description").textContent = actionDefinition(action).description;
  if (reset) state.previewIdentity = freshIdentity();
  const setup = values === undefined ? preparedFormSetup(action) : { values, sources: sources || {} };
  renderParameterForm(setup.values, setup.sources);
  renderReadiness();
  updateCommandAvailability();
}

function prepareAction(action, message) {
  selectAction(action);
  setFeedback("command-feedback", message || `${action} prepared. Review the editable fields and exact preview before sending.`);
}

function renderTestContext() {
  const context = state.testContext;
  const route = state.navigation?.current_route;
  const navigationData = state.navigation?.navigation_state?.data || {};
  const locationData = state.navigation?.latest_location?.data || {};
  $("context-destination").textContent = context.selectedDestination ? destinationName(context.selectedDestination) : "None selected";
  $("context-destination").title = context.selectedDestination ? pretty(context.selectedDestination) : "";
  $("context-search").textContent = context.lastSearchQuery
    ? `${context.lastSearchQuery} (${context.lastSearchResults.length})`
    : "Not run";
  $("context-route").textContent = route?.selected_route_id || "None";
  $("context-route").title = route?.route_session_id || "";
  $("context-guidance").textContent = navigationData.guidance_active === true
    ? "Active"
    : navigationData.guidance_active === false ? "Inactive" : "Unknown";
  $("context-location").textContent = Number.isFinite(Number(locationData.latitude)) && Number.isFinite(Number(locationData.longitude))
    ? `${Number(locationData.latitude).toFixed(5)}, ${Number(locationData.longitude).toFixed(5)}`
    : "Unavailable";
  const planButton = document.querySelector('[data-prepare-action="navigation.plan_route"]');
  if (planButton) planButton.disabled = !context.selectedDestination;
}

function renderReadiness() {
  let readiness = Guided.readinessForAction(state.selectedAction, currentGuidedContext());
  if (state.selectedAction === "navigation.plan_route" && !state.testContext.selectedDestination) {
    try {
      const params = paramsFromForm();
      if (Object.keys(params.destination || {}).length) readiness = { tone: "good", label: "READY · MANUAL", message: "Manual destination fields will be used." };
    } catch (_) { /* keep prerequisite warning while fields are incomplete */ }
  }
  if (state.selectedAction === "navigation.start_guidance" && !state.navigation?.current_route) {
    try {
      const params = paramsFromForm();
      if (params.route_session_id && params.route_id) readiness = { tone: "good", label: "READY · MANUAL", message: "Manual route references will be used." };
    } catch (_) { /* keep prerequisite warning while fields are incomplete */ }
  }
  const panel = $("readiness-panel");
  panel.className = `readiness ${readiness.tone}`;
  $("readiness-label").textContent = readiness.label;
  $("readiness-message").textContent = readiness.message;
  const helper = $("readiness-helper");
  helper.hidden = !readiness.helper;
  helper.dataset.prepareAction = readiness.helper || "";
  helper.textContent = readiness.helperLabel || "";
}

function handleParameterEdit(event) {
  const input = event.target.closest("[data-path]");
  if (input) {
    state.testContext.fieldSources[input.dataset.path] = "MANUAL";
    const label = input.closest("label")?.querySelector("span");
    let badge = label?.querySelector(".parameter-source");
    if (!badge && label) {
      badge = document.createElement("small");
      badge.className = "parameter-source";
      label.append(badge);
    }
    if (badge) {
      badge.dataset.source = "MANUAL";
      badge.textContent = "MANUAL";
    }
  }
  renderPreview();
  renderReadiness();
}

function clearTestContext() {
  state.testContext.selectedDestination = null;
  state.testContext.lastSearchQuery = null;
  state.testContext.lastSearchResults = [];
  if (["navigation.plan_route", "navigation.start_guidance"].includes(state.selectedAction)) selectAction(state.selectedAction);
  renderTestContext();
  renderReadiness();
  renderGuidedResult();
  setFeedback("command-feedback", "UI-only destination and search context cleared. Server route/state was not changed.");
}

function advertisedActions() {
  return [...state.supportedActions].filter((action) => typeof action === "string" && action);
}

function renderActionOptions() {
  const select = $("action-select");
  const current = state.selectedAction;
  const advertised = advertisedActions();
  const actions = [...KNOWN_ACTIONS, ...advertised.filter((action) => !KNOWN_ACTIONS.includes(action))];
  select.replaceChildren();
  for (const action of actions) {
    const option = document.createElement("option");
    option.value = action;
    option.textContent = state.capabilitiesReported && !state.supportedActions.has(action) ? `${action} — unavailable` : action;
    option.disabled = state.capabilitiesReported && !state.supportedActions.has(action);
    select.append(option);
  }
  let next = current;
  if (!actions.includes(next) || (state.capabilitiesReported && !state.supportedActions.has(next))) {
    next = advertised[0] || KNOWN_ACTIONS[0];
  }
  select.value = next;
  if (next !== current) selectAction(next);
  renderLogActionOptions(actions);
}

function updateCommandAvailability() {
  const connected = Boolean(state.status?.android?.connected);
  const supported = connected && state.capabilitiesReported && state.supportedActions.has(state.selectedAction);
  const badge = $("action-availability");
  if (!connected) {
    badge.textContent = "ANDROID DISCONNECTED";
    badge.className = "availability error";
  } else if (!state.capabilitiesReported) {
    badge.textContent = "CAPABILITIES NOT REPORTED";
    badge.className = "availability warning";
  } else if (!supported) {
    badge.textContent = "ACTION UNAVAILABLE";
    badge.className = "availability warning";
  } else {
    badge.textContent = "CAPABILITY AVAILABLE";
    badge.className = "availability good";
  }
  $("send-command").disabled = state.sendingCommand || !supported || !state.previewPayload;
}

function setSignal(id, tone) {
  $(id).className = `signal-dot ${tone}`;
}

function shortId(value, length = 13) {
  if (!value) return "—";
  return value.length > length ? `${value.slice(0, length)}…` : value;
}

function renderStatus(snapshot) {
  const server = snapshot?.server || {};
  const android = snapshot?.android || {};
  const device = android.device || {};
  const connected = Boolean(android.connected);
  const nextSessionId = connected ? android.session_id || null : null;
  const sessionChanged = state.testContext.sessionId !== undefined && state.testContext.sessionId !== nextSessionId;
  if (sessionChanged) {
    state.navigation = null;
  }
  state.testContext.sessionId = nextSessionId;
  state.status = snapshot || {};
  state.protocolVersion = Number(server.protocol_version) || 1;
  state.capabilitiesReported = Boolean(android.capabilities);
  state.supportedActions = new Set(Array.isArray(android.capabilities?.actions) ? android.capabilities.actions : []);

  $("socket-label").textContent = connected ? "CONNECTED" : "DISCONNECTED";
  setSignal("socket-dot", connected ? "good" : "error");
  const deviceName = device.device_name || [device.manufacturer, device.model].filter(Boolean).join(" ") || (connected ? "Unknown Android device" : "No Android device");
  $("device-label").textContent = deviceName;
  $("health-label").textContent = android.health || "DISCONNECTED";
  const healthTone = android.health === "HEALTHY" ? "good" : android.health === "STALE" ? "warning" : "error";
  setSignal("health-dot", healthTone);
  $("protocol-label").textContent = `Protocol v${state.protocolVersion}`;
  $("session-label").textContent = shortId(android.session_id);
  $("session-label").title = android.session_id || "";

  const actions = advertisedActions();
  $("capabilities-count").textContent = String(actions.length);
  const list = $("capabilities-list");
  list.replaceChildren();
  if (!actions.length) {
    const empty = document.createElement("span");
    empty.textContent = state.capabilitiesReported ? "No actions reported" : "No capabilities reported";
    list.append(empty);
  } else {
    for (const action of actions) {
      const item = document.createElement("code");
      item.textContent = action;
      list.append(item);
    }
  }

  renderActionOptions();
  if (sessionChanged && state.selectedAction === "navigation.start_guidance" && !Object.values(state.testContext.fieldSources).includes("MANUAL")) {
    const setup = preparedFormSetup(state.selectedAction);
    renderParameterForm(setup.values, setup.sources);
  } else renderPreview();
  updateCommandAvailability();
  renderState();
  renderTestContext();
  renderReadiness();
  renderGuidedResult();
}

function display(value, suffix = "") {
  return value === null || value === undefined || value === "" ? "—" : `${value}${suffix}`;
}

function formatTime(value, full = false) {
  if (!value) return "—";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return String(value);
  if (full) return `${date.toLocaleString([], { hour12: false })}.${String(date.getMilliseconds()).padStart(3, "0")}`;
  return `${date.toLocaleTimeString([], { hour12: false })}.${String(date.getMilliseconds()).padStart(3, "0")}`;
}

function destinationName(destination) {
  if (typeof destination === "string") return destination;
  if (!destination || typeof destination !== "object") return "—";
  return destination.name || destination.address || destination.provider_place_id || "—";
}

function selectedRoute(route) {
  if (!route) return {};
  const routes = Array.isArray(route.routes) ? route.routes : [];
  return routes.find((candidate) => candidate && typeof candidate === "object" &&
    (candidate.route_id === route.selected_route_id || candidate.id === route.selected_route_id)) ||
    route.raw_result?.selected_route || route.raw_result || {};
}

function formatDistance(value) {
  if (!Number.isFinite(Number(value))) return "—";
  const metres = Number(value);
  return metres >= 1000 ? `${(metres / 1000).toFixed(1)} km` : `${Math.round(metres)} m`;
}

function formatDuration(value) {
  if (!Number.isFinite(Number(value))) return "—";
  const seconds = Number(value);
  return seconds >= 60 ? `${Math.round(seconds / 60)} min` : `${Math.round(seconds)} sec`;
}

function formatProtocolDistance(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  const metres = Number(value);
  return metres >= 1000
    ? `${(metres / 1000).toFixed(2)} km (${metres} m)`
    : `${metres} m`;
}

function formatProtocolDuration(value) {
  if (value === null || value === undefined || !Number.isFinite(Number(value))) return "—";
  const seconds = Number(value);
  return seconds >= 60
    ? `${Math.round(seconds / 60)} min (${seconds} sec)`
    : `${seconds} sec`;
}

function setStateBadge(id, value, trueLabel = "True", falseLabel = "False") {
  const node = $(id);
  node.replaceChildren();
  if (value !== true && value !== false) {
    node.textContent = "—";
    return;
  }
  const badge = document.createElement("span");
  badge.className = `state-value-badge ${value ? "good" : "bad"}`;
  badge.textContent = value ? trueLabel : falseLabel;
  node.append(badge);
}

function renderManeuver(prefix, maneuver) {
  $(`state-maneuver-${prefix}-type`).textContent = display(maneuver?.type);
  $(`state-maneuver-${prefix}-raw`).textContent = display(maneuver?.raw_type);
  $(`state-maneuver-${prefix}-name`).textContent = display(maneuver?.name);
  $(`state-maneuver-${prefix}-toward`).textContent = display(maneuver?.toward);
  $(`state-maneuver-${prefix}-distance`).textContent = formatProtocolDistance(maneuver?.distance_m);
}

function renderSafetyUpcoming(safety) {
  const container = $("state-safety-upcoming");
  container.replaceChildren();
  const upcoming = Array.isArray(safety?.upcoming) ? safety.upcoming : null;
  if (upcoming === null || upcoming.length === 0) {
    const empty = document.createElement("p");
    empty.className = "state-table-empty";
    empty.textContent = upcoming === null ? "Safety data: —" : "No upcoming safety events";
    container.append(empty);
    return;
  }
  upcoming.forEach((event) => {
    const row = document.createElement("div");
    row.className = "state-table-row";
    [
      display(event?.type),
      display(event?.raw_type),
      formatProtocolDistance(event?.distance_m),
      event?.speed_limit_kmh === null || event?.speed_limit_kmh === undefined
        ? "—"
        : `${event.speed_limit_kmh} km/h`,
    ].forEach((value) => {
      const cell = document.createElement("span");
      cell.textContent = value;
      row.append(cell);
    });
    container.append(row);
  });
}

function renderNavigation(snapshot) {
  const expectedSessionId = state.status?.android?.connected ? state.status.android.session_id || null : null;
  if (state.status && (snapshot?.android_session_id || null) !== expectedSessionId) return;
  state.navigation = snapshot || {};
  renderState();
  renderTestContext();
  renderReadiness();
  renderGuidedResult();
  if (["navigation.start_guidance", "navigation.plan_route"].includes(state.selectedAction)) {
    const setup = preparedFormSetup(state.selectedAction);
    const hasManual = Object.values(state.testContext.fieldSources).includes("MANUAL");
    if (!hasManual) renderParameterForm(setup.values, setup.sources);
    else renderPreview();
  }
}

function voiceSubtype(data) {
  const category = typeof data?.category === "string" ? data.category : "unknown";
  const value = data?.[category];
  return value && typeof value === "object" && !Array.isArray(value) ? value : {};
}

function renderVoiceEvents(events = state.voiceEvents) {
  state.voiceEvents = Array.isArray(events) ? events.slice(0, 100) : [];
  const list = $("voice-event-list");
  list.replaceChildren();
  $("voice-event-count").textContent = `${state.voiceEvents.length} recent event${state.voiceEvents.length === 1 ? "" : "s"}`;
  $("voice-tab-count").textContent = String(state.voiceEvents.length);
  $("voice-tab-count").hidden = state.voiceEvents.length === 0;

  if (!state.voiceEvents.length) {
    const empty = document.createElement("p");
    empty.className = "empty-console";
    empty.textContent = "No navigation voice events received.";
    list.append(empty);
    return;
  }

  for (const event of state.voiceEvents) {
    const data = event?.data || {};
    const category = typeof data.category === "string" ? data.category : "unknown";
    const subtype = voiceSubtype(data);
    const semanticType = subtype.type || subtype.code || subtype.event || subtype.name || data.voice_code || "unknown";
    const context = subtype.node_name || subtype.description || subtype.label || subtype.raw_name || data.voice_code_name;
    const remaining = subtype.remaining_distance_m ?? data.remaining_distance_m;

    const card = document.createElement("article");
    card.className = `voice-event-card voice-${category.toLowerCase().replace(/[^a-z0-9_-]/g, "-")}`;

    const meta = document.createElement("div");
    meta.className = "voice-event-meta";
    [
      formatTime(event.event_at),
      category.toUpperCase(),
      String(data.voice_distance || "—").toUpperCase(),
      Number.isFinite(Number(event.latency_ms)) ? `${event.latency_ms} ms` : "—",
    ].forEach((value, index) => {
      const cell = document.createElement("span");
      cell.textContent = value;
      if (index === 1) cell.className = "voice-category";
      meta.append(cell);
    });

    const summary = document.createElement("div");
    summary.className = "voice-event-summary";
    const copy = document.createElement("div");
    const title = document.createElement("strong");
    title.textContent = semanticType;
    copy.append(title);
    if (context) {
      const contextNode = document.createElement("span");
      contextNode.textContent = context;
      copy.append(contextNode);
    }
    const metrics = document.createElement("div");
    metrics.className = "voice-event-metrics";
    const distance = document.createElement("span");
    distance.textContent = remaining === null || remaining === undefined ? "Distance —" : formatDistance(remaining);
    const profile = document.createElement("span");
    profile.textContent = `Profile ${data.voice_profile_id || "—"}`;
    metrics.append(distance, profile);
    summary.append(copy, metrics);

    const raw = document.createElement("details");
    raw.className = "voice-event-raw";
    const rawSummary = document.createElement("summary");
    rawSummary.textContent = `Raw event · ${shortId(event.id, 24)}`;
    const json = document.createElement("pre");
    json.className = "json-view detail-json";
    json.textContent = pretty(event.raw_event || event);
    raw.append(rawSummary, json);

    card.append(meta, summary, raw);
    list.append(card);
  }
}

function prependVoiceEvent(event) {
  if (!event || typeof event !== "object") return;
  renderVoiceEvents([event, ...state.voiceEvents.filter((item) => item?.id !== event.id)]);
}

function ttsStatusClass(status) {
  if (status === "completed") return "completed";
  if (["failed", "delivery_failed", "cancelled", "dropped"].includes(status)) return "failed";
  return "running";
}

function renderTtsRuntimeStatus(status = state.ttsStatus) {
  state.ttsStatus = status || state.ttsStatus;
  const runtime = state.ttsStatus?.runtime || {};
  $("tts-runtime-state").textContent = `Runtime ${String(runtime.state || "unknown").toUpperCase()} · Queue ${state.ttsStatus?.queue_size ?? "—"}/${state.ttsStatus?.queue_capacity ?? "—"}`;
}

function effectiveAudioStatus(job) {
  return state.ttsAudioStates.get(job.audio_id) || job.audio_status || "available";
}

function ttsJobSignature(job) {
  return JSON.stringify({
    ...job,
    effective_audio_status: job.audio_id ? effectiveAudioStatus(job) : null,
  });
}

async function resolveAudioFailure(audioId, url) {
  if (state.ttsAudioStates.has(audioId)) return;
  let availability = "unavailable";
  try {
    const response = await fetch(url, {
      cache: "no-store",
      headers: { Range: "bytes=0-0" },
    });
    if (response.status === 404) availability = "expired";
  } catch (_error) {
    availability = "unavailable";
  }
  state.ttsAudioStates.set(audioId, availability);
  renderTtsJobs();
}

function createTtsAudioOutput(job) {
  const output = document.createElement("section");
  output.className = "tts-audio-output";
  output.dataset.audioId = job.audio_id;

  const heading = document.createElement("div");
  heading.className = "tts-audio-heading";
  const caption = document.createElement("span");
  caption.textContent = "AUDIO OUTPUT";
  const availability = effectiveAudioStatus(job);
  const badge = document.createElement("strong");
  badge.className = `tts-audio-status ${availability}`;
  badge.textContent = availability.toUpperCase();
  heading.append(caption, badge);
  output.append(heading);

  if (availability !== "available") {
    const unavailable = document.createElement("p");
    unavailable.className = "tts-audio-unavailable";
    unavailable.textContent = availability === "expired"
      ? "Temporary audio is no longer available."
      : "Temporary audio could not be loaded.";
    output.append(unavailable);
    return output;
  }

  const url = `/api/tts/audio/${encodeURIComponent(job.audio_id)}`;
  const audio = document.createElement("audio");
  audio.className = "tts-audio-player";
  audio.controls = true;
  audio.preload = "none";
  audio.src = url;
  audio.addEventListener("error", () => resolveAudioFailure(job.audio_id, url));
  output.append(audio);

  const identifiers = document.createElement("div");
  identifiers.className = "tts-audio-identifiers";
  const source = document.createElement("span");
  source.append("Source Event ", document.createElement("code"));
  source.lastChild.textContent = job.source_event_id || "—";
  source.lastChild.title = job.source_event_id || "";
  const audioId = document.createElement("span");
  audioId.append("Audio ID ", document.createElement("code"));
  audioId.lastChild.textContent = job.audio_id;
  audioId.lastChild.title = job.audio_id;
  identifiers.append(source, audioId);
  output.append(identifiers);

  const actions = document.createElement("div");
  actions.className = "tts-audio-actions";
  const play = document.createElement("button");
  play.type = "button";
  play.className = "tts-audio-action";
  play.textContent = "Play";
  play.addEventListener("click", async () => {
    if (audio.paused) {
      try {
        await audio.play();
      } catch (_error) {
        // The media error listener resolves expired/unavailable state.
      }
    } else {
      audio.pause();
    }
  });
  audio.addEventListener("play", () => { play.textContent = "Pause"; });
  audio.addEventListener("pause", () => { play.textContent = "Play"; });
  audio.addEventListener("ended", () => { play.textContent = "Play"; });

  const open = document.createElement("a");
  open.className = "tts-audio-action";
  open.href = url;
  open.target = "_blank";
  open.rel = "noopener";
  open.textContent = "Open WAV";

  const download = document.createElement("a");
  download.className = "tts-audio-action";
  download.href = url;
  download.download = `tts-${job.audio_id}.wav`;
  download.textContent = "Download";
  actions.append(play, open, download);
  output.append(actions);
  return output;
}

function createTtsJobCard(job) {
  const card = document.createElement("article");
  card.className = `tts-job-card ${ttsStatusClass(job.status)}`;
  card.dataset.ttsJobId = job.job_id;
  card.dataset.signature = ttsJobSignature(job);

  const header = document.createElement("div");
  header.className = "tts-job-meta";
  const statusNode = document.createElement("strong");
  statusNode.textContent = String(job.status || "unknown").toUpperCase();
  const situation = document.createElement("span");
  situation.textContent = job.situation_key || "Situation pending";
  const duration = document.createElement("span");
  duration.textContent = job.generation_ms !== null && job.generation_ms !== undefined && Number.isFinite(Number(job.generation_ms))
    ? `TTS ${job.generation_ms} ms`
    : "TTS —";
  const source = document.createElement("code");
  source.textContent = shortId(job.source_event_id, 24);
  source.title = job.source_event_id || "";
  header.append(statusNode, situation, duration, source);

  const body = document.createElement("div");
  body.className = "tts-job-body";
  const phrase = document.createElement("p");
  phrase.textContent = job.text || job.error || "Waiting for generation…";
  const profiles = document.createElement("span");
  const fallback = job.fallback_used ? " · FALLBACK" : "";
  profiles.textContent = `Voice ${job.requested_voice_profile_id || "—"} → ${job.resolved_voice_profile_id || "—"}${fallback}`;
  const phraseMetrics = document.createElement("span");
  const llmDuration = job.llm_generation_ms !== null && job.llm_generation_ms !== undefined && Number.isFinite(Number(job.llm_generation_ms))
    ? ` · LLM ${job.llm_generation_ms} ms`
    : "";
  const llmModel = job.llm_model ? ` · ${job.llm_model}` : "";
  phraseMetrics.textContent = `Phrase ${job.phrase_source || "template"}${llmModel}${llmDuration}`;
  const runtimeMetrics = document.createElement("span");
  const runtime = job.tts_runtime || {};
  const ttsModel = job.tts_model_id || runtime.loaded_model_id || runtime.model_id || "—";
  const cloneMode = job.voice_clone_mode || runtime.voice_clone_mode || "—";
  runtimeMetrics.textContent = `TTS Model ${ttsModel} · Clone Mode ${cloneMode} · State ${String(runtime.state || "unknown").toUpperCase()}`;
  body.append(phrase, profiles, phraseMetrics, runtimeMetrics);

  if (job.llm_error) {
    const llmError = document.createElement("p");
    llmError.className = "tts-job-error";
    llmError.textContent = `LLM: ${job.llm_error}`;
    body.append(llmError);
  }
  if (job.error && job.text) {
    const error = document.createElement("p");
    error.className = "tts-job-error";
    error.textContent = job.error;
    body.append(error);
  }
  if (job.status === "completed" && job.audio_id) {
    body.append(createTtsAudioOutput(job));
  }
  card.append(header, body);
  return card;
}

function renderTtsJobs(jobs = state.ttsJobs, status = state.ttsStatus) {
  state.ttsJobs = Array.isArray(jobs) ? jobs.slice(0, 100) : [];
  renderTtsRuntimeStatus(status);
  const list = $("tts-job-list");
  $("tts-job-count").textContent = `${state.ttsJobs.length} recent job${state.ttsJobs.length === 1 ? "" : "s"}`;

  if (!state.ttsJobs.length) {
    list.replaceChildren();
    const empty = document.createElement("p");
    empty.className = "empty-console";
    empty.textContent = "No TTS jobs submitted.";
    list.append(empty);
    return;
  }

  const desiredIds = new Set(state.ttsJobs.map((job) => job.job_id));
  for (const child of [...list.children]) {
    if (!child.matches(".tts-job-card") || !desiredIds.has(child.dataset.ttsJobId)) {
      child.remove();
    }
  }
  for (const [index, job] of state.ttsJobs.entries()) {
    const selector = `.tts-job-card[data-tts-job-id="${CSS.escape(job.job_id)}"]`;
    let card = list.querySelector(selector);
    const signature = ttsJobSignature(job);
    if (!card) {
      card = createTtsJobCard(job);
    } else if (card.dataset.signature !== signature) {
      const replacement = createTtsJobCard(job);
      card.replaceWith(replacement);
      card = replacement;
    }
    const current = list.children[index];
    if (current !== card) list.insertBefore(card, current || null);
  }
}

function prependTtsJob(job) {
  if (!job || typeof job !== "object") return;
  renderTtsJobs([job, ...state.ttsJobs.filter((item) => item?.job_id !== job.job_id)]);
  if (["completed", "failed", "delivery_failed"].includes(job.status)) {
    loadTtsStatus();
  }
}

function renderState() {
  const android = state.status?.android || {};
  const device = android.device || {};
  const navigation = state.navigation?.navigation_state;
  const navigationData = navigation?.data || {};
  const location = navigationData.location;
  const motion = navigationData.motion;
  const road = navigationData.road;
  const destination = navigationData.destination;
  const route = navigationData.route;
  const maneuver = navigationData.maneuver;
  const safety = navigationData.safety;
  const lane = navigationData.lane;
  const locationTelemetry = state.navigation?.latest_location;

  $("state-connected").textContent = android.connected ? "Yes" : "No";
  $("state-device").textContent = device.device_name || [device.manufacturer, device.model].filter(Boolean).join(" ") || "—";
  $("state-session").textContent = shortId(android.session_id, 20);
  $("state-session").title = android.session_id || "";
  $("state-health").textContent = android.health || "DISCONNECTED";
  $("state-connection-changed").textContent = formatTime(android.connected ? android.connected_at : android.disconnected_at, true);
  $("state-navigation-mode").textContent = display(navigationData.mode);
  setStateBadge("state-guidance", navigationData.guidance_active, "Active", "Inactive");
  $("state-destination-name").textContent = display(destination?.name);
  $("state-destination-address").textContent = display(destination?.address);
  $("state-destination-coordinate").textContent = destination?.latitude === null || destination?.latitude === undefined || destination?.longitude === null || destination?.longitude === undefined
    ? "—"
    : `${destination.latitude}, ${destination.longitude}`;
  $("state-navigation-route-id").textContent = display(navigationData.selected_route_id);
  $("state-navigation-route-session").textContent = display(navigationData.route_session_id);
  $("state-navigation-updated").textContent = formatTime(navigation?.received_at, true);
  $("state-latitude").textContent = display(location?.latitude);
  $("state-longitude").textContent = display(location?.longitude);
  $("state-location-source").textContent = display(location?.source);
  setStateBadge("state-location-trusted", location?.trusted, "Trusted", "Untrusted");
  const locationAge = location?.age_ms;
  $("state-location-age").textContent = locationAge === null || locationAge === undefined
    ? "—"
    : `${locationAge} ms${locationAge > 30000 ? " · STALE" : ""}`;
  $("state-location-age").classList.toggle("state-stale-value", Number(locationAge) > 30000);
  $("state-location-telemetry-updated").textContent = formatTime(locationTelemetry?.received_at, true);

  $("state-motion-speed").textContent = motion?.speed_kmh === null || motion?.speed_kmh === undefined ? "—" : `${motion.speed_kmh} km/h`;
  setStateBadge("state-motion-speed-trusted", motion?.speed_trusted, "Trusted", "Untrusted");
  $("state-motion-heading").textContent = motion?.heading_deg === null || motion?.heading_deg === undefined ? "—" : `${motion.heading_deg}°`;
  setStateBadge("state-motion-heading-trusted", motion?.heading_trusted, "Trusted", "Untrusted");
  $("state-motion-altitude").textContent = motion?.altitude_m === null || motion?.altitude_m === undefined ? "—" : `${motion.altitude_m} m`;

  $("state-road-name").textContent = display(road?.name);
  $("state-road-traffic-raw").textContent = display(road?.traffic_state_raw);
  $("state-road-traffic-speed").textContent = road?.traffic_speed_kmh === null || road?.traffic_speed_kmh === undefined ? "—" : `${road.traffic_speed_kmh} km/h`;

  $("state-route-id").textContent = display(navigationData.selected_route_id);
  $("state-route-session").textContent = display(navigationData.route_session_id);
  $("state-route-remaining-distance").textContent = formatProtocolDistance(route?.remaining_distance_m);
  $("state-route-remaining-time").textContent = formatProtocolDuration(route?.remaining_time_sec);
  $("state-route-total-distance").textContent = formatProtocolDistance(route?.total_distance_m);
  $("state-route-total-time").textContent = formatProtocolDuration(route?.total_time_sec);

  renderManeuver("current", maneuver?.current);
  renderManeuver("next", maneuver?.next);
  setStateBadge("state-safety-speeding", safety?.speeding, "True", "False");
  $("state-safety-speed-limit").textContent = safety?.speed_limit_kmh === null || safety?.speed_limit_kmh === undefined ? "—" : `${safety.speed_limit_kmh} km/h`;
  renderSafetyUpcoming(safety);

  $("state-lane-status").textContent = lane ? "Lane data: present" : "Lane data: —";
  setStateBadge("state-lane-available", lane?.available, "True", "False");
  $("state-lane-total").textContent = display(lane?.total);
  $("state-lane-recommended").textContent = lane
    ? (Array.isArray(lane.recommended) && lane.recommended.length ? lane.recommended.join(", ") : "None")
    : "—";
  $("state-raw-snapshot").textContent = navigation ? pretty(navigationData) : "—";

  $("refresh-snapshot").disabled = !android.connected || !state.supportedActions.has("navigation.get_state");
}

async function apiRequest(path, { method = "GET", body } = {}) {
  const options = { method, cache: "no-store", headers: { Accept: "application/json" } };
  if (body !== undefined) {
    options.headers["Content-Type"] = "application/json";
    options.body = JSON.stringify(body);
  }
  const response = await fetch(path, options);
  let payload = {};
  try { payload = await response.json(); } catch (_) { /* empty response */ }
  if (!response.ok) {
    const detail = payload.detail || {};
    const error = new Error(`${detail.code || `HTTP ${response.status}`}: ${detail.message || "Request failed"}`);
    error.detail = detail;
    error.status = response.status;
    throw error;
  }
  return payload;
}

function setFeedback(id, message, isError = false) {
  const node = $(id);
  node.textContent = message || "";
  node.classList.toggle("error", Boolean(message) && isError);
  node.classList.toggle("success", Boolean(message) && !isError);
}

async function copyText(value, feedbackId) {
  try {
    if (!navigator.clipboard?.writeText) throw new Error("Clipboard API unavailable");
    await navigator.clipboard.writeText(value);
    if (feedbackId) setFeedback(feedbackId, "JSON copied");
    return true;
  } catch (error) {
    if (feedbackId) setFeedback(feedbackId, `Copy failed: ${error.message}`, true);
    return false;
  }
}

function executionTone(command) {
  const value = String(command?.state || "").toUpperCase();
  if (value === "COMPLETED") return "good";
  if (["SENT", "ACKNOWLEDGED", "IN_FLIGHT"].includes(value)) return "warning";
  if (value) return "error";
  return "neutral";
}

function recordContextFromExecution(command) {
  if (command?.state !== "COMPLETED" || command?.action !== "places.search") return;
  state.testContext.lastSearchQuery = command.request?.data?.params?.query || null;
  state.testContext.lastSearchResults = Guided.placesFromLifecycle(command);
}

function addPreparedAction(container, action, label) {
  const button = document.createElement("button");
  button.type = "button";
  button.dataset.prepareAction = action;
  button.textContent = label;
  container.append(button);
}

function renderPlaceResults(container, places) {
  if (!places.length) {
    const empty = document.createElement("p");
    empty.className = "guided-empty";
    empty.textContent = "Android returned no places. Adjust the query and send another search.";
    container.append(empty);
    return;
  }
  const list = document.createElement("div");
  list.className = "place-results";
  places.forEach((place, index) => {
    const destination = Guided.destinationFromPlace(place);
    const row = document.createElement("article");
    row.className = "place-result";
    const copy = document.createElement("div");
    copy.className = "place-copy";
    const name = document.createElement("strong");
    name.textContent = destinationName(destination || place);
    const detail = document.createElement("span");
    const coordinates = destination?.latitude != null && destination?.longitude != null
      ? `${destination.latitude}, ${destination.longitude}`
      : "coordinates unavailable";
    detail.textContent = [destination?.address, destination?.provider, coordinates].filter(Boolean).join(" · ");
    copy.append(name, detail);
    const actions = document.createElement("div");
    actions.className = "place-actions";
    const select = document.createElement("button");
    select.type = "button";
    select.dataset.selectPlace = String(index);
    select.textContent = "Select Destination";
    select.disabled = !destination;
    const plan = document.createElement("button");
    plan.type = "button";
    plan.dataset.planPlace = String(index);
    plan.textContent = "Plan Route";
    plan.disabled = !destination;
    actions.append(select, plan);
    row.append(copy, actions);
    list.append(row);
  });
  container.append(list);
}

function renderRouteResult(container, route) {
  if (!route?.route_session_id || !route?.selected_route_id) {
    const empty = document.createElement("p");
    empty.className = "guided-empty";
    empty.textContent = "The route result is complete, but no valid route reference is available in the result or refreshed server snapshot.";
    container.append(empty);
    return;
  }
  const selected = selectedRoute(route);
  const grid = document.createElement("div");
  grid.className = "route-result";
  const metrics = [
    ["Destination", destinationName(route.destination)],
    ["Route ID", route.selected_route_id],
    ["Distance", formatDistance(selected.distance_m ?? selected.distance)],
    ["Duration", formatDuration(selected.duration_seconds ?? selected.duration_s ?? selected.duration)],
  ];
  for (const [label, value] of metrics) {
    const item = document.createElement("div");
    const caption = document.createElement("span");
    caption.textContent = label;
    const content = document.createElement("strong");
    content.textContent = value;
    content.title = String(value);
    item.append(caption, content);
    grid.append(item);
  }
  container.append(grid);
}

function renderGuidedResult() {
  const section = $("guided-result");
  const command = state.lastExecution;
  if (!command) {
    section.hidden = true;
    return;
  }
  section.hidden = false;
  const body = $("guided-result-body");
  const actions = $("guided-next-actions");
  body.replaceChildren();
  actions.replaceChildren();
  const action = command.action || command.request?.data?.action;
  const resultData = Guided.commandResultData(command);
  if (command.state !== "COMPLETED") {
    $("guided-result-summary").textContent = command.state === "IN_FLIGHT" ? "Awaiting Android" : "No success chain";
    const message = document.createElement("p");
    message.className = "guided-empty";
    message.textContent = command.state === "IN_FLIGHT"
      ? "The managed command is awaiting its ACK/result lifecycle."
      : "This command did not complete successfully. Inspect Response and related logs before retrying.";
    body.append(message);
    return;
  }

  if (action === "places.search") {
    const places = Guided.placesFromLifecycle(command);
    $("guided-result-summary").textContent = `${places.length} place${places.length === 1 ? "" : "s"}`;
    renderPlaceResults(body, places);
    addPreparedAction(actions, "places.search", "Prepare Another Search");
    return;
  }

  if (action === "navigation.plan_route") {
    const snapshotRoute = state.navigation?.current_route;
    const matchesResult = snapshotRoute?.route_session_id && snapshotRoute.route_session_id === resultData?.route_session_id;
    const route = matchesResult ? snapshotRoute : {
      ...resultData,
      destination: command.request?.data?.params?.destination,
      raw_result: resultData,
    };
    $("guided-result-summary").textContent = matchesResult ? "Server Current Route" : "Android route result";
    renderRouteResult(body, route);
    addPreparedAction(actions, "navigation.start_guidance", "Prepare Start Guidance");
    addPreparedAction(actions, "navigation.get_state", "Prepare State Check");
    return;
  }

  const message = document.createElement("p");
  message.className = "guided-empty";
  if (action === "navigation.start_guidance") {
    $("guided-result-summary").textContent = "Start accepted";
    message.textContent = "Command completed. Use Get State to confirm Android's authoritative guidance state.";
    addPreparedAction(actions, "navigation.get_state", "Prepare State Check");
    addPreparedAction(actions, "navigation.stop_guidance", "Prepare Stop Guidance");
  } else if (action === "navigation.get_state") {
    $("guided-result-summary").textContent = "State refreshed";
    message.textContent = "The Test Context and STATE tab reflect the latest server-owned Android snapshot.";
    if (state.navigation?.navigation_state?.data?.guidance_active === true) addPreparedAction(actions, "navigation.stop_guidance", "Prepare Stop Guidance");
    else if (state.navigation?.current_route) addPreparedAction(actions, "navigation.start_guidance", "Prepare Start Guidance");
    addPreparedAction(actions, "navigation.clear_route", "Prepare Clear Route");
  } else if (action === "navigation.stop_guidance") {
    $("guided-result-summary").textContent = "Stop accepted";
    message.textContent = "Command completed. Refresh state to confirm Android reports guidance inactive.";
    addPreparedAction(actions, "navigation.get_state", "Prepare State Check");
    addPreparedAction(actions, "navigation.clear_route", "Prepare Clear Route");
  } else if (action === "navigation.clear_route") {
    $("guided-result-summary").textContent = "Route cleared";
    message.textContent = "The server Current Route is cleared only after the successful Android result.";
    addPreparedAction(actions, "places.search", "Prepare New Destination Search");
  } else {
    $("guided-result-summary").textContent = "Completed";
    message.textContent = "Command completed successfully. Review the response and server state before the next step.";
  }
  body.append(message);
}

function selectPlaceResult(index, { preparePlan = false } = {}) {
  const destination = Guided.destinationFromPlace(state.testContext.lastSearchResults[index]);
  if (!destination) {
    setFeedback("command-feedback", "This result has no supported destination fields.", true);
    return;
  }
  state.testContext.selectedDestination = destination;
  renderTestContext();
  renderReadiness();
  if (preparePlan) prepareAction("navigation.plan_route", "Destination selected and plan_route prepared. Nothing has been sent.");
  else setFeedback("command-feedback", "Destination saved to Test Context. Nothing has been sent.");
}

function renderExecution(command) {
  state.lastExecution = command;
  recordContextFromExecution(command);
  $("last-execution").hidden = false;
  const request = command?.request || state.previewPayload;
  const commandId = command?.command_id || request?.data?.command_id;
  const action = command?.action || request?.data?.action;
  const displayState = command?.state || "IN_FLIGHT";
  $("execution-state").textContent = displayState;
  $("execution-state").className = `execution-state ${executionTone({ state: displayState })}`;
  $("execution-action").textContent = action || "—";
  $("execution-command-id").textContent = shortId(commandId, 20);
  $("execution-command-id").title = commandId || "";
  $("execution-sent").textContent = formatTime(command?.sent_at || request?.timestamp);
  $("execution-completed").textContent = formatTime(command?.completed_at);
  const latency = command?.timing?.total_ms;
  $("execution-latency").textContent = Number.isFinite(latency) ? `${latency} ms` : "—";
  $("view-related-logs").disabled = !commandId;
  renderExecutionJson();
  renderTestContext();
  renderReadiness();
  renderGuidedResult();
}

function renderExecutionJson() {
  const command = state.lastExecution || {};
  const request = command.request || state.previewPayload || null;
  const response = {
    state: command.state || null,
    acknowledged: command.acknowledged ?? null,
    ack: command.ack || null,
    result: command.result || null,
    error: command.error || null,
    timing: command.timing || null,
  };
  $("execution-json").textContent = pretty(state.executionView === "request" ? request : response);
  document.querySelectorAll("[data-execution-view]").forEach((button) => {
    button.classList.toggle("active", button.dataset.executionView === state.executionView);
  });
}

async function sendCommand() {
  if (state.sendingCommand) return;
  let params;
  try { params = paramsFromForm(); }
  catch (error) { setFeedback("command-feedback", error.message, true); return; }
  if (!state.status?.android?.connected || !state.supportedActions.has(state.selectedAction)) {
    setFeedback("command-feedback", "The selected action is not available on the active Android session.", true);
    return;
  }

  const exactPayload = buildCommandPayload(state.selectedAction, params, freshIdentity());
  state.previewIdentity = {
    messageId: exactPayload.id,
    commandId: exactPayload.data.command_id,
    timestamp: exactPayload.timestamp,
  };
  state.previewPayload = exactPayload;
  $("request-preview").textContent = pretty(exactPayload);
  state.sendingCommand = true;
  updateCommandAvailability();
  setFeedback("command-feedback", "Sending exact preview and waiting for ACK/result…");
  $("command-feedback").dataset.source = "execution";
  state.executionView = "request";
  renderExecution({
    state: "IN_FLIGHT",
    action: state.selectedAction,
    command_id: exactPayload.data.command_id,
    request: exactPayload,
  });

  try {
    const lifecycle = await apiRequest("/api/debug/commands", {
      method: "POST",
      body: { payload: exactPayload },
    });
    if (pretty(lifecycle.request) !== pretty(exactPayload)) {
      throw new Error("Server lifecycle did not preserve the exact preview payload.");
    }
    renderExecution(lifecycle);
    setFeedback("command-feedback", `${lifecycle.state} · ${lifecycle.timing?.total_ms ?? "—"} ms`);
    await loadNavigationSnapshot();
  } catch (error) {
    if (error.detail?.command) renderExecution(error.detail.command);
    else renderExecution({
      state: "REQUEST_ERROR",
      action: state.selectedAction,
      command_id: exactPayload.data.command_id,
      request: exactPayload,
      error: error.detail || { message: error.message },
    });
    setFeedback("command-feedback", error.message || "Command failed", true);
  } finally {
    state.sendingCommand = false;
    updateCommandAvailability();
  }
}

function activateTab(tab) {
  state.activeTab = tab;
  document.querySelectorAll(".console-tab[data-tab]").forEach((button) => {
    const active = button.dataset.tab === tab;
    button.classList.toggle("active", active);
    button.setAttribute("aria-selected", String(active));
  });
  document.querySelectorAll(".tab-panel[data-panel]").forEach((panel) => {
    const active = panel.dataset.panel === tab;
    panel.hidden = !active;
    panel.classList.toggle("active", active);
  });
  history.replaceState(null, "", `#${tab}`);
  if (tab === "logs") loadLogs({ preserveScroll: true });
  if (tab === "voice") {
    loadVoiceEvents();
    loadTtsJobs();
  }
}

function renderLogActionOptions(actions) {
  const select = $("log-action");
  const selected = select.value;
  select.replaceChildren();
  const all = document.createElement("option");
  all.value = "";
  all.textContent = "All";
  select.append(all);
  for (const action of [...new Set(actions)].sort()) {
    const option = document.createElement("option");
    option.value = action;
    option.textContent = action;
    select.append(option);
  }
  select.value = [...select.options].some((option) => option.value === selected) ? selected : "";
}

function logFilters() {
  return {
    level: $("log-level").value,
    direction: $("log-direction").value,
    type: $("log-type").value.trim(),
    action: $("log-action").value,
    session: $("log-session").value,
    search: $("log-search").value.trim(),
    commandId: state.logs.commandId,
  };
}

function logQueryString() {
  const filters = logFilters();
  const query = new URLSearchParams({ page: String(state.logs.page), limit: String(state.logs.limit) });
  for (const key of ["level", "direction", "type", "action", "search"]) {
    if (filters[key]) query.set(key, filters[key]);
  }
  if (filters.commandId) query.set("command_id", filters.commandId);
  if (filters.session === "current" && state.status?.android?.session_id) {
    query.set("session_id", state.status.android.session_id);
  }
  return query.toString();
}

function directionInfo(direction) {
  if (direction === "server_to_android") return { arrow: "→", label: "Server → Android", css: "outbound" };
  if (direction === "android_to_server") return { arrow: "←", label: "Android → Server", css: "inbound" };
  return { arrow: "·", label: "Server internal", css: "internal" };
}

function renderLogs() {
  const list = $("log-list");
  list.replaceChildren();
  if (!state.logs.items.length) {
    const empty = document.createElement("p");
    empty.className = "empty-console";
    empty.textContent = state.logs.total ? "This page contains no retained rows." : "No logs match the current filters.";
    list.append(empty);
  } else {
    for (const event of state.logs.items) {
      const info = directionInfo(event.direction);
      const row = document.createElement("button");
      row.type = "button";
      row.className = `log-row level-${event.level || "info"}${state.logs.selected?.seq === event.seq ? " selected" : ""}`;
      row.dataset.seq = String(event.seq);
      row.title = event.summary || event.message_type;
      const values = [
        { value: formatTime(event.timestamp), css: "timestamp" },
        { value: info.arrow, css: `direction ${info.css}`, title: info.label },
        { value: event.message_type || "—", css: "message-type" },
        { value: event.action || "—", css: "action" },
        { value: event.status || "—", css: `status ${event.status || ""}` },
        { value: shortId(event.command_id, 12), css: "command-id", title: event.command_id || "" },
      ];
      for (const item of values) {
        const cell = document.createElement("span");
        cell.className = item.css;
        cell.textContent = item.value;
        if (item.title) cell.title = item.title;
        row.append(cell);
      }
      row.addEventListener("click", () => selectLog(event));
      list.append(row);
    }
  }

  const start = state.logs.total ? (state.logs.page - 1) * state.logs.limit + 1 : 0;
  const end = Math.min(state.logs.page * state.logs.limit, state.logs.total);
  $("log-range").textContent = `${start}–${end} / ${state.logs.total}`;
  $("log-retention").textContent = `${state.logs.retained} retained in bounded memory`;
  renderPagination();
}

function renderPagination() {
  const nav = $("log-pagination");
  nav.replaceChildren();
  const add = (label, page, { disabled = false, active = false } = {}) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = `page-button${active ? " active" : ""}`;
    button.textContent = label;
    button.disabled = disabled;
    button.addEventListener("click", () => {
      state.logs.page = page;
      loadLogs();
    });
    nav.append(button);
  };
  add("Previous", Math.max(1, state.logs.page - 1), { disabled: state.logs.page <= 1 });
  const first = Math.max(1, Math.min(state.logs.page - 2, state.logs.totalPages - 4));
  const last = Math.min(state.logs.totalPages, first + 4);
  for (let page = first; page <= last; page += 1) add(String(page), page, { active: page === state.logs.page });
  add("Next", Math.min(state.logs.totalPages, state.logs.page + 1), { disabled: state.logs.page >= state.logs.totalPages });
}

async function loadLogs({ preserveScroll = false } = {}) {
  const requestSequence = ++state.logs.requestSequence;
  const list = $("log-list");
  const scrollTop = preserveScroll ? list.scrollTop : 0;
  try {
    const payload = await apiRequest(`/api/debug/logs?${logQueryString()}`);
    if (requestSequence !== state.logs.requestSequence) return;
    state.logs.total = payload.total;
    state.logs.totalPages = payload.total_pages;
    state.logs.retained = payload.retained;
    if (state.logs.page > payload.total_pages) {
      state.logs.page = payload.total_pages;
      await loadLogs({ preserveScroll });
      return;
    }
    state.logs.items = payload.items || [];
    renderLogs();
    if (preserveScroll) list.scrollTop = scrollTop;
  } catch (error) {
    if (requestSequence !== state.logs.requestSequence) return;
    list.replaceChildren();
    const empty = document.createElement("p");
    empty.className = "empty-console";
    empty.textContent = error.message;
    list.append(empty);
  }
}

function selectLog(event) {
  const scrollTop = $("log-list").scrollTop;
  state.logs.selected = event;
  renderLogs();
  $("log-list").scrollTop = scrollTop;
  $("log-detail-empty").hidden = true;
  $("log-detail-content").hidden = false;
  $("copy-log-json").disabled = false;
  const info = directionInfo(event.direction);
  $("detail-timestamp").textContent = formatTime(event.timestamp, true);
  $("detail-direction").textContent = info.label;
  $("detail-type").textContent = event.message_type || "—";
  $("detail-action").textContent = event.action || "—";
  $("detail-command-id").textContent = event.command_id || "—";
  $("detail-status").textContent = event.status || "—";
  $("detail-latency").textContent = Number.isFinite(event.latency_ms) ? `${event.latency_ms} ms` : "—";
  $("detail-json").textContent = pretty(event.message);
}

function updateNewLogBadge() {
  const count = state.logs.newCount;
  $("new-logs-count").textContent = String(count);
  $("new-logs-button").hidden = count === 0;
  $("logs-tab-count").textContent = String(count);
  $("logs-tab-count").hidden = count === 0;
}

function noteNewLog() {
  if (state.activeTab === "logs" && state.logs.page === 1) {
    clearTimeout(state.logs.refreshTimer);
    state.logs.refreshTimer = setTimeout(() => loadLogs({ preserveScroll: true }), 100);
    return;
  }
  state.logs.newCount += 1;
  updateNewLogBadge();
}

function showRelatedLogs() {
  const commandId = state.lastExecution?.command_id || state.lastExecution?.request?.data?.command_id;
  if (!commandId) return;
  state.logs.commandId = commandId;
  state.logs.page = 1;
  $("related-command-id").textContent = commandId;
  $("related-filter").hidden = false;
  state.logs.newCount = 0;
  updateNewLogBadge();
  activateTab("logs");
}

function clearLogFilters() {
  $("log-level").value = "";
  $("log-direction").value = "";
  $("log-type").value = "";
  $("log-action").value = "";
  $("log-session").value = "current";
  $("log-search").value = "";
  state.logs.commandId = null;
  $("related-filter").hidden = true;
  state.logs.page = 1;
  loadLogs();
}

function clearRelatedFilter() {
  state.logs.commandId = null;
  $("related-filter").hidden = true;
  state.logs.page = 1;
  loadLogs();
}

function scheduleFilterRefresh() {
  clearTimeout(state.logs.searchTimer);
  state.logs.searchTimer = setTimeout(() => {
    state.logs.page = 1;
    loadLogs();
  }, 180);
}

function rawTemplate() {
  return {
    version: state.protocolVersion,
    id: uuid(),
    type: "test.manual",
    timestamp: new Date().toISOString(),
    source: "vehicle_server",
    data: { message: "hello", anything: true },
  };
}

function parseJsonObject(text, label) {
  let value;
  try { value = JSON.parse(text); }
  catch (error) { throw new Error(`${label} contains invalid JSON: ${error.message}`); }
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error(`${label} must be a JSON object.`);
  return value;
}

async function sendRaw() {
  if (state.rawSending) return;
  let payload;
  try { payload = parseJsonObject($("raw-message").value, "Raw message"); }
  catch (error) { setFeedback("raw-feedback", error.message, true); return; }
  state.rawSending = true;
  $("send-raw").disabled = true;
  setFeedback("raw-feedback", "Sending untracked JSON to Android…");
  try {
    const result = await apiRequest("/api/android/send", { method: "POST", body: payload });
    setFeedback("raw-feedback", `Sent to ${shortId(result.session_id)} at ${formatTime(result.sent_at)}`);
  } catch (error) {
    setFeedback("raw-feedback", error.message, true);
  } finally {
    state.rawSending = false;
    $("send-raw").disabled = false;
  }
}

async function loadStatus() {
  try { renderStatus(await apiRequest("/api/status")); }
  catch (error) { console.warn("Status refresh failed", error); }
}

async function loadNavigationSnapshot() {
  try { renderNavigation(await apiRequest("/api/navigation/snapshot")); }
  catch (error) { console.warn("Navigation snapshot refresh failed", error); }
}

async function loadVoiceEvents() {
  try {
    const payload = await apiRequest("/api/navigation/voice-events");
    renderVoiceEvents(payload.events);
  } catch (error) {
    console.warn("Voice event refresh failed", error);
  }
}

async function loadTtsJobs() {
  try {
    const [jobs, status] = await Promise.all([
      apiRequest("/api/tts/jobs?limit=50"),
      apiRequest("/api/tts/status"),
    ]);
    renderTtsJobs(jobs.jobs, status);
  } catch (error) {
    console.warn("TTS job refresh failed", error);
  }
}

async function loadTtsStatus() {
  try {
    renderTtsRuntimeStatus(await apiRequest("/api/tts/status"));
  } catch (error) {
    console.warn("TTS status refresh failed", error);
  }
}

async function refreshNavigationSnapshot() {
  const button = $("refresh-snapshot");
  const feedback = $("refresh-snapshot-feedback");
  if (button.disabled) return;
  button.disabled = true;
  feedback.className = "";
  feedback.textContent = "Requesting Android state…";
  try {
    await apiRequest("/api/navigation/state/refresh", { method: "POST" });
    await loadNavigationSnapshot();
    feedback.className = "success";
    feedback.textContent = "Snapshot updated";
  } catch (error) {
    feedback.className = "error";
    feedback.textContent = error.message;
  } finally {
    renderState();
  }
}

function setStreamConnected(connected) {
  setSignal("stream-dot", connected ? "good" : "warning");
  $("stream-label").textContent = connected ? "Live updates" : "Reconnecting live stream";
}

function connectSocket() {
  clearTimeout(state.reconnectTimer);
  const scheme = location.protocol === "https:" ? "wss" : "ws";
  const socket = new WebSocket(`${scheme}://${location.host}/ws/debug`);
  state.socket = socket;
  socket.addEventListener("open", () => setStreamConnected(true));
  socket.addEventListener("message", ({ data }) => {
    try {
      const packet = JSON.parse(data);
      if (packet.event === "snapshot") {
        renderStatus(packet.data.status);
        renderNavigation(packet.data.navigation);
        renderVoiceEvents(packet.data.voice_events);
        renderTtsJobs(packet.data.tts_jobs, packet.data.tts_status);
      } else if (packet.event === "status") renderStatus(packet.data);
      else if (packet.event === "navigation_snapshot") renderNavigation(packet.data);
      else if (packet.event === "navigation_voice_event") prependVoiceEvent(packet.data);
      else if (packet.event === "tts_job") prependTtsJob(packet.data);
      else if (packet.event === "message") noteNewLog(packet.data);
    } catch (error) {
      console.warn("Invalid Debug WebSocket payload", error);
    }
  });
  socket.addEventListener("close", () => {
    setStreamConnected(false);
    state.reconnectTimer = setTimeout(connectSocket, 1500);
  });
  socket.addEventListener("error", () => socket.close());
}

$("action-select").addEventListener("change", (event) => selectAction(event.target.value));
$("parameter-form").addEventListener("input", handleParameterEdit);
$("parameter-form").addEventListener("change", handleParameterEdit);
$("reset-command").addEventListener("click", () => {
  state.previewIdentity = freshIdentity();
  const setup = preparedFormSetup(state.selectedAction);
  renderParameterForm(setup.values, setup.sources);
  renderReadiness();
  setFeedback("command-feedback", "Parameters reset using current Test Context and action defaults.");
});
$("clear-test-context").addEventListener("click", clearTestContext);
$("panel-command").addEventListener("click", (event) => {
  const prepare = event.target.closest("[data-prepare-action]");
  if (prepare && !prepare.disabled) {
    prepareAction(prepare.dataset.prepareAction);
    return;
  }
  const select = event.target.closest("[data-select-place]");
  if (select && !select.disabled) {
    selectPlaceResult(Number(select.dataset.selectPlace));
    return;
  }
  const plan = event.target.closest("[data-plan-place]");
  if (plan && !plan.disabled) selectPlaceResult(Number(plan.dataset.planPlace), { preparePlan: true });
});
$("send-command").addEventListener("click", sendCommand);
$("copy-preview").addEventListener("click", () => copyText(pretty(state.previewPayload), "command-feedback"));
$("view-related-logs").addEventListener("click", showRelatedLogs);
document.querySelectorAll("[data-execution-view]").forEach((button) => {
  button.addEventListener("click", () => {
    state.executionView = button.dataset.executionView;
    renderExecutionJson();
  });
});

document.querySelectorAll(".console-tab[data-tab]").forEach((button) => {
  button.addEventListener("click", () => activateTab(button.dataset.tab));
});
$("refresh-snapshot").addEventListener("click", refreshNavigationSnapshot);
$("refresh-voice-events").addEventListener("click", loadVoiceEvents);
$("refresh-tts-jobs").addEventListener("click", loadTtsJobs);

for (const id of ["log-level", "log-direction", "log-action", "log-session"]) {
  $(id).addEventListener("change", scheduleFilterRefresh);
}
for (const id of ["log-type", "log-search"]) $(id).addEventListener("input", scheduleFilterRefresh);
$("clear-log-filters").addEventListener("click", clearLogFilters);
$("clear-related-filter").addEventListener("click", clearRelatedFilter);
$("new-logs-button").addEventListener("click", () => {
  state.logs.page = 1;
  state.logs.newCount = 0;
  updateNewLogBadge();
  loadLogs();
});
$("copy-log-json").addEventListener("click", () => {
  if (state.logs.selected) copyText(pretty(state.logs.selected.message));
});

$("format-raw").addEventListener("click", () => {
  try {
    $("raw-message").value = pretty(parseJsonObject($("raw-message").value, "Raw message"));
    setFeedback("raw-feedback", "JSON formatted.");
  } catch (error) { setFeedback("raw-feedback", error.message, true); }
});
$("clear-raw").addEventListener("click", () => {
  $("raw-message").value = "";
  setFeedback("raw-feedback", "Raw editor cleared.");
});
$("send-raw").addEventListener("click", sendRaw);

document.addEventListener("keydown", (event) => {
  if ((event.ctrlKey || event.metaKey) && event.key === "Enter" && state.activeTab === "command") {
    event.preventDefault();
    sendCommand();
  }
});

state.previewIdentity = freshIdentity();
renderActionOptions();
selectAction(state.selectedAction, { reset: false });
$("raw-message").value = pretty(rawTemplate());
const initialTab = ["command", "state", "voice", "logs", "raw"].includes(location.hash.slice(1)) ? location.hash.slice(1) : "command";
activateTab(initialTab);
loadStatus();
loadNavigationSnapshot();
loadVoiceEvents();
loadLogs();
connectSocket();
setInterval(loadNavigationSnapshot, 5000);
setInterval(loadVoiceEvents, 5000);

globalThis.SHSNaviDebugConsole = Object.freeze({
  ACTION_DEFINITIONS,
  buildCommandPayload,
  defaultParams,
});
