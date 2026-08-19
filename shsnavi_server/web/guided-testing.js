(function (root, factory) {
  "use strict";

  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  root.SHSNaviGuidedTesting = Object.freeze(api);
})(typeof globalThis === "object" ? globalThis : this, function () {
  "use strict";

  const DESTINATION_FIELDS = [
    "name",
    "address",
    "provider",
    "provider_place_id",
    "latitude",
    "longitude",
  ];

  function clone(value) {
    return value == null ? value : JSON.parse(JSON.stringify(value));
  }

  function destinationFromPlace(place) {
    if (!place || typeof place !== "object" || Array.isArray(place)) return null;
    const destination = {};
    for (const field of DESTINATION_FIELDS) {
      const value = place[field];
      if (value === null || value === undefined || value === "") continue;
      if (["latitude", "longitude"].includes(field) && !Number.isFinite(Number(value))) continue;
      destination[field] = ["latitude", "longitude"].includes(field) ? Number(value) : String(value);
    }
    return Object.keys(destination).length ? destination : null;
  }

  function commandResultData(lifecycle) {
    const result = lifecycle?.result?.result;
    return result && typeof result === "object" && !Array.isArray(result) ? result : null;
  }

  function placesFromLifecycle(lifecycle) {
    if (lifecycle?.action !== "places.search" || lifecycle?.state !== "COMPLETED") return [];
    const places = commandResultData(lifecycle)?.places;
    return Array.isArray(places) ? places.filter((place) => place && typeof place === "object").map(clone) : [];
  }

  function formSetup(action, context, defaults = {}) {
    const values = clone(defaults) || {};
    const sources = {};
    const markDefaults = (target, prefix = "") => {
      for (const [key, value] of Object.entries(target || {})) {
        const path = prefix ? `${prefix}.${key}` : key;
        if (value && typeof value === "object" && !Array.isArray(value)) markDefaults(value, path);
        else sources[path] = "DEFAULT";
      }
    };
    markDefaults(values);

    if (action === "navigation.plan_route" && context?.selectedDestination) {
      values.destination = clone(context.selectedDestination);
      for (const key of Object.keys(values.destination)) sources[`destination.${key}`] = "SELECTED PLACE";
    }
    if (action === "navigation.start_guidance") {
      const route = context?.currentRoute;
      if (route?.route_session_id && route?.selected_route_id) {
        values.route_session_id = route.route_session_id;
        values.route_id = route.selected_route_id;
        sources.route_session_id = "CURRENT ROUTE";
        sources.route_id = "CURRENT ROUTE";
      }
    }
    return { values, sources };
  }

  function readinessForAction(action, context = {}) {
    const route = context.currentRoute;
    const guidanceActive = context.guidanceActive;
    const selected = context.selectedDestination;
    if (action === "navigation.plan_route") {
      return selected
        ? { tone: "good", label: "READY", message: `Selected destination: ${selected.name || selected.address || selected.provider_place_id || "destination"}` }
        : { tone: "warning", label: "NEEDS DESTINATION", message: "Select a place result or enter destination fields manually.", helper: "places.search", helperLabel: "Prepare Place Search" };
    }
    if (action === "navigation.start_guidance") {
      return route?.route_session_id && route?.selected_route_id
        ? { tone: "good", label: "READY", message: `Current route: ${route.selected_route_id}` }
        : { tone: "warning", label: "NO CURRENT ROUTE", message: "Plan a route first, or enter both route IDs manually.", helper: "places.search", helperLabel: "Prepare Route Flow" };
    }
    if (action === "navigation.stop_guidance") {
      return guidanceActive === true
        ? { tone: "good", label: "READY", message: "Android reports active guidance." }
        : { tone: "warning", label: "GUIDANCE NOT ACTIVE", message: guidanceActive === false ? "Android currently reports inactive guidance." : "No Android guidance state has been received yet." };
    }
    if (action === "navigation.clear_route") {
      return route
        ? { tone: "good", label: "READY", message: `Current route: ${route.selected_route_id || "available"}` }
        : { tone: "warning", label: "NO CURRENT ROUTE", message: "There is no server-owned Current Route to clear; the command is still available." };
    }
    if (action === "navigation.get_state") {
      return { tone: "neutral", label: "STATE CHECK", message: "Requests authoritative navigation state from Android." };
    }
    if (action === "places.search") {
      return { tone: "neutral", label: "SEARCH", message: context.lastSearchQuery ? `Last query: ${context.lastSearchQuery}` : "Search Android for a destination." };
    }
    return { tone: "neutral", label: "MANUAL", message: "Review the exact request preview before sending." };
  }

  return {
    DESTINATION_FIELDS,
    commandResultData,
    destinationFromPlace,
    formSetup,
    placesFromLifecycle,
    readinessForAction,
  };
});
