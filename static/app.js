/**
 * Adaptive Walking Audio Guide — Phase 2 Split-Screen Maps & Audio Engine
 *
 * Preserves Phase 1 audio engine verbatim:
 * - 24 kHz mono signed 16-bit LE PCM playback with ~100 ms initial lead
 * - Instant audio_clear flush (15 ms GainNode fade + swap + two-tone chime)
 * - Strict epoch gating: drops any audio or transcript with epoch < currentEpoch
 * - Push-to-Talk microphone capture resampled cleanly to 16 kHz mono Int16 LE PCM
 *
 * Adds Phase 2 live Chinatown map + directional wedge + POI candidate visualization
 * via Google Maps JavaScript API (with automatic HTML5 Canvas vector radar fallback).
 */

(() => {
  "use strict";

  const OUT_SAMPLE_RATE = 24000;
  const IN_SAMPLE_RATE = 16000;
  const PLAYBACK_LEAD_S = 0.1;
  const CHINATOWN_CENTER = { lat: 1.2820, lng: 103.8446 };
  const SEGMENT_LABELS = {
    0: "Pagoda Street heritage shophouses",
    1: "South Bridge Rd · Sri Mariamman area",
    2: "South Bridge Rd · Sago St & Temple block",
    3: "Kadayanallur St · Maxwell Food Centre",
  };

  // DOM Elements
  const modeBanner = document.getElementById("modeBanner");
  const modeLabel = document.getElementById("modeLabel");
  const modeReason = document.getElementById("modeReason");
  const contextLocation = document.getElementById("contextLocation");
  const contextSteering = document.getElementById("contextSteering");
  const stepPill = document.getElementById("stepPill");
  const connPill = document.getElementById("connPill");
  const modelPill = document.getElementById("modelPill");
  const versionPill = document.getElementById("versionPill");
  const micStatus = document.getElementById("micStatus");
  const gpsReadout = document.getElementById("gpsReadout");
  const simStateLabel = document.getElementById("simStateLabel");
  const stepDetailLabel = document.getElementById("stepDetailLabel");
  const stepProgressBar = document.getElementById("stepProgressBar");

  const googleMapEl = document.getElementById("googleMap");
  const mapFallbackCanvas = document.getElementById("mapFallback");
  const mapStatusBadge = document.getElementById("mapStatusBadge");
  const placesMeta = document.getElementById("placesMeta");
  const candidatesList = document.getElementById("candidatesList");

  const btnPlay = document.getElementById("btnPlay");
  const btnPause = document.getElementById("btnPause");
  const btnNav = document.getElementById("btnNav");
  const btnReset = document.getElementById("btnReset");
  const btnHandsFree = document.getElementById("btnHandsFree");
  const btnPtt = document.getElementById("btnPtt");
  const btnCopyLog = document.getElementById("btnCopyLog");
  const btnCopyLogLabel = document.getElementById("btnCopyLogLabel");
  const btnClearLog = document.getElementById("btnClearLog");

  const metricClearMs = document.getElementById("metricClearMs");
  const metricNavFirstMs = document.getElementById("metricNavFirstMs");
  const telemetryEpoch = document.getElementById("telemetryEpoch");
  const telemetryUtterance = document.getElementById("telemetryUtterance");
  const telemetryRun = document.getElementById("telemetryRun");
  const prefBadge = document.getElementById("prefBadge");
  const prefTrigger = document.getElementById("prefTrigger");
  const narrationLabel = document.getElementById("narrationLabel");
  const userCaptionText = document.getElementById("userCaptionText");
  const modelCaptionText = document.getElementById("modelCaptionText");
  const eventLog = document.getElementById("eventLog");

  // Session & Audio State
  let ws = null;
  let wsConnected = false;
  let sessionStarted = false;
  let currentSimState = "idle";
  let totalSteps = 24;

  let playbackCtx = null;
  let masterGain = null;
  let nextStartTime = 0;

  let currentEpoch = 0;
  let lastUtteranceId = "";
  let currentMode = "STORYTELLING";
  let companionActivity = "COMPANION"; // COMPANION | LISTENING | SEARCHING | SPEAKING
  let companionDetail = "Chinatown, Singapore · Ready";
  let activeNarrationKind = "";
  let activeNarrationName = "";
  let activePoiId = null;

  const activeSources = new Set();
  const startedUtterances = new Set();
  const completedUtterances = new Set();
  const drainedUtterances = new Set();
  const utteranceLastSource = new Map();

  // Latency measurement state
  let navTriggeredAt = null;
  let navPendingFirstAudio = false;

  // Mic / Hands-Free 20 ms VAD + Optional PTT State
  let micStream = null;
  let micCtx = null;
  let micNode = null;
  let micFramesFlowing = false;
  let handsFreeEnabled = true;
  let isPttDown = false;
  let micSampleQueue = [];
  let vadFrameBuf = [];
  let vadHitWindow = [];
  let resamplePos = 0;
  let resamplePrevSample = null;
  const MIC_CHUNK_SAMPLES = 640; // 40 ms wire packet at 16 kHz
  const VAD_FRAME_SAMPLES = 320; // 20 ms VAD frame at 16 kHz
  const VAD_WINDOW_FRAMES = 8; // 8 * 20 ms = 160 ms sliding window
  const VAD_DUCK_HITS = 3;
  const VAD_ONSET_HITS = 5;
  const SPEECH_END_SILENCE_MS = 650;
  const BARGE_IN_COOLDOWN_MS = 500;
  const FIRST_AUDIO_GRACE_MS = 250;
  let noiseFloorRms = 0.005;
  let speechSilenceAccumMs = 0;
  let handsFreeUserSpeaking = false;
  let isDucked = false;
  let duckRestoreTimer = null;
  let bargeInBlockTimer = null;
  let firstAudioGraceUntilMs = 0;
  let lastBargeInAt = 0;
  let bargeInBlockedEpoch = -1;
  let micFirstChunkLogged = false;
  const logLines = [];
  const MAX_LOG_LINES = 500;
  let copyResetTimer = null;

  function updateMicStatusUI() {
    if (!micStream || !micFramesFlowing) {
      if (micStream && !micFramesFlowing) {
        micStatus.textContent = "Mic: Initializing capture...";
        micStatus.className = "mic-status";
      }
      return;
    }
    if (isPttDown) {
      micStatus.textContent = "Mic: TRANSMITTING (PTT)";
      micStatus.className = "mic-status mic-live";
    } else if (handsFreeEnabled && wsConnected && sessionStarted) {
      micStatus.textContent = "Mic: Hands-Free LIVE (16 kHz)";
      micStatus.className = "mic-status mic-live";
    } else if (handsFreeEnabled) {
      micStatus.textContent = `Mic: Hands-Free Ready (${micCtx ? micCtx.sampleRate : 16000} Hz -> 16 kHz)`;
      micStatus.className = "mic-status mic-ready";
    } else {
      micStatus.textContent = "Mic: PTT Fallback Mode";
      micStatus.className = "mic-status mic-ready";
    }
  }

  // Map & Vector State
  let routePolylineCoords = [];
  let walkedTrailCoords = [];
  let latestFix = null;
  let latestCandidates = [];

  let gMap = null;
  let gMapsReady = false;
  let gRoutePreviewLine = null;
  let gWalkedTrailLine = null;
  let gWedgePolygon = null;
  let gUserMarker = null;
  let gPoiMarkers = new Map();
  let gInfoWindow = null;

  function logEvent(message) {
    const now = new Date();
    const ts =
      now.toTimeString().slice(0, 8) + "." + String(now.getMilliseconds()).padStart(3, "0");
    logLines.push(`[${ts}] ${message}`);
    if (logLines.length > MAX_LOG_LINES) {
      logLines.splice(0, logLines.length - MAX_LOG_LINES);
    }
    eventLog.textContent = logLines.join("\n") + "\n";
    eventLog.scrollTop = eventLog.scrollHeight;
  }

  function setConnectionStatus(label, stateClass = "") {
    connPill.textContent = label;
    connPill.className = "pill" + (stateClass ? ` ${stateClass}` : "");
  }

  const BANNER_CLASSES = [
    "mode-companion",
    "mode-listening",
    "mode-searching",
    "mode-speaking",
    "mode-navigation",
  ];

  function renderHeaderState() {
    modeBanner.classList.remove(...BANNER_CLASSES, "mode-storytelling");
    if (currentMode === "NAVIGATION") {
      modeBanner.classList.add("mode-navigation");
      modeLabel.textContent = "NAVIGATION";
      modeReason.textContent = companionDetail || "Manual navigation alert";
      return;
    }

    const activity = companionActivity || "COMPANION";
    modeLabel.textContent = activity;
    modeReason.textContent = companionDetail || "Chinatown, Singapore";

    if (activity === "LISTENING") {
      modeBanner.classList.add("mode-listening");
    } else if (activity === "SEARCHING") {
      modeBanner.classList.add("mode-searching");
    } else if (activity === "SPEAKING") {
      modeBanner.classList.add("mode-speaking");
    } else {
      modeBanner.classList.add("mode-companion");
    }
  }

  function setCompanionActivity(activity, detail) {
    companionActivity = activity;
    if (typeof detail === "string") {
      companionDetail = detail;
    }
    renderHeaderState();
  }

  function setModeUI(mode, reason) {
    currentMode = mode;
    if (mode === "NAVIGATION") {
      companionDetail = reason === "force_nav" ? "Manual safety cue" : (reason || "Navigation alert");
    } else if (activeSources.size > 0) {
      companionActivity = "SPEAKING";
      companionDetail = activeNarrationName || "Guide audio active";
    } else if (isPttDown) {
      companionActivity = "LISTENING";
      companionDetail = "Push-to-Talk active";
    } else {
      companionActivity = "COMPANION";
      companionDetail =
        wsConnected && sessionStarted && handsFreeEnabled
          ? "Chinatown, Singapore · Hands-free listening"
          : "Chinatown, Singapore · Ready";
    }
    renderHeaderState();
    updateWedgeStyle();
    renderFallbackMap();
  }

  function updateStepUI(step, state) {
    const safeStep = Math.max(0, Number(step) || 0);
    const pct = totalSteps > 0 ? Math.min(100, Math.round((safeStep / totalSteps) * 100)) : 0;
    stepPill.textContent = `Step ${safeStep} / ${totalSteps}`;
    stepProgressBar.style.width = `${pct}%`;
    if (state) {
      currentSimState = state;
      simStateLabel.textContent = `State: ${state}`;
      btnPause.disabled = !wsConnected || state !== "playing";
    }
    stepDetailLabel.textContent = `Step ${safeStep} / ${totalSteps} · Pagoda St -> Maxwell Food Centre`;
  }

  function updatePreferenceUI(pref, triggerText) {
    if (!pref) return;
    const preferred = pref.preferred_categories || [];
    const excluded = pref.excluded_categories || [];
    if (preferred.length === 0 && excluded.length === 0 && !pref.summary) {
      prefBadge.textContent = "Open · All nearby landmarks";
      prefBadge.classList.remove("pref-adapted");
      prefTrigger.textContent = "Speak naturally to adjust focus (food, cafes, history, skip categories)";
      if (contextSteering) {
        contextSteering.textContent = "Open · All nearby landmarks";
        contextSteering.classList.remove("steering-active");
      }
      return;
    }
    const parts = [];
    if (preferred.length > 0) parts.push(`Prefer: ${preferred.join(", ")}`);
    if (excluded.length > 0) parts.push(`Skip: ${excluded.join(", ")}`);
    const labelText = pref.summary || parts.join(" · ");
    prefBadge.textContent = labelText;
    prefBadge.classList.add("pref-adapted");
    if (contextSteering) {
      contextSteering.textContent = labelText;
      contextSteering.classList.add("steering-active");
    }
    if (triggerText) {
      prefTrigger.textContent = `Updated from: "${triggerText}"`;
    }
  }

  function sendJson(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
    }
  }

  // =========================================================================
  // Map Engine: Google Maps JS API + Graceful Canvas Vector Radar Fallback
  // =========================================================================

  const DARK_MAP_STYLES = [
    { elementType: "geometry", stylers: [{ color: "#121a2a" }] },
    { elementType: "labels.text.stroke", stylers: [{ color: "#0b111d" }] },
    { elementType: "labels.text.fill", stylers: [{ color: "#8aa0c2" }] },
    { featureType: "road", elementType: "geometry", stylers: [{ color: "#22304b" }] },
    { featureType: "road.arterial", elementType: "geometry", stylers: [{ color: "#2b3e60" }] },
    { featureType: "road", elementType: "labels.text.fill", stylers: [{ color: "#a5b8d6" }] },
    { featureType: "poi", elementType: "labels.icon", stylers: [{ visibility: "off" }] },
    { featureType: "water", elementType: "geometry", stylers: [{ color: "#0a1628" }] },
  ];

  function candidateStateInfo(cand) {
    if (cand.excluded_by_preference) {
      return { key: "skipped", label: "SKIPPED", color: "#ef4444", scale: 7 };
    }
    if (cand.selected || (activePoiId && cand.id === activePoiId)) {
      return { key: "selected", label: "ACTIVE", color: "#3ef0ad", scale: 10 };
    }
    if (cand.already_mentioned) {
      return { key: "visited", label: "VISITED", color: "#a78bfa", scale: 7 };
    }
    if (cand.in_wedge) {
      return { key: "in-wedge", label: "IN WEDGE", color: "#38bdf8", scale: 8 };
    }
    return { key: "outside", label: "OUTSIDE", color: "#64748b", scale: 6 };
  }

  function updateWedgeStyle() {
    if (!gWedgePolygon) return;
    const isNav = currentMode === "NAVIGATION";
    gWedgePolygon.setOptions({
      strokeColor: isNav ? "#ff4d4f" : "#3ef0ad",
      fillColor: isNav ? "#ff4d4f" : "#10b981",
      fillOpacity: isNav ? 0.32 : 0.22,
    });
  }

  function initGoogleMapInstance() {
    if (!window.google || !window.google.maps) return;
    gMap = new google.maps.Map(googleMapEl, {
      center: CHINATOWN_CENTER,
      zoom: 17,
      styles: DARK_MAP_STYLES,
      disableDefaultUI: true,
      zoomControl: true,
      gestureHandling: "greedy",
    });
    gInfoWindow = new google.maps.InfoWindow();

    gRoutePreviewLine = new google.maps.Polyline({
      path: routePolylineCoords.map(([lat, lng]) => ({ lat, lng })),
      geodesic: true,
      strokeColor: "#f472b6",
      strokeOpacity: 0.9,
      strokeWeight: 5,
      map: gMap,
    });

    gWalkedTrailLine = new google.maps.Polyline({
      path: walkedTrailCoords.map(([lat, lng]) => ({ lat, lng })),
      geodesic: true,
      strokeColor: "#3ef0ad",
      strokeOpacity: 0.95,
      strokeWeight: 5,
      map: gMap,
    });

    gWedgePolygon = new google.maps.Polygon({
      paths: [],
      strokeColor: "#3ef0ad",
      strokeOpacity: 0.9,
      strokeWeight: 2,
      fillColor: "#10b981",
      fillOpacity: 0.22,
      map: gMap,
    });

    gUserMarker = new google.maps.Marker({
      position: CHINATOWN_CENTER,
      map: gMap,
      title: "Walker Position",
      zIndex: 100,
      icon: {
        path: google.maps.SymbolPath.FORWARD_CLOSED_ARROW,
        scale: 6.5,
        rotation: 110,
        fillColor: "#fbbf24",
        fillOpacity: 1,
        strokeColor: "#090d16",
        strokeWeight: 2,
      },
    });

    gMapsReady = true;
    mapFallbackCanvas.style.display = "none";
    mapStatusBadge.textContent = "Google Maps Live · Chinatown";
    logEvent("Google Maps JS initialized");

    if (latestFix) updateMapPosition(latestFix);
    if (latestCandidates.length > 0) updateMapCandidates(latestCandidates);
  }

  function activateFallbackMap(reasonText) {
    gMapsReady = false;
    mapFallbackCanvas.style.display = "block";
    mapStatusBadge.textContent = reasonText || "Vector Radar Fallback · Chinatown";
    renderFallbackMap();
  }

  window.gm_authFailure = () => {
    logEvent("Google Maps auth/referrer error -> switching to Vector Radar fallback");
    activateFallbackMap("Vector Radar Fallback (Maps key restricted)");
  };

  async function bootstrapConfigAndMap() {
    try {
      const resp = await fetch("/api/config");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      if (data.config && data.config.total_steps) {
        totalSteps = data.config.total_steps;
        updateStepUI(0, "idle");
      }
      if (Array.isArray(data.route_polyline)) {
        routePolylineCoords = data.route_polyline;
      }
      if (data.model_default) {
        modelPill.textContent = `model: ${data.model_default}`;
      }
      if (data.build_label) {
        if (versionPill) versionPill.textContent = data.build_label;
        logEvent(`Build: ${data.build_label}`);
      }

      renderFallbackMap();

      const key = (data.maps_js_api_key || "").trim();
      if (!key) {
        activateFallbackMap("Vector Radar Mode (no Maps JS key)");
        return;
      }

      mapStatusBadge.textContent = "Loading Google Maps...";
      const script = document.createElement("script");
      script.src = `https://maps.googleapis.com/maps/api/js?key=${encodeURIComponent(key)}&v=weekly`;
      script.async = true;
      script.defer = true;
      script.onload = () => initGoogleMapInstance();
      script.onerror = () => {
        logEvent("Failed to load Google Maps script -> using Vector Radar fallback");
        activateFallbackMap("Vector Radar Fallback (offline)");
      };
      document.head.appendChild(script);
    } catch (err) {
      logEvent(`Config fetch failed: ${err.message || err}`);
      activateFallbackMap("Vector Radar Fallback");
    }
  }

  function updateMapPosition(fix) {
    latestFix = fix;
    gpsReadout.textContent = `Heading ${Math.round(fix.heading_deg)}° · ${Number(fix.speed_mps).toFixed(1)} m/s`;
    if (contextLocation) {
      const segName = SEGMENT_LABELS[fix.segment] || "Chinatown, Singapore";
      contextLocation.textContent = `${segName} · Step ${fix.step}/${fix.total_steps}`;
    }

    if (fix.step === 1) {
      walkedTrailCoords = [[fix.lat, fix.lon]];
    } else {
      walkedTrailCoords.push([fix.lat, fix.lon]);
    }

    if (gMapsReady && gMap) {
      const pos = { lat: fix.lat, lng: fix.lon };
      gUserMarker.setPosition(pos);
      const icon = gUserMarker.getIcon();
      if (icon) {
        icon.rotation = fix.heading_deg;
        gUserMarker.setIcon(icon);
      }
      gWalkedTrailLine.setPath(walkedTrailCoords.map(([lat, lng]) => ({ lat, lng })));
      if (Array.isArray(fix.wedge) && fix.wedge.length >= 3) {
        gWedgePolygon.setPath(fix.wedge.map(([lat, lng]) => ({ lat, lng })));
      }
      updateWedgeStyle();
      gMap.panTo(pos);
    } else {
      renderFallbackMap();
    }
  }

  function updateMapCandidates(candidates) {
    latestCandidates = Array.isArray(candidates) ? candidates : [];
    renderCandidatesList(latestCandidates);

    if (gMapsReady && gMap) {
      const seenIds = new Set();
      for (const cand of latestCandidates) {
        seenIds.add(cand.id);
        const info = candidateStateInfo(cand);
        const markerIcon = {
          path: google.maps.SymbolPath.CIRCLE,
          scale: info.scale,
          fillColor: info.color,
          fillOpacity: 0.95,
          strokeColor: "#090d16",
          strokeWeight: 2,
        };

        let marker = gPoiMarkers.get(cand.id);
        if (!marker) {
          marker = new google.maps.Marker({
            position: { lat: cand.lat, lng: cand.lon },
            map: gMap,
            title: `${cand.name} (${info.label})`,
            icon: markerIcon,
          });
          marker.addListener("click", () => {
            if (gInfoWindow) {
              gInfoWindow.setContent(
                `<div style="color:#0f172a;font-family:sans-serif;font-size:13px;">
                  <strong>${cand.name}</strong><br/>
                  ${info.label} · ${cand.distance_m}m · ${cand.rel_bearing_deg}&deg;
                </div>`
              );
              gInfoWindow.open(gMap, marker);
            }
          });
          gPoiMarkers.set(cand.id, marker);
        } else {
          marker.setPosition({ lat: cand.lat, lng: cand.lon });
          marker.setTitle(`${cand.name} (${info.label})`);
          marker.setIcon(markerIcon);
          marker.setZIndex(info.key === "selected" ? 80 : info.key === "in-wedge" ? 50 : 20);
        }
      }

      for (const [id, marker] of gPoiMarkers.entries()) {
        if (!seenIds.has(id)) {
          marker.setMap(null);
          gPoiMarkers.delete(id);
        }
      }
    } else {
      renderFallbackMap();
    }
  }

  function renderCandidatesList(candidates) {
    if (!candidates || candidates.length === 0) {
      candidatesList.innerHTML =
        '<div class="candidate-empty">No nearby landmarks returned yet.</div>';
      return;
    }

    candidatesList.innerHTML = "";
    for (const cand of candidates.slice(0, 8)) {
      const info = candidateStateInfo(cand);
      const row = document.createElement("div");
      row.className = `candidate-row state-${info.key}`;

      const main = document.createElement("div");
      main.className = "cand-main";

      const name = document.createElement("div");
      name.className = "cand-name";
      name.textContent = cand.name;

      const meta = document.createElement("div");
      meta.className = "cand-meta";
      const typeStr = (cand.types || []).slice(0, 2).join(", ") || "landmark";
      meta.textContent = `${cand.distance_m}m · ${cand.rel_bearing_deg >= 0 ? "+" : ""}${cand.rel_bearing_deg}° · ${typeStr}`;

      main.appendChild(name);
      main.appendChild(meta);

      const tag = document.createElement("span");
      tag.className = "cand-tag";
      tag.textContent = info.label;

      row.appendChild(main);
      row.appendChild(tag);
      candidatesList.appendChild(row);
    }
  }

  function renderFallbackMap() {
    if (gMapsReady || !mapFallbackCanvas) return;
    const rect = mapFallbackCanvas.getBoundingClientRect();
    const w = Math.max(300, Math.round(rect.width));
    const h = Math.max(260, Math.round(rect.height));
    if (mapFallbackCanvas.width !== w || mapFallbackCanvas.height !== h) {
      mapFallbackCanvas.width = w;
      mapFallbackCanvas.height = h;
    }
    const ctx = mapFallbackCanvas.getContext("2d");
    if (!ctx) return;

    ctx.clearRect(0, 0, w, h);

    // Compute Chinatown viewport bounds
    const minLat = 1.2799;
    const maxLat = 1.2841;
    const minLon = 103.8433;
    const maxLon = 103.8460;
    const pad = 28;

    const project = (lat, lon) => {
      const x = pad + ((lon - minLon) / (maxLon - minLon)) * (w - pad * 2);
      const y = h - pad - ((lat - minLat) / (maxLat - minLat)) * (h - pad * 2);
      return [x, y];
    };

    // Subtle grid
    ctx.strokeStyle = "rgba(148, 163, 184, 0.12)";
    ctx.lineWidth = 1;
    for (let i = 1; i < 6; i++) {
      ctx.beginPath();
      ctx.moveTo((w / 6) * i, 0);
      ctx.lineTo((w / 6) * i, h);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(0, (h / 6) * i);
      ctx.lineTo(w, (h / 6) * i);
      ctx.stroke();
    }

    // Route preview polyline
    if (routePolylineCoords.length > 1) {
      ctx.strokeStyle = "rgba(244, 114, 182, 0.85)";
      ctx.lineWidth = 4;
      ctx.setLineDash([6, 5]);
      ctx.beginPath();
      routePolylineCoords.forEach(([lat, lon], idx) => {
        const [x, y] = project(lat, lon);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Walked trail
    if (walkedTrailCoords.length > 1) {
      ctx.strokeStyle = "#3ef0ad";
      ctx.lineWidth = 4;
      ctx.beginPath();
      walkedTrailCoords.forEach(([lat, lon], idx) => {
        const [x, y] = project(lat, lon);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }

    // Directional wedge polygon
    if (latestFix && Array.isArray(latestFix.wedge) && latestFix.wedge.length >= 3) {
      const isNav = currentMode === "NAVIGATION";
      ctx.fillStyle = isNav ? "rgba(255, 77, 79, 0.28)" : "rgba(16, 185, 129, 0.24)";
      ctx.strokeStyle = isNav ? "#ff4d4f" : "#3ef0ad";
      ctx.lineWidth = 2;
      ctx.beginPath();
      latestFix.wedge.forEach(([lat, lon], idx) => {
        const [x, y] = project(lat, lon);
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
    }

    // POI markers
    for (const cand of latestCandidates) {
      const info = candidateStateInfo(cand);
      const [x, y] = project(cand.lat, cand.lon);
      ctx.fillStyle = info.color;
      ctx.beginPath();
      ctx.arc(x, y, info.scale * 0.85, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = "#090d16";
      ctx.lineWidth = 2;
      ctx.stroke();

      ctx.fillStyle = "#e2e8f0";
      ctx.font = "600 11px -apple-system, sans-serif";
      ctx.fillText(cand.name.slice(0, 26), x + 9, y + 4);
    }

    // User arrow
    if (latestFix) {
      const [ux, uy] = project(latestFix.lat, latestFix.lon);
      ctx.save();
      ctx.translate(ux, uy);
      ctx.rotate((latestFix.heading_deg * Math.PI) / 180);
      ctx.fillStyle = "#fbbf24";
      ctx.strokeStyle = "#090d16";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(0, -10);
      ctx.lineTo(7, 8);
      ctx.lineTo(0, 4);
      ctx.lineTo(-7, 8);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      ctx.restore();
    }
  }

  // =========================================================================
  // Playback Audio Engine (24 kHz Mono Signed 16-bit LE PCM — Phase 1 Intact)
  // =========================================================================

  async function ensurePlaybackContext() {
    if (!playbackCtx) {
      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      playbackCtx = new AudioCtx({ sampleRate: OUT_SAMPLE_RATE });
      masterGain = playbackCtx.createGain();
      masterGain.gain.setValueAtTime(1.0, playbackCtx.currentTime);
      masterGain.connect(playbackCtx.destination);
    }
    if (playbackCtx.state === "suspended") {
      await playbackCtx.resume();
    }
  }

  function decodePcm16Base64ToFloat32(b64) {
    const binStr = atob(b64);
    const byteLen = binStr.length;
    const bytes = new Uint8Array(byteLen);
    for (let i = 0; i < byteLen; i++) {
      bytes[i] = binStr.charCodeAt(i);
    }
    const sampleCount = Math.floor(byteLen / 2);
    const view = new DataView(bytes.buffer, bytes.byteOffset, sampleCount * 2);
    const float32 = new Float32Array(sampleCount);
    for (let i = 0; i < sampleCount; i++) {
      float32[i] = view.getInt16(i * 2, true) / 32768.0;
    }
    return float32;
  }

  function playInterruptChime(reason) {
    if (!playbackCtx || playbackCtx.state !== "running") return;
    try {
      const now = playbackCtx.currentTime;
      const osc = playbackCtx.createOscillator();
      const gain = playbackCtx.createGain();
      osc.type = "sine";

      if (reason === "ptt" || reason === "voice_barge_in") {
        osc.frequency.setValueAtTime(620, now);
        osc.frequency.setValueAtTime(840, now + 0.038);
      } else {
        osc.frequency.setValueAtTime(880, now);
        osc.frequency.setValueAtTime(1174.66, now + 0.04);
      }

      gain.gain.setValueAtTime(0.0001, now);
      gain.gain.linearRampToValueAtTime(0.11, now + 0.008);
      gain.gain.exponentialRampToValueAtTime(0.0001, now + 0.085);

      osc.connect(gain);
      gain.connect(playbackCtx.destination);
      osc.start(now);
      osc.stop(now + 0.09);
      osc.onended = () => {
        try {
          osc.disconnect();
          gain.disconnect();
        } catch (_) {}
      };
    } catch (_) {}
  }

  function clearDuckState(restoreGain = false) {
    if (duckRestoreTimer) {
      clearTimeout(duckRestoreTimer);
      duckRestoreTimer = null;
    }
    if (restoreGain && playbackCtx && masterGain && (isDucked || masterGain.gain.value < 0.99)) {
      const now = playbackCtx.currentTime;
      const cur = Math.max(masterGain.gain.value, 0.0001);
      masterGain.gain.cancelScheduledValues(now);
      masterGain.gain.setValueAtTime(cur, now);
      masterGain.gain.linearRampToValueAtTime(1.0, now + 0.04);
    }
    isDucked = false;
  }

  function applyPreOnsetDuck(restoreMs = 600) {
    if (!playbackCtx || !masterGain || activeSources.size === 0) return;
    if (!isDucked) {
      isDucked = true;
      const now = playbackCtx.currentTime;
      const cur = Math.max(masterGain.gain.value, 0.0001);
      masterGain.gain.cancelScheduledValues(now);
      masterGain.gain.setValueAtTime(cur, now);
      masterGain.gain.linearRampToValueAtTime(0.12, now + 0.02);
    }
    if (duckRestoreTimer) clearTimeout(duckRestoreTimer);
    duckRestoreTimer = setTimeout(() => {
      duckRestoreTimer = null;
      clearDuckState(true);
    }, restoreMs);
  }

  function clearBargeInBlockTimer() {
    if (bargeInBlockTimer) {
      clearTimeout(bargeInBlockTimer);
      bargeInBlockTimer = null;
    }
  }

  function stopLocalAudioPlayback(playChimeReason) {
    const t0 = performance.now();
    clearDuckState(false);
    if (playbackCtx && masterGain) {
      const oldGain = masterGain;
      const oldSources = Array.from(activeSources);
      activeSources.clear();
      utteranceLastSource.clear();
      nextStartTime = 0;

      // Fresh GainNode immediately ready for the new epoch
      masterGain = playbackCtx.createGain();
      masterGain.gain.setValueAtTime(1.0, playbackCtx.currentTime);
      masterGain.connect(playbackCtx.destination);

      // Immediate stop + disconnect of all scheduled/active Web Audio nodes
      const now = playbackCtx.currentTime;
      oldGain.gain.cancelScheduledValues(now);
      oldGain.gain.setValueAtTime(0.0001, now);
      for (const src of oldSources) {
        src.onended = null;
        try {
          src.stop(0);
        } catch (_) {}
        try {
          src.disconnect();
        } catch (_) {}
      }
      try {
        oldGain.disconnect();
      } catch (_) {}

      // Skip chime during hands-free voice_barge_in to avoid acoustic echo into live mic
      if (playChimeReason && playChimeReason !== "voice_barge_in") {
        playInterruptChime(playChimeReason);
      }
    }
    return performance.now() - t0;
  }

  function triggerLocalHandsFreeBargeIn(rms) {
    // Immediately stop local playback (0.0 dB speaker bleed in ~0.1 ms) so Gemini's
    // native Server VAD hears clean echo-free speech and owns server epoch/discard_superseded_turn.
    const nowMs = performance.now();
    if (nowMs - lastBargeInAt < BARGE_IN_COOLDOWN_MS) return;
    lastBargeInAt = nowMs;
    vadHitWindow.length = 0;
    speechSilenceAccumMs = 0;
    handsFreeUserSpeaking = true;
    bargeInBlockedEpoch = currentEpoch;

    // 1.5s fail-safe reset if server VAD did not treat it as speech
    clearBargeInBlockTimer();
    bargeInBlockTimer = setTimeout(() => {
      bargeInBlockTimer = null;
      if (bargeInBlockedEpoch !== -1) {
        logEvent(`bargeInBlockedEpoch=${bargeInBlockedEpoch} 1.5s fail-safe reset`);
        bargeInBlockedEpoch = -1;
        clearDuckState(true);
      }
    }, 1500);

    const clearMs = stopLocalAudioPlayback(null);
    const clearRounded = Math.max(0, Math.round(clearMs * 10) / 10);
    metricClearMs.textContent = `${clearRounded} ms`;
    setCompanionActivity("LISTENING", "Hands-free voice detected");
    userCaptionText.textContent = "Listening...";
    logEvent(
      `hands-free speech onset (rms=${rms.toFixed(3)}, floor=${noiseFloorRms.toFixed(3)}) -> local clear=${clearRounded}ms, blocking epoch<=${bargeInBlockedEpoch} (server VAD owns turn)`
    );
  }

  function triggerLocalHandsFreeSpeechEnd() {
    if (!handsFreeUserSpeaking) return;
    handsFreeUserSpeaking = false;
    vadHitWindow.length = 0;
    speechSilenceAccumMs = 0;
    clearDuckState(true);
    flushMicQueue(true);
    if (activeSources.size === 0) {
      setCompanionActivity("SEARCHING", "Checking live context & grounding");
    } else if (currentMode !== "NAVIGATION") {
      setCompanionActivity("SPEAKING", activeNarrationName || "Guide response");
    }
    logEvent(`hands-free speech end -> awaiting grounded response (epoch=${currentEpoch})`);
    sendJson({ type: "control", action: "voice_end" });
  }

  function handleAudioClear(msg) {
    if (msg.epoch < currentEpoch) return;
    const prevUtterance = lastUtteranceId;
    if (msg.epoch > currentEpoch) {
      currentEpoch = msg.epoch;
    }
    if (msg.epoch > bargeInBlockedEpoch) {
      bargeInBlockedEpoch = -1;
      clearBargeInBlockTimer();
    }
    telemetryEpoch.textContent = String(currentEpoch);

    const clearMs = stopLocalAudioPlayback(msg.reason);
    const clearRounded = Math.max(0, Math.round(clearMs * 10) / 10);
    metricClearMs.textContent = `${clearRounded} ms`;

    if (msg.reason === "voice_barge_in" || msg.reason === "ptt") {
      if (msg.reason === "voice_barge_in") {
        handsFreeUserSpeaking = true;
        speechSilenceAccumMs = 0;
        vadHitWindow.length = 0;
        userCaptionText.textContent = "Listening...";
      }
      setCompanionActivity("LISTENING", msg.reason === "ptt" ? "Push-to-Talk active" : "Voice detected");
    } else if (currentMode !== "NAVIGATION") {
      setCompanionActivity("COMPANION", "Audio cleared");
    }

    sendJson({
      type: "playback",
      epoch: msg.epoch,
      utterance_id: prevUtterance || "",
      state: "cleared",
      client_ms: Math.round(clearMs),
    });

    logEvent(`audio_clear epoch=${msg.epoch} reason=${msg.reason} clear=${clearRounded}ms`);
  }

  function maybeReportDrained(epoch, utteranceId) {
    if (!utteranceId || drainedUtterances.has(utteranceId)) return;
    if (!completedUtterances.has(utteranceId)) return;
    // Never fire drained for an utterance that never actually started playing audio
    if (!startedUtterances.has(utteranceId)) return;
    if (epoch < currentEpoch) return;

    const lastSrc = utteranceLastSource.get(utteranceId);
    if (!lastSrc || !activeSources.has(lastSrc)) {
      drainedUtterances.add(utteranceId);
      sendJson({
        type: "playback",
        epoch,
        utterance_id: utteranceId,
        state: "drained",
        client_ms: Math.round(performance.now()),
      });
      if (currentMode !== "NAVIGATION" && !isPttDown) {
        setCompanionActivity(
          "COMPANION",
          handsFreeEnabled ? "Hands-free listening · Ready" : "Ready"
        );
      }
      logEvent(`playback drained epoch=${epoch} utt=${utteranceId}`);
    }
  }

  function schedulePcmChunk(msg) {
    if (msg.epoch < currentEpoch || msg.epoch <= bargeInBlockedEpoch) {
      return; // Strict epoch gate (also blocks old epoch during local barge-in flush)
    }
    if (!playbackCtx || !masterGain) return;
    if (playbackCtx.state === "suspended") {
      playbackCtx.resume().catch(() => {});
    }

    if (msg.epoch > currentEpoch) {
      if (activeSources.size > 0) {
        stopLocalAudioPlayback(null);
      }
      currentEpoch = msg.epoch;
      if (msg.epoch > bargeInBlockedEpoch) {
        bargeInBlockedEpoch = -1;
        clearBargeInBlockTimer();
      }
      telemetryEpoch.textContent = String(currentEpoch);
    }

    const samples = decodePcm16Base64ToFloat32(msg.pcm_b64);
    if (samples.length === 0) return;

    const audioBuffer = playbackCtx.createBuffer(1, samples.length, OUT_SAMPLE_RATE);
    audioBuffer.copyToChannel(samples, 0);

    const source = playbackCtx.createBufferSource();
    source.buffer = audioBuffer;
    source.connect(masterGain);

    const now = playbackCtx.currentTime;
    if (nextStartTime < now + 0.02) {
      nextStartTime = now + PLAYBACK_LEAD_S;
    }
    const startAt = nextStartTime;
    nextStartTime += audioBuffer.duration;

    if (
      navPendingFirstAudio &&
      navTriggeredAt !== null &&
      (currentMode === "NAVIGATION" || activeNarrationKind === "nav")
    ) {
      const navLatencyMs = Math.round(performance.now() - navTriggeredAt);
      metricNavFirstMs.textContent = `${navLatencyMs} ms`;
      navPendingFirstAudio = false;
      navTriggeredAt = null;
      logEvent(`first nav PCM scheduled in ${navLatencyMs} ms`);
    }

    lastUtteranceId = msg.utterance_id;
    telemetryUtterance.textContent = msg.utterance_id;

    activeSources.add(source);
    utteranceLastSource.set(msg.utterance_id, source);

    if (!startedUtterances.has(msg.utterance_id)) {
      startedUtterances.add(msg.utterance_id);
      handsFreeUserSpeaking = false;
      vadHitWindow.length = 0;
      speechSilenceAccumMs = 0;
      firstAudioGraceUntilMs = performance.now() + FIRST_AUDIO_GRACE_MS;
      clearDuckState(true);
      if (currentMode !== "NAVIGATION") {
        setCompanionActivity("SPEAKING", activeNarrationName || "Guide response");
      }
      logEvent(
        `first audio chunk playing epoch=${msg.epoch} utt=${msg.utterance_id} kind=${activeNarrationKind || "audio"}`
      );
      sendJson({
        type: "playback",
        epoch: msg.epoch,
        utterance_id: msg.utterance_id,
        state: "started",
        client_ms: Math.round(performance.now()),
      });
    }

    source.onended = () => {
      activeSources.delete(source);
      try {
        source.disconnect();
      } catch (_) {}
      if (activeSources.size === 0 && isDucked) {
        clearDuckState(true);
      }
      maybeReportDrained(msg.epoch, msg.utterance_id);
    };

    source.start(startAt);
  }

  // =========================================================================
  // Push-to-Talk Microphone Capture (16 kHz Mono Signed 16-bit LE PCM)
  // =========================================================================

  // Stateful continuous linear interpolation to 16 kHz (never drops boundary samples)
  function resampleTo16kContinuous(float32Input, sourceRate) {
    if (!float32Input || float32Input.length === 0) {
      return new Float32Array(0);
    }
    if (sourceRate === IN_SAMPLE_RATE) {
      return float32Input;
    }
    const step = sourceRate / IN_SAMPLE_RATE;
    const inLen = float32Input.length;
    if (resamplePrevSample === null) {
      resamplePrevSample = float32Input[0];
      resamplePos = 0;
    }
    const out = [];
    while (resamplePos < inLen) {
      const idx = Math.floor(resamplePos);
      const frac = resamplePos - idx;
      const s0 = idx < 0 ? resamplePrevSample : float32Input[idx];
      const s1 = idx + 1 < inLen ? float32Input[idx + 1] : float32Input[inLen - 1];
      out.push(s0 + (s1 - s0) * frac);
      resamplePos += step;
    }
    resamplePos -= inLen;
    resamplePrevSample = float32Input[inLen - 1];
    return Float32Array.from(out);
  }

  function float32ToInt16Base64(samples) {
    const buf = new ArrayBuffer(samples.length * 2);
    const view = new DataView(buf);
    for (let i = 0; i < samples.length; i++) {
      const clamped = Math.max(-1, Math.min(1, samples[i]));
      view.setInt16(i * 2, clamped < 0 ? clamped * 0x8000 : clamped * 0x7fff, true);
    }
    const bytes = new Uint8Array(buf);
    let binary = "";
    const chunkSize = 0x8000;
    for (let i = 0; i < bytes.length; i += chunkSize) {
      binary += String.fromCharCode.apply(null, bytes.subarray(i, i + chunkSize));
    }
    return btoa(binary);
  }

  function flushMicQueue(force = false) {
    while (micSampleQueue.length >= MIC_CHUNK_SAMPLES || (force && micSampleQueue.length > 0)) {
      const take = Math.min(micSampleQueue.length, MIC_CHUNK_SAMPLES);
      const slice = micSampleQueue.splice(0, take);
      const pcm_b64 = float32ToInt16Base64(slice);
      sendJson({ type: "mic_audio", pcm_b64 });
      if (!micFirstChunkLogged) {
        micFirstChunkLogged = true;
        logEvent(
          `Mic streaming active: sending 16 kHz PCM chunks (handsFree=${handsFreeEnabled})`
        );
      }
    }
  }

  function computeRms(samples) {
    if (!samples || samples.length === 0) return 0;
    let sumSq = 0;
    for (let i = 0; i < samples.length; i++) {
      sumSq += samples[i] * samples[i];
    }
    return Math.sqrt(sumSq / samples.length);
  }

  function process20msVadFrame(frame320) {
    if (!handsFreeEnabled || isPttDown) {
      vadHitWindow.length = 0;
      speechSilenceAccumMs = 0;
      return;
    }

    const rms = computeRms(frame320);
    const nowMs = performance.now();
    const inGrace = nowMs < firstAudioGraceUntilMs;
    const startThreshold = Math.max(0.032, noiseFloorRms * 3.0);
    const endThreshold = Math.max(0.018, noiseFloorRms * 1.8);

    // Freeze noise floor whenever user is speaking or guide audio is playing
    if (!handsFreeUserSpeaking && activeSources.size === 0 && !inGrace) {
      noiseFloorRms = noiseFloorRms * 0.995 + Math.min(rms, 0.02) * 0.005;
    }

    if (!handsFreeUserSpeaking) {
      const hit = !inGrace && rms >= startThreshold ? 1 : 0;
      vadHitWindow.push(hit);
      if (vadHitWindow.length > VAD_WINDOW_FRAMES) {
        vadHitWindow.shift();
      }
      let hits = 0;
      for (let i = 0; i < vadHitWindow.length; i++) {
        hits += vadHitWindow[i];
      }

      if (hits >= VAD_ONSET_HITS) {
        vadHitWindow.length = 0;
        if (activeSources.size > 0) {
          triggerLocalHandsFreeBargeIn(rms);
        } else {
          clearDuckState(false);
          handsFreeUserSpeaking = true;
          speechSilenceAccumMs = 0;
          setCompanionActivity("LISTENING", "Hearing your question...");
          logEvent(`hands-free speech onset while idle (rms=${rms.toFixed(3)}, floor=${noiseFloorRms.toFixed(3)})`);
        }
      } else if (hits >= VAD_DUCK_HITS && activeSources.size > 0) {
        applyPreOnsetDuck(450);
      }
    } else {
      if (rms < endThreshold) {
        speechSilenceAccumMs += 20;
        if (speechSilenceAccumMs >= SPEECH_END_SILENCE_MS) {
          triggerLocalHandsFreeSpeechEnd();
        }
      } else {
        speechSilenceAccumMs = 0;
      }
    }
  }

  function handleMicSamples(float32Chunk, sourceRate) {
    if (!micFramesFlowing && float32Chunk && float32Chunk.length > 0) {
      micFramesFlowing = true;
      updateMicStatusUI();
      logEvent(`Mic capture frames flowing (${sourceRate} Hz -> ${IN_SAMPLE_RATE} Hz)`);
    }
    if (!wsConnected || !sessionStarted) return;
    if (!handsFreeEnabled && !isPttDown) return;

    const resampled = resampleTo16kContinuous(float32Chunk, sourceRate);
    for (let i = 0; i < resampled.length; i++) {
      const s = resampled[i];
      micSampleQueue.push(s);
      vadFrameBuf.push(s);
    }
    if (micSampleQueue.length >= MIC_CHUNK_SAMPLES) {
      flushMicQueue(false);
    }
    while (vadFrameBuf.length >= VAD_FRAME_SAMPLES) {
      const frame = vadFrameBuf.splice(0, VAD_FRAME_SAMPLES);
      process20msVadFrame(frame);
    }
  }

  function teardownMicrophone() {
    micFramesFlowing = false;
    resamplePos = 0;
    resamplePrevSample = null;
    vadFrameBuf.length = 0;
    vadHitWindow.length = 0;
    if (micNode) {
      try {
        micNode.disconnect();
      } catch (_) {}
      micNode = null;
    }
    if (micCtx) {
      try {
        micCtx.close();
      } catch (_) {}
      micCtx = null;
    }
    if (micStream) {
      for (const track of micStream.getTracks()) {
        try {
          track.stop();
        } catch (_) {}
      }
      micStream = null;
    }
  }

  async function initMicrophoneUpfront() {
    if (micStream && micCtx && micNode) {
      const tracksAlive = micStream.getAudioTracks().some((t) => t.readyState === "live");
      if (tracksAlive) {
        if (micCtx.state === "suspended") {
          await micCtx.resume();
        }
        return true;
      }
      teardownMicrophone();
    }
    try {
      micStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
          channelCount: 1,
        },
      });

      const AudioCtx = window.AudioContext || window.webkitAudioContext;
      micCtx = new AudioCtx();
      if (micCtx.state === "suspended") {
        await micCtx.resume();
      }
      resamplePos = 0;
      resamplePrevSample = null;
      const source = micCtx.createMediaStreamSource(micStream);

      if (micCtx.audioWorklet) {
        const workletCode = `
          class PttCaptureProcessor extends AudioWorkletProcessor {
            process(inputs) {
              const input = inputs[0];
              if (input && input[0] && input[0].length > 0) {
                this.port.postMessage(new Float32Array(input[0]));
              }
              return true;
            }
          }
          registerProcessor("ptt-capture-processor", PttCaptureProcessor);
        `;
        const blob = new Blob([workletCode], { type: "application/javascript" });
        const url = URL.createObjectURL(blob);
        try {
          await micCtx.audioWorklet.addModule(url);
          const workletNode = new AudioWorkletNode(micCtx, "ptt-capture-processor");
          workletNode.port.onmessage = (event) => {
            handleMicSamples(event.data, micCtx.sampleRate);
          };
          const silentGain = micCtx.createGain();
          silentGain.gain.value = 0;
          source.connect(workletNode);
          workletNode.connect(silentGain);
          silentGain.connect(micCtx.destination);
          micNode = workletNode;
        } finally {
          URL.revokeObjectURL(url);
        }
      } else {
        const processor = micCtx.createScriptProcessor(2048, 1, 1);
        processor.onaudioprocess = (e) => {
          handleMicSamples(e.inputBuffer.getChannelData(0), micCtx.sampleRate);
        };
        const silentGain = micCtx.createGain();
        silentGain.gain.value = 0;
        source.connect(processor);
        processor.connect(silentGain);
        silentGain.connect(micCtx.destination);
        micNode = processor;
      }

      updateMicStatusUI();
      logEvent(`Microphone initialized (${micCtx.sampleRate} Hz -> ${IN_SAMPLE_RATE} Hz, awaiting frames)`);
      return true;
    } catch (err) {
      teardownMicrophone();
      micStatus.textContent = "Mic: Permission denied / error";
      micStatus.className = "mic-status";
      logEvent(`Mic error: ${err.message || err}`);
      return false;
    }
  }

  // =========================================================================
  // WebSocket Wire Handler
  // =========================================================================

  function connectWebSocketAndPlay() {
    if (ws && ws.readyState === WebSocket.OPEN) {
      if (!sessionStarted) {
        sendJson({ type: "start", route: "chinatown" });
      } else if (currentSimState !== "playing") {
        sendJson({ type: "control", action: "play" });
      }
      return;
    }
    if (ws && ws.readyState === WebSocket.CONNECTING) {
      return;
    }

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/ws`;
    setConnectionStatus("CONNECTING");
    logEvent(`Connecting to ${wsUrl}`);

    ws = new WebSocket(wsUrl);

    ws.onopen = () => {
      wsConnected = true;
      currentEpoch = 0;
      bargeInBlockedEpoch = -1;
      clearBargeInBlockTimer();
      startedUtterances.clear();
      completedUtterances.clear();
      drainedUtterances.clear();
      telemetryEpoch.textContent = "0";
      setConnectionStatus("CONNECTED", "pill-connected");
      btnNav.disabled = false;
      btnPtt.disabled = false;
      btnReset.disabled = false;
      btnPause.disabled = false;
      logEvent("WebSocket open -> sending start");
      sendJson({ type: "start", route: "chinatown" });
    };

    ws.onmessage = (evt) => {
      let msg;
      try {
        msg = JSON.parse(evt.data);
      } catch (err) {
        logEvent(`Failed to parse WS JSON: ${err}`);
        return;
      }
      handleServerMessage(msg);
    };

    ws.onerror = () => {
      setConnectionStatus("WS ERROR", "pill-error");
      logEvent("WebSocket error");
    };

    ws.onclose = () => {
      stopLocalAudioPlayback(null);
      clearBargeInBlockTimer();
      wsConnected = false;
      sessionStarted = false;
      isPttDown = false;
      handsFreeUserSpeaking = false;
      vadHitWindow.length = 0;
      vadFrameBuf.length = 0;
      micSampleQueue.length = 0;
      currentEpoch = 0;
      bargeInBlockedEpoch = -1;
      startedUtterances.clear();
      completedUtterances.clear();
      drainedUtterances.clear();
      telemetryEpoch.textContent = "0";
      btnPtt.classList.remove("ptt-active");
      setConnectionStatus("DISCONNECTED");
      btnNav.disabled = true;
      btnPtt.disabled = true;
      btnReset.disabled = true;
      btnPause.disabled = true;
      updateMicStatusUI();
      logEvent("WebSocket closed -> flushed playback & reset epoch=0");
    };
  }

  function handleServerMessage(msg) {
    switch (msg.type) {
      case "session_ready":
        sessionStarted = true;
        bargeInBlockedEpoch = -1;
        micFirstChunkLogged = false;
        if (micCtx && micCtx.state === "suspended") {
          micCtx.resume().catch(() => {});
        }
        if (msg.config && msg.config.total_steps) {
          totalSteps = msg.config.total_steps;
        }
        modelPill.textContent = `model: ${msg.model || "--"}`;
        telemetryRun.textContent = msg.run_id || "--";
        updateMicStatusUI();
        logEvent(`session_ready model=${msg.model} run=${msg.run_id} route=${msg.route}`);
        break;

      case "position":
        updateStepUI(msg.step, currentSimState);
        updateMapPosition(msg);
        break;

      case "places_result":
        placesMeta.textContent =
          msg.query_id === "wedge_refresh" || msg.query_id === "pref_refresh"
            ? `Wedge refresh · ${msg.candidates.length} POIs`
            : `Places ${msg.status} · ${msg.latency_ms} ms · ${msg.candidates.length} POIs`;
        updateMapCandidates(msg.candidates);
        if (msg.query_id !== "wedge_refresh") {
          logEvent(
            `places_result id=${msg.query_id} status=${msg.status} latency=${msg.latency_ms}ms count=${msg.candidates.length}`
          );
        }
        break;

      case "mode":
        if (msg.epoch >= currentEpoch) {
          currentEpoch = msg.epoch;
          telemetryEpoch.textContent = String(currentEpoch);
          setModeUI(msg.mode, msg.reason);
        }
        logEvent(`mode=${msg.mode} reason=${msg.reason} epoch=${msg.epoch}`);
        break;

      case "narration_start":
        if (msg.epoch < currentEpoch) return;
        currentEpoch = msg.epoch;
        activeNarrationKind = msg.kind || "";
        activeNarrationName = msg.name || "";
        activePoiId = msg.poi_id || null;
        lastUtteranceId = msg.utterance_id;
        telemetryEpoch.textContent = String(currentEpoch);
        telemetryUtterance.textContent = msg.utterance_id;
        narrationLabel.textContent = `${(msg.kind || "").toUpperCase()} · ${msg.name || ""}`;
        if (msg.kind === "qa") {
          setCompanionActivity("SEARCHING", "Checking live context & grounding");
        } else if (msg.kind !== "nav" && currentMode !== "NAVIGATION") {
          setCompanionActivity("SPEAKING", msg.name || "Nearby landmark");
        }
        if (msg.kind !== "qa") {
          modelCaptionText.textContent = "...";
        }
        if (latestCandidates.length > 0) {
          updateMapCandidates(latestCandidates);
        }
        logEvent(`narration_start kind=${msg.kind} epoch=${msg.epoch} utt=${msg.utterance_id}`);
        break;

      case "audio_clear":
        handleAudioClear(msg);
        break;

      case "audio":
        schedulePcmChunk(msg);
        break;

      case "transcript":
        if (msg.epoch < currentEpoch) {
          return; // Strict epoch gate
        }
        if (msg.role === "user") {
          userCaptionText.textContent = msg.text || "";
          if (currentMode !== "NAVIGATION" && activeSources.size === 0) {
            setCompanionActivity(
              msg.final ? "SEARCHING" : "LISTENING",
              msg.final ? "Researching answer..." : "Hearing your question..."
            );
          }
        } else {
          modelCaptionText.textContent = msg.text || "";
        }
        break;

      case "turn_complete":
        if (msg.epoch < currentEpoch) return;
        completedUtterances.add(msg.utterance_id);
        logEvent(`turn_complete epoch=${msg.epoch} utt=${msg.utterance_id} audio=${msg.audio_ms}ms`);
        maybeReportDrained(msg.epoch, msg.utterance_id);
        break;

      case "preference_updated":
        updatePreferenceUI(msg.preference, msg.trigger_text);
        logEvent(`preference_updated: ${msg.preference?.summary || "reset"}`);
        break;

      case "sim_state":
        updateStepUI(msg.step, msg.state);
        if (msg.state === "idle") {
          sessionStarted = false;
        }
        logEvent(`sim_state=${msg.state} route=${msg.route} step=${msg.step}`);
        break;

      case "error":
        logEvent(`ERROR [${msg.code}] fatal=${msg.fatal}: ${msg.message}`);
        if (msg.fatal) {
          setConnectionStatus("ERROR", "pill-error");
        }
        break;

      default:
        logEvent(`event=${msg.type}`);
        break;
    }
  }

  // =========================================================================
  // UI Control Wiring
  // =========================================================================

  btnPlay.addEventListener("click", async () => {
    await ensurePlaybackContext();
    await initMicrophoneUpfront();
    if (micCtx && micCtx.state === "suspended") {
      await micCtx.resume();
    }
    connectWebSocketAndPlay();
  });

  btnPause.addEventListener("click", () => {
    sendJson({ type: "control", action: "pause" });
    logEvent("Clicked Pause");
  });

  btnNav.addEventListener("click", async () => {
    await ensurePlaybackContext();
    navTriggeredAt = performance.now();
    navPendingFirstAudio = true;
    metricNavFirstMs.textContent = "...";
    sendJson({ type: "control", action: "force_nav" });
    logEvent("Clicked Trigger Nav Interrupt -> sent force_nav");
  });

  btnReset.addEventListener("click", () => {
    navTriggeredAt = null;
    navPendingFirstAudio = false;
    activePoiId = null;
    walkedTrailCoords = [];
    latestFix = null;
    latestCandidates = [];
    sessionStarted = false;
    handsFreeUserSpeaking = false;
    vadHitWindow.length = 0;
    vadFrameBuf.length = 0;
    speechSilenceAccumMs = 0;
    bargeInBlockedEpoch = -1;
    clearBargeInBlockTimer();
    stopLocalAudioPlayback(null);
    metricClearMs.textContent = "-- ms";
    metricNavFirstMs.textContent = "-- ms";
    gpsReadout.textContent = "Heading --° · -- m/s";
    if (contextLocation) {
      contextLocation.textContent = "Pagoda Street · Chinatown, Singapore";
    }
    userCaptionText.textContent = "Just speak naturally anytime (or hold PTT) to ask questions or steer your guide.";
    modelCaptionText.textContent = 'Reset complete. Click "Play Walk" to start again.';
    narrationLabel.textContent = "Reset";
    setCompanionActivity("COMPANION", "Chinatown, Singapore · Reset");
    updateStepUI(0, "idle");
    updateMapCandidates([]);
    if (gMapsReady) {
      if (gWalkedTrailLine) gWalkedTrailLine.setPath([]);
      if (gWedgePolygon) gWedgePolygon.setPath([]);
    } else {
      renderFallbackMap();
    }
    sendJson({ type: "control", action: "reset" });
    logEvent("Clicked Reset");
  });

  btnHandsFree.addEventListener("click", async () => {
    handsFreeEnabled = !handsFreeEnabled;
    if (handsFreeEnabled) {
      btnHandsFree.classList.add("handsfree-on");
      btnHandsFree.querySelector(".btn-title").textContent = "Hands-Free Voice: ON";
      btnHandsFree.querySelector(".btn-sub").textContent = "Speak naturally anytime to barge in & ask Q&A";
      await initMicrophoneUpfront();
      if (micCtx && micCtx.state === "suspended") {
        await micCtx.resume();
      }
    } else {
      btnHandsFree.classList.remove("handsfree-on");
      btnHandsFree.querySelector(".btn-title").textContent = "Hands-Free Voice: OFF";
      btnHandsFree.querySelector(".btn-sub").textContent = "Using Hold to Talk (PTT) fallback";
      micSampleQueue = [];
    }
    updateMicStatusUI();
    logEvent(`Hands-Free Voice toggled: ${handsFreeEnabled ? "ON" : "OFF"}`);
  });

  function fallbackCopyText(text) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.position = "fixed";
    ta.style.top = "-9999px";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
    } catch (_) {}
    document.body.removeChild(ta);
  }

  function flashCopiedState() {
    if (!btnCopyLog || !btnCopyLogLabel) return;
    btnCopyLog.classList.add("copied");
    btnCopyLogLabel.textContent = "Copied ✓";
    if (copyResetTimer) clearTimeout(copyResetTimer);
    copyResetTimer = setTimeout(() => {
      btnCopyLog.classList.remove("copied");
      btnCopyLogLabel.textContent = "Copy";
      copyResetTimer = null;
    }, 1500);
  }

  if (btnCopyLog) {
    btnCopyLog.addEventListener("click", () => {
      const snapshot = logLines.join("\n");
      if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        navigator.clipboard.writeText(snapshot).then(
          () => flashCopiedState(),
          () => {
            fallbackCopyText(snapshot);
            flashCopiedState();
          }
        );
      } else {
        fallbackCopyText(snapshot);
        flashCopiedState();
      }
    });
  }

  btnClearLog.addEventListener("click", () => {
    logLines.length = 0;
    eventLog.textContent = "";
  });

  async function beginPtt(evt) {
    if (btnPtt.disabled || isPttDown) return;
    if (evt) evt.preventDefault();
    await ensurePlaybackContext();
    if (!micStream) {
      const ok = await initMicrophoneUpfront();
      if (!ok) return;
    }
    if (micCtx && micCtx.state === "suspended") {
      await micCtx.resume();
    }
    isPttDown = true;
    micSampleQueue = [];
    btnPtt.classList.add("ptt-active");
    updateMicStatusUI();
    setCompanionActivity("LISTENING", "Push-to-Talk active");
    userCaptionText.textContent = "Listening...";
    sendJson({ type: "ptt", state: "down" });
    logEvent("PTT down -> streaming 16 kHz PCM");
  }

  function endPtt(evt) {
    if (!isPttDown) return;
    if (evt) evt.preventDefault();
    flushMicQueue(true);
    isPttDown = false;
    btnPtt.classList.remove("ptt-active");
    updateMicStatusUI();
    setCompanionActivity("SEARCHING", "Checking live context & grounding");
    sendJson({ type: "ptt", state: "up" });
    logEvent("PTT up -> awaiting Gemini response");
  }

  btnPtt.addEventListener("pointerdown", (e) => {
    try {
      btnPtt.setPointerCapture(e.pointerId);
    } catch (_) {}
    beginPtt(e);
  });
  btnPtt.addEventListener("pointerup", endPtt);
  btnPtt.addEventListener("pointercancel", endPtt);
  btnPtt.addEventListener("lostpointercapture", endPtt);
  btnPtt.addEventListener("contextmenu", (e) => e.preventDefault());

  window.addEventListener("resize", () => renderFallbackMap());

  // Initialize public config + Google Maps on page load
  bootstrapConfigAndMap();
})();
