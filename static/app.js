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
  const mapSubtitle = document.getElementById("mapSubtitle");
  const simStateLabel = document.getElementById("simStateLabel");
  const stepDetailLabel = document.getElementById("stepDetailLabel");
  const stepProgressBar = document.getElementById("stepProgressBar");

  const googleMapEl = document.getElementById("googleMap");
  const mapFallbackCanvas = document.getElementById("mapFallback");
  const mapStatusBadge = document.getElementById("mapStatusBadge");
  const placesMeta = document.getElementById("placesMeta");
  const candidatesList = document.getElementById("candidatesList");

  const btnSourceLiveGps = document.getElementById("btnSourceLiveGps");
  const btnSourceSimulator = document.getElementById("btnSourceSimulator");
  const btnMobileView = document.getElementById("btnMobileView");
  const btnPocketMode = document.getElementById("btnPocketMode");
  const btnPlay = document.getElementById("btnPlay");
  const btnPlaySub = document.getElementById("btnPlaySub");
  const btnPause = document.getElementById("btnPause");
  const btnNav = document.getElementById("btnNav");
  const btnReset = document.getElementById("btnReset");
  const btnHandsFree = document.getElementById("btnHandsFree");
  const btnPtt = document.getElementById("btnPtt");
  const btnPastSessions = document.getElementById("btnPastSessions");
  const btnCopyLog = document.getElementById("btnCopyLog");
  const btnCopyLogLabel = document.getElementById("btnCopyLogLabel");
  const btnClearLog = document.getElementById("btnClearLog");

  // Mobile Walk View & Dim Overlay DOM Elements
  const mobileWalkView = document.getElementById("mobileWalkView");
  const mobileGpsBadge = document.getElementById("mobileGpsBadge");
  const mobileStatusPill = document.getElementById("mobileStatusPill");
  const mobileStatusLabel = document.getElementById("mobileStatusLabel");
  const mobileWakePill = document.getElementById("mobileWakePill");
  const mobileLocationLabel = document.getElementById("mobileLocationLabel");
  const mobilePermissionBanner = document.getElementById("mobilePermissionBanner");
  const mobilePermissionTitle = document.getElementById("mobilePermissionTitle");
  const mobilePermissionCopy = document.getElementById("mobilePermissionCopy");
  const btnMobileStartStop = document.getElementById("btnMobileStartStop");
  const mobileStartStopTitle = document.getElementById("mobileStartStopTitle");
  const mobileStartStopSub = document.getElementById("mobileStartStopSub");
  const mobileCaptionSpeaker = document.getElementById("mobileCaptionSpeaker");
  const mobileCaptionText = document.getElementById("mobileCaptionText");
  const btnMobileDimScreen = document.getElementById("btnMobileDimScreen");
  const btnMobileOpenDashboard = document.getElementById("btnMobileOpenDashboard");
  const mobileDimOverlay = document.getElementById("mobileDimOverlay");
  const mobileDimStatusText = document.getElementById("mobileDimStatusText");

  // Pocket Mode DOM Elements
  const pocketOverlay = document.getElementById("pocketOverlay");
  const pocketStatusPill = document.getElementById("pocketStatusPill");
  const pocketStatusLabel = document.getElementById("pocketStatusLabel");
  const pocketWakeStatus = document.getElementById("pocketWakeStatus");
  const pocketGpsLine = document.getElementById("pocketGpsLine");
  const pocketCaptionSpeaker = document.getElementById("pocketCaptionSpeaker");
  const pocketCaptionText = document.getElementById("pocketCaptionText");
  const btnPocketPauseMute = document.getElementById("btnPocketPauseMute");
  const pocketPauseMuteTitle = document.getElementById("pocketPauseMuteTitle");
  const pocketPauseMuteSub = document.getElementById("pocketPauseMuteSub");
  const btnExitPocketMode = document.getElementById("btnExitPocketMode");

  // Past Sessions Modal DOM Elements
  const sessionsModal = document.getElementById("sessionsModal");
  const btnRefreshSessions = document.getElementById("btnRefreshSessions");
  const btnCloseSessions = document.getElementById("btnCloseSessions");
  const sessionsList = document.getElementById("sessionsList");
  const sessionDetailTitle = document.getElementById("sessionDetailTitle");
  const btnDownloadSessionJson = document.getElementById("btnDownloadSessionJson");
  const btnDownloadSessionJsonLabel = document.getElementById("btnDownloadSessionJsonLabel");
  const btnCopySessionLog = document.getElementById("btnCopySessionLog");
  const btnCopySessionLogLabel = document.getElementById("btnCopySessionLogLabel");
  const sessionLogContent = document.getElementById("sessionLogContent");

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
  let activeSessionId = null;
  let selectedSource = "live_gps"; // "live_gps" | "simulator"
  let currentSimState = "idle";
  let totalSteps = 24;

  // WebSocket Heartbeat & Auto-Reconnect State
  const WS_HEARTBEAT_INTERVAL_MS = 10000;
  const WS_STALE_TIMEOUT_MS = 25000;
  const WS_RECONNECT_DELAYS_MS = [1000, 2000, 4000, 8000, 12000];
  let userInitiatedStop = false;
  let wsHeartbeatTimer = null;
  let lastWsMessageAt = 0;
  let wsReconnectTimer = null;
  let wsReconnectAttempts = 0;
  let isReconnecting = false;

  // Live GPS & Compass Fusion State
  let gpsWatchId = null;
  let gpsHasInitialLock = false;
  let gpsMapCenteredOnce = false;
  let lastGpsSentAtMs = 0;
  let lastGpsAnchor = null;
  let lastKnownHeadingDeg = 0;
  let lastCompassHeadingDeg = null;
  let lastGpsAccuracyM = null;
  let liveWalkDistanceM = 0;
  let lastLiveFixLatLon = null;
  let pendingInitialGpsFix = null;
  let compassHandler = null;
  let compassEventName = null;

  // Pocket Mode, Mobile Walk View & Screen Wake Lock State
  let mobileViewActive = false;
  let mobileDimActive = false;
  let mobileWalkStarting = false;
  let pocketModeActive = false;
  let wakeLockSentinel = null;
  let micPermissionError = null;
  let gpsPermissionError = null;

  // Client Telemetry Auto-Sync State
  const pendingTelemetryBatch = [];
  const TELEMETRY_FLUSH_INTERVAL_MS = 5000;
  const TELEMETRY_BATCH_THRESHOLD = 20;
  const MAX_TELEMETRY_QUEUE = 500;
  let telemetryFlushTimer = null;

  // Past Sessions Viewer State
  let selectedPastSessionId = null;
  let selectedPastSessionLogText = "";
  let copySessionLogResetTimer = null;
  let downloadJsonResetTimer = null;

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

  function flushTelemetryOverWs() {
    if (!wsConnected || !ws || ws.readyState !== WebSocket.OPEN) return;
    if (pendingTelemetryBatch.length === 0) return;
    const entries = pendingTelemetryBatch.splice(0, pendingTelemetryBatch.length);
    sendJson({ type: "telemetry", entries });
  }

  function startTelemetryFlushTimer() {
    if (telemetryFlushTimer) return;
    telemetryFlushTimer = setInterval(() => {
      flushTelemetryOverWs();
    }, TELEMETRY_FLUSH_INTERVAL_MS);
  }

  function stopTelemetryFlushTimer() {
    if (telemetryFlushTimer) {
      clearInterval(telemetryFlushTimer);
      telemetryFlushTimer = null;
    }
  }

  function flushTelemetryViaBeacon() {
    if (!activeSessionId || pendingTelemetryBatch.length === 0) return;
    const entries = pendingTelemetryBatch.splice(0, pendingTelemetryBatch.length);
    const payload = JSON.stringify({ session_id: activeSessionId, entries });
    if (navigator.sendBeacon) {
      try {
        navigator.sendBeacon(
          "/api/telemetry",
          new Blob([payload], { type: "application/json" })
        );
      } catch (_) {}
    }
  }

  function logEvent(message, meta = null) {
    const now = new Date();
    const ts =
      now.toTimeString().slice(0, 8) + "." + String(now.getMilliseconds()).padStart(3, "0");
    logLines.push(`[${ts}] ${message}`);
    if (logLines.length > MAX_LOG_LINES) {
      logLines.splice(0, logLines.length - MAX_LOG_LINES);
    }
    eventLog.textContent = logLines.join("\n") + "\n";
    eventLog.scrollTop = eventLog.scrollHeight;

    const entry = {
      ts_ms: now.getTime(),
      source: "client",
      event: (meta && meta.event) || "log",
      epoch: currentEpoch,
      utterance_id: lastUtteranceId || null,
      message: String(message),
      data: meta && meta.data && typeof meta.data === "object" ? meta.data : {},
    };
    pendingTelemetryBatch.push(entry);
    if (pendingTelemetryBatch.length > MAX_TELEMETRY_QUEUE) {
      pendingTelemetryBatch.splice(0, pendingTelemetryBatch.length - MAX_TELEMETRY_QUEUE);
    }
    if (wsConnected && pendingTelemetryBatch.length >= TELEMETRY_BATCH_THRESHOLD) {
      flushTelemetryOverWs();
    }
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

  function isPermissionDeniedError(err) {
    if (!err) return false;
    if (err.code === 1) return true;
    const name = String(err.name || "");
    const msg = String(err.message || err || "");
    return (
      name === "NotAllowedError" ||
      name === "PermissionDeniedError" ||
      /not allowed|denied|permission/i.test(msg)
    );
  }

  function updateMobilePermissionBanner() {
    if (!mobilePermissionBanner || !mobilePermissionTitle || !mobilePermissionCopy) return;
    if (!micPermissionError && !gpsPermissionError) {
      mobilePermissionBanner.hidden = true;
      mobilePermissionCopy.textContent = "";
      return;
    }
    mobilePermissionBanner.hidden = false;
    if (micPermissionError && gpsPermissionError) {
      mobilePermissionTitle.textContent = "Location & Microphone Blocked";
      mobilePermissionCopy.textContent =
        "Location & Microphone blocked by browser — open directly in Safari (not an in-app browser) and set Location & Microphone to Allow in Site Settings.";
    } else if (gpsPermissionError) {
      mobilePermissionTitle.textContent = "Location Blocked";
      mobilePermissionCopy.textContent =
        "Location blocked by browser — open directly in Safari (not an in-app browser) and set Location to Allow in Site Settings.";
    } else {
      mobilePermissionTitle.textContent = "Microphone Blocked";
      mobilePermissionCopy.textContent =
        "Microphone blocked by browser — open directly in Safari (not an in-app browser) and set Microphone to Allow in Site Settings.";
    }
  }

  function clearPermissionErrors() {
    micPermissionError = null;
    gpsPermissionError = null;
    updateMobilePermissionBanner();
  }

  function isWalkActive() {
    return Boolean(
      mobileWalkStarting ||
        isReconnecting ||
        sessionStarted ||
        (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING))
    );
  }

  function syncPocketCaption(speaker, text) {
    const label = speaker === "user" ? "YOU" : "GUIDE";
    const isUser = speaker === "user";
    if (pocketCaptionText && pocketCaptionSpeaker) {
      pocketCaptionSpeaker.textContent = label;
      pocketCaptionSpeaker.classList.toggle("speaker-user", isUser);
      pocketCaptionText.textContent = text || "";
    }
    if (mobileCaptionText && mobileCaptionSpeaker) {
      mobileCaptionSpeaker.textContent = label;
      mobileCaptionSpeaker.classList.toggle("speaker-user", isUser);
      mobileCaptionText.textContent = text || "";
    }
  }

  function syncPocketModeUI() {
    const walkActive = isWalkActive();
    let statusClass = "status-companion";
    let statusLabel = walkActive ? (companionActivity || "COMPANION") : "READY";
    if (isReconnecting) {
      statusClass = "status-searching";
      statusLabel = "RECONNECTING";
    } else if (currentMode === "NAVIGATION") {
      statusClass = "status-navigation";
      statusLabel = "NAVIGATION";
    } else if (walkActive) {
      if (statusLabel === "LISTENING") statusClass = "status-listening";
      else if (statusLabel === "SEARCHING") statusClass = "status-searching";
      else if (statusLabel === "SPEAKING") statusClass = "status-speaking";
      else statusClass = "status-companion";
    }

    if (pocketStatusPill && pocketStatusLabel) {
      pocketStatusPill.classList.remove(
        "status-companion",
        "status-listening",
        "status-searching",
        "status-speaking",
        "status-navigation"
      );
      pocketStatusPill.classList.add(statusClass);
      pocketStatusLabel.textContent =
        currentMode === "NAVIGATION" ? "NAVIGATION" : (companionActivity || "COMPANION");
    }
    if (mobileStatusPill && mobileStatusLabel) {
      mobileStatusPill.classList.remove(
        "status-companion",
        "status-listening",
        "status-searching",
        "status-speaking",
        "status-navigation"
      );
      mobileStatusPill.classList.add(statusClass);
      mobileStatusLabel.textContent = statusLabel;
    }

    const locText = contextLocation ? contextLocation.textContent : "";
    const gpsText = gpsReadout ? gpsReadout.textContent : "";
    if (pocketGpsLine) {
      pocketGpsLine.textContent = locText && gpsText ? `${locText} · ${gpsText}` : (locText || gpsText || "Live GPS");
    }
    if (mobileLocationLabel) {
      mobileLocationLabel.textContent = locText || "Live GPS · Ready to walk anywhere";
    }

    let gpsBadgeText = "GPS Ready";
    if (selectedSource === "simulator") {
      gpsBadgeText = "Simulator";
    } else if (gpsPermissionError) {
      gpsBadgeText = "GPS Blocked";
    } else if (lastGpsAccuracyM != null) {
      gpsBadgeText = `GPS ±${Math.round(lastGpsAccuracyM)}m`;
    } else if (gpsWatchId !== null || mobileWalkStarting) {
      gpsBadgeText = "GPS Acquiring...";
    }
    if (mobileGpsBadge) {
      mobileGpsBadge.textContent = gpsBadgeText;
      mobileGpsBadge.classList.toggle("gps-blocked", Boolean(gpsPermissionError && selectedSource === "live_gps"));
    }

    if (btnMobileStartStop && mobileStartStopTitle && mobileStartStopSub) {
      btnMobileStartStop.classList.toggle("state-active", walkActive);
      btnMobileStartStop.classList.toggle("state-idle", !walkActive);
      if (walkActive) {
        mobileStartStopTitle.textContent = "STOP WALK";
        mobileStartStopSub.textContent = isReconnecting
          ? `Reconnecting (${wsReconnectAttempts}/${WS_RECONNECT_DELAYS_MS.length})...`
          : mobileWalkStarting
            ? "Acquiring mic, GPS & guide..."
            : "End walk & save telemetry";
      } else {
        mobileStartStopTitle.textContent = "START WALK";
        mobileStartStopSub.textContent = "Live GPS · Hands-Free Voice";
      }
    }

    if (mobileDimStatusText) {
      mobileDimStatusText.textContent = walkActive
        ? `${statusLabel} · ${gpsBadgeText}`
        : `IDLE · ${gpsBadgeText}`;
    }

    if (btnPocketPauseMute && pocketPauseMuteTitle && pocketPauseMuteSub) {
      const isPausedOrMuted = currentSimState === "paused" || !handsFreeEnabled;
      btnPocketPauseMute.classList.toggle("pocket-muted", isPausedOrMuted);
      if (isPausedOrMuted) {
        pocketPauseMuteTitle.textContent = "Resume / Unmute Mic";
        pocketPauseMuteSub.textContent = "Restart walk & live hands-free mic";
      } else {
        pocketPauseMuteTitle.textContent = "Pause / Mute Mic";
        pocketPauseMuteSub.textContent = "Hold walk & mute hands-free mic";
      }
    }
  }

  function renderHeaderState() {
    modeBanner.classList.remove(...BANNER_CLASSES, "mode-storytelling");
    if (currentMode === "NAVIGATION") {
      modeBanner.classList.add("mode-navigation");
      modeLabel.textContent = "NAVIGATION";
      modeReason.textContent = companionDetail || "Manual navigation alert";
      syncPocketModeUI();
      return;
    }

    const activity = companionActivity || "COMPANION";
    modeLabel.textContent = activity;
    const defaultArea = selectedSource === "live_gps" ? "Live GPS" : "Chinatown, Singapore";
    modeReason.textContent = companionDetail || defaultArea;

    if (activity === "LISTENING") {
      modeBanner.classList.add("mode-listening");
    } else if (activity === "SEARCHING") {
      modeBanner.classList.add("mode-searching");
    } else if (activity === "SPEAKING") {
      modeBanner.classList.add("mode-speaking");
    } else {
      modeBanner.classList.add("mode-companion");
    }
    syncPocketModeUI();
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
      const areaLabel = selectedSource === "live_gps" ? "Live GPS" : "Chinatown, Singapore";
      companionDetail =
        wsConnected && sessionStarted && handsFreeEnabled
          ? `${areaLabel} · Hands-free listening`
          : `${areaLabel} · Ready`;
    }
    renderHeaderState();
    updateWedgeStyle();
    renderFallbackMap();
  }

  function updateStepUI(step, state) {
    const safeStep = Math.max(0, Number(step) || 0);
    if (state) {
      currentSimState = state;
      simStateLabel.textContent = `State: ${state}`;
      btnPause.disabled = !wsConnected || state !== "playing";
    }
    if (selectedSource === "live_gps") {
      const distLabel = `${Math.round(liveWalkDistanceM)} m`;
      const accLabel = lastGpsAccuracyM != null ? `±${Math.round(lastGpsAccuracyM)}m` : "acquiring";
      stepPill.textContent = gpsPermissionError
        ? "GPS BLOCKED"
        : gpsHasInitialLock
          ? `LIVE · ${distLabel}`
          : "LIVE GPS";
      stepProgressBar.style.width = gpsHasInitialLock ? "100%" : "0%";
      stepDetailLabel.textContent = gpsPermissionError
        ? "Live GPS · Location permission blocked"
        : gpsHasInitialLock
          ? `Live GPS · ${distLabel} walked · ${accLabel}`
          : "Live GPS · Waiting for device GPS lock";
      syncPocketModeUI();
      return;
    }
    const pct = totalSteps > 0 ? Math.min(100, Math.round((safeStep / totalSteps) * 100)) : 0;
    stepPill.textContent = `Step ${safeStep} / ${totalSteps}`;
    stepProgressBar.style.width = `${pct}%`;
    stepDetailLabel.textContent = `Step ${safeStep} / ${totalSteps} · Pagoda St -> Maxwell Food Centre`;
    syncPocketModeUI();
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
      map: selectedSource === "simulator" ? gMap : null,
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
    mapStatusBadge.textContent =
      selectedSource === "live_gps"
        ? "Google Maps Live · Worldwide GPS"
        : "Google Maps Live · Chinatown";
    logEvent("Google Maps JS initialized");

    if (latestFix) updateMapPosition(latestFix);
    if (latestCandidates.length > 0) updateMapCandidates(latestCandidates);
  }

  function syncRoutePreviewVisibility() {
    if (gRoutePreviewLine) {
      gRoutePreviewLine.setMap(selectedSource === "simulator" && gMapsReady ? gMap : null);
    }
    if (gMapsReady) {
      mapStatusBadge.textContent =
        selectedSource === "live_gps"
          ? "Google Maps Live · Worldwide GPS"
          : "Google Maps Live · Chinatown";
    } else if (mapStatusBadge) {
      mapStatusBadge.textContent =
        selectedSource === "live_gps"
          ? "Vector Radar · Live GPS"
          : "Vector Radar Fallback · Chinatown";
    }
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
    if (selectedSource === "live_gps") {
      const accStr = lastGpsAccuracyM != null ? `±${Math.round(lastGpsAccuracyM)}m` : "live";
      gpsReadout.textContent = `GPS ${accStr} · Heading ${Math.round(fix.heading_deg)}° · ${Number(fix.speed_mps).toFixed(1)} m/s`;
      if (contextLocation) {
        const distLabel = `${Math.round(liveWalkDistanceM)} m`;
        contextLocation.textContent = `Live GPS · ${fix.lat.toFixed(5)}, ${fix.lon.toFixed(5)} · ${distLabel}`;
      }
    } else {
      gpsReadout.textContent = `Heading ${Math.round(fix.heading_deg)}° · ${Number(fix.speed_mps).toFixed(1)} m/s`;
      if (contextLocation) {
        const segName = SEGMENT_LABELS[fix.segment] || "Chinatown, Singapore";
        contextLocation.textContent = `${segName} · Step ${fix.step}/${fix.total_steps}`;
      }
    }
    syncPocketModeUI();

    if (fix.step === 1 && selectedSource === "simulator") {
      walkedTrailCoords = [[fix.lat, fix.lon]];
    } else if (walkedTrailCoords.length === 0) {
      walkedTrailCoords = [[fix.lat, fix.lon]];
    } else {
      const prev = walkedTrailCoords[walkedTrailCoords.length - 1];
      if (!prev || haversineMeters(prev[0], prev[1], fix.lat, fix.lon) >= 1.0) {
        walkedTrailCoords.push([fix.lat, fix.lon]);
      }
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
      if (selectedSource === "live_gps" && !gpsMapCenteredOnce) {
        gMap.setCenter(pos);
        gMap.setZoom(18);
        gpsMapCenteredOnce = true;
      } else {
        gMap.panTo(pos);
      }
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

    // Compute viewport bounds (dynamic around live GPS user, or Chinatown bounds in simulator)
    let minLat = 1.2799;
    let maxLat = 1.2841;
    let minLon = 103.8433;
    let maxLon = 103.8460;
    const pad = 28;

    if (selectedSource === "live_gps") {
      if (!latestFix) {
        // Subtle waiting radar rings when no live GPS fix yet
        ctx.strokeStyle = "rgba(56, 189, 248, 0.22)";
        ctx.lineWidth = 1.5;
        const cx = w / 2;
        const cy = h / 2;
        for (const r of [42, 84, 126]) {
          ctx.beginPath();
          ctx.arc(cx, cy, r, 0, Math.PI * 2);
          ctx.stroke();
        }
        ctx.fillStyle = "#94a3b8";
        ctx.font = "600 13px -apple-system, sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("Click Play Walk to acquire Live GPS signal", cx, cy + 5);
        ctx.textAlign = "left";
        return;
      }

      const centerLat = latestFix.lat;
      const centerLon = latestFix.lon;
      const cosLat = Math.max(0.2, Math.cos((centerLat * Math.PI) / 180));
      const metersPerDegLat = 111320;
      const metersPerDegLon = metersPerDegLat * cosLat;

      let halfSpanM = 95;
      const considerPoint = (lat, lon) => {
        const dLatM = Math.abs(lat - centerLat) * metersPerDegLat;
        const dLonM = Math.abs(lon - centerLon) * metersPerDegLon;
        const distM = Math.max(dLatM, dLonM);
        if (distM <= 260 && distM + 20 > halfSpanM) {
          halfSpanM = distM + 20;
        }
      };
      if (Array.isArray(latestFix.wedge)) {
        for (const [lat, lon] of latestFix.wedge) considerPoint(lat, lon);
      }
      for (const cand of latestCandidates) {
        considerPoint(cand.lat, cand.lon);
      }
      for (const [lat, lon] of walkedTrailCoords.slice(-40)) {
        considerPoint(lat, lon);
      }

      const aspect = Math.max(0.5, (w - pad * 2) / Math.max(1, h - pad * 2));
      const halfLatM = halfSpanM;
      const halfLonM = halfSpanM * aspect;
      const dLat = halfLatM / metersPerDegLat;
      const dLon = halfLonM / metersPerDegLon;
      minLat = centerLat - dLat;
      maxLat = centerLat + dLat;
      minLon = centerLon - dLon;
      maxLon = centerLon + dLon;
    }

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

    // Route preview polyline (Chinatown simulator mode only; hidden in live_gps)
    if (selectedSource === "simulator" && routePolylineCoords.length > 1) {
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
    const isOutdoorLive = selectedSource === "live_gps";
    const startThreshold = isOutdoorLive
      ? Math.max(0.055, noiseFloorRms * 3.5)
      : Math.max(0.032, noiseFloorRms * 3.0);
    const endThreshold = Math.max(0.018, noiseFloorRms * 1.8);
    const noiseFloorCap = isOutdoorLive ? 0.08 : 0.02;

    // Freeze noise floor whenever user is speaking or guide audio is playing
    if (!handsFreeUserSpeaking && activeSources.size === 0 && !inGrace) {
      noiseFloorRms = noiseFloorRms * 0.995 + Math.min(rms, noiseFloorCap) * 0.005;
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
          if (isOutdoorLive) {
            applyPreOnsetDuck(1200);
            handsFreeUserSpeaking = true;
            speechSilenceAccumMs = 0;
            logEvent(
              `hands-free outdoor speech onset -> soft duck (awaiting server VAD audio_clear) (rms=${rms.toFixed(3)}, floor=${noiseFloorRms.toFixed(3)})`,
              {
                event: "outdoor_soft_duck",
                data: { rms: Number(rms.toFixed(4)), floor: Number(noiseFloorRms.toFixed(4)) },
              }
            );
          } else {
            triggerLocalHandsFreeBargeIn(rms);
          }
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

      micPermissionError = null;
      updateMobilePermissionBanner();
      updateMicStatusUI();
      logEvent(`Microphone initialized (${micCtx.sampleRate} Hz -> ${IN_SAMPLE_RATE} Hz, awaiting frames)`);
      return true;
    } catch (err) {
      teardownMicrophone();
      micStatus.textContent = "Mic: Permission denied / error";
      micStatus.className = "mic-status";
      if (isPermissionDeniedError(err)) {
        micPermissionError = err.message || "Permission denied";
        updateMobilePermissionBanner();
        syncPocketModeUI();
      }
      logEvent(`Mic error: ${err.message || err}`);
      return false;
    }
  }

  // =========================================================================
  // Live GPS + Heading Fusion Engine (Real-World Walking Mode)
  // =========================================================================

  function haversineMeters(lat1, lon1, lat2, lon2) {
    const R = 6371000;
    const toRad = (deg) => (deg * Math.PI) / 180;
    const dLat = toRad(lat2 - lat1);
    const dLon = toRad(lon2 - lon1);
    const a =
      Math.sin(dLat / 2) * Math.sin(dLat / 2) +
      Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) * Math.sin(dLon / 2);
    return R * 2 * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a));
  }

  function computeBearingDeg(lat1, lon1, lat2, lon2) {
    const toRad = (deg) => (deg * Math.PI) / 180;
    const toDeg = (rad) => (rad * 180) / Math.PI;
    const phi1 = toRad(lat1);
    const phi2 = toRad(lat2);
    const dLam = toRad(lon2 - lon1);
    const y = Math.sin(dLam) * Math.cos(phi2);
    const x =
      Math.cos(phi1) * Math.sin(phi2) -
      Math.sin(phi1) * Math.cos(phi2) * Math.cos(dLam);
    return (toDeg(Math.atan2(y, x)) + 360) % 360;
  }

  function smoothHeadingDeg(prevDeg, nextDeg, alpha = 0.45) {
    const delta = ((nextDeg - prevDeg + 540) % 360) - 180;
    return (prevDeg + delta * alpha + 360) % 360;
  }

  function requestCompassPermissionIfNeeded() {
    if (
      typeof DeviceOrientationEvent !== "undefined" &&
      typeof DeviceOrientationEvent.requestPermission === "function"
    ) {
      try {
        return Promise.resolve(DeviceOrientationEvent.requestPermission())
          .then((res) => {
            logEvent(`Compass permission: ${res}`, { event: "compass_permission", data: { state: res } });
            if (res === "granted") {
              detachCompassListener();
              attachCompassListener();
            }
          })
          .catch((err) => {
            logEvent(`Compass permission skipped: ${err.message || err}`);
          });
      } catch (err) {
        logEvent(`Compass permission skipped: ${err.message || err}`);
      }
    }
    return Promise.resolve();
  }

  function attachCompassListener() {
    if (compassHandler) return;
    compassHandler = (evt) => {
      let heading = null;
      if (typeof evt.webkitCompassHeading === "number" && Number.isFinite(evt.webkitCompassHeading)) {
        heading = evt.webkitCompassHeading;
      } else if (evt.absolute && typeof evt.alpha === "number" && Number.isFinite(evt.alpha)) {
        heading = (360 - evt.alpha) % 360;
      }
      if (heading !== null && heading >= 0) {
        const norm = ((heading % 360) + 360) % 360;
        lastCompassHeadingDeg =
          lastCompassHeadingDeg === null ? norm : smoothHeadingDeg(lastCompassHeadingDeg, norm, 0.25);
      }
    };
    compassEventName =
      "ondeviceorientationabsolute" in window ? "deviceorientationabsolute" : "deviceorientation";
    window.addEventListener(compassEventName, compassHandler, true);
  }

  function detachCompassListener() {
    if (compassHandler && compassEventName) {
      window.removeEventListener(compassEventName, compassHandler, true);
    }
    compassHandler = null;
    compassEventName = null;
  }

  function sendGpsFixPayload(payload) {
    if (wsConnected && sessionStarted) {
      lastGpsSentAtMs = Date.now();
      pendingInitialGpsFix = null;
      sendJson(payload);
    } else {
      pendingInitialGpsFix = payload;
    }
  }

  function handleBrowserGeolocation(pos) {
    if (selectedSource !== "live_gps") return;
    const coords = pos && pos.coords;
    if (!coords) return;

    const lat = coords.latitude;
    const lon = coords.longitude;
    const accuracy = Number.isFinite(coords.accuracy) ? coords.accuracy : 999;
    const speed = Number.isFinite(coords.speed) && coords.speed >= 0 ? coords.speed : 0;
    const rawHeading = coords.heading;
    const tsMs = pos.timestamp || Date.now();

    // Ignore noisy fixes > 30m once an initial lock is acquired
    if (gpsHasInitialLock && accuracy > 30) {
      return;
    }

    // Heading fusion: GPS heading (when valid & speed >= 0.5 m/s) -> smooth COG (>= 5 m move) -> compass fallback
    const hasValidGpsHeading =
      typeof rawHeading === "number" &&
      Number.isFinite(rawHeading) &&
      rawHeading >= 0 &&
      rawHeading <= 360;

    let headingDeg = lastKnownHeadingDeg;
    if (hasValidGpsHeading && speed >= 0.5) {
      headingDeg = gpsHasInitialLock
        ? smoothHeadingDeg(lastKnownHeadingDeg, rawHeading % 360, 0.6)
        : rawHeading % 360;
      lastGpsAnchor = { lat, lon };
    } else if (lastGpsAnchor) {
      const movedFromAnchor = haversineMeters(lastGpsAnchor.lat, lastGpsAnchor.lon, lat, lon);
      if (movedFromAnchor >= 5) {
        const cog = computeBearingDeg(lastGpsAnchor.lat, lastGpsAnchor.lon, lat, lon);
        headingDeg = gpsHasInitialLock ? smoothHeadingDeg(lastKnownHeadingDeg, cog, 0.45) : cog;
        lastGpsAnchor = { lat, lon };
      } else if (lastCompassHeadingDeg !== null) {
        headingDeg = lastCompassHeadingDeg;
      }
    } else {
      lastGpsAnchor = { lat, lon };
      if (hasValidGpsHeading) {
        headingDeg = rawHeading % 360;
      } else if (lastCompassHeadingDeg !== null) {
        headingDeg = lastCompassHeadingDeg;
      }
    }
    headingDeg = ((headingDeg % 360) + 360) % 360;

    if (lastLiveFixLatLon) {
      const stepDist = haversineMeters(lastLiveFixLatLon.lat, lastLiveFixLatLon.lon, lat, lon);
      if (stepDist >= 2 && stepDist < 250) {
        liveWalkDistanceM += stepDist;
      }
    }
    lastLiveFixLatLon = { lat, lon };

    const isFirstLock = !gpsHasInitialLock;
    gpsHasInitialLock = true;
    gpsPermissionError = null;
    updateMobilePermissionBanner();
    lastKnownHeadingDeg = headingDeg;
    lastGpsAccuracyM = accuracy;

    gpsReadout.textContent = `GPS ±${Math.round(accuracy)}m · Heading ${Math.round(headingDeg)}° · ${speed.toFixed(1)} m/s`;
    updateStepUI(0, currentSimState);
    syncPocketModeUI();

    const nowMs = Date.now();
    if (isFirstLock || nowMs - lastGpsSentAtMs >= 1000) {
      const fixPayload = {
        type: "gps_fix",
        lat,
        lon,
        heading_deg: Math.round(headingDeg * 10) / 10,
        speed_mps: Math.round(speed * 100) / 100,
        accuracy_m: Math.round(accuracy * 10) / 10,
        timestamp_ms: Math.round(tsMs),
      };
      sendGpsFixPayload(fixPayload);
      if (isFirstLock) {
        logEvent(
          `Live GPS lock acquired (±${Math.round(accuracy)}m · heading ${Math.round(headingDeg)}°)`,
          { event: "gps_lock", data: { accuracy_m: Math.round(accuracy), heading_deg: Math.round(headingDeg) } }
        );
      }
    }
  }

  function handleBrowserGeolocationError(err) {
    const codeMap = {
      1: "Permission denied",
      2: "Position unavailable",
      3: "Signal timeout",
    };
    const reason = (err && codeMap[err.code]) || (err && err.message) || "Unknown GPS error";
    if (isPermissionDeniedError(err)) {
      gpsPermissionError = reason;
      stopLiveGpsWatch();
      if (contextLocation) {
        contextLocation.textContent = "Live GPS · Location permission blocked";
      }
      updateMobilePermissionBanner();
    }
    gpsReadout.textContent = `GPS error: ${reason}`;
    syncPocketModeUI();
    logEvent(`Live GPS error: ${reason}`, {
      event: "gps_error",
      data: { code: err ? err.code : null, reason },
    });
  }

  function kickoffUserGesturePermissions({ withWakeLock = false } = {}) {
    clearPermissionErrors();
    // Fire ALL iOS Safari user-gesture-gated APIs synchronously BEFORE any await:
    // 1. Web Audio playback context create/resume
    const playbackPromise = ensurePlaybackContext();
    // 2. iOS DeviceOrientationEvent.requestPermission() (if present)
    const compassPromise =
      selectedSource === "live_gps"
        ? requestCompassPermissionIfNeeded()
        : Promise.resolve();
    // 3. Live GPS watchPosition right on tap (buffers initial fix until session_ready)
    if (selectedSource === "live_gps") {
      startLiveGpsWatch();
    }
    // 4. Microphone getUserMedia capture
    const micPromise = initMicrophoneUpfront();
    // 5. Optional Screen Wake Lock
    const wakeLockPromise = withWakeLock ? acquireWakeLock() : Promise.resolve();
    return { playbackPromise, compassPromise, micPromise, wakeLockPromise };
  }

  function startLiveGpsWatch() {
    if (selectedSource !== "live_gps") return;
    if (!navigator.geolocation) {
      gpsReadout.textContent = "GPS unavailable on this browser";
      logEvent("Browser does not support Geolocation API", { event: "gps_unsupported" });
      return;
    }
    if (gpsWatchId !== null) return;

    attachCompassListener();
    if (!gpsHasInitialLock) {
      gpsReadout.textContent = "GPS acquiring lock...";
      if (contextLocation) {
        contextLocation.textContent = "Live GPS · Acquiring signal...";
      }
      syncPocketModeUI();
    }

    gpsWatchId = navigator.geolocation.watchPosition(
      handleBrowserGeolocation,
      handleBrowserGeolocationError,
      {
        enableHighAccuracy: true,
        maximumAge: 1000,
        timeout: 10000,
      }
    );
    logEvent("Started live GPS watchPosition (high accuracy, <=1 Hz)", { event: "gps_watch_start" });
  }

  function stopLiveGpsWatch() {
    if (gpsWatchId !== null && navigator.geolocation) {
      try {
        navigator.geolocation.clearWatch(gpsWatchId);
      } catch (_) {}
      gpsWatchId = null;
      logEvent("Stopped live GPS watchPosition", { event: "gps_watch_stop" });
    }
    detachCompassListener();
  }

  function resetLiveGpsState() {
    stopLiveGpsWatch();
    gpsHasInitialLock = false;
    gpsMapCenteredOnce = false;
    lastGpsSentAtMs = 0;
    lastGpsAnchor = null;
    lastGpsAccuracyM = null;
    liveWalkDistanceM = 0;
    lastLiveFixLatLon = null;
    pendingInitialGpsFix = null;
  }

  // =========================================================================
  // Source Mode Selector (Live GPS vs. Chinatown Simulator)
  // =========================================================================

  function setSelectedSource(source, fromUser = false) {
    if (source !== "live_gps" && source !== "simulator") return;
    const changed = source !== selectedSource;
    if (fromUser && changed) {
      userInitiatedStop = true;
      cancelWsReconnect();
      stopWsHeartbeat();
      wsReconnectAttempts = 0;
      resetLiveGpsState();
      clearPermissionErrors();
      if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
        const oldWs = ws;
        flushTelemetryOverWs();
        stopLocalAudioPlayback(null);
        stopTelemetryFlushTimer();
        ws = null;
        wsConnected = false;
        sessionStarted = false;
        currentSimState = "idle";
        setConnectionStatus("DISCONNECTED");
        btnNav.disabled = true;
        btnPtt.disabled = true;
        btnReset.disabled = true;
        btnPause.disabled = true;
        updateMicStatusUI();
        try {
          oldWs.close(1000, "source_changed");
        } catch (_) {}
      }
      flushTelemetryViaBeacon();
      activeSessionId = null;
    }

    selectedSource = source;
    if (btnSourceLiveGps) {
      const isLive = source === "live_gps";
      btnSourceLiveGps.classList.toggle("seg-active", isLive);
      btnSourceLiveGps.setAttribute("aria-pressed", String(isLive));
    }
    if (btnSourceSimulator) {
      const isSim = source === "simulator";
      btnSourceSimulator.classList.toggle("seg-active", isSim);
      btnSourceSimulator.setAttribute("aria-pressed", String(isSim));
    }

    if (btnPlaySub) {
      btnPlaySub.textContent =
        source === "live_gps"
          ? "Start real-world walk + live GPS"
          : "Start / Resume 24-step walk + audio";
    }
    if (mapSubtitle) {
      mapSubtitle.textContent =
        source === "live_gps"
          ? "Live Worldwide GPS · 60 m / ±35° Forward Vector Buffer"
          : "Chinatown, Singapore · 60 m / ±35° Forward Vector Buffer";
    }

    if (!sessionStarted || (fromUser && changed)) {
      activePoiId = null;
      walkedTrailCoords = [];
      latestFix = null;
      latestCandidates = [];
      gpsMapCenteredOnce = false;
      liveWalkDistanceM = 0;
      lastLiveFixLatLon = null;
      lastGpsAnchor = null;
      gpsHasInitialLock = false;
      lastGpsAccuracyM = null;
      pendingInitialGpsFix = null;
      gpsReadout.textContent =
        source === "live_gps" ? "GPS idle · Tap Play Walk" : "Heading --° · -- m/s";
      if (contextLocation) {
        contextLocation.textContent =
          source === "live_gps"
            ? "Live GPS · Ready to walk anywhere"
            : "Pagoda Street · Chinatown, Singapore";
      }
      companionDetail = source === "live_gps" ? "Live GPS · Ready" : "Chinatown, Singapore · Ready";
      renderHeaderState();
      updateStepUI(0, "idle");
      modelCaptionText.textContent =
        source === "live_gps"
          ? 'Click "Play Walk" to start your live GPS walking audio guide.'
          : 'Click "Play Walk" to start the live Chinatown audio tour.';
      syncPocketCaption("model", modelCaptionText.textContent);
      updateMapCandidates([]);
      candidatesList.innerHTML =
        source === "live_gps"
          ? '<div class="candidate-empty">Click &ldquo;Play Walk&rdquo; to begin scanning nearby places ahead.</div>'
          : '<div class="candidate-empty">Click &ldquo;Play Walk&rdquo; to begin scanning Chinatown landmarks ahead.</div>';
      if (gMapsReady && gMap) {
        if (gWalkedTrailLine) gWalkedTrailLine.setPath([]);
        if (gWedgePolygon) gWedgePolygon.setPath([]);
        if (source === "simulator") {
          if (gUserMarker) gUserMarker.setPosition(CHINATOWN_CENTER);
          gMap.panTo(CHINATOWN_CENTER);
          gMap.setZoom(17);
        }
      }
    }

    syncRoutePreviewVisibility();
    renderFallbackMap();
    if (fromUser && changed) {
      logEvent(`Walk source switched to ${source}`, { event: "source_changed", data: { source } });
    }
  }

  // =========================================================================
  // Pocket Mode, Mobile Walk View & Screen Wake Lock
  // =========================================================================

  function setWakeLockLabel(text) {
    if (pocketWakeStatus) {
      pocketWakeStatus.textContent = text;
    }
    if (mobileWakePill) {
      mobileWakePill.textContent = text;
    }
  }

  async function acquireWakeLock() {
    if (!("wakeLock" in navigator) || !navigator.wakeLock || typeof navigator.wakeLock.request !== "function") {
      setWakeLockLabel("Wake Lock: Unsupported");
      return;
    }
    try {
      if (wakeLockSentinel) {
        try {
          await wakeLockSentinel.release();
        } catch (_) {}
        wakeLockSentinel = null;
      }
      wakeLockSentinel = await navigator.wakeLock.request("screen");
      setWakeLockLabel("Wake Lock: ON");
      wakeLockSentinel.addEventListener("release", () => {
        wakeLockSentinel = null;
        if (pocketModeActive || mobileDimActive || (mobileViewActive && isWalkActive())) {
          setWakeLockLabel("Wake Lock: Released");
        }
      });
    } catch (err) {
      setWakeLockLabel("Wake Lock: Unavailable");
      logEvent(`Screen Wake Lock unavailable: ${err.message || err}`);
    }
  }

  async function releaseWakeLock() {
    if (wakeLockSentinel) {
      try {
        await wakeLockSentinel.release();
      } catch (_) {}
      wakeLockSentinel = null;
    }
    setWakeLockLabel("Wake Lock: OFF");
  }

  async function enterPocketMode() {
    if (!pocketOverlay) return;
    pocketModeActive = true;
    pocketOverlay.hidden = false;
    document.body.style.overflow = "hidden";
    syncPocketModeUI();
    await acquireWakeLock();
    logEvent("Entered Pocket Mode", { event: "pocket_mode", data: { active: true } });
  }

  async function exitPocketMode() {
    if (!pocketOverlay) return;
    pocketModeActive = false;
    pocketOverlay.hidden = true;
    document.body.style.overflow = "";
    await releaseWakeLock();
    logEvent("Exited Pocket Mode", { event: "pocket_mode", data: { active: false } });
  }

  function enterMobileDimScreen() {
    if (!mobileDimOverlay) return;
    mobileDimActive = true;
    mobileDimOverlay.hidden = false;
    acquireWakeLock();
    syncPocketModeUI();
    logEvent("Screen dimmed for pocket carrying", { event: "mobile_dim", data: { active: true } });
  }

  function exitMobileDimScreen(logChange = true) {
    if (!mobileDimOverlay || !mobileDimActive) return;
    mobileDimActive = false;
    mobileDimOverlay.hidden = true;
    if (logChange) {
      logEvent("Screen woken from pocket dim", { event: "mobile_dim", data: { active: false } });
    }
  }

  function setMobileWalkViewActive(active, fromUser = false) {
    mobileViewActive = Boolean(active);
    document.body.classList.toggle("mobile-walk-active", mobileViewActive);
    if (mobileWalkView) {
      mobileWalkView.hidden = !mobileViewActive;
    }
    if (!mobileViewActive) {
      exitMobileDimScreen(false);
      // Re-measure map/canvas after unhiding split-screen dashboard
      requestAnimationFrame(() => {
        if (gMapsReady && gMap && window.google && window.google.maps && window.google.maps.event) {
          google.maps.event.trigger(gMap, "resize");
          if (latestFix) {
            gMap.panTo({ lat: latestFix.lat, lng: latestFix.lon });
          } else if (selectedSource === "simulator") {
            gMap.panTo(CHINATOWN_CENTER);
          }
        } else {
          renderFallbackMap();
        }
      });
    }
    syncPocketModeUI();
    if (fromUser) {
      logEvent(
        mobileViewActive ? "Switched to Mobile Walk View" : "Switched to Dashboard & Logs",
        { event: "view_mode_changed", data: { mobile_view: mobileViewActive } }
      );
    }
  }

  async function handleMobileStartStopClick() {
    if (isWalkActive()) {
      // STOP WALK: clean shutdown, telemetry flush over WS + beacon, release Wake Lock & reset
      userInitiatedStop = true;
      cancelWsReconnect();
      stopWsHeartbeat();
      wsReconnectAttempts = 0;
      mobileWalkStarting = false;
      exitMobileDimScreen(false);
      resetLiveGpsState();
      stopLocalAudioPlayback(null);
      clearBargeInBlockTimer();
      await releaseWakeLock();

      logEvent("STOP WALK pressed -> flushing telemetry and closing session", {
        event: "mobile_stop_walk",
      });
      flushTelemetryOverWs();

      const activeWs = ws;
      ws = null;
      stopTelemetryFlushTimer();
      wsConnected = false;
      btnNav.disabled = true;
      btnPtt.disabled = true;
      btnReset.disabled = true;
      btnPause.disabled = true;
      setConnectionStatus("DISCONNECTED");
      if (activeWs && (activeWs.readyState === WebSocket.OPEN || activeWs.readyState === WebSocket.CONNECTING)) {
        try {
          activeWs.close(1000, "user_stop");
        } catch (_) {}
      }
      flushTelemetryViaBeacon();
      activeSessionId = null;
      updateMicStatusUI();

      sessionStarted = false;
      currentSimState = "idle";
      activePoiId = null;
      walkedTrailCoords = [];
      latestFix = null;
      latestCandidates = [];
      handsFreeUserSpeaking = false;
      vadHitWindow.length = 0;
      vadFrameBuf.length = 0;
      speechSilenceAccumMs = 0;
      bargeInBlockedEpoch = -1;
      gpsReadout.textContent =
        selectedSource === "live_gps" ? "GPS idle · Tap Play Walk" : "Heading --° · -- m/s";
      if (contextLocation) {
        contextLocation.textContent =
          selectedSource === "live_gps"
            ? "Live GPS · Ready to walk anywhere"
            : "Pagoda Street · Chinatown, Singapore";
      }
      modelCaptionText.textContent = 'Walk stopped & saved. Tap "START WALK" to begin a new walk.';
      syncPocketCaption("model", modelCaptionText.textContent);
      updateMapCandidates([]);
      if (gMapsReady) {
        if (gWalkedTrailLine) gWalkedTrailLine.setPath([]);
        if (gWedgePolygon) gWedgePolygon.setPath([]);
      } else {
        renderFallbackMap();
      }
      companionActivity = "COMPANION";
      companionDetail = selectedSource === "live_gps" ? "Live GPS · Ready" : "Chinatown, Singapore · Ready";
      renderHeaderState();
      updateStepUI(0, "idle");
      syncPocketModeUI();
      return;
    }

    // START WALK: fire ALL iOS-gated APIs synchronously BEFORE any await
    userInitiatedStop = false;
    cancelWsReconnect();
    wsReconnectAttempts = 0;
    mobileWalkStarting = true;
    if (selectedSource !== "live_gps") {
      setSelectedSource("live_gps", false);
    }
    if (!handsFreeEnabled) {
      handsFreeEnabled = true;
      if (btnHandsFree) {
        btnHandsFree.classList.add("handsfree-on");
        btnHandsFree.querySelector(".btn-title").textContent = "Hands-Free Voice: ON";
        btnHandsFree.querySelector(".btn-sub").textContent = "Speak naturally anytime to barge in & ask Q&A";
      }
    }
    const { playbackPromise, micPromise } = kickoffUserGesturePermissions({ withWakeLock: true });
    syncPocketCaption("model", "Acquiring mic, Live GPS & audio guide...");
    syncPocketModeUI();

    await Promise.allSettled([playbackPromise, micPromise]);
    if (micCtx && micCtx.state === "suspended") {
      await micCtx.resume().catch(() => {});
    }

    // Abort cleanly if user tapped STOP WALK while permission prompts were open
    if (!mobileWalkStarting) {
      await releaseWakeLock();
      syncPocketModeUI();
      return;
    }

    mobileWalkStarting = false;
    logEvent("START WALK tapped -> starting Live GPS walk session", {
      event: "mobile_start_walk",
      data: { source: selectedSource },
    });
    connectWebSocketAndPlay();
    syncPocketModeUI();
  }

  document.addEventListener("visibilitychange", () => {
    if (
      document.visibilityState === "visible" &&
      (pocketModeActive || mobileDimActive || (mobileViewActive && isWalkActive()))
    ) {
      acquireWakeLock();
    }
  });

  // =========================================================================
  // Past Sessions Debug Telemetry Viewer
  // =========================================================================

  function formatSessionTimestamp(isoStr) {
    if (!isoStr) return "Unknown time";
    const dt = new Date(isoStr);
    if (Number.isNaN(dt.getTime())) return String(isoStr);
    return dt.toLocaleString(undefined, {
      month: "short",
      day: "numeric",
      hour: "2-digit",
      minute: "2-digit",
    });
  }

  function formatSessionDuration(startedAt, endedAt) {
    if (!startedAt || !endedAt) return null;
    const s = Date.parse(startedAt);
    const e = Date.parse(endedAt);
    if (!Number.isFinite(s) || !Number.isFinite(e) || e < s) return null;
    const totalSec = Math.round((e - s) / 1000);
    const mins = Math.floor(totalSec / 60);
    const secs = totalSec % 60;
    return mins > 0 ? `${mins}m ${secs}s` : `${secs}s`;
  }

  async function loadSessionTelemetry(session) {
    if (!session || !session.session_id) return;
    selectedPastSessionId = session.session_id;
    selectedPastSessionLogText = "";
    if (btnCopySessionLog) btnCopySessionLog.disabled = true;
    if (btnDownloadSessionJson) btnDownloadSessionJson.disabled = false;
    if (sessionDetailTitle) {
      const src = session.source === "live_gps" ? "Live GPS" : "Simulator";
      sessionDetailTitle.textContent = `${src} · ${formatSessionTimestamp(session.started_at || session.updated_at)} · ${session.session_id.slice(0, 12)}`;
    }
    if (sessionLogContent) {
      sessionLogContent.textContent = "Loading telemetry log...";
    }

    // Highlight active item
    if (sessionsList) {
      for (const el of sessionsList.querySelectorAll(".session-item")) {
        el.classList.toggle("active", el.dataset.sessionId === session.session_id);
      }
    }

    try {
      const resp = await fetch(
        `/api/sessions/${encodeURIComponent(session.session_id)}/telemetry?format=text`
      );
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const text = await resp.text();
      selectedPastSessionLogText = text || "(No telemetry entries recorded for this session)";
      if (sessionLogContent) {
        sessionLogContent.textContent = selectedPastSessionLogText;
      }
      if (btnCopySessionLog) {
        btnCopySessionLog.disabled = !text;
      }
    } catch (err) {
      if (sessionLogContent) {
        sessionLogContent.textContent = `Failed to load telemetry: ${err.message || err}`;
      }
    }
  }

  async function downloadSelectedSessionJson() {
    if (!selectedPastSessionId) return;
    const sid = selectedPastSessionId;
    if (btnDownloadSessionJsonLabel) {
      btnDownloadSessionJsonLabel.textContent = "Downloading...";
    }
    try {
      const resp = await fetch(
        `/api/sessions/${encodeURIComponent(sid)}/telemetry?format=json`
      );
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const jsonData = await resp.json();
      const pretty = JSON.stringify(jsonData, null, 2);
      const blob = new Blob([pretty], { type: "application/json" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `${sid}_telemetry.json`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      setTimeout(() => URL.revokeObjectURL(url), 1000);

      if (btnDownloadSessionJson && btnDownloadSessionJsonLabel) {
        btnDownloadSessionJson.classList.add("copied");
        btnDownloadSessionJsonLabel.textContent = "Downloaded ✓";
        if (downloadJsonResetTimer) clearTimeout(downloadJsonResetTimer);
        downloadJsonResetTimer = setTimeout(() => {
          btnDownloadSessionJson.classList.remove("copied");
          btnDownloadSessionJsonLabel.textContent = "Download JSON";
          downloadJsonResetTimer = null;
        }, 1500);
      }
    } catch (err) {
      logEvent(`Failed to download JSON telemetry: ${err.message || err}`);
      if (btnDownloadSessionJsonLabel) {
        btnDownloadSessionJsonLabel.textContent = "Download failed";
        if (downloadJsonResetTimer) clearTimeout(downloadJsonResetTimer);
        downloadJsonResetTimer = setTimeout(() => {
          btnDownloadSessionJsonLabel.textContent = "Download JSON";
          downloadJsonResetTimer = null;
        }, 1800);
      }
    }
  }

  async function loadPastSessions() {
    if (!sessionsList) return;
    sessionsList.innerHTML = '<div class="sessions-empty">Loading saved walks...</div>';
    try {
      const resp = await fetch("/api/sessions?limit=20");
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const data = await resp.json();
      const sessions = Array.isArray(data.sessions) ? data.sessions : [];

      if (sessions.length === 0) {
        sessionsList.innerHTML =
          '<div class="sessions-empty">No saved walk sessions yet. Start a walk to record persistent telemetry.</div>';
        return;
      }

      sessionsList.innerHTML = "";
      for (const s of sessions) {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "session-item";
        btn.dataset.sessionId = s.session_id || "";
        if (s.session_id && s.session_id === selectedPastSessionId) {
          btn.classList.add("active");
        }

        const top = document.createElement("div");
        top.className = "session-item-top";

        const timeEl = document.createElement("span");
        timeEl.className = "session-item-time";
        timeEl.textContent = formatSessionTimestamp(s.started_at || s.updated_at);

        const srcBadge = document.createElement("span");
        const isLive = s.source === "live_gps";
        srcBadge.className = `session-source-badge ${isLive ? "source-live" : "source-sim"}`;
        srcBadge.textContent = isLive ? "LIVE GPS" : "SIMULATOR";

        top.appendChild(timeEl);
        top.appendChild(srcBadge);

        const stats = document.createElement("div");
        stats.className = "session-item-stats";

        const dur = formatSessionDuration(s.started_at, s.ended_at);
        const parts = [];
        if (dur) parts.push(dur);
        const evCount = Number(s.telemetry_event_count) || 0;
        parts.push(`${evCount} events`);
        if (Number(s.distance_m) > 0) {
          parts.push(`${Math.round(Number(s.distance_m))}m`);
        }
        const bargeIns = Number(s.barge_in_count) || 0;
        parts.push(`${bargeIns} barge-ins`);

        const mainStatsSpan = document.createElement("span");
        mainStatsSpan.textContent = parts.join(" · ");
        stats.appendChild(mainStatsSpan);

        const errCount = Number(s.error_count) || 0;
        if (errCount > 0) {
          const errSpan = document.createElement("span");
          errSpan.className = "session-stat-err";
          errSpan.textContent = `· ${errCount} err`;
          stats.appendChild(errSpan);
        }

        btn.appendChild(top);
        btn.appendChild(stats);
        btn.addEventListener("click", () => loadSessionTelemetry(s));
        sessionsList.appendChild(btn);
      }
    } catch (err) {
      sessionsList.innerHTML = `<div class="sessions-empty">Failed to load sessions: ${err.message || err}</div>`;
    }
  }

  function openSessionsModal() {
    if (!sessionsModal) return;
    flushTelemetryOverWs();
    sessionsModal.hidden = false;
    loadPastSessions();
  }

  function closeSessionsModal() {
    if (!sessionsModal) return;
    sessionsModal.hidden = true;
  }

  // =========================================================================
  // WebSocket Wire Handler (Keepalive Heartbeat + Auto-Reconnect with Resume)
  // =========================================================================

  function stopWsHeartbeat() {
    if (wsHeartbeatTimer) {
      clearInterval(wsHeartbeatTimer);
      wsHeartbeatTimer = null;
    }
  }

  function startWsHeartbeat() {
    stopWsHeartbeat();
    lastWsMessageAt = Date.now();
    wsHeartbeatTimer = setInterval(() => {
      if (!wsConnected || !ws || ws.readyState !== WebSocket.OPEN) return;
      const idleMs = Date.now() - lastWsMessageAt;
      if (idleMs > WS_STALE_TIMEOUT_MS) {
        logEvent(
          `WebSocket heartbeat stale (${idleMs}ms > ${WS_STALE_TIMEOUT_MS}ms) -> closing stale socket`,
          { event: "ws_stale_timeout", data: { idle_ms: idleMs } }
        );
        try {
          ws.close(4000, "heartbeat_timeout");
        } catch (_) {}
        return;
      }
      sendJson({ type: "ping", ts: Date.now() });
    }, WS_HEARTBEAT_INTERVAL_MS);
  }

  function cancelWsReconnect() {
    if (wsReconnectTimer) {
      clearTimeout(wsReconnectTimer);
      wsReconnectTimer = null;
    }
    isReconnecting = false;
  }

  function connectWebSocketAndPlay(options = {}) {
    const isReconnect = Boolean(options && options.isReconnect);
    if (!isReconnect) {
      userInitiatedStop = false;
      cancelWsReconnect();
      wsReconnectAttempts = 0;
    }

    if (ws && ws.readyState === WebSocket.OPEN) {
      startWsHeartbeat();
      if (!sessionStarted) {
        const startPayload = { type: "start", route: "chinatown", source: selectedSource };
        if (isReconnect && activeSessionId) {
          startPayload.session_id = activeSessionId;
        }
        sendJson(startPayload);
      } else if (currentSimState !== "playing") {
        sendJson({ type: "control", action: "play" });
        if (selectedSource === "live_gps") {
          updateStepUI(0, "playing");
        }
      }
      if (selectedSource === "live_gps" && !gpsPermissionError) {
        startLiveGpsWatch();
      }
      return;
    }
    if (ws && ws.readyState === WebSocket.CONNECTING) {
      return;
    }

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/ws`;
    setConnectionStatus(
      isReconnect
        ? `RECONNECTING (${wsReconnectAttempts}/${WS_RECONNECT_DELAYS_MS.length})`
        : "CONNECTING",
      isReconnect ? "pill-reconnecting" : ""
    );
    logEvent(
      isReconnect
        ? `Reconnecting to ${wsUrl} (source=${selectedSource}, session=${activeSessionId || "new"})`
        : `Connecting to ${wsUrl} (source=${selectedSource})`
    );

    const socket = new WebSocket(wsUrl);
    ws = socket;

    socket.onopen = () => {
      if (ws !== socket) return;
      wsConnected = true;
      lastWsMessageAt = Date.now();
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
      startTelemetryFlushTimer();
      startWsHeartbeat();
      const startPayload = { type: "start", route: "chinatown", source: selectedSource };
      if (isReconnect && activeSessionId) {
        startPayload.session_id = activeSessionId;
      }
      logEvent(
        `WebSocket open -> sending start (source=${selectedSource}${startPayload.session_id ? `, resume=${startPayload.session_id}` : ""})`,
        {
          event: "ws_open",
          data: { source: selectedSource, resumed: Boolean(startPayload.session_id) },
        }
      );
      sendJson(startPayload);
      if (selectedSource === "live_gps" && !gpsPermissionError) {
        startLiveGpsWatch();
      }
    };

    socket.onmessage = (evt) => {
      if (ws !== socket) return;
      lastWsMessageAt = Date.now();
      let msg;
      try {
        msg = JSON.parse(evt.data);
      } catch (err) {
        logEvent(`Failed to parse WS JSON: ${err}`);
        return;
      }
      if (msg && msg.type === "pong") {
        return; // Silent heartbeat acknowledgement
      }
      handleServerMessage(msg);
    };

    socket.onerror = () => {
      if (ws !== socket) return;
      if (!isReconnecting) {
        setConnectionStatus("WS ERROR", "pill-error");
      }
      logEvent("WebSocket error", { event: "ws_error" });
    };

    socket.onclose = (evt) => {
      if (ws !== socket) return;
      ws = null;
      const wasSessionStarted = sessionStarted;
      const closeCode = evt && typeof evt.code === "number" ? evt.code : 0;
      const shouldAutoReconnect =
        !userInitiatedStop &&
        (wasSessionStarted || isReconnecting) &&
        closeCode !== 4401 &&
        closeCode !== 1000;

      stopLocalAudioPlayback(null);
      stopWsHeartbeat();
      stopTelemetryFlushTimer();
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
      btnNav.disabled = true;
      btnPtt.disabled = true;
      btnReset.disabled = true;
      btnPause.disabled = true;

      if (shouldAutoReconnect && wsReconnectAttempts < WS_RECONNECT_DELAYS_MS.length) {
        // Unexpected drop during active walk: keep GPS watch & activeSessionId intact and auto-reconnect
        const delayMs = WS_RECONNECT_DELAYS_MS[wsReconnectAttempts];
        wsReconnectAttempts += 1;
        isReconnecting = true;
        setConnectionStatus(
          `RECONNECTING (${wsReconnectAttempts}/${WS_RECONNECT_DELAYS_MS.length})`,
          "pill-reconnecting"
        );
        updateMicStatusUI();
        syncPocketModeUI();
        logEvent(
          `WebSocket dropped (code=${closeCode}) -> reconnecting in ${delayMs}ms (attempt ${wsReconnectAttempts}/${WS_RECONNECT_DELAYS_MS.length})`,
          {
            event: "ws_reconnecting",
            data: { code: closeCode, delay_ms: delayMs, attempt: wsReconnectAttempts },
          }
        );
        wsReconnectTimer = setTimeout(() => {
          wsReconnectTimer = null;
          if (!userInitiatedStop && isReconnecting) {
            connectWebSocketAndPlay({ isReconnect: true });
          }
        }, delayMs);
        return;
      }

      cancelWsReconnect();
      wsReconnectAttempts = 0;
      stopLiveGpsWatch();
      setConnectionStatus(
        closeCode === 4401 ? "AUTH REQUIRED" : "DISCONNECTED",
        closeCode === 4401 ? "pill-error" : ""
      );
      updateMicStatusUI();
      syncPocketModeUI();
      if (shouldAutoReconnect) {
        logEvent(
          `WebSocket reconnect exhausted after ${WS_RECONNECT_DELAYS_MS.length} attempts (code=${closeCode})`,
          { event: "ws_reconnect_exhausted", data: { code: closeCode } }
        );
      } else {
        logEvent(
          `WebSocket closed (code=${closeCode}) -> flushed playback & reset epoch=0`,
          { event: "ws_close", data: { code: closeCode } }
        );
      }
      flushTelemetryViaBeacon();
    };
  }

  function handleServerMessage(msg) {
    switch (msg.type) {
      case "session_ready":
        sessionStarted = true;
        isReconnecting = false;
        wsReconnectAttempts = 0;
        activeSessionId = msg.session_id || activeSessionId;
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
        syncPocketModeUI();
        logEvent(
          `session_ready session=${msg.session_id} model=${msg.model} run=${msg.run_id} route=${msg.route} source=${selectedSource}`,
          { event: "session_ready", data: { session_id: msg.session_id, model: msg.model, source: selectedSource } }
        );
        if (selectedSource === "live_gps") {
          currentSimState = "playing";
          simStateLabel.textContent = "State: playing";
          btnPause.disabled = false;
          updateStepUI(0, "playing");
          if (pendingInitialGpsFix) {
            sendGpsFixPayload(pendingInitialGpsFix);
          }
        }
        flushTelemetryOverWs();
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
            `places_result id=${msg.query_id} status=${msg.status} latency=${msg.latency_ms}ms count=${msg.candidates.length}`,
            { event: "places_result", data: { query_id: msg.query_id, status: msg.status, latency_ms: msg.latency_ms, count: msg.candidates.length } }
          );
        }
        break;

      case "mode":
        if (msg.epoch >= currentEpoch) {
          currentEpoch = msg.epoch;
          telemetryEpoch.textContent = String(currentEpoch);
          setModeUI(msg.mode, msg.reason);
        }
        logEvent(`mode=${msg.mode} reason=${msg.reason} epoch=${msg.epoch}`, {
          event: "mode",
          data: { mode: msg.mode, reason: msg.reason },
        });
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
          syncPocketCaption("model", msg.name ? `${msg.name}...` : "...");
        }
        if (latestCandidates.length > 0) {
          updateMapCandidates(latestCandidates);
        }
        logEvent(`narration_start kind=${msg.kind} epoch=${msg.epoch} utt=${msg.utterance_id}`, {
          event: "narration_start",
          data: { kind: msg.kind, name: msg.name || "" },
        });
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
          syncPocketCaption("user", msg.text || "");
          if (currentMode !== "NAVIGATION" && activeSources.size === 0) {
            setCompanionActivity(
              msg.final ? "SEARCHING" : "LISTENING",
              msg.final ? "Researching answer..." : "Hearing your question..."
            );
          }
        } else {
          modelCaptionText.textContent = msg.text || "";
          syncPocketCaption("model", msg.text || "");
        }
        break;

      case "turn_complete":
        if (msg.epoch < currentEpoch) return;
        completedUtterances.add(msg.utterance_id);
        logEvent(`turn_complete epoch=${msg.epoch} utt=${msg.utterance_id} audio=${msg.audio_ms}ms`, {
          event: "turn_complete",
          data: { audio_ms: msg.audio_ms },
        });
        maybeReportDrained(msg.epoch, msg.utterance_id);
        break;

      case "preference_updated":
        updatePreferenceUI(msg.preference, msg.trigger_text);
        logEvent(`preference_updated: ${msg.preference?.summary || "reset"}`, {
          event: "preference_updated",
        });
        break;

      case "sim_state":
        updateStepUI(msg.step, msg.state);
        if (msg.state === "idle") {
          sessionStarted = false;
        }
        logEvent(`sim_state=${msg.state} route=${msg.route} step=${msg.step}`, {
          event: "sim_state",
          data: { state: msg.state, step: msg.step },
        });
        break;

      case "error":
        logEvent(`ERROR [${msg.code}] fatal=${msg.fatal}: ${msg.message}`, {
          event: "server_error",
          data: { code: msg.code, fatal: msg.fatal },
        });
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

  if (btnSourceLiveGps) {
    btnSourceLiveGps.addEventListener("click", () => setSelectedSource("live_gps", true));
  }
  if (btnSourceSimulator) {
    btnSourceSimulator.addEventListener("click", () => setSelectedSource("simulator", true));
  }

  if (btnMobileView) {
    btnMobileView.addEventListener("click", () => setMobileWalkViewActive(true, true));
  }
  if (btnMobileOpenDashboard) {
    btnMobileOpenDashboard.addEventListener("click", () => setMobileWalkViewActive(false, true));
  }
  if (btnMobileStartStop) {
    btnMobileStartStop.addEventListener("click", () => handleMobileStartStopClick());
  }
  if (btnMobileDimScreen) {
    btnMobileDimScreen.addEventListener("click", () => enterMobileDimScreen());
  }
  if (mobileDimOverlay) {
    mobileDimOverlay.addEventListener("click", () => exitMobileDimScreen(true));
    mobileDimOverlay.addEventListener("keydown", (evt) => {
      if (evt.key === "Enter" || evt.key === " " || evt.key === "Escape") {
        evt.preventDefault();
        exitMobileDimScreen(true);
      }
    });
  }

  if (btnPocketMode) {
    btnPocketMode.addEventListener("click", () => enterPocketMode());
  }
  if (btnExitPocketMode) {
    btnExitPocketMode.addEventListener("click", () => exitPocketMode());
  }

  if (btnPocketPauseMute) {
    btnPocketPauseMute.addEventListener("click", async () => {
      const isPausedOrMuted = currentSimState === "paused" || !handsFreeEnabled;
      if (!isPausedOrMuted) {
        // Pause walk & mute hands-free mic
        userInitiatedStop = true;
        cancelWsReconnect();
        stopWsHeartbeat();
        stopLiveGpsWatch();
        sendJson({ type: "control", action: "pause" });
        stopLocalAudioPlayback(null);
        handsFreeEnabled = false;
        micSampleQueue = [];
        if (btnHandsFree) {
          btnHandsFree.classList.remove("handsfree-on");
          btnHandsFree.querySelector(".btn-title").textContent = "Hands-Free Voice: OFF";
          btnHandsFree.querySelector(".btn-sub").textContent = "Using Hold to Talk (PTT) fallback";
        }
        currentSimState = "paused";
        simStateLabel.textContent = "State: paused";
        btnPause.disabled = true;
        updateMicStatusUI();
        syncPocketModeUI();
        logEvent("Pocket Mode: Paused walk & muted mic", { event: "pocket_pause_mute" });
      } else {
        // Resume walk & unmute hands-free mic (fire all iOS-gated APIs synchronously before any await)
        userInitiatedStop = false;
        cancelWsReconnect();
        wsReconnectAttempts = 0;
        handsFreeEnabled = true;
        if (btnHandsFree) {
          btnHandsFree.classList.add("handsfree-on");
          btnHandsFree.querySelector(".btn-title").textContent = "Hands-Free Voice: ON";
          btnHandsFree.querySelector(".btn-sub").textContent = "Speak naturally anytime to barge in & ask Q&A";
        }
        const { playbackPromise, micPromise } = kickoffUserGesturePermissions({ withWakeLock: true });
        await Promise.allSettled([playbackPromise, micPromise]);
        if (micCtx && micCtx.state === "suspended") {
          await micCtx.resume().catch(() => {});
        }
        connectWebSocketAndPlay();
        currentSimState = "playing";
        simStateLabel.textContent = "State: playing";
        btnPause.disabled = !wsConnected;
        updateMicStatusUI();
        syncPocketModeUI();
        logEvent("Pocket Mode: Resumed walk & unmuted mic", { event: "pocket_resume_unmute" });
      }
    });
  }

  btnPlay.addEventListener("click", async () => {
    userInitiatedStop = false;
    cancelWsReconnect();
    wsReconnectAttempts = 0;
    const { playbackPromise, micPromise } = kickoffUserGesturePermissions({ withWakeLock: false });
    await Promise.allSettled([playbackPromise, micPromise]);
    if (micCtx && micCtx.state === "suspended") {
      await micCtx.resume().catch(() => {});
    }
    connectWebSocketAndPlay();
  });

  btnPause.addEventListener("click", () => {
    userInitiatedStop = true;
    cancelWsReconnect();
    stopWsHeartbeat();
    stopLiveGpsWatch();
    sendJson({ type: "control", action: "pause" });
    if (selectedSource === "live_gps") {
      updateStepUI(0, "paused");
    }
    logEvent("Clicked Pause", { event: "pause" });
  });

  btnNav.addEventListener("click", async () => {
    await ensurePlaybackContext();
    navTriggeredAt = performance.now();
    navPendingFirstAudio = true;
    metricNavFirstMs.textContent = "...";
    sendJson({ type: "control", action: "force_nav" });
    logEvent("Clicked Trigger Nav Interrupt -> sent force_nav", { event: "force_nav" });
  });

  btnReset.addEventListener("click", () => {
    userInitiatedStop = true;
    cancelWsReconnect();
    stopWsHeartbeat();
    wsReconnectAttempts = 0;
    resetLiveGpsState();
    flushTelemetryOverWs();
    activeSessionId = null;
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
    gpsReadout.textContent =
      selectedSource === "live_gps" ? "GPS idle · Tap Play Walk" : "Heading --° · -- m/s";
    if (contextLocation) {
      contextLocation.textContent =
        selectedSource === "live_gps"
          ? "Live GPS · Ready to walk anywhere"
          : "Pagoda Street · Chinatown, Singapore";
    }
    userCaptionText.textContent = "Just speak naturally anytime (or hold PTT) to ask questions or steer your guide.";
    modelCaptionText.textContent = 'Reset complete. Click "Play Walk" to start again.';
    syncPocketCaption("model", modelCaptionText.textContent);
    narrationLabel.textContent = "Reset";
    setCompanionActivity(
      "COMPANION",
      selectedSource === "live_gps" ? "Live GPS · Reset" : "Chinatown, Singapore · Reset"
    );
    updateStepUI(0, "idle");
    updateMapCandidates([]);
    if (gMapsReady) {
      if (gWalkedTrailLine) gWalkedTrailLine.setPath([]);
      if (gWedgePolygon) gWedgePolygon.setPath([]);
    } else {
      renderFallbackMap();
    }
    sendJson({ type: "control", action: "reset" });
    logEvent("Clicked Reset", { event: "reset" });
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
    syncPocketModeUI();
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

  function copyTextWithFeedback(text, onDone) {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
      navigator.clipboard.writeText(text).then(
        () => onDone(),
        () => {
          fallbackCopyText(text);
          onDone();
        }
      );
    } else {
      fallbackCopyText(text);
      onDone();
    }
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
      copyTextWithFeedback(logLines.join("\n"), flashCopiedState);
    });
  }

  if (btnPastSessions) {
    btnPastSessions.addEventListener("click", openSessionsModal);
  }
  if (btnRefreshSessions) {
    btnRefreshSessions.addEventListener("click", loadPastSessions);
  }
  if (btnCloseSessions) {
    btnCloseSessions.addEventListener("click", closeSessionsModal);
  }
  if (sessionsModal) {
    sessionsModal.addEventListener("click", (evt) => {
      if (evt.target === sessionsModal) {
        closeSessionsModal();
      }
    });
  }
  if (btnDownloadSessionJson) {
    btnDownloadSessionJson.addEventListener("click", () => downloadSelectedSessionJson());
  }
  if (btnCopySessionLog) {
    btnCopySessionLog.addEventListener("click", () => {
      if (!selectedPastSessionLogText) return;
      copyTextWithFeedback(selectedPastSessionLogText, () => {
        if (!btnCopySessionLogLabel) return;
        btnCopySessionLog.classList.add("copied");
        btnCopySessionLogLabel.textContent = "Copied ✓";
        if (copySessionLogResetTimer) clearTimeout(copySessionLogResetTimer);
        copySessionLogResetTimer = setTimeout(() => {
          btnCopySessionLog.classList.remove("copied");
          btnCopySessionLogLabel.textContent = "Copy Log";
          copySessionLogResetTimer = null;
        }, 1500);
      });
    });
  }

  document.addEventListener("keydown", (evt) => {
    if (evt.key === "Escape" && sessionsModal && !sessionsModal.hidden) {
      closeSessionsModal();
    }
  });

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
    syncPocketCaption("user", "Listening...");
    sendJson({ type: "ptt", state: "down" });
    logEvent("PTT down -> streaming 16 kHz PCM", { event: "ptt_down" });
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
    logEvent("PTT up -> awaiting Gemini response", { event: "ptt_up" });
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
  window.addEventListener("pagehide", flushTelemetryViaBeacon);
  window.addEventListener("beforeunload", flushTelemetryViaBeacon);

  function resolveInitialViewMode() {
    const pathname = (window.location.pathname || "/").replace(/\/+$/, "") || "/";
    const params = new URLSearchParams(window.location.search || "");
    const viewParam = (params.get("view") || "").trim().toLowerCase();

    if (pathname === "/walk" || viewParam === "mobile") {
      return "mobile";
    }
    if (pathname === "/dev" || viewParam === "dev") {
      return "dev";
    }
    const isMobileViewport = Boolean(
      window.matchMedia && window.matchMedia("(max-width: 768px)").matches
    );
    return isMobileViewport ? "mobile" : "dev";
  }

  // Apply default Live GPS mode UI state + route initial view (/walk, /dev, ?view=, or <=768px)
  setSelectedSource(selectedSource, false);
  const initialViewMode = resolveInitialViewMode();
  setMobileWalkViewActive(initialViewMode === "mobile", false);
  bootstrapConfigAndMap();
})();
