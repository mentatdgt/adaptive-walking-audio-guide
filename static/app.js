/**
 * Adaptive Walking Audio Guide — Phase 1 Audio-Interrupt & PTT Proof UI
 *
 * - 24 kHz mono signed 16-bit LE PCM playback with ~100 ms initial lead
 * - Instant audio_clear flush (15 ms GainNode fade + stop/disconnect + two-tone chime)
 * - Strict epoch gating: drops any audio or transcript with epoch < currentEpoch
 * - Push-to-Talk microphone capture resampled cleanly to 16 kHz mono Int16 LE PCM
 */

(() => {
  "use strict";

  const OUT_SAMPLE_RATE = 24000;
  const IN_SAMPLE_RATE = 16000;
  const PLAYBACK_LEAD_S = 0.1;

  // DOM Elements
  const modeBanner = document.getElementById("modeBanner");
  const modeLabel = document.getElementById("modeLabel");
  const modeReason = document.getElementById("modeReason");
  const connPill = document.getElementById("connPill");
  const modelPill = document.getElementById("modelPill");
  const micStatus = document.getElementById("micStatus");

  const btnStart = document.getElementById("btnStart");
  const btnNav = document.getElementById("btnNav");
  const btnPtt = document.getElementById("btnPtt");
  const btnReset = document.getElementById("btnReset");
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
  let playbackCtx = null;
  let masterGain = null;
  let nextStartTime = 0;

  let currentEpoch = 0;
  let lastUtteranceId = "";
  let currentMode = "STORYTELLING";
  let activeNarrationKind = "";

  const activeSources = new Set();
  const startedUtterances = new Set();
  const completedUtterances = new Set();
  const drainedUtterances = new Set();
  const utteranceLastSource = new Map();

  // Latency measurement state
  let navTriggeredAt = null;
  let navPendingFirstAudio = false;

  // Mic / PTT State
  let micStream = null;
  let micCtx = null;
  let micNode = null;
  let isPttDown = false;
  let micSampleQueue = [];
  const MIC_CHUNK_SAMPLES = 1600; // 100 ms at 16 kHz

  function logEvent(message) {
    const now = new Date();
    const ts = now.toTimeString().slice(0, 8) + "." + String(now.getMilliseconds()).padStart(3, "0");
    eventLog.textContent += `[${ts}] ${message}\n`;
    if (eventLog.textContent.length > 14000) {
      eventLog.textContent = eventLog.textContent.slice(-10000);
    }
    eventLog.scrollTop = eventLog.scrollHeight;
  }

  function setConnectionStatus(label, stateClass = "") {
    connPill.textContent = label;
    connPill.className = "pill" + (stateClass ? ` ${stateClass}` : "");
  }

  function setModeUI(mode, reason) {
    currentMode = mode;
    modeLabel.textContent = mode;
    modeReason.textContent = reason || "";
    if (mode === "NAVIGATION") {
      modeBanner.classList.remove("mode-storytelling");
      modeBanner.classList.add("mode-navigation");
    } else {
      modeBanner.classList.remove("mode-navigation");
      modeBanner.classList.add("mode-storytelling");
    }
  }

  function updatePreferenceUI(pref, triggerText) {
    if (!pref) return;
    const preferred = pref.preferred_categories || [];
    const excluded = pref.excluded_categories || [];
    if (preferred.length === 0 && excluded.length === 0 && !pref.summary) {
      prefBadge.textContent = "Default (all Chinatown POIs)";
      prefBadge.classList.remove("pref-adapted");
      prefTrigger.textContent = "Say a preference via PTT to adapt live";
      return;
    }
    const parts = [];
    if (preferred.length > 0) parts.push(`Prefer: ${preferred.join(", ")}`);
    if (excluded.length > 0) parts.push(`Skip: ${excluded.join(", ")}`);
    prefBadge.textContent = pref.summary || parts.join(" · ");
    prefBadge.classList.add("pref-adapted");
    if (triggerText) {
      prefTrigger.textContent = `Trigger: "${triggerText}"`;
    }
  }

  function sendJson(payload) {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify(payload));
    }
  }

  // =========================================================================
  // Playback Audio Engine (24 kHz Mono Signed 16-bit LE PCM)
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

      if (reason === "ptt") {
        osc.frequency.setValueAtTime(620, now);
        osc.frequency.setValueAtTime(840, now + 0.038);
      } else {
        // Distinct alert chime for navigation barge-in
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
    } catch (_) {
      // Non-fatal chime error
    }
  }

  function handleAudioClear(msg) {
    const prevUtterance = lastUtteranceId;
    if (msg.epoch > currentEpoch) {
      currentEpoch = msg.epoch;
    }
    telemetryEpoch.textContent = String(currentEpoch);

    const t0 = performance.now();

    if (playbackCtx && masterGain) {
      const oldGain = masterGain;
      const oldSources = Array.from(activeSources);
      activeSources.clear();
      utteranceLastSource.clear();
      nextStartTime = 0;

      // Immediately swap in a fresh GainNode at 1.0 for the new epoch
      masterGain = playbackCtx.createGain();
      masterGain.gain.setValueAtTime(1.0, playbackCtx.currentTime);
      masterGain.connect(playbackCtx.destination);

      // Smooth 15 ms ramp down on old gain, then stop & disconnect old sources
      const now = playbackCtx.currentTime;
      oldGain.gain.cancelScheduledValues(now);
      oldGain.gain.setValueAtTime(Math.max(oldGain.gain.value, 0.0001), now);
      oldGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.015);

      for (const src of oldSources) {
        src.onended = null;
        try {
          src.stop(now + 0.016);
        } catch (_) {}
      }
      setTimeout(() => {
        for (const src of oldSources) {
          try {
            src.disconnect();
          } catch (_) {}
        }
        try {
          oldGain.disconnect();
        } catch (_) {}
      }, 30);

      playInterruptChime(msg.reason);
    }

    const clearMs = performance.now() - t0;
    const clearRounded = Math.max(0, Math.round(clearMs * 10) / 10);
    metricClearMs.textContent = `${clearRounded} ms`;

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
      logEvent(`playback drained epoch=${epoch} utt=${utteranceId}`);
    }
  }

  function schedulePcmChunk(msg) {
    if (msg.epoch < currentEpoch) {
      return; // Strict epoch gate: drop stale audio
    }
    if (!playbackCtx || !masterGain) return;

    if (msg.epoch > currentEpoch) {
      currentEpoch = msg.epoch;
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

    // Measure honest Interrupt -> First Nav Audio latency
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
      maybeReportDrained(msg.epoch, msg.utterance_id);
    };

    source.start(startAt);
  }

  // =========================================================================
  // Push-to-Talk Microphone Capture (16 kHz Mono Signed 16-bit LE PCM)
  // =========================================================================

  function resampleTo16k(float32Input, sourceRate) {
    if (sourceRate === IN_SAMPLE_RATE) {
      return float32Input;
    }
    const ratio = sourceRate / IN_SAMPLE_RATE;
    const outLength = Math.floor(float32Input.length / ratio);
    const output = new Float32Array(outLength);
    for (let i = 0; i < outLength; i++) {
      const srcIdx = i * ratio;
      const idx0 = Math.floor(srcIdx);
      const idx1 = Math.min(idx0 + 1, float32Input.length - 1);
      const frac = srcIdx - idx0;
      output[i] = float32Input[idx0] * (1 - frac) + float32Input[idx1] * frac;
    }
    return output;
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
    }
  }

  function handleMicSamples(float32Chunk, sourceRate) {
    if (!isPttDown || !wsConnected) return;
    const resampled = resampleTo16k(float32Chunk, sourceRate);
    for (let i = 0; i < resampled.length; i++) {
      micSampleQueue.push(resampled[i]);
    }
    if (micSampleQueue.length >= MIC_CHUNK_SAMPLES) {
      flushMicQueue(false);
    }
  }

  async function initMicrophoneUpfront() {
    if (micStream) return true;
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

      micStatus.textContent = `Mic: Ready (${micCtx.sampleRate} Hz -> 16 kHz)`;
      micStatus.className = "mic-status mic-ready";
      logEvent(`Microphone ready at ${micCtx.sampleRate} Hz`);
      return true;
    } catch (err) {
      micStatus.textContent = "Mic: Permission denied";
      micStatus.className = "mic-status";
      logEvent(`Mic error: ${err.message || err}`);
      return false;
    }
  }

  // =========================================================================
  // WebSocket Wire Handler
  // =========================================================================

  function connectWebSocketAndStart() {
    if (ws && (ws.readyState === WebSocket.OPEN || ws.readyState === WebSocket.CONNECTING)) {
      if (ws.readyState === WebSocket.OPEN) {
        sendJson({ type: "start", route: "chinatown" });
      }
      return;
    }

    const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
    const wsUrl = `${proto}//${window.location.host}/ws`;
    setConnectionStatus("CONNECTING");
    logEvent(`Connecting to ${wsUrl}`);

    ws = new WebSocket(wsUrl);

    ws.onopen = () => {
      wsConnected = true;
      setConnectionStatus("CONNECTED", "pill-connected");
      btnNav.disabled = false;
      btnPtt.disabled = false;
      btnReset.disabled = false;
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
      wsConnected = false;
      isPttDown = false;
      btnPtt.classList.remove("ptt-active");
      setConnectionStatus("DISCONNECTED");
      btnNav.disabled = true;
      btnPtt.disabled = true;
      btnReset.disabled = true;
      logEvent("WebSocket closed");
    };
  }

  function handleServerMessage(msg) {
    switch (msg.type) {
      case "session_ready":
        modelPill.textContent = `model: ${msg.model || "--"}`;
        telemetryRun.textContent = msg.run_id || "--";
        logEvent(`session_ready model=${msg.model} run=${msg.run_id} route=${msg.route}`);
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
        lastUtteranceId = msg.utterance_id;
        telemetryEpoch.textContent = String(currentEpoch);
        telemetryUtterance.textContent = msg.utterance_id;
        narrationLabel.textContent = `${(msg.kind || "").toUpperCase()} · ${msg.name || ""}`;
        if (msg.kind !== "qa") {
          modelCaptionText.textContent = "...";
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
          return; // Strict epoch gate: drop stale transcripts
        }
        if (msg.role === "user") {
          userCaptionText.textContent = msg.text || "";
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

  btnStart.addEventListener("click", async () => {
    await ensurePlaybackContext();
    await initMicrophoneUpfront();
    connectWebSocketAndStart();
  });

  btnNav.addEventListener("click", async () => {
    await ensurePlaybackContext();
    navTriggeredAt = performance.now();
    navPendingFirstAudio = true;
    metricNavFirstMs.textContent = "...";
    sendJson({ type: "control", action: "force_nav" });
    logEvent("Clicked Trigger Navigation Interrupt -> sent force_nav");
  });

  btnReset.addEventListener("click", () => {
    navTriggeredAt = null;
    navPendingFirstAudio = false;
    metricClearMs.textContent = "-- ms";
    metricNavFirstMs.textContent = "-- ms";
    userCaptionText.textContent = 'Hold "Hold to Talk (PTT)" to speak to the guide.';
    modelCaptionText.textContent = 'Reset complete. Click "Start Audio Test" to run again.';
    narrationLabel.textContent = "Reset";
    sendJson({ type: "control", action: "reset" });
    logEvent("Clicked Reset");
  });

  btnClearLog.addEventListener("click", () => {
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
    micStatus.textContent = "Mic: TRANSMITTING (PTT)";
    micStatus.className = "mic-status mic-live";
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
    micStatus.textContent = micCtx
      ? `Mic: Ready (${micCtx.sampleRate} Hz -> 16 kHz)`
      : "Mic: Ready";
    micStatus.className = "mic-status mic-ready";
    sendJson({ type: "ptt", state: "up" });
    logEvent("PTT up -> awaiting Gemini response");
  }

  // Pointer events cover mouse + touch cleanly across desktop Chrome and mobile browsers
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
})();
