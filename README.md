# Adaptive Walking Audio Guide

**Live Demo (Cloud Run):** https://adaptive-walking-audio-guide-zg7humcr2a-as.a.run.app  
**Target Award:** Best use of Gemini Audio

A hands-free, direction-aware urban audio companion for walking through Chinatown, Singapore. It streams continuous bidirectional PCM audio with **Gemini 4 Live**, projects a forward directional vector wedge into Google Places so narration stays anchored to what is ahead of you, supports natural hands-free voice barge-in with sub-millisecond audio flush, and adapts both route focus and spoken directions in real time.

## Why This Showcases Gemini 4 Live Audio

- **Continuous Bidirectional PCM Streaming:** Streams native 48 kHz AEC-cleaned microphone audio (resampled continuously to 16 kHz mono Int16 LE PCM) in and plays 24 kHz mono Int16 LE PCM audio out via Web Audio API (`gemini-4-live` primary, automatic fallback to `gemini-3.8-live`), using the calm `Vindemiatrix` studio voice.
- **Natural Hands-Free Barge-In:** Confirmed 20 ms local speech onset stops local speaker playback in `~0.1 ms` (eliminating acoustic bleed), while Gemini Live's native Server VAD (`START_OF_ACTIVITY_INTERRUPTS`) remains the single authority for server-side `audio_clear`, monotonic epoch gating, and `discard_superseded_turn`, with Push-to-Talk (`audio_stream_end=True`) as an optional fallback.
- **Google Search Grounded, Walker-Relative Q&A:** Combines `google_search` grounding with buffered `[CONTEXT UPDATE]` live street, heading, and nearby-Places snapshots so spoken questions get concise, zero-fluff answers in meters with body-relative directions (*"keep walking straight for 40 meters"*, *"turn left"*, *"ahead on your right"*).
- **Voice-Steered Preferences:** Spoken cues (e.g., *"Skip the temples today — focus on street food and cafes"*) are extracted from finalized user transcripts, applied immediately to `VectorEngine` candidate ranking, and persisted asynchronously to Cloud Firestore.
- **Dual-Mode Storytelling vs. Opt-In Navigation:** Keeps ambient narration uninterrupted in `STORYTELLING` mode (`[WALK INTRO]`, `[POI STORY]`) while allowing explicit `NAVIGATION` alerts (`force_nav`) to preempt active speech with a crisp 1-sentence safety cue.

## Architecture

```mermaid
flowchart LR
    subgraph Client["Mobile Browser Client"]
        Audio["Web Audio 48kHz AEC -> 16kHz In / 24kHz Out + 20ms Local Flush"]
        MapUI["Google Maps Split-Screen Dashboard + Live Telemetry"]
    end

    WS["FastAPI WebSocket /ws"]

    subgraph Backend["WalkSession Orchestrator"]
        Vector["VectorEngine: 60m ±35° Forward Wedge"]
        Places["Google Places API (New) searchNearby"]
        Store["Async Cloud Firestore Checkpointing"]
    end

    Gemini["Gemini 4 Live Audio (Vindemiatrix) + google_search Grounding"]

    Audio <-->|"PCM / audio_clear / Transcripts"| WS
    MapUI <-->|"Position / Wedge / POI Telemetry"| WS
    WS <--> Vector
    Vector --> Places
    Vector --> Store
    WS <-->|"16kHz In / 24kHz Out + Server VAD"| Gemini
```

## Key Technical Highlights

### Direction-Aware Forward Vector Buffer vs. Static Radius
Static radius geofences trigger irrelevant landmarks behind the walker or on parallel streets. `VectorEngine` projects a **60 m, ±35° forward directional wedge** along the walker's heading, re-queries Google Places API (New) `places:searchNearby` (80 m radius, strict field mask) only after **45 m displacement** or a **>45° heading shift**, and ranks unseen, non-excluded POIs by voice-preferred category, proximity, and straight-ahead alignment.

### Epoch-Gated Turn Lifecycle & Single-Authority Server VAD
Every preemption increments a monotonic `epoch` so stale audio chunks or transcripts where `epoch < currentEpoch` are dropped on both server and client. On the browser, native 48 kHz capture preserves WebRTC acoustic echo cancellation while a 20 ms VAD stops local playback in `~0.1 ms` on confirmed speech onset; on the server, `GuideSession` keeps Gemini Server VAD as the single turn authority, gates superseded turns strictly until server `interrupted` or `turn_complete`, and flushes buffered GPS/Places `[CONTEXT UPDATE]` snapshots cleanly at turn boundaries.

### Deterministic 24-Step Chinatown Singapore Simulator
Built for reliable indoor hackathon demos without GPS drift: `ChinatownSimulator` (`route="chinatown"`) interpolates 24 deterministic steps (`2.8 s` ticks) from **Pagoda Street** past **Sri Mariamman Temple**, across **Sago Street / South Bridge Road**, past **Buddha Tooth Relic Temple**, and into **Maxwell Food Centre**. Includes offline fallback POIs and an automatic HTML5 Canvas vector radar if `GOOGLE_MAPS_JS_API_KEY` is omitted.

## Quick Start

### 1. Local Development

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

export GEMINI_API_KEY="your-gemini-api-key"
export GOOGLE_PLACES_API_KEY="your-places-api-key"
export GOOGLE_MAPS_JS_API_KEY="your-maps-js-api-key"

uvicorn app.main:app --host 0.0.0.0 --port 8080 --workers 1
```

Open `http://localhost:8080` in Chrome/Safari with wired headphones, grant microphone permission, and click **Play Walk** to test hands-free barge-in, voice preference steering, and **Force Nav Alert**.

### 2. Run Tests

```bash
pytest -q
```

### 3. Docker

```bash
docker build -t adaptive-walking-audio-guide .
docker run --rm -p 8080:8080 \
  -e GEMINI_API_KEY="$GEMINI_API_KEY" \
  -e GOOGLE_PLACES_API_KEY="$GOOGLE_PLACES_API_KEY" \
  -e GOOGLE_MAPS_JS_API_KEY="$GOOGLE_MAPS_JS_API_KEY" \
  adaptive-walking-audio-guide
```

### 4. Deploy to Google Cloud Run (`asia-southeast1`)

```bash
gcloud run deploy adaptive-walking-audio-guide \
  --source . \
  --region asia-southeast1 \
  --allow-unauthenticated \
  --timeout=3600 \
  --min-instances=1 \
  --max-instances=1 \
  --set-env-vars="GEMINI_LIVE_MODEL=gemini-4-live,GOOGLE_MAPS_JS_API_KEY=$GOOGLE_MAPS_JS_API_KEY,GOOGLE_CLOUD_PROJECT=$GOOGLE_CLOUD_PROJECT" \
  --set-secrets="GEMINI_API_KEY=GEMINI_API_KEY:latest,GOOGLE_PLACES_API_KEY=GOOGLE_PLACES_API_KEY:latest"
```

### Environment Variables

| Variable | Required | Default | Purpose |
| --- | --- | --- | --- |
| `GEMINI_API_KEY` | Yes | — | Server-side Gemini Live API key (never exposed to browser) |
| `GOOGLE_PLACES_API_KEY` | Recommended | `""` | Server-side Google Places API (New) key; falls back to Chinatown POIs if unset |
| `GOOGLE_MAPS_JS_API_KEY` | Optional | `""` | Browser Maps JS key exposed via `/api/config`; falls back to Canvas radar if unset |
| `GEMINI_LIVE_MODEL` | Optional | `gemini-4-live` | Primary Gemini Live model (`gemini-3.8-live` automatic fallback) |
| `GEMINI_LIVE_VOICE` | Optional | `Vindemiatrix` | Prebuilt Gemini Live studio voice name |
| `GOOGLE_CLOUD_PROJECT` | Optional | — | GCP project for async Cloud Firestore checkpoints (in-memory fallback offline) |
| `LOG_LEVEL` | Optional | `INFO` | Python logging verbosity |

## Repository Layout

```text
.
├── app/
│   ├── main.py             # FastAPI app (/, /health, /api/config, WS /ws)
│   ├── session.py          # WalkSession orchestrator, preference parser & location buffer
│   ├── gemini_live.py      # Gemini 4 Live bridge, server VAD, grounding & epoch gating
│   ├── vector_engine.py    # 60 m ±35° forward wedge geometry & preference-aware ranking
│   ├── places_client.py    # Async Google Places API (New) places:searchNearby client
│   ├── simulator.py        # Deterministic 24-step Chinatown, Singapore mock GPS route
│   ├── firestore_store.py  # Async Cloud Firestore checkpointer with in-memory fallback
│   └── schemas.py          # Locked Pydantic v2 wire protocol, constants & protocols
├── static/
│   ├── index.html          # Split-screen mobile/desktop guide & telemetry dashboard
│   ├── app.js              # Web Audio 48kHz AEC/16k/24k PCM engine, 20ms VAD & Maps UI
│   └── styles.css          # Responsive dashboard styling
├── tests/
│   ├── test_phase1_smoke.py
│   └── test_phase2_core.py
├── Dockerfile              # Python 3.12-slim single-worker Cloud Run container
├── requirements.txt
└── LICENSE                 # MIT License
```

## License

Released under the [MIT License](LICENSE).
