"""Phase 1 smoke tests: health, secret hygiene, schemas, LiveConnectConfig, epoch gating, and orchestrator."""

from __future__ import annotations

import asyncio
import base64
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import pytest
from fastapi.testclient import TestClient

from app.gemini_live import GuideSession, build_live_connect_config
from app.main import app
from app.schemas import (
    AUDIO_IN_RATE_HZ,
    AUDIO_OUT_RATE_HZ,
    CLIENT_MESSAGE_ADAPTER,
    FILLER_IDLE_S,
    PLACES_FIELD_MASK,
    PLACES_INCLUDED_TYPES,
    PLACES_QUERY_DISPLACEMENT_M,
    PLACES_SEARCH_RADIUS_M,
    PLACES_TIMEOUT_S,
    SERVER_EVENT_ADAPTER,
    SIM_TICK_S,
    TOTAL_STEPS,
    WEDGE_HALF_ANGLE_DEG,
    WEDGE_REACH_M,
    AudioClearEvent,
    AudioEvent,
    AudioMode,
    Candidate,
    ControlMessage,
    GuideSessionProtocol,
    ModeEvent,
    NarrationKind,
    NarrationStartEvent,
    NavEvent,
    PlacesStatus,
    PlaybackMessage,
    PlaybackState,
    POI,
    PositionFix,
    PreferenceUpdatedEvent,
    PttMessage,
    ServerEvent,
    SessionCheckpoint,
    SimState,
    StartMessage,
    TranscriptEvent,
    TurnCompleteEvent,
    UserPreference,
)
from app.session import WalkSession, extract_preference_update


class FakeLiveSession:
    """Minimal stub for google-genai AsyncSession used in deterministic unit tests."""

    def __init__(self) -> None:
        self.client_contents: list[dict[str, Any]] = []
        self.realtime_inputs: list[dict[str, Any]] = []

    async def send_client_content(self, **kwargs: Any) -> None:
        self.client_contents.append(kwargs)

    async def send_realtime_input(self, **kwargs: Any) -> None:
        self.realtime_inputs.append(kwargs)


def _drain_queue(guide: GuideSession) -> list[ServerEvent]:
    events: list[ServerEvent] = []
    while not guide._event_queue.empty():
        ev = guide._event_queue.get_nowait()
        if ev is not None:
            events.append(ev)
    return events


def _make_server_content(
    *,
    pcm_bytes: bytes | None = None,
    output_text: str | None = None,
    output_finished: bool = False,
    input_text: str | None = None,
    input_finished: bool = False,
    turn_complete: bool = False,
    interrupted: bool = False,
) -> SimpleNamespace:
    model_turn = None
    if pcm_bytes is not None:
        model_turn = SimpleNamespace(
            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=pcm_bytes))]
        )
    output_tx = (
        SimpleNamespace(text=output_text, finished=output_finished)
        if output_text is not None or output_finished
        else None
    )
    input_tx = (
        SimpleNamespace(text=input_text, finished=input_finished)
        if input_text is not None or input_finished
        else None
    )
    return SimpleNamespace(
        model_turn=model_turn,
        output_transcription=output_tx,
        input_transcription=input_tx,
        turn_complete=turn_complete,
        interrupted=interrupted,
    )


def test_health_and_config_leak_zero_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "SUPER_SECRET_GEMINI_KEY")
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", "SUPER_SECRET_PLACES_KEY")
    monkeypatch.setenv("GOOGLE_MAPS_JS_API_KEY", "PUBLIC_BROWSER_MAPS_KEY")
    monkeypatch.setenv("GEMINI_LIVE_MODEL", "gemini-4-live")

    client = TestClient(app)

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok", "model_default": "gemini-4-live"}

    config_resp = client.get("/api/config")
    assert config_resp.status_code == 200
    body_text = config_resp.text
    assert "SUPER_SECRET_GEMINI_KEY" not in body_text
    assert "SUPER_SECRET_PLACES_KEY" not in body_text
    assert "GEMINI_API_KEY" not in body_text
    assert "GOOGLE_PLACES_API_KEY" not in body_text

    payload = config_resp.json()
    assert payload["maps_js_api_key"] == "PUBLIC_BROWSER_MAPS_KEY"
    assert payload["model_default"] == "gemini-4-live"
    assert payload["config"]["wedge_reach_m"] == WEDGE_REACH_M
    assert payload["config"]["audio_out_rate_hz"] == AUDIO_OUT_RATE_HZ
    assert payload["config"]["audio_in_rate_hz"] == AUDIO_IN_RATE_HZ

    # Static UI endpoints serve cleanly
    assert client.get("/").status_code == 200
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200


def test_locked_constants_and_schema_contracts() -> None:
    assert WEDGE_REACH_M == 60.0
    assert WEDGE_HALF_ANGLE_DEG == 35.0
    assert PLACES_SEARCH_RADIUS_M == 80.0
    assert PLACES_QUERY_DISPLACEMENT_M == 45.0
    assert PLACES_TIMEOUT_S == 2.0
    assert SIM_TICK_S == 2.8
    assert TOTAL_STEPS == 24
    assert FILLER_IDLE_S == 2.0
    assert AUDIO_OUT_RATE_HZ == 24000
    assert AUDIO_IN_RATE_HZ == 16000

    # Strict exclusions
    assert "place_of_worship" not in PLACES_INCLUDED_TYPES
    assert "editorialSummary" not in PLACES_FIELD_MASK

    # Internal models round-trip
    fix = PositionFix(
        step=1,
        total_steps=TOTAL_STEPS,
        segment=0,
        lat=1.2834,
        lon=103.8442,
        heading_deg=110.0,
        speed_mps=1.3,
        wedge=[[1.2834, 103.8442], [1.2836, 103.8447]],
    )
    poi = POI(
        id="poi_1",
        name="Sri Mariamman Temple",
        lat=1.2827,
        lon=103.8452,
        types=["hindu_temple"],
        primary_type="Hindu temple",
    )
    cand = Candidate(
        id=poi.id,
        name=poi.name,
        lat=poi.lat,
        lon=poi.lon,
        types=poi.types,
        distance_m=32.5,
        rel_bearing_deg=12.0,
        in_wedge=True,
        already_mentioned=False,
        excluded_by_preference=False,
        selected=True,
    )
    nav = NavEvent(step=8, kind="crossing", cue_hint="Check traffic", label="Sago St")
    ckpt = SessionCheckpoint(
        session_id="sess_1",
        run_id="run_1",
        checkpoint_rev=1,
        route="chinatown",
        step=fix.step,
        epoch=1,
        mode=AudioMode.STORYTELLING,
    )
    assert cand.selected is True
    assert nav.step == 8
    assert ckpt.mode == AudioMode.STORYTELLING
    assert SimState.playing == "playing"
    assert NarrationKind.nav == "nav"
    assert PlaybackState.drained == "drained"
    assert PlacesStatus.ok == "ok"

    # Wire protocol validation
    parsed_client = CLIENT_MESSAGE_ADAPTER.validate_python(
        {"type": "control", "action": "force_nav"}
    )
    assert isinstance(parsed_client, ControlMessage)
    parsed_server = SERVER_EVENT_ADAPTER.validate_python(
        {"type": "audio_clear", "epoch": 2, "reason": "force_nav"}
    )
    assert isinstance(parsed_server, AudioClearEvent)

    # Protocol conformance
    guide = GuideSession(api_key="test-key")
    assert isinstance(guide, GuideSessionProtocol)


def test_live_connect_config_clean_instantiation() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cfg = build_live_connect_config()

    assert len(caught) == 0, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert cfg.response_modalities is not None
    assert cfg.realtime_input_config is not None
    assert cfg.realtime_input_config.automatic_activity_detection is not None
    assert cfg.realtime_input_config.automatic_activity_detection.disabled is False
    assert cfg.tools is not None and len(cfg.tools) == 1
    assert cfg.tools[0].google_search is not None
    assert cfg.output_audio_transcription is not None
    assert cfg.input_audio_transcription is not None
    # Forbidden parameters must remain unset
    assert cfg.thinking_config is None
    assert cfg.enable_affective_dialog is None
    assert cfg.proactivity is None


def test_epoch_gating_mid_speech_drops_superseded_pcm() -> None:
    async def _run() -> None:
        guide = GuideSession(api_key="test-key")
        guide._session = FakeLiveSession()

        # Start narration in epoch 1
        utt1 = await guide.narrate_poi("Pagoda Street", poi_id="poi_pagoda")
        assert guide.epoch == 1
        assert guide.is_speaking_or_busy() is True  # awaiting_turn_start closes pre-chunk-1 gap

        events = _drain_queue(guide)
        assert isinstance(events[0], NarrationStartEvent)
        assert events[0].epoch == 1
        assert events[0].utterance_id == utt1

        # First PCM chunk arrives -> turn_open becomes True
        guide._handle_server_content(
            _make_server_content(pcm_bytes=b"\x01\x02" * 240, output_text="Welcome to Pagoda ")
        )
        assert guide.turn_open is True
        assert guide.awaiting_turn_start is False
        events = _drain_queue(guide)
        assert any(isinstance(e, AudioEvent) and e.epoch == 1 and e.utterance_id == utt1 for e in events)
        assert any(isinstance(e, TranscriptEvent) and e.role == "model" and e.epoch == 1 for e in events)

        # Navigation barge-in mid-speech!
        new_epoch, nav_utt = await guide.nav_interrupt("Pause for turning traffic.", reason="force_nav")
        assert new_epoch == 2
        assert nav_utt != utt1
        assert guide.discard_superseded_turn is True

        events = _drain_queue(guide)
        assert isinstance(events[0], AudioClearEvent)
        assert events[0].epoch == 2
        assert events[0].reason == "force_nav"
        assert isinstance(events[1], NarrationStartEvent)
        assert events[1].epoch == 2
        assert events[1].utterance_id == nav_utt

        # Late PCM + transcript from OLD turn MUST be dropped (never stamped with epoch=2!)
        guide._handle_server_content(
            _make_server_content(pcm_bytes=b"\x03\x04" * 240, output_text="Street shophouses...")
        )
        assert _drain_queue(guide) == []
        assert guide.discard_superseded_turn is True

        # Old turn interrupted boundary arrives -> clears discard gate without emitting turn_complete
        guide._handle_server_content(_make_server_content(interrupted=True))
        assert _drain_queue(guide) == []
        assert guide.discard_superseded_turn is False
        assert guide.turn_open is False

        # New nav turn audio & completion arrive -> emitted cleanly with epoch=2
        guide._handle_server_content(
            _make_server_content(
                pcm_bytes=b"\x05\x06" * 480,
                output_text="Crossing ahead at Sago Street.",
                turn_complete=True,
            )
        )
        events = _drain_queue(guide)
        audio_evs = [e for e in events if isinstance(e, AudioEvent)]
        tx_evs = [e for e in events if isinstance(e, TranscriptEvent)]
        done_evs = [e for e in events if isinstance(e, TurnCompleteEvent)]

        assert len(audio_evs) == 1
        assert audio_evs[0].epoch == 2
        assert audio_evs[0].utterance_id == nav_utt
        assert len(tx_evs) >= 1
        assert tx_evs[-1].text == "Crossing ahead at Sago Street."
        assert tx_evs[-1].final is True
        assert len(done_evs) == 1
        assert done_evs[0].epoch == 2
        assert done_evs[0].utterance_id == nav_utt
        assert done_evs[0].audio_ms == 20  # 960 bytes / 48 B/ms

    asyncio.run(_run())


def test_epoch_gating_when_idle_does_not_drop_new_nav_cue() -> None:
    async def _run() -> None:
        guide = GuideSession(api_key="test-key")
        guide._session = FakeLiveSession()
        assert guide.turn_open is False

        new_epoch, nav_utt = await guide.nav_interrupt("Watch the curb.", reason="force_nav")
        assert new_epoch == 2
        assert guide.discard_superseded_turn is False
        _drain_queue(guide)

        # Very first nav PCM chunk must pass straight through
        guide._handle_server_content(
            _make_server_content(pcm_bytes=b"\x10\x20" * 240, output_text="Watch the curb.")
        )
        events = _drain_queue(guide)
        audio_evs = [e for e in events if isinstance(e, AudioEvent)]
        assert len(audio_evs) == 1
        assert audio_evs[0].epoch == 2
        assert audio_evs[0].utterance_id == nav_utt

    asyncio.run(_run())


def test_ptt_preserves_user_transcription_while_discarding_superseded_model_turn() -> None:
    async def _run() -> None:
        guide = GuideSession(api_key="test-key")
        fake_session = FakeLiveSession()
        guide._session = fake_session

        await guide.narrate_poi("Temple Intro")
        guide._handle_server_content(_make_server_content(pcm_bytes=b"\x01\x02" * 120))
        _drain_queue(guide)
        assert guide.turn_open is True

        # User presses PTT fallback mid-speech
        epoch, ptt_utt = await guide.ptt_start()
        assert epoch == 2
        assert guide.discard_superseded_turn is True
        # Automatic VAD is enabled, so PTT must NOT send activity_start
        assert not any("activity_start" in req for req in fake_session.realtime_inputs)
        events = _drain_queue(guide)
        assert isinstance(events[0], AudioClearEvent)
        assert events[0].reason == "ptt"

        # User mic audio + input_transcription arrive while old turn still discarding
        await guide.send_mic(b"\x00\x01" * 160)
        assert any("audio" in req for req in fake_session.realtime_inputs)

        guide._handle_server_content(
            _make_server_content(
                pcm_bytes=b"\x99\x99" * 120,  # stale model audio -> MUST drop
                input_text="I've seen enough temples. Tell me about food instead.",
                input_finished=True,
            )
        )
        events = _drain_queue(guide)
        assert not any(isinstance(e, AudioEvent) for e in events)
        user_tx = [e for e in events if isinstance(e, TranscriptEvent) and e.role == "user"]
        assert len(user_tx) == 1
        assert user_tx[0].epoch == 2
        assert user_tx[0].utterance_id == ptt_utt
        assert user_tx[0].final is True

        await guide.ptt_end()
        assert any(req.get("audio_stream_end") is True for req in fake_session.realtime_inputs)

    asyncio.run(_run())


def test_preference_extractor_chinatown_demo_phrase() -> None:
    pref, changed = extract_preference_update(
        "I've seen enough temples. Tell me about food instead.",
        UserPreference(),
    )
    assert changed is True
    assert "hindu_temple" in pref.excluded_categories
    assert "buddhist_temple" in pref.excluded_categories
    assert "shinto_shrine" in pref.excluded_categories
    assert "food_court" in pref.preferred_categories
    assert "market" in pref.preferred_categories
    assert pref.summary != ""


def test_walk_session_orchestrator_idempotent_start_nav_return_and_preference() -> None:
    async def _run() -> None:
        emitted: list[ServerEvent] = []

        async def capture(ev: ServerEvent) -> None:
            emitted.append(ev)

        guide = GuideSession(api_key="test-key")
        fake_live = FakeLiveSession()

        async def fake_connect() -> str:
            guide._session = fake_live
            guide.active_model = "gemini-4-live"
            guide._running = True
            return guide.active_model

        guide.connect = fake_connect  # type: ignore[method-assign]

        session = WalkSession(send_event=capture, guide=guide)
        try:
            # 1. Start is idempotent
            await session.handle_message(StartMessage(route="chinatown"))
            await asyncio.sleep(0.02)
            first_run_id = session.checkpoint.run_id
            assert len(fake_live.client_contents) == 1

            await session.handle_message(StartMessage(route="chinatown"))
            await asyncio.sleep(0.02)
            assert session.checkpoint.run_id == first_run_id
            assert len(fake_live.client_contents) == 1  # No duplicate intro

            # 2. force_nav switches to NAVIGATION and returns to STORYTELLING after audio starts & drains
            await session.handle_message(ControlMessage(action="force_nav"))
            await asyncio.sleep(0.02)
            assert session.checkpoint.mode == AudioMode.NAVIGATION
            nav_epoch = session.guide.epoch
            nav_utt = session.guide.utterance_id

            await session.handle_message(
                PlaybackMessage(
                    epoch=nav_epoch,
                    utterance_id=nav_utt,
                    state=PlaybackState.started,
                    client_ms=250,
                )
            )
            await session.handle_message(
                PlaybackMessage(
                    epoch=nav_epoch,
                    utterance_id=nav_utt,
                    state=PlaybackState.drained,
                    client_ms=1200,
                )
            )
            assert session.checkpoint.mode == AudioMode.STORYTELLING

            # 3. PTT finalized transcript triggers PreferenceUpdatedEvent
            await session.handle_message(PttMessage(state="down"))
            guide._handle_server_content(
                _make_server_content(
                    input_text="I've seen enough temples. Tell me about food instead.",
                    input_finished=True,
                )
            )
            await asyncio.sleep(0.02)
            pref_events = [e for e in emitted if isinstance(e, PreferenceUpdatedEvent)]
            assert len(pref_events) == 1
            assert "buddhist_temple" in pref_events[0].preference.excluded_categories
            assert "food_court" in pref_events[0].preference.preferred_categories

            # 4. Reset mints fresh run_id and bumps epoch
            epoch_before_reset = session.guide.epoch
            await session.handle_message(ControlMessage(action="reset"))
            await asyncio.sleep(0.02)
            assert session.checkpoint.run_id != first_run_id
            assert session.guide.epoch > epoch_before_reset
            assert session.checkpoint.preference.excluded_categories == []
        finally:
            await session.close()

    asyncio.run(_run())
