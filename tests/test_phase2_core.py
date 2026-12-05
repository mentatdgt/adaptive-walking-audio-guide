"""Phase 2 core test suite: simulator, vector engine, Places client, Firestore fallback, and barge-in race fix."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from app.firestore_store import FirestoreStore
from app.gemini_live import GuideSession
from app.places_client import PlacesClient
from app.schemas import (
    PLACES_FIELD_MASK,
    PLACES_INCLUDED_TYPES,
    PLACES_QUERY_DISPLACEMENT_M,
    TOTAL_STEPS,
    WEDGE_HALF_ANGLE_DEG,
    WEDGE_REACH_M,
    AudioEvent,
    AudioMode,
    ControlMessage,
    ModeEvent,
    NarrationStartEvent,
    PlacesClientProtocol,
    PlacesResultEvent,
    PlacesStatus,
    PlaybackMessage,
    PlaybackState,
    POI,
    PositionFix,
    PreferenceUpdatedEvent,
    ServerEvent,
    SessionCheckpoint,
    SimState,
    StartMessage,
    StateStoreProtocol,
    TurnCompleteEvent,
    UserPreference,
    VectorEngineProtocol,
)
from app.session import WalkSession
from app.simulator import ChinatownSimulator
from app.vector_engine import VectorEngine, destination_point, haversine_m


class FakeLiveSession:
    def __init__(self) -> None:
        self.client_contents: list[dict[str, Any]] = []
        self.realtime_inputs: list[dict[str, Any]] = []

    async def send_client_content(self, **kwargs: Any) -> None:
        self.client_contents.append(kwargs)

    async def send_realtime_input(self, **kwargs: Any) -> None:
        self.realtime_inputs.append(kwargs)


def _make_server_content(
    *,
    pcm_bytes: bytes | None = None,
    output_text: str | None = None,
    turn_complete: bool = False,
    interrupted: bool = False,
) -> SimpleNamespace:
    model_turn = None
    if pcm_bytes is not None:
        model_turn = SimpleNamespace(
            parts=[SimpleNamespace(inline_data=SimpleNamespace(data=pcm_bytes))]
        )
    output_tx = SimpleNamespace(text=output_text, finished=turn_complete) if output_text else None
    return SimpleNamespace(
        model_turn=model_turn,
        output_transcription=output_tx,
        input_transcription=None,
        turn_complete=turn_complete,
        interrupted=interrupted,
    )


def test_simulator_24_steps_and_nav_checkpoints() -> None:
    sim = ChinatownSimulator()
    assert sim.total_steps == TOTAL_STEPS == 24
    assert sim.state == SimState.idle

    assert sim.play() == SimState.playing
    nav_steps: list[int] = []
    fixes: list[PositionFix] = []

    for expected_step in range(1, TOTAL_STEPS + 1):
        fix, nav_ev = sim.step_next()
        fixes.append(fix)
        assert fix.step == expected_step
        assert fix.total_steps == 24
        assert len(fix.wedge) >= 6
        assert fix.wedge[0] == fix.wedge[-1]  # closed polygon
        assert 0.0 <= fix.heading_deg < 360.0
        assert fix.speed_mps > 0.0
        if nav_ev is not None:
            nav_steps.append(nav_ev.step)

    assert sim.state == SimState.finished
    # Automatic street-crossing / junction nav cut-ins are disabled by default (opt-in only)
    assert nav_steps == []
    assert sim.get_nav_event(10) is not None
    assert sim.get_nav_event(19) is not None

    # Route starts near Pagoda St and ends near Maxwell Food Centre
    assert haversine_m(fixes[0].lat, fixes[0].lon, 1.28358, 103.84395) < 5.0
    assert haversine_m(fixes[-1].lat, fixes[-1].lon, 1.28042, 103.84472) < 5.0

    # Pause & reset controls
    sim.play()
    assert sim.step == 0
    assert sim.pause() == SimState.paused
    assert sim.reset() == SimState.idle
    assert sim.step == 0


def test_vector_engine_wedge_displacement_and_preference_filtering() -> None:
    engine = VectorEngine()
    assert isinstance(engine, VectorEngineProtocol)

    origin_lat, origin_lon = 1.28160, 103.84460
    heading = 180.0  # Due South along South Bridge Rd

    wedge = engine.compute_wedge_polygon(
        origin_lat, origin_lon, heading, reach_m=WEDGE_REACH_M, half_angle_deg=WEDGE_HALF_ANGLE_DEG
    )
    assert len(wedge) >= 6
    assert wedge[0] == wedge[-1]

    # Verify outer arc vertices are ~60m away
    mid_arc = wedge[len(wedge) // 2]
    assert abs(haversine_m(origin_lat, origin_lon, mid_arc[0], mid_arc[1]) - WEDGE_REACH_M) < 2.0

    fix_a = PositionFix(
        step=1, total_steps=24, segment=0, lat=origin_lat, lon=origin_lon,
        heading_deg=heading, speed_mps=1.3, wedge=wedge,
    )
    assert engine.should_query(fix_a, None) is True

    # 20m straight -> no query yet
    lat_20, lon_20 = destination_point(origin_lat, origin_lon, heading, 20.0)
    fix_20 = fix_a.model_copy(update={"step": 2, "lat": lat_20, "lon": lon_20})
    assert engine.should_query(fix_20, fix_a) is False

    # 46m displacement (>= 45.0m) -> triggers query
    lat_46, lon_46 = destination_point(origin_lat, origin_lon, heading, PLACES_QUERY_DISPLACEMENT_M + 1.0)
    fix_46 = fix_a.model_copy(update={"step": 3, "lat": lat_46, "lon": lon_46})
    assert engine.should_query(fix_46, fix_a) is True

    # 12m move + 60 deg turn (> 45 deg after >= 10m) -> triggers query
    lat_12, lon_12 = destination_point(origin_lat, origin_lon, heading, 12.0)
    fix_turn = fix_a.model_copy(update={"step": 4, "lat": lat_12, "lon": lon_12, "heading_deg": 240.0})
    assert engine.should_query(fix_turn, fix_a) is True

    # Preference filtering: skip Buddha Tooth Relic Temple, prioritize Maxwell Food Centre
    temple_lat, temple_lon = destination_point(origin_lat, origin_lon, 175.0, 25.0)
    food_lat, food_lon = destination_point(origin_lat, origin_lon, 185.0, 42.0)
    behind_lat, behind_lon = destination_point(origin_lat, origin_lon, 0.0, 20.0)

    pois = [
        POI(
            id="poi_temple",
            name="Buddha Tooth Relic Temple",
            lat=temple_lat,
            lon=temple_lon,
            types=["buddhist_temple", "museum"],
        ),
        POI(
            id="poi_food",
            name="Maxwell Food Centre",
            lat=food_lat,
            lon=food_lon,
            types=["food_court", "market"],
        ),
        POI(
            id="poi_behind",
            name="Behind Walker Shop",
            lat=behind_lat,
            lon=behind_lon,
            types=["tourist_attraction"],
        ),
    ]
    pref = UserPreference(
        excluded_categories=["hindu_temple", "buddhist_temple", "shinto_shrine"],
        preferred_categories=["food_court", "market"],
        summary="Prefer: food_court, market; Skip: hindu_temple, buddhist_temple, shinto_shrine",
    )

    candidates = engine.filter_in_wedge(fix_a, pois, mentioned_ids=set(), preference=pref)
    by_id = {c.id: c for c in candidates}

    assert by_id["poi_temple"].in_wedge is True
    assert by_id["poi_temple"].excluded_by_preference is True
    assert by_id["poi_temple"].selected is False

    assert by_id["poi_food"].in_wedge is True
    assert by_id["poi_food"].excluded_by_preference is False
    assert by_id["poi_food"].selected is True

    assert by_id["poi_behind"].in_wedge is False
    assert by_id["poi_behind"].selected is False


def test_places_client_statuses_and_strict_headers() -> None:
    async def _run() -> None:
        # 1. Missing API key returns empty cleanly
        no_key_client = PlacesClient(api_key="")
        assert isinstance(no_key_client, PlacesClientProtocol)
        status, latency_ms, pois = await no_key_client.search_nearby(1.282, 103.844)
        assert status == PlacesStatus.empty
        assert latency_ms == 0
        assert pois == []

        captured_request: dict[str, Any] = {}

        # 2. HTTP 200 ok with strict header/body compliance
        def handler_ok(request: httpx.Request) -> httpx.Response:
            captured_request["headers"] = dict(request.headers)
            captured_request["body"] = json.loads(request.content.decode("utf-8"))
            return httpx.Response(
                200,
                json={
                    "places": [
                        {
                            "id": "ChIJ_maxwell",
                            "displayName": {"text": "Maxwell Food Centre"},
                            "location": {"latitude": 1.28034, "longitude": 103.84481},
                            "types": ["food_court", "market"],
                            "primaryTypeDisplayName": {"text": "Food Court"},
                        }
                    ]
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_ok)) as mock_http:
            client = PlacesClient(api_key="dummy-places-key", http_client=mock_http)
            status, latency_ms, pois = await client.search_nearby(1.2805, 103.8447)

        assert status == PlacesStatus.ok
        assert latency_ms >= 0
        assert len(pois) == 1
        assert pois[0].name == "Maxwell Food Centre"
        assert captured_request["headers"]["x-goog-fieldmask"] == PLACES_FIELD_MASK
        assert "editorialSummary" not in captured_request["headers"]["x-goog-fieldmask"]
        assert captured_request["body"]["includedTypes"] == PLACES_INCLUDED_TYPES
        assert "place_of_worship" not in captured_request["body"]["includedTypes"]

        # 3. HTTP 200 empty
        def handler_empty(_: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_empty)) as mock_http:
            status, _, pois = await PlacesClient(api_key="k", http_client=mock_http).search_nearby(1.28, 103.84)
            assert status == PlacesStatus.empty
            assert pois == []

        # 4. Timeout
        def handler_timeout(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("timed out", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_timeout)) as mock_http:
            status, _, pois = await PlacesClient(api_key="k", http_client=mock_http).search_nearby(1.28, 103.84)
            assert status == PlacesStatus.timeout
            assert pois == []

        # 5. HTTP 500 error
        def handler_err(_: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="internal error")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_err)) as mock_http:
            status, _, pois = await PlacesClient(api_key="k", http_client=mock_http).search_nearby(1.28, 103.84)
            assert status == PlacesStatus.error
            assert pois == []

    asyncio.run(_run())


def test_firestore_store_memory_fallback_roundtrip() -> None:
    async def _run() -> None:
        store = FirestoreStore(use_firestore=False)
        assert isinstance(store, StateStoreProtocol)

        ckpt = SessionCheckpoint(
            session_id="sess_test_123",
            run_id="run_abc",
            checkpoint_rev=3,
            route="chinatown",
            step=10,
            epoch=2,
            mode=AudioMode.NAVIGATION,
            mentioned_poi_ids=["poi_1"],
            preference=UserPreference(
                excluded_categories=["buddhist_temple"],
                preferred_categories=["food_court"],
                summary="Prefer: food_court; Skip: buddhist_temple",
            ),
        )
        await store.save_checkpoint(ckpt)
        loaded = await store.load_checkpoint("sess_test_123")
        assert loaded is not None
        assert loaded.step == 10
        assert loaded.mode == AudioMode.NAVIGATION
        assert loaded.preference.preferred_categories == ["food_court"]
        assert await store.load_checkpoint("does_not_exist") is None

    asyncio.run(_run())


def test_superseded_turn_stray_zero_ms_turn_complete_never_triggers_premature_nav_drained() -> None:
    """Reproduces the live race: force_nav at epoch=2 followed 10ms later by a stray 0ms turn_complete."""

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

        session = WalkSession(
            send_event=capture,
            guide=guide,
            places_client=PlacesClient(api_key=""),
            state_store=FirestoreStore(use_firestore=False),
            auto_start_sim=False,
        )
        try:
            await session.handle_message(StartMessage(route="chinatown"))
            # Intro begins speaking (turn_open becomes True)
            guide._handle_server_content(
                _make_server_content(pcm_bytes=b"\x01\x02" * 480, output_text="Welcome to Chinatown...")
            )
            await asyncio.sleep(0.02)
            assert guide.turn_open is True

            # Click force_nav at epoch=2!
            await session.handle_message(ControlMessage(action="force_nav"))
            await asyncio.sleep(0.02)
            assert session.checkpoint.mode == AudioMode.NAVIGATION
            nav_epoch = guide.epoch
            nav_utt = guide.utterance_id
            assert nav_epoch == 2

            # Frame 1 from old superseded turn: interrupted=True (clears discard_superseded_turn)
            guide._handle_server_content(_make_server_content(interrupted=True))
            # Frame 2 (10 ms later) from old superseded turn: stray empty turn_complete (audio=0ms)!
            guide._handle_server_content(_make_server_content(turn_complete=True))
            await asyncio.sleep(0.02)

            # Assert ZERO stray TurnCompleteEvent(audio_ms=0) was emitted for nav_utt
            nav_turn_completes = [
                e for e in emitted
                if isinstance(e, TurnCompleteEvent) and e.utterance_id == nav_utt
            ]
            assert nav_turn_completes == []
            assert session.checkpoint.mode == AudioMode.NAVIGATION

            # Even if a client prematurely sent playback: drained before audio started, stay in NAVIGATION!
            await session.handle_message(
                PlaybackMessage(
                    epoch=nav_epoch,
                    utterance_id=nav_utt,
                    state=PlaybackState.drained,
                    client_ms=10,
                )
            )
            assert session.checkpoint.mode == AudioMode.NAVIGATION

            # Now real nav PCM arrives (e.g., 4890 ms worth) and completes!
            guide._handle_server_content(
                _make_server_content(
                    pcm_bytes=b"\x05\x06" * 2400,
                    output_text="Crossing ahead at Sago Street. Pause and check for turning traffic.",
                    turn_complete=True,
                )
            )
            await asyncio.sleep(0.02)

            nav_audio = [
                e for e in emitted
                if isinstance(e, AudioEvent) and e.epoch == nav_epoch and e.utterance_id == nav_utt
            ]
            assert len(nav_audio) == 1
            assert session.checkpoint.mode == AudioMode.NAVIGATION  # still playing in browser

            # Browser reports playback: drained AFTER real audio played -> now transitions cleanly!
            await session.handle_message(
                PlaybackMessage(
                    epoch=nav_epoch,
                    utterance_id=nav_utt,
                    state=PlaybackState.drained,
                    client_ms=4890,
                )
            )
            assert session.checkpoint.mode == AudioMode.STORYTELLING
            mode_reasons = [e.reason for e in emitted if isinstance(e, ModeEvent)]
            assert mode_reasons[-1] == "nav_drained"
        finally:
            await session.close()

    asyncio.run(_run())


def test_walk_session_phase2_tick_narrates_preferred_poi_and_skips_excluded_temple() -> None:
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

        store = FirestoreStore(use_firestore=False)
        session = WalkSession(
            send_event=capture,
            guide=guide,
            places_client=PlacesClient(api_key=""),
            state_store=store,
            auto_start_sim=False,
        )
        try:
            await session.handle_message(StartMessage(route="chinatown"))
            # Finish intro so guide is idle and ready for POI storytelling
            guide.awaiting_turn_start = False
            guide._model_turn_pending = False
            guide.turn_open = False
            guide.playback_ends_at = 0.0

            # Set preference: skip temples, prefer food
            session.checkpoint.preference = UserPreference(
                excluded_categories=["hindu_temple", "buddhist_temple", "shinto_shrine"],
                preferred_categories=["food_court", "market"],
                summary="Prefer: food_court, market; Skip: temples",
            )

            # Place walker right outside Maxwell Food Centre heading toward it
            fix = PositionFix(
                step=22,
                total_steps=24,
                segment=3,
                lat=1.28060,
                lon=103.84460,
                heading_deg=140.0,
                speed_mps=1.3,
                wedge=session.vector_engine.compute_wedge_polygon(1.28060, 103.84460, 140.0),
            )
            candidates = await session.on_position_fix(fix)
            await asyncio.sleep(0.02)

            assert any(c.name == "Maxwell Food Centre" and c.selected for c in candidates)
            assert "fallback_maxwell_food_centre" in session.checkpoint.mentioned_poi_ids
            assert any(isinstance(e, PlacesResultEvent) for e in emitted)
            assert any(
                isinstance(e, NarrationStartEvent) and e.poi_id == "fallback_maxwell_food_centre"
                for e in emitted
            )

            # Checkpoint persisted in state_store
            saved = await store.load_checkpoint(session.checkpoint.session_id)
            assert saved is not None
            assert "fallback_maxwell_food_centre" in saved.mentioned_poi_ids
        finally:
            await session.close()

    asyncio.run(_run())


def test_hands_free_voice_barge_in_and_places_micro_context() -> None:
    """Verify natural speech VAD barge-in clears playback immediately & Places context injects cleanly."""

    async def _run() -> None:
        guide = GuideSession(api_key="test-key")
        fake_live = FakeLiveSession()
        guide._session = fake_live

        # 1. Hands-free continuous mic works without pressing PTT
        await guide.send_mic(b"\x01\x02" * 320)
        assert any("audio" in req for req in fake_live.realtime_inputs)

        # 2. Model is mid-speech (epoch 1)
        await guide.narrate_poi("Sri Mariamman Temple", poi_id="poi_temple")
        guide._handle_server_content(
            _make_server_content(pcm_bytes=b"\x01\x02" * 4800, output_text="Sri Mariamman Temple...")
        )
        # Drain initial events
        while not guide._event_queue.empty():
            guide._event_queue.get_nowait()

        assert guide.epoch == 1
        assert guide.turn_open is True

        # 3. User speaks naturally -> server VAD sends VoiceActivity START
        guide._handle_voice_activity(SimpleNamespace(voice_activity_type="ACTIVITY_START"))
        events: list[ServerEvent] = []
        while not guide._event_queue.empty():
            ev = guide._event_queue.get_nowait()
            if ev is not None:
                events.append(ev)

        assert guide.epoch == 2
        assert any(
            getattr(e, "type", None) == "audio_clear" and e.epoch == 2 and e.reason == "voice_barge_in"
            for e in events
        )
        assert guide.discard_superseded_turn is True

        # 4. Silent Places micro-context injection when idle uses turn_complete=False
        guide.turn_open = False
        guide._model_turn_pending = False
        guide.awaiting_turn_start = False
        guide.discard_superseded_turn = False
        guide._user_speech_active = False
        guide._qa_open = False
        before_count = len(fake_live.client_contents)
        await guide.update_location_context("Current location: Pagoda Street\n- Maxwell Food Centre")
        assert len(fake_live.client_contents) == before_count + 1
        assert fake_live.client_contents[-1]["turn_complete"] is False

    asyncio.run(_run())


def test_no_automatic_crossing_cut_in_during_walk() -> None:
    """Confirm step 10 (Sago Street) & step 19 (Maxwell) never auto-switch mode to NAVIGATION."""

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

        session = WalkSession(
            send_event=capture,
            guide=guide,
            places_client=PlacesClient(api_key=""),
            state_store=FirestoreStore(use_firestore=False),
            auto_start_sim=False,
        )
        try:
            await session.handle_message(StartMessage(route="chinatown"))
            for _ in range(TOTAL_STEPS):
                fix, nav_ev = session.simulator.step_next()
                assert nav_ev is None
                await session.on_position_fix(fix, nav_event=nav_ev)
            assert session.checkpoint.mode == AudioMode.STORYTELLING
            assert not any(
                isinstance(e, ModeEvent) and e.mode == AudioMode.NAVIGATION
                for e in emitted
            )
        finally:
            await session.close()

    asyncio.run(_run())


def test_steering_preference_extractor_supports_cafes_and_history() -> None:
    from app.session import extract_preference_update

    pref, changed = extract_preference_update(
        "Let's focus on cafes and local architecture history instead of temples.",
        UserPreference(),
    )
    assert changed is True
    assert "cafe" in pref.preferred_categories
    assert "historical_landmark" in pref.preferred_categories
    assert "hindu_temple" in pref.excluded_categories
    assert "Prefer:" in pref.summary and "Skip:" in pref.summary


def test_client_voice_barge_in_control_and_vad_signal_interrupt_playback() -> None:
    """Verify both client speech-onset voice_barge_in and server vad_signal emit audio_clear + epoch bump."""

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

        session = WalkSession(
            send_event=capture,
            guide=guide,
            places_client=PlacesClient(api_key=""),
            state_store=FirestoreStore(use_firestore=False),
            auto_start_sim=False,
        )
        try:
            await session.handle_message(StartMessage(route="chinatown"))
            # Intro starts generating PCM in epoch 1
            guide._handle_server_content(
                _make_server_content(pcm_bytes=b"\x01\x02" * 4800, output_text="Welcome to Pagoda Street...")
            )
            await asyncio.sleep(0.02)
            assert guide.epoch == 1
            assert guide.turn_open is True

            # 1. Client detects hands-free speech onset during active playback -> sends voice_barge_in
            await session.handle_message(ControlMessage(action="voice_barge_in"))
            await asyncio.sleep(0.02)

            assert guide.epoch == 2
            assert guide.discard_superseded_turn is True
            assert any(
                getattr(e, "type", None) == "audio_clear"
                and e.epoch == 2
                and e.reason == "voice_barge_in"
                for e in emitted
            )

            # Old turn completes silently and new turn finishes
            guide._handle_server_content(_make_server_content(interrupted=True))
            guide._handle_server_content(
                _make_server_content(pcm_bytes=b"\x03\x04" * 4800, output_text="Here are great cafes nearby.")
            )
            await asyncio.sleep(0.02)
            assert guide.turn_open is True
            assert guide._user_speech_active is False

            # 2. Server-side voice_activity_detection_signal (VAD_SIGNAL_TYPE_SOS) also triggers barge-in
            guide._handle_voice_activity(SimpleNamespace(vad_signal_type="VAD_SIGNAL_TYPE_SOS"))
            await asyncio.sleep(0.02)
            assert guide.epoch == 3
            assert any(
                getattr(e, "type", None) == "audio_clear"
                and e.epoch == 3
                and e.reason == "voice_barge_in"
                for e in emitted
            )
        finally:
            await session.close()

    asyncio.run(_run())


def test_repeated_hands_free_barge_in_produces_audible_qa_across_epochs_1_2_3() -> None:
    """Verify epoch=1 -> 2 -> 3 repeated barge-in clears playback, gates old turn until boundary, and emits QA PCM."""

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

        session = WalkSession(
            send_event=capture,
            guide=guide,
            places_client=PlacesClient(api_key=""),
            state_store=FirestoreStore(use_firestore=False),
            auto_start_sim=False,
        )
        try:
            await session.handle_message(StartMessage(route="chinatown"))

            # Epoch 1: intro audio playing
            guide._handle_server_content(
                _make_server_content(pcm_bytes=b"\x01\x02" * 4800, output_text="Welcome to Chinatown...")
            )
            await asyncio.sleep(0.02)
            assert guide.epoch == 1
            assert guide.turn_open is True

            # Barge-in #1 (epoch 1 -> 2) mid-intro
            await session.handle_message(ControlMessage(action="voice_barge_in"))
            await asyncio.sleep(0.02)
            assert guide.epoch == 2
            utt_e2 = guide.utterance_id
            assert guide.discard_superseded_turn is True
            assert guide.turn_open is False

            # Duplicate server VAD ACTIVITY_START for the same utterance MUST NOT double-bump epoch!
            guide._handle_voice_activity(SimpleNamespace(voice_activity_type="ACTIVITY_START"))
            await asyncio.sleep(0.02)
            assert guide.epoch == 2
            assert guide.utterance_id == utt_e2

            # Client voice_end must NOT prematurely clear discard gate or send audio_stream_end while discarding
            await session.handle_message(ControlMessage(action="voice_end"))
            assert not any(req.get("audio_stream_end") is True for req in fake_live.realtime_inputs)
            assert guide.discard_superseded_turn is True

            # Trailing epoch=1 audio MUST still be dropped until server sends interrupted/turn_complete
            guide._handle_server_content(_make_server_content(pcm_bytes=b"\x88\x88" * 480))
            await asyncio.sleep(0.02)
            assert not any(isinstance(e, AudioEvent) and e.epoch == 2 for e in emitted)

            # Server interrupts epoch=1 -> discard gate closes cleanly
            guide._handle_server_content(_make_server_content(interrupted=True))
            assert guide.discard_superseded_turn is False

            # Once Gemini has transcribed user speech and old turn is closed, voice_end flushes audio_stream_end
            guide._handle_server_content(
                SimpleNamespace(
                    model_turn=None,
                    input_transcription=SimpleNamespace(text="Where is chicken rice?", finished=False),
                    output_transcription=None,
                    turn_complete=False,
                    interrupted=False,
                )
            )
            await session.handle_message(ControlMessage(action="voice_end"))
            assert any(req.get("audio_stream_end") is True for req in fake_live.realtime_inputs)

            # Gemini Live streams audible QA reply in epoch=2
            guide._handle_server_content(
                _make_server_content(
                    pcm_bytes=b"\x03\x04" * 9600,
                    output_text="Maxwell Food Centre is famous for Tian Tian Hainanese Chicken Rice.",
                )
            )
            await asyncio.sleep(0.02)
            e2_audio = [e for e in emitted if isinstance(e, AudioEvent) and e.epoch == 2 and e.utterance_id == utt_e2]
            assert len(e2_audio) == 1

            # Late out-of-order input_transcription mid-QA answer MUST NOT trigger a second barge-in!
            guide._handle_server_content(
                SimpleNamespace(
                    model_turn=None,
                    input_transcription=SimpleNamespace(text=" nearby", finished=True),
                    output_transcription=None,
                    turn_complete=False,
                    interrupted=False,
                )
            )
            await asyncio.sleep(0.02)
            assert guide.epoch == 2
            assert guide.utterance_id == utt_e2

            # Barge-in #2 (epoch 2 -> 3) mid-QA reply!
            await session.handle_message(ControlMessage(action="voice_barge_in"))
            await asyncio.sleep(0.02)
            assert guide.epoch == 3
            utt_e3 = guide.utterance_id
            assert utt_e3 != utt_e2
            assert any(
                getattr(e, "type", None) == "audio_clear" and e.epoch == 3 and e.reason == "voice_barge_in"
                for e in emitted
            )

            # Old epoch=2 trailing PCM MUST be dropped while discard_superseded_turn is True
            guide._handle_server_content(_make_server_content(pcm_bytes=b"\x99\x99" * 480))
            await asyncio.sleep(0.02)
            assert not any(isinstance(e, AudioEvent) and e.epoch == 3 for e in emitted)

            # Server interrupts epoch=2 -> discard gate closes cleanly
            guide._handle_server_content(_make_server_content(interrupted=True))
            assert guide.discard_superseded_turn is False

            # Gemini Live streams audible QA reply in epoch=3!
            guide._handle_server_content(
                _make_server_content(
                    pcm_bytes=b"\x07\x08" * 9600,
                    output_text="Sri Mariamman Temple is Singapore's oldest Hindu temple.",
                    turn_complete=True,
                )
            )
            await asyncio.sleep(0.02)
            e3_audio = [e for e in emitted if isinstance(e, AudioEvent) and e.epoch == 3 and e.utterance_id == utt_e3]
            assert len(e3_audio) == 1
            assert guide.turn_open is False
            assert guide._user_speech_active is False
            assert guide._qa_open is False
        finally:
            await session.close()

    asyncio.run(_run())


def test_finished_generation_unsolicited_turn_and_async_audio_clear_ordering() -> None:
    """Verify finished-generation playback barge-in, watchdog non-cancellation, and AudioClear before ModeEvent/Firestore."""

    async def _run() -> None:
        emitted: list[ServerEvent] = []

        async def capture(ev: ServerEvent) -> None:
            emitted.append(ev)

        class SlowStore(FirestoreStore):
            def __init__(self) -> None:
                super().__init__(use_firestore=False)
                self.saved_payloads: list[dict] = []

            async def save_checkpoint(self, checkpoint) -> None:
                await asyncio.sleep(0.15)
                payload = checkpoint.model_dump(mode="json")
                if isinstance(payload.get("last_position"), dict):
                    payload["last_position"].pop("wedge", None)
                self.saved_payloads.append(payload)

        guide = GuideSession(api_key="test-key")
        fake_live = FakeLiveSession()

        async def fake_connect() -> str:
            guide._session = fake_live
            guide.active_model = "gemini-4-live"
            guide._running = True
            return guide.active_model

        guide.connect = fake_connect  # type: ignore[method-assign]

        store = SlowStore()
        session = WalkSession(
            send_event=capture,
            guide=guide,
            places_client=PlacesClient(api_key=""),
            state_store=store,
            auto_start_sim=False,
        )
        try:
            await session.handle_message(StartMessage(route="chinatown"))

            # 1. Story finishes generating (turn_complete=True), but 4s of audio still buffered in browser
            guide._handle_server_content(
                _make_server_content(
                    pcm_bytes=b"\x01\x02" * 48000,
                    output_text="Welcome to Chinatown.",
                    turn_complete=True,
                )
            )
            await asyncio.sleep(0.02)
            assert guide.turn_open is False
            assert guide.epoch == 1

            # Unsolicited Q&A answer arrives while browser still playing buffered story audio -> MUST bump epoch & clear first
            guide._handle_server_content(
                _make_server_content(
                    pcm_bytes=b"\x05\x06" * 4800,
                    output_text="Great coffee is right ahead on Pagoda Street.",
                    turn_complete=True,
                )
            )
            await asyncio.sleep(0.02)
            assert guide.epoch == 2
            clear_idx = next(
                i for i, e in enumerate(emitted)
                if getattr(e, "type", None) == "audio_clear" and e.epoch == 2
            )
            e2_audio_idx = next(
                i for i, e in enumerate(emitted)
                if isinstance(e, AudioEvent) and e.epoch == 2
            )
            assert clear_idx < e2_audio_idx

            # 2. Enter NAVIGATION mode and barge in -> AudioClearEvent MUST hit WebSocket BEFORE ModeEvent (and without blocking on SlowStore)
            await session.handle_message(ControlMessage(action="force_nav"))
            await asyncio.sleep(0.02)
            assert session.checkpoint.mode == AudioMode.NAVIGATION
            nav_epoch = guide.epoch

            emitted.clear()
            t0 = asyncio.get_running_loop().time()
            await session.handle_message(ControlMessage(action="voice_barge_in"))
            await asyncio.sleep(0.03)
            elapsed = asyncio.get_running_loop().time() - t0
            assert elapsed < 0.12  # Must not block on 0.15s SlowStore

            types_order = [getattr(e, "type", None) for e in emitted]
            assert "audio_clear" in types_order and "mode" in types_order
            assert types_order.index("audio_clear") < types_order.index("mode")
            assert guide.epoch == nav_epoch + 1

            # 3. Watchdog releases stuck flags cleanly WITHOUT calling send_client_content
            cc_before = len(fake_live.client_contents)
            guide._schedule_qa_watchdog(guide.epoch, guide.utterance_id, timeout_s=0.05)
            await asyncio.sleep(0.1)
            assert len(fake_live.client_contents) == cc_before
            assert guide._qa_open is False
            assert guide.turn_open is False
            assert guide.discard_superseded_turn is False
        finally:
            await session.close()

    asyncio.run(_run())


def test_buffered_location_context_flushes_on_turn_complete_ignoring_playback_tail() -> None:
    """Verify live GPS/Places updates are buffered while busy and flush on TurnCompleteEvent."""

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

        session = WalkSession(
            send_event=capture,
            guide=guide,
            places_client=PlacesClient(api_key=""),
            state_store=FirestoreStore(use_firestore=False),
            auto_start_sim=False,
        )
        try:
            await session.handle_message(StartMessage(route="chinatown"))

            # Model is mid-speech when walker advances to step 12 -> snapshot buffered, not dropped
            guide._handle_server_content(
                _make_server_content(pcm_bytes=b"\x01\x02" * 24000, output_text="Pagoda Street story...")
            )
            await asyncio.sleep(0.02)
            assert guide.turn_open is True

            fix_mid = PositionFix(
                step=12,
                total_steps=24,
                segment=2,
                lat=1.2816,
                lon=103.8442,
                heading_deg=180.0,
                speed_mps=1.3,
                wedge=session.vector_engine.compute_wedge_polygon(1.2816, 103.8442, 180.0),
            )
            await session.on_position_fix(fix_mid)
            assert session._pending_location_context is not None
            assert "step 12/24" in session._pending_location_context

            # Turn completes while browser playback_ends_at is still in the future -> flushes cleanly!
            guide._handle_server_content(_make_server_content(turn_complete=True))
            await asyncio.sleep(0.03)
            assert session._pending_location_context is None
            assert any(
                "[CONTEXT UPDATE]" in str(req["turns"])
                and "step 12/24" in str(req["turns"])
                and req["turn_complete"] is False
                for req in fake_live.client_contents
            )
        finally:
            await session.close()

    asyncio.run(_run())
