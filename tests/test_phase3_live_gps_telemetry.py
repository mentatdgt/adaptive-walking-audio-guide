"""Phase 3 test suite: Live GPS mode, ReverseGeocoder, batched persistent telemetry, and HTTP telemetry API."""

from __future__ import annotations

import asyncio
import base64
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

import app.main as main_module
from app.firestore_store import FirestoreStore, format_telemetry_text
from app.gemini_live import (
    LIVE_GPS_SYSTEM_INSTRUCTION,
    SYSTEM_INSTRUCTION,
    GuideSession,
    build_system_instruction,
)
from app.geocoder import ReverseGeocoder
from app.places_client import PlacesClient
from app.schemas import (
    CLIENT_MESSAGE_ADAPTER,
    PLACES_INCLUDED_TYPES,
    PLACES_LIVE_INCLUDED_TYPES,
    WEDGE_REACH_M,
    AudioMode,
    ClientTelemetryMessage,
    ControlMessage,
    GpsFixMessage,
    MicAudioMessage,
    NarrationStartEvent,
    PlacesResultEvent,
    PlacesStatus,
    POI,
    PositionEvent,
    PositionSource,
    ServerEvent,
    SessionCheckpoint,
    SimState,
    StartMessage,
    TelemetryEntry,
)
from app.session import WalkSession
from app.vector_engine import destination_point, haversine_m


class FakeLiveSession:
    """Minimal stub for google-genai AsyncSession."""

    def __init__(self) -> None:
        self.client_contents: list[dict[str, Any]] = []
        self.realtime_inputs: list[dict[str, Any]] = []

    async def send_client_content(self, **kwargs: Any) -> None:
        self.client_contents.append(kwargs)

    async def send_realtime_input(self, **kwargs: Any) -> None:
        self.realtime_inputs.append(kwargs)


class SpyPlacesClient:
    """Deterministic PlacesClient test double recording requested included_types and coordinates."""

    def __init__(self, pois_to_return: list[POI] | None = None) -> None:
        self.pois_to_return = pois_to_return if pois_to_return is not None else []
        self.calls: list[dict[str, Any]] = []

    async def search_nearby(
        self,
        lat: float,
        lon: float,
        radius_m: float = 80.0,
        included_types: tuple[str, ...] | list[str] | None = None,
    ) -> tuple[PlacesStatus, int, list[POI]]:
        self.calls.append(
            {
                "lat": lat,
                "lon": lon,
                "radius_m": radius_m,
                "included_types": list(included_types) if included_types is not None else None,
            }
        )
        if not self.pois_to_return:
            return PlacesStatus.empty, 12, []
        return PlacesStatus.ok, 18, list(self.pois_to_return)


def _make_server_content(
    *,
    pcm_bytes: bytes | None = None,
    output_text: str | None = None,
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
    output_tx = SimpleNamespace(text=output_text, finished=turn_complete) if output_text else None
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


def _make_connected_guide() -> tuple[GuideSession, FakeLiveSession]:
    guide = GuideSession(api_key="test-key")
    fake_live = FakeLiveSession()

    async def fake_connect() -> str:
        guide._session = fake_live
        guide.active_model = "gemini-4-live"
        guide._running = True
        return guide.active_model

    guide.connect = fake_connect  # type: ignore[method-assign]
    return guide, fake_live


# =============================================================================
# 1. Schema Contracts & System Instruction Verification
# =============================================================================


def test_phase3_schemas_and_live_system_instruction_location_agnostic() -> None:
    # Backward-compatible StartMessage defaults to simulator
    default_start = CLIENT_MESSAGE_ADAPTER.validate_python({"type": "start", "route": "chinatown"})
    assert isinstance(default_start, StartMessage)
    assert default_start.source == PositionSource.simulator

    live_start = CLIENT_MESSAGE_ADAPTER.validate_python(
        {"type": "start", "route": "chinatown", "source": "live_gps"}
    )
    assert isinstance(live_start, StartMessage)
    assert live_start.source == PositionSource.live_gps

    # GpsFixMessage wire parsing
    gps_msg = CLIENT_MESSAGE_ADAPTER.validate_python(
        {
            "type": "gps_fix",
            "lat": 35.6595,
            "lon": 139.7004,
            "heading_deg": 45.0,
            "speed_mps": 1.25,
            "accuracy_m": 8.5,
            "timestamp_ms": 1733450000000,
        }
    )
    assert isinstance(gps_msg, GpsFixMessage)
    assert gps_msg.lat == pytest.approx(35.6595)
    assert gps_msg.accuracy_m == pytest.approx(8.5)

    # ClientTelemetryMessage wire parsing
    telem_msg = CLIENT_MESSAGE_ADAPTER.validate_python(
        {
            "type": "telemetry",
            "entries": [
                {
                    "ts_ms": 1733450000123,
                    "source": "client",
                    "event": "gps_lock",
                    "epoch": 1,
                    "utterance_id": None,
                    "message": "GPS locked",
                    "data": {"accuracy_m": 8},
                }
            ],
        }
    )
    assert isinstance(telem_msg, ClientTelemetryMessage)
    assert len(telem_msg.entries) == 1
    assert telem_msg.entries[0].event == "gps_lock"

    # PLACES_LIVE_INCLUDED_TYPES broader worldwide walking types, strictly excluding place_of_worship
    assert "place_of_worship" not in PLACES_LIVE_INCLUDED_TYPES
    assert "place_of_worship" not in PLACES_INCLUDED_TYPES
    for expected_type in ("cafe", "restaurant", "park", "plaza", "library", "art_gallery", "bakery"):
        assert expected_type in PLACES_LIVE_INCLUDED_TYPES

    # System instructions: live_gps is strictly location-agnostic (NO Chinatown or Singapore)
    live_instr = build_system_instruction(PositionSource.live_gps)
    assert live_instr == LIVE_GPS_SYSTEM_INSTRUCTION
    assert "chinatown" not in live_instr.lower()
    assert "singapore" not in live_instr.lower()
    assert "STRICT ZERO-COMPASS RULE" in live_instr
    assert "strictly in meters" in live_instr
    assert "Quiet after interruption" in live_instr
    assert "FAST-PATH RULE" in live_instr

    # Simulator instruction stays intact
    sim_instr = build_system_instruction(PositionSource.simulator)
    assert sim_instr == SYSTEM_INSTRUCTION
    assert "Chinatown, Singapore" in sim_instr


# =============================================================================
# 2. ReverseGeocoder Spatial Caching, Recent Streets & Graceful Fallback
# =============================================================================


def test_reverse_geocoder_spatial_cache_recent_streets_and_offline_fallback() -> None:
    async def _run() -> None:
        # 1. Offline / unconfigured fallback never raises
        offline = ReverseGeocoder(api_key="")
        label = await offline.reverse_geocode(48.8566, 2.3522)
        assert "48.8566" in label and "2.3522" in label
        assert "chinatown" not in label.lower()
        hint = offline.get_orientation_hint(label)
        assert "Currently near" in hint
        assert "chinatown" not in hint.lower()

        # 2. Online mock with 120m spatial cache & 4 distinct streets (keeps last 3)
        street_seq = [
            ("Rue de Rivoli", "Louvre"),
            ("Rue Saint-Honore", "1er Arrondissement"),
            ("Avenue de l'Opera", "Opera"),
            ("Boulevard Haussmann", "9e Arrondissement"),
        ]
        call_count = 0

        def geocode_handler(request: httpx.Request) -> httpx.Response:
            nonlocal call_count
            idx = min(call_count, len(street_seq) - 1)
            street, area = street_seq[idx]
            call_count += 1
            return httpx.Response(
                200,
                json={
                    "status": "OK",
                    "results": [
                        {
                            "formatted_address": f"{street}, {area}, Paris, France",
                            "address_components": [
                                {"long_name": street, "types": ["route"]},
                                {"long_name": area, "types": ["neighborhood"]},
                            ],
                        }
                    ],
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(geocode_handler)) as mock_http:
            geocoder = ReverseGeocoder(
                api_key="dummy-geocode-key",
                requery_displacement_m=120.0,
                http_client=mock_http,
            )
            lat0, lon0 = 48.8606, 2.3376
            lbl1 = await geocoder.reverse_geocode(lat0, lon0)
            assert lbl1 == "Rue de Rivoli, Louvre"
            assert call_count == 1

            # Move only 50m (< 120m threshold) -> hits spatial cache, no extra HTTP call
            lat_50, lon_50 = destination_point(lat0, lon0, 90.0, 50.0)
            lbl_cached = await geocoder.reverse_geocode(lat_50, lon_50)
            assert lbl_cached == "Rue de Rivoli, Louvre"
            assert call_count == 1

            # Move >= 150m three times -> advances recent_streets and caps at last 3 distinct streets
            lat1, lon1 = destination_point(lat0, lon0, 90.0, 150.0)
            lbl2 = await geocoder.reverse_geocode(lat1, lon1)
            assert lbl2 == "Rue Saint-Honore, 1er Arrondissement"

            lat2, lon2 = destination_point(lat1, lon1, 90.0, 150.0)
            lbl3 = await geocoder.reverse_geocode(lat2, lon2)
            assert lbl3 == "Avenue de l'Opera, Opera"

            lat3, lon3 = destination_point(lat2, lon2, 90.0, 150.0)
            lbl4 = await geocoder.reverse_geocode(lat3, lon3)
            assert lbl4 == "Boulevard Haussmann, 9e Arrondissement"

            assert call_count == 4
            assert geocoder.recent_streets == [
                "Rue Saint-Honore",
                "Avenue de l'Opera",
                "Boulevard Haussmann",
            ]
            orient = geocoder.get_orientation_hint()
            assert "Behind you" in orient
            assert "Rue Saint-Honore" in orient
            assert "Avenue de l'Opera" in orient
            assert "Boulevard Haussmann" in orient

        # 3. Network error degrades gracefully without raising
        def failing_handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("network down", request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(failing_handler)) as mock_http:
            err_geo = ReverseGeocoder(api_key="secret-key", http_client=mock_http)
            fallback = await err_geo.reverse_geocode(37.7749, -122.4194)
            assert "37.7749" in fallback
            assert "secret-key" not in fallback

    asyncio.run(_run())


# =============================================================================
# 3. PlacesClient Live Types & Spatial Grid Cache
# =============================================================================


def test_places_client_custom_types_place_of_worship_strip_and_spatial_cache() -> None:
    async def _run() -> None:
        requests_seen: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode("utf-8"))
            requests_seen.append(body)
            return httpx.Response(
                200,
                json={
                    "places": [
                        {
                            "id": "ChIJ_shibuya_cafe",
                            "displayName": {"text": "Fuglen Tokyo"},
                            "location": {"latitude": 35.6673, "longitude": 139.6901},
                            "types": ["cafe"],
                            "primaryTypeDisplayName": {"text": "Coffee shop"},
                        }
                    ]
                },
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as mock_http:
            client = PlacesClient(
                api_key="dummy-places-key",
                http_client=mock_http,
                cache_ttl_s=300.0,
            )
            # Passing place_of_worship explicitly MUST be stripped defensively
            status1, _, pois1 = await client.search_nearby(
                35.66731,
                139.69011,
                included_types=[*PLACES_LIVE_INCLUDED_TYPES, "place_of_worship"],
            )
            assert status1 == PlacesStatus.ok
            assert len(pois1) == 1
            assert len(requests_seen) == 1
            assert "place_of_worship" not in requests_seen[0]["includedTypes"]
            assert "cafe" in requests_seen[0]["includedTypes"]

            # Nearby query rounding to same 4-decimal grid cell -> cache hit (0 extra HTTP calls)
            status2, latency2, pois2 = await client.search_nearby(
                35.66734,
                139.69014,
                included_types=PLACES_LIVE_INCLUDED_TYPES,
            )
            assert status2 == PlacesStatus.ok
            assert latency2 == 0
            assert len(pois2) == 1
            assert len(requests_seen) == 1

            # Different location -> cache miss
            status3, _, _ = await client.search_nearby(
                35.6700,
                139.6950,
                included_types=PLACES_LIVE_INCLUDED_TYPES,
            )
            assert status3 == PlacesStatus.ok
            assert len(requests_seen) == 2

    asyncio.run(_run())


# =============================================================================
# 4. WalkSession Live GPS End-to-End Lifecycle
# =============================================================================


def test_walk_session_live_gps_mode_filtering_wedge_distance_and_dynamic_context() -> None:
    async def _run() -> None:
        emitted: list[ServerEvent] = []

        async def capture(ev: ServerEvent) -> None:
            emitted.append(ev)

        guide, fake_live = _make_connected_guide()

        # Real coordinates in Shibuya, Tokyo (completely outside Chinatown, Singapore)
        start_lat, start_lon = 35.6595, 139.7004
        step2_lat, step2_lon = destination_point(start_lat, start_lon, 90.0, 52.0)  # >= 45m triggers 2nd Places query
        poi_ahead_lat, poi_ahead_lon = destination_point(step2_lat, step2_lon, 92.0, 28.0)

        tokyo_poi = POI(
            id="poi_tokyo_coffee",
            name="Koffee Mameya Shibuya",
            lat=poi_ahead_lat,
            lon=poi_ahead_lon,
            types=["cafe"],
            primary_type="Cafe",
        )
        spy_places = SpyPlacesClient(pois_to_return=[tokyo_poi])

        geocode_responses = [
            ("Dogenzaka", "Shibuya"),
            ("Center Gai", "Shibuya"),
        ]
        geo_idx = 0

        def geocode_handler(_: httpx.Request) -> httpx.Response:
            nonlocal geo_idx
            street, area = geocode_responses[min(geo_idx, len(geocode_responses) - 1)]
            geo_idx += 1
            return httpx.Response(
                200,
                json={
                    "status": "OK",
                    "results": [
                        {
                            "formatted_address": f"{street}, {area}, Tokyo, Japan",
                            "address_components": [
                                {"long_name": street, "types": ["route"]},
                                {"long_name": area, "types": ["neighborhood"]},
                            ],
                        }
                    ],
                },
            )

        store = FirestoreStore(use_firestore=False)
        async with httpx.AsyncClient(transport=httpx.MockTransport(geocode_handler)) as mock_http:
            geocoder = ReverseGeocoder(
                api_key="dummy-geo-key",
                requery_displacement_m=40.0,  # allow 2nd street lookup at 52m
                http_client=mock_http,
            )
            session = WalkSession(
                send_event=capture,
                guide=guide,
                places_client=spy_places,
                state_store=store,
                geocoder=geocoder,
                auto_start_sim=True,  # MUST NOT start sim loop for live_gps!
            )
            try:
                # 1. Start in live_gps mode -> no simulator loop, live_gps system instruction, no Chinatown intro
                await session.handle_message(
                    StartMessage(route="chinatown", source=PositionSource.live_gps)
                )
                await asyncio.sleep(0.02)

                assert session.checkpoint.source == PositionSource.live_gps
                assert session.checkpoint.route == "live_gps"
                assert session.sim_state == SimState.playing
                assert session._sim_task is None
                assert guide._system_instruction == LIVE_GPS_SYSTEM_INSTRUCTION
                assert len(fake_live.client_contents) == 0  # Waits for first GPS fix

                # 2. First GPS fix -> accepted even if accuracy_m=42.0 (initial lock), computes wedge around Tokyo,
                #    queries Places with PLACES_LIVE_INCLUDED_TYPES, injects non-Chinatown context & sends live intro
                await session.handle_message(
                    GpsFixMessage(
                        lat=start_lat,
                        lon=start_lon,
                        heading_deg=90.0,
                        speed_mps=1.1,
                        accuracy_m=42.0,
                    )
                )
                await asyncio.sleep(0.02)

                assert session._live_gps_step == 1
                assert session.checkpoint.distance_m == 0.0
                # SpyPlacesClient returns 1 POI (< 2), so live_gps runs 80m + 200m quiet-street fallback
                assert [c["radius_m"] for c in spy_places.calls] == [80.0, 200.0]
                for call in spy_places.calls:
                    assert call["included_types"] == PLACES_LIVE_INCLUDED_TYPES
                    assert "place_of_worship" not in call["included_types"]

                pos_events = [e for e in emitted if isinstance(e, PositionEvent)]
                assert len(pos_events) == 1
                assert pos_events[0].lat == pytest.approx(start_lat)
                assert pos_events[0].lon == pytest.approx(start_lon)
                assert len(pos_events[0].wedge) >= 6
                mid_arc = pos_events[0].wedge[len(pos_events[0].wedge) // 2]
                assert abs(haversine_m(start_lat, start_lon, mid_arc[0], mid_arc[1]) - WEDGE_REACH_M) < 2.0

                # Intro prompt + context update must be Tokyo/Dogenzaka, NEVER Chinatown/Singapore
                all_turns_text = "\n".join(str(req["turns"]) for req in fake_live.client_contents)
                assert "Dogenzaka, Shibuya" in all_turns_text
                assert "chinatown" not in all_turns_text.lower()
                assert "singapore" not in all_turns_text.lower()

                # 3. Noisy GPS fix (> 35.0m accuracy) AFTER initial fix -> MUST be ignored
                noisy_lat, noisy_lon = destination_point(start_lat, start_lon, 90.0, 200.0)
                await session.handle_message(
                    GpsFixMessage(
                        lat=noisy_lat,
                        lon=noisy_lon,
                        heading_deg=90.0,
                        speed_mps=1.4,
                        accuracy_m=55.0,
                    )
                )
                await asyncio.sleep(0.02)
                assert session._live_gps_step == 1
                assert session.checkpoint.distance_m == 0.0
                assert len([e for e in emitted if isinstance(e, PositionEvent)]) == 1

                # Mark intro finished so guide is idle for POI narration on step 2
                guide.awaiting_turn_start = False
                guide._model_turn_pending = False
                guide.turn_open = False
                guide.playback_ends_at = 0.0

                # 4. Clean GPS fix 52m east -> accepted, updates distance_m (~52m), geocodes 2nd street,
                #    builds dynamic behind/current orientation hint, and narrates Tokyo POI
                await session.handle_message(
                    GpsFixMessage(
                        lat=step2_lat,
                        lon=step2_lon,
                        heading_deg=90.0,
                        speed_mps=1.3,
                        accuracy_m=9.0,
                    )
                )
                await asyncio.sleep(0.02)

                assert session._live_gps_step == 2
                assert 48.0 <= session.checkpoint.distance_m <= 56.0
                assert [c["radius_m"] for c in spy_places.calls] == [80.0, 200.0, 80.0, 200.0]
                assert "poi_tokyo_coffee" in session.checkpoint.mentioned_poi_ids
                assert any(
                    isinstance(e, NarrationStartEvent) and e.poi_id == "poi_tokyo_coffee"
                    for e in emitted
                )

                # Verify dynamic ReverseGeocoder behind/ahead orientation hint was injected
                context_updates = [
                    str(req["turns"])
                    for req in fake_live.client_contents
                    if req.get("turn_complete") is False
                ]
                assert len(context_updates) >= 2
                latest_ctx = context_updates[-1]
                assert "Behind you" in latest_ctx
                assert "Dogenzaka" in latest_ctx
                assert "Center Gai" in latest_ctx
                assert "chinatown" not in latest_ctx.lower()
                assert "singapore" not in latest_ctx.lower()

                # Verify POI narration prompt is location-agnostic (no Chinatown/Singapore)
                poi_prompts = [
                    str(req["turns"])
                    for req in fake_live.client_contents
                    if "Koffee Mameya Shibuya" in str(req["turns"]) and req.get("turn_complete") is True
                ]
                assert len(poi_prompts) == 1
                assert "Center Gai, Shibuya" in poi_prompts[0]
                assert "chinatown" not in poi_prompts[0].lower()
                assert "singapore" not in poi_prompts[0].lower()
            finally:
                await session.close()

    asyncio.run(_run())


def test_live_gps_mode_does_not_use_chinatown_fallback_pois_when_places_empty() -> None:
    async def _run() -> None:
        emitted: list[ServerEvent] = []

        async def capture(ev: ServerEvent) -> None:
            emitted.append(ev)

        guide, _ = _make_connected_guide()
        empty_places = SpyPlacesClient(pois_to_return=[])
        session = WalkSession(
            send_event=capture,
            guide=guide,
            places_client=empty_places,
            state_store=FirestoreStore(use_firestore=False),
            geocoder=ReverseGeocoder(api_key=""),
            auto_start_sim=True,
        )
        try:
            await session.handle_message(StartMessage(route="chinatown", source=PositionSource.live_gps))
            await session.handle_message(
                GpsFixMessage(lat=51.5074, lon=-0.1278, heading_deg=180.0, speed_mps=1.0, accuracy_m=10.0)
            )
            await asyncio.sleep(0.02)

            places_events = [e for e in emitted if isinstance(e, PlacesResultEvent)]
            assert len(places_events) == 1
            assert places_events[0].status == PlacesStatus.empty
            assert places_events[0].candidates == []
        finally:
            await session.close()

    asyncio.run(_run())


# =============================================================================
# 5. FirestoreStore Batched Telemetry Persistence & Chronological Merging
# =============================================================================


def test_firestore_store_batched_telemetry_merging_formatting_and_mock_subcollection() -> None:
    async def _run() -> None:
        # 1. In-memory fallback test: batched writes, chronological merge, list_sessions ordering, text format
        store = FirestoreStore(use_firestore=False)

        ckpt_old = SessionCheckpoint(
            session_id="sess_old",
            run_id="run_1",
            checkpoint_rev=1,
            route="chinatown",
            step=5,
            epoch=1,
            mode=AudioMode.STORYTELLING,
            source=PositionSource.simulator,
            started_at="2026-12-06T01:00:00+00:00",
        )
        ckpt_new = SessionCheckpoint(
            session_id="sess_new",
            run_id="run_2",
            checkpoint_rev=2,
            route="live_gps",
            step=12,
            epoch=3,
            mode=AudioMode.STORYTELLING,
            source=PositionSource.live_gps,
            started_at="2026-12-06T02:00:00+00:00",
            distance_m=320.5,
            barge_in_count=2,
        )
        await store.save_checkpoint(ckpt_old)
        await asyncio.sleep(0.01)
        await store.save_checkpoint(ckpt_new)

        # Append out-of-order server & client telemetry batches + raw PCM key that must be stripped
        seq1 = store.next_batch_seq("sess_new")
        seq2 = store.next_batch_seq("sess_new")
        assert (seq1, seq2) == (1, 2)

        await store.append_telemetry_batch(
            "sess_new",
            seq1,
            [
                {
                    "ts_ms": 1733450002500,
                    "source": "server",
                    "event": "places_result",
                    "message": "Places q_1: ok (3 candidates, 45ms)",
                    "data": {"pcm_b64": "SHOULD_BE_STRIPPED", "count": 3},
                },
                {
                    "ts_ms": 1733450005000,
                    "source": "server",
                    "event": "turn_complete",
                    "message": "",
                    "data": {"audio_ms": 1800},
                },
            ],
        )
        await store.append_telemetry_batch(
            "sess_new",
            seq2,
            [
                {
                    "ts_ms": 1733450001000,
                    "source": "client",
                    "event": "ws_open",
                    "message": "WebSocket open",
                    "data": {"raw_pcm": "STRIP_ME"},
                },
                {
                    "ts_ms": 1733450003200,
                    "source": "client",
                    "event": "gps_lock",
                    "message": "Live GPS lock acquired",
                    "data": {"accuracy_m": 7},
                },
            ],
        )

        # Chronological merge across batches (client & server interleaved by ts_ms)
        merged = await store.load_telemetry("sess_new")
        assert [e["ts_ms"] for e in merged] == [
            1733450001000,
            1733450002500,
            1733450003200,
            1733450005000,
        ]
        assert [e["source"] for e in merged] == ["client", "server", "client", "server"]
        assert "pcm_b64" not in merged[1]["data"]
        assert "raw_pcm" not in merged[0]["data"]

        # Text formatting check
        text_log = format_telemetry_text(merged)
        lines = text_log.splitlines()
        assert len(lines) == 4
        assert "[client] WebSocket open" in lines[0]
        assert "[server] Places q_1: ok (3 candidates, 45ms)" in lines[1]
        assert "[client] Live GPS lock acquired" in lines[2]
        assert "[server] turn_complete" in lines[3]  # empty message falls back to event name

        # list_sessions returns newest first with updated telemetry_event_count
        sessions = await store.list_sessions(limit=10)
        assert [s["session_id"] for s in sessions] == ["sess_new", "sess_old"]
        assert sessions[0]["telemetry_event_count"] == 4
        assert len(await store.list_sessions(limit=1)) == 1

        # 2. Verify Firestore subcollection path `walk_sessions/{sid}/telemetry/{batch_seq:06d}` with mock client
        written_docs: dict[str, dict[str, Any]] = {}

        class FakeDocSnap:
            def __init__(self, doc_id: str, data: dict[str, Any]) -> None:
                self.id = doc_id
                self._data = data
                self.exists = True

            def to_dict(self) -> dict[str, Any]:
                return dict(self._data)

        class FakeDocRef:
            def __init__(self, path: str) -> None:
                self.path = path

            async def set(self, data: dict[str, Any], merge: bool = False) -> None:
                written_docs[self.path] = dict(data)

            async def get(self) -> FakeDocSnap:
                data = written_docs.get(self.path)
                snap = FakeDocSnap(self.path.split("/")[-1], data or {})
                snap.exists = data is not None
                return snap

            def collection(self, name: str) -> "FakeCollectionRef":
                return FakeCollectionRef(f"{self.path}/{name}")

        class FakeCollectionRef:
            def __init__(self, path: str) -> None:
                self.path = path

            def document(self, doc_id: str) -> FakeDocRef:
                return FakeDocRef(f"{self.path}/{doc_id}")

            def order_by(self, *args: Any, **kwargs: Any) -> "FakeCollectionRef":
                return self

            def limit(self, *args: Any, **kwargs: Any) -> "FakeCollectionRef":
                return self

            def stream(self) -> list[FakeDocSnap]:
                prefix = self.path + "/"
                snaps: list[FakeDocSnap] = []
                for k, v in written_docs.items():
                    if k.startswith(prefix) and "/" not in k[len(prefix):]:
                        snaps.append(FakeDocSnap(k[len(prefix):], v))
                return snaps

        class FakeFirestoreClient:
            def collection(self, name: str) -> FakeCollectionRef:
                return FakeCollectionRef(name)

        mock_store = FirestoreStore(client=FakeFirestoreClient(), use_firestore=True)
        await mock_store.append_telemetry_batch(
            "sess_fs",
            7,
            [{"ts_ms": 1733450009000, "source": "server", "event": "session_ready", "message": "Ready"}],
        )
        assert "walk_sessions/sess_fs/telemetry/000007" in written_docs
        assert written_docs["walk_sessions/sess_fs/telemetry/000007"]["batch_seq"] == 7
        loaded_from_fs = await mock_store.load_telemetry("sess_fs")
        assert len(loaded_from_fs) == 1
        assert loaded_from_fs[0]["event"] == "session_ready"

    asyncio.run(_run())


# =============================================================================
# 6. WalkSession Telemetry Milestones, No-Raw-PCM Guarantee & Close Flush
# =============================================================================


def test_walk_session_records_milestones_ingests_client_telemetry_never_stores_pcm_and_flushes_on_close() -> None:
    async def _run() -> None:
        emitted: list[ServerEvent] = []

        async def capture(ev: ServerEvent) -> None:
            emitted.append(ev)

        guide, _ = _make_connected_guide()
        store = FirestoreStore(use_firestore=False)
        session = WalkSession(
            send_event=capture,
            guide=guide,
            places_client=SpyPlacesClient(),
            state_store=store,
            geocoder=ReverseGeocoder(api_key=""),
            auto_start_sim=False,
        )
        sid = session.checkpoint.session_id

        await session.handle_message(StartMessage(route="chinatown", source=PositionSource.live_gps))
        await session.handle_message(
            GpsFixMessage(lat=37.7749, lon=-122.4194, heading_deg=180.0, speed_mps=1.2, accuracy_m=6.0)
        )
        await asyncio.sleep(0.02)

        # Stream raw mic PCM from client and raw output PCM from model -> MUST NEVER enter telemetry!
        raw_mic_b64 = base64.b64encode(b"\x11\x22" * 320).decode("ascii")
        await session.handle_message(MicAudioMessage(pcm_b64=raw_mic_b64))
        guide._handle_server_content(
            _make_server_content(
                pcm_bytes=b"\x33\x44" * 480,
                output_text="Welcome to your walk.",
                turn_complete=True,
            )
        )
        await asyncio.sleep(0.02)

        # Trigger voice barge-in + preference update
        await session.handle_message(ControlMessage(action="voice_barge_in"))
        guide._handle_server_content(
            _make_server_content(
                input_text="Skip temples, focus on cafes instead.",
                input_finished=True,
            )
        )
        await asyncio.sleep(0.02)

        # Client sends batched telemetry including forbidden mic_audio/audio events and raw PCM keys
        await session.handle_message(
            ClientTelemetryMessage(
                entries=[
                    TelemetryEntry(
                        ts_ms=1733450000100,
                        source="client",
                        event="gps_lock",
                        epoch=1,
                        message="Client acquired GPS lock",
                        data={"accuracy_m": 6, "pcm_b64": "MUST_DROP_KEY"},
                    ),
                    TelemetryEntry(
                        ts_ms=1733450000200,
                        source="client",
                        event="mic_audio",
                        message="should be dropped entirely",
                        data={"pcm_b64": raw_mic_b64},
                    ),
                    TelemetryEntry(
                        ts_ms=1733450000300,
                        source="client",
                        event="audio",
                        message="should also be dropped",
                        data={"audio": "raw"},
                    ),
                ]
            )
        )

        # Close session -> flushes remaining telemetry buffer + final summary checkpoint
        await session.close()

        entries = await store.load_telemetry(sid)
        event_names = [e["event"] for e in entries]
        for expected in (
            "session_ready",
            "gps_fix",
            "places_result",
            "location_context_injected",
            "narration_start",
            "turn_complete",
            "audio_clear",
            "preference_updated",
            "gps_lock",
            "session_closed",
        ):
            assert expected in event_names, f"Missing expected telemetry event {expected!r} in {event_names}"

        # Strictly ZERO raw PCM audio events or keys anywhere in persisted telemetry
        assert "mic_audio" not in event_names
        assert "audio" not in event_names
        serialized = json.dumps(entries)
        assert raw_mic_b64 not in serialized
        assert "MUST_DROP_KEY" not in serialized
        for e in entries:
            data = e.get("data") or {}
            for forbidden in ("pcm_b64", "pcm_bytes", "audio", "raw_pcm"):
                assert forbidden not in data

        # Final checkpoint saved cleanly with ended_at & summary counts
        ckpt = await store.load_checkpoint(sid)
        assert ckpt is not None
        assert ckpt.ended_at is not None
        assert ckpt.barge_in_count >= 1
        assert ckpt.places_query_count >= 1
        assert ckpt.telemetry_event_count >= len(entries)

    asyncio.run(_run())


# =============================================================================
# 7. FastAPI TestClient End-to-End Telemetry & Sessions HTTP API Checks
# =============================================================================


def test_http_telemetry_endpoints_json_beacon_text_and_token_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    isolated_store = FirestoreStore(use_firestore=False)
    monkeypatch.setattr(main_module, "state_store", isolated_store)
    monkeypatch.delenv("TELEMETRY_API_TOKEN", raising=False)

    # Seed two sessions into isolated_store so GET /api/sessions returns them
    asyncio.run(
        isolated_store.save_checkpoint(
            SessionCheckpoint(
                session_id="sess_http_1",
                run_id="run_http_1",
                checkpoint_rev=1,
                route="live_gps",
                step=3,
                epoch=2,
                mode=AudioMode.STORYTELLING,
                source=PositionSource.live_gps,
                distance_m=145.0,
                barge_in_count=1,
            )
        )
    )

    client = TestClient(main_module.app)

    # 1. POST /api/telemetry with application/json (filters out mic_audio & raw PCM keys)
    json_payload = {
        "session_id": "sess_http_1",
        "entries": [
            {
                "ts_ms": 1733451002000,
                "source": "client",
                "event": "barge_in",
                "epoch": 2,
                "message": "Hands-free barge-in local clear 0.1ms",
                "data": {"clear_ms": 0.1, "pcm_b64": "DROP_ME"},
            },
            {
                "ts_ms": 1733451002100,
                "source": "client",
                "event": "mic_audio",
                "message": "raw mic",
                "data": {"pcm_b64": "AAAA"},
            },
        ],
    }
    resp_json = client.post(
        "/api/telemetry",
        content=json.dumps(json_payload),
        headers={"Content-Type": "application/json"},
    )
    assert resp_json.status_code == 200
    assert resp_json.json() == {"status": "ok", "accepted": 1}

    # 2. POST /api/telemetry with text/plain (navigator.sendBeacon fallback)
    beacon_payload = {
        "session_id": "sess_http_1",
        "entries": [
            {
                "ts_ms": 1733451001000,
                "source": "client",
                "event": "ws_open",
                "epoch": 1,
                "message": "Beacon flush before pagehide",
                "data": {"reason": "pagehide"},
            }
        ],
    }
    resp_beacon = client.post(
        "/api/telemetry",
        content=json.dumps(beacon_payload),
        headers={"Content-Type": "text/plain;charset=UTF-8"},
    )
    assert resp_beacon.status_code == 200
    assert resp_beacon.json() == {"status": "ok", "accepted": 1}

    # Validation error checks
    assert client.post("/api/telemetry", content="").status_code == 400
    assert client.post("/api/telemetry", content="not-json").status_code == 400
    assert client.post("/api/telemetry", json={"entries": []}).status_code == 400

    # 3. GET /api/sessions (open when TELEMETRY_API_TOKEN is unset)
    sessions_resp = client.get("/api/sessions?limit=20")
    assert sessions_resp.status_code == 200
    sessions_data = sessions_resp.json()["sessions"]
    assert len(sessions_data) == 1
    assert sessions_data[0]["session_id"] == "sess_http_1"
    assert sessions_data[0]["source"] == "live_gps"
    assert sessions_data[0]["telemetry_event_count"] == 2

    # 4. GET /api/sessions/{id}/telemetry?format=json -> chronologically sorted & sanitized
    telem_json_resp = client.get("/api/sessions/sess_http_1/telemetry?format=json")
    assert telem_json_resp.status_code == 200
    telem_body = telem_json_resp.json()
    assert telem_body["session_id"] == "sess_http_1"
    assert telem_body["count"] == 2
    assert [e["ts_ms"] for e in telem_body["entries"]] == [1733451001000, 1733451002000]
    assert "pcm_b64" not in telem_body["entries"][1]["data"]

    # 5. GET /api/sessions/{id}/telemetry?format=text -> text/plain formatted log
    telem_text_resp = client.get("/api/sessions/sess_http_1/telemetry?format=text")
    assert telem_text_resp.status_code == 200
    assert telem_text_resp.headers["content-type"].startswith("text/plain")
    text_lines = telem_text_resp.text.splitlines()
    assert len(text_lines) == 2
    assert "[client] Beacon flush before pagehide" in text_lines[0]
    assert "[client] Hands-free barge-in local clear 0.1ms" in text_lines[1]

    # 6. Optional TELEMETRY_API_TOKEN auth guard
    monkeypatch.setenv("TELEMETRY_API_TOKEN", "SUPER_SECRET_TELEM_TOKEN")
    monkeypatch.setenv("GOOGLE_MAPS_GEOCODING_API_KEY", "SUPER_SECRET_GEOCODE_KEY")

    # Secrets MUST NEVER leak via /health or /api/config
    cfg_text = client.get("/api/config").text
    assert "SUPER_SECRET_TELEM_TOKEN" not in cfg_text
    assert "SUPER_SECRET_GEOCODE_KEY" not in cfg_text
    assert "TELEMETRY_API_TOKEN" not in cfg_text
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert set(health_resp.json().keys()) == {"status", "model_default"}

    # Missing or wrong token -> 401
    assert client.get("/api/sessions").status_code == 401
    assert client.get("/api/sessions/sess_http_1/telemetry?format=json").status_code == 401
    assert (
        client.get("/api/sessions", headers={"Authorization": "Bearer WRONG_TOKEN"}).status_code
        == 401
    )

    # Valid Bearer header, X-Telemetry-Token header, and ?token= query param -> 200
    assert (
        client.get(
            "/api/sessions",
            headers={"Authorization": "Bearer SUPER_SECRET_TELEM_TOKEN"},
        ).status_code
        == 200
    )
    assert (
        client.get(
            "/api/sessions/sess_http_1/telemetry?format=text",
            headers={"X-Telemetry-Token": "SUPER_SECRET_TELEM_TOKEN"},
        ).status_code
        == 200
    )
    assert (
        client.get(
            "/api/sessions/sess_http_1/telemetry?format=json&token=SUPER_SECRET_TELEM_TOKEN"
        ).status_code
        == 200
    )

    # PWA manifest served cleanly
    manifest_resp = client.get("/static/manifest.json")
    assert manifest_resp.status_code == 200
    manifest_data = manifest_resp.json()
    assert manifest_data["display"] == "standalone"
    assert manifest_data["theme_color"] == "#0b111d"


# =============================================================================
# 8. Optional APP_ACCESS_PASSWORD Gate, /walk & /dev Routes, and WS 4401 Check
# =============================================================================


def test_app_access_password_gate_routes_cookie_auth_and_ws_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import hashlib
    import hmac

    from starlette.websockets import WebSocketDisconnect

    isolated_store = FirestoreStore(use_firestore=False)
    monkeypatch.setattr(main_module, "state_store", isolated_store)
    monkeypatch.delenv("APP_ACCESS_PASSWORD", raising=False)
    monkeypatch.delenv("TELEMETRY_API_TOKEN", raising=False)

    client = TestClient(main_module.app)

    # 1. When APP_ACCESS_PASSWORD is unset, /, /walk, /dev, /api/config, and /api/sessions are 100% open
    for path in ("/", "/walk", "/dev"):
        resp = client.get(path)
        assert resp.status_code == 200
        assert "btnMobileStartStop" in resp.text
        assert "btnDownloadSessionJson" in resp.text

    assert client.get("/api/config").status_code == 200
    assert client.get("/api/sessions").status_code == 200

    # 2. Enable APP_ACCESS_PASSWORD
    secret_pw = "MyStreetWalk!2026"
    monkeypatch.setenv("APP_ACCESS_PASSWORD", secret_pw)
    monkeypatch.setenv("TELEMETRY_API_TOKEN", "ALT_TELEM_TOKEN")

    # /health and /static/* remain ALWAYS open & leak zero secrets
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert set(health_resp.json().keys()) == {"status", "model_default"}
    assert secret_pw not in health_resp.text
    assert client.get("/static/manifest.json").status_code == 200
    assert client.get("/static/styles.css").status_code == 200

    # /, /walk, /dev return the dark mobile unlock HTML page when unauthorized (and never leak password)
    for path in ("/", "/walk", "/dev"):
        resp = client.get(path)
        assert resp.status_code == 200
        assert "unlockForm" in resp.text
        assert "/api/auth/login" in resp.text
        assert secret_pw not in resp.text

    # API endpoints return 401 when unauthorized
    assert client.get("/api/config").status_code == 401
    assert client.post("/api/telemetry", json={"session_id": "s1", "entries": []}).status_code == 401
    assert client.get("/api/sessions").status_code == 401
    assert client.get("/api/sessions/s1/telemetry?format=json").status_code == 401

    # WS /ws rejects unauthorized clients before accepting (closes with code 4401)
    with pytest.raises(WebSocketDisconnect) as ws_exc:
        with client.websocket_connect("/ws"):
            pass
    assert ws_exc.value.code == 4401

    # TELEMETRY_API_TOKEN still authorizes /api/sessions* (not /api/config)
    assert client.get("/api/sessions?token=ALT_TELEM_TOKEN").status_code == 200
    assert (
        client.get("/api/sessions/s1/telemetry?format=json&token=ALT_TELEM_TOKEN").status_code
        == 200
    )
    assert client.get("/api/config?token=ALT_TELEM_TOKEN").status_code == 401

    # X-Access-Password header authorizes API & page endpoints directly
    assert client.get("/api/config", headers={"X-Access-Password": secret_pw}).status_code == 200
    assert (
        "btnMobileStartStop"
        in client.get("/walk", headers={"X-Access-Password": secret_pw}).text
    )

    # POST /api/auth/login rejects wrong password with 401
    bad_login = client.post("/api/auth/login", json={"password": "wrong"})
    assert bad_login.status_code == 401

    # POST /api/auth/login with JSON password sets deterministic HMAC-SHA256 HttpOnly cookie
    expected_token = hmac.new(
        secret_pw.encode("utf-8"), b"walk-auth-v1", hashlib.sha256
    ).hexdigest()
    ok_login = client.post(
        "/api/auth/login",
        json={"password": secret_pw},
        headers={"X-Forwarded-Proto": "https"},
    )
    assert ok_login.status_code == 200
    assert ok_login.json() == {"status": "ok"}
    set_cookie_hdr = ok_login.headers.get("set-cookie", "")
    assert f"walk_auth={expected_token}" in set_cookie_hdr
    assert "HttpOnly" in set_cookie_hdr
    assert "SameSite=lax" in set_cookie_hdr.lower().replace("samesite=lax", "SameSite=lax")
    assert "Max-Age=2592000" in set_cookie_hdr
    assert "Secure" in set_cookie_hdr

    # Authorized cookie unlocks /, /walk, /dev, /api/config, /api/telemetry, /api/sessions, and WS /ws
    authed_client = TestClient(main_module.app, cookies={"walk_auth": expected_token})
    for path in ("/", "/walk", "/dev"):
        resp = authed_client.get(path)
        assert resp.status_code == 200
        assert "btnMobileStartStop" in resp.text

    cfg_resp = authed_client.get("/api/config")
    assert cfg_resp.status_code == 200
    assert secret_pw not in cfg_resp.text
    assert "ALT_TELEM_TOKEN" not in cfg_resp.text

    telem_post = authed_client.post(
        "/api/telemetry",
        json={
            "session_id": "sess_auth_1",
            "entries": [
                {
                    "ts_ms": 1733452000000,
                    "source": "client",
                    "event": "mobile_start_walk",
                    "message": "Started walk",
                }
            ],
        },
    )
    assert telem_post.status_code == 200
    assert telem_post.json() == {"status": "ok", "accepted": 1}
    assert authed_client.get("/api/sessions").status_code == 200
    assert (
        authed_client.get("/api/sessions/sess_auth_1/telemetry?format=json").status_code
        == 200
    )

    # Authorized WebSocket connects cleanly
    with client.websocket_connect("/ws", headers={"Cookie": f"walk_auth={expected_token}"}) as ws:
        # Sending an invalid message proves handshake accepted and WS loop is live
        ws.send_json({"type": "not_a_real_msg"})
        err_ev = ws.receive_json()
        assert err_ev["type"] == "error"
        assert err_ev["code"] == "invalid_message"

    # Form-encoded POST /api/auth/login also works
    form_client = TestClient(main_module.app)
    form_login = form_client.post(
        "/api/auth/login",
        content=f"password={secret_pw}",
        headers={"Content-Type": "application/x-www-form-urlencoded"},
    )
    assert form_login.status_code == 200
    assert form_login.cookies.get("walk_auth") == expected_token

    # POST /api/auth/logout clears the cookie and locks the client back out
    logout_resp = form_client.post("/api/auth/logout")
    assert logout_resp.status_code == 200
    assert form_client.get("/api/config").status_code == 401
