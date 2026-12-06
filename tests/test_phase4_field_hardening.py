"""Phase 4 field-hardening tests: WS send_lock/ping-pong, Server-VAD voice_end & 12s ceiling, Nominatim geocoder fallback, and 200m quiet-street Places fallback."""

from __future__ import annotations

import asyncio
import json
import sys
import time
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
from app.firestore_store import FirestoreStore
from app.gemini_live import (
    LIVE_GPS_SYSTEM_INSTRUCTION,
    QA_STALL_HARD_CEILING_S,
    GuideSession,
    build_system_instruction,
)
from app.geocoder import (
    DEFAULT_REQUERY_DISPLACEMENT_M,
    NOMINATIM_URL,
    NOMINATIM_USER_AGENT,
    ReverseGeocoder,
)
from app.schemas import (
    PLACES_LIVE_INCLUDED_TYPES,
    PLACES_SEARCH_RADIUS_M,
    GpsFixMessage,
    PlacesStatus,
    POI,
    PositionFix,
    PositionSource,
    ServerEvent,
    StartMessage,
)
from app.session import LIVE_GPS_FALLBACK_PLACES_RADIUS_M, WalkSession
from app.vector_engine import destination_point


class FakeLiveSession:
    def __init__(self) -> None:
        self.client_contents: list[dict[str, Any]] = []
        self.realtime_inputs: list[dict[str, Any]] = []

    async def send_client_content(self, **kwargs: Any) -> None:
        self.client_contents.append(kwargs)

    async def send_realtime_input(self, **kwargs: Any) -> None:
        self.realtime_inputs.append(kwargs)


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
# 1. Per-WebSocket send_lock, ping/pong heartbeat & version bump
# =============================================================================


def test_ws_ping_pong_heartbeat_and_version_bump() -> None:
    assert main_module.APP_VERSION == "v0.3.1-live-gps"
    assert main_module.APP_UPDATED_AT == "2026-12-06 14:20 SGT"

    client = TestClient(main_module.app)
    cfg = client.get("/api/config")
    assert cfg.status_code == 200
    assert "v0.3.1-live-gps" in cfg.json()["build_label"]

    with client.websocket_connect("/ws") as ws:
        ws.send_json({"type": "ping", "ts": 1733460000123})
        pong = ws.receive_json()
        assert pong == {"type": "pong", "ts": 1733460000123}

        # Invalid message still returns invalid_message cleanly after ping/pong
        ws.send_json({"type": "not_a_real_message"})
        err = ws.receive_json()
        assert err["type"] == "error"
        assert err["code"] == "invalid_message"


# =============================================================================
# 2. Safe Server-VAD-gated voice_end flush, 12s QA stall ceiling & Live GPS prompt
# =============================================================================


def test_live_gps_system_instruction_explicit_location_awareness() -> None:
    instr = build_system_instruction(PositionSource.live_gps)
    assert instr == LIVE_GPS_SYSTEM_INSTRUCTION
    assert "chinatown" not in instr.lower()
    assert "singapore" not in instr.lower()
    assert "[CONTEXT UPDATE]" in instr
    assert "NEVER claim you do not know" in instr


def test_server_vad_gated_voice_end_flush_and_hard_12s_stall_ceiling() -> None:
    async def _run() -> None:
        guide = GuideSession(api_key="test-key")
        fake_live = FakeLiveSession()
        guide._session = fake_live
        guide._running = True

        # 1. Client-only voice_barge_in without transcript or server VAD must NOT flush audio_stream_end
        await guide.voice_barge_in(source="client_speech_onset")
        assert guide._qa_open is True
        assert guide._qa_opened_by_server_vad is False
        guide._qa_started_mono = time.monotonic() - 2.0
        await guide.voice_end()
        assert not any(req.get("audio_stream_end") is True for req in fake_live.realtime_inputs)

        # Reset for Server VAD scenario
        await guide.reset_epoch("test_reset")
        fake_live.realtime_inputs.clear()

        # 2. Server VAD opens idle QA turn with empty transcript:
        #    < 1.0s elapsed -> does NOT flush yet
        guide._handle_voice_activity(SimpleNamespace(voice_activity_type="ACTIVITY_START"))
        assert guide._qa_open is True
        assert guide._qa_opened_by_server_vad is True
        assert guide._qa_started_mono > 0.0

        await guide.voice_end()
        assert not any(req.get("audio_stream_end") is True for req in fake_live.realtime_inputs)

        #    >= 1.0s elapsed -> DOES flush audio_stream_end=True even with empty transcript
        guide._qa_started_mono = time.monotonic() - 1.2
        await guide.voice_end()
        assert any(req.get("audio_stream_end") is True for req in fake_live.realtime_inputs)

        # 3. Non-resetting 12s hard stall ceiling:
        #    Record effective sleep durations when re-arming watchdog under continuous noise
        recorded_timeouts: list[float] = []

        async def spy_watchdog_coro(expected_epoch: int, expected_utt: str, timeout_s: float) -> None:
            recorded_timeouts.append(timeout_s)
            await asyncio.sleep(timeout_s)

        guide._qa_watchdog_coro = spy_watchdog_coro  # type: ignore[method-assign]

        # Simulate QA turn already open for 11.6s (near 12s hard ceiling)
        guide._qa_started_mono = time.monotonic() - (QA_STALL_HARD_CEILING_S - 0.4)
        guide._schedule_qa_watchdog(guide.epoch, guide.utterance_id)
        await asyncio.sleep(0.01)
        assert len(recorded_timeouts) == 1
        assert recorded_timeouts[0] == pytest.approx(0.5, abs=0.05)

        # Repeated re-arming after 14s elapsed still clamps to 0.5s (never resets back to 15s!)
        guide._qa_started_mono = time.monotonic() - 14.0
        guide._schedule_qa_watchdog(guide.epoch, guide.utterance_id)
        await asyncio.sleep(0.01)
        assert len(recorded_timeouts) == 2
        assert recorded_timeouts[1] == pytest.approx(0.5, abs=0.05)

        guide._cancel_qa_watchdog()

    asyncio.run(_run())


# =============================================================================
# 3. ReverseGeocoder: unfrozen coordinates, 70m threshold & Nominatim fallback
# =============================================================================


def test_geocoder_unfreezes_coordinates_70m_requery_and_nominatim_fallback() -> None:
    async def _run() -> None:
        assert DEFAULT_REQUERY_DISPLACEMENT_M == 70.0

        # 1. Offline / failing geocoding NEVER freezes previous coordinates on movement
        offline = ReverseGeocoder(api_key="")
        c1 = await offline.reverse_geocode(1.3000, 103.8500)
        c2 = await offline.reverse_geocode(1.3005, 103.8505)
        assert "1.3000" in c1 and "103.8500" in c1
        assert "1.3005" in c2 and "103.8505" in c2
        assert c1 != c2

        # 2. Google REQUEST_DENIED -> caches _google_disabled=True -> falls back to Nominatim
        google_calls = 0
        nominatim_calls = 0
        nominatim_headers: list[dict[str, str]] = []
        nominatim_streets = [
            {"road": "Orchard Road", "suburb": "Orchard"},
            {"pedestrian": "Emerald Hill Road", "neighbourhood": "Cairnhill"},
        ]

        def dual_handler(request: httpx.Request) -> httpx.Response:
            nonlocal google_calls, nominatim_calls
            url_str = str(request.url)
            if "maps.googleapis.com" in url_str:
                google_calls += 1
                return httpx.Response(200, json={"status": "REQUEST_DENIED", "results": []})
            if NOMINATIM_URL in url_str:
                nominatim_headers.append(dict(request.headers))
                idx = min(nominatim_calls, len(nominatim_streets) - 1)
                nominatim_calls += 1
                return httpx.Response(
                    200,
                    json={"address": nominatim_streets[idx], "display_name": "Fallback Name"},
                )
            return httpx.Response(404)

        async with httpx.AsyncClient(transport=httpx.MockTransport(dual_handler)) as mock_http:
            geo = ReverseGeocoder(api_key="restricted-key", http_client=mock_http)
            lat0, lon0 = 1.3048, 103.8318

            # First lookup: hits Google (REQUEST_DENIED) -> disables Google -> hits Nominatim
            lbl1 = await geo.reverse_geocode(lat0, lon0)
            assert lbl1 == "Orchard Road, Orchard"
            assert geo._google_disabled is True
            assert google_calls == 1
            assert nominatim_calls == 1
            assert nominatim_headers[0].get("user-agent") == NOMINATIM_USER_AGENT

            # Move 40m (< 70m) -> cached real street, 0 new HTTP calls
            lat_40, lon_40 = destination_point(lat0, lon0, 90.0, 40.0)
            lbl_cached = await geo.reverse_geocode(lat_40, lon_40)
            assert lbl_cached == "Orchard Road, Orchard"
            assert google_calls == 1
            assert nominatim_calls == 1

            # Move 85m (>= 70m) -> skips Google completely, hits Nominatim directly!
            lat_85, lon_85 = destination_point(lat0, lon0, 90.0, 85.0)
            lbl2 = await geo.reverse_geocode(lat_85, lon_85)
            assert lbl2 == "Emerald Hill Road, Cairnhill"
            assert google_calls == 1  # NEVER called Google again!
            assert nominatim_calls == 2
            assert geo.recent_streets == ["Orchard Road", "Emerald Hill Road"]

        # 3. Google HTTP 403 also disables Google and falls back to Nominatim
        g403_calls = 0

        def handler_403(request: httpx.Request) -> httpx.Response:
            nonlocal g403_calls
            if "maps.googleapis.com" in str(request.url):
                g403_calls += 1
                return httpx.Response(403, text="Forbidden")
            return httpx.Response(
                200,
                json={"address": {"footway": "Riverside Path", "city_district": "Central"}},
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_403)) as mock_http:
            geo403 = ReverseGeocoder(api_key="key403", http_client=mock_http)
            lbl = await geo403.reverse_geocode(1.2900, 103.8500)
            assert lbl == "Riverside Path, Central"
            assert geo403._google_disabled is True
            assert g403_calls == 1

        # 4. When both Google & Nominatim fail at two different positions, coordinates stay fresh
        def both_fail(request: httpx.Request) -> httpx.Response:
            return httpx.Response(500, text="error")

        async with httpx.AsyncClient(transport=httpx.MockTransport(both_fail)) as mock_http:
            geo_fail = ReverseGeocoder(api_key="k", http_client=mock_http)
            f1 = await geo_fail.reverse_geocode(1.2800, 103.8400)
            f2 = await geo_fail.reverse_geocode(1.2810, 103.8410)
            assert "1.2800" in f1 and "103.8400" in f1
            assert "1.2810" in f2 and "103.8410" in f2
            assert f1 != f2

    asyncio.run(_run())


# =============================================================================
# 4. Wider 200m quiet-street Places fallback in live_gps mode only
# =============================================================================


def test_live_gps_200m_quiet_street_places_fallback() -> None:
    async def _run() -> None:
        class RadiusAwarePlacesClient:
            def __init__(self, pois_80m: list[POI], pois_200m: list[POI]) -> None:
                self.pois_80m = pois_80m
                self.pois_200m = pois_200m
                self.calls: list[dict[str, Any]] = []

            async def search_nearby(
                self,
                lat: float,
                lon: float,
                radius_m: float = PLACES_SEARCH_RADIUS_M,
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
                pois = self.pois_200m if radius_m >= 150.0 else self.pois_80m
                if not pois:
                    return PlacesStatus.empty, 15, []
                return PlacesStatus.ok, 20, list(pois)

        p1 = POI(id="p1", name="Quiet Cafe", lat=35.6600, lon=139.7005, types=["cafe"])
        p2 = POI(id="p2", name="Park Bench Plaza", lat=35.6606, lon=139.7010, types=["park"])
        p3 = POI(id="p3", name="Corner Bakery", lat=35.6610, lon=139.7012, types=["bakery"])

        async def noop_emit(_: ServerEvent) -> None:
            pass

        # Case A: live_gps with < 2 POIs at 80m -> runs single 200m fallback and returns richer result
        guide_a, _ = _make_connected_guide()
        places_a = RadiusAwarePlacesClient(pois_80m=[p1], pois_200m=[p1, p2, p3])
        sess_a = WalkSession(
            send_event=noop_emit,
            guide=guide_a,
            places_client=places_a,
            state_store=FirestoreStore(use_firestore=False),
            geocoder=ReverseGeocoder(api_key=""),
            auto_start_sim=False,
        )
        try:
            await sess_a.handle_message(StartMessage(source=PositionSource.live_gps))
            await sess_a.handle_message(
                GpsFixMessage(lat=35.6595, lon=139.7004, heading_deg=45.0, accuracy_m=8.0)
            )
            assert len(places_a.calls) == 2
            assert places_a.calls[0]["radius_m"] == PLACES_SEARCH_RADIUS_M
            assert places_a.calls[1]["radius_m"] == LIVE_GPS_FALLBACK_PLACES_RADIUS_M == 200.0
            assert places_a.calls[1]["included_types"] == PLACES_LIVE_INCLUDED_TYPES
            assert len(sess_a._cached_pois) == 3
        finally:
            await sess_a.close()

        # Case B: live_gps with >= 2 POIs at 80m -> does NOT run 200m fallback
        guide_b, _ = _make_connected_guide()
        places_b = RadiusAwarePlacesClient(pois_80m=[p1, p2], pois_200m=[p1, p2, p3])
        sess_b = WalkSession(
            send_event=noop_emit,
            guide=guide_b,
            places_client=places_b,
            state_store=FirestoreStore(use_firestore=False),
            geocoder=ReverseGeocoder(api_key=""),
            auto_start_sim=False,
        )
        try:
            await sess_b.handle_message(StartMessage(source=PositionSource.live_gps))
            await sess_b.handle_message(
                GpsFixMessage(lat=35.6595, lon=139.7004, heading_deg=45.0, accuracy_m=8.0)
            )
            assert len(places_b.calls) == 1
            assert places_b.calls[0]["radius_m"] == PLACES_SEARCH_RADIUS_M
        finally:
            await sess_b.close()

        # Case C: simulator mode NEVER runs 200m fallback even when 80m returns 0 POIs
        guide_c, _ = _make_connected_guide()
        places_c = RadiusAwarePlacesClient(pois_80m=[], pois_200m=[p1, p2])
        sess_c = WalkSession(
            send_event=noop_emit,
            guide=guide_c,
            places_client=places_c,
            state_store=FirestoreStore(use_firestore=False),
            auto_start_sim=False,
        )
        try:
            await sess_c.handle_message(StartMessage(route="chinatown", source=PositionSource.simulator))
            fix = PositionFix(
                step=1, total_steps=24, segment=0, lat=1.2835, lon=103.8440,
                heading_deg=110.0, speed_mps=1.3, wedge=[],
            )
            await sess_c.on_position_fix(fix)
            assert len(places_c.calls) == 1
            assert places_c.calls[0]["radius_m"] == PLACES_SEARCH_RADIUS_M
        finally:
            await sess_c.close()

    asyncio.run(_run())
