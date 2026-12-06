"""Session orchestrator owning the WebSocket lifecycle, simulator loop, epoch, mode, and preference state.

Wires ChinatownSimulator, VectorEngine, PlacesClient, FirestoreStore, and GuideSession
into one single-worker async lifecycle per WebSocket client.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from typing import Any, Literal

from app.firestore_store import FirestoreStore
from app.gemini_live import GuideSession, build_system_instruction
from app.geocoder import ReverseGeocoder
from app.places_client import PlacesClient
from app.schemas import (
    PLACES_LIVE_INCLUDED_TYPES,
    PLACES_SEARCH_RADIUS_M,
    SIM_TICK_S,
    WEDGE_HALF_ANGLE_DEG,
    WEDGE_REACH_M,
    AudioClearEvent,
    AudioEvent,
    AudioMode,
    Candidate,
    ClientMessage,
    ClientTelemetryMessage,
    ControlMessage,
    ErrorEvent,
    GpsFixMessage,
    GuideSessionProtocol,
    MicAudioMessage,
    ModeEvent,
    NarrationKind,
    NarrationStartEvent,
    NavEvent,
    PlacesClientProtocol,
    PlacesResultEvent,
    PlacesStatus,
    PlaybackMessage,
    PlaybackState,
    POI,
    PositionEvent,
    PositionFix,
    PositionSource,
    PreferenceUpdatedEvent,
    PttMessage,
    ServerEvent,
    SessionCheckpoint,
    SessionConfigPayload,
    SessionReadyEvent,
    SetRouteMessage,
    SimState,
    SimStateEvent,
    StartMessage,
    StateStoreProtocol,
    TelemetryEntry,
    TranscriptEvent,
    TurnCompleteEvent,
    UserPreference,
    VectorEngineProtocol,
)
from app.simulator import ChinatownSimulator
from app.vector_engine import VectorEngine, haversine_m

logger = logging.getLogger(__name__)

SendEventFn = Callable[[ServerEvent], Awaitable[None]]

TEMPLE_CATEGORIES = ["hindu_temple", "buddhist_temple", "shinto_shrine"]
FOOD_CATEGORIES = ["food_court", "market"]
MUSEUM_CATEGORIES = ["museum"]
CAFE_CATEGORIES = ["cafe"]
HISTORY_CATEGORIES = ["historical_landmark", "historical_place", "cultural_landmark"]

_NEGATION_RE = re.compile(
    r"\b(enough|skip|no more|avoid|tired of|less|don'?t|do not|stop|done with|sick of|rather not|not interested)\b",
    re.IGNORECASE,
)
_TEMPLE_RE = re.compile(r"\b(temple|temples|shrine|shrines|worship|monastery)\b", re.IGNORECASE)
_FOOD_RE = re.compile(
    r"\b(food|hawker|hawkers|eat|eating|dining|culinary|snack|snacks|street food|market|markets|hungry|dishes|cuisine|lunch|dinner)\b",
    re.IGNORECASE,
)
_FOOD_NEGATION_RE = re.compile(
    r"\b(enough|skip|no more|avoid|don'?t|stop|done with)\b[^.?!,;]{0,25}\b(food|hawker|eat|eating|market)\b",
    re.IGNORECASE,
)
_CAFE_RE = re.compile(r"\b(cafe|cafes|coffee|kopi|kopitiam|tea house|teahouse|espresso|bakery)\b", re.IGNORECASE)
_HISTORY_RE = re.compile(r"\b(history|historical|heritage|architecture|architectural|shophouse|shophouses|origins)\b", re.IGNORECASE)
_MUSEUM_RE = re.compile(r"\b(museum|museums|gallery|galleries)\b", re.IGNORECASE)

PHASE1_CHINATOWN_INTRO_PROMPT = (
    "We are beginning our walk along Pagoda Street in Chinatown, Singapore, heading toward "
    "South Bridge Road and the historic Sri Mariamman Temple. Give a warm, vivid 3-sentence "
    "welcome introducing the painted shophouses, bustling five-foot ways, and the scent of "
    "roasting bak kwa and tea shops ahead."
)

PHASE1_FORCE_NAV_CUE = "Crossing ahead at Sago Street. Pause and check for turning traffic."
NAV_SAFETY_TIMEOUT_S = 12.0
LIVE_GPS_MAX_ACCURACY_M = 35.0
LIVE_GPS_FALLBACK_PLACES_RADIUS_M = 200.0
TELEMETRY_FLUSH_BATCH_SIZE = 30
TELEMETRY_FLUSH_INTERVAL_S = 10.0
_RAW_AUDIO_KEYS = frozenset({"pcm_b64", "pcm_bytes", "audio", "raw_pcm"})


def _dedupe_extend(target: list[str], items: list[str]) -> list[str]:
    result = list(target)
    for item in items:
        if item not in result:
            result.append(item)
    return result


def _bearing_direction_phrase(rel_bearing_deg: float) -> str:
    if abs(rel_bearing_deg) <= 12.0:
        return "directly ahead of you"
    if rel_bearing_deg < 0:
        return "just ahead on your left"
    return "just ahead on your right"


def extract_preference_update(
    text: str,
    current: UserPreference,
) -> tuple[UserPreference, bool]:
    """Deterministic voice preference extractor from finalized user transcripts.

    Returns (updated_preference, changed).
    """
    cleaned = text.strip()
    if not cleaned:
        return current, False

    excluded = list(current.excluded_categories)
    preferred = list(current.preferred_categories)
    changed = False

    has_temple = bool(_TEMPLE_RE.search(cleaned))
    has_negation = bool(_NEGATION_RE.search(cleaned))
    has_food = bool(_FOOD_RE.search(cleaned))
    has_food_negation = bool(_FOOD_NEGATION_RE.search(cleaned))
    has_cafe = bool(_CAFE_RE.search(cleaned))
    has_history = bool(_HISTORY_RE.search(cleaned))
    has_museum = bool(_MUSEUM_RE.search(cleaned))

    # Avoid temples / shrines (e.g., "I've seen enough temples. Tell me about food instead.")
    if has_temple and (has_negation or "instead" in cleaned.lower()):
        new_excluded = _dedupe_extend(excluded, TEMPLE_CATEGORIES)
        new_preferred = [c for c in preferred if c not in TEMPLE_CATEGORIES]
        if new_excluded != excluded or new_preferred != preferred:
            excluded = new_excluded
            preferred = new_preferred
            changed = True
    elif has_temple and not has_negation:
        new_preferred = _dedupe_extend(preferred, TEMPLE_CATEGORIES)
        new_excluded = [c for c in excluded if c not in TEMPLE_CATEGORIES]
        if new_preferred != preferred or new_excluded != excluded:
            preferred = new_preferred
            excluded = new_excluded
            changed = True

    # Prefer (or avoid) food & markets
    if has_food and not has_food_negation:
        new_preferred = _dedupe_extend(preferred, FOOD_CATEGORIES)
        new_excluded = [c for c in excluded if c not in FOOD_CATEGORIES]
        if new_preferred != preferred or new_excluded != excluded:
            preferred = new_preferred
            excluded = new_excluded
            changed = True
    elif has_food_negation:
        new_excluded = _dedupe_extend(excluded, FOOD_CATEGORIES)
        new_preferred = [c for c in preferred if c not in FOOD_CATEGORIES]
        if new_excluded != excluded or new_preferred != preferred:
            excluded = new_excluded
            preferred = new_preferred
            changed = True

    # Cafe / coffee / tea steering
    if has_cafe and not has_negation:
        new_preferred = _dedupe_extend(preferred, CAFE_CATEGORIES)
        new_excluded = [c for c in excluded if c not in CAFE_CATEGORIES]
        if new_preferred != preferred or new_excluded != excluded:
            preferred = new_preferred
            excluded = new_excluded
            changed = True

    # History / heritage / architecture steering
    if has_history and not has_negation:
        new_preferred = _dedupe_extend(preferred, HISTORY_CATEGORIES)
        new_excluded = [c for c in excluded if c not in HISTORY_CATEGORIES]
        if new_preferred != preferred or new_excluded != excluded:
            preferred = new_preferred
            excluded = new_excluded
            changed = True

    # Optional museum preference
    if has_museum and has_negation:
        new_excluded = _dedupe_extend(excluded, MUSEUM_CATEGORIES)
        new_preferred = [c for c in preferred if c not in MUSEUM_CATEGORIES]
        if new_excluded != excluded or new_preferred != preferred:
            excluded = new_excluded
            preferred = new_preferred
            changed = True

    if not changed:
        return current, False

    summary_parts: list[str] = []
    if preferred:
        summary_parts.append(f"Prefer: {', '.join(preferred)}")
    if excluded:
        summary_parts.append(f"Skip: {', '.join(excluded)}")
    summary = "; ".join(summary_parts)

    return (
        UserPreference(
            excluded_categories=excluded,
            preferred_categories=preferred,
            summary=summary,
        ),
        True,
    )


class WalkSession:
    """Orchestrates one WebSocket client session and its Gemini Live + Phase 2 walking stack."""

    def __init__(
        self,
        send_event: SendEventFn,
        guide: GuideSessionProtocol | None = None,
        vector_engine: VectorEngineProtocol | None = None,
        places_client: PlacesClientProtocol | None = None,
        state_store: StateStoreProtocol | None = None,
        simulator: ChinatownSimulator | None = None,
        tick_s: float = SIM_TICK_S,
        auto_start_sim: bool = True,
        geocoder: ReverseGeocoder | None = None,
        build_label: str = "",
        owns_places_client: bool | None = None,
    ) -> None:
        self._send_event = send_event
        self.guide: GuideSessionProtocol = guide if guide is not None else GuideSession()
        self.vector_engine: VectorEngineProtocol = (
            vector_engine if vector_engine is not None else VectorEngine()
        )
        self._owns_places_client = (
            (places_client is None) if owns_places_client is None else owns_places_client
        )
        self.places_client: PlacesClientProtocol = (
            places_client if places_client is not None else PlacesClient()
        )
        self.state_store: StateStoreProtocol = (
            state_store if state_store is not None else FirestoreStore()
        )
        self.simulator: ChinatownSimulator = (
            simulator
            if simulator is not None
            else ChinatownSimulator(
                vector_engine=self.vector_engine
                if isinstance(self.vector_engine, VectorEngine)
                else None,
                tick_s=tick_s,
            )
        )
        self._owns_geocoder = geocoder is None
        self.geocoder: ReverseGeocoder = geocoder if geocoder is not None else ReverseGeocoder()
        self._tick_s = tick_s
        self._auto_start_sim = auto_start_sim

        self.checkpoint = SessionCheckpoint(
            session_id=f"sess_{uuid.uuid4().hex[:10]}",
            run_id=f"run_{uuid.uuid4().hex[:8]}",
            checkpoint_rev=0,
            route="chinatown",
            step=0,
            epoch=self.guide.epoch,
            mode=AudioMode.STORYTELLING,
            source=PositionSource.simulator,
            started_at=datetime.now(timezone.utc).isoformat(),
            build_label=build_label,
        )
        self.sim_state: SimState = SimState.idle

        self._started: bool = False
        self._connected: bool = False
        self._closed: bool = False
        self._forward_task: asyncio.Task[None] | None = None
        self._sim_task: asyncio.Task[None] | None = None
        self._nav_return_task: asyncio.Task[None] | None = None
        self._nav_safety_task: asyncio.Task[None] | None = None
        self._telemetry_flush_task: asyncio.Task[None] | None = None

        self._active_nav_epoch: int | None = None
        self._active_nav_utterance_id: str | None = None
        self._nav_audio_started: bool = False

        self._last_queried_fix: PositionFix | None = None
        self._last_fix: PositionFix | None = None
        self._cached_pois: list[POI] = []
        self._query_counter: int = 0
        self._pending_location_context: str | None = None
        self._last_context_segment: int | None = None
        self._last_context_street: str = ""
        self._proactive_story_paused: bool = False
        self._save_tasks: set[asyncio.Task[None]] = set()

        # Live GPS tracking
        self._live_gps_step: int = 0
        self._live_gps_intro_sent: bool = False
        self._live_gps_last_accepted_point: tuple[float, float] | None = None
        self._current_street_label: str = ""

        # Batched telemetry recorder
        self._telemetry_buffer: list[dict[str, Any]] = []
        self._telemetry_batch_seq: int = 0
        self._telemetry_last_flush_mono: float = time.monotonic()
        self._telemetry_flush_lock = asyncio.Lock()
        self._telemetry_bg_tasks: set[asyncio.Task[None]] = set()

    async def close(self) -> None:
        """Tear down background tasks, flush telemetry, save final checkpoint, and close resources."""
        if self._closed:
            return
        self._closed = True
        self._cancel_nav_timers()
        await self._stop_sim_loop()
        await self._stop_telemetry_flush_loop()

        self._record_telemetry(
            "session_closed",
            (
                f"Session closed ({self.checkpoint.source.value}, "
                f"distance={self.checkpoint.distance_m:.1f}m, "
                f"barge_ins={self.checkpoint.barge_in_count}, "
                f"places_queries={self.checkpoint.places_query_count}, "
                f"errors={self.checkpoint.error_count})"
            ),
            data={
                "source": self.checkpoint.source.value,
                "distance_m": self.checkpoint.distance_m,
                "barge_in_count": self.checkpoint.barge_in_count,
                "places_query_count": self.checkpoint.places_query_count,
                "error_count": self.checkpoint.error_count,
            },
            schedule_flush=False,
        )

        if self._telemetry_bg_tasks:
            await asyncio.gather(*list(self._telemetry_bg_tasks), return_exceptions=True)
        await self._flush_telemetry_buffer(force=True)

        self.checkpoint.ended_at = datetime.now(timezone.utc).isoformat()

        # Persist final session checkpoint before tearing down
        if self._save_tasks:
            await asyncio.gather(*list(self._save_tasks), return_exceptions=True)
        await self._persist_checkpoint_now()

        await self.guide.close()

        if self._owns_places_client and isinstance(self.places_client, PlacesClient):
            await self.places_client.aclose()

        if self._owns_geocoder:
            await self.geocoder.aclose()

        if self._forward_task is not None:
            self._forward_task.cancel()
            try:
                await self._forward_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug("Ignoring forward task error during close", exc_info=True)
            self._forward_task = None

    def _cancel_nav_timers(self) -> None:
        if self._nav_return_task is not None:
            self._nav_return_task.cancel()
            self._nav_return_task = None
        if self._nav_safety_task is not None:
            self._nav_safety_task.cancel()
            self._nav_safety_task = None

    async def _stop_sim_loop(self) -> None:
        if self._sim_task is not None:
            self._sim_task.cancel()
            try:
                await self._sim_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug("Ignoring simulator task error on stop", exc_info=True)
            self._sim_task = None

    def _start_sim_loop(self) -> None:
        if not self._auto_start_sim or self._closed:
            return
        if self.checkpoint.source != PositionSource.simulator:
            return
        if self._sim_task is not None and not self._sim_task.done():
            return
        self._sim_task = asyncio.create_task(
            self._sim_loop(),
            name=f"walk-sim-{self.checkpoint.session_id}",
        )

    @staticmethod
    def _sanitize_telemetry_data(data: dict[str, Any] | None) -> dict[str, Any]:
        if not data:
            return {}
        return {k: v for k, v in data.items() if k not in _RAW_AUDIO_KEYS}

    def _record_telemetry(
        self,
        event: str,
        message: str = "",
        *,
        source: Literal["client", "server"] = "server",
        epoch: int | None = None,
        utterance_id: str | None = None,
        data: dict[str, Any] | None = None,
        schedule_flush: bool = True,
    ) -> None:
        """Append a structured high-signal telemetry entry to the async batch buffer."""
        entry = TelemetryEntry(
            ts_ms=int(time.time() * 1000),
            source=source,
            event=event,
            epoch=epoch if epoch is not None else self.guide.epoch,
            utterance_id=utterance_id,
            message=message,
            data=self._sanitize_telemetry_data(data),
        )
        self._telemetry_buffer.append(entry.model_dump(mode="json"))
        self.checkpoint.telemetry_event_count += 1
        if schedule_flush and (
            len(self._telemetry_buffer) >= TELEMETRY_FLUSH_BATCH_SIZE
            or (time.monotonic() - self._telemetry_last_flush_mono) >= TELEMETRY_FLUSH_INTERVAL_S
        ):
            self._schedule_telemetry_flush()

    def _schedule_telemetry_flush(self) -> None:
        if self._closed:
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return
        task = asyncio.create_task(self._flush_telemetry_buffer(force=False))
        self._telemetry_bg_tasks.add(task)
        task.add_done_callback(self._telemetry_bg_tasks.discard)

    def _start_telemetry_flush_loop(self) -> None:
        if self._closed:
            return
        if self._telemetry_flush_task is not None and not self._telemetry_flush_task.done():
            return
        self._telemetry_flush_task = asyncio.create_task(
            self._telemetry_flush_loop(),
            name=f"walk-telemetry-{self.checkpoint.session_id}",
        )

    async def _stop_telemetry_flush_loop(self) -> None:
        if self._telemetry_flush_task is not None:
            self._telemetry_flush_task.cancel()
            try:
                await self._telemetry_flush_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug("Ignoring telemetry flush loop error on stop", exc_info=True)
            self._telemetry_flush_task = None

    async def _telemetry_flush_loop(self) -> None:
        try:
            while not self._closed:
                await asyncio.sleep(TELEMETRY_FLUSH_INTERVAL_S)
                if self._closed:
                    break
                await self._flush_telemetry_buffer(force=False)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.debug("Ignoring telemetry periodic flush error", exc_info=True)

    async def _flush_telemetry_buffer(self, force: bool = False) -> None:
        """Flush buffered server & client telemetry entries to state_store as one batch."""
        async with self._telemetry_flush_lock:
            if not self._telemetry_buffer:
                return
            elapsed = time.monotonic() - self._telemetry_last_flush_mono
            if (
                not force
                and len(self._telemetry_buffer) < TELEMETRY_FLUSH_BATCH_SIZE
                and elapsed < TELEMETRY_FLUSH_INTERVAL_S
            ):
                return

            batch = list(self._telemetry_buffer)
            self._telemetry_buffer.clear()
            self._telemetry_last_flush_mono = time.monotonic()

            if not hasattr(self.state_store, "append_telemetry_batch"):
                return

            if hasattr(self.state_store, "next_batch_seq"):
                batch_seq = int(self.state_store.next_batch_seq(self.checkpoint.session_id))
            else:
                self._telemetry_batch_seq += 1
                batch_seq = self._telemetry_batch_seq

            try:
                await self.state_store.append_telemetry_batch(
                    self.checkpoint.session_id,
                    batch_seq,
                    batch,
                )
            except Exception:
                logger.warning("Failed to flush telemetry batch to state_store", exc_info=True)

    async def _emit(self, event: ServerEvent) -> None:
        if self._closed:
            return
        await self._send_event(event)

    async def _persist_checkpoint(self, snapshot: SessionCheckpoint) -> None:
        if self.state_store is not None:
            try:
                await self.state_store.save_checkpoint(snapshot)
            except Exception:
                logger.warning("Failed to save checkpoint to state_store", exc_info=True)

    async def _persist_checkpoint_now(self) -> None:
        self.checkpoint.checkpoint_rev += 1
        self.checkpoint.epoch = self.guide.epoch
        snapshot = self.checkpoint.model_copy(deep=True)
        await self._persist_checkpoint(snapshot)

    async def _maybe_save_checkpoint(self) -> None:
        """Schedule non-blocking async checkpoint persistence off the audio/WS loop."""
        self.checkpoint.checkpoint_rev += 1
        self.checkpoint.epoch = self.guide.epoch
        snapshot = self.checkpoint.model_copy(deep=True)
        task = asyncio.create_task(self._persist_checkpoint(snapshot))
        self._save_tasks.add(task)
        task.add_done_callback(self._save_tasks.discard)

    async def _maybe_load_checkpoint(self, session_id: str) -> bool:
        if self.state_store is None:
            return False
        try:
            loaded = await self.state_store.load_checkpoint(session_id)
            if loaded is not None:
                self.checkpoint = loaded
                return True
        except Exception:
            logger.warning("Failed to load checkpoint from state_store", exc_info=True)
        return False

    async def handle_message(self, message: ClientMessage) -> None:
        """Dispatch a validated ClientMessage from the WebSocket."""
        if isinstance(message, StartMessage):
            await self._handle_start(message)
        elif isinstance(message, ControlMessage):
            await self._handle_control(message)
        elif isinstance(message, SetRouteMessage):
            await self._handle_set_route(message)
        elif isinstance(message, PttMessage):
            await self._handle_ptt(message)
        elif isinstance(message, MicAudioMessage):
            await self._handle_mic_audio(message)
        elif isinstance(message, PlaybackMessage):
            await self._handle_playback(message)
        elif isinstance(message, GpsFixMessage):
            await self._handle_gps_fix(message)
        elif isinstance(message, ClientTelemetryMessage):
            await self._handle_client_telemetry(message)

    async def _ensure_guide_connected(self) -> None:
        if self._connected:
            return
        await self.guide.connect()
        self._connected = True
        self._forward_task = asyncio.create_task(
            self._forward_guide_events(),
            name=f"walk-forward-{self.checkpoint.session_id}",
        )

    async def _handle_start(self, msg: StartMessage) -> None:
        # Idempotent: ignore duplicate start clicks for the same active run.
        if self._started:
            logger.debug("Ignoring duplicate start for active run %s", self.checkpoint.run_id)
            return

        resumed = False
        if msg.session_id:
            resumed = await self._maybe_load_checkpoint(msg.session_id)
            if not resumed:
                self.checkpoint.session_id = msg.session_id

        self.checkpoint.source = msg.source
        if not self.checkpoint.started_at:
            self.checkpoint.started_at = datetime.now(timezone.utc).isoformat()
        self.checkpoint.ended_at = None

        if msg.source == PositionSource.live_gps:
            self.checkpoint.route = (
                msg.route if (msg.route and msg.route != "chinatown") else "live_gps"
            )
            self._live_gps_step = 0
            self._live_gps_intro_sent = False
            self._live_gps_last_accepted_point = None
            self._current_street_label = ""
        else:
            self.checkpoint.route = msg.route or self.checkpoint.route
            self.simulator.route = self.checkpoint.route
            if resumed and self.checkpoint.step > 0:
                self.simulator.step = min(self.checkpoint.step, self.simulator.total_steps)

        if not self._connected and isinstance(self.guide, GuideSession):
            self.guide._system_instruction = build_system_instruction(self.checkpoint.source)

        try:
            await self._ensure_guide_connected()
        except Exception as exc:
            logger.exception("Failed to start Gemini Live session")
            self.checkpoint.error_count += 1
            self._record_telemetry(
                "error",
                f"gemini_connect_failed: {exc}",
                data={"code": "gemini_connect_failed", "fatal": True},
            )
            await self._emit(
                ErrorEvent(
                    code="gemini_connect_failed",
                    message=str(exc),
                    fatal=True,
                )
            )
            return

        self._started = True
        self.checkpoint.mode = AudioMode.STORYTELLING
        self.checkpoint.epoch = self.guide.epoch
        if self.checkpoint.source == PositionSource.live_gps:
            self.sim_state = SimState.playing
        else:
            self.sim_state = self.simulator.play()

        self._start_telemetry_flush_loop()
        self._record_telemetry(
            "session_ready",
            f"Session ready ({self.checkpoint.source.value}, model={self.guide.active_model})",
            data={
                "source": self.checkpoint.source.value,
                "route": self.checkpoint.route,
                "model": self.guide.active_model,
                "resumed": resumed,
            },
        )

        await self._emit(
            SessionReadyEvent(
                session_id=self.checkpoint.session_id,
                run_id=self.checkpoint.run_id,
                route=self.checkpoint.route,
                resumed=resumed,
                model=self.guide.active_model,
                config=SessionConfigPayload(),
            )
        )
        await self._emit(
            ModeEvent(
                mode=AudioMode.STORYTELLING,
                reason="session_start",
                epoch=self.guide.epoch,
            )
        )
        await self._emit(
            SimStateEvent(
                state=self.sim_state,
                route=self.checkpoint.route,
                step=self.checkpoint.step,
            )
        )
        await self._maybe_save_checkpoint()

        if self.checkpoint.source == PositionSource.simulator:
            # Opening Chinatown welcome narration
            await self.guide.narrate_poi(
                poi_name="Pagoda Street & Sri Mariamman Temple",
                poi_id="phase1_intro_chinatown",
                prompt_context=PHASE1_CHINATOWN_INTRO_PROMPT,
                preference=self.checkpoint.preference,
                kind=NarrationKind.intro,
            )

            # Launch 24-step deterministic walk loop
            self._start_sim_loop()

    async def _trigger_nav_interrupt(self, cue_text: str, reason: str) -> None:
        self._cancel_nav_timers()
        epoch, utt_id = await self.guide.nav_interrupt(
            cue_text=cue_text,
            reason=reason,
        )
        # If user speech barged in while nav_interrupt was awaiting upstream send,
        # do NOT overwrite the newer epoch/QA turn with stale NAVIGATION state.
        if epoch != self.guide.epoch or utt_id != self.guide.utterance_id:
            return
        self._active_nav_epoch = epoch
        self._active_nav_utterance_id = utt_id
        self._nav_audio_started = False
        self.checkpoint.mode = AudioMode.NAVIGATION
        self.checkpoint.epoch = epoch
        await self._emit(
            ModeEvent(
                mode=AudioMode.NAVIGATION,
                reason=reason,
                epoch=epoch,
            )
        )
        await self._maybe_save_checkpoint()

        # Generous safety valve so UI can never get stuck in NAVIGATION if upstream produces 0 audio
        self._nav_safety_task = asyncio.create_task(
            self._schedule_nav_return_fallback(
                expected_epoch=epoch,
                expected_utterance_id=utt_id,
                delay_s=NAV_SAFETY_TIMEOUT_S,
                reason="nav_safety_timeout",
            )
        )

    async def _handle_control(self, msg: ControlMessage) -> None:
        if msg.action == "force_nav":
            if not self._connected:
                await self._emit(
                    ErrorEvent(
                        code="not_started",
                        message="Start the audio session before triggering a navigation interrupt.",
                        fatal=False,
                    )
                )
                return

            if self.checkpoint.source == PositionSource.live_gps:
                area = self._current_street_label or "the junction ahead"
                cue_text = f"Crossing ahead near {area}. Pause and check for turning traffic."
            else:
                nav_ev = self.simulator.build_force_nav_event()
                cue_text = nav_ev.cue_hint or PHASE1_FORCE_NAV_CUE
            await self._trigger_nav_interrupt(
                cue_text=cue_text,
                reason="force_nav",
            )

        elif msg.action == "voice_barge_in":
            if not self._connected:
                return
            self._cancel_nav_timers()
            self._active_nav_epoch = None
            self._active_nav_utterance_id = None
            self._nav_audio_started = False
            if isinstance(self.guide, GuideSession):
                epoch, _ = await self.guide.voice_barge_in(source="client_speech_onset")
                self.checkpoint.epoch = epoch
            else:
                epoch, _ = await self.guide.ptt_start()
                self.checkpoint.epoch = epoch
                if self.checkpoint.mode != AudioMode.STORYTELLING:
                    self.checkpoint.mode = AudioMode.STORYTELLING
                    await self._emit(
                        ModeEvent(
                            mode=AudioMode.STORYTELLING,
                            reason="voice_barge_in",
                            epoch=epoch,
                        )
                    )
                    await self._maybe_save_checkpoint()

        elif msg.action == "voice_end":
            if not self._connected:
                return
            if isinstance(self.guide, GuideSession):
                await self.guide.voice_end()

        elif msg.action == "reset":
            await self._reset_run(reason="reset", new_route=None)

        elif msg.action == "pause":
            if self.checkpoint.source == PositionSource.live_gps:
                self.sim_state = SimState.paused
            else:
                self.sim_state = self.simulator.pause()
            await self._emit(
                SimStateEvent(
                    state=self.sim_state,
                    route=self.checkpoint.route,
                    step=self.checkpoint.step,
                )
            )
            await self._maybe_save_checkpoint()

        elif msg.action == "play":
            if not self._started:
                await self._handle_start(
                    StartMessage(
                        route=self.checkpoint.route,
                        source=self.checkpoint.source,
                    )
                )
                return
            if self.checkpoint.source == PositionSource.live_gps:
                self.sim_state = SimState.playing
            else:
                self.sim_state = self.simulator.play()
            await self._emit(
                SimStateEvent(
                    state=self.sim_state,
                    route=self.checkpoint.route,
                    step=self.checkpoint.step,
                )
            )
            if self.checkpoint.source == PositionSource.simulator:
                self._start_sim_loop()

    async def _handle_set_route(self, msg: SetRouteMessage) -> None:
        await self._reset_run(reason="set_route", new_route=msg.route)

    async def _reset_run(self, reason: str, new_route: str | None) -> None:
        self._cancel_nav_timers()
        await self._stop_sim_loop()

        self._active_nav_epoch = None
        self._active_nav_utterance_id = None
        self._nav_audio_started = False
        self._started = False
        self._last_queried_fix = None
        self._last_fix = None
        self._cached_pois = []
        self._pending_location_context = None
        self._last_context_segment = None
        self._last_context_street = ""
        self._proactive_story_paused = False
        self._live_gps_step = 0
        self._live_gps_intro_sent = False
        self._live_gps_last_accepted_point = None
        self._current_street_label = ""
        self.geocoder.reset()

        self.sim_state = self.simulator.reset(route=new_route)

        if isinstance(self.guide, GuideSession):
            new_epoch = await self.guide.reset_epoch(reason=reason)
        else:
            self.guide.epoch += 1
            new_epoch = self.guide.epoch

        self.checkpoint.run_id = f"run_{uuid.uuid4().hex[:8]}"
        if new_route:
            self.checkpoint.route = new_route
        self.checkpoint.step = 0
        self.checkpoint.distance_m = 0.0
        self.checkpoint.epoch = new_epoch
        self.checkpoint.mode = AudioMode.STORYTELLING
        self.checkpoint.mentioned_poi_ids = []
        self.checkpoint.last_position = None
        self.checkpoint.preference = UserPreference()

        if self._connected:
            await self._emit(
                SessionReadyEvent(
                    session_id=self.checkpoint.session_id,
                    run_id=self.checkpoint.run_id,
                    route=self.checkpoint.route,
                    resumed=False,
                    model=self.guide.active_model,
                    config=SessionConfigPayload(),
                )
            )
        await self._emit(
            PreferenceUpdatedEvent(
                preference=self.checkpoint.preference,
                trigger_text=reason,
            )
        )
        await self._emit(
            ModeEvent(
                mode=AudioMode.STORYTELLING,
                reason=reason,
                epoch=new_epoch,
            )
        )
        await self._emit(
            SimStateEvent(
                state=self.sim_state,
                route=self.checkpoint.route,
                step=self.checkpoint.step,
            )
        )
        await self._maybe_save_checkpoint()

    async def _handle_ptt(self, msg: PttMessage) -> None:
        if not self._connected:
            return
        if msg.state == "down":
            self._proactive_story_paused = True
            self._cancel_nav_timers()
            self._active_nav_epoch = None
            self._active_nav_utterance_id = None
            self._nav_audio_started = False
            epoch, _ = await self.guide.ptt_start()
            self.checkpoint.epoch = epoch
            if self.checkpoint.mode != AudioMode.STORYTELLING:
                self.checkpoint.mode = AudioMode.STORYTELLING
                await self._emit(
                    ModeEvent(
                        mode=AudioMode.STORYTELLING,
                        reason="ptt",
                        epoch=epoch,
                    )
                )
                await self._maybe_save_checkpoint()
        elif msg.state == "up":
            await self.guide.ptt_end()

    async def _handle_mic_audio(self, msg: MicAudioMessage) -> None:
        if not self._connected or not msg.pcm_b64:
            return
        try:
            pcm_bytes = base64.b64decode(msg.pcm_b64)
        except Exception:
            logger.debug("Dropping malformed base64 mic_audio chunk")
            return
        await self.guide.send_mic(pcm_bytes)

    async def _handle_gps_fix(self, msg: GpsFixMessage) -> None:
        """Process a live GPS coordinate fix from the browser Geolocation API."""
        if (
            not self._started
            or self.checkpoint.source != PositionSource.live_gps
            or self.sim_state != SimState.playing
        ):
            return

        # Ignore noisy fixes (> 35m accuracy) once an initial lock has been accepted
        if self._live_gps_step > 0 and msg.accuracy_m > LIVE_GPS_MAX_ACCURACY_M:
            logger.debug(
                "Ignoring noisy live GPS fix (accuracy_m=%.1f > %.1f)",
                msg.accuracy_m,
                LIVE_GPS_MAX_ACCURACY_M,
            )
            return

        if self._live_gps_last_accepted_point is not None:
            step_dist = haversine_m(
                self._live_gps_last_accepted_point[0],
                self._live_gps_last_accepted_point[1],
                msg.lat,
                msg.lon,
            )
            self.checkpoint.distance_m = round(self.checkpoint.distance_m + step_dist, 1)
        self._live_gps_last_accepted_point = (msg.lat, msg.lon)

        self._live_gps_step += 1
        heading_deg = float(msg.heading_deg) % 360.0
        wedge = self.vector_engine.compute_wedge_polygon(
            lat=msg.lat,
            lon=msg.lon,
            heading_deg=heading_deg,
            reach_m=WEDGE_REACH_M,
            half_angle_deg=WEDGE_HALF_ANGLE_DEG,
        )

        self._current_street_label = await self.geocoder.reverse_geocode(msg.lat, msg.lon)

        fix = PositionFix(
            step=self._live_gps_step,
            total_steps=0,
            segment=0,
            lat=msg.lat,
            lon=msg.lon,
            heading_deg=round(heading_deg, 1),
            speed_mps=round(max(0.0, float(msg.speed_mps)), 2),
            wedge=wedge,
        )

        send_intro_now = not self._live_gps_intro_sent
        await self.on_position_fix(fix, suppress_poi_narration=send_intro_now)

        if send_intro_now:
            self._live_gps_intro_sent = True
            if (
                self._connected
                and not self._proactive_story_paused
                and not getattr(self.guide, "_qa_open", False)
                and not getattr(self.guide, "_user_speech_active", False)
                and not self.guide.is_speaking_or_busy()
            ):
                area_label = (
                    self._current_street_label
                    or f"coordinates {msg.lat:.4f}, {msg.lon:.4f}"
                )
                intro_prompt = (
                    f"Starting live walk near {area_label}. Give a calm, understated "
                    f"2-sentence welcome acknowledging the surroundings and letting the "
                    f"listener know they can walk at their own pace or ask anything along the way."
                )
                await self.guide.narrate_poi(
                    poi_name=area_label,
                    poi_id="live_gps_intro",
                    prompt_context=intro_prompt,
                    preference=self.checkpoint.preference,
                    kind=NarrationKind.intro,
                )

    async def _handle_client_telemetry(self, msg: ClientTelemetryMessage) -> None:
        """Ingest batched client telemetry entries into the shared telemetry buffer."""
        if not msg.entries:
            return
        for entry in msg.entries:
            if entry.event in ("mic_audio", "audio"):
                continue
            item = entry.model_dump(mode="json")
            item["data"] = self._sanitize_telemetry_data(item.get("data"))
            self._telemetry_buffer.append(item)
            self.checkpoint.telemetry_event_count += 1

        if (
            len(self._telemetry_buffer) >= TELEMETRY_FLUSH_BATCH_SIZE
            or (time.monotonic() - self._telemetry_last_flush_mono) >= TELEMETRY_FLUSH_INTERVAL_S
        ):
            self._schedule_telemetry_flush()

    async def _handle_playback(self, msg: PlaybackMessage) -> None:
        if (
            msg.state == PlaybackState.started
            and self.checkpoint.mode == AudioMode.NAVIGATION
            and self._active_nav_epoch is not None
            and msg.epoch == self._active_nav_epoch
            and (
                not self._active_nav_utterance_id
                or msg.utterance_id == self._active_nav_utterance_id
            )
        ):
            self._nav_audio_started = True

        if msg.state in (PlaybackState.drained, PlaybackState.cleared):
            if isinstance(self.guide, GuideSession):
                self.guide.mark_playback_drained(msg.epoch, msg.utterance_id)

        # Only transition NAVIGATION -> STORYTELLING on `drained` AFTER the active nav
        # utterance has actually started playing audio!
        if (
            msg.state == PlaybackState.drained
            and self.checkpoint.mode == AudioMode.NAVIGATION
            and self._nav_audio_started
            and self._active_nav_epoch is not None
            and msg.epoch == self._active_nav_epoch
            and (
                not self._active_nav_utterance_id
                or msg.utterance_id == self._active_nav_utterance_id
            )
        ):
            await self._return_to_storytelling(reason="nav_drained")

    async def _return_to_storytelling(self, reason: str) -> None:
        self._cancel_nav_timers()
        if self.checkpoint.mode != AudioMode.NAVIGATION:
            return
        self._active_nav_epoch = None
        self._active_nav_utterance_id = None
        self._nav_audio_started = False
        self.checkpoint.mode = AudioMode.STORYTELLING
        await self._emit(
            ModeEvent(
                mode=AudioMode.STORYTELLING,
                reason=reason,
                epoch=self.guide.epoch,
            )
        )
        await self._maybe_save_checkpoint()

    async def _schedule_nav_return_fallback(
        self,
        expected_epoch: int,
        expected_utterance_id: str,
        delay_s: float,
        reason: str = "nav_turn_complete_drain",
    ) -> None:
        try:
            await asyncio.sleep(max(0.1, delay_s))
            if (
                self.checkpoint.mode == AudioMode.NAVIGATION
                and self._active_nav_epoch == expected_epoch
                and self._active_nav_utterance_id == expected_utterance_id
            ):
                await self._return_to_storytelling(reason=reason)
        except asyncio.CancelledError:
            pass

    async def _forward_guide_events(self) -> None:
        """Forward GuideSession events to the WebSocket and run session-level hooks."""
        try:
            async for event in self.guide.events():
                # Never forward stale audio or turn events from a superseded epoch
                if isinstance(
                    event,
                    (AudioEvent, NarrationStartEvent, TranscriptEvent, TurnCompleteEvent),
                ) and event.epoch < self.guide.epoch:
                    continue

                # Mark nav audio as genuinely started as soon as first nav PCM arrives
                if (
                    isinstance(event, AudioEvent)
                    and self.checkpoint.mode == AudioMode.NAVIGATION
                    and self._active_nav_epoch == event.epoch
                    and self._active_nav_utterance_id == event.utterance_id
                ):
                    self._nav_audio_started = True

                # ALWAYS emit event (especially AudioClearEvent) to WebSocket FIRST
                # before any mode transitions or background checkpoint saves!
                await self._emit(event)

                # Record high-signal server telemetry milestones (NEVER raw AudioEvent PCM!)
                if isinstance(event, AudioClearEvent):
                    if event.reason in ("voice_barge_in", "ptt"):
                        self.checkpoint.barge_in_count += 1
                    self._record_telemetry(
                        "audio_clear",
                        f"Audio cleared (reason={event.reason}, epoch={event.epoch})",
                        epoch=event.epoch,
                        data={"reason": event.reason},
                    )
                elif isinstance(event, NarrationStartEvent):
                    self._record_telemetry(
                        "narration_start",
                        f"Narration start ({event.kind.value}: {event.name or event.utterance_id})",
                        epoch=event.epoch,
                        utterance_id=event.utterance_id,
                        data={"kind": event.kind.value, "poi_id": event.poi_id, "name": event.name},
                    )
                elif isinstance(event, TurnCompleteEvent):
                    self._record_telemetry(
                        "turn_complete",
                        f"Turn complete ({event.utterance_id}, audio={event.audio_ms}ms)",
                        epoch=event.epoch,
                        utterance_id=event.utterance_id,
                        data={"audio_ms": event.audio_ms},
                    )
                elif isinstance(event, ErrorEvent):
                    self.checkpoint.error_count += 1
                    self._record_telemetry(
                        "error",
                        f"Error [{event.code}]: {event.message}",
                        data={"code": event.code, "fatal": event.fatal},
                    )

                if isinstance(event, AudioClearEvent) and event.reason in ("voice_barge_in", "ptt"):
                    self._proactive_story_paused = True

                if (
                    isinstance(event, AudioClearEvent)
                    and event.reason == "voice_barge_in"
                    and self.checkpoint.mode == AudioMode.NAVIGATION
                ):
                    await self._return_to_storytelling(reason="voice_barge_in")

                # Voice Preference Hook on finalized user transcript
                if isinstance(event, TranscriptEvent) and event.role == "user" and event.final:
                    updated_pref, changed = extract_preference_update(
                        event.text,
                        self.checkpoint.preference,
                    )
                    if changed:
                        self.checkpoint.preference = updated_pref
                        self._record_telemetry(
                            "preference_updated",
                            f"Preference updated: {updated_pref.summary}",
                            epoch=event.epoch,
                            utterance_id=event.utterance_id,
                            data={
                                "trigger_text": event.text,
                                "summary": updated_pref.summary,
                            },
                        )
                        await self._emit(
                            PreferenceUpdatedEvent(
                                preference=updated_pref,
                                trigger_text=event.text,
                            )
                        )
                        await self._maybe_save_checkpoint()
                        await self._refresh_wedge_candidates_after_preference()

                # Fallback transition from NAVIGATION -> STORYTELLING ONLY after real nav audio played
                elif isinstance(event, TurnCompleteEvent):
                    await self._flush_pending_location_context()
                    if (
                        self.checkpoint.mode == AudioMode.NAVIGATION
                        and self._active_nav_epoch == event.epoch
                        and self._active_nav_utterance_id == event.utterance_id
                        and (self._nav_audio_started or event.audio_ms > 0)
                    ):
                        self._nav_audio_started = True
                        remaining_s = 0.25
                        if isinstance(self.guide, GuideSession):
                            remaining_s = max(
                                0.25,
                                self.guide.playback_ends_at - time.monotonic() + 0.25,
                            )
                        elif event.audio_ms > 0:
                            remaining_s = event.audio_ms / 1000.0 + 0.25
                        if self._nav_return_task is not None:
                            self._nav_return_task.cancel()
                        self._nav_return_task = asyncio.create_task(
                            self._schedule_nav_return_fallback(
                                expected_epoch=event.epoch,
                                expected_utterance_id=event.utterance_id,
                                delay_s=remaining_s,
                            )
                        )
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Error forwarding GuideSession events")

    async def _refresh_wedge_candidates_after_preference(self) -> None:
        """Immediately refresh candidate statuses on the map when preferences change."""
        if self._last_fix is None:
            return
        if self.checkpoint.source == PositionSource.live_gps:
            active_pois = list(self._cached_pois)
        else:
            active_pois = self._cached_pois or self.simulator.get_fallback_pois()
        candidates = self.vector_engine.filter_in_wedge(
            fix=self._last_fix,
            pois=active_pois,
            mentioned_ids=set(self.checkpoint.mentioned_poi_ids),
            preference=self.checkpoint.preference,
        )
        await self._emit(
            PlacesResultEvent(
                query_id="pref_refresh",
                latency_ms=0,
                status=PlacesStatus.ok,
                candidates=candidates,
            )
        )

    async def _sim_loop(self) -> None:
        """Drive the 24-step Chinatown walking simulator at SIM_TICK_S cadence."""
        try:
            # Advance step 1 immediately after start so map + wedge + Places populate right away
            if self.simulator.step == 0 and self.sim_state == SimState.playing:
                fix, nav_event = self.simulator.step_next()
                await self.on_position_fix(fix, nav_event=nav_event)

            while not self._closed and self.sim_state != SimState.finished:
                await asyncio.sleep(self._tick_s)
                if self._closed:
                    break
                if self.sim_state != SimState.playing:
                    continue

                fix, nav_event = self.simulator.step_next()
                self.sim_state = self.simulator.state
                await self.on_position_fix(fix, nav_event=nav_event)

                if self.sim_state == SimState.finished:
                    await self._emit(
                        SimStateEvent(
                            state=SimState.finished,
                            route=self.checkpoint.route,
                            step=self.checkpoint.step,
                        )
                    )
                    await self._maybe_save_checkpoint()
                    break
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Error inside walking simulator loop")

    def _build_places_micro_context(
        self,
        fix: PositionFix,
        candidates: list[Candidate],
    ) -> str:
        """Build a concise spatial & Places micro-context snapshot for grounded Q&A."""
        is_live = self.checkpoint.source == PositionSource.live_gps
        if is_live:
            street_label = (
                self._current_street_label or f"coordinates {fix.lat:.4f}, {fix.lon:.4f}"
            )
        else:
            street_label = self.simulator.get_segment_label(fix.segment)

        nearby_lines: list[str] = []
        for cand in candidates[:6]:
            types_str = ", ".join(cand.types[:3]) if cand.types else "landmark"
            direction = _bearing_direction_phrase(cand.rel_bearing_deg)
            status_tags: list[str] = []
            if cand.in_wedge:
                status_tags.append("in forward view")
            if cand.excluded_by_preference:
                status_tags.append("skipped by preference")
            if cand.already_mentioned:
                status_tags.append("already discussed")
            tag_str = f" [{', '.join(status_tags)}]" if status_tags else ""
            nearby_lines.append(
                f"- {cand.name} ({types_str}): {int(round(cand.distance_m))}m {direction}{tag_str}"
            )

        default_pref_desc = (
            "Active listener preference: None (open to all local stories)"
            if is_live
            else "Active listener preference: None (open to all Chinatown stories)"
        )
        pref_line = (
            f"Active listener preference: {self.checkpoint.preference.summary}"
            if self.checkpoint.preference.summary
            else default_pref_desc
        )
        nearest = next((c for c in candidates if c.in_wedge), candidates[0] if candidates else None)
        nearest_line = (
            f"Nearest landmark right now: {nearest.name} ({int(round(nearest.distance_m))}m {_bearing_direction_phrase(nearest.rel_bearing_deg)})."
            if nearest is not None
            else "Nearest landmark right now: None in immediate range."
        )

        if is_live:
            orient_line = self.geocoder.get_orientation_hint(street_label)
            position_header = (
                f"LATEST LIVE GPS POSITION (supersedes all earlier streets/fixes — answer 'where am I / what is nearest' from here using ONLY body-relative cues like 'keep walking straight', 'walk back the way you came', 'turn left/right', NEVER compass directions north/south/east/west): "
                f"{street_label} (live walk, {int(round(self.checkpoint.distance_m))}m walked)."
            )
        else:
            orientation_hints = {
                0: "Behind you: Chinatown MRT Exit A / Pagoda Street entrance. Straight ahead: Pagoda Street toward South Bridge Road.",
                1: "Behind you (walk back the way you came): Pagoda Street & Chinatown Heritage Centre. Straight ahead: South Bridge Road past Sri Mariamman Temple toward Sago Street.",
                2: "Behind you (walk back the way you came): Sri Mariamman Temple & Pagoda Street. Straight ahead: South Bridge Road past Buddha Tooth Relic Temple toward Kadayanallur Street.",
                3: "Behind you (walk back the way you came): Buddha Tooth Relic Temple & Sago Street. Straight ahead: Kadayanallur Street right into Maxwell Food Centre.",
            }
            orient_line = orientation_hints.get(fix.segment, orientation_hints[0])
            position_header = (
                f"LATEST LIVE GPS POSITION (supersedes all earlier streets/steps — answer 'where am I / what is nearest' from here using ONLY body-relative cues like 'keep walking straight', 'walk back the way you came', 'turn left/right', NEVER compass directions north/south/east/west): "
                f"{street_label} (step {fix.step}/{fix.total_steps})."
            )

        lines = [
            position_header,
            f"Walker orientation along route: {orient_line}",
            nearest_line,
            pref_line,
            "Nearby Places from Google Places API:",
            *(nearby_lines if nearby_lines else ["- No POIs currently within range."]),
        ]
        return "\n".join(lines)

    async def _flush_pending_location_context(self) -> None:
        """Deliver buffered latest GPS/Places snapshot to Gemini Live as soon as server is idle."""
        if (
            self._pending_location_context
            and self._connected
            and isinstance(self.guide, GuideSession)
        ):
            context_preview = self._pending_location_context.splitlines()[0][:120]
            sent = await self.guide.update_location_context(self._pending_location_context)
            if sent:
                self._pending_location_context = None
                self._record_telemetry(
                    "location_context_injected",
                    f"Location context injected: {context_preview}",
                    data={"preview": context_preview},
                )

    async def _search_places_nearby(
        self,
        lat: float,
        lon: float,
    ) -> tuple[PlacesStatus, int, list[POI]]:
        """Invoke PlacesClient with worldwide types in live_gps mode and locked types in simulator mode.

        In `live_gps` mode only, if the initial 80m query returns fewer than 2 POIs, performs one
        wider 200m fallback query and returns whichever result contains more POIs.
        """
        if self.checkpoint.source == PositionSource.live_gps:
            params = inspect.signature(self.places_client.search_nearby).parameters
            accepts_types = "included_types" in params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            if accepts_types:
                status, latency_ms, pois = await self.places_client.search_nearby(
                    lat=lat,
                    lon=lon,
                    radius_m=PLACES_SEARCH_RADIUS_M,
                    included_types=PLACES_LIVE_INCLUDED_TYPES,
                )
            else:
                status, latency_ms, pois = await self.places_client.search_nearby(
                    lat=lat,
                    lon=lon,
                    radius_m=PLACES_SEARCH_RADIUS_M,
                )

            if len(pois) < 2:
                if accepts_types:
                    fb_status, fb_latency_ms, fb_pois = await self.places_client.search_nearby(
                        lat=lat,
                        lon=lon,
                        radius_m=LIVE_GPS_FALLBACK_PLACES_RADIUS_M,
                        included_types=PLACES_LIVE_INCLUDED_TYPES,
                    )
                else:
                    fb_status, fb_latency_ms, fb_pois = await self.places_client.search_nearby(
                        lat=lat,
                        lon=lon,
                        radius_m=LIVE_GPS_FALLBACK_PLACES_RADIUS_M,
                    )
                if len(fb_pois) > len(pois):
                    return fb_status, latency_ms + fb_latency_ms, fb_pois
            return status, latency_ms, pois

        return await self.places_client.search_nearby(
            lat=lat,
            lon=lon,
            radius_m=PLACES_SEARCH_RADIUS_M,
        )

    async def on_position_fix(
        self,
        fix: PositionFix,
        nav_event: NavEvent | None = None,
        *,
        suppress_poi_narration: bool = False,
    ) -> list[Candidate]:
        """Process one GPS fix: emit position, query Places if displaced, filter wedge, and narrate.

        Automatic street-crossing / junction navigation cut-ins are disabled; navigation cues
        are opt-in/explicit only via `control(action="force_nav")`.
        """
        _ = nav_event  # Kept in signature for compatibility; never auto-interrupts
        self._last_fix = fix
        self.checkpoint.step = fix.step
        self.checkpoint.last_position = fix.model_dump(exclude={"wedge"})

        await self._emit(
            PositionEvent(
                step=fix.step,
                total_steps=fix.total_steps,
                segment=fix.segment,
                lat=fix.lat,
                lon=fix.lon,
                heading_deg=fix.heading_deg,
                speed_mps=fix.speed_mps,
                wedge=fix.wedge,
            )
        )
        await self._emit(
            SimStateEvent(
                state=self.sim_state,
                route=self.checkpoint.route,
                step=fix.step,
            )
        )

        is_live = self.checkpoint.source == PositionSource.live_gps

        # Query Google Places API (New) when displacement >= 45m or heading shift > 45 deg
        queried_places = False
        if self.vector_engine.should_query(fix, self._last_queried_fix):
            queried_places = True
            self._last_queried_fix = fix
            self._query_counter += 1
            self.checkpoint.places_query_count += 1
            query_id = f"q_{self._query_counter}"

            self._record_telemetry(
                "gps_fix",
                (
                    f"GPS fix ({fix.lat:.5f}, {fix.lon:.5f}, hdg={fix.heading_deg:.0f}°, "
                    f"dist={self.checkpoint.distance_m:.1f}m)"
                ),
                data={
                    "lat": fix.lat,
                    "lon": fix.lon,
                    "heading_deg": fix.heading_deg,
                    "speed_mps": fix.speed_mps,
                    "step": fix.step,
                    "distance_m": self.checkpoint.distance_m,
                    "street": self._current_street_label if is_live else self.simulator.get_segment_label(fix.segment),
                },
            )

            status, latency_ms, pois = await self._search_places_nearby(
                lat=fix.lat,
                lon=fix.lon,
            )
            if status == PlacesStatus.ok and pois:
                self._cached_pois = pois
            active_pois = (
                list(self._cached_pois)
                if is_live
                else (self._cached_pois if self._cached_pois else self.simulator.get_fallback_pois())
            )
            candidates = self.vector_engine.filter_in_wedge(
                fix=fix,
                pois=active_pois,
                mentioned_ids=set(self.checkpoint.mentioned_poi_ids),
                preference=self.checkpoint.preference,
            )
            self._record_telemetry(
                "places_result",
                f"Places {query_id}: {status.value} ({len(candidates)} candidates, {latency_ms}ms)",
                data={
                    "query_id": query_id,
                    "status": status.value,
                    "latency_ms": latency_ms,
                    "poi_count": len(pois),
                    "candidate_count": len(candidates),
                },
            )
            await self._emit(
                PlacesResultEvent(
                    query_id=query_id,
                    latency_ms=latency_ms,
                    status=status,
                    candidates=candidates,
                )
            )
        else:
            active_pois = (
                list(self._cached_pois)
                if is_live
                else (self._cached_pois if self._cached_pois else self.simulator.get_fallback_pois())
            )
            candidates = self.vector_engine.filter_in_wedge(
                fix=fix,
                pois=active_pois,
                mentioned_ids=set(self.checkpoint.mentioned_poi_ids),
                preference=self.checkpoint.preference,
            )
            await self._emit(
                PlacesResultEvent(
                    query_id="wedge_refresh",
                    latency_ms=0,
                    status=PlacesStatus.ok,
                    candidates=candidates,
                )
            )

        # Buffer latest spatial & Places snapshot on Places updates, segment/street changes, or finish,
        # and flush immediately whenever Gemini server is idle (auto-flushes on TurnCompleteEvent).
        segment_changed = self._last_context_segment != fix.segment
        street_changed = is_live and (self._current_street_label != self._last_context_street)
        at_sim_finish = (not is_live) and (fix.total_steps > 0) and (fix.step == fix.total_steps)
        if queried_places or segment_changed or street_changed or at_sim_finish:
            self._last_context_segment = fix.segment
            if is_live:
                self._last_context_street = self._current_street_label
            self._pending_location_context = self._build_places_micro_context(fix, candidates)
            await self._flush_pending_location_context()

        # Narrate top selected unmentioned POI when in STORYTELLING mode, not paused by barge-in, and guide is free
        if (
            not suppress_poi_narration
            and self._connected
            and self.checkpoint.mode == AudioMode.STORYTELLING
            and not self._proactive_story_paused
            and not getattr(self.guide, "_qa_open", False)
            and not getattr(self.guide, "_user_speech_active", False)
            and not self.guide.is_speaking_or_busy()
        ):
            selected = next((c for c in candidates if c.selected), None)
            if selected is not None:
                self.checkpoint.mentioned_poi_ids.append(selected.id)
                direction = _bearing_direction_phrase(selected.rel_bearing_deg)
                type_label = ", ".join(selected.types[:3]) if selected.types else "landmark"
                if is_live:
                    street_label = (
                        self._current_street_label
                        or f"coordinates {fix.lat:.4f}, {fix.lon:.4f}"
                    )
                    prompt_context = (
                        f"Near {street_label}, we are approaching {selected.name} ({type_label}), "
                        f"about {int(round(selected.distance_m))} meters {direction}. "
                        f"Share a calm, vivid 2-3 sentence story about what makes it notable here."
                    )
                else:
                    street_label = self.simulator.get_segment_label(fix.segment)
                    prompt_context = (
                        f"Along {street_label}, we are approaching {selected.name} ({type_label}), "
                        f"about {int(round(selected.distance_m))} meters {direction}. "
                        f"Share a vivid 2-3 sentence story about why it matters to Chinatown, Singapore."
                    )
                await self.guide.narrate_poi(
                    poi_name=selected.name,
                    poi_id=selected.id,
                    prompt_context=prompt_context,
                    preference=self.checkpoint.preference,
                    kind=NarrationKind.poi,
                )
                await self._maybe_save_checkpoint()
                return candidates

        # Periodic milestone checkpoint
        if fix.step % 4 == 0:
            await self._maybe_save_checkpoint()

        return candidates
