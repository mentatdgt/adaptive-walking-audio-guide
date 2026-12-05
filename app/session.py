"""Session orchestrator owning the WebSocket lifecycle, epoch, mode, and preference state.

Phase 1 implements the full audio-interrupt, Push-to-Talk, and voice-preference proof loop,
while exposing clean dependency-injection hooks (`vector_engine`, `places_client`,
`state_store`, `simulator`) for Phase 2 /swarm modules.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from app.gemini_live import GuideSession
from app.schemas import (
    AudioMode,
    ClientMessage,
    ControlMessage,
    ErrorEvent,
    GuideSessionProtocol,
    MicAudioMessage,
    ModeEvent,
    NarrationKind,
    PlacesClientProtocol,
    PlaybackMessage,
    PlaybackState,
    PositionFix,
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
    TranscriptEvent,
    TurnCompleteEvent,
    UserPreference,
    VectorEngineProtocol,
)

logger = logging.getLogger(__name__)

SendEventFn = Callable[[ServerEvent], Awaitable[None]]

TEMPLE_CATEGORIES = ["hindu_temple", "buddhist_temple", "shinto_shrine"]
FOOD_CATEGORIES = ["food_court", "market"]
MUSEUM_CATEGORIES = ["museum"]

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
_MUSEUM_RE = re.compile(r"\b(museum|museums|gallery|galleries)\b", re.IGNORECASE)

PHASE1_CHINATOWN_INTRO_PROMPT = (
    "We are beginning our walk along Pagoda Street in Chinatown, Singapore, heading toward "
    "South Bridge Road and the historic Sri Mariamman Temple. Give a warm, vivid 4-sentence "
    "welcome introducing the painted shophouses, the bustling five-foot ways, the scent of "
    "roasting bak kwa and tea shops, and the colorful gopuram tower of Sri Mariamman Temple "
    "rising just ahead."
)

PHASE1_FORCE_NAV_CUE = "Crossing ahead at Sago Street. Pause and check for turning traffic."


def _dedupe_extend(target: list[str], items: list[str]) -> list[str]:
    result = list(target)
    for item in items:
        if item not in result:
            result.append(item)
    return result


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
    """Orchestrates one WebSocket client session and its Gemini Live GuideSession."""

    def __init__(
        self,
        send_event: SendEventFn,
        guide: GuideSessionProtocol | None = None,
        vector_engine: VectorEngineProtocol | None = None,
        places_client: PlacesClientProtocol | None = None,
        state_store: StateStoreProtocol | None = None,
        simulator: Any | None = None,
    ) -> None:
        self._send_event = send_event
        self.guide: GuideSessionProtocol = guide if guide is not None else GuideSession()

        # Phase 2 /swarm plug-in hooks (kept None in Phase 1)
        self.vector_engine: VectorEngineProtocol | None = vector_engine
        self.places_client: PlacesClientProtocol | None = places_client
        self.state_store: StateStoreProtocol | None = state_store
        self.simulator: Any | None = simulator

        self.checkpoint = SessionCheckpoint(
            session_id=f"sess_{uuid.uuid4().hex[:10]}",
            run_id=f"run_{uuid.uuid4().hex[:8]}",
            checkpoint_rev=0,
            route="chinatown",
            step=0,
            epoch=self.guide.epoch,
            mode=AudioMode.STORYTELLING,
        )
        self.sim_state: SimState = SimState.idle

        self._started: bool = False
        self._connected: bool = False
        self._closed: bool = False
        self._forward_task: asyncio.Task[None] | None = None
        self._nav_return_task: asyncio.Task[None] | None = None
        self._active_nav_epoch: int | None = None
        self._active_nav_utterance_id: str | None = None
        self._last_queried_fix: PositionFix | None = None

    async def close(self) -> None:
        """Tear down background tasks and close the Gemini Live session cleanly."""
        if self._closed:
            return
        self._closed = True
        self._cancel_nav_return_timer()

        await self.guide.close()

        if self._forward_task is not None:
            self._forward_task.cancel()
            try:
                await self._forward_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug("Ignoring forward task error during close", exc_info=True)
            self._forward_task = None

    def _cancel_nav_return_timer(self) -> None:
        if self._nav_return_task is not None:
            self._nav_return_task.cancel()
            self._nav_return_task = None

    async def _emit(self, event: ServerEvent) -> None:
        if self._closed:
            return
        await self._send_event(event)

    async def _maybe_save_checkpoint(self) -> None:
        self.checkpoint.checkpoint_rev += 1
        self.checkpoint.epoch = self.guide.epoch
        if self.state_store is not None:
            try:
                await self.state_store.save_checkpoint(self.checkpoint)
            except Exception:
                logger.warning("Failed to save checkpoint to state_store", exc_info=True)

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

        self.checkpoint.route = msg.route or self.checkpoint.route

        try:
            await self._ensure_guide_connected()
        except Exception as exc:
            logger.exception("Failed to start Gemini Live session")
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
        self.sim_state = SimState.playing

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

        # Phase 1 opening Chinatown story (~10-15s of continuous speech for mid-sentence barge-in test)
        await self.guide.narrate_poi(
            poi_name="Pagoda Street & Sri Mariamman Temple",
            poi_id="phase1_intro_chinatown",
            prompt_context=PHASE1_CHINATOWN_INTRO_PROMPT,
            preference=self.checkpoint.preference,
            kind=NarrationKind.intro,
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

            self._cancel_nav_return_timer()
            epoch, utt_id = await self.guide.nav_interrupt(
                cue_text=PHASE1_FORCE_NAV_CUE,
                reason="force_nav",
            )
            self._active_nav_epoch = epoch
            self._active_nav_utterance_id = utt_id
            self.checkpoint.mode = AudioMode.NAVIGATION
            self.checkpoint.epoch = epoch
            await self._emit(
                ModeEvent(
                    mode=AudioMode.NAVIGATION,
                    reason="force_nav",
                    epoch=epoch,
                )
            )
            await self._maybe_save_checkpoint()

        elif msg.action == "reset":
            await self._reset_run(reason="reset", new_route=None)

        elif msg.action == "pause":
            self.sim_state = SimState.paused
            await self._emit(
                SimStateEvent(
                    state=self.sim_state,
                    route=self.checkpoint.route,
                    step=self.checkpoint.step,
                )
            )

        elif msg.action == "play":
            if not self._started:
                await self._handle_start(StartMessage(route=self.checkpoint.route))
                return
            self.sim_state = SimState.playing
            await self._emit(
                SimStateEvent(
                    state=self.sim_state,
                    route=self.checkpoint.route,
                    step=self.checkpoint.step,
                )
            )

    async def _handle_set_route(self, msg: SetRouteMessage) -> None:
        await self._reset_run(reason="set_route", new_route=msg.route)

    async def _reset_run(self, reason: str, new_route: str | None) -> None:
        self._cancel_nav_return_timer()
        self._active_nav_epoch = None
        self._active_nav_utterance_id = None
        self._started = False
        self._last_queried_fix = None

        if isinstance(self.guide, GuideSession):
            new_epoch = await self.guide.reset_epoch(reason=reason)
        else:
            self.guide.epoch += 1
            new_epoch = self.guide.epoch

        self.checkpoint.run_id = f"run_{uuid.uuid4().hex[:8]}"
        if new_route:
            self.checkpoint.route = new_route
        self.checkpoint.step = 0
        self.checkpoint.epoch = new_epoch
        self.checkpoint.mode = AudioMode.STORYTELLING
        self.checkpoint.mentioned_poi_ids = []
        self.checkpoint.last_position = None
        self.checkpoint.preference = UserPreference()
        self.sim_state = SimState.idle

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
            self._cancel_nav_return_timer()
            self._active_nav_epoch = None
            self._active_nav_utterance_id = None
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

    async def _handle_playback(self, msg: PlaybackMessage) -> None:
        if msg.state in (PlaybackState.drained, PlaybackState.cleared):
            if isinstance(self.guide, GuideSession):
                self.guide.mark_playback_drained(msg.epoch, msg.utterance_id)

        if (
            msg.state == PlaybackState.drained
            and self.checkpoint.mode == AudioMode.NAVIGATION
            and self._active_nav_epoch is not None
            and msg.epoch == self._active_nav_epoch
            and (
                not self._active_nav_utterance_id
                or msg.utterance_id == self._active_nav_utterance_id
            )
        ):
            await self._return_to_storytelling(reason="nav_drained")

    async def _return_to_storytelling(self, reason: str) -> None:
        self._cancel_nav_return_timer()
        if self.checkpoint.mode != AudioMode.NAVIGATION:
            return
        self._active_nav_epoch = None
        self._active_nav_utterance_id = None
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
    ) -> None:
        try:
            await asyncio.sleep(max(0.1, delay_s))
            if (
                self.checkpoint.mode == AudioMode.NAVIGATION
                and self._active_nav_epoch == expected_epoch
                and self._active_nav_utterance_id == expected_utterance_id
            ):
                await self._return_to_storytelling(reason="nav_turn_complete_drain")
        except asyncio.CancelledError:
            pass

    async def _forward_guide_events(self) -> None:
        """Forward GuideSession events to the WebSocket and run session-level hooks."""
        try:
            async for event in self.guide.events():
                await self._emit(event)

                # Voice Preference Hook on finalized user transcript
                if isinstance(event, TranscriptEvent) and event.role == "user" and event.final:
                    updated_pref, changed = extract_preference_update(
                        event.text,
                        self.checkpoint.preference,
                    )
                    if changed:
                        self.checkpoint.preference = updated_pref
                        await self._emit(
                            PreferenceUpdatedEvent(
                                preference=updated_pref,
                                trigger_text=event.text,
                            )
                        )
                        await self._maybe_save_checkpoint()

                # Fallback transition from NAVIGATION -> STORYTELLING after nav turn completes
                elif isinstance(event, TurnCompleteEvent):
                    if (
                        self.checkpoint.mode == AudioMode.NAVIGATION
                        and self._active_nav_epoch == event.epoch
                        and self._active_nav_utterance_id == event.utterance_id
                    ):
                        remaining_s = 0.25
                        if isinstance(self.guide, GuideSession):
                            remaining_s = max(
                                0.25,
                                self.guide.playback_ends_at - time.monotonic() + 0.25,
                            )
                        elif event.audio_ms > 0:
                            remaining_s = event.audio_ms / 1000.0 + 0.25
                        self._cancel_nav_return_timer()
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

    async def on_position_fix(self, fix: PositionFix) -> None:
        """Placeholder hook for Phase 2 simulator ticks (vector engine + Places + narration)."""
        self.checkpoint.step = fix.step
        self.checkpoint.last_position = fix.model_dump()
