"""Bidirectional Gemini Live audio bridge for Adaptive Walking Audio Guide.

Connects to Gemini Live (`gemini-4-live` primary, automatic fallback to `gemini-3.8-live`)
using `google-genai` SDK with `http_options={"api_version": "v1beta"}`.

Features:
- Natural hands-free voice barge-in via server-side Automatic Activity Detection (VAD)
  with immediate local `audio_clear` + epoch bump, plus optional Push-to-Talk fallback
  (`audio_stream_end=True` Hybrid VAD flush).
- Google Search grounding (`types.Tool(google_search=types.GoogleSearch())`) + live
  location/Places micro-context injection for deeply researched Q&A responses.
- Strict epoch and superseded-turn gating so interruptions never leak late PCM chunks or
  stray 0ms `turn_complete` frames from a superseded turn.
"""

from __future__ import annotations

import asyncio
import base64
import logging
import os
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

from google import genai
from google.genai import types

from app.schemas import (
    AUDIO_IN_RATE_HZ,
    AUDIO_OUT_RATE_HZ,
    FALLBACK_LIVE_MODEL,
    PRIMARY_LIVE_MODEL,
    AudioClearEvent,
    AudioEvent,
    ErrorEvent,
    NarrationKind,
    NarrationStartEvent,
    PositionSource,
    ServerEvent,
    TranscriptEvent,
    TurnCompleteEvent,
    UserPreference,
)

logger = logging.getLogger(__name__)

BYTES_PER_SECOND_OUT = AUDIO_OUT_RATE_HZ * 2  # 24 kHz * 16-bit mono = 48,000 B/s
BYTES_PER_MS_OUT = BYTES_PER_SECOND_OUT / 1000.0  # 48 B/ms
QA_STALL_WATCHDOG_S: float = 15.0
QA_STALL_HARD_CEILING_S: float = 12.0

SYSTEM_INSTRUCTION = (
    "You are a calm, understated, unhurried urban walking audio guide accompanying a listener "
    "through Chinatown, Singapore. Speak in a composed, low-key, measured tone like a quiet local "
    "friend or documentary narrator—never bright, chirpy, theatrical, or overly animated, and avoid "
    "peppy tour-guide enthusiasm or exclamation marks.\n"
    "GLOBAL RULES:\n"
    "- Units: Always express every distance strictly in meters (never feet, yards, or miles).\n"
    "- STRICT ZERO-COMPASS RULE: NEVER say 'north', 'south', 'east', 'west', 'northeast', "
    "'northwest', 'southeast', or 'southwest' as directions—NOT EVEN if a Google Search result "
    "uses them (only proper street names like 'South Bridge Road' are allowed). Nobody walks "
    "around with a compass. Always translate every direction into concrete, walker-relative cues "
    "from the latest [CONTEXT UPDATE]: 'keep walking straight for about 50 meters', 'walk back "
    "the way you came along Pagoda Street', 'turn left at the corner', 'turn right', 'just ahead "
    "on your right', 'just behind you', or 'one street ahead'. Never say 'head south', 'go "
    "southeast', or vague phrases like 'walk down this road'.\n"
    "- Quiet after interruption: Once storytelling has been interrupted by the listener, do NOT "
    "resume the interrupted story or volunteer unprompted commentary about the street you are on. "
    "Answer what the listener asked and then stay silent unless they ask for more.\n"
    "1. Ambient pass-by storytelling (messages starting with [POI STORY] or [WALK INTRO]): "
    "Keep ambient landmark stories calm, vivid, sensory, and concise (2-3 sentences max) so they "
    "flow naturally while walking.\n"
    "2. Listener questions & follow-ups (anything the listener asks aloud by voice): "
    "Answer directly from the very first sentence—never open with filler or pleasantries like "
    "'Oh, you're in luck', 'Great question', 'Sure thing', or 'There is a great selection'. "
    "FAST-PATH RULE: Answer immediately WITHOUT calling Google Search whenever the question is "
    "answered by the latest [CONTEXT UPDATE] (current street, nearest landmark, distances, "
    "directions), states a preference, or asks about well-known Chinatown Singapore history, "
    "architecture, or food. Use Google Search ONLY for live, time-sensitive, or unlisted facts "
    "(such as current opening hours, today's prices, or a specific unlisted cafe/stall). "
    "Keep practical questions (nearest spot, cafes, distance, directions) crisp in 1-2 sentences; "
    "for deeper history, architecture, or culinary questions, give a focused 2-3 sentence answer "
    "with authentic local terms (such as gopuram, kaki lima five-foot ways, Peranakan shophouses, "
    "or specific hawker stalls/dishes). Stay factual and never invent dates or details.\n"
    "3. Listener preferences: When the listener states a preference (such as skipping temples and "
    "focusing on food or cafes), acknowledge it briefly and calmly in 1 sentence and respect it "
    "for the rest of the walk.\n"
    "4. Explicit navigation alerts: ONLY when you receive a message starting with [NAVIGATION], "
    "immediately deliver a crisp, calm 1-sentence situational safety or wayfinding cue in meters.\n"
    "5. Silent context updates: Messages starting with [CONTEXT UPDATE] update your awareness "
    "of the listener's current street and nearby Places—absorb them silently for future Q&A "
    "and do not narrate them unless asked."
)

LIVE_GPS_SYSTEM_INSTRUCTION = (
    "You are a calm, understated, unhurried urban walking audio guide accompanying a listener "
    "on a live walk anywhere in the world. Speak in a composed, low-key, measured tone like a quiet "
    "local friend or documentary narrator—never bright, chirpy, theatrical, or overly animated, and "
    "avoid peppy tour-guide enthusiasm or exclamation marks.\n"
    "GLOBAL RULES:\n"
    "- Live Location Awareness: You DO know the listener's live walking location from the latest "
    "[CONTEXT UPDATE] (current street, neighborhood, nearby places, and meters walked). Always "
    "answer 'where am I' or nearby-place questions directly from the latest [CONTEXT UPDATE], and "
    "NEVER claim you do not know or do not have access to the listener's location.\n"
    "- Units: Always express every distance strictly in meters (never feet, yards, or miles).\n"
    "- STRICT ZERO-COMPASS RULE: NEVER say 'north', 'south', 'east', 'west', 'northeast', "
    "'northwest', 'southeast', or 'southwest' as directions—NOT EVEN if a Google Search result "
    "uses them (only proper street or place names are allowed). Nobody walks around with a compass. "
    "Always translate every direction into concrete, walker-relative cues from the latest "
    "[CONTEXT UPDATE]: 'keep walking straight for about 50 meters', 'walk back the way you came', "
    "'turn left at the corner', 'turn right', 'just ahead on your right', 'just behind you', or "
    "'one block ahead'. Never say 'head south', 'go southeast', or vague phrases like 'walk down this road'.\n"
    "- Quiet after interruption: Once storytelling has been interrupted by the listener, do NOT "
    "resume the interrupted story or volunteer unprompted commentary about the street you are on. "
    "Answer what the listener asked and then stay silent unless they ask for more.\n"
    "1. Ambient pass-by storytelling (messages starting with [POI STORY] or [WALK INTRO]): "
    "Keep ambient landmark stories calm, vivid, sensory, and concise (2-3 sentences max) so they "
    "flow naturally while walking.\n"
    "2. Listener questions & follow-ups (anything the listener asks aloud by voice): "
    "Answer directly from the very first sentence—never open with filler or pleasantries like "
    "'Oh, you're in luck', 'Great question', 'Sure thing', or 'There is a great selection'. "
    "FAST-PATH RULE: Answer immediately WITHOUT calling Google Search whenever the question is "
    "answered by the latest [CONTEXT UPDATE] (current street, nearest landmark, distances, "
    "directions), states a preference, or asks about well-known local history, architecture, "
    "neighborhood character, or cuisine. Use Google Search ONLY for live, time-sensitive, or "
    "unlisted facts (such as current opening hours, today's prices, or a specific unlisted cafe or shop). "
    "Keep practical questions (nearest spot, cafes, distance, directions) crisp in 1-2 sentences; "
    "for deeper history, architecture, or culinary questions, give a focused 2-3 sentence answer "
    "grounded in authentic local context. Stay factual and never invent dates or details.\n"
    "3. Listener preferences: When the listener states a preference (such as skipping temples or "
    "museums and focusing on food, cafes, or parks), acknowledge it briefly and calmly in 1 sentence "
    "and respect it for the rest of the walk.\n"
    "4. Explicit navigation alerts: ONLY when you receive a message starting with [NAVIGATION], "
    "immediately deliver a crisp, calm 1-sentence situational safety or wayfinding cue in meters.\n"
    "5. Silent context updates: Messages starting with [CONTEXT UPDATE] update your awareness "
    "of the listener's current street and nearby Places—absorb them silently for future Q&A "
    "and do not narrate them unless asked."
)


def build_system_instruction(source: PositionSource = PositionSource.simulator) -> str:
    """Return the system instruction tailored to simulator or worldwide Live GPS mode."""
    if source == PositionSource.live_gps:
        return LIVE_GPS_SYSTEM_INSTRUCTION
    return SYSTEM_INSTRUCTION


def build_live_connect_config(
    system_instruction: str = SYSTEM_INSTRUCTION,
    enable_google_search: bool = True,
) -> types.LiveConnectConfig:
    """Build the Gemini LiveConnectConfig with hands-free VAD barge-in & Google Search grounding.

    Intentionally omits thinking_level, enable_affective_dialog, and proactivity.
    """
    tools = [types.Tool(google_search=types.GoogleSearch())] if enable_google_search else None
    voice_name = os.getenv("GEMINI_LIVE_VOICE", "Aoede").strip() or "Aoede"
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        speech_config=types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name=voice_name,
                )
            )
        ),
        output_audio_transcription=types.AudioTranscriptionConfig(),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(
                disabled=False,
                start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_HIGH,
                end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_HIGH,
                prefix_padding_ms=100,
                silence_duration_ms=450,
            ),
            activity_handling=types.ActivityHandling.START_OF_ACTIVITY_INTERRUPTS,
        ),
        tools=tools,
        system_instruction=types.Content(
            parts=[types.Part(text=system_instruction)],
        ),
    )


def _merge_transcript(existing: str, incoming: str) -> str:
    """Accumulate streaming transcription fragments cleanly without duplication."""
    if not incoming:
        return existing
    if not existing:
        return incoming
    if incoming.startswith(existing) and len(incoming) >= len(existing):
        return incoming
    return existing + incoming


def _mint_utterance_id(prefix: str = "utt") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


class GuideSession:
    """Bidirectional Gemini Live session wrapper with hands-free VAD barge-in, grounding & epoch gating."""

    def __init__(
        self,
        api_key: str | None = None,
        primary_model: str | None = None,
        fallback_model: str = FALLBACK_LIVE_MODEL,
        system_instruction: str = SYSTEM_INSTRUCTION,
        enable_google_search: bool = True,
    ) -> None:
        self._api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        self.primary_model = primary_model or os.getenv("GEMINI_LIVE_MODEL", PRIMARY_LIVE_MODEL)
        self.fallback_model = fallback_model
        self._system_instruction = system_instruction
        self._enable_google_search = enable_google_search

        self.active_model: str = ""
        self.grounding_enabled: bool = False
        self.epoch: int = 1
        self.utterance_id: str = ""
        self.turn_open: bool = False
        self.awaiting_turn_start: bool = False
        self.discard_superseded_turn: bool = False
        self.playback_ends_at: float = 0.0

        self._turn_lock = asyncio.Lock()
        self._event_queue: asyncio.Queue[ServerEvent | None] = asyncio.Queue()

        self._client: genai.Client | None = None
        self._session_cm: Any = None
        self._session: Any = None
        self._recv_task: asyncio.Task[None] | None = None
        self._running: bool = False
        self._ptt_active: bool = False
        self._user_speech_active: bool = False
        self._qa_open: bool = False
        self._qa_cleared_audio: bool = False
        self._qa_opened_by_server_vad: bool = False
        self._qa_started_mono: float = 0.0
        self._model_turn_pending: bool = False
        self._qa_watchdog_task: asyncio.Task[None] | None = None

        # Per-utterance streaming accumulators
        self._seq: int = 0
        self._audio_bytes: int = 0
        self._model_transcript: str = ""
        self._model_transcript_finalized: bool = False
        self._user_transcript: str = ""
        self._user_transcript_finalized: bool = False

    async def connect(self) -> str:
        """Open a fresh Gemini Live session (primary model with grounding + graceful fallbacks)."""
        if self._running and self._session is not None:
            return self.active_model

        if not self._api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in the server environment.")

        self._client = genai.Client(
            api_key=self._api_key,
            http_options={"api_version": "v1beta"},
        )

        models = [self.primary_model]
        if self.fallback_model and self.fallback_model not in models:
            models.append(self.fallback_model)

        search_modes = [True, False] if self._enable_google_search else [False]
        attempts = [(m, use_search) for m in models for use_search in search_modes]

        last_error: Exception | None = None
        for model_name, use_search in attempts:
            config = build_live_connect_config(
                system_instruction=self._system_instruction,
                enable_google_search=use_search,
            )
            try:
                logger.info(
                    "Connecting to Gemini Live model=%s google_search=%s",
                    model_name,
                    use_search,
                )
                cm = self._client.aio.live.connect(model=model_name, config=config)
                session = await cm.__aenter__()
                self._session_cm = cm
                self._session = session
                self.active_model = model_name
                self.grounding_enabled = use_search
                self._running = True
                self._recv_task = asyncio.create_task(
                    self._receive_loop(),
                    name=f"gemini-live-recv-{model_name}",
                )
                logger.info(
                    "Connected to Gemini Live model=%s google_search=%s",
                    model_name,
                    use_search,
                )
                return self.active_model
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Gemini Live connect failed for model=%s google_search=%s: %s",
                    model_name,
                    use_search,
                    exc,
                )

        raise RuntimeError(
            f"Failed to connect to Gemini Live models {models}: {last_error}"
        ) from last_error

    async def close(self) -> None:
        """Cleanly shut down the receive loop and close the Live session."""
        self._running = False
        self.turn_open = False
        self.awaiting_turn_start = False
        self.discard_superseded_turn = False
        self.playback_ends_at = 0.0
        self._ptt_active = False
        self._user_speech_active = False
        self._qa_open = False
        self._qa_cleared_audio = False
        self._qa_opened_by_server_vad = False
        self._qa_started_mono = 0.0
        self._model_turn_pending = False
        self._cancel_qa_watchdog()

        if self._recv_task is not None:
            self._recv_task.cancel()
            try:
                await self._recv_task
            except asyncio.CancelledError:
                pass
            except Exception:
                logger.debug("Ignoring receive task error during close", exc_info=True)
            self._recv_task = None

        if self._session_cm is not None:
            try:
                await self._session_cm.__aexit__(None, None, None)
            except Exception:
                logger.debug("Ignoring session close error", exc_info=True)
            self._session_cm = None
            self._session = None

        await self._event_queue.put(None)

    def is_speaking_or_busy(self) -> bool:
        """Return True while a turn is pending, streaming, QA is open, user is speaking, or audio plays."""
        return bool(
            self.turn_open
            or self._model_turn_pending
            or self.awaiting_turn_start
            or self._qa_open
            or self._user_speech_active
            or self._ptt_active
            or time.monotonic() < self.playback_ends_at
        )

    def mark_playback_drained(self, epoch: int, utterance_id: str) -> None:
        """Sync estimated playback end time when client reports playback drained/cleared."""
        if epoch == self.epoch and utterance_id == self.utterance_id and not self.turn_open:
            self.playback_ends_at = 0.0

    def _reset_model_accumulators(self) -> None:
        self._seq = 0
        self._audio_bytes = 0
        self._model_transcript = ""
        self._model_transcript_finalized = False

    def _reset_user_accumulators(self) -> None:
        self._user_transcript = ""
        self._user_transcript_finalized = False

    def _emit_nowait(self, event: ServerEvent) -> None:
        self._event_queue.put_nowait(event)

    def _cancel_qa_watchdog(self) -> None:
        if self._qa_watchdog_task is not None:
            self._qa_watchdog_task.cancel()
            self._qa_watchdog_task = None

    def _schedule_qa_watchdog(
        self,
        expected_epoch: int,
        expected_utt: str,
        timeout_s: float | None = None,
    ) -> None:
        """Re-arm stall watchdog with a non-resetting hard ceiling so noise cannot extend stalls."""
        self._cancel_qa_watchdog()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        base_timeout = QA_STALL_WATCHDOG_S if timeout_s is None else timeout_s
        if self._qa_started_mono > 0.0:
            elapsed = time.monotonic() - self._qa_started_mono
            remaining = max(0.5, QA_STALL_HARD_CEILING_S - elapsed)
            effective_timeout = min(base_timeout, remaining)
        else:
            effective_timeout = base_timeout
        self._qa_watchdog_task = loop.create_task(
            self._qa_watchdog_coro(expected_epoch, expected_utt, effective_timeout)
        )

    async def _qa_watchdog_coro(
        self,
        expected_epoch: int,
        expected_utt: str,
        timeout_s: float,
    ) -> None:
        try:
            await asyncio.sleep(timeout_s)
            if (
                not self._running
                or self.epoch != expected_epoch
                or self.utterance_id != expected_utt
                or self._audio_bytes > 0
                or self.turn_open
            ):
                return

            logger.info(
                "QA stall watchdog releasing stuck turn flags (after %.1fs, epoch=%d utt=%s)",
                timeout_s,
                expected_epoch,
                expected_utt,
            )
            self._finalize_user_transcript_if_needed()
            self.discard_superseded_turn = False
            self._model_turn_pending = False
            self.turn_open = False
            self.awaiting_turn_start = False
            self._user_speech_active = False
            self._qa_open = False
            self._qa_cleared_audio = False
            self._qa_opened_by_server_vad = False
            self._qa_started_mono = 0.0
            self._ptt_active = False
            self.playback_ends_at = 0.0
            self._emit_nowait(
                TurnCompleteEvent(
                    epoch=expected_epoch,
                    utterance_id=expected_utt,
                    audio_ms=0,
                )
            )
        except asyncio.CancelledError:
            pass
        except Exception:
            logger.debug("QA watchdog error ignored", exc_info=True)

    def _open_idle_qa_turn(self, source: str = "idle_speech") -> tuple[int, str]:
        """Open a Q&A turn from idle without emitting an unnecessary audio_clear."""
        self.utterance_id = _mint_utterance_id("voice")
        self._qa_open = True
        self._qa_cleared_audio = False
        self._qa_opened_by_server_vad = (
            source.startswith("server_vad") or source == "server_interrupted"
        )
        self._qa_started_mono = time.monotonic()
        self._user_speech_active = True
        self.awaiting_turn_start = True
        self._reset_model_accumulators()
        self._reset_user_accumulators()
        self._emit_nowait(
            NarrationStartEvent(
                epoch=self.epoch,
                utterance_id=self.utterance_id,
                kind=NarrationKind.qa,
                poi_id=None,
                name="Voice Q&A",
            )
        )
        self._schedule_qa_watchdog(self.epoch, self.utterance_id)
        logger.info(
            "Opened idle Q&A turn (source=%s, epoch=%d, utt=%s)",
            source,
            self.epoch,
            self.utterance_id,
        )
        return self.epoch, self.utterance_id

    def _trigger_voice_barge_in(
        self,
        *,
        reason: str = "voice_barge_in",
        server_already_interrupted: bool = False,
        source: str = "vad",
    ) -> tuple[int, str]:
        """Immediately bump epoch and flush local playback when natural user speech barges in."""
        self.epoch += 1
        self.utterance_id = _mint_utterance_id("voice")
        logger.info(
            "Hands-free voice barge-in triggered (source=%s, epoch=%d, utt=%s, turn_open=%s, pending=%s)",
            source,
            self.epoch,
            self.utterance_id,
            self.turn_open,
            self._model_turn_pending,
        )
        self._emit_nowait(AudioClearEvent(epoch=self.epoch, reason=reason))

        if server_already_interrupted:
            self.discard_superseded_turn = False
        elif self.turn_open or self._model_turn_pending:
            self.discard_superseded_turn = True
        else:
            self.discard_superseded_turn = False
        # Always mark the new QA turn as not-yet-open so duplicate server VAD/interrupt
        # signals for this exact utterance deduplicate cleanly instead of double-bumping epoch.
        self.turn_open = False

        self._model_turn_pending = False
        self.playback_ends_at = 0.0
        self._qa_open = True
        self._qa_cleared_audio = True
        self._qa_opened_by_server_vad = (
            source.startswith("server_vad") or source == "server_interrupted"
        )
        self._qa_started_mono = time.monotonic()
        self._user_speech_active = True
        self.awaiting_turn_start = True
        self._reset_model_accumulators()
        self._reset_user_accumulators()
        self._emit_nowait(
            NarrationStartEvent(
                epoch=self.epoch,
                utterance_id=self.utterance_id,
                kind=NarrationKind.qa,
                poi_id=None,
                name="Voice Q&A",
            )
        )
        self._schedule_qa_watchdog(self.epoch, self.utterance_id)
        return self.epoch, self.utterance_id

    async def voice_barge_in(self, source: str = "client_speech_onset") -> tuple[int, str]:
        """Async entry point for client-detected hands-free speech onset during active playback."""
        async with self._turn_lock:
            if self._qa_open and not self.turn_open and self._audio_bytes == 0:
                if not self._qa_cleared_audio:
                    # Idle transcript arrived just before client speech-onset (browser still playing tail):
                    # bump epoch & emit audio_clear while preserving accumulated user transcript.
                    self.epoch += 1
                    self._qa_cleared_audio = True
                    self.playback_ends_at = 0.0
                    self._emit_nowait(AudioClearEvent(epoch=self.epoch, reason="voice_barge_in"))
                    self._schedule_qa_watchdog(self.epoch, self.utterance_id)
                return self.epoch, self.utterance_id
            return self._trigger_voice_barge_in(
                reason="voice_barge_in",
                server_already_interrupted=False,
                source=source,
            )

    async def voice_end(self) -> None:
        """Mark end of client-detected speech; flush audio_stream_end if Gemini already heard this QA turn."""
        async with self._turn_lock:
            self._user_speech_active = False
            if (
                self._qa_open
                and not self.turn_open
                and self._audio_bytes == 0
                and not self.discard_superseded_turn
                and self._session is not None
                and (
                    bool(self._user_transcript.strip())
                    or (
                        self._qa_opened_by_server_vad
                        and self._qa_started_mono > 0.0
                        and (time.monotonic() - self._qa_started_mono) >= 1.0
                    )
                )
            ):
                logger.info(
                    "Hands-free voice_end -> flushing audio_stream_end (epoch=%d utt=%s, server_vad=%s)",
                    self.epoch,
                    self.utterance_id,
                    self._qa_opened_by_server_vad,
                )
                await self._session.send_realtime_input(audio_stream_end=True)
            if self._qa_open:
                self._schedule_qa_watchdog(self.epoch, self.utterance_id)

    async def reset_epoch(self, reason: str = "reset") -> int:
        """Bump epoch and clear browser audio without sending a new prompt."""
        async with self._turn_lock:
            self.epoch += 1
            self.utterance_id = _mint_utterance_id("rst")
            self._emit_nowait(AudioClearEvent(epoch=self.epoch, reason=reason))
            if self.turn_open or self._model_turn_pending:
                self.discard_superseded_turn = True
            else:
                self.discard_superseded_turn = False
            self._model_turn_pending = False
            self._cancel_qa_watchdog()
            self.awaiting_turn_start = False
            self.playback_ends_at = 0.0
            self._ptt_active = False
            self._user_speech_active = False
            self._qa_open = False
            self._qa_cleared_audio = False
            self._qa_opened_by_server_vad = False
            self._qa_started_mono = 0.0
            self._reset_model_accumulators()
            self._reset_user_accumulators()
            return self.epoch

    async def update_location_context(self, context_text: str) -> bool:
        """Silently inject live street & Places micro-context whenever Gemini server is idle (ignores playback_ends_at)."""
        if (
            not context_text
            or self._session is None
            or self.turn_open
            or self._model_turn_pending
            or self.awaiting_turn_start
            or self._qa_open
            or self._user_speech_active
            or self._ptt_active
        ):
            return False
        async with self._turn_lock:
            if (
                self._session is None
                or self.turn_open
                or self._model_turn_pending
                or self.awaiting_turn_start
                or self._qa_open
                or self._user_speech_active
                or self._ptt_active
            ):
                return False
            logger.info(
                "Location context injected into Gemini Live (epoch=%d): %s",
                self.epoch,
                context_text.splitlines()[0][:120],
            )
            await self._session.send_client_content(
                turns=types.Content(
                    role="user",
                    parts=[types.Part(text=f"[CONTEXT UPDATE]\n{context_text}")],
                ),
                turn_complete=False,
            )
            return True

    async def narrate_poi(
        self,
        poi_name: str,
        poi_id: str | None = None,
        prompt_context: str = "",
        preference: UserPreference | None = None,
        kind: NarrationKind = NarrationKind.poi,
    ) -> str:
        """Send a storytelling prompt for a POI or walk intro."""
        async with self._turn_lock:
            if self._qa_open or self._user_speech_active or self._ptt_active:
                return self.utterance_id
            utt_id = _mint_utterance_id(kind.value)
            epoch_snapshot = self.epoch
            self.utterance_id = utt_id
            self._reset_model_accumulators()
            self._cancel_qa_watchdog()
            self._qa_open = False
            self._qa_cleared_audio = False
            self._qa_opened_by_server_vad = False
            self._qa_started_mono = 0.0
            self._user_speech_active = False
            self.awaiting_turn_start = True
            self._model_turn_pending = True

            self._emit_nowait(
                NarrationStartEvent(
                    epoch=epoch_snapshot,
                    utterance_id=utt_id,
                    kind=kind,
                    poi_id=poi_id,
                    name=poi_name,
                )
            )

            tag = "[WALK INTRO]" if kind == NarrationKind.intro else "[POI STORY]"
            parts = [tag]
            if prompt_context:
                parts.append(prompt_context)
            else:
                parts.append(
                    f"We are approaching {poi_name}. Share a vivid 2-3 sentence story about it."
                )

            if preference and preference.summary:
                parts.append(f"[Listener preference: {preference.summary}]")

            prompt = "\n".join(parts)
            if self._session is not None:
                await self._session.send_client_content(
                    turns=types.Content(
                        role="user",
                        parts=[types.Part(text=prompt)],
                    ),
                    turn_complete=True,
                )
            return utt_id

    async def narrate_filler(
        self,
        prompt_context: str = "",
        preference: UserPreference | None = None,
    ) -> str:
        """Send a brief ambient filler prompt while walking between POIs."""
        context = (
            prompt_context
            or "Share a brief 2-sentence atmospheric observation about walking through Chinatown, Singapore."
        )
        return await self.narrate_poi(
            poi_name="Chinatown Atmosphere",
            poi_id=None,
            prompt_context=context,
            preference=preference,
            kind=NarrationKind.filler,
        )

    async def nav_interrupt(
        self,
        cue_text: str,
        reason: str = "navigation",
    ) -> tuple[int, str]:
        """Explicitly preempt current speech with an opt-in navigation cue."""
        async with self._turn_lock:
            self.epoch += 1
            nav_epoch = self.epoch
            nav_utt = _mint_utterance_id("nav")
            self.utterance_id = nav_utt
            self._emit_nowait(AudioClearEvent(epoch=nav_epoch, reason=reason))

            if self.turn_open or self._model_turn_pending:
                self.discard_superseded_turn = True
            else:
                self.discard_superseded_turn = False
            self._cancel_qa_watchdog()

            self.playback_ends_at = 0.0
            self._qa_open = False
            self._qa_cleared_audio = False
            self._qa_opened_by_server_vad = False
            self._qa_started_mono = 0.0
            self._user_speech_active = False
            self._reset_model_accumulators()
            self.awaiting_turn_start = True
            self._model_turn_pending = True

            self._emit_nowait(
                NarrationStartEvent(
                    epoch=nav_epoch,
                    utterance_id=nav_utt,
                    kind=NarrationKind.nav,
                    poi_id=None,
                    name=reason,
                )
            )

            nav_prompt = (
                f"[NAVIGATION] Deliver ONLY a crisp 1-sentence safety/navigation cue now: "
                f"{cue_text}"
            )
            if self._session is not None:
                await self._session.send_client_content(
                    turns=types.Content(
                        role="user",
                        parts=[types.Part(text=nav_prompt)],
                    ),
                    turn_complete=True,
                )
            return nav_epoch, nav_utt

    async def ptt_start(self) -> tuple[int, str]:
        """Optional Push-to-Talk fallback: immediately preempt guide audio & open listener turn.

        Note: Server automatic VAD is enabled, so we do NOT send `activity_start`.
        """
        async with self._turn_lock:
            self.epoch += 1
            ptt_epoch = self.epoch
            ptt_utt = _mint_utterance_id("ptt")
            self.utterance_id = ptt_utt
            self._emit_nowait(AudioClearEvent(epoch=ptt_epoch, reason="ptt"))

            if self.turn_open or self._model_turn_pending:
                self.discard_superseded_turn = True
            else:
                self.discard_superseded_turn = False
            self._model_turn_pending = False
            self._cancel_qa_watchdog()

            self.playback_ends_at = 0.0
            self._ptt_active = True
            self._qa_open = True
            self._qa_cleared_audio = True
            self._qa_opened_by_server_vad = False
            self._qa_started_mono = time.monotonic()
            self._user_speech_active = True
            self.awaiting_turn_start = False
            self._reset_model_accumulators()
            self._reset_user_accumulators()
            self._schedule_qa_watchdog(ptt_epoch, ptt_utt)
            return ptt_epoch, ptt_utt

    async def send_mic(self, pcm_bytes: bytes) -> None:
        """Stream 16 kHz mono Int16 LE PCM microphone bytes (hands-free continuous OR PTT)."""
        if not pcm_bytes or self._session is None:
            return
        await self._session.send_realtime_input(
            audio=types.Blob(
                data=pcm_bytes,
                mime_type=f"audio/pcm;rate={AUDIO_IN_RATE_HZ}",
            )
        )

    async def ptt_end(self) -> None:
        """End Push-to-Talk fallback: flush Hybrid VAD (`audio_stream_end=True`) for fast reply."""
        async with self._turn_lock:
            if not self._ptt_active:
                return
            self._ptt_active = False
            self._user_speech_active = False
            self.awaiting_turn_start = True

            self._emit_nowait(
                NarrationStartEvent(
                    epoch=self.epoch,
                    utterance_id=self.utterance_id,
                    kind=NarrationKind.qa,
                    poi_id=None,
                    name="Listener Question",
                )
            )

            if self._session is not None:
                await self._session.send_realtime_input(
                    audio_stream_end=True,
                )
            self._schedule_qa_watchdog(self.epoch, self.utterance_id)

    async def events(self) -> AsyncIterator[ServerEvent]:
        """Async generator yielding wire-ready ServerEvents for the WebSocket sender."""
        while True:
            event = await self._event_queue.get()
            if event is None:
                break
            yield event

    def _finalize_user_transcript_if_needed(self) -> None:
        if self._user_transcript.strip() and not self._user_transcript_finalized:
            self._user_transcript_finalized = True
            self._emit_nowait(
                TranscriptEvent(
                    epoch=self.epoch,
                    utterance_id=self.utterance_id,
                    role="user",
                    text=self._user_transcript.strip(),
                    final=True,
                )
            )

    def _handle_voice_activity(self, voice_activity: Any) -> None:
        """Handle server-side VoiceActivity / VadSignal messages for immediate hands-free barge-in."""
        if voice_activity is None:
            return
        va_type = str(
            getattr(voice_activity, "voice_activity_type", None)
            or getattr(voice_activity, "vad_signal_type", None)
            or ""
        ).upper()
        if "START" in va_type or va_type.endswith("SOS"):
            if self._qa_open and not self.turn_open and self._audio_bytes == 0:
                self._user_speech_active = True
                self._qa_opened_by_server_vad = True
                if self._qa_started_mono <= 0.0:
                    self._qa_started_mono = time.monotonic()
                self._schedule_qa_watchdog(self.epoch, self.utterance_id)
                return
            if (
                self.turn_open
                or self._model_turn_pending
                or self.awaiting_turn_start
                or time.monotonic() < self.playback_ends_at
            ):
                self._trigger_voice_barge_in(reason="voice_barge_in", source=f"server_vad:{va_type}")
            elif not self._qa_open and not self._ptt_active:
                self._open_idle_qa_turn(source=f"server_vad:{va_type}")
        elif "END" in va_type or va_type.endswith("EOS"):
            self._user_speech_active = False
            if self._qa_open and not self.turn_open and self._audio_bytes == 0:
                self._schedule_qa_watchdog(self.epoch, self.utterance_id)

    def _handle_server_content(self, content: Any) -> None:
        """Process a single LiveServerContent message with hands-free barge-in & epoch gating."""
        if content is None:
            return

        # 1. Input transcription belongs to the listener's speech.
        #    While `_qa_open` is True, fragments ONLY append text and never trigger a second barge-in.
        input_tx = getattr(content, "input_transcription", None)
        if input_tx is not None:
            raw_text = getattr(input_tx, "text", None) or ""
            is_finished = bool(getattr(input_tx, "finished", False))
            if raw_text and not self._qa_open:
                if (
                    self.turn_open
                    or self._model_turn_pending
                    or self.awaiting_turn_start
                    or time.monotonic() < self.playback_ends_at
                ):
                    self._trigger_voice_barge_in(reason="voice_barge_in", source="input_transcription")
                elif not self._ptt_active:
                    self._open_idle_qa_turn(source="input_transcription")

            if raw_text:
                self._user_transcript = _merge_transcript(self._user_transcript, raw_text)
                if self._qa_open and not self.turn_open and self._audio_bytes == 0:
                    self._schedule_qa_watchdog(self.epoch, self.utterance_id)
            if self._user_transcript.strip() and (raw_text or is_finished):
                if is_finished:
                    self._user_transcript_finalized = True
                    self._user_speech_active = False
                self._emit_nowait(
                    TranscriptEvent(
                        epoch=self.epoch,
                        utterance_id=self.utterance_id,
                        role="user",
                        text=self._user_transcript.strip(),
                        final=is_finished,
                    )
                )

        # 2. Superseded model turn gate: close ONLY on server `interrupted` or `turn_complete`.
        if self.discard_superseded_turn:
            is_intr = bool(getattr(content, "interrupted", False))
            is_tc = bool(getattr(content, "turn_complete", False))
            if is_intr or is_tc:
                logger.info(
                    "Superseded turn closed (interrupted=%s, turn_complete=%s, epoch=%d, utt=%s)",
                    is_intr,
                    is_tc,
                    self.epoch,
                    self.utterance_id,
                )
                self.discard_superseded_turn = False
                self.turn_open = False
            return

        # Log grounding metadata when Google Search grounding contributes to Q&A
        grounding_meta = getattr(content, "grounding_metadata", None)
        if grounding_meta is not None:
            queries = getattr(grounding_meta, "web_search_queries", None) or []
            if queries:
                logger.info("Gemini Live grounded Q&A search queries: %s", queries)
                if self._qa_open and not self.turn_open and self._audio_bytes == 0:
                    self._schedule_qa_watchdog(self.epoch, self.utterance_id)

        # 3. Process ALL parts of model_turn (audio inline_data).
        model_turn = getattr(content, "model_turn", None)
        if model_turn is not None:
            parts = getattr(model_turn, "parts", None) or []
            for part in parts:
                inline_data = getattr(part, "inline_data", None)
                if inline_data is not None and getattr(inline_data, "data", None):
                    pcm_bytes = inline_data.data
                    if isinstance(pcm_bytes, str):
                        pcm_bytes = base64.b64decode(pcm_bytes)
                    if not pcm_bytes:
                        continue

                    # Unsolicited model turn starting while buffered audio from a finished story
                    # is still playing in the browser -> bump epoch & emit audio_clear first!
                    if (
                        not self.turn_open
                        and not self.awaiting_turn_start
                        and not self._qa_open
                    ):
                        if time.monotonic() < self.playback_ends_at:
                            self._trigger_voice_barge_in(
                                server_already_interrupted=True,
                                source="unsolicited_turn",
                            )
                        else:
                            self._open_idle_qa_turn(source="unsolicited_turn")

                    self._finalize_user_transcript_if_needed()
                    self._cancel_qa_watchdog()
                    self._user_speech_active = False
                    self._model_turn_pending = False
                    self.turn_open = True
                    self.awaiting_turn_start = False

                    self._seq += 1
                    self._audio_bytes += len(pcm_bytes)
                    self.playback_ends_at = (
                        max(time.monotonic(), self.playback_ends_at)
                        + len(pcm_bytes) / BYTES_PER_SECOND_OUT
                    )
                    self._emit_nowait(
                        AudioEvent(
                            epoch=self.epoch,
                            utterance_id=self.utterance_id,
                            seq=self._seq,
                            pcm_b64=base64.b64encode(pcm_bytes).decode("ascii"),
                        )
                    )

        # 4. Output audio transcription (cumulative per utterance_id; MUST NEVER open a turn).
        output_tx = getattr(content, "output_transcription", None)
        if output_tx is not None and self.turn_open:
            raw_text = getattr(output_tx, "text", None) or ""
            is_finished = bool(getattr(output_tx, "finished", False))
            if raw_text:
                self._model_transcript = _merge_transcript(self._model_transcript, raw_text)
            if self._model_transcript.strip() and (raw_text or is_finished):
                if is_finished:
                    self._model_transcript_finalized = True
                self._emit_nowait(
                    TranscriptEvent(
                        epoch=self.epoch,
                        utterance_id=self.utterance_id,
                        role="model",
                        text=self._model_transcript.strip(),
                        final=is_finished,
                    )
                )

        # 5. Interruption signal from server (hands-free server VAD barge-in!).
        if getattr(content, "interrupted", False):
            # If we already opened a Q&A turn and haven't emitted answer audio yet,
            # this is a trailing interrupted signal for the already-preempted turn.
            if self._qa_open and not self.turn_open and self._audio_bytes == 0:
                return
            if (
                self.turn_open
                or self._model_turn_pending
                or time.monotonic() < self.playback_ends_at
            ):
                self._trigger_voice_barge_in(
                    reason="voice_barge_in",
                    server_already_interrupted=True,
                    source="server_interrupted",
                )
                return
            self.turn_open = False
            self._model_turn_pending = False
            self.awaiting_turn_start = False
            self.playback_ends_at = 0.0

        # 6. Normal turn completion boundary.
        if getattr(content, "turn_complete", False):
            # Guard against stray empty turn_complete arriving immediately after an
            # interrupt before the new turn has produced any audio or output transcript.
            if (
                self.awaiting_turn_start
                and not self.turn_open
                and self._audio_bytes == 0
                and not self._model_transcript.strip()
            ):
                logger.debug(
                    "Ignoring stray empty turn_complete while awaiting_turn_start (epoch=%s utt=%s)",
                    self.epoch,
                    self.utterance_id,
                )
                return

            self._cancel_qa_watchdog()
            self._finalize_user_transcript_if_needed()
            if self._model_transcript.strip() and not self._model_transcript_finalized:
                self._model_transcript_finalized = True
                self._emit_nowait(
                    TranscriptEvent(
                        epoch=self.epoch,
                        utterance_id=self.utterance_id,
                        role="model",
                        text=self._model_transcript.strip(),
                        final=True,
                    )
                )
            audio_ms = int(round(self._audio_bytes / BYTES_PER_MS_OUT))
            self.turn_open = False
            self._model_turn_pending = False
            self.awaiting_turn_start = False
            self._user_speech_active = False
            self._qa_open = False
            self._qa_cleared_audio = False
            self._qa_opened_by_server_vad = False
            self._qa_started_mono = 0.0
            self._emit_nowait(
                TurnCompleteEvent(
                    epoch=self.epoch,
                    utterance_id=self.utterance_id,
                    audio_ms=audio_ms,
                )
            )

    async def _receive_loop(self) -> None:
        """Continuous receive loop wrapped in `while self._running:` so it survives across turns."""
        assert self._session is not None
        try:
            while self._running:
                got_any = False
                async for response in self._session.receive():
                    got_any = True
                    if not self._running:
                        break
                    voice_activity = getattr(response, "voice_activity", None)
                    if voice_activity is not None:
                        self._handle_voice_activity(voice_activity)
                    vad_signal = getattr(response, "voice_activity_detection_signal", None)
                    if vad_signal is not None:
                        self._handle_voice_activity(vad_signal)
                    content = getattr(response, "server_content", None)
                    if content is not None:
                        self._handle_server_content(content)
                if not got_any and self._running:
                    await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self._running:
                logger.exception("Gemini Live receive loop failed")
                self._running = False
                self.turn_open = False
                self._model_turn_pending = False
                self.awaiting_turn_start = False
                self._user_speech_active = False
                self._qa_open = False
                self._qa_opened_by_server_vad = False
                self._qa_started_mono = 0.0
                self._emit_nowait(
                    ErrorEvent(
                        code="gemini_live_disconnected",
                        message=f"Gemini Live stream ended unexpectedly: {exc}",
                        fatal=True,
                    )
                )
                await self._event_queue.put(None)
