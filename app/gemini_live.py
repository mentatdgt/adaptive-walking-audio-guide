"""Bidirectional Gemini Live audio bridge for Adaptive Walking Audio Guide.

Connects to Gemini Live (`gemini-4-live` primary, automatic fallback to `gemini-3.8-live`)
using `google-genai` SDK with `http_options={"api_version": "v1beta"}`.

Implements strict epoch and superseded-turn gating so interruptions (navigation alerts
and Push-to-Talk) flush browser audio immediately and never leak late PCM chunks from
a superseded model turn.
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
    ServerEvent,
    TranscriptEvent,
    TurnCompleteEvent,
    UserPreference,
)

logger = logging.getLogger(__name__)

BYTES_PER_SECOND_OUT = AUDIO_OUT_RATE_HZ * 2  # 24 kHz * 16-bit mono = 48,000 B/s
BYTES_PER_MS_OUT = BYTES_PER_SECOND_OUT / 1000.0  # 48 B/ms

SYSTEM_INSTRUCTION = (
    "You are a warm, observant urban walking audio guide leading a listener through "
    "Chinatown, Singapore. Keep your stories vivid, sensory, and concise (2-3 sentences max "
    "unless asked to open a walk). If you are unsure of a specific historical date or fact, "
    "stay accurate and general—never invent dates or details. "
    "When you receive a message starting with [NAVIGATION], immediately stop storytelling "
    "and deliver ONLY a crisp, calm 1-sentence situational safety or wayfinding cue. "
    "When the listener speaks to state a preference (for example, saying they have seen "
    "enough temples and want to hear about food instead), acknowledge it warmly in 1 short "
    "sentence and respect that preference going forward."
)


def build_live_connect_config(
    system_instruction: str = SYSTEM_INSTRUCTION,
) -> types.LiveConnectConfig:
    """Build the Phase 1/2 LiveConnectConfig.

    Note: Intentionally omits thinking_level, enable_affective_dialog, and proactivity.
    Disables server-side automatic VAD so stage PA speakers never self-interrupt;
    Push-to-Talk sends explicit activity_start / activity_end signals.
    """
    return types.LiveConnectConfig(
        response_modalities=[types.Modality.AUDIO],
        output_audio_transcription=types.AudioTranscriptionConfig(),
        input_audio_transcription=types.AudioTranscriptionConfig(),
        realtime_input_config=types.RealtimeInputConfig(
            automatic_activity_detection=types.AutomaticActivityDetection(
                disabled=True,
            ),
        ),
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
    """Bidirectional Gemini Live session wrapper with epoch & barge-in gating."""

    def __init__(
        self,
        api_key: str | None = None,
        primary_model: str | None = None,
        fallback_model: str = FALLBACK_LIVE_MODEL,
        system_instruction: str = SYSTEM_INSTRUCTION,
    ) -> None:
        self._api_key = api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")
        self.primary_model = primary_model or os.getenv("GEMINI_LIVE_MODEL", PRIMARY_LIVE_MODEL)
        self.fallback_model = fallback_model
        self._system_instruction = system_instruction

        self.active_model: str = ""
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

        # Per-utterance streaming accumulators
        self._seq: int = 0
        self._audio_bytes: int = 0
        self._model_transcript: str = ""
        self._model_transcript_finalized: bool = False
        self._user_transcript: str = ""
        self._user_transcript_finalized: bool = False

    async def connect(self) -> str:
        """Open a fresh Gemini Live session (primary model with automatic fallback)."""
        if self._running and self._session is not None:
            return self.active_model

        if not self._api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in the server environment.")

        self._client = genai.Client(
            api_key=self._api_key,
            http_options={"api_version": "v1beta"},
        )
        config = build_live_connect_config(self._system_instruction)

        candidates = [self.primary_model]
        if self.fallback_model and self.fallback_model not in candidates:
            candidates.append(self.fallback_model)

        last_error: Exception | None = None
        for model_name in candidates:
            try:
                logger.info("Connecting to Gemini Live model: %s", model_name)
                cm = self._client.aio.live.connect(model=model_name, config=config)
                session = await cm.__aenter__()
                self._session_cm = cm
                self._session = session
                self.active_model = model_name
                self._running = True
                self._recv_task = asyncio.create_task(
                    self._receive_loop(),
                    name=f"gemini-live-recv-{model_name}",
                )
                logger.info("Connected to Gemini Live model: %s", model_name)
                return self.active_model
            except Exception as exc:
                last_error = exc
                logger.warning(
                    "Gemini Live connect failed for model %s: %s",
                    model_name,
                    exc,
                )

        raise RuntimeError(
            f"Failed to connect to Gemini Live models {candidates}: {last_error}"
        ) from last_error

    async def close(self) -> None:
        """Cleanly shut down the receive loop and close the Live session."""
        self._running = False
        self.turn_open = False
        self.awaiting_turn_start = False
        self.discard_superseded_turn = False
        self._ptt_active = False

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
        """Return True while a model turn is pending, streaming, or still playing out."""
        return bool(
            self.turn_open
            or self.awaiting_turn_start
            or time.monotonic() < self.playback_ends_at
        )

    def mark_playback_drained(self, epoch: int, utterance_id: str) -> None:
        """Sync estimated playback end time when client reports playback drained/cleared."""
        if epoch == self.epoch and utterance_id == self.utterance_id and not self.turn_open:
            self.playback_ends_at = min(self.playback_ends_at, time.monotonic())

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

    async def reset_epoch(self, reason: str = "reset") -> int:
        """Bump epoch and clear browser audio without sending a new prompt."""
        async with self._turn_lock:
            self.epoch += 1
            self.utterance_id = _mint_utterance_id("rst")
            self._emit_nowait(AudioClearEvent(epoch=self.epoch, reason=reason))
            if self.turn_open:
                self.discard_superseded_turn = True
            else:
                self.discard_superseded_turn = False
            self.awaiting_turn_start = False
            self.playback_ends_at = time.monotonic()
            self._ptt_active = False
            self._reset_model_accumulators()
            self._reset_user_accumulators()
            return self.epoch

    async def narrate_poi(
        self,
        poi_name: str,
        poi_id: str | None = None,
        prompt_context: str = "",
        preference: UserPreference | None = None,
        kind: NarrationKind = NarrationKind.poi,
    ) -> str:
        """Send a storytelling prompt for a POI or intro."""
        async with self._turn_lock:
            self.utterance_id = _mint_utterance_id(kind.value)
            self._reset_model_accumulators()
            self.awaiting_turn_start = True

            self._emit_nowait(
                NarrationStartEvent(
                    epoch=self.epoch,
                    utterance_id=self.utterance_id,
                    kind=kind,
                    poi_id=poi_id,
                    name=poi_name,
                )
            )

            parts = []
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
            return self.utterance_id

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
        """Immediately preempt current speech with a high-priority navigation cue."""
        async with self._turn_lock:
            self.epoch += 1
            self.utterance_id = _mint_utterance_id("nav")
            self._emit_nowait(AudioClearEvent(epoch=self.epoch, reason=reason))

            # Only discard an in-flight superseded turn if one is actually open;
            # when idle, setting discard_superseded_turn=True would swallow the new cue.
            if self.turn_open:
                self.discard_superseded_turn = True
            else:
                self.discard_superseded_turn = False

            self.playback_ends_at = time.monotonic()
            self._reset_model_accumulators()
            self.awaiting_turn_start = True

            self._emit_nowait(
                NarrationStartEvent(
                    epoch=self.epoch,
                    utterance_id=self.utterance_id,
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
            return self.epoch, self.utterance_id

    async def ptt_start(self) -> tuple[int, str]:
        """Begin Push-to-Talk: preempt guide audio and send explicit activity_start."""
        async with self._turn_lock:
            self.epoch += 1
            self.utterance_id = _mint_utterance_id("ptt")
            self._emit_nowait(AudioClearEvent(epoch=self.epoch, reason="ptt"))

            if self.turn_open:
                self.discard_superseded_turn = True
            else:
                self.discard_superseded_turn = False

            self.playback_ends_at = time.monotonic()
            self._ptt_active = True
            self.awaiting_turn_start = False
            self._reset_model_accumulators()
            self._reset_user_accumulators()

            if self._session is not None:
                await self._session.send_realtime_input(
                    activity_start=types.ActivityStart(),
                )
            return self.epoch, self.utterance_id

    async def send_mic(self, pcm_bytes: bytes) -> None:
        """Stream 16 kHz mono Int16 LE PCM microphone bytes during Push-to-Talk."""
        if not pcm_bytes or not self._ptt_active or self._session is None:
            return
        await self._session.send_realtime_input(
            audio=types.Blob(
                data=pcm_bytes,
                mime_type=f"audio/pcm;rate={AUDIO_IN_RATE_HZ}",
            )
        )

    async def ptt_end(self) -> None:
        """End Push-to-Talk: send explicit activity_end and await model reply."""
        async with self._turn_lock:
            if not self._ptt_active:
                return
            self._ptt_active = False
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
                    activity_end=types.ActivityEnd(),
                )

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

    def _handle_server_content(self, content: Any) -> None:
        """Process a single LiveServerContent message with epoch & superseded-turn gating."""
        if content is None:
            return

        # 1. Input transcription always belongs to the listener's current epoch/PTT turn,
        #    even if an older model turn is still draining its interrupted boundary.
        input_tx = getattr(content, "input_transcription", None)
        if input_tx is not None:
            raw_text = getattr(input_tx, "text", None) or ""
            is_finished = bool(getattr(input_tx, "finished", False))
            if raw_text:
                self._user_transcript = _merge_transcript(self._user_transcript, raw_text)
            if self._user_transcript.strip() and (raw_text or is_finished):
                if is_finished:
                    self._user_transcript_finalized = True
                self._emit_nowait(
                    TranscriptEvent(
                        epoch=self.epoch,
                        utterance_id=self.utterance_id,
                        role="user",
                        text=self._user_transcript.strip(),
                        final=is_finished,
                    )
                )

        # 2. Superseded model turn gate: drop all late audio/output_transcription
        #    from the old turn until its interrupted or turn_complete boundary arrives.
        if self.discard_superseded_turn:
            if getattr(content, "interrupted", False) or getattr(content, "turn_complete", False):
                self.discard_superseded_turn = False
                self.turn_open = False
            return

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

                    self._finalize_user_transcript_if_needed()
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

        # 4. Output audio transcription (cumulative per utterance_id).
        output_tx = getattr(content, "output_transcription", None)
        if output_tx is not None:
            raw_text = getattr(output_tx, "text", None) or ""
            is_finished = bool(getattr(output_tx, "finished", False))
            if raw_text:
                self._finalize_user_transcript_if_needed()
                self.turn_open = True
                self.awaiting_turn_start = False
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

        # 5. Interruption signal from server (non-discarded turn).
        if getattr(content, "interrupted", False):
            # If we are still waiting for the NEW turn to start (zero audio/transcript
            # received for the active utterance), this interrupted signal belongs to a
            # previously superseded turn — do NOT cancel awaiting_turn_start!
            if self.awaiting_turn_start and not self.turn_open and self._audio_bytes == 0 and not self._model_transcript:
                return
            self.turn_open = False
            self.awaiting_turn_start = False
            self.playback_ends_at = time.monotonic()

        # 6. Normal turn completion boundary.
        if getattr(content, "turn_complete", False):
            # Guard against stray empty turn_complete arriving immediately after an
            # interrupt (e.g., Gemini sending interrupted=True followed 10 ms later by
            # a 0ms turn_complete for the old superseded turn before the new nav/PTT
            # turn has produced any audio or output transcript).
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
            self.awaiting_turn_start = False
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
                    content = getattr(response, "server_content", None)
                    if content is not None:
                        self._handle_server_content(content)
                if not got_any and self._running:
                    # Guard against tight spin if underlying iterator yields empty on close
                    await asyncio.sleep(0.05)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            if self._running:
                logger.exception("Gemini Live receive loop failed")
                self._running = False
                self.turn_open = False
                self.awaiting_turn_start = False
                self._emit_nowait(
                    ErrorEvent(
                        code="gemini_live_disconnected",
                        message=f"Gemini Live stream ended unexpectedly: {exc}",
                        fatal=True,
                    )
                )
                await self._event_queue.put(None)
