"""Locked shared contract for Adaptive Walking Audio Guide.

Contains single-value constants, enums, Pydantic v2 internal models,
WebSocket JSON wire protocol schemas, and Protocol interfaces for Phase 2 workers.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from enum import StrEnum
from typing import Annotated, Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, Field, TypeAdapter

# =============================================================================
# 1. Locked Single-Value Constants
# =============================================================================

WEDGE_REACH_M: float = 60.0
WEDGE_HALF_ANGLE_DEG: float = 35.0
PLACES_SEARCH_RADIUS_M: float = 80.0
PLACES_QUERY_DISPLACEMENT_M: float = 45.0
PLACES_TIMEOUT_S: float = 2.0
SIM_TICK_S: float = 2.8
TOTAL_STEPS: int = 24
FILLER_IDLE_S: float = 2.0
AUDIO_OUT_RATE_HZ: int = 24000
AUDIO_IN_RATE_HZ: int = 16000

# STRICTLY exclude Table B `place_of_worship`
PLACES_INCLUDED_TYPES: list[str] = [
    "historical_landmark",
    "cultural_landmark",
    "historical_place",
    "monument",
    "hindu_temple",
    "buddhist_temple",
    "shinto_shrine",
    "museum",
    "tourist_attraction",
    "food_court",
    "market",
]

# Broader worldwide walking POI types for Live GPS mode (STRICTLY exclude `place_of_worship`)
PLACES_LIVE_INCLUDED_TYPES: list[str] = [
    "historical_landmark",
    "cultural_landmark",
    "historical_place",
    "monument",
    "museum",
    "art_gallery",
    "tourist_attraction",
    "park",
    "plaza",
    "library",
    "cafe",
    "restaurant",
    "bakery",
    "food_court",
    "market",
    "hindu_temple",
    "buddhist_temple",
    "shinto_shrine",
]

# STRICTLY exclude `editorialSummary`
PLACES_FIELD_MASK: str = (
    "places.id,places.displayName,places.location,places.types,places.primaryTypeDisplayName"
)

PRIMARY_LIVE_MODEL: str = "gemini-4-live"
FALLBACK_LIVE_MODEL: str = "gemini-3.8-live"

# =============================================================================
# 2. Enums
# =============================================================================


class AudioMode(StrEnum):
    STORYTELLING = "STORYTELLING"
    NAVIGATION = "NAVIGATION"


class SimState(StrEnum):
    idle = "idle"
    playing = "playing"
    paused = "paused"
    finished = "finished"


class NarrationKind(StrEnum):
    intro = "intro"
    poi = "poi"
    nav = "nav"
    qa = "qa"
    filler = "filler"


class PlaybackState(StrEnum):
    started = "started"
    drained = "drained"
    cleared = "cleared"


class PlacesStatus(StrEnum):
    ok = "ok"
    empty = "empty"
    timeout = "timeout"
    error = "error"


class PositionSource(StrEnum):
    simulator = "simulator"
    live_gps = "live_gps"


# =============================================================================
# 3. Internal Pydantic v2 Models
# =============================================================================


class PositionFix(BaseModel):
    step: int
    total_steps: int
    segment: int
    lat: float
    lon: float
    heading_deg: float
    speed_mps: float
    wedge: list[list[float]] = Field(default_factory=list)


class POI(BaseModel):
    id: str
    name: str
    lat: float
    lon: float
    types: list[str] = Field(default_factory=list)
    primary_type: str | None = None


class Candidate(BaseModel):
    id: str
    name: str
    lat: float
    lon: float
    types: list[str] = Field(default_factory=list)
    distance_m: float
    rel_bearing_deg: float
    in_wedge: bool
    already_mentioned: bool
    excluded_by_preference: bool
    selected: bool


class NavEvent(BaseModel):
    step: int
    kind: str
    cue_hint: str
    label: str


class UserPreference(BaseModel):
    excluded_categories: list[str] = Field(default_factory=list)
    preferred_categories: list[str] = Field(default_factory=list)
    summary: str = ""


class SessionCheckpoint(BaseModel):
    session_id: str
    run_id: str
    checkpoint_rev: int
    route: str
    step: int
    epoch: int
    mode: AudioMode
    last_position: dict[str, Any] | None = None
    mentioned_poi_ids: list[str] = Field(default_factory=list)
    preference: UserPreference = Field(default_factory=UserPreference)
    source: PositionSource = PositionSource.simulator
    started_at: str | None = None
    ended_at: str | None = None
    build_label: str = ""
    barge_in_count: int = 0
    places_query_count: int = 0
    error_count: int = 0
    distance_m: float = 0.0
    telemetry_event_count: int = 0


# =============================================================================
# 4. WebSocket JSON Wire Protocol (Server -> Client & Client -> Server)
# =============================================================================


class SessionConfigPayload(BaseModel):
    tick_s: float = SIM_TICK_S
    total_steps: int = TOTAL_STEPS
    wedge_reach_m: float = WEDGE_REACH_M
    wedge_half_angle_deg: float = WEDGE_HALF_ANGLE_DEG
    rate_out: int = AUDIO_OUT_RATE_HZ
    rate_in: int = AUDIO_IN_RATE_HZ


class SessionReadyEvent(BaseModel):
    type: Literal["session_ready"] = "session_ready"
    session_id: str
    run_id: str
    route: str
    resumed: bool
    model: str
    config: SessionConfigPayload = Field(default_factory=SessionConfigPayload)


class PositionEvent(BaseModel):
    type: Literal["position"] = "position"
    step: int
    total_steps: int
    segment: int
    lat: float
    lon: float
    heading_deg: float
    speed_mps: float
    wedge: list[list[float]] = Field(default_factory=list)


class PlacesResultEvent(BaseModel):
    type: Literal["places_result"] = "places_result"
    query_id: str
    latency_ms: int
    status: PlacesStatus
    candidates: list[Candidate] = Field(default_factory=list)


class NarrationStartEvent(BaseModel):
    type: Literal["narration_start"] = "narration_start"
    epoch: int
    utterance_id: str
    kind: NarrationKind
    poi_id: str | None = None
    name: str = ""


class ModeEvent(BaseModel):
    type: Literal["mode"] = "mode"
    mode: AudioMode
    reason: str
    epoch: int


class AudioEvent(BaseModel):
    type: Literal["audio"] = "audio"
    epoch: int
    utterance_id: str
    seq: int
    pcm_b64: str


class AudioClearEvent(BaseModel):
    type: Literal["audio_clear"] = "audio_clear"
    epoch: int
    reason: str


class TranscriptEvent(BaseModel):
    type: Literal["transcript"] = "transcript"
    epoch: int
    utterance_id: str
    role: Literal["model", "user"]
    text: str
    final: bool


class TurnCompleteEvent(BaseModel):
    type: Literal["turn_complete"] = "turn_complete"
    epoch: int
    utterance_id: str
    audio_ms: int


class PreferenceUpdatedEvent(BaseModel):
    type: Literal["preference_updated"] = "preference_updated"
    preference: UserPreference
    trigger_text: str


class SimStateEvent(BaseModel):
    type: Literal["sim_state"] = "sim_state"
    state: SimState
    route: str
    step: int


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    code: str
    message: str
    fatal: bool = False


ServerEvent = Annotated[
    SessionReadyEvent
    | PositionEvent
    | PlacesResultEvent
    | NarrationStartEvent
    | ModeEvent
    | AudioEvent
    | AudioClearEvent
    | TranscriptEvent
    | TurnCompleteEvent
    | PreferenceUpdatedEvent
    | SimStateEvent
    | ErrorEvent,
    Field(discriminator="type"),
]

SERVER_EVENT_ADAPTER: TypeAdapter[ServerEvent] = TypeAdapter(ServerEvent)


class StartMessage(BaseModel):
    type: Literal["start"] = "start"
    route: str = "chinatown"
    session_id: str | None = None
    source: PositionSource = PositionSource.simulator


class GpsFixMessage(BaseModel):
    type: Literal["gps_fix"] = "gps_fix"
    lat: float
    lon: float
    heading_deg: float
    speed_mps: float = 0.0
    accuracy_m: float = 10.0
    timestamp_ms: int | None = None


class TelemetryEntry(BaseModel):
    ts_ms: int
    source: Literal["client", "server"] = "client"
    event: str
    epoch: int | None = None
    utterance_id: str | None = None
    message: str = ""
    data: dict[str, Any] = Field(default_factory=dict)


class ClientTelemetryMessage(BaseModel):
    type: Literal["telemetry"] = "telemetry"
    entries: list[TelemetryEntry] = Field(default_factory=list)


class ControlMessage(BaseModel):
    type: Literal["control"] = "control"
    action: Literal["play", "pause", "reset", "force_nav", "voice_barge_in", "voice_end"]


class SetRouteMessage(BaseModel):
    type: Literal["set_route"] = "set_route"
    route: str


class PttMessage(BaseModel):
    type: Literal["ptt"] = "ptt"
    state: Literal["down", "up"]


class MicAudioMessage(BaseModel):
    type: Literal["mic_audio"] = "mic_audio"
    pcm_b64: str


class PlaybackMessage(BaseModel):
    type: Literal["playback"] = "playback"
    epoch: int
    utterance_id: str
    state: PlaybackState
    client_ms: int = 0


ClientMessage = Annotated[
    StartMessage
    | ControlMessage
    | SetRouteMessage
    | PttMessage
    | MicAudioMessage
    | PlaybackMessage
    | GpsFixMessage
    | ClientTelemetryMessage,
    Field(discriminator="type"),
]

CLIENT_MESSAGE_ADAPTER: TypeAdapter[ClientMessage] = TypeAdapter(ClientMessage)


def get_public_config_dict() -> dict[str, Any]:
    """Return locked non-secret runtime constants for GET /api/config."""
    return {
        "wedge_reach_m": WEDGE_REACH_M,
        "wedge_half_angle_deg": WEDGE_HALF_ANGLE_DEG,
        "places_search_radius_m": PLACES_SEARCH_RADIUS_M,
        "places_query_displacement_m": PLACES_QUERY_DISPLACEMENT_M,
        "places_timeout_s": PLACES_TIMEOUT_S,
        "sim_tick_s": SIM_TICK_S,
        "total_steps": TOTAL_STEPS,
        "filler_idle_s": FILLER_IDLE_S,
        "audio_out_rate_hz": AUDIO_OUT_RATE_HZ,
        "audio_in_rate_hz": AUDIO_IN_RATE_HZ,
    }


# =============================================================================
# 5. Protocol Interfaces for Phase 2 /swarm Workers
# =============================================================================


@runtime_checkable
class VectorEngineProtocol(Protocol):
    def compute_wedge_polygon(
        self,
        lat: float,
        lon: float,
        heading_deg: float,
        reach_m: float = WEDGE_REACH_M,
        half_angle_deg: float = WEDGE_HALF_ANGLE_DEG,
    ) -> list[list[float]]: ...

    def filter_in_wedge(
        self,
        fix: PositionFix,
        pois: list[POI],
        mentioned_ids: set[str],
        preference: UserPreference,
    ) -> list[Candidate]: ...

    def should_query(
        self,
        fix: PositionFix,
        last_fix: PositionFix | None,
    ) -> bool: ...


@runtime_checkable
class PlacesClientProtocol(Protocol):
    async def search_nearby(
        self,
        lat: float,
        lon: float,
        radius_m: float = PLACES_SEARCH_RADIUS_M,
    ) -> tuple[PlacesStatus, int, list[POI]]: ...


@runtime_checkable
class StateStoreProtocol(Protocol):
    async def save_checkpoint(self, checkpoint: SessionCheckpoint) -> None: ...

    async def load_checkpoint(self, session_id: str) -> SessionCheckpoint | None: ...


@runtime_checkable
class GuideSessionProtocol(Protocol):
    active_model: str
    epoch: int
    utterance_id: str

    async def connect(self) -> str: ...

    async def close(self) -> None: ...

    async def narrate_poi(
        self,
        poi_name: str,
        poi_id: str | None = None,
        prompt_context: str = "",
        preference: UserPreference | None = None,
        kind: NarrationKind = NarrationKind.poi,
    ) -> str: ...

    async def narrate_filler(
        self,
        prompt_context: str = "",
        preference: UserPreference | None = None,
    ) -> str: ...

    async def nav_interrupt(
        self,
        cue_text: str,
        reason: str = "navigation",
    ) -> tuple[int, str]: ...

    async def ptt_start(self) -> tuple[int, str]: ...

    async def send_mic(self, pcm_bytes: bytes) -> None: ...

    async def ptt_end(self) -> None: ...

    def is_speaking_or_busy(self) -> bool: ...

    def events(self) -> AsyncIterator[ServerEvent]: ...
