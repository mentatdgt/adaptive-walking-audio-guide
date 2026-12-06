"""FastAPI server for Adaptive Walking Audio Guide.

Endpoints:
- GET  /                              -> serves static/index.html
- GET  /static/*                      -> serves static assets (app.js, styles.css, manifest.json)
- GET  /health                        -> liveness/readiness check (no secrets)
- GET  /api/config                    -> public browser config + Maps JS key + Chinatown route polyline (strictly zero server secrets)
- POST /api/telemetry                 -> beacon/JSON telemetry batch ingestion
- GET  /api/sessions                  -> list persisted walking sessions (optional TELEMETRY_API_TOKEN)
- GET  /api/sessions/{id}/telemetry   -> retrieve session telemetry as JSON or formatted text (optional TELEMETRY_API_TOKEN)
- WS   /ws                            -> single JSON WebSocket endpoint per listener session
"""

from __future__ import annotations

import hmac
import json
import logging
import os
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import TypeAdapter, ValidationError

from app.firestore_store import FirestoreStore, format_telemetry_text
from app.places_client import PlacesClient
from app.schemas import (
    CLIENT_MESSAGE_ADAPTER,
    PRIMARY_LIVE_MODEL,
    ErrorEvent,
    ServerEvent,
    TelemetryEntry,
    get_public_config_dict,
)
from app.session import WalkSession
from app.simulator import ChinatownSimulator

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

APP_VERSION = "v0.3.0-live-gps"
APP_UPDATED_AT = "2026-12-06 12:00 SGT"

_TELEMETRY_LIST_ADAPTER: TypeAdapter[list[TelemetryEntry]] = TypeAdapter(list[TelemetryEntry])
_RAW_AUDIO_KEYS = frozenset({"pcm_b64", "pcm_bytes", "audio", "raw_pcm"})


def _get_build_label() -> str:
    rev = os.getenv("K_REVISION", "").strip()
    if rev:
        parts = rev.split("-")
        short_rev = "-".join(parts[-2:]) if len(parts) >= 2 else rev
        return f"{APP_VERSION} · {APP_UPDATED_AT} ({short_rev})"
    return f"{APP_VERSION} · {APP_UPDATED_AT}"


def _verify_telemetry_token(request: Request) -> None:
    """Enforce optional TELEMETRY_API_TOKEN guard when configured in environment."""
    expected = os.getenv("TELEMETRY_API_TOKEN", "").strip()
    if not expected:
        return

    provided = ""
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        provided = auth_header[7:].strip()
    elif request.headers.get("x-telemetry-token"):
        provided = request.headers.get("x-telemetry-token", "").strip()
    elif request.query_params.get("token"):
        provided = request.query_params.get("token", "").strip()

    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing telemetry token")


_ROUTE_PREVIEW_POLYLINE = ChinatownSimulator().get_route_polyline()

# Shared singletons so local/offline sessions & spatial Places cache persist across WebSocket runs
state_store = FirestoreStore()
places_client = PlacesClient(cache_ttl_s=300.0)

app = FastAPI(
    title="Adaptive Walking Audio Guide",
    version=APP_VERSION.lstrip("v"),
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_default": os.getenv("GEMINI_LIVE_MODEL", PRIMARY_LIVE_MODEL),
    }


@app.get("/api/config")
async def api_config() -> dict[str, Any]:
    """Return strictly browser-safe config; NEVER expose server API keys or tokens."""
    return {
        "maps_js_api_key": os.getenv("GOOGLE_MAPS_JS_API_KEY", ""),
        "model_default": os.getenv("GEMINI_LIVE_MODEL", PRIMARY_LIVE_MODEL),
        "build_label": _get_build_label(),
        "config": get_public_config_dict(),
        "route_polyline": _ROUTE_PREVIEW_POLYLINE,
    }


@app.post("/api/telemetry")
async def post_telemetry(request: Request) -> dict[str, Any]:
    """Accept JSON or text/plain (navigator.sendBeacon) telemetry batches."""
    raw_body = await request.body()
    if not raw_body:
        raise HTTPException(status_code=400, detail="Empty telemetry payload")

    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid JSON payload: {exc}") from exc

    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Telemetry payload must be a JSON object")

    session_id = str(payload.get("session_id") or "").strip()
    if not session_id:
        raise HTTPException(status_code=400, detail="Missing session_id")

    raw_entries = payload.get("entries")
    if raw_entries is None:
        raw_entries = []
    try:
        validated_entries = _TELEMETRY_LIST_ADAPTER.validate_python(raw_entries)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid telemetry entries: {exc.errors()[0]['msg']}",
        ) from exc

    sanitized: list[dict[str, Any]] = []
    for entry in validated_entries:
        if entry.event in ("mic_audio", "audio"):
            continue
        item = entry.model_dump(mode="json")
        if isinstance(item.get("data"), dict):
            item["data"] = {k: v for k, v in item["data"].items() if k not in _RAW_AUDIO_KEYS}
        sanitized.append(item)

    if sanitized:
        batch_seq = state_store.next_batch_seq(session_id)
        await state_store.append_telemetry_batch(session_id, batch_seq, sanitized)

    return {"status": "ok", "accepted": len(sanitized)}


@app.get("/api/sessions")
async def list_sessions(
    request: Request,
    limit: int = Query(default=25, ge=1, le=200),
) -> dict[str, Any]:
    """List saved walking sessions (newest first)."""
    _verify_telemetry_token(request)
    sessions = await state_store.list_sessions(limit=limit)
    return {"sessions": sessions}


@app.get("/api/sessions/{session_id}/telemetry", response_model=None)
async def get_session_telemetry(
    session_id: str,
    request: Request,
    format: Literal["json", "text"] = Query(default="json"),
) -> dict[str, Any] | PlainTextResponse:
    """Return chronologically sorted telemetry for a session as JSON or text/plain."""
    _verify_telemetry_token(request)
    entries = await state_store.load_telemetry(session_id)
    if format == "text":
        return PlainTextResponse(format_telemetry_text(entries))
    return {
        "session_id": session_id,
        "count": len(entries),
        "entries": entries,
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()

    async def send_event(event: ServerEvent) -> None:
        await websocket.send_json(event.model_dump(mode="json"))

    session = WalkSession(
        send_event=send_event,
        places_client=places_client,
        state_store=state_store,
        build_label=_get_build_label(),
        owns_places_client=False,
    )
    try:
        while True:
            raw_data = await websocket.receive_json()
            try:
                message = CLIENT_MESSAGE_ADAPTER.validate_python(raw_data)
            except ValidationError as exc:
                await send_event(
                    ErrorEvent(
                        code="invalid_message",
                        message=f"Invalid client message: {exc.errors()[0]['msg']}",
                        fatal=False,
                    )
                )
                continue
            await session.handle_message(message)
    except WebSocketDisconnect:
        logger.info("WebSocket disconnected for session %s", session.checkpoint.session_id)
    except Exception:
        logger.exception("Unhandled error in WebSocket loop")
    finally:
        await session.close()
