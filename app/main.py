"""FastAPI server for Adaptive Walking Audio Guide.

Endpoints:
- GET  /            -> serves static/index.html
- GET  /static/*    -> serves static assets (app.js, styles.css)
- GET  /health      -> liveness/readiness check (no secrets)
- GET  /api/config  -> public browser config + Maps JS key + Chinatown route polyline (strictly zero server secrets)
- WS   /ws          -> single JSON WebSocket endpoint per listener session
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from app.schemas import (
    CLIENT_MESSAGE_ADAPTER,
    PRIMARY_LIVE_MODEL,
    ErrorEvent,
    ServerEvent,
    get_public_config_dict,
)
from app.session import WalkSession
from app.simulator import ChinatownSimulator

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

APP_VERSION = "v0.2.6"
APP_UPDATED_AT = "2026-12-05 14:35 SGT"


def _get_build_label() -> str:
    rev = os.getenv("K_REVISION", "").strip()
    if rev:
        parts = rev.split("-")
        short_rev = "-".join(parts[-2:]) if len(parts) >= 2 else rev
        return f"{APP_VERSION} · {APP_UPDATED_AT} ({short_rev})"
    return f"{APP_VERSION} · {APP_UPDATED_AT}"


_ROUTE_PREVIEW_POLYLINE = ChinatownSimulator().get_route_polyline()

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
    """Return strictly browser-safe config; NEVER expose GEMINI_API_KEY or GOOGLE_PLACES_API_KEY."""
    return {
        "maps_js_api_key": os.getenv("GOOGLE_MAPS_JS_API_KEY", ""),
        "model_default": os.getenv("GEMINI_LIVE_MODEL", PRIMARY_LIVE_MODEL),
        "build_label": _get_build_label(),
        "config": get_public_config_dict(),
        "route_polyline": _ROUTE_PREVIEW_POLYLINE,
    }


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    await websocket.accept()

    async def send_event(event: ServerEvent) -> None:
        await websocket.send_json(event.model_dump(mode="json"))

    session = WalkSession(send_event=send_event)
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
