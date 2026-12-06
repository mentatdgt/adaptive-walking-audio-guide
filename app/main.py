"""FastAPI server for Adaptive Walking Audio Guide.

Endpoints:
- GET  /                              -> serves static/index.html (or unlock page if APP_ACCESS_PASSWORD set)
- GET  /walk                          -> mobile 1-button Start/Stop walk view (same auth gate)
- GET  /dev                           -> full dev dashboard & telemetry view (same auth gate)
- GET  /static/*                      -> serves static assets (app.js, styles.css, manifest.json)
- GET  /health                        -> liveness/readiness check (always open, no secrets)
- POST /api/auth/login                -> verify APP_ACCESS_PASSWORD and set HttpOnly `walk_auth` cookie
- POST /api/auth/logout               -> clear `walk_auth` cookie
- GET  /api/config                    -> public browser config + Maps JS key + Chinatown route polyline (strictly zero server secrets)
- POST /api/telemetry                 -> beacon/JSON telemetry batch ingestion
- GET  /api/sessions                  -> list persisted walking sessions (auth / optional TELEMETRY_API_TOKEN)
- GET  /api/sessions/{id}/telemetry   -> retrieve session telemetry as JSON or formatted text (auth / optional TELEMETRY_API_TOKEN)
- WS   /ws                            -> single JSON WebSocket endpoint per listener session
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
from typing import Any, Literal
from urllib.parse import parse_qs

from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse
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

APP_VERSION = "v0.3.1-live-gps"
APP_UPDATED_AT = "2026-12-06 14:20 SGT"

AUTH_COOKIE_NAME = "walk_auth"
AUTH_COOKIE_MAX_AGE_S = 2592000  # 30 days

_TELEMETRY_LIST_ADAPTER: TypeAdapter[list[TelemetryEntry]] = TypeAdapter(list[TelemetryEntry])
_RAW_AUDIO_KEYS = frozenset({"pcm_b64", "pcm_bytes", "audio", "raw_pcm"})

_UNLOCK_PAGE_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover" />
  <meta name="theme-color" content="#0b111d" />
  <link rel="manifest" href="/static/manifest.json" />
  <title>Unlock · Adaptive Walking Audio Guide</title>
  <style>
    * { box-sizing: border-box; }
    html, body {
      margin: 0;
      min-height: 100%;
      background: #0b111d;
      color: #f1f5f9;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      display: flex;
      align-items: center;
      justify-content: center;
      padding: 24px 16px;
    }
    .card {
      width: 100%;
      max-width: 380px;
      background: #131c2e;
      border: 1px solid rgba(148, 163, 184, 0.2);
      border-radius: 20px;
      padding: 28px 24px;
      box-shadow: 0 20px 50px rgba(0, 0, 0, 0.45);
    }
    h1 {
      margin: 0 0 8px;
      font-size: 1.3rem;
      font-weight: 700;
      letter-spacing: -0.01em;
    }
    p {
      margin: 0 0 20px;
      font-size: 0.92rem;
      color: #94a3b8;
      line-height: 1.45;
    }
    input[type="password"] {
      width: 100%;
      height: 52px;
      padding: 0 16px;
      border-radius: 12px;
      border: 1px solid rgba(148, 163, 184, 0.3);
      background: #0b111d;
      color: #f8fafc;
      font-size: 1rem;
      outline: none;
      margin-bottom: 14px;
    }
    input[type="password"]:focus {
      border-color: #3ef0ad;
      box-shadow: 0 0 0 3px rgba(62, 240, 173, 0.18);
    }
    button {
      width: 100%;
      height: 54px;
      border: none;
      border-radius: 12px;
      background: #3ef0ad;
      color: #062019;
      font-size: 1.05rem;
      font-weight: 700;
      cursor: pointer;
    }
    button:disabled {
      opacity: 0.65;
      cursor: default;
    }
    .err {
      min-height: 1.25em;
      margin-top: 12px;
      font-size: 0.9rem;
      color: #fb7185;
      text-align: center;
    }
  </style>
</head>
<body>
  <main class="card">
    <h1>Walking Audio Guide</h1>
    <p>Enter the access password to unlock your walk session.</p>
    <form id="unlockForm" autocomplete="on">
      <input
        id="passwordInput"
        name="password"
        type="password"
        placeholder="Password"
        autocomplete="current-password"
        autofocus
        required
      />
      <button id="unlockBtn" type="submit">Unlock</button>
      <div id="errorMsg" class="err" role="alert" aria-live="polite"></div>
    </form>
  </main>
  <script>
    const form = document.getElementById("unlockForm");
    const pwInput = document.getElementById("passwordInput");
    const btn = document.getElementById("unlockBtn");
    const err = document.getElementById("errorMsg");

    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      err.textContent = "";
      btn.disabled = true;
      btn.textContent = "Unlocking...";
      try {
        const res = await fetch("/api/auth/login", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          credentials: "same-origin",
          body: JSON.stringify({ password: pwInput.value }),
        });
        if (res.ok) {
          window.location.reload();
          return;
        }
        err.textContent = res.status === 401 ? "Incorrect password. Please try again." : "Unable to unlock. Please try again.";
        pwInput.select();
      } catch (_) {
        err.textContent = "Network error. Please check your connection and try again.";
      } finally {
        btn.disabled = false;
        btn.textContent = "Unlock";
      }
    });
  </script>
</body>
</html>
"""


def _get_build_label() -> str:
    rev = os.getenv("K_REVISION", "").strip()
    if rev:
        parts = rev.split("-")
        short_rev = "-".join(parts[-2:]) if len(parts) >= 2 else rev
        return f"{APP_VERSION} · {APP_UPDATED_AT} ({short_rev})"
    return f"{APP_VERSION} · {APP_UPDATED_AT}"


def _get_access_password() -> str:
    return os.getenv("APP_ACCESS_PASSWORD", "").strip()


def _derive_auth_token(password: str) -> str:
    return hmac.new(password.encode("utf-8"), b"walk-auth-v1", hashlib.sha256).hexdigest()


def _matches_telemetry_token(request_or_ws: Request | WebSocket) -> bool:
    expected = os.getenv("TELEMETRY_API_TOKEN", "").strip()
    if not expected:
        return False

    provided = ""
    auth_header = request_or_ws.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        provided = auth_header[7:].strip()
    elif request_or_ws.headers.get("x-telemetry-token"):
        provided = request_or_ws.headers.get("x-telemetry-token", "").strip()
    elif request_or_ws.query_params.get("token"):
        provided = request_or_ws.query_params.get("token", "").strip()

    return bool(provided) and hmac.compare_digest(provided, expected)


def _is_authorized(
    request_or_ws: Request | WebSocket,
    *,
    allow_telemetry_token: bool = False,
) -> bool:
    """Return True if APP_ACCESS_PASSWORD is unset, or cookie/header/telemetry token matches."""
    expected_pw = _get_access_password()
    if not expected_pw:
        return True

    cookie_val = request_or_ws.cookies.get(AUTH_COOKIE_NAME, "")
    if cookie_val and hmac.compare_digest(cookie_val, _derive_auth_token(expected_pw)):
        return True

    header_pw = request_or_ws.headers.get("x-access-password", "")
    if header_pw and hmac.compare_digest(header_pw, expected_pw):
        return True

    if allow_telemetry_token and _matches_telemetry_token(request_or_ws):
        return True

    return False


def _require_auth(request: Request) -> None:
    if not _is_authorized(request):
        raise HTTPException(status_code=401, detail="Unauthorized")


def _verify_telemetry_token(request: Request) -> None:
    """Enforce APP_ACCESS_PASSWORD and/or TELEMETRY_API_TOKEN on session read endpoints."""
    expected_pw = _get_access_password()
    if expected_pw:
        if not _is_authorized(request, allow_telemetry_token=True):
            raise HTTPException(status_code=401, detail="Unauthorized")
        return

    expected_tok = os.getenv("TELEMETRY_API_TOKEN", "").strip()
    if not expected_tok:
        return

    if not _matches_telemetry_token(request):
        raise HTTPException(status_code=401, detail="Invalid or missing telemetry token")


def _serve_app_page(request: Request) -> FileResponse | HTMLResponse:
    if not _is_authorized(request):
        return HTMLResponse(_UNLOCK_PAGE_HTML, status_code=200)
    return FileResponse(STATIC_DIR / "index.html")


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


@app.get("/", response_model=None)
async def index(request: Request) -> FileResponse | HTMLResponse:
    return _serve_app_page(request)


@app.get("/walk", response_model=None)
async def walk_page(request: Request) -> FileResponse | HTMLResponse:
    return _serve_app_page(request)


@app.get("/dev", response_model=None)
async def dev_page(request: Request) -> FileResponse | HTMLResponse:
    return _serve_app_page(request)


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_default": os.getenv("GEMINI_LIVE_MODEL", PRIMARY_LIVE_MODEL),
    }


@app.post("/api/auth/login")
async def auth_login(request: Request) -> JSONResponse:
    """Verify APP_ACCESS_PASSWORD (JSON or form body) and set HttpOnly `walk_auth` cookie."""
    expected_pw = _get_access_password()
    if not expected_pw:
        return JSONResponse({"status": "ok"})

    provided = ""
    raw_body = await request.body()
    content_type = request.headers.get("content-type", "").lower()
    if raw_body:
        decoded = raw_body.decode("utf-8", errors="ignore")
        if "application/x-www-form-urlencoded" in content_type:
            parsed = parse_qs(decoded, keep_blank_values=True)
            provided = (parsed.get("password") or [""])[0]
        else:
            try:
                payload = json.loads(decoded)
                if isinstance(payload, dict):
                    provided = str(payload.get("password") or "")
            except json.JSONDecodeError:
                parsed = parse_qs(decoded, keep_blank_values=True)
                provided = (parsed.get("password") or [""])[0]

    if not provided or not hmac.compare_digest(provided, expected_pw):
        raise HTTPException(status_code=401, detail="Invalid password")

    is_https = (
        request.url.scheme == "https"
        or request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower() == "https"
    )
    response = JSONResponse({"status": "ok"})
    response.set_cookie(
        key=AUTH_COOKIE_NAME,
        value=_derive_auth_token(expected_pw),
        httponly=True,
        samesite="lax",
        secure=is_https,
        max_age=AUTH_COOKIE_MAX_AGE_S,
        path="/",
    )
    return response


@app.post("/api/auth/logout")
async def auth_logout() -> JSONResponse:
    """Clear the `walk_auth` cookie."""
    response = JSONResponse({"status": "ok"})
    response.delete_cookie(key=AUTH_COOKIE_NAME, path="/")
    return response


@app.get("/api/config")
async def api_config(request: Request) -> dict[str, Any]:
    """Return strictly browser-safe config; NEVER expose server API keys, tokens, or passwords."""
    _require_auth(request)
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
    _require_auth(request)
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
    if not _is_authorized(websocket):
        await websocket.close(code=4401)
        return

    await websocket.accept()
    send_lock = asyncio.Lock()

    async def send_event(event: ServerEvent) -> None:
        async with send_lock:
            await websocket.send_text(event.model_dump_json())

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
            if isinstance(raw_data, dict) and raw_data.get("type") == "ping":
                async with send_lock:
                    await websocket.send_text(
                        json.dumps({"type": "pong", "ts": raw_data.get("ts")})
                    )
                continue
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
