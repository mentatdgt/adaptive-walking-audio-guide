"""Async Firestore session checkpointer (`StateStoreProtocol`) & batched telemetry store.

Persists `SessionCheckpoint` snapshots and batched telemetry entries to Firestore project
`gen-lang-client-0771911764` when GCP credentials are available, and degrades cleanly to
in-memory stores in offline local dev or pytest environments.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any

from app.schemas import SessionCheckpoint, TelemetryEntry

logger = logging.getLogger(__name__)

DEFAULT_GCP_PROJECT = "gen-lang-client-0771911764"
DEFAULT_COLLECTION = "walk_sessions"
TELEMETRY_SUBCOLLECTION = "telemetry"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _normalize_telemetry_entry(entry: dict[str, Any] | TelemetryEntry) -> dict[str, Any]:
    if isinstance(entry, TelemetryEntry):
        data = entry.model_dump(mode="json")
    else:
        data = dict(entry)
    # Strip any raw PCM audio fields defensively
    raw_data = data.get("data")
    if isinstance(raw_data, dict):
        cleaned_data = {
            k: v
            for k, v in raw_data.items()
            if k not in ("pcm_b64", "pcm_bytes", "audio", "raw_pcm")
        }
        data["data"] = cleaned_data
    return data


def format_telemetry_text(entries: list[dict[str, Any]]) -> str:
    """Format telemetry entries cleanly as `[HH:MM:SS.mmm] [client|server] <message_or_event>`."""
    lines: list[str] = []
    for entry in entries:
        ts_ms = int(entry.get("ts_ms") or 0)
        dt = datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc)
        ts_str = f"{dt.strftime('%H:%M:%S')}.{ts_ms % 1000:03d}"
        src = str(entry.get("source") or "server")
        msg = str(entry.get("message") or "").strip()
        ev = str(entry.get("event") or "log").strip()
        body = msg if msg else ev
        lines.append(f"[{ts_str}] [{src}] {body}")
    return "\n".join(lines)


class FirestoreStore:
    """Async Firestore checkpointer & telemetry store implementing `StateStoreProtocol`."""

    def __init__(
        self,
        project_id: str | None = None,
        collection: str = DEFAULT_COLLECTION,
        client: Any | None = None,
        use_firestore: bool = True,
    ) -> None:
        self.project_id = (
            project_id
            or os.getenv("GOOGLE_CLOUD_PROJECT")
            or os.getenv("GCP_PROJECT")
            or DEFAULT_GCP_PROJECT
        )
        self.collection = collection
        self._client = client
        self._use_firestore = use_firestore
        self._firestore_unavailable = not use_firestore
        self._warned = False
        self._memory_fallback: dict[str, dict[str, Any]] = {}
        self._telemetry_fallback: dict[str, list[dict[str, Any]]] = {}
        self._batch_seq_counters: dict[str, int] = {}

    @staticmethod
    def format_telemetry_text(entries: list[dict[str, Any]]) -> str:
        return format_telemetry_text(entries)

    def next_batch_seq(self, session_id: str) -> int:
        """Return the next monotonically increasing telemetry batch sequence number for a session."""
        nxt = self._batch_seq_counters.get(session_id, 0) + 1
        self._batch_seq_counters[session_id] = nxt
        return nxt

    def _ensure_client(self) -> Any | None:
        if self._firestore_unavailable:
            return None
        if self._client is not None:
            return self._client
        try:
            from google.cloud import firestore

            self._client = firestore.AsyncClient(project=self.project_id)
            return self._client
        except Exception as exc:
            self._mark_unavailable(exc)
            return None

    def _mark_unavailable(self, exc: Exception) -> None:
        self._firestore_unavailable = True
        self._client = None
        if not self._warned:
            self._warned = True
            logger.info(
                "Firestore unavailable (%s); using in-memory checkpoint fallback.",
                type(exc).__name__,
            )

    async def save_checkpoint(self, checkpoint: SessionCheckpoint) -> None:
        """Persist checkpoint to Firestore, falling back cleanly to memory on error."""
        payload = checkpoint.model_dump(mode="json")
        if isinstance(payload.get("last_position"), dict):
            payload["last_position"].pop("wedge", None)

        now_iso = _utc_now_iso()
        existing = self._memory_fallback.get(checkpoint.session_id)
        if not payload.get("started_at"):
            payload["started_at"] = (
                (existing.get("started_at") if existing else None) or now_iso
            )
        payload["updated_at"] = now_iso

        self._memory_fallback[checkpoint.session_id] = payload

        client = self._ensure_client()
        if client is None:
            return
        try:
            doc_ref = client.collection(self.collection).document(checkpoint.session_id)
            await doc_ref.set(payload, merge=True)
        except Exception as exc:
            self._mark_unavailable(exc)

    async def load_checkpoint(self, session_id: str) -> SessionCheckpoint | None:
        """Load checkpoint from Firestore if available, else from in-memory fallback."""
        client = self._ensure_client()
        if client is not None:
            try:
                doc_ref = client.collection(self.collection).document(session_id)
                snapshot = await doc_ref.get()
                if snapshot.exists:
                    data = snapshot.to_dict()
                    if data:
                        self._memory_fallback[session_id] = data
                        return SessionCheckpoint.model_validate(data)
            except Exception as exc:
                self._mark_unavailable(exc)

        cached = self._memory_fallback.get(session_id)
        if cached is not None:
            return SessionCheckpoint.model_validate(cached)
        return None

    async def append_telemetry_batch(
        self,
        session_id: str,
        batch_seq: int,
        entries: list[dict[str, Any]],
    ) -> None:
        """Persist a telemetry batch to Firestore subcollection AND in-memory fallback."""
        if not session_id or not entries:
            return

        normalized = [_normalize_telemetry_entry(e) for e in entries]
        self._batch_seq_counters[session_id] = max(
            self._batch_seq_counters.get(session_id, 0),
            int(batch_seq),
        )

        bucket = self._telemetry_fallback.setdefault(session_id, [])
        bucket.extend(normalized)

        now_iso = _utc_now_iso()
        if session_id in self._memory_fallback:
            self._memory_fallback[session_id]["updated_at"] = now_iso
            self._memory_fallback[session_id]["telemetry_event_count"] = max(
                int(self._memory_fallback[session_id].get("telemetry_event_count") or 0),
                len(bucket),
            )

        client = self._ensure_client()
        if client is None:
            return
        try:
            doc_id = f"{int(batch_seq):06d}"
            doc_ref = (
                client.collection(self.collection)
                .document(session_id)
                .collection(TELEMETRY_SUBCOLLECTION)
                .document(doc_id)
            )
            await doc_ref.set(
                {
                    "batch_seq": int(batch_seq),
                    "created_at": now_iso,
                    "count": len(normalized),
                    "entries": normalized,
                }
            )
        except Exception as exc:
            self._mark_unavailable(exc)

    async def list_sessions(self, limit: int = 25) -> list[dict[str, Any]]:
        """List saved walk sessions newest-first, merging Firestore and in-memory fallback."""
        merged: dict[str, dict[str, Any]] = {}

        client = self._ensure_client()
        if client is not None:
            try:
                query = client.collection(self.collection)
                try:
                    from google.cloud import firestore

                    query = query.order_by(
                        "updated_at", direction=firestore.Query.DESCENDING
                    ).limit(max(1, limit))
                except Exception:
                    query = query.limit(max(1, limit))

                stream = query.stream()
                if hasattr(stream, "__aiter__"):
                    async for doc in stream:
                        data = doc.to_dict()
                        if data:
                            sid = str(data.get("session_id") or doc.id)
                            merged[sid] = dict(data)
                else:
                    for doc in stream:
                        data = doc.to_dict()
                        if data:
                            sid = str(data.get("session_id") or doc.id)
                            merged[sid] = dict(data)
            except Exception as exc:
                self._mark_unavailable(exc)

        for sid, data in self._memory_fallback.items():
            existing = merged.get(sid)
            mem_ts = str(data.get("updated_at") or data.get("started_at") or "")
            ext_ts = str(existing.get("updated_at") or existing.get("started_at") or "") if existing else ""
            if existing is None or mem_ts >= ext_ts:
                merged[sid] = dict(data)

        for sid, item in merged.items():
            fallback_count = len(self._telemetry_fallback.get(sid, []))
            if fallback_count > int(item.get("telemetry_event_count") or 0):
                item["telemetry_event_count"] = fallback_count

        sessions = list(merged.values())
        sessions.sort(
            key=lambda s: str(
                s.get("updated_at")
                or s.get("ended_at")
                or s.get("started_at")
                or ""
            ),
            reverse=True,
        )
        return sessions[: max(1, limit)]

    async def load_telemetry(self, session_id: str) -> list[dict[str, Any]]:
        """Load and chronologically sort telemetry entries for a session from Firestore or fallback."""
        collected: list[dict[str, Any]] = []

        client = self._ensure_client()
        if client is not None:
            try:
                subcol = (
                    client.collection(self.collection)
                    .document(session_id)
                    .collection(TELEMETRY_SUBCOLLECTION)
                )
                stream = subcol.stream()
                batch_docs: list[tuple[str, dict[str, Any]]] = []
                if hasattr(stream, "__aiter__"):
                    async for doc in stream:
                        data = doc.to_dict()
                        if data:
                            batch_docs.append((str(doc.id), data))
                else:
                    for doc in stream:
                        data = doc.to_dict()
                        if data:
                            batch_docs.append((str(doc.id), data))

                batch_docs.sort(key=lambda pair: pair[0])
                for _, data in batch_docs:
                    raw_entries = data.get("entries") or []
                    for entry in raw_entries:
                        if isinstance(entry, dict):
                            collected.append(dict(entry))
            except Exception as exc:
                self._mark_unavailable(exc)

        if not collected:
            collected = [dict(e) for e in self._telemetry_fallback.get(session_id, [])]

        indexed = list(enumerate(collected))
        indexed.sort(key=lambda pair: (int(pair[1].get("ts_ms") or 0), pair[0]))
        return [entry for _, entry in indexed]
