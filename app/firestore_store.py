"""Async Firestore session checkpointer (`StateStoreProtocol`) with clean local fallback.

Persists `SessionCheckpoint` snapshots to Firestore project `gen-lang-client-0771911764`
when GCP credentials are available, and degrades cleanly to an in-memory store in offline
local dev or pytest environments.
"""

from __future__ import annotations

import logging
import os
from typing import Any

from app.schemas import SessionCheckpoint

logger = logging.getLogger(__name__)

DEFAULT_GCP_PROJECT = "gen-lang-client-0771911764"
DEFAULT_COLLECTION = "walk_sessions"


class FirestoreStore:
    """Async Firestore checkpointer implementing `StateStoreProtocol`."""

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
