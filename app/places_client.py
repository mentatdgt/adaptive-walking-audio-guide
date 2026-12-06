"""Async Google Places API (New) client (`PlacesClientProtocol`).

Strictly enforces locked `PLACES_FIELD_MASK` (no `editorialSummary`) and
excludes `place_of_worship` across all requests. Supports optional spatial grid caching
and custom `included_types` for worldwide Live GPS walks. Never logs or exposes API keys.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any

import httpx

from app.schemas import (
    PLACES_FIELD_MASK,
    PLACES_INCLUDED_TYPES,
    PLACES_SEARCH_RADIUS_M,
    PLACES_TIMEOUT_S,
    POI,
    PlacesStatus,
)

logger = logging.getLogger(__name__)

PLACES_NEARBY_URL = "https://places.googleapis.com/v1/places:searchNearby"
MAX_CACHE_ENTRIES = 256


class PlacesClient:
    """Async wrapper for Google Places API (New) `places:searchNearby`."""

    def __init__(
        self,
        api_key: str | None = None,
        timeout_s: float = PLACES_TIMEOUT_S,
        http_client: httpx.AsyncClient | None = None,
        cache_ttl_s: float = 0.0,
    ) -> None:
        self._api_key = api_key if api_key is not None else os.getenv("GOOGLE_PLACES_API_KEY", "")
        self._timeout_s = timeout_s
        self._external_client = http_client is not None
        self._client = http_client
        self._cache_ttl_s = max(0.0, float(cache_ttl_s))
        self._cache: dict[
            tuple[float, float, int, tuple[str, ...]],
            tuple[float, PlacesStatus, list[POI]],
        ] = {}

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout_s)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._external_client:
            await self._client.aclose()
            self._client = None

    def _prune_cache(self, now: float) -> None:
        if len(self._cache) <= MAX_CACHE_ENTRIES:
            return
        expired = [k for k, (ts, _, _) in self._cache.items() if (now - ts) > self._cache_ttl_s]
        for k in expired:
            self._cache.pop(k, None)
        while len(self._cache) > MAX_CACHE_ENTRIES:
            oldest_key = min(self._cache.items(), key=lambda item: item[1][0])[0]
            self._cache.pop(oldest_key, None)

    async def search_nearby(
        self,
        lat: float,
        lon: float,
        radius_m: float = PLACES_SEARCH_RADIUS_M,
        included_types: tuple[str, ...] | list[str] | None = None,
    ) -> tuple[PlacesStatus, int, list[POI]]:
        """Query Google Places API (New) Nearby Search around (lat, lon)."""
        if not self._api_key:
            return PlacesStatus.empty, 0, []

        raw_types = included_types if included_types is not None else PLACES_INCLUDED_TYPES
        effective_types = [str(t) for t in raw_types if str(t) != "place_of_worship"]

        cache_key = (round(lat, 4), round(lon, 4), int(radius_m), tuple(effective_types))
        if self._cache_ttl_s > 0.0:
            now = time.monotonic()
            cached = self._cache.get(cache_key)
            if cached is not None and (now - cached[0]) <= self._cache_ttl_s:
                return cached[1], 0, list(cached[2])

        headers = {
            "Content-Type": "application/json",
            "X-Goog-Api-Key": self._api_key,
            "X-Goog-FieldMask": PLACES_FIELD_MASK,
        }
        payload: dict[str, Any] = {
            "includedTypes": effective_types,
            "maxResultCount": 12,
            "locationRestriction": {
                "circle": {
                    "center": {
                        "latitude": lat,
                        "longitude": lon,
                    },
                    "radius": float(radius_m),
                }
            },
        }

        t0 = time.monotonic()
        try:
            client = self._get_client()
            resp = await client.post(
                PLACES_NEARBY_URL,
                headers=headers,
                json=payload,
                timeout=self._timeout_s,
            )
            latency_ms = int(round((time.monotonic() - t0) * 1000))

            if resp.status_code != 200:
                logger.warning("Places searchNearby returned HTTP %s", resp.status_code)
                return PlacesStatus.error, latency_ms, []

            data = resp.json()
            raw_places = data.get("places") or []
            if not raw_places:
                if self._cache_ttl_s > 0.0:
                    now = time.monotonic()
                    self._cache[cache_key] = (now, PlacesStatus.empty, [])
                    self._prune_cache(now)
                return PlacesStatus.empty, latency_ms, []

            pois: list[POI] = []
            for item in raw_places:
                place_id = item.get("id")
                display_name = (item.get("displayName") or {}).get("text")
                loc = item.get("location") or {}
                p_lat = loc.get("latitude")
                p_lon = loc.get("longitude")
                if not place_id or not display_name or p_lat is None or p_lon is None:
                    continue
                primary_type = (item.get("primaryTypeDisplayName") or {}).get("text")
                pois.append(
                    POI(
                        id=str(place_id),
                        name=str(display_name),
                        lat=float(p_lat),
                        lon=float(p_lon),
                        types=[str(t) for t in (item.get("types") or [])],
                        primary_type=str(primary_type) if primary_type else None,
                    )
                )

            if not pois:
                if self._cache_ttl_s > 0.0:
                    now = time.monotonic()
                    self._cache[cache_key] = (now, PlacesStatus.empty, [])
                    self._prune_cache(now)
                return PlacesStatus.empty, latency_ms, []

            if self._cache_ttl_s > 0.0:
                now = time.monotonic()
                self._cache[cache_key] = (now, PlacesStatus.ok, list(pois))
                self._prune_cache(now)
            return PlacesStatus.ok, latency_ms, pois

        except httpx.TimeoutException:
            latency_ms = int(round((time.monotonic() - t0) * 1000))
            logger.warning("Places searchNearby timed out after %d ms", latency_ms)
            return PlacesStatus.timeout, latency_ms, []
        except Exception as exc:
            latency_ms = int(round((time.monotonic() - t0) * 1000))
            logger.warning("Places searchNearby failed (%s)", type(exc).__name__)
            return PlacesStatus.error, latency_ms, []
