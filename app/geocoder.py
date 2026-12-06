"""Lightweight async reverse geocoder with spatial caching, Nominatim fallback, and recent-street tracking.

Uses Google Geocoding API when `GOOGLE_MAPS_GEOCODING_API_KEY` or `GOOGLE_PLACES_API_KEY`
is configured, automatically falls back to OpenStreetMap Nominatim if Google Geocoding is
denied/unavailable/empty, and degrades gracefully to fresh coordinate labels offline without
ever blocking, raising, or freezing stale coordinates.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

from app.vector_engine import haversine_m

logger = logging.getLogger(__name__)
# Prevent httpx INFO logs from printing query-string API keys on Geocoding requests.
logging.getLogger("httpx").setLevel(logging.WARNING)

GEOCODING_URL = "https://maps.googleapis.com/maps/api/geocode/json"
NOMINATIM_URL = "https://nominatim.openstreetmap.org/reverse"
NOMINATIM_USER_AGENT = "AdaptiveWalkingAudioGuide/0.3.1"
DEFAULT_REQUERY_DISPLACEMENT_M: float = 70.0
DEFAULT_GEOCODER_TIMEOUT_S: float = 2.0
MAX_RECENT_STREETS: int = 3


class ReverseGeocoder:
    """Spatially cached async reverse geocoder tracking the walker's last 3 distinct streets."""

    def __init__(
        self,
        api_key: str | None = None,
        requery_displacement_m: float = DEFAULT_REQUERY_DISPLACEMENT_M,
        timeout_s: float = DEFAULT_GEOCODER_TIMEOUT_S,
        http_client: httpx.AsyncClient | None = None,
        use_nominatim: bool | None = None,
    ) -> None:
        if api_key is not None:
            self._api_key = api_key
        else:
            self._api_key = (
                os.getenv("GOOGLE_MAPS_GEOCODING_API_KEY")
                or os.getenv("GOOGLE_PLACES_API_KEY")
                or ""
            )
        self._requery_displacement_m = max(0.0, float(requery_displacement_m))
        self._timeout_s = float(timeout_s)
        self._external_client = http_client is not None
        self._client = http_client
        # Keep explicit `ReverseGeocoder(api_key="")` offline unless caller opts in or provides a client
        self._use_nominatim = (
            bool(self._api_key or http_client is not None)
            if use_nominatim is None
            else bool(use_nominatim)
        )
        self._google_disabled: bool = False

        self._last_point: tuple[float, float] | None = None
        self._last_label: str = ""
        self._last_label_is_fallback: bool = False
        self._last_street: str = ""
        self._last_area: str = ""
        self.recent_streets: list[str] = []

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self._timeout_s)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and not self._external_client:
            await self._client.aclose()
            self._client = None

    def reset(self) -> None:
        self._last_point = None
        self._last_label = ""
        self._last_label_is_fallback = False
        self._last_street = ""
        self._last_area = ""
        self.recent_streets = []

    @staticmethod
    def _fallback_label(lat: float, lon: float) -> str:
        return f"coordinates {lat:.4f}, {lon:.4f}"

    def _record_street(self, street: str) -> None:
        cleaned = street.strip()
        if not cleaned:
            return
        if self.recent_streets and self.recent_streets[-1] == cleaned:
            return
        self.recent_streets = [s for s in self.recent_streets if s != cleaned]
        self.recent_streets.append(cleaned)
        if len(self.recent_streets) > MAX_RECENT_STREETS:
            self.recent_streets = self.recent_streets[-MAX_RECENT_STREETS:]

    @staticmethod
    def _extract_street_and_area(results: list[dict[str, Any]]) -> tuple[str, str, str]:
        street = ""
        area = ""
        formatted = ""
        for result in results:
            if not formatted and result.get("formatted_address"):
                formatted = str(result["formatted_address"])
            components = result.get("address_components") or []
            for comp in components:
                types = set(comp.get("types") or [])
                name = str(comp.get("long_name") or comp.get("short_name") or "").strip()
                if not name:
                    continue
                if not street and "route" in types:
                    street = name
                if not area and types.intersection(
                    {"neighborhood", "sublocality", "sublocality_level_1", "locality"}
                ):
                    area = name
            if street and area:
                break
        return street, area, formatted

    @staticmethod
    def _extract_nominatim_street_and_area(data: dict[str, Any]) -> tuple[str, str, str]:
        address = data.get("address") or {}
        street = ""
        area = ""
        if isinstance(address, dict):
            for key in ("road", "pedestrian", "footway"):
                val = str(address.get(key) or "").strip()
                if val:
                    street = val
                    break
            for key in ("suburb", "neighbourhood", "quarter", "city_district", "city"):
                val = str(address.get(key) or "").strip()
                if val:
                    area = val
                    break
        formatted = str(data.get("name") or data.get("display_name") or "").strip()
        return street, area, formatted

    def _commit_resolved_label(self, street: str, area: str, formatted: str) -> str:
        if street:
            self._last_street = street
            self._record_street(street)
        if area:
            self._last_area = area

        if street and area:
            label = f"{street}, {area}"
        elif street:
            label = street
        elif area:
            label = area
        elif formatted:
            label = formatted
        else:
            return ""

        self._last_label = label
        self._last_label_is_fallback = False
        return label

    async def _query_google(self, lat: float, lon: float) -> str:
        if not self._api_key or self._google_disabled:
            return ""
        try:
            client = self._get_client()
            resp = await client.get(
                GEOCODING_URL,
                params={
                    "latlng": f"{lat:.6f},{lon:.6f}",
                    "key": self._api_key,
                },
                timeout=self._timeout_s,
            )
            if resp.status_code == 403:
                self._google_disabled = True
                logger.info("Google Geocoding returned HTTP 403; switching to Nominatim fallback.")
                return ""
            if resp.status_code != 200:
                logger.debug("Google Geocoding HTTP %s; trying Nominatim fallback.", resp.status_code)
                return ""

            data = resp.json()
            status = str(data.get("status") or "").upper()
            if status == "REQUEST_DENIED":
                self._google_disabled = True
                logger.info("Google Geocoding returned REQUEST_DENIED; switching to Nominatim fallback.")
                return ""

            results = data.get("results") or []
            if not results:
                return ""

            street, area, formatted = self._extract_street_and_area(results)
            return self._commit_resolved_label(street, area, formatted)
        except Exception as exc:
            # Never log request params or API keys; never raise into the GPS/WS loop.
            logger.debug("Google Geocoding failed (%s); trying Nominatim fallback.", type(exc).__name__)
            return ""

    async def _query_nominatim(self, lat: float, lon: float) -> str:
        if not self._use_nominatim:
            return ""
        try:
            client = self._get_client()
            resp = await client.get(
                NOMINATIM_URL,
                params={
                    "format": "jsonv2",
                    "lat": f"{lat:.6f}",
                    "lon": f"{lon:.6f}",
                    "zoom": 18,
                    "addressdetails": 1,
                },
                headers={"User-Agent": NOMINATIM_USER_AGENT},
                timeout=self._timeout_s,
            )
            if resp.status_code != 200:
                logger.debug("Nominatim reverse geocode HTTP %s.", resp.status_code)
                return ""

            data = resp.json()
            if not isinstance(data, dict) or data.get("error"):
                return ""

            street, area, formatted = self._extract_nominatim_street_and_area(data)
            return self._commit_resolved_label(street, area, formatted)
        except Exception as exc:
            logger.debug("Nominatim reverse geocode failed (%s).", type(exc).__name__)
            return ""

    async def reverse_geocode(self, lat: float, lon: float) -> str:
        """Return a human-readable street/area label, re-querying after >=70m or when prior label was a fallback."""
        if (
            self._last_point is not None
            and self._last_label
            and not self._last_label_is_fallback
            and haversine_m(lat, lon, self._last_point[0], self._last_point[1])
            < self._requery_displacement_m
        ):
            return self._last_label

        self._last_point = (lat, lon)

        label = await self._query_google(lat, lon)
        if label:
            return label

        label = await self._query_nominatim(lat, lon)
        if label:
            return label

        # Always return fresh coordinates on fallback so coordinates are NEVER frozen/stale.
        fallback = self._fallback_label(lat, lon)
        self._last_label = fallback
        self._last_label_is_fallback = True
        return fallback

    def get_orientation_hint(self, current_label: str = "") -> str:
        """Generate dynamic walker-relative behind/ahead orientation hints from recent streets."""
        if len(self.recent_streets) >= 2:
            previous = ", ".join(self.recent_streets[:-1])
            current = self.recent_streets[-1]
            return (
                f"Behind you (walk back the way you came): {previous}. "
                f"Currently walking along: {current}."
            )
        if len(self.recent_streets) == 1:
            return (
                f"Currently walking along: {self.recent_streets[0]}. "
                f"Keep walking straight to explore ahead, or walk back the way you came to return."
            )
        loc = current_label or self._last_label or "your current area"
        return (
            f"Currently near {loc}. "
            f"Keep walking straight to explore ahead, or walk back the way you came to return."
        )
