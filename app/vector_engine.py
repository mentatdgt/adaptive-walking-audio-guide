"""Deterministic direction-aware vector buffer engine (`VectorEngineProtocol`).

Computes forward directional wedges, haversine distances, relative bearings,
Places query displacement triggers, and preference-aware POI candidate selection.
"""

from __future__ import annotations

import math

from app.schemas import (
    PLACES_QUERY_DISPLACEMENT_M,
    WEDGE_HALF_ANGLE_DEG,
    WEDGE_REACH_M,
    Candidate,
    POI,
    PositionFix,
    UserPreference,
)

EARTH_RADIUS_M: float = 6_371_000.0
HEADING_SHIFT_TRIGGER_DEG: float = 45.0
HEADING_SHIFT_MIN_MOVE_M: float = 10.0

_TEMPLE_NAME_KEYWORDS = ("temple", "shrine", "monastery", "pagoda", "mosque")
_FOOD_NAME_KEYWORDS = ("food", "hawker", "market", "complex", "restaurant", "eatery", "kopitiam")


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two WGS-84 points in meters."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = (
        math.sin(dphi / 2.0) ** 2
        + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_M * math.atan2(math.sqrt(a), math.sqrt(max(0.0, 1.0 - a)))


def initial_bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial compass bearing in degrees [0, 360) from point 1 to point 2."""
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dlambda = math.radians(lon2 - lon1)
    y = math.sin(dlambda) * math.cos(phi2)
    x = math.cos(phi1) * math.sin(phi2) - math.sin(phi1) * math.cos(phi2) * math.cos(dlambda)
    return (math.degrees(math.atan2(y, x)) + 360.0) % 360.0


def relative_bearing_deg(heading_deg: float, target_bearing_deg: float) -> float:
    """Signed angular difference from heading_deg to target_bearing_deg in [-180, 180]."""
    diff = (target_bearing_deg - heading_deg + 180.0) % 360.0 - 180.0
    if diff == -180.0:
        return 180.0
    return diff


def destination_point(
    lat: float,
    lon: float,
    bearing_deg: float,
    distance_m: float,
) -> tuple[float, float]:
    """Project a point from (lat, lon) along bearing_deg for distance_m meters."""
    ang_dist = distance_m / EARTH_RADIUS_M
    bearing = math.radians(bearing_deg)
    phi1 = math.radians(lat)
    lam1 = math.radians(lon)

    sin_phi1 = math.sin(phi1)
    cos_phi1 = math.cos(phi1)
    sin_ang = math.sin(ang_dist)
    cos_ang = math.cos(ang_dist)

    phi2 = math.asin(sin_phi1 * cos_ang + cos_phi1 * sin_ang * math.cos(bearing))
    lam2 = lam1 + math.atan2(
        math.sin(bearing) * sin_ang * cos_phi1,
        cos_ang - sin_phi1 * math.sin(phi2),
    )
    return math.degrees(phi2), math.degrees(lam2)


class VectorEngine:
    """Implements `VectorEngineProtocol` with locked geometry and preference rules."""

    def __init__(
        self,
        reach_m: float = WEDGE_REACH_M,
        half_angle_deg: float = WEDGE_HALF_ANGLE_DEG,
        query_displacement_m: float = PLACES_QUERY_DISPLACEMENT_M,
        arc_segments: int = 12,
    ) -> None:
        self.reach_m = reach_m
        self.half_angle_deg = half_angle_deg
        self.query_displacement_m = query_displacement_m
        self.arc_segments = max(4, arc_segments)

    def compute_wedge_polygon(
        self,
        lat: float,
        lon: float,
        heading_deg: float,
        reach_m: float = WEDGE_REACH_M,
        half_angle_deg: float = WEDGE_HALF_ANGLE_DEG,
    ) -> list[list[float]]:
        """Return a closed [lat, lon] polygon representing the forward directional cone."""
        origin = [round(lat, 6), round(lon, 6)]
        coords: list[list[float]] = [origin]

        start_deg = heading_deg - half_angle_deg
        step_deg = (2.0 * half_angle_deg) / self.arc_segments
        for i in range(self.arc_segments + 1):
            angle = (start_deg + i * step_deg) % 360.0
            p_lat, p_lon = destination_point(lat, lon, angle, reach_m)
            coords.append([round(p_lat, 6), round(p_lon, 6)])

        coords.append(origin)
        return coords

    def should_query(
        self,
        fix: PositionFix,
        last_fix: PositionFix | None,
    ) -> bool:
        """Return True when Places should be queried again based on displacement or heading turn."""
        if last_fix is None:
            return True

        displacement_m = haversine_m(fix.lat, fix.lon, last_fix.lat, last_fix.lon)
        if displacement_m >= self.query_displacement_m:
            return True

        if displacement_m >= HEADING_SHIFT_MIN_MOVE_M:
            heading_delta = abs(relative_bearing_deg(last_fix.heading_deg, fix.heading_deg))
            if heading_delta > HEADING_SHIFT_TRIGGER_DEG:
                return True

        return False

    @staticmethod
    def _is_excluded(poi: POI, preference: UserPreference) -> bool:
        if not preference.excluded_categories:
            return False
        excluded_set = set(preference.excluded_categories)
        if any(t in excluded_set for t in poi.types):
            return True
        # Guard against temples tagged only as tourist_attraction / historical_landmark
        temple_excluded = bool(
            excluded_set.intersection({"hindu_temple", "buddhist_temple", "shinto_shrine"})
        )
        if temple_excluded:
            lowered = f"{poi.name} {poi.primary_type or ''}".lower()
            if any(kw in lowered for kw in _TEMPLE_NAME_KEYWORDS):
                return True
        return False

    @staticmethod
    def _is_preferred(poi: POI, preference: UserPreference) -> bool:
        if not preference.preferred_categories:
            return False
        preferred_set = set(preference.preferred_categories)
        if any(t in preferred_set for t in poi.types):
            return True
        food_preferred = bool(preferred_set.intersection({"food_court", "market"}))
        if food_preferred:
            lowered = f"{poi.name} {poi.primary_type or ''}".lower()
            if any(kw in lowered for kw in _FOOD_NAME_KEYWORDS):
                return True
        return False

    def filter_in_wedge(
        self,
        fix: PositionFix,
        pois: list[POI],
        mentioned_ids: set[str],
        preference: UserPreference,
    ) -> list[Candidate]:
        """Score POIs against the forward wedge and select the best eligible POI."""
        scored: list[tuple[Candidate, bool]] = []

        for poi in pois:
            dist = haversine_m(fix.lat, fix.lon, poi.lat, poi.lon)
            bearing = initial_bearing_deg(fix.lat, fix.lon, poi.lat, poi.lon)
            rel_bearing = relative_bearing_deg(fix.heading_deg, bearing)
            in_wedge = (dist <= self.reach_m) and (abs(rel_bearing) <= self.half_angle_deg)
            already_mentioned = poi.id in mentioned_ids
            excluded = self._is_excluded(poi, preference)
            preferred = self._is_preferred(poi, preference)

            cand = Candidate(
                id=poi.id,
                name=poi.name,
                lat=poi.lat,
                lon=poi.lon,
                types=list(poi.types),
                distance_m=round(dist, 1),
                rel_bearing_deg=round(rel_bearing, 1),
                in_wedge=in_wedge,
                already_mentioned=already_mentioned,
                excluded_by_preference=excluded,
                selected=False,
            )
            scored.append((cand, preferred))

        # Choose top eligible candidate: preferred first, then closest, then straightest ahead
        eligible = [
            (idx, cand, preferred)
            for idx, (cand, preferred) in enumerate(scored)
            if cand.in_wedge and not cand.already_mentioned and not cand.excluded_by_preference
        ]
        if eligible:
            eligible.sort(
                key=lambda item: (
                    0 if item[2] else 1,
                    item[1].distance_m,
                    abs(item[1].rel_bearing_deg),
                )
            )
            best_idx = eligible[0][0]
            scored[best_idx][0].selected = True

        # Return sorted for clean UI/telemetry presentation
        candidates = [c for c, _ in scored]
        candidates.sort(
            key=lambda c: (
                0 if c.selected else 1,
                0 if c.in_wedge else 1,
                1 if c.excluded_by_preference else 0,
                1 if c.already_mentioned else 0,
                c.distance_m,
            )
        )
        return candidates
