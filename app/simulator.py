"""Deterministic 24-step Chinatown, Singapore mock GPS walking simulator.

Walks from Pagoda Street heritage shophouses past Sri Mariamman Temple, across
Sago Street / South Bridge Road (navigation barge-in trigger), past Buddha Tooth
Relic Temple (skippable via voice preference), and finishes at Maxwell Food Centre.
"""

from __future__ import annotations

from app.schemas import (
    SIM_TICK_S,
    TOTAL_STEPS,
    WEDGE_HALF_ANGLE_DEG,
    WEDGE_REACH_M,
    NavEvent,
    POI,
    PositionFix,
    SimState,
)
from app.vector_engine import VectorEngine, haversine_m, initial_bearing_deg

# Realistic Chinatown, Singapore street-following anchor waypoints (lat, lon, segment_index)
# Route: Pagoda St -> South Bridge Rd (past Sri Mariamman Temple) -> Sago St crossing ->
# South Bridge Rd (past Buddha Tooth Relic Temple) -> Kadayanallur St -> Maxwell Food Centre.
CHINATOWN_ANCHORS: list[tuple[float, float, int]] = [
    (1.28358, 103.84395, 0),  # Pagoda St near Chinatown MRT Exit A
    (1.28342, 103.84445, 0),  # Chinatown Heritage Centre shophouses
    (1.28320, 103.84505, 0),  # Approaching South Bridge Rd
    (1.28295, 103.84535, 1),  # Turning south onto South Bridge Rd
    (1.28258, 103.84520, 1),  # Passing Sri Mariamman Temple
    (1.28215, 103.84498, 1),  # Approaching Sago St crossing
    (1.28178, 103.84478, 2),  # Crossing Sago St / South Bridge Rd
    (1.28148, 103.84458, 2),  # Passing Buddha Tooth Relic Temple
    (1.28110, 103.84442, 2),  # Continuing toward Maxwell Rd
    (1.28072, 103.84448, 3),  # Turning toward Kadayanallur St / Maxwell Food Centre
    (1.28042, 103.84472, 3),  # Arriving at Maxwell Food Centre
]

# Human-readable Chinatown street segment context for grounded Q&A micro-context
CHINATOWN_SEGMENT_NAMES: dict[int, str] = {
    0: "Pagoda Street heritage shophouses (near Chinatown MRT Exit A)",
    1: "South Bridge Road near Sri Mariamman Temple",
    2: "South Bridge Road past Sago Street & Buddha Tooth Relic Temple",
    3: "Kadayanallur Street approaching Maxwell Food Centre",
}

# Optional route navigation landmarks (kept opt-in/explicit only; never auto-cut-in by default)
CHINATOWN_NAV_EVENTS: dict[int, NavEvent] = {
    10: NavEvent(
        step=10,
        kind="crossing",
        cue_hint="Crossing ahead at Sago Street and South Bridge Road. Pause and check for turning traffic.",
        label="Sago Street Crossing",
    ),
    19: NavEvent(
        step=19,
        kind="turn",
        cue_hint="Bear left onto Kadayanallur Street ahead toward Maxwell Food Centre and watch for crossing cyclists.",
        label="Maxwell Junction Turn",
    ),
}

# Offline fallback POIs used ONLY if live Google Places API is unavailable/unconfigured
CHINATOWN_FALLBACK_POIS: list[POI] = [
    POI(
        id="fallback_chinatown_heritage_centre",
        name="Chinatown Heritage Centre",
        lat=1.28347,
        lon=103.84442,
        types=["museum", "cultural_landmark", "tourist_attraction"],
        primary_type="Heritage museum",
    ),
    POI(
        id="fallback_sri_mariamman_temple",
        name="Sri Mariamman Temple",
        lat=1.28268,
        lon=103.84523,
        types=["hindu_temple", "historical_landmark", "tourist_attraction"],
        primary_type="Hindu temple",
    ),
    POI(
        id="fallback_chinatown_complex_food",
        name="Chinatown Complex Market & Food Centre",
        lat=1.28235,
        lon=103.84460,
        types=["food_court", "market"],
        primary_type="Hawker centre",
    ),
    POI(
        id="fallback_buddha_tooth_relic_temple",
        name="Buddha Tooth Relic Temple",
        lat=1.28148,
        lon=103.84426,
        types=["buddhist_temple", "cultural_landmark", "museum"],
        primary_type="Buddhist temple",
    ),
    POI(
        id="fallback_maxwell_food_centre",
        name="Maxwell Food Centre",
        lat=1.28034,
        lon=103.84481,
        types=["food_court", "market", "tourist_attraction"],
        primary_type="Hawker food court",
    ),
]


def _interpolate_waypoints(
    anchors: list[tuple[float, float, int]],
    total_steps: int,
) -> list[tuple[float, float, int]]:
    """Interpolate anchor polyline smoothly by arc length into `total_steps` points."""
    if total_steps <= 1:
        return [anchors[0]]

    cum_dist = [0.0]
    for i in range(1, len(anchors)):
        d = haversine_m(anchors[i - 1][0], anchors[i - 1][1], anchors[i][0], anchors[i][1])
        cum_dist.append(cum_dist[-1] + d)
    total_length = cum_dist[-1]

    points: list[tuple[float, float, int]] = []
    for step_idx in range(total_steps):
        target_d = (step_idx / (total_steps - 1)) * total_length
        # Locate enclosing anchor segment
        seg_i = 0
        while seg_i < len(cum_dist) - 2 and cum_dist[seg_i + 1] < target_d:
            seg_i += 1
        d0 = cum_dist[seg_i]
        d1 = cum_dist[seg_i + 1]
        frac = 0.0 if d1 <= d0 else (target_d - d0) / (d1 - d0)
        lat = anchors[seg_i][0] + frac * (anchors[seg_i + 1][0] - anchors[seg_i][0])
        lon = anchors[seg_i][1] + frac * (anchors[seg_i + 1][1] - anchors[seg_i][1])
        segment = anchors[seg_i][2]
        points.append((round(lat, 6), round(lon, 6), segment))
    return points


class ChinatownSimulator:
    """Deterministic 24-step mock GPS walking simulator for Chinatown, Singapore."""

    def __init__(
        self,
        route: str = "chinatown",
        vector_engine: VectorEngine | None = None,
        total_steps: int = TOTAL_STEPS,
        tick_s: float = SIM_TICK_S,
        auto_nav: bool = False,
    ) -> None:
        self.route = route
        self.total_steps = total_steps
        self.tick_s = tick_s
        self.auto_nav = auto_nav
        self._vector_engine = vector_engine or VectorEngine()
        self._waypoints = _interpolate_waypoints(CHINATOWN_ANCHORS, self.total_steps)
        self._nav_events = dict(CHINATOWN_NAV_EVENTS)

        self.step: int = 0
        self.state: SimState = SimState.idle

    def get_segment_label(self, segment: int) -> str:
        return CHINATOWN_SEGMENT_NAMES.get(segment, "Chinatown, Singapore")

    def get_route_polyline(self) -> list[list[float]]:
        """Return the full walking route as [[lat, lon], ...] for map rendering."""
        return [[lat, lon] for lat, lon, _ in self._waypoints]

    def get_fallback_pois(self) -> list[POI]:
        """Return deterministic Chinatown POIs for offline fallback only."""
        return list(CHINATOWN_FALLBACK_POIS)

    def get_nav_event(self, step: int) -> NavEvent | None:
        return self._nav_events.get(step)

    def build_force_nav_event(self) -> NavEvent:
        """Return an immediate manual navigation cue for `control(action='force_nav')`."""
        return NavEvent(
            step=max(1, self.step),
            kind="crossing",
            cue_hint="Crossing ahead at Sago Street. Pause and check for turning traffic.",
            label="Manual Nav Alert",
        )

    def play(self) -> SimState:
        if self.state == SimState.finished:
            self.step = 0
        self.state = SimState.playing
        return self.state

    def pause(self) -> SimState:
        if self.state == SimState.playing:
            self.state = SimState.paused
        return self.state

    def reset(self, route: str | None = None) -> SimState:
        if route:
            self.route = route
        self.step = 0
        self.state = SimState.idle
        return self.state

    def _fix_for_step(self, step_1based: int) -> PositionFix:
        idx = max(0, min(step_1based - 1, self.total_steps - 1))
        lat, lon, segment = self._waypoints[idx]

        # Compute forward heading from current point to next point (or previous -> current at end)
        if idx < self.total_steps - 1:
            next_lat, next_lon, _ = self._waypoints[idx + 1]
            heading = initial_bearing_deg(lat, lon, next_lat, next_lon)
            dist_m = haversine_m(lat, lon, next_lat, next_lon)
        else:
            prev_lat, prev_lon, _ = self._waypoints[max(0, idx - 1)]
            heading = initial_bearing_deg(prev_lat, prev_lon, lat, lon)
            dist_m = haversine_m(prev_lat, prev_lon, lat, lon)

        speed_mps = round(dist_m / self.tick_s, 2) if self.tick_s > 0 else 1.3
        wedge = self._vector_engine.compute_wedge_polygon(
            lat=lat,
            lon=lon,
            heading_deg=heading,
            reach_m=WEDGE_REACH_M,
            half_angle_deg=WEDGE_HALF_ANGLE_DEG,
        )
        return PositionFix(
            step=step_1based,
            total_steps=self.total_steps,
            segment=segment,
            lat=lat,
            lon=lon,
            heading_deg=round(heading, 1),
            speed_mps=speed_mps,
            wedge=wedge,
        )

    def get_current_fix(self) -> PositionFix:
        """Return the PositionFix for the current step (or step 1 if idle at 0)."""
        return self._fix_for_step(max(1, self.step))

    def step_next(self) -> tuple[PositionFix, NavEvent | None]:
        """Advance deterministically by 1 step (1..TOTAL_STEPS) and return (fix, nav_event).

        Automatic street-crossing/junction cut-ins are disabled by default (`auto_nav=False`)
        so navigation cues remain opt-in/explicit only.
        """
        if self.step >= self.total_steps:
            self.state = SimState.finished
            return self._fix_for_step(self.total_steps), None

        self.step += 1
        fix = self._fix_for_step(self.step)
        nav_event = self.get_nav_event(self.step) if self.auto_nav else None

        if self.step >= self.total_steps:
            self.state = SimState.finished

        return fix, nav_event
