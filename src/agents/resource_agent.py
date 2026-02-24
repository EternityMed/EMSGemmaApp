"""
ResourceAgent — Ambulance team assignment and ETA estimation.

Selects the optimal ambulance team based on:
- Geographic proximity to patient
- Team workload / case intensity score
- Team capability (ALS vs BLS)
- Triage urgency level
"""

import math
import time
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class TeamRecommendation:
    """A single team recommendation."""
    team_id: str = ""
    station_name: str = ""
    distance_km: float = 0.0
    eta_min: float = 0.0
    workload_score: float = 0.0   # 0-100, lower = more available
    match_score: float = 0.0      # 0-100, higher = better match
    capability: str = "BLS"       # ALS (Advanced) or BLS (Basic) Life Support
    reasoning: str = ""


@dataclass
class ResourceResult:
    """Output from the ResourceAgent."""
    recommendations: list = field(default_factory=list)  # List of TeamRecommendation
    primary_team: str = ""
    primary_eta_min: float = 0.0
    reasoning: str = ""
    processing_time_sec: float = 0.0


class ResourceAgent:
    """
    Agent 4: Assigns the best ambulance team to a case.

    Usage:
        agent = ResourceAgent()
        agent.load_teams(team_data)
        result = agent.assign(triage_level, patient_lat, patient_lon)
    """

    # Average ambulance speed in Istanbul (km/h)
    AVG_SPEED_KMH = 45.0  # Slightly faster than hospital transport (sirens)

    def __init__(self):
        self.teams: list[dict] = []
        self._loaded = False

    def load_teams(self, team_data: list[dict]):
        """
        Load team/station reference data.

        Args:
            team_data: list of dicts with keys:
                - team_id (str): e.g. "KDY-3"
                - station_name (str): e.g. "Kadıköy İstasyon 3"
                - lat (float): station latitude
                - lon (float): station longitude
                - region (str): A, B, or C
                - district (str): district name
                - capability (str): "ALS" or "BLS"
                - available (bool): currently available
                - workload_score (float): 0-100 (from case intensity scoring)
                - crew_count (int): number of crew members
        """
        self.teams = team_data
        self._loaded = True

    def _haversine_km(
        self, lat1: float, lon1: float, lat2: float, lon2: float
    ) -> float:
        """Calculate distance between two GPS coordinates in km."""
        R = 6371.0
        lat1_r, lat2_r = math.radians(lat1), math.radians(lat2)
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = (
            math.sin(dlat / 2) ** 2
            + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
        )
        return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    def _estimate_eta_min(self, distance_km: float, triage_level: str) -> float:
        """
        Estimate arrival time. RED cases get speed bonus (sirens, priority).
        """
        if distance_km <= 0:
            return 1.0

        speed = self.AVG_SPEED_KMH
        if triage_level == "RED":
            speed *= 1.3  # ~58 km/h with sirens + priority
        elif triage_level == "YELLOW":
            speed *= 1.15

        return (distance_km / speed) * 60

    def _score_team(
        self,
        team: dict,
        patient_lat: float,
        patient_lon: float,
        triage_level: str,
        distance_weight: float = 1.0,
    ) -> tuple[float, str, float, float]:
        """
        Score a team for assignment.
        Returns (score, reasoning, distance_km, eta_min).
        """
        reasons = []
        score = 50.0

        # Availability check
        if not team.get("available", True):
            return 0.0, "Team not available", 0.0, 999.0

        # Minimum crew check
        crew_count = team.get("crew_count", 3)
        if crew_count < 2:
            return 0.0, "Insufficient crew", 0.0, 999.0

        # Distance scoring (max 35 points)
        t_lat = team.get("lat", 0)
        t_lon = team.get("lon", 0)
        if t_lat and t_lon and patient_lat and patient_lon:
            distance = self._haversine_km(patient_lat, patient_lon, t_lat, t_lon)
        else:
            distance = 5.0

        eta = self._estimate_eta_min(distance, triage_level)

        if distance <= 2:
            score += 35 * distance_weight
            reasons.append(f"Very close ({distance:.1f} km, ETA {eta:.0f} min)")
        elif distance <= 5:
            score += 25 * distance_weight
            reasons.append(f"Nearby ({distance:.1f} km, ETA {eta:.0f} min)")
        elif distance <= 10:
            score += 15 * distance_weight
            reasons.append(f"Moderate ({distance:.1f} km, ETA {eta:.0f} min)")
        else:
            score -= 10 * distance_weight
            reasons.append(f"Far ({distance:.1f} km, ETA {eta:.0f} min)")

        # Capability matching (max 25 points)
        capability = team.get("capability", "BLS")
        if triage_level == "RED":
            if capability == "ALS":
                score += 25
                reasons.append("ALS team for life-threatening case")
            else:
                score += 5
                reasons.append("BLS team (ALS preferred for RED)")
        elif triage_level == "GREEN":
            if capability == "BLS":
                score += 15
                reasons.append("BLS appropriate for non-urgent")
            else:
                score += 10
                reasons.append("ALS available (BLS sufficient)")
        else:
            score += 15

        # Workload scoring (max 20 points) — lower workload = better
        workload = team.get("workload_score", 50)
        if workload < 30:
            score += 20
            reasons.append("Low workload")
        elif workload < 60:
            score += 10
            reasons.append("Moderate workload")
        else:
            score -= 5
            reasons.append("High workload")

        score = max(0, min(100, score))
        reasoning = "; ".join(reasons)

        return score, reasoning, distance, eta

    def assign(
        self,
        triage_level: str,
        patient_lat: float,
        patient_lon: float,
        top_n: int = 3,
        distance_weight: float = 1.0,
    ) -> ResourceResult:
        """
        Assign the best ambulance team(s) to a case.

        Args:
            triage_level: RED/YELLOW/GREEN/BLACK
            patient_lat: patient GPS latitude
            patient_lon: patient GPS longitude
            top_n: number of team recommendations

        Returns:
            ResourceResult with ranked team recommendations.
        """
        start_time = time.time()

        if not self.teams:
            return ResourceResult(
                reasoning="No team data loaded.",
                processing_time_sec=time.time() - start_time,
            )

        # Score all teams
        scored = []
        for team in self.teams:
            score, reasoning, distance, eta = self._score_team(
                team, patient_lat, patient_lon, triage_level,
                distance_weight=distance_weight,
            )
            if score > 0:  # Skip unavailable teams
                scored.append((score, team, reasoning, distance, eta))

        scored.sort(key=lambda x: x[0], reverse=True)

        recommendations = []
        for score, team, reasoning, distance, eta in scored[:top_n]:
            rec = TeamRecommendation(
                team_id=team.get("team_id", ""),
                station_name=team.get("station_name", ""),
                distance_km=round(distance, 1),
                eta_min=round(eta, 1),
                workload_score=team.get("workload_score", 50),
                match_score=round(score, 1),
                capability=team.get("capability", "BLS"),
                reasoning=reasoning,
            )
            recommendations.append(rec)

        processing_time = time.time() - start_time

        primary = recommendations[0] if recommendations else None
        overall_reasoning = (
            f"Best team: {primary.team_id} ({primary.station_name}), "
            f"ETA: {primary.eta_min} min, "
            f"capability: {primary.capability}, "
            f"score: {primary.match_score}/100"
            if primary
            else "No available teams found."
        )

        return ResourceResult(
            recommendations=recommendations,
            primary_team=primary.team_id if primary else "N/A",
            primary_eta_min=primary.eta_min if primary else 0.0,
            reasoning=overall_reasoning,
            processing_time_sec=round(processing_time, 4),
        )
