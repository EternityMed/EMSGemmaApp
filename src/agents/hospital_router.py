"""
HospitalRouterAgent — Data-driven hospital routing for emergency patients.

Matches patients to the most appropriate hospital based on:
- Diagnosis type vs hospital specialization
- Geographic distance (Haversine)
- Historical refusal rates
- Doctor approval times
- Real-time operational status (Portal112 live data):
  - Blue Code (active cardiac arrests)
  - Equipment faults (broken CT/MRI/ventilators)
  - Clinical intensity (ICU/ward capacity)
  - Branch shortages (missing specialists)
"""

import math
import time
from dataclasses import dataclass, field
from typing import Optional

from .hospital_status import HospitalStatusProvider


@dataclass
class HospitalRecommendation:
    """A single hospital recommendation."""
    name: str = ""
    distance_km: float = 0.0
    estimated_transport_min: float = 0.0
    match_score: float = 0.0     # 0-100, higher = better match
    reasoning: str = ""
    specializations: list = field(default_factory=list)
    status_warnings: list = field(default_factory=list)  # Live operational warnings


@dataclass
class HospitalRouterResult:
    """Output from the HospitalRouterAgent."""
    recommendations: list = field(default_factory=list)  # List of HospitalRecommendation
    primary_hospital: str = ""
    reasoning: str = ""
    processing_time_sec: float = 0.0


class HospitalRouterAgent:
    """
    Agent 3: Routes patients to the most appropriate hospital.

    Usage:
        agent = HospitalRouterAgent()
        agent.load_hospitals(hospital_data)
        result = agent.route(triage_result, patient_location)
    """

    # Average ambulance speed in Istanbul (km/h) — accounts for traffic
    AVG_SPEED_KMH = 40.0

    def __init__(self):
        self.hospitals: list[dict] = []
        self.status_provider: Optional[HospitalStatusProvider] = None
        self._loaded = False

    def load_status_provider(self, provider: HospitalStatusProvider):
        """Attach a real-time hospital status provider for live constraints."""
        self.status_provider = provider

    def load_hospitals(self, hospital_data: list[dict]):
        """
        Load hospital reference data.

        Args:
            hospital_data: list of dicts with keys:
                - name (str): hospital name
                - lat (float): latitude
                - lon (float): longitude
                - specializations (list[str]): e.g. ["cardiac", "trauma", "pediatric"]
                - level (int): 1, 2, or 3 (tertiary = 3)
                - refusal_rate (float, optional): historical refusal rate 0-1
                - avg_approval_min (float, optional): avg doctor approval time
        """
        self.hospitals = hospital_data
        self._loaded = True

    def _haversine_km(
        self, lat1: float, lon1: float, lat2: float, lon2: float
    ) -> float:
        """Calculate distance between two GPS coordinates in km."""
        R = 6371.0  # Earth radius in km

        lat1_r = math.radians(lat1)
        lat2_r = math.radians(lat2)
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)

        a = (
            math.sin(dlat / 2) ** 2
            + math.cos(lat1_r) * math.cos(lat2_r) * math.sin(dlon / 2) ** 2
        )
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

        return R * c

    def _estimate_transport_min(self, distance_km: float) -> float:
        """Estimate transport time in minutes from distance."""
        if distance_km <= 0:
            return 1.0
        return (distance_km / self.AVG_SPEED_KMH) * 60

    def _score_hospital(
        self,
        hospital: dict,
        patient_lat: float,
        patient_lon: float,
        triage_level: str,
        diagnosis_category: str,
    ) -> tuple[float, str, float, list]:
        """
        Score a hospital for a given patient.
        Returns (score, reasoning, distance_km, status_warnings).
        """
        reasons = []
        status_warnings = []
        score = 50.0  # Base score

        # Distance scoring (closer = better, max 30 points)
        h_lat = hospital.get("lat", 0)
        h_lon = hospital.get("lon", 0)

        if h_lat and h_lon and patient_lat and patient_lon:
            distance = self._haversine_km(patient_lat, patient_lon, h_lat, h_lon)
        else:
            distance = 10.0  # Default if no GPS

        # Distance penalty: lose points for being far away
        if distance <= 3:
            score += 30
            reasons.append("Very close (<3 km)")
        elif distance <= 7:
            score += 20
            reasons.append(f"Nearby ({distance:.1f} km)")
        elif distance <= 15:
            score += 10
            reasons.append(f"Moderate distance ({distance:.1f} km)")
        else:
            score -= 10
            reasons.append(f"Far ({distance:.1f} km)")

        # Specialization matching (max 25 points)
        specializations = hospital.get("specializations", [])
        if diagnosis_category and specializations:
            if diagnosis_category.lower() in [s.lower() for s in specializations]:
                score += 25
                reasons.append(f"Specializes in {diagnosis_category}")
            else:
                reasons.append("No matching specialization")

        # Hospital level (tertiary hospitals for RED triage)
        level = hospital.get("level", 2)
        if triage_level == "RED" and level == 3:
            score += 15
            reasons.append("Tertiary hospital for life-threatening case")
        elif triage_level == "GREEN" and level == 1:
            score += 10
            reasons.append("Primary hospital suitable for non-urgent case")

        # Historical refusal rate penalty
        refusal_rate = hospital.get("refusal_rate", 0.0)
        if refusal_rate > 0.3:
            score -= 20
            reasons.append(f"High refusal rate ({refusal_rate:.0%})")
        elif refusal_rate > 0.15:
            score -= 10
            reasons.append(f"Moderate refusal rate ({refusal_rate:.0%})")

        # Doctor approval time bonus
        avg_approval = hospital.get("avg_approval_min", 10)
        if avg_approval < 5:
            score += 5
            reasons.append("Fast doctor approvals")

        # ── LIVE STATUS PENALTY (Portal112 real-time data) ──
        if self.status_provider and self.status_provider.is_loaded:
            h_name = hospital.get("name", "")
            h_status = self.status_provider.get_status(h_name)

            if h_status.is_blocked:
                score = 0
                reasons.append("BLOCKED — hospital non-operational")
                status_warnings = h_status.warnings
            elif h_status.constraints:
                penalty = self.status_provider.get_routing_penalty(
                    h_name, diagnosis_category
                )
                if penalty > 0:
                    score -= penalty
                    reasons.append(f"Live status penalty: -{penalty:.0f}")
                    status_warnings = h_status.warnings

        score = max(0, min(100, score))
        reasoning = "; ".join(reasons)

        return score, reasoning, distance, status_warnings

    def _categorize_diagnosis(self, icd10_code: str, icd10_name: str) -> str:
        """Map ICD10 code/name to broad hospital specialization category."""
        code = str(icd10_code).upper()
        name = str(icd10_name).lower()

        # Cardiac
        if code.startswith("I") or any(
            w in name for w in ["kalp", "kardiyak", "göğüs ağrısı", "mi ", "arrest"]
        ):
            return "cardiac"

        # Trauma
        if code.startswith(("S", "T")) or any(
            w in name for w in ["travma", "kırık", "yaralanma", "kaza"]
        ):
            return "trauma"

        # Neurological
        if code.startswith("G") or any(
            w in name for w in ["felç", "inme", "nörolojik", "bilinç"]
        ):
            return "neurological"

        # Respiratory
        if code.startswith("J") or any(
            w in name for w in ["solunum", "nefes", "akciğer", "astım", "koah"]
        ):
            return "respiratory"

        # Pediatric (check in caller, not ICD)
        # Obstetric
        if code.startswith("O") or any(
            w in name for w in ["doğum", "hamile", "gebe"]
        ):
            return "obstetric"

        # Burns
        if any(w in name for w in ["yanık"]):
            return "burns"

        # Psychiatric
        if code.startswith("F") or any(
            w in name for w in ["psikiyatri", "intihar", "anksiyete"]
        ):
            return "psychiatric"

        return "general"

    def route(
        self,
        triage_level: str,
        icd10_code: str,
        icd10_name: str,
        patient_lat: float,
        patient_lon: float,
        top_n: int = 3,
    ) -> HospitalRouterResult:
        """
        Route a patient to the best hospital(s).

        Args:
            triage_level: RED/YELLOW/GREEN/BLACK
            icd10_code: ICD10 diagnosis code
            icd10_name: ICD10 diagnosis name
            patient_lat: patient GPS latitude
            patient_lon: patient GPS longitude
            top_n: number of recommendations to return

        Returns:
            HospitalRouterResult with ranked recommendations.
        """
        start_time = time.time()

        if not self.hospitals:
            return HospitalRouterResult(
                reasoning="No hospital data loaded.",
                processing_time_sec=time.time() - start_time,
            )

        diagnosis_category = self._categorize_diagnosis(icd10_code, icd10_name)

        # Score all hospitals
        scored = []
        for hospital in self.hospitals:
            score, reasoning, distance, warnings = self._score_hospital(
                hospital, patient_lat, patient_lon, triage_level, diagnosis_category
            )
            transport_min = self._estimate_transport_min(distance)
            scored.append((score, hospital, reasoning, distance, transport_min, warnings))

        # Sort by score descending
        scored.sort(key=lambda x: x[0], reverse=True)

        # Build recommendations (skip fully blocked hospitals)
        recommendations = []
        for score, hospital, reasoning, distance, transport_min, warnings in scored:
            if len(recommendations) >= top_n:
                break
            if score <= 0:
                continue  # Skip blocked hospitals
            rec = HospitalRecommendation(
                name=hospital.get("name", "Unknown"),
                distance_km=round(distance, 1),
                estimated_transport_min=round(transport_min, 1),
                match_score=round(score, 1),
                reasoning=reasoning,
                specializations=hospital.get("specializations", []),
                status_warnings=warnings,
            )
            recommendations.append(rec)

        processing_time = time.time() - start_time

        primary = recommendations[0].name if recommendations else "N/A"
        overall_reasoning = (
            f"Diagnosis category: {diagnosis_category}. "
            f"Best match: {primary} "
            f"(score: {recommendations[0].match_score}/100, "
            f"distance: {recommendations[0].distance_km} km, "
            f"ETA: {recommendations[0].estimated_transport_min} min)"
            if recommendations
            else "No hospitals available."
        )

        return HospitalRouterResult(
            recommendations=recommendations,
            primary_hospital=primary,
            reasoning=overall_reasoning,
            processing_time_sec=round(processing_time, 4),
        )
