"""
SmartDispatch Orchestrator — Coordinates the agentic workflow pipeline.

Pipeline: TriageAgent -> FraudFilterAgent -> HospitalRouterAgent -> ResourceAgent

Each agent processes sequentially, passing results to the next agent.
The orchestrator handles errors, fallbacks, and produces a unified dispatch decision.
"""

import time
from dataclasses import dataclass, field
from typing import Optional

from .agents.triage_agent import TriageAgent, TriageResult
from .agents.fraud_filter import FraudFilterAgent, FraudResult
from .agents.hospital_router import HospitalRouterAgent, HospitalRouterResult
from .agents.resource_agent import ResourceAgent, ResourceResult


@dataclass
class AgentStep:
    """Record of a single agent's execution in the pipeline."""
    agent_name: str = ""
    status: str = "pending"        # pending, running, completed, error
    processing_time_sec: float = 0.0
    result: Optional[object] = None
    error: Optional[str] = None


@dataclass
class DispatchDecision:
    """Final unified dispatch decision from the SmartDispatch pipeline."""
    # Triage
    triage_level: str = ""
    triage_level_tr: str = ""
    icd10_code: str = ""
    icd10_name: str = ""
    clinical_reasoning: str = ""
    urgency_score: int = 0

    # Fraud check
    fraud_risk: str = "LOW"
    legitimacy_score: float = 100.0
    fraud_flags: list = field(default_factory=list)

    # Hospital routing
    recommended_hospital: str = ""
    hospital_distance_km: float = 0.0
    hospital_eta_min: float = 0.0
    hospital_alternatives: list = field(default_factory=list)

    # Resource assignment
    assigned_team: str = ""
    team_station: str = ""
    team_eta_min: float = 0.0
    team_capability: str = ""

    # Pipeline metadata
    total_time_sec: float = 0.0
    agent_steps: list = field(default_factory=list)
    success: bool = True
    summary: str = ""


class SmartDispatch:
    """
    Agentic workflow orchestrator for emergency dispatch.

    Coordinates 4 agents in sequence:
    1. TriageAgent (MedGemma) — classifies urgency and diagnosis
    2. FraudFilterAgent — checks call legitimacy
    3. HospitalRouterAgent — selects best hospital
    4. ResourceAgent — assigns ambulance team

    Usage:
        dispatch = SmartDispatch()
        dispatch.initialize(hospital_data, team_data)
        decision = dispatch.process(patient_data)
    """

    def __init__(
        self,
        model_id: str = "google/medgemma-4b-it",
        use_4bit: bool = True,
    ):
        self.triage_agent = TriageAgent(model_id=model_id, use_4bit=use_4bit)
        self.fraud_agent = FraudFilterAgent()
        self.hospital_agent = HospitalRouterAgent()
        self.resource_agent = ResourceAgent()
        self._initialized = False

    def initialize(
        self,
        hospital_data: list[dict],
        team_data: list[dict],
        caller_history: Optional[list[dict]] = None,
    ):
        """
        Initialize all agents with reference data.

        Args:
            hospital_data: hospital reference list for HospitalRouterAgent
            team_data: team/station reference list for ResourceAgent
            caller_history: optional caller history for FraudFilterAgent
        """
        # Load MedGemma model (heaviest operation)
        self.triage_agent.load_model()

        # Load reference data
        self.hospital_agent.load_hospitals(hospital_data)
        self.resource_agent.load_teams(team_data)

        if caller_history:
            self.fraud_agent.load_caller_history(caller_history)

        self._initialized = True

    def process(self, patient_data: dict) -> DispatchDecision:
        """
        Process an emergency call through the full agent pipeline.

        Args:
            patient_data: dict with keys:
                Patient info (for TriageAgent):
                - age, gender, complaint, blood_pressure, heart_rate,
                  spo2, glucose, temperature, respiration_rate,
                  consciousness, additional_info

                Location (for routing):
                - lat (float): patient latitude
                - lon (float): patient longitude
                - district (str): district name

                Call metadata (for FraudFilter):
                - call_hour (int): hour of call (0-23)
                - call_time (datetime, optional)
                - phone (str, optional)

        Returns:
            DispatchDecision with all fields populated.
        """
        if not self._initialized:
            raise RuntimeError("Call initialize() before process().")

        pipeline_start = time.time()
        steps = []
        decision = DispatchDecision()

        # ── STEP 1: TRIAGE (MedGemma) ──────────────────────────────
        step1 = AgentStep(agent_name="TriageAgent", status="running")
        try:
            triage_result = self.triage_agent.assess(patient_data)
            step1.result = triage_result
            step1.status = "completed"
            step1.processing_time_sec = triage_result.inference_time_sec

            from .config import TRIAGE_EN_TO_TR
            decision.triage_level = triage_result.triage_level
            decision.triage_level_tr = TRIAGE_EN_TO_TR.get(
                triage_result.triage_level, ""
            )
            decision.icd10_code = triage_result.icd10_code
            decision.icd10_name = triage_result.icd10_name
            decision.clinical_reasoning = triage_result.clinical_reasoning
            decision.urgency_score = triage_result.urgency_score

        except Exception as e:
            step1.status = "error"
            step1.error = str(e)
            # Fallback: default to RED triage — safest fallback on error
            decision.triage_level = "RED"
            decision.triage_level_tr = "Kırmızı"
            decision.urgency_score = 8

        steps.append(step1)

        # ── STEP 2: FRAUD FILTER ───────────────────────────────────
        step2 = AgentStep(agent_name="FraudFilterAgent", status="running")
        try:
            call_data = {
                "call_hour": patient_data.get("call_hour", 12),
                "call_time": patient_data.get("call_time"),
                "phone": patient_data.get("phone", ""),
                "complaint": patient_data.get("complaint", ""),
                "district": patient_data.get("district", ""),
            }
            fraud_result = self.fraud_agent.check(call_data)
            step2.result = fraud_result
            step2.status = "completed"
            step2.processing_time_sec = fraud_result.processing_time_sec

            decision.fraud_risk = fraud_result.risk_level
            decision.legitimacy_score = fraud_result.legitimacy_score
            decision.fraud_flags = fraud_result.flags

        except Exception as e:
            step2.status = "error"
            step2.error = str(e)
            decision.fraud_risk = "UNKNOWN"

        steps.append(step2)

        # ── STEP 3: HOSPITAL ROUTING ───────────────────────────────
        step3 = AgentStep(agent_name="HospitalRouterAgent", status="running")
        try:
            patient_lat = patient_data.get("lat", 0.0)
            patient_lon = patient_data.get("lon", 0.0)

            hospital_result = self.hospital_agent.route(
                triage_level=decision.triage_level,
                icd10_code=decision.icd10_code,
                icd10_name=decision.icd10_name,
                patient_lat=patient_lat,
                patient_lon=patient_lon,
            )
            step3.result = hospital_result
            step3.status = "completed"
            step3.processing_time_sec = hospital_result.processing_time_sec

            decision.recommended_hospital = hospital_result.primary_hospital
            if hospital_result.recommendations:
                primary = hospital_result.recommendations[0]
                decision.hospital_distance_km = primary.distance_km
                decision.hospital_eta_min = primary.estimated_transport_min
                decision.hospital_alternatives = [
                    r.name for r in hospital_result.recommendations[1:]
                ]

        except Exception as e:
            step3.status = "error"
            step3.error = str(e)

        steps.append(step3)

        # ── STEP 4: RESOURCE ASSIGNMENT ────────────────────────────
        step4 = AgentStep(agent_name="ResourceAgent", status="running")
        try:
            patient_lat = patient_data.get("lat", 0.0)
            patient_lon = patient_data.get("lon", 0.0)

            resource_result = self.resource_agent.assign(
                triage_level=decision.triage_level,
                patient_lat=patient_lat,
                patient_lon=patient_lon,
            )
            step4.result = resource_result
            step4.status = "completed"
            step4.processing_time_sec = resource_result.processing_time_sec

            decision.assigned_team = resource_result.primary_team
            if resource_result.recommendations:
                primary = resource_result.recommendations[0]
                decision.team_station = primary.station_name
                decision.team_eta_min = primary.eta_min
                decision.team_capability = primary.capability

        except Exception as e:
            step4.status = "error"
            step4.error = str(e)

        steps.append(step4)

        # ── FINALIZE ───────────────────────────────────────────────
        total_time = time.time() - pipeline_start
        decision.total_time_sec = round(total_time, 2)
        decision.agent_steps = steps
        decision.success = all(s.status == "completed" for s in steps)

        # Build summary
        decision.summary = (
            f"Triage: {decision.triage_level} ({decision.triage_level_tr}) | "
            f"Diagnosis: {decision.icd10_code} - {decision.icd10_name} | "
            f"Urgency: {decision.urgency_score}/10 | "
            f"Fraud Risk: {decision.fraud_risk} | "
            f"Hospital: {decision.recommended_hospital} "
            f"({decision.hospital_distance_km} km, {decision.hospital_eta_min} min) | "
            f"Team: {decision.assigned_team} "
            f"(ETA: {decision.team_eta_min} min, {decision.team_capability}) | "
            f"Total pipeline: {decision.total_time_sec}s"
        )

        return decision

    def process_without_model(self, patient_data: dict, triage_override: dict) -> DispatchDecision:
        """
        Process pipeline with a manual triage override (skips MedGemma).
        Useful for testing routing/resource agents without GPU.

        Args:
            patient_data: same as process()
            triage_override: dict with triage_level, icd10_code, icd10_name, urgency_score
        """
        pipeline_start = time.time()
        steps = []
        decision = DispatchDecision()

        # Use override instead of MedGemma
        from .config import TRIAGE_EN_TO_TR
        decision.triage_level = triage_override.get("triage_level", "YELLOW")
        decision.triage_level_tr = TRIAGE_EN_TO_TR.get(decision.triage_level, "")
        decision.icd10_code = triage_override.get("icd10_code", "")
        decision.icd10_name = triage_override.get("icd10_name", "")
        decision.urgency_score = triage_override.get("urgency_score", 5)
        decision.clinical_reasoning = triage_override.get("clinical_reasoning", "Manual override")

        step1 = AgentStep(
            agent_name="TriageAgent (override)",
            status="completed",
            processing_time_sec=0.0,
        )
        steps.append(step1)

        # Run remaining agents normally (steps 2-4 same as process())
        # Step 2: Fraud
        step2 = AgentStep(agent_name="FraudFilterAgent", status="running")
        try:
            call_data = {
                "call_hour": patient_data.get("call_hour", 12),
                "call_time": patient_data.get("call_time"),
                "phone": patient_data.get("phone", ""),
                "complaint": patient_data.get("complaint", ""),
                "district": patient_data.get("district", ""),
            }
            fraud_result = self.fraud_agent.check(call_data)
            step2.result = fraud_result
            step2.status = "completed"
            step2.processing_time_sec = fraud_result.processing_time_sec
            decision.fraud_risk = fraud_result.risk_level
            decision.legitimacy_score = fraud_result.legitimacy_score
            decision.fraud_flags = fraud_result.flags
        except Exception as e:
            step2.status = "error"
            step2.error = str(e)
        steps.append(step2)

        # Step 3: Hospital
        step3 = AgentStep(agent_name="HospitalRouterAgent", status="running")
        try:
            hospital_result = self.hospital_agent.route(
                triage_level=decision.triage_level,
                icd10_code=decision.icd10_code,
                icd10_name=decision.icd10_name,
                patient_lat=patient_data.get("lat", 0.0),
                patient_lon=patient_data.get("lon", 0.0),
            )
            step3.result = hospital_result
            step3.status = "completed"
            step3.processing_time_sec = hospital_result.processing_time_sec
            decision.recommended_hospital = hospital_result.primary_hospital
            if hospital_result.recommendations:
                primary = hospital_result.recommendations[0]
                decision.hospital_distance_km = primary.distance_km
                decision.hospital_eta_min = primary.estimated_transport_min
                decision.hospital_alternatives = [
                    r.name for r in hospital_result.recommendations[1:]
                ]
        except Exception as e:
            step3.status = "error"
            step3.error = str(e)
        steps.append(step3)

        # Step 4: Resource
        step4 = AgentStep(agent_name="ResourceAgent", status="running")
        try:
            resource_result = self.resource_agent.assign(
                triage_level=decision.triage_level,
                patient_lat=patient_data.get("lat", 0.0),
                patient_lon=patient_data.get("lon", 0.0),
            )
            step4.result = resource_result
            step4.status = "completed"
            step4.processing_time_sec = resource_result.processing_time_sec
            decision.assigned_team = resource_result.primary_team
            if resource_result.recommendations:
                primary = resource_result.recommendations[0]
                decision.team_station = primary.station_name
                decision.team_eta_min = primary.eta_min
                decision.team_capability = primary.capability
        except Exception as e:
            step4.status = "error"
            step4.error = str(e)
        steps.append(step4)

        total_time = time.time() - pipeline_start
        decision.total_time_sec = round(total_time, 2)
        decision.agent_steps = steps
        decision.success = all(s.status == "completed" for s in steps)
        decision.summary = (
            f"Triage: {decision.triage_level} ({decision.triage_level_tr}) | "
            f"Diagnosis: {decision.icd10_code} - {decision.icd10_name} | "
            f"Hospital: {decision.recommended_hospital} | "
            f"Team: {decision.assigned_team} (ETA: {decision.team_eta_min} min)"
        )

        return decision
