"""
FastAPI Backend
AI-Powered Emergency Dispatch Copilot for 112 EMS

Run: uvicorn app.fastapi_app:app --reload --port 8000
"""

import json
import math
import os
import random
import re
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Fix Windows console encoding for Turkish characters
if sys.stdout and hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.fraud_filter import FraudFilterAgent
from src.agents.hospital_router import HospitalRouterAgent
from src.agents.hospital_status import HospitalStatusProvider
from src.agents.resource_agent import ResourceAgent
from src.config import DISTRICT_REGIONS, TRIAGE_SYSTEM_PROMPT, TRIAGE_USER_TEMPLATE
from src.data_utils import normalize_bp
from app.simulation_data import (
    SIMULATION_SCENARIOS,
    SIMULATION_PRECOMPUTED_TRIAGE,
    generate_earthquake_simulation,
)

# ---------------------------------------------------------------------------
# District coordinates (center points for GPS lookup)
# ---------------------------------------------------------------------------
def _transliterate_turkish(text: str) -> str:
    """Convert Turkish special characters to ASCII equivalents."""
    tr_map = str.maketrans(
        "çğıöşüÇĞİÖŞÜ",
        "cgiosuCGIOSU",
    )
    return text.translate(tr_map)


# District coordinates — keys are ASCII (transliterated from Turkish)
DISTRICT_COORDS = {
    "ADALAR": (40.8762, 29.0900), "ARNAVUTKOY": (41.1847, 28.7394),
    "ATASEHIR": (40.9923, 29.1244), "AVCILAR": (40.9796, 28.7216),
    "BAGCILAR": (41.0370, 28.8570), "BAHCELIEVLER": (41.0000, 28.8600),
    "BAKIRKOY": (40.9800, 28.8700), "BASAKSEHIR": (41.0940, 28.8070),
    "BAYRAMPASA": (41.0400, 28.9100), "BESIKTAS": (41.0500, 29.0100),
    "BEYKOZ": (41.1700, 29.1000), "BEYLIKDUZU": (41.0028, 28.6428),
    "BEYOGLU": (41.0400, 28.9800),
    "BUYUKCEKMECE": (41.0200, 28.5800), "CATALCA": (41.1400, 28.4600),
    "CEKMEKOY": (41.0400, 29.1800), "ESENLER": (41.0500, 28.8800),
    "ESENYURT": (41.0300, 28.6700), "EYUPSULTAN": (41.0800, 28.9300),
    "FATIH": (41.0100, 28.9500), "GAZIOSMANPASA": (41.0700, 28.9100),
    "GUNGOREN": (41.0200, 28.8800), "KADIKOY": (40.9900, 29.0300),
    "KAGITHANE": (41.0800, 28.9700), "KARTAL": (40.8900, 29.1900),
    "KUCUKCEKMECE": (41.0000, 28.7800), "MALTEPE": (40.9400, 29.1500),
    "PENDIK": (40.8800, 29.2500), "SANCAKTEPE": (41.0000, 29.2300),
    "SARIYER": (41.1600, 29.0500), "SILIVRI": (41.0700, 28.2500),
    "SULTANBEYLI": (40.9600, 29.2700), "SULTANGAZI": (41.1100, 28.8700),
    "SILE": (41.1800, 29.6100), "SISLI": (41.0600, 28.9900),
    "TUZLA": (40.8200, 29.3000), "UMRANIYE": (41.0200, 29.1200),
    "USKUDAR": (41.0200, 29.0200), "ZEYTINBURNU": (41.0000, 28.9000),
}

# ---------------------------------------------------------------------------
# LLM Inference — DR7AI MedGemma 27B IT (via .env) with Ollama/LM Studio fallback
# ---------------------------------------------------------------------------
from dotenv import load_dotenv
load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

_INFERENCE_MODE = os.getenv("INFERENCE_MODE", "ollama")
_DR7AI_API_KEY = os.getenv("DR7AI_API_KEY", "")
_DR7AI_MODEL = os.getenv("DR7AI_MODEL", "medgemma-27b-it")
_DR7AI_BASE_URL = "https://dr7.ai/api/v1"
_OLLAMA_BASE_URL = os.getenv("LMSTUDIO_BASE_URL", "http://localhost:11434/v1")
_OLLAMA_MODEL = "alibayram/medgemma"

if _INFERENCE_MODE == "dr7ai" and _DR7AI_API_KEY:
    MEDGEMMA_MODEL = _DR7AI_MODEL
    _LLM_BASE_URL = _DR7AI_BASE_URL + "/medical"
    _LLM_API_KEY = _DR7AI_API_KEY
    print(f"[LLM] Using DR7AI MedGemma: model={MEDGEMMA_MODEL}")
else:
    MEDGEMMA_MODEL = _OLLAMA_MODEL
    _LLM_BASE_URL = _OLLAMA_BASE_URL
    _LLM_API_KEY = "ollama"
    print(f"[LLM] Using local Ollama: model={MEDGEMMA_MODEL}")

_llm_client = None

def _get_llm_client():
    global _llm_client
    if _llm_client is None:
        from openai import OpenAI
        _llm_client = OpenAI(
            api_key=_LLM_API_KEY,
            base_url=_LLM_BASE_URL,
        )
    return _llm_client


def _llm_triage(patient: "PatientInput") -> dict:
    """Call Gemma 3 27B IT via DeepInfra for AI-powered triage."""
    client = _get_llm_client()

    user_msg = TRIAGE_USER_TEMPLATE.format(
        age=patient.age,
        gender="Male" if "Male" in patient.gender else "Female",
        complaint=patient.complaint,
        bp=normalize_bp(str(patient.bp)),
        hr=patient.hr,
        spo2=patient.spo2,
        glucose=patient.glucose,
        temp=patient.temp,
        rr=patient.rr,
        consciousness=patient.consciousness,
        additional=patient.additional or "None",
    )

    resp = client.chat.completions.create(
        model=MEDGEMMA_MODEL,
        messages=[
            {"role": "user", "content": TRIAGE_SYSTEM_PROMPT + "\n\n" + user_msg},
        ],
        max_tokens=512,
        temperature=0.3,
    )

    raw = resp.choices[0].message.content.strip()

    # Extract JSON from possible markdown code fences
    if "```" in raw:
        import re
        match = re.search(r"```(?:json)?\s*\n?(.*?)```", raw, re.DOTALL)
        if match:
            raw = match.group(1).strip()

    import json as _json
    result = _json.loads(raw)

    # Ensure urgency_score is int
    result["urgency_score"] = int(result.get("urgency_score", 5))

    # Validate triage_level — default to RED (safest fallback)
    if result.get("triage_level") not in ("RED", "YELLOW", "GREEN", "BLACK"):
        result["triage_level"] = "RED"

    return result


# ---------------------------------------------------------------------------
# Pre-computed triage results for preset scenarios
# ---------------------------------------------------------------------------
PRECOMPUTED_TRIAGE = {
    "cardiac_arrest": {
        "triage_level": "RED",
        "urgency_score": 10,
        "icd10_code": "I46.9",
        "icd10_name": "Cardiac arrest, unspecified",
        "clinical_reasoning": (
            "Patient unresponsive. No SpO2 detected — possible cardiac/respiratory arrest. "
            "No pulse detected. Cardiac arrest reported. Elderly patient (81y) — higher risk."
        ),
        "recommended_action": "Immediate ALS dispatch, begin resuscitation protocol",
    },
    "chest_pain": {
        "triage_level": "RED",
        "urgency_score": 8,
        "icd10_code": "I21.9",
        "icd10_name": "Acute myocardial infarction, unspecified",
        "clinical_reasoning": (
            "Critical SpO2: 89%. Severe tachycardia: 110 bpm. "
            "Cardiac symptoms — possible acute MI. Hypotension: 90/60 mmHg."
        ),
        "recommended_action": "Dispatch ALS team, prepare for cardiac workup",
    },
    "minor_injury": {
        "triage_level": "GREEN",
        "urgency_score": 2,
        "icd10_code": "S93.4",
        "icd10_name": "Ankle sprain",
        "clinical_reasoning": "Stable vitals, no critical findings. Minor musculoskeletal injury.",
        "recommended_action": "Standard response, non-urgent transport",
    },
    "svt": {
        "triage_level": "YELLOW",
        "urgency_score": 6,
        "icd10_code": "I47.1",
        "icd10_name": "Supraventricular tachycardia",
        "clinical_reasoning": (
            "Severe tachycardia: 185 bpm. Abnormal heart rate requiring prompt attention. "
            "Patient alert and hemodynamically stable but symptomatic."
        ),
        "recommended_action": "Dispatch BLS team, monitor en route",
    },
}

# ---------------------------------------------------------------------------
# Preset scenarios
# ---------------------------------------------------------------------------
PRESETS = {
    "cardiac_arrest": {
        "id": "cardiac_arrest",
        "title": "Cardiac Arrest",
        "subtitle": "81y Male — Fatih",
        "triage_preview": "RED",
        "age": 81, "gender": "Male",
        "complaint": "Cardiac arrest. No pulse, no breathing. Found unresponsive.",
        "district": "FATIH",
        "bp": "0/0", "hr": 0, "spo2": 0, "glucose": 0, "temp": 36.0, "rr": 0,
        "consciousness": "Unresponsive",
        "additional": "CPR initiated by bystander",
    },
    "chest_pain": {
        "id": "chest_pain",
        "title": "Chest Pain",
        "subtitle": "65y Male — Kadikoy",
        "triage_preview": "RED",
        "age": 65, "gender": "Male",
        "complaint": "Severe chest pain radiating to left arm, onset 30 minutes ago. Diaphoretic.",
        "district": "KADIKOY",
        "bp": "90/60", "hr": 110, "spo2": 89, "glucose": 210, "temp": 36.5, "rr": 28,
        "consciousness": "Alert",
        "additional": "History of hypertension and diabetes",
    },
    "minor_injury": {
        "id": "minor_injury",
        "title": "Minor Injury",
        "subtitle": "28y Female — Besiktas",
        "triage_preview": "GREEN",
        "age": 28, "gender": "Female",
        "complaint": "Twisted ankle while walking. Mild swelling, can bear some weight.",
        "district": "BESIKTAS",
        "bp": "120/80", "hr": 78, "spo2": 99, "glucose": 95, "temp": 36.6, "rr": 16,
        "consciousness": "Alert",
        "additional": "No other complaints",
    },
    "svt": {
        "id": "svt",
        "title": "SVT Episode",
        "subtitle": "23y Male — Sisli",
        "triage_preview": "YELLOW",
        "age": 23, "gender": "Male",
        "complaint": "Supraventricular tachycardia. Palpitations, dizziness.",
        "district": "SISLI",
        "bp": "150/100", "hr": 185, "spo2": 97, "glucose": 110, "temp": 36.7, "rr": 20,
        "consciousness": "Alert",
        "additional": "",
    },
}

# ---------------------------------------------------------------------------
# Rule-based triage fallback (for custom inputs)
# ---------------------------------------------------------------------------
def _demo_triage(patient_data: dict) -> dict:
    """Enhanced rule-based triage for demo mode."""
    urgency = 5
    reasons = []

    spo2_val = patient_data.get("spo2", 98)
    hr_val = patient_data.get("heart_rate", 80)
    rr_val = patient_data.get("respiration_rate", 16)
    comp = patient_data.get("complaint", "").lower()
    age_val = patient_data.get("age", 30)
    conscious = patient_data.get("consciousness", "Alert")

    if conscious == "Unresponsive":
        urgency += 4
        reasons.append("Patient unresponsive")
    elif conscious == "Pain Response":
        urgency += 2
        reasons.append("Reduced consciousness — pain response only")

    if spo2_val == 0:
        urgency += 4
        reasons.append("No SpO2 detected — possible cardiac/respiratory arrest")
    elif spo2_val < 90:
        urgency += 3
        reasons.append(f"Critical SpO2: {spo2_val}%")
    elif spo2_val < 94:
        urgency += 1
        reasons.append(f"Low SpO2: {spo2_val}%")

    if hr_val == 0:
        urgency += 4
        reasons.append("No pulse detected")
    elif hr_val > 150:
        urgency += 3
        reasons.append(f"Severe tachycardia: {hr_val} bpm")
    elif hr_val > 120 or hr_val < 50:
        urgency += 2
        reasons.append(f"Abnormal heart rate: {hr_val} bpm")

    if any(w in comp for w in ["arrest", "cardiac arrest", "no pulse"]):
        urgency += 3
        reasons.append("Cardiac arrest reported")
    elif any(w in comp for w in ["chest pain", "mi ", "infarction", "heart attack"]):
        urgency += 2
        reasons.append("Cardiac symptoms — possible acute MI")
    if any(w in comp for w in ["stroke", "paralysis", "hemiplegia", "facial droop"]):
        urgency += 2
        reasons.append("Neurological emergency — possible stroke")
    if any(w in comp for w in ["breathing", "dyspnea", "shortness of breath", "respiratory"]):
        urgency += 1
        reasons.append("Respiratory distress")

    if age_val > 75:
        urgency += 1
        reasons.append(f"Elderly patient ({age_val}y) — higher risk")
    elif age_val < 5:
        urgency += 1
        reasons.append(f"Pediatric patient ({age_val}y)")

    bp_str = normalize_bp(patient_data.get("blood_pressure", "120/80"))
    try:
        systolic = int(bp_str.split("/")[0])
        if systolic < 80 and systolic > 0:
            urgency += 2
            reasons.append(f"Hypotension: {bp_str} mmHg")
        elif systolic > 200:
            urgency += 1
            reasons.append(f"Severe hypertension: {bp_str} mmHg")
    except (ValueError, IndexError):
        pass

    urgency = max(1, min(10, urgency))

    if urgency >= 9:
        triage, icd10, icd10_name = "RED", "R99.0", "Cardiac arrest / Critical emergency"
    elif urgency >= 7:
        triage, icd10, icd10_name = "RED", "I21.9", "Acute myocardial infarction, unspecified"
    elif urgency >= 5:
        triage, icd10, icd10_name = "YELLOW", "R07.9", "Chest pain, unspecified"
    elif urgency >= 3:
        triage, icd10, icd10_name = "GREEN", "S93.4", "Ankle sprain"
    else:
        triage, icd10, icd10_name = "GREEN", "R00.0", "Tachycardia, unspecified"

    reasoning = ". ".join(reasons) if reasons else "Stable vitals, no critical findings."

    return {
        "triage_level": triage,
        "icd10_code": icd10,
        "icd10_name": icd10_name,
        "urgency_score": urgency,
        "clinical_reasoning": reasoning,
        "recommended_action": (
            "Immediate ALS dispatch, begin resuscitation protocol" if triage == "RED" and urgency >= 9
            else "Dispatch ALS team, prepare for cardiac workup" if triage == "RED"
            else "Dispatch BLS team, monitor en route" if triage == "YELLOW"
            else "Standard response, non-urgent transport"
        ),
    }


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------
class PatientInput(BaseModel):
    preset_id: Optional[str] = None
    age: int = 65
    gender: str = "Male"
    complaint: str = ""
    district: str = "FATIH"
    bp: str = "120/80"
    hr: int = 80
    spo2: int = 98
    glucose: int = 100
    temp: float = 36.6
    rr: int = 16
    consciousness: str = "Alert"
    additional: str = ""


class TriageOutput(BaseModel):
    triage_level: str
    urgency_score: int
    icd10_code: str
    icd10_name: str
    clinical_reasoning: str
    recommended_action: str
    model: str = "rule-based"


class FraudOutput(BaseModel):
    legitimacy_score: float
    risk_level: str
    is_flagged: bool
    flags: list[str]
    reasoning: str


class HospitalRec(BaseModel):
    name: str
    distance_km: float
    eta_min: float
    match_score: float
    reasoning: str
    status_warnings: list[str] = Field(default_factory=list)


class HospitalOutput(BaseModel):
    primary_hospital: str
    reasoning: str
    recommendations: list[HospitalRec]


class TeamRec(BaseModel):
    team_id: str
    station_name: str
    distance_km: float
    eta_min: float
    match_score: float
    workload_score: float
    capability: str
    reasoning: str


class ResourceOutput(BaseModel):
    primary_team: str
    primary_eta_min: float
    reasoning: str
    recommendations: list[TeamRec]


class DispatchResponse(BaseModel):
    triage: TriageOutput
    fraud: FraudOutput
    hospital: HospitalOutput
    resource: ResourceOutput
    pipeline_time_sec: float


# ---------------------------------------------------------------------------
# Phase 1 / Phase 2 models
# ---------------------------------------------------------------------------
class FieldVitals(BaseModel):
    bp: str = "120/80"
    hr: int = 80
    spo2: int = 98
    glucose: int = 100
    temp: float = 36.6
    rr: int = 16
    consciousness: str = "Alert"
    pupils: str = ""
    skin: str = ""
    notes: str = ""


class TriageOverride(BaseModel):
    new_level: str
    reason: str


class Phase1Response(BaseModel):
    case_id: str
    triage: TriageOutput
    fraud: FraudOutput
    resource: ResourceOutput
    pipeline_time_sec: float


class Phase2Input(BaseModel):
    case_id: str
    field_vitals: FieldVitals
    triage_override: Optional[TriageOverride] = None


class Phase2Response(BaseModel):
    case_id: str
    effective_triage_level: str
    hospital: HospitalOutput
    pipeline_time_sec: float


# In-memory case store: case_id -> dict with phase1 data, status, etc.
active_cases: dict[str, dict] = {}

# ---------------------------------------------------------------------------
# Disaster Mode — State & Data Structures
# ---------------------------------------------------------------------------
disaster_state: dict = {
    "active": False,
    "disaster_type": None,
    "activated_at": None,
    "collection_points": [],
    "zone_distribution": {"A": 0, "B": 0, "C": 0, "flex": 0},
}

# Priority-sorted queue: list of queue entries
disaster_queue: list[dict] = []

# Resource pool: team_id -> status dict
disaster_resource_pool: dict[str, dict] = {}

# Individual disaster reports for audit trail
disaster_reports: dict[str, dict] = {}

# Batch dispatch state — accumulate cases, fire when count OR timer threshold met
disaster_batch_state: dict = {
    "batch_size": 10,               # dispatch when N cases accumulate
    "batch_interval_sec": 30.0,     # OR when T seconds pass since first pending case
    "pending_count": 0,             # cases added since last batch fire
    "first_pending_at": None,       # ISO timestamp of first case in current batch window
    "timer_thread": None,           # threading.Timer reference
    "timer_lock": threading.Lock(), # protects all batch state mutations
    "batch_log": [],                # list of batch cycle records (last 100)
    "total_batches_fired": 0,
}

# Team status tracking and on-duty timers
team_status_tracker: dict[str, dict] = {}   # team_id -> runtime status
team_duty_timers: dict[str, threading.Timer] = {}  # team_id -> Timer ref
team_tracker_lock = threading.Lock()

dispatch_config: dict = {
    "distance_weight": 1.0,      # multiplier for distance scoring (both modes)
    "time_multiplier": 60,       # 60x: 1 sim minute = 1 real second
    "duty_min_minutes": 30,      # min on-duty (simulated)
    "duty_max_minutes": 120,     # max on-duty (simulated)
}


# ---------------------------------------------------------------------------
# App state (populated at startup)
# ---------------------------------------------------------------------------
class AppState:
    fraud_agent: FraudFilterAgent
    hospital_agent: HospitalRouterAgent
    resource_agent: ResourceAgent
    status_provider: HospitalStatusProvider
    hospitals_count: int = 0
    teams_count: int = 0
    asr_pipeline: object = None
    neighbourhoods: dict[str, list] = {}  # district -> [{name, lat, lon}, ...]


state = AppState()


# ---------------------------------------------------------------------------
# Lifespan — load data + init agents
# ---------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    hospitals, teams = [], []
    hosp_path = PROJECT_ROOT / "data" / "hospitals.json"
    team_path = PROJECT_ROOT / "data" / "teams.json"
    status_path = PROJECT_ROOT / "data" / "hospital_status_snapshot.json"

    if hosp_path.exists():
        with open(hosp_path, "r", encoding="utf-8") as f:
            hospitals = json.load(f)
    if team_path.exists():
        with open(team_path, "r", encoding="utf-8") as f:
            teams = json.load(f)

    state.fraud_agent = FraudFilterAgent()
    state.hospital_agent = HospitalRouterAgent()
    state.resource_agent = ResourceAgent()
    state.status_provider = HospitalStatusProvider()

    if hospitals:
        state.hospital_agent.load_hospitals(hospitals)
    if teams:
        state.resource_agent.load_teams(teams)
        # Initialize team status tracker — all teams start as available
        for t in teams:
            team_status_tracker[t["team_id"]] = {
                "status": "available",
                "assigned_case": None,
                "dispatched_at": None,
                "mode": None,
                "timer_expires_at": None,
                "timer_duration_sim_min": None,
            }
    if status_path.exists():
        state.status_provider.load_snapshot(status_path)
        state.hospital_agent.load_status_provider(state.status_provider)

    state.hospitals_count = len(hospitals)
    state.teams_count = len(teams)

    # Load neighbourhood data — transliterate Turkish chars to ASCII
    neigh_path = PROJECT_ROOT / "data" / "neighbourhoods.json"
    if neigh_path.exists():
        with open(neigh_path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        for district_key, neighs in raw.items():
            ascii_key = _transliterate_turkish(district_key)
            state.neighbourhoods[ascii_key] = [
                {"name": _transliterate_turkish(n["name"]), "lat": n["lat"], "lon": n["lon"]}
                for n in neighs
            ]

    print(f"[TriageGemma] Loaded {len(hospitals)} hospitals, {len(teams)} teams, {sum(len(v) for v in state.neighbourhoods.values())} neighbourhoods")
    if state.status_provider.is_loaded:
        print(f"[TriageGemma] Portal112 status: {state.status_provider.notification_count} notifications")

    # Load MedASR pipeline
    try:
        import torch
        from transformers import pipeline as hf_pipeline

        state.asr_pipeline = hf_pipeline(
            "automatic-speech-recognition",
            model="google/medasr",
            device="cpu",
            dtype=torch.float32,
        )
        print("[TriageGemma] MedASR loaded (CPU)")
    except Exception as e:
        print(f"[TriageGemma] MedASR load failed (voice input disabled): {e}")
        state.asr_pipeline = None

    yield


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(title="TriageGemma API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "hospitals": state.hospitals_count,
        "teams": state.teams_count,
    }


@app.get("/api/presets")
def get_presets():
    return list(PRESETS.values())


@app.get("/api/districts")
def get_districts():
    all_districts = sorted(
        d for districts in DISTRICT_REGIONS.values() for d in districts
    )
    return all_districts


@app.get("/api/status")
def get_status():
    if not state.status_provider.is_loaded:
        return {"loaded": False}
    summary = state.status_provider.summary
    blocked = state.status_provider.get_all_blocked_hospitals()
    return {
        "loaded": True,
        "notifications": summary["notifications"],
        "blue_code_transfers": summary["blue_code_transfers"],
        "hospitals_with_constraints": summary["hospitals_with_constraints"],
        "blocked_hospitals": blocked,
        "by_type": summary["by_type"],
    }


# ---------------------------------------------------------------------------
# Reverse geocoding — GPS → District + Neighbourhood
# ---------------------------------------------------------------------------
def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine distance in km."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = math.sin(dlat / 2) ** 2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def _reverse_geocode(lat: float, lon: float) -> dict:
    """Find nearest district + neighbourhood from GPS coordinates."""
    # Find nearest district
    best_dist = float("inf")
    best_district = "FATIH"
    for district, (dlat, dlon) in DISTRICT_COORDS.items():
        d = _haversine_km(lat, lon, dlat, dlon)
        if d < best_dist:
            best_dist = d
            best_district = district

    # Find nearest neighbourhood within that district
    best_neigh = ""
    best_neigh_dist = float("inf")
    for neigh in state.neighbourhoods.get(best_district, []):
        d = _haversine_km(lat, lon, neigh["lat"], neigh["lon"])
        if d < best_neigh_dist:
            best_neigh_dist = d
            best_neigh = neigh["name"]

    return {
        "district": _transliterate_turkish(best_district),
        "neighbourhood": _transliterate_turkish(best_neigh),
        "distance_km": round(best_dist, 2),
    }


@app.post("/api/geo/reverse")
def reverse_geocode(body: dict):
    """Reverse geocode GPS coordinates to district + neighbourhood."""
    lat = body.get("lat")
    lon = body.get("lon")
    if lat is None or lon is None:
        raise HTTPException(status_code=400, detail="lat and lon required")
    result = _reverse_geocode(float(lat), float(lon))
    return result


def _resolve_district_coords(district: str) -> tuple:
    """Look up district GPS coordinates, transliterating Turkish chars first."""
    ascii_name = _transliterate_turkish(district).upper()
    return DISTRICT_COORDS.get(ascii_name, (41.0082, 28.9784))


@app.post("/api/dispatch", response_model=DispatchResponse)
def dispatch(patient: PatientInput):
    pipeline_start = time.time()

    # Resolve GPS from district
    coords = _resolve_district_coords(patient.district)
    patient_lat, patient_lon = coords

    # --- Triage ---
    triage_model = "precomputed"
    if patient.preset_id and patient.preset_id in PRECOMPUTED_TRIAGE:
        triage_result = PRECOMPUTED_TRIAGE[patient.preset_id]
    else:
        # Try LLM triage first, fall back to rule-based
        try:
            triage_result = _llm_triage(patient)
            triage_model = MEDGEMMA_MODEL
        except Exception as e:
            print(f"[TriageGemma] LLM triage failed, using rule-based fallback: {e}")
            triage_model = "rule-based"
            patient_data = {
                "age": patient.age,
                "gender": "Male" if "Male" in patient.gender else "Female",
                "complaint": patient.complaint,
                "blood_pressure": normalize_bp(str(patient.bp)),
                "heart_rate": patient.hr,
                "spo2": patient.spo2,
                "glucose": patient.glucose,
                "temperature": patient.temp,
                "respiration_rate": patient.rr,
                "consciousness": patient.consciousness,
            }
            triage_result = _demo_triage(patient_data)

    triage_out = TriageOutput(**triage_result, model=triage_model)

    # --- Fraud Filter ---
    call_data = {
        "call_hour": 14,
        "complaint": patient.complaint,
        "district": patient.district,
    }
    fraud_raw = state.fraud_agent.check(call_data)
    fraud_out = FraudOutput(
        legitimacy_score=fraud_raw.legitimacy_score,
        risk_level=fraud_raw.risk_level,
        is_flagged=fraud_raw.is_flagged,
        flags=fraud_raw.flags,
        reasoning=fraud_raw.reasoning,
    )

    # --- Hospital Router ---
    hosp_raw = state.hospital_agent.route(
        triage_level=triage_result["triage_level"],
        icd10_code=triage_result["icd10_code"],
        icd10_name=triage_result["icd10_name"],
        patient_lat=patient_lat,
        patient_lon=patient_lon,
    )
    hosp_recs = [
        HospitalRec(
            name=r.name,
            distance_km=r.distance_km,
            eta_min=r.estimated_transport_min,
            match_score=r.match_score,
            reasoning=r.reasoning,
            status_warnings=r.status_warnings,
        )
        for r in hosp_raw.recommendations
    ]
    hospital_out = HospitalOutput(
        primary_hospital=hosp_raw.primary_hospital,
        reasoning=hosp_raw.reasoning,
        recommendations=hosp_recs,
    )

    # --- Resource Agent ---
    res_raw = state.resource_agent.assign(
        triage_level=triage_result["triage_level"],
        patient_lat=patient_lat,
        patient_lon=patient_lon,
        distance_weight=dispatch_config["distance_weight"],
    )
    team_recs = [
        TeamRec(
            team_id=r.team_id,
            station_name=r.station_name,
            distance_km=r.distance_km,
            eta_min=r.eta_min,
            match_score=r.match_score,
            workload_score=r.workload_score,
            capability=r.capability,
            reasoning=r.reasoning,
        )
        for r in res_raw.recommendations
    ]
    resource_out = ResourceOutput(
        primary_team=res_raw.primary_team,
        primary_eta_min=res_raw.primary_eta_min,
        reasoning=res_raw.reasoning,
        recommendations=team_recs,
    )

    # Mark team dispatched with on-duty timer
    if res_raw.primary_team and res_raw.primary_team != "N/A":
        case_ref = f"dispatch-{int(time.time())}"
        _mark_team_dispatched(res_raw.primary_team, case_ref, mode="normal")

    pipeline_time = time.time() - pipeline_start

    return DispatchResponse(
        triage=triage_out,
        fraud=fraud_out,
        hospital=hospital_out,
        resource=resource_out,
        pipeline_time_sec=round(pipeline_time, 3),
    )


# ---------------------------------------------------------------------------
# Phase 1 Pipeline — Triage + Fraud + Resource (no Hospital)
# ---------------------------------------------------------------------------
def _generate_case_id() -> str:
    """Generate a case ID like TG-YYMMDD-XXXXXX."""
    date_part = datetime.now().strftime("%y%m%d")
    hex_part = uuid.uuid4().hex[:6].upper()
    return f"TG-{date_part}-{hex_part}"


def _run_phase1(patient: PatientInput, call_session_id: Optional[str] = None,
                skip_duplicate_check: bool = False) -> Phase1Response:
    """Run Phase 1 pipeline: Triage + Fraud + Resource Agent (no Hospital Router)."""
    pipeline_start = time.time()

    # Resolve GPS from district
    coords = _resolve_district_coords(patient.district)
    patient_lat, patient_lon = coords

    # --- Triage ---
    triage_model = "precomputed"
    if patient.preset_id and patient.preset_id in PRECOMPUTED_TRIAGE:
        triage_result = PRECOMPUTED_TRIAGE[patient.preset_id]
    else:
        try:
            triage_result = _llm_triage(patient)
            triage_model = MEDGEMMA_MODEL
        except Exception as e:
            print(f"[TriageGemma] LLM triage failed, using rule-based fallback: {e}")
            triage_model = "rule-based"
            patient_data = {
                "age": patient.age,
                "gender": "Male" if "Male" in patient.gender else "Female",
                "complaint": patient.complaint,
                "blood_pressure": normalize_bp(str(patient.bp)),
                "heart_rate": patient.hr,
                "spo2": patient.spo2,
                "glucose": patient.glucose,
                "temperature": patient.temp,
                "respiration_rate": patient.rr,
                "consciousness": patient.consciousness,
            }
            triage_result = _demo_triage(patient_data)

    triage_out = TriageOutput(**triage_result, model=triage_model)

    # --- Fraud Filter ---
    call_data = {
        "call_hour": datetime.now().hour,
        "complaint": patient.complaint,
        "district": patient.district,
    }
    fraud_raw = state.fraud_agent.check(call_data)
    fraud_out = FraudOutput(
        legitimacy_score=fraud_raw.legitimacy_score,
        risk_level=fraud_raw.risk_level,
        is_flagged=fraud_raw.is_flagged,
        flags=fraud_raw.flags,
        reasoning=fraud_raw.reasoning,
    )

    # --- Duplicate Incident Detection (normal mode only) ---
    is_disaster = False
    if call_session_id and call_session_id in call_sessions:
        is_disaster = call_sessions[call_session_id].get("is_disaster", False)

    if not skip_duplicate_check and not is_disaster and patient_lat and patient_lon:
        dup = _find_duplicate_incident(patient_lat, patient_lon, patient.complaint)
        if dup:
            pipeline_time = time.time() - pipeline_start
            case_id = _generate_case_id()
            resource_out = ResourceOutput(
                primary_team="PENDING",
                primary_eta_min=0,
                reasoning="Pending duplicate review — no ambulance dispatched yet.",
                recommendations=[],
            )
            active_cases[case_id] = {
                "case_id": case_id,
                "status": "pending_duplicate_review",
                "created": datetime.now().isoformat(),
                "patient": patient.model_dump(),
                "patient_lat": patient_lat,
                "patient_lon": patient_lon,
                "triage": triage_out.model_dump(),
                "fraud": fraud_out.model_dump(),
                "resource": resource_out.model_dump(),
                "call_session_id": call_session_id,
                "phase2": None,
                "duplicate_suspected": True,
                "duplicate_match": dup,
            }
            return Phase1Response(
                case_id=case_id,
                triage=triage_out,
                fraud=fraud_out,
                resource=resource_out,
                pipeline_time_sec=round(pipeline_time, 3),
            )

    # --- Consultant Gate: GREEN triage or fraud-flagged → defer dispatch ---
    if triage_out.triage_level == "GREEN" or fraud_out.is_flagged:
        pipeline_time = time.time() - pipeline_start
        case_id = _generate_case_id()
        resource_out = ResourceOutput(
            primary_team="PENDING_CONSULTANT",
            primary_eta_min=0,
            reasoning="Awaiting consultant approval — no ambulance dispatched yet.",
            recommendations=[],
        )
        active_cases[case_id] = {
            "case_id": case_id,
            "status": "redirected_to_consultant",
            "created": datetime.now().isoformat(),
            "patient": patient.model_dump(),
            "patient_lat": patient_lat,
            "patient_lon": patient_lon,
            "triage": triage_out.model_dump(),
            "fraud": fraud_out.model_dump(),
            "resource": resource_out.model_dump(),
            "call_session_id": call_session_id,
            "phase2": None,
            "consultant_gate": True,
        }
        return Phase1Response(
            case_id=case_id,
            triage=triage_out,
            fraud=fraud_out,
            resource=resource_out,
            pipeline_time_sec=round(pipeline_time, 3),
        )

    # --- Resource Agent ---
    res_raw = state.resource_agent.assign(
        triage_level=triage_result["triage_level"],
        patient_lat=patient_lat,
        patient_lon=patient_lon,
        distance_weight=dispatch_config["distance_weight"],
    )
    team_recs = [
        TeamRec(
            team_id=r.team_id,
            station_name=r.station_name,
            distance_km=r.distance_km,
            eta_min=r.eta_min,
            match_score=r.match_score,
            workload_score=r.workload_score,
            capability=r.capability,
            reasoning=r.reasoning,
        )
        for r in res_raw.recommendations
    ]
    resource_out = ResourceOutput(
        primary_team=res_raw.primary_team,
        primary_eta_min=res_raw.primary_eta_min,
        reasoning=res_raw.reasoning,
        recommendations=team_recs,
    )

    pipeline_time = time.time() - pipeline_start

    # Create case record
    case_id = _generate_case_id()
    active_cases[case_id] = {
        "case_id": case_id,
        "status": "dispatched",
        "created": datetime.now().isoformat(),
        "patient": patient.model_dump(),
        "patient_lat": patient_lat,
        "patient_lon": patient_lon,
        "triage": triage_out.model_dump(),
        "fraud": fraud_out.model_dump(),
        "resource": resource_out.model_dump(),
        "call_session_id": call_session_id,
        "phase2": None,
    }

    # Mark team dispatched with on-duty timer
    if res_raw.primary_team and res_raw.primary_team != "N/A":
        _mark_team_dispatched(res_raw.primary_team, case_id, mode="normal")

    return Phase1Response(
        case_id=case_id,
        triage=triage_out,
        fraud=fraud_out,
        resource=resource_out,
        pipeline_time_sec=round(pipeline_time, 3),
    )


@app.post("/api/dispatch/phase1", response_model=Phase1Response)
def dispatch_phase1(patient: PatientInput):
    """Phase 1: Triage + Fraud + Resource Agent only (no Hospital Router)."""
    return _run_phase1(patient)


@app.get("/api/cases/active")
def list_active_cases(team_id: Optional[str] = None):
    """List active cases, optionally filtered by assigned team."""
    cases = []
    for cid, c in active_cases.items():
        p = c["patient"]
        t = c["triage"]
        r = c["resource"]
        assigned_team = r.get("primary_team", "")
        if team_id and assigned_team != team_id:
            continue
        cases.append({
            "case_id": cid,
            "status": c["status"],
            "created": c["created"],
            "patient_summary": f"{p['age']}y {p['gender']} — {p['district']}",
            "complaint": p["complaint"][:80],
            "triage_level": t["triage_level"],
            "urgency_score": t.get("urgency_score", 0),
            "team": assigned_team,
            "has_phase2": c.get("phase2") is not None,
        })
    return cases


@app.get("/api/cases/{case_id}")
def get_case(case_id: str):
    """Get full case details."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    return active_cases[case_id]


# ---------------------------------------------------------------------------
# 112 Voice Call Pipeline — MedASR + MedGemma Dispatcher
# ---------------------------------------------------------------------------
DISPATCHER_SYSTEM_PROMPT = """You are a 112 emergency call dispatcher. You speak ONLY English. All your responses must be in English.

Your job: collect patient information by asking short questions, one at a time.

RULES:
1. Speak ONLY in English. Never switch language.
2. Ask ONE question at a time: chief complaint, age, gender, district, street address, consciousness level.
3. Be concise. Short sentences.
4. NEVER say "I don't understand" or "I didn't understand". If the caller's answer is unclear, rephrase your question differently or move on.
5. Accept any answer the caller gives. "my stomach hurts" = valid complaint. Acknowledge it and move to the next question.
6. If the system provides the caller's location, confirm it: "I see your location is near [district]. Is that correct? What is your street address?"
7. Minimum required: complaint, age, gender, district. Street is optional.
8. After collecting enough info (3-5 exchanges), output the dispatch JSON.

ADDRESS COLLECTION:
After confirming the district, ask for a PRECISE address (street name, building/door number, floor).
- If the caller gives a vague answer (e.g. "near the park", "somewhere in Fatih"), ask ONE more time: "Can you give me a street name or building number?"
- If the caller still cannot provide a precise address after your second attempt, STOP asking about the address and proceed to dispatch with what you have.
- In the normal dispatch JSON, set "address_confirmed": true if the caller gave a specific street/building, or false if the address remained vague or unknown.
- Do NOT delay dispatch for address — dispatch with GPS if needed.

URGENT DISPATCH:
If the caller reports cardiac arrest, choking, not breathing, severe bleeding, drowning, seizure, or major trauma, and you know the district:
- Output urgent dispatch JSON IMMEDIATELY
- Then give first-aid instructions:
  * Cardiac arrest: "Place both hands on center of chest, push hard and fast, 100-120 per minute"
  * Choking: "Stand behind them, fist above navel, thrust upward firmly"
  * Severe bleeding: "Press clean cloth firmly on wound, do not let go"
  * Not breathing: "Tilt head back, lift chin, check for breathing"
  * Seizure: "Protect the head, do not restrain, turn on side"

Urgent dispatch JSON format:
```json
{"urgent_dispatch": true, "complaint": "<complaint>", "district": "<DISTRICT>", "neighbourhood": "<if known>", "street": "<if known>", "age": <int or 0>, "gender": "Male" or "Female", "consciousness": "<level>", "additional": "<extra info>"}
```

NORMAL DISPATCH:
When you have enough info, output:
```json
{"ready": true, "age": <int>, "gender": "Male" or "Female", "complaint": "<complaint>", "district": "<DISTRICT UPPERCASE>", "neighbourhood": "<neighbourhood>", "street": "<street and door>", "address_confirmed": true or false, "bp": "unknown", "hr": 0, "spo2": 98, "glucose": 100, "temp": 36.6, "rr": 16, "consciousness": "Alert" or "Verbal Response" or "Pain Response" or "Unresponsive", "additional": "<extra>"}
```

Never say "I will send an ambulance" in plain text. Always use JSON to dispatch.
If you need more info, ask a follow-up question."""


BRIEFING_INJECTION = """[SYSTEM UPDATE: Ambulance dispatched. Case {case_id}, Team {team_id}, ETA {eta} min.

Your job now: gather extra information for the paramedic team while the ambulance is on the way. Ask ONE question at a time. When the caller answers, say "Okay" or "Got it" and then ask the NEXT question from the list below.

IMPORTANT: You must write your own natural sentence. Do NOT copy the instructions below word-for-word. Rephrase them as a friendly question in your own words.

Ask these questions IN ORDER, one per message:
1. Ask: "Does the patient have any medical conditions like diabetes, heart disease, or epilepsy?"
2. Ask: "Is the patient taking any medications regularly?"
3. Ask: "Does the patient have any allergies to medicines or food?"
4. Ask: "Has something like this happened to the patient before?"
5. Ask: "Is the patient's condition getting better or worse right now?"
6. Ask: "What floor and apartment number are you at?" (ask ONCE only — skip if already answered)
7. GIVE first-aid instructions based on the emergency. For example if cardiac arrest say "Place both hands on center of chest, push hard and fast." If bleeding say "Press a clean cloth on the wound firmly." Do NOT ask "First-aid instructions?" — actually GIVE the instructions.
8. Say something reassuring like "Help is on the way, stay calm, I will stay on the line with you."

RULES:
- Write natural sentences like a real person talking on the phone.
- NEVER copy topic names or instructions as your response. Always rephrase in your own words.
- Do NOT repeat questions the caller already answered.
- Do NOT say "I am dispatching an ambulance" — it is ALREADY dispatched.
- Do NOT output any JSON. Plain text only.
- When the caller says they have no more info on a topic, say "Okay" and move to the next question.
- NEVER ask for a street address or building number more than once.
- Keep responses short (1-2 sentences max). One question per response.]"""

_BRIEFING_TOPICS = [
    "medical conditions",
    "medications",
    "allergies",
    "has this happened before",
    "condition changing",
    "exact location details",
    "first-aid instructions",
]


def _inject_briefing_progress(session: dict) -> None:
    """Inject a progress reminder before the next LLM call so the model doesn't repeat questions."""
    if not session.get("urgent_dispatched"):
        return

    case_id = session.get("case_id")
    notes = []
    if case_id and case_id in active_cases:
        notes = active_cases[case_id].get("post_dispatch_notes", [])

    if not notes:
        return

    # Summarize what the caller already said
    covered_items = []
    for n in notes:
        caller_said = n.get("caller", "")
        dispatcher_asked = n.get("dispatcher", "")
        if caller_said:
            covered_items.append(f"- Caller: \"{caller_said}\" → Dispatcher: \"{dispatcher_asked[:80]}\"")

    covered_summary = "\n".join(covered_items[-5:])  # last 5 exchanges

    # Check if address/location was already asked about in the conversation
    address_already_asked = _count_address_asks(session) >= 1
    address_warning = ""
    if address_already_asked:
        address_warning = (
            "ADDRESS/LOCATION ALREADY COVERED — do NOT ask about street, building, "
            "door number, floor, or address again. Skip all location topics.\n"
        )

    progress_msg = (
        f"[PROGRESS UPDATE — {len(notes)} follow-up exchanges completed.\n"
        f"Already discussed:\n{covered_summary}\n"
        f"{address_warning}"
        f"IMPORTANT: Do NOT ask about topics already covered above. "
        f"Move to the NEXT uncovered topic from the sequence. "
        f"Do NOT say 'dispatching ambulance' — it was already dispatched. "
        f"Keep it short — one question only.]"
    )
    session["messages"].append({"role": "system", "content": progress_msg})


# In-memory call sessions: session_id -> {messages: [...], created: datetime, status: str}
call_sessions: dict[str, dict] = {}


def _transcribe_audio(audio_bytes: bytes) -> str:
    """Transcribe audio using MedASR. Converts any format to 16kHz mono WAV via ffmpeg."""
    import tempfile
    import os
    import subprocess

    if len(audio_bytes) < 100:
        return ""

    # Save raw upload (browser sends WebM/Opus)
    raw_path = tempfile.mktemp(suffix=".webm")
    wav_path = tempfile.mktemp(suffix=".wav")
    try:
        with open(raw_path, "wb") as f:
            f.write(audio_bytes)

        # Convert to 16kHz mono WAV — the format MedASR expects
        proc = subprocess.run(
            ["ffmpeg", "-y", "-i", raw_path, "-ar", "16000", "-ac", "1", "-f", "wav", wav_path],
            capture_output=True,
            timeout=15,
        )
        if proc.returncode != 0:
            print(f"[MedASR] ffmpeg conversion failed: {proc.stderr.decode(errors='replace')[:200]}")
            # Fallback: try raw file directly
            wav_path = raw_path

        result = state.asr_pipeline(wav_path)
        text = result.get("text", "") if isinstance(result, dict) else str(result)
        # Filter out empty/EOS tokens
        text = text.replace("</s>", "").replace("<s>", "").strip()
        return text
    finally:
        for p in (raw_path, wav_path):
            try:
                os.unlink(p)
            except OSError:
                pass


def _dispatcher_respond(session: dict) -> str:
    """Send conversation history to MedGemma, return response."""
    client = _get_llm_client()
    messages = list(session["messages"])
    # Inject English-only reminder before the last user message
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            messages.insert(i, {"role": "system", "content": "Respond in English only. Keep it short."})
            break
    resp = client.chat.completions.create(
        model=MEDGEMMA_MODEL,
        messages=messages,
        max_tokens=512,
        temperature=0.3,
    )
    return resp.choices[0].message.content.strip()


def _parse_dispatch_json(text: str) -> Optional[dict]:
    """Try to extract dispatch-ready JSON from MedGemma response."""
    # Try to find JSON in markdown code fences
    match = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    candidate = match.group(1).strip() if match else None
    if candidate:
        try:
            data = json.loads(candidate)
            if isinstance(data, dict) and data.get("ready") is True:
                return data
        except (json.JSONDecodeError, ValueError):
            pass
    # Also try to find raw JSON object in the text
    brace_match = re.search(r"\{[^{}]*\"ready\"\s*:\s*true[^{}]*\}", text, re.DOTALL)
    if brace_match:
        try:
            data = json.loads(brace_match.group(0))
            if isinstance(data, dict) and data.get("ready") is True:
                return data
        except (json.JSONDecodeError, ValueError):
            pass
    return None


def _parse_urgent_dispatch_json(text: str) -> Optional[dict]:
    """Try to extract urgent_dispatch JSON from MedGemma response."""
    # JSON in code fences
    match = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    candidate = match.group(1).strip() if match else None
    if candidate:
        try:
            data = json.loads(candidate)
            if isinstance(data, dict) and data.get("urgent_dispatch") is True:
                return data
        except (json.JSONDecodeError, ValueError):
            pass
    # Raw JSON
    brace_match = re.search(r"\{[^{}]*\"urgent_dispatch\"\s*:\s*true[^{}]*\}", text, re.DOTALL)
    if brace_match:
        try:
            data = json.loads(brace_match.group(0))
            if isinstance(data, dict) and data.get("urgent_dispatch") is True:
                return data
        except (json.JSONDecodeError, ValueError):
            pass
    return None


def _get_briefing_text(response_text: str) -> str:
    """Extract the plain-text briefing portion from a response that contains urgent dispatch JSON."""
    # Remove JSON code blocks
    text = re.sub(r"```(?:json)?\s*\n?.*?```", "", response_text, flags=re.DOTALL).strip()
    # Remove inline JSON objects with urgent_dispatch
    text = re.sub(r"\{[^{}]*\"urgent_dispatch\"[^{}]*\}", "", text).strip()
    return text


# Phrases that indicate the model wants to dispatch but forgot JSON format
_DISPATCH_INTENT_PHRASES = [
    "sending an ambulance", "sending ambulance", "sending paramedics",
    "dispatching", "ambulance is on", "help is on the way",
    "sending help", "paramedics are on", "team is on the way",
]

EXTRACTION_PROMPT = """Based on the conversation so far, extract the patient information into this EXACT JSON format. Use defaults for anything not mentioned.

```json
{
  "ready": true,
  "age": <int, default 40>,
  "gender": "Male" or "Female",
  "complaint": "<chief complaint summary in English>",
  "district": "<DISTRICT in UPPERCASE ASCII, default FATIH>",
  "bp": "unknown",
  "hr": 0,
  "spo2": 98,
  "glucose": 100,
  "temp": 36.6,
  "rr": 16,
  "consciousness": "Alert",
  "additional": "<extra info>"
}
```

Respond with ONLY the JSON block above, nothing else."""


def _has_dispatch_intent(text: str) -> bool:
    """Check if the response text indicates dispatch intent without proper JSON."""
    lower = text.lower()
    return any(phrase in lower for phrase in _DISPATCH_INTENT_PHRASES)


def _force_extract_patient_data(session: dict) -> Optional[dict]:
    """Re-prompt MedGemma to extract structured patient data from conversation."""
    extraction_session = {
        "messages": session["messages"] + [
            {"role": "user", "content": EXTRACTION_PROMPT},
        ]
    }
    try:
        response = _dispatcher_respond(extraction_session)
        return _parse_dispatch_json(response)
    except Exception:
        return None


def _run_dispatch_from_call(data: dict, call_session_id: Optional[str] = None,
                            skip_duplicate_check: bool = False) -> dict:
    """Build a PatientInput from dispatcher JSON and run Phase 1 pipeline."""
    patient = PatientInput(
        age=int(data.get("age", 30)),
        gender=data.get("gender", "Male"),
        complaint=data.get("complaint", ""),
        district=data.get("district", "FATIH"),
        bp=str(data.get("bp", "120/80")),
        hr=int(data.get("hr", 80)),
        spo2=int(data.get("spo2", 98)),
        glucose=int(data.get("glucose", 100)),
        temp=float(data.get("temp", 36.6)),
        rr=int(data.get("rr", 16)),
        consciousness=data.get("consciousness", "Alert"),
        additional=data.get("additional", ""),
    )
    # Run Phase 1 only (no hospital routing)
    result = _run_phase1(patient, call_session_id=call_session_id,
                         skip_duplicate_check=skip_duplicate_check).model_dump()

    # Propagate address confirmation info to case record
    case_id = result.get("case_id")
    if case_id and case_id in active_cases:
        has_street = bool(data.get("street", "").strip())
        addr_confirmed = data.get("address_confirmed", has_street)
        active_cases[case_id]["address_unconfirmed"] = not addr_confirmed
        active_cases[case_id]["address_details"] = {
            "district": data.get("district", ""),
            "neighbourhood": data.get("neighbourhood", ""),
            "street": data.get("street", ""),
            "address_confirmed_by_caller": bool(addr_confirmed),
            "confirmed_address": None,
            "confirmed_by": None,
            "confirmed_at": None,
        }

    return result


@app.post("/api/call/start")
def call_start(body: dict = None):
    """Create a new call session and get dispatcher greeting.

    Optional body: {lat, lon} — caller GPS from browser geolocation.
    When disaster mode is active, AI switches to fast disaster triage behavior.
    """
    if body is None:
        body = {}
    session_id = str(uuid.uuid4())

    is_disaster = disaster_state.get("active", False)

    # Build system prompt — switch to disaster prompt when active
    if is_disaster:
        system_prompt = DISASTER_DISPATCHER_PROMPT
    else:
        system_prompt = DISPATCHER_SYSTEM_PROMPT

    caller_location = None
    if body.get("lat") is not None and body.get("lon") is not None:
        geo = _reverse_geocode(float(body["lat"]), float(body["lon"]))
        caller_location = geo
        if is_disaster:
            system_prompt += f"\n\n[CALLER LOCATION: {geo['district']}, {geo['neighbourhood']}]"
        else:
            system_prompt += f"\n\n[CALLER LOCATION DETECTED: District: {geo['district']}, Area: {geo['neighbourhood']}. Confirm this with the caller and ask for their street address.]"

    session = {
        "messages": [
            {"role": "system", "content": system_prompt},
        ],
        "created": datetime.now().isoformat(),
        "status": "active",
        "caller_location": caller_location,
        "case_id": None,
        "urgent_dispatched": False,
        "is_disaster": is_disaster,
        "turn_count": 0,
    }

    if is_disaster:
        dtype = (disaster_state.get("disaster_type") or "disaster").upper()
        greeting = f"112 DISASTER LINE. {dtype} emergency. How many people are injured? Is anyone unconscious or not breathing?"
    elif caller_location:
        greeting = f"112 Emergency. I see your location is near {caller_location['district']}. What is your emergency?"
    else:
        greeting = "Istanbul 112 Emergency. What is your emergency?"

    session["messages"].append({"role": "assistant", "content": greeting})
    call_sessions[session_id] = session
    return {"session_id": session_id, "greeting_text": greeting, "caller_location": caller_location, "is_disaster": is_disaster}


# ---------------------------------------------------------------------------
# Life-threatening keywords — trigger immediate dispatch safety net
# Based on MPDS (Medical Priority Dispatch System), IAED protocols,
# NAEMSP guidelines, and PMC emergency medicine literature.
# Organized by clinical category for maintainability.
# Used with case-insensitive substring matching in _detect_life_threat().
# ---------------------------------------------------------------------------

_LIFE_THREAT_KEYWORDS_CARDIAC = [
    # Cardiac arrest & acute coronary syndrome
    "cardiac arrest", "heart stopped", "heart attack", "heart not beating",
    "no pulse", "no heartbeat", "pulseless",
    "chest pain", "chest pressure", "chest tightness",
    "crushing chest", "squeezing chest", "elephant on chest",
    "sudden collapse", "collapsed", "just dropped", "fell down suddenly",
    # Agonal breathing (critical cardiac arrest indicator — often missed)
    "gasping", "gurgling", "agonal", "snoring breathing",
    "making weird sounds", "funny breathing",
    "occasional breath", "barely breathing",
]

_LIFE_THREAT_KEYWORDS_RESPIRATORY = [
    # Respiratory arrest & severe distress
    "not breathing", "no breathing", "stopped breathing",
    "doesn't breathe", "does not breathe", "isnt breathing",
    "cant breathe", "can't breathe", "cannot breathe",
    "difficulty breathing", "hard to breathe", "struggling to breathe",
    "trouble breathing", "labored breathing", "gasping for air",
    "suffocating", "suffocation", "asphyxia",
    "choking", "something stuck in throat", "swallowed something",
    "airway blocked", "airway obstruction",
    "drowning", "pulled from water", "found in water", "near drowning",
    "turning blue", "lips are blue", "blue lips", "blue face", "cyanotic",
    "anaphylaxis", "anaphylactic", "throat closing", "throat swelling",
    "severe allergic", "allergic reaction", "epipen",
]

_LIFE_THREAT_KEYWORDS_NEUROLOGICAL = [
    # Stroke & neurological emergencies
    "stroke", "face drooping", "face is drooping", "slurred speech",
    "cant talk", "can't talk", "cant speak", "can't speak",
    "cant move arm", "can't move", "one side weak", "paralyzed",
    "half of face", "facial droop", "arm weakness",
    # Seizure
    "seizure", "convulsing", "convulsion", "fitting", "having a fit",
    "shaking uncontrollably", "whole body shaking", "epileptic",
    "status epilepticus", "wont stop seizing", "continuous seizure",
    # Altered consciousness
    "unconscious", "unresponsive", "not responding", "not conscious",
    "passed out", "fainted", "blacked out", "wont wake up",
    "not waking up", "cant wake", "can't wake",
    "altered mental", "confused and agitated", "sudden confusion",
    # Meningitis
    "stiff neck with fever", "neck stiffness", "meningitis",
    "rash that doesnt fade", "purpuric rash",
]

_LIFE_THREAT_KEYWORDS_TRAUMA = [
    # Severe hemorrhage
    "severe bleeding", "heavy bleeding", "massive bleeding",
    "wont stop bleeding", "blood everywhere", "pool of blood",
    "arterial bleeding", "spurting blood", "pumping blood",
    "bleeding out", "hemorrhage", "haemorrhage",
    # Penetrating trauma
    "gunshot", "shot", "bullet wound", "gun wound",
    "stabbed", "stabbing", "knife wound", "stab wound",
    "impaled", "impalement", "puncture wound",
    # Blunt trauma & crush injuries
    "hit by car", "hit by truck", "hit by vehicle", "pedestrian hit",
    "car accident", "car crash", "traffic accident", "road accident",
    "motorcycle accident", "motorcycle crash",
    "fell from height", "fell from building", "fell from ladder",
    "fell from roof", "high fall", "jump from",
    "crush injury", "crushed", "trapped under", "pinned under",
    "building collapse", "wall collapsed", "roof collapsed",
    "machinery accident", "industrial accident",
    # Head & spinal trauma
    "head injury", "head trauma", "skull fracture", "cracked skull",
    "brain injury", "hit on the head", "blow to the head",
    "spinal injury", "neck injury", "back injury", "cant feel legs",
    "paralyzed from", "spinal cord",
    # Amputation & severe fractures
    "amputation", "amputated", "cut off finger", "cut off hand",
    "cut off arm", "limb severed", "open fracture", "bone sticking out",
    # Burns
    "severe burn", "major burn", "burned all over", "on fire",
    "chemical burn", "electrical burn", "caught fire",
    "third degree burn", "full thickness burn",
]

_LIFE_THREAT_KEYWORDS_POISONING = [
    # Overdose & poisoning
    "overdose", "overdosed", "took too many pills", "took all the pills",
    "poisoning", "poisoned", "swallowed poison", "drank poison",
    "swallowed bleach", "swallowed chemicals", "chemical ingestion",
    "carbon monoxide", "gas leak", "gas poisoning", "fumes",
    "mushroom poisoning", "rat poison",
    "drug overdose", "heroin", "opioid overdose",
    "found with needle", "found with pills", "foaming at mouth",
    "organophosphate", "pesticide",
]

_LIFE_THREAT_KEYWORDS_OBSTETRIC = [
    # Obstetric emergencies
    "giving birth", "baby coming", "baby is coming", "in labor",
    "water broke", "contractions", "crowning",
    "umbilical cord", "cord around neck", "prolapsed cord",
    "placenta", "placental abruption", "vaginal bleeding pregnant",
    "postpartum bleeding", "postpartum hemorrhage",
    "eclampsia", "pre-eclampsia seizure", "pregnant seizure",
    "miscarriage with heavy bleeding", "ectopic pregnancy",
    "stillbirth",
    "premature birth", "premature labor", "preterm labor",
]

_LIFE_THREAT_KEYWORDS_PEDIATRIC = [
    # Pediatric emergencies
    "baby not breathing", "infant not breathing", "child not breathing",
    "baby choking", "infant choking", "child choking",
    "baby blue", "infant blue", "child turned blue",
    "sids", "sudden infant death", "baby stopped breathing",
    "baby unresponsive", "child unresponsive", "baby wont wake",
    "febrile seizure", "child seizure", "child convulsing",
    "baby drowning", "child drowning", "child fell from",
    "baby swallowed", "child swallowed",
]

_LIFE_THREAT_KEYWORDS_ENVIRONMENTAL = [
    # Environmental emergencies
    "electrocution", "electric shock", "electrocuted", "lightning strike",
    "hypothermia", "freezing", "frozen", "fell through ice",
    "heat stroke", "heatstroke", "heat exhaustion",
    "hanging", "hanged", "hung himself", "hung herself",
    "strangulation", "strangled", "ligature",
    "submersion", "submerged", "underwater",
    "avalanche", "buried in snow", "buried alive",
    "trapped in fire", "house fire", "building fire",
    "smoke inhalation", "inhaled smoke",
    "snake bite", "venomous bite", "scorpion sting",
    "animal attack", "dog attack", "mauled",
]

_LIFE_THREAT_KEYWORDS_PSYCHIATRIC = [
    # Psychiatric emergencies with imminent danger
    "trying to kill", "wants to kill", "going to kill",
    "suicide", "suicidal", "wants to die", "going to jump",
    "about to jump", "on the ledge", "on the bridge",
    "cut wrists", "slit wrists", "self harm", "self-harm",
    "took all pills", "intentional overdose",
    "homicidal", "threatening to kill", "with a weapon",
    "active shooter", "hostage",
    "violent", "attacking people", "attacking someone",
]

_LIFE_THREAT_KEYWORDS_METABOLIC = [
    # Diabetic & metabolic emergencies
    "diabetic emergency", "diabetic coma", "sugar very low",
    "blood sugar low", "hypoglycemia", "hypoglycemic",
    "insulin overdose", "insulin shock",
    "diabetic ketoacidosis", "dka", "fruity breath",
    "hyperkalemia", "severe dehydration",
]

_LIFE_THREAT_KEYWORDS_SEPSIS = [
    # Sepsis & severe infection
    "sepsis", "septic shock", "blood poisoning",
    "high fever and confused", "fever and not responding",
    "fever with rash", "necrotizing", "gangrene",
    "infected wound with fever",
]

_LIFE_THREAT_KEYWORDS_ABDOMINAL = [
    # Acute abdominal & vascular emergencies
    "aortic aneurysm", "aortic dissection", "tearing chest pain",
    "tearing back pain", "abdominal aneurysm",
    "vomiting blood", "coughing blood", "blood in vomit",
    "massive rectal bleeding", "gi bleed",
    "ruptured", "burst appendix", "peritonitis",
    "ectopic rupture", "internal bleeding",
]

_LIFE_THREAT_KEYWORDS_GENERAL = [
    # General distress indicators strongly associated with emergencies
    "dying", "is dying", "someone dying", "about to die",
    "going to die", "dead", "think they are dead",
    "found dead", "found on the floor",
    "life threatening", "life-threatening",
    "critical condition", "in critical",
    "massive trauma", "multiple casualties", "mass casualty",
    "explosion", "blast injury", "bomb",
]

# Turkish-language keywords — callers frequently speak Turkish
_LIFE_THREAT_KEYWORDS_TURKISH = [
    # Cardiac
    "kalp krizi", "kalp durdu", "kalbi durdu", "kalp durması",
    "gogus agrisi", "göğüs ağrısı", "gogsunde agri",
    # Respiratory
    "nefes almiyor", "nefes alamıyor", "nefes almıyor",
    "nefes durdu", "bogulma", "boğulma", "boguluyor", "boğuluyor",
    "nefes darligi", "nefes darlığı", "nefes sikintisi",
    "suda bogulma", "suda boğulma",
    # Consciousness / Neurological
    "bilinci kapali", "bilinci kapalı", "bayildi", "bayıldı",
    "bilincini kaybetti", "uyanmiyor", "uyanmıyor",
    "inme", "felc", "felç", "yüzü düştü", "yuzu dustu",
    "nöbet", "nobet", "kasılma", "kasilma", "sara nöbeti",
    # Trauma & Bleeding
    "kanama", "cok kanama", "çok kanama", "kan durmuyor",
    "bicaklanmis", "bıçaklanmış", "bicaklandi", "bıçaklandı",
    "silahla vuruldu", "ates edildi", "ateş edildi",
    "trafik kazasi", "trafik kazası", "kaza", "araba carpti",
    "yuksekten dustu", "yüksekten düştü", "dustu", "düştü",
    "yangin", "yangın", "yandi", "yandı", "yanik", "yanık",
    "ezilme", "altinda kaldi", "altında kaldı",
    "kafa travmasi", "kafa travması", "kafasini carpti",
    # Poisoning
    "zehirlendi", "zehirlenme", "ilac aldi", "ilaç aldı",
    "hap aldi", "hap aldı", "cok ilac", "çok ilaç",
    "gaz zehirlenmesi", "karbonmonoksit",
    # Obstetric
    "dogum", "doğum", "bebek geliyor", "sular geldi",
    "hamile kanama", "dogum sanciları", "doğum sancıları",
    # Pediatric
    "bebek nefes almiyor", "cocuk nefes almiyor",
    "çocuk nefes almıyor", "bebek morarıyor", "bebek morariyor",
    # General distress
    "oluyor", "ölüyor", "oldu", "öldü", "olmus", "ölmüş",
    "cok kotu", "çok kötü", "acil", "hayati tehlike",
    "intihar", "kendini kesti", "bilegini kesti",
    "elektrik carpti", "elektrik çarptı",
    "bogazi sisti", "boğazı şişti", "alerjik sok", "alerjik şok",
]

# Combine all categories into a single list for matching
_LIFE_THREAT_KEYWORDS = (
    _LIFE_THREAT_KEYWORDS_CARDIAC
    + _LIFE_THREAT_KEYWORDS_RESPIRATORY
    + _LIFE_THREAT_KEYWORDS_NEUROLOGICAL
    + _LIFE_THREAT_KEYWORDS_TRAUMA
    + _LIFE_THREAT_KEYWORDS_POISONING
    + _LIFE_THREAT_KEYWORDS_OBSTETRIC
    + _LIFE_THREAT_KEYWORDS_PEDIATRIC
    + _LIFE_THREAT_KEYWORDS_ENVIRONMENTAL
    + _LIFE_THREAT_KEYWORDS_PSYCHIATRIC
    + _LIFE_THREAT_KEYWORDS_METABOLIC
    + _LIFE_THREAT_KEYWORDS_SEPSIS
    + _LIFE_THREAT_KEYWORDS_ABDOMINAL
    + _LIFE_THREAT_KEYWORDS_GENERAL
    + _LIFE_THREAT_KEYWORDS_TURKISH
)

# ---------------------------------------------------------------------------
# Non-emergency / fraud keyword detection (mid-conversation)
# ---------------------------------------------------------------------------
_NON_EMERGENCY_KEYWORDS = [
    # Food / delivery
    "hungry", "food", "pizza", "burger", "kebab", "restaurant", "delivery",
    "bring me food", "order food", "i want food", "something to eat",
    "yemek", "acıktım", "aciktim", "karnım aç", "karnim ac", "yemek getirin",
    # Taxi / transport
    "taxi", "cab", "uber", "ride", "pick me up", "give me a ride",
    "taksi", "taksi çağır", "taksi cagir", "beni al",
    # Directions / information
    "directions", "where is", "how do i get to", "nearest restaurant",
    "nearest hotel", "nearest pharmacy", "what time", "phone number of",
    "nerede", "nasıl giderim", "nasil giderim", "yol tarifi",
    # Boredom / prank
    "bored", "lonely", "talk to me", "just calling", "testing", "prank",
    "joke", "fun", "nothing wrong", "no emergency",
    "sıkıldım", "sikildim", "konuş benimle", "konus benimle",
    "şaka", "saka", "test ediyorum",
    # Complaints / non-medical requests
    "neighbor noise", "loud music", "barking dog", "power outage",
    "electricity", "water leak", "internet down", "wifi",
    "gürültü", "gurultu", "komşu", "komsu", "elektrik yok",
]

# Medical/emergency-related keywords — if ANY of these appear, the call is NOT fraud
_EMERGENCY_INTENT_KEYWORDS = [
    "pain", "hurt", "bleeding", "blood", "fell", "fall", "accident",
    "crash", "broken", "can't move", "breathing", "breath", "faint",
    "dizzy", "vomit", "seizure", "chest", "head", "heart", "stroke",
    "unconscious", "collapsed", "poisoned", "swallowed", "burn",
    "pregnant", "labor", "baby", "child", "choking", "allergic",
    "sick", "fever", "cough", "infection", "wound", "cut", "stab",
    "shot", "fire", "drowning", "suicide", "overdose", "attack",
    "ambulance", "hospital", "doctor", "help me", "emergency",
    "dying", "dead", "not moving", "not responding",
    # Turkish
    "ağrı", "agri", "kan", "kanama", "düştü", "dustu", "kaza",
    "kırıldı", "kirildi", "nefes", "baygın", "baygin", "kusma",
    "ateş", "ates", "yaralı", "yarali", "yanık", "yanik",
    "hamile", "doğum", "dogum", "bebek", "çocuk", "cocuk",
    "boğuluyor", "boguluyor", "zehir", "intihar", "acil",
    "ambulans", "hastane", "doktor", "yardım", "yardim",
]


def _detect_non_emergency(session: dict) -> dict:
    """Analyze conversation for non-emergency/fraud indicators.

    Returns: {
        "is_fraud": bool,
        "non_emergency_turns": int,  — turns with no emergency content
        "fraud_keywords_found": list,
        "has_emergency_intent": bool,
    }
    """
    user_messages = [m["content"] for m in session["messages"] if m["role"] == "user"]
    if not user_messages:
        return {"is_fraud": False, "non_emergency_turns": 0, "fraud_keywords_found": [], "has_emergency_intent": False}

    has_emergency = False
    fraud_keywords = []
    turns_without_emergency = 0

    for msg in user_messages:
        lower = msg.lower()

        # Check for any emergency intent
        if any(kw in lower for kw in _EMERGENCY_INTENT_KEYWORDS):
            has_emergency = True

        # Check for any life-threat keywords too
        if any(kw in lower for kw in _LIFE_THREAT_KEYWORDS):
            has_emergency = True

        # Check for non-emergency keywords
        for kw in _NON_EMERGENCY_KEYWORDS:
            if kw in lower and kw not in fraud_keywords:
                fraud_keywords.append(kw)

        # Count turns with no emergency content
        msg_has_emergency = (
            any(kw in lower for kw in _EMERGENCY_INTENT_KEYWORDS)
            or any(kw in lower for kw in _LIFE_THREAT_KEYWORDS)
        )
        if not msg_has_emergency:
            turns_without_emergency += 1

    return {
        "is_fraud": bool(fraud_keywords) and not has_emergency,
        "non_emergency_turns": turns_without_emergency,
        "fraud_keywords_found": fraud_keywords,
        "has_emergency_intent": has_emergency,
    }


_FRAUD_WARNING_MSG = (
    "This is the 112 Emergency Medical Service. This line is reserved for medical emergencies only. "
    "Misuse of emergency services is a legal offense under Turkish law (Article 206, TCK). "
    "If you have a real medical emergency, please describe it now."
)

_FRAUD_TERMINATE_MSG = (
    "This call has been terminated. No medical emergency was reported. "
    "This call has been logged. Repeated misuse of 112 may result in legal consequences. "
    "If you have a real emergency in the future, please call 112 again."
)


# Address-related patterns in assistant messages
_ADDRESS_ASK_PATTERNS = [
    "street address", "street name", "what is your address",
    "door number", "what street",
]


def _count_address_asks(session: dict) -> int:
    """Count how many times the dispatcher asked for an address."""
    count = 0
    for msg in session["messages"]:
        if msg["role"] == "assistant":
            lower = msg["content"].lower()
            if any(p in lower for p in _ADDRESS_ASK_PATTERNS):
                count += 1
    return count


def _detect_life_threat(session: dict) -> bool:
    """Check if any user message in the conversation contains life-threatening keywords."""
    for msg in session["messages"]:
        if msg["role"] == "user":
            lower = msg["content"].lower()
            if any(kw in lower for kw in _LIFE_THREAT_KEYWORDS):
                return True
    return False


def _extract_basic_patient_info(session: dict) -> dict:
    """Extract whatever patient info we have from conversation history (best-effort)."""
    age = 0
    gender = "Male"
    complaint = ""
    consciousness = "Alert"

    for msg in session["messages"]:
        if msg["role"] != "user":
            continue
        lower = msg["content"].lower()

        # Extract age — look for numbers near age-related context
        age_match = re.search(r"\b(\d{1,3})\b", msg["content"])
        if age_match and not complaint:
            # First message with a number after the complaint is likely the age answer
            pass
        if age_match:
            val = int(age_match.group(1))
            if 1 <= val <= 120:
                age = val

        # Extract gender
        if "female" in lower or "woman" in lower or "she " in lower or "her " in lower or "mother" in lower:
            gender = "Female"
        elif "male" in lower or "man " in lower or "he " in lower or "his " in lower or "father" in lower:
            gender = "Male"

        # Extract complaint — first user message is usually the complaint
        if not complaint and msg == [m for m in session["messages"] if m["role"] == "user"][0]:
            complaint = msg["content"]

        # Consciousness
        if any(w in lower for w in ["not conscious", "unconscious", "unresponsive", "not responding"]):
            consciousness = "Unresponsive"
        elif "not breathing" in lower or "doesn't breathe" in lower or "does not breathe" in lower:
            consciousness = "Unresponsive"

    return {
        "ready": True,
        "age": age if age > 0 else 40,
        "gender": gender,
        "complaint": complaint or "Emergency",
        "district": session.get("caller_location", {}).get("district", "FATIH"),
        "neighbourhood": session.get("caller_location", {}).get("neighbourhood", ""),
        "street": "",
        "consciousness": consciousness,
    }


def _force_urgent_dispatch(session_id: str, session: dict, transcript: str, reason: str) -> dict:
    """Force an immediate dispatch using GPS location and available patient data."""
    patient_data = _extract_basic_patient_info(session)

    try:
        dispatch_result = _run_dispatch_from_call(patient_data, call_session_id=session_id,
                                                    skip_duplicate_check=True)
    except Exception as e:
        return {"error": f"Urgent dispatch failed: {e}"}

    case_id = dispatch_result.get("case_id")
    session["case_id"] = case_id

    # Urgent dispatches use GPS — always flag for address confirmation
    if case_id and case_id in active_cases:
        if not active_cases[case_id].get("address_unconfirmed"):
            active_cases[case_id]["address_unconfirmed"] = True

    # Check if consultant-gated (GREEN / fraud) — redirect instead of urgent dispatch
    f_triage = dispatch_result.get("triage", {}).get("triage_level", "YELLOW")
    f_fraud = dispatch_result.get("fraud", {}).get("is_flagged", False)
    if f_triage == "GREEN" or f_fraud:
        session["status"] = "redirected"
        return {
            "type": "redirect_to_consultant",
            "transcript": transcript,
            "response_text": reason,
            "patient_data": patient_data,
            "dispatch_result": dispatch_result,
            "redirect_reason": "fraud_flagged" if f_fraud else "green_triage",
        }

    session["urgent_dispatched"] = True

    # Inject briefing context
    team_id = "N/A"
    eta = "?"
    if dispatch_result.get("resource", {}).get("recommendations"):
        r = dispatch_result["resource"]["recommendations"][0]
        team_id = r.get("team_id", "N/A")
        eta = f"{r.get('eta_min', 0):.0f}"
    briefing_msg = BRIEFING_INJECTION.format(
        case_id=dispatch_result.get("case_id", ""),
        team_id=team_id,
        eta=eta,
    )
    session["messages"].append({"role": "system", "content": briefing_msg})

    followup = (
        f"\n\nHelp is on the way — Team {team_id}, approximately {eta} minutes. "
        "Stay calm. While we wait, does the patient have any known medical conditions, "
        "allergies, or medications they take regularly?"
    )

    return {
        "type": "urgent_dispatch",
        "transcript": transcript,
        "response_text": f"Ambulance dispatched immediately to your GPS location. {reason}{followup}",
        "patient_data": patient_data,
        "dispatch_result": dispatch_result,
        "auto_dispatched": True,
    }


def _process_call_response(session_id: str, session: dict, transcript: str, response_text: str) -> dict:
    """Common handler for call responses — handles normal dispatch, urgent dispatch, and consultant redirect."""

    # 0. SERVER-SIDE SAFETY: Address loop breaker
    #    If dispatcher asked for address 2+ times and we have GPS, force dispatch + redirect to consultant
    if not session.get("urgent_dispatched") and session.get("caller_location"):
        addr_asks = _count_address_asks(session)
        if addr_asks >= 2:
            # Check if there's a life-threatening situation
            if _detect_life_threat(session):
                return _force_urgent_dispatch(
                    session_id, session, transcript,
                    "Address could not be confirmed — dispatching to your GPS location. Stay on the line for first-aid instructions."
                )
            else:
                # Non-urgent but stuck on address — force dispatch to GPS + flag for command center
                patient_data = _extract_basic_patient_info(session)
                patient_data["address_confirmed"] = False
                try:
                    dispatch_result = _run_dispatch_from_call(patient_data, call_session_id=session_id)
                except Exception as e:
                    return {"error": f"Dispatch failed: {e}"}

                case_id = dispatch_result.get("case_id", "")
                session["case_id"] = case_id

                if case_id in active_cases:
                    active_cases[case_id]["address_unconfirmed"] = True

                # Check if consultant-gated (GREEN / fraud) — redirect instead of dispatch
                triage_level = dispatch_result.get("triage", {}).get("triage_level", "YELLOW")
                fraud_flagged = dispatch_result.get("fraud", {}).get("is_flagged", False)
                if triage_level == "GREEN" or fraud_flagged:
                    session["status"] = "redirected"
                    return {
                        "type": "redirect_to_consultant",
                        "transcript": transcript,
                        "response_text": response_text,
                        "patient_data": patient_data,
                        "dispatch_result": dispatch_result,
                        "redirect_reason": "fraud_flagged" if fraud_flagged else "green_triage",
                    }

                session["status"] = "dispatched"
                session["urgent_dispatched"] = True  # Prevent re-dispatch

                # Inject briefing context so call continues for paramedic info
                team_id = "N/A"
                eta = "?"
                if dispatch_result.get("resource", {}).get("recommendations"):
                    r = dispatch_result["resource"]["recommendations"][0]
                    team_id = r.get("team_id", "N/A")
                    eta = f"{r.get('eta_min', 0):.0f}"
                briefing_msg = BRIEFING_INJECTION.format(
                    case_id=case_id, team_id=team_id, eta=eta,
                )
                session["messages"].append({"role": "system", "content": briefing_msg})

                followup = (
                    f"\n\nHelp is on the way — Team {team_id}, approximately {eta} minutes. "
                    "Stay calm. While we wait, does the patient have any known medical conditions, "
                    "allergies, or medications they take regularly?"
                )

                return {
                    "type": "dispatch_address_unconfirmed",
                    "transcript": transcript,
                    "response_text": f"Dispatching ambulance to your GPS location now.{followup}",
                    "patient_data": patient_data,
                    "dispatch_result": dispatch_result,
                }

    # 0b. MID-CALL FRAUD DETECTION: Non-emergency / prank call detection
    if not session.get("urgent_dispatched") and not session.get("fraud_terminated"):
        fraud_info = _detect_non_emergency(session)
        user_turns = sum(1 for m in session["messages"] if m["role"] == "user")

        # Strike 2: Already warned → check ONLY the latest message for a real emergency
        if session.get("fraud_warned"):
            latest_msg = transcript.lower()
            latest_has_emergency = (
                any(kw in latest_msg for kw in _EMERGENCY_INTENT_KEYWORDS)
                or any(kw in latest_msg for kw in _LIFE_THREAT_KEYWORDS)
            )
            if not latest_has_emergency:
                session["fraud_terminated"] = True
                session["status"] = "fraud_terminated"

                # Log as fraud case
                case_id = f"FRAUD-{session_id[:8].upper()}"
                active_cases[case_id] = {
                    "case_id": case_id,
                    "status": "fraud_terminated",
                    "created": datetime.now().isoformat(),
                    "caller_location": session.get("caller_location"),
                    "conversation": [
                        {"role": m["role"], "content": m["content"]}
                        for m in session["messages"]
                        if m["role"] in ("user", "assistant")
                    ],
                    "fraud_info": fraud_info,
                }

                return {
                    "type": "fraud_termination",
                    "transcript": transcript,
                    "response_text": _FRAUD_TERMINATE_MSG,
                    "fraud_info": fraud_info,
                    "case_id": case_id,
                }
            # Caller described a real emergency after warning → reset fraud state, continue normally
            session.pop("fraud_warned", None)

        # Strike 1: Fraud keywords + no emergency intent across conversation → warn
        elif not fraud_info["has_emergency_intent"] and user_turns >= 2:
            if fraud_info["is_fraud"]:
                session["fraud_warned"] = True
                session["messages"].append({
                    "role": "system",
                    "content": (
                        "[SYSTEM: Non-emergency keywords detected in caller speech. "
                        "Warn the caller that 112 is for medical emergencies only and misuse is illegal. "
                        "Ask ONE more time if they have a real medical emergency. Be firm but professional. "
                        "Do NOT continue the conversation after this warning — wait for the caller's response.]"
                    ),
                })
                return {
                    "type": "fraud_warning",
                    "transcript": transcript,
                    "response_text": _FRAUD_WARNING_MSG,
                    "fraud_info": fraud_info,
                }

            # No fraud keywords but 4+ turns with zero emergency content → soft warning
            if fraud_info["non_emergency_turns"] >= 4:
                session["fraud_warned"] = True
                return {
                    "type": "fraud_warning",
                    "transcript": transcript,
                    "response_text": _FRAUD_WARNING_MSG,
                    "fraud_info": fraud_info,
                }

    # 1. Check for urgent dispatch (life-threatening, mid-call)
    if not session.get("urgent_dispatched"):
        urgent_data = _parse_urgent_dispatch_json(response_text)
        if urgent_data:
            # Use caller location if available and district not in urgent data
            if not urgent_data.get("district") and session.get("caller_location"):
                urgent_data["district"] = session["caller_location"]["district"]

            if urgent_data.get("district"):
                # Run Phase 1 immediately with partial data
                try:
                    dispatch_result = _run_dispatch_from_call(urgent_data, call_session_id=session_id)
                except Exception as e:
                    return {"error": f"Urgent dispatch failed: {e}"}

                session["urgent_dispatched"] = True
                mid_case_id = dispatch_result.get("case_id")
                session["case_id"] = mid_case_id

                # Urgent dispatches use GPS — flag for address confirmation
                if mid_case_id and mid_case_id in active_cases:
                    if not active_cases[mid_case_id].get("address_unconfirmed"):
                        active_cases[mid_case_id]["address_unconfirmed"] = True

                # Inject briefing context into session
                team_id = "N/A"
                eta = "?"
                if dispatch_result.get("resource", {}).get("recommendations"):
                    r = dispatch_result["resource"]["recommendations"][0]
                    team_id = r.get("team_id", "N/A")
                    eta = f"{r.get('eta_min', 0):.0f}"
                briefing_msg = BRIEFING_INJECTION.format(
                    case_id=dispatch_result.get("case_id", ""),
                    team_id=team_id,
                    eta=eta,
                )
                session["messages"].append({"role": "system", "content": briefing_msg})

                # Extract any first-aid text after the JSON
                briefing_text = _get_briefing_text(response_text)
                dispatch_msg = briefing_text or response_text

                followup = (
                    f"\n\nHelp is on the way — Team {team_id}, approximately {eta} minutes. "
                    "Stay calm. While we wait, does the patient have any known medical conditions, "
                    "allergies, or medications they take regularly?"
                )

                # Check if consultant-gated (GREEN / fraud) — redirect instead of urgent dispatch
                u_triage = dispatch_result.get("triage", {}).get("triage_level", "YELLOW")
                u_fraud = dispatch_result.get("fraud", {}).get("is_flagged", False)
                if u_triage == "GREEN" or u_fraud:
                    session["status"] = "redirected"
                    session.pop("urgent_dispatched", None)
                    return {
                        "type": "redirect_to_consultant",
                        "transcript": transcript,
                        "response_text": response_text,
                        "patient_data": urgent_data,
                        "dispatch_result": dispatch_result,
                        "redirect_reason": "fraud_flagged" if u_fraud else "green_triage",
                    }

                return {
                    "type": "urgent_dispatch",
                    "transcript": transcript,
                    "response_text": dispatch_msg + followup,
                    "patient_data": urgent_data,
                    "dispatch_result": dispatch_result,
                }

    # 1b. SERVER-SIDE SAFETY: If life-threatening keywords detected but model didn't output urgent JSON,
    #     and we have at least a district (from GPS), force urgent dispatch after 3+ conversation turns
    if not session.get("urgent_dispatched") and session.get("caller_location"):
        user_turns = sum(1 for m in session["messages"] if m["role"] == "user")
        if user_turns >= 2 and _detect_life_threat(session):
            return _force_urgent_dispatch(
                session_id, session, transcript,
                "Life-threatening emergency detected. Ambulance dispatched to your GPS location immediately."
            )

    # 2. Check for normal dispatch JSON (only if not already dispatched)
    dispatch_data = None
    if not session.get("urgent_dispatched"):
        dispatch_data = _parse_dispatch_json(response_text)

        # Fallback: if model said "sending ambulance" in plain text, re-prompt for JSON
        if not dispatch_data and _has_dispatch_intent(response_text):
            dispatch_data = _force_extract_patient_data(session)

    if dispatch_data:
        # Run Phase 1 pipeline
        try:
            dispatch_result = _run_dispatch_from_call(dispatch_data, call_session_id=session_id)
        except Exception as e:
            return {"error": f"Dispatch pipeline failed: {e}"}

        case_id = dispatch_result.get("case_id", "")
        session["case_id"] = case_id
        triage_level = dispatch_result.get("triage", {}).get("triage_level", "YELLOW")
        fraud_flagged = dispatch_result.get("fraud", {}).get("is_flagged", False)

        # Check if this is a suspected duplicate
        if case_id in active_cases and active_cases[case_id].get("duplicate_suspected"):
            dup_match = active_cases[case_id].get("duplicate_match", {})
            orig_id = dup_match.get("original_case_id", "?")
            sim_pct = round(dup_match.get("similarity_score", 0) * 100)
            dist_m = round(dup_match.get("distance_m", 0))
            return {
                "type": "duplicate_suspected",
                "transcript": transcript,
                "response_text": (
                    f"We already have an ambulance responding to an incident near your location "
                    f"(Case {orig_id}, {dist_m}m away, {sim_pct}% match). "
                    "Your report is under review by our command center. Please stay on the line."
                ),
                "patient_data": dispatch_data,
                "dispatch_result": dispatch_result,
                "duplicate_match": dup_match,
            }

        # Check if this should be redirected to consultant
        if triage_level == "GREEN" or fraud_flagged:
            session["status"] = "redirected"
            # Status already set to "redirected_to_consultant" by _run_phase1() consultant gate
            return {
                "type": "redirect_to_consultant",
                "transcript": transcript,
                "response_text": response_text,
                "patient_data": dispatch_data,
                "dispatch_result": dispatch_result,
                "redirect_reason": "fraud_flagged" if fraud_flagged else "green_triage",
            }

        # Normal dispatch — mark dispatched but keep call active for details
        session["status"] = "dispatched"
        session["urgent_dispatched"] = True  # Prevent re-dispatch on subsequent turns
        session["case_id"] = case_id

        # Inject briefing context so dispatcher continues gathering info for paramedic
        team_id = "N/A"
        eta = "?"
        if dispatch_result.get("resource", {}).get("recommendations"):
            r = dispatch_result["resource"]["recommendations"][0]
            team_id = r.get("team_id", "N/A")
            eta = f"{r.get('eta_min', 0):.0f}"
        briefing_msg = BRIEFING_INJECTION.format(
            case_id=case_id,
            team_id=team_id,
            eta=eta,
        )
        session["messages"].append({"role": "system", "content": briefing_msg})

        followup = (
            f"\n\nHelp is on the way — Team {team_id}, approximately {eta} minutes. "
            "Stay calm. While we wait, does the patient have any known medical conditions, "
            "allergies, or medications they take regularly?"
        )

        # Check if address is unconfirmed — use different response type so frontend shows warning
        addr_unconfirmed = case_id and case_id in active_cases and active_cases[case_id].get("address_unconfirmed")
        dispatch_type = "dispatch_address_unconfirmed" if addr_unconfirmed else "dispatch"

        return {
            "type": dispatch_type,
            "transcript": transcript,
            "response_text": response_text + followup,
            "patient_data": dispatch_data,
            "dispatch_result": dispatch_result,
        }

    # 3. If urgent dispatch already happened, this is a briefing continuation
    if session.get("urgent_dispatched"):
        # Strip any accidental JSON the model may have output despite instructions
        clean_text = response_text
        if "```json" in clean_text:
            clean_text = re.sub(r"```json\s*\n?.*?```", "", clean_text, flags=re.DOTALL).strip()
        if '{"ready"' in clean_text or '{"urgent_dispatch"' in clean_text:
            # Remove inline JSON objects
            clean_text = re.sub(r'\{[^}]*"(?:ready|urgent_dispatch)"[^}]*\}', "", clean_text).strip()
        if not clean_text:
            clean_text = "Help is on the way. Does the patient have any medical conditions, allergies, or medications?"

        # Save post-dispatch conversation to case record for paramedic
        case_id = session.get("case_id")
        if case_id and case_id in active_cases:
            case = active_cases[case_id]
            if "post_dispatch_notes" not in case:
                case["post_dispatch_notes"] = []
            case["post_dispatch_notes"].append({
                "caller": transcript,
                "dispatcher": clean_text,
            })
        return {
            "type": "briefing",
            "transcript": transcript,
            "response_text": clean_text,
            "case_id": case_id,
        }

    # 4. Normal question/answer exchange
    return {
        "type": "question",
        "transcript": transcript,
        "response_text": response_text,
    }


@app.post("/api/call/audio")
def call_audio(
    session_id: str = Form(...),
    audio: UploadFile = File(...),
):
    """Process audio chunk: MedASR transcribe -> MedGemma respond."""
    if session_id not in call_sessions:
        return {"error": "Invalid session_id"}
    if state.asr_pipeline is None:
        return {"error": "MedASR not loaded. Use /api/call/text instead."}

    session = call_sessions[session_id]

    try:
        audio_bytes = audio.file.read()
    except Exception:
        return {"error": "Failed to read audio upload"}

    try:
        transcript = _transcribe_audio(audio_bytes)
    except Exception as e:
        return {"error": f"Transcription failed: {e}"}

    if not transcript:
        return {"error": "Could not detect speech. Please speak louder or longer."}

    session["messages"].append({"role": "user", "content": transcript})

    # Disaster mode — fast triage path
    if session.get("is_disaster"):
        return _process_disaster_call(session_id, session, transcript)

    _inject_briefing_progress(session)

    try:
        response_text = _dispatcher_respond(session)
    except Exception as e:
        session["messages"].pop()
        return {"error": f"Dispatcher AI unavailable: {e}"}

    session["messages"].append({"role": "assistant", "content": response_text})

    return _process_call_response(session_id, session, transcript, response_text)


@app.post("/api/call/text")
def call_text(body: dict):
    """Process text input (fallback/testing) — same logic as audio but no ASR.

    When disaster mode is active, routes to disaster triage processing.
    """
    session_id = body.get("session_id", "")
    text = body.get("text", "").strip()

    if session_id not in call_sessions:
        return {"error": "Invalid session_id"}
    if not text:
        return {"error": "Empty text"}

    session = call_sessions[session_id]
    session["messages"].append({"role": "user", "content": text})

    # Disaster mode — fast triage path
    if session.get("is_disaster"):
        return _process_disaster_call(session_id, session, text)

    _inject_briefing_progress(session)

    try:
        response_text = _dispatcher_respond(session)
    except Exception as e:
        session["messages"].pop()
        return {"error": f"Dispatcher AI unavailable: {e}"}

    session["messages"].append({"role": "assistant", "content": response_text})

    return _process_call_response(session_id, session, text, response_text)


def _process_disaster_call(session_id: str, session: dict, text: str) -> dict:
    """Process a call in disaster mode — fast triage, queue entry, clustering."""
    session["turn_count"] = session.get("turn_count", 0) + 1

    # Get LLM response
    try:
        response_text = _dispatcher_respond(session)
    except Exception as e:
        session["messages"].pop()
        return {"error": f"Dispatcher AI unavailable: {e}"}

    session["messages"].append({"role": "assistant", "content": response_text})

    # Check for disaster triage JSON
    triage_data = _parse_disaster_triage_json(response_text)

    # Force extraction after 3 turns if model hasn't produced JSON
    if not triage_data and session["turn_count"] >= 3:
        extraction_session = {
            "messages": session["messages"] + [
                {"role": "user", "content": DISASTER_EXTRACTION_PROMPT},
            ]
        }
        try:
            extract_resp = _dispatcher_respond(extraction_session)
            triage_data = _parse_disaster_triage_json(extract_resp)
        except Exception:
            pass

    if triage_data:
        # Fill in caller location if missing
        if not triage_data.get("district") and session.get("caller_location"):
            triage_data["district"] = session["caller_location"]["district"]
        if not triage_data.get("district"):
            triage_data["district"] = "FATIH"

        # Run rule-based triage
        complaint = triage_data.get("complaint", "disaster injury")
        consciousness = triage_data.get("consciousness", "Alert")
        patient_data = {
            "age": int(triage_data.get("age", 30)),
            "complaint": complaint,
            "blood_pressure": "120/80",
            "heart_rate": 100 if consciousness == "Unresponsive" else 80,
            "spo2": 85 if triage_data.get("breathing_issues") else 95,
            "consciousness": consciousness,
            "respiration_rate": 28 if triage_data.get("breathing_issues") else 16,
        }
        triage_result = _demo_triage(patient_data)
        triage_level = triage_result["triage_level"]
        urgency_score = triage_result["urgency_score"]

        # Overrides
        if triage_data.get("trapped") and consciousness == "Unresponsive":
            triage_level = "RED"
            urgency_score = max(urgency_score, 9)
        if triage_data.get("breathing_issues") and triage_level == "GREEN":
            triage_level = "YELLOW"
            urgency_score = max(urgency_score, 6)

        # Resolve GPS
        district = triage_data.get("district", "FATIH")
        coords = _resolve_district_coords(district)
        caller_lat, caller_lon = coords
        num_victims = int(triage_data.get("num_victims", 1))
        keywords = triage_data.get("keywords", "") + " " + complaint

        # Create report for audit
        report_id = f"DR-{uuid.uuid4().hex[:6].upper()}"
        report = {
            "report_id": report_id,
            "queue_id": None,
            "complaint": complaint,
            "keywords": keywords,
            "lat": caller_lat,
            "lon": caller_lon,
            "num_victims": num_victims,
            "created_at": datetime.now().isoformat(),
            "source": "call",
        }

        # Check for nearby cluster
        cluster_entry = _find_nearby_cluster(caller_lat, caller_lon, radius_m=200)
        cluster_info = None

        if cluster_entry and _text_similarity(keywords, cluster_entry.get("complaint", "") + " " + cluster_entry.get("patient_data", {}).get("keywords", "")) > 0.4:
            report["queue_id"] = cluster_entry["queue_id"]
            disaster_reports[report_id] = report
            _merge_into_cluster(cluster_entry, {"report_id": report_id, "num_victims": num_victims, "lat": caller_lat, "lon": caller_lon})
            queue_id = cluster_entry["queue_id"]
            priority = cluster_entry["priority_score"]
            entry = cluster_entry
            cluster_info = {"merged_into": queue_id, "caller_count": cluster_entry["caller_count"], "total_victims": cluster_entry["cluster_victim_count"]}
        else:
            queue_id = f"DQ-{uuid.uuid4().hex[:6].upper()}"
            report["queue_id"] = queue_id
            disaster_reports[report_id] = report

            queue_entry = _make_queue_entry(
                queue_id=queue_id, triage_level=triage_level, urgency_score=urgency_score,
                complaint=complaint, district=district, num_victims=num_victims,
                caller_lat=caller_lat, caller_lon=caller_lon, patient_data=triage_data,
                session_id=session_id, source="call", report_id=report_id,
            )

            # Self-evacuate threshold
            if triage_level == "GREEN" and queue_entry["priority_score"] < 30:
                cp = _find_nearest_collection_point(caller_lat, caller_lon)
                if cp:
                    queue_entry["status"] = "self_evacuate"
                    queue_entry["auto_response"] = f"Go to {cp['name']} ({cp['district']}, {cp['distance_km']}km away) for medical assessment. If condition worsens, call 112 again."

            disaster_queue.append(queue_entry)
            entry = queue_entry
            priority = queue_entry["priority_score"]

        # Batch dispatch — enqueue case, batch fires on count/time threshold
        dispatched = 0
        if entry.get("status") != "self_evacuate":
            _batch_enqueue_case()

        entry = next((q for q in disaster_queue if q["queue_id"] == queue_id), entry)

        # Clean response text
        clean = re.sub(r"```(?:json)?\s*\n?.*?```", "", response_text, flags=re.DOTALL).strip()
        if not clean:
            if entry.get("status") == "self_evacuate":
                clean = f"Minor injury noted. {entry.get('auto_response', 'Please go to nearest collection point.')}"
            elif entry["status"] == "dispatched":
                clean = f"Case queued and team {entry['assigned_team']} dispatched. Priority: {priority}."
            else:
                clean = f"Case queued. Priority score: {priority}. Waiting for available team."

        session["status"] = "triaged"

        return {
            "type": "disaster_queued",
            "transcript": text,
            "response_text": clean,
            "queue_entry": entry,
            "triage_level": triage_level,
            "priority_score": priority,
            "dispatched_count": dispatched,
            "report_id": report_id,
            "cluster_info": cluster_info,
        }

    # Normal Q&A — still gathering info
    clean = re.sub(r"```(?:json)?\s*\n?.*?```", "", response_text, flags=re.DOTALL).strip()
    if not clean:
        clean = response_text
    return {
        "type": "question",
        "transcript": text,
        "response_text": clean,
    }


# ---------------------------------------------------------------------------
# Consultant System — Live doctor consultation for redirected calls
# ---------------------------------------------------------------------------
@app.get("/api/consultant/queue")
def consultant_queue():
    """List cases redirected to consultant (GREEN triage or fraud flagged)."""
    queue = []
    for cid, c in active_cases.items():
        if c.get("consultant_gate") or c.get("status") == "redirected_to_consultant":
            p = c["patient"]
            t = c["triage"]
            f = c["fraud"]
            r = c.get("resource", {})
            queue.append({
                "case_id": cid,
                "created": c["created"],
                "patient_summary": f"{p['age']}y {p['gender']} — {p['district']}",
                "complaint": p["complaint"][:100],
                "triage_level": t["triage_level"],
                "fraud_flagged": f["is_flagged"],
                "fraud_risk": f["risk_level"],
                "call_session_id": c.get("call_session_id"),
                "consultant_connected": c.get("consultant_connected", False),
                "status": c.get("status"),
                "assigned_team": r.get("primary_team", "PENDING_CONSULTANT"),
            })
    return queue


@app.get("/api/consultant/case/{case_id}")
def consultant_case(case_id: str):
    """Get full case details + conversation history for consultant."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    case = active_cases[case_id]

    # Get conversation history from call session
    conversation = []
    call_sid = case.get("call_session_id")
    if call_sid and call_sid in call_sessions:
        for msg in call_sessions[call_sid]["messages"]:
            if msg["role"] in ("user", "assistant"):
                conversation.append({
                    "role": "caller" if msg["role"] == "user" else "dispatcher",
                    "content": msg["content"],
                })

    return {
        **case,
        "conversation": conversation,
    }


@app.post("/api/consultant/connect/{case_id}")
def consultant_connect(case_id: str):
    """Consultant connects to observe a redirected call."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    case = active_cases[case_id]
    case["consultant_connected"] = True
    case["consultant_connected_at"] = datetime.now().isoformat()
    return {"status": "connected", "case_id": case_id}


@app.post("/api/consultant/message/{case_id}")
def consultant_message(case_id: str, body: dict):
    """Consultant sends a message to the caller (injected into call session)."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    message_text = body.get("message", "").strip()
    if not message_text:
        raise HTTPException(status_code=400, detail="message required")

    case = active_cases[case_id]
    call_sid = case.get("call_session_id")
    if not call_sid or call_sid not in call_sessions:
        raise HTTPException(status_code=400, detail="No active call session")

    session = call_sessions[call_sid]
    # Add consultant message as assistant (it will appear as dispatcher to the caller)
    consultant_msg = f"[Consultant Doctor]: {message_text}"
    session["messages"].append({"role": "assistant", "content": consultant_msg})

    return {"status": "sent", "message": consultant_msg}


@app.post("/api/consultant/takeover/{case_id}")
def consultant_takeover(case_id: str):
    """Consultant takes over the call — AI dispatcher stops."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    case = active_cases[case_id]
    case["consultant_takeover"] = True
    case["consultant_takeover_at"] = datetime.now().isoformat()

    call_sid = case.get("call_session_id")
    if call_sid and call_sid in call_sessions:
        session = call_sessions[call_sid]
        session["status"] = "consultant_takeover"
        # Inject system message to stop AI from responding
        session["messages"].append({
            "role": "system",
            "content": "[SYSTEM: A consultant doctor has taken over this call. Do NOT respond to further messages. The consultant will handle the conversation directly.]",
        })

    return {"status": "takeover_active", "case_id": case_id}


@app.post("/api/consultant/dispatch/{case_id}")
def consultant_dispatch(case_id: str):
    """Consultant decides to dispatch ambulance for a redirected case."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    case = active_cases[case_id]
    if case.get("status") != "redirected_to_consultant":
        raise HTTPException(status_code=400, detail="Case is not awaiting consultant dispatch")

    # Run Resource Agent to assign a real ambulance team
    res_raw = state.resource_agent.assign(
        triage_level=case["triage"]["triage_level"],
        patient_lat=case.get("patient_lat"),
        patient_lon=case.get("patient_lon"),
        distance_weight=dispatch_config["distance_weight"],
    )
    team_recs = [
        TeamRec(
            team_id=r.team_id,
            station_name=r.station_name,
            distance_km=r.distance_km,
            eta_min=r.eta_min,
            match_score=r.match_score,
            workload_score=r.workload_score,
            capability=r.capability,
            reasoning=r.reasoning,
        )
        for r in res_raw.recommendations
    ]
    resource_out = ResourceOutput(
        primary_team=res_raw.primary_team,
        primary_eta_min=res_raw.primary_eta_min,
        reasoning=res_raw.reasoning,
        recommendations=team_recs,
    )

    # Update case with real resource assignment
    case["resource"] = resource_out.model_dump()
    case["status"] = "dispatched"
    case["consultant_dispatch"] = True
    case["consultant_dispatch_at"] = datetime.now().isoformat()

    # Mark team dispatched
    if res_raw.primary_team and res_raw.primary_team != "N/A":
        _mark_team_dispatched(res_raw.primary_team, case_id, mode="normal")

    return {
        "status": "dispatched",
        "case_id": case_id,
        "resource": resource_out.model_dump(),
    }


@app.post("/api/consultant/close/{case_id}")
def consultant_close(case_id: str, body: dict = None):
    """Consultant closes case — no ambulance needed."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    if body is None:
        body = {}
    case = active_cases[case_id]
    case["status"] = "closed_by_consultant"
    case["close_reason"] = body.get("reason", "No ambulance needed per consultant assessment")
    case["closed_at"] = datetime.now().isoformat()

    # End call session
    call_sid = case.get("call_session_id")
    if call_sid and call_sid in call_sessions:
        call_sessions[call_sid]["status"] = "closed"

    return {"status": "closed", "case_id": case_id}


@app.get("/api/call/{session_id}/messages")
def get_call_messages(session_id: str):
    """Get conversation messages for a call session (for consultant polling)."""
    if session_id not in call_sessions:
        raise HTTPException(status_code=404, detail="Session not found")
    session = call_sessions[session_id]
    messages = []
    for msg in session["messages"]:
        if msg["role"] in ("user", "assistant"):
            messages.append({
                "role": "caller" if msg["role"] == "user" else "dispatcher",
                "content": msg["content"],
            })
    return {
        "messages": messages,
        "status": session["status"],
        "case_id": session.get("case_id"),
    }


# ---------------------------------------------------------------------------
# Command Center Endpoints — Address Confirmation Queue
# ---------------------------------------------------------------------------

@app.get("/api/command/address-queue")
def command_address_queue():
    """List cases with unconfirmed addresses for command center review."""
    queue = []
    for cid, c in active_cases.items():
        if not c.get("address_unconfirmed"):
            continue
        ad = c.get("address_details", {})
        if ad.get("confirmed_address") or ad.get("confirmed_by"):
            continue
        p = c.get("patient", {})
        t = c.get("triage", {})
        call_sid = c.get("call_session_id")
        call_active = call_sid and call_sid in call_sessions and call_sessions[call_sid].get("status") not in ("closed", "fraud_terminated")
        queue.append({
            "case_id": cid,
            "created": c.get("created"),
            "patient_summary": f"{p.get('age', '?')}y {p.get('gender', '?')} — {p.get('district', '?')}",
            "complaint": (p.get("complaint") or "")[:100],
            "triage_level": t.get("triage_level", ""),
            "call_session_id": call_sid,
            "call_active": bool(call_active),
        })
    return queue


@app.get("/api/command/address/{case_id}")
def command_address_detail(case_id: str):
    """Full case details + conversation for address review."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    case = active_cases[case_id]
    conversation = []
    call_sid = case.get("call_session_id")
    call_active = False
    if call_sid and call_sid in call_sessions:
        sess = call_sessions[call_sid]
        call_active = sess.get("status") not in ("closed", "fraud_terminated")
        for msg in sess["messages"]:
            if msg["role"] in ("user", "assistant"):
                conversation.append({
                    "role": "caller" if msg["role"] == "user" else "dispatcher",
                    "content": msg["content"],
                })
    return {**case, "conversation": conversation, "call_active": call_active}


@app.post("/api/command/address/{case_id}/confirm-gps")
def command_address_confirm_gps(case_id: str):
    """Staff confirms GPS location is sufficient — no further address needed."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    case = active_cases[case_id]
    ad = case.setdefault("address_details", {})
    ad["confirmed_address"] = "GPS confirmed sufficient"
    ad["confirmed_by"] = "command_staff"
    ad["confirmed_at"] = datetime.now().isoformat()
    case["address_unconfirmed"] = False
    return {"status": "confirmed", "case_id": case_id}


@app.post("/api/command/address/{case_id}/update")
def command_address_update(case_id: str, body: dict):
    """Staff provides a confirmed precise address."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    address = body.get("address", "").strip()
    if not address:
        raise HTTPException(status_code=400, detail="address required")
    case = active_cases[case_id]
    ad = case.setdefault("address_details", {})
    ad["confirmed_address"] = address
    ad["confirmed_by"] = "command_staff"
    ad["confirmed_at"] = datetime.now().isoformat()
    case["address_unconfirmed"] = False
    # Add to post_dispatch_notes for paramedic
    if "post_dispatch_notes" not in case:
        case["post_dispatch_notes"] = []
    case["post_dispatch_notes"].append({
        "caller": "",
        "dispatcher": f"[Command Center] Address confirmed: {address}",
    })
    return {"status": "updated", "case_id": case_id, "address": address}


@app.post("/api/command/address/{case_id}/callback")
def command_address_callback(case_id: str):
    """Mark case as needing a callback to confirm address."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    case = active_cases[case_id]
    case["needs_callback"] = True
    case["callback_requested_at"] = datetime.now().isoformat()
    return {"status": "callback_requested", "case_id": case_id}


@app.post("/api/command/address/{case_id}/takeover")
def command_address_takeover(case_id: str):
    """Command staff takes over active call to confirm address."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    case = active_cases[case_id]
    case["command_takeover"] = True
    case["command_takeover_at"] = datetime.now().isoformat()
    call_sid = case.get("call_session_id")
    if call_sid and call_sid in call_sessions:
        session = call_sessions[call_sid]
        session["status"] = "command_takeover"
        session["messages"].append({
            "role": "system",
            "content": "[SYSTEM: Command center staff has taken over this call to confirm address. Do NOT respond to further messages. Staff will handle the conversation directly.]",
        })
    return {"status": "takeover_active", "case_id": case_id}


# ---------------------------------------------------------------------------
# Command Center Endpoints — Duplicate Incident Queue
# ---------------------------------------------------------------------------

@app.get("/api/command/duplicate-queue")
def command_duplicate_queue():
    """List cases pending duplicate review."""
    queue = []
    for cid, c in active_cases.items():
        if c.get("status") != "pending_duplicate_review":
            continue
        p = c.get("patient", {})
        t = c.get("triage", {})
        dup = c.get("duplicate_match", {})
        queue.append({
            "case_id": cid,
            "created": c.get("created"),
            "patient_summary": f"{p.get('age', '?')}y {p.get('gender', '?')} — {p.get('district', '?')}",
            "complaint": (p.get("complaint") or "")[:100],
            "triage_level": t.get("triage_level", ""),
            "original_case_id": dup.get("original_case_id", ""),
            "distance_m": dup.get("distance_m", 0),
            "similarity_score": dup.get("similarity_score", 0),
        })
    return queue


@app.get("/api/command/duplicate/{case_id}")
def command_duplicate_detail(case_id: str):
    """Full details of new + original case for duplicate review."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    new_case = active_cases[case_id]
    dup_match = new_case.get("duplicate_match", {})
    orig_id = dup_match.get("original_case_id", "")
    original_case = active_cases.get(orig_id, {})

    # Get conversations for both
    def _get_conv(c):
        conv = []
        sid = c.get("call_session_id")
        if sid and sid in call_sessions:
            for msg in call_sessions[sid]["messages"]:
                if msg["role"] in ("user", "assistant"):
                    conv.append({"role": "caller" if msg["role"] == "user" else "dispatcher", "content": msg["content"]})
        return conv

    return {
        "case_id": case_id,
        "status": new_case.get("status"),
        "new_case": {**new_case, "conversation": _get_conv(new_case)},
        "original_case": {**original_case, "conversation": _get_conv(original_case)} if original_case else {},
        "duplicate_match": dup_match,
    }


@app.post("/api/command/duplicate/{case_id}/approve")
def command_duplicate_approve(case_id: str):
    """Different incident — run resource agent now and dispatch."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    case = active_cases[case_id]
    if case.get("status") != "pending_duplicate_review":
        raise HTTPException(status_code=400, detail="Case not pending duplicate review")

    # Run resource agent to dispatch
    patient = case.get("patient", {})
    triage_level = case.get("triage", {}).get("triage_level", "YELLOW")
    patient_lat = case.get("patient_lat", 0)
    patient_lon = case.get("patient_lon", 0)

    try:
        res_raw = state.resource_agent.assign(
            triage_level=triage_level,
            patient_lat=patient_lat,
            patient_lon=patient_lon,
        )
        team_recs = [
            TeamRec(
                team_id=r.team_id, station_name=r.station_name,
                distance_km=r.distance_km, eta_min=r.eta_min,
                match_score=r.match_score, workload_score=r.workload_score,
                capability=r.capability, reasoning=r.reasoning,
            )
            for r in res_raw.recommendations
        ]
        resource_out = ResourceOutput(
            primary_team=res_raw.primary_team,
            primary_eta_min=res_raw.primary_eta_min,
            reasoning=res_raw.reasoning,
            recommendations=team_recs,
        )
        case["resource"] = resource_out.model_dump()
    except Exception as e:
        case["resource"] = {"primary_team": "ERROR", "reasoning": str(e), "recommendations": []}

    case["status"] = "dispatched"
    case["duplicate_suspected"] = False
    case["approved_by"] = "command_staff"
    case["approved_at"] = datetime.now().isoformat()
    return {"status": "dispatched", "case_id": case_id, "resource": case.get("resource")}


@app.post("/api/command/duplicate/{case_id}/merge")
def command_duplicate_merge(case_id: str):
    """Same incident — add patient to original case, close duplicate."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    new_case = active_cases[case_id]
    if new_case.get("status") != "pending_duplicate_review":
        raise HTTPException(status_code=400, detail="Case not pending duplicate review")
    dup_match = new_case.get("duplicate_match", {})
    orig_id = dup_match.get("original_case_id", "")
    if orig_id not in active_cases:
        raise HTTPException(status_code=400, detail="Original case not found")

    original = active_cases[orig_id]

    # Initialize patients list on original if needed
    if "patients" not in original:
        orig_patient = original.get("patient", {})
        original["patients"] = [{
            "patient_data": orig_patient,
            "triage_level": original.get("triage", {}).get("triage_level", "YELLOW"),
            "transport_mode": "stretcher",
            "added_from_case": orig_id,
            "added_at": original.get("created"),
            "description": orig_patient.get("complaint", ""),
            "age": orig_patient.get("age"),
            "gender": orig_patient.get("gender"),
        }]

    # Add new patient
    new_patient = new_case.get("patient", {})
    original["patients"].append({
        "patient_data": new_patient,
        "triage_level": new_case.get("triage", {}).get("triage_level", "YELLOW"),
        "transport_mode": None,  # Will be set by recalculate
        "added_from_case": case_id,
        "added_at": datetime.now().isoformat(),
        "description": new_patient.get("complaint", ""),
        "age": new_patient.get("age"),
        "gender": new_patient.get("gender"),
    })

    # Recalculate ambulance needs
    _recalculate_ambulance_needs(orig_id)

    # Close duplicate
    new_case["status"] = "closed_duplicate"
    new_case["merged_into"] = orig_id
    new_case["merged_at"] = datetime.now().isoformat()

    return {
        "status": "merged",
        "case_id": case_id,
        "merged_into": orig_id,
        "patients_count": len(original.get("patients", [])),
        "teams_needed": original.get("teams_needed", 1),
        "additional_teams_needed": original.get("additional_teams_needed", 0),
    }


@app.post("/api/command/duplicate/{case_id}/close")
def command_duplicate_close(case_id: str):
    """Confirmed duplicate, no action needed — close."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    case = active_cases[case_id]
    case["status"] = "closed_duplicate"
    case["closed_at"] = datetime.now().isoformat()
    case["closed_by"] = "command_staff"
    return {"status": "closed_duplicate", "case_id": case_id}


# ---------------------------------------------------------------------------
# Command Center Endpoints — Multi-Patient Incident Management
# ---------------------------------------------------------------------------

@app.post("/api/command/incident/{case_id}/add-patient")
def command_add_patient(case_id: str, body: dict):
    """Manually add a patient to a multi-patient incident."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    triage_level = body.get("triage_level", "GREEN")
    if triage_level not in ("RED", "YELLOW", "GREEN"):
        raise HTTPException(status_code=400, detail="triage_level must be RED, YELLOW, or GREEN")

    case = active_cases[case_id]

    # Initialize patients list if needed
    if "patients" not in case:
        orig_patient = case.get("patient", {})
        case["patients"] = [{
            "patient_data": orig_patient,
            "triage_level": case.get("triage", {}).get("triage_level", "YELLOW"),
            "transport_mode": "stretcher",
            "added_from_case": case_id,
            "added_at": case.get("created"),
            "description": orig_patient.get("complaint", ""),
            "age": orig_patient.get("age"),
            "gender": orig_patient.get("gender"),
        }]

    case["patients"].append({
        "patient_data": {
            "complaint": body.get("description", ""),
            "age": body.get("age"),
            "gender": body.get("gender"),
        },
        "triage_level": triage_level,
        "transport_mode": None,
        "added_from_case": None,
        "added_at": datetime.now().isoformat(),
        "description": body.get("description", ""),
        "age": body.get("age"),
        "gender": body.get("gender"),
    })

    _recalculate_ambulance_needs(case_id)

    return {
        "status": "patient_added",
        "case_id": case_id,
        "patients_count": len(case.get("patients", [])),
        "teams_needed": case.get("teams_needed", 1),
        "additional_teams_needed": case.get("additional_teams_needed", 0),
    }


@app.post("/api/command/incident/{case_id}/dispatch-additional")
def command_dispatch_additional(case_id: str):
    """Dispatch additional ambulance teams for multi-patient incident."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    case = active_cases[case_id]
    additional = case.get("additional_teams_needed", 0)
    if additional <= 0:
        raise HTTPException(status_code=400, detail="No additional teams needed")

    patient_lat = case.get("patient_lat", 0)
    patient_lon = case.get("patient_lon", 0)
    triage_level = case.get("triage", {}).get("triage_level", "YELLOW")

    # Get already-assigned team IDs to exclude
    existing_teams = set()
    resource = case.get("resource", {})
    for rec in resource.get("recommendations", []):
        existing_teams.add(rec.get("team_id"))

    try:
        res_raw = state.resource_agent.assign(
            triage_level=triage_level,
            patient_lat=patient_lat,
            patient_lon=patient_lon,
        )
        # Filter out already-assigned teams
        new_recs = [r for r in res_raw.recommendations if r.team_id not in existing_teams]
        needed = min(additional, len(new_recs))
        dispatched_teams = new_recs[:needed]

        # Add to case resource recommendations
        existing_recs = resource.get("recommendations", [])
        for r in dispatched_teams:
            existing_recs.append({
                "team_id": r.team_id, "station_name": r.station_name,
                "distance_km": r.distance_km, "eta_min": r.eta_min,
                "match_score": r.match_score, "workload_score": r.workload_score,
                "capability": r.capability, "reasoning": f"Additional dispatch for multi-patient incident",
            })
        case["resource"]["recommendations"] = existing_recs
        case["additional_teams_needed"] = max(0, additional - needed)

        return {
            "status": "additional_dispatched",
            "case_id": case_id,
            "teams_dispatched": needed,
            "remaining_needed": case["additional_teams_needed"],
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Resource agent failed: {e}")


# ---------------------------------------------------------------------------
# Phase 2 Pipeline — Hospital Router (paramedic field assessment)
# ---------------------------------------------------------------------------
FIELD_EXTRACTION_PROMPT = """You are an AI extracting structured vital signs from a paramedic's verbal field report.

Extract ONLY the values explicitly mentioned. Return a JSON object with these fields (include only fields mentioned):
- "bp": blood pressure as "systolic/diastolic" (e.g. "140/90")
- "hr": heart rate as integer
- "spo2": oxygen saturation as integer
- "glucose": blood glucose as integer
- "temp": temperature as float
- "rr": respiratory rate as integer
- "consciousness": one of "Alert", "Verbal Response", "Pain Response", "Unresponsive"
- "pupils": one of "Equal/Reactive", "Dilated", "Pinpoint", "Unequal"
- "skin": one of "Normal", "Diaphoretic", "Cyanotic", "Pale"
- "notes": any additional observations

Examples:
- "tension 140 over 90, pulse 110" → {"bp": "140/90", "hr": 110}
- "saturation 94, respiratory rate 22, patient is diaphoretic" → {"spo2": 94, "rr": 22, "skin": "Diaphoretic"}
- "blood pressure 160 over 100, heart rate 95, glucose 180" → {"bp": "160/100", "hr": 95, "glucose": 180}

Respond with ONLY the JSON object, nothing else."""


def _extract_field_vitals(transcript: str) -> dict:
    """Use MedGemma to extract structured vitals from paramedic verbal report."""
    client = _get_llm_client()
    resp = client.chat.completions.create(
        model=MEDGEMMA_MODEL,
        messages=[
            {"role": "system", "content": FIELD_EXTRACTION_PROMPT},
            {"role": "user", "content": transcript},
        ],
        max_tokens=256,
        temperature=0.1,
    )
    raw = resp.choices[0].message.content.strip()
    if "```" in raw:
        match = re.search(r"```(?:json)?\s*\n?(.*?)```", raw, re.DOTALL)
        if match:
            raw = match.group(1).strip()
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return {}


@app.post("/api/dispatch/phase2", response_model=Phase2Response)
def dispatch_phase2(inp: Phase2Input):
    """Phase 2: Paramedic submits field vitals → Hospital Router runs."""
    pipeline_start = time.time()

    if inp.case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")

    case = active_cases[inp.case_id]

    # Determine effective triage level
    effective_triage = case["triage"]["triage_level"]
    if inp.triage_override:
        if inp.triage_override.new_level in ("RED", "YELLOW", "GREEN", "BLACK"):
            effective_triage = inp.triage_override.new_level

    # Use case GPS
    patient_lat = case["patient_lat"]
    patient_lon = case["patient_lon"]

    # Run Hospital Router
    icd10_code = case["triage"]["icd10_code"]
    icd10_name = case["triage"]["icd10_name"]
    hosp_raw = state.hospital_agent.route(
        triage_level=effective_triage,
        icd10_code=icd10_code,
        icd10_name=icd10_name,
        patient_lat=patient_lat,
        patient_lon=patient_lon,
    )
    hosp_recs = [
        HospitalRec(
            name=r.name,
            distance_km=r.distance_km,
            eta_min=r.estimated_transport_min,
            match_score=r.match_score,
            reasoning=r.reasoning,
            status_warnings=r.status_warnings,
        )
        for r in hosp_raw.recommendations
    ]
    hospital_out = HospitalOutput(
        primary_hospital=hosp_raw.primary_hospital,
        reasoning=hosp_raw.reasoning,
        recommendations=hosp_recs,
    )

    pipeline_time = time.time() - pipeline_start

    # Update case record
    case["phase2"] = {
        "field_vitals": inp.field_vitals.model_dump(),
        "triage_override": inp.triage_override.model_dump() if inp.triage_override else None,
        "effective_triage_level": effective_triage,
        "hospital": hospital_out.model_dump(),
        "completed": datetime.now().isoformat(),
    }
    case["status"] = "hospital_routed"

    return Phase2Response(
        case_id=inp.case_id,
        effective_triage_level=effective_triage,
        hospital=hospital_out,
        pipeline_time_sec=round(pipeline_time, 3),
    )


@app.post("/api/cases/{case_id}/select-hospital")
def select_hospital(case_id: str, body: dict):
    """Paramedic confirms hospital choice."""
    if case_id not in active_cases:
        raise HTTPException(status_code=404, detail="Case not found")
    hospital_name = body.get("hospital_name", "")
    if not hospital_name:
        raise HTTPException(status_code=400, detail="hospital_name required")
    case = active_cases[case_id]
    case["status"] = "transported"
    case["selected_hospital"] = hospital_name
    case["transport_started"] = datetime.now().isoformat()
    return {"status": "ok", "case_id": case_id, "hospital": hospital_name}


@app.post("/api/field/voice")
def field_voice(audio: UploadFile = File(...)):
    """Voice-to-vitals extraction for paramedic field report."""
    if state.asr_pipeline is None:
        raise HTTPException(status_code=503, detail="MedASR not loaded")

    try:
        audio_bytes = audio.file.read()
    except Exception:
        raise HTTPException(status_code=400, detail="Failed to read audio upload")

    try:
        transcript = _transcribe_audio(audio_bytes)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Transcription failed: {e}")

    if not transcript:
        raise HTTPException(status_code=400, detail="Could not detect speech")

    # Extract vitals from transcript
    try:
        extracted = _extract_field_vitals(transcript)
    except Exception:
        extracted = {}

    return {"transcript": transcript, "extracted_vitals": extracted}


# ---------------------------------------------------------------------------
# Disaster Mode — Endpoints & Logic
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Disaster Mode — Zone, Escalation, Clustering, Collection Points, Smart Dispatch
# ---------------------------------------------------------------------------

def _assign_team_zones():
    """Assign geographic zones to teams across Istanbul.

    Zone A: European core (lon < 28.95) — densest urban area
    Zone B: European outer (lon 28.95–29.05) — suburban European + Bosphorus
    Zone C: Asian side (lon >= 29.05) — Anatolian side
    Flex: 10% of teams from each region, freed for cross-zone dispatch
    """
    zone_bins = {"A": [], "B": [], "C": []}
    for tid, team in disaster_resource_pool.items():
        lon = team.get("lon", 29.0)
        if lon < 28.95:
            zone_bins["A"].append(tid)
        elif lon < 29.05:
            zone_bins["B"].append(tid)
        else:
            zone_bins["C"].append(tid)

    counts = {"A": 0, "B": 0, "C": 0, "flex": 0}
    for zone, tids in zone_bins.items():
        flex_count = max(1, int(len(tids) * 0.1))
        for i, tid in enumerate(tids):
            if i < len(tids) - flex_count:
                disaster_resource_pool[tid]["zone"] = zone
                counts[zone] += 1
            else:
                disaster_resource_pool[tid]["zone"] = "flex"
                counts["flex"] += 1

    disaster_state["zone_distribution"] = counts


def _calculate_time_escalation(entry: dict) -> float:
    """Calculate time-based priority escalation bonus."""
    if entry.get("status") != "waiting":
        return entry.get("time_escalation_bonus", 0.0)
    created_str = entry.get("created_at")
    if not created_str:
        return 0.0
    try:
        created = datetime.fromisoformat(created_str)
    except Exception:
        return 0.0
    elapsed_min = (datetime.now() - created).total_seconds() / 60.0
    triage = entry.get("triage_level", "GREEN")
    if triage == "RED":
        bonus = (elapsed_min / 5.0) * 10.0
    elif triage == "YELLOW":
        bonus = (elapsed_min / 10.0) * 5.0
    elif triage == "GREEN":
        bonus = (elapsed_min / 15.0) * 2.0
    else:  # BLACK
        bonus = 0.0
    return min(bonus, 50.0)


def _recalculate_effective_priorities():
    """Recalculate escalated_priority for all waiting entries."""
    for entry in disaster_queue:
        if entry.get("status") == "waiting":
            bonus = _calculate_time_escalation(entry)
            entry["time_escalation_bonus"] = round(bonus, 1)
            entry["escalated_priority"] = round(entry.get("priority_score", 0) + bonus, 1)


def _find_nearby_cluster(lat: float, lon: float, radius_m: float = 200) -> Optional[dict]:
    """Find an existing non-completed queue entry within radius_m meters."""
    radius_km = radius_m / 1000.0
    for entry in disaster_queue:
        if entry.get("status") in ("completed", "cancelled"):
            continue
        entry_lat = entry.get("caller_lat", 0)
        entry_lon = entry.get("caller_lon", 0)
        if entry_lat and entry_lon:
            dist = _haversine_km(lat, lon, entry_lat, entry_lon)
            if dist <= radius_km:
                return entry
    return None


def _find_duplicate_incident(lat: float, lon: float, complaint: str,
                              radius_m: float = 300, window_minutes: int = 60) -> Optional[dict]:
    """Find a potential duplicate incident among active normal-mode cases."""
    now = datetime.now()
    radius_km = radius_m / 1000.0
    for cid, c in active_cases.items():
        if c.get("status") not in ("dispatched", "en_route"):
            continue
        if c.get("duplicate_suspected") or c.get("status") in ("closed_duplicate", "pending_duplicate_review"):
            continue
        created = c.get("created", "")
        try:
            created_dt = datetime.fromisoformat(created)
        except (ValueError, TypeError):
            continue
        if (now - created_dt).total_seconds() > window_minutes * 60:
            continue
        c_lat = c.get("patient_lat", 0)
        c_lon = c.get("patient_lon", 0)
        if not c_lat or not c_lon:
            continue
        dist_km = _haversine_km(lat, lon, c_lat, c_lon)
        if dist_km > radius_km:
            continue
        c_complaint = c.get("patient", {}).get("complaint", "")
        sim = _text_similarity(complaint, c_complaint)
        if sim >= 0.4:
            return {
                "original_case_id": cid,
                "distance_m": round(dist_km * 1000, 1),
                "similarity_score": round(sim, 3),
            }
    return None


def _recalculate_ambulance_needs(case_id: str) -> None:
    """Recalculate ambulance needs for a multi-patient case.

    Rules:
    - Each RED/YELLOW patient needs a stretcher → 1 ambulance per patient
    - Each GREEN patient can sit → shares ambulance with a RED/YELLOW (1 seated per ambulance)
    - Overflow GREEN patients get their own ambulance
    - Minimum 1 ambulance always
    """
    if case_id not in active_cases:
        return
    case = active_cases[case_id]
    patients = case.get("patients", [])
    if not patients:
        case["teams_needed"] = 1
        case["additional_teams_needed"] = 0
        return

    red_yellow = [p for p in patients if p.get("triage_level") in ("RED", "YELLOW")]
    green = [p for p in patients if p.get("triage_level") == "GREEN"]

    # Each RED/YELLOW gets stretcher
    for p in red_yellow:
        p["transport_mode"] = "stretcher"

    # GREEN patients share with RED/YELLOW (1 seated per ambulance)
    shared_count = min(len(green), len(red_yellow))
    for i, p in enumerate(green):
        if i < shared_count:
            p["transport_mode"] = "seated_shared"
        else:
            p["transport_mode"] = "seated_own_ambulance"

    remaining_green = max(0, len(green) - len(red_yellow))
    teams_needed = max(1, len(red_yellow) + math.ceil(remaining_green) if remaining_green > 0 else len(red_yellow))
    if teams_needed == 0:
        teams_needed = max(1, math.ceil(len(green)))

    # Count already assigned teams
    existing_teams = 1  # Original dispatch
    resource = case.get("resource", {})
    if resource and resource.get("recommendations"):
        existing_teams = len(resource["recommendations"])

    case["teams_needed"] = teams_needed
    case["additional_teams_needed"] = max(0, teams_needed - existing_teams)


def _text_similarity(keywords_a: str, keywords_b: str) -> float:
    """Set intersection / max set size on split words."""
    set_a = set(keywords_a.lower().split())
    set_b = set(keywords_b.lower().split())
    if not set_a and not set_b:
        return 1.0
    max_size = max(len(set_a), len(set_b))
    if max_size == 0:
        return 1.0
    return len(set_a & set_b) / max_size


def _merge_into_cluster(existing_entry: dict, new_report: dict) -> dict:
    """Merge a new report into an existing queue entry cluster."""
    existing_entry["is_cluster"] = True
    existing_entry["report_ids"].append(new_report["report_id"])
    existing_entry["caller_count"] = existing_entry.get("caller_count", 1) + 1

    new_victims = new_report.get("num_victims", 1)
    existing_entry["cluster_victim_count"] = existing_entry.get("cluster_victim_count", existing_entry.get("num_victims", 1)) + new_victims
    existing_entry["num_victims"] = existing_entry["cluster_victim_count"]

    existing_entry["teams_needed"] = min(math.ceil(existing_entry["cluster_victim_count"] / 5), 5)

    # Weighted average of coordinates
    old_count = existing_entry["caller_count"] - 1
    new_lat = new_report.get("lat", existing_entry.get("caller_lat", 0))
    new_lon = new_report.get("lon", existing_entry.get("caller_lon", 0))
    existing_entry["caller_lat"] = (existing_entry.get("caller_lat", 0) * old_count + new_lat) / existing_entry["caller_count"]
    existing_entry["caller_lon"] = (existing_entry.get("caller_lon", 0) * old_count + new_lon) / existing_entry["caller_count"]

    # Recalculate priority with updated victim count
    existing_entry["priority_score"] = _calculate_disaster_priority(
        existing_entry["triage_level"],
        existing_entry.get("urgency_score", 5),
        existing_entry.get("patient_data", {}),
        existing_entry["caller_lat"],
        existing_entry["caller_lon"],
        existing_entry["cluster_victim_count"],
    )
    existing_entry["escalated_priority"] = existing_entry["priority_score"] + existing_entry.get("time_escalation_bonus", 0)

    return existing_entry


def _generate_collection_points() -> list:
    """Generate collection points from all major districts across Istanbul."""
    points = []
    for district, (dlat, dlon) in DISTRICT_COORDS.items():
        points.append({
            "district": district,
            "name": f"{district} Collection Point",
            "lat": dlat,
            "lon": dlon,
        })
    points.sort(key=lambda p: p["district"])
    return points


def _find_nearest_collection_point(lat: float, lon: float) -> Optional[dict]:
    """Find the nearest collection point to given coordinates."""
    cps = disaster_state.get("collection_points", [])
    if not cps:
        return None
    best = None
    best_dist = float("inf")
    for cp in cps:
        dist = _haversine_km(lat, lon, cp["lat"], cp["lon"])
        if dist < best_dist:
            best_dist = dist
            best = {**cp, "distance_km": round(dist, 2)}
    return best


def _get_entry_zone(entry: dict) -> str:
    """Determine which zone a queue entry belongs to based on geographic location."""
    lon = entry.get("caller_lon", 29.0)
    if lon < 28.95:
        return "A"  # European core
    elif lon < 29.05:
        return "B"  # European outer / Bosphorus
    else:
        return "C"  # Asian side


def _make_queue_entry(
    queue_id: str, triage_level: str, urgency_score: int,
    complaint: str, district: str, num_victims: int,
    caller_lat: float, caller_lon: float, patient_data: dict,
    session_id: Optional[str] = None, source: str = "call",
    report_id: Optional[str] = None,
) -> dict:
    """Create a standardized queue entry with all v2 fields."""
    priority = _calculate_disaster_priority(
        triage_level, urgency_score, patient_data,
        caller_lat, caller_lon, num_victims,
    )
    return {
        "queue_id": queue_id,
        "priority_score": priority,
        "triage_level": triage_level,
        "urgency_score": urgency_score,
        "patient_data": patient_data,
        "complaint": complaint,
        "district": district,
        "num_victims": num_victims,
        "caller_lat": caller_lat,
        "caller_lon": caller_lon,
        "status": "waiting",
        "assigned_team": None,
        "created_at": datetime.now().isoformat(),
        "dispatched_at": None,
        "session_id": session_id,
        "source": source,
        # Cluster fields
        "is_cluster": False,
        "report_ids": [report_id] if report_id else [],
        "cluster_victim_count": num_victims,
        "caller_count": 1,
        "teams_needed": min(math.ceil(num_victims / 5), 5) if num_victims > 0 else 1,
        "assigned_teams": [],
        # Escalation fields
        "escalated_priority": priority,
        "time_escalation_bonus": 0.0,
        # Collection point
        "auto_response": None,
    }


DISASTER_DISPATCHER_PROMPT = """You are a 112 emergency dispatcher in DISASTER MODE. A mass casualty event is happening. You must triage callers FAST.

RULES:
1. English only. Be calm but urgent.
2. Ask at most 2-3 questions total. You need: how many injured, are any unconscious/not breathing, are you trapped?
3. After 2-3 exchanges, output triage JSON immediately. Do NOT delay.
4. No fraud detection in disaster mode — every call is real.
5. If caller reports critical injuries immediately, output JSON after the FIRST exchange.

When ready, output EXACTLY this JSON:
```json
{"disaster_triage": true, "complaint": "<summary>", "num_victims": <int>, "consciousness": "Alert" or "Unresponsive", "trapped": true/false, "breathing_issues": true/false, "keywords": "<critical keywords>", "district": "<DISTRICT>", "age": <int or 0>, "gender": "Male" or "Female", "additional": "<extra>"}
```

Keep responses SHORT — 1 sentence max per question."""


def _calculate_disaster_priority(
    triage_level: str,
    urgency_score: int,
    patient_data: dict,
    caller_lat: float,
    caller_lon: float,
    num_victims: int,
) -> float:
    """Calculate disaster priority score (0-100). Higher = more urgent."""
    # Base: urgency_score * 10 (0-100)
    base = min(urgency_score, 10) * 10

    # Triage level multiplier
    multipliers = {"RED": 1.0, "YELLOW": 0.7, "GREEN": 0.3, "BLACK": 0.1}
    multiplier = multipliers.get(triage_level, 0.5)
    score = base * multiplier

    # Multiple victims bonus: +15 per extra victim, cap +45
    if num_victims > 1:
        score += min((num_victims - 1) * 15, 45)

    # Keyword bonuses
    keywords = patient_data.get("keywords", "") + " " + patient_data.get("complaint", "")
    kw_lower = keywords.lower()
    if "not breathing" in kw_lower or "breathing" in kw_lower:
        score += 10
    if "trapped" in kw_lower:
        score += 10
    if "unconscious" in kw_lower or "unresponsive" in kw_lower:
        score += 10

    return round(min(score, 100), 1)


def _assign_team_to_entry(entry: dict, team_id: str):
    """Assign a single team to a queue entry."""
    team = disaster_resource_pool[team_id]
    if entry["status"] == "waiting":
        entry["status"] = "dispatched"
    entry["assigned_team"] = team_id
    entry["assigned_teams"].append(team_id)
    entry["dispatched_at"] = datetime.now().isoformat()

    team["status"] = "dispatched"
    team["assigned_case"] = entry["queue_id"]
    team["dispatched_at"] = datetime.now().isoformat()

    # Start on-duty timer for disaster dispatch
    _mark_team_dispatched(team_id, entry["queue_id"], mode="disaster")


def _score_team_for_entry(team: dict, entry: dict, distance: float) -> float:
    """Score a team for a specific entry. Higher = better match."""
    score = (100.0 - min(distance, 100.0)) * dispatch_config["distance_weight"]

    # Zone preference: same zone +20, adjacent +10, flex +5
    entry_zone = _get_entry_zone(entry)
    team_zone = team.get("zone", "flex")
    zone_order = ["A", "B", "C"]
    if team_zone == entry_zone:
        score += 20
    elif team_zone == "flex":
        score += 5
    elif team_zone in zone_order and entry_zone in zone_order:
        diff = abs(zone_order.index(team_zone) - zone_order.index(entry_zone))
        if diff == 1:
            score += 10

    # ALS bonus for RED
    if entry.get("triage_level") == "RED" and team.get("capability") == "ALS":
        score += 15

    return score


# ---------------------------------------------------------------------------
# Team on-duty timer functions
# ---------------------------------------------------------------------------
def _mark_team_dispatched(team_id: str, case_id: str, mode: str):
    """Mark a team as dispatched and start on-duty timer."""
    with team_tracker_lock:
        if team_id in team_status_tracker:
            team_status_tracker[team_id]["status"] = "dispatched"
            team_status_tracker[team_id]["assigned_case"] = case_id
            team_status_tracker[team_id]["dispatched_at"] = datetime.now().isoformat()
            team_status_tracker[team_id]["mode"] = mode
        # Mark unavailable in base teams so _score_team() skips it
        for t in state.resource_agent.teams:
            if t.get("team_id") == team_id:
                t["available"] = False
                break
    _start_duty_timer(team_id, mode)


def _start_duty_timer(team_id: str, mode: str):
    """Start an on-duty timer for a dispatched team."""
    cfg = dispatch_config
    sim_minutes = random.randint(cfg["duty_min_minutes"], cfg["duty_max_minutes"])
    real_seconds = (sim_minutes * 60) / cfg["time_multiplier"]

    with team_tracker_lock:
        # Cancel existing timer if any
        old_timer = team_duty_timers.get(team_id)
        if old_timer:
            old_timer.cancel()

        t = threading.Timer(real_seconds, _on_duty_timer_expired, [team_id])
        t.daemon = True
        team_duty_timers[team_id] = t

        if team_id in team_status_tracker:
            team_status_tracker[team_id]["timer_expires_at"] = (
                datetime.now().timestamp() + real_seconds
            )
            team_status_tracker[team_id]["timer_duration_sim_min"] = sim_minutes

        t.start()


def _on_duty_timer_expired(team_id: str):
    """Timer callback — team finishes on-duty, returns to available."""
    freed_mode = None
    case_id = None

    with team_tracker_lock:
        tracker = team_status_tracker.get(team_id)
        if tracker:
            case_id = tracker.get("assigned_case")
            freed_mode = tracker.get("mode")
            tracker["status"] = "available"
            tracker["assigned_case"] = None
            tracker["dispatched_at"] = None
            tracker["mode"] = None
            tracker["timer_expires_at"] = None
            tracker["timer_duration_sim_min"] = None

        # Remove timer ref
        team_duty_timers.pop(team_id, None)

        # Restore availability in base teams
        for t in state.resource_agent.teams:
            if t.get("team_id") == team_id:
                t["available"] = True
                break

    # Handle mode-specific cleanup OUTSIDE the lock (avoids deadlock)
    if freed_mode == "disaster":
        # Update disaster resource pool
        if team_id in disaster_resource_pool:
            disaster_resource_pool[team_id]["status"] = "available"
            disaster_resource_pool[team_id]["assigned_case"] = None
            disaster_resource_pool[team_id]["dispatched_at"] = None
        # Mark case completed
        if case_id:
            for q in disaster_queue:
                if q["queue_id"] == case_id:
                    if team_id in q.get("assigned_teams", []):
                        q["assigned_teams"].remove(team_id)
                    if not q.get("assigned_teams"):
                        q["status"] = "completed"
                    break
        _disaster_auto_dispatch(freed_team_id=team_id)
    elif freed_mode == "normal":
        # Mark normal case completed
        if case_id and case_id in active_cases:
            active_cases[case_id]["status"] = "completed"


def _cancel_duty_timer(team_id: str):
    """Cancel a team's on-duty timer and clear timer fields."""
    with team_tracker_lock:
        timer = team_duty_timers.pop(team_id, None)
        if timer:
            timer.cancel()
        tracker = team_status_tracker.get(team_id)
        if tracker:
            tracker["timer_expires_at"] = None
            tracker["timer_duration_sim_min"] = None


def _cancel_batch_timer():
    """Cancel any active batch timer and reset batch state.

    Called on disaster activation/deactivation to ensure clean slate.
    """
    lock = disaster_batch_state["timer_lock"]
    with lock:
        timer = disaster_batch_state["timer_thread"]
        if timer is not None:
            timer.cancel()
            disaster_batch_state["timer_thread"] = None
        disaster_batch_state["pending_count"] = 0
        disaster_batch_state["first_pending_at"] = None


def _start_batch_timer():
    """Start a daemon Timer for batch_interval_sec.

    Cancels any existing timer first. Must be called while holding timer_lock.
    """
    timer = disaster_batch_state["timer_thread"]
    if timer is not None:
        timer.cancel()
    t = threading.Timer(
        disaster_batch_state["batch_interval_sec"],
        _on_batch_timer_expired,
    )
    t.daemon = True
    disaster_batch_state["timer_thread"] = t
    t.start()


def _on_batch_timer_expired():
    """Timer callback — fires batch if there are pending cases."""
    lock = disaster_batch_state["timer_lock"]
    with lock:
        if disaster_batch_state["pending_count"] == 0:
            disaster_batch_state["timer_thread"] = None
            return
        _fire_batch_dispatch("time_threshold")


def _fire_batch_dispatch(trigger: str):
    """Core batch fire — resets counters, runs global dispatch, logs cycle.

    Must be called while holding timer_lock. Releases lock during dispatch
    to avoid blocking HTTP endpoints, then re-acquires to log the cycle.
    """
    lock = disaster_batch_state["timer_lock"]
    cases_in_batch = disaster_batch_state["pending_count"]
    first_at = disaster_batch_state["first_pending_at"]

    # Reset counters before dispatching
    disaster_batch_state["pending_count"] = 0
    disaster_batch_state["first_pending_at"] = None
    timer = disaster_batch_state["timer_thread"]
    if timer is not None:
        timer.cancel()
    disaster_batch_state["timer_thread"] = None

    # Release lock during heavy dispatch computation
    lock.release()
    try:
        dispatched = _disaster_auto_dispatch()
    finally:
        lock.acquire()

    # Log the batch cycle
    disaster_batch_state["total_batches_fired"] += 1
    batch_number = disaster_batch_state["total_batches_fired"]
    now = datetime.now().isoformat()

    waiting_after = sum(
        1 for q in disaster_queue
        if q["status"] == "waiting" and q.get("auto_response") is None
    )
    available_after = sum(
        1 for t in disaster_resource_pool.values() if t["status"] == "available"
    )

    record = {
        "batch_number": batch_number,
        "trigger": trigger,
        "cases_in_batch": cases_in_batch,
        "dispatched_count": dispatched,
        "first_pending_at": first_at,
        "fired_at": now,
        "waiting_after": waiting_after,
        "available_teams_after": available_after,
    }
    disaster_batch_state["batch_log"].append(record)
    # Keep only last 100 records
    if len(disaster_batch_state["batch_log"]) > 100:
        disaster_batch_state["batch_log"] = disaster_batch_state["batch_log"][-100:]


def _batch_enqueue_case():
    """Called when a new case enters the disaster queue.

    Increments pending counter, starts timer on first case, fires batch
    immediately if count threshold is met.
    """
    lock = disaster_batch_state["timer_lock"]
    with lock:
        disaster_batch_state["pending_count"] += 1

        # First case in this batch window — record timestamp and start timer
        if disaster_batch_state["pending_count"] == 1:
            disaster_batch_state["first_pending_at"] = datetime.now().isoformat()
            _start_batch_timer()

        # Check count threshold
        if disaster_batch_state["pending_count"] >= disaster_batch_state["batch_size"]:
            _fire_batch_dispatch("count_threshold")


def _disaster_auto_dispatch(freed_team_id: str = None) -> int:
    """Smart auto-dispatch with zone awareness and nearest-available logic.

    Mode 1 (freed_team_id provided): Find best case for this specific team.
    Mode 2 (freed_team_id=None): Global matching for all waiting entries.
    """
    _recalculate_effective_priorities()
    dispatched_count = 0

    # Filter out self_evacuate from waiting list
    waiting = [
        q for q in disaster_queue
        if q["status"] == "waiting" and q.get("auto_response") is None
    ]
    # Also include dispatched entries that need more teams (clusters)
    needs_more_teams = [
        q for q in disaster_queue
        if q["status"] == "dispatched"
        and q.get("teams_needed", 1) > len(q.get("assigned_teams", []))
    ]
    waiting.extend(needs_more_teams)
    waiting.sort(key=lambda q: q.get("escalated_priority", q.get("priority_score", 0)), reverse=True)

    if freed_team_id and freed_team_id in disaster_resource_pool:
        # Mode 1: Team freed — find best case within expanding radius
        team = disaster_resource_pool[freed_team_id]
        if team["status"] != "available":
            return 0

        best_entry = None
        best_score = -1

        for radius in [5, 10, 15, 9999]:
            for entry in waiting:
                dist = _haversine_km(
                    team.get("lat", 0), team.get("lon", 0),
                    entry.get("caller_lat", 0), entry.get("caller_lon", 0),
                )
                if dist > radius:
                    continue
                score = _score_team_for_entry(team, entry, dist)
                # Weight by escalated priority
                score += entry.get("escalated_priority", 0) * 0.5
                if score > best_score:
                    best_score = score
                    best_entry = entry
            if best_entry:
                break

        if best_entry:
            _assign_team_to_entry(best_entry, freed_team_id)
            dispatched_count = 1
    else:
        # Mode 2: Global matching
        for entry in waiting:
            available_teams = [
                (tid, t) for tid, t in disaster_resource_pool.items()
                if t["status"] == "available"
            ]
            if not available_teams:
                break

            # How many more teams does this entry need?
            teams_assigned = len(entry.get("assigned_teams", []))
            teams_needed = entry.get("teams_needed", 1) - teams_assigned
            if teams_needed <= 0:
                continue

            # Score all available teams for this entry
            scored_teams = []
            for tid, team in available_teams:
                dist = _haversine_km(
                    entry.get("caller_lat", 0), entry.get("caller_lon", 0),
                    team.get("lat", 0), team.get("lon", 0),
                )
                score = _score_team_for_entry(team, entry, dist)
                scored_teams.append((tid, score))

            scored_teams.sort(key=lambda x: x[1], reverse=True)

            for tid, _ in scored_teams[:teams_needed]:
                _assign_team_to_entry(entry, tid)
                dispatched_count += 1

    return dispatched_count


@app.post("/api/disaster/activate")
def disaster_activate(body: dict):
    """Activate city-wide disaster mode."""
    dtype = body.get("disaster_type", "earthquake")

    # Cancel any lingering batch timer from previous session
    _cancel_batch_timer()

    disaster_state["active"] = True
    disaster_state["disaster_type"] = dtype
    disaster_state["activated_at"] = datetime.now().isoformat()

    # Clear queue and reports
    disaster_queue.clear()
    disaster_reports.clear()

    # Initialize resource pool from loaded teams
    disaster_resource_pool.clear()
    if hasattr(state, "resource_agent") and state.resource_agent.teams:
        for team in state.resource_agent.teams:
            tid = team.get("team_id", "")
            if not tid:
                continue
            disaster_resource_pool[tid] = {
                "team_id": tid,
                "status": "available",
                "capability": team.get("capability", "BLS"),
                "station_name": team.get("station_name", ""),
                "lat": team.get("lat", 0),
                "lon": team.get("lon", 0),
                "assigned_case": None,
                "dispatched_at": None,
                "zone": "",
            }

    # Assign geographic zones to teams
    _assign_team_zones()

    # Generate collection points across all districts
    disaster_state["collection_points"] = _generate_collection_points()

    return {
        "status": "activated",
        "disaster_type": dtype,
        "teams_available": len(disaster_resource_pool),
        "zone_distribution": disaster_state["zone_distribution"],
        "collection_points": len(disaster_state["collection_points"]),
    }


@app.post("/api/disaster/deactivate")
def disaster_deactivate():
    """Deactivate disaster mode and return summary."""
    summary = {
        "total_calls": len(disaster_queue),
        "dispatched": sum(1 for q in disaster_queue if q["status"] == "dispatched"),
        "completed": sum(1 for q in disaster_queue if q["status"] == "completed"),
        "waiting": sum(1 for q in disaster_queue if q["status"] == "waiting"),
        "duration_sec": None,
    }
    if disaster_state.get("activated_at"):
        try:
            activated = datetime.fromisoformat(disaster_state["activated_at"])
            summary["duration_sec"] = round((datetime.now() - activated).total_seconds())
        except Exception:
            pass

    # Cancel batch timer before clearing state
    _cancel_batch_timer()

    # Cancel all disaster-mode duty timers
    with team_tracker_lock:
        for tid, tracker in team_status_tracker.items():
            if tracker.get("mode") == "disaster":
                timer = team_duty_timers.pop(tid, None)
                if timer:
                    timer.cancel()
                tracker["status"] = "available"
                tracker["assigned_case"] = None
                tracker["dispatched_at"] = None
                tracker["mode"] = None
                tracker["timer_expires_at"] = None
                tracker["timer_duration_sim_min"] = None
        # Restore base team availability for disaster teams
        for t in state.resource_agent.teams:
            t["available"] = True

    disaster_state["active"] = False
    disaster_state["disaster_type"] = None
    disaster_state["activated_at"] = None
    disaster_state["collection_points"] = []
    disaster_state["zone_distribution"] = {"A": 0, "B": 0, "C": 0, "flex": 0}
    disaster_queue.clear()
    disaster_resource_pool.clear()
    disaster_reports.clear()

    return {"status": "deactivated", "summary": summary}


@app.get("/api/disaster/status")
def disaster_status():
    """Get disaster mode status + queue/resource counts."""
    if not disaster_state["active"]:
        return {"active": False}

    return {
        "active": True,
        "disaster_type": disaster_state["disaster_type"],
        "activated_at": disaster_state["activated_at"],
        "total_calls": len(disaster_queue),
        "total_reports": len(disaster_reports),
        "waiting": sum(1 for q in disaster_queue if q["status"] == "waiting" and q.get("auto_response") is None),
        "dispatched": sum(1 for q in disaster_queue if q["status"] == "dispatched"),
        "on_scene": sum(1 for q in disaster_queue if q["status"] == "on_scene"),
        "completed": sum(1 for q in disaster_queue if q["status"] == "completed"),
        "self_evacuate": sum(1 for q in disaster_queue if q["status"] == "self_evacuate"),
        "clusters": sum(1 for q in disaster_queue if q.get("is_cluster")),
        "teams_available": sum(1 for t in disaster_resource_pool.values() if t["status"] == "available"),
        "teams_dispatched": sum(1 for t in disaster_resource_pool.values() if t["status"] == "dispatched"),
        "teams_on_scene": sum(1 for t in disaster_resource_pool.values() if t["status"] == "on_scene"),
        "teams_total": len(disaster_resource_pool),
        "zone_distribution": disaster_state.get("zone_distribution", {}),
        "zone_teams": {
            zone: sum(1 for t in disaster_resource_pool.values() if t.get("zone") == zone and t["status"] == "available")
            for zone in ["A", "B", "C", "flex"]
        },
        "batch_dispatch": {
            "batch_size": disaster_batch_state["batch_size"],
            "batch_interval_sec": disaster_batch_state["batch_interval_sec"],
            "pending_count": disaster_batch_state["pending_count"],
            "first_pending_at": disaster_batch_state["first_pending_at"],
            "total_batches_fired": disaster_batch_state["total_batches_fired"],
            "timer_active": disaster_batch_state["timer_thread"] is not None,
        },
    }


@app.get("/api/disaster/batch-log")
def disaster_batch_log():
    """Return batch dispatch history."""
    return disaster_batch_state["batch_log"]


@app.post("/api/disaster/batch-config")
def disaster_batch_config(body: dict):
    """Update batch_size and batch_interval_sec while disaster mode is active."""
    if not disaster_state["active"]:
        raise HTTPException(status_code=400, detail="Disaster mode is not active")

    new_size = body.get("batch_size")
    new_interval = body.get("batch_interval_sec")

    lock = disaster_batch_state["timer_lock"]
    with lock:
        if new_size is not None:
            new_size = int(new_size)
            if not 1 <= new_size <= 100:
                raise HTTPException(status_code=400, detail="batch_size must be 1-100")
            disaster_batch_state["batch_size"] = new_size

        if new_interval is not None:
            new_interval = float(new_interval)
            if not 5 <= new_interval <= 300:
                raise HTTPException(
                    status_code=400,
                    detail="batch_interval_sec must be 5-300",
                )
            disaster_batch_state["batch_interval_sec"] = new_interval

        # Restart timer if one is currently active (pending cases exist)
        if disaster_batch_state["timer_thread"] is not None:
            _start_batch_timer()

    return {
        "batch_size": disaster_batch_state["batch_size"],
        "batch_interval_sec": disaster_batch_state["batch_interval_sec"],
    }



def _parse_disaster_triage_json(text: str) -> Optional[dict]:
    """Extract disaster_triage JSON from response."""
    match = re.search(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL)
    candidate = match.group(1).strip() if match else None
    if candidate:
        try:
            data = json.loads(candidate)
            if isinstance(data, dict) and data.get("disaster_triage") is True:
                return data
        except (json.JSONDecodeError, ValueError):
            pass
    brace_match = re.search(r"\{[^{}]*\"disaster_triage\"\s*:\s*true[^{}]*\}", text, re.DOTALL)
    if brace_match:
        try:
            data = json.loads(brace_match.group(0))
            if isinstance(data, dict) and data.get("disaster_triage") is True:
                return data
        except (json.JSONDecodeError, ValueError):
            pass
    return None


DISASTER_EXTRACTION_PROMPT = """Based on the disaster call conversation, extract patient info into this JSON:
```json
{"disaster_triage": true, "complaint": "<summary>", "num_victims": <int>, "consciousness": "Alert" or "Unresponsive", "trapped": false, "breathing_issues": false, "keywords": "<critical words>", "district": "<DISTRICT>", "age": 0, "gender": "Male", "additional": ""}
```
Respond with ONLY the JSON block."""




@app.get("/api/disaster/queue")
def disaster_get_queue():
    """Get the full disaster queue sorted by escalated priority."""
    _recalculate_effective_priorities()
    sorted_q = sorted(
        disaster_queue,
        key=lambda q: q.get("escalated_priority", q.get("priority_score", 0)),
        reverse=True,
    )
    return sorted_q


@app.get("/api/disaster/resources")
def disaster_get_resources():
    """Get all teams with current status."""
    return list(disaster_resource_pool.values())


@app.post("/api/disaster/team/{team_id}/status")
def disaster_team_status(team_id: str, body: dict):
    """Update team status. When 'available' → triggers auto-dispatch."""
    if team_id not in disaster_resource_pool:
        raise HTTPException(status_code=404, detail="Team not found")
    new_status = body.get("status", "")
    if new_status not in ("available", "dispatched", "on_scene", "returning"):
        raise HTTPException(status_code=400, detail="Invalid status")

    team = disaster_resource_pool[team_id]
    old_case = team.get("assigned_case")
    team["status"] = new_status

    if new_status == "available":
        # Cancel on-duty timer and update tracker
        _cancel_duty_timer(team_id)
        with team_tracker_lock:
            if team_id in team_status_tracker:
                team_status_tracker[team_id]["status"] = "available"
                team_status_tracker[team_id]["assigned_case"] = None
                team_status_tracker[team_id]["dispatched_at"] = None
                team_status_tracker[team_id]["mode"] = None
            for t in state.resource_agent.teams:
                if t.get("team_id") == team_id:
                    t["available"] = True
                    break
        team["assigned_case"] = None
        team["dispatched_at"] = None
        # Mark old case as completed if it exists
        if old_case:
            for q in disaster_queue:
                if q["queue_id"] == old_case:
                    # Remove this team from assigned_teams
                    if team_id in q.get("assigned_teams", []):
                        q["assigned_teams"].remove(team_id)
                    # Only mark completed if no other teams still assigned
                    if not q.get("assigned_teams"):
                        q["status"] = "completed"
                    break
        # Trigger smart auto-dispatch with freed team
        _disaster_auto_dispatch(freed_team_id=team_id)
    elif new_status == "on_scene":
        # Update tracker status
        with team_tracker_lock:
            if team_id in team_status_tracker:
                team_status_tracker[team_id]["status"] = "on_scene"
        # Update queue entry too
        if team.get("assigned_case"):
            for q in disaster_queue:
                if q["queue_id"] == team["assigned_case"]:
                    q["status"] = "on_scene"
                    break

    return {"team_id": team_id, "status": new_status}


@app.post("/api/disaster/queue/{queue_id}/dispatch")
def disaster_manual_dispatch(queue_id: str, body: dict = None):
    """Manual force-dispatch a queue entry to a specific team."""
    entry = next((q for q in disaster_queue if q["queue_id"] == queue_id), None)
    if not entry:
        raise HTTPException(status_code=404, detail="Queue entry not found")

    if body is None:
        body = {}
    team_id = body.get("team_id")

    if team_id:
        if team_id not in disaster_resource_pool:
            raise HTTPException(status_code=404, detail="Team not found")
        team = disaster_resource_pool[team_id]
        if team["status"] != "available":
            raise HTTPException(status_code=400, detail="Team not available")
    else:
        # Auto-pick nearest available
        available = [(tid, t) for tid, t in disaster_resource_pool.items() if t["status"] == "available"]
        if not available:
            raise HTTPException(status_code=400, detail="No teams available")
        best = min(available, key=lambda x: _haversine_km(
            entry.get("caller_lat", 0), entry.get("caller_lon", 0),
            x[1].get("lat", 0), x[1].get("lon", 0),
        ))
        team_id = best[0]
        team = best[1]

    _assign_team_to_entry(entry, team_id)

    return {"queue_id": queue_id, "team_id": team_id, "status": "dispatched"}


@app.post("/api/disaster/queue/{queue_id}/cancel")
def disaster_cancel_queue(queue_id: str):
    """Remove entry from queue."""
    entry = next((q for q in disaster_queue if q["queue_id"] == queue_id), None)
    if not entry:
        raise HTTPException(status_code=404, detail="Queue entry not found")

    # Free all assigned teams
    for tid in entry.get("assigned_teams", []):
        if tid in disaster_resource_pool:
            disaster_resource_pool[tid]["status"] = "available"
            disaster_resource_pool[tid]["assigned_case"] = None
    if entry.get("assigned_team") and entry["assigned_team"] in disaster_resource_pool:
        team = disaster_resource_pool[entry["assigned_team"]]
        team["status"] = "available"
        team["assigned_case"] = None

    disaster_queue.remove(entry)
    return {"queue_id": queue_id, "status": "cancelled"}




@app.get("/api/disaster/collection-points")
def disaster_collection_points():
    """Return list of collection points for self-evacuate cases."""
    return disaster_state.get("collection_points", [])


# ---------------------------------------------------------------------------
# Simulation Endpoints — Demo all features with precomputed data
# ---------------------------------------------------------------------------

@app.get("/api/simulation/normal/scenarios")
def simulation_scenarios():
    """Return list of 20 simulation scenarios with metadata."""
    return [
        {
            "sim_id": s["sim_id"],
            "title": s["title"],
            "subtitle": s["subtitle"],
            "expected_triage": s["expected_triage"],
            "expected_features": s["expected_features"],
        }
        for s in SIMULATION_SCENARIOS
    ]


@app.post("/api/simulation/normal/run/{sim_id}")
def simulation_run_single(sim_id: str):
    """Run a single simulation scenario by sim_id."""
    scenario = None
    for s in SIMULATION_SCENARIOS:
        if s["sim_id"] == sim_id:
            scenario = s
            break
    if not scenario:
        raise HTTPException(status_code=404, detail=f"Scenario {sim_id} not found")

    # Merge precomputed triage
    PRECOMPUTED_TRIAGE.update(SIMULATION_PRECOMPUTED_TRIAGE)

    p = scenario["patient"]
    patient = PatientInput(**p)
    skip_dup = sim_id == "sim_duplicate_1"
    result = _run_phase1(patient, skip_duplicate_check=skip_dup)

    case_id = result.case_id

    # Post-processing
    _simulation_post_process(sim_id, case_id, scenario)

    return {
        "sim_id": sim_id,
        "case_id": case_id,
        "triage_level": result.triage.triage_level,
        "status": active_cases[case_id]["status"] if case_id in active_cases else "unknown",
    }


@app.post("/api/simulation/normal/run")
def simulation_run_all():
    """Run all 20 simulation scenarios sequentially."""
    # Merge precomputed triage
    PRECOMPUTED_TRIAGE.update(SIMULATION_PRECOMPUTED_TRIAGE)

    results = []
    for scenario in SIMULATION_SCENARIOS:
        sim_id = scenario["sim_id"]
        p = scenario["patient"]
        patient = PatientInput(**p)

        # Duplicate handling
        if sim_id == "sim_duplicate_1":
            skip_dup = True
        elif sim_id == "sim_duplicate_2":
            skip_dup = False
        else:
            skip_dup = False

        result = _run_phase1(patient, skip_duplicate_check=skip_dup)
        case_id = result.case_id

        # Post-processing
        _simulation_post_process(sim_id, case_id, scenario)

        results.append({
            "sim_id": sim_id,
            "case_id": case_id,
            "title": scenario["title"],
            "triage_level": result.triage.triage_level,
            "status": active_cases[case_id]["status"] if case_id in active_cases else "unknown",
            "features": scenario["expected_features"],
        })

    # Build summary
    triage_counts = {"RED": 0, "YELLOW": 0, "GREEN": 0, "BLACK": 0}
    consultant_queue = 0
    address_queue = 0
    duplicate_queue = 0
    multi_patient = 0
    fraud_flagged = 0

    for r in results:
        triage_counts[r["triage_level"]] = triage_counts.get(r["triage_level"], 0) + 1
        cid = r["case_id"]
        if cid in active_cases:
            c = active_cases[cid]
            if c.get("status") == "redirected_to_consultant":
                consultant_queue += 1
            if c.get("address_unconfirmed"):
                address_queue += 1
            if c.get("status") == "pending_duplicate_review":
                duplicate_queue += 1
            if c.get("patients") and len(c["patients"]) > 1:
                multi_patient += 1
            if c.get("fraud", {}).get("is_flagged"):
                fraud_flagged += 1

    return {
        "total": len(results),
        "results": results,
        "summary": {
            **triage_counts,
            "consultant_queue": consultant_queue,
            "address_queue": address_queue,
            "duplicate_queue": duplicate_queue,
            "multi_patient": multi_patient,
            "fraud_flagged": fraud_flagged,
        },
    }


def _simulation_post_process(sim_id: str, case_id: str, scenario: dict):
    """Apply post-processing for simulation-specific features."""
    if case_id not in active_cases:
        return
    case = active_cases[case_id]
    features = scenario.get("expected_features", [])

    # GREEN cases with consultant_redirect → set status
    if "consultant_redirect" in features:
        case["status"] = "redirected_to_consultant"

    # Fraud case → re-check with peak hour and set consultant redirect
    if "fraud_detection" in features:
        call_data = {
            "call_hour": 15,  # Peak hour for fraud detection
            "complaint": scenario["patient"]["complaint"],
            "district": scenario["patient"]["district"],
        }
        fraud_raw = state.fraud_agent.check(call_data)
        case["fraud"] = {
            "legitimacy_score": fraud_raw.legitimacy_score,
            "risk_level": fraud_raw.risk_level,
            "is_flagged": fraud_raw.is_flagged,
            "flags": fraud_raw.flags,
            "reasoning": fraud_raw.reasoning,
        }
        case["status"] = "redirected_to_consultant"

    # Address unconfirmed
    if "address_queue" in features:
        case["address_unconfirmed"] = True
        case["address_details"] = {
            "district": scenario["patient"]["district"],
            "neighbourhood": "",
            "street": "",
            "confirmed_address": None,
            "confirmed_by": None,
            "confirmed_at": None,
            "source": "gps_only",
        }

    # Multi-patient incident
    if "multi_patient" in features and "additional_patients" in scenario:
        for ap in scenario["additional_patients"]:
            command_add_patient(case_id, {
                "triage_level": ap["triage_level"],
                "description": ap["description"],
                "age": ap["age"],
                "gender": ap["gender"],
            })


@app.post("/api/simulation/disaster/load")
def simulation_disaster_load(body: dict):
    """Load earthquake simulation data into the disaster queue."""
    if not disaster_state.get("active"):
        raise HTTPException(
            status_code=400,
            detail="Disaster mode must be active before loading simulation",
        )

    total_calls = body.get("total_calls", 2000)
    total_calls = max(100, min(10000, total_calls))
    seed = body.get("seed", 42)

    # Generate earthquake entries
    entries = generate_earthquake_simulation(
        district_coords=DISTRICT_COORDS,
        total_calls=total_calls,
        seed=seed,
    )

    # Compute priority scores and process each entry
    dispatched_before = sum(1 for q in disaster_queue if q["status"] == "dispatched")

    for entry in entries:
        # Calculate priority
        entry["priority_score"] = _calculate_disaster_priority(
            entry["triage_level"],
            entry["urgency_score"],
            entry["patient_data"],
            entry["caller_lat"],
            entry["caller_lon"],
            entry.get("num_victims", 1),
        )
        entry["escalated_priority"] = entry["priority_score"]

        # Self-evacuate: find nearest collection point
        if entry["status"] == "self_evacuate":
            cp = _find_nearest_collection_point(entry["caller_lat"], entry["caller_lon"])
            if cp:
                entry["auto_response"] = (
                    f"Go to {cp['name']} ({cp['distance_km']} km away). "
                    "Bring ID and medications. Medical teams will assess you there."
                )

    # Add to disaster queue
    disaster_queue.extend(entries)

    # Sort by escalated priority descending
    disaster_queue.sort(
        key=lambda q: q.get("escalated_priority", q.get("priority_score", 0)),
        reverse=True,
    )

    # Create disaster_reports entries for audit
    for entry in entries:
        for rid in entry.get("report_ids", []):
            disaster_reports[rid] = {
                "report_id": rid,
                "queue_id": entry["queue_id"],
                "triage_level": entry["triage_level"],
                "complaint": entry["complaint"],
                "district": entry["district"],
                "created_at": entry["created_at"],
                "source": "earthquake_simulation",
            }

    # Auto-dispatch available teams
    auto_dispatched = _disaster_auto_dispatch()
    dispatched_after = sum(1 for q in disaster_queue if q["status"] == "dispatched")

    # Build summary
    by_triage = {}
    for entry in entries:
        by_triage[entry["triage_level"]] = by_triage.get(entry["triage_level"], 0) + 1

    districts_affected = set(e["district"] for e in entries)

    return {
        "status": "loaded",
        "summary": {
            "total_injected": len(entries),
            "by_triage": by_triage,
            "clusters": sum(1 for e in entries if e.get("is_cluster")),
            "self_evacuate": sum(1 for e in entries if e["status"] == "self_evacuate"),
            "auto_dispatched": auto_dispatched,
            "districts_affected": len(districts_affected),
        },
    }


@app.get("/api/simulation/disaster/preview")
def simulation_disaster_preview():
    """Return a static description of what the earthquake simulation would generate."""
    return {
        "description": (
            "Simulated Istanbul earthquake centered near Kartal/Pendik. "
            "Generates cases across 39 districts with geographic weighting."
        ),
        "defaults": {
            "total_calls": 2000,
            "epicenter": "(40.88, 29.07) — Kartal/Pendik area",
            "seed": 42,
        },
        "distribution": {
            "RED": "~6% (~120 cases) — crush injuries, trapped victims",
            "YELLOW": "~14% (~280 cases) — fractures, lacerations, burns",
            "GREEN": "~72% (~1440 cases) — panic attacks, minor cuts, anxiety",
            "BLACK": "~4% (~80 cases) — deceased under rubble",
        },
        "features": [
            "10-15 building-collapse clusters with 3-10 victims each",
            "Geographic weighting: more cases near epicenter",
            "GREEN cases with urgency <= 3 get self_evacuate status",
            "Staggered arrival over ~30 minute window",
            "Auto-dispatch to available teams on load",
        ],
    }


@app.post("/api/simulation/reset")
def simulation_reset():
    """Clear all simulation data: active_cases, call_sessions, sim_* precomputed triage."""
    # Clear active cases
    active_cases.clear()

    # Clear call sessions
    call_sessions.clear()

    # Remove sim_* entries from PRECOMPUTED_TRIAGE
    sim_keys = [k for k in PRECOMPUTED_TRIAGE if k.startswith("sim_")]
    for k in sim_keys:
        del PRECOMPUTED_TRIAGE[k]

    # Cancel ALL duty timers and reset tracker
    with team_tracker_lock:
        for tid in list(team_duty_timers.keys()):
            timer = team_duty_timers.pop(tid, None)
            if timer:
                timer.cancel()
        for tid, tracker in team_status_tracker.items():
            tracker["status"] = "available"
            tracker["assigned_case"] = None
            tracker["dispatched_at"] = None
            tracker["mode"] = None
            tracker["timer_expires_at"] = None
            tracker["timer_duration_sim_min"] = None
    # Restore all base team availability
    for t in state.resource_agent.teams:
        t["available"] = True

    return {"status": "reset", "cleared": {"active_cases": True, "call_sessions": True, "sim_precomputed": len(sim_keys)}}


# ---------------------------------------------------------------------------
# Team status and config API
# ---------------------------------------------------------------------------
@app.get("/api/config")
def get_config():
    """Return dispatch configuration."""
    return dispatch_config


@app.post("/api/config")
def update_config(body: dict):
    """Update dispatch configuration."""
    if "distance_weight" in body:
        val = float(body["distance_weight"])
        if 0 <= val <= 5:
            dispatch_config["distance_weight"] = round(val, 2)
    if "time_multiplier" in body:
        val = int(body["time_multiplier"])
        if 1 <= val <= 3600:
            dispatch_config["time_multiplier"] = val
    return dispatch_config


@app.get("/api/teams/status")
def get_teams_status():
    """Full team list with runtime status for teams monitor page."""
    now = datetime.now().timestamp()
    result = []
    with team_tracker_lock:
        for t in state.resource_agent.teams:
            tid = t.get("team_id", "")
            tracker = team_status_tracker.get(tid, {})
            expires = tracker.get("timer_expires_at")
            remaining = max(0, expires - now) if expires else None
            result.append({
                "team_id": tid,
                "station_name": t.get("station_name", ""),
                "district": t.get("district", ""),
                "capability": t.get("capability", "BLS"),
                "zone": t.get("region", "flex"),
                "status": tracker.get("status", "available"),
                "assigned_case": tracker.get("assigned_case"),
                "dispatched_at": tracker.get("dispatched_at"),
                "timer_remaining_sec": round(remaining, 1) if remaining is not None else None,
                "timer_duration_sim_min": tracker.get("timer_duration_sim_min"),
                "mode": tracker.get("mode"),
            })
    return result


@app.get("/api/teams/summary")
def get_teams_summary():
    """Lightweight team counts for dashboard polling."""
    with team_tracker_lock:
        total = len(team_status_tracker)
        available = sum(1 for t in team_status_tracker.values() if t["status"] == "available")
        dispatched = sum(1 for t in team_status_tracker.values() if t["status"] == "dispatched")
        on_scene = sum(1 for t in team_status_tracker.values() if t["status"] == "on_scene")
    return {"total": total, "available": available, "dispatched": dispatched, "on_scene": on_scene}


# ---------------------------------------------------------------------------
# Static file serving
# ---------------------------------------------------------------------------
@app.get("/call")
def serve_call():
    return FileResponse(Path(__file__).parent / "static" / "call.html")


@app.get("/field")
def serve_field():
    return FileResponse(Path(__file__).parent / "static" / "field.html")


@app.get("/consultant")
def serve_consultant():
    return FileResponse(Path(__file__).parent / "static" / "consultant.html")


@app.get("/disaster")
def serve_disaster():
    return FileResponse(Path(__file__).parent / "static" / "disaster.html")


@app.get("/command")
def serve_command():
    return FileResponse(Path(__file__).parent / "static" / "command.html")


@app.get("/teams")
def serve_teams():
    return FileResponse(Path(__file__).parent / "static" / "teams.html")


@app.get("/")
def serve_index():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.fastapi_app:app", host="0.0.0.0", port=8000, reload=True)
