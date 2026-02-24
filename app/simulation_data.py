"""
Demo Simulation Data for Gemma112
20 normal-mode scenarios + earthquake disaster generator

Used by /api/simulation/* endpoints to populate all app features
with a single click — no real LLM calls needed.
"""

import math
import random
import uuid
from datetime import datetime, timedelta

# ---------------------------------------------------------------------------
# 20 Normal-Mode Simulation Scenarios
# ---------------------------------------------------------------------------
SIMULATION_SCENARIOS = [
    # --- RED (6 cases) ---
    {
        "sim_id": "sim_cardiac_arrest",
        "title": "Cardiac Arrest",
        "subtitle": "72y Male — Fatih — Unresponsive",
        "expected_triage": "RED",
        "expected_features": ["urgent_dispatch", "ALS"],
        "patient": {
            "preset_id": "sim_cardiac_arrest",
            "age": 72, "gender": "Male",
            "complaint": "Cardiac arrest. No pulse, no breathing. Collapsed at home.",
            "district": "FATIH",
            "bp": "0/0", "hr": 0, "spo2": 0, "glucose": 0,
            "temp": 35.8, "rr": 0,
            "consciousness": "Unresponsive",
            "additional": "Wife performing CPR. History of coronary artery disease.",
        },
    },
    {
        "sim_id": "sim_respiratory_failure",
        "title": "Respiratory Failure",
        "subtitle": "58y Female — Uskudar — Severe Dyspnea",
        "expected_triage": "RED",
        "expected_features": ["ALS_dispatch"],
        "patient": {
            "preset_id": "sim_respiratory_failure",
            "age": 58, "gender": "Female",
            "complaint": "Acute respiratory failure. Cannot breathe, turning blue. COPD exacerbation.",
            "district": "USKUDAR",
            "bp": "100/60", "hr": 130, "spo2": 72, "glucose": 140,
            "temp": 37.8, "rr": 36,
            "consciousness": "Verbal Response",
            "additional": "Chronic COPD, on home oxygen. Cyanotic.",
        },
    },
    {
        "sim_id": "sim_severe_trauma",
        "title": "Severe Trauma",
        "subtitle": "35y Male — Beyoglu — Motorcycle Accident",
        "expected_triage": "RED",
        "expected_features": ["ALS", "trauma_protocol"],
        "patient": {
            "preset_id": "sim_severe_trauma",
            "age": 35, "gender": "Male",
            "complaint": "High-speed motorcycle accident. Open fracture right femur, chest trauma, heavy bleeding.",
            "district": "BEYOGLU",
            "bp": "80/50", "hr": 140, "spo2": 88, "glucose": 95,
            "temp": 36.0, "rr": 30,
            "consciousness": "Pain Response",
            "additional": "No helmet. GCS 8. Active bleeding from thigh.",
        },
    },
    {
        "sim_id": "sim_stroke",
        "title": "Acute Stroke",
        "subtitle": "68y Female — Kadikoy — Facial Droop",
        "expected_triage": "RED",
        "expected_features": ["ALS", "stroke_protocol"],
        "patient": {
            "preset_id": "sim_stroke",
            "age": 68, "gender": "Female",
            "complaint": "Sudden onset right-sided weakness, facial droop, slurred speech. Possible stroke.",
            "district": "KADIKOY",
            "bp": "190/110", "hr": 92, "spo2": 95, "glucose": 130,
            "temp": 36.5, "rr": 18,
            "consciousness": "Verbal Response",
            "additional": "Onset 45 minutes ago. History of atrial fibrillation.",
        },
    },
    {
        "sim_id": "sim_pediatric_seizure",
        "title": "Pediatric Seizure",
        "subtitle": "3y Male — Sisli — Active Seizure",
        "expected_triage": "RED",
        "expected_features": ["pediatric_emergency"],
        "patient": {
            "preset_id": "sim_pediatric_seizure",
            "age": 3, "gender": "Male",
            "complaint": "Febrile seizure. Active generalized convulsions for 5 minutes, not stopping.",
            "district": "SISLI",
            "bp": "90/60", "hr": 160, "spo2": 90, "glucose": 70,
            "temp": 39.8, "rr": 28,
            "consciousness": "Unresponsive",
            "additional": "No seizure history. High fever since morning.",
        },
    },
    {
        "sim_id": "sim_multi_patient",
        "title": "Bus Accident (Multi-Patient)",
        "subtitle": "45y Male — Besiktas — 3 Patients",
        "expected_triage": "RED",
        "expected_features": ["multi_patient", "ambulance_sharing"],
        "patient": {
            "preset_id": "sim_multi_patient",
            "age": 45, "gender": "Male",
            "complaint": "Bus collision with truck. Driver has chest trauma, difficulty breathing. Multiple passengers injured.",
            "district": "BESIKTAS",
            "bp": "85/55", "hr": 135, "spo2": 86, "glucose": 100,
            "temp": 36.2, "rr": 32,
            "consciousness": "Pain Response",
            "additional": "3 patients total at scene. Bus driver critical.",
        },
        "additional_patients": [
            {"triage_level": "YELLOW", "description": "Passenger with arm fracture and lacerations", "age": 32, "gender": "Female"},
            {"triage_level": "GREEN", "description": "Passenger with minor bruises and anxiety", "age": 28, "gender": "Male"},
        ],
    },

    # --- YELLOW (5 cases) ---
    {
        "sim_id": "sim_fracture_bp",
        "title": "Fracture + BP Normalization",
        "subtitle": "42y Male — Maltepe — European BP",
        "expected_triage": "YELLOW",
        "expected_features": ["bp_normalization"],
        "patient": {
            "preset_id": "sim_fracture_bp",
            "age": 42, "gender": "Male",
            "complaint": "Fell from ladder. Obvious deformity left wrist, significant swelling.",
            "district": "MALTEPE",
            "bp": "14/9", "hr": 100, "spo2": 97, "glucose": 110,
            "temp": 36.6, "rr": 20,
            "consciousness": "Alert",
            "additional": "Pain 7/10. No head injury.",
        },
    },
    {
        "sim_id": "sim_chest_pain_moderate",
        "title": "Moderate Chest Pain",
        "subtitle": "55y Male — Bagcilar — Stable",
        "expected_triage": "YELLOW",
        "expected_features": ["standard_dispatch"],
        "patient": {
            "preset_id": "sim_chest_pain_moderate",
            "age": 55, "gender": "Male",
            "complaint": "Chest pain with mild dyspnea. Onset 2 hours ago, not worsening.",
            "district": "BAGCILAR",
            "bp": "145/90", "hr": 95, "spo2": 94, "glucose": 180,
            "temp": 36.7, "rr": 22,
            "consciousness": "Alert",
            "additional": "Diabetic. Taking aspirin. Pain 5/10.",
        },
    },
    {
        "sim_id": "sim_pregnancy",
        "title": "Pregnancy Emergency",
        "subtitle": "29y Female — Umraniye — Contractions",
        "expected_triage": "YELLOW",
        "expected_features": ["obstetric_dispatch"],
        "patient": {
            "preset_id": "sim_pregnancy",
            "age": 29, "gender": "Female",
            "complaint": "38 weeks pregnant, contractions every 3 minutes, water broken. First pregnancy.",
            "district": "UMRANIYE",
            "bp": "130/85", "hr": 100, "spo2": 97, "glucose": 90,
            "temp": 36.8, "rr": 22,
            "consciousness": "Alert",
            "additional": "Membranes ruptured. Contracting regularly.",
        },
    },
    {
        "sim_id": "sim_elderly_fall",
        "title": "Elderly Fall + Confusion",
        "subtitle": "82y Female — Kartal — Geriatric",
        "expected_triage": "YELLOW",
        "expected_features": ["geriatric_fall"],
        "patient": {
            "preset_id": "sim_elderly_fall",
            "age": 82, "gender": "Female",
            "complaint": "Fall at home. Hip pain, cannot stand. Confused about date and place.",
            "district": "KARTAL",
            "bp": "160/95", "hr": 88, "spo2": 93, "glucose": 200,
            "temp": 36.3, "rr": 20,
            "consciousness": "Verbal Response",
            "additional": "Lives alone. Alzheimer's diagnosis. On warfarin.",
        },
    },
    {
        "sim_id": "sim_hypertensive_crisis",
        "title": "Hypertensive Crisis",
        "subtitle": "60y Male — Pendik — European BP",
        "expected_triage": "YELLOW",
        "expected_features": ["bp_normalization"],
        "patient": {
            "preset_id": "sim_hypertensive_crisis",
            "age": 60, "gender": "Male",
            "complaint": "Severe headache, vision changes, nosebleed. Very high blood pressure.",
            "district": "PENDIK",
            "bp": "18/11", "hr": 105, "spo2": 96, "glucose": 150,
            "temp": 36.6, "rr": 24,
            "consciousness": "Alert",
            "additional": "Stopped taking BP medication 1 week ago.",
        },
    },

    # --- GREEN (4 cases: 3 consultant redirect + 1 fraud) ---
    {
        "sim_id": "sim_ankle_sprain",
        "title": "Ankle Sprain",
        "subtitle": "24y Female — Atasehir — Minor",
        "expected_triage": "GREEN",
        "expected_features": ["consultant_redirect"],
        "patient": {
            "preset_id": "sim_ankle_sprain",
            "age": 24, "gender": "Female",
            "complaint": "Twisted ankle while jogging. Mild swelling, can walk with limp.",
            "district": "ATASEHIR",
            "bp": "115/75", "hr": 76, "spo2": 99, "glucose": 90,
            "temp": 36.5, "rr": 16,
            "consciousness": "Alert",
            "additional": "No previous injuries.",
        },
    },
    {
        "sim_id": "sim_headache",
        "title": "Chronic Headache",
        "subtitle": "38y Male — Bahcelievler — Non-Urgent",
        "expected_triage": "GREEN",
        "expected_features": ["consultant_redirect"],
        "patient": {
            "preset_id": "sim_headache",
            "age": 38, "gender": "Male",
            "complaint": "Recurring headache for 3 days. Mild, not worsening. No fever.",
            "district": "BAHCELIEVLER",
            "bp": "125/80", "hr": 72, "spo2": 99, "glucose": 95,
            "temp": 36.4, "rr": 15,
            "consciousness": "Alert",
            "additional": "Stress-related. Has had similar before.",
        },
    },
    {
        "sim_id": "sim_general_exam",
        "title": "General Exam Request",
        "subtitle": "50y Female — Esenler — Checkup",
        "expected_triage": "GREEN",
        "expected_features": ["consultant_redirect"],
        "patient": {
            "preset_id": "sim_general_exam",
            "age": 50, "gender": "Female",
            "complaint": "Wants general health checkup. Mild fatigue for weeks. No acute symptoms.",
            "district": "ESENLER",
            "bp": "130/85", "hr": 75, "spo2": 98, "glucose": 105,
            "temp": 36.6, "rr": 16,
            "consciousness": "Alert",
            "additional": "No medication. Routine request.",
        },
    },
    {
        "sim_id": "sim_fraud",
        "title": "Suspected Fraud Call",
        "subtitle": "22y Male — Zeytinburnu — Peak Hour",
        "expected_triage": "GREEN",
        "expected_features": ["fraud_detection"],
        "patient": {
            "preset_id": "sim_fraud",
            "age": 22, "gender": "Male",
            "complaint": "Says stomach hurts a little. Wants ambulance ride to hospital for checkup.",
            "district": "ZEYTINBURNU",
            "bp": "120/80", "hr": 70, "spo2": 99, "glucose": 90,
            "temp": 36.5, "rr": 14,
            "consciousness": "Alert",
            "additional": "Caller sounds calm, no distress. Third call today.",
        },
    },

    # --- Special feature cases ---
    {
        "sim_id": "sim_address_unconfirmed",
        "title": "GPS-Only Location",
        "subtitle": "40y Male — Sariyer — No Address",
        "expected_triage": "YELLOW",
        "expected_features": ["address_queue"],
        "patient": {
            "preset_id": "sim_address_unconfirmed",
            "age": 40, "gender": "Male",
            "complaint": "Abdominal pain, nausea, vomiting for 6 hours. Getting worse.",
            "district": "SARIYER",
            "bp": "110/70", "hr": 110, "spo2": 96, "glucose": 85,
            "temp": 38.2, "rr": 22,
            "consciousness": "Alert",
            "additional": "Unable to give exact address. Called from GPS location.",
        },
    },
    {
        "sim_id": "sim_duplicate_1",
        "title": "Car Accident (Original)",
        "subtitle": "33y Male — Bakirkoy — First Caller",
        "expected_triage": "YELLOW",
        "expected_features": ["duplicate_original"],
        "patient": {
            "preset_id": "sim_duplicate_1",
            "age": 33, "gender": "Male",
            "complaint": "Car accident at intersection. Driver has neck pain, airbag deployed.",
            "district": "BAKIRKOY",
            "bp": "140/90", "hr": 105, "spo2": 96, "glucose": 100,
            "temp": 36.5, "rr": 20,
            "consciousness": "Alert",
            "additional": "Wearing seatbelt. Car vs car collision.",
        },
    },
    {
        "sim_id": "sim_duplicate_2",
        "title": "Car Accident (Duplicate)",
        "subtitle": "33y Male — Bakirkoy — Second Caller",
        "expected_triage": "YELLOW",
        "expected_features": ["duplicate_detection"],
        "patient": {
            "preset_id": "sim_duplicate_2",
            "age": 33, "gender": "Male",
            "complaint": "Car crash accident at intersection. Driver neck pain. Airbag went off.",
            "district": "BAKIRKOY",
            "bp": "135/88", "hr": 100, "spo2": 97, "glucose": 98,
            "temp": 36.6, "rr": 18,
            "consciousness": "Alert",
            "additional": "Bystander calling about same accident scene.",
        },
    },

    # --- BLACK (2 cases) ---
    {
        "sim_id": "sim_deceased",
        "title": "Deceased (Confirmed)",
        "subtitle": "85y Male — Fatih — No Vitals",
        "expected_triage": "BLACK",
        "expected_features": ["deceased_confirmation"],
        "patient": {
            "preset_id": "sim_deceased",
            "age": 85, "gender": "Male",
            "complaint": "Found deceased in bed. Cold to touch, rigor mortis present. No breathing, no pulse.",
            "district": "FATIH",
            "bp": "0/0", "hr": 0, "spo2": 0, "glucose": 0,
            "temp": 32.0, "rr": 0,
            "consciousness": "Unresponsive",
            "additional": "Family reports he was fine last night. Body is stiff and cold.",
        },
    },
    {
        "sim_id": "sim_found_unresponsive",
        "title": "Found Unresponsive",
        "subtitle": "70y Female — Eyupsultan — Unknown",
        "expected_triage": "BLACK",
        "expected_features": ["deceased_no_vitals"],
        "patient": {
            "preset_id": "sim_found_unresponsive",
            "age": 70, "gender": "Female",
            "complaint": "Found unresponsive on floor, no signs of life. Purple discoloration, not breathing.",
            "district": "EYUPSULTAN",
            "bp": "0/0", "hr": 0, "spo2": 0, "glucose": 0,
            "temp": 30.0, "rr": 0,
            "consciousness": "Unresponsive",
            "additional": "Neighbor broke in after no answer for 2 days. Lividity present.",
        },
    },
]


# ---------------------------------------------------------------------------
# Precomputed Triage Results for all 20 Simulation Scenarios
# ---------------------------------------------------------------------------
SIMULATION_PRECOMPUTED_TRIAGE = {
    "sim_cardiac_arrest": {
        "triage_level": "RED",
        "urgency_score": 10,
        "icd10_code": "I46.9",
        "icd10_name": "Cardiac arrest, unspecified",
        "clinical_reasoning": (
            "Patient unresponsive with no pulse and no breathing. "
            "Cardiac arrest confirmed. Bystander CPR in progress. "
            "Elderly patient (72y) with coronary artery disease history."
        ),
        "recommended_action": "Immediate ALS dispatch, begin resuscitation protocol",
    },
    "sim_respiratory_failure": {
        "triage_level": "RED",
        "urgency_score": 9,
        "icd10_code": "J96.0",
        "icd10_name": "Acute respiratory failure",
        "clinical_reasoning": (
            "Critical SpO2: 72%. Severe tachycardia: 130 bpm. "
            "Acute respiratory failure with cyanosis. COPD exacerbation. "
            "Tachypnea: RR 36/min."
        ),
        "recommended_action": "Immediate ALS dispatch with ventilation equipment",
    },
    "sim_severe_trauma": {
        "triage_level": "RED",
        "urgency_score": 10,
        "icd10_code": "T07",
        "icd10_name": "Multiple injuries, unspecified",
        "clinical_reasoning": (
            "High-speed motorcycle accident. Open femur fracture with active hemorrhage. "
            "Hypotension: 80/50 mmHg. Critical SpO2: 88%. GCS 8. "
            "Chest trauma with tachypnea."
        ),
        "recommended_action": "Immediate ALS dispatch, trauma protocol, prepare blood products",
    },
    "sim_stroke": {
        "triage_level": "RED",
        "urgency_score": 9,
        "icd10_code": "I63.9",
        "icd10_name": "Cerebral infarction, unspecified",
        "clinical_reasoning": (
            "Acute onset hemiparesis with facial droop and dysarthria. "
            "Possible ischemic stroke. Within thrombolysis window (45 min). "
            "Severe hypertension: 190/110 mmHg. History of atrial fibrillation."
        ),
        "recommended_action": "Immediate ALS dispatch, stroke protocol, target stroke center",
    },
    "sim_pediatric_seizure": {
        "triage_level": "RED",
        "urgency_score": 9,
        "icd10_code": "R56.0",
        "icd10_name": "Febrile convulsions",
        "clinical_reasoning": (
            "Pediatric patient (3y) with active generalized seizure >5 minutes. "
            "Status epilepticus risk. High fever: 39.8C. Critical SpO2: 90%. "
            "Severe tachycardia: 160 bpm. Hypoglycemia: 70 mg/dL."
        ),
        "recommended_action": "Immediate ALS dispatch, pediatric seizure protocol",
    },
    "sim_multi_patient": {
        "triage_level": "RED",
        "urgency_score": 9,
        "icd10_code": "V89.2",
        "icd10_name": "Motor vehicle accident, multiple victims",
        "clinical_reasoning": (
            "Bus collision — driver critical with chest trauma. "
            "Hypotension: 85/55 mmHg. Critical SpO2: 86%. "
            "3 patients total at scene requiring multi-patient dispatch."
        ),
        "recommended_action": "Immediate ALS dispatch, multi-casualty protocol",
    },
    "sim_fracture_bp": {
        "triage_level": "YELLOW",
        "urgency_score": 6,
        "icd10_code": "S52.5",
        "icd10_name": "Fracture of lower end of radius",
        "clinical_reasoning": (
            "Fall from height with obvious wrist deformity. "
            "BP normalized: 14/9 → 140/90 mmHg (European format detected). "
            "Tachycardia: 100 bpm likely pain-related. SpO2 adequate."
        ),
        "recommended_action": "Dispatch BLS team, splint and transport",
    },
    "sim_chest_pain_moderate": {
        "triage_level": "YELLOW",
        "urgency_score": 6,
        "icd10_code": "R07.9",
        "icd10_name": "Chest pain, unspecified",
        "clinical_reasoning": (
            "Moderate chest pain with mild dyspnea, 2-hour onset. "
            "Borderline SpO2: 94%. Tachycardia: 95 bpm. "
            "Diabetic with hyperglycemia: 180 mg/dL. Hypertension: 145/90."
        ),
        "recommended_action": "Dispatch BLS team, ECG en route, monitor vitals",
    },
    "sim_pregnancy": {
        "triage_level": "YELLOW",
        "urgency_score": 7,
        "icd10_code": "O80",
        "icd10_name": "Single spontaneous delivery",
        "clinical_reasoning": (
            "Term pregnancy (38 weeks) with active labor. "
            "Contractions every 3 minutes, membranes ruptured. "
            "First pregnancy — needs hospital delivery."
        ),
        "recommended_action": "Dispatch BLS team, obstetric kit ready, transport to maternity unit",
    },
    "sim_elderly_fall": {
        "triage_level": "YELLOW",
        "urgency_score": 6,
        "icd10_code": "S72.0",
        "icd10_name": "Fracture of neck of femur",
        "clinical_reasoning": (
            "Elderly fall (82y) with hip pain and inability to stand. "
            "Confused — Alzheimer's baseline vs new delirium. "
            "On warfarin — bleeding risk. Low SpO2: 93%."
        ),
        "recommended_action": "Dispatch BLS team, immobilize, monitor anticoagulation status",
    },
    "sim_hypertensive_crisis": {
        "triage_level": "YELLOW",
        "urgency_score": 7,
        "icd10_code": "I16.0",
        "icd10_name": "Hypertensive urgency",
        "clinical_reasoning": (
            "BP normalized: 18/11 → 180/110 mmHg (European format detected). "
            "Hypertensive urgency with end-organ symptoms: headache, vision changes, epistaxis. "
            "Medication non-compliance."
        ),
        "recommended_action": "Dispatch BLS team, gradual BP reduction, monitor for hypertensive emergency",
    },
    "sim_ankle_sprain": {
        "triage_level": "GREEN",
        "urgency_score": 2,
        "icd10_code": "S93.4",
        "icd10_name": "Sprain of ankle",
        "clinical_reasoning": (
            "Minor ankle sprain from jogging. Can bear weight partially. "
            "All vitals normal. No critical findings. Young patient."
        ),
        "recommended_action": "Redirect to consultant — non-emergency, self-transport advised",
    },
    "sim_headache": {
        "triage_level": "GREEN",
        "urgency_score": 2,
        "icd10_code": "R51",
        "icd10_name": "Headache",
        "clinical_reasoning": (
            "Chronic recurring headache for 3 days, non-worsening. "
            "No red flags: no fever, no neck stiffness, no neuro deficits. "
            "Stress-related history. All vitals normal."
        ),
        "recommended_action": "Redirect to consultant — non-emergency, outpatient follow-up",
    },
    "sim_general_exam": {
        "triage_level": "GREEN",
        "urgency_score": 1,
        "icd10_code": "Z00.0",
        "icd10_name": "General adult medical examination",
        "clinical_reasoning": (
            "Routine health checkup request. Mild fatigue — not acute. "
            "No emergency findings. All vitals within normal range."
        ),
        "recommended_action": "Redirect to consultant — non-emergency, schedule outpatient visit",
    },
    "sim_fraud": {
        "triage_level": "GREEN",
        "urgency_score": 2,
        "icd10_code": "R10.4",
        "icd10_name": "Other and unspecified abdominal pain",
        "clinical_reasoning": (
            "Mild abdominal discomfort. All vitals perfectly normal. "
            "Caller requesting ambulance for non-emergency transport. "
            "No acute distress."
        ),
        "recommended_action": "Redirect to consultant — non-emergency",
    },
    "sim_address_unconfirmed": {
        "triage_level": "YELLOW",
        "urgency_score": 6,
        "icd10_code": "R10.0",
        "icd10_name": "Acute abdomen",
        "clinical_reasoning": (
            "Acute abdominal pain with vomiting, 6-hour duration, worsening. "
            "Tachycardia: 110 bpm. Low-grade fever: 38.2C. "
            "Possible appendicitis or obstruction. GPS location only."
        ),
        "recommended_action": "Dispatch BLS team to GPS coordinates, confirm address en route",
    },
    "sim_duplicate_1": {
        "triage_level": "YELLOW",
        "urgency_score": 5,
        "icd10_code": "S13.4",
        "icd10_name": "Sprain of cervical spine",
        "clinical_reasoning": (
            "Motor vehicle collision with neck pain. Airbag deployed. "
            "Hypertension: 140/90 likely stress-related. "
            "Tachycardia: 105 bpm. Neurologically intact."
        ),
        "recommended_action": "Dispatch BLS team, cervical immobilization, transport for imaging",
    },
    "sim_duplicate_2": {
        "triage_level": "YELLOW",
        "urgency_score": 5,
        "icd10_code": "S13.4",
        "icd10_name": "Sprain of cervical spine",
        "clinical_reasoning": (
            "Same collision — second caller reporting identical incident at same location. "
            "Potential duplicate call from bystander."
        ),
        "recommended_action": "Pending duplicate review — verify if same incident",
    },
    "sim_deceased": {
        "triage_level": "BLACK",
        "urgency_score": 0,
        "icd10_code": "R99",
        "icd10_name": "Other ill-defined and unspecified causes of mortality",
        "clinical_reasoning": (
            "Found deceased in bed. Rigor mortis and cold body (32C) confirm death. "
            "No vital signs. Elderly patient (85y). "
            "No resuscitation indicated."
        ),
        "recommended_action": "Dispatch confirmation team, no resuscitation, notify authorities",
    },
    "sim_found_unresponsive": {
        "triage_level": "BLACK",
        "urgency_score": 0,
        "icd10_code": "R99",
        "icd10_name": "Other ill-defined and unspecified causes of mortality",
        "clinical_reasoning": (
            "Found unresponsive with purple discoloration (lividity) and body temp 30C. "
            "No breathing, no pulse. Missing for 2+ days. "
            "Signs of death present."
        ),
        "recommended_action": "Dispatch confirmation team, no resuscitation, notify authorities",
    },
}


# ---------------------------------------------------------------------------
# Earthquake Disaster Simulation Generator
# ---------------------------------------------------------------------------

# Complaint templates by triage level
_EARTHQUAKE_COMPLAINTS = {
    "RED": [
        "Crush injury — trapped under collapsed wall, cannot feel legs",
        "Fell from 4th floor during earthquake, head trauma, unconscious",
        "Head trauma from falling beam, heavy bleeding, not responding",
        "Trapped under rubble, difficulty breathing, chest crushed",
        "Severe crush injury to both legs, trapped in collapsed building",
        "Building collapse — buried victim, unresponsive, need rescue team",
        "Fell from balcony during shaking, spinal injury suspected",
        "Trapped in elevator shaft after earthquake, chest pain, can't breathe",
    ],
    "YELLOW": [
        "Arm fracture from falling debris during earthquake",
        "Glass cuts from broken window, deep lacerations on arms and face",
        "Dust inhalation, difficulty breathing, coughing blood",
        "Leg injury from collapsed shelf, possible fracture, can't walk",
        "Hit by falling cabinet, back injury, numbness in legs",
        "Burns from gas leak fire after earthquake",
        "Knee injury from falling while running outside, significant swelling",
        "Rib fracture from falling objects, pain with breathing",
    ],
    "GREEN": [
        "Panic attack after earthquake, hyperventilating",
        "Minor cuts from broken glass, superficial wounds",
        "Anxiety and shaking, no physical injury",
        "Small bruise from falling object, mostly scared",
        "Mild dust inhalation, mild cough, no breathing difficulty",
        "Twisted ankle while evacuating building",
        "Minor head bump, no loss of consciousness, headache",
        "Scratches from debris, anxious, wants medical check",
    ],
    "BLACK": [
        "Found under collapsed building, no signs of life, cold body",
        "Crushed by fallen concrete slab, no pulse, no breathing",
        "Found in rubble, body cold, no vital signs",
        "Building collapse victim — deceased on extraction, lividity present",
    ],
}

# Istanbul districts with coordinates for geographic weighting
_ASIAN_DISTRICTS = [
    "ATASEHIR", "BEYKOZ", "CEKMEKOY", "KADIKOY", "KARTAL",
    "MALTEPE", "PENDIK", "SANCAKTEPE", "SULTANBEYLI", "TUZLA",
    "UMRANIYE", "USKUDAR", "ADALAR", "SILE",
]

_EUROPEAN_DISTRICTS = [
    "ARNAVUTKOY", "AVCILAR", "BAGCILAR", "BAHCELIEVLER", "BAKIRKOY",
    "BASAKSEHIR", "BAYRAMPASA", "BESIKTAS", "BEYLIKDUZU", "BEYOGLU",
    "BUYUKCEKMECE", "CATALCA", "ESENLER", "ESENYURT", "EYUPSULTAN",
    "FATIH", "GAZIOSMANPASA", "GUNGOREN", "KAGITHANE", "KUCUKCEKMECE",
    "SARIYER", "SILIVRI", "SULTANGAZI", "SISLI", "ZEYTINBURNU",
]


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine distance in km."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def generate_earthquake_simulation(
    district_coords: dict,
    total_calls: int = 2000,
    epicenter: tuple = (40.88, 29.07),
    seed: int = 42,
) -> list[dict]:
    """Generate a realistic earthquake simulation for Istanbul.

    Produces ~total_calls queue entries with:
    - Geographic weighting by distance from epicenter (1/distance^1.5)
    - Severity distribution: 6% RED, 14% YELLOW, 72% GREEN, 4% BLACK
    - 10-15 building-collapse clusters
    - GREEN cases with urgency <= 3 get self_evacuate status
    - Staggered arrival over ~30 minute window
    """
    rng = random.Random(seed)
    entries = []
    base_time = datetime.now()

    # --- Compute district weights based on distance from epicenter ---
    district_weights = {}
    for district, (dlat, dlon) in district_coords.items():
        dist = _haversine_km(epicenter[0], epicenter[1], dlat, dlon)
        # Closer districts get exponentially more cases
        weight = 1.0 / max(dist, 0.5) ** 1.5
        district_weights[district] = weight

    total_weight = sum(district_weights.values())
    district_probs = {d: w / total_weight for d, w in district_weights.items()}

    # Sort districts by weight for weighted random selection
    districts = list(district_probs.keys())
    weights = [district_probs[d] for d in districts]

    # --- Severity distribution ---
    n_red = int(total_calls * 0.06)
    n_yellow = int(total_calls * 0.14)
    n_black = int(total_calls * 0.04)
    n_green = total_calls - n_red - n_yellow - n_black

    triage_pool = (
        ["RED"] * n_red
        + ["YELLOW"] * n_yellow
        + ["GREEN"] * n_green
        + ["BLACK"] * n_black
    )
    rng.shuffle(triage_pool)

    # --- Generate building-collapse clusters (10-15) ---
    n_clusters = rng.randint(10, 15)
    clusters = []
    for _ in range(n_clusters):
        # Pick a district weighted toward epicenter
        cluster_district = rng.choices(districts, weights=weights, k=1)[0]
        base_lat, base_lon = district_coords[cluster_district]
        # Offset slightly (~400m radius)
        cluster_lat = base_lat + rng.uniform(-0.003, 0.003)
        cluster_lon = base_lon + rng.uniform(-0.003, 0.003)
        n_victims = rng.randint(3, 10)
        n_callers = rng.randint(3, 8)
        clusters.append({
            "district": cluster_district,
            "lat": cluster_lat,
            "lon": cluster_lon,
            "victims": n_victims,
            "callers": n_callers,
            "teams_needed": min(math.ceil(n_victims / 5), 5),
        })

    # --- Generate cluster entries first ---
    for ci, cluster in enumerate(clusters):
        queue_id = f"DQ-EQ-CL{ci+1:02d}-{uuid.uuid4().hex[:6].upper()}"
        time_offset = rng.uniform(0, 30 * 60)  # 0-30 minutes
        created_at = (base_time + timedelta(seconds=time_offset)).isoformat()

        # Clusters are mostly RED/YELLOW
        cluster_triage = rng.choice(["RED", "RED", "YELLOW"])
        urgency = 9 if cluster_triage == "RED" else 7

        complaint = rng.choice(_EARTHQUAKE_COMPLAINTS.get(cluster_triage, _EARTHQUAKE_COMPLAINTS["RED"]))
        complaint += f" — Building collapse, {cluster['victims']} victims reported"

        entry = {
            "queue_id": queue_id,
            "priority_score": 0.0,  # Will be computed later
            "triage_level": cluster_triage,
            "urgency_score": urgency,
            "patient_data": {
                "age": rng.randint(20, 75),
                "gender": rng.choice(["Male", "Female"]),
                "complaint": complaint,
                "keywords": "trapped building collapse earthquake",
            },
            "complaint": complaint,
            "district": cluster["district"],
            "num_victims": cluster["victims"],
            "caller_lat": cluster["lat"],
            "caller_lon": cluster["lon"],
            "status": "waiting",
            "assigned_team": None,
            "created_at": created_at,
            "dispatched_at": None,
            "session_id": None,
            "source": "report",
            "is_cluster": True,
            "report_ids": [f"RPT-EQ-{uuid.uuid4().hex[:6].upper()}" for _ in range(cluster["callers"])],
            "cluster_victim_count": cluster["victims"],
            "caller_count": cluster["callers"],
            "teams_needed": cluster["teams_needed"],
            "assigned_teams": [],
            "escalated_priority": 0.0,
            "time_escalation_bonus": 0.0,
            "auto_response": None,
        }
        entries.append(entry)

    # --- Generate individual (non-cluster) entries ---
    remaining = total_calls - len(clusters)
    for i in range(remaining):
        triage = triage_pool[i % len(triage_pool)]
        district = rng.choices(districts, weights=weights, k=1)[0]
        base_lat, base_lon = district_coords[district]

        # Add small random offset within district (~500m)
        lat = base_lat + rng.uniform(-0.004, 0.004)
        lon = base_lon + rng.uniform(-0.004, 0.004)

        # Urgency score based on triage
        if triage == "RED":
            urgency = rng.randint(8, 10)
        elif triage == "YELLOW":
            urgency = rng.randint(5, 7)
        elif triage == "GREEN":
            urgency = rng.randint(1, 4)
        else:  # BLACK
            urgency = 0

        complaint = rng.choice(_EARTHQUAKE_COMPLAINTS[triage])
        age = rng.randint(1, 90)
        gender = rng.choice(["Male", "Female"])

        # Time stagger over 30 minutes
        time_offset = rng.uniform(0, 30 * 60)
        created_at = (base_time + timedelta(seconds=time_offset)).isoformat()

        queue_id = f"DQ-EQ-{uuid.uuid4().hex[:8].upper()}"

        # Self-evacuate: GREEN cases with urgency <= 3
        is_self_evacuate = triage == "GREEN" and urgency <= 3
        status = "self_evacuate" if is_self_evacuate else "waiting"

        entry = {
            "queue_id": queue_id,
            "priority_score": 0.0,
            "triage_level": triage,
            "urgency_score": urgency,
            "patient_data": {
                "age": age,
                "gender": gender,
                "complaint": complaint,
                "keywords": "earthquake " + ("trapped" if triage == "RED" else ""),
            },
            "complaint": complaint,
            "district": district,
            "num_victims": 1,
            "caller_lat": lat,
            "caller_lon": lon,
            "status": status,
            "assigned_team": None,
            "created_at": created_at,
            "dispatched_at": None,
            "session_id": None,
            "source": "call",
            "is_cluster": False,
            "report_ids": [f"RPT-EQ-{uuid.uuid4().hex[:6].upper()}"],
            "cluster_victim_count": 1,
            "caller_count": 1,
            "teams_needed": 1,
            "assigned_teams": [],
            "escalated_priority": 0.0,
            "time_escalation_bonus": 0.0,
            "auto_response": None,
        }

        # For self-evacuate: add auto_response
        if is_self_evacuate:
            entry["auto_response"] = (
                f"Go to the nearest collection point ({district} Collection Point). "
                "Bring ID and medications. Medical teams will assess you there."
            )

        entries.append(entry)

    return entries
