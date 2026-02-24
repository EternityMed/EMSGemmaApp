"""
TriageGemma Configuration
Defines constants, model settings, data mappings, and prompt templates.
"""

# ---------------------------------------------------------------------------
# Model Configuration
# ---------------------------------------------------------------------------
MEDGEMMA_MODEL_ID = "google/medgemma-4b-it"
MEDGEMMA_MODEL_ID_V15 = "google/medgemma-1.5-4b-it"
MAX_NEW_TOKENS = 512
TEMPERATURE = 0.3  # Low temperature for consistent triage decisions

# ---------------------------------------------------------------------------
# Triage Levels (Turkish -> English mapping)
# ---------------------------------------------------------------------------
TRIAGE_LEVELS = {
    "RED": {"tr": "Kırmızı", "priority": 1, "description": "Life-threatening"},
    "YELLOW": {"tr": "Sarı", "priority": 2, "description": "Urgent"},
    "GREEN": {"tr": "Yeşil", "priority": 3, "description": "Non-urgent"},
    "BLACK": {"tr": "Siyah", "priority": 4, "description": "Deceased/Expectant"},
}

TRIAGE_TR_TO_EN = {
    # With "Kod" suffix (as found in real data)
    "Kırmızı Kod": "RED",
    "Sarı Kod": "YELLOW",
    "Yeşil Kod": "GREEN",
    "Siyah Kod": "BLACK",
    # Without "Kod" suffix (alternate format)
    "Kırmızı": "RED",
    "Sarı": "YELLOW",
    "Yeşil": "GREEN",
    "Siyah": "BLACK",
}

TRIAGE_EN_TO_TR = {v: k for k, v in TRIAGE_TR_TO_EN.items()}

# ---------------------------------------------------------------------------
# Outcome Mappings (SONUC values from 112 system)
# ---------------------------------------------------------------------------
OUTCOMES = {
    # Exact values from 112 system (spaces around dash)
    "Nakil - Hastaneye": "Transported to Hospital",
    "Nakil - Red": "Transfer Refused",
    "Nakil - Eve": "Transported Home",
    "Nakil - Hastaneler Arası": "Inter-Hospital Transfer",
    "Nakil - Diğer": "Transport Other",
    "Nakil - Tıbbi Tetkik İçin": "Transport for Medical Examination",
    "Ex - Yerinde Bırakıldı": "Deceased - Left on Scene",
    "Ex - Morga Nakil": "Transport to Morgue",
    "Görev İptali": "Mission Cancelled",
    "Başka Araçla Nakil": "Transferred by Other Vehicle",
    "Yaralı Yok": "No Injured",
    "Yerinde Müdahale": "On-Site Intervention",
    "Asılsız İhbar": "False Alarm",
    "Olay Yerinde Bekleme": "Waiting at Scene",
    "Diğer": "Other",
}

# ---------------------------------------------------------------------------
# Data Column Names (Turkish - matching 112 parquet case report exports)
# These are the EXACT column names from the real parquet files.
# data_utils.py normalizes \n in column names on load, so we store
# the normalized (post-strip) versions here.
# ---------------------------------------------------------------------------
COLUMNS = {
    # Patient Demographics
    "age": "Yaş",
    "age_detail": "Yaş Detay",
    "gender": "Cinsiyet",
    "nationality": "Hasta Uyruk",
    "insurance": "Güvence",
    "tc_kimlik": "Tc Kimlik No",  # PII - strip before sharing

    # Medical Data
    "icd10_code": "ICD10 TANI KODU",
    "icd10_name": "ICD10 TANI ADI",  # Raw parquet has "ICD10 TANI\nADI"
    "triage": "Triaj",
    "call_reason": "Çağrı Nedeni",
    "blood_pressure": "Tansiyon",
    "glucose": "Glukoz",
    "temperature": "Ateş",
    "spo2": "SPO2",
    "heart_rate": "Nabız Değeri",        # Numeric pulse value
    "pulse_quality": "Nabız",             # Qualitative: Düzenli/Alınmıyor
    "respiration_rate": "Solunum Değeri",
    "consciousness": "Bilinç",
    "pupils": "Pupiller",
    "skin": "Cilt",

    # Operational
    "month": "Ay",
    "sequence": "Sıra",
    "city": "Şehir",
    "station_name": "İstasyon Adı",
    "team_no": "Ekip No",
    "ambulance_plate": "Ambulans Plaka",
    "vehicle_type": "Araç Tür",
    "protocol_no": "KKM Protokol No",
    "from_tablet": "Tabletten Mi?",

    # Location
    "case_address": "Vaka Adresi",
    "report_address": "İhbar Adresi",
    "district": "İlçe",
    "case_lat": "Vakanın Enlemi",
    "case_lon": "Vakanın Boylamı",
    "station_lat": "İstasyonun Enlemi",
    "station_lon": "İstasyonun Boylamı",

    # Timestamps
    "call_date": "İhbar/Çağrı Tarihi",
    "call_time": "İhbar/Çağrı  Saati",   # NOTE: double space in real data
    "dispatch_date": "Vaka Veriliş Tarihi",
    "dispatch_time": "Vaka Veriliş Saati",
    "departure_date": "Vakaya Çıkış Tarihi",
    "departure_time": "Vakaya Çıkış Saati",
    "arrival_date": "Olay Yeri Varış Tarihi",
    "arrival_time": "Olay Yeri Varış Saati",
    "scene_depart_date": "Olay Yeri Ayrılış Tarihi",
    "scene_depart_time": "Olay Yeri Ayrılış Saati",
    "hospital_arrival_date": "Hastaneye Varış Tarihi",
    "hospital_arrival_time": "Hastaneye Varış Saati",

    # Time Metrics (seconds)
    "command_reaction_sec": "Komuta Reaksiyon Sn",
    "station_reaction_sec": "İstasyon Reaksiyon Sn",
    "response_time_sec": "Ulaşım Sn",
    "treatment_duration_sec": "Müdahale Süresi Sn",
    "hospital_handover_sec": "Hastane Teslim Süresi Sn",
    "total_occupancy_sec": "Meşguliyet Süresi Sn",

    # Outcome
    "result": "Sonuç",
    "result_detail": "Sonuç Detay",
    "destination_hospital": "Nakledilen Hastane",
    "referring_hospital": "Sevk Eden Hastane",
    "referred_to_hospital": "Sevk Edilen Hastane",
    "refusing_hospital": "Reddeden Hastane",
    "receiving_doctor": "Teslim Alan Doktor",  # Raw: "Teslim Alan\nDoktor"

    # Quality
    "wet_signature": "Islak İmza",
    "doctor_approval": "Doktor Onay Durum",
    "tablet_submit_date": "Tabletten Gönderilme Tarihi",
    "doctor_approval_date": "Doktor Onay Tarihi",

    # PII columns (must be stripped for anonymization)
    "patient_name": "Hasta Adı",
    "patient_surname": "Hasta Soyadı",
    "phone": "Telefon",
}

# PII columns that must be removed before sharing data
PII_COLUMNS = [
    COLUMNS["tc_kimlik"],
    COLUMNS["patient_name"],
    COLUMNS["patient_surname"],
    COLUMNS["phone"],
]

# Reverse mapping: Turkish -> English key
COLUMNS_TR_TO_KEY = {v: k for k, v in COLUMNS.items()}

# ---------------------------------------------------------------------------
# MedGemma Prompt Templates
# ---------------------------------------------------------------------------
TRIAGE_SYSTEM_PROMPT = """You are TriageGemma, an AI-powered emergency medical triage assistant for Turkey's \
112 Ambulance Service. You assist dispatchers in making rapid, accurate triage decisions.

Given patient information (symptoms, vital signs, demographics), provide your assessment in \
the following JSON format ONLY. Do not include any text outside the JSON:

{
  "triage_level": "RED or YELLOW or GREEN or BLACK",
  "icd10_code": "X00.0",
  "icd10_name": "Diagnosis name in Turkish",
  "clinical_reasoning": "2-3 sentence clinical reasoning",
  "urgency_score": 8,
  "recommended_action": "Brief action recommendation for dispatch team"
}

Triage level definitions:
- RED: Life-threatening emergency requiring immediate intervention. \
Examples: cardiac arrest, severe trauma, acute MI, respiratory failure, stroke.
- YELLOW: Urgent condition requiring prompt attention but not immediately life-threatening. \
Examples: fractures, moderate chest pain, abdominal pain, high fever.
- GREEN: Non-urgent condition that can tolerate delayed care. \
Examples: minor injuries, mild symptoms, chronic condition exacerbation.
- BLACK: Deceased or expectant (unsalvageable in mass casualty).

Guidelines:
- When in doubt, triage UP (more urgent) to err on the side of patient safety.
- Consider vital signs holistically — a single abnormal value with normal others may be less concerning.
- Patient age is a critical factor: elderly and pediatric patients warrant higher urgency.
- Use English ICD10 diagnosis names.
- urgency_score is 1-10 (10 = most urgent, 1 = least urgent).
- IMPORTANT: Turkish EMS sometimes records blood pressure in shorthand (e.g. 12/8 means 120/80 mmHg, \
16/10 means 160/100 mmHg). If systolic < 30 and diastolic < 20, multiply both by 10 to get the real value. \
Do NOT interpret these as critically low blood pressure.

Here are reference examples from real Istanbul 112 cases:

Example 1 — RED (Life-threatening):
EMERGENCY CASE:
- Age: 74 | Gender: Male
- Chief Complaint: PNÖMONİ, TANIMLANMAMIŞ
- Vital Signs: BP: 12/7, HR: N/A, SpO2: 86%, Glucose: N/A, Temp: N/A, RR: N/A
- Consciousness: Kapalı
Response:
{"triage_level": "RED", "icd10_code": "J96.9", "icd10_name": "Respiratory failure, unspecified", "clinical_reasoning": "74-year-old male with pneumonia, critically low SpO2 (86%), hypotension (12/7), and unresponsive consciousness. Severe respiratory compromise with potential shock requiring immediate life-saving intervention.", "urgency_score": 9, "recommended_action": "Immediate ALS dispatch. Prepare for intubation and hemodynamic support."}

Example 2 — YELLOW (Urgent):
EMERGENCY CASE:
- Age: 31 | Gender: Female
- Chief Complaint: GEBELİĞE BAĞLI DURUM, TANIMLANMAMIŞ
- Vital Signs: BP: 90/60, HR: 92, SpO2: 98%, Glucose: N/A, Temp: 36.5 °C, RR: 16
- Consciousness: Açık
Response:
{"triage_level": "YELLOW", "icd10_code": "O00.0", "icd10_name": "Pregnancy-related bleeding, first trimester", "clinical_reasoning": "31-year-old pregnant female with low blood pressure (90/60) suggesting possible hypovolemia. Other vitals currently stable but pregnancy with potential bleeding warrants prompt evaluation.", "urgency_score": 6, "recommended_action": "Prompt ALS dispatch. Monitor for signs of hemorrhagic shock en route."}

Example 3 — GREEN (Non-urgent):
EMERGENCY CASE:
- Age: 42 | Gender: Female
- Chief Complaint: GENEL MUAYENELER, DİĞER
- Vital Signs: BP: 110/70, HR: 87, SpO2: 99%, Glucose: N/A, Temp: 36.2 °C, RR: 14
- Consciousness: Açık
Response:
{"triage_level": "GREEN", "icd10_code": "R51", "icd10_name": "Headache", "clinical_reasoning": "42-year-old female presenting for general examination with all vital signs within normal limits. No acute symptoms or signs suggesting emergency. Non-urgent condition suitable for delayed evaluation.", "urgency_score": 3, "recommended_action": "BLS dispatch or refer to nearest clinic. No immediate intervention needed."}

Example 4 — BLACK (Deceased):
EMERGENCY CASE:
- Age: 64 | Gender: Male
- Chief Complaint: ANİ ÖLÜM
- Vital Signs: BP: N/A, HR: N/A, SpO2: N/A, Glucose: N/A, Temp: N/A, RR: N/A
- Consciousness: Kapalı
Response:
{"triage_level": "BLACK", "icd10_code": "R98.8", "icd10_name": "Sudden death, unspecified", "clinical_reasoning": "64-year-old male with sudden death. All vital signs absent, consciousness closed. No signs of life detected. No resuscitation possible.", "urgency_score": 1, "recommended_action": "Dispatch for confirmation and documentation. No emergency intervention indicated."}"""

TRIAGE_USER_TEMPLATE = """EMERGENCY CASE:
- Age: {age} | Gender: {gender}
- Chief Complaint: {complaint}
- Vital Signs:
  - Blood Pressure: {bp}
  - Heart Rate: {hr} bpm
  - SpO2: {spo2}%
  - Glucose: {glucose} mg/dL
  - Temperature: {temp} °C
  - Respiration Rate: {rr} /min
- Consciousness: {consciousness}
- Additional Info: {additional}"""

# ---------------------------------------------------------------------------
# Fraud Detection Patterns (from emergency_frauds.ipynb analysis)
# ---------------------------------------------------------------------------
FRAUD_PATTERNS = {
    # Peak hours for "Yaralı Yok" (no injury) fraud calls
    "peak_fraud_hours": list(range(14, 18)),  # 14:00-17:00
    # Percentage threshold: if >8% of calls in an hour are "no injury", flag
    "fraud_hour_threshold_pct": 8.4,
    # If patient calls 2+ times in 48 hours, flag for review
    "repeat_caller_window_hours": 48,
    "repeat_caller_threshold": 2,
    # Average fraud case reach time (minutes)
    "avg_fraud_reach_time_min": 7.5,
    # Average fraud case standing time (minutes)
    "avg_fraud_standing_time_min": 12.7,
    # Known non-emergency outcome indicators
    "non_emergency_outcomes": [
        "Görev İptali",
        "Yerinde Bırakıldı",
        "Müdahale Sonrası Terk",
    ],
}

# ---------------------------------------------------------------------------
# Istanbul District Adjacency (from Cevrim project)
# ---------------------------------------------------------------------------
DISTRICT_REGIONS = {
    "A": [  # European Side - Region A
        "FATIH", "BEYOGLU", "BESIKTAS", "SISLI", "EYUPSULTAN",
        "KAGITHANE", "SARIYER", "GAZIOSMANPASA", "BAYRAMPASA",
        "ZEYTINBURNU", "GUNGOREN",
    ],
    "B": [  # European Side - Region B
        "BAHCELIEVLER", "BAKIRKOY", "AVCILAR", "ESENYURT",
        "KUCUKCEKMECE", "BUYUKCEKMECE", "BASAKSEHIR", "BAGCILAR",
        "ESENLER", "SULTANGAZI", "ARNAVUTKOY", "CATALCA", "SILIVRI",
    ],
    "C": [  # Asian Side
        "KADIKOY", "USKUDAR", "ATASEHIR", "KARTAL", "MALTEPE",
        "PENDIK", "TUZLA", "SULTANBEYLI", "UMRANIYE", "BEYKOZ",
        "CEKMEKOY", "SANCAKTEPE", "SILE", "ADALAR",
    ],
}

# Flat district -> region lookup
DISTRICT_TO_REGION = {}
for region, districts in DISTRICT_REGIONS.items():
    for district in districts:
        DISTRICT_TO_REGION[district] = region

# ---------------------------------------------------------------------------
# App Settings
# ---------------------------------------------------------------------------
APP_TITLE = "TriageGemma - AI Emergency Dispatch Copilot"
APP_SUBTITLE = "Powered by MedGemma 27B IT & SmartDispatch Agentic Workflow | Team Eternity"
APP_ICON = "🚑"
