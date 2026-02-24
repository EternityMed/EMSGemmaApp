# Gemma112

**AI-Powered Emergency Dispatch Copilot for 112 EMS**

Gemma112 is a multi-agent AI system that augments human dispatchers in 112 emergency call center. It handles concurrent triage, hospital routing, fraud screening, and ambulance assignment across 263 hospitals and 347 ambulance stations — designed for both daily operations and mass-casualty disaster response.

---

## Quick Start

### Prerequisites

- Python 3.12+
- One of the following LLM backends:
  - **LM Studio** with MedGemma 27B IT (local, recommended for sovereign deployment)
  - **Dr7AI** API key (cloud)

### Setup

```bash
cd EMSGemmaApp

# Create and activate virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

# Install dependencies
pip install fastapi uvicorn python-dotenv pandas numpy python-multipart pydantic openai
```

### Configure the LLM Backend

Copy or edit `.env` in the project root:

```env
# Choose one: lmstudio | dr7ai
INFERENCE_MODE=dr7ai

# LM Studio (local)
LMSTUDIO_BASE_URL=http://localhost:11435/v1
LMSTUDIO_MODEL=medgemma-27b-it

# Dr7AI (cloud)
DR7AI_API_KEY=sk-dr7-your-key-here
```

### Run

```bash
uvicorn app.fastapi_app:app --reload --port 8000
```

Open **http://localhost:8000** in your browser.

---

## Web Interfaces

The app serves seven frontend pages:

| Route | Page | Description |
|-------|------|-------------|
| `/` | Home | Main dispatch dashboard |
| `/call` | Call Center | 112 caller intake interface |
| `/field` | Field Ops | Paramedic mobile interface (vital signs, voice reports) |
| `/consultant` | Consultant | Doctor review queue for flagged/non-urgent cases |
| `/command` | Command Center | Dispatcher operations (address confirmation, duplicate detection) |
| `/disaster` | Disaster Center | Mass-casualty command and control |
| `/teams` | Teams Monitor | Real-time ambulance team status across all 347 stations |

---

## Architecture

Gemma112 runs a **4-agent sequential pipeline** (SmartDispatch orchestrator):

```
112 Call ──> TriageAgent ──> FraudFilterAgent ──> HospitalRouterAgent ──> ResourceAgent ──> Dispatch
              (MedGemma)     (rule-based)         (data + live status)    (proximity + capability)
```

### Agent 1 — TriageAgent (MedGemma)

Classifies emergency severity from 11 clinical parameters (age, gender, complaint, BP, HR, SpO2, glucose, temperature, respiration rate, consciousness, additional notes).

Returns structured JSON: triage level (RED/YELLOW/GREEN/BLACK), ICD-10 code, clinical reasoning, urgency score (1-10), and recommended action. Defaults to RED on any model error (safest fallback).

### Agent 2 — FraudFilterAgent

Rule-based screening derived from 2,063 documented false alarms. Checks peak fraud hours (14:00-17:00), repeat callers within 48h, and complaint patterns. Flagged calls route to the Consultant Doctor queue for human review.

### Agent 3 — HospitalRouterAgent

Ranks all 263 Istanbul hospitals using weighted scoring: Haversine distance (30 pts), ICD-10 specialization match (25 pts), hospital level (15 pts), historical refusal rate penalty (20 pts), and **live Portal112 constraints** — Blue Code alerts, equipment faults, ICU saturation, specialist shortages, and surgery status.

### Agent 4 — ResourceAgent

Assigns the optimal ambulance from 347 stations. Scores proximity (35 pts), ALS/BLS capability match against triage severity (25 pts), and current workload (20 pts). RED cases get a 1.3x speed multiplier for ETA calculation.

---

## Disaster Mode

Activated from the Disaster Command Center (`/disaster`), disaster mode transforms daily operations into mass-casualty response:

- **Geographic clustering** — merges reports within 200m into unified incidents
- **Priority escalation** — RED cases gain priority every 5 minutes waiting
- **Zone-based dispatch** — teams partitioned into 3 geographic zones (European core, European outer, Asian side) + 10% flex reserve
- **Fast triage** — AI asks 2-3 questions instead of 5-6, skips fraud checks
- **Batch dispatch** — fires when N cases accumulate or T seconds pass
- **Collection point routing** — GREEN cases directed to self-evacuation points
- **Earthquake simulation** — generates 2,000 realistic calls weighted by district proximity to epicenter

---

## API Endpoints

54 endpoints organized by function:

### Core Dispatch
| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/dispatch` | Full pipeline: triage + fraud + hospital + resource |
| `POST` | `/api/dispatch/phase1` | Triage + fraud only (returns case_id) |
| `POST` | `/api/dispatch/phase2` | Hospital selection given field vitals |

### Health & Config
| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/health` | System status + hospital/team counts |
| `GET` | `/api/presets` | 4 preset test scenarios |
| `GET` | `/api/districts` | All Istanbul districts |
| `GET` | `/api/status` | Portal112 live hospital status summary |
| `GET/POST` | `/api/config` | Get or update dispatch configuration |

### Cases
| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/cases/active` | All active cases |
| `GET` | `/api/cases/{case_id}` | Single case details |
| `POST` | `/api/geo/reverse` | GPS (lat/lon) to district + neighbourhood |

### Call Center
| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/call/start` | Start 112 call session |
| `POST` | `/api/call/audio` | Process audio (MedASR transcription) |
| `POST` | `/api/call/text` | Process text input |
| `GET` | `/api/call/{session_id}/messages` | Call transcript |

### Consultant Doctor Queue
| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/consultant/queue` | Cases awaiting physician review |
| `GET` | `/api/consultant/case/{case_id}` | Case details |
| `POST` | `/api/consultant/connect/{case_id}` | Doctor takes the call |
| `POST` | `/api/consultant/message/{case_id}` | Doctor sends message |
| `POST` | `/api/consultant/takeover/{case_id}` | Doctor overrides AI triage |
| `POST` | `/api/consultant/dispatch/{case_id}` | Doctor dispatches after review |
| `POST` | `/api/consultant/close/{case_id}` | Close case |

### Command Center
| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/command/address-queue` | Cases with missing/GPS-only address |
| `POST` | `/api/command/address/{case_id}/confirm-gps` | Confirm GPS-only dispatch |
| `POST` | `/api/command/address/{case_id}/update` | Update address |
| `POST` | `/api/command/address/{case_id}/callback` | Schedule callback |
| `POST` | `/api/command/address/{case_id}/takeover` | Dispatcher takeover |
| `GET` | `/api/command/duplicate-queue` | Potential duplicate incidents |
| `POST` | `/api/command/duplicate/{case_id}/merge` | Merge into single incident |
| `POST` | `/api/command/duplicate/{case_id}/approve` | Approve as separate |
| `POST` | `/api/command/incident/{case_id}/add-patient` | Add patient to incident |
| `POST` | `/api/command/incident/{case_id}/dispatch-additional` | Dispatch more ambulances |

### Field Operations
| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/field/voice` | Paramedic voice report (vital signs extraction) |
| `POST` | `/api/cases/{case_id}/select-hospital` | Paramedic selects hospital |

### Disaster Mode
| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/api/disaster/activate` | Activate disaster mode |
| `POST` | `/api/disaster/deactivate` | Deactivate |
| `GET` | `/api/disaster/status` | Current disaster state |
| `GET` | `/api/disaster/queue` | Priority-sorted disaster queue |
| `GET` | `/api/disaster/resources` | Team status by zone |
| `POST` | `/api/disaster/queue/{id}/dispatch` | Dispatch from queue |
| `GET` | `/api/disaster/collection-points` | Self-evacuation points |
| `GET` | `/api/disaster/batch-log` | Batch dispatch records |
| `POST` | `/api/disaster/batch-config` | Update batch size/interval |
| `POST` | `/api/disaster/team/{team_id}/status` | Update team status |

### Simulation & Testing
| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/simulation/normal/scenarios` | 20 preset test scenarios |
| `POST` | `/api/simulation/normal/run/{sim_id}` | Run preset scenario |
| `POST` | `/api/simulation/normal/run` | Run custom scenario |
| `POST` | `/api/simulation/disaster/load` | Generate earthquake simulation (2,000 calls) |
| `GET` | `/api/simulation/disaster/preview` | Preview earthquake parameters |
| `POST` | `/api/simulation/reset` | Clear all simulation data |

### Teams Monitor
| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/teams/status` | Real-time team availability |
| `GET` | `/api/teams/summary` | Aggregate zone statistics |

---

## Project Structure

```
EMSGemmaApp/
├── app/
│   ├── fastapi_app.py          # Main backend (4,800+ lines, all endpoints + frontend serving)
│   ├── simulation_data.py      # 20 preset scenarios + earthquake generator
│   ├── streamlit_app.py        # Legacy Streamlit demo (deprecated)
│   └── static/                 # Frontend HTML/CSS
│       ├── index.html          # Main dashboard
│       ├── call.html           # Caller interface
│       ├── field.html          # Paramedic mobile interface
│       ├── consultant.html     # Doctor review queue
│       ├── command.html        # Dispatcher command center
│       ├── disaster.html       # Disaster command center
│       ├── teams.html          # Teams monitor
│       └── theme.css           # Shared styles
├── src/
│   ├── config.py               # All constants, prompts, triage levels, district regions
│   ├── data_utils.py           # Data loading (parquet, CSV, Excel) + BP normalization
│   ├── orchestrator.py         # SmartDispatch pipeline (chains all 4 agents)
│   ├── evaluation.py           # Evaluation framework
│   ├── visualizations.py       # Charts (Plotly/Matplotlib)
│   └── agents/
│       ├── triage_agent.py     # Agent 1: MedGemma triage (torch + transformers)
│       ├── fraud_filter.py     # Agent 2: Rule-based fraud screening
│       ├── hospital_router.py  # Agent 3: Hospital ranking + live status
│       ├── hospital_status.py  # Portal112 real-time hospital constraints
│       └── resource_agent.py   # Agent 4: Ambulance team assignment
├── data/
│   ├── hospitals.json          # 263 Istanbul hospitals (coords, specializations, levels)
│   ├── teams.json              # 347 ambulance stations (coords, capability, workload)
│   ├── neighbourhoods.json     # 964 neighbourhood centroids (reverse geocoding)
│   └── hospital_status_snapshot.json  # Portal112 live constraints snapshot
├── notebooks/
│   └── triagegemma_submission.ipynb  # Submission notebook
├── submission/
│   ├── writeup.md              # Technical writeup
│   ├── writeup.pdf             # PDF version
│   ├── generate_pdf.py         # PDF generator (fpdf2)
│   └── video_script.md         # Presentation script
├── .env                        # LLM backend configuration
└── .gitignore
```

---

## Data Files

| File | Records | Description                                                                                                                                                                                                                                            |
|------|---------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `hospitals.json` | 263 | **Publicly available + simulated** Istanbul hospitals with coordinates, specializations, trauma level, refusal rates                                                                                                                                   |
| `teams.json` | 347 | **Simulated** ambulance station data — coordinates are realistically generated, station names are anonymized. Reflects realistic Istanbul district distribution and ALS/BLS capability mix but does not contain real station locations or identifiers. |
| `neighbourhoods.json` | 964 | Neighbourhood centroids for GPS-to-address reverse geocoding                                                                                                                                                                                           |
| `hospital_status_snapshot.json` | — | **Simulated** Operational constraints (Blue Code, equipment faults, ICU capacity). Hospital names, IDs, and descriptions are anonymized. Preserves realistic Turkish medical terminology for routing logic.                                            |

---

The system is designed for **shadow deployment** alongside human dispatchers — measuring agreement rates and identifying edge cases before any autonomous dispatch authority.

---

## Triage Levels

| Level | Turkish | Priority | Description |
|-------|---------|----------|-------------|
| RED | Kırmızı Kod | 1 | Life-threatening — immediate dispatch |
| YELLOW | Sarı Kod | 2 | Urgent — rapid dispatch |
| GREEN | Yesil Kod | 3 | Non-urgent — standard dispatch or consultant review |
| BLACK | Siyah Kod | 4 | Deceased / expectant |

---

## Safety Design

- **Keyword safety nets** — cardiac arrest, severe bleeding, and respiratory failure keywords force immediate RED dispatch regardless of model output
- **RED fallback** — any model error defaults to RED (highest priority), never under-triages on failure
- **Human-in-the-loop** — Consultant Doctor queue for all flagged, low-confidence, and GREEN cases
- **No autonomous override** — AI recommends, humans dispatch
- **Sovereign deployment** — all patient data stays on local infrastructure (Ollama), no cloud dependencies

---

## License

This project was built for the MedGemma Impact Challenge 2025.
