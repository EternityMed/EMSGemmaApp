"""
TriageAgent — MedGemma-powered emergency triage classification.

Takes patient symptoms and vital signs, uses MedGemma to determine:
- Triage level (RED/YELLOW/GREEN/BLACK)
- Probable ICD10 diagnosis
- Clinical reasoning
- Urgency score
"""

import json
import re
import time
from dataclasses import dataclass, field
from typing import Optional

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig


@dataclass
class TriageResult:
    """Structured output from the TriageAgent."""
    triage_level: str = "RED"        # RED, YELLOW, GREEN, BLACK — default to RED (safest fallback)
    icd10_code: str = ""
    icd10_name: str = ""
    clinical_reasoning: str = ""
    urgency_score: int = 8            # 1-10 — default high to match RED fallback
    recommended_action: str = ""
    confidence: float = 0.0
    inference_time_sec: float = 0.0
    raw_response: str = ""


class TriageAgent:
    """
    Agent 1: Uses MedGemma to perform emergency medical triage.

    Usage:
        agent = TriageAgent()
        agent.load_model()
        result = agent.assess(patient_data)
    """

    def __init__(
        self,
        model_id: str = "google/medgemma-4b-it",
        use_4bit: bool = True,
        max_new_tokens: int = 512,
        temperature: float = 0.3,
        device: str = "auto",
    ):
        self.model_id = model_id
        self.use_4bit = use_4bit
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.device = device
        self.model = None
        self.processor = None
        self._loaded = False

    def load_model(self):
        """Load MedGemma model with optional 4-bit quantization."""
        if self._loaded:
            return

        load_kwargs = {
            "torch_dtype": torch.bfloat16,
            "device_map": self.device,
        }

        if self.use_4bit:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )

        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, **load_kwargs
        )
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self._loaded = True

    def _build_messages(self, patient_data: dict) -> list:
        """Build the chat message list for MedGemma."""
        from ..config import TRIAGE_SYSTEM_PROMPT, TRIAGE_USER_TEMPLATE

        user_text = TRIAGE_USER_TEMPLATE.format(
            age=patient_data.get("age", "Unknown"),
            gender=patient_data.get("gender", "Unknown"),
            complaint=patient_data.get("complaint", "Not specified"),
            bp=patient_data.get("blood_pressure", "N/A"),
            hr=patient_data.get("heart_rate", "N/A"),
            spo2=patient_data.get("spo2", "N/A"),
            glucose=patient_data.get("glucose", "N/A"),
            temp=patient_data.get("temperature", "N/A"),
            rr=patient_data.get("respiration_rate", "N/A"),
            consciousness=patient_data.get("consciousness", "Alert"),
            additional=patient_data.get("additional_info", "None"),
        )

        messages = [
            {
                "role": "system",
                "content": [{"type": "text", "text": TRIAGE_SYSTEM_PROMPT}],
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": user_text}],
            },
        ]
        return messages

    def _parse_response(self, raw_text: str) -> dict:
        """Extract JSON from MedGemma response, handling various formats."""
        # Try direct JSON parse first
        try:
            return json.loads(raw_text.strip())
        except json.JSONDecodeError:
            pass

        # Try to find JSON block in the response
        json_match = re.search(r'\{[^{}]*\}', raw_text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass

        # Try to find JSON within markdown code blocks
        code_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', raw_text, re.DOTALL)
        if code_match:
            try:
                return json.loads(code_match.group(1))
            except json.JSONDecodeError:
                pass

        # Fallback: extract fields with regex
        result = {}
        triage_match = re.search(r'"triage_level"\s*:\s*"(RED|YELLOW|GREEN|BLACK)"', raw_text)
        if triage_match:
            result["triage_level"] = triage_match.group(1)

        icd_match = re.search(r'"icd10_code"\s*:\s*"([^"]+)"', raw_text)
        if icd_match:
            result["icd10_code"] = icd_match.group(1)

        icd_name_match = re.search(r'"icd10_name"\s*:\s*"([^"]+)"', raw_text)
        if icd_name_match:
            result["icd10_name"] = icd_name_match.group(1)

        reasoning_match = re.search(r'"clinical_reasoning"\s*:\s*"([^"]+)"', raw_text)
        if reasoning_match:
            result["clinical_reasoning"] = reasoning_match.group(1)

        urgency_match = re.search(r'"urgency_score"\s*:\s*(\d+)', raw_text)
        if urgency_match:
            result["urgency_score"] = int(urgency_match.group(1))

        action_match = re.search(r'"recommended_action"\s*:\s*"([^"]+)"', raw_text)
        if action_match:
            result["recommended_action"] = action_match.group(1)

        return result

    def assess(self, patient_data: dict) -> TriageResult:
        """
        Assess a patient and return triage decision.

        Args:
            patient_data: dict with keys:
                - age (int/str)
                - gender (str): "Male"/"Female" or "E"/"K"
                - complaint (str): chief complaint
                - blood_pressure (str): e.g. "120/80"
                - heart_rate (int/str)
                - spo2 (int/str): oxygen saturation %
                - glucose (int/str): mg/dL
                - temperature (float/str): Celsius
                - respiration_rate (int/str)
                - consciousness (str)
                - additional_info (str, optional)

        Returns:
            TriageResult with all fields populated.
        """
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        messages = self._build_messages(patient_data)

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self.model.device)

        start_time = time.time()

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature if self.temperature > 0 else None,
            )

        inference_time = time.time() - start_time

        # Decode only the new tokens (skip the input)
        input_len = inputs["input_ids"].shape[-1]
        raw_response = self.processor.decode(
            output_ids[0][input_len:], skip_special_tokens=True
        )

        parsed = self._parse_response(raw_response)

        # Build result
        result = TriageResult(
            triage_level=parsed.get("triage_level", "RED"),
            icd10_code=parsed.get("icd10_code", ""),
            icd10_name=parsed.get("icd10_name", ""),
            clinical_reasoning=parsed.get("clinical_reasoning", ""),
            urgency_score=parsed.get("urgency_score", 8),
            recommended_action=parsed.get("recommended_action", ""),
            inference_time_sec=round(inference_time, 2),
            raw_response=raw_response,
        )

        # Validate triage level
        if result.triage_level not in ("RED", "YELLOW", "GREEN", "BLACK"):
            result.triage_level = "RED"  # Default to RED if invalid — safest fallback

        # Clamp urgency score
        result.urgency_score = max(1, min(10, result.urgency_score))

        return result

    def assess_from_case_row(self, row: dict) -> TriageResult:
        """
        Assess a patient from a raw 112 case report row (Turkish column names).
        Useful for batch evaluation against real data.
        """
        from ..config import COLUMNS
        from ..data_utils import normalize_bp

        gender_raw = str(row.get(COLUMNS["gender"], ""))
        gender = "Male" if gender_raw.upper() in ("E", "ERKEK") else "Female"

        patient_data = {
            "age": row.get(COLUMNS["age"], "Unknown"),
            "gender": gender,
            "complaint": row.get(COLUMNS["icd10_name"], "Not specified"),
            "blood_pressure": normalize_bp(str(row.get(COLUMNS["blood_pressure"], "N/A"))),
            "heart_rate": row.get(COLUMNS["heart_rate"], "N/A"),
            "spo2": row.get(COLUMNS["spo2"], "N/A"),
            "glucose": row.get(COLUMNS["glucose"], "N/A"),
            "temperature": row.get(COLUMNS["temperature"], "N/A"),
            "respiration_rate": row.get(COLUMNS["respiration_rate"], "N/A"),
            "consciousness": row.get(COLUMNS["consciousness"], "Alert"),
            "additional_info": f"District: {row.get(COLUMNS['district'], 'N/A')}",
        }

        return self.assess(patient_data)
