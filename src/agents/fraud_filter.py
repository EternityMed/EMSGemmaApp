"""
FraudFilterAgent — Pattern-based emergency call fraud detection.

Detects suspicious calls based on patterns identified from Istanbul 112 data:
- "Yaralı Yok" (no injury) calls peaking at 14:00-17:00
- Repeat callers within 48 hours (3,200+ identified)
- Known non-emergency outcome patterns
"""

import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional


@dataclass
class FraudResult:
    """Output from the FraudFilterAgent."""
    legitimacy_score: float = 100.0   # 0-100, higher = more legitimate
    is_flagged: bool = False
    flags: list = field(default_factory=list)
    risk_level: str = "LOW"           # LOW, MEDIUM, HIGH
    reasoning: str = ""
    processing_time_sec: float = 0.0


class FraudFilterAgent:
    """
    Agent 2: Detects potentially fraudulent or non-emergency 112 calls.

    Uses rule-based pattern matching derived from analysis of 2,063
    documented "Yaralı Yok" fraud cases in Istanbul 112 data.

    Usage:
        agent = FraudFilterAgent()
        agent.load_caller_history(history_df)  # optional
        result = agent.check(call_data)
    """

    def __init__(self):
        self.caller_history: dict = {}  # phone -> list of call timestamps
        self._loaded = False

    def load_caller_history(self, history_data: list[dict]):
        """
        Load caller history for repeat-caller detection.

        Args:
            history_data: list of dicts with 'phone' and 'timestamp' keys.
        """
        self.caller_history = {}
        for entry in history_data:
            phone = str(entry.get("phone", ""))
            ts = entry.get("timestamp")
            if phone and ts:
                if phone not in self.caller_history:
                    self.caller_history[phone] = []
                self.caller_history[phone].append(ts)

        # Sort timestamps for each caller
        for phone in self.caller_history:
            self.caller_history[phone].sort()

        self._loaded = True

    def _check_time_pattern(self, call_hour: int) -> tuple[float, Optional[str]]:
        """Check if call falls in high-fraud time window."""
        from ..config import FRAUD_PATTERNS

        penalty = 0.0
        flag = None

        if call_hour in FRAUD_PATTERNS["peak_fraud_hours"]:
            penalty = 10.0
            flag = f"Call at {call_hour}:00 falls in peak fraud window (14:00-17:00)"

        # Very early morning calls (02:00-05:00) are also suspicious for non-emergencies
        if 2 <= call_hour <= 5:
            penalty = 5.0
            flag = f"Call at {call_hour}:00 is during low-activity hours"

        return penalty, flag

    def _check_repeat_caller(
        self, phone: str, call_time: datetime
    ) -> tuple[float, Optional[str]]:
        """Check if caller has called multiple times within 48 hours."""
        from ..config import FRAUD_PATTERNS

        if not phone or phone == "N/A":
            return 0.0, None

        history = self.caller_history.get(phone, [])
        if not history:
            return 0.0, None

        window = timedelta(hours=FRAUD_PATTERNS["repeat_caller_window_hours"])
        recent_calls = [
            ts for ts in history
            if isinstance(ts, datetime) and (call_time - window) <= ts <= call_time
        ]

        threshold = FRAUD_PATTERNS["repeat_caller_threshold"]
        if len(recent_calls) >= threshold:
            penalty = min(30.0, len(recent_calls) * 10.0)
            flag = (
                f"Repeat caller: {len(recent_calls)} calls in last 48h "
                f"(threshold: {threshold})"
            )
            return penalty, flag

        return 0.0, None

    def _check_complaint_pattern(self, complaint: str) -> tuple[float, Optional[str]]:
        """Check if chief complaint matches known non-emergency patterns."""
        if not complaint:
            return 0.0, None

        complaint_lower = complaint.lower()

        # High-suspicion patterns (from emergency_frauds.ipynb analysis)
        high_suspicion = [
            "yaralı yok",        # No injury
            "kaza yok",          # No accident
            "hasta yok",         # No patient
            "ihbar asılsız",     # False report
        ]

        medium_suspicion = [
            "bilgi alınamadı",   # Could not get information
            "adres bulunamadı",  # Address not found
            "hasta red",         # Patient refused
        ]

        for pattern in high_suspicion:
            if pattern in complaint_lower:
                return 30.0, f"High-suspicion complaint pattern: '{pattern}'"

        for pattern in medium_suspicion:
            if pattern in complaint_lower:
                return 15.0, f"Medium-suspicion complaint pattern: '{pattern}'"

        return 0.0, None

    def _check_location_pattern(
        self, district: str, is_urban: bool
    ) -> tuple[float, Optional[str]]:
        """Check location-based fraud indicators."""
        # Placeholder for district-specific fraud rates
        # Can be populated with real data from emergency_frauds.ipynb
        return 0.0, None

    def check(self, call_data: dict) -> FraudResult:
        """
        Check an incoming call for fraud indicators.

        Args:
            call_data: dict with keys:
                - call_hour (int): hour of the call (0-23)
                - call_time (datetime, optional): full timestamp
                - phone (str, optional): caller phone number
                - complaint (str, optional): chief complaint text
                - district (str, optional): district name
                - is_urban (bool, optional): urban vs rural

        Returns:
            FraudResult with legitimacy score and flags.
        """
        start_time = time.time()

        total_penalty = 0.0
        flags = []

        # Check 1: Time pattern
        call_hour = call_data.get("call_hour", 12)
        penalty, flag = self._check_time_pattern(call_hour)
        total_penalty += penalty
        if flag:
            flags.append(flag)

        # Check 2: Repeat caller
        phone = call_data.get("phone", "")
        call_time = call_data.get("call_time")
        if phone and call_time:
            penalty, flag = self._check_repeat_caller(phone, call_time)
            total_penalty += penalty
            if flag:
                flags.append(flag)

        # Check 3: Complaint pattern
        complaint = call_data.get("complaint", "")
        penalty, flag = self._check_complaint_pattern(complaint)
        total_penalty += penalty
        if flag:
            flags.append(flag)

        # Check 4: Location pattern
        district = call_data.get("district", "")
        is_urban = call_data.get("is_urban", True)
        penalty, flag = self._check_location_pattern(district, is_urban)
        total_penalty += penalty
        if flag:
            flags.append(flag)

        # Calculate final score
        legitimacy_score = max(0.0, min(100.0, 100.0 - total_penalty))

        # Determine risk level
        if legitimacy_score >= 80:
            risk_level = "LOW"
        elif legitimacy_score >= 50:
            risk_level = "MEDIUM"
        else:
            risk_level = "HIGH"

        # Build reasoning
        if flags:
            reasoning = f"Flagged {len(flags)} indicator(s): " + "; ".join(flags)
        else:
            reasoning = "No fraud indicators detected."

        processing_time = time.time() - start_time

        return FraudResult(
            legitimacy_score=round(legitimacy_score, 1),
            is_flagged=risk_level in ("MEDIUM", "HIGH"),
            flags=flags,
            risk_level=risk_level,
            reasoning=reasoning,
            processing_time_sec=round(processing_time, 4),
        )
