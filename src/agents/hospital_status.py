"""
HospitalStatusProvider — Real-time hospital operational status from Portal112.

Provides live constraints that affect hospital routing:
- Blue Code (Mavi Kod): Active cardiac arrests — avoid sending more ambulances
- Equipment Faults (Arıza): Broken CT/MRI/ventilators — skip if patient needs them
- Clinical Intensity (Klinik Yoğunluğu): ICU/ward full — route elsewhere
- Branch Shortages (Branş Eksikliği): Missing specialists — don't send matching cases
- Surgery Status (Ameliyat Durumları): OR availability
- On-call Clinics (Nöbetçi Klinikler): Which clinics are staffed tonight

Data sources:
- Live: Portal112 Otomasyon112 DB (acm.AnaEkranBildirimler + acm.HastaTransfer)
- Offline: data/hospital_status_snapshot.json (for Colab/demo)
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class HospitalConstraint:
    """A single operational constraint on a hospital."""
    hospital_id: Optional[int] = None
    hospital_name: str = ""
    constraint_type: str = ""     # blue_code, fault, clinical_intensity, branch_shortage, surgery, on_call
    clinic: str = ""
    description: str = ""
    severity: str = "warning"     # warning, blocking
    start_time: str = ""


@dataclass
class HospitalStatus:
    """Aggregated status for a single hospital."""
    hospital_name: str = ""
    hospital_id: Optional[int] = None
    is_blocked: bool = False          # Hard block — do NOT send patients
    penalty_score: float = 0.0        # 0-50 points deducted from routing score
    constraints: list = field(default_factory=list)  # List of HospitalConstraint
    warnings: list = field(default_factory=list)      # Human-readable warning strings


# Keywords in fault/shortage descriptions that map to diagnosis categories
_FAULT_CATEGORY_MAP = {
    "cardiac": ["anjio", "kardiyoloji", "kvc", "kalp", "koroner", "ekg"],
    "neurological": ["nöroloji", "beyin cerrahi", "inme", "nöro"],
    "trauma": ["ortopedi", "travma", "cerrahi", "kırık"],
    "respiratory": ["göğüs", "solunum", "ventilatör", "akciğer"],
    "obstetric": ["kadın doğum", "doğumhane", "perinatoloji", "jinekoloji"],
    "burns": ["yanık"],
    "psychiatric": ["psikiyatri", "ruh sağlığı"],
    "pediatric": ["çocuk", "pediatri", "yenidoğan", "neonatal"],
    "general": ["dahiliye", "acil", "bt", "mr", "tomografi", "laboratuvar", "röntgen"],
}


class HospitalStatusProvider:
    """
    Provides real-time hospital operational constraints.

    Usage:
        provider = HospitalStatusProvider()
        provider.load_snapshot("data/hospital_status_snapshot.json")
        status = provider.get_status("Marmara Üniv. Pendik EAH")
        penalty = provider.get_routing_penalty("Marmara Üniv. Pendik EAH", "cardiac")
    """

    def __init__(self):
        self._notifications: list[dict] = []
        self._transfers: list[dict] = []
        self._status_cache: dict[str, HospitalStatus] = {}
        self._loaded = False

    def load_snapshot(self, path: str | Path):
        """Load hospital status from a JSON snapshot file."""
        path = Path(path)
        if not path.exists():
            return

        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._notifications = data.get("notifications", [])
        self._transfers = data.get("active_transfers", [])
        self._build_cache()
        self._loaded = True

    def load_from_data(self, notifications: list[dict], transfers: list[dict]):
        """Load from in-memory data (for live DB integration)."""
        self._notifications = notifications
        self._transfers = transfers
        self._build_cache()
        self._loaded = True

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    @property
    def notification_count(self) -> int:
        return len(self._notifications)

    @property
    def summary(self) -> dict:
        """Quick summary of active constraints."""
        by_type = {}
        for n in self._notifications:
            t = n.get("type", "unknown")
            by_type[t] = by_type.get(t, 0) + 1
        blue_codes = sum(1 for t in self._transfers if t.get("blue_code"))
        return {
            "notifications": len(self._notifications),
            "blue_code_transfers": blue_codes,
            "by_type": by_type,
            "hospitals_with_constraints": len(self._status_cache),
        }

    def _build_cache(self):
        """Build per-hospital status cache from raw data."""
        self._status_cache.clear()

        # Process notifications
        for n in self._notifications:
            name = n.get("hospital_name", "")
            if not name:
                continue

            status = self._status_cache.setdefault(
                name, HospitalStatus(hospital_name=name, hospital_id=n.get("hospital_id"))
            )

            ntype = n.get("type", "")
            clinic = n.get("clinic", "") or ""
            desc = n.get("description", "") or ""
            desc_lower = desc.lower()

            constraint = HospitalConstraint(
                hospital_id=n.get("hospital_id"),
                hospital_name=name,
                clinic=clinic,
                description=desc,
                start_time=n.get("start_time", ""),
            )

            # Classify constraint type and severity
            if ntype == "Mavi Kod":
                constraint.constraint_type = "blue_code"
                constraint.severity = "blocking"
                status.penalty_score += 30
                status.warnings.append(f"BLUE CODE active: {clinic} - {desc}")

            elif "Arıza" in ntype:
                constraint.constraint_type = "fault"
                # Check if hospital is completely non-functional
                if any(w in desc_lower for w in ["kapan", "kapalı", "hiçbir vaka", "sgk anlaşması yok"]):
                    constraint.severity = "blocking"
                    status.is_blocked = True
                    status.penalty_score += 50
                    status.warnings.append(f"BLOCKED: {desc}")
                else:
                    constraint.severity = "warning"
                    status.penalty_score += 15
                    status.warnings.append(f"Equipment fault: {clinic} - {desc}")

            elif ntype == "Klinik Yoğunlukları":
                constraint.constraint_type = "clinical_intensity"
                constraint.severity = "warning"
                status.penalty_score += 20
                status.warnings.append(f"Capacity issue: {clinic} - {desc}")

            elif "Branş Eksiklikleri" in ntype:
                constraint.constraint_type = "branch_shortage"
                constraint.severity = "warning"
                status.penalty_score += 10
                status.warnings.append(f"Branch shortage: {desc[:80]}...")

            elif ntype == "Ameliyat Durumları":
                constraint.constraint_type = "surgery"
                constraint.severity = "warning"
                status.penalty_score += 5
                status.warnings.append(f"Surgery status: {clinic} - {desc}")

            elif ntype == "Nöbetçi Klinikler":
                constraint.constraint_type = "on_call"
                constraint.severity = "warning"

            else:
                constraint.constraint_type = "other"
                constraint.severity = "warning"
                status.penalty_score += 5

            status.constraints.append(constraint)

        # Process active Blue Code transfers (en route = hospital still handling arrest)
        for t in self._transfers:
            if not t.get("blue_code"):
                continue
            name = t.get("hospital_name", "")
            if not name:
                continue
            if t.get("status") == "en_route":
                status = self._status_cache.setdefault(
                    name, HospitalStatus(hospital_name=name, hospital_id=t.get("hospital_id"))
                )
                status.penalty_score += 20
                status.warnings.append(f"Blue Code patient en route (transfer {t.get('transfer_id')})")
                status.constraints.append(HospitalConstraint(
                    hospital_name=name,
                    constraint_type="blue_code_transfer",
                    severity="warning",
                    description=f"Blue Code patient en route since {t.get('start_time', '?')}",
                ))

        # Cap penalty scores
        for status in self._status_cache.values():
            status.penalty_score = min(50, status.penalty_score)

    def get_status(self, hospital_name: str) -> HospitalStatus:
        """Get operational status for a hospital. Returns clean status if no issues."""
        return self._status_cache.get(
            hospital_name,
            HospitalStatus(hospital_name=hospital_name),
        )

    def get_routing_penalty(self, hospital_name: str, diagnosis_category: str = "") -> float:
        """
        Get routing penalty score (0-50) for a hospital given a diagnosis category.

        Higher penalty = worse choice for this patient.
        Returns 0 if hospital has no active constraints.
        """
        status = self.get_status(hospital_name)
        if not status.constraints:
            return 0.0

        if status.is_blocked:
            return 50.0

        penalty = 0.0

        for c in status.constraints:
            desc_lower = (c.description + " " + c.clinic).lower()

            if c.constraint_type == "blue_code":
                penalty += 30  # Always penalize active arrest

            elif c.constraint_type == "blue_code_transfer":
                penalty += 15

            elif c.constraint_type == "fault":
                # Check if this fault affects the patient's diagnosis category
                if diagnosis_category and self._fault_affects_category(desc_lower, diagnosis_category):
                    penalty += 25  # Heavy penalty — patient needs this equipment
                else:
                    penalty += 5   # Mild — fault doesn't affect this patient

            elif c.constraint_type == "clinical_intensity":
                if diagnosis_category and self._fault_affects_category(desc_lower, diagnosis_category):
                    penalty += 20
                else:
                    penalty += 5

            elif c.constraint_type == "branch_shortage":
                # Check if the missing branch matches patient's need
                if diagnosis_category and self._branch_shortage_affects(desc_lower, diagnosis_category):
                    penalty += 30  # Missing the specialist this patient needs
                else:
                    penalty += 3

            elif c.constraint_type == "surgery":
                penalty += 3

        return min(50.0, penalty)

    def _fault_affects_category(self, description: str, category: str) -> bool:
        """Check if a fault/intensity description affects the given diagnosis category."""
        keywords = _FAULT_CATEGORY_MAP.get(category, [])
        return any(kw in description for kw in keywords)

    def _branch_shortage_affects(self, description: str, category: str) -> bool:
        """Check if a branch shortage description indicates the needed specialty is missing."""
        keywords = _FAULT_CATEGORY_MAP.get(category, [])
        # In branch shortage descriptions, "yok" after a specialty means it's missing
        for kw in keywords:
            if kw in description:
                # Check if the keyword is near "yok" (missing)
                idx = description.find(kw)
                context = description[idx:idx + len(kw) + 30]
                if "yok" in context:
                    return True
        return False

    def get_all_blocked_hospitals(self) -> list[str]:
        """Return list of hospital names that are completely blocked."""
        return [
            name for name, status in self._status_cache.items()
            if status.is_blocked
        ]

    def get_hospitals_with_constraints(self) -> dict[str, HospitalStatus]:
        """Return all hospitals that have active constraints."""
        return dict(self._status_cache)
