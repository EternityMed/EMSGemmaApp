"""
Evaluation utilities for comparing MedGemma triage predictions
against actual 112 dispatcher triage decisions.
"""

import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

TRIAGE_ORDER = ["RED", "YELLOW", "GREEN", "BLACK"]
TRIAGE_PRIORITY = {"RED": 1, "YELLOW": 2, "GREEN": 3, "BLACK": 4}


@dataclass
class TriageMetrics:
    """Evaluation metrics for triage classification."""
    total: int = 0
    correct: int = 0
    accuracy: float = 0.0

    # Per-class metrics
    per_class: dict = field(default_factory=dict)

    # Confusion matrix: confusion[actual][predicted] = count
    confusion: dict = field(default_factory=dict)

    # Safety analysis
    over_triage_count: int = 0    # Predicted more urgent than actual
    under_triage_count: int = 0   # Predicted less urgent than actual (dangerous)
    over_triage_rate: float = 0.0
    under_triage_rate: float = 0.0

    # Weighted accuracy (penalizes under-triage more)
    safety_weighted_score: float = 0.0


def compute_triage_metrics(
    actual: list[str],
    predicted: list[str],
    under_triage_penalty: float = 2.0,
) -> TriageMetrics:
    """
    Compute triage classification metrics.

    Args:
        actual: list of actual triage levels (RED/YELLOW/GREEN/BLACK)
        predicted: list of predicted triage levels
        under_triage_penalty: multiplier for under-triage errors in safety score

    Returns:
        TriageMetrics with all fields populated.
    """
    assert len(actual) == len(predicted), "Lengths must match"

    m = TriageMetrics()
    m.total = len(actual)

    # Filter out UNKNOWN values
    valid_pairs = [
        (a, p) for a, p in zip(actual, predicted)
        if a in TRIAGE_PRIORITY and p in TRIAGE_PRIORITY
    ]
    m.total = len(valid_pairs)

    if m.total == 0:
        return m

    # Confusion matrix
    for level in TRIAGE_ORDER:
        m.confusion[level] = {l: 0 for l in TRIAGE_ORDER}

    for a, p in valid_pairs:
        m.confusion[a][p] += 1
        if a == p:
            m.correct += 1
        elif TRIAGE_PRIORITY[p] < TRIAGE_PRIORITY[a]:
            m.over_triage_count += 1
        else:
            m.under_triage_count += 1

    m.accuracy = m.correct / m.total
    m.over_triage_rate = m.over_triage_count / m.total
    m.under_triage_rate = m.under_triage_count / m.total

    # Per-class precision, recall, F1
    for level in TRIAGE_ORDER:
        tp = m.confusion[level][level]
        fp = sum(m.confusion[a][level] for a in TRIAGE_ORDER if a != level)
        fn = sum(m.confusion[level][p] for p in TRIAGE_ORDER if p != level)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        support = sum(m.confusion[level].values())

        m.per_class[level] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

    # Safety-weighted score: penalizes under-triage more heavily
    correct_score = m.correct * 1.0
    over_score = m.over_triage_count * 0.5  # Over-triage gets partial credit (safer)
    under_score = m.under_triage_count * (-under_triage_penalty)  # Under-triage penalized
    max_score = m.total * 1.0
    m.safety_weighted_score = max(0, (correct_score + over_score + under_score) / max_score)

    return m


def format_metrics_report(m: TriageMetrics) -> str:
    """Format metrics as a readable text report."""
    lines = [
        "=" * 60,
        "TRIAGE EVALUATION REPORT",
        "=" * 60,
        f"Total cases evaluated: {m.total}",
        f"Overall accuracy: {m.accuracy:.1%}",
        f"Safety-weighted score: {m.safety_weighted_score:.1%}",
        "",
        f"Over-triage (predicted more urgent): {m.over_triage_count} ({m.over_triage_rate:.1%})",
        f"Under-triage (predicted less urgent): {m.under_triage_count} ({m.under_triage_rate:.1%})",
        "",
        "Per-class metrics:",
        f"{'Level':<10} {'Precision':>10} {'Recall':>10} {'F1':>10} {'Support':>10}",
        "-" * 50,
    ]

    for level in TRIAGE_ORDER:
        if level in m.per_class:
            c = m.per_class[level]
            lines.append(
                f"{level:<10} {c['precision']:>10.3f} {c['recall']:>10.3f} "
                f"{c['f1']:>10.3f} {c['support']:>10}"
            )

    lines.extend([
        "",
        "Confusion Matrix (rows=actual, cols=predicted):",
        f"{'':>10} " + " ".join(f"{l:>8}" for l in TRIAGE_ORDER),
        "-" * 50,
    ])

    for actual_level in TRIAGE_ORDER:
        row_vals = " ".join(
            f"{m.confusion[actual_level][p]:>8}" for p in TRIAGE_ORDER
        )
        lines.append(f"{actual_level:>10} {row_vals}")

    lines.append("=" * 60)
    return "\n".join(lines)


def format_metrics_markdown(m: TriageMetrics) -> str:
    """Format metrics as markdown for notebook display."""
    lines = [
        "## Triage Evaluation Results\n",
        f"**Total cases:** {m.total} | "
        f"**Accuracy:** {m.accuracy:.1%} | "
        f"**Safety Score:** {m.safety_weighted_score:.1%}\n",
        f"- Over-triage: {m.over_triage_count} ({m.over_triage_rate:.1%}) — "
        f"predicted *more* urgent than actual (safer error)",
        f"- Under-triage: {m.under_triage_count} ({m.under_triage_rate:.1%}) — "
        f"predicted *less* urgent than actual (dangerous)\n",
        "### Per-Class Metrics\n",
        "| Level | Precision | Recall | F1 | Support |",
        "|-------|-----------|--------|-----|---------|",
    ]

    for level in TRIAGE_ORDER:
        if level in m.per_class:
            c = m.per_class[level]
            lines.append(
                f"| {level} | {c['precision']:.3f} | {c['recall']:.3f} | "
                f"{c['f1']:.3f} | {c['support']} |"
            )

    lines.extend([
        "\n### Confusion Matrix\n",
        "| Actual \\ Predicted | " + " | ".join(TRIAGE_ORDER) + " |",
        "|" + "|".join(["---"] * (len(TRIAGE_ORDER) + 1)) + "|",
    ])

    for actual_level in TRIAGE_ORDER:
        vals = " | ".join(
            str(m.confusion[actual_level][p]) for p in TRIAGE_ORDER
        )
        lines.append(f"| **{actual_level}** | {vals} |")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Bootstrap Confidence Intervals
# ---------------------------------------------------------------------------

def bootstrap_confidence_intervals(
    actual: list[str],
    predicted: list[str],
    n_bootstrap: int = 10000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict:
    """
    Compute bootstrap 95% confidence intervals for key triage metrics.

    Returns dict with keys: accuracy, over_triage_rate, under_triage_rate,
    clinically_safe_rate, safety_weighted_score — each containing
    'mean', 'ci_lower', 'ci_upper'.
    """
    import numpy as np
    rng = np.random.RandomState(seed)
    n = len(actual)
    alpha = 1.0 - confidence

    actual_arr = np.array(actual)
    predicted_arr = np.array(predicted)

    acc_samples = []
    over_samples = []
    under_samples = []
    safe_samples = []
    sws_samples = []
    per_class_samples = {level: {"precision": [], "recall": [], "f1": []} for level in TRIAGE_ORDER}

    for _ in range(n_bootstrap):
        idx = rng.randint(0, n, size=n)
        a_boot = actual_arr[idx]
        p_boot = predicted_arr[idx]

        correct = 0
        over = 0
        under = 0
        total = 0

        # Per-class counts
        tp_counts = {l: 0 for l in TRIAGE_ORDER}
        fp_counts = {l: 0 for l in TRIAGE_ORDER}
        fn_counts = {l: 0 for l in TRIAGE_ORDER}

        for a, p in zip(a_boot, p_boot):
            if a not in TRIAGE_PRIORITY or p not in TRIAGE_PRIORITY:
                continue
            total += 1
            if a == p:
                correct += 1
                tp_counts[a] += 1
            elif TRIAGE_PRIORITY[p] < TRIAGE_PRIORITY[a]:
                over += 1
                fp_counts[p] += 1
                fn_counts[a] += 1
            else:
                under += 1
                fp_counts[p] += 1
                fn_counts[a] += 1

        if total == 0:
            continue

        acc_samples.append(correct / total)
        over_samples.append(over / total)
        under_samples.append(under / total)
        safe_samples.append((correct + over) / total)

        # Safety-weighted score
        cs = correct * 1.0 + over * 0.5 + under * (-2.0)
        sws_samples.append(max(0, cs / total))

        # Per-class metrics
        for level in TRIAGE_ORDER:
            tp = tp_counts[level]
            fp = fp_counts[level]
            fn = fn_counts[level]
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            per_class_samples[level]["precision"].append(prec)
            per_class_samples[level]["recall"].append(rec)
            per_class_samples[level]["f1"].append(f1)

    def ci(samples):
        s = np.array(samples)
        return {
            "mean": float(np.mean(s)),
            "ci_lower": float(np.percentile(s, 100 * alpha / 2)),
            "ci_upper": float(np.percentile(s, 100 * (1 - alpha / 2))),
        }

    result = {
        "accuracy": ci(acc_samples),
        "over_triage_rate": ci(over_samples),
        "under_triage_rate": ci(under_samples),
        "clinically_safe_rate": ci(safe_samples),
        "safety_weighted_score": ci(sws_samples),
        "per_class": {},
    }

    for level in TRIAGE_ORDER:
        result["per_class"][level] = {
            "precision": ci(per_class_samples[level]["precision"]),
            "recall": ci(per_class_samples[level]["recall"]),
            "f1": ci(per_class_samples[level]["f1"]),
        }

    return result


def format_bootstrap_report(ci_results: dict) -> str:
    """Format bootstrap CI results as readable text."""
    lines = [
        "=" * 70,
        "BOOTSTRAP CONFIDENCE INTERVALS (95% CI, 10,000 iterations)",
        "=" * 70,
    ]
    for key in ["accuracy", "over_triage_rate", "under_triage_rate",
                "clinically_safe_rate", "safety_weighted_score"]:
        d = ci_results[key]
        label = key.replace("_", " ").title()
        lines.append(
            f"{label:<25} {d['mean']:.1%}  "
            f"[{d['ci_lower']:.1%} — {d['ci_upper']:.1%}]"
        )

    lines.extend(["", "Per-Class F1 (95% CI):"])
    for level in TRIAGE_ORDER:
        d = ci_results["per_class"][level]["f1"]
        lines.append(
            f"  {level:<10} {d['mean']:.3f}  "
            f"[{d['ci_lower']:.3f} — {d['ci_upper']:.3f}]"
        )

    lines.append("=" * 70)
    return "\n".join(lines)


def format_bootstrap_markdown(ci_results: dict) -> str:
    """Format bootstrap CI results as markdown."""
    lines = [
        "### Bootstrap Confidence Intervals (95% CI, n=10,000)\n",
        "| Metric | Estimate | 95% CI |",
        "|--------|----------|--------|",
    ]
    for key in ["accuracy", "over_triage_rate", "under_triage_rate",
                "clinically_safe_rate", "safety_weighted_score"]:
        d = ci_results[key]
        label = key.replace("_", " ").title()
        lines.append(
            f"| {label} | {d['mean']:.1%} | "
            f"[{d['ci_lower']:.1%} — {d['ci_upper']:.1%}] |"
        )

    lines.extend([
        "\n#### Per-Class F1 Scores\n",
        "| Level | F1 | 95% CI |",
        "|-------|-----|--------|",
    ])
    for level in TRIAGE_ORDER:
        d = ci_results["per_class"][level]["f1"]
        lines.append(
            f"| {level} | {d['mean']:.3f} | "
            f"[{d['ci_lower']:.3f} — {d['ci_upper']:.3f}] |"
        )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Subgroup Analysis by Complaint Category
# ---------------------------------------------------------------------------

# Mapping complaint keywords to clinical categories
# NOTE: Order matters — checked sequentially, first match wins.
# "death" must precede "cardiac" so "KARDİYAK ARREST" maps to death.
COMPLAINT_CATEGORIES_ORDERED = [
    ("death", [
        "ÖLÜM", "EX ", "ARREST", "DEATH",
    ]),
    ("obstetric", [
        "GEBELİK", "GEBELİĞE", "DOĞUM", "HAMILE", "OBSTETRİK",
    ]),
    ("trauma", [
        "KIRIK", "TRAVMA", "YARALANMA", "DÜŞME", "KAZA", "ÇARPIŞMA",
        "YANMA", "YANIK", "KESİ", "BATIŞ", "DARP", "İNTİHAR",
        "ATEŞLİ SİLAH", "BIÇAK", "KÜNT",
    ]),
    ("cardiac", [
        "KARDİYAK", "KALP", "MİYOKARD", "TAŞİKARDİ", "BRADİKARDİ",
        "ARİTMİ", "ANGINA", "GÖĞÜS AĞRISI", "CHEST PAIN",
    ]),
    ("respiratory", [
        "DİSPNE", "NEFES", "SOLUNUM", "PNÖMONİ", "ASTIM", "KOAH",
        "PNÖMOTORAKS", "RESPIRATORY", "PULMONER",
    ]),
    ("neurological", [
        "SENKOP", "BAYILMA", "İNME", "FELÇ", "SEREBR", "EPİLEPSİ",
        "NÖBET", "KONVÜLSİYON", "BİLİNÇ", "KOMA", "BAŞ AĞRISI",
        "BAŞ DÖNME", "ANEVRİZMA",
    ]),
    ("general_medical", [
        "HİPERTANSİYON", "DİYABET", "GLUKOZ", "ATEŞ", "ENFEKSİYON",
        "BULANTI", "KUSMA", "AĞRI", "ZEHİRLENME", "ALERJİ",
        "ANAFİLAKSİ", "KANAMA",
    ]),
]


def categorize_complaint(complaint: str) -> str:
    """Categorize a Turkish 112 complaint into a clinical category."""
    upper = complaint.upper()
    for category, keywords in COMPLAINT_CATEGORIES_ORDERED:
        for kw in keywords:
            if kw in upper:
                return category
    return "other"


def compute_subgroup_metrics(
    actual: list[str],
    predicted: list[str],
    complaints: list[str],
) -> dict:
    """
    Compute triage metrics broken down by complaint category.

    Returns dict mapping category name to TriageMetrics.
    """
    # Categorize each case
    categories = [categorize_complaint(c) for c in complaints]

    # Group by category
    groups: dict[str, tuple[list[str], list[str]]] = {}
    for a, p, cat in zip(actual, predicted, categories):
        if cat not in groups:
            groups[cat] = ([], [])
        groups[cat][0].append(a)
        groups[cat][1].append(p)

    results = {}
    for cat in sorted(groups.keys()):
        a_list, p_list = groups[cat]
        m = compute_triage_metrics(a_list, p_list)
        results[cat] = m

    return results


def format_subgroup_report(subgroup_results: dict) -> str:
    """Format subgroup analysis as readable text."""
    lines = [
        "=" * 70,
        "SUBGROUP ANALYSIS BY COMPLAINT CATEGORY",
        "=" * 70,
        f"{'Category':<18} {'N':>5} {'Acc':>7} {'Over%':>7} {'Under%':>7} {'Safe%':>7}",
        "-" * 60,
    ]
    for cat, m in sorted(subgroup_results.items(), key=lambda x: -x[1].total):
        safe = m.accuracy + m.over_triage_rate
        lines.append(
            f"{cat:<18} {m.total:>5} {m.accuracy:>6.1%} "
            f"{m.over_triage_rate:>6.1%} {m.under_triage_rate:>6.1%} "
            f"{safe:>6.1%}"
        )
    lines.append("=" * 70)
    return "\n".join(lines)


def format_subgroup_markdown(subgroup_results: dict) -> str:
    """Format subgroup analysis as markdown."""
    lines = [
        "### Subgroup Analysis by Complaint Category\n",
        "| Category | N | Accuracy | Over-triage | Under-triage | Clinically Safe |",
        "|----------|---|----------|-------------|--------------|-----------------|",
    ]
    for cat, m in sorted(subgroup_results.items(), key=lambda x: -x[1].total):
        safe = m.accuracy + m.over_triage_rate
        lines.append(
            f"| {cat} | {m.total} | {m.accuracy:.1%} | "
            f"{m.over_triage_rate:.1%} | {m.under_triage_rate:.1%} | {safe:.1%} |"
        )
    return "\n".join(lines)
