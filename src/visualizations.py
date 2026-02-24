"""
Visualization utilities for TriageGemma evaluation and demo.
"""

import numpy as np

TRIAGE_ORDER = ["RED", "YELLOW", "GREEN", "BLACK"]
TRIAGE_COLORS = {
    "RED": "#dc2626",
    "YELLOW": "#f59e0b",
    "GREEN": "#16a34a",
    "BLACK": "#1f2937",
}


def plot_confusion_matrix(metrics, ax=None):
    """Plot triage confusion matrix as a heatmap."""
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    else:
        fig = ax.figure

    labels = TRIAGE_ORDER
    matrix = np.array([
        [metrics.confusion[a][p] for p in labels]
        for a in labels
    ])

    im = ax.imshow(matrix, cmap="Blues", aspect="auto")

    # Labels
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_yticklabels(labels, fontsize=11)
    ax.set_xlabel("Predicted", fontsize=12, fontweight="bold")
    ax.set_ylabel("Actual (112 Dispatcher)", fontsize=12, fontweight="bold")
    ax.set_title("Triage Confusion Matrix", fontsize=14, fontweight="bold")

    # Cell values
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = matrix[i, j]
            color = "white" if val > matrix.max() * 0.5 else "black"
            ax.text(j, i, str(val), ha="center", va="center",
                    fontsize=14, fontweight="bold", color=color)

    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    return fig


def plot_per_class_f1(metrics, ax=None):
    """Plot per-class F1 scores as colored bars."""
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.figure

    labels = [l for l in TRIAGE_ORDER if l in metrics.per_class]
    f1_scores = [metrics.per_class[l]["f1"] for l in labels]
    colors = [TRIAGE_COLORS[l] for l in labels]

    bars = ax.bar(labels, f1_scores, color=colors, edgecolor="white", linewidth=2)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1 Score", fontsize=12, fontweight="bold")
    ax.set_title("Per-Class F1 Scores", fontsize=14, fontweight="bold")

    for bar, score in zip(bars, f1_scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{score:.3f}", ha="center", fontsize=12, fontweight="bold")

    ax.axhline(y=sum(f1_scores) / len(f1_scores), color="gray",
               linestyle="--", alpha=0.7, label=f"Mean: {sum(f1_scores)/len(f1_scores):.3f}")
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_safety_analysis(metrics, ax=None):
    """Plot over-triage vs under-triage analysis."""
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.figure

    categories = ["Correct", "Over-triage\n(safer error)", "Under-triage\n(dangerous)"]
    values = [metrics.correct, metrics.over_triage_count, metrics.under_triage_count]
    colors = ["#16a34a", "#f59e0b", "#dc2626"]

    bars = ax.bar(categories, values, color=colors, edgecolor="white", linewidth=2)
    ax.set_ylabel("Number of Cases", fontsize=12, fontweight="bold")
    ax.set_title("Triage Safety Analysis", fontsize=14, fontweight="bold")

    for bar, val in zip(bars, values):
        pct = val / metrics.total * 100
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{val}\n({pct:.1f}%)", ha="center", fontsize=11, fontweight="bold")

    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_pipeline_timing(agent_steps, ax=None):
    """Plot agent pipeline execution times as a horizontal bar chart."""
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(10, 4))
    else:
        fig = ax.figure

    names = [s.agent_name for s in agent_steps]
    times = [s.processing_time_sec for s in agent_steps]
    colors_list = ["#3b82f6", "#8b5cf6", "#06b6d4", "#10b981"]

    bars = ax.barh(names, times, color=colors_list[:len(names)],
                   edgecolor="white", linewidth=2)
    ax.set_xlabel("Processing Time (seconds)", fontsize=12, fontweight="bold")
    ax.set_title("SmartDispatch Agent Pipeline Timing", fontsize=14, fontweight="bold")

    for bar, t in zip(bars, times):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{t:.2f}s", va="center", fontsize=11, fontweight="bold")

    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


def plot_triage_distribution(triage_counts: dict, title: str = "Triage Distribution", ax=None):
    """Plot triage level distribution as a pie chart."""
    import matplotlib.pyplot as plt

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 6))
    else:
        fig = ax.figure

    labels = [l for l in TRIAGE_ORDER if l in triage_counts and triage_counts[l] > 0]
    sizes = [triage_counts[l] for l in labels]
    colors = [TRIAGE_COLORS[l] for l in labels]

    wedges, texts, autotexts = ax.pie(
        sizes, labels=labels, colors=colors, autopct="%1.1f%%",
        textprops={"fontsize": 12, "fontweight": "bold"},
        pctdistance=0.75, startangle=90,
    )
    for t in autotexts:
        t.set_color("white")

    ax.set_title(title, fontsize=14, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_dispatch_decision(decision, ax=None):
    """Create a visual summary card of a dispatch decision."""
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    if ax is None:
        fig, ax = plt.subplots(figsize=(14, 4))
    else:
        fig = ax.figure

    ax.set_xlim(0, 14)
    ax.set_ylim(0, 4)
    ax.axis("off")

    # Pipeline stages
    stages = [
        ("TRIAGE", decision.triage_level, TRIAGE_COLORS.get(decision.triage_level, "#6b7280")),
        ("FRAUD", decision.fraud_risk, "#16a34a" if decision.fraud_risk == "LOW" else "#dc2626"),
        ("HOSPITAL", decision.recommended_hospital[:20], "#3b82f6"),
        ("TEAM", f"{decision.assigned_team} ({decision.team_capability})", "#8b5cf6"),
    ]

    for i, (label, value, color) in enumerate(stages):
        x = i * 3.5 + 0.25
        rect = mpatches.FancyBboxPatch(
            (x, 0.5), 3, 3, boxstyle="round,pad=0.2",
            facecolor=color, alpha=0.9, edgecolor="white", linewidth=2,
        )
        ax.add_patch(rect)
        ax.text(x + 1.5, 2.5, label, ha="center", va="center",
                fontsize=10, color="white", fontweight="bold")
        ax.text(x + 1.5, 1.5, value, ha="center", va="center",
                fontsize=11, color="white", fontweight="bold")

        # Arrow between stages
        if i < len(stages) - 1:
            ax.annotate("", xy=(x + 3.3, 2), xytext=(x + 3.0, 2),
                        arrowprops=dict(arrowstyle="->", color="gray", lw=2))

    ax.set_title(
        f"SmartDispatch Decision — {decision.total_time_sec}s total",
        fontsize=13, fontweight="bold", pad=10,
    )
    fig.tight_layout()
    return fig
