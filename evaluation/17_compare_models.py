
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score
)

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--mode",
    choices=["demo", "full"],
    default="demo"
)

args = parser.parse_args()

MODE = args.mode

RESULTS = ROOT / "results" / MODE

OUTPUT = RESULTS / "model_comparison"
FIGURES = OUTPUT / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

MODELS = {
    "baseline_xgboost": "Baseline XGBoost",
    "standard_mlp": "Standard MLP",
    "weighted_mlp": "Weighted MLP",
    "rhythm_xgboost": "Rhythm XGBoost",
    "rhythm_gated_nn": "Rhythm-Gated NN",
    "ungated_ablation": "Ungated NN"
}

ORDER = list(MODELS.values())

COLORS = [
    "#64748B",
    "#527A9D",
    "#8D79A6",
    "#479A92",
    "#C46D36",
    "#A3A380"
]

PREFIX = (
    "Synthetic Test - "
    if MODE == "demo"
    else ""
)

plt.rcParams.update({
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False
})

print("=" * 70)
print("STEP 17: CONSOLIDATED MODEL EVALUATION")
print("=" * 70)

print("Execution mode:", MODE.upper())

if MODE == "demo":
    print("SYNTHETIC DATA - SOFTWARE TESTING ONLY")


# ==========================================
# 2. LOAD ALL MODEL RESULTS
# ==========================================

all_overall = []
all_subgroups = []
all_gaps = []

predictions = {}

reference = None

for folder, model_name in MODELS.items():

    path = RESULTS / folder

    required_files = [
        "overall_metrics.csv",
        "subgroup_metrics.csv",
        "af_performance_gap.csv",
        "test_predictions.csv",
        "model_configuration.json"
    ]

    for filename in required_files:

        if not (path / filename).exists():

            raise FileNotFoundError(
                f"Missing: {path / filename}"
            )

    with open(
        path / "model_configuration.json",
        encoding="utf-8"
    ) as f:
        config = json.load(f)

    assert config["mode"] == MODE

    assert config["synthetic_data"] == (
        MODE == "demo"
    )

    overall = pd.read_csv(
        path / "overall_metrics.csv"
    )

    subgroup = pd.read_csv(
        path / "subgroup_metrics.csv"
    )

    gap = pd.read_csv(
        path / "af_performance_gap.csv"
    )

    pred = pd.read_csv(
        path / "test_predictions.csv"
    )

    overall.insert(0, "model", model_name)
    subgroup.insert(0, "model", model_name)
    gap.insert(0, "model", model_name)

    all_overall.append(overall)
    all_subgroups.append(subgroup)
    all_gaps.append(gap)

    # Ensure models are evaluated using
    # exactly the same test patients.

    pred = pred.sort_values(
        "subject_id"
    ).reset_index(drop=True)

    assert pred["subject_id"].is_unique

    comparison_columns = [
        "subject_id",
        "actual_outcome",
        "af_status"
    ]

    current = pred[comparison_columns]

    if reference is None:

        reference = current.copy()

    else:

        pd.testing.assert_frame_equal(
            reference,
            current,
            check_dtype=False
        )

    assert pred[
        "predicted_probability"
    ].between(0, 1).all()

    assert pred["threshold"].nunique() == 1

    assert set(subgroup["group"]) == {
        "Overall", "AF", "Non-AF"
    }

    predictions[model_name] = pred

    print(
        f"Loaded {model_name}: "
        f"{len(pred)} test patients"
    )

print("\nCommon test population: PASSED")


# ==========================================
# 3. COMBINE RESULTS
# ==========================================

overall = pd.concat(
    all_overall,
    ignore_index=True
)

subgroups = pd.concat(
    all_subgroups,
    ignore_index=True
)

gaps = pd.concat(
    all_gaps,
    ignore_index=True
)

test_results = overall[
    overall["group"] == "Testing"
].copy()

af_results = subgroups[
    subgroups["group"] == "AF"
].copy()

non_af_results = subgroups[
    subgroups["group"] == "Non-AF"
].copy()

overall.to_csv(
    OUTPUT / "all_overall_metrics.csv",
    index=False
)

subgroups.to_csv(
    OUTPUT / "all_subgroup_metrics.csv",
    index=False
)

gaps.to_csv(
    OUTPUT / "all_af_performance_gaps.csv",
    index=False
)

test_results.to_csv(
    OUTPUT / "overall_test_comparison.csv",
    index=False
)

af_results.to_csv(
    OUTPUT / "af_test_comparison.csv",
    index=False
)

non_af_results.to_csv(
    OUTPUT / "non_af_test_comparison.csv",
    index=False
)


# ==========================================
# 4. PRINT COMPARATIVE RESULTS
# ==========================================

display_metrics = [
    "model",
    "auroc",
    "auprc",
    "sensitivity",
    "specificity",
    "precision",
    "f1_score",
    "brier_score"
]

print("\n--- OVERALL TEST COMPARISON ---")

print(
    test_results[display_metrics]
    .round(4)
    .to_string(index=False)
)

print("\n--- AF SUBGROUP COMPARISON ---")

print(
    af_results[[
        "model",
        "auroc",
        "auprc",
        "sensitivity",
        "false_positive_rate",
        "false_alarms_per_true_alarm",
        "observed_expected_ratio"
    ]].round(4).to_string(index=False)
)


# ==========================================
# 5. PLOT HELPER FUNCTIONS
# ==========================================

def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        bbox_inches="tight"
    )

    plt.close(fig)


def bar_plot(
    frame,
    metric,
    title,
    filename,
    ylabel,
    bounded=True
):

    values = (
        frame.set_index("model")
        .reindex(ORDER)[metric]
    )

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    bars = ax.bar(
        ORDER,
        values,
        color=COLORS,
        width=0.65
    )

    for bar, value in zip(bars, values):

        if np.isfinite(value):

            ax.annotate(
                f"{value:.3f}",
                (
                    bar.get_x()
                    + bar.get_width() / 2,
                    value
                ),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=10
            )

    if bounded:
        ax.set_ylim(0, 1.08)

    ax.set_ylabel(ylabel)

    ax.set_title(PREFIX + title)

    ax.tick_params(
        axis="x",
        rotation=20
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    save_figure(fig, filename)


# ==========================================
# 6. OVERALL AUROC
# ==========================================

bar_plot(
    test_results,
    "auroc",
    "Overall Model AUROC Comparison",
    "01_overall_auroc.png",
    "AUROC"
)


# ==========================================
# 7. OVERALL AUPRC
# ==========================================

bar_plot(
    test_results,
    "auprc",
    "Overall Model AUPRC Comparison",
    "02_overall_auprc.png",
    "Average Precision"
)


# ==========================================
# 8. AF SUBGROUP AUROC
# ==========================================

bar_plot(
    af_results,
    "auroc",
    "AF Subgroup Discrimination",
    "03_af_auroc.png",
    "AUROC"
)


# ==========================================
# 9. AF FALSE POSITIVE RATE
# ==========================================

bar_plot(
    af_results,
    "false_positive_rate",
    "AF False Positive Rate Comparison",
    "04_af_false_positive_rate.png",
    "False Positive Rate"
)


# ==========================================
# 10. FALSE ALARMS PER TRUE ALARM
# ==========================================

bar_plot(
    af_results,
    "false_alarms_per_true_alarm",
    "AF False Alarms per True Alarm",
    "05_af_false_alarm_burden.png",
    "False Alarms / True Alarms",
    bounded=False
)


# ==========================================
# 11. BRIER SCORE
# ==========================================

bar_plot(
    test_results,
    "brier_score",
    "Overall Brier Score Comparison",
    "06_brier_score.png",
    "Brier Score"
)


# ==========================================
# 12. AF VS NON-AF FALSE POSITIVE RATE
# ==========================================

af_fpr = (
    af_results.set_index("model")
    .reindex(ORDER)["false_positive_rate"]
)

non_af_fpr = (
    non_af_results.set_index("model")
    .reindex(ORDER)["false_positive_rate"]
)

x = np.arange(len(ORDER))

width = 0.35

fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    x - width / 2,
    af_fpr,
    width,
    label="AF",
    color="#C46D36"
)

ax.bar(
    x + width / 2,
    non_af_fpr,
    width,
    label="Non-AF",
    color="#527A9D"
)

ax.set_xticks(x)
ax.set_xticklabels(ORDER, rotation=20)

ax.set_ylim(0, 1)
ax.set_ylabel("False Positive Rate")

ax.set_title(
    PREFIX + "AF and Non-AF False Positive Rates"
)

ax.legend()

save_figure(
    fig,
    "07_af_non_af_fpr.png"
)


# ==========================================
# 13. SENSITIVITY AND SPECIFICITY
# ==========================================

ordered_test = (
    test_results.set_index("model")
    .reindex(ORDER)
)

fig, ax = plt.subplots(figsize=(11, 6))

ax.bar(
    x - width / 2,
    ordered_test["sensitivity"],
    width,
    label="Sensitivity",
    color="#479A92"
)

ax.bar(
    x + width / 2,
    ordered_test["specificity"],
    width,
    label="Specificity",
    color="#527A9D"
)

ax.set_xticks(x)
ax.set_xticklabels(ORDER, rotation=20)

ax.set_ylim(0, 1)

ax.set_ylabel("Score")

ax.set_title(
    PREFIX + "Sensitivity-Specificity Comparison"
)

ax.legend()

save_figure(
    fig,
    "08_sensitivity_specificity.png"
)


# ==========================================
# 14. SUBGROUP PERFORMANCE GAP HEATMAP
# ==========================================

selected_metrics = [
    "auroc",
    "auprc",
    "sensitivity",
    "specificity",
    "precision",
    "false_positive_rate",
    "brier_score"
]

heatmap_data = gaps.pivot(
    index="model",
    columns="metric",
    values="AF_minus_Non_AF"
)

heatmap_data = heatmap_data.reindex(
    index=ORDER,
    columns=selected_metrics
)

fig, ax = plt.subplots(
    figsize=(12, 6)
)

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".3f",
    cmap="RdBu_r",
    center=0,
    linewidths=0.5,
    ax=ax
)

ax.set_title(
    PREFIX + "AF Minus Non-AF Performance Gaps"
)

ax.set_xlabel("Evaluation Metric")
ax.set_ylabel("Model")

plt.xticks(rotation=35, ha="right")

save_figure(
    fig,
    "09_af_performance_gap_heatmap.png"
)


# ==========================================
# 15. ROC CURVE COMPARISONS
# ==========================================

for group in ["Overall", "AF", "Non-AF"]:

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    for model_name, color in zip(
        ORDER, COLORS
    ):

        pred = predictions[model_name]

        if group == "AF":

            pred = pred[
                pred["af_status"] == 1
            ]

        elif group == "Non-AF":

            pred = pred[
                pred["af_status"] == 0
            ]

        y = pred["actual_outcome"]
        p = pred["predicted_probability"]

        if y.nunique() < 2:
            continue

        fpr, tpr, _ = roc_curve(y, p)

        auc = roc_auc_score(y, p)

        ax.plot(
            fpr,
            tpr,
            color=color,
            linewidth=2,
            label=f"{model_name} ({auc:.3f})"
        )

    ax.plot(
        [0, 1],
        [0, 1],
        "--",
        color="gray"
    )

    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")

    ax.set_title(
        PREFIX + f"ROC Comparison: {group}"
    )

    ax.legend(fontsize=9)

    save_figure(
        fig,
        f"10_roc_{group}.png"
    )


# ==========================================
# 16. PRECISION-RECALL COMPARISONS
# ==========================================

for group in ["Overall", "AF", "Non-AF"]:

    fig, ax = plt.subplots(
        figsize=(8, 7)
    )

    for model_name, color in zip(
        ORDER, COLORS
    ):

        pred = predictions[model_name]

        if group == "AF":

            pred = pred[
                pred["af_status"] == 1
            ]

        elif group == "Non-AF":

            pred = pred[
                pred["af_status"] == 0
            ]

        y = pred["actual_outcome"]
        p = pred["predicted_probability"]

        if y.nunique() < 2:
            continue

        precision, recall, _ = (
            precision_recall_curve(y, p)
        )

        ap = average_precision_score(y, p)

        ax.plot(
            recall,
            precision,
            linewidth=2,
            color=color,
            label=f"{model_name} ({ap:.3f})"
        )

    # Positive prevalence reference.

    if group == "Overall":
        ref = reference

    elif group == "AF":
        ref = reference[
            reference["af_status"] == 1
        ]

    else:
        ref = reference[
            reference["af_status"] == 0
        ]

    prevalence = ref["actual_outcome"].mean()

    ax.axhline(
        prevalence,
        linestyle="--",
        color="gray",
        label=f"Prevalence ({prevalence:.3f})"
    )

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")

    ax.set_title(
        PREFIX + f"Precision-Recall: {group}"
    )

    ax.legend(fontsize=9)

    save_figure(
        fig,
        f"11_precision_recall_{group}.png"
    )


# ==========================================
# 17. GATED VS UNGATED COMPARISON
# ==========================================

ablation_metrics = [
    "auroc",
    "auprc",
    "sensitivity",
    "specificity",
    "false_positive_rate",
    "false_alarms_per_true_alarm",
    "brier_score"
]

ablation_rows = []

for group in ["Overall", "AF", "Non-AF"]:

    gated = subgroups[
        (subgroups["model"] == "Rhythm-Gated NN")
        & (subgroups["group"] == group)
    ].iloc[0]

    ungated = subgroups[
        (subgroups["model"] == "Ungated NN")
        & (subgroups["group"] == group)
    ].iloc[0]

    for metric in ablation_metrics:

        ablation_rows.append({
            "group": group,
            "metric": metric,
            "gated": gated[metric],
            "ungated": ungated[metric],
            "gated_minus_ungated":
                gated[metric] - ungated[metric]
        })

ablation = pd.DataFrame(ablation_rows)

ablation.to_csv(
    OUTPUT / "gating_ablation_comparison.csv",
    index=False
)

print("\n--- GATED VS UNGATED COMPARISON ---")

print(
    ablation.round(4)
    .to_string(index=False)
)

plot_metrics = [
    "auroc",
    "auprc",
    "sensitivity",
    "specificity",
    "false_positive_rate"
]

ablation_plot = ablation[
    (ablation["group"] == "AF")
    & (ablation["metric"].isin(plot_metrics))
].set_index("metric").reindex(plot_metrics)

x2 = np.arange(len(plot_metrics))

fig, ax = plt.subplots(figsize=(10, 6))

ax.bar(
    x2 - width / 2,
    ablation_plot["gated"],
    width,
    label="Gated NN",
    color="#C46D36"
)

ax.bar(
    x2 + width / 2,
    ablation_plot["ungated"],
    width,
    label="Ungated NN",
    color="#527A9D"
)

ax.set_xticks(x2)

ax.set_xticklabels([
    "AUROC",
    "AUPRC",
    "Sensitivity",
    "Specificity",
    "False Positive Rate"
], rotation=15)

ax.set_ylim(0, 1)

ax.set_ylabel("Score")

ax.set_title(
    PREFIX + "AF Gated vs Ungated Comparison"
)

ax.legend()

save_figure(
    fig,
    "12_gating_ablation.png"
)


# ==========================================
# 18. FINAL SUMMARY
# ==========================================

summary = {
    "mode": MODE,
    "synthetic_data": MODE == "demo",
    "models_compared": len(MODELS),
    "test_patients": len(reference),

    "af_patients": int(
        (reference["af_status"] == 1).sum()
    ),

    "non_af_patients": int(
        (reference["af_status"] == 0).sum()
    ),

    "positive_events": int(
        reference["actual_outcome"].sum()
    ),

    "figures_generated": len(
        list(FIGURES.glob("*.png"))
    ),

    "common_test_population": True
}

with open(
    OUTPUT / "evaluation_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(summary, f, indent=4)

print("\n--- EVALUATION SUMMARY ---")

for key, value in summary.items():
    print(f"{key}: {value}")

assert len(test_results) == len(MODELS)

assert len(af_results) == len(MODELS)

assert len(non_af_results) == len(MODELS)

print("\nValidation checks: PASSED")

print("\nOutput directory:")
print(OUTPUT)

if MODE == "demo":

    print(
        "\nAll outputs are synthetic "
        "software-testing results."
    )

print("\n" + "=" * 70)
print("STEP 17 COMPLETED")
print("=" * 70)
