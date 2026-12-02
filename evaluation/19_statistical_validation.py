
from pathlib import Path
import argparse
import json
import warnings

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score
)

from scipy.optimize import minimize
from scipy.special import expit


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

parser.add_argument(
    "--bootstrap",
    type=int,
    default=1000
)

args = parser.parse_args()

MODE = args.mode
N_BOOTSTRAP = args.bootstrap
SEED = 42

if N_BOOTSTRAP < 100:
    raise ValueError(
        "Use at least 100 bootstrap iterations."
    )

RESULTS = ROOT / "results" / MODE

OUTPUT = RESULTS / "statistical_validation"
FIGURES = OUTPUT / "figures"

FIGURES.mkdir(
    parents=True,
    exist_ok=True
)

PREFIX = (
    "Synthetic Test - "
    if MODE == "demo"
    else ""
)

MODELS = {
    "baseline_xgboost": "Baseline XGBoost",
    "standard_mlp": "Standard MLP",
    "weighted_mlp": "Weighted MLP",
    "rhythm_xgboost": "Rhythm XGBoost",
    "rhythm_gated_nn": "Rhythm-Gated NN",
    "ungated_ablation": "Ungated NN"
}

METRICS = [
    "auroc",
    "auprc",
    "sensitivity",
    "specificity",
    "precision",
    "f1_score",
    "false_positive_rate",
    "false_alarms_per_true_alarm",
    "brier_score",
    "observed_expected_ratio",
    "calibration_intercept",
    "calibration_slope"
]

GROUPS = [
    "Overall",
    "AF",
    "Non-AF"
]

rng = np.random.default_rng(SEED)

print("=" * 70)
print("STEP 19: STATISTICAL VALIDATION")
print("=" * 70)

print("Mode:", MODE.upper())
print("Bootstrap iterations:", N_BOOTSTRAP)

if MODE == "demo":
    print(
        "SYNTHETIC DATA - SOFTWARE TESTING ONLY"
    )


# ==========================================
# 2. LOAD TEST PREDICTIONS
# ==========================================

predictions = {}
thresholds = {}
reference = None

for folder, name in MODELS.items():

    path = RESULTS / folder

    with open(
        path / "model_configuration.json",
        encoding="utf-8"
    ) as f:

        config = json.load(f)

    assert config["mode"] == MODE

    assert config["synthetic_data"] == (
        MODE == "demo"
    )

    frame = pd.read_csv(
        path / "test_predictions.csv"
    )

    frame = frame.sort_values(
        "subject_id"
    ).reset_index(drop=True)

    assert frame["subject_id"].is_unique

    assert frame[
        "predicted_probability"
    ].between(0, 1).all()

    assert frame["threshold"].nunique() == 1

    current = frame[[
        "subject_id",
        "actual_outcome",
        "af_status"
    ]]

    if reference is None:

        reference = current.copy()

    else:

        pd.testing.assert_frame_equal(
            reference,
            current,
            check_dtype=False
        )

    threshold = float(
        config["selected_threshold"]
    )

    assert np.isclose(
        frame["threshold"].iloc[0],
        threshold
    )

    probabilities = frame[
        "predicted_probability"
    ].to_numpy(dtype=float)

    predictions[name] = probabilities
    thresholds[name] = threshold

    print(
        f"Loaded {name}: "
        f"{len(frame)} patients"
    )

y = reference[
    "actual_outcome"
].to_numpy(dtype=int)

af = reference[
    "af_status"
].to_numpy(dtype=int)

assert set(y) == {0, 1}
assert set(af) == {0, 1}

print("\nCommon test population: PASSED")

print("Patients:", len(y))

print("AF patients:", (af == 1).sum())

print(
    "AF positive events:",
    ((af == 1) & (y == 1)).sum()
)


# ==========================================
# 3. CALIBRATION ESTIMATION
# ==========================================

def estimate_calibration(labels, probabilities):

    if len(np.unique(labels)) < 2:
        return np.nan, np.nan

    probabilities = np.clip(
        probabilities,
        1e-6,
        1 - 1e-6
    )

    logits = np.log(
        probabilities / (1 - probabilities)
    )

    # Calibration intercept:
    # fit intercept with slope fixed at 1.

    def intercept_objective(parameters):

        z = parameters[0] + logits

        loss = np.mean(
            np.logaddexp(0, z) - labels * z
        )

        gradient = np.array([
            np.mean(expit(z) - labels)
        ])

        return loss, gradient

    intercept_fit = minimize(
        intercept_objective,
        x0=np.array([0.0]),
        jac=True,
        method="BFGS"
    )

    calibration_intercept = (
        float(intercept_fit.x[0])
        if intercept_fit.success
        else np.nan
    )

    # Calibration slope:
    # fit intercept and slope jointly.

    if np.std(logits) < 1e-10:

        return calibration_intercept, np.nan

    # Detect complete or quasi-complete
    # separation in the one-dimensional
    # calibration regression.

    positive_logits = logits[labels == 1]
    negative_logits = logits[labels == 0]

    separated = (
        positive_logits.min()
        >= negative_logits.max()
    ) or (
        negative_logits.min()
        >= positive_logits.max()
    )

    if separated:

        return calibration_intercept, np.nan

    design = np.column_stack([
        np.ones(len(labels)),
        logits
    ])

    def slope_objective(parameters):

        z = design @ parameters

        loss = np.mean(
            np.logaddexp(0, z) - labels * z
        )

        gradient = (
            design.T @ (expit(z) - labels)
        ) / len(labels)

        return loss, gradient

    slope_fit = minimize(
        slope_objective,
        x0=np.array([0.0, 1.0]),
        jac=True,
        method="BFGS"
    )

    calibration_slope = (
        float(slope_fit.x[1])
        if slope_fit.success
        else np.nan
    )

    return (
        calibration_intercept,
        calibration_slope
    )


# ==========================================
# 4. METRIC CALCULATION
# ==========================================

def safe_divide(a, b):

    return float(a / b) if b > 0 else np.nan


def calculate_metrics(
    labels,
    probabilities,
    threshold
):

    if len(labels) == 0:

        return {
            metric: np.nan
            for metric in METRICS
        }

    predicted = (
        probabilities >= threshold
    ).astype(int)

    tp = np.sum(
        (labels == 1) & (predicted == 1)
    )

    tn = np.sum(
        (labels == 0) & (predicted == 0)
    )

    fp = np.sum(
        (labels == 0) & (predicted == 1)
    )

    fn = np.sum(
        (labels == 1) & (predicted == 0)
    )

    both_classes = (
        len(np.unique(labels)) == 2
    )

    intercept, slope = estimate_calibration(
        labels,
        probabilities
    )

    return {

        "auroc":
            roc_auc_score(
                labels,
                probabilities
            ) if both_classes else np.nan,

        "auprc":
            average_precision_score(
                labels,
                probabilities
            ) if both_classes else np.nan,

        "sensitivity":
            safe_divide(tp, tp + fn),

        "specificity":
            safe_divide(tn, tn + fp),

        "precision":
            safe_divide(tp, tp + fp),

        "f1_score":
            safe_divide(
                2 * tp,
                2 * tp + fp + fn
            ),

        "false_positive_rate":
            safe_divide(fp, fp + tn),

        "false_alarms_per_true_alarm":
            safe_divide(fp, tp),

        "brier_score":
            float(
                np.mean(
                    (labels - probabilities) ** 2
                )
            ),

        "observed_expected_ratio":
            safe_divide(
                labels.sum(),
                probabilities.sum()
            ),

        "calibration_intercept":
            intercept,

        "calibration_slope":
            slope
    }


# ==========================================
# 5. GROUP SELECTION
# ==========================================

def select_group(indices, group):

    if group == "AF":

        return indices[
            af[indices] == 1
        ]

    if group == "Non-AF":

        return indices[
            af[indices] == 0
        ]

    return indices


# ==========================================
# 6. ORIGINAL POINT ESTIMATES
# ==========================================

model_names = list(MODELS.values())

point_estimates = {}

original_indices = np.arange(len(y))

for model_name in model_names:

    for group in GROUPS:

        idx = select_group(
            original_indices,
            group
        )

        point_estimates[
            (model_name, group)
        ] = calculate_metrics(
            y[idx],
            predictions[model_name][idx],
            thresholds[model_name]
        )

print("\nOriginal point estimates: COMPLETED")


# ==========================================
# 7. PAIRED PATIENT-LEVEL BOOTSTRAP
# ==========================================

# All models use the same resampled patients
# within each bootstrap iteration.
#
# The entire test cohort is resampled,
# allowing subgroup sizes and prevalence
# to vary between iterations.

bootstrap_values = np.full(

    (
        N_BOOTSTRAP,
        len(model_names),
        len(GROUPS),
        len(METRICS)
    ),

    np.nan,

    dtype=float
)

print("\nStarting paired bootstrap...")

for iteration in range(N_BOOTSTRAP):

    sampled_indices = rng.choice(
        original_indices,
        size=len(original_indices),
        replace=True
    )

    for group_index, group in enumerate(
        GROUPS
    ):

        idx = select_group(
            sampled_indices,
            group
        )

        for model_index, model_name in enumerate(
            model_names
        ):

            values = calculate_metrics(

                y[idx],

                predictions[model_name][idx],

                thresholds[model_name]
            )

            bootstrap_values[
                iteration,
                model_index,
                group_index,
                :
            ] = [
                values[metric]
                for metric in METRICS
            ]

    if (iteration + 1) % 100 == 0:

        print(
            f"Bootstrap "
            f"{iteration + 1}/{N_BOOTSTRAP}"
        )


# ==========================================
# 8. CONFIDENCE INTERVAL FUNCTION
# ==========================================

def confidence_interval(values):

    valid = values[
        np.isfinite(values)
    ]

    n_valid = len(valid)

    # Avoid reporting unstable intervals
    # if too many replicates are undefined.

    if n_valid < 0.90 * N_BOOTSTRAP:

        return (
            np.nan,
            np.nan,
            n_valid
        )

    lower, upper = np.percentile(
        valid,
        [2.5, 97.5]
    )

    return (
        float(lower),
        float(upper),
        n_valid
    )


# ==========================================
# 9. MODEL CONFIDENCE INTERVALS
# ==========================================

ci_rows = []

for m, model_name in enumerate(model_names):

    for g, group in enumerate(GROUPS):

        for k, metric in enumerate(METRICS):

            values = bootstrap_values[
                :, m, g, k
            ]

            lower, upper, valid = (
                confidence_interval(values)
            )

            ci_rows.append({

                "model": model_name,

                "group": group,

                "metric": metric,

                "estimate":
                    point_estimates[
                        (model_name, group)
                    ][metric],

                "ci_lower": lower,

                "ci_upper": upper,

                "valid_iterations": valid,

                "total_iterations":
                    N_BOOTSTRAP
            })

confidence_intervals = pd.DataFrame(
    ci_rows
)

confidence_intervals.to_csv(

    OUTPUT / "bootstrap_confidence_intervals.csv",

    index=False
)


# ==========================================
# 10. PAIRED MODEL COMPARISONS
# ==========================================

COMPARISONS = [

    (
        "Rhythm XGBoost",
        "Baseline XGBoost"
    ),

    (
        "Weighted MLP",
        "Standard MLP"
    ),

    (
        "Rhythm-Gated NN",
        "Standard MLP"
    ),

    (
        "Rhythm-Gated NN",
        "Rhythm XGBoost"
    ),

    (
        "Rhythm-Gated NN",
        "Baseline XGBoost"
    ),

    (
        "Rhythm-Gated NN",
        "Ungated NN"
    )
]

comparison_rows = []

for proposed, comparator in COMPARISONS:

    proposed_index = model_names.index(
        proposed
    )

    comparator_index = model_names.index(
        comparator
    )

    for g, group in enumerate(GROUPS):

        for k, metric in enumerate(METRICS):

            differences = (

                bootstrap_values[
                    :, proposed_index, g, k
                ]

                - bootstrap_values[
                    :, comparator_index, g, k
                ]
            )

            lower, upper, valid = (
                confidence_interval(differences)
            )

            difference = (

                point_estimates[
                    (proposed, group)
                ][metric]

                - point_estimates[
                    (comparator, group)
                ][metric]
            )

            excludes_zero = (

                bool(
                    lower > 0 or upper < 0
                )

                if np.isfinite(lower)
                and np.isfinite(upper)

                else None
            )

            comparison_rows.append({

                "model": proposed,

                "comparator": comparator,

                "group": group,

                "metric": metric,

                "difference": difference,

                "ci_lower": lower,

                "ci_upper": upper,

                "ci_excludes_zero":
                    excludes_zero,

                "valid_iterations": valid
            })

paired_comparisons = pd.DataFrame(
    comparison_rows
)

paired_comparisons.to_csv(

    OUTPUT / "paired_model_comparisons.csv",

    index=False
)


# ==========================================
# 11. AF PERFORMANCE GAP INTERVALS
# ==========================================

gap_rows = []

af_index = GROUPS.index("AF")

non_af_index = GROUPS.index("Non-AF")

for m, model_name in enumerate(model_names):

    for k, metric in enumerate(METRICS):

        differences = (

            bootstrap_values[
                :, m, af_index, k
            ]

            - bootstrap_values[
                :, m, non_af_index, k
            ]
        )

        lower, upper, valid = (
            confidence_interval(differences)
        )

        original_gap = (

            point_estimates[
                (model_name, "AF")
            ][metric]

            - point_estimates[
                (model_name, "Non-AF")
            ][metric]
        )

        gap_rows.append({

            "model": model_name,

            "metric": metric,

            "AF_minus_Non_AF":
                original_gap,

            "ci_lower": lower,

            "ci_upper": upper,

            "valid_iterations": valid
        })

gap_intervals = pd.DataFrame(gap_rows)

gap_intervals.to_csv(

    OUTPUT / "af_gap_confidence_intervals.csv",

    index=False
)


# ==========================================
# 12. CALIBRATION SUMMARY
# ==========================================

calibration_summary = (

    confidence_intervals[

        confidence_intervals["metric"].isin([

            "calibration_intercept",

            "calibration_slope",

            "observed_expected_ratio",

            "brier_score"
        ])
    ].copy()
)

calibration_summary.to_csv(

    OUTPUT / "calibration_summary.csv",

    index=False
)


# ==========================================
# 13. SAVE BOOTSTRAP ARRAYS
# ==========================================

np.savez_compressed(

    OUTPUT / "bootstrap_distributions.npz",

    values=bootstrap_values,

    models=np.array(model_names),

    groups=np.array(GROUPS),

    metrics=np.array(METRICS)
)


# ==========================================
# 14. PLOT CONFIGURATION
# ==========================================

plt.rcParams.update({

    "font.size": 11,

    "figure.dpi": 150,

    "savefig.dpi": 300,

    "axes.spines.top": False,

    "axes.spines.right": False
})


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(

        FIGURES / filename,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 15. CONFIDENCE INTERVAL FOREST PLOTS
# ==========================================

def forest_plot(
    frame,
    title,
    filename,
    reference_line=None
):

    frame = frame.reset_index(drop=True)

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for i, row in frame.iterrows():

        if np.isfinite(row["estimate"]):

            ax.scatter(

                row["estimate"],

                i,

                color="#527A9D",

                s=45,

                zorder=3
            )

        if (
            np.isfinite(row["ci_lower"])
            and np.isfinite(row["ci_upper"])
        ):

            ax.hlines(

                i,

                row["ci_lower"],

                row["ci_upper"],

                color="#527A9D",

                linewidth=2
            )

    ax.set_yticks(
        np.arange(len(frame))
    )

    ax.set_yticklabels(frame["model"])

    ax.invert_yaxis()

    if reference_line is not None:

        ax.axvline(

            reference_line,

            linestyle="--",

            color="gray"
        )

    ax.set_xlabel(
        "Estimate and 95% Confidence Interval"
    )

    ax.set_title(PREFIX + title)

    ax.grid(
        axis="x",
        alpha=0.2
    )

    save_figure(fig, filename)


plots = [

    (
        "Overall",
        "auroc",
        "Overall AUROC",
        "overall_auroc_ci.png",
        0.5
    ),

    (
        "AF",
        "auroc",
        "AF Subgroup AUROC",
        "af_auroc_ci.png",
        0.5
    ),

    (
        "Overall",
        "auprc",
        "Overall Average Precision",
        "overall_auprc_ci.png",
        float(y.mean())
    ),

    (
        "AF",
        "false_positive_rate",
        "AF False Positive Rate",
        "af_fpr_ci.png",
        None
    ),

    (
        "AF",
        "false_alarms_per_true_alarm",
        "AF False Alarm Burden",
        "af_false_alarm_burden_ci.png",
        None
    ),

    (
        "AF",
        "sensitivity",
        "AF Sensitivity",
        "af_sensitivity_ci.png",
        None
    ),

    (
        "Overall",
        "brier_score",
        "Overall Brier Score",
        "overall_brier_ci.png",
        None
    ),

    (
        "Overall",
        "calibration_slope",
        "Overall Calibration Slope",
        "calibration_slope_ci.png",
        1.0
    ),

    (
        "AF",
        "observed_expected_ratio",
        "AF Observed/Expected Ratio",
        "af_oe_ratio_ci.png",
        1.0
    )
]

for group, metric, title, filename, ref in plots:

    frame = confidence_intervals[

        (confidence_intervals["group"] == group)

        & (
            confidence_intervals["metric"]
            == metric
        )
    ]

    forest_plot(

        frame,

        title,

        filename,

        reference_line=ref
    )


# ==========================================
# 16. AF PERFORMANCE GAP PLOT
# ==========================================

frame = gap_intervals[

    gap_intervals["metric"]
    == "false_positive_rate"

].rename(columns={

    "AF_minus_Non_AF": "estimate"
})

forest_plot(

    frame,

    "AF Minus Non-AF False Positive Rate",

    "af_fpr_gap_ci.png",

    reference_line=0.0
)


# ==========================================
# 17. GATED MODEL PAIRED COMPARISON
# ==========================================

frame = paired_comparisons[

    (
        paired_comparisons["model"]
        == "Rhythm-Gated NN"
    )

    & (
        paired_comparisons["group"]
        == "AF"
    )

    & (
        paired_comparisons["metric"]
        == "false_positive_rate"
    )

].copy()

frame["model"] = frame["comparator"]

frame["estimate"] = frame["difference"]

forest_plot(

    frame,

    "AF FPR: Gated NN Minus Comparator",

    "gated_paired_fpr_comparison.png",

    reference_line=0.0
)


# ==========================================
# 18. PRINT MAIN RESULTS
# ==========================================

print("\n--- AF CONFIDENCE INTERVALS ---")

print(

    confidence_intervals[

        (confidence_intervals["group"] == "AF")

        & confidence_intervals["metric"].isin([

            "auroc",

            "false_positive_rate",

            "sensitivity"
        ])

    ][[

        "model",

        "metric",

        "estimate",

        "ci_lower",

        "ci_upper"

    ]].round(4).to_string(index=False)
)

print("\n--- CALIBRATION SUMMARY ---")

print(

    calibration_summary[

        (
            calibration_summary["group"]
            == "Overall"
        )

    ][[

        "model",

        "metric",

        "estimate",

        "ci_lower",

        "ci_upper"

    ]].round(4).to_string(index=False)
)

print("\n--- PAIRED GATING COMPARISON ---")

print(

    paired_comparisons[

        (
            paired_comparisons["model"]
            == "Rhythm-Gated NN"
        )

        & (
            paired_comparisons["comparator"]
            == "Ungated NN"
        )

        & (
            paired_comparisons["group"]
            == "AF"
        )

    ].round(4).to_string(index=False)
)


# ==========================================
# 19. FINAL VALIDATION
# ==========================================

expected_rows = (

    len(model_names)

    * len(GROUPS)

    * len(METRICS)
)

assert len(
    confidence_intervals
) == expected_rows

valid_ci = confidence_intervals.dropna(

    subset=[
        "ci_lower",
        "ci_upper"
    ]
)

assert (

    valid_ci["ci_lower"]

    <= valid_ci["ci_upper"]

).all()

summary = {

    "mode": MODE,

    "synthetic_data": MODE == "demo",

    "models": len(model_names),

    "bootstrap_iterations": N_BOOTSTRAP,

    "confidence_level": 0.95,

    "confidence_interval_method":
        "Percentile paired patient bootstrap",

    "test_patients": len(y),

    "af_patients": int((af == 1).sum()),

    "metrics_per_group": len(METRICS),

    "confidence_intervals_generated":
        len(confidence_intervals),

    "undefined_confidence_intervals":

        int(
            confidence_intervals[
                "ci_lower"
            ].isna().sum()
        ),

    "paired_comparisons":
        len(paired_comparisons),

    "figures_generated":

        len(
            list(FIGURES.glob("*.png"))
        ),

    "random_seed": SEED,

    "multiplicity_adjustment": "none",

    "thresholds_fixed": True
}

with open(

    OUTPUT / "statistical_summary.json",

    "w",

    encoding="utf-8"

) as f:

    json.dump(summary, f, indent=4)

print("\n--- STATISTICAL SUMMARY ---")

for key, value in summary.items():

    print(f"{key}: {value}")

print("\nValidation checks: PASSED")

print("Paired bootstrap: COMPLETED")

print("Confidence intervals: COMPLETED")

print("Calibration analysis: COMPLETED")

print("AF performance gap analysis: COMPLETED")

print("\nOutput directory:")
print(OUTPUT)

if MODE == "demo":

    print(

        "\nAll statistical results are "

        "synthetic software-testing results."
    )

print("\n" + "=" * 70)
print("STEP 19 COMPLETED")
print("=" * 70)
