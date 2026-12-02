
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

import xgboost as xgb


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

DATA = (
    ROOT / "data" / "processed"
    / "model_ready" / MODE
)

RESULTS = ROOT / "results" / MODE

OUTPUT = RESULTS / "shap_analysis"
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
    "baseline_xgboost": {
        "name": "Baseline XGBoost",
        "feature_set": "standard"
    },
    "rhythm_xgboost": {
        "name": "Rhythm-Aware XGBoost",
        "feature_set": "rhythm_aware"
    }
}

print("=" * 70)
print("STEP 18: SHAP EXPLAINABILITY ANALYSIS")
print("=" * 70)

print("Execution mode:", MODE.upper())

if MODE == "demo":
    print("SYNTHETIC DATA - SOFTWARE TESTING ONLY")


# ==========================================
# 2. LOAD CONFIGURATION AND DATA
# ==========================================

with open(
    DATA / "execution_metadata.json",
    encoding="utf-8"
) as f:
    metadata = json.load(f)

assert metadata["mode"] == MODE

assert metadata["synthetic_data"] == (
    MODE == "demo"
)

with open(
    ROOT / "feature_config.json",
    encoding="utf-8"
) as f:
    config = json.load(f)

with open(
    DATA / "encoded_feature_names.json",
    encoding="utf-8"
) as f:
    encoded_names = json.load(f)

arrays = np.load(
    DATA / "model_arrays.npz",
    allow_pickle=False
)

y_test = arrays["y_test"]
af_test = arrays["af_test"]

patient_ids = arrays["patient_ids_test"]

assert len(np.unique(patient_ids)) == len(patient_ids)

assert set(af_test) == {0, 1}
assert set(y_test) == {0, 1}

print("\nTest patients:", len(y_test))

print("AF patients:", (af_test == 1).sum())

print("Non-AF patients:", (af_test == 0).sum())


# ==========================================
# 3. FEATURE GROUP DEFINITIONS
# ==========================================

STANDARD_HR = (
    set(config["gated_hr_features"])
    & set(config["standard_features"])
)

ROBUST_HR = (
    set(config["gated_hr_features"])
    - STANDARD_HR
)

RHYTHM_CONTEXT = set(
    config["gated_context_features"]
)


def feature_group(feature):

    if feature in STANDARD_HR:
        return "Standard HR"

    if feature in ROBUST_HR:
        return "Robust HR"

    if feature in RHYTHM_CONTEXT:
        return "Rhythm Context"

    return "Other Clinical"


# ==========================================
# 4. PLOT HELPER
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
# 5. ANALYSIS CONTAINERS
# ==========================================

all_importance = []
all_group_importance = []
all_hr_reliance = []
all_false_positive = []
all_validation = []


# ==========================================
# 6. ANALYZE BOTH XGBOOST MODELS
# ==========================================

for folder, specification in MODELS.items():

    model_name = specification["name"]
    feature_set = specification["feature_set"]

    print("\n" + "=" * 70)
    print("Analyzing:", model_name)
    print("=" * 70)

    model_path = RESULTS / folder

    with open(
        model_path / "model_configuration.json",
        encoding="utf-8"
    ) as f:
        model_config = json.load(f)

    assert model_config["mode"] == MODE

    assert model_config["synthetic_data"] == (
        MODE == "demo"
    )

    threshold = model_config["selected_threshold"]

    feature_names = encoded_names[feature_set]

    X_test = arrays[
        f"X_{feature_set}_test"
    ]

    assert X_test.shape[1] == len(feature_names)

    assert np.isfinite(X_test).all()

    print("Input dimensions:", X_test.shape)

    # ======================================
    # 7. LOAD TRAINED MODEL
    # ======================================

    model = xgb.XGBClassifier()

    model.load_model(
        model_path / "xgboost_model.json"
    )

    booster = model.get_booster()

    # Use the same trees selected through
    # early stopping during model training.

    best_iteration = int(
        model_config["best_iteration"]
    )

    booster = booster[:best_iteration + 1]

    matrix = xgb.DMatrix(X_test)

    # ======================================
    # 8. COMPUTE EXACT TREE SHAP VALUES
    # ======================================

    print("Computing TreeSHAP contributions...")

    contributions = booster.predict(
        matrix,
        pred_contribs=True,
        approx_contribs=False
    )

    shap_values = contributions[:, :-1]

    base_values = contributions[:, -1]

    assert shap_values.shape == X_test.shape

    assert np.isfinite(shap_values).all()

    print("SHAP dimensions:", shap_values.shape)

    # ======================================
    # 9. VERIFY SHAP ADDITIVITY
    # ======================================

    raw_predictions = booster.predict(
        matrix,
        output_margin=True
    )

    reconstructed = (
        base_values
        + shap_values.sum(axis=1)
    )

    max_error = float(
        np.max(
            np.abs(
                reconstructed - raw_predictions
            )
        )
    )

    np.testing.assert_allclose(
        reconstructed,
        raw_predictions,
        atol=1e-4,
        rtol=1e-4
    )

    probabilities = booster.predict(matrix)

    # Verify that explanations correspond
    # to the previously evaluated model.

    saved_predictions = pd.read_csv(
        model_path / "test_predictions.csv"
    )

    saved_predictions = (
        saved_predictions
        .set_index("subject_id")
        .loc[patient_ids]
    )

    np.testing.assert_array_equal(
        saved_predictions["actual_outcome"],
        y_test
    )

    np.testing.assert_array_equal(
        saved_predictions["af_status"],
        af_test
    )

    np.testing.assert_allclose(
        probabilities,
        saved_predictions[
            "predicted_probability"
        ],
        atol=1e-5,
        rtol=1e-5
    )

    print("SHAP additivity: PASSED")

    print(
        "Maximum reconstruction error:",
        max_error
    )

    print("Prediction consistency: PASSED")

    all_validation.append({
        "model": model_name,
        "patients": len(X_test),
        "features": len(feature_names),
        "maximum_additivity_error": max_error,
        "prediction_consistency": True
    })

    predicted_labels = saved_predictions[
        "predicted_label"
    ].to_numpy()

    abs_shap = np.abs(shap_values)

    groups = {
        "Overall": np.ones(
            len(y_test), dtype=bool
        ),
        "AF": af_test == 1,
        "Non-AF": af_test == 0
    }

    # ======================================
    # 10. GLOBAL AND SUBGROUP IMPORTANCE
    # ======================================

    for group_name, mask in groups.items():

        mean_absolute = (
            abs_shap[mask].mean(axis=0)
        )

        mean_signed = (
            shap_values[mask].mean(axis=0)
        )

        importance = pd.DataFrame({
            "model": model_name,
            "group": group_name,
            "feature": feature_names,
            "mean_abs_shap": mean_absolute,
            "mean_signed_shap": mean_signed
        })

        importance["feature_group"] = (
            importance["feature"]
            .map(feature_group)
        )

        importance = importance.sort_values(
            "mean_abs_shap",
            ascending=False
        )

        all_importance.append(importance)

        print(
            f"\n--- TOP 10 FEATURES: "
            f"{group_name} ---"
        )

        print(
            importance[[
                "feature",
                "mean_abs_shap"
            ]].head(10)
            .round(5)
            .to_string(index=False)
        )

        # Aggregate feature importance.

        group_importance = (
            importance.groupby("feature_group")
            .agg(
                total_abs_shap=(
                    "mean_abs_shap", "sum"
                ),
                mean_abs_shap=(
                    "mean_abs_shap", "mean"
                ),
                feature_count=(
                    "feature", "count"
                )
            )
            .reset_index()
        )

        group_importance.insert(
            0, "model", model_name
        )

        group_importance.insert(
            1, "group", group_name
        )

        all_group_importance.append(
            group_importance
        )

        # Top 15 SHAP feature plot.

        top = (
            importance.head(15)
            .sort_values("mean_abs_shap")
        )

        fig, ax = plt.subplots(
            figsize=(9, 7)
        )

        ax.barh(
            top["feature"],
            top["mean_abs_shap"],
            color="#527A9D"
        )

        ax.set_xlabel(
            "Mean Absolute SHAP Value"
        )

        ax.set_title(
            PREFIX + model_name
            + f": {group_name}"
        )

        save_figure(
            fig,
            f"{folder}_shap_{group_name}.png"
        )

    # ======================================
    # 11. SHAP SUMMARY BEESWARM
    # ======================================

    import shap

    explanation = shap.Explanation(
        values=shap_values,
        base_values=base_values,
        data=X_test,
        feature_names=feature_names
    )

    for group_name, mask in groups.items():

        shap.plots.beeswarm(
            explanation[mask],
            max_display=15,
            show=False,
            plot_size=(10, 7)
        )

        fig = plt.gcf()

        plt.title(
            PREFIX + model_name
            + f" SHAP: {group_name}"
        )

        save_figure(
            fig,
            f"{folder}_beeswarm_{group_name}.png"
        )

    # ======================================
    # 12. HEART RATE RELIANCE
    # ======================================

    standard_hr_idx = [
        i for i, feature
        in enumerate(feature_names)
        if feature in STANDARD_HR
    ]

    robust_hr_idx = [
        i for i, feature
        in enumerate(feature_names)
        if feature in ROBUST_HR
    ]

    all_hr_idx = (
        standard_hr_idx + robust_hr_idx
    )

    total_contribution = (
        abs_shap.sum(axis=1)
    )

    standard_hr_contribution = (
        abs_shap[:, standard_hr_idx]
        .sum(axis=1)
    )

    total_hr_contribution = (
        abs_shap[:, all_hr_idx]
        .sum(axis=1)
    )

    # Proportion of absolute attribution.
    # This is not a causal contribution.

    hr_share = np.divide(
        total_hr_contribution,
        total_contribution,
        out=np.full(
            len(X_test), np.nan
        ),
        where=total_contribution > 0
    )

    standard_hr_share = np.divide(
        standard_hr_contribution,
        total_contribution,
        out=np.full(
            len(X_test), np.nan
        ),
        where=total_contribution > 0
    )

    for group_name, mask in groups.items():

        all_hr_reliance.append({
            "model": model_name,
            "group": group_name,
            "patients": int(mask.sum()),

            "mean_total_hr_abs_shap":
                float(
                    total_hr_contribution[mask]
                    .mean()
                ),

            "mean_standard_hr_abs_shap":
                float(
                    standard_hr_contribution[mask]
                    .mean()
                ),

            "mean_hr_attribution_share":
                float(
                    np.nanmean(hr_share[mask])
                ),

            "mean_standard_hr_share":
                float(
                    np.nanmean(
                        standard_hr_share[mask]
                    )
                )
        })

    # ======================================
    # 13. FALSE POSITIVE ANALYSIS
    # ======================================

    signed_hr = (
        shap_values[:, all_hr_idx]
        .sum(axis=1)
    )

    for group_name, group_mask in groups.items():

        outcome_masks = {

            "False Positive": (
                group_mask
                & (y_test == 0)
                & (predicted_labels == 1)
            ),

            "True Negative": (
                group_mask
                & (y_test == 0)
                & (predicted_labels == 0)
            )
        }

        for outcome_name, mask in outcome_masks.items():

            n = int(mask.sum())

            all_false_positive.append({

                "model": model_name,

                "group": group_name,

                "prediction_type": outcome_name,

                "patients": n,

                "mean_predicted_probability":
                    float(
                        probabilities[mask].mean()
                    ) if n else np.nan,

                "mean_hr_abs_shap":
                    float(
                        total_hr_contribution[mask]
                        .mean()
                    ) if n else np.nan,

                "mean_hr_signed_shap":
                    float(
                        signed_hr[mask].mean()
                    ) if n else np.nan,

                "mean_hr_attribution_share":
                    float(
                        np.nanmean(hr_share[mask])
                    ) if n else np.nan
            })

    print("\nModel SHAP analysis: COMPLETED")


# ==========================================
# 14. COMBINE AND SAVE RESULTS
# ==========================================

importance = pd.concat(
    all_importance,
    ignore_index=True
)

group_importance = pd.concat(
    all_group_importance,
    ignore_index=True
)

hr_reliance = pd.DataFrame(
    all_hr_reliance
)

false_positive = pd.DataFrame(
    all_false_positive
)

validation = pd.DataFrame(
    all_validation
)

importance.to_csv(
    OUTPUT / "shap_feature_importance.csv",
    index=False
)

group_importance.to_csv(
    OUTPUT / "shap_group_importance.csv",
    index=False
)

hr_reliance.to_csv(
    OUTPUT / "hr_reliance_summary.csv",
    index=False
)

false_positive.to_csv(
    OUTPUT / "false_positive_shap_analysis.csv",
    index=False
)

validation.to_csv(
    OUTPUT / "shap_validation.csv",
    index=False
)


# ==========================================
# 15. HR RELIANCE COMPARISON
# ==========================================

plot_data = hr_reliance[
    hr_reliance["group"].isin(
        ["AF", "Non-AF"]
    )
]

fig, ax = plt.subplots(figsize=(9, 6))

sns.barplot(
    data=plot_data,
    x="model",
    y="mean_standard_hr_share",
    hue="group",
    palette=["#C46D36", "#527A9D"],
    ax=ax
)

ax.set_xlabel("")

ax.set_ylabel(
    "Mean Standard HR Attribution Share"
)

ax.set_title(
    PREFIX
    + "Standard HR Reliance by AF Status"
)

save_figure(
    fig,
    "standard_hr_reliance_comparison.png"
)


# ==========================================
# 16. TOTAL HR ATTRIBUTION
# ==========================================

fig, ax = plt.subplots(figsize=(9, 6))

sns.barplot(
    data=plot_data,
    x="model",
    y="mean_hr_attribution_share",
    hue="group",
    palette=["#C46D36", "#527A9D"],
    ax=ax
)

ax.set_xlabel("")

ax.set_ylabel(
    "Mean Total HR Attribution Share"
)

ax.set_title(
    PREFIX + "Total HR Feature Reliance"
)

save_figure(
    fig,
    "total_hr_reliance_comparison.png"
)


# ==========================================
# 17. AF FALSE POSITIVE EXPLANATIONS
# ==========================================

af_fp = false_positive[
    false_positive["group"] == "AF"
]

fig, ax = plt.subplots(figsize=(9, 6))

sns.barplot(
    data=af_fp,
    x="model",
    y="mean_hr_signed_shap",
    hue="prediction_type",
    palette=["#C46D36", "#527A9D"],
    ax=ax
)

ax.axhline(
    0,
    linestyle="--",
    color="gray"
)

ax.set_xlabel("")

ax.set_ylabel(
    "Mean Signed HR SHAP (Log-Odds)"
)

ax.set_title(
    PREFIX + "AF False Positive Attribution"
)

save_figure(
    fig,
    "af_false_positive_attribution.png"
)


# ==========================================
# 18. FEATURE GROUP HEATMAP
# ==========================================

overall_importance = group_importance[
    group_importance["group"] == "Overall"
]

heatmap_data = overall_importance.pivot(
    index="model",
    columns="feature_group",
    values="total_abs_shap"
)

fig, ax = plt.subplots(figsize=(10, 4))

sns.heatmap(
    heatmap_data,
    annot=True,
    fmt=".3f",
    cmap="Blues",
    mask=heatmap_data.isna(),
    linewidths=0.5,
    ax=ax
)

ax.set_title(
    PREFIX + "Clinical Feature Group Attribution"
)

save_figure(
    fig,
    "feature_group_shap_heatmap.png"
)


# ==========================================
# 19. FINAL SUMMARY
# ==========================================

print("\n--- HEART RATE RELIANCE SUMMARY ---")

print(
    hr_reliance.round(5)
    .to_string(index=False)
)

print("\n--- FALSE POSITIVE SHAP ANALYSIS ---")

print(
    false_positive.round(5)
    .to_string(index=False)
)

print("\n--- SHAP VALIDATION ---")

print(
    validation.to_string(index=False)
)

summary = {
    "mode": MODE,
    "synthetic_data": MODE == "demo",
    "models_analyzed": len(MODELS),
    "test_patients": len(y_test),
    "af_patients": int((af_test == 1).sum()),
    "non_af_patients": int((af_test == 0).sum()),
    "shap_method": "Exact TreeSHAP",
    "shap_output_scale": "log_odds",
    "additivity_verified": True,
    "prediction_consistency_verified": True,
    "figures_generated": len(
        list(FIGURES.glob("*.png"))
    )
}

with open(
    OUTPUT / "shap_summary.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=4
    )

print("\nValidation checks: PASSED")

print("Output directory:")
print(OUTPUT)

if MODE == "demo":

    print(
        "\nAll SHAP results are synthetic "
        "software-testing results."
    )

print("\n" + "=" * 70)
print("STEP 18 COMPLETED")
print("=" * 70)
