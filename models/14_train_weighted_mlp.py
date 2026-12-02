
from pathlib import Path
import argparse
import json
import random
import copy

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

import torch
import torch.nn as nn

from torch.utils.data import (
    TensorDataset,
    DataLoader
)

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    roc_curve,
    precision_recall_curve
)

from sklearn.calibration import calibration_curve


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

SEED = 42
BATCH_SIZE = 128
LEARNING_RATE = 0.001
MAX_EPOCHS = 100
PATIENCE = 15
TARGET_SENSITIVITY = 0.80

DATA = (
    ROOT / "data" / "processed"
    / "model_ready" / MODE
)

OUTPUT = (
    ROOT / "results" / MODE
    / "weighted_mlp"
)

FIGURES = OUTPUT / "figures"

FIGURES.mkdir(
    parents=True,
    exist_ok=True
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# CPU execution for reproducible testing.

DEVICE = torch.device("cpu")

torch.set_num_threads(4)

print("=" * 70)
print("STEP 14: WEIGHTED MLP")
print("=" * 70)

print("Execution mode:", MODE.upper())
print("Device:", DEVICE)

if MODE == "demo":
    print(
        "WARNING: SYNTHETIC DATA - "
        "SOFTWARE TESTING ONLY"
    )


# ==========================================
# 2. VERIFY DATA MODE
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


# ==========================================
# 3. LOAD MODEL ARRAYS
# ==========================================

arrays = np.load(
    DATA / "model_arrays.npz",
    allow_pickle=False
)

X_train = arrays["X_standard_train"]
X_val = arrays["X_standard_validation"]
X_test = arrays["X_standard_test"]

y_train = arrays["y_train"]
y_val = arrays["y_validation"]
y_test = arrays["y_test"]

af_train = arrays["af_train"]
af_val = arrays["af_validation"]
af_test = arrays["af_test"]

# AF-aware sample weighting
n_total = len(af_train)
n_af = int((af_train == 1).sum())
n_non_af = int((af_train == 0).sum())

if n_af == 0 or n_non_af == 0:
    raise ValueError("Both rhythm groups are required.")

weight_af = n_total / (2 * n_af)
weight_non_af = n_total / (2 * n_non_af)
sample_weights = np.where(
    af_train == 1,
    weight_af,
    weight_non_af
).astype(np.float32)

assert np.isfinite(sample_weights).all()
assert (sample_weights > 0).all()
assert np.isclose(sample_weights.mean(), 1.0)

print("\n--- AF SAMPLE WEIGHTING ---")
print("AF training patients:", n_af)
print("Non-AF training patients:", n_non_af)
print("AF weight:", weight_af)
print("Non-AF weight:", weight_non_af)
print("Relative AF weight:", weight_af / weight_non_af)

with open(
    DATA / "encoded_feature_names.json",
    encoding="utf-8"
) as f:
    feature_names = json.load(f)["standard"]

INPUT_DIM = X_train.shape[1]

assert INPUT_DIM == len(feature_names)

assert X_val.shape[1] == INPUT_DIM
assert X_test.shape[1] == INPUT_DIM

for X, y in [
    (X_train, y_train),
    (X_val, y_val),
    (X_test, y_test)
]:
    assert np.isfinite(X).all()
    assert len(X) == len(y)
    assert set(y) == {0, 1}

print("\n--- DATA DIMENSIONS ---")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


# ==========================================
# 4. VERIFY FEATURE EXCLUSION
# ==========================================

with open(
    ROOT / "feature_config.json",
    encoding="utf-8"
) as f:
    config = json.load(f)

rhythm_only = (
    set(config["rhythm_aware_features"])
    - set(config["standard_features"])
)

assert not (
    set(feature_names) & rhythm_only
)

print("Rhythm feature exclusion: PASSED")


# ==========================================
# 5. PREPARE PYTORCH DATA
# ==========================================

def make_dataset(X, y):

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    )

    y_tensor = torch.tensor(
        y,
        dtype=torch.float32
    ).reshape(-1, 1)

    return TensorDataset(
        X_tensor,
        y_tensor
    )


generator = torch.Generator()
generator.manual_seed(SEED)

weighted_train_dataset = TensorDataset(
    torch.tensor(X_train, dtype=torch.float32),
    torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1),
    torch.tensor(sample_weights, dtype=torch.float32).reshape(-1, 1)
)

train_loader = DataLoader(
    weighted_train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=generator
)

val_loader = DataLoader(
    make_dataset(X_val, y_val),
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==========================================
# 6. DEFINE WEIGHTED MLP
# ==========================================

class WeightedMLP(nn.Module):

    def __init__(self, input_dim):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1)
        )

    def forward(self, x):

        return self.network(x)


model = WeightedMLP(
    INPUT_DIM
).to(DEVICE)

# BCEWithLogitsLoss includes sigmoid
# internally for numerical stability.

# Unweighted validation loss
criterion = nn.BCEWithLogitsLoss()

# Individual training losses for weighting
weighted_criterion = nn.BCEWithLogitsLoss(reduction="none")

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

print("\n--- MODEL ARCHITECTURE ---")
print(model)

print(
    "Trainable parameters:",
    sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
)


# ==========================================
# 7. TRAINING LOOP
# ==========================================

history = []

best_val_loss = float("inf")

best_state = None
best_epoch = 0
epochs_without_improvement = 0

print("\nTraining weighted MLP...")

for epoch in range(1, MAX_EPOCHS + 1):

    # Weighted training phase

    model.train()

    running_loss = 0.0

    for X_batch, y_batch, weights_batch in train_loader:

        X_batch = X_batch.to(DEVICE)
        y_batch = y_batch.to(DEVICE)
        weights_batch = weights_batch.to(DEVICE)

        optimizer.zero_grad()

        logits = model(X_batch)

        individual_losses = weighted_criterion(logits, y_batch)
        loss = (individual_losses * weights_batch).mean()

        loss.backward()
        optimizer.step()

        running_loss += (
            loss.item() * len(X_batch)
        )

    train_loss = (
        running_loss / len(X_train)
    )

    # Validation phase.

    model.eval()

    running_val_loss = 0.0

    val_probabilities = []

    with torch.no_grad():

        for X_batch, y_batch in val_loader:

            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            logits = model(X_batch)

            loss = criterion(
                logits,
                y_batch
            )

            running_val_loss += (
                loss.item() * len(X_batch)
            )

            probabilities = (
                torch.sigmoid(logits)
                .cpu()
                .numpy()
                .ravel()
            )

            val_probabilities.extend(
                probabilities
            )

    val_loss = (
        running_val_loss / len(X_val)
    )

    val_auc = roc_auc_score(
        y_val,
        val_probabilities
    )

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "validation_loss": val_loss,
        "validation_auroc": val_auc
    })

    print(
        f"Epoch {epoch:03d} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val AUC: {val_auc:.4f}"
    )

    # Early stopping based on
    # validation loss only.

    if val_loss < best_val_loss - 1e-5:

        best_val_loss = val_loss

        best_state = copy.deepcopy(
            model.state_dict()
        )

        best_epoch = epoch

        epochs_without_improvement = 0

    else:

        epochs_without_improvement += 1

    if (
        epochs_without_improvement
        >= PATIENCE
    ):

        print("\nEarly stopping triggered.")
        break

if best_state is None:
    raise RuntimeError(
        "No valid model checkpoint."
    )

# Restore best validation checkpoint.

model.load_state_dict(best_state)

model.eval()

print("\nTraining completed.")
print("Best epoch:", best_epoch)
print("Best validation loss:", best_val_loss)


# ==========================================
# 8. SAVE MODEL AND HISTORY
# ==========================================

torch.save(
    {
        "model_state_dict":
            model.state_dict(),

        "input_dim": INPUT_DIM,

        "feature_names": feature_names,

        "best_epoch": best_epoch,

        "mode": MODE
    },
    OUTPUT / "weighted_mlp.pt"
)

history_df = pd.DataFrame(history)

history_df.to_csv(
    OUTPUT / "training_history.csv",
    index=False
)


# ==========================================
# 9. PREDICT PROBABILITIES
# ==========================================

def predict_probabilities(X):

    model.eval()

    X_tensor = torch.tensor(
        X,
        dtype=torch.float32
    )

    loader = DataLoader(
        TensorDataset(X_tensor),
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    probabilities = []

    with torch.no_grad():

        for (batch,) in loader:

            logits = model(
                batch.to(DEVICE)
            )

            prob = (
                torch.sigmoid(logits)
                .cpu()
                .numpy()
                .ravel()
            )

            probabilities.append(prob)

    return np.concatenate(probabilities)


train_prob = predict_probabilities(
    X_train
)

val_prob = predict_probabilities(
    X_val
)


# ==========================================
# 10. VALIDATION THRESHOLD
# ==========================================

def select_threshold(y_true, probabilities):

    fpr, tpr, thresholds = roc_curve(
        y_true,
        probabilities,
        drop_intermediate=False
    )

    candidates = thresholds[
        (tpr >= TARGET_SENSITIVITY)
        & np.isfinite(thresholds)
    ]

    if len(candidates) == 0:

        raise ValueError(
            "No qualifying threshold."
        )

    return float(candidates.max())


threshold = select_threshold(
    y_val,
    val_prob
)

validation_sensitivity = recall_score(
    y_val,
    (val_prob >= threshold).astype(int)
)

assert (
    validation_sensitivity
    >= TARGET_SENSITIVITY
)

print("\n--- VALIDATION THRESHOLD ---")
print("Selected threshold:", threshold)

print(
    "Validation sensitivity:",
    validation_sensitivity
)

# Test data evaluated only after
# the threshold is fixed.

test_prob = predict_probabilities(
    X_test
)


# ==========================================
# 11. EVALUATION METRICS
# ==========================================

def calculate_metrics(
    y_true,
    probabilities,
    threshold,
    group_name
):

    predicted = (
        probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predicted,
        labels=[0, 1]
    ).ravel()

    both_classes = (
        len(np.unique(y_true)) == 2
    )

    expected = probabilities.sum()

    return {

        "group": group_name,

        "patients": len(y_true),

        "positive_events":
            int(y_true.sum()),

        "negative_events":
            int((y_true == 0).sum()),

        "threshold": threshold,

        "auroc":
            roc_auc_score(
                y_true,
                probabilities
            ) if both_classes else np.nan,

        "auprc":
            average_precision_score(
                y_true,
                probabilities
            ) if both_classes else np.nan,

        "accuracy":
            accuracy_score(
                y_true,
                predicted
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true,
                predicted
            ) if both_classes else np.nan,

        "precision":
            precision_score(
                y_true,
                predicted,
                zero_division=0
            ),

        "sensitivity":
            tp / (tp + fn)
            if tp + fn > 0 else np.nan,

        "specificity":
            tn / (tn + fp)
            if tn + fp > 0 else np.nan,

        "f1_score":
            f1_score(
                y_true,
                predicted,
                zero_division=0
            ),

        "false_positive_rate":
            fp / (fp + tn)
            if fp + tn > 0 else np.nan,

        "false_alarms_per_true_alarm":
            fp / tp
            if tp > 0 else np.nan,

        "brier_score":
            brier_score_loss(
                y_true,
                probabilities
            ),

        "observed_expected_ratio":
            y_true.sum() / expected
            if expected > 0 else np.nan,

        "true_positive": int(tp),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn)
    }


# ==========================================
# 12. OVERALL PERFORMANCE
# ==========================================

overall_results = []

for name, labels, probabilities in [

    ("Training", y_train, train_prob),

    ("Validation", y_val, val_prob),

    ("Testing", y_test, test_prob)
]:

    overall_results.append(
        calculate_metrics(
            labels,
            probabilities,
            threshold,
            name
        )
    )

overall_results = pd.DataFrame(
    overall_results
)

overall_results.to_csv(
    OUTPUT / "overall_metrics.csv",
    index=False
)

print("\n--- OVERALL MODEL PERFORMANCE ---")

print(
    overall_results[[
        "group",
        "patients",
        "auroc",
        "auprc",
        "sensitivity",
        "specificity",
        "f1_score",
        "brier_score"
    ]].round(4).to_string(index=False)
)


# ==========================================
# 13. AF SUBGROUP EVALUATION
# ==========================================

groups = {

    "Overall":
        np.ones(len(y_test), dtype=bool),

    "AF":
        af_test == 1,

    "Non-AF":
        af_test == 0
}

subgroup_results = []

for name, mask in groups.items():

    subgroup_results.append(
        calculate_metrics(
            y_test[mask],
            test_prob[mask],
            threshold,
            name
        )
    )

subgroup_results = pd.DataFrame(
    subgroup_results
)

subgroup_results.to_csv(
    OUTPUT / "subgroup_metrics.csv",
    index=False
)

print("\n--- AF SUBGROUP PERFORMANCE ---")

print(
    subgroup_results.round(4)
    .to_string(index=False)
)


# ==========================================
# 14. AF PERFORMANCE GAPS
# ==========================================

af_row = subgroup_results.loc[
    subgroup_results["group"] == "AF"
].iloc[0]

non_af_row = subgroup_results.loc[
    subgroup_results["group"] == "Non-AF"
].iloc[0]

gap_metrics = [

    "auroc",
    "auprc",
    "sensitivity",
    "specificity",
    "precision",
    "false_positive_rate",
    "false_alarms_per_true_alarm",
    "brier_score",
    "observed_expected_ratio"
]

gap_results = pd.DataFrame([

    {
        "metric": metric,
        "AF": af_row[metric],
        "Non_AF": non_af_row[metric],
        "AF_minus_Non_AF":
            af_row[metric] - non_af_row[metric]
    }

    for metric in gap_metrics
])

gap_results.to_csv(
    OUTPUT / "af_performance_gap.csv",
    index=False
)

print("\n--- AF PERFORMANCE GAPS ---")

print(
    gap_results.round(4)
    .to_string(index=False)
)


# ==========================================
# 15. SAVE PREDICTIONS
# ==========================================

predictions = pd.DataFrame({

    "subject_id":
        arrays["patient_ids_test"],

    "actual_outcome": y_test,

    "af_status": af_test,

    "predicted_probability": test_prob,

    "predicted_label":
        (test_prob >= threshold).astype(int),

    "threshold": threshold
})

predictions.to_csv(
    OUTPUT / "test_predictions.csv",
    index=False
)


# ==========================================
# 16. PLOT CONFIGURATION
# ==========================================

plt.rcParams.update({

    "font.size": 11,
    "figure.dpi": 150,
    "savefig.dpi": 300,

    "axes.spines.top": False,
    "axes.spines.right": False
})

COLORS = {
    "Overall": "#334155",
    "AF": "#C46D36",
    "Non-AF": "#527A9D"
}

PREFIX = (
    "Synthetic Test - "
    if MODE == "demo"
    else ""
)


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURES / filename,
        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 17. TRAINING LOSS GRAPH
# ==========================================

fig, ax = plt.subplots(figsize=(7, 5))

ax.plot(
    history_df["epoch"],
    history_df["train_loss"],
    label="Weighted training loss"
)

ax.plot(
    history_df["epoch"],
    history_df["validation_loss"],
    label="Validation loss"
)

ax.axvline(
    best_epoch,
    linestyle="--",
    color="gray",
    label="Best epoch"
)

ax.set_xlabel("Epoch")
ax.set_ylabel("Binary Cross-Entropy Loss")

ax.set_title(
    PREFIX + "Weighted MLP Training"
)

ax.legend()

save_figure(
    fig,
    "training_loss.png"
)


# ==========================================
# 18. ROC CURVE
# ==========================================

fig, ax = plt.subplots(figsize=(7, 6))

for name, mask in groups.items():

    labels = y_test[mask]
    scores = test_prob[mask]

    if len(np.unique(labels)) < 2:
        continue

    fpr, tpr, _ = roc_curve(
        labels,
        scores
    )

    auc = roc_auc_score(
        labels,
        scores
    )

    ax.plot(
        fpr,
        tpr,
        linewidth=2,
        color=COLORS[name],
        label=f"{name} (AUC={auc:.3f})"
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
    PREFIX + "Weighted MLP ROC"
)

ax.legend()

save_figure(fig, "roc_curve.png")


# ==========================================
# 19. PRECISION-RECALL CURVE
# ==========================================

fig, ax = plt.subplots(figsize=(7, 6))

for name, mask in groups.items():

    labels = y_test[mask]
    scores = test_prob[mask]

    if len(np.unique(labels)) < 2:
        continue

    precision, recall, _ = (
        precision_recall_curve(
            labels,
            scores
        )
    )

    ap = average_precision_score(
        labels,
        scores
    )

    ax.plot(
        recall,
        precision,
        linewidth=2,
        color=COLORS[name],
        label=f"{name} (AP={ap:.3f})"
    )

ax.set_xlabel("Recall")
ax.set_ylabel("Precision")

ax.set_title(
    PREFIX + "Weighted MLP Precision-Recall"
)

ax.legend()

save_figure(
    fig,
    "precision_recall_curve.png"
)


# ==========================================
# 20. CONFUSION MATRICES
# ==========================================

for name, mask in groups.items():

    predicted = (
        test_prob[mask] >= threshold
    ).astype(int)

    cm = confusion_matrix(
        y_test[mask],
        predicted,
        labels=[0, 1]
    )

    fig, ax = plt.subplots(
        figsize=(5.5, 5)
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "No Deterioration",
            "Deterioration"
        ]
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        colorbar=False
    )

    ax.set_title(
        PREFIX + f"Weighted MLP: {name}"
    )

    save_figure(
        fig,
        f"confusion_matrix_{name}.png"
    )


# ==========================================
# 21. CALIBRATION CURVE
# ==========================================

fig, ax = plt.subplots(figsize=(7, 6))

for name, mask in groups.items():

    labels = y_test[mask]
    scores = test_prob[mask]

    if len(np.unique(labels)) < 2:
        continue

    observed, predicted = (
        calibration_curve(
            labels,
            scores,
            n_bins=5,
            strategy="quantile"
        )
    )

    ax.plot(
        predicted,
        observed,
        marker="o",
        linewidth=2,
        color=COLORS[name],
        label=name
    )

ax.plot(
    [0, 1],
    [0, 1],
    "--",
    color="gray",
    label="Perfect Calibration"
)

ax.set_xlabel("Mean Predicted Probability")
ax.set_ylabel("Observed Event Frequency")

ax.set_title(
    PREFIX + "Weighted MLP Calibration"
)

ax.legend()

save_figure(
    fig,
    "calibration_curve.png"
)


# ==========================================
# 22. SAVE MODEL CONFIGURATION
# ==========================================

run_config = {

    "model": "Weighted MLP",

    "mode": MODE,

    "synthetic_data":
        MODE == "demo",

    "random_seed": SEED,

    "input_features": INPUT_DIM,

    "hidden_layers": [64, 32],

    "dropout": 0.2,

    "optimizer": "Adam",

    "learning_rate": LEARNING_RATE,

    "batch_size": BATCH_SIZE,

    "max_epochs": MAX_EPOCHS,

    "early_stopping_patience": PATIENCE,

    "best_epoch": best_epoch,

    "best_validation_loss":
        best_val_loss,

    "target_sensitivity":
        TARGET_SENSITIVITY,

    "selected_threshold": threshold,

    "validation_sensitivity":
        float(validation_sensitivity),

    "sample_weighting": "inverse_af_frequency",
    "af_sample_weight": float(weight_af),
    "non_af_sample_weight": float(weight_non_af),
    "af_training_patients": n_af,
    "non_af_training_patients": n_non_af,

    "research_results_allowed":
        False if MODE == "demo" else None
}

with open(
    OUTPUT / "model_configuration.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        run_config,
        f,
        indent=4
    )


# ==========================================
# 23. FINAL VALIDATION
# ==========================================

assert len(predictions) == len(y_test)

assert predictions["subject_id"].is_unique

assert np.isfinite(test_prob).all()

assert (
    (test_prob >= 0)
    & (test_prob <= 1)
).all()

assert (
    subgroup_results["threshold"]
    .nunique() == 1
)

assert validation_sensitivity >= 0.80

print("\nValidation checks: PASSED")

print("Model training: PASSED")
print("Early stopping: PASSED")
print("Threshold selection: PASSED")
print("Subgroup evaluation: PASSED")
print("Prediction generation: PASSED")
print("Model saving: PASSED")

print("\nOutput directory:")
print(OUTPUT)

if MODE == "demo":

    print(
        "\nAll metrics are synthetic "
        "software-testing results."
    )

print("\n" + "=" * 70)
print("STEP 14 COMPLETED")
print("=" * 70)
