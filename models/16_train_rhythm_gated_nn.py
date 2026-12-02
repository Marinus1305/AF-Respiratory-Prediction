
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

# Optional matched-feature ablation.
# Disables gating while retaining
# the other architecture components.

parser.add_argument(
    "--ungated",
    action="store_true"
)

args = parser.parse_args()

MODE = args.mode
USE_GATE = not args.ungated

MODEL_NAME = (
    "rhythm_gated_nn"
    if USE_GATE
    else "ungated_ablation"
)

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
    / MODEL_NAME
)

FIGURES = OUTPUT / "figures"

FIGURES.mkdir(
    parents=True,
    exist_ok=True
)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

torch.set_num_threads(4)

DEVICE = torch.device("cpu")

print("=" * 70)
print("STEP 16: RHYTHM-GATED NEURAL NETWORK")
print("=" * 70)

print("Mode:", MODE.upper())
print("Device:", DEVICE)
print("Gating enabled:", USE_GATE)

if MODE == "demo":
    print(
        "WARNING: SYNTHETIC DATA - "
        "SOFTWARE TESTING ONLY"
    )


# ==========================================
# 2. VERIFY EXECUTION MODE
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

with open(
    DATA / "encoded_feature_names.json",
    encoding="utf-8"
) as f:
    feature_names = json.load(f)

splits = {}

for split in [
    "train",
    "validation",
    "test"
]:

    splits[split] = {

        "hr":
            arrays[f"X_gated_hr_{split}"],

        "context":
            arrays[f"X_gated_context_{split}"],

        "other":
            arrays[f"X_gated_other_{split}"],

        "y":
            arrays[f"y_{split}"],

        "af":
            arrays[f"af_{split}"],

        "patient_ids":
            arrays[f"patient_ids_{split}"]
    }

HR_DIM = splits["train"]["hr"].shape[1]

CONTEXT_DIM = (
    splits["train"]["context"].shape[1]
)

OTHER_DIM = (
    splits["train"]["other"].shape[1]
)

print("\n--- MODEL INPUT DIMENSIONS ---")

print("Heart rate features:", HR_DIM)
print("Rhythm context features:", CONTEXT_DIM)
print("Other clinical features:", OTHER_DIM)

print(
    "Total features:",
    HR_DIM + CONTEXT_DIM + OTHER_DIM
)

for name, split in splits.items():

    print(
        name,
        "patients:",
        len(split["y"])
    )

    assert split["hr"].shape[1] == HR_DIM

    assert (
        split["context"].shape[1]
        == CONTEXT_DIM
    )

    assert (
        split["other"].shape[1]
        == OTHER_DIM
    )

    assert set(split["y"]) == {0, 1}

    assert set(split["af"]) == {0, 1}

    for key in ["hr", "context", "other"]:

        assert np.isfinite(
            split[key]
        ).all()

        assert (
            len(split[key])
            == len(split["y"])
        )


# ==========================================
# 4. FEATURE VERIFICATION
# ==========================================

with open(
    ROOT / "feature_config.json",
    encoding="utf-8"
) as f:
    config = json.load(f)

hr_names = feature_names["gated_hr"]

context_names = feature_names["gated_context"]

other_names = feature_names["gated_other"]

assert len(hr_names) == HR_DIM
assert len(context_names) == CONTEXT_DIM
assert len(other_names) == OTHER_DIM

assert set(hr_names) == set(
    config["gated_hr_features"]
)

assert set(context_names) == set(
    config["gated_context_features"]
)

assert "af_status" in context_names
assert "af_burden" in context_names

assert "shock_index_max" in hr_names

assert "af_status" not in hr_names
assert "af_status" not in other_names

assert not (
    set(hr_names) & set(other_names)
)

assert not (
    set(context_names) & set(other_names)
)

assert not (
    set(hr_names) & set(context_names)
)

all_names = (
    hr_names + context_names + other_names
)

assert not (
    set(all_names)
    & set(config["forbidden_features"])
)

print("\nFeature separation: PASSED")


# ==========================================
# 5. PREPARE DATA LOADERS
# ==========================================

def make_dataset(split):

    return TensorDataset(

        torch.tensor(
            split["hr"],
            dtype=torch.float32
        ),

        torch.tensor(
            split["context"],
            dtype=torch.float32
        ),

        torch.tensor(
            split["other"],
            dtype=torch.float32
        ),

        torch.tensor(
            split["y"],
            dtype=torch.float32
        ).reshape(-1, 1)
    )


generator = torch.Generator()
generator.manual_seed(SEED)

train_loader = DataLoader(
    make_dataset(splits["train"]),
    batch_size=BATCH_SIZE,
    shuffle=True,
    generator=generator
)

val_loader = DataLoader(
    make_dataset(splits["validation"]),
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    make_dataset(splits["test"]),
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ==========================================
# 6. DEFINE PROPOSED ARCHITECTURE
# ==========================================

class RhythmGatedNN(nn.Module):

    def __init__(
        self,
        hr_dim,
        context_dim,
        other_dim,
        use_gate=True
    ):

        super().__init__()

        self.use_gate = use_gate

        # Heart rate encoder.

        self.hr_encoder = nn.Sequential(

            nn.Linear(hr_dim, 32),

            nn.ReLU(),

            nn.Dropout(0.2)
        )

        # Rhythm-conditioned scalar gate.

        self.gate_network = nn.Sequential(

            nn.Linear(context_dim, 16),

            nn.ReLU(),

            nn.Linear(16, 1),

            nn.Sigmoid()
        )

        # Other clinical feature encoder.

        self.other_encoder = nn.Sequential(

            nn.Linear(other_dim, 32),

            nn.ReLU(),

            nn.Dropout(0.2)
        )

        # Direct rhythm context pathway.
        # Used only in matched-feature
        # ungated comparison below.

        self.context_encoder = nn.Sequential(

            nn.Linear(context_dim, 32),

            nn.ReLU(),

            nn.Dropout(0.2)
        )

        # Same prediction head dimension
        # for both execution variants.

        self.classifier = nn.Sequential(

            nn.Linear(64, 32),

            nn.ReLU(),

            nn.Dropout(0.2),

            nn.Linear(32, 1)
        )

        if self.use_gate:

            # The direct context encoder
            # is not used in the gated model.

            self.context_encoder.requires_grad_(
                False
            )

        else:

            # The gate network is not used
            # in the ungated comparison.

            self.gate_network.requires_grad_(
                False
            )

    def forward(
        self,
        hr,
        context,
        other
    ):

        hr_embedding = self.hr_encoder(hr)

        other_embedding = (
            self.other_encoder(other)
        )

        if self.use_gate:

            gate = self.gate_network(context)

            gated_hr = hr_embedding * gate

            combined = torch.cat(
                [gated_hr, other_embedding],
                dim=1
            )

        else:

            # Ungated comparison:
            # rhythm context is added directly
            # to the HR representation.

            gate = torch.ones_like(
                hr_embedding[:, :1]
            )

            context_embedding = (
                self.context_encoder(context)
            )

            ungated_hr = (
                hr_embedding
                + context_embedding
            )

            combined = torch.cat(
                [ungated_hr, other_embedding],
                dim=1
            )

        logits = self.classifier(combined)

        return logits, gate


model = RhythmGatedNN(

    hr_dim=HR_DIM,

    context_dim=CONTEXT_DIM,

    other_dim=OTHER_DIM,

    use_gate=USE_GATE

).to(DEVICE)

criterion = nn.BCEWithLogitsLoss()

optimizer = torch.optim.Adam(

    filter(
        lambda p: p.requires_grad,
        model.parameters()
    ),

    lr=LEARNING_RATE
)

print("\n--- MODEL ARCHITECTURE ---")
print(model)

trainable_parameters = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print(
    "Trainable parameters:",
    trainable_parameters
)


# ==========================================
# 7. TRAINING LOOP
# ==========================================

history = []

best_val_loss = float("inf")
best_state = None
best_epoch = 0
no_improvement = 0

print("\nTraining rhythm-aware network...")

for epoch in range(1, MAX_EPOCHS + 1):

    model.train()

    running_loss = 0.0

    training_gates = []

    for hr, context, other, y in train_loader:

        hr = hr.to(DEVICE)
        context = context.to(DEVICE)
        other = other.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()

        logits, gate = model(
            hr,
            context,
            other
        )

        loss = criterion(logits, y)

        loss.backward()

        optimizer.step()

        running_loss += (
            loss.item() * len(y)
        )

        training_gates.extend(

            gate.detach()
            .cpu()
            .numpy()
            .ravel()
        )

    train_loss = (

        running_loss
        / len(splits["train"]["y"])
    )

    # Validation phase.

    model.eval()

    running_val_loss = 0.0

    val_probabilities = []
    val_gates = []

    with torch.no_grad():

        for hr, context, other, y in val_loader:

            hr = hr.to(DEVICE)
            context = context.to(DEVICE)
            other = other.to(DEVICE)
            y = y.to(DEVICE)

            logits, gate = model(
                hr,
                context,
                other
            )

            loss = criterion(logits, y)

            running_val_loss += (
                loss.item() * len(y)
            )

            val_probabilities.extend(

                torch.sigmoid(logits)
                .cpu()
                .numpy()
                .ravel()
            )

            val_gates.extend(

                gate.cpu()
                .numpy()
                .ravel()
            )

    val_loss = (

        running_val_loss
        / len(splits["validation"]["y"])
    )

    val_auc = roc_auc_score(

        splits["validation"]["y"],

        val_probabilities
    )

    mean_gate = float(
        np.mean(val_gates)
    )

    history.append({

        "epoch": epoch,

        "train_loss": train_loss,

        "validation_loss": val_loss,

        "validation_auroc": val_auc,

        "mean_train_gate":
            float(np.mean(training_gates)),

        "mean_validation_gate":
            mean_gate
    })

    print(

        f"Epoch {epoch:03d} | "

        f"Train Loss: {train_loss:.4f} | "

        f"Val Loss: {val_loss:.4f} | "

        f"Val AUC: {val_auc:.4f} | "

        f"Gate: {mean_gate:.4f}"
    )

    if val_loss < best_val_loss - 1e-5:

        best_val_loss = val_loss

        best_state = copy.deepcopy(
            model.state_dict()
        )

        best_epoch = epoch

        no_improvement = 0

    else:

        no_improvement += 1

    if no_improvement >= PATIENCE:

        print("\nEarly stopping triggered.")

        break

if best_state is None:

    raise RuntimeError(
        "No valid model checkpoint."
    )

model.load_state_dict(best_state)

model.eval()

print("\nTraining completed.")
print("Best epoch:", best_epoch)
print("Best validation loss:", best_val_loss)


# ==========================================
# 8. SAVE MODEL
# ==========================================

torch.save({

    "model_state_dict":
        model.state_dict(),

    "hr_dim": HR_DIM,

    "context_dim": CONTEXT_DIM,

    "other_dim": OTHER_DIM,

    "use_gate": USE_GATE,

    "best_epoch": best_epoch,

    "mode": MODE

}, OUTPUT / f"{MODEL_NAME}.pt")

history_df = pd.DataFrame(history)

history_df.to_csv(

    OUTPUT / "training_history.csv",

    index=False
)


# ==========================================
# 9. PREDICT PROBABILITIES AND GATES
# ==========================================

def predict(split):

    loader = DataLoader(

        make_dataset(split),

        batch_size=BATCH_SIZE,

        shuffle=False
    )

    probabilities = []
    gates = []

    model.eval()

    with torch.no_grad():

        for hr, context, other, y in loader:

            logits, gate = model(

                hr.to(DEVICE),

                context.to(DEVICE),

                other.to(DEVICE)
            )

            probabilities.extend(

                torch.sigmoid(logits)
                .cpu()
                .numpy()
                .ravel()
            )

            gates.extend(

                gate.cpu()
                .numpy()
                .ravel()
            )

    return (

        np.asarray(probabilities),

        np.asarray(gates)
    )


train_prob, train_gates = predict(
    splits["train"]
)

val_prob, val_gates = predict(
    splits["validation"]
)

y_train = splits["train"]["y"]

y_val = splits["validation"]["y"]

y_test = splits["test"]["y"]

af_test = splits["test"]["af"]


# ==========================================
# 10. VALIDATION THRESHOLD
# ==========================================

fpr, tpr, thresholds = roc_curve(

    y_val,

    val_prob,

    drop_intermediate=False
)

candidates = thresholds[

    (tpr >= TARGET_SENSITIVITY)

    & np.isfinite(thresholds)
]

if len(candidates) == 0:

    raise ValueError(
        "Target sensitivity not achievable."
    )

threshold = float(candidates.max())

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

# Test evaluation begins only
# after fixing the threshold.

test_prob, test_gates = predict(
    splits["test"]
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

    expected_events = probabilities.sum()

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
            y_true.sum() / expected_events
            if expected_events > 0 else np.nan,

        "true_positive": int(tp),

        "true_negative": int(tn),

        "false_positive": int(fp),

        "false_negative": int(fn)
    }


# ==========================================
# 12. OVERALL PERFORMANCE
# ==========================================

overall_results = pd.DataFrame([

    calculate_metrics(
        y_train,
        train_prob,
        threshold,
        "Training"
    ),

    calculate_metrics(
        y_val,
        val_prob,
        threshold,
        "Validation"
    ),

    calculate_metrics(
        y_test,
        test_prob,
        threshold,
        "Testing"
    )
])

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

subgroup_results = pd.DataFrame([

    calculate_metrics(

        y_test[mask],

        test_prob[mask],

        threshold,

        name
    )

    for name, mask in groups.items()
])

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
# 15. SAVE TEST PREDICTIONS
# ==========================================

predictions = pd.DataFrame({

    "subject_id":
        splits["test"]["patient_ids"],

    "actual_outcome":
        y_test,

    "af_status":
        af_test,

    "predicted_probability":
        test_prob,

    "predicted_label":
        (test_prob >= threshold).astype(int),

    "gate_value":
        test_gates,

    "threshold":
        threshold
})

predictions["af_group"] = np.where(

    predictions["af_status"] == 1,

    "AF",

    "Non-AF"
)

predictions.to_csv(

    OUTPUT / "test_predictions.csv",

    index=False
)


# ==========================================
# 16. GATE DISTRIBUTION ANALYSIS
# ==========================================

gate_summary = (

    predictions.groupby("af_group")

    ["gate_value"]

    .agg([

        "count",

        "mean",

        "std",

        "min",

        "median",

        "max"
    ])

    .reset_index()
)

gate_summary.to_csv(

    OUTPUT / "gate_summary.csv",

    index=False
)

print("\n--- GATE DISTRIBUTION BY AF GROUP ---")

print(

    gate_summary.round(4)
    .to_string(index=False)
)

af_gate_mean = test_gates[
    af_test == 1
].mean()

non_af_gate_mean = test_gates[
    af_test == 0
].mean()

print("\nMean AF gate:", af_gate_mean)

print(
    "Mean Non-AF gate:",
    non_af_gate_mean
)

print(
    "AF minus Non-AF gate:",
    af_gate_mean - non_af_gate_mean
)


# ==========================================
# 17. GATES BY OUTCOME
# ==========================================

gate_outcome_summary = (

    predictions.groupby([

        "af_group",

        "actual_outcome"
    ])

    ["gate_value"]

    .agg([

        "count",

        "mean",

        "median",

        "std"
    ])

    .reset_index()
)

gate_outcome_summary.to_csv(

    OUTPUT / "gate_by_outcome.csv",

    index=False
)

print("\n--- GATES BY AF GROUP AND OUTCOME ---")

print(

    gate_outcome_summary.round(4)
    .to_string(index=False)
)


# ==========================================
# 18. PLOTTING CONFIGURATION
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

DISPLAY_NAME = (
    "Rhythm-Gated NN"
    if USE_GATE
    else "Ungated Ablation"
)


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(

        FIGURES / filename,

        bbox_inches="tight"
    )

    plt.close(fig)


# ==========================================
# 19. TRAINING LOSS PLOT
# ==========================================

fig, ax = plt.subplots(figsize=(7, 5))

ax.plot(

    history_df["epoch"],

    history_df["train_loss"],

    label="Training loss"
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

    PREFIX + DISPLAY_NAME + " Training"
)

ax.legend()

save_figure(fig, "training_loss.png")


# ==========================================
# 20. ROC CURVE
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
    PREFIX + DISPLAY_NAME + " ROC"
)

ax.legend()

save_figure(fig, "roc_curve.png")


# ==========================================
# 21. PRECISION-RECALL CURVE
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

    PREFIX + DISPLAY_NAME
    + " Precision-Recall"
)

ax.legend()

save_figure(
    fig,
    "precision_recall_curve.png"
)


# ==========================================
# 22. CONFUSION MATRICES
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

        PREFIX + DISPLAY_NAME

        + f": {name}"
    )

    save_figure(

        fig,

        f"confusion_matrix_{name}.png"
    )


# ==========================================
# 23. CALIBRATION CURVE
# ==========================================

fig, ax = plt.subplots(figsize=(7, 6))

for name, mask in groups.items():

    labels = y_test[mask]
    scores = test_prob[mask]

    if len(np.unique(labels)) < 2:
        continue

    observed, predicted = calibration_curve(

        labels,

        scores,

        n_bins=5,

        strategy="quantile"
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

    label="Perfect calibration"
)

ax.set_xlabel(
    "Mean Predicted Probability"
)

ax.set_ylabel(
    "Observed Event Frequency"
)

ax.set_title(

    PREFIX + DISPLAY_NAME

    + " Calibration"
)

ax.legend()

save_figure(fig, "calibration_curve.png")


# ==========================================
# 24. GATE DISTRIBUTION HISTOGRAM
# ==========================================

if USE_GATE:

    fig, ax = plt.subplots(figsize=(7, 5))

    bins = np.linspace(0, 1, 21)

    ax.hist(

        test_gates[af_test == 1],

        bins=bins,

        alpha=0.6,

        density=True,

        color=COLORS["AF"],

        label="AF"
    )

    ax.hist(

        test_gates[af_test == 0],

        bins=bins,

        alpha=0.6,

        density=True,

        color=COLORS["Non-AF"],

        label="Non-AF"
    )

    ax.set_xlabel("Learned Gate Value")

    ax.set_ylabel("Density")

    ax.set_xlim(0, 1)

    ax.set_title(

        PREFIX + "Gate Distribution by AF Status"
    )

    ax.legend()

    save_figure(

        fig,

        "gate_distribution.png"
    )


    # ======================================
    # 25. GATE BOXPLOT
    # ======================================

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.boxplot([

        test_gates[af_test == 1],

        test_gates[af_test == 0]
    ])

    ax.set_xticks([1, 2])

    ax.set_xticklabels([
        "AF",
        "Non-AF"
    ])

    ax.set_ylabel("Learned Gate Value")

    ax.set_ylim(0, 1)

    ax.set_title(

        PREFIX + "Gate Value Comparison"
    )

    save_figure(

        fig,

        "gate_boxplot.png"
    )


    # ======================================
    # 26. GATE EVOLUTION DURING TRAINING
    # ======================================

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(

        history_df["epoch"],

        history_df["mean_train_gate"],

        label="Training gate"
    )

    ax.plot(

        history_df["epoch"],

        history_df["mean_validation_gate"],

        label="Validation gate"
    )

    ax.axvline(

        best_epoch,

        linestyle="--",

        color="gray",

        label="Best epoch"
    )

    ax.set_xlabel("Epoch")

    ax.set_ylabel("Mean Gate Value")

    ax.set_ylim(0, 1)

    ax.set_title(

        PREFIX + "Gate Learning During Training"
    )

    ax.legend()

    save_figure(

        fig,

        "gate_training_history.png"
    )


    # ======================================
    # 27. GATE VERSUS PREDICTED RISK
    # ======================================

    fig, ax = plt.subplots(figsize=(7, 6))

    for name in ["AF", "Non-AF"]:

        mask = groups[name]

        ax.scatter(

            test_gates[mask],

            test_prob[mask],

            alpha=0.35,

            s=16,

            color=COLORS[name],

            label=name
        )

    ax.set_xlabel("Learned Gate Value")

    ax.set_ylabel(
        "Predicted Deterioration Probability"
    )

    ax.set_xlim(0, 1)

    ax.set_title(

        PREFIX + "Gate Value vs Predicted Risk"
    )

    ax.legend()

    save_figure(

        fig,

        "gate_vs_risk.png"
    )


# ==========================================
# 28. SAVE MODEL CONFIGURATION
# ==========================================

run_config = {

    "model": DISPLAY_NAME,

    "mode": MODE,

    "synthetic_data":
        MODE == "demo",

    "gating_enabled": USE_GATE,

    "random_seed": SEED,

    "hr_input_dim": HR_DIM,

    "context_input_dim": CONTEXT_DIM,

    "other_input_dim": OTHER_DIM,

    "hr_embedding_dim": 32,

    "other_embedding_dim": 32,

    "gate_hidden_dim": 16,

    "gate_output_dim": 1,

    "classifier_hidden_dim": 32,

    "dropout": 0.2,

    "optimizer": "Adam",

    "learning_rate": LEARNING_RATE,

    "batch_size": BATCH_SIZE,

    "best_epoch": best_epoch,

    "best_validation_loss":
        best_val_loss,

    "trainable_parameters":
        trainable_parameters,

    "selected_threshold": threshold,

    "target_sensitivity":
        TARGET_SENSITIVITY,

    "validation_sensitivity":
        float(validation_sensitivity),

    "mean_af_gate":
        float(af_gate_mean),

    "mean_non_af_gate":
        float(non_af_gate_mean),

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
# 29. FINAL VALIDATION
# ==========================================

assert np.isfinite(test_prob).all()

assert np.isfinite(test_gates).all()

assert (

    (test_prob >= 0)

    & (test_prob <= 1)

).all()

assert (

    (test_gates >= 0)

    & (test_gates <= 1)

).all()

assert len(test_gates) == len(y_test)

assert predictions["subject_id"].is_unique

assert (

    subgroup_results["threshold"]
    .nunique() == 1
)

assert (
    validation_sensitivity
    >= TARGET_SENSITIVITY
)

if not USE_GATE:

    assert np.allclose(
        test_gates,
        1.0
    )

print("\nValidation checks: PASSED")

print("Feature separation: PASSED")
print("Model training: PASSED")
print("Early stopping: PASSED")
print("Threshold selection: PASSED")
print("Subgroup evaluation: PASSED")
print("Gate range verification: PASSED")
print("Model saving: PASSED")

print("\nOutput directory:")
print(OUTPUT)

if MODE == "demo":

    print(

        "\nAll metrics are synthetic "

        "software-testing results."
    )

print("\n" + "=" * 70)
print("STEP 16 COMPLETED")
print("=" * 70)
