
from pathlib import Path
import pandas as pd

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"

PROCESSED.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("STEP 4: RESPIRATORY DETERIORATION LABELS")
print("=" * 70)

# ==========================================
# 2. LOAD INITIAL COHORT
# ==========================================

date_columns = [
    "intime",
    "outtime",
    "feature_start",
    "feature_end",
    "prediction_time",
    "outcome_start",
    "outcome_end",
    "observation_end",
    "lab_feature_start"
]

cohort = pd.read_csv(
    PROCESSED / "cohort_initial.csv",
    parse_dates=date_columns
)

cohort_ids = set(cohort["stay_id"])

print("\nInitial cohort:", len(cohort))

# ==========================================
# 3. LOAD VENTILATION PROCEDURES
# ==========================================

procedure_map = {
    225792: "IMV",
    225794: "NIV",
    224385: "IMV"
}

procedures = pd.read_csv(
    RAW / "icu" / "procedureevents.csv.gz",
    usecols=[
        "stay_id",
        "itemid",
        "starttime",
        "endtime",
        "statusdescription"
    ]
)

procedures = procedures[
    procedures["stay_id"].isin(cohort_ids)
    & procedures["itemid"].isin(procedure_map)
].copy()

valid_status = [
    "finishedrunning",
    "stopped"
]

procedures = procedures[
    procedures["statusdescription"]
    .str.strip()
    .str.lower()
    .isin(valid_status)
].copy()

procedures["starttime"] = pd.to_datetime(
    procedures["starttime"],
    errors="coerce"
)

procedures["endtime"] = pd.to_datetime(
    procedures["endtime"],
    errors="coerce"
)

procedures = procedures.dropna(
    subset=["starttime", "endtime"]
)

procedures = procedures[
    procedures["endtime"]
    >= procedures["starttime"]
].copy()

procedures["support_type"] = (
    procedures["itemid"].map(procedure_map)
)

procedures["source"] = "procedureevents"

procedure_events = procedures[[
    "stay_id",
    "starttime",
    "endtime",
    "support_type",
    "source",
    "itemid"
]].copy()

print("\n--- PROCEDURE EVIDENCE ---")

print(
    procedure_events["support_type"]
    .value_counts()
    .to_string()
)

# ==========================================
# 4. LOAD RELEVANT CHART EVENTS
# ==========================================

chart_ids = [
    226732,  # Oxygen delivery device
    223849,  # Ventilator mode
    229314   # Hamilton ventilator mode
]

chart_parts = []

for chunk in pd.read_csv(
    RAW / "icu" / "chartevents.csv.gz",
    usecols=[
        "stay_id",
        "itemid",
        "charttime",
        "value"
    ],
    dtype={"value": "string"},
    chunksize=500000
):

    selected = chunk[
        chunk["stay_id"].isin(cohort_ids)
        & chunk["itemid"].isin(chart_ids)
    ].copy()

    if not selected.empty:
        chart_parts.append(selected)

if chart_parts:
    charts = pd.concat(
        chart_parts,
        ignore_index=True
    )
else:
    charts = pd.DataFrame(
        columns=[
            "stay_id",
            "itemid",
            "charttime",
            "value"
        ]
    )

charts["charttime"] = pd.to_datetime(
    charts["charttime"],
    errors="coerce"
)

charts = charts.dropna(
    subset=["charttime", "value"]
)

charts["clean_value"] = (
    charts["value"]
    .str.strip()
    .str.lower()
)

print("\nRelevant chart observations:", len(charts))

# ==========================================
# 5. CLASSIFY RESPIRATORY SUPPORT
# ==========================================

oxygen_device_map = {
    "endotracheal tube": "IMV",
    "bipap mask": "NIV",
    "cpap mask": "NIV",
    "high flow nasal cannula": "HFNC"
}

# Modes strongly indicative of
# invasive ventilation in this dataset.

invasive_modes = {
    "cmv/assist/autoflow",
    "cmv/assist",
    "mmv/psv/autoflow",
    "mmv/psv",
    "apv (cmv)",
    "p-cmv"
}

non_invasive_modes = {
    "niv",
    "niv-st"
}

charts["support_type"] = pd.Series(
    pd.NA,
    index=charts.index,
    dtype="string"
)

device_mask = charts["itemid"] == 226732

charts.loc[
    device_mask,
    "support_type"
] = charts.loc[
    device_mask,
    "clean_value"
].map(oxygen_device_map)

mode_mask = charts["itemid"].isin([
    223849,
    229314
])

charts.loc[
    mode_mask
    & charts["clean_value"].isin(invasive_modes),
    "support_type"
] = "IMV"

charts.loc[
    mode_mask
    & charts["clean_value"].isin(
        non_invasive_modes
    ),
    "support_type"
] = "NIV"

# Ambiguous ventilator modes, such as
# CPAP/PSV and SPONT, are not classified
# without additional device evidence.

vent_charts = charts.dropna(
    subset=["support_type"]
).copy()

chart_events = vent_charts[[
    "stay_id",
    "charttime",
    "support_type",
    "itemid"
]].rename(
    columns={"charttime": "starttime"}
)

# Chart events are point observations,
# not confirmed continuous episodes.

chart_events["endtime"] = (
    chart_events["starttime"]
)

chart_events["source"] = "chartevents"

chart_events = chart_events[[
    "stay_id",
    "starttime",
    "endtime",
    "support_type",
    "source",
    "itemid"
]]

print("\n--- CHART EVIDENCE ---")

print(
    chart_events["support_type"]
    .value_counts()
    .to_string()
)

# ==========================================
# 6. COMBINE VENTILATION EVIDENCE
# ==========================================

events = pd.concat(
    [procedure_events, chart_events],
    ignore_index=True
)

events = events.drop_duplicates()

events = events.merge(
    cohort[[
        "stay_id",
        "intime",
        "outtime",
        "prediction_time",
        "outcome_end",
        "observation_end"
    ]],
    on="stay_id",
    how="inner",
    validate="many_to_one"
)

events = events.sort_values([
    "stay_id",
    "starttime",
    "support_type"
])

events["hours_from_icu_admission"] = (
    events["starttime"]
    - events["intime"]
).dt.total_seconds() / 3600

events.to_csv(
    PROCESSED / "ventilation_evidence.csv",
    index=False
)

# ==========================================
# 7. EARLY VENTILATION EXCLUSION
# ==========================================

primary_events = events[
    events["support_type"].isin(["IMV", "NIV"])
].copy()

# Exclude procedures overlapping the first
# 24 hours, including those that started
# before ICU admission.

is_interval = (
    primary_events["endtime"]
    > primary_events["starttime"]
)

early_interval = (
    is_interval
    & (
        primary_events["starttime"]
        < primary_events["prediction_time"]
    )
    & (
        primary_events["endtime"]
        > primary_events["intime"]
    )
)

early_point = (
    ~is_interval
    & (
        primary_events["starttime"]
        >= primary_events["intime"]
    )
    & (
        primary_events["starttime"]
        < primary_events["prediction_time"]
    )
)

early_events = primary_events[
    early_interval | early_point
].copy()

early_ids = set(early_events["stay_id"])

early_imv_ids = set(
    early_events.loc[
        early_events["support_type"] == "IMV",
        "stay_id"
    ]
)

early_niv_ids = set(
    early_events.loc[
        early_events["support_type"] == "NIV",
        "stay_id"
    ]
)

eligible = cohort[
    ~cohort["stay_id"].isin(early_ids)
].copy()

print("\n--- EARLY VENTILATION EXCLUSION ---")

print("Initial patients:", len(cohort))

print(
    "Patients with early IMV:",
    len(early_imv_ids)
)

print(
    "Patients with early NIV:",
    len(early_niv_ids)
)

print(
    "Patients with early IMV or NIV:",
    len(early_ids)
)

print(
    "Remaining eligible patients:",
    len(eligible)
)

# ==========================================
# 8. IDENTIFY OUTCOME WINDOW EVENTS
# ==========================================

eligible_ids = set(eligible["stay_id"])

outcome_events = events[
    events["stay_id"].isin(eligible_ids)
    & (
        events["starttime"]
        >= events["prediction_time"]
    )
    & (
        events["starttime"]
        <= events["outcome_end"]
    )
    & (
        events["starttime"]
        < events["outtime"]
    )
].copy()

late_imv = outcome_events[
    outcome_events["support_type"] == "IMV"
]

late_niv = outcome_events[
    outcome_events["support_type"] == "NIV"
]

late_primary = outcome_events[
    outcome_events["support_type"].isin(
        ["IMV", "NIV"]
    )
]

# ==========================================
# 9. CREATE TARGET VARIABLES
# ==========================================

eligible["resp_deterioration"] = (
    eligible["stay_id"]
    .isin(late_primary["stay_id"])
    .astype(int)
)

eligible["imv_outcome"] = (
    eligible["stay_id"]
    .isin(late_imv["stay_id"])
    .astype(int)
)

eligible["niv_outcome"] = (
    eligible["stay_id"]
    .isin(late_niv["stay_id"])
    .astype(int)
)

# ==========================================
# 10. HFNC SENSITIVITY OUTCOME
# ==========================================

hfnc_events = events[
    events["support_type"] == "HFNC"
]

early_hfnc = hfnc_events[
    (
        hfnc_events["starttime"]
        >= hfnc_events["intime"]
    )
    & (
        hfnc_events["starttime"]
        < hfnc_events["prediction_time"]
    )
]

early_hfnc_ids = set(early_hfnc["stay_id"])

late_hfnc = outcome_events[
    outcome_events["support_type"] == "HFNC"
]

new_hfnc_ids = (
    set(late_hfnc["stay_id"])
    - early_hfnc_ids
)

eligible["new_hfnc_outcome"] = (
    eligible["stay_id"]
    .isin(new_hfnc_ids)
    .astype(int)
)

eligible["expanded_outcome"] = (
    (
        eligible["resp_deterioration"] == 1
    )
    | (
        eligible["new_hfnc_outcome"] == 1
    )
).astype(int)

# ==========================================
# 11. FIRST DETERIORATION TIME
# ==========================================

first_event = (
    late_primary
    .sort_values("starttime")
    .drop_duplicates("stay_id")
    [[
        "stay_id",
        "starttime",
        "support_type",
        "source"
    ]]
    .rename(columns={
        "starttime": "first_deterioration_time",
        "support_type": "first_deterioration_type",
        "source": "first_deterioration_source"
    })
)

eligible = eligible.merge(
    first_event,
    on="stay_id",
    how="left",
    validate="one_to_one"
)

eligible["hours_to_deterioration"] = (
    eligible["first_deterioration_time"]
    - eligible["intime"]
).dt.total_seconds() / 3600

# ==========================================
# 12. PROCEDURE-ONLY COMPARISON
# ==========================================

procedure_only = primary_events[
    primary_events["source"] == "procedureevents"
]

procedure_early = early_events[
    early_events["source"] == "procedureevents"
]

procedure_eligible = cohort[
    ~cohort["stay_id"].isin(
        procedure_early["stay_id"]
    )
]

procedure_late = procedure_only[
    procedure_only["stay_id"].isin(
        procedure_eligible["stay_id"]
    )
    & (
        procedure_only["starttime"]
        >= procedure_only["prediction_time"]
    )
    & (
        procedure_only["starttime"]
        <= procedure_only["outcome_end"]
    )
    & (
        procedure_only["starttime"]
        < procedure_only["outtime"]
    )
]

print("\n--- DETECTION METHOD COMPARISON ---")

print(
    "Procedure-only eligible patients:",
    len(procedure_eligible)
)

print(
    "Procedure-only positive patients:",
    procedure_late["stay_id"].nunique()
)

print(
    "Combined-method eligible patients:",
    len(eligible)
)

print(
    "Combined-method positive patients:",
    eligible["resp_deterioration"].sum()
)

# ==========================================
# 13. VALIDATION CHECKS
# ==========================================

assert eligible["subject_id"].is_unique
assert eligible["stay_id"].is_unique

assert not eligible["stay_id"].isin(
    early_ids
).any()

positive = eligible[
    eligible["resp_deterioration"] == 1
]

assert (
    positive["hours_to_deterioration"]
    .between(24, 72)
    .all()
)

assert (
    eligible["imv_outcome"]
    <= eligible["resp_deterioration"]
).all()

assert (
    eligible["niv_outcome"]
    <= eligible["resp_deterioration"]
).all()

assert (
    eligible["expanded_outcome"]
    >= eligible["resp_deterioration"]
).all()

# ==========================================
# 14. SAVE OUTPUTS
# ==========================================

eligible.to_csv(
    PROCESSED / "cohort_with_outcomes.csv",
    index=False
)

outcome_events.to_csv(
    PROCESSED / "outcome_events.csv",
    index=False
)

# ==========================================
# 15. SUMMARY STATISTICS
# ==========================================

n = len(eligible)

positive_count = int(
    eligible["resp_deterioration"].sum()
)

negative_count = n - positive_count

event_rate = (
    positive_count / n * 100
    if n > 0 else float("nan")
)

summary = pd.DataFrame({
    "metric": [
        "Initial cohort",
        "Early IMV patients",
        "Early NIV patients",
        "Early ventilation excluded",
        "Final eligible cohort",
        "Respiratory deterioration positive",
        "Respiratory deterioration negative",
        "IMV outcome positive",
        "NIV outcome positive",
        "New HFNC outcome positive",
        "Expanded outcome positive",
        "Primary outcome rate (%)",
        "ICU discharge at or before 72h without event"
    ],
    "value": [
        len(cohort),
        len(early_imv_ids),
        len(early_niv_ids),
        len(early_ids),
        n,
        positive_count,
        negative_count,
        eligible["imv_outcome"].sum(),
        eligible["niv_outcome"].sum(),
        eligible["new_hfnc_outcome"].sum(),
        eligible["expanded_outcome"].sum(),
        round(event_rate, 2),
        (
            (eligible["outtime"]
             <= eligible["outcome_end"])
            & (eligible["resp_deterioration"] == 0)
        ).sum()
    ]
})

summary.to_csv(
    RESULTS / "outcome_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL OUTCOME SUMMARY")
print("=" * 70)

print(summary.to_string(index=False))

print("\n--- FIRST DETERIORATION TYPE ---")

print(
    positive["first_deterioration_type"]
    .value_counts()
    .to_string()
)

print("\n--- FIRST DETERIORATION SOURCE ---")

print(
    positive["first_deterioration_source"]
    .value_counts()
    .to_string()
)

print("\n--- TIME TO DETERIORATION ---")

print(
    positive["hours_to_deterioration"]
    .describe()
    .round(2)
)

print("\n--- OUTCOME DISTRIBUTION ---")

print(
    eligible["resp_deterioration"]
    .value_counts()
    .sort_index()
)

print("\nValidation checks: PASSED")

print("\nFiles generated:")

print("data/processed/ventilation_evidence.csv")
print("data/processed/cohort_with_outcomes.csv")
print("data/processed/outcome_events.csv")
print("results/outcome_summary.csv")

print("\n" + "=" * 70)
print("STEP 4 COMPLETED")
print("=" * 70)
