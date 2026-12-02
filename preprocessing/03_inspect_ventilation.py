
from pathlib import Path
import pandas as pd

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"

RESULTS.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("STEP 3: VENTILATION AND RHYTHM INSPECTION")
print("=" * 70)

# ==========================================
# 2. LOAD ITEM DICTIONARY
# ==========================================

items = pd.read_csv(
    RAW / "icu" / "d_items.csv.gz"
)

# Search ventilation-related measurements

keywords = (
    r"ventilat|bipap|cpap|"
    r"intubat|extubat|"
    r"oxygen delivery|o2 delivery|"
    r"high flow|high-flow|"
    r"endotracheal|tracheostomy|"
    r"heart rhythm"
)

relevant_items = items[
    items["label"].str.contains(
        keywords,
        case=False,
        na=False,
        regex=True
    )
].copy()

columns = [
    "itemid",
    "label",
    "linksto",
    "category",
    "param_type"
]

print("\n--- RELEVANT ITEM IDs ---")

print(
    relevant_items[columns]
    .sort_values(["linksto", "itemid"])
    .to_string(index=False)
)

relevant_items[columns].to_csv(
    RESULTS / "ventilation_item_dictionary.csv",
    index=False
)

# ==========================================
# 3. VERIFY IMPORTANT ITEM IDs
# ==========================================

# Candidate IDs to verify against the
# actual MIMIC-IV data dictionary.

candidate_ids = [
    220048,  # Heart rhythm
    220045,  # Heart rate
    226732,  # Oxygen delivery device
    223848,  # Ventilator type
    223849,  # Ventilator mode
    229314,  # Hamilton ventilator mode
    225792,  # Invasive ventilation
    225794,  # Non-invasive ventilation
    224385,  # Intubation
    224277   # Extubation
]

verified = items[
    items["itemid"].isin(candidate_ids)
]

print("\n--- CANDIDATE ITEM ID VERIFICATION ---")

print(
    verified[columns].to_string(index=False)
)

# ==========================================
# 4. INSPECT CHART EVENTS
# ==========================================

print("\n--- LOADING CHART EVENTS ---")

chart_ids = [
    220048,
    226732,
    223848,
    223849,
    229314
]

chart_parts = []

# Read in chunks for compatibility
# with the full MIMIC-IV dataset.

for chunk in pd.read_csv(
    RAW / "icu" / "chartevents.csv.gz",
    usecols=[
        "stay_id",
        "itemid",
        "value"
    ],
    dtype={"value": "string"},
    chunksize=500000
):

    selected = chunk[
        chunk["itemid"].isin(chart_ids)
    ]

    if not selected.empty:
        chart_parts.append(selected)

if chart_parts:
    charts = pd.concat(
        chart_parts,
        ignore_index=True
    )
else:
    charts = pd.DataFrame(
        columns=["stay_id", "itemid", "value"]
    )

print("Relevant chart records:", len(charts))

# ==========================================
# 5. INSPECT RECORDED VALUES
# ==========================================

value_summary = []

for itemid in chart_ids:

    label_match = items.loc[
        items["itemid"] == itemid,
        "label"
    ]

    label = (
        label_match.iloc[0]
        if not label_match.empty
        else "Unknown item"
    )

    subset = charts[
        charts["itemid"] == itemid
    ].copy()

    subset["value"] = (
        subset["value"]
        .astype("string")
        .str.strip()
        .fillna("[MISSING]")
    )

    print("\n" + "-" * 70)
    print(f"ITEM ID: {itemid}")
    print(f"LABEL: {label}")
    print(f"RECORDS: {len(subset)}")
    print(
        "UNIQUE ICU STAYS:",
        subset["stay_id"].nunique()
    )

    counts = (
        subset.groupby("value")
        .agg(
            record_count=("stay_id", "size"),
            unique_stays=("stay_id", "nunique")
        )
        .reset_index()
        .sort_values(
            "record_count",
            ascending=False
        )
    )

    print(counts.to_string(index=False))

    counts.insert(0, "label", label)
    counts.insert(0, "itemid", itemid)

    value_summary.append(counts)

chart_summary = pd.concat(
    value_summary,
    ignore_index=True
)

chart_summary.to_csv(
    RESULTS / "ventilation_chart_values.csv",
    index=False
)

# ==========================================
# 6. INSPECT PROCEDURE EVENTS
# ==========================================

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

procedure_ids = relevant_items.loc[
    relevant_items["linksto"] == "procedureevents",
    "itemid"
].tolist()

procedure_ids = set(
    procedure_ids + [
        225792,
        225794,
        224385,
        224277
    ]
)

vent_procedures = procedures[
    procedures["itemid"].isin(procedure_ids)
].copy()

vent_procedures = vent_procedures.merge(
    items[["itemid", "label"]],
    on="itemid",
    how="left"
)

print("\n--- VENTILATION PROCEDURES ---")

procedure_summary = (
    vent_procedures
    .groupby(
        ["itemid", "label"],
        dropna=False
    )
    .agg(
        record_count=("stay_id", "size"),
        unique_stays=("stay_id", "nunique")
    )
    .reset_index()
)

print(
    procedure_summary.to_string(index=False)
)

procedure_summary.to_csv(
    RESULTS / "ventilation_procedure_summary.csv",
    index=False
)

# ==========================================
# 7. CHECK PROCEDURE TIMESTAMPS
# ==========================================

vent_procedures["starttime"] = pd.to_datetime(
    vent_procedures["starttime"],
    errors="coerce"
)

vent_procedures["endtime"] = pd.to_datetime(
    vent_procedures["endtime"],
    errors="coerce"
)

vent_procedures["duration_hours"] = (
    vent_procedures["endtime"]
    - vent_procedures["starttime"]
).dt.total_seconds() / 3600

print("\n--- PROCEDURE DATA QUALITY ---")

print(
    "Missing start times:",
    vent_procedures["starttime"].isna().sum()
)

print(
    "Missing end times:",
    vent_procedures["endtime"].isna().sum()
)

print(
    "Negative durations:",
    (vent_procedures["duration_hours"] < 0).sum()
)

print("\nProcedure status distribution:")

print(
    vent_procedures.groupby(
        ["label", "statusdescription"],
        dropna=False
    ).size().to_string()
)

print("\n--- PROCEDURE DURATION SUMMARY ---")

print(
    vent_procedures
    .groupby("label")["duration_hours"]
    .describe()
    .round(2)
    .to_string()
)

# ==========================================
# 8. INITIAL COHORT COVERAGE
# ==========================================

cohort = pd.read_csv(
    ROOT / "data" / "processed"
    / "cohort_initial.csv"
)

cohort_ids = set(cohort["stay_id"])

print("\n--- INITIAL COHORT DATA COVERAGE ---")

print("Initial cohort:", len(cohort))

for itemid in chart_ids:

    matching = charts[
        (charts["itemid"] == itemid)
        & (charts["stay_id"].isin(cohort_ids))
    ]

    label_match = items.loc[
        items["itemid"] == itemid,
        "label"
    ]

    label = (
        label_match.iloc[0]
        if not label_match.empty
        else str(itemid)
    )

    print(
        f"{label}: "
        f"{matching['stay_id'].nunique()} "
        f"/ {len(cohort)} patients"
    )

# ==========================================
# 9. FINISH
# ==========================================

print("\n--- GENERATED FILES ---")

print("ventilation_item_dictionary.csv")
print("ventilation_chart_values.csv")
print("ventilation_procedure_summary.csv")

print("\n" + "=" * 70)
print("STEP 3 COMPLETED")
print("=" * 70)
