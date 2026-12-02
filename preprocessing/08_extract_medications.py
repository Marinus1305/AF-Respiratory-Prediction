
from pathlib import Path
import re

import pandas as pd
import duckdb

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
print("STEP 8: MEDICATION FEATURE EXTRACTION")
print("=" * 70)

# ==========================================
# 2. LOAD COHORT
# ==========================================

cohort = pd.read_csv(
    PROCESSED / "cohort_with_af.csv",
    parse_dates=[
        "intime",
        "prediction_time"
    ]
)

assert cohort["stay_id"].is_unique

print("\nEligible patients:", len(cohort))

# ==========================================
# 3. MEDICATION DEFINITIONS
# ==========================================

VASOPRESSOR_IDS = {
    221906: "norepinephrine",
    221289: "epinephrine",
    221662: "dopamine",
    221749: "phenylephrine",
    222315: "vasopressin"
}

VASOPRESSORS = list(
    VASOPRESSOR_IDS.values()
)

RHYTHM_DRUGS = [
    "amiodarone",
    "metoprolol",
    "diltiazem",
    "esmolol",
    "digoxin"
]

ALL_DRUGS = VASOPRESSORS + RHYTHM_DRUGS

# Generic names and common brand names.

DRUG_PATTERNS = {
    "norepinephrine":
        r"\b(norepinephrine|noradrenaline|levophed)\b",

    "epinephrine":
        r"\b(epinephrine|adrenaline|adrenalin)\b",

    "dopamine":
        r"\bdopamine\b",

    "phenylephrine":
        r"\b(phenylephrine|neosynephrine|neo-synephrine)\b",

    "vasopressin":
        r"\b(vasopressin|pitressin|vasostrict)\b",

    "amiodarone":
        r"\b(amiodarone|cordarone|pacerone|nexterone)\b",

    "metoprolol":
        r"\b(metoprolol|lopressor|toprol)\b",

    "diltiazem":
        r"\b(diltiazem|cardizem|tiazac|cartia)\b",

    "esmolol":
        r"\b(esmolol|brevibloc)\b",

    "digoxin":
        r"\b(digoxin|lanoxin)\b"
}

def identify_drug(text):

    if pd.isna(text):
        return None

    text = str(text).lower().strip()

    for drug, pattern in DRUG_PATTERNS.items():

        if re.search(pattern, text):
            return drug

    return None


# ==========================================
# 4. VERIFY MEDICATION ITEM IDS
# ==========================================

items = pd.read_csv(
    RAW / "icu" / "d_items.csv.gz"
)

input_items = items[
    items["linksto"] == "inputevents"
].copy()

input_items["drug"] = (
    input_items["label"]
    .map(identify_drug)
)

med_items = input_items[
    input_items["drug"].notna()
].copy()

# Verify official vasopressor IDs.

for itemid, expected_drug in (
    VASOPRESSOR_IDS.items()
):

    matches = input_items[
        input_items["itemid"] == itemid
    ]

    if matches.empty:
        raise ValueError(
            f"Missing vasopressor item ID: "
            f"{itemid}"
        )

    actual_drug = identify_drug(
        matches.iloc[0]["label"]
    )

    if actual_drug != expected_drug:
        raise ValueError(
            f"Medication mapping mismatch: "
            f"{itemid}"
        )

# Restrict vasopressors to verified IDs.
# Rhythm drug IDs are found by name.

med_items = med_items[
    med_items["itemid"].isin(
        VASOPRESSOR_IDS
    )
    | med_items["drug"].isin(
        RHYTHM_DRUGS
    )
].copy()

ITEM_MAP = dict(
    zip(
        med_items["itemid"],
        med_items["drug"]
    )
)

print("\n--- MEDICATION ITEM VERIFICATION ---")

print(
    med_items[[
        "itemid",
        "label",
        "drug",
        "linksto"
    ]].to_string(index=False)
)

med_items[[
    "itemid",
    "label",
    "drug",
    "linksto"
]].to_csv(
    RESULTS / "medication_item_verification.csv",
    index=False
)

# ==========================================
# 5. DUCKDB CONFIGURATION
# ==========================================

con = duckdb.connect()

con.execute("SET memory_limit = '2GB'")
con.execute("SET threads = 4")

temp_dir = PROCESSED / "duckdb_temp"
temp_dir.mkdir(exist_ok=True)

con.execute(
    "SET temp_directory = ?",
    [str(temp_dir)]
)

con.register(
    "eligible_cohort",
    cohort[[
        "stay_id",
        "subject_id",
        "hadm_id",
        "intime",
        "prediction_time"
    ]]
)

ids = ",".join(
    str(i) for i in ITEM_MAP
)

# ==========================================
# 6. EXTRACT ICU MEDICATION EVENTS
# ==========================================

print("\nExtracting ICU medication records...")

input_query = f"""
WITH filtered AS (

    SELECT
        i.stay_id,
        i.itemid,
        i.starttime,
        i.endtime,
        i.storetime,
        i.amount,
        i.rate,
        i.statusdescription,
        c.intime,
        c.prediction_time

    FROM read_csv_auto(
        ?,
        header = true
    ) i

    INNER JOIN eligible_cohort c
        ON i.stay_id = c.stay_id

    WHERE i.itemid IN ({ids})
)

SELECT *
FROM filtered

WHERE starttime < prediction_time
  AND storetime < prediction_time
  AND (
      endtime > intime
      OR starttime >= intime
  )
"""

inputs = con.execute(
    input_query,
    [
        str(
            RAW / "icu"
            / "inputevents.csv.gz"
        )
    ]
).fetchdf()

print(
    "Candidate ICU medication records:",
    len(inputs)
)

inputs["drug"] = (
    inputs["itemid"].map(ITEM_MAP)
)

# ==========================================
# 7. VALIDATE ICU MEDICATION EVENTS
# ==========================================

inputs["status_clean"] = (
    inputs["statusdescription"]
    .astype("string")
    .str.lower()
    .str.strip()
)

print("\n--- INPUT EVENT STATUSES ---")

print(
    inputs["status_clean"]
    .value_counts(dropna=False)
    .to_string()
)

# Exclude cancelled, rewritten and
# otherwise unconfirmed records.

valid_statuses = {
    "finishedrunning",
    "stopped",
    "changed",
    "changedose/rate",
    "paused",
    "running"
}

inputs["amount"] = pd.to_numeric(
    inputs["amount"],
    errors="coerce"
)

inputs["rate"] = pd.to_numeric(
    inputs["rate"],
    errors="coerce"
)

positive_administration = (
    (inputs["amount"] > 0)
    | (inputs["rate"] > 0)
)

valid_inputs = inputs[
    inputs["status_clean"].isin(
        valid_statuses
    )
    & positive_administration
    & (
        inputs["endtime"]
        >= inputs["starttime"]
    )
].copy()

print(
    "Valid ICU medication records:",
    len(valid_inputs)
)

valid_inputs["source"] = "inputevents"

input_evidence = valid_inputs[[
    "stay_id",
    "drug",
    "source"
]].copy()

# ==========================================
# 8. EXTRACT EMAR RECORDS
# ==========================================

print("\nExtracting eMAR medication records...")

combined_pattern = "|".join(
    DRUG_PATTERNS.values()
)

emar_query = """
SELECT
    c.stay_id,
    m.medication,
    m.event_txt,
    m.charttime,
    m.storetime,
    c.intime,
    c.prediction_time

FROM read_csv_auto(
    ?,
    header = true
) m

INNER JOIN eligible_cohort c

    ON m.subject_id = c.subject_id

    AND m.hadm_id = c.hadm_id

WHERE m.charttime >= c.intime

  AND m.charttime < c.prediction_time

  AND m.storetime < c.prediction_time

  AND regexp_matches(
      lower(coalesce(m.medication, '')),
      ?
  )
"""

emar = con.execute(
    emar_query,
    [
        str(
            RAW / "hosp"
            / "emar.csv.gz"
        ),
        combined_pattern
    ]
).fetchdf()

con.close()

print(
    "Candidate eMAR records:",
    len(emar)
)

# ==========================================
# 9. IDENTIFY ADMINISTERED MEDICATIONS
# ==========================================

emar["drug"] = (
    emar["medication"]
    .map(identify_drug)
)

emar["event_clean"] = (
    emar["event_txt"]
    .astype("string")
    .str.lower()
    .str.strip()
)

print("\n--- EMAR EVENT STATUSES ---")

print(
    emar["event_clean"]
    .value_counts(dropna=False)
    .to_string()
)

# Conservative definition.
# Only explicitly administered doses.

valid_emar = emar[
    emar["event_clean"].isin([
        "administered",
        "started"
    ])
    & emar["drug"].notna()
].copy()

print(
    "Confirmed eMAR administrations:",
    len(valid_emar)
)

valid_emar["source"] = "emar"

emar_evidence = valid_emar[[
    "stay_id",
    "drug",
    "source"
]].copy()

# ==========================================
# 10. COMBINE MEDICATION EVIDENCE
# ==========================================

evidence = pd.concat(
    [
        input_evidence,
        emar_evidence
    ],
    ignore_index=True
)

# Retain unique patient-drug-source
# combinations for binary indicators.

evidence = evidence.drop_duplicates()

print("\n--- MEDICATION SOURCE SUMMARY ---")

source_summary = (
    evidence.groupby(
        ["drug", "source"]
    )["stay_id"]
    .nunique()
    .rename("patients")
    .reset_index()
)

print(
    source_summary.to_string(
        index=False
    )
)

source_summary.to_csv(
    RESULTS / "medication_source_summary.csv",
    index=False
)

# ==========================================
# 11. GENERATE PATIENT-LEVEL FEATURES
# ==========================================

final = cohort[["stay_id"]].copy()

for drug in ALL_DRUGS:

    patient_ids = set(
        evidence.loc[
            evidence["drug"] == drug,
            "stay_id"
        ]
    )

    final[f"{drug}_used"] = (
        final["stay_id"]
        .isin(patient_ids)
        .astype(int)
    )

# ==========================================
# 12. COMBINED MEDICATION FEATURES
# ==========================================

vaso_columns = [
    f"{drug}_used"
    for drug in VASOPRESSORS
]

rhythm_columns = [
    f"{drug}_used"
    for drug in RHYTHM_DRUGS
]

final["vasopressor_used"] = (
    final[vaso_columns]
    .max(axis=1)
    .astype(int)
)

final["vasopressor_types_count"] = (
    final[vaso_columns]
    .sum(axis=1)
    .astype(int)
)

final["rhythm_medication_used"] = (
    final[rhythm_columns]
    .max(axis=1)
    .astype(int)
)

final["rhythm_medication_types_count"] = (
    final[rhythm_columns]
    .sum(axis=1)
    .astype(int)
)

# ==========================================
# 13. MEDICATION COVERAGE
# ==========================================

feature_columns = [
    col for col in final.columns
    if col != "stay_id"
]

binary_columns = [
    col for col in feature_columns
    if col.endswith("_used")
]

summary = pd.DataFrame({
    "medication_feature":
        binary_columns,

    "patients_with_recorded_use": [
        int(final[col].sum())
        for col in binary_columns
    ],

    "total_patients":
        len(final)
})

summary["usage_pct"] = (
    summary[
        "patients_with_recorded_use"
    ]
    / len(final) * 100
).round(2)

summary.to_csv(
    RESULTS / "medication_usage_summary.csv",
    index=False
)

print("\n--- MEDICATION USAGE ---")

print(
    summary.to_string(index=False)
)

# ==========================================
# 14. AF SUBGROUP COMPARISON
# ==========================================

analysis = cohort[[
    "stay_id",
    "af_group"
]].merge(
    final,
    on="stay_id",
    how="left",
    validate="one_to_one"
)

group_summary = (
    analysis.groupby("af_group")
    [binary_columns]
    .sum()
    .astype(int)
    .T
)

group_summary.to_csv(
    RESULTS / "medication_by_af_group.csv"
)

print("\n--- MEDICATION USE BY AF GROUP ---")

print(group_summary.to_string())

# ==========================================
# 15. VALIDATION CHECKS
# ==========================================

assert len(final) == len(cohort)

assert final["stay_id"].is_unique

assert set(final["stay_id"]) == set(
    cohort["stay_id"]
)

assert final[
    feature_columns
].notna().all().all()

for col in binary_columns:

    assert final[col].isin(
        [0, 1]
    ).all()

assert (
    final["vasopressor_types_count"]
    .between(0, 5)
    .all()
)

assert (
    final["rhythm_medication_types_count"]
    .between(0, 5)
    .all()
)

assert (
    final["vasopressor_used"]
    == final[vaso_columns].max(axis=1)
).all()

assert (
    final["rhythm_medication_used"]
    == final[rhythm_columns].max(axis=1)
).all()

assert (
    valid_inputs["storetime"]
    < valid_inputs["prediction_time"]
).all()

assert (
    valid_emar["storetime"]
    < valid_emar["prediction_time"]
).all()

print("\nValidation checks: PASSED")

# ==========================================
# 16. SAVE FINAL FEATURES
# ==========================================

final.to_csv(
    PROCESSED / "medication_features.csv",
    index=False
)

# ==========================================
# 17. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 70)
print("MEDICATION FEATURE SUMMARY")
print("=" * 70)

print("Eligible patients:", len(cohort))
print("Output patients:", len(final))

print(
    "Generated features:",
    len(feature_columns)
)

print(
    "Patients with vasopressor use:",
    final["vasopressor_used"].sum()
)

print(
    "Patients with rhythm medication use:",
    final["rhythm_medication_used"].sum()
)

print("\nGenerated files:")

print("data/processed/medication_features.csv")
print("results/medication_item_verification.csv")
print("results/medication_source_summary.csv")
print("results/medication_usage_summary.csv")
print("results/medication_by_af_group.csv")

print("\n" + "=" * 70)
print("STEP 8 COMPLETED")
print("=" * 70)
