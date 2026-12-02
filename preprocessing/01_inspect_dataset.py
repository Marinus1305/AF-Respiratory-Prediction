
from pathlib import Path
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data" / "raw"

SUPPORTED_FORMATS = (
    ".csv",
    ".csv.gz",
    ".parquet",
    ".xlsx",
    ".tsv",
    ".tsv.gz"
)

# ==========================================
# FIND DATASET FILES
# ==========================================

print("=" * 70)
print("DATASET INSPECTION")
print("=" * 70)

print(f"\nDataset directory: {DATA_DIR}")

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Dataset directory not found: {DATA_DIR}"
    )

files = sorted([
    file for file in DATA_DIR.rglob("*")
    if file.is_file()
    and file.name.lower().endswith(SUPPORTED_FORMATS)
])

if not files:
    print("No supported dataset files found.")
    print("Place your extracted dataset inside data/raw/")
    raise SystemExit

print(f"\nTotal files found: {len(files)}")

# ==========================================
# INSPECT EACH FILE
# ==========================================

for file in files:

    print("\n" + "=" * 70)
    print(f"FILE: {file.relative_to(DATA_DIR)}")

    size_mb = file.stat().st_size / (1024 ** 2)

    print(f"File size: {size_mb:.2f} MB")

    try:

        name = file.name.lower()

        # Read only a small sample to avoid
        # loading large ICU datasets into memory.

        if name.endswith((".csv", ".csv.gz")):
            df = pd.read_csv(
                file,
                nrows=1000,
                low_memory=False
            )

        elif name.endswith((".tsv", ".tsv.gz")):
            df = pd.read_csv(
                file,
                sep="\t",
                nrows=1000,
                low_memory=False
            )

        elif name.endswith(".parquet"):
            import pyarrow.parquet as pq

            parquet_file = pq.ParquetFile(file)

            print(
                "Total rows:",
                parquet_file.metadata.num_rows
            )

            batch = next(
                parquet_file.iter_batches(batch_size=1000),
                None
            )

            if batch is None:
                print("Empty file.")
                continue

            df = batch.to_pandas()

        elif name.endswith(".xlsx"):
            df = pd.read_excel(
                file,
                nrows=1000
            )

        else:
            continue

        print(f"Sample rows loaded: {len(df)}")
        print(f"Number of columns: {len(df.columns)}")

        print("\nCOLUMN NAMES:")

        for col in df.columns:
            print(f"  - {col}")

        print("\nDATA TYPES:")
        print(df.dtypes.to_string())

        print("\nMISSING VALUES IN SAMPLE:")

        missing = (
            df.isnull().mean() * 100
        ).round(2)

        missing = missing[missing > 0]

        if missing.empty:
            print("No missing values in sample.")
        else:
            print(missing.to_string())

    except Exception as e:
        print(f"Error reading file: {e}")

print("\n" + "=" * 70)
print("DATASET INSPECTION COMPLETED")
print("=" * 70)
