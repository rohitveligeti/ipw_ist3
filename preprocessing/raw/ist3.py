"""
ist3.py — read the SAS ist3.sas7bdat and write ist3.csv alongside it.

Lives in preprocessing/raw/. Run:
    uv run preprocessing/raw/ist3.py

Reads ist3.sas7bdat from this same folder, decodes any SAS byte-strings,
writes ist3.csv next to it, and prints a quick summary (shape + the numeric
columns with the largest magnitudes -- handy for spotting ID/date columns that
shouldn't be fed to the imputer).
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
SAS_PATH = HERE / "ist3.sas7bdat"
CSV_PATH = HERE / "ist3.csv"


def load_sas(path: Path) -> pd.DataFrame:
    df = None
    for enc in ("utf-8", "latin-1"):
        try:
            df = pd.read_sas(path, format="sas7bdat", encoding=enc)
            break
        except Exception:
            df = None
    if df is None:
        df = pd.read_sas(path, format="sas7bdat")  # bytes columns; decode below
    # decode leftover byte-strings and strip whitespace
    for c in df.select_dtypes(include=["object"]).columns:
        df[c] = df[c].apply(
            lambda x: x.decode("utf-8", "ignore").strip() if isinstance(x, bytes) else x
        )
    return df


def main() -> None:
    if not SAS_PATH.exists():
        sys.exit(f"Not found: {SAS_PATH}")

    df = load_sas(SAS_PATH)
    df.to_csv(CSV_PATH, index=False)
    print(f"Wrote {CSV_PATH}  ({len(df)} rows x {df.shape[1]} cols)")

    # quick magnitude scan: largest-range numeric columns float to the top
    num = df.select_dtypes(include="number")
    if not num.empty:
        rng = (num.abs().max()).sort_values(ascending=False)
        print("\nLargest-magnitude numeric columns (possible IDs/dates):")
        print(rng.head(10).to_string())


if __name__ == "__main__":
    main()