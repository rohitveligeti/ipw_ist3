import pandas as pd
from pathlib import Path


def main():
    # find the ist3-transport ancestor directory then go into datasets
    resolved = Path(__file__).resolve()
    base = None
    for p in resolved.parents:
        if p.name.lower().startswith("ist3") or p.name.lower().startswith("ist3-transport"):
            base = p
            break
    if base is None:
        # fallback to two levels up (original behavior)
        base = resolved.parents[2]
    path = base / "datasets" / "ist_combined.csv"
    df = pd.read_csv(path)

    # Total missing (pandas treats NaN/None as missing)
    total_missing = df.isnull().values.sum()

    # Total NaN specifically (NaN != NaN)
    total_nan = df.isna().values.sum()

    print(f"total_missing:{total_missing}")
    print(f"total_nan:{total_nan}")

    # per-column summary
    for col in df.columns:
        m = df[col].isnull().sum()
        n = df[col].isna().sum()
        print(f"{col}: missing={m}, nan={n}")


if __name__ == "__main__":
    main()
