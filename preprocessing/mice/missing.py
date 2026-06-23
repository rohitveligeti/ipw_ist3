"""
missing.py — report what's missing in the raw IST datasets.

Drop this in preprocessing/ (or anywhere inside the project) and run:
    uv run preprocessing/missing.py

It locates preprocessing/raw/, reads ist1.csv and ist3.sas7bdat, and prints,
per dataset:
  * shape + dtype of every column
  * count and % missing per column (sorted worst-first)
  * which columns are 100% missing (can't be imputed within that file)
  * total cells missing

Then a crosswalk: which columns appear in one dataset but not the other —
this is where the IST-3-only variables (e.g. NIHSS, treatment, outcome) show up.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd


# ----------------------------------------------------------------------- locate project + raw
def find_raw_dir(start: Path) -> Path:
    """Walk up from `start` until a folder containing preprocessing/raw is found."""
    for p in [start, *start.parents]:
        candidate = p / "preprocessing" / "raw"
        if candidate.is_dir():
            return candidate
        # also handle being run from inside preprocessing/
        candidate = p / "raw"
        if candidate.is_dir() and (p.name == "preprocessing"):
            return candidate
    raise FileNotFoundError("Could not locate preprocessing/raw/ above this file.")


def load_sas(path: Path) -> pd.DataFrame:
    for enc in ("utf-8", "latin-1"):
        try:
            df = pd.read_sas(path, format="sas7bdat", encoding=enc)
            break
        except Exception:
            df = None
    if df is None:
        df = pd.read_sas(path, format="sas7bdat")  # bytes columns; decode below
    # decode any leftover byte strings
    for c in df.select_dtypes(include=["object"]).columns:
        df[c] = df[c].apply(
            lambda x: x.decode("utf-8", "ignore").strip() if isinstance(x, bytes) else x
        )
    return df


def load_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    data = {}
    ist1 = raw_dir / "ist1.csv"
    ist3 = raw_dir / "ist3.sas7bdat"
    if ist1.exists():
        data["ist1"] = pd.read_csv(ist1)
    else:
        print(f"WARNING: {ist1} not found")
    if ist3.exists():
        data["ist3"] = load_sas(ist3)
    else:
        print(f"WARNING: {ist3} not found")
    return data


# ----------------------------------------------------------------------- reporting
def report(name: str, df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    miss = df.isna().sum()
    pct = (100 * miss / n).round(1)
    table = (
        pd.DataFrame(
            {
                "dataset": name,
                "column": df.columns,
                "dtype": df.dtypes.astype(str).values,
                "n_missing": miss.astype(int).values,
                "pct_missing": pct.values,
            }
        )
        .sort_values(["pct_missing", "n_missing"], ascending=False)
        .reset_index(drop=True)
    )

    print(f"\n{'=' * 70}\n{name}: {n} rows x {df.shape[1]} cols\n{'=' * 70}")
    with pd.option_context("display.max_rows", None, "display.width", 100):
        print(table.drop(columns="dataset").to_string(index=False))

    fully = table.loc[table["pct_missing"] == 100.0, "column"].tolist()
    if fully:
        print(f"\n  [!] 100% missing (cannot impute within this file): {fully}")
    print(f"  fully observed columns: {int((table['n_missing'] == 0).sum())}/{df.shape[1]}")
    print(f"  total missing cells: {int(miss.sum())}")
    return table


def crosswalk(data: dict[str, pd.DataFrame]) -> None:
    if "ist1" not in data or "ist3" not in data:
        return
    c1, c3 = set(data["ist1"].columns), set(data["ist3"].columns)
    print(f"\n{'=' * 70}\nCOLUMN CROSSWALK\n{'=' * 70}")
    print(f"  shared columns ({len(c1 & c3)}): {sorted(c1 & c3)}")
    print(f"  IST-3 only ({len(c3 - c1)}): {sorted(c3 - c1)}")
    print(f"  IST-1 only ({len(c1 - c3)}): {sorted(c1 - c3)}")


def main() -> None:
    here = Path(__file__).resolve().parent
    raw_dir = find_raw_dir(here)
    print(f"raw dir: {raw_dir}")
    data = load_raw(raw_dir)
    if not data:
        sys.exit("No datasets loaded.")
    tables = [report(name, df) for name, df in data.items()]
    crosswalk(data)

    out_path = here / "missing.csv"
    pd.concat(tables, ignore_index=True).to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()