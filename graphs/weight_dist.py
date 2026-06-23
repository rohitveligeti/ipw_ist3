from pathlib import Path
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
WEIGHT_COL    = "transport_weight"
SOURCE_COL    = "source"                       # 1 = IST-3, 0 = IST-1
FILTER_SOURCE = None                           # set to 1 to keep only IST-3 (the transported
                                               # cohort), or None to use all rows
CSV_NAME      = "ist_combined_all_steps34.csv"
OUT_PATH      = "weight_distribution.png"
N_BINS        = 60
PCTS          = [1, 10, 25, 50, 75, 90, 99]    # percentiles to print

# ----------------------------------------------------------------------
# Locate + load
# ----------------------------------------------------------------------
def find_csv(name: str) -> Path:
    here = Path(__file__).resolve().parent
    for base in [here, here.parent]:
        hit = base / name
        if hit.is_file():
            return hit
    hits = list(here.parent.rglob(name))
    if hits:
        return hits[0]
    sys.exit(f"ERROR: could not find {name}. Set CSV_NAME / the path manually.")

csv_path = find_csv(CSV_NAME)
df = pd.read_csv(csv_path)
print(f"Loaded {csv_path}  ({len(df):,} rows)")

if WEIGHT_COL not in df.columns:
    sys.exit(f"ERROR: '{WEIGHT_COL}' not in file. Available: {list(df.columns)}")

if FILTER_SOURCE is not None and SOURCE_COL in df.columns:
    df = df[df[SOURCE_COL] == FILTER_SOURCE]
    print(f"Filtered to {SOURCE_COL} == {FILTER_SOURCE}  ({len(df):,} rows)")

w = pd.to_numeric(df[WEIGHT_COL], errors="coerce").dropna()

# ----------------------------------------------------------------------
# Percentile table
# ----------------------------------------------------------------------
qs = np.percentile(w, PCTS)
print(f"\nTransport weight percentiles  (n = {len(w):,})")
print("-" * 32)
for p, v in zip(PCTS, qs):
    print(f"  {p:>3d}th : {v:>10.4f}")
print("-" * 32)
print(f"  min  : {w.min():>10.4f}")
print(f"  mean : {w.mean():>10.4f}")
print(f"  max  : {w.max():>10.4f}")

# ----------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------
sns.set_theme(style="whitegrid", context="talk")
fig, ax = plt.subplots(figsize=(10, 6))

sns.histplot(x=w, bins=N_BINS, stat="count", color="#4C72B0",
             alpha=0.8, edgecolor="white", linewidth=0.4, ax=ax)

# mark the median and 99th percentile so the tail is easy to read
median, p99 = np.percentile(w, [50, 99])
for val, label, color in [(median, "median", "#333333"), (p99, "99th pct", "#C44E52")]:
    ax.axvline(val, color=color, linestyle="--", linewidth=1.5)
    ax.text(val, ax.get_ylim()[1] * 0.95, f" {label}\n {val:.2f}",
            color=color, va="top", ha="left", fontsize=11)

ax.set_title("Distribution of transport weights")
ax.set_xlabel("transport_weight")
ax.set_ylabel("Number of patients")
ax.set_xlim(0, w.max())

fig.tight_layout()
fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
print(f"\nSaved figure -> {Path(OUT_PATH).resolve()}")