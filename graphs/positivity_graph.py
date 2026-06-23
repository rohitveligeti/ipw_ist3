from pathlib import Path
import sys
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ----------------------------------------------------------------------
# Config -- adjust these if needed
# ----------------------------------------------------------------------
SCORE_COL = "pi_membership"                  # probability of being in the trial
GROUP_COL = "source"                         # 1 = IST-3, 0 = IST-1
CSV_NAME  = "ist_combined_all_steps34.csv"   # data file to read
OUT_PATH  = "positivity_graph.png"           # where to save the figure

# Map the raw `source` values to readable labels.
LABEL_MAP = {1: "IST-3", 0: "IST-1", "1": "IST-3", "0": "IST-1"}

# Column names to try when auto-detecting the population indicator
GROUP_CANDIDATES = ["S", "source", "trial", "in_trial", "is_trial",
                    "membership", "population", "dataset", "study", "group"]

# ----------------------------------------------------------------------
# Locate + load the data
# ----------------------------------------------------------------------
def find_csv(name: str) -> Path:
    """Look for the CSV next to this script, one level up, then anywhere under the repo."""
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
print("Columns:", list(df.columns))

if SCORE_COL not in df.columns:
    sys.exit(f"ERROR: score column '{SCORE_COL}' not in file. Available: {list(df.columns)}")

df = df.dropna(subset=[SCORE_COL]).copy()
df[SCORE_COL] = pd.to_numeric(df[SCORE_COL], errors="coerce")
df = df.dropna(subset=[SCORE_COL])

# ----------------------------------------------------------------------
# Figure out the grouping column
# ----------------------------------------------------------------------
group = GROUP_COL
if group is None:
    for c in GROUP_CANDIDATES:
        if c in df.columns:
            group = c
            break

has_group = group is not None and df[group].nunique() > 1
if has_group:
    df["Cohort"] = df[group].map(LABEL_MAP).fillna(df[group].astype(str))
    print(f"Splitting by population column: '{group}'")
else:
    print("No population indicator found -> plotting a single distribution. "
          "Set GROUP_COL at the top of the file for the proper two-group overlap plot.")

# ----------------------------------------------------------------------
# Plot
# ----------------------------------------------------------------------
sns.set_theme(style="whitegrid", context="talk")
fig, ax = plt.subplots(figsize=(10, 6))

# bin over the actual data range (not 0-1) so every bin is used
data_max = float(df[SCORE_COL].max())
N_BINS = 60

if has_group:
    sns.histplot(
        data=df, x=SCORE_COL, hue="Cohort",
        stat="probability",         # within-group proportions (sizes differ!)
        common_norm=False,          # normalize each group separately
        bins=N_BINS, binrange=(0, data_max),
        multiple="layer", alpha=0.55, edgecolor="white", linewidth=0.4,
        ax=ax,
    )
    ax.set_title("Positivity / overlap of the trial-participation score")
else:
    sns.histplot(data=df, x=SCORE_COL, stat="probability", bins=N_BINS,
                 binrange=(0, data_max), color="#4C72B0", alpha=0.7,
                 edgecolor="white", linewidth=0.4, ax=ax)
    ax.set_title("Distribution of trial-participation score (pi_membership)")

ax.set_xlabel("Estimated P(in IST-3)  —  pi_membership")
ax.set_ylabel("Proportion of cohort")
ax.set_xlim(0, data_max)

fig.tight_layout()
fig.savefig(OUT_PATH, dpi=200, bbox_inches="tight")
print(f"Saved figure -> {Path(OUT_PATH).resolve()}")

# quick numeric sanity check on the tails (where violations live)
print("\npi_membership summary:")
print(df[SCORE_COL].describe()[["min", "25%", "50%", "75%", "max"]].round(4).to_string())