"""
04c_outlier_diagnosis.py
---------------------------------------------------------------
Investigates why k=3/4/5 all produce a singleton cluster (1 household).
This is a classic sign that one household has extreme feature values
that KMeans isolates the moment it has enough clusters to do so.

Run this BEFORE deciding on a final k. It identifies the outlier
household(s), shows how far their feature values are from the rest
of the sample, and gives you two documented options for handling it.

Usage:
    python 04c_outlier_diagnosis.py
"""

import pandas as pd
import numpy as np
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

FEATURE_COLS = [
    "peak_hour_usage", "offpeak_usage", "daily_load_variance", "morning_to_evening_ratio"
]


def find_outliers(features, z_thresh=3.5):
    """Flags households whose engineered features are extreme outliers
    relative to the rest of the 500-household sample."""
    z_scores = features[FEATURE_COLS].apply(lambda col: (col - col.mean()) / col.std())
    max_abs_z = z_scores.abs().max(axis=1)

    flagged = features.copy()
    flagged["max_abs_zscore"] = max_abs_z
    flagged = flagged.sort_values("max_abs_zscore", ascending=False)

    extreme = flagged[flagged["max_abs_zscore"] > z_thresh]
    return flagged, extreme, z_scores


if __name__ == "__main__":
    # use the k-comparison output since it already has the cluster_k3 /
    # cluster_k4 / cluster_k5 columns that isolated the singleton
    path = OUT_DIR / "household_features_k_comparison.csv"
    if not path.exists():
        path = OUT_DIR / "household_features.csv"
    features = pd.read_csv(path)

    print("=" * 70)
    print("TOP 10 MOST EXTREME HOUSEHOLDS (by max feature z-score)")
    print("=" * 70)
    flagged, extreme, z_scores = find_outliers(features)
    cols_to_show = ["LCLid"] + FEATURE_COLS + ["max_abs_zscore"]
    if "cluster_k3" in flagged.columns:
        cols_to_show += ["cluster_k3", "cluster_k4", "cluster_k5"]
    print(flagged[cols_to_show].head(10).to_string(index=False))

    print(f"\n{len(extreme)} household(s) with |z-score| > 3.5 on at least one feature:")
    if len(extreme):
        print(extreme[["LCLid"] + FEATURE_COLS].to_string(index=False))

    print("\n" + "=" * 70)
    print("FEATURE-BY-FEATURE CONTEXT (so you can see WHY it's extreme)")
    print("=" * 70)
    for col in FEATURE_COLS:
        print(f"\n{col}:")
        print(f"  Sample range: {features[col].min():.3f} to {features[col].max():.3f}")
        print(f"  Mean ± std:   {features[col].mean():.3f} ± {features[col].std():.3f}")
        print(f"  95th pct:     {features[col].quantile(0.95):.3f}")
        if len(extreme):
            top_id = extreme.iloc[0]["LCLid"]
            top_val = features.loc[features["LCLid"] == top_id, col].values[0]
            print(f"  Most extreme household ({top_id}): {top_val:.3f}")

    print("\n" + "=" * 70)
    print("YOUR TWO OPTIONS — document whichever you choose in Chapter 3/4:")
    print("=" * 70)
    print("""
OPTION A — Exclude the outlier household(s) before clustering
  Defensible if the household's values look like a data artifact
  (e.g. very few days of readings skewing daily_load_variance, or a
  join/dropout mid-dataset). Re-run 03/04/04b after filtering it out
  of household_features.csv. State in §3.5 (Preprocessing) that N
  outlier household(s) were excluded prior to clustering, with the
  z-score criterion you used.

OPTION B — Keep it, but note it explicitly as a known limitation
  Defensible if the household's extreme usage is genuine (e.g. a
  very large property, home business, EV charging) rather than a
  data error — in which case it's a real finding, not noise. State
  in Chapter 4/5 that your dataset contains at least one extreme
  high-variance household not well captured by k-means (which
  assumes roughly spherical, similarly-sized clusters), and that
  this is a known k-means limitation vs. density-based methods.

Either way, you now have a genuine, defensible answer to pair with
k selection — rather than silently re-running k=3/4/5 that just
reproduces this same singleton each time.
""")
