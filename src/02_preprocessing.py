"""
02_preprocessing.py
---------------------------------------------------------------
CRISP-DM PHASE: Data Preparation

  - Removing duplicate records
  - Handling missing values
  - Removing invalid electricity readings
  - Detecting and treating outliers
  - Standardising feature values (aggregation to hourly here;
    z-score standardisation happens later in 04_clustering.py,
    right before the algorithms run — that's the correct place for it)
  - Merging electricity consumption data with the Acorn dataset
"""

import pandas as pd
import numpy as np
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"


def remove_duplicates(df):
    before = len(df)
    df = df.drop_duplicates(subset=["LCLid", "tstp"])
    print(f"Removed {before - len(df)} duplicate rows")
    return df


def remove_invalid_readings(df):
    """Removes genuinely invalid (negative) readings only — NaNs are left
    untouched here on purpose so handle_missing_values() (run right after)
    is the single place that decides how gaps get filled."""
    before = len(df)
    invalid_mask = df["energy(kWh/hh)"] < 0  # NaN < 0 evaluates to False, so NaNs are kept
    df = df[~invalid_mask]
    print(f"Removed {invalid_mask.sum()} invalid (negative) readings")
    return df


def handle_missing_values(df):
    n_missing = df["energy(kWh/hh)"].isna().sum()
    # forward/backward fill within each household's own time series
    # (justifiable because consumption is autocorrelated at 30-min resolution;
    #  a household's usage 30 min ago is the best available estimate for a gap)
    df = df.sort_values(["LCLid", "tstp"])
    df["energy(kWh/hh)"] = (
        df.groupby("LCLid")["energy(kWh/hh)"]
        .transform(lambda s: s.ffill().bfill())
    )
    remaining = df["energy(kWh/hh)"].isna().sum()
    print(f"Filled {n_missing - remaining} missing values (ffill/bfill per household); "
          f"{remaining} rows still missing and will be dropped")
    df = df.dropna(subset=["energy(kWh/hh)"])
    return df


def detect_and_treat_outliers(df, z_thresh=4):
    """
    IQR-informed z-score capping per household, so one household's baseline
    usage doesn't distort another's. Values beyond z_thresh std devs from
    that household's mean are capped (winsorised), not deleted — deleting
    would create timestamp gaps that break the hourly resampling step.
    """
    def cap(group):
        mu, sigma = group.mean(), group.std()
        if sigma == 0 or np.isnan(sigma):
            return group
        lower, upper = mu - z_thresh * sigma, mu + z_thresh * sigma
        return group.clip(lower=max(lower, 0), upper=upper)

    df["energy(kWh/hh)"] = df.groupby("LCLid")["energy(kWh/hh)"].transform(cap)
    print("Outliers capped using per-household z-score winsorising (|z| > 4)")
    return df


def aggregate_to_hourly(df):
    """Scope (1.4): 'aggregated to hourly consumption features'."""
    df = df.set_index("tstp")
    hourly = (
        df.groupby("LCLid")
        .resample("1h")["energy(kWh/hh)"]
        .sum()
        .reset_index()
        .rename(columns={"energy(kWh/hh)": "energy_kWh"})
    )
    print(f"Aggregated to hourly: {len(hourly):,} rows")
    return hourly


def merge_with_acorn(hourly_df, household_info):
    merged = hourly_df.merge(
        household_info[["LCLid", "Acorn", "Acorn_grouped", "stdorToU"]],
        on="LCLid", how="left"
    )
    print(f"Merged with Acorn info: {merged.shape}")
    return merged


def run_preprocessing():
    readings = pd.read_csv(OUT_DIR / "sample_readings.csv", parse_dates=["tstp"])
    info = pd.read_csv(OUT_DIR / "sample_household_info.csv")

    print("Starting shape:", readings.shape)
    df = remove_duplicates(readings)
    df = remove_invalid_readings(df)
    df = handle_missing_values(df)
    df = detect_and_treat_outliers(df)
    hourly = aggregate_to_hourly(df)
    merged = merge_with_acorn(hourly, info)

    merged.to_csv(OUT_DIR / "preprocessed_hourly.csv", index=False)
    print(f"\nFinal preprocessed shape: {merged.shape}")
    print(f"Saved -> {OUT_DIR / 'preprocessed_hourly.csv'}")
    return merged


if __name__ == "__main__":
    run_preprocessing()
