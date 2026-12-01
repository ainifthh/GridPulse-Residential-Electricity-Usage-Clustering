"""
03_feature_engineering.py
---------------------------------------------------------------
CRISP-DM PHASE: Data Preparation (feature engineering)

  - Peak-hour usage        : mean consumption during peak hours (18:00-21:00)
  - Off-peak usage         : mean consumption during off-peak hours (00:00-06:00)
  - Daily load variance    : variance of total daily consumption across days
  - Morning-to-evening ratio : mean(07:00-09:00) / mean(18:00-21:00)

A couple of extra descriptive (non-clustering) columns are kept for later
profiling/dashboard use: total_kWh, avg_daily_kWh.
"""

import pandas as pd
import numpy as np
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

PEAK_HOURS = list(range(18, 22))     # 18:00–21:59
OFFPEAK_HOURS = list(range(0, 6))    # 00:00–05:59
MORNING_HOURS = list(range(7, 10))   # 07:00–09:59
EVENING_HOURS = PEAK_HOURS


def engineer_features(hourly_df):
    df = hourly_df.copy()
    df["hour"] = df["tstp"].dt.hour
    df["date"] = df["tstp"].dt.date

    # --- Peak-hour usage ---
    peak_usage = (
        df[df["hour"].isin(PEAK_HOURS)]
        .groupby("LCLid")["energy_kWh"].mean()
        .rename("peak_hour_usage")
    )

    # --- Off-peak usage ---
    offpeak_usage = (
        df[df["hour"].isin(OFFPEAK_HOURS)]
        .groupby("LCLid")["energy_kWh"].mean()
        .rename("offpeak_usage")
    )

    # --- Daily load variance ---
    daily_totals = df.groupby(["LCLid", "date"])["energy_kWh"].sum().reset_index()
    daily_variance = (
        daily_totals.groupby("LCLid")["energy_kWh"].var()
        .rename("daily_load_variance")
    )

    # --- Morning-to-evening ratio ---
    morning_mean = (
        df[df["hour"].isin(MORNING_HOURS)]
        .groupby("LCLid")["energy_kWh"].mean()
    )
    evening_mean = (
        df[df["hour"].isin(EVENING_HOURS)]
        .groupby("LCLid")["energy_kWh"].mean()
    )
    morning_evening_ratio = (morning_mean / evening_mean.replace(0, np.nan)).rename(
        "morning_to_evening_ratio"
    )

    # --- extra descriptive columns for dashboard / profiling ---
    total_kwh = df.groupby("LCLid")["energy_kWh"].sum().rename("total_kWh")
    avg_daily_kwh = daily_totals.groupby("LCLid")["energy_kWh"].mean().rename("avg_daily_kWh")

    features = pd.concat(
        [peak_usage, offpeak_usage, daily_variance, morning_evening_ratio,
         total_kwh, avg_daily_kwh],
        axis=1
    ).reset_index()

    # bring Acorn info back in (not used for clustering — merged for profiling only)
    acorn = hourly_df[["LCLid", "Acorn", "Acorn_grouped"]].drop_duplicates()
    features = features.merge(acorn, on="LCLid", how="left")

    # a handful of households may end up with NaN ratio if evening_mean was 0;
    # fill with median rather than drop, to preserve sample size
    for col in ["peak_hour_usage", "offpeak_usage", "daily_load_variance",
                "morning_to_evening_ratio"]:
        n_missing = features[col].isna().sum()
        if n_missing:
            features[col] = features[col].fillna(features[col].median())
            print(f"Filled {n_missing} missing '{col}' values with median")

    print(f"Engineered feature table: {features.shape}")
    print(features.describe())
    return features


if __name__ == "__main__":
    hourly = pd.read_csv(OUT_DIR / "preprocessed_hourly.csv", parse_dates=["tstp"])
    features = engineer_features(hourly)
    features.to_csv(OUT_DIR / "household_features.csv", index=False)
    print(f"\nSaved -> {OUT_DIR / 'household_features.csv'}")
