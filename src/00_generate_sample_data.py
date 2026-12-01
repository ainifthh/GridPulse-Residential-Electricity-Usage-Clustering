"""
00_generate_sample_data.py
"""

import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(42)

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

N_HOUSEHOLDS = 500          # matches "500 households" in Scope (1.4)
START_DATE = "2013-01-01"
N_DAYS = 90                 # 3 months of half-hourly data per household
ACORN_GROUPS = [
    "Affluent Achievers", "Rising Prosperity", "Comfortable Communities",
    "Financially Stretched", "Urban Adversity"
]
ACORN_CATEGORY = {  # rough high/mid/low income mapping used later for SES profiling
    "Affluent Achievers": "High Income",
    "Rising Prosperity": "High Income",
    "Comfortable Communities": "Middle Income",
    "Financially Stretched": "Low Income",
    "Urban Adversity": "Low Income",
}


def make_household_info(n=N_HOUSEHOLDS):
    lclids = [f"MAC{100000 + i}" for i in range(n)]
    acorn = RNG.choice(ACORN_GROUPS, size=n, p=[0.18, 0.20, 0.27, 0.20, 0.15])
    stdortou = RNG.choice(["Std", "ToU"], size=n, p=[0.85, 0.15])
    df = pd.DataFrame({
        "LCLid": lclids,
        "stdorToU": stdortou,
        "Acorn": acorn,
        "Acorn_grouped": [ACORN_CATEGORY[a] for a in acorn],
    })
    return df


def make_halfhourly_readings(household_info):
    """
    Generates a realistic-ish half hourly load curve per household:
    - a base load
    - a morning bump (7-9am)
    - an evening peak (6-9pm), scaled by income group (higher usage bracket
      for higher Acorn income groups, consistent with the SES literature
      cited in Chapter 2 of your report)
    - random daily noise + occasional missing readings (to give you real
      cleaning work to show in 3.5 Data Preprocessing)
    """
    timestamps = pd.date_range(START_DATE, periods=N_DAYS * 48, freq="30min")
    income_scale = {"High Income": 1.35, "Middle Income": 1.0, "Low Income": 0.75}

    all_rows = []
    for _, row in household_info.iterrows():
        lclid = row["LCLid"]
        scale = income_scale[row["Acorn_grouped"]]
        base = RNG.uniform(0.15, 0.30) * scale

        hours = np.asarray(timestamps.hour + timestamps.minute / 60)
        morning = 0.35 * scale * np.exp(-0.5 * ((hours - 8) / 1.0) ** 2)
        evening = 0.55 * scale * np.exp(-0.5 * ((hours - 19) / 1.5) ** 2)
        weekend_boost = np.where(timestamps.dayofweek >= 5, 1.15, 1.0)

        noise = RNG.normal(0, 0.05, size=len(timestamps))
        energy = (base + morning + evening) * np.asarray(weekend_boost) + noise
        energy = np.clip(energy, 0.01, None).astype(float)

        # inject missingness + a few invalid negative readings (cleaning practice)
        mask_missing = RNG.random(len(timestamps)) < 0.01
        mask_invalid = RNG.random(len(timestamps)) < 0.002
        energy[mask_missing] = np.nan
        energy[mask_invalid] = -1  # invalid negative reading

        df = pd.DataFrame({
            "LCLid": lclid,
            "tstp": timestamps,
            "energy(kWh/hh)": energy,
        })
        all_rows.append(df)

    return pd.concat(all_rows, ignore_index=True)


if __name__ == "__main__":
    print("Generating synthetic household info...")
    info = make_household_info()
    info.to_csv(DATA_DIR / "informations_households.csv", index=False)
    print(f"  saved {len(info)} households -> data/informations_households.csv")

    print("Generating synthetic half-hourly readings (this may take a minute)...")
    readings = make_halfhourly_readings(info)
    readings.to_csv(DATA_DIR / "halfhourly_readings.csv", index=False)
    print(f"  saved {len(readings):,} rows -> data/halfhourly_readings.csv")

    print("\nDone. You can now run 01_data_exploration.py")
