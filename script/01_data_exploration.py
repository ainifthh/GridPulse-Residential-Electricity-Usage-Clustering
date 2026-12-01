"""
01_data_exploration.py  (REAL DATA VERSION)
---------------------------------------------------------------
CRISP-DM PHASE: Data Understanding
"""

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

DATA_ROOT = Path(r"C:\FYP AINI FATIHAH")  

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

N_HOUSEHOLDS = 500
RANDOM_SEED = 42

# Kaggle's raw energy column sometimes has literal string "Null" for gaps
NA_VALUES = ["Null", "NULL", "null", "NA", "N/A", ""]


# ------------------------------------------------------------------
# 1. Locate files (handles both flat and doubly-nested zip layouts,
#    e.g. .../halfhourly_dataset/halfhourly_dataset/block_0.csv,
#    which is how Kaggle ships this particular dataset)
# ------------------------------------------------------------------
def find_file(root, filename):
    matches = list(root.rglob(filename))
    if not matches:
        raise FileNotFoundError(
            f"Could not find '{filename}' anywhere under {root}. "
            f"Double check DATA_ROOT points at your unzipped Kaggle folder."
        )
    return matches[0]


def find_block_dir(root):
    """Finds the folder that directly contains block_0.csv, block_1.csv, ..."""
    candidates = list(root.rglob("block_0.csv"))
    if not candidates:
        raise FileNotFoundError(
            f"Could not find 'block_0.csv' under {root}. "
            f"Check that the halfhourly_dataset folder was extracted."
        )
    # prefer a path containing 'halfhourly' if multiple block_0.csv exist
    # (the dataset also ships a daily_dataset/block_0.csv)
    for c in candidates:
        if "halfhourly" in str(c).lower():
            return c.parent
    return candidates[0].parent


# ------------------------------------------------------------------
# 2. Load household info + sample 500 households
# ------------------------------------------------------------------
def load_household_info(root):
    path = find_file(root, "informations_households.csv")
    info = pd.read_csv(path)
    print(f"Loaded household info: {info.shape} from {path}")

    # column-name safety net across dataset versions
    rename_map = {}
    for col in info.columns:
        if col.lower() == "acorn_grouped":
            rename_map[col] = "Acorn_grouped"
        elif col.lower() == "acorn":
            rename_map[col] = "Acorn"
        elif col.lower() == "lclid":
            rename_map[col] = "LCLid"
        elif col.lower() == "file":
            rename_map[col] = "file"
        elif col.lower() == "stdortou":
            rename_map[col] = "stdorToU"
    info = info.rename(columns=rename_map)
    return info


def sample_500_households(info, n=N_HOUSEHOLDS, seed=RANDOM_SEED):
    if info["LCLid"].nunique() <= n:
        sampled = info.copy()
    else:
        sampled = info.drop_duplicates("LCLid").sample(n=n, random_state=seed).reset_index(drop=True)
    print(f"Sampled {sampled['LCLid'].nunique()} households")
    return sampled


# ------------------------------------------------------------------
# 3. Load ONLY the block files those 500 households live in
# ------------------------------------------------------------------
def load_readings_for_sample(sampled_info, block_dir):
    chosen_lclids = set(sampled_info["LCLid"])

    if "file" in sampled_info.columns and sampled_info["file"].notna().all():
        # informations_households.csv tells us exactly which block each
        # household is in — e.g. "block_37" — so we only touch those files
        needed_blocks = sorted(sampled_info["file"].unique())
        print(f"Households span {len(needed_blocks)} block files (using 'file' column)")
    else:
        # fallback: no 'file' column available, must scan all blocks
        needed_blocks = sorted(
            {p.stem for p in block_dir.glob("block_*.csv")},
            key=lambda s: int(re.search(r"\d+", s).group())
        )
        print(f"No 'file' column found — scanning all {len(needed_blocks)} block files "
              f"(this will take longer)")

    frames = []
    for i, block_name in enumerate(needed_blocks, 1):
        block_path = block_dir / f"{block_name}.csv"
        if not block_path.exists():
            print(f"  [skip] {block_path} not found")
            continue
        chunk_frames = []
        for chunk in pd.read_csv(
            block_path,
            na_values=NA_VALUES,
            chunksize=500_000,
        ):
            # normalise column names (dataset sometimes ships different casing)
            chunk = chunk.rename(columns={
                c: "LCLid" for c in chunk.columns if c.lower() == "lclid"
            }).rename(columns={
                c: "tstp" for c in chunk.columns if c.lower() == "tstp"
            }).rename(columns={
                c: "energy(kWh/hh)" for c in chunk.columns if c.lower() == "energy(kwh/hh)"
            })
            chunk = chunk[["LCLid", "tstp", "energy(kWh/hh)"]]
            filtered = chunk[chunk["LCLid"].isin(chosen_lclids)]
            if len(filtered):
                chunk_frames.append(filtered)
        if chunk_frames:
            frames.append(pd.concat(chunk_frames, ignore_index=True))
        if i % 10 == 0 or i == len(needed_blocks):
            print(f"  processed {i}/{len(needed_blocks)} block files...")

    readings = pd.concat(frames, ignore_index=True)
    readings["tstp"] = pd.to_datetime(readings["tstp"], errors="coerce")
    readings["energy(kWh/hh)"] = pd.to_numeric(readings["energy(kWh/hh)"], errors="coerce")
    print(f"Loaded {len(readings):,} half-hourly readings for the sample")
    return readings


# ------------------------------------------------------------------
# 4. Explore + plot 
# ------------------------------------------------------------------
def explore(info, readings):
    print("\n" + "=" * 60)
    print("HOUSEHOLD INFO")
    print("=" * 60)
    print(info.shape)
    print(info.head())
    if "Acorn_grouped" in info.columns:
        print("\nAcorn group distribution:")
        print(info["Acorn_grouped"].value_counts())

    print("\n" + "=" * 60)
    print("HALF-HOURLY READINGS")
    print("=" * 60)
    print(readings.shape)
    print(readings.head())
    print("\nDate range:", readings["tstp"].min(), "to", readings["tstp"].max())
    print("Unique households in readings:", readings["LCLid"].nunique())
    print("\nMissing values:")
    print(readings.isna().sum())
    print("\nInvalid (negative) readings:", (readings["energy(kWh/hh)"] < 0).sum())
    print("\nDescriptive stats for energy(kWh/hh):")
    print(readings["energy(kWh/hh)"].describe())

    sample_id = readings["LCLid"].iloc[0]
    one_house = readings[readings["LCLid"] == sample_id].sort_values("tstp").head(48 * 7)
    plt.figure(figsize=(12, 4))
    plt.plot(one_house["tstp"], one_house["energy(kWh/hh)"])
    plt.title(f"7-day load profile — household {sample_id}")
    plt.xlabel("Time"); plt.ylabel("kWh / half hour")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "01_sample_load_profile.png", dpi=150)
    plt.close()

    if "Acorn_grouped" in info.columns:
        plt.figure(figsize=(6, 4))
        info["Acorn_grouped"].value_counts().plot(kind="bar")
        plt.title("Household distribution by Acorn (SES) group")
        plt.ylabel("Number of households")
        plt.tight_layout()
        plt.savefig(OUT_DIR / "01_acorn_distribution.png", dpi=150)
        plt.close()

    print(f"\nPlots saved to {OUT_DIR}/")


if __name__ == "__main__":
    if not DATA_ROOT.exists() or str(DATA_ROOT) == "/path/to/your/kaggle/download":
        raise SystemExit(
            "\n>>> Set DATA_ROOT at the top of this script to your unzipped "
            "Kaggle folder before running. <<<\n"
        )

    print(f"Loading REAL Kaggle data from {DATA_ROOT}")
    info_full = load_household_info(DATA_ROOT)
    block_dir = find_block_dir(DATA_ROOT)
    print(f"Half-hourly block files located at: {block_dir}")

    sample_info = sample_500_households(info_full)
    readings = load_readings_for_sample(sample_info, block_dir)

    explore(sample_info, readings)

    sample_info.to_csv(OUT_DIR / "sample_household_info.csv", index=False)
    readings.to_csv(OUT_DIR / "sample_readings.csv", index=False)
    print(f"\nSaved 500-household sample to {OUT_DIR}/")
    print("Next: run 02_preprocessing.py")
