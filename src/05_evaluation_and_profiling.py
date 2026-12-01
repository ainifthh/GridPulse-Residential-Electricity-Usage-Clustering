"""
05_evaluation_and_profiling.py
---------------------------------------------------------------
CRISP-DM PHASE: Evaluation

CHOOSE_ALGORITHM below: set this to whichever of KMeans / DBSCAN / AHC
scored best in cluster_evaluation.csv from the previous step.
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

CHOSEN_ALGORITHM = "KMeans"   # <-- change to "DBSCAN" or "AHC" based on your results
FEATURE_COLS = [
    "peak_hour_usage", "offpeak_usage", "daily_load_variance", "morning_to_evening_ratio"
]


def profile_clusters(df, cluster_col):
    print(f"\n=== Cluster profile: {cluster_col} ===")
    profile = df.groupby(cluster_col)[FEATURE_COLS + ["total_kWh", "avg_daily_kWh"]].mean().round(3)
    profile["n_households"] = df.groupby(cluster_col).size()
    print(profile)
    return profile


def ses_breakdown(df, cluster_col):
    print(f"\n=== SES (Acorn) breakdown per cluster: {cluster_col} ===")
    cross = pd.crosstab(df[cluster_col], df["Acorn_grouped"], normalize="index").round(3) * 100
    print(cross)
    return cross


def plot_ses_breakdown(cross, cluster_col):
    cross.plot(kind="bar", stacked=True, figsize=(8, 5), colormap="Set2")
    plt.title(f"SES (Acorn) composition per cluster — {cluster_col}")
    plt.ylabel("% of households")
    plt.xlabel("Cluster")
    plt.legend(title="Acorn group", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "05_ses_breakdown.png", dpi=150)
    plt.close()
    print("Saved -> 05_ses_breakdown.png")


def label_archetypes(profile):
    """
    Simple rule-based archetype naming from the cluster centroids, so your
    dashboard/report can talk about 'Evening Peakers' instead of 'Cluster 2'.
    Adjust thresholds after you see your real centroid values.
    """
    labels = {}
    peak_median = profile["peak_hour_usage"].median()
    ratio_median = profile["morning_to_evening_ratio"].median()

    for cluster_id, row in profile.iterrows():
        if row["peak_hour_usage"] >= peak_median and row["morning_to_evening_ratio"] < ratio_median:
            name = "Evening Peakers"
        elif row["morning_to_evening_ratio"] >= ratio_median:
            name = "Morning-Heavy Users"
        elif row["daily_load_variance"] < profile["daily_load_variance"].median():
            name = "Steady Low Users"
        else:
            name = "Variable/High Users"
        labels[cluster_id] = name
    return labels


if __name__ == "__main__":
    df = pd.read_csv(OUT_DIR / "household_features_clustered.csv")
    cluster_col = f"cluster_{CHOSEN_ALGORITHM}"

    profile = profile_clusters(df, cluster_col)
    cross = ses_breakdown(df, cluster_col)
    plot_ses_breakdown(cross, cluster_col)

    archetypes = label_archetypes(profile)
    print("\nSuggested archetype names:")
    for cid, name in archetypes.items():
        print(f"  Cluster {cid}: {name}")

    df["archetype"] = df[cluster_col].map(archetypes)
    df.to_csv(OUT_DIR / "final_household_profiles.csv", index=False)
    profile.to_csv(OUT_DIR / "cluster_centroid_profile.csv")

    print(f"\nSaved final dashboard-ready dataset -> {OUT_DIR / 'final_household_profiles.csv'}")
    print("This CSV is what dashboard/app.py reads.")
