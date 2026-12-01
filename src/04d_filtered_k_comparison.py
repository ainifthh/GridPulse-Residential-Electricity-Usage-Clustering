"""
04d_filtered_k_comparison.py
---------------------------------------------------------------
Re-runs the k=2 to k=5 comparison AFTER excluding MAC002670 — a single
household whose daily_load_variance (3244.6) sits ~34x above the 95th
percentile and ~20 standard deviations from the mean, isolated far
beyond every other household in the 500-household sample (the next
most extreme household's z-score was 11.56, barely more than half of
MAC002670's 19.98). This pattern (one value detached from an otherwise
continuous distribution) is the signature of a data artifact rather
than genuine high-variance consumption behavior, so it is excluded
here rather than treated as a legitimate archetype.

This does NOT touch your original household_features.csv — it reads
it, filters a copy in memory, and writes separate "_filtered" outputs
so you still have your original files for comparison/audit trail.

Usage:
    python 04d_filtered_k_comparison.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

FEATURE_COLS = [
    "peak_hour_usage", "offpeak_usage", "daily_load_variance", "morning_to_evening_ratio"
]

# Household(s) to exclude as confirmed statistical outliers.
# Documented reason: see module docstring above — cite this in §3.5.
EXCLUDED_HOUSEHOLDS = ["MAC002670"]

K_VALUES_TO_TEST = [2, 3, 4, 5]


def load_filter_and_scale():
    path = OUT_DIR / "household_features_k_comparison.csv"
    if not path.exists():
        path = OUT_DIR / "household_features.csv"
    features = pd.read_csv(path)

    n_before = len(features)
    features = features[~features["LCLid"].isin(EXCLUDED_HOUSEHOLDS)].reset_index(drop=True)
    n_after = len(features)
    print(f"Excluded {n_before - n_after} household(s): {EXCLUDED_HOUSEHOLDS}")
    print(f"Sample size: {n_before} -> {n_after}")

    X = features[FEATURE_COLS].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return features, X_scaled


def compare_k_values(X_scaled, k_values=K_VALUES_TO_TEST, seed=42):
    rows = []
    labels_by_k = {}

    for k in k_values:
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        labels = km.fit_predict(X_scaled)
        labels_by_k[k] = labels

        sizes = pd.Series(labels).value_counts().sort_index()
        sizes_pct = (sizes / sizes.sum() * 100).round(1)
        balance_ratio = round(sizes.max() / sizes.min(), 2)

        rows.append({
            "k": k,
            "Silhouette (higher better)": round(silhouette_score(X_scaled, labels), 4),
            "Davies-Bouldin (lower better)": round(davies_bouldin_score(X_scaled, labels), 4),
            "Calinski-Harabasz (higher better)": round(calinski_harabasz_score(X_scaled, labels), 2),
            "Cluster sizes": sizes.tolist(),
            "Cluster sizes (%)": sizes_pct.tolist(),
            "Max/min size ratio (lower = more balanced)": balance_ratio,
        })

    return pd.DataFrame(rows), labels_by_k


def plot_comparison(comparison_df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(comparison_df["k"], comparison_df["Silhouette (higher better)"],
                 marker="o", label="Silhouette")
    axes[0].set_xlabel("k"); axes[0].set_ylabel("Silhouette Score")
    axes[0].set_title("Cluster quality vs k (outlier excluded)")
    axes[0].set_xticks(comparison_df["k"])

    axes[1].plot(comparison_df["k"], comparison_df["Max/min size ratio (lower = more balanced)"],
                 marker="o", color="darkorange")
    axes[1].set_xlabel("k"); axes[1].set_ylabel("Max/min cluster size ratio")
    axes[1].set_title("Cluster balance vs k (outlier excluded)")
    axes[1].set_xticks(comparison_df["k"])
    axes[1].axhline(y=3, color="gray", linestyle="--", linewidth=0.8,
                     label="rough 'reasonably balanced' guideline")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "04d_filtered_k_comparison.png", dpi=150)
    plt.close()
    print(f"Saved -> {OUT_DIR / '04d_filtered_k_comparison.png'}")


if __name__ == "__main__":
    features, X_scaled = load_filter_and_scale()
    comparison_df, labels_by_k = compare_k_values(X_scaled)

    print("\n" + "=" * 70)
    print("FILTERED K COMPARISON (outlier excluded)")
    print("=" * 70)
    display_cols = ["k", "Silhouette (higher better)", "Davies-Bouldin (lower better)",
                     "Calinski-Harabasz (higher better)", "Max/min size ratio (lower = more balanced)"]
    print(comparison_df[display_cols].to_string(index=False))

    print("\nCluster sizes per k:")
    for _, row in comparison_df.iterrows():
        print(f"  k={row['k']}: {row['Cluster sizes']} households ({row['Cluster sizes (%)']}%)")

    comparison_df.to_csv(OUT_DIR / "k_comparison_table_filtered.csv", index=False)
    print(f"\nSaved -> {OUT_DIR / 'k_comparison_table_filtered.csv'}")

    plot_comparison(comparison_df)

    for k, labels in labels_by_k.items():
        features[f"cluster_k{k}"] = labels
    features.to_csv(OUT_DIR / "household_features_filtered_clustered.csv", index=False)
    print(f"Saved -> {OUT_DIR / 'household_features_filtered_clustered.csv'}")

    print("\nNow compare this table to your original k_comparison_table.csv:")
    print("if the balance ratios here look sane (no more 300+ values), the")
    print("outlier was indeed the problem, and you can pick a final k from")
    print("THIS table with a clean conscience. If a new singleton appears,")
    print("re-run 04c_outlier_diagnosis.py on this filtered set.")
