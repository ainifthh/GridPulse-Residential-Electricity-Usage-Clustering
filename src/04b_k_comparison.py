"""
04b_k_comparison.py
---------------------------------------------------------------
Directly addresses Dr. Shuhaida's feedback: the k=2 solution (458 vs 42
households) is too imbalanced. This script compares k=2 through k=5 on
BOTH statistical quality (Silhouette / DBI / CHI) AND practical balance
(cluster sizes), so you can justify your final choice with evidence
rather than just picking the highest silhouette score.

Run this AFTER 03_feature_engineering.py has produced household_features.csv.
It does not overwrite anything from 04_clustering.py — it's a side-by-side
comparison to inform which k you commit to.

Usage:
    python 04b_k_comparison.py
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

K_VALUES_TO_TEST = [2, 3, 4, 5]


def load_and_scale():
    features = pd.read_csv(OUT_DIR / "household_features.csv")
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

        # balance metric: ratio of largest to smallest cluster
        # (lower = more balanced; Shuhaida's objection was this ratio
        # being extreme at k=2 — 458/42 ≈ 10.9)
        balance_ratio = round(sizes.max() / sizes.min(), 2)

        row = {
            "k": k,
            "Silhouette (higher better)": round(silhouette_score(X_scaled, labels), 4),
            "Davies-Bouldin (lower better)": round(davies_bouldin_score(X_scaled, labels), 4),
            "Calinski-Harabasz (higher better)": round(calinski_harabasz_score(X_scaled, labels), 2),
            "Cluster sizes": sizes.tolist(),
            "Cluster sizes (%)": sizes_pct.tolist(),
            "Max/min size ratio (lower = more balanced)": balance_ratio,
        }
        rows.append(row)

    return pd.DataFrame(rows), labels_by_k


def plot_comparison(comparison_df):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(comparison_df["k"], comparison_df["Silhouette (higher better)"],
                 marker="o", label="Silhouette")
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Silhouette Score")
    axes[0].set_title("Cluster quality vs k")
    axes[0].set_xticks(comparison_df["k"])

    axes[1].plot(comparison_df["k"], comparison_df["Max/min size ratio (lower = more balanced)"],
                 marker="o", color="darkorange")
    axes[1].set_xlabel("k")
    axes[1].set_ylabel("Max/min cluster size ratio")
    axes[1].set_title("Cluster balance vs k\n(lower = more even household distribution)")
    axes[1].set_xticks(comparison_df["k"])
    axes[1].axhline(y=3, color="gray", linestyle="--", linewidth=0.8,
                     label="rough 'reasonably balanced' guideline")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(OUT_DIR / "04b_k_comparison.png", dpi=150)
    plt.close()
    print(f"Saved comparison plot -> {OUT_DIR / '04b_k_comparison.png'}")


if __name__ == "__main__":
    features, X_scaled = load_and_scale()

    comparison_df, labels_by_k = compare_k_values(X_scaled)

    print("=" * 70)
    print("K COMPARISON — quality metrics AND cluster balance")
    print("=" * 70)
    # print without the list columns cluttering the console, then show those separately
    display_cols = ["k", "Silhouette (higher better)", "Davies-Bouldin (lower better)",
                     "Calinski-Harabasz (higher better)", "Max/min size ratio (lower = more balanced)"]
    print(comparison_df[display_cols].to_string(index=False))

    print("\nCluster sizes per k:")
    for _, row in comparison_df.iterrows():
        print(f"  k={row['k']}: {row['Cluster sizes']} households "
              f"({row['Cluster sizes (%)']}%)")

    comparison_df.to_csv(OUT_DIR / "k_comparison_table.csv", index=False)
    print(f"\nSaved -> {OUT_DIR / 'k_comparison_table.csv'}")

    plot_comparison(comparison_df)

    # attach all k-value labelings to the feature table so you can pick
    # one and move straight into profiling without re-running anything
    for k, labels in labels_by_k.items():
        features[f"cluster_k{k}"] = labels
    features.to_csv(OUT_DIR / "household_features_k_comparison.csv", index=False)
    print(f"Saved -> {OUT_DIR / 'household_features_k_comparison.csv'} "
          f"(has a cluster_k2, cluster_k3, cluster_k4, cluster_k5 column each)")

    print("\n" + "=" * 70)
    print("HOW TO DECIDE:")
    print("=" * 70)
    print("Your supervisor's objection to k=2 was the 458-vs-42 imbalance")
    print("(ratio ~10.9). Look at the 'Max/min size ratio' column above:")
    print("pick the smallest k where that ratio drops to something you can")
    print("defend as reasonably balanced (rule of thumb: under ~3-5), while")
    print("the Silhouette score doesn't collapse. It's fine if silhouette")
    print("dips slightly at a higher k — argue balance + interpretability")
    print("as the justification, citing supervisor feedback directly.")
