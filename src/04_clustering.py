"""
04_clustering.py
---------------------------------------------------------------
CRISP-DM PHASE: Modelling + Evaluation

Applies K-Means, DBSCAN and Agglomerative Hierarchical Clustering (AHC)
to the SAME standardised feature set, then scores each with:
  - Silhouette Score      (higher is better)
  - Davies-Bouldin Index  (lower is better)
  - Calinski-Harabasz Index (higher is better)

Also produces:
  - an elbow plot + silhouette-vs-k plot to justify the chosen k for K-Means/AHC
  - a k-distance plot to justify DBSCAN's eps parameter
  - PCA 2D projection plots of each algorithm's clusters (for your report figures)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

FEATURE_COLS = [
    "peak_hour_usage", "offpeak_usage", "daily_load_variance", "morning_to_evening_ratio"
]


def load_and_scale():
    features = pd.read_csv(OUT_DIR / "household_features.csv")
    X = features[FEATURE_COLS].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)   # <-- "Standardising feature values" (3.5) happens here
    return features, X_scaled


def choose_k_diagnostics(X_scaled, k_range=range(2, 9)):
    """Elbow + silhouette diagnostics to justify k for K-Means and AHC."""
    inertias, sils = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(X_scaled, km.labels_))

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(list(k_range), inertias, marker="o")
    axes[0].set_title("Elbow Method (K-Means)")
    axes[0].set_xlabel("k"); axes[0].set_ylabel("Inertia")

    axes[1].plot(list(k_range), sils, marker="o", color="darkorange")
    axes[1].set_title("Silhouette Score vs k")
    axes[1].set_xlabel("k"); axes[1].set_ylabel("Silhouette Score")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "04_k_selection_diagnostics.png", dpi=150)
    plt.close()

    best_k = list(k_range)[int(np.argmax(sils))]
    print(f"Suggested k (highest silhouette): {best_k}")
    return best_k


def choose_eps_diagnostic(X_scaled, min_pts=5):
    """k-distance plot to justify DBSCAN's eps (the 'elbow' in this plot = eps)."""
    neigh = NearestNeighbors(n_neighbors=min_pts).fit(X_scaled)
    distances, _ = neigh.kneighbors(X_scaled)
    k_dist = np.sort(distances[:, -1])

    plt.figure(figsize=(6, 4))
    plt.plot(k_dist)
    plt.title(f"k-distance plot (k={min_pts}) for DBSCAN eps selection")
    plt.xlabel("Points sorted by distance")
    plt.ylabel(f"{min_pts}-NN distance")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "04_dbscan_eps_selection.png", dpi=150)
    plt.close()
    print(f"k-distance plot saved — pick eps at the 'elbow' (visual inspection)")


def run_clustering(X_scaled, k=4, dbscan_eps=0.8, dbscan_min_samples=5):
    results = {}

    # --- K-Means ---
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    results["KMeans"] = km.fit_predict(X_scaled)

    # --- DBSCAN ---
    db = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples)
    results["DBSCAN"] = db.fit_predict(X_scaled)   # -1 = noise/outlier household

    # --- Agglomerative Hierarchical Clustering ---
    ahc = AgglomerativeClustering(n_clusters=k, linkage="ward")
    results["AHC"] = ahc.fit_predict(X_scaled)

    return results


def evaluate(X_scaled, results):
    rows = []
    for name, labels in results.items():
        # metrics need >= 2 clusters and can't include noise-only DBSCAN runs
        mask = labels != -2  # placeholder, always True; kept for clarity/extension
        unique_labels = set(labels)
        n_clusters = len(unique_labels - {-1})
        if n_clusters < 2:
            rows.append({"Algorithm": name, "Note": "Fewer than 2 clusters found — adjust parameters"})
            continue

        # For DBSCAN, evaluate only on non-noise points (standard practice)
        if name == "DBSCAN":
            keep = labels != -1
            X_eval, labels_eval = X_scaled[keep], labels[keep]
            n_noise = (labels == -1).sum()
        else:
            X_eval, labels_eval = X_scaled, labels
            n_noise = 0

        rows.append({
            "Algorithm": name,
            "n_clusters": n_clusters,
            "n_noise_points": n_noise,
            "Silhouette Score (higher better)": round(silhouette_score(X_eval, labels_eval), 4),
            "Davies-Bouldin Index (lower better)": round(davies_bouldin_score(X_eval, labels_eval), 4),
            "Calinski-Harabasz Index (higher better)": round(calinski_harabasz_score(X_eval, labels_eval), 4),
        })
    return pd.DataFrame(rows)


def plot_pca_clusters(X_scaled, results):
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (name, labels) in zip(axes, results.items()):
        scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=labels, cmap="tab10", s=15)
        ax.set_title(name)
        ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "04_pca_cluster_comparison.png", dpi=150)
    plt.close()
    print("Saved PCA comparison plot -> 04_pca_cluster_comparison.png")


if __name__ == "__main__":
    features, X_scaled = load_and_scale()

    best_k = choose_k_diagnostics(X_scaled)
    choose_eps_diagnostic(X_scaled)

    results = run_clustering(X_scaled, k=best_k)

    eval_table = evaluate(X_scaled, results)
    print("\n" + "=" * 60)
    print("CLUSTER EVALUATION (Table for report Chapter 4)")
    print("=" * 60)
    print(eval_table.to_string(index=False))
    eval_table.to_csv(OUT_DIR / "cluster_evaluation.csv", index=False)

    plot_pca_clusters(X_scaled, results)

    # attach all three algorithms' labels to the feature table
    for name, labels in results.items():
        features[f"cluster_{name}"] = labels
    features.to_csv(OUT_DIR / "household_features_clustered.csv", index=False)
    print(f"\nSaved -> {OUT_DIR / 'household_features_clustered.csv'}")
    print("\nNOTE: pick the algorithm with the best evaluation scores as your")
    print("'selected clustering model' for section 3.9 SES Integration.")
