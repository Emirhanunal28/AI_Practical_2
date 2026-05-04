import pandas as pd
import matplotlib.pyplot as plt
import os

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster

# Create folders
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Load normalized/cleaned dataset
df = pd.read_csv("cleaned_seeds.csv")

feature_columns = [
    "Area",
    "Perimeter",
    "Compactness",
    "Kernel_Length",
    "Kernel_Width",
    "Asymmetry_Coefficient",
    "Kernel_Groove_Length"
]

X = df[feature_columns]
y_true = df["Variety"].astype(int)

# =========================================================
# 1. HIERARCHICAL CLUSTERING
# =========================================================

Z = linkage(X, method="ward")

# Automatically select 3 different cut-off levels
# These represent different numbers of clusters
cutoffs = [
    (Z[-4, 2] + Z[-3, 2]) / 2,
    (Z[-3, 2] + Z[-2, 2]) / 2,
    (Z[-2, 2] + Z[-1, 2]) / 2
]

hierarchical_results = []

for i, cutoff in enumerate(cutoffs, start=1):
    cluster_labels = fcluster(Z, t=cutoff, criterion="distance")
    cluster_count = len(set(cluster_labels))

    hierarchical_results.append({
        "Experiment": i,
        "Cutoff_Distance": round(cutoff, 4),
        "Number_of_Clusters": cluster_count
    })

    plt.figure(figsize=(10, 6))
    dendrogram(
        Z,
        truncate_mode="level",
        p=5,
        no_labels=True
    )
    plt.axhline(y=cutoff, linestyle="--")
    plt.title(f"Figure HC{i}. Hierarchical Clustering Cutoff Experiment {i}")
    plt.xlabel("Samples")
    plt.ylabel("Distance")
    plt.tight_layout()
    plt.savefig(f"figures/hierarchical_clustering_experiment_{i}.png")
    plt.close()

hierarchical_df = pd.DataFrame(hierarchical_results)
hierarchical_df.to_csv("results/hierarchical_results.csv", index=False)

print("Hierarchical Clustering Results:")
print(hierarchical_df)

# =========================================================
# 2. K-MEANS CLUSTERING
# =========================================================

kmeans_results = []

for k in [2, 3, 4, 5, 6]:
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    predicted_clusters = kmeans.fit_predict(X)

    silhouette = silhouette_score(X, predicted_clusters)
    ari = adjusted_rand_score(y_true, predicted_clusters)

    kmeans_results.append({
        "k": k,
        "Silhouette_Score": round(silhouette, 4),
        "Adjusted_Rand_Index": round(ari, 4)
    })

kmeans_df = pd.DataFrame(kmeans_results)
kmeans_df.to_csv("results/kmeans_results.csv", index=False)

print("\nK-Means Results:")
print(kmeans_df)

# Plot Silhouette scores
plt.figure(figsize=(7, 5))
plt.plot(kmeans_df["k"], kmeans_df["Silhouette_Score"], marker="o")
plt.title("Figure K1. K-Means Silhouette Scores")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Silhouette Score")
plt.xticks(kmeans_df["k"])
plt.tight_layout()
plt.savefig("figures/kmeans_silhouette_scores.png")
plt.close()

# Plot Adjusted Rand Index scores
plt.figure(figsize=(7, 5))
plt.plot(kmeans_df["k"], kmeans_df["Adjusted_Rand_Index"], marker="o")
plt.title("Figure K2. K-Means Adjusted Rand Index")
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Adjusted Rand Index")
plt.xticks(kmeans_df["k"])
plt.tight_layout()
plt.savefig("figures/kmeans_adjusted_rand_index.png")
plt.close()

print("\nClustering figures saved in the figures folder.")
print("Clustering result tables saved in the results folder.")