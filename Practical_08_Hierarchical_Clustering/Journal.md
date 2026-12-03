# PRACTICAL 8 — Hierarchical Clustering

## Aim
To perform Agglomerative Hierarchical Clustering and represent the results using a scatter plot and dendrogram.

## Description / Theory
Hierarchical clustering is an unsupervised method that builds a hierarchy of clusters. Agglomerative clustering starts with individual observations and repeatedly merges the closest groups. Ward linkage aims to minimise within-cluster variance.

## Code
Runnable program: [`main.py`](main.py)

```python
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score
from scipy.cluster.hierarchy import linkage, dendrogram

X, _ = make_blobs(n_samples=100, centers=3, cluster_std=0.8, random_state=24)
model = AgglomerativeClustering(n_clusters=3, linkage="ward")
labels = model.fit_predict(X)

print("Number of Data Points:", len(X))
print("Number of Clusters:", len(set(labels)))
print("Silhouette Score:", round(silhouette_score(X, labels), 4))
print("Cluster Labels (first 20):", labels[:20])

plt.figure(figsize=(7, 5))
plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis")
plt.title("Practical 8 - Hierarchical Clusters")
plt.tight_layout()
plt.show()

Z = linkage(X, method="ward")
plt.figure(figsize=(12, 5))
dendrogram(Z, truncate_mode="lastp", p=25)
plt.title("Hierarchical Clustering Dendrogram (Ward Linkage)")
plt.xlabel("Merged samples / clusters")
plt.ylabel("Distance")
plt.tight_layout()
plt.show()
```

## Output
Output printed by `main.py`:

```text
Number of Data Points: 100
Number of Clusters: 3
Silhouette Score: 0.8591
Cluster Labels (first 20): [2 2 2 2 0 0 1 2 1 1 1 1 0 0 0 1 0 1 1 1]
```

![Graph 1](output_1.png)

![Graph 2](output_2.png)

## Conclusion
Ward linkage formed three clusters with a silhouette score of 0.8591, the same as K-Means because both methods found the same grouping of these well-separated blobs. The dendrogram shows two long vertical jumps at the top, which supports choosing three clusters.
