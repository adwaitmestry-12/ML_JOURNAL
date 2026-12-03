# PRACTICAL 7 — K-Means Clustering

## Aim
To group data points into clusters using the K-Means clustering algorithm.

## Description / Theory
K-Means is an unsupervised learning algorithm. It partitions observations into a chosen number of clusters by assigning each point to its nearest centroid and updating the centroids iteratively.

## Code
Runnable program: [`main.py`](main.py)

```python
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

X, _ = make_blobs(n_samples=100, centers=3, cluster_std=0.8, random_state=24)
model = KMeans(n_clusters=3, n_init=10, random_state=24)
labels = model.fit_predict(X)

print("Number of Data Points:", len(X))
print("Number of Clusters:", len(set(labels)))
print("Inertia:", round(model.inertia_, 2))
print("Silhouette Score:", round(silhouette_score(X, labels), 4))
print("Cluster Centres:\n", model.cluster_centers_)

plt.scatter(X[:, 0], X[:, 1], c=labels, cmap="viridis")
plt.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1],
            marker="X", s=200, color="red", label="Centroids")
plt.title("Practical 7 - K-Means Clustering")
plt.legend()
plt.tight_layout()
plt.show()
```

## Output
Output printed by `main.py`:

```text
Number of Data Points: 100
Number of Clusters: 3
Inertia: 123.19
Silhouette Score: 0.8591
Cluster Centres:
 [[-2.84446892  4.92441311]
 [ 9.91178981 -5.34419579]
 [ 9.2006361   4.08551221]]
```

![Graph 1](output_1.png)

## Conclusion
K-Means grouped the 100 points into three clusters with an inertia of 123.19 and a silhouette score of 0.8591. A silhouette close to 1 means the clusters are compact and well separated.
