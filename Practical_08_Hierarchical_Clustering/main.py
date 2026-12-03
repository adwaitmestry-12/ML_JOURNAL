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
