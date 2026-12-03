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
