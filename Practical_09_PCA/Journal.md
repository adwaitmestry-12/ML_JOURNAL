# PRACTICAL 9 — Principal Component Analysis (PCA)

## Aim
To reduce the dimensionality of a dataset using PCA and visualise it in two dimensions.

## Description / Theory
PCA is an unsupervised dimensionality-reduction technique. It transforms correlated features into a smaller set of principal components that retain as much variance as possible. Standardisation is applied before PCA because the features have different scales.

## Code
Runnable program: [`main.py`](main.py)

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

wine = load_wine()
X, y = wine.data, wine.target
X_scaled = StandardScaler().fit_transform(X)
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

print("Original Dataset Shape:", X.shape)
print("Reduced Dataset Shape:", X_pca.shape)
print("Explained Variance Ratio:", pca.explained_variance_ratio_.round(4))
print("Cumulative Explained Variance:", round(pca.explained_variance_ratio_.sum(), 4))
print("First Five Rows:\n", X_pca[:5].round(3))

plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="viridis")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("Practical 9 - PCA 2D Projection")
plt.tight_layout()
plt.show()
```

## Output
Output printed by `main.py`:

```text
Original Dataset Shape: (178, 13)
Reduced Dataset Shape: (178, 2)
Explained Variance Ratio: [0.362  0.1921]
Cumulative Explained Variance: 0.5541
First Five Rows:
 [[ 3.317  1.443]
 [ 2.209 -0.333]
 [ 2.517  1.031]
 [ 3.757  2.756]
 [ 1.009  0.87 ]]
```

![Graph 1](output_1.png)

## Conclusion
PCA reduced the wine data from 178 × 13 to 178 × 2. PC1 explains 36.2% and PC2 19.21% of the variance, so the two components keep 55.41% together. The 2-D plot separates the three wine classes fairly well, but some information from the other dimensions is lost.
