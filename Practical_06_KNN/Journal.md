# PRACTICAL 6 — K-Nearest Neighbors (KNN)

## Aim
To implement the K-Nearest Neighbors algorithm and evaluate its classification performance.

## Description / Theory
KNN is a supervised, instance-based algorithm. It predicts a class by looking at the nearest training samples. Features are standardised so that measurements on larger scales do not dominate distance calculations.

## Code
Runnable program: [`main.py`](main.py)

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=24, stratify=y
)
model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred, average="weighted"), 4))
print("Recall:", round(recall_score(y_test, y_pred, average="weighted"), 4))
print("F1 Score:", round(f1_score(y_test, y_pred, average="weighted"), 4))

plt.scatter(X_test[:, 0], X_test[:, 1], c=y_pred, cmap="viridis", edgecolors="black")
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")
plt.title("Practical 6 - KNN Predicted Classes")
plt.tight_layout()
plt.show()
```

## Output
Output printed by `main.py`:

```text
Accuracy: 0.9667
Precision: 0.9697
Recall: 0.9667
F1 Score: 0.9666
```

![Graph 1](output_1.png)

## Conclusion
KNN with k = 5 on standardised Iris features reached an accuracy of 0.9667 (29 of 30 test samples correct) and a weighted F1 of 0.9666.
