# PRACTICAL 5 — Decision Tree Classification

## Aim
To implement Decision Tree Classification and evaluate its performance.

## Description / Theory
A Decision Tree is a supervised learning algorithm that makes predictions by splitting data into branches based on feature values. The wine dataset contains three classes. A maximum tree depth is used to limit model complexity.

## Code
Runnable program: [`main.py`](main.py)

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

wine = load_wine()
X, y = wine.data, wine.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=24, stratify=y
)
model = DecisionTreeClassifier(max_depth=4, random_state=24)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred, average="weighted"), 4))
print("Recall:", round(recall_score(y_test, y_pred, average="weighted"), 4))
print("F1 Score:", round(f1_score(y_test, y_pred, average="weighted"), 4))

plt.figure(figsize=(14, 8))
plot_tree(model, feature_names=wine.feature_names,
          class_names=wine.target_names, filled=True, rounded=True, fontsize=7)
plt.title("Practical 5 - Decision Tree Classification")
plt.tight_layout()
plt.show()
```

## Output
Output printed by `main.py`:

```text
Accuracy: 0.8889
Precision: 0.8962
Recall: 0.8889
F1 Score: 0.8898
```

![Graph 1](output_1.png)

## Conclusion
A decision tree limited to depth 4 reached an accuracy of 0.8889 (32 of 36 wine test samples correct) and a weighted F1 of 0.8898. Limiting the depth keeps the tree readable and lowers the risk of overfitting.
