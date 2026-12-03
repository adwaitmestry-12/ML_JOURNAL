# PRACTICAL 4 — Logistic Regression

## Aim
To implement Logistic Regression for classification and evaluate it using a confusion matrix, accuracy, precision, recall, and F1-score.

## Description / Theory
Logistic Regression is a supervised classification algorithm. It estimates the probability of a class and assigns a predicted label. This practical uses the breast-cancer dataset and standardises features before training.

## Code
Runnable program: [`main.py`](main.py)

```python
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score, ConfusionMatrixDisplay

data = load_breast_cancer()
X, y = data.data, data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=24, stratify=y
)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("Precision:", round(precision_score(y_test, y_pred), 4))
print("Recall:", round(recall_score(y_test, y_pred), 4))
print("F1 Score:", round(f1_score(y_test, y_pred), 4))

ConfusionMatrixDisplay.from_predictions(
    y_test, y_pred, display_labels=["Malignant", "Benign"], cmap="Blues"
)
plt.title("Practical 4 - Logistic Regression")
plt.tight_layout()
plt.show()
```

## Output
Output printed by `main.py`:

```text
Confusion Matrix:
 [[39  3]
 [ 0 72]]
Accuracy: 0.9737
Precision: 0.96
Recall: 1.0
F1 Score: 0.9796
```

![Graph 1](output_1.png)

## Conclusion
The model reached an accuracy of 0.9737 on 114 test samples (111 correct). The confusion matrix [[39, 3], [0, 72]] shows 3 malignant samples predicted as benign and no benign sample missed. Treating benign as the positive class, precision is 0.96, recall is 1.0 and F1 is 0.9796.
