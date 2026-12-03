# PRACTICAL 3 — Linear Regression

## Aim
To implement Linear Regression and evaluate the model using MAE, MSE, RMSE, and R².

## Description / Theory
Linear Regression is a supervised learning algorithm used to predict continuous values. It fits a line that minimises the sum of squared prediction errors. The diabetes dataset is used, with one feature selected for prediction.

## Code
Runnable program: [`main.py`](main.py)

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

data = load_diabetes()
X = data.data[:, [2]]
y = data.target
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=24
)
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Actual values:", y_test[:5])
print("Predicted values:", np.round(y_pred[:5], 2))
print("MAE:", round(mean_absolute_error(y_test, y_pred), 2))
print("MSE:", round(mean_squared_error(y_test, y_pred), 2))
print("RMSE:", round(np.sqrt(mean_squared_error(y_test, y_pred)), 2))
print("R2 Score:", round(r2_score(y_test, y_pred), 4))

plt.scatter(y_test, y_pred)
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Practical 3 - Linear Regression")
plt.tight_layout()
plt.show()
```

## Output
Output printed by `main.py`:

```text
Actual values: [ 89.  59. 128.  53. 168.]
Predicted values: [ 93.19  89.01 169.45 121.39 134.97]
MAE: 55.95
MSE: 4481.82
RMSE: 66.95
R2 Score: 0.1884
```

![Graph 1](output_1.png)

## Conclusion
Using only one feature (BMI) from the diabetes dataset, the model gave MAE 55.95, RMSE 66.95 and R² 0.1884. It explains only about 19% of the variation in the target, so one feature is not enough and more features are needed for a better fit.
