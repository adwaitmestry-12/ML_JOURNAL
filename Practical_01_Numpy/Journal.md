# PRACTICAL 1 — NumPy Arrays and Operations

## Aim
To create NumPy arrays, inspect their properties, generate sequences, perform mathematical and statistical operations, and demonstrate broadcasting.

## Description / Theory
NumPy is a Python library for numerical computing. An ndarray stores elements of the same data type. NumPy provides array-creation functions such as zeros(), ones(), eye(), full(), empty(), arange(), and linspace(). It also provides vectorised mathematical/statistical functions. Broadcasting allows compatible arrays of different shapes to participate in element-wise operations.

## Code
Runnable program: [`main.py`](main.py)

```python
import numpy as np

# PRACTICAL 1(A)(i): Create an array and display its properties
a = np.array([[10, 20, 30], [40, 50, 60]])
print("A(i) Array:\n", a)
print("Dimensions:", a.ndim)
print("Shape:", a.shape)
print("Size:", a.size)
print("Data type:", a.dtype)
print("Item size:", a.itemsize)

# PRACTICAL 1(A)(ii): zeros, ones, eye, full and empty arrays
print("\nA(ii) zeros:\n", np.zeros((2, 3), dtype=int))
print("ones:\n", np.ones((2, 3), dtype=int))
print("eye:\n", np.eye(3, dtype=int))
print("full:\n", np.full((2, 2), 7))
print("empty (values are uninitialised):\n", np.empty((2, 2)))

# PRACTICAL 1(A)(iii): arange and linspace
print("\nA(iii) arange:", np.arange(1, 11, 2))
print("linspace:", np.linspace(0, 1, 5))

# PRACTICAL 1(B)(i): Mathematical operations
x = np.array([10, 20, 30])
y = np.array([2, 4, 5])
print("\nB(i) Addition:", x + y)
print("Subtraction:", x - y)
print("Multiplication:", x * y)
print("Division:", x / y)

# PRACTICAL 1(B)(ii): Mathematical functions
values = np.array([0, np.pi / 2, np.pi])
print("\nB(ii) Square root:", np.sqrt([1, 4, 9]))
print("Sine:", np.round(np.sin(values), 2))
print("Exponential:", np.round(np.exp([0, 1, 2]), 2))
print("Log:", np.round(np.log([1, np.e, np.e**2]), 2))

# PRACTICAL 1(B)(iii): Statistical functions
data = np.array([10, 20, 30, 40, 50])
print("\nB(iii) Mean:", np.mean(data))
print("Median:", np.median(data))
print("Standard deviation:", round(np.std(data), 2))
print("Variance:", np.var(data))
print("Minimum:", np.min(data))
print("Maximum:", np.max(data))
print("Sum:", np.sum(data))

# PRACTICAL 1(B)(iv): Broadcasting
matrix = np.array([[1, 2, 3], [4, 5, 6]])
add_value = np.array([10, 20, 30])
print("\nB(iv) Matrix:\n", matrix)
print("After broadcasting addition:\n", matrix + add_value)
```

## Output
Output printed by `main.py`:

```text
A(i) Array:
 [[10 20 30]
 [40 50 60]]
Dimensions: 2
Shape: (2, 3)
Size: 6
Data type: int64
Item size: 8

A(ii) zeros:
 [[0 0 0]
 [0 0 0]]
ones:
 [[1 1 1]
 [1 1 1]]
eye:
 [[1 0 0]
 [0 1 0]
 [0 0 1]]
full:
 [[7 7]
 [7 7]]
empty (values are uninitialised):
 [[3.5e-323 3.5e-323]
 [3.5e-323 3.5e-323]]

A(iii) arange: [1 3 5 7 9]
linspace: [0.   0.25 0.5  0.75 1.  ]

B(i) Addition: [12 24 35]
Subtraction: [ 8 16 25]
Multiplication: [ 20  80 150]
Division: [5. 5. 6.]

B(ii) Square root: [1. 2. 3.]
Sine: [0. 1. 0.]
Exponential: [1.   2.72 7.39]
Log: [0. 1. 2.]

B(iii) Mean: 30.0
Median: 30.0
Standard deviation: 14.14
Variance: 200.0
Minimum: 10
Maximum: 50
Sum: 150

B(iv) Matrix:
 [[1 2 3]
 [4 5 6]]
After broadcasting addition:
 [[11 22 33]
 [14 25 36]]
```

## Conclusion
All the NumPy operations ran successfully: array creation and properties, zeros/ones/eye/full/empty, arange and linspace, arithmetic, mathematical and statistical functions, and broadcasting. For [10, 20, 30, 40, 50] the mean and median are both 30.0, the variance is 200.0 and the standard deviation is 14.14. Broadcasting added [10, 20, 30] to every row of the 2 × 3 matrix.
