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
