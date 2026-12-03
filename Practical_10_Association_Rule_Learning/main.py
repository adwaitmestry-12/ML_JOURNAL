import pandas as pd
import matplotlib.pyplot as plt
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

transactions = [
    ["Bread", "Milk", "Eggs"],
    ["Bread", "Diaper", "Beer"],
    ["Milk", "Diaper", "Beer", "Cola"],
    ["Bread", "Milk", "Diaper", "Beer"],
    ["Bread", "Milk", "Cola"],
    ["Milk", "Eggs", "Cola"]
]

encoder = TransactionEncoder()
encoded = encoder.fit(transactions).transform(transactions)
df = pd.DataFrame(encoded, columns=encoder.columns_)

frequent = apriori(df, min_support=0.30, use_colnames=True)
rules = association_rules(frequent, metric="confidence", min_threshold=0.60)

print("Frequent Itemsets:\n", frequent.to_string(index=False))
print("\nAssociation Rules:\n",
      rules[["antecedents", "consequents", "support", "confidence", "lift"]].to_string(index=False))

support = df.mean().sort_values(ascending=False)
support.plot(kind="bar", title="Item Support")
plt.ylabel("Support")
plt.tight_layout()
plt.show()

# Show the strongest rules as readable text
print("\nSelected rules:")
for _, row in rules.sort_values("confidence", ascending=False).head(5).iterrows():
    left = ", ".join(sorted(row["antecedents"]))
    right = ", ".join(sorted(row["consequents"]))
    print(f"{left} -> {right} | support={row['support']:.2f}, "
          f"confidence={row['confidence']:.2f}, lift={row['lift']:.2f}")
