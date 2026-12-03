# PRACTICAL 10 — Association Rule Learning

## Aim
To find frequent itemsets and association rules from transaction data using the Apriori algorithm.

## Description / Theory
Association Rule Learning is an unsupervised data-mining technique used to discover relationships among items. Apriori finds itemsets that meet a minimum support threshold. Rules are evaluated using support, confidence, and lift.

## Code
Runnable program: [`main.py`](main.py)

```python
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
```

## Output
Output printed by `main.py`:

```text
Frequent Itemsets:
  support                         itemsets
0.500000                frozenset({Beer})
0.666667               frozenset({Bread})
0.500000                frozenset({Cola})
0.500000              frozenset({Diaper})
0.333333                frozenset({Eggs})
0.833333                frozenset({Milk})
0.333333         frozenset({Beer, Bread})
0.500000        frozenset({Beer, Diaper})
0.333333          frozenset({Beer, Milk})
0.333333       frozenset({Diaper, Bread})
0.500000         frozenset({Milk, Bread})
0.500000          frozenset({Cola, Milk})
0.333333        frozenset({Diaper, Milk})
0.333333          frozenset({Milk, Eggs})
0.333333 frozenset({Beer, Diaper, Bread})
0.333333  frozenset({Beer, Diaper, Milk})

Association Rules:
                antecedents                consequents  support  confidence  lift
         frozenset({Beer})         frozenset({Bread}) 0.333333    0.666667   1.0
         frozenset({Beer})        frozenset({Diaper}) 0.500000    1.000000   2.0
       frozenset({Diaper})          frozenset({Beer}) 0.500000    1.000000   2.0
         frozenset({Beer})          frozenset({Milk}) 0.333333    0.666667   0.8
       frozenset({Diaper})         frozenset({Bread}) 0.333333    0.666667   1.0
         frozenset({Milk})         frozenset({Bread}) 0.500000    0.600000   0.9
        frozenset({Bread})          frozenset({Milk}) 0.500000    0.750000   0.9
         frozenset({Cola})          frozenset({Milk}) 0.500000    1.000000   1.2
         frozenset({Milk})          frozenset({Cola}) 0.500000    0.600000   1.2
       frozenset({Diaper})          frozenset({Milk}) 0.333333    0.666667   0.8
         frozenset({Eggs})          frozenset({Milk}) 0.333333    1.000000   1.2
 frozenset({Beer, Diaper})         frozenset({Bread}) 0.333333    0.666667   1.0
  frozenset({Beer, Bread})        frozenset({Diaper}) 0.333333    1.000000   2.0
frozenset({Diaper, Bread})          frozenset({Beer}) 0.333333    1.000000   2.0
         frozenset({Beer}) frozenset({Diaper, Bread}) 0.333333    0.666667   2.0
       frozenset({Diaper})   frozenset({Beer, Bread}) 0.333333    0.666667   2.0
 frozenset({Beer, Diaper})          frozenset({Milk}) 0.333333    0.666667   0.8
   frozenset({Beer, Milk})        frozenset({Diaper}) 0.333333    1.000000   2.0
 frozenset({Diaper, Milk})          frozenset({Beer}) 0.333333    1.000000   2.0
         frozenset({Beer})  frozenset({Diaper, Milk}) 0.333333    0.666667   2.0
       frozenset({Diaper})    frozenset({Beer, Milk}) 0.333333    0.666667   2.0

Selected rules:
Beer -> Diaper | support=0.50, confidence=1.00, lift=2.00
Diaper -> Beer | support=0.50, confidence=1.00, lift=2.00
Beer, Bread -> Diaper | support=0.33, confidence=1.00, lift=2.00
Eggs -> Milk | support=0.33, confidence=1.00, lift=1.20
Cola -> Milk | support=0.50, confidence=1.00, lift=1.20
```

![Graph 1](output_1.png)

## Conclusion
Apriori found the frequent itemsets at minimum support 0.30 and generated rules at minimum confidence 0.60. The strongest rules are Diaper → Beer and Beer → Diaper (support 0.50, confidence 1.00, lift 2.00). A lift above 1 means the items are bought together more often than by chance.
