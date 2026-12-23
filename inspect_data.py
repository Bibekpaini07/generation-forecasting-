import pandas as pd

df = pd.read_csv("final_gen.csv")

print("Shape (rows, columns):", df.shape)
print("\nColumn types:")
print(df.dtypes)
print("\nFirst 5 rows:")
print(df.head().to_string())
print("\nLast 5 rows:")
print(df.tail().to_string())
print("\nMissing values:")
print(df.isna().sum())
print("\nSummary:")
print(df.describe().to_string())