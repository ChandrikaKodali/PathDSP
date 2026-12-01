import pandas as pd

df = pd.read_csv("data/cleaned_gdsc2.csv")

print("Dataset shape:", df.shape)
print("\nUnique cell lines:", df["CELL_LINE_NAME"].nunique())
print("\nUnique drugs:", df["DRUG_NAME"].nunique())
print("\nUnique pathways:", df["PATHWAY_NAME"].nunique())

print("\nAvailable columns:")
print(df.columns.tolist())
