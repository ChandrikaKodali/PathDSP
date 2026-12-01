
import pandas as pd

# Load dataset
df = pd.read_excel(
    "data/GDSC2_fitted_dose_response.xlsx"
)

print("Original dataset shape:", df.shape)

# Select available columns
selected_columns = [
    "CELL_LINE_NAME",
    "TCGA_DESC",
    "DRUG_NAME",
    "PATHWAY_NAME",
    "LN_IC50"
]

data = df[selected_columns].copy()

# Remove missing values
data = data.dropna()

# Remove duplicate records
data = data.drop_duplicates()

# Save cleaned dataset
data.to_csv(
    "data/cleaned_gdsc2.csv",
    index=False
)

print("\nPreprocessing completed!")

print("Cleaned dataset shape:", data.shape)

print("\nFirst 5 records:")
print(data.head())

print("\nMissing values:")
print(data.isnull().sum())
