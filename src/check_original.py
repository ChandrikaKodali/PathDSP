import pandas as pd

df = pd.read_excel("data/GDSC2_fitted_dose_response.xlsx")

print("Original dataset shape:", df.shape)
print("\nAll original columns:")
for col in df.columns:
    print(col)
