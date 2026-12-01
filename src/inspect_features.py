import pandas as pd
from pathlib import Path

for file in Path("data").rglob("*.txt"):
    print("\n" + "=" * 60)
    print("FILE:", file.name)

    try:
        df = pd.read_csv(file, sep="\t", nrows=3)
        print("Columns:", df.shape[1])
        print("Rows inspected:", len(df))
        print("First 10 column names:", df.columns.tolist()[:10])
        print(df.iloc[:2, :5].to_string(index=False))
    except Exception as e:
        print("Error:", e)
