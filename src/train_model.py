
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import GroupShuffleSplit
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# 1. Load cleaned dataset
print("Loading dataset...")

df = pd.read_csv("data/cleaned_gdsc2.csv")

print("Dataset loaded:", df.shape)

# 2. Select input features
X = df[
    [
        "CELL_LINE_NAME",
        "TCGA_DESC",
        "DRUG_NAME",
        "PATHWAY_NAME"
    ]
]

# 3. Select target variable
y = df["LN_IC50"]

# 4. Split data by cell line
print("\nSplitting dataset...")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.2,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(
        X,
        y,
        groups=df["CELL_LINE_NAME"]
    )
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# 5. Encode categorical features
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            [
                "CELL_LINE_NAME",
                "TCGA_DESC",
                "DRUG_NAME",
                "PATHWAY_NAME"
            ]
        )
    ]
)

# 6. Create optimized Random Forest model
model = Pipeline([
    ("preprocessor", preprocessor),

    ("regressor", RandomForestRegressor(
        n_estimators=30,
        max_depth=15,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ))
])

# 7. Train model
print("\nTraining model...")

model.fit(X_train, y_train)

print("Training completed!")

# 8. Make predictions
print("\nPredicting test data...")

predictions = model.predict(X_test)

# 9. Evaluate model
mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(
    mean_squared_error(y_test, predictions)
)

r2 = r2_score(y_test, predictions)

print("\n========== MODEL PERFORMANCE ==========")

print("MAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R2 Score:", round(r2, 4))

print("=======================================")

# 10. Save trained model
joblib.dump(
    model,
    "models/drug_sensitivity_model.pkl"
)

print("\nModel saved successfully!")
