
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

from scipy import sparse

print("Loading dataset...")

# Load dataset
df = pd.read_csv("data/cleaned_gdsc2.csv")

X = df[
    [
        "CELL_LINE_NAME",
        "TCGA_DESC",
        "DRUG_NAME",
        "PATHWAY_NAME"
    ]
]

# Load trained model
model = joblib.load(
    "models/drug_sensitivity_model.pkl"
)

print("Model loaded successfully!")

# Select sample records
sample = X.sample(
    n=100,
    random_state=42
)

# Transform input data
preprocessor = model.named_steps["preprocessor"]

X_transformed = preprocessor.transform(sample)

# Convert sparse matrix to numeric dense array
if sparse.issparse(X_transformed):
    X_transformed = X_transformed.toarray()

X_transformed = np.asarray(
    X_transformed,
    dtype=np.float64
)

print("Data converted successfully!")
print("Transformed shape:", X_transformed.shape)

# Get Random Forest model
forest = model.named_steps["regressor"]

# Create SHAP explainer
print("Creating SHAP explainer...")

explainer = shap.TreeExplainer(forest)

# Calculate SHAP values
print("Calculating SHAP values...")

shap_values = explainer.shap_values(
    X_transformed,
    check_additivity=False
)

# Get encoded feature names
feature_names = preprocessor.get_feature_names_out()

# Generate SHAP summary plot
print("Generating SHAP graph...")

shap.summary_plot(
    shap_values,
    X_transformed,
    feature_names=feature_names,
    show=False,
    max_display=20
)

plt.tight_layout()

plt.savefig(
    "outputs/shap_summary.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nSHAP explanation completed!")
print("Graph saved at outputs/shap_summary.png")
