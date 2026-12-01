
import numpy as np
import pandas as pd
import torch
import shap

from backend import model as pathdsp


# Cache the SHAP explainer so it doesn't need to
# be recreated for every request.
_explainer = None


def get_explainer():

    global _explainer

    if _explainer is None:

        # Select 10 background samples from original dataset
        background_data = pathdsp.data[
            pathdsp.feature_columns
        ].sample(
            n=10,
            random_state=42
        )

        background_tensor = torch.tensor(
            background_data.values.astype("float32")
        )

        # Create original PathDSP SHAP DeepExplainer
        _explainer = shap.DeepExplainer(
            pathdsp.model,
            background_tensor
        )

    return _explainer


def explain_prediction(drug, cell):

    # Retrieve original drug-cell features
    try:
        features = pathdsp.data.loc[
            (drug, cell),
            pathdsp.feature_columns
        ]

    except KeyError:
        raise ValueError(
            "Drug and cell line combination not found"
        )

    # Convert input into PyTorch tensor
    input_tensor = torch.tensor(
        features.values.astype("float32")
    ).reshape(1, -1)

    # Calculate SHAP values
    explainer = get_explainer()

    shap_values = explainer.shap_values(
        input_tensor
    )

    # Handle different SHAP output formats
    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    shap_values = np.asarray(shap_values)

    shap_values = shap_values.reshape(
        -1,
        len(pathdsp.feature_columns)
    )[0]

    # Get original feature values
    feature_values = features.values

    # Create explanation dataframe
    explanation_df = pd.DataFrame({
        "feature": pathdsp.feature_columns,
        "feature_value": feature_values,
        "shap_value": shap_values
    })

    # Sort by absolute SHAP importance
    explanation_df["importance"] = (
        explanation_df["shap_value"].abs()
    )

    explanation_df = explanation_df.sort_values(
        by="importance",
        ascending=False
    )

    # Return top 10 important features
    top_features = explanation_df.head(10)

    return {
        "drug": drug,
        "cell": cell,
        "method": "SHAP DeepExplainer",
        "total_features": len(pathdsp.feature_columns),
        "top_features": [
            {
                "feature": row["feature"],
                "feature_value": float(row["feature_value"]),
                "shap_value": float(row["shap_value"]),
                "importance": float(row["importance"])
            }
            for _, row in top_features.iterrows()
        ]
    }
