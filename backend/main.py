
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from backend import model as pathdsp
from backend.explainability import explain_prediction
import torch

app = FastAPI(
    title="PathDSP Drug Sensitivity Prediction API",
    description="Explainable drug sensitivity prediction using the original PathDSP model",
    version="1.0.0"
)


# HOME
@app.get("/")
def home():
    return {
        "message": "PathDSP API is running"
    }


# HEALTH CHECK
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "project": "PathDSP"
    }


# GET DRUGS
@app.get("/drugs")
def get_drugs():
    drugs = sorted(
        pathdsp.data.index
        .get_level_values("drug")
        .unique()
        .tolist()
    )

    return {
        "total_drugs": len(drugs),
        "drugs": drugs
    }


# GET CELL LINES
@app.get("/cells")
def get_cells():
    cells = sorted(
        pathdsp.data.index
        .get_level_values("cell")
        .unique()
        .tolist()
    )

    return {
        "total_cells": len(cells),
        "cells": cells
    }


# PREDICTION REQUEST
class PredictionRequest(BaseModel):
    drug: str
    cell: str


# DRUG SENSITIVITY PREDICTION
@app.post("/predict")
def predict_drug_sensitivity(request: PredictionRequest):

    try:
        features = pathdsp.data.loc[
            (request.drug, request.cell),
            pathdsp.feature_columns
        ]

    except KeyError:
        raise HTTPException(
            status_code=404,
            detail="Drug and cell line combination not found"
        )

    input_tensor = torch.tensor(
        features.values.astype("float32")
    ).reshape(1, -1)

    with torch.no_grad():
        prediction = pathdsp.model(input_tensor)

    predicted_value = float(prediction.item())

    return {
        "drug": request.drug,
        "cell": request.cell,
        "predicted_drug_sensitivity": round(predicted_value, 4),
        "model": "PathDSP Original FNN"
    }


# SHAP EXPLANATION
@app.post("/explain")
def explain_drug_sensitivity(request: PredictionRequest):

    try:
        result = explain_prediction(
            request.drug,
            request.cell
        )

        return result

    except ValueError as error:
        raise HTTPException(
            status_code=404,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"SHAP explanation failed: {str(error)}"
        )
