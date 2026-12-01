
from pathlib import Path
import sys

import pandas as pd
import torch

# Project root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Original PathDSP source directory
PATHDSP_DIR = (
    BASE_DIR
    / "original_pathdsp"
    / "PathDSP-working"
    / "PathDSP"
)

# Add original PathDSP source to Python path
sys.path.insert(0, str(PATHDSP_DIR))

import myModel

# Dataset and trained model paths
DATA_FILE = (
    BASE_DIR
    / "data"
    / "processed_data"
    / "GDSC"
    / "PathDSP_GDSC_input.txt"
)

MODEL_FILE = (
    BASE_DIR
    / "outputs"
    / "pathdsp_gdsc.FNN.cv_10best_model.pt"
)

# Load dataset
data = pd.read_csv(
    DATA_FILE,
    sep="\t",
    index_col=[0, 1]
)

feature_columns = [
    column for column in data.columns
    if column != "drug_response"
]

# Load trained PathDSP model
model = myModel.FNN(len(feature_columns))

state = torch.load(
    MODEL_FILE,
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(state)
model.eval()

print("PathDSP dataset loaded:", data.shape)
print("Number of features:", len(feature_columns))
print("PathDSP model loaded successfully!")
