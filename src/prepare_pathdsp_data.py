
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# 1. Locate original GDSC processed data
# --------------------------------------------------

DATA_DIR = Path("data/processed_data/GDSC")

OUTPUT_FILE = Path(
    "data/processed_data/GDSC/PathDSP_GDSC_input.txt"
)

required_files = [
    "GDSC.RESP.negLog10IC50.txt",
    "GDSC.CHEM.MF.txt",
    "GDSC.CNV.NetPEA.txt",
    "GDSC.DGNet.NetPEA.txt",
    "GDSC.EXP.ssGSEA.txt",
    "GDSC.MUT.NetPEA.txt",
]

file_paths = {}

for filename in required_files:
    matches = list(DATA_DIR.rglob(filename))

    if not matches:
        raise FileNotFoundError(
            f"Could not find {filename} inside {DATA_DIR}"
        )

    file_paths[filename] = matches[0]


# --------------------------------------------------
# 2. Read and clean matrices
# --------------------------------------------------

def read_matrix(filename):

    df = pd.read_csv(
        file_paths[filename],
        sep="\t",
        index_col=0
    )

    df.index = df.index.astype(str).str.strip()
    df.columns = df.columns.astype(str).str.strip()

    if df.index.duplicated().any():
        raise ValueError(
            f"Duplicate row IDs found in {filename}"
        )

    return df


response = read_matrix(
    "GDSC.RESP.negLog10IC50.txt"
)

chemical = read_matrix(
    "GDSC.CHEM.MF.txt"
)

cnv = read_matrix(
    "GDSC.CNV.NetPEA.txt"
)

dgnet = read_matrix(
    "GDSC.DGNet.NetPEA.txt"
)

expression = read_matrix(
    "GDSC.EXP.ssGSEA.txt"
)

mutation = read_matrix(
    "GDSC.MUT.NetPEA.txt"
)


# --------------------------------------------------
# 3. Prepare drug-level features
# --------------------------------------------------

# Chemical fingerprints
chemical.columns = [
    "CHEM_" + str(col)
    for col in chemical.columns
]

# Drug-target pathway enrichment
dgnet.columns = [
    "DGNET_" + str(col)
    for col in dgnet.columns
]

drug_features = chemical.join(
    dgnet,
    how="inner"
)

print("Drug features:", drug_features.shape)


# --------------------------------------------------
# 4. Prepare cell-line-level features
# --------------------------------------------------

cnv.columns = [
    "CNV_" + str(col)
    for col in cnv.columns
]

expression.columns = [
    "EXP_" + str(col)
    for col in expression.columns
]

mutation.columns = [
    "MUT_" + str(col)
    for col in mutation.columns
]

cell_features = cnv.join(
    expression,
    how="inner"
)

cell_features = cell_features.join(
    mutation,
    how="inner"
)

print("Cell-line features:", cell_features.shape)


# --------------------------------------------------
# 5. Convert response matrix to drug-cell pairs
# --------------------------------------------------

response_pairs = (
    response
    .rename_axis("drug")
    .reset_index()
    .melt(
        id_vars="drug",
        var_name="cell",
        value_name="drug_response"
    )
)

# Remove pairs without an observed response
response_pairs = response_pairs.dropna(
    subset=["drug_response"]
)

response_pairs["drug"] = (
    response_pairs["drug"].astype(str).str.strip()
)

response_pairs["cell"] = (
    response_pairs["cell"].astype(str).str.strip()
)

print("Response pairs:", len(response_pairs))


# --------------------------------------------------
# 6. Match drug and cell-line features
# --------------------------------------------------

dataset = response_pairs.merge(
    drug_features,
    left_on="drug",
    right_index=True,
    how="inner"
)

dataset = dataset.merge(
    cell_features,
    left_on="cell",
    right_index=True,
    how="inner"
)

print("Rows after matching:", len(dataset))


# --------------------------------------------------
# 7. Check missing values
# --------------------------------------------------

feature_columns = [
    col for col in dataset.columns
    if col not in ["drug", "cell", "drug_response"]
]

missing_count = dataset[
    feature_columns + ["drug_response"]
].isna().sum().sum()

print("Missing feature/response values:", missing_count)

# Do not invent or impute missing biological features.
dataset = dataset.dropna(
    subset=feature_columns + ["drug_response"]
)

print("Rows after removing incomplete pairs:", len(dataset))


# --------------------------------------------------
# 8. Prepare PathDSP input format
# --------------------------------------------------

dataset = dataset[
    ["drug", "cell"] +
    feature_columns +
    ["drug_response"]
]

dataset = dataset.set_index(
    ["drug", "cell"]
)

# Save tab-separated file
OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

dataset.to_csv(
    OUTPUT_FILE,
    sep="\t"
)


# --------------------------------------------------
# 9. Final report
# --------------------------------------------------

print("\n===================================")
print("PathDSP GDSC dataset preparation")
print("===================================")

print("Final dataset shape:", dataset.shape)
print("Number of drugs:", dataset.index.get_level_values(0).nunique())
print("Number of cell lines:", dataset.index.get_level_values(1).nunique())
print("Number of features:", len(feature_columns))

print("\nSaved successfully:")
print(OUTPUT_FILE.resolve())

print("\nFirst five rows:")
print(dataset.head())
