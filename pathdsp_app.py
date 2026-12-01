
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import shap

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

# Compressed GDSC dataset
DATA_FILE = (
    BASE_DIR
    / "data"
    / "processed_data"
    / "GDSC"
    / "PathDSP_GDSC_input.txt.gz"
)

MODEL_FILE = (
    BASE_DIR
    / "outputs"
    / "pathdsp_gdsc.FNN.cv_10best_model.pt"
)

PREDICTION_FILE = (
    BASE_DIR
    / "outputs"
    / "pathdsp_gdsc.FNN.cv_10.Prediction.txt"
)

MODEL_FOLDER = (
    BASE_DIR
    / "original_pathdsp"
    / "PathDSP-working"
    / "PathDSP"
)

sys.path.insert(0, str(MODEL_FOLDER))

import myModel


# ==================================================
# 2. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="PathDSP - Drug Sensitivity Prediction",
    page_icon="🧬",
    layout="wide"
)


# ==================================================
# 3. LOGIN / AUTHENTICATION
# ==================================================

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if not st.session_state.logged_in:

    st.markdown(
        """
        <style>
        .login-title {
            text-align: center;
            font-size: 2.2rem;
            font-weight: 700;
            margin-top: 2rem;
        }

        .login-subtitle {
            text-align: center;
            color: #8b949e;
            margin-bottom: 2rem;
        }
        </style>
        """,
        unsafe_allow_html=True
    )

    left, center, right = st.columns([1, 1.2, 1])

    with center:

        st.markdown(
            '<div class="login-title">🧬 PathDSP</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="login-subtitle">'
            'Drug Sensitivity Prediction System'
            '</div>',
            unsafe_allow_html=True
        )

        with st.form("login_form"):

            username = st.text_input("Username")

            password = st.text_input(
                "Password",
                type="password"
            )

            submitted = st.form_submit_button(
                "Login",
                type="primary",
                use_container_width=True
            )

        if submitted:

            if username == "admin" and password == "pathdsp123":

                st.session_state.logged_in = True
                st.rerun()

            else:

                st.error("Invalid username or password.")

    st.stop()


with st.sidebar:

    st.success("Logged in")

    if st.button("Logout", use_container_width=True):

        st.session_state.logged_in = False
        st.rerun()


# ==================================================
# 4. LOAD DATASET
# ==================================================

@st.cache_data
def load_dataset():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Compressed dataset not found: {DATA_FILE}"
        )

    try:

        data = pd.read_csv(
            DATA_FILE,
            sep="\t",
            index_col=[0, 1],
            compression="gzip"
        )

        if "drug_response" not in data.columns:
            raise ValueError(
                "drug_response column not found."
            )

        if data.empty:
            raise ValueError(
                "The dataset is empty."
            )

        return data

    except Exception as e:

        raise RuntimeError(
            f"Error loading dataset: {e}"
        )


# ==================================================
# 5. LOAD MODEL
# ==================================================

@st.cache_resource
def load_model(number_of_features):

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_FILE}"
        )

    model = myModel.FNN(number_of_features)

    state = torch.load(
        MODEL_FILE,
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state)
    model.eval()

    return model


# ==================================================
# 6. LOAD CROSS-VALIDATION RESULTS
# ==================================================

@st.cache_data
def load_cv_results():

    if not PREDICTION_FILE.exists():
        raise FileNotFoundError(
            f"Prediction file not found: {PREDICTION_FILE}"
        )

    return pd.read_csv(
        PREDICTION_FILE,
        sep="\t"
    )


# ==================================================
# 7. SHAP VALUE CALCULATION
# ==================================================

def calculate_shap_values(model, background, samples):

    explainer = shap.DeepExplainer(
        model,
        background
    )

    shap_values = explainer.shap_values(samples)

    if isinstance(shap_values, list):
        shap_values = shap_values[0]

    shap_values = np.asarray(shap_values)

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 0]

    if shap_values.ndim == 1:
        shap_values = shap_values.reshape(1, -1)

    return shap_values


# ==================================================
# 8. APPLICATION HEADER
# ==================================================

st.title("🧬 PathDSP")

st.subheader(
    "Explainable Drug Sensitivity Prediction"
)

st.write(
    """
    PathDSP is a drug sensitivity prediction application
    using chemical fingerprints, drug-target pathways
    and cancer cell-line molecular features.

    The application uses a trained feed-forward neural
    network and SHAP DeepExplainer for model explanations.
    """
)

st.divider()


# ==================================================
# 9. MAIN APPLICATION
# ==================================================

try:

    data = load_dataset()

    if "drug_response" not in data.columns:
        raise ValueError(
            "drug_response column not found."
        )

    feature_columns = [
        column for column in data.columns
        if column != "drug_response"
    ]

    X = data[feature_columns]

    model = load_model(len(feature_columns))
    cv = load_cv_results()

    st.success(
        "Original PathDSP model loaded successfully!"
    )


    # ==================================================
    # 10. DATASET OVERVIEW
    # ==================================================

    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Drug-Cell Combinations",
        f"{len(data):,}"
    )

    col2.metric(
        "Input Features",
        f"{len(feature_columns):,}"
    )

    col3.metric(
        "Cross-Validation Folds",
        "10"
    )

    st.divider()


    # ==================================================
    # 11. DRUG SENSITIVITY PREDICTION
    # ==================================================

    st.header("Drug Sensitivity Prediction")

    drugs = sorted(
        data.index.get_level_values("drug").unique()
    )

    selected_drug = st.selectbox(
        "Select Drug",
        drugs
    )

    available_cells = data.xs(
        selected_drug,
        level="drug"
    ).index.tolist()

    selected_cell = st.selectbox(
        "Select Cancer Cell Line",
        sorted(available_cells)
    )

    if st.button(
        "Predict and Explain",
        type="primary"
    ):

        selected_row = data.loc[
            (selected_drug, selected_cell)
        ]

        if isinstance(selected_row, pd.DataFrame):
            selected_row = selected_row.iloc[0]

        features = selected_row[
            feature_columns
        ].to_numpy(dtype=np.float32)

        input_tensor = torch.tensor(
            features,
            dtype=torch.float32
        ).reshape(1, -1)

        with torch.no_grad():

            prediction = model(
                input_tensor
            ).item()

        actual = float(
            selected_row["drug_response"]
        )

        st.session_state["prediction"] = prediction
        st.session_state["actual"] = actual
        st.session_state["drug"] = selected_drug
        st.session_state["cell"] = selected_cell

        st.subheader("Prediction Results")

        result1, result2 = st.columns(2)

        result1.metric(
            "Predicted Drug Response",
            f"{prediction:.4f}"
        )

        result2.metric(
            "Actual Drug Response",
            f"{actual:.4f}"
        )

        st.write("**Selected Drug:**", selected_drug)
        st.write("**Cancer Cell Line:**", selected_cell)

        with st.spinner(
            "Calculating individual SHAP explanations..."
        ):

            background = torch.tensor(
                X.iloc[:10].to_numpy(dtype=np.float32)
            )

            shap_values = calculate_shap_values(
                model,
                background,
                input_tensor
            )

        shap_df = pd.DataFrame({

            "Feature": feature_columns,
            "SHAP Value": shap_values[0],
            "Importance": np.abs(shap_values[0])

        })

        shap_df = shap_df.sort_values(
            "Importance",
            ascending=False
        )

        st.session_state["shap_df"] = shap_df

        st.success(
            "Individual SHAP explanation generated!"
        )


    # ==================================================
    # 12. INDIVIDUAL SHAP RESULTS
    # ==================================================

    if "shap_df" in st.session_state:

        st.divider()

        st.header("Individual SHAP Explainability")

        shap_df = st.session_state["shap_df"]

        st.subheader("Top 15 Important Features")

        top_features = shap_df.head(15)

        st.bar_chart(
            top_features.set_index("Feature")[
                ["SHAP Value"]
            ],
            horizontal=True
        )

        st.subheader("Feature Contribution Details")

        st.dataframe(
            top_features,
            use_container_width=True
        )

        st.download_button(
            "Download Individual SHAP Results",
            data=shap_df.to_csv(index=False),
            file_name="individual_shap_results.csv",
            mime="text/csv"
        )

        st.caption(
            """
            Positive SHAP values increase the model output
            relative to the background reference, while
            negative SHAP values decrease it. These are
            model contributions, not proof of causation.
            """
        )


    st.divider()


    # ==================================================
    # 13. GLOBAL SHAP FEATURE IMPORTANCE
    # ==================================================

    st.header("Global SHAP Feature Importance")

    st.write(
        """
        Global SHAP analysis estimates the average absolute
        contribution of features across multiple selected
        drug-cell-line samples.
        """
    )

    if st.button("Generate Global SHAP Analysis"):

        with st.spinner(
            "Calculating global SHAP importance. Please wait..."
        ):

            sample_data = X.sample(
                n=min(50, len(X)),
                random_state=42
            )

            background = torch.tensor(
                X.iloc[:10].to_numpy(dtype=np.float32)
            )

            sample_tensor = torch.tensor(
                sample_data.to_numpy(dtype=np.float32)
            )

            global_shap_values = []

            for start in range(
                0,
                len(sample_tensor),
                10
            ):

                batch = sample_tensor[
                    start:start + 10
                ]

                batch_values = calculate_shap_values(
                    model,
                    background,
                    batch
                )

                global_shap_values.append(
                    batch_values
                )

            combined_shap = np.concatenate(
                global_shap_values,
                axis=0
            )

            importance = np.mean(
                np.abs(combined_shap),
                axis=0
            )

            global_df = pd.DataFrame({

                "Feature": feature_columns,
                "Mean Absolute SHAP": importance

            })

            global_df = global_df.sort_values(
                "Mean Absolute SHAP",
                ascending=False
            )

            st.session_state["global_shap_df"] = global_df

        st.success(
            "Global SHAP analysis completed successfully!"
        )


    # ==================================================
    # 14. DISPLAY GLOBAL SHAP RESULTS
    # ==================================================

    if "global_shap_df" in st.session_state:

        global_df = st.session_state["global_shap_df"]

        st.subheader(
            "Top 20 Globally Important Features"
        )

        top_global = global_df.head(20)

        st.bar_chart(
            top_global.set_index("Feature")[
                ["Mean Absolute SHAP"]
            ],
            horizontal=True
        )

        st.subheader("Global Feature Importance Table")

        st.dataframe(
            top_global,
            use_container_width=True
        )

        st.download_button(
            "Download Global SHAP Results",
            data=global_df.to_csv(index=False),
            file_name="global_shap_importance.csv",
            mime="text/csv"
        )

        st.caption(
            """
            Global importance is the mean absolute SHAP value
            across the sampled combinations. It describes
            model behavior on this sample, not biological causation.
            """
        )


    st.divider()


    # ==================================================
    # 15. MODEL PERFORMANCE
    # ==================================================

    st.header("Model Performance")

    if cv.shape[1] < 4:

        st.warning(
            "Unexpected prediction file format."
        )

    else:

        y_true = cv.iloc[:, 2].to_numpy(dtype=float)

        y_pred = cv.iloc[:, 3].to_numpy(dtype=float)

        mae = mean_absolute_error(
            y_true,
            y_pred
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_true,
                y_pred
            )
        )

        r2 = r2_score(
            y_true,
            y_pred
        )

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric("MAE", f"{mae:.4f}")
        metric2.metric("RMSE", f"{rmse:.4f}")
        metric3.metric("R² Score", f"{r2:.4f}")

        st.caption(
            """
            Metrics are calculated from the combined
            10-fold cross-validation prediction file.
            """
        )


    st.divider()


    # ==================================================
    # 16. DATASET PREVIEW
    # ==================================================

    with st.expander("View Dataset Sample"):

        st.dataframe(
            data.head(10),
            use_container_width=True
        )

    st.success(
        "PathDSP application is ready!"
    )


# ==================================================
# 17. ERROR HANDLING
# ==================================================

except Exception as error:

    st.error(
        "An error occurred while running the application."
    )

    st.exception(error)
