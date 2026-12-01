
import streamlit as st
import pandas as pd
import joblib
import shap
import numpy as np
import matplotlib.pyplot as plt

from scipy import sparse
from pathlib import Path

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="DrugSense | Drug Sensitivity",
    page_icon="🧬",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background-color: #f4f7fb;
}

.main-title {
    font-size: 36px;
    font-weight: 800;
    color: #17365d;
}

.subtitle {
    color: #64748b;
    font-size: 16px;
}

.section-title {
    color: #17365d;
    font-size: 23px;
    font-weight: 700;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #e2e8f0;
}

.stButton button {
    background-color: #1769aa;
    color: white;
    border-radius: 8px;
    height: 45px;
    font-weight: bold;
}

.stButton button:hover {
    background-color: #124e80;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data():
    return pd.read_csv("data/cleaned_gdsc2.csv")

@st.cache_resource
def load_model():
    return joblib.load("models/drug_sensitivity_model.pkl")

df = load_data()
model = load_model()

# ---------------- HEADER ----------------

st.markdown(
    '<div class="main-title">🧬 DrugSense</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Explainable Drug Sensitivity Prediction '
    'Using Machine Learning</div>',
    unsafe_allow_html=True
)

st.write("")
st.divider()

# ---------------- SIDEBAR ----------------

st.sidebar.title("🧬 DrugSense")

st.sidebar.write("Project Dashboard")

st.sidebar.info(
    "An educational machine-learning prototype "
    "using GDSC2 drug-response data."
)

st.sidebar.subheader("Technology")
st.sidebar.write(
    "• Python\n"
    "• Pandas\n"
    "• Scikit-learn\n"
    "• Random Forest\n"
    "• SHAP\n"
    "• Streamlit"
)

# ---------------- DATASET OVERVIEW ----------------

st.markdown(
    '<div class="section-title">Dataset Overview</div>',
    unsafe_allow_html=True
)

c1, c2, c3 = st.columns(3)

c1.metric("Total Records", f"{len(df):,}")
c2.metric(
    "Cancer Cell Lines",
    f"{df['CELL_LINE_NAME'].nunique():,}"
)
c3.metric("Available Drugs", f"{df['DRUG_NAME'].nunique():,}")

st.divider()

# ---------------- INPUT SECTION ----------------

st.markdown(
    '<div class="section-title">Drug Sensitivity Prediction</div>',
    unsafe_allow_html=True
)

st.write("Select a cancer cell line and a drug to generate a prediction.")

col1, col2 = st.columns(2)

with col1:
    cell_lines = sorted(df["CELL_LINE_NAME"].dropna().unique())

    selected_cell = st.selectbox(
        "Cancer Cell Line",
        cell_lines
    )

cell_data = df[df["CELL_LINE_NAME"] == selected_cell]

with col2:
    drugs = sorted(cell_data["DRUG_NAME"].dropna().unique())

    selected_drug = st.selectbox(
        "Drug",
        drugs
    )

matching_data = cell_data[
    cell_data["DRUG_NAME"] == selected_drug
]

cancer_type = matching_data["TCGA_DESC"].mode().iloc[0]
pathway = matching_data["PATHWAY_NAME"].mode().iloc[0]

st.write("")

a, b, c = st.columns(3)

a.metric("Selected Cell Line", selected_cell)
b.metric("Cancer Type", cancer_type)
c.metric("Selected Drug", selected_drug)

st.info(f"Associated Biological Pathway: {pathway}")

# ---------------- PREDICTION ----------------

if st.button("🔍 Predict Drug Sensitivity", use_container_width=True):

    input_data = pd.DataFrame({
        "CELL_LINE_NAME": [selected_cell],
        "TCGA_DESC": [cancer_type],
        "DRUG_NAME": [selected_drug],
        "PATHWAY_NAME": [pathway]
    })

    prediction = model.predict(input_data)[0]

    st.divider()

    st.markdown(
        '<div class="section-title">Prediction Result</div>',
        unsafe_allow_html=True
    )

    st.metric(
        "Predicted LN_IC50",
        f"{prediction:.4f}"
    )

    st.caption(
        "This is a model prediction, not an observed laboratory measurement."
    )

    st.write(
        "LN_IC50 is the natural logarithm of the concentration "
        "required to inhibit cell growth by 50%. Lower values "
        "generally indicate greater drug sensitivity."
    )

    # ---------------- INDIVIDUAL SHAP ----------------

    st.divider()

    st.markdown(
        '<div class="section-title">Individual SHAP Explanation</div>',
        unsafe_allow_html=True
    )

    with st.spinner("Generating individual explanation..."):

        preprocessor = model.named_steps["preprocessor"]
        forest = model.named_steps["regressor"]

        transformed = preprocessor.transform(input_data)

        if sparse.issparse(transformed):
            transformed = transformed.toarray()

        transformed = np.asarray(
            transformed,
            dtype=np.float64
        )

        explainer = shap.TreeExplainer(forest)

        shap_values = explainer.shap_values(
            transformed,
            check_additivity=False
        )

        feature_names = preprocessor.get_feature_names_out()

        base_value = explainer.expected_value

        if np.ndim(base_value) > 0:
            base_value = np.asarray(base_value).flatten()[0]

        explanation = shap.Explanation(
            values=shap_values[0],
            base_values=base_value,
            data=transformed[0],
            feature_names=feature_names
        )

        fig, ax = plt.subplots(figsize=(10, 5))

        shap.plots.waterfall(
            explanation,
            max_display=10,
            show=False
        )

        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.success("Prediction and explanation generated.")

# ---------------- GLOBAL SHAP ----------------

st.divider()

st.markdown(
    '<div class="section-title">Global Model Explainability</div>',
    unsafe_allow_html=True
)

st.write(
    "This visualization displays feature contributions "
    "across the sample used for global SHAP analysis."
)

shap_path = Path("outputs/shap_summary.png")

if shap_path.exists():
    st.image(
        str(shap_path),
        use_container_width=True
    )
else:
    st.warning("Global SHAP image not found.")

# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center>DrugSense | AIML Academic Project | GDSC2 Dataset</center>",
    unsafe_allow_html=True
)

st.caption(
    "For educational and research purposes only. "
    "Not intended for clinical treatment decisions."
)
