
import streamlit as st
import numpy as np
import pandas as pd
import joblib

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Wind Power Analytics | Tanmay Kukreja",
    page_icon="🌬️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# LOADING MODELS
# ============================================================

@st.cache_resource
def load_models():
    scratch = np.load("models/from_scratch_model.npz")
    sklearn_model = joblib.load("models/sklearn_model.pkl")
    return scratch, sklearn_model


scratch_model, sklearn_model = load_models()

# ============================================================
# MAKING MODEL PREDICTIONS
# ============================================================

def predict_scratch(year):
    x = year - 2000

    return (
        scratch_model["w1"]
        + scratch_model["w2"] * x
        + scratch_model["w3"] * x**2
    )


def predict_sklearn(year):
    x = np.array([[year - 2000]])
    return sklearn_model.predict(x)[0]


# ============================================================
# MODEL PARAMETERS
# ============================================================

FROM_SCRATCH = {
    "name": "From-Scratch Regression",
    "intercept": 0.0034853041032455083,
    "linear": 0.8693981553208933,
    "quadratic": 0.11857609157769422,
    "train_r2": 0.9769303416394262,
    "test_r2": 0.750686856886638,
    "train_mse": 4.423393525207987,
    "test_mse": 35.78960708429769
}

SKLEARN = {
    "name": "Scikit-learn Regression",
    "intercept": 0.9509772641151937,
    "linear": 0.9857020335985858,
    "quadratic": 0.10607667045598079,
    "train_r2": 0.9809535050556889,
    "test_r2": 0.6158460656894273,
    "train_mse": 3.5837316402316866,
    "test_mse": 57.49029788158704
}


def predict(model, year):
    x = year - 2000

    return (
        model["intercept"]
        + model["linear"] * x
        + model["quadratic"] * x**2
    )


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>

.stApp {
    background: linear-gradient(135deg, #080F1E 0%, #101B30 100%);
    color: #EAF0FA;
}

[data-testid="stSidebar"] {
    background-color: #0B1425;
    border-right: 1px solid #263957;
}

[data-testid="stSidebar"] > div:first-child {
    padding-top: 2rem;
}

.main-title {
    font-size: 40px;
    font-weight: 800;
    letter-spacing: -1.2px;
    color: #F1F5F9;
    margin-bottom: 5px;
}

.subtitle {
    color: #94A3B8;
    font-size: 15px;
    margin-bottom: 28px;
}

.section-heading {
    font-size: 23px;
    font-weight: 700;
    color: #E2E8F0;
    margin-top: 20px;
    margin-bottom: 15px;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #17263D, #111D30);
    border: 1px solid #2B405F;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 4px 15px rgba(0,0,0,0.15);
}

div[data-testid="stMetricLabel"] {
    color: #A7B8D0;
}

div[data-testid="stMetricValue"] {
    color: #60A5FA;
    font-weight: 700;
}

hr {
    border-color: #263957;
}

.stButton > button {
    border-radius: 9px;
}

</style>
""", unsafe_allow_html=True)


# ============================================================
# REUSABLE PAGE HEADER
# ============================================================

def page_header(title, subtitle):
    st.markdown(
        f'<div class="main-title">{title}</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="subtitle">{subtitle}</div>',
        unsafe_allow_html=True
    )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        "<h2 style='color:#60A5FA; margin-bottom:0;'>WIND ANALYTICS</h2>",
        unsafe_allow_html=True
    )

    st.caption("INDIA | MACHINE LEARNING")

    st.markdown("---")

    st.markdown(
        "<h3 style='color:#F1F5F9;'>TANMAY KUKREJA</h3>",
        unsafe_allow_html=True
    )

    st.caption("AI & ML ENGINEERING")

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Predictions",
            "Model Comparison",
            "About Project"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.caption("MODEL ARCHITECTURE")
    st.write("Quadratic Polynomial Regression")

    st.markdown("---")

    st.markdown(
        """
        <div style='color:#64748B; font-size:12px;'>
        DESIGNED & DEVELOPED BY<br>
        <b style='color:#CBD5E1;'>TANMAY KUKREJA</b>
        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# PAGE 1: OVERVIEW
# ============================================================

if page == "Overview":

    page_header(
        "Wind Power Prediction",
        "INDIA  /  QUADRATIC REGRESSION  /  MACHINE LEARNING"
    )

    st.markdown(
        '<div class="section-heading">Project Overview</div>',
        unsafe_allow_html=True
    )

    st.write(
        "An exploration of quadratic regression for modelling "
        "wind power generation in India. This project implements "
        "two approaches: a manually developed gradient descent "
        "algorithm and a Scikit-learn regression pipeline."
    )

    st.divider()

    st.markdown(
        '<div class="section-heading">Model Performance</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Scratch Test R²", f"{FROM_SCRATCH['test_r2']:.4f}")
    c2.metric("Sklearn Test R²", f"{SKLEARN['test_r2']:.4f}")

    c3.metric("Scratch Test MSE", f"{FROM_SCRATCH['test_mse']:.3f} MW²")
    c4.metric("Sklearn Test MSE", f"{SKLEARN['test_mse']:.3f} MW²")

    st.divider()

    st.markdown(
        '<div class="section-heading">Two Implementations</div>',
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### From-Scratch Model")

        st.write(
            "Built using NumPy with manually implemented "
            "gradient descent and a quadratic hypothesis."
        )

        st.code("h(x) = w1 + w2*x + w3*x²", language="text")

    with c2:
        st.markdown("### Scikit-learn Model")

        st.write(
            "Built using PolynomialFeatures and "
            "LinearRegression in a Scikit-learn pipeline."
        )

        st.code(
            "PolynomialFeatures(degree=2)\nLinearRegression()",
            language="python"
        )

    st.divider()

    st.caption(
        "Developed by Tanmay Kukreja | Wind Power Prediction Project"
    )


# ============================================================
# PAGE 2: PREDICTIONS
# ============================================================

elif page == "Predictions":

    page_header(
        "Future Predictions",
        "EXPLORE WIND POWER MODEL ESTIMATES FOR 2026–2035"
    )

    st.markdown(
        '<div class="section-heading">Select Prediction Year</div>',
        unsafe_allow_html=True
    )

    year = st.slider(
        "Prediction Year",
        min_value=2026,
        max_value=2035,
        value=2026,
        step=1
    )

    scratch_prediction = predict(FROM_SCRATCH, year)
    sklearn_prediction = predict(SKLEARN, year)

    st.divider()

    st.markdown(f"### Predictions for {year}")

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("#### From-Scratch Model")

        st.metric(
            "Predicted Wind Power",
            f"{scratch_prediction:,.4f} MW"
        )

    with c2:
        st.markdown("#### Scikit-learn Model")

        st.metric(
            "Predicted Wind Power",
            f"{sklearn_prediction:,.4f} MW"
        )

    st.divider()

    st.markdown("### Prediction Trends")

    years = np.arange(2026, 2036)

    prediction_df = pd.DataFrame({
        "Year": years,
        "From-Scratch Model": [
            predict(FROM_SCRATCH, int(y)) for y in years
        ],
        "Scikit-learn Model": [
            predict(SKLEARN, int(y)) for y in years
        ]
    }).set_index("Year")

    st.line_chart(
        prediction_df,
        use_container_width=True,
        y_label="Wind Power Generation (MW)",
        x_label="Year"
    )

    st.warning(
        "These are future extrapolations. Training data ends in 2016, "
        "while 2017–2024 was reserved for testing. Predictions beyond "
        "2024 are estimates, not verified future outcomes."
    )

    st.caption("Both models use x = Year - 2000.")


# ============================================================
# PAGE 3: MODEL COMPARISON
# ============================================================

elif page == "Model Comparison":

    page_header(
        "Model Comparison",
        "EVALUATING TWO QUADRATIC REGRESSION IMPLEMENTATIONS"
    )

    st.markdown(
        '<div class="section-heading">R² Score Comparison</div>',
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)

    with c1:
        st.markdown("### From-Scratch")

        st.metric("Training R²", f"{FROM_SCRATCH['train_r2']:.4f}")
        st.metric("Testing R²", f"{FROM_SCRATCH['test_r2']:.4f}")

    with c2:
        st.markdown("### Scikit-learn")

        st.metric("Training R²", f"{SKLEARN['train_r2']:.4f}")
        st.metric("Testing R²", f"{SKLEARN['test_r2']:.4f}")

    st.divider()

    st.markdown(
        '<div class="section-heading">MSE Comparison</div>',
        unsafe_allow_html=True
    )

    mse_df = pd.DataFrame({
        "From-Scratch": [
            FROM_SCRATCH["train_mse"],
            FROM_SCRATCH["test_mse"]
        ],
        "Scikit-learn": [
            SKLEARN["train_mse"],
            SKLEARN["test_mse"]
        ]
    }, index=["Training MSE", "Testing MSE"])

    st.bar_chart(
        mse_df,
        y_label="Mean Squared Error (MW²)"
    )

    st.caption(
        "MSE is measured in MW² because the prediction errors are squared."
    )

    st.divider()

    st.markdown(
        '<div class="section-heading">Model Coefficients</div>',
        unsafe_allow_html=True
    )

    coefficients_df = pd.DataFrame({
        "Parameter": [
            "Intercept (w1)",
            "Linear Coefficient (w2)",
            "Quadratic Coefficient (w3)"
        ],
        "From-Scratch": [
            FROM_SCRATCH["intercept"],
            FROM_SCRATCH["linear"],
            FROM_SCRATCH["quadratic"]
        ],
        "Scikit-learn": [
            SKLEARN["intercept"],
            SKLEARN["linear"],
            SKLEARN["quadratic"]
        ]
    })

    st.dataframe(
        coefficients_df,
        use_container_width=True,
        hide_index=True
    )

    st.info(
        "Both implementations use the same quadratic hypothesis. "
        "Differences in coefficients and evaluation metrics reflect "
        "their current optimization results and should be interpreted "
        "after checking gradient descent convergence."
    )


# ============================================================
# PAGE 4: ABOUT PROJECT
# ============================================================

elif page == "About Project":

    page_header(
        "About This Project",
        "PROJECT DOCUMENTATION AND IMPLEMENTATION DETAILS"
    )

    st.markdown("### Objective")

    st.write(
        "To implement and evaluate quadratic regression for "
        "wind power generation in India using two different "
        "optimization approaches."
    )

    st.divider()

    st.markdown("### Dataset")

    st.write(
        "Annual wind power generation observations for India."
    )

    st.write("**Measurement unit:** Megawatts (MW)")

    st.write("**Training period:** 1989–2016")
    st.write("**Testing period:** 2017–2024")

    st.divider()

    st.markdown("### Mathematical Model")

    st.latex(r"h(x) = w_1 + w_2x + w_3x^2")

    st.write("The year is transformed using x = Year - 2000.")

    st.divider()

    st.markdown("### Technologies Used")

    technologies = [
        "Python",
        "NumPy",
        "Pandas",
        "Matplotlib",
        "Scikit-learn",
        "Streamlit"
    ]

    cols = st.columns(3)

    for i, technology in enumerate(technologies):
        cols[i % 3].markdown(f"- {technology}")

    st.divider()

    st.markdown("### Project Author")

    st.markdown(
        "<h2 style='color:#60A5FA;'>TANMAY KUKREJA</h2>",
        unsafe_allow_html=True
    )

    st.caption("AI & Data Science | Machine Learning")

    st.markdown(
        "[View GitHub Repository](https://github.com/"
        "tanmaykukreja/Wind-Power-Regression-Model)"
    )

    st.divider()

    st.caption(
        "Wind Power Prediction — India | Developed by Tanmay Kukreja"
    )
