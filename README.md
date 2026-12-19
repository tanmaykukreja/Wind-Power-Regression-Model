# Wind Power Prediction Using Quadratic Regression — India

An end-to-end machine learning project that explores India's historical wind power generation using **Quadratic Regression implemented from scratch with NumPy and independently using Scikit-learn**.

The project includes model training, evaluation, comparison, and an interactive Streamlit dashboard for exploring predictions.

<p align="center">
  <a href="https://wind-power-regression-model-tvjnzeumrrb9zmukxhbsqm.streamlit.app/"><strong>🌬️ Live Interactive Dashboard</strong></a>
</p>

## Project Overview

The objective is to model historical wind power generation in India using quadratic regression and evaluate how well the models generalize to unseen years.

Two implementations are developed and compared:

1. **From-Scratch Implementation:** Quadratic regression with manually implemented gradient descent using NumPy.
2. **Scikit-Learn Implementation:** Quadratic regression using `PolynomialFeatures` and `LinearRegression`.

The project also includes an interactive Streamlit application that loads the trained models and allows users to explore predictions for 2026–2035.

## Dataset

The dataset contains annual wind power generation observations for India.

The data is divided chronologically to evaluate performance on later, unseen years.

| Dataset | Years | Observations |
|---|---|---:|
| Training | 1989–2016 | 28 |
| Testing | 2017–2024 | 8 |

The input year is shifted by 2000 to keep the numerical input values smaller while preserving the spacing between years.

**Measurement unit:** Megawatts (MW).

## Model Implementations

### 1. Quadratic Regression From Scratch

The first implementation builds the regression algorithm using NumPy without relying on Scikit-learn's regression estimator.

The hypothesis function is:

\[
h(x)=w_1+w_2x+w_3x^2
\]

Where:

- \(w_1\): Intercept
- \(w_2\): Linear coefficient
- \(w_3\): Quadratic coefficient
- \(x\): Year shifted by 2000

**Optimization approach:**

- Initial weights are set to zero.
- The loss function is half Mean Squared Error.
- Gradients are calculated manually.
- Parameters are updated using gradient descent.
- Training is performed for 1,000 iterations.

### 2. Scikit-Learn Implementation

The second implementation uses Scikit-learn to construct an equivalent quadratic regression model.

The pipeline consists of:

1. `PolynomialFeatures(degree=2)` to generate polynomial features.
2. `LinearRegression` to fit the regression coefficients.

This provides an independent implementation against which the from-scratch model can be evaluated.

## Model Evaluation

Both models are evaluated using:

- Mean Squared Error (MSE)
- R² Score

### Experimental Results

| Metric | From Scratch | Scikit-Learn |
|---|---:|---:|
| Training MSE (MW²) | 4.4234 | 3.5837 |
| Testing MSE (MW²) | 35.7896 | 57.4903 |
| Training R² | 0.9769 | 0.9810 |
| Testing R² | 0.7507 | 0.6158 |

The results show differences in training and testing performance between the two implementations.

The from-scratch model achieved a higher testing R² in this experiment. These results should be interpreted in the context of the small dataset and the optimization configuration.

**Note:** MSE is measured in MW², whereas R² is dimensionless. R² is not prediction accuracy expressed as a percentage.

## Interactive Streamlit Dashboard

The project includes a multi-page Streamlit application.

**Dashboard features:**

- Overview of the project and model performance.
- Comparison of the two regression implementations.
- Interactive predictions for 2026–2035.
- Visualizations of historical and predicted wind power generation.
- Model information and evaluation metrics.

**Launch the application:**

[Wind Power Prediction Dashboard](https://wind-power-regression-model-tvjnzeumrrb9zmukxhbsqm.streamlit.app/)

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-Learn
- Streamlit
- Joblib
- Git and GitHub

## Repository Structure

```text
Wind-Power-Regression-Model/
│
├── app/
│   └── app.py
│
├── models/
│   ├── from_scratch_model.npz
│   └── sklearn_model.pkl
│
├── notebooks/
│   ├── 01_from_scratch_regression.ipynb
│   ├── 02_sklearn_implementation.ipynb
│   └── 03_model_comparison.ipynb
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Running Locally

### 1. Clone the Repository

```bash
git clone https://github.com/tanmaykukreja/Wind-Power-Regression-Model.git
```

### 2. Navigate to the Project

```bash
cd Wind-Power-Regression-Model
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Launch the Dashboard

```bash
python -m streamlit run app/app.py
```

The application will be available at the local URL displayed in your terminal.

## Limitations

- The dataset contains a limited number of annual observations.
- The testing dataset contains only eight observations.
- Year is the primary input feature; other factors affecting wind power generation are not represented.
- A quadratic model may not capture changes in long-term growth patterns.
- Predictions for 2026–2035 are extrapolations beyond the observed dataset, not verified future generation values.
- Model performance depends on the training configuration and available data.

## Key Learnings

- Implementing quadratic regression from scratch.
- Understanding polynomial feature transformation.
- Deriving and implementing gradients manually.
- Optimizing model parameters using gradient descent.
- Working with Scikit-learn regression pipelines.
- Comparing independent implementations of the same algorithm.
- Evaluating regression models using MSE and R².
- Saving and loading trained model artifacts.
- Building an interactive ML application using Streamlit.
- Managing project development using Git and GitHub.
- Deploying a machine learning application.

---

**Author:** Tanmay Kukreja

*Built as a hands-on exploration of machine learning fundamentals, regression, model evaluation, and deployment.*
