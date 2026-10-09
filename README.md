# Wind Power Prediction Using Quadratic Regression

A machine learning project implementing **quadratic regression from scratch using NumPy** to model historical wind power data in India.

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib

## Project Overview

The objective is to train a quadratic regression model on historical wind power observations and evaluate its performance on later years.

The dataset is divided chronologically into training and testing sets.

| Dataset | Years | Observations |
|---|---|---:|
| Training | 1989–2016 | 28 |
| Testing | 2017–2024 | 8 |

The input year is shifted by 2000 to keep input values smaller while preserving the spacing between years.

## Model Implementation

### 1. Hypothesis Function

The model uses quadratic regression to capture a nonlinear relationship between year and wind power.

It has three trainable parameters:

- **w1:** Intercept or baseline prediction.
- **w2:** Coefficient of the linear term.
- **w3:** Coefficient of the quadratic term.

The quadratic term allows the model to represent a curved relationship rather than restricting it to a straight line.

### 2. Cost Function

The model uses half the Mean Squared Error (MSE) as its cost function.

The cost measures the average squared difference between predicted and actual wind power values. The training process aims to minimize this cost.

### 3. Gradient Descent

Gradient descent is used to optimize the model parameters.

During each iteration, the model:

1. Generates predictions using the current parameters.
2. Calculates the difference between predicted and actual values.
3. Computes the gradients for all three parameters.
4. Updates the parameters using the learning rate.
5. Repeats the process to reduce the cost.

The learning rate controls the size of each update and influences the convergence of training.

All gradient calculations and parameter updates are implemented using NumPy.

## Training Configuration

| Parameter | Value |
|---|---|
| Model | Quadratic regression |
| Initial weights | Zero |
| Training iterations | 1,000 |
| Training observations | 28 |
| Testing observations | 8 |
| Optimization algorithm | Gradient descent |
| Loss function | Half Mean Squared Error |

## Evaluation Metrics

### R² Score

The coefficient of determination measures how well the model explains variation in the observed values compared with a baseline that predicts the mean.

- **R² = 1:** Perfect predictions.
- **R² = 0:** Equivalent to the mean-baseline prediction.
- **R² less than 0:** Worse than the mean-baseline prediction.

R² is not prediction accuracy expressed as a percentage.

### Adjusted R²

Adjusted R² accounts for the number of predictors used by the model. It helps evaluate model fit while considering model complexity.

The two predictors used are the shifted year and its square.

## Experimental Results

| Metric | Training | Testing |
|---|---:|---:|
| R² | 0.7778 | 0.7239 |
| Adjusted R² | 0.7600 | 0.6134 |

These results are from a recorded experiment and should be recalculated using predictions generated after the final weight update.

The testing dataset contains only eight observations, so individual prediction errors can noticeably affect the evaluation scores.

## Visualizations

The following visualizations can help analyze model behavior:

- **Learning curve:** Shows how the cost changes across training iterations.
- **Actual vs. predicted values:** Compares model predictions with observed wind power.
- **Training and testing comparison:** Illustrates model fit on historical observations and performance on later years.

## Key Learnings

- Implementing quadratic regression from scratch.
- Understanding polynomial features.
- Deriving and implementing gradients.
- Optimizing parameters using gradient descent.
- Calculating the cost function using NumPy.
- Splitting data chronologically into training and testing sets.
- Evaluating regression models using R² and adjusted R².
- Understanding the difference between fitting training data and generalizing to unseen observations.
- Experimenting with learning rates and observing their effects on convergence.

## Limitations

- The dataset contains a limited number of annual observations.
- The testing set contains only eight observations.
- A quadratic model may not capture changes in long-term growth patterns.
- Year is the only original input feature, so other factors affecting wind power are not represented.
- Model performance depends on the training configuration.
- Historical trends alone do not guarantee reliable future forecasts.

## Future Improvements

- Add Root Mean Squared Error (RMSE) and Mean Absolute Error (MAE).
- Plot the learning curve and inspect convergence.
- Experiment with different learning rates and iteration counts.
- Investigate feature scaling to improve gradient descent.
- Compare the implementation with a trusted machine learning library.
- Explore additional relevant input features.
- Evaluate the model on more observations when suitable data becomes available.

## How to Run

### 1. Clone the Repository

```bash
git clone https://github.com/tanmaykukreja/wind-power-regression.git
cd wind-power-regression
```

### 2. Install Dependencies

```bash
pip install numpy pandas matplotlib
```

### 3. Run the Project

```bash
python wind_power_regression.py
```

## Project Status

**Status:** Initial quadratic regression implementation completed; experimentation and evaluation are ongoing.

This project is part of my journey toward understanding machine learning by implementing algorithms from scratch and learning through experimentation.

---

*Built with Python and NumPy as a hands-on introduction to machine learning fundamentals.*
