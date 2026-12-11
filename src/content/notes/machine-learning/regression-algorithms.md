---
title: "The landscape of regression algorithms"
topic: Machine Learning
order: 2
---

Perfect — let’s go **deep and structured**, the way a **senior DS / ML interviewer or architect** would expect.

Below is the **complete landscape of regression algorithms** you should know **as a seasoned professional**, excluding deep learning.
I’ll organize this in **conceptual tiers**, not just a flat list, so you understand **when & why** each exists.

---

# 🔹 1. Classical Linear Regression Family (Core Foundation)

These are **non-negotiable**. You should know them inside out.

---

## 1.1 Ordinary Least Squares (OLS)

**Baseline for everything.**

* Assumptions:

  * Linearity
  * Independence
  * Homoscedasticity
  * Normality of errors
* Closed-form solution
* Interpretable coefficients

**You must know:**

* Normal equation
* When OLS breaks
* Multicollinearity impact
* Confidence intervals & hypothesis testing

---

## 1.2 Regularized Linear Models

### Ridge Regression (L2)

* Shrinks coefficients
* Handles multicollinearity
* Does NOT do feature selection

### Lasso Regression (L1)

* Sparse solutions
* Feature selection
* Instability with correlated features

### ElasticNet

* Combines L1 + L2
* Industry default for linear models

**Key concepts**

* Regularization path
* Bias–variance tradeoff
* Choosing alpha / lambda

---

## 1.3 Polynomial Regression

* Non-linear relationships via feature expansion
* Risk of overfitting
* Often replaced by tree-based models

---

## 1.4 Generalized Linear Models (GLMs)

Extremely important but often overlooked.

* Poisson Regression (counts)
* Gamma Regression (positive continuous)
* Tweedie Regression
* Inverse Gaussian

**Used heavily in:**

* Insurance
* Finance
* Healthcare

---

# 🔹 2. Robust Regression (Real-World Critical)

Used when data is **dirty, noisy, or has outliers**.

---

## 2.1 Robust Estimators

* Huber Regression
* RANSAC
* Theil–Sen Estimator

**Key idea:**
Reduce sensitivity to outliers without removing them.

---

## 2.2 Quantile Regression

* Predicts conditional quantiles (median, p90, etc.)
* Useful for:

  * Risk estimation
  * SLA modeling
  * Forecast intervals

---

# 🔹 3. Tree-Based Regression Models

These dominate **real-world ML applications**.

---

## 3.1 Decision Tree Regression

* CART
* Non-linear relationships
* High variance

---

## 3.2 Bagging-Based Methods

### Random Forest Regression

* Feature randomness
* Reduced variance
* Robust baseline

---

## 3.3 Boosting-Based Methods

### Gradient Boosting Regression

* Sequential learning
* Residual fitting

### XGBoost

* Regularized boosting
* Handles missing values well

### LightGBM

* Histogram-based
* Very fast for large data

### CatBoost

* Best for categorical data
* Minimal preprocessing

**You must understand:**

* Bias vs variance behavior
* Tree depth vs learning rate
* Early stopping
* Feature importance pitfalls

---

# 🔹 4. Kernel-Based Regression

---

## 4.1 Support Vector Regression (SVR)

* Kernel trick (RBF, polynomial)
* Good for small–medium datasets
* Sensitive to scaling

---

## 4.2 Kernel Ridge Regression

* Ridge + kernel trick
* Strong theoretical grounding

---

# 🔹 5. Instance-Based / Memory-Based Regression

---

## 5.1 K-Nearest Neighbors Regression

* Simple, intuitive
* Sensitive to noise & scaling
* Expensive inference

---

## 5.2 Locally Weighted Regression (LOWESS / LOESS)

* Local fitting
* Non-parametric

---

# 🔹 6. Probabilistic & Bayesian Regression

---

## 6.1 Bayesian Linear Regression

* Priors over parameters
* Uncertainty estimation

---

## 6.2 Gaussian Process Regression (GPR)

* Probabilistic non-parametric model
* Kernel-driven
* Excellent uncertainty estimates
* Computationally expensive

---

## 6.3 Bayesian Additive Regression Trees (BART)

* Bayesian ensemble of trees
* Used in causal inference

---

# 🔹 7. Time Series Regression (Non-DL)

---

## 7.1 Classical Models

* AR
* MA
* ARMA
* ARIMA
* SARIMA

---

## 7.2 Regression with Time Features

* Lag features
* Rolling statistics
* Calendar features

---

## 7.3 State Space Models

* Kalman Filter
* Structural Time Series

---

# 🔹 8. Specialized Regression Techniques

---

## 8.1 Multivariate Regression

* Predict multiple outputs

---

## 8.2 Partial Least Squares (PLS)

* High collinearity scenarios

---

## 8.3 Tobit Regression

* Censored data

---

## 8.4 Hurdle & Zero-Inflated Models

* Count data with many zeros

---

# 🔹 9. Ensemble & Meta-Models

---

## 9.1 Stacking / Blending

* Meta-learners
* Cross-validated stacking

---

## 9.2 Weighted Ensembles

* Linear or optimized weighting

---

# 🔹 10. Evaluation & Diagnostics (Critical)

---

## 10.1 Metrics

* MAE, MSE, RMSE
* R² / Adjusted R²
* MAPE / SMAPE
* Pinball loss (quantile)

---

## 10.2 Diagnostics

* Residual analysis
* Heteroscedasticity
* Influence points (Cook’s distance)
* Learning curves

---

# 🔹 11. Practical Industry Knowledge

You should be able to answer:

* When to choose linear vs tree vs boosting
* How to handle skewed targets
* How to detect data leakage
* When models fail silently
* How to monitor regression drift

---

# 🔹 12. Minimal “Must-Master” List (If Time Is Limited)

If I had to compress:

✅ Linear / Ridge / Lasso
✅ Tree-based models
✅ Gradient Boosting (XGB / LGBM / CatBoost)
✅ Quantile Regression
✅ Time-series regression
✅ Model evaluation & diagnostics

---

# 🔹 Final Perspective

> “A strong regression expert isn’t someone who knows many algorithms —
> but someone who knows **why a simple model works better than a complex one**.”

---

If you want next, I can:

* Build a **learning path by difficulty**
* Map **each regression type to real business problems**
* Give **interview-level questions**
* Show **what NOT to focus on**

Just tell me 👍
