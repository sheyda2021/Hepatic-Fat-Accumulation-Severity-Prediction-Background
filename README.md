# 🩺 Hepatic Fat Accumulation Severity Prediction

> A machine learning pipeline for predicting hepatic fat accumulation severity using routine clinical measurements, feature engineering, imbalance handling, ensemble learning, and threshold optimization.

---

## 📌 Overview

Non-alcoholic Fatty Liver Disease (NAFLD) is one of the fastest-growing metabolic disorders worldwide. Early detection of hepatic fat accumulation is essential because the condition is often reversible in its early stages but may progress to fibrosis, cirrhosis, and liver failure if left untreated.

This project presents a complete machine learning pipeline for predicting **hepatic fat accumulation severity** from routine clinical measurements, bioimpedance body composition, and laboratory biomarkers.

The solution is specifically designed for **small, highly imbalanced tabular datasets**, with a primary focus on maximizing the **Macro F1 Score**.

---

#  Problem

This is a **multiclass classification** task with three severity levels.

| Class | Description      |
| ----- | ---------------- |
| **0** | None             |
| **1** | Mild to Moderate |
| **2** | Severe           |

The **Severe** class represents only about **8%** of the dataset, making class imbalance one of the main challenges.

---

#  Dataset

The original dataset was provided as part of a machine learning competition and **cannot be redistributed**.

Dataset characteristics:

| Property         | Value     |
| ---------------- | --------- |
| Training Samples | 255       |
| Test Samples     | 64        |
| Features         | 38        |
| Missing Values   | None      |
| Target           | HFA_Level |

### Feature Categories

*  Demographic information
*  Comorbidities
*  Bioimpedance body composition
*  Laboratory biomarkers

---

#  Machine Learning Pipeline

```text
Raw Data
    │
    ▼
Feature Engineering
    │
    ▼
Synthetic Oversampling (SMOTE)
    │
    ▼
Feature Scaling
    │
    ▼
Multiple Machine Learning Models
    │
    ▼
Weighted Soft-Voting Ensemble
    │
    ▼
Threshold Optimization
    │
    ▼
Final Predictions
```

---

#  Feature Engineering

More than **30 domain-inspired features** were created to capture hidden metabolic relationships.

### Liver Function

* Liver Stress Index
* ALT / AST Ratio
* ALP / ALT Ratio
* ALT × ALP Interaction

### Lipid Metabolism

* TG / HDL Ratio
* LDL / HDL Ratio
* Non-HDL Cholesterol

### Obesity Indicators

* BMI²
* BMI × Age
* Fat × BMI
* Glucose × BMI

### Visceral Fat Indicators

* Visceral Fat Area / BMI
* Internal Fat Rating × Area
* Obesity × Visceral Fat

### Metabolic Risk

* Liver Risk Score
* Metabolic Score
* Inflammation × ALT
* ALT × Glucose

### Log Transformations

Applied to several skewed biomarkers, including:

* ALT
* AST
* ALP
* Triglycerides
* Blood Glucose
* Internal Fat Area

---

#  Handling Class Imbalance

Since the Severe class is underrepresented, a custom **SMOTE-like oversampling algorithm** based on nearest-neighbor interpolation is used to generate synthetic minority samples before model training.

---

#  Models

The final prediction is produced using a **weighted soft-voting ensemble**.

Models included:

* Gradient Boosting (3 variants)
* Random Forest (2 variants)
* Extra Trees (2 variants)
* Logistic Regression
* Support Vector Machine (SVM)

Each model contributes to the final prediction according to its cross-validation Macro F1 score.

---

#  Threshold Optimization

Instead of relying solely on the default **argmax** prediction rule, class-specific probability thresholds are optimized to improve Macro F1, particularly for the minority **Severe** class.

---

#  Evaluation Metric

The competition metric is **Macro F1 Score**, defined as:

```text
Macro F1 = (F1₀ + F1₁ + F1₂) / 3
```

Unlike Accuracy, Macro F1 assigns equal importance to every class, making it particularly suitable for imbalanced medical datasets.

---

#  Project Structure

.
├── model_training.py
├── requirements.txt
└── README.md
```

---

#  Dependencies

* Python 3.x
* pandas
* numpy
* scikit-learn

---

#  Highlights

*  Extensive domain-driven feature engineering
*  Custom SMOTE implementation
*  Weighted soft-voting ensemble
*  Probability threshold optimization
*  Stratified cross-validation
*  Designed for highly imbalanced medical tabular data

---

#  Competition Context

This solution was developed for a machine learning competition focused on predicting hepatic fat accumulation severity.

To comply with the competition rules, the original dataset is **not included** in this repository.

---

#  Future Improvements

Potential future enhancements include:

* LightGBM
* XGBoost
* CatBoost
* Optuna hyperparameter optimization
* SHAP explainability
* Stacking ensemble
* Nested cross-validation

---

# ⚠️ Disclaimer

This repository is intended for **research and educational purposes only**.

It is **not** a medical diagnostic system and should not be used for clinical decision-making without proper medical validation.
