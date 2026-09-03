# Evaluating Overconfidence and Risk Miscalibration in Machine Learning Models for Clinical Outcome Prediction

> **Major Research Project — MSc Data Science and Analytics**
> Toronto Metropolitan University, 2026

## Overview

Machine learning models are increasingly used in healthcare to support clinical decision-making, risk assessment, diagnosis, and patient outcome prediction.

However, **high predictive accuracy does not necessarily mean reliable probability estimates**.

A model may correctly classify patients while being systematically **overconfident or underconfident** in the probabilities it assigns. In healthcare, where predicted probabilities can influence risk stratification and clinical decisions, this distinction is particularly important.

This Major Research Project investigates the relationship between **predictive performance and probability calibration** in machine learning models for clinical outcome prediction.

The study evaluates three supervised learning algorithms across three healthcare prediction tasks and investigates whether post-hoc calibration can improve the reliability of model probabilities.

---

## Research Question

The central question behind this project is:

> **Do machine learning models that achieve strong predictive performance necessarily produce well-calibrated probability estimates?**

The study further investigates:

* Can post-hoc calibration improve probability reliability without modifying the underlying classifier?
* Does calibration behaviour change across different healthcare datasets and machine learning algorithms?

---

## Research Objectives

The project aims to:

1. Evaluate supervised machine learning models for healthcare outcome prediction.
2. Compare predictive performance using conventional classification metrics.
3. Assess probability calibration using calibration-specific metrics.
4. Identify overconfidence and miscalibration across models and datasets.
5. Evaluate **Platt Scaling** and **Isotonic Regression** as post-hoc calibration techniques.
6. Develop a more comprehensive evaluation perspective that considers both **predictive discrimination and probability reliability**.

---

## Datasets

Three publicly available healthcare datasets were used:

| Dataset                                | Prediction Task              |
| -------------------------------------- | ---------------------------- |
| **UCI Heart Disease**                  | Heart disease prediction     |
| **Pima Indians Diabetes**              | Diabetes prediction          |
| **Breast Cancer Wisconsin Diagnostic** | Breast cancer classification |

The study focuses on structured tabular data and binary classification tasks.

---

## Machine Learning Models

Three widely used supervised learning algorithms were evaluated:

* **Logistic Regression**
* **Random Forest**
* **XGBoost (Extreme Gradient Boosting)**

The models were assessed from two perspectives:

**Predictive performance**

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC

**Probability reliability**

* Brier Score
* Expected Calibration Error (ECE)
* Reliability Diagrams

---

## Calibration Analysis

### What is calibration?

A model is well calibrated when its predicted probabilities correspond closely to observed outcomes.

For example, if a model predicts a **0.80 probability of disease** for a group of patients, approximately 80% of those patients should actually experience the outcome.

A model can therefore have excellent classification performance while still producing unreliable probabilities.

This project treats calibration as an important dimension of model quality rather than an afterthought.

### Calibration Techniques

Two post-hoc calibration methods were investigated:

#### Platt Scaling

Uses a sigmoid-based transformation to recalibrate predicted probabilities while leaving the underlying classifier unchanged.

#### Isotonic Regression

Uses a non-parametric monotonic transformation to map the original model probabilities to better calibrated estimates.

---

## Experimental Framework

```text
Healthcare Datasets
        │
        ▼
Data Preprocessing
        │
        ▼
Train / Test Split
        │
        ▼
┌───────────────────────────────┐
│     Machine Learning Models   │
│                               │
│  Logistic Regression          │
│  Random Forest                │
│  XGBoost                      │
└───────────────────────────────┘
        │
        ▼
Predictive Performance
        │
        ├── Accuracy
        ├── Precision
        ├── Recall
        ├── F1-score
        └── ROC-AUC
        │
        ▼
Probability Calibration
        │
        ├── Brier Score
        ├── ECE
        └── Reliability Diagrams
        │
        ▼
Post-hoc Calibration
        │
        ├── Platt Scaling
        └── Isotonic Regression
        │
        ▼
Comparative Analysis
        │
        ▼
Trustworthy Clinical AI
```

---

## Key Findings

### 1. Accuracy and calibration are different

The results demonstrate that **the model with the strongest predictive performance does not necessarily produce the most reliable probabilities**.

For example, on the Heart Disease dataset:

* **Random Forest** achieved the strongest predictive performance.
* **Logistic Regression** demonstrated better calibration.

This highlights the difference between **classification performance** and **probability reliability**.

### 2. Best model depends on the dataset

The strongest model varied across the three prediction tasks:

| Dataset       | Best Predictive Model | Best-Calibrated Model |
| ------------- | --------------------- | --------------------- |
| Heart Disease | Random Forest         | Logistic Regression   |
| Diabetes      | XGBoost               | Random Forest         |
| Breast Cancer | Logistic Regression   | Logistic Regression   |

This suggests that there is **no universally optimal model** when both predictive performance and calibration are considered.

### 3. Post-hoc calibration improved Random Forest

For the selected Heart Disease Random Forest experiment:

| Model                  | Brier Score |        ECE |
| ---------------------- | ----------: | ---------: |
| Original Random Forest |      0.0980 |     0.1447 |
| Platt Scaling          |      0.0893 |     0.1370 |
| Isotonic Regression    |  **0.0834** | **0.0927** |

Both calibration methods improved probability reliability, with **Isotonic Regression producing the largest improvement**.

Importantly, the underlying Random Forest classifier was not modified during this calibration process.

---

## Key Insight

> **A highly accurate model is not automatically a trustworthy model.**

For healthcare AI, evaluating only accuracy, F1-score, or ROC-AUC can overlook whether the model's predicted probabilities actually represent meaningful estimates of clinical risk.

This research therefore argues for evaluating:

**Predictive Performance + Probability Calibration = More Complete Model Evaluation**

---

## Research Contribution

This project contributes an integrated evaluation framework that combines:

* Predictive performance analysis
* Probability calibration
* Quantitative calibration metrics
* Reliability diagrams
* Cross-dataset model comparison
* Post-hoc calibration techniques

The research demonstrates why **calibration should be considered an integral component of trustworthy machine learning evaluation in healthcare**.

---

## Limitations

The study has several limitations:

* Only three publicly available healthcare datasets were evaluated.
* The datasets are smaller than typical real-world clinical datasets.
* The experiments use benchmark datasets rather than hospital deployment data.
* Only three machine learning algorithms were considered.
* The calibration analysis focused on Platt Scaling and Isotonic Regression.
* Deep learning, multiclass classification, survival analysis, time-series clinical data, and real-time clinical deployment were outside the scope of the study.

---

## Future Work

Potential extensions include:

* Evaluating calibration on larger real-world clinical datasets.
* Investigating deep learning and modern ensemble models.
* Exploring additional calibration techniques.
* Studying calibration under dataset shift and temporal drift.
* Evaluating subgroup-level calibration and fairness.
* Extending the framework toward real-world clinical decision-support systems.
* Investigating how calibration affects clinician trust and decision-making.

---

## Technology & Methodology

**Machine Learning**

* Logistic Regression
* Random Forest
* XGBoost

**Evaluation**

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Brier Score
* Expected Calibration Error (ECE)
* Reliability Diagrams

**Calibration**

* Platt Scaling
* Isotonic Regression

**Research Domain**

* Machine Learning
* Healthcare AI
* Trustworthy AI
* Clinical Decision Support
* Probability Calibration
* Model Reliability

---

## Project Structure

A recommended repository structure for the implementation is:

```text
├── data/
│   ├── heart_disease/
│   ├── diabetes/
│   └── breast_cancer/
│
├── notebooks/
│   ├── exploratory_analysis/
│   ├── model_training/
│   └── calibration_analysis/
│
├── src/
│   ├── preprocessing/
│   ├── models/
│   ├── evaluation/
│   └── calibration/
│
├── results/
│   ├── predictive_performance/
│   ├── calibration/
│   └── figures/
│
├── README.md
└── requirements.txt
```

*The structure above is intended as a repository organization guide; the research report itself does not prescribe this exact implementation structure.*

---

## Author

**Leerish Arvind Haribabu Gowrirajeswari**

MSc Data Science and Analytics
Toronto Metropolitan University
Toronto, Ontario, Canada — 2026

---

## Academic Context

This project was completed as a **Major Research Project (MRP)** presented to Toronto Metropolitan University in partial fulfilment of the requirements for the **Master of Science in Data Science and Analytics**.

---

## Acknowledgements

I would like to express my sincere gratitude to my supervisor, **Professor Sharareh Taghipour**, for her guidance, support, and valuable feedback throughout this research project.

I also thank **Dr. Ceni Babaglou** for their valuable feedback, encouragement, and support.

Finally, I am grateful to **Toronto Metropolitan University** for providing the academic environment and opportunity to conduct this research.

---

## Citation

If you reference this research, please cite:

```text
Leerish Arvind
"Evaluating Overconfidence and Risk Miscalibration in Machine Learning
Models for Clinical Outcome Prediction."
Major Research Project, Toronto Metropolitan University, 2026.
```

---

## Final Takeaway

This project explores a simple but important principle in healthcare AI:

> **Getting the prediction right is only part of the problem. Knowing whether the model's confidence can be trusted is equally important.**

The research demonstrates that **predictive accuracy and probability calibration should be evaluated together when developing machine learning systems intended to support clinical decision-making.**
