# 💳 Credit Card Intelligence System

> **Fraud detection, default risk analysis, and customer segmentation** — a comprehensive Machine Learning and Deep Learning project.

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3%2B-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.13%2B-red)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28%2B-brightgreen)

---

## 📋 Overview

This project implements a **hybrid credit card intelligence system** using two datasets and 13+ machine learning models, covering classification, regression, deep learning, and unsupervised learning.

### Modules

| Module | Purpose | Dataset | Models |
|--------|---------|---------|--------|
| 🔍 **Fraud Detection** | Classify transactions as fraud/genuine | Kaggle Fraud Dataset | LR, KNN, NB, DT, RF, SVM, ANN |
| 📊 **Risk Analysis** | Predict customer default risk | UCI Default Dataset | Linear, Polynomial, Ridge, Lasso |
| 👥 **Customer Segmentation** | Group customers by behavior | UCI Default Dataset | K-Means + PCA |
| 📈 **Dashboard** | Interactive predictions & insights | Both | Streamlit App |

---

## 📊 Datasets

### 1. Credit Card Fraud Detection (Kaggle)
- **Source**: [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Rows**: 284,807 transactions
- **Features**: 31 (V1–V28 PCA, Time, Amount, Class)
- **Imbalance**: 0.17% fraud

### 2. Default of Credit Card Clients (UCI)
- **Source**: [UCI ML Repository](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients)
- **Rows**: 30,000 customers
- **Features**: 24 (demographics, billing, payment history)
- **Download**: Also available on [Kaggle](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset)

---

## 🚀 Setup

### 1. Clone and Install

```bash
cd credit-card-ml-project
pip install -r requirements.txt
```

### 2. Download Datasets

1. Download **creditcard.csv** from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
2. Download **default of credit card clients.xls** from [UCI](https://archive.ics.uci.edu/ml/datasets/default+of+credit+card+clients) (or the CSV from Kaggle)
3. Place both files in `data/raw/`

```
data/raw/
├── creditcard.csv
└── default_of_credit_card_clients.xls   (or .csv)
```

### 3. Run Notebooks (in order)

```bash
python notebooks/01_eda.py
python notebooks/02_preprocessing.py
python notebooks/03_fraud_models.py
python notebooks/04_default_models.py
python notebooks/05_clustering.py
python notebooks/06_ann_model.py
```

### 4. Launch Dashboard

```bash
streamlit run app/streamlit_app.py
```

---

## 📁 Project Structure

```
credit-card-ml-project/
│
├── data/
│   ├── raw/                        # Original datasets
│   └── processed/                  # Preprocessed train/test splits
│
├── notebooks/
│   ├── 01_eda.py                   # Exploratory Data Analysis
│   ├── 02_preprocessing.py         # Data preprocessing demo
│   ├── 03_fraud_models.py          # Fraud classification models
│   ├── 04_default_models.py        # Default regression models
│   ├── 05_clustering.py            # Customer segmentation
│   └── 06_ann_model.py             # ANN training & comparison
│
├── src/
│   ├── data_loader.py              # Dataset loading utilities
│   ├── preprocess.py               # Preprocessing pipelines
│   ├── feature_engineering.py      # PCA, feature importance
│   ├── train_classification.py     # Classification model training
│   ├── train_regression.py         # Regression model training
│   ├── train_clustering.py         # K-Means clustering pipeline
│   ├── train_ann.py                # Keras ANN model
│   ├── evaluate.py                 # Metrics & visualization
│   └── utils.py                    # Helpers & persistence
│
├── models/                         # Saved trained models (.pkl)
├── outputs/
│   ├── plots/                      # Generated visualizations
│   └── reports/                    # Model comparison CSVs
│
├── app/
│   └── streamlit_app.py            # Interactive dashboard
│
├── requirements.txt
└── README.md
```

---

## 🤖 Models

### Classification (Fraud Detection)

| # | Model | Hyperparameter Tuning |
|---|-------|----------------------|
| 1 | Logistic Regression | C, penalty |
| 2 | K-Nearest Neighbors | n_neighbors, weights |
| 3 | Gaussian Naive Bayes | var_smoothing |
| 4 | Decision Tree | max_depth, min_samples_split |
| 5 | Random Forest | n_estimators, max_depth, max_features |
| 6 | Support Vector Machine | C, kernel, gamma |
| 7 | **ANN (Keras)** | epochs, batch_size, dropout, learning_rate |

### Regression (Default Risk)

| # | Model | Tuning |
|---|-------|--------|
| 1 | Linear Regression | — |
| 2 | Polynomial Regression | degree |
| 3 | Ridge Regression | alpha |
| 4 | Lasso Regression | alpha |

### Unsupervised (Customer Segmentation)

| # | Model | Configuration |
|---|-------|---------------|
| 1 | K-Means | k via Elbow + Silhouette |
| 2 | PCA | 2–3 components for visualization |

---

## 📈 Evaluation Metrics

### Fraud Detection
- Precision, Recall, F1-Score
- ROC-AUC, PR-AUC
- Confusion Matrix

### Regression
- MSE, MAE, RMSE, R²

### Clustering
- Silhouette Score
- Elbow Method (Inertia)

---

## ⭐ Advanced Features

- ✅ **SMOTE** oversampling for fraud class imbalance
- ✅ **PCA** visualization of clusters and features
- ✅ **GridSearchCV** hyperparameter tuning
- ✅ **Model comparison tables** with all metrics
- ✅ **ANN with Dropout + Early Stopping + BatchNorm**
- ✅ **Feature importance analysis** (Random Forest + Permutation)
- ✅ **Customer cluster profiling** with business insights
- ✅ **Interactive Streamlit dashboard** with 4 modules
- ✅ **Class weighting** as alternative to SMOTE
- ✅ **Cross-validation** for robust evaluation

---

## 📝 Report Chapters

1. Introduction
2. Problem Statement
3. Literature Review
4. Dataset Description
5. Data Preprocessing
6. Methodology
7. Model Building
8. Results and Comparison
9. Dashboard / Implementation
10. Conclusion and Future Scope

---

## 🎤 Viva Talking Points

- Why **accuracy is misleading** for fraud detection (class imbalance)
- Why **recall and PR-AUC** matter more than precision
- Why **SMOTE/class-weighting** was needed to handle 0.17% fraud rate
- Why **PCA features** limit interpretability in fraud data
- Why **Random Forest or ANN** typically outperform other classifiers
- Why **clustering adds business value** beyond fraud detection
- How the **risk score** was engineered from payment/billing features

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|-----------|
| Language | Python 3.8+ |
| Data | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine Learning | Scikit-learn, Imbalanced-learn |
| Deep Learning | TensorFlow / Keras |
| Dashboard | Streamlit |
| Persistence | Joblib |

---

## 📜 License

This project is for educational purposes.

---

*Built as a comprehensive ML + DL project covering Units I–V of the syllabus.*
