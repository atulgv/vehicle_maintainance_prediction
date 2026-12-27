# 🚛 SCANIA Vehicle Maintenance Prediction

##  Project Overview

**SCANIA Vehicle Maintenance Prediction** is a Machine Learning project focused on predictive maintenance using real-world truck operational data from Scania, Sweden.

The project uses the SCANIA Component X dataset to analyze vehicle operating conditions, identify patterns associated with component failures, and predict potential maintenance requirements.

The primary objective is to develop a machine learning classification system capable of identifying vehicles at risk of component failure, enabling proactive maintenance and reducing unexpected downtime.

This project explores the complete machine learning workflow, including exploratory data analysis, data preprocessing, feature engineering, handling imbalanced datasets, model training, hyperparameter optimization, and model evaluation.

##  Project Objectives

- Predict potential component failures using vehicle operational data.
- Identify important factors associated with component failures.
- Analyze relationships between operational parameters and maintenance requirements.
- Handle highly imbalanced classification data.
- Compare different machine learning classification algorithms.
- Optimize model performance using hyperparameter tuning and cross-validation.
- Evaluate models using appropriate classification metrics.
- Develop a foundation for a predictive maintenance application.

##  Dataset Information

The project uses the **SCANIA Component X Dataset**, a real-world multivariate time-series dataset collected from an anonymized engine component of Scania's truck fleet.

The dataset includes operational measurements, numerical counters, histogram-based features, truck specifications, repair records, and temporal information.

**Original Dataset:** [SCANIA Component X Dataset](https://researchdata.se/en/catalogue/dataset/2024-34)

**Dataset DOI:** https://doi.org/10.5878/bnh5-ka77

**Research Paper:** https://doi.org/10.1038/s41597-025-04802-6

### Dataset Files

The original dataset contains the following files:

| File | Description |
|---|---|
| train_operational_readouts.csv | Training operational measurements |
| train_specifications.csv | Training truck specifications |
| train_tte.csv | Training time-to-event information |
| validation_operational_readouts.csv | Validation operational measurements |
| validation_specifications.csv | Validation truck specifications |
| validation_labels.csv | Validation target labels |
| test_operational_readouts.csv | Testing operational measurements |
| test_specifications.csv | Testing truck specifications |
| test_labels.csv | Testing target labels |

The original dataset also provides documentation files explaining the dataset and its associated research challenge.

### Target Variable

The classification task focuses on predicting whether the monitored component experiences a failure within the defined prediction window.

- `0` – No qualifying failure.
- `1` – Qualifying failure.

The exact label definition and prediction window should follow the original dataset documentation.

##  Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed to understand the dataset and discover patterns in vehicle operational behaviour.

Key activities include:

- Dataset structure and statistical summaries.
- Missing value analysis.
- Duplicate record detection.
- Target variable distribution.
- Numerical feature distributions.
- Outlier detection.
- Feature relationship analysis.
- Analysis of operational measurements.
- Identification of potentially important failure indicators.

##  Data Preprocessing

The following preprocessing techniques are explored:

- Handling missing values.
- Removing irrelevant features.
- Merging operational readouts, specifications, and target labels.
- Feature selection.
- Handling categorical and numerical variables.
- Feature scaling.
- Train-validation-test data management.
- Preparing data for machine learning algorithms.

##  Handling Class Imbalance

Predictive maintenance datasets often contain significantly fewer failure cases than normal operational cases.

This imbalance can cause machine learning models to favour the majority class while failing to identify actual failures.

The following techniques are explored:

- Class weighting.
- SMOTE (Synthetic Minority Over-sampling Technique).
- XGBoost `scale_pos_weight`.
- Evaluation using minority-class precision and recall.

The primary focus is to improve the identification of potential failures rather than relying solely on overall accuracy.

##  Machine Learning Models

Multiple classification algorithms are implemented and compared.

| Algorithm | Category |
|---|---|
| Logistic Regression | Linear Classification |
| Decision Tree | Tree-based Learning |
| Random Forest | Ensemble Learning |
| XGBoost | Gradient Boosting |

##  Hyperparameter Optimization

Hyperparameter optimization is performed to identify suitable model configurations.

Techniques include:

- RandomizedSearchCV.
- Stratified Cross-Validation.
- Model-specific hyperparameter tuning.
- Class imbalance parameter optimization.

The objective is to improve predictive performance while maintaining a balance between precision and recall.

##  Model Evaluation

The models are evaluated using multiple classification metrics.

- **Accuracy:** Overall percentage of correct predictions.
- **Precision:** Percentage of predicted failures that are actual failures.
- **Recall:** Percentage of actual failures correctly identified.
- **F1-Score:** Harmonic mean of precision and recall.
- **Confusion Matrix:** Analysis of true positives, true negatives, false positives, and false negatives.
- **ROC-AUC:** Ability to distinguish between the two classes.

Special attention is given to the recall and F1-score of the failure class because missing an actual component failure can result in unexpected vehicle downtime.

##  Technologies & Libraries

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Imbalanced-learn
- Jupyter Notebook
- Google Colab
- Streamlit (for application development)

##  Project Structure

```text
vehicle_maintenance_prediction/
│
│
├── vehicle_maintenance.ipynb
│
├── vehicle_model.pkl
├── features.pkl
├── numerical_defaults.pkl
│
├── app.py
│
├── requirements.txt
│
└── README.md
```

## 🚀 Installation & Usage

### 1. Clone the repository

```bash
git clone https://github.com/atulgv/vehicle_maintenance_prediction.git
```

### 2. Navigate to the project directory

```bash
cd vehicle_maintenance_prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Jupyter Notebook

```bash
jupyter notebook
```

Open the notebook in the `notebooks` directory to explore the complete machine learning workflow.

## Future Improvements

- Develop a Streamlit-based predictive maintenance application.
- Implement time-series-based failure prediction.
- Explore Remaining Useful Life (RUL) estimation.
- Experiment with anomaly detection techniques.
- Apply survival analysis for time-to-failure prediction.
- Implement explainable AI techniques such as SHAP.
- Explore advanced ensemble learning algorithms.
- Develop an interactive predictive maintenance dashboard.

##  Author

**Atul Gaurav**

MSc Mathematics | Data Science | Machine Learning

Interested in applying statistical analysis and machine learning to solve real-world problems.

- GitHub: https://github.com/atulgv

---

⭐ If you find this project interesting, consider giving the repository a star!
