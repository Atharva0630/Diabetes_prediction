# Diabetes Risk Analysis and Prediction Using Machine Learning

An end-to-end machine learning project that analyzes the Pima Indians Diabetes Dataset, explores factors associated with diabetes, compares multiple classification algorithms, and provides an interactive prediction interface using Streamlit.

## Project Overview

The project focuses on understanding patterns in diabetes-related data and developing machine learning models to estimate the probability of diabetes.

It covers the complete data science workflow, including data cleaning, exploratory data analysis (EDA), statistical hypothesis testing, feature analysis, model training, hyperparameter tuning, evaluation, and deployment through a Streamlit application.

**Note:** This is an educational machine learning project, not a clinically validated diagnostic system.

## Dataset

The project uses the Pima Indians Diabetes Dataset.

- **Rows:** 768
- **Columns:** 9
- **Input features:** 8
- **Target variable:** `Outcome`

The target variable represents:
- `0` – No diabetes
- `1` – Diabetes

### Features

| Feature | Description |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure |
| SkinThickness | Triceps skinfold thickness |
| Insulin | Two-hour serum insulin |
| BMI | Body Mass Index |
| DiabetesPedigreeFunction | Diabetes pedigree function |
| Age | Age in years |
| Outcome | Target variable |

## Technologies Used

- Python
- Pandas and NumPy
- Matplotlib and Seaborn
- SciPy
- Scikit-learn
- Streamlit
- Joblib

## Project Workflow

### 1. Data Cleaning and Preprocessing

- Loaded and validated the dataset.
- Checked for duplicate records and invalid columns.
- Identified zero values in Glucose, BloodPressure, SkinThickness, Insulin, and BMI as missing measurements.
- Replaced these zero values with `NaN`.
- Used median imputation inside machine learning pipelines.

### 2. Exploratory Data Analysis (EDA)

Performed visual analysis to understand the dataset and relationships between features.

Visualizations include:
- Missing-value analysis
- Feature distributions by diabetes outcome
- Boxplots for identifying outliers
- Correlation heatmap
- Diabetes rates across patient segments

### 3. Statistical Analysis

Used the **Mann–Whitney U test** to compare feature distributions between diabetic and non-diabetic groups.

The analysis includes:
- Median comparisons
- Difference between group medians
- P-values
- Statistical significance testing at the 0.05 level

### 4. Segment Analysis

Analyzed diabetes rates across:
- Age groups
- BMI categories
- Glucose ranges

### 5. Machine Learning Models

Implemented and compared four classification algorithms:

1. Logistic Regression
2. Support Vector Classifier (SVC)
3. Decision Tree Classifier
4. Random Forest Classifier

### 6. Model Training and Hyperparameter Tuning

- Used an 80:20 stratified train-test split.
- Applied five-fold Stratified Cross-Validation.
- Used GridSearchCV for hyperparameter tuning.
- Built Scikit-learn pipelines for preprocessing and model training.
- Applied StandardScaler to models that require feature scaling.

### 7. Model Evaluation

Evaluated model performance using:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrices
- ROC curves

### 8. Feature Importance

Used permutation importance to identify features that contribute most to the selected model's ROC-AUC performance.

### 9. Decision Threshold Analysis

Compared different classification thresholds to understand the trade-off between precision and recall.

### 10. Interactive Streamlit Application

Developed an interactive application that:
- Accepts patient feature values.
- Allows unavailable measurements to be marked.
- Loads the trained machine learning model.
- Displays the estimated probability of diabetes.
- Displays the predicted classification.

## Key Findings

Based on the reported project results:

- **Dataset:** 768 records, with approximately 34.9% belonging to the positive class.
- **Data quality:** Insulin and SkinThickness had the highest proportions of zero values treated as missing.
- **Age:** The highest reported diabetes rate was in the 51–60 age group.
- **BMI:** The highest reported rate was in the Obese category.
- **Glucose:** The 126+ glucose category had a higher reported diabetes rate than the below-100 category.
- **Statistical analysis:** The Mann–Whitney U test identified statistically significant differences across the eight input features in the reported run.
- **Most important predictors:** Glucose, BMI, and Pregnancies.

### Best Model Performance

The previously reported best-performing model was Logistic Regression.

| Metric | Score |
|---|---:|
| Cross-Validation ROC-AUC | 0.845 |
| Test ROC-AUC | 0.810 |

*Results are from the reported project run and may vary if the dataset, software versions, or configuration changes.*

## Project Structure

```text
Diabetes_prediction/
│
├── app.py
├── diabetes_analysis.py
├── diabetes.csv
├── requirements.txt
├── README.md
│
├── models/
│   └── best_model.joblib
│
└── outputs/
    ├── key_findings.md
    ├── figures/
    │   ├── 01_missing_values.png
    │   ├── 02_distributions_by_outcome.png
    │   ├── 03_boxplots.png
    │   ├── 04_correlation_heatmap.png
    │   ├── 05_rate_by_segment.png
    │   ├── 06_model_comparison.png
    │   ├── 07_confusion_matrices.png
    │   ├── 08_roc_curves.png
    │   └── 09_feature_importance.png
    │
    └── tables/
        ├── feature_importance.csv
        ├── group_comparison_tests.csv
        ├── missing_value_report.csv
        ├── model_comparison.csv
        ├── rate_by_age_group.csv
        ├── rate_by_bmi_category.csv
        ├── rate_by_glucose_band.csv
        └── threshold_analysis.csv
```

## Installation and Execution

### Prerequisites

- Python installed
- Git (optional, for cloning the repository)

### Step 1: Clone the repository

```bash
git clone https://github.com/Atharva0630/Diabetes_prediction.git
```

### Step 2: Open the project directory

```bash
cd Diabetes_prediction
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the analysis

```bash
python diabetes_analysis.py
```

This script trains and evaluates the models, generates analysis figures and tables, and saves the selected model in the `models` directory.

### Step 5: Launch the Streamlit application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal to access the application.

## Skills Demonstrated

- Python programming
- Data cleaning and preprocessing
- Exploratory Data Analysis
- Statistical hypothesis testing
- Data visualization
- Feature analysis
- Machine learning
- Classification algorithms
- Scikit-learn pipelines
- Cross-validation
- Hyperparameter tuning
- Model evaluation
- Streamlit application development
- Git and GitHub

## Disclaimer

This project is intended for educational and demonstration purposes only. It is not a clinically validated medical diagnostic tool. Predictions must not be used to diagnose diabetes or make medical decisions.

## Author

**Atharva**

GitHub: [Atharva0630](https://github.com/Atharva0630)