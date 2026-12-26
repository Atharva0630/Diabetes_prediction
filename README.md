# Diabetes Risk Analysis and Prediction

An end-to-end machine learning project on the Pima Indians Diabetes dataset (768 patients). It cleans the data, tests which measurements differ between patients with and without diabetes, compares four classifiers with cross-validation, studies the decision threshold, and serves the chosen model in a Streamlit app.

**Best model: Logistic Regression, ROC-AUC 0.845 in cross-validation and 0.810 on the held-out test set.**

> Educational project only. It is not a clinically validated diagnostic tool, and its predictions must not be used for medical decisions.

![Diabetes Risk Estimator app](outputs/figures/app_screenshot.png)

## Results

Test set: 154 patients (20%, stratified), 54 of them with diabetes. Models were tuned with GridSearchCV inside 5-fold stratified cross-validation and ranked by cross-validation ROC-AUC.

| Model | CV ROC-AUC | Test ROC-AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|
| **Logistic Regression** | **0.845** | 0.810 | 0.708 | 0.571 | 0.667 | 0.615 |
| Random Forest | 0.839 | 0.811 | 0.740 | 0.667 | 0.519 | 0.583 |
| Support Vector Classifier | 0.835 | 0.789 | 0.734 | 0.697 | 0.426 | 0.529 |
| Decision Tree | 0.772 | 0.783 | 0.766 | 0.650 | 0.722 | 0.684 |

Logistic Regression and Random Forest are effectively tied on the test set. Logistic Regression was kept because it ranked first in cross-validation, which is the fairer comparison on a dataset this small, and it is easier to explain.

**Decision threshold.** Missing a patient with diabetes costs more than a false alarm, so thresholds below the default 0.5 were tested on the chosen model:

| Threshold | Precision | Recall | F1 |
|---:|---:|---:|---:|
| 0.30 | 0.539 | 0.889 | 0.671 |
| **0.40** | **0.570** | **0.833** | **0.677** |
| 0.50 (default) | 0.571 | 0.667 | 0.615 |
| 0.60 | 0.604 | 0.593 | 0.598 |

At 0.40 the model finds 45 of the 54 test patients with diabetes instead of 36, with almost no loss of precision, so the Streamlit app uses 0.40.

![ROC curves](outputs/figures/08_roc_curves.png)

## Key findings

- **Class balance:** 34.9% of patients have diabetes.
- **Data quality:** zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are missing measurements, not real values. Insulin (48.7%) and SkinThickness (29.6%) are the most affected.
- **Age:** the diabetes rate is highest at 51-60 (57.4%) and lowest at 30 or under (21.6%).
- **BMI:** 46.4% of patients in the Obese category have diabetes, against 0% in Underweight.
- **Glucose:** 59.3% in the 126+ band against 7.3% below 100. Glucose is part of how diabetes is diagnosed, so this link is partly expected.
- **Statistical tests:** Mann-Whitney U tests found significant differences (p < 0.05) between the two groups for all eight features.
- **Most important predictors** (permutation importance, drop in test ROC-AUC): Glucose (0.152), BMI (0.027), Pregnancies (0.025).

![Feature importance](outputs/figures/09_feature_importance.png)

## How it works

1. **Cleaning:** checks for duplicates and invalid columns, and replaces impossible zeros with missing values.
2. **Exploratory analysis:** missing-value report, distributions by outcome, boxplots, correlation heatmap and diabetes rates by age, BMI and glucose band.
3. **Statistical testing:** Mann-Whitney U tests, chosen because several features are skewed.
4. **Modelling:** each model is a scikit-learn pipeline (median imputation, plus scaling for Logistic Regression and SVC), so no information from the test set leaks into preprocessing. 80/20 stratified split, 5-fold stratified cross-validation and GridSearchCV, with a fixed random seed (42).
5. **Evaluation:** accuracy, precision, recall, F1, ROC-AUC, confusion matrices, ROC curves, permutation importance and threshold analysis.
6. **App:** `app.py` loads the saved model, accepts patient values, lets the user mark a measurement as unavailable (filled with the training median), and shows the model's score, whether it is above the 0.40 cut-off, and which measurements raised or lowered it. The score is not an exact probability, because the model was trained with balanced class weights.

All figures are in [`outputs/figures/`](outputs/figures) and all tables in [`outputs/tables/`](outputs/tables).


## Getting started

Requires Python 3.12 or newer.

```bash
git clone https://github.com/Atharva0630/Diabetes_prediction.git
cd Diabetes_prediction
python -m venv venv
```

Activate the environment:

```bash
# Windows (Command Prompt)
venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

Then install, train and run the app:

```bash
pip install -r requirements.txt
python diabetes_analysis.py
streamlit run app.py
```

`diabetes_analysis.py` writes every figure and table to `outputs/` and saves the chosen model to `models/best_model.joblib`. A trained model is already included, so the app also runs without retraining.

## Project structure

```text
Diabetes_prediction/
├── .streamlit/config.toml  app colours
├── app.py                  Streamlit app
├── diabetes_analysis.py    cleaning, analysis, training, evaluation
├── diabetes.csv            Pima Indians Diabetes dataset
├── models/
│   └── best_model.joblib   chosen model with its metadata
├── outputs/
│   ├── key_findings.md
│   ├── figures/            9 charts (missing values to feature importance)
│   └── tables/             model comparison, statistical tests, segment rates, thresholds
└── requirements.txt
```

## Tech stack

Python, pandas, NumPy, SciPy, scikit-learn, Matplotlib, Seaborn, Streamlit, joblib.

## Dataset and limitations

- Data: the [Pima Indians Diabetes Database](https://www.kaggle.com/datasets/uciml/pima-indians-diabetes-database), originally from the US National Institute of Diabetes and Digestive and Kidney Diseases. All 768 patients are women aged 21 or older of Pima Indian heritage, so results may not apply to other populations.
- The dataset is small, so test scores move noticeably with a different random split.
- Nearly half of the Insulin values are missing and had to be imputed.

## Author

**Atharva Bhardwaj**, [GitHub @Atharva0630](https://github.com/Atharva0630)