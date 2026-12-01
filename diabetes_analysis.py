# %% [markdown]
# # Diabetes Risk Analysis (Pima Indians Diabetes Dataset)
# **Goal:** understand which patient characteristics are associated with diabetes,
# then build and compare models that estimate diabetes risk.
#
# Tip: in VS Code you can run this file cell by cell (click "Run Cell" above each
# `# %%` line) or run it all at once with `python diabetes_analysis.py`.

# %% 1. Imports and settings
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import mannwhitneyu
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")

SHOW_PLOTS = True   # set to False if you only want the images saved to disk
RANDOM_STATE = 42

# Folder layout: everything is created next to this script
BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
FIG_DIR = BASE_DIR / "outputs" / "figures"
TABLE_DIR = BASE_DIR / "outputs" / "tables"
MODEL_DIR = BASE_DIR / "models"
for folder in (FIG_DIR, TABLE_DIR, MODEL_DIR):
    folder.mkdir(parents=True, exist_ok=True)


def finish_plot(name):
    """Save the current figure to outputs/figures and optionally show it."""
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"{name}.png", dpi=150, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    plt.close()


# %% 2. Load and validate the data
FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
TARGET = "Outcome"
# In this dataset a 0 in these columns means "not measured", not a real value
ZERO_AS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

csv_path = BASE_DIR / "diabetes.csv"
if not csv_path.exists():
    raise FileNotFoundError(
        f"Could not find {csv_path}. Put diabetes.csv in the same folder as this script."
    )

dataset = pd.read_csv(csv_path)

missing_cols = [c for c in FEATURES + [TARGET] if c not in dataset.columns]
if missing_cols:
    raise ValueError(f"Missing columns in dataset: {missing_cols}")
if not set(dataset[TARGET].unique()).issubset({0, 1}):
    raise ValueError("Outcome must contain only 0 and 1.")

print(f"Rows: {len(dataset)}, Columns: {dataset.shape[1]}")
print(dataset.head())
print("\nDuplicate rows:", dataset.duplicated().sum())


# %% 3. Data quality: hidden missing values (zeros)
zero_counts = (dataset[ZERO_AS_MISSING] == 0).sum()
zero_report = pd.DataFrame({
    "Zero values": zero_counts,
    "% of rows": (zero_counts / len(dataset) * 100).round(1),
})
print("\nZeros that actually mean 'missing':")
print(zero_report)
zero_report.to_csv(TABLE_DIR / "missing_value_report.csv")

dataset[ZERO_AS_MISSING] = dataset[ZERO_AS_MISSING].replace(0, np.nan)

plt.figure(figsize=(8, 4))
ax = sns.barplot(x=zero_report.index, y=zero_report["% of rows"], color="#4C72B0")
ax.bar_label(ax.containers[0], fmt="%.1f%%")
plt.title("Hidden missing values (recorded as 0)")
plt.ylabel("% of rows")
plt.xlabel("")
finish_plot("01_missing_values")


# %% 4. Exploratory data analysis
# 4a. Class balance
balance = dataset[TARGET].value_counts().rename({0: "No diabetes", 1: "Diabetes"})
print("\nClass balance:")
print(pd.DataFrame({"Count": balance, "%": (balance / len(dataset) * 100).round(1)}))

# 4b. Distributions by outcome
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, col in zip(axes.flat, FEATURES):
    sns.histplot(
        data=dataset, x=col, hue=TARGET, kde=True, stat="density",
        common_norm=False, palette={0: "#4C72B0", 1: "#DD8452"}, ax=ax,
    )
    ax.set_title(col)
fig.suptitle("Feature distributions: diabetic (1) vs non-diabetic (0)", fontsize=14)
finish_plot("02_distributions_by_outcome")

# 4c. Boxplots (also shows outliers)
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
for ax, col in zip(axes.flat, FEATURES):
    sns.boxplot(data=dataset, x=TARGET, y=col, palette=["#4C72B0", "#DD8452"], ax=ax)
    ax.set_title(col)
fig.suptitle("Boxplots by outcome", fontsize=14)
finish_plot("03_boxplots")

# 4d. Correlation heatmap (pairwise, so missing values are simply skipped)
corr = dataset[FEATURES + [TARGET]].corr()
plt.figure(figsize=(10, 8))
sns.heatmap(
    corr, mask=np.triu(np.ones_like(corr, dtype=bool)), annot=True,
    fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5,
)
plt.title("Correlation heatmap")
finish_plot("04_correlation_heatmap")


# %% 5. Statistical comparison: diabetic vs non-diabetic
# Mann-Whitney U is used because several features are skewed (not normal).
rows = []
for col in FEATURES:
    no_d = dataset.loc[dataset[TARGET] == 0, col].dropna()
    yes_d = dataset.loc[dataset[TARGET] == 1, col].dropna()
    _, p_value = mannwhitneyu(no_d, yes_d, alternative="two-sided")
    rows.append({
        "Feature": col,
        "Median (no diabetes)": no_d.median(),
        "Median (diabetes)": yes_d.median(),
        "Difference": yes_d.median() - no_d.median(),
        "p-value": p_value,
        "Significant (p<0.05)": p_value < 0.05,
    })
stats_df = pd.DataFrame(rows).sort_values("p-value").reset_index(drop=True)
print("\nFeature comparison between groups:")
print(stats_df.round(4).to_string(index=False))
stats_df.to_csv(TABLE_DIR / "group_comparison_tests.csv", index=False)


# %% 6. Business-style insights: diabetes rate by patient segment
dataset["Age Group"] = pd.cut(
    dataset["Age"], bins=[0, 30, 40, 50, 60, 120],
    labels=["<=30", "31-40", "41-50", "51-60", "60+"],
)
dataset["BMI Category"] = pd.cut(
    dataset["BMI"], bins=[0, 18.5, 25, 30, 100],
    labels=["Underweight", "Normal", "Overweight", "Obese"], right=False,
)
dataset["Glucose Band"] = pd.cut(
    dataset["Glucose"], bins=[0, 100, 126, 500],
    labels=["<100", "100-125", "126+"], right=False,
)

overall_rate = dataset[TARGET].mean() * 100
segment_tables = {}
for seg in ["Age Group", "BMI Category", "Glucose Band"]:
    table = (
        dataset.groupby(seg, observed=True)[TARGET]
        .agg(Patients="count", Diabetes_Rate_Pct="mean")
    )
    table["Diabetes_Rate_Pct"] = (table["Diabetes_Rate_Pct"] * 100).round(1)
    segment_tables[seg] = table
    print(f"\nDiabetes rate by {seg}:")
    print(table)
    table.to_csv(TABLE_DIR / f"rate_by_{seg.lower().replace(' ', '_')}.csv")

fig, axes = plt.subplots(1, 3, figsize=(17, 5))
for ax, (seg, table) in zip(axes, segment_tables.items()):
    sns.barplot(x=table.index.astype(str), y=table["Diabetes_Rate_Pct"],
                color="#DD8452", ax=ax)
    ax.bar_label(ax.containers[0], fmt="%.1f%%")
    ax.axhline(overall_rate, color="grey", linestyle="--",
               label=f"Overall {overall_rate:.1f}%")
    ax.set_title(f"By {seg}")
    ax.set_xlabel("")
    ax.set_ylabel("Diabetes rate (%)")
    ax.legend()
fig.suptitle("Diabetes rate by patient segment", fontsize=14)
finish_plot("05_rate_by_segment")

# Remove helper columns so they never leak into modelling
dataset = dataset.drop(columns=["Age Group", "BMI Category", "Glucose Band"])


# %% 7. Train / test split
X = dataset[FEATURES].copy()
y = dataset[TARGET].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
)
print(f"\nTraining samples: {len(X_train)}, Testing samples: {len(X_test)}")


# %% 8. Model pipelines and hyperparameter grids
# Imputation is inside each pipeline, so medians come from training folds only
# (no data leakage). Scaling is only used for models that need it.
def build_pipeline(model, scale):
    steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)


models = {
    "Logistic Regression": {
        "pipeline": build_pipeline(
            LogisticRegression(max_iter=2000, random_state=RANDOM_STATE), scale=True),
        "params": {
            "model__C": [0.01, 0.1, 1, 10],
            "model__class_weight": [None, "balanced"],
        },
    },
    "Support Vector Classifier": {
        "pipeline": build_pipeline(
            SVC(probability=True, random_state=RANDOM_STATE), scale=True),
        "params": {
            "model__C": [0.1, 1, 10],
            "model__gamma": ["scale", "auto"],
            "model__kernel": ["rbf"],
        },
    },
    "Decision Tree": {
        "pipeline": build_pipeline(
            DecisionTreeClassifier(random_state=RANDOM_STATE), scale=False),
        "params": {
            "model__max_depth": [None, 3, 5, 8],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
        },
    },
    "Random Forest": {
        "pipeline": build_pipeline(
            RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1), scale=False),
        "params": {
            "model__n_estimators": [200, 400],
            "model__max_depth": [None, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__class_weight": [None, "balanced"],
        },
    },
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


# %% 9. Train and tune (this cell takes a minute or two)
trained_models, cv_scores = {}, {}

for name, cfg in models.items():
    print(f"Training {name}...")
    search = GridSearchCV(
        cfg["pipeline"], cfg["params"], scoring="roc_auc",
        cv=cv, n_jobs=-1, refit=True,
    )
    search.fit(X_train, y_train)
    trained_models[name] = search.best_estimator_
    cv_scores[name] = search.best_score_
    print(f"  Best CV ROC-AUC: {search.best_score_:.4f}")
    print(f"  Best parameters: {search.best_params_}")


# %% 10. Evaluate on the held-out test set
results, predictions, probabilities = [], {}, {}

for name, model in trained_models.items():
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    predictions[name], probabilities[name] = y_pred, y_prob
    results.append({
        "Model": name,
        "CV ROC-AUC": cv_scores[name],
        "Test Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, zero_division=0),
        "Recall": recall_score(y_test, y_pred, zero_division=0),
        "F1": f1_score(y_test, y_pred, zero_division=0),
        "Test ROC-AUC": roc_auc_score(y_test, y_prob),
    })

results_df = (
    pd.DataFrame(results)
    .sort_values("CV ROC-AUC", ascending=False)
    .reset_index(drop=True)
)
print("\nModel comparison (sorted by CV ROC-AUC):")
print(results_df.round(4).to_string(index=False))
results_df.to_csv(TABLE_DIR / "model_comparison.csv", index=False)

# Metric comparison chart
plot_df = results_df.melt(
    id_vars="Model", value_vars=["Test Accuracy", "Precision", "Recall", "F1", "Test ROC-AUC"],
    var_name="Metric", value_name="Score",
)
plt.figure(figsize=(12, 6))
sns.barplot(data=plot_df, x="Model", y="Score", hue="Metric")
plt.ylim(0, 1)
plt.xticks(rotation=15, ha="right")
plt.title("Model comparison on the test set")
finish_plot("06_model_comparison")

# Confusion matrices in one figure
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
for ax, (name, y_pred) in zip(axes.flat, predictions.items()):
    sns.heatmap(
        confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues",
        xticklabels=["Negative", "Positive"], yticklabels=["Negative", "Positive"],
        cbar=False, ax=ax,
    )
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
fig.suptitle("Confusion matrices", fontsize=14)
finish_plot("07_confusion_matrices")

# ROC curves
fig, ax = plt.subplots(figsize=(8, 7))
for name, y_prob in probabilities.items():
    RocCurveDisplay.from_predictions(y_test, y_prob, name=name, ax=ax)
ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Random classifier")
ax.set_title("ROC curve comparison")
ax.legend()
finish_plot("08_roc_curves")


# %% 11. Select the best model
best_name = results_df.loc[0, "Model"]
best_model = trained_models[best_name]
print(f"\nSelected model: {best_name}")
print(f"CV ROC-AUC:   {cv_scores[best_name]:.4f}")
print(f"Test ROC-AUC: {roc_auc_score(y_test, probabilities[best_name]):.4f}")


# %% 12. What drives the prediction? (permutation importance)
# Works for any model: shuffle one feature and measure how much ROC-AUC drops.
perm = permutation_importance(
    best_model, X_test, y_test, scoring="roc_auc",
    n_repeats=20, random_state=RANDOM_STATE, n_jobs=-1,
)
importance_df = (
    pd.DataFrame({"Feature": FEATURES,
                  "Importance": perm.importances_mean,
                  "Std": perm.importances_std})
    .sort_values("Importance", ascending=False)
    .reset_index(drop=True)
)
print("\nFeature importance (drop in ROC-AUC when shuffled):")
print(importance_df.round(4).to_string(index=False))
importance_df.to_csv(TABLE_DIR / "feature_importance.csv", index=False)

plt.figure(figsize=(8, 5))
ordered = importance_df.iloc[::-1]
plt.barh(ordered["Feature"], ordered["Importance"], xerr=ordered["Std"], color="#4C72B0")
plt.xlabel("Decrease in ROC-AUC")
plt.title(f"Permutation importance - {best_name}")
finish_plot("09_feature_importance")


# %% 13. Decision threshold analysis (precision vs recall trade-off)
# In a screening setting, missing a diabetic patient (false negative) is usually
# worse than a false alarm, so a lower threshold can be justified.
best_prob = probabilities[best_name]
threshold_rows = []
for t in [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
    pred_t = (best_prob >= t).astype(int)
    threshold_rows.append({
        "Threshold": t,
        "Precision": precision_score(y_test, pred_t, zero_division=0),
        "Recall": recall_score(y_test, pred_t, zero_division=0),
        "F1": f1_score(y_test, pred_t, zero_division=0),
    })
threshold_df = pd.DataFrame(threshold_rows)
print("\nThreshold analysis:")
print(threshold_df.round(3).to_string(index=False))
threshold_df.to_csv(TABLE_DIR / "threshold_analysis.csv", index=False)


# %% 14. Save the model for the Streamlit app
joblib.dump(
    {
        "model": best_model,
        "name": best_name,
        "columns": FEATURES,
        "zero_as_missing": ZERO_AS_MISSING,
        "test_roc_auc": float(roc_auc_score(y_test, best_prob)),
    },
    MODEL_DIR / "best_model.joblib",
)
print(f"\nModel saved to {MODEL_DIR / 'best_model.joblib'}")


# %% 15. Auto-generate a key findings summary
def extreme_segments(table):
    return table["Diabetes_Rate_Pct"].idxmax(), table["Diabetes_Rate_Pct"].max(), \
           table["Diabetes_Rate_Pct"].idxmin(), table["Diabetes_Rate_Pct"].min()


age_hi, age_hi_v, age_lo, age_lo_v = extreme_segments(segment_tables["Age Group"])
bmi_hi, bmi_hi_v, bmi_lo, bmi_lo_v = extreme_segments(segment_tables["BMI Category"])
glu_hi, glu_hi_v, glu_lo, glu_lo_v = extreme_segments(segment_tables["Glucose Band"])
top3 = ", ".join(importance_df["Feature"].head(3))
sig_features = ", ".join(stats_df.loc[stats_df["Significant (p<0.05)"], "Feature"])

summary = f"""# Key Findings

- **Dataset:** {len(dataset)} patients, {overall_rate:.1f}% have diabetes (class imbalance is moderate).
- **Data quality:** zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are
  missing measurements. Insulin ({zero_report.loc['Insulin', '% of rows']}%) and
  SkinThickness ({zero_report.loc['SkinThickness', '% of rows']}%) are the most affected.
- **Age:** diabetes rate is highest in the *{age_hi}* group ({age_hi_v:.1f}%) and lowest in
  the *{age_lo}* group ({age_lo_v:.1f}%).
- **BMI:** rate is highest for *{bmi_hi}* patients ({bmi_hi_v:.1f}%) vs {bmi_lo_v:.1f}% for *{bmi_lo}*.
- **Glucose:** rate is {glu_hi_v:.1f}% in the *{glu_hi}* band vs {glu_lo_v:.1f}% in the *{glu_lo}* band.
  (Glucose is part of how diabetes is diagnosed, so this relationship is partly expected.)
- **Statistically significant differences (Mann-Whitney, p<0.05):** {sig_features}.
- **Best model:** {best_name} (CV ROC-AUC {cv_scores[best_name]:.3f}, test ROC-AUC
  {roc_auc_score(y_test, best_prob):.3f}).
- **Most important predictors:** {top3}.

> Educational project. Not a clinically validated diagnostic tool.
"""
(BASE_DIR / "outputs" / "key_findings.md").write_text(summary, encoding="utf-8")
print("\n" + summary)
print("Done. Check the 'outputs' folder for figures, tables and key_findings.md")
