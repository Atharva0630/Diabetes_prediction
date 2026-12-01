# Key Findings

- **Dataset:** 768 patients, 34.9% have diabetes (class imbalance is moderate).
- **Data quality:** zeros in Glucose, BloodPressure, SkinThickness, Insulin and BMI are
  missing measurements. Insulin (48.7%) and
  SkinThickness (29.6%) are the most affected.
- **Age:** diabetes rate is highest in the *51-60* group (57.4%) and lowest in
  the *<=30* group (21.6%).
- **BMI:** rate is highest for *Obese* patients (46.4%) vs 0.0% for *Underweight*.
- **Glucose:** rate is 59.3% in the *126+* band vs 7.3% in the *<100* band.
  (Glucose is part of how diabetes is diagnosed, so this relationship is partly expected.)
- **Statistically significant differences (Mann-Whitney, p<0.05):** Glucose, Age, BMI, Insulin, SkinThickness, Pregnancies, DiabetesPedigreeFunction, BloodPressure.
- **Best model:** Logistic Regression (CV ROC-AUC 0.845, test ROC-AUC
  0.810).
- **Most important predictors:** Glucose, BMI, Pregnancies.

> Educational project. Not a clinically validated diagnostic tool.
