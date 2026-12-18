# Task 5 — Diabetes classification

Source: https://github.com/siddhardhan23/multiple-disease-prediction-streamlit-app/tree/main/dataset

## Methods
The uploaded diabetes.csv contains 768 records and eight predictors. Outcome counts: 500 negative and 268 positive. No exact duplicate rows were found. Zero values in glucose (5), blood pressure (35), skin thickness (227), insulin (374) and BMI (11) were treated as missing; zero pregnancies was retained. A stratified 80:20 split (seed 42) yielded 614 training and 154 test records. Median imputation was fitted on training data only. Logistic regression used standard scaling; random forest used 200 trees. Both used default 0.5 classification thresholds.

## Results and limitations
Random Forest achieved higher test accuracy (74.03% vs 70.78%) and F1 (60.00% vs 54.55%). Recall was only 55.56% for Random Forest and 50.00% for Logistic Regression, so many positive records were missed. ROC-AUC was 0.817 and 0.813 respectively. These are exploratory comparisons on a single holdout, not independently validated clinical performance. Impurity importance describes model usage, not causality. Dataset population and provenance beyond the tutorial copy have not been independently verified; no external validation or future-onset timeline is available.

## Reproduce
Install dependencies with `pip install -r requirements.txt`, then run `python Task5_Predictive_Analytics.py` in this folder. The notebook uses the same code. In Colab, upload diabetes.csv before running. Educational use only.
