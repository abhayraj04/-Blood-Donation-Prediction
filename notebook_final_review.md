# Final Notebook Review & Quality Audit — `PRCP-1011-BloodDonaPred.ipynb`

**Review Date:** 2026-12-05  
**Primary Notebook:** `PRCP-1011-BloodDonaPred.ipynb` (`54` cells: `35` Markdown, `19` Code)  
**Reviewer Role:** Senior Data Scientist, ML Evaluator & Notebook Quality Auditor

---

## Summary of Corrections Applied During Final Review

1. **Cross-Validation Undefined Precision Warnings Fixed (Section 19):** Replaced string `"precision"`, `"f1"`, and `"recall"` scorers in `cross_validate` with explicit `make_scorer(..., zero_division=0)` scorers and added a `Zero-Pos Folds` diagnostic column. This eliminated all 5 `UndefinedMetricWarning` messages while transparently documenting exact zero-prediction folds (`DummyClassifier`: `5`, `XGBoost`: `3`, `Gradient Boosting`: `1` at threshold `0.50`).
2. **Leakage-Free Feature Importance (Section 22):** Replaced held-out test-set permutation importance and test-set SHAP plots with **5-Fold Cross-Validation validation permutation importance** (`scoring='roc_auc'`, 20 repeats per fold across `CV_STRATEGY` splits on `X_train`) and **full-background training SHAP (`shap.maskers.Independent` + `shap.plots.beeswarm`)**. Corrected the driver interpretation prose to match the exact standardized coefficients (`Number of Donations: +1.2773`, `Months since First Donation: -0.8115`, `Months since Last Donation: -0.5267`).
3. **Balanced Model Comparison & Non-Universal Threshold Framing (Sections 20–21):** Added explicit discussion of overlapping CV confidence intervals among top models (`Logistic Regression` `0.7720 ± 0.0393`, `SVC` `0.7612 ± 0.0620`, `Random Forest` `0.7571 ± 0.0564`) and clarified that the CV-tuned campaign threshold (`0.34`, derived strictly from `X_train` OOF probabilities) is an F1-oriented reference point rather than universally optimal across all operational cost ratios.
4. **Expanded Executive Summary & Portability Docs (Sections 5 & 24):** Clarified local `data/` placement instructions in Section 5 (zero hardcoded local paths verified by regex scan) and expanded Section 24's dynamic summary to cover all 10 conclusion components (objective, dataset, EDA, preprocessing, 9 models, final model, metrics, challenges, limitations, future work, and non-medical scope).

---

## Verification Checklist

| Audit Area | Status | Verified Evidence |
| :--- | :--- | :--- |
| **Notebook Structure Verification** | **PASS** | All `26` numbered sections across `54` cells (`35` Markdown, `19` Code) verified logically connected, clearly titled, and free of unfinished/placeholder cells. |
| **DataMites Assignment Compliance** | **PASS** | Completes Task 1 (EDA report), Task 2 (predictive modeling), Model Comparison Report, and Challenges Faced Report (`4`-column table) inside one standalone notebook. |
| **Dataset Reproducibility & Portability** | **PASS** | Section 5 resolves paths relative to `Path.cwd()` (`data/Data/Warm_Up_Predict_Blood_Donations_-_Traning_Data.csv`, `576 × 6`), supports DataMites ZIP download + UCI fallback, validates schema, and contains zero hardcoded Windows paths. |
| **Data Preprocessing Verification** | **PASS** | Drops `Unnamed: 0`; audits `0` nulls and `153` `(RFM+Target)` / `178` `(RFM-only)` shared profiles; retains all `576` distinct donors; prunes deterministic `Total Volume Donated (c.c.) = 250 × Number of Donations` (`r = 1.00`); fits `PowerTransformer` inside leak-free `Pipeline` on `X_train` only. |
| **EDA Verification** | **PASS** | Renders `7` labeled EDA figures (univariate histograms+KDE, target boxplots, Recency/Frequency donation-rate barplots + scatter, Pearson/Spearman heatmaps, target count plot `438` vs `138`, IQR outlier boxplots) with non-causal interpretations. |
| **Class Imbalance & SMOTE Verification** | **PASS** | Benchmarks Unweighted vs. `class_weight="balanced"` vs. fold-safe `NearestNeighbors` SMOTE strictly inside 5-fold CV on `X_train` (never on validation/test folds); justifies carrying forward class weighting / probability thresholding. |
| **Cross-Validation Verification** | **PASS** | Stratified 5-fold CV (`random_state=42`) with `make_scorer(..., zero_division=0)`, explicit `Zero-Pos Folds` count, OOF ROC/PR curves, and `GridSearchCV` baseline-vs-tuned comparison table (`0` `UndefinedMetricWarning` stderr outputs). |
| **Model Comparison Verification** | **PASS** | Evaluates all `9` classifiers (`Dummy`, `LogisticRegression`, `KNN`, `DecisionTree`, `RandomForest`, `Calibrated SVC`, `GradientBoosting`, `HistGradientBoosting`, `XGBoost`), ranking `Logistic Regression` #1 (`CV ROC-AUC = 0.7720 ± 0.0393`, `PR-AUC = 0.5515`, `Overfit Gap = +0.0073`) while honestly discussing overlapping intervals. |
| **Threshold Selection Verification** | **PASS** | Threshold `0.34` selected strictly from `X_train` OOF CV probabilities (`oof_probs`), keeping `X_test` untouched; reports `@0.50` (`Acc=0.7759, F1=0.3500, Rec=0.2500, Prec=0.5833`) and `@0.34` (`Acc=0.7414, F1=0.4643, Rec=0.4643, Prec=0.4643`) separately. |
| **Feature Importance Verification** | **PASS** | Uses standardized Logistic Regression coefficients, 5-fold CV validation permutation importance (`roc_auc`), Random Forest Gini importance, and training-set SHAP beeswarm (`max_samples=460`, `0` warnings) framed strictly as non-causal associations. |
| **Model Export Verification** | **PASS** | Exports pure `scikit-learn` `Pipeline` (`ColumnTransformer` -> `PowerTransformer` -> `LogisticRegression`) to `model/final_model.pkl` (`3,681` bytes) + `model/model_metadata.json` (`1,325` bytes); reload parity verified (`max abs diff = 0.0`), and all `13` `app.py` integration/HTTP checks pass. |
| **Fresh-Kernel Execution Result** | **PASS** | Executed sequentially via `nbclient` from a fresh Python 3 kernel in `88.3s`: `19/19` code cells succeeded, `0` errors, `14` rendered inline visualizations. |

---

## Remaining Limitations
- **Small Sample Size (`n = 576`):** Only `138` repeat-donor positive cases (`110` train, `28` test) limit statistical power and explain natural CV-to-test variance (`0.7720` CV vs. `0.6800` on 116 test donors).
- **4-Feature Behavioral Ceiling:** `25` identical RFM tuples (`149` rows) exhibit mixed March 2007 outcomes due to unrecorded external context (academic schedule, graduation, weather, health deferrals).
- **Non-Clinical Scope:** Model outputs represent historical campaign participation likelihood only—not medical eligibility or a guarantee of future donation.
