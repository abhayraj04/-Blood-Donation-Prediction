# Project Audit Report — PRCP-1011-BloodDonaPred

**Project:** Blood Donation Prediction (`PRCP-1011-BloodDonaPred`)  
**Audit Date:** 2026-12-05  
**Primary Submission:** `PRCP-1011-BloodDonaPred.ipynb`  
**Web Application:** `app.py` (`model/final_model.pkl`, `model/model_metadata.json`)

---

## Executive Execution Summary

| Metric / Property | Verified Value |
| :--- | :--- |
| Total Notebook Cells | `53` (`34` Markdown, `19` Code) |
| Executed Code Cells | `19 / 19` (`Errors: 0`) |
| Visualizations Rendered | `14` inline Matplotlib/Seaborn/SHAP figures |
| Dataset Source & Shape | Official DataMites CSV (`data/Data/Warm_Up_Predict_Blood_Donations_-_Traning_Data.csv`), `576 rows × 6 columns` (`0` missing values) |
| Target Distribution | `438` Class `0` (`76.04%`) vs. `138` Class `1` (`23.96%`), imbalance ratio `3.17 : 1` |
| Models Evaluated | `9` (`DummyClassifier`, `LogisticRegression`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `RandomForestClassifier`, `SVC [CalibratedClassifierCV]`, `GradientBoostingClassifier`, `HistGradientBoostingClassifier`, `XGBClassifier`) |
| Selected Best Model | `Logistic Regression` (`ColumnTransformer` -> Yeo-Johnson `PowerTransformer` -> `LogisticRegression(C=5.0)`) |
| 5-Fold CV Performance | `ROC-AUC = 0.7720 ± 0.0393`, `PR-AUC = 0.5515`, `Train–CV Overfit Gap = +0.0073` |
| Held-Out Test Performance (Default `0.50`) | `ROC-AUC = 0.6800`, `PR-AUC = 0.4639`, `Recall = 0.2500`, `Precision = 0.5833`, `F1 = 0.3500`, `Balanced Acc = 0.5966`, `Accuracy = 0.7759` |
| Held-Out Test Performance (Campaign Threshold `0.34`) | `ROC-AUC = 0.6800`, `PR-AUC = 0.4639`, `Recall = 0.4643`, `Precision = 0.4643`, `F1 = 0.4643`, `Balanced Acc = 0.6469`, `Accuracy = 0.7414` |
| Dummy Baseline (Held-Out Test) | `ROC-AUC = 0.5000`, `PR-AUC = 0.2414`, `Recall = 0.0000`, `F1 = 0.0000`, `Accuracy = 0.7586` |

---

## A. DataMites Assignment Compliance Audit

| Requirement | Status | Evidence | Correction Needed |
| :--- | :--- | :--- | :--- |
| Complete data analysis report (Task 1) | **PASS** | Sections 6–12 of `PRCP-1011-BloodDonaPred.ipynb` provide full structural, statistical, univariate, bivariate, multivariate, and target distribution analysis. | None |
| Official dataset loading & UCI fallback | **PASS** | Section 5 (`acquire_and_load_dataset`) loaded official DataMites CSV (`576 × 6`), with documented UCI `transfusion.data` fallback and schema validation. | None |
| Data understanding | **PASS** | Section 6 prints shape, dtypes, `.info()`, `.head(10)`, `.sample(5)`, `.tail(5)`, cardinality, descriptive stats (mean, median, IQR, skewness), and target `{0, 1}` verification. | None |
| Data cleaning | **PASS** | Section 7 drops `Unnamed: 0`, audits 0 nulls, identifies 153 `(RFM+Target)` / 178 `(RFM-only)` shared profiles (25 conflicting-label groups spanning 149 rows) and retains all 576 distinct donor IDs with clear justification. | None |
| Exploratory data analysis & visualizations | **PASS** | Sections 9–12 render 7 EDA figures (histograms+KDE, target boxplots, Recency/Frequency donation-rate barplots + scatter, Pearson & Spearman heatmaps, target count plot, outlier boxplots) with titles, labels, and analytical observations. | None |
| Outlier investigation & feature engineering | **PASS** | Section 12 audits IQR outliers (31 high-frequency up to 50, 4 high-recency up to 74) and retains genuine records; Section 13 creates 5 leak-free RFM features (`BloodFeatureEngineer`). | None |
| Data leakage prevention & split | **PASS** | Section 15 performs stratified 80/20 split (`460` train / `116` test) *before* supervised feature screening, imbalance experiments, `PowerTransformer` scaling inside `Pipeline`, and `GridSearchCV`. | None |
| Class imbalance investigation | **PASS** | Section 17 benchmarks Unweighted vs. `class_weight="balanced"` vs. fold-safe SMOTE inside 5-fold CV; empirically shows class weighting/threshold calibration matches or outperforms SMOTE without distorting overlapping classes. | None |
| Predictive model development & multiple model comparison | **PASS** | Section 18 trains & tunes 9 classifiers (`Dummy`, `LogisticRegression`, `KNN`, `DecisionTree`, `RandomForest`, `Calibrated SVC`, `GradientBoosting`, `HistGradientBoosting`, `XGBoost`) with baseline vs. tuned CV comparison table. | None |
| Model evaluation & confusion matrices | **PASS** | Sections 19–21 compute CV & test ROC-AUC, PR-AUC, F1, Recall, Precision, Balanced Accuracy, Accuracy, overfitting gap, OOF ROC/PR curves, threshold curve, and test confusion matrix + classification report. | None |
| Best model selection & interpretation | **PASS** | Section 21 selects `Logistic Regression` strictly from CV (`0.7720` ROC-AUC, `0.0073` overfit gap) before touching test set; Section 22 shows standardized coefficients, permutation importance, RF importance, and SHAP summary plot with non-causal framing. | None |
| Challenges faced, techniques & reasons | **PASS** | Section 23 provides a 4-column table (`Challenge | Technique Used | Reason for Choosing the Technique | Result or Impact`) covering 8 observed challenges. | None |
| Conclusions, recommendation & limitations | **PASS** | Sections 24–26 summarize verified metrics, production outreach tiers, non-medical disclaimer, small sample size (`n=576`), 4-feature ceiling, and future improvements. | None |
| All assignment tasks in one notebook | **PASS** | All 26 sections are contained in `PRCP-1011-BloodDonaPred.ipynb` with zero external app dependencies. | None |
| Fresh-kernel top-to-bottom execution | **PASS** | Executed sequentially via `nbclient` from a clean Python 3 kernel (`19/19` code cells succeeded, `0` errors, `14` figures saved). | None |

---

## B. Additional Project & Streamlit Deployment Audit

| Requirement | Status | Evidence | Correction Needed |
| :--- | :--- | :--- | :--- |
| Saved complete fitted pipeline | **PASS** | `model/final_model.pkl` (`3,681` bytes) saves a pure `scikit-learn` `Pipeline` (`ColumnTransformer` -> `PowerTransformer` -> `LogisticRegression`); `model/model_metadata.json` records versions, feature order, threshold (`0.34`), and metrics. | None |
| Round-trip model parity | **PASS** | Reloaded `model/final_model.pkl` on `X_test` matched notebook pipeline probabilities with `max abs diff = 0.0`. | None |
| Streamlit application (`app.py`) | **PASS** | Implements title, introduction, business problem, methodology expander, 4-feature donor form (no `Unnamed: 0` or target), validation, Predict button, probability & threshold display, model summary, and non-medical disclaimer. | None |
| Model integration & feature order | **PASS** | `app.py` loads `model/final_model.pkl` and `model/model_metadata.json` via relative paths with zero training inside `app.py`, preserving exact `raw_feature_order`. | None |
| Input validation & error handling | **PASS** | Fresh-process unit checks and `AppTest` verified blocking errors (e.g., `Months since First Donation < Months since Last Donation`) and advisory warnings (non-250 c.c. multiples). | None |
| Successful prediction testing & UI simulation | **PASS** | Verified via `AppTest` (`73.2%` -> Class `1` for active frequent donor) and fresh Python inference (`0.7316` Class `1`, `0.3545` Class `1`, `0.0194` Class `0`). | None |
| Live local Streamlit server boot | **PASS** | Booted `streamlit run app.py --server.headless=true --server.port=8509`; `/_stcore/health` returned HTTP `200 ok` and `/` returned HTTP `200` (`6,467` bytes). | None |
| `requirements.txt` & relative paths | **PASS** | `requirements.txt` lists all required runtime libraries (`numpy`, `pandas`, `matplotlib`, `seaborn`, `scipy`, `scikit-learn`, `joblib`, `xgboost`, `shap`, `streamlit`, `nbformat`, `nbclient`, `ipykernel`); zero hardcoded local absolute paths in `app.py` or notebook. | None |
| `README.md` & GitHub/Streamlit docs | **PASS** | `README.md` documents project structure, local run commands, GitHub upload steps for `https://github.com/abhayraj04/-Blood-Donation-Prediction`, and Streamlit Community Cloud steps. | None |
| Live public Streamlit Cloud deployment | **NOT TESTED** | Pushing to GitHub (`abhayraj04/-Blood-Donation-Prediction`) and deploying on `share.streamlit.io` require the repository owner's GitHub & Streamlit account authentication. | Run `git push -u origin main` and connect `app.py` on Streamlit Community Cloud. |

---

## Remaining Limitations
- **Small Sample (`n = 576`) & Single-Split Variance:** Only 28 positive donors reside in the 116-row test split, explaining why Test ROC-AUC (`0.6800`) is lower than 5-fold CV ROC-AUC (`0.7720`).
- **4-Feature Behavioral Ceiling:** Identical RFM histories yield mixed March 2007 outcomes (25 conflicting profiles across 149 rows) due to unobserved campus and personal factors.
- **Non-Clinical Scope:** Model outputs support campaign outreach prioritization only and must never be used for medical eligibility screening.
