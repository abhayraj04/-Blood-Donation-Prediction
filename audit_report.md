# Project Audit Report — PRCP-1011-BloodDonaPred

**Project:** Blood Donation Prediction (`PRCP-1011-BloodDonaPred`)  
**Audit Date:** 2026-12-05  
**Primary Submission:** `PRCP-1011-BloodDonaPred.ipynb`  
**Web Application:** `app.py` ([Streamlit](https://x9tyws6herftojhprvoqdu.streamlit.app/), `model/final_model.pkl`, `model/model_metadata.json`)  
**GitHub Repository:** [https://github.com/abhayraj04/-Blood-Donation-Prediction](https://github.com/abhayraj04/-Blood-Donation-Prediction)

---

## Executive Execution Summary

| Metric / Property | Verified Value |
| :--- | :--- |
| Total Notebook Cells | `54` (`35` Markdown, `19` Code) |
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

| Requirement | Status | Evidence | Correction / Remaining Action |
| :--- | :--- | :--- | :--- |
| Complete data analysis report (Task 1) | **PASS** | Sections 6–12 of `PRCP-1011-BloodDonaPred.ipynb` provide structural, statistical, univariate, bivariate, multivariate, and target distribution analysis. | None |
| Official dataset loading & UCI fallback | **PASS** | Section 5 (`acquire_and_load_dataset`) loaded official DataMites CSV (`576 × 6`), with documented UCI `transfusion.data` fallback and schema validation. | None |
| Data understanding | **PASS** | Section 6 prints shape, dtypes, `.info()`, `.head(10)`, `.sample(5)`, `.tail(5)`, cardinality, descriptive stats (mean, median, IQR, skewness), and target `{0, 1}` verification. | None |
| Data cleaning & duplicate audit | **PASS** | Section 7 drops `Unnamed: 0`, verifies `0` nulls, audits `153` `(RFM+Target)` / `178` `(RFM-only)` shared profiles (`25` conflicting-label groups across `149` rows), and retains all `576` distinct donor IDs with clear justification. | None |
| Exploratory data analysis & visualizations | **PASS** | Sections 9–12 render 7 EDA figures (histograms+KDE, target boxplots, Recency/Frequency rate barplots + scatter, Pearson & Spearman heatmaps, target count plot, outlier boxplots) with titles, axes labels, and non-causal observations. | None |
| Outlier investigation & feature engineering | **PASS** | Section 12 audits IQR outliers (`31` high-frequency up to `50`, `4` high-recency up to `74`) and retains genuine donor records; Section 13 defines 5 leak-free RFM features (`BloodFeatureEngineer`). | None |
| Data leakage prevention & split | **PASS** | Section 15 executes stratified 80/20 split (`460` train / `116` test, `random_state=42`) *before* supervised feature screening, imbalance experiments, `PowerTransformer` scaling inside `Pipeline`, and `GridSearchCV`. | None |
| Class imbalance investigation | **PASS** | Section 17 benchmarks Unweighted vs. `class_weight="balanced"` vs. fold-safe SMOTE inside 5-fold CV; empirically shows class weighting/threshold calibration matches or outperforms SMOTE without synthesizing points across overlapping classes. | None |
| Predictive model development & comparison | **PASS** | Section 18 trains & tunes 9 classifiers (`Dummy`, `LogisticRegression`, `KNN`, `DecisionTree`, `RandomForest`, `Calibrated SVC`, `GradientBoosting`, `HistGradientBoosting`, `XGBoost`) with baseline vs. tuned CV comparison table. | None |
| Model evaluation & confusion matrices | **PASS** | Sections 19–21 compute CV & test ROC-AUC, PR-AUC, F1, Recall, Precision, Balanced Accuracy, Accuracy, overfitting gap, OOF ROC/PR curves, threshold trade-off curve, and test confusion matrix + classification report. | None |
| Best model selection & leak-free thresholding | **PASS** | Section 21 selects `Logistic Regression` strictly from CV (`0.7720` ROC-AUC, `0.0073` overfit gap) and optimizes threshold `0.34` solely on out-of-fold `X_train` CV probabilities before touching `X_test`. | None |
| Feature interpretation & non-causality | **PASS** | Section 22 computes standardized coefficients, odds ratios, 5-fold CV validation permutation importance (`roc_auc`, 20 repeats/fold), Random Forest Gini importance, and training-set SHAP beeswarm with explicit non-causality framing. | None |
| Challenges faced, techniques & reasons | **PASS** | Section 23 presents a 4-column table (`Challenge \| Technique Used \| Reason for Choosing the Technique \| Result or Impact`) covering 8 observed project challenges. | None |
| Conclusions, recommendation & limitations | **PASS** | Sections 24–26 summarize verified metrics, campaign outreach tiers, non-medical scope disclaimer, small sample (`n=576`), 4-feature ceiling, and future improvements. | None |
| All assignment tasks in one fresh-kernel notebook | **PASS** | All 26 sections reside in `PRCP-1011-BloodDonaPred.ipynb`; executed top-to-bottom via `nbclient` (`19/19` code cells succeeded, `0` errors, `14` figures). | None |

---

## B. Streamlit Application and Deployment Audit

| Requirement | Status | Evidence | Correction / Remaining Action |
| :--- | :--- | :--- | :--- |
| Complete fitted pipeline & metadata saved | **PASS** | `model/final_model.pkl` (`3,681` bytes) saves a pure `scikit-learn` `Pipeline` (`ColumnTransformer` -> `PowerTransformer` -> `LogisticRegression`); `model/model_metadata.json` records library versions, feature order, threshold (`0.34`), and metrics. | None |
| Notebook-to-app prediction parity | **PASS** | Reloaded `model/final_model.pkl` on `X_test` (`n = 116`) matched notebook metrics exactly (`Test ROC-AUC = 0.6800`, `Test PR-AUC = 0.4639`, `@0.34 F1 = 0.4643`, `max abs diff = 0.0`). | None |
| Streamlit application structure & disclaimer | **PASS** | `app.py` includes title, introduction, business problem, methodology expander, 4 assignment input fields (no `Unnamed: 0` or target), Predict button, results, model info, and the exact non-medical disclaimer. | None |
| CSS & asset loading | **PASS** | `AppTest` verified `assets/style.css` injects `<style>` rules and `.hero-banner` / `.disclaimer-box` render cleanly into DOM. | None |
| Relative paths across working directories | **PASS** | Booted `streamlit run app.py` from the parent directory (`cwd=PROJECT_DIR.parent`); `APP_DIR` relative paths resolved `model/`, `model_metadata.json`, and `assets/` cleanly. | None |
| Input validation & error messages | **PASS** | `AppTest` verified blocking error on `Months since First < Months since Last`, advisory info on non-250 c.c. volume, and boundary rules in `validate_inputs`. | None |
| Prediction & probability display | **PASS** | `AppTest` verified active donor (`2, 12, 3000, 24` -> `73.2%`, Class `1`) and lapsed donor (`23, 1, 300, 23` -> `1.9%`, Class `0`). | None |
| Live local HTTP server boot | **PASS** | `streamlit run app.py --server.headless=true --server.port=8509` returned HTTP `200 ok` on `/_stcore/health` and HTTP `200` (`6,467` bytes) on `/`. | None |
| Dependencies & `requirements.txt` check | **PASS** | All 13 dependencies in `requirements.txt` verified importable via `importlib.util.find_spec`; no missing dependencies or runtime errors. | None |
| `README.md` portfolio & deployment docs | **PASS** | `README.md` includes title, overview, EDA highlights, methodology, 9 models compared, exact results, structure, local run steps, GitHub URL, and Streamlit Cloud guide. | None |
| GitHub repository finalization & push | **PASS** | Initialized local `main` branch (`00be430`+), verified `.gitignore` excludes caches/ZIP/logs, confirmed zero credentials committed, and pushed cleanly to `https://github.com/abhayraj04/-Blood-Donation-Prediction.git` (`origin/main` verified via `git ls-remote`). | None |
| Live Streamlit Community Cloud URL | **NOT TESTED** | Deployed at [Streamlit](https://x9tyws6herftojhprvoqdu.streamlit.app/); unauthenticated HTTP probe returned `303` redirect to `share.streamlit.io/-/auth/app` (app appears access-gated / private in Streamlit Cloud settings). | Set app sharing to **Public** in Streamlit Community Cloud settings if public unauthenticated access is desired. |
