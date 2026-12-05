# GOOGLE ANTIGRAVITY BUILD PROMPT

You are an experienced data scientist, machine-learning engineer, and Jupyter Notebook reviewer. Build my DataMites capstone project PRCP-1011-BloodDonaPred: Blood Donation Prediction.

## 1. Read the assignment first
Carefully inspect `PRCP-1011-BloodDonaPred.docx` in this project folder. Treat that document as the primary specification. The assignment requires:
- Task 1: a complete data analysis report.
- Task 2: a predictive model to identify whether a donor will donate blood again when the mobile blood donation vehicle returns.
- A model comparison report with a justified recommendation of the best model for production.
- A report on challenges, techniques used, and reasons.
- All required work in one Jupyter Notebook, which is the final submission artifact.

The dataset concerns donors from the Blood Transfusion Service Center in Taiwan and the target event is donation in March 2007. The assignment lists these attributes: `Unnamed: 0` (ignore), `Months since Last Donation`, `Number of Donations`, `Total Volume Donated`, `Months since First Donation`, and `Made Donation in March 2007` (binary target).

## 2. Dataset handling
Look for the dataset in the project folder and common extracted subfolders. If it is absent, run `get_dataset.py` or implement a clear download-and-extract step using the official DataMites dataset URL:
https://d3ilbtxij3aepc.cloudfront.net/projects/CDS-Capstone-Projects/PRCP-1011-BloodDonaPred.zip

The public UCI source is also available at:
https://archive.ics.uci.edu/ml/machine-learning-databases/blood-transfusion/transfusion.data

Do not silently substitute a different dataset. If using the UCI fallback, document it and verify that its four input fields and target correspond to the DataMites assignment. Preserve the source data unchanged and create a cleaned working copy. Detect the actual delimiter, headers, column names, row count, data types, missing values, duplicates, and target encoding programmatically. Do not assume the target labels without checking. The official UCI version may use a different positive/negative label convention than the assignment wording; map labels explicitly and document the mapping so that `1` consistently means donated and `0` means did not donate in the modelling workflow.

## 3. Required notebook structure
Create one polished notebook named `PRCP-1011-BloodDonaPred.ipynb` with clear Markdown explanations and executed code outputs. Use this structure:
1. Project title, overview, objective, and business context.
2. Assignment understanding and prediction target.
3. Dataset source, licence/attribution where applicable, feature dictionary, and limitations.
4. Imports, configuration, reproducibility seed, and environment information.
5. Data loading with robust path handling and a documented download fallback.
6. Initial inspection: shape, sample rows, info, descriptive statistics, data types, missing values, duplicates, unique values, and target encoding.
7. Data cleaning and preprocessing, with reasons for every change. Do not remove valid rare observations without evidence.
8. Exploratory data analysis with readable plots: target distribution, feature distributions, boxplots, correlations, and comparisons of feature behaviour across target classes.
9. Class-imbalance analysis. The dataset is small, so explain why accuracy alone is insufficient.
10. Train/test split using stratification. Keep the test set untouched until final evaluation.
11. Preprocessing pipelines to avoid leakage. Fit imputers/scalers/encoders only on training folds. Scale where needed (for example Logistic Regression, SVM, KNN); tree models generally do not require scaling.
12. Train and compare a sensible range of classifiers, such as DummyClassifier, LogisticRegression, KNeighborsClassifier, DecisionTreeClassifier, RandomForestClassifier, ExtraTreesClassifier, SVC, and HistGradientBoosting or GradientBoosting if appropriate. Avoid adding unnecessary models just to inflate the count. Use pipelines where applicable.
13. Use stratified cross-validation on the training set. Tune only a small number of promising models with a modest search appropriate for this small dataset. Do not tune against the test set.
14. Compare models using ROC-AUC, PR-AUC / average precision, precision, recall, F1-score, balanced accuracy, and confusion matrix. Include accuracy as a secondary metric. Explain threshold choice and the trade-off between finding likely donors (recall) and avoiding unnecessary outreach (precision).
15. Select the model based on cross-validation and the project objective, then evaluate it once on the held-out test set. Include a baseline comparison. Report actual measured values only.
16. Interpret the final model using coefficients or feature importance and, if practical and compatible, permutation importance. Avoid causal claims: these are associations in a small historical dataset.
17. Explain challenges, techniques used, and reasons.
18. Discuss limitations: small sample size, historical Taiwan campaign context, only four predictor attributes, class imbalance, possible temporal/context drift, and the fact that predictions are not medical advice or donor eligibility decisions.
19. Conclusion and practical, non-clinical recommendations for campaign planning.
20. References and dataset attribution.

## 4. Technical and quality requirements
- Use Python, pandas, NumPy, Matplotlib, Seaborn, and scikit-learn where suitable.
- Use clear variable names, functions for repeated tasks, comments for non-obvious steps, and readable plot titles/axes.
- Avoid deprecated APIs and unnecessary dependencies.
- Use `random_state=42` consistently where supported.
- Prevent leakage: split before fitting preprocessing, use sklearn Pipelines and StratifiedKFold, and apply any resampling only inside training folds (never before splitting and never to validation/test data).
- Do not assume SMOTE is automatically beneficial; compare it only if justified and keep it inside an imbalanced-learn pipeline. If imbalanced-learn is unavailable, continue without it and explain.
- Since the dataset is small and imbalanced, emphasize PR-AUC, recall, precision, F1, balanced accuracy, and uncertainty. Do not claim a model is production-ready solely from one split.
- Do not fabricate metrics, dataset properties, citations, or model outputs.
- Do not claim the model predicts medical suitability, health status, or whether a person should donate. It only estimates the historical campaign target from the available dataset attributes.
- Keep the notebook self-contained and runnable from a fresh kernel. Include dependency installation guidance only if needed, and do not make optional Streamlit/app code a requirement for notebook execution.
- Save no unnecessary large artifacts. The notebook must be the main deliverable.

## 5. Final audit before completion
After creating the notebook:
1. Restart the kernel and run all cells from top to bottom.
2. Fix every error and rerun from a clean kernel.
3. Verify every chart, table, metric, and conclusion is generated from the actual dataset.
4. Check there are no stale outputs, hidden dependencies on local absolute paths, undefined variables, or cells that require manual execution out of order.
5. Confirm the target mapping, class counts, split sizes, and reported metrics are consistent throughout the notebook.
6. Ensure the model comparison table is sorted and the selected model is justified by cross-validation results, not by repeatedly checking the test set.
7. Create a concise `README.md` describing how to run the notebook and where the data comes from, but remember the DataMites submission requirement is one notebook.
8. Give me a final audit summary listing files created, dataset source used, number of rows and columns, target class counts, models compared, best model and its measured metrics, notebook execution status, and any remaining limitations. Do not say it is complete if the fresh-kernel run failed.

Build the project in this folder. Prioritize correctness, transparency, reproducibility, and assignment coverage over decorative complexity or inflated scores.
