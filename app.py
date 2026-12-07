"""Streamlit Web Application for PRCP-1011-BloodDonaPred (Blood Donation Prediction)."""

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Blood Donation Prediction | PRCP-1011",
    page_icon="🩸",
    layout="centered",
)

APP_DIR = Path(__file__).resolve().parent
MODEL_PATH = APP_DIR / "model" / "final_model.pkl"
METADATA_PATH = APP_DIR / "model" / "model_metadata.json"
CSS_PATH = APP_DIR / "assets" / "style.css"


def load_custom_css() -> None:
    """Apply optional custom dashboard styling from assets/style.css using relative path."""
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource
def load_model_and_metadata():
    """Load the complete fitted scikit-learn Pipeline and metadata JSON from disk."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Missing model pipeline artifact at '{MODEL_PATH.relative_to(APP_DIR)}'. "
            "Run PRCP-1011-BloodDonaPred.ipynb from top to bottom first."
        )
    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Missing model metadata file at '{METADATA_PATH.relative_to(APP_DIR)}'. "
            "Run PRCP-1011-BloodDonaPred.ipynb from top to bottom first."
        )
    pipeline = joblib.load(MODEL_PATH)
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return pipeline, metadata


def validate_inputs(
    months_last: int,
    num_donations: int,
    total_volume: int,
    months_first: int,
) -> tuple[list[str], list[str]]:
    """Validate donor inputs against physical and temporal domain rules."""
    errors: list[str] = []
    warnings: list[str] = []

    if months_last < 0:
        errors.append("Months since Last Donation cannot be negative.")
    if num_donations < 1:
        errors.append("Number of Donations must be at least 1 for a historical donor record.")
    if total_volume <= 0:
        errors.append("Total Volume Donated (c.c.) must be greater than 0.")
    if months_first < 0:
        errors.append("Months since First Donation cannot be negative.")
    if months_first < months_last:
        errors.append(
            "Months since First Donation cannot be smaller than Months since Last Donation."
        )

    expected_volume = num_donations * 250
    if num_donations >= 1 and total_volume > 0 and total_volume != expected_volume:
        warnings.append(
            f"Advisory: In the Taiwan Blood Transfusion dataset, every recorded donation equals "
            f"250 c.c. ({num_donations} donations = {expected_volume:,} c.c.). Because Total Volume "
            f"Donated is perfectly collinear with Number of Donations (r = 1.00), the fitted pipeline "
            f"automatically drops the redundant volume column during preprocessing."
        )

    return errors, warnings


def build_input_dataframe(
    months_last: int,
    num_donations: int,
    total_volume: int,
    months_first: int,
    raw_feature_order: list[str],
) -> pd.DataFrame:
    """Assemble a single-row DataFrame preserving exact training column names and order."""
    row = {
        "Months since Last Donation": int(months_last),
        "Number of Donations": int(num_donations),
        "Total Volume Donated (c.c.)": int(total_volume),
        "Months since First Donation": int(months_first),
    }
    return pd.DataFrame([[row[col] for col in raw_feature_order]], columns=raw_feature_order)


def main() -> None:
    load_custom_css()

    st.title("🩸 Blood Donation Prediction")

    # 1. Project Introduction & 2. Business Problem
    st.markdown(
        """
        <div class="hero-banner">
            <h3>DataMites Capstone Project (PRCP-1011-BloodDonaPred)</h3>
            <p>
                <strong>Project Introduction:</strong> This interactive tool estimates whether a previously
                registered donor is likely to donate blood again when a mobile blood collection unit returns
                (modeled on the Blood Transfusion Service Center in Taiwan — March 2007 campaign).
            </p>
            <p style="margin-bottom:0;">
                <strong>Business Problem:</strong> Mobile blood drives operate with finite outreach capacity.
                Identifying likely repeat donors helps coordinators prioritize reminders to prevent supply
                shortfalls while minimizing unnecessary outreach fatigue.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        pipeline, metadata = load_model_and_metadata()
    except Exception as exc:
        st.error(f"Could not load model artifacts: {exc}")
        st.stop()

    raw_order = metadata["raw_feature_order"]
    threshold = float(metadata.get("selected_threshold", 0.50))
    model_name = metadata.get("model_name", "Final Model")
    supports_proba = bool(
        metadata.get("supports_reliable_proba", False) and hasattr(pipeline, "predict_proba")
    )
    metrics = metadata.get("metrics", {})

    # 3. How the Prediction Works
    with st.expander("How the Prediction Works", expanded=False):
        st.markdown(
            f"""
            1. You enter the donor's four historical attendance metrics (RFM behavioral profile).
            2. Inputs are validated for logical consistency (for example, `Months since First Donation`
               must be at least `Months since Last Donation`).
            3. The exact fitted `scikit-learn` pipeline saved from `PRCP-1011-BloodDonaPred.ipynb`
               (`{metadata.get('model_filename', 'model/final_model.pkl')}`) drops the collinear volume
               duplicate, applies the training-fitted Yeo-Johnson `PowerTransformer`, and scores
               donation propensity using **`{model_name}`**.
            4. Predicted probability is compared against the CV-calibrated campaign threshold
               (`{threshold:.2f}`) to balance repeat-donor capture (recall) against outreach precision.
            """
        )

    # 4. Donor Input Form
    st.subheader("Donor History Input Form")
    with st.form("donor_input_form"):
        col1, col2 = st.columns(2)
        with col1:
            months_last = st.number_input(
                "Months since Last Donation",
                min_value=0,
                max_value=120,
                value=4,
                step=1,
                help="Months elapsed since the donor's most recent blood donation.",
            )
            num_donations = st.number_input(
                "Number of Donations",
                min_value=1,
                max_value=100,
                value=5,
                step=1,
                help="Total number of historical blood donations made by this donor.",
            )
        with col2:
            total_volume = st.number_input(
                "Total Volume Donated (c.c.)",
                min_value=250,
                max_value=30000,
                value=1250,
                step=250,
                help="Total blood volume donated in cubic centimeters (250 c.c. per standard unit).",
            )
            months_first = st.number_input(
                "Months since First Donation",
                min_value=0,
                max_value=200,
                value=24,
                step=1,
                help="Months elapsed since the donor's very first blood donation.",
            )

        submitted = st.form_submit_button("Predict", type="primary", use_container_width=True)

    # 5. Prediction Results
    if submitted:
        errors, warnings = validate_inputs(
            int(months_last), int(num_donations), int(total_volume), int(months_first)
        )
        if errors:
            for err in errors:
                st.error(err)
        else:
            for warn in warnings:
                st.info(warn)

            X_input = build_input_dataframe(
                int(months_last),
                int(num_donations),
                int(total_volume),
                int(months_first),
                raw_order,
            )

            if supports_proba:
                prob_donate = float(pipeline.predict_proba(X_input)[0, 1])
                predicted_class = int(prob_donate >= threshold)
            else:
                prob_donate = None
                predicted_class = int(pipeline.predict(X_input)[0])

            st.subheader("Prediction Result")
            if predicted_class == 1:
                st.success(
                    "**Predicted Class: `1` — Likely to Donate in the Returning Mobile Drive**"
                )
            else:
                st.warning(
                    "**Predicted Class: `0` — Unlikely to Donate in the Returning Mobile Drive**"
                )

            if supports_proba and prob_donate is not None:
                m1, m2 = st.columns(2)
                m1.metric("Estimated Donation Probability", f"{prob_donate * 100:.1f}%")
                m2.metric("Campaign Decision Threshold", f"{threshold * 100:.0f}%")
                st.progress(min(max(prob_donate, 0.0), 1.0))

                if prob_donate >= 0.35:
                    tier = "High-Priority Outreach — prioritize personalized SMS/email reminder."
                elif prob_donate >= 0.22:
                    tier = "Medium-Priority Outreach — include in general campus drive announcements."
                else:
                    tier = "Low-Priority Outreach — skip intensive follow-up to reduce donor fatigue."
                st.write(f"**Outreach Planning Note:** {tier}")

    # 6. Model Information
    with st.expander("Model Information & Validation Summary", expanded=False):
        st.markdown(
            f"""
            - **Selected Pipeline:** `{model_name}` (`ColumnTransformer` -> `PowerTransformer` -> `LogisticRegression`)
            - **Artifact Path:** `{metadata.get('model_filename', 'model/final_model.pkl')}`
            - **5-Fold CV ROC-AUC:** `{metrics.get('cv_roc_auc_mean', 0.0):.4f} ± {metrics.get('cv_roc_auc_std', 0.0):.4f}`
            - **5-Fold CV PR-AUC:** `{metrics.get('cv_pr_auc_mean', 0.0):.4f}`
            - **Held-Out Test ROC-AUC:** `{metrics.get('test_roc_auc', 0.0):.4f}` | **Test PR-AUC:** `{metrics.get('test_pr_auc', 0.0):.4f}`
            - **Test F1 / Recall / Precision (@ `{threshold:.2f}`):** `{metrics.get('test_f1_at_threshold', 0.0):.4f}` / `{metrics.get('test_recall_at_threshold', 0.0):.4f}` / `{metrics.get('test_precision_at_threshold', 0.0):.4f}`
            - **Input Features Used:** `{', '.join(metadata.get('processed_feature_order', []))}`
            - **Links:** [Streamlit](https://x9tyws6herftojhprvoqdu.streamlit.app/) | [GitHub Repository](https://github.com/abhayraj04/-Blood-Donation-Prediction)
            """
        )

    # 7. Important Limitations
    st.markdown(
        """
        <div class="disclaimer-box">
            <strong>Important Limitations &amp; Non-Medical Disclaimer:</strong><br/>
            This application provides an experimental machine-learning prediction based on historical data.
            It is not medical advice, a donor eligibility assessment, or a guarantee of future donation.
            <em>(Trained on 576 historical donor records from a 2007 Taiwan university mobile blood drive
            using four attendance attributes.)</em>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
