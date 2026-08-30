"""PaddyWise Streamlit application for paddy yield-level prediction."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_ROOT / "artifacts" / "random_forest_model.joblib"
METADATA_PATH = PROJECT_ROOT / "artifacts" / "model_metadata.json"
DATA_PATH = PROJECT_ROOT / "paddydataset.csv"


st.set_page_config(
    page_title="PaddyWise Yield Prediction",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp {background: #ffffff;}
    .block-container {padding-top: 1.8rem; padding-bottom: 3rem; max-width: 1200px;}
    [data-testid="stSidebar"] {
        background: #f2f4f1;
        border-right: 1px solid #e1e6e1;
    }
    [data-testid="stSidebar"] .block-container {padding-top: 2rem;}
    [data-testid="stSidebar"] h2 {color: #24382b; line-height: 1.2;}
    [data-testid="stSidebar"] h3 {font-size: 1.02rem; color: #2e3f34;}
    div[data-baseweb="tab-list"] {gap: 0.2rem; border-bottom: 1px solid #e6e9e6;}
    button[data-baseweb="tab"] {padding: 0.75rem 1rem;}
    .hero {
        padding: 2.2rem 2.5rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #173b2a 0%, #245744 58%, #306e56 100%);
        color: white;
        margin: 1rem 0 1.5rem 0;
        box-shadow: 0 12px 30px rgba(28, 74, 52, 0.18);
    }
    .hero h1 {margin: 0 0 0.8rem 0; font-size: 2rem; line-height: 1.2;}
    .hero p {margin: 0; opacity: 0.88; font-size: 1.02rem; line-height: 1.55;}
    .section-label {
        font-size: 1.05rem;
        font-weight: 700;
        color: #2e3b32;
        margin: 0.25rem 0 0.8rem 0;
        padding-bottom: 0.55rem;
        border-bottom: 1px solid #e5e9e6;
    }
    .step-card {
        min-height: 175px;
        padding: 1.25rem 1.35rem;
        border-radius: 14px;
        background: white;
        border: 1px solid #edf0ed;
        box-shadow: 0 5px 17px rgba(42, 65, 50, 0.07);
    }
    .step-blue {border-left: 4px solid #4ba6d8;}
    .step-gold {border-left: 4px solid #e2a52f;}
    .step-green {border-left: 4px solid #38af79;}
    .step-number {font-size: .78rem; font-weight: 700; letter-spacing: .07em; color: #7a857e;}
    .step-title {font-size: 1.1rem; font-weight: 750; color: #26342b; margin: .45rem 0 .55rem;}
    .step-copy {font-size: .91rem; color: #68736b; line-height: 1.5;}
    .await-card {
        height: 72px;
        border-radius: 10px;
        background: linear-gradient(90deg, #f2f4f2, #f8faf8, #f2f4f2);
        border: 1px solid #edf0ed;
    }
    .result-card {
        padding: 1.45rem 1.6rem;
        border-radius: 15px;
        border: 1px solid #b9d5c4;
        border-left: 5px solid #2e8b5f;
        background: #f2faf5;
        margin: 0.5rem 0 1rem 0;
    }
    .result-label {font-size: .78rem; color: #557061; text-transform: uppercase; letter-spacing: .07em;}
    .result-value {font-size: 2rem; font-weight: 800; color: #1f6241; margin: .2rem 0;}
    .result-range {font-size: 1rem; color: #40584a;}
    div[data-testid="stMetric"] {
        background: #f8faf8;
        border: 1px solid #e3e9e4;
        padding: 0.9rem 1rem;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model_assets():
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Model files are missing. Run `python train_model.py` before starting the app."
        )
    trained_model = joblib.load(MODEL_PATH)
    model_metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    return trained_model, model_metadata


@st.cache_data
def load_exploration_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH)
    data.columns = data.columns.str.strip()
    data = data.drop_duplicates().reset_index(drop=True)
    data["Paddy Yield Category"] = pd.cut(
        data["Paddy yield(in Kg)"],
        bins=[0, 10_000, 20_000, 30_000, 40_000],
        labels=["Low", "Moderate", "High", "Very High"],
        right=False,
    )
    return data


try:
    model, metadata = load_model_assets()
except Exception as error:
    st.error(f"The prediction model could not be loaded: {error}")
    st.stop()


def slider_for_feature(feature: str, key_prefix: str = "farm") -> float | int:
    spec = metadata["feature_specs"][feature]
    label = spec["label"]
    if spec["unit"]:
        label += f" ({spec['unit']})"
    help_text = f"Model variable: {feature}"

    if spec["integer_like"]:
        return st.slider(
            label,
            min_value=int(round(spec["minimum"])),
            max_value=int(round(spec["maximum"])),
            value=int(round(spec["default"])),
            step=max(1, int(round(spec["step"]))),
            help=help_text,
            key=f"{key_prefix}_{feature}",
        )
    return st.slider(
        label,
        min_value=float(spec["minimum"]),
        max_value=float(spec["maximum"]),
        value=float(spec["default"]),
        step=float(spec["step"]),
        format="%.2f",
        help=help_text,
        key=f"{key_prefix}_{feature}",
    )


def predict_frame(input_frame: pd.DataFrame) -> pd.DataFrame:
    ordered_frame = input_frame[metadata["features"]].copy()
    predictions = model.predict(ordered_frame)
    probabilities = model.predict_proba(ordered_frame)
    result = input_frame.copy()
    result["Predicted Yield Level"] = predictions
    result["Predicted Yield Range"] = [
        metadata["class_ranges"][str(prediction)] for prediction in predictions
    ]
    result["Prediction Confidence"] = probabilities.max(axis=1)
    for index, class_name in enumerate(model.classes_):
        result[f"Probability - {class_name}"] = probabilities[:, index]
    return result


with st.sidebar:
    st.markdown("## 🌾 PaddyWise Yield\nPrediction")
    st.caption("BMDS2003 Data Science")
    st.divider()
    st.markdown("### Farm Information")
    st.divider()

    input_values: dict[str, float | int] = {}

    st.markdown("**Land & Seeding**")
    for feature in [
        "Hectares",
        "Seedrate(in Kg)",
        "LP_Mainfield(in Tonnes)",
        "Nursery area (Cents)",
        "LP_nurseryarea(in Tonnes)",
    ]:
        input_values[feature] = slider_for_feature(feature)

    st.divider()
    st.markdown("**Fertiliser Schedule**")
    for feature in [
        "DAP_20days",
        "Urea_40Days",
        "Potassh_50Days",
        "Micronutrients_70Days",
    ]:
        input_values[feature] = slider_for_feature(feature)

    st.divider()
    st.markdown("**Crop Treatment & Harvest**")
    for feature in [
        "Weed28D_thiobencarb",
        "Pest_60Day(in ml)",
        "Trash(in bundles)",
    ]:
        input_values[feature] = slider_for_feature(feature)

    st.divider()
    predict_clicked = st.button(
        "Predict Paddy Yield Level",
        type="primary",
        width="stretch",
    )

if predict_clicked:
    prediction_input = pd.DataFrame(
        [[input_values[feature] for feature in metadata["features"]]],
        columns=metadata["features"],
    )
    prediction_result = predict_frame(prediction_input).iloc[0]
    st.session_state["prediction_result"] = prediction_result.to_dict()
    st.session_state["prediction_inputs"] = input_values.copy()


prediction_tab, exploration_tab, performance_tab, batch_tab, about_tab = st.tabs(
    [
        "Prediction",
        "Data Exploration",
        "Model Performance",
        "Batch Prediction",
        "About",
    ]
)


with prediction_tab:
    st.markdown(
        """
        <div class="hero">
          <h1>Paddy Yield Level Assessment</h1>
          <p>Random Forest–powered production classification using farm size, seeding,
          land preparation, fertiliser schedule, crop treatment, and harvest conditions.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-label">How to Use</div>', unsafe_allow_html=True)
    step_columns = st.columns(3)
    step_content = [
        (
            "step-blue",
            "STEP 1",
            "Enter Farm Data",
            "Use the sidebar to set the farm, cultivation, treatment, and harvest conditions.",
        ),
        (
            "step-gold",
            "STEP 2",
            "Click Predict",
            'Press "Predict Paddy Yield Level" at the bottom of the sidebar.',
        ),
        (
            "step-green",
            "STEP 3",
            "View Results",
            "Review the expected production class, confidence, probability chart, and farm profile.",
        ),
    ]
    for column, (card_class, number, title, copy) in zip(step_columns, step_content):
        with column:
            st.markdown(
                f"""
                <div class="step-card {card_class}">
                  <div class="step-number">{number}</div>
                  <div class="step-title">{title}</div>
                  <div class="step-copy">{copy}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    if "prediction_result" not in st.session_state:
        st.markdown(
            '<div class="section-label" style="margin-top:1.4rem;">Awaiting Farm Data...</div>',
            unsafe_allow_html=True,
        )
        st.markdown('<div class="await-card"></div>', unsafe_allow_html=True)
    else:
        result = st.session_state["prediction_result"]
        prediction = result["Predicted Yield Level"]
        confidence = float(result["Prediction Confidence"])

        st.markdown(
            '<div class="section-label" style="margin-top:1.4rem;">Prediction Result</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""
            <div class="result-card">
              <div class="result-label">Expected total paddy production level</div>
              <div class="result-value">{prediction}</div>
              <div class="result-range">{result['Predicted Yield Range']} · Confidence: {confidence:.1%}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if confidence < 0.60:
            st.warning("Model confidence is below 60%; interpret this prediction cautiously.")

        result_columns = st.columns([1.15, 1])
        with result_columns[0]:
            st.markdown("#### Class Probabilities")
            probability_data = pd.DataFrame(
                {
                    "Probability": [
                        result.get(f"Probability - {class_name}", 0.0)
                        for class_name in metadata["class_labels"]
                    ]
                },
                index=metadata["class_labels"],
            )
            st.bar_chart(probability_data, horizontal=True)

        with result_columns[1]:
            st.markdown("#### Submitted Farm Profile")
            submitted_inputs = st.session_state["prediction_inputs"]
            summary = pd.DataFrame(
                {
                    "Variable": [
                        metadata["feature_specs"][feature]["label"]
                        for feature in metadata["features"]
                    ],
                    "Value": [submitted_inputs[feature] for feature in metadata["features"]],
                    "Unit": [
                        metadata["feature_specs"][feature]["unit"]
                        for feature in metadata["features"]
                    ],
                }
            )
            st.dataframe(summary, hide_index=True, width="stretch")


with exploration_tab:
    st.markdown(
        """
        <div class="hero">
          <h1>Data Exploration</h1>
          <p>Explore the cleaned paddy dataset, target distribution, and selected predictor values.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    exploration_data = load_exploration_data()
    overview_columns = st.columns(4)
    overview_columns[0].metric("Cleaned records", f"{len(exploration_data):,}")
    overview_columns[1].metric("Original variables", 45)
    overview_columns[2].metric("Selected predictors", len(metadata["features"]))
    overview_columns[3].metric("Target classes", len(metadata["class_labels"]))

    chart_columns = st.columns(2)
    with chart_columns[0]:
        st.markdown("#### Target Class Distribution")
        class_counts = (
            exploration_data["Paddy Yield Category"]
            .value_counts()
            .reindex(metadata["class_labels"], fill_value=0)
            .rename("Records")
        )
        st.bar_chart(class_counts)

    with chart_columns[1]:
        st.markdown("#### Selected Feature Distribution")
        selected_feature = st.selectbox(
            "Choose a predictor",
            metadata["features"],
            format_func=lambda feature: metadata["feature_specs"][feature]["label"],
        )
        feature_counts = (
            exploration_data[selected_feature]
            .value_counts()
            .sort_index()
            .rename("Records")
        )
        st.bar_chart(feature_counts)

    with st.expander("View descriptive statistics"):
        st.dataframe(
            exploration_data[metadata["features"]].describe().T.round(2),
            width="stretch",
        )


with performance_tab:
    st.markdown(
        """
        <div class="hero">
          <h1>Random Forest Model Performance</h1>
          <p>Evaluation results from the untouched stratified test set used in the modelling notebook.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    evaluation = metadata["evaluation"]
    performance_columns = st.columns(5)
    performance_columns[0].metric("Accuracy", f"{evaluation['accuracy']:.2%}")
    performance_columns[1].metric(
        "Weighted Precision", f"{evaluation['weighted_precision']:.2%}"
    )
    performance_columns[2].metric(
        "Weighted Recall", f"{evaluation['weighted_recall']:.2%}"
    )
    performance_columns[3].metric("Weighted F1", f"{evaluation['weighted_f1']:.2%}")
    performance_columns[4].metric("Macro F1", f"{evaluation['macro_f1']:.2%}")

    performance_detail_columns = st.columns([1.1, 1])
    with performance_detail_columns[0]:
        st.markdown("#### Confusion Matrix")
        confusion = pd.DataFrame(
            metadata["confusion_matrix"],
            index=[f"Actual {label}" for label in metadata["class_labels"]],
            columns=[f"Predicted {label}" for label in metadata["class_labels"]],
        )
        st.dataframe(confusion, width="stretch")

        st.markdown("#### Yield Class Definitions")
        class_table = pd.DataFrame(
            {
                "Class": metadata["class_labels"],
                "Paddy Yield Range": [
                    metadata["class_ranges"][label] for label in metadata["class_labels"]
                ],
            }
        )
        st.dataframe(class_table, hide_index=True, width="stretch")

    with performance_detail_columns[1]:
        st.markdown("#### Feature Importance")
        importance = pd.Series(metadata["feature_importance"], name="Importance")
        importance.index = [
            metadata["feature_specs"][feature]["label"] for feature in importance.index
        ]
        st.bar_chart(importance.sort_values(), horizontal=True)
        st.caption(
            "Feature importance describes the model's split contribution; it does not prove causation."
        )


with batch_tab:
    st.markdown(
        """
        <div class="hero">
          <h1>Batch Prediction</h1>
          <p>Upload multiple farm records and download their predicted yield levels in one CSV file.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### 1. Download the Input Template")
    template = pd.DataFrame(
        [
            {
                feature: metadata["feature_specs"][feature]["default"]
                for feature in metadata["features"]
            }
        ]
    )
    st.download_button(
        "Download CSV Template",
        data=template.to_csv(index=False).encode("utf-8"),
        file_name="paddywise_batch_template.csv",
        mime="text/csv",
    )

    st.markdown("#### 2. Upload Completed Farm Records")
    uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])
    if uploaded_file is not None:
        batch_data = pd.read_csv(uploaded_file)
        missing_features = [
            feature for feature in metadata["features"] if feature not in batch_data.columns
        ]
        if missing_features:
            st.error("Missing required columns: " + ", ".join(missing_features))
        elif batch_data[metadata["features"]].isna().any().any():
            st.error("The required predictor columns contain missing values.")
        else:
            batch_results = predict_frame(batch_data)
            st.success(f"Predicted {len(batch_results):,} farm record(s).")
            st.dataframe(batch_results.head(50), width="stretch")
            st.download_button(
                "Download Prediction Results",
                data=batch_results.to_csv(index=False).encode("utf-8"),
                file_name="paddywise_prediction_results.csv",
                mime="text/csv",
                type="primary",
            )


with about_tab:
    st.markdown(
        """
        <div class="hero">
          <h1>About PaddyWise</h1>
          <p>An academic machine-learning application for paddy production-level classification.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        ### Project Objective

        Given the characteristics and conditions of a farm, PaddyWise predicts the
        expected level of total paddy production: **Low, Moderate, High, or Very High**.

        ### Modelling Method

        - Algorithm: tuned Random Forest Classifier
        - Train-test split: 75% training and 25% testing
        - Validation: stratified five-fold cross-validation
        - Random state: 42
        - Selected inputs: 12 numerical farm and cultivation variables
        - Duplicate records removed before target creation and training

        ### Interpretation

        The model predicts a production category rather than an exact kilogram value.
        Results are most reliable for farm conditions similar to those represented in
        the training dataset. This application is intended for academic demonstration
        and should support, not replace, professional agronomic judgement.
        """
    )

st.caption("PaddyWise · BMDS2003 Data Science · Random Forest Classification")
