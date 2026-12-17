"""Streamlit web app for educational Titanic survival probability prediction."""

import math
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
DEFAULT_FEATURES = ["pclass", "sex", "age", "fare"]
DEFAULT_SEX_ENCODING = {"female": 1, "male": 0}
CLASS_LABELS = {
    1: "1st Class (Upper)",
    2: "2nd Class (Middle)",
    3: "3rd Class (Lower)",
}


@st.cache_resource
def load_model_bundle(model_path: str) -> dict:
    """Load and cache the saved model bundle from disk."""
    loaded = joblib.load(model_path)
    if isinstance(loaded, dict) and "model" in loaded:
        return loaded
    return {
        "model": loaded,
        "features": DEFAULT_FEATURES,
        "sex_encoding": DEFAULT_SEX_ENCODING,
    }


def validate_inputs(pclass: int, sex: str, age: float, fare: float) -> list[str]:
    """Return user-friendly validation errors if any passenger input is out of range."""
    errors: list[str] = []
    if pclass not in (1, 2, 3):
        errors.append("Ticket class must be 1, 2, or 3.")
    if sex not in DEFAULT_SEX_ENCODING:
        errors.append("Sex selection must be either 'female' or 'male'.")
    if not isinstance(age, (int, float)) or not math.isfinite(age) or not (0 < age <= 80):
        errors.append("Age must be a valid number between 1 and 80 years.")
    if not isinstance(fare, (int, float)) or not math.isfinite(fare) or not (0 <= fare <= 550):
        errors.append("Fare must be a valid amount between 0 and 550.")
    return errors


def build_feature_row(
    pclass: int,
    sex: str,
    age: float,
    fare: float,
    features: list[str],
    sex_encoding: dict[str, int],
) -> pd.DataFrame:
    """Build a single-row DataFrame matching the training feature order."""
    values_by_feature = {
        "pclass": int(pclass),
        "sex": int(sex_encoding[sex]),
        "age": float(age),
        "fare": float(fare),
    }
    ordered_row = [[values_by_feature[col] for col in features]]
    return pd.DataFrame(ordered_row, columns=features)


def main() -> None:
    """Render the Streamlit interface and handle predictions."""
    st.set_page_config(
        page_title="Titanic Survival Predictor",
        page_icon="🚢",
        layout="centered",
    )

    st.title("Titanic Survival Predictor")
    st.write(
        "Adjust the passenger ticket and demographic details below to explore "
        "how a historical machine learning model estimates survival probability. "
        "No personal data is collected or stored."
    )

    if not MODEL_PATH.is_file():
        st.warning(
            "Model file (`model.joblib`) was not found. "
            "Please run `python train_model.py` first to generate it."
        )

    with st.container(border=True):
        st.subheader("Passenger Details")
        col_left, col_right = st.columns(2)

        with col_left:
            pclass = st.selectbox(
                "Ticket Class",
                options=[1, 2, 3],
                index=2,
                format_func=lambda c: CLASS_LABELS[c],
                help="Passenger cabin class (1st = Upper, 2nd = Middle, 3rd = Lower).",
            )
            sex = st.radio(
                "Passenger Sex",
                options=["female", "male"],
                format_func=str.capitalize,
                horizontal=True,
            )

        with col_right:
            age = st.slider(
                "Age (years)",
                min_value=1,
                max_value=80,
                value=28,
                step=1,
            )
            fare = st.slider(
                "Ticket Fare (1912 £)",
                min_value=0,
                max_value=515,
                value=32,
                step=1,
            )

    if st.button("Predict Survival", type="primary", use_container_width=True):
        validation_errors = validate_inputs(pclass, sex, age, fare)
        if validation_errors:
            for err in validation_errors:
                st.error(err)
            st.stop()

        if not MODEL_PATH.is_file():
            load_model_bundle.clear()
            st.error(
                "Unable to find `model.joblib`. "
                "Please train the model by running `python train_model.py` and try again."
            )
            st.stop()

        try:
            bundle = load_model_bundle(str(MODEL_PATH))
        except FileNotFoundError:
            st.error(
                "Unable to find `model.joblib`. "
                "Please train the model by running `python train_model.py` and try again."
            )
            st.stop()
        except Exception:
            st.error(
                "The saved model file could not be loaded. "
                "Try regenerating `model.joblib` with `python train_model.py`."
            )
            st.stop()

        model = bundle["model"]
        features = bundle.get("features", DEFAULT_FEATURES)
        sex_encoding = bundle.get("sex_encoding", DEFAULT_SEX_ENCODING)

        try:
            input_row = build_feature_row(
                pclass=pclass,
                sex=sex,
                age=age,
                fare=fare,
                features=features,
                sex_encoding=sex_encoding,
            )
            probabilities = model.predict_proba(input_row)[0]
            classes = list(getattr(model, "classes_", [0, 1]))
            survived_idx = classes.index(1) if 1 in classes else 1
            survival_chance = float(probabilities[survived_idx])
        except (KeyError, ValueError, TypeError):
            st.error(
                "The inputs could not be matched to the saved model format. "
                "Please check your selections or re-train `model.joblib`."
            )
            st.stop()

        outcome_label = "Likely Survived" if survival_chance >= 0.5 else "Likely Did Not Survive"
        st.metric(
            label="Estimated Survival Probability",
            value=f"{survival_chance:.1%}",
            delta=outcome_label,
        )
        st.progress(min(max(survival_chance, 0.0), 1.0))

    st.caption(
        "Model info: Decision Tree Classifier (max_depth=4) trained on the historical "
        "1912 Titanic passenger dataset (seaborn). Built for educational purposes only — "
        "not real-world or medical/safety advice."
    )


if __name__ == "__main__":
    main()
