import streamlit as st
import pandas as pd
import joblib
import re

st.set_page_config(
    page_title="Vehicle Maintenance Prediction",
    page_icon="🚗",
    layout="wide"
)

# Load model and feature information
model = joblib.load("vehicle_model.pkl")
features = joblib.load("features.pkl")
defaults = joblib.load("numerical_defaults.pkl")

st.title("🚗 Vehicle Maintenance Prediction")

st.write(
    "Predict vehicle repair risk within the defined "
    "48-time-step window."
)

# Separate columns
numerical_cols = [
    col for col in features
    if not col.startswith("Spec_")
]

categorical_cols = [
    col for col in features
    if col.startswith("Spec_")
]

# Initialize inputs
input_data = {col: 0 for col in features}

# Numerical inputs
st.header("🔢 Numerical Features")

with st.expander("Enter Numerical Values", expanded=True):

    col1, col2, col3 = st.columns(3)

    for i, feature in enumerate(numerical_cols):

        with [col1, col2, col3][i % 3]:

            input_data[feature] = st.number_input(
                feature,
                value=float(defaults.get(feature, 0.0)),
                key=feature
            )


# Categorical inputs
st.header("⚙️ Vehicle Specifications")

# Group categorical columns
spec_groups = {}

for feature in categorical_cols:

    match = re.fullmatch(
        r"(Spec_\d+)_Cat(\d+)",
        feature
    )

    if match:

        group = match.group(1)
        category = f"Cat{match.group(2)}"

        spec_groups.setdefault(group, {})[
            category
        ] = feature


with st.expander("Select Vehicle Specifications", expanded=True):

    col1, col2 = st.columns(2)

    for i, (group, categories) in enumerate(spec_groups.items()):

        with [col1, col2][i % 2]:

            selected = st.selectbox(
                group,
                list(categories.keys()),
                key=group
            )

            input_data[categories[selected]] = 1


# Predict
if st.button("Predict Maintenance", type="primary"):

    input_df = pd.DataFrame([input_data])

    input_df = input_df.reindex(
        columns=features,
        fill_value=0
    )

    prediction = model.predict(input_df)[0]

    if prediction == 1:

        st.error(
            "⚠️ Vehicle repair predicted"
        )

    else:

        st.success(
            "✅ No vehicle repair predicted"
        )

    if hasattr(model, "predict_proba"):

        probabilities = model.predict_proba(input_df)[0]

        classes = list(model.classes_)

        if 1 in classes:

            probability = probabilities[classes.index(1)]

            st.metric(
                "Repair Probability",
                f"{probability * 100:.2f}%"
            )