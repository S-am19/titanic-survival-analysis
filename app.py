import streamlit as st
import pickle
import numpy as np
import base64

def set_bg(image_file):
    with open(image_file, "rb") as img:
        encoded = base64.b64encode(img.read()).decode()

    bg_style = f"""
    <style>
    .stApp {{
        background-image: linear-gradient(rgba(0,0,0,0.6), rgba(0,0,0,0.6)),
        url("data:image/jpg;base64,{encoded}");
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }}
    </style>
    """

    st.markdown(bg_style, unsafe_allow_html=True)

set_bg("titanic.jpg")

# Load trained model
model = pickle.load(open("titanic_model.pkl", "rb"))

# Page title
st.title("Titanic Survival Prediction")
st.write("Machine Learning model predicting survival probability of Titanic passengers.")

st.write("### Enter Passenger Details")

# User Inputs
pclass = st.selectbox("Passenger Class", [1, 2, 3])

sex_option = st.radio("Select Sex:", ['Male', 'Female'])
sex = 0 if sex_option == "Male" else 1

age = st.slider("Age", 0, 80, 25)

fare = st.slider("Fare", 0, 500, 50)

sibsp = st.number_input("Number of Siblings/Spouses", 0, 10)

parch = st.number_input("Number of Parents/Children", 0, 10)

# Prediction Button
if st.button("Predict Survival"):

    # Feature engineering (same as training)
    family_size = sibsp + parch
    is_alone = 1 if family_size == 0 else 0

    # Model input
    features = np.array([[pclass, sex, age, fare, sibsp, parch, family_size, is_alone]])

    # Prediction
    prediction = model.predict(features)
    probability = model.predict_proba(features)

    survival_prob = round(probability[0][1] * 100, 2)

    st.info(f"Survival Probability: {survival_prob}%")

    # Result
    if prediction[0] == 1:
        st.success("Passenger is likely to SURVIVE")
    else:
        st.error("Passenger is unlikely to survive")