
import streamlit as st
import pandas as pd
import joblib


MODEL_PATH = (
    "tourism_project/deployment/"
    "best_tourism_model.joblib"
)


st.set_page_config(
    page_title="Tourism Package Purchase Prediction",
    page_icon="✈️",
    layout="centered",
)


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


model = load_model()


st.title("Tourism Package Purchase Prediction")
st.write(
    "Enter customer details to estimate the probability "
    "of purchasing the tourism package."
)


with st.form("prediction_form"):

    Age = st.number_input(
        "Age",
        min_value=18,
        max_value=100,
        value=35,
    )

    TypeofContact = st.selectbox(
        "Type of Contact",
        ["Self Enquiry", "Company Invited"],
    )

    CityTier = st.selectbox(
        "City Tier",
        [1, 2, 3],
    )

    DurationOfPitch = st.number_input(
        "Duration of Pitch",
        min_value=0,
        value=10,
    )

    Occupation = st.selectbox(
        "Occupation",
        ["Salaried", "Small Business", "Large Business", "Free Lancer"],
    )

    Gender = st.selectbox(
        "Gender",
        ["Male", "Female"],
    )

    NumberOfPersonVisiting = st.number_input(
        "Number of Persons Visiting",
        min_value=1,
        value=2,
    )

    NumberOfFollowups = st.number_input(
        "Number of Followups",
        min_value=0,
        value=3,
    )

    ProductPitched = st.selectbox(
        "Product Pitched",
        ["Basic", "Deluxe", "Standard", "Super Deluxe", "King"],
    )

    PreferredPropertyStar = st.selectbox(
        "Preferred Property Star",
        [3, 4, 5],
    )

    MaritalStatus = st.selectbox(
        "Marital Status",
        ["Single", "Married", "Divorced"],
    )

    NumberOfTrips = st.number_input(
        "Number of Trips",
        min_value=0,
        value=2,
    )

    Passport = st.selectbox(
        "Passport",
        [0, 1],
    )

    PitchSatisfactionScore = st.selectbox(
        "Pitch Satisfaction Score",
        [1, 2, 3, 4, 5],
    )

    OwnCar = st.selectbox(
        "Own Car",
        [0, 1],
    )

    NumberOfChildrenVisiting = st.number_input(
        "Number of Children Visiting",
        min_value=0,
        value=0,
    )

    Designation = st.selectbox(
        "Designation",
        [
            "Manager",
            "Executive",
            "Senior Manager",
            "AVP",
            "VP",
        ],
    )

    MonthlyIncome = st.number_input(
        "Monthly Income",
        min_value=0.0,
        value=25000.0,
    )

    submitted = st.form_submit_button(
        "Predict Purchase"
    )


if submitted:

    customer = pd.DataFrame([{
        "Age": Age,
        "TypeofContact": TypeofContact,
        "CityTier": CityTier,
        "DurationOfPitch": DurationOfPitch,
        "Occupation": Occupation,
        "Gender": Gender,
        "NumberOfPersonVisiting": NumberOfPersonVisiting,
        "NumberOfFollowups": NumberOfFollowups,
        "ProductPitched": ProductPitched,
        "PreferredPropertyStar": PreferredPropertyStar,
        "MaritalStatus": MaritalStatus,
        "NumberOfTrips": NumberOfTrips,
        "Passport": Passport,
        "PitchSatisfactionScore": PitchSatisfactionScore,
        "OwnCar": OwnCar,
        "NumberOfChildrenVisiting": NumberOfChildrenVisiting,
        "Designation": Designation,
        "MonthlyIncome": MonthlyIncome,
    }])


    probability = model.predict_proba(
        customer
    )[0, 1]

    prediction = int(
        probability >= 0.50
    )


    st.subheader("Prediction")

    if prediction == 1:
        st.success(
            "Customer is predicted to purchase the package."
        )
    else:
        st.info(
            "Customer is predicted not to purchase the package."
        )

    st.metric(
        "Purchase Probability",
        f"{probability:.2%}",
    )
