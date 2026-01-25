import streamlit as st
import pandas as pd
from huggingface_hub import hf_hub_download
import joblib
from sklearn.preprocessing import LabelEncoder
import numpy as np

# --- Configuration ---
MODEL_REPO_ID = "kuldeeptaiml/Tourism-Prediction-Model"
MODEL_FILENAME = "best_tourism_model_v1.joblib"
ORIGINAL_DATA_PATH = "hf://datasets/kuldeeptaiml/Tourism-Prediction-Analytics/tourism.csv"

# --- Load Model ---
@st.cache_resource
def load_model():
    """Downloads and loads the trained model from Hugging Face Hub."""
    model_path = hf_hub_download(repo_id=MODEL_REPO_ID, filename=MODEL_FILENAME)
    return joblib.load(model_path)

model = load_model()

# --- Load Original Data and Fit Encoders ---
@st.cache_resource
def load_data_and_fit_encoders():
    """
    Loads the original tourism dataset, cleans it, and fits LabelEncoders
    for categorical columns to ensure consistent encoding with training data.
    Also determines the exact feature order for model input.
    """
    df_original = pd.read_csv(ORIGINAL_DATA_PATH)

    # Drop columns that were not used as features during training
    if 'Unnamed: 0' in df_original.columns:
        df_original.drop(columns=['Unnamed: 0'], inplace=True)
    df_original.drop(columns=['CustomerID'], inplace=True)

    encoders = {}
    # These are the columns that were passed to LabelEncoder in train.py
    categorical_cols_for_initial_encoding = [
        'TypeofContact', 'Occupation', 'Gender', 'MaritalStatus',
        'ProductPitched', 'CityTier', 'Passport', 'OwnCar', 'Designation'
    ]

    for col in categorical_cols_for_initial_encoding:
        le = LabelEncoder() # Create a NEW LabelEncoder for each column

        if col in ['Passport', 'OwnCar']:
            # These are numeric (0 or 1) in the original dataset, but treated as categorical for encoding.
            # We want to show 'Yes'/'No' to the user and map back to 0/1 for encoding.
            original_values = df_original[col].dropna().unique().tolist()
            original_values.sort()
            display_options = ['No', 'Yes'] # User-friendly display corresponding to 0, 1
            value_map = {display_options[i]: original_values[i] for i in range(len(display_options))}

            le.fit(original_values) # Fit LabelEncoder on the original numeric values (0, 1)
            encoders[col] = {'encoder': le, 'display_options': display_options, 'value_map': value_map}

        elif col == 'CityTier':
            # These are numeric (1, 2, 3) in the original dataset, but treated as categorical for encoding.
            original_values = df_original[col].dropna().unique().tolist()
            original_values.sort()
            display_options = [f'Tier {x}' for x in original_values] # User-friendly display
            value_map = {display_options[i]: original_values[i] for i in range(len(display_options))}

            le.fit(original_values) # Fit LabelEncoder on the original numeric values (1, 2, 3)
            encoders[col] = {'encoder': le, 'display_options': display_options, 'value_map': value_map}
        else:
            # For other categorical columns (strings)
            original_values = df_original[col].dropna().unique().tolist()
            original_values.sort()

            le.fit(original_values) # Fit LabelEncoder on the original string values
            # Value map is identity for string categories
            encoders[col] = {'encoder': le, 'display_options': original_values, 'value_map': {v: v for v in original_values}}

    # Determine the exact order of features as expected by the trained model
    # This matches the columns of Xtrain/Xtest after dropping 'ProdTaken'
    feature_cols_in_order = [
        col for col in df_original.columns if col not in ['ProdTaken']
    ]

    return encoders, feature_cols_in_order

encoders_data, feature_cols_in_order = load_data_and_fit_encoders()

# --- Streamlit UI ---
st.set_page_config(layout="wide") # Use wide layout
st.title("Wellness Tourism Package Purchase Prediction")
st.write("""
This application predicts whether a customer will purchase the **Wellness Tourism Package**
based on their profile and interaction data.
Please enter the customer details below to get a prediction.
""")

# Store raw user inputs before encoding
input_raw_values = {}

# --- Input Widgets ---
# Use columns for a better layout
col1, col2, col3 = st.columns(3)

with col1:
    st.header("Personal Details")
    input_raw_values['Age'] = st.number_input("Age", min_value=18, max_value=100, value=30, step=1)

    selected_gender = st.selectbox("Gender", encoders_data['Gender']['display_options'])
    input_raw_values['Gender'] = encoders_data['Gender']['encoder'].transform([encoders_data['Gender']['value_map'][selected_gender]])[0]

    selected_maritalstatus = st.selectbox("Marital Status", encoders_data['MaritalStatus']['display_options'])
    input_raw_values['MaritalStatus'] = encoders_data['MaritalStatus']['encoder'].transform([encoders_data['MaritalStatus']['value_map'][selected_maritalstatus]])[0]

    selected_occupation = st.selectbox("Occupation", encoders_data['Occupation']['display_options'])
    input_raw_values['Occupation'] = encoders_data['Occupation']['encoder'].transform([encoders_data['Occupation']['value_map'][selected_occupation]])[0]

    selected_designation = st.selectbox("Designation", encoders_data['Designation']['display_options'])
    input_raw_values['Designation'] = encoders_data['Designation']['encoder'].transform([encoders_data['Designation']['value_map'][selected_designation]])[0]

    input_raw_values['MonthlyIncome'] = st.number_input("Monthly Income", min_value=5000.0, max_value=1000000.0, value=30000.0, step=1000.0)

with col2:
    st.header("Travel & Property Preferences")
    input_raw_values['NumberOfPersonVisiting'] = st.number_input("Number of Persons Visiting", min_value=1, max_value=10, value=2, step=1)

    selected_citytier = st.selectbox("City Tier", encoders_data['CityTier']['display_options'])
    input_raw_values['CityTier'] = encoders_data['CityTier']['encoder'].transform([encoders_data['CityTier']['value_map'][selected_citytier]])[0]

    input_raw_values['PreferredPropertyStar'] = st.number_input("Preferred Property Star", min_value=1, max_value=5, value=3, step=1)
    input_raw_values['NumberOfTrips'] = st.number_input("Number of Trips per Year", min_value=0, max_value=50, value=5, step=1)
    input_raw_values['NumberOfChildrenVisiting'] = st.number_input("Number of Children Visiting", min_value=0, max_value=5, value=0, step=1)

    selected_passport = st.selectbox("Has Passport?", encoders_data['Passport']['display_options'])
    input_raw_values['Passport'] = encoders_data['Passport']['encoder'].transform([encoders_data['Passport']['value_map'][selected_passport]])[0]

    selected_owncar = st.selectbox("Owns Car?", encoders_data['OwnCar']['display_options'])
    input_raw_values['OwnCar'] = encoders_data['OwnCar']['encoder'].transform([encoders_data['OwnCar']['value_map'][selected_owncar]])[0]

with col3:
    st.header("Interaction Details")
    selected_typeofcontact = st.selectbox("Type of Contact", encoders_data['TypeofContact']['display_options'])
    input_raw_values['TypeofContact'] = encoders_data['TypeofContact']['encoder'].transform([encoders_data['TypeofContact']['value_map'][selected_typeofcontact]])[0]

    input_raw_values['DurationOfPitch'] = st.number_input("Duration Of Pitch (minutes)", min_value=1.0, max_value=60.0, value=10.0, step=0.5)
    input_raw_values['PitchSatisfactionScore'] = st.number_input("Pitch Satisfaction Score (1-5)", min_value=1, max_value=5, value=3, step=1)
    selected_productpitched = st.selectbox("Product Pitched", encoders_data['ProductPitched']['display_options'])
    input_raw_values['ProductPitched'] = encoders_data['ProductPitched']['encoder'].transform([encoders_data['ProductPitched']['value_map'][selected_productpitched]])[0]
    input_raw_values['NumberOfFollowups'] = st.number_input("Number of Follow-ups", min_value=0, max_value=10, value=3, step=1)

st.markdown("---")

# --- Prediction Button ---
if st.button("Predict Purchase", type="primary"):
    # Create DataFrame with all features, ensuring correct order as per training data
    input_df_for_prediction = pd.DataFrame([input_raw_values], columns=feature_cols_in_order)

    prediction_raw = model.predict(input_df_for_prediction)[0]

    # Threshold for binary prediction (assuming 0.5 as the default threshold for a regression-like output)
    prediction_binary = 1 if prediction_raw > 0.5 else 0

    st.subheader("Prediction Result:")
    if prediction_binary == 1:
        st.success(f"**Customer is likely to purchase the Wellness Tourism Package!**")
        st.write(f"*(Confidence Score: {prediction_raw:.2f})*")
    else:
        st.info(f"**Customer is not likely to purchase the Wellness Tourism Package.**")
        st.write(f"*(Confidence Score: {prediction_raw:.2f})*")
