import streamlit as st
import pandas as pd
import joblib


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="wide"
)


# ============================================================
# LOAD MODEL, SCALER & FEATURE COLUMNS
# ============================================================

@st.cache_resource
def load_files():

    model = joblib.load("car_price_prediction_model.pkl")
    scaler = joblib.load("standard_scaler.pkl")
    feature_columns = joblib.load("feature_columns.pkl")

    return model, scaler, feature_columns


model, scaler, feature_columns = load_files()


# ============================================================
# TITLE
# ============================================================

st.title("🚗 Car Price Prediction")

st.markdown(
    """
    ### Used Car Price Prediction using Machine Learning

    Enter the details of your car below to estimate its
    selling price using a trained **XGBoost Regression model**.
    """
)

st.divider()


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("🚗 Car Details")

st.sidebar.info(
    """
    This application uses a trained XGBoost regression model
    developed on a used-car dataset.
    
    The predicted price is displayed in **Indian Lakh (₹)**.
    """
)


# ============================================================
# INPUT SECTION
# ============================================================

col1, col2, col3 = st.columns(3)


# ============================================================
# COLUMN 1
# ============================================================

with col1:

    st.subheader("📅 Basic Information")

    year = st.number_input(
        "Manufacturing Year",
        min_value=1998,
        max_value=2019,
        value=2015,
        step=1
    )

    kilometers_driven = st.number_input(
        "Kilometers Driven",
        min_value=0,
        max_value=1000000,
        value=50000,
        step=1000
    )

    location = st.selectbox(
        "Location",
        [
            "Ahmedabad",
            "Bangalore",
            "Chennai",
            "Coimbatore",
            "Delhi",
            "Hyderabad",
            "Jaipur",
            "Kochi",
            "Kolkata",
            "Mumbai",
            "Pune"
        ]
    )


# ============================================================
# COLUMN 2
# ============================================================

with col2:

    st.subheader("⛽ Car Specifications")

    fuel_type = st.selectbox(
        "Fuel Type",
        [
            "CNG",
            "Diesel",
            "Electric",
            "LPG",
            "Petrol"
        ]
    )

    transmission = st.selectbox(
        "Transmission",
        [
            "Manual",
            "Automatic"
        ]
    )

    owner_type = st.selectbox(
        "Owner Type",
        [
            "First",
            "Fourth & Above",
            "Second",
            "Third"
        ]
    )


# ============================================================
# COLUMN 3
# ============================================================

with col3:

    st.subheader("⚙️ Engine Details")

    mileage = st.number_input(
        "Mileage",
        min_value=0.0,
        max_value=100.0,
        value=18.0,
        step=0.1
    )

    engine = st.number_input(
        "Engine (CC)",
        min_value=500.0,
        max_value=8000.0,
        value=1500.0,
        step=50.0
    )

    power = st.number_input(
        "Power (bhp)",
        min_value=10.0,
        max_value=1000.0,
        value=100.0,
        step=1.0
    )

    seats = st.number_input(
        "Number of Seats",
        min_value=1.0,
        max_value=10.0,
        value=5.0,
        step=1.0
    )


st.divider()


# ============================================================
# PREDICTION BUTTON
# ============================================================

predict_button = st.button(
    "🔮 Predict Car Price",
    use_container_width=True
)


# ============================================================
# PREDICTION
# ============================================================

if predict_button:

    try:

        # ----------------------------------------------------
        # CREATE BASIC INPUT DATAFRAME
        # ----------------------------------------------------

        input_data = pd.DataFrame({

            "Year": [year],

            "Kilometers_Driven": [
                kilometers_driven
            ],

            "Transmission": [
                0 if transmission == "Manual" else 1
            ],

            "Mileage": [
                mileage
            ],

            "Engine": [
                engine
            ],

            "Power": [
                power
            ],

            "Seats": [
                seats
            ]

        })


        # ----------------------------------------------------
        # CREATE LOCATION ONE-HOT FEATURES
        # ----------------------------------------------------

        location_columns = [
            "Location_Ahmedabad",
            "Location_Bangalore",
            "Location_Chennai",
            "Location_Coimbatore",
            "Location_Delhi",
            "Location_Hyderabad",
            "Location_Jaipur",
            "Location_Kochi",
            "Location_Kolkata",
            "Location_Mumbai",
            "Location_Pune"
        ]

        for column in location_columns:

            input_data[column] = 0

        input_data[f"Location_{location}"] = 1


        # ----------------------------------------------------
        # CREATE FUEL TYPE ONE-HOT FEATURES
        # ----------------------------------------------------

        fuel_columns = [
            "Fuel_Type_CNG",
            "Fuel_Type_Diesel",
            "Fuel_Type_Electric",
            "Fuel_Type_LPG",
            "Fuel_Type_Petrol"
        ]

        for column in fuel_columns:

            input_data[column] = 0

        input_data[f"Fuel_Type_{fuel_type}"] = 1


        # ----------------------------------------------------
        # CREATE OWNER TYPE ONE-HOT FEATURES
        # ----------------------------------------------------

        owner_columns = [
            "Owner_Type_First",
            "Owner_Type_Fourth & Above",
            "Owner_Type_Second",
            "Owner_Type_Third"
        ]

        for column in owner_columns:

            input_data[column] = 0

        input_data[f"Owner_Type_{owner_type}"] = 1


        # ----------------------------------------------------
        # ENSURE EXACT TRAINING FEATURE ORDER
        # ----------------------------------------------------

        input_data = input_data.reindex(
            columns=feature_columns,
            fill_value=0
        )


        # ----------------------------------------------------
        # SCALE INPUT
        # ----------------------------------------------------

        input_scaled = scaler.transform(input_data)


        # ----------------------------------------------------
        # PREDICT
        # ----------------------------------------------------

        prediction = model.predict(input_scaled)[0]


        # ----------------------------------------------------
        # DISPLAY RESULT
        # ----------------------------------------------------

        st.success(
            "Prediction completed successfully! 🎉"
        )

        st.subheader("💰 Estimated Car Price")

        st.metric(
            label="Predicted Selling Price",
            value=f"₹ {prediction:.2f} Lakh"
        )


        # ----------------------------------------------------
        # CAR SUMMARY
        # ----------------------------------------------------

        st.divider()

        st.subheader("📋 Car Details")

        summary_col1, summary_col2, summary_col3 = st.columns(3)

        with summary_col1:

            st.write(
                f"**Manufacturing Year:** {year}"
            )

            st.write(
                f"**Kilometers Driven:** "
                f"{kilometers_driven:,}"
            )

            st.write(
                f"**Location:** {location}"
            )

        with summary_col2:

            st.write(
                f"**Fuel Type:** {fuel_type}"
            )

            st.write(
                f"**Transmission:** {transmission}"
            )

            st.write(
                f"**Owner Type:** {owner_type}"
            )

        with summary_col3:

            st.write(
                f"**Mileage:** {mileage}"
            )

            st.write(
                f"**Engine:** {engine:.0f} CC"
            )

            st.write(
                f"**Power:** {power:.0f} bhp"
            )

            st.write(
                f"**Seats:** {int(seats)}"
            )


    except Exception as e:

        st.error(
            "An error occurred while making the prediction."
        )

        st.exception(e)


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "🚗 Car Price Prediction | XGBoost Regression | Machine Learning"
)