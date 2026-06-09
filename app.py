import pickle
import pandas as pd
import streamlit as st

# Page settings
st.set_page_config(
    page_title="Digital Twin AI",
    page_icon="🧠",
    layout="wide"
)

# Custom CSS for brighter design
st.markdown("""
<style>
.main-title {
    text-align: center;
    color: #ff7b00;           /* bright orange */
    font-size: 42px;
    font-weight: 800;
    margin-bottom: 0px;
}
.subtitle {
    text-align: center;
    color: #00838f;           /* teal */
    font-size: 18px;
    margin-top: 0px;
    margin-bottom: 25px;
}
.card {
    background-color: #e0f7fa; /* light cyan */
    padding: 20px;
    border-radius: 15px;
    box-shadow: 0px 4px 15px rgba(0,0,0,0.1);
    border: 1px solid #80deea; /* brighter border */
}
.result-box {
    background-color: #ffffff;
    padding: 20px;
    border-radius: 15px;
    border-left: 6px solid #ff7b00; /* bright orange accent */
    box-shadow: 0px 4px 15px rgba(0,0,0,0.1);
}
.big-number {
    font-size: 28px;
    font-weight: bold;
    color: #00b0ff;           /* bright blue */
}
.small-text {
    color: #006064;           /* dark teal */
    font-size: 14px;
}
</style>
""", unsafe_allow_html=True)

def predict_screen_time_and_mood(
    sleep_hours,
    workout_min,
    journaling,
    reading_min,
    daily_expense,
    scaler_path,
    screen_model_path,
    mood_model_path,
):
    try:
        with open(scaler_path, "rb") as f:
            scaler = pickle.load(f)

        with open(screen_model_path, "rb") as f:
            screen_model = pickle.load(f)

        with open(mood_model_path, "rb") as f:
            mood_model = pickle.load(f)

        journaling_flag = 1 if journaling.upper() == "Y" else 0

        x_new = pd.DataFrame({
            "Sleep_Hours": [sleep_hours],
            "Workout_Duration_Min": [workout_min],
            "Journaling_Flag": [journaling_flag],
            "Reading_Min": [reading_min],
            "Daily_Expense (RM)": [daily_expense],
        })

        x_new_scaled = scaler.transform(x_new)

        screen_pred = screen_model.predict(x_new_scaled)[0]
        mood_pred = mood_model.predict(x_new_scaled)[0]

        return float(screen_pred), float(mood_pred)

    except Exception as e:
        st.error(f"Error during prediction: {str(e)}")
        return None, None

# Header
st.markdown('<h1 class="main-title">Digital Twin AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Virtual replica for predicting screen time and mood</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("About This App")
    st.write("This app uses past personal behavior to predict how that person may behave later in terms of screen time and mood. showing how changing everyday choices impacts your overall well-being:")
    st.write("• Screen Time Hours")
    st.write("• Mood Score")
    st.write("It is a small example of a digital twin model.")
    st.info("Enter today\'s habits and get predicted values.")

# Main layout
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Enter Your Daily Data")

    sleep_hours = st.number_input("Sleep Hours", min_value=0.0, step=0.1, value=7.0)
    workout_min = st.number_input("Workout Duration (minutes)", min_value=0.0, step=5.0, value=30.0)
    journaling = st.text_input("Journaling (Y/N)", value="Y", max_chars=1)
    reading_min = st.number_input("Reading Minutes", min_value=0.0, step=5.0, value=20.0)
    daily_expense = st.number_input("Daily Expense (RM)", min_value=0.0, step=1.0, value=20.0)

    predict_button = st.button("Predict Now")
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.subheader("Prediction Result")

    if predict_button:
        scaler_path = "Notebook/scaler.pkl"
        screen_model_path = "Notebook/screen_model.pkl"
        mood_model_path = "Notebook/mood_model.pkl"

        screen_value, mood_value = predict_screen_time_and_mood(
            sleep_hours,
            workout_min,
            journaling,
            reading_min,
            daily_expense,
            scaler_path,
            screen_model_path,
            mood_model_path,
        )

        if screen_value is not None and mood_value is not None:
            st.success("Prediction Successful!")

            st.markdown(
                f"""
                <div class="result-box">
                    <p class="small-text">Predicted Screen Time</p>
                    <div class="big-number">{screen_value:.2f} hours</div>
                    <p class="small-text">Predicted Mood Score</p>
                    <div class="big-number">{mood_value:.2f} / 10</div>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.progress(min(max(mood_value / 10, 0), 1))
        else:
            st.error("Prediction failed. Check input values and model files.")
    else:
        st.info("Fill the form and click Predict Now.")
    st.markdown('</div>', unsafe_allow_html=True)