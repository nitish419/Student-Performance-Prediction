import streamlit as st
import pandas as pd
import joblib
import os

# --- Page Configuration ---
st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="centered"
)

# --- Load Model ---
# We use st.cache_resource so the model loads only once, making the app much faster
@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), '..', 'models', 'rf_model.pkl')
    try:
        return joblib.load(model_path)
    except FileNotFoundError:
        return None

model = load_model()

# --- App UI ---
st.title("🎓 Student Performance Predictor")
st.markdown("""
Welcome to the predictive analytics dashboard! Adjust the student's metrics below to simulate and predict their final exam score using our trained Random Forest model.
""")
st.divider()

if model is None:
    st.error("🚨 Model not found! Please run `src/train_model.py` first to generate the `rf_model.pkl` file.")
else:
    st.header("📊 Input Student Metrics")
    
    # Create two columns for a cleaner layout
    col1, col2 = st.columns(2)
    
    with col1:
        study_hours = st.slider("Study Hours (per week)", min_value=0.0, max_value=15.0, value=5.0, step=0.5)
        attendance = st.slider("Attendance Percentage (%)", min_value=0.0, max_value=100.0, value=80.0, step=1.0)
        
    with col2:
        previous_grade = st.slider("Previous Term Grade (0-100)", min_value=0.0, max_value=100.0, value=75.0, step=1.0)
        extra_activity = st.radio("Participates in Extracurriculars?", options=["Yes", "No"])
    
    # Convert radio button to binary feature for the model
    extra_binary = 1 if extra_activity == "Yes" else 0
    
    st.divider()
    
    # --- Prediction Logic ---
    if st.button("🚀 Predict Final Score", type="primary", use_container_width=True):
        # 1. Format the inputs into a DataFrame exactly as the model expects
        input_data = pd.DataFrame({
            'Study_Hours_Per_Week': [study_hours],
            'Attendance_Percentage': [attendance],
            'Previous_Term_Grade': [previous_grade],
            'Extracurricular_Activities': [extra_binary]
        })
        
        # 2. Make Prediction
        with st.spinner("Analyzing data..."):
            prediction = model.predict(input_data)[0]
        
        # 3. Display Results
        st.subheader("🎯 Prediction Result")
        
        # Determine color/feedback based on score
        if prediction >= 80:
            st.success(f"Expected Final Score: {prediction:.1f} / 100")
            st.balloons()
            st.markdown("**Status:** Excellent! This student is on track for top marks.")
        elif prediction >= 50:
            st.warning(f"Expected Final Score: {prediction:.1f} / 100")
            st.markdown("**Status:** Average. Some focused studying could improve this score.")
        else:
            st.error(f"Expected Final Score: {prediction:.1f} / 100")
            st.markdown("**Status:** At Risk. Academic intervention recommended.")