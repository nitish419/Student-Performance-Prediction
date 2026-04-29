import pandas as pd
import joblib

def predict_performance(study_hours, attendance, previous_grade, extracurricular):
    # Load the trained model
    try:
        model = joblib.load('models/rf_model.pkl')
    except FileNotFoundError:
        print("❌ Model not found. Please run train_model.py first.")
        return

    # Create a DataFrame for the new student
    new_student = pd.DataFrame({
        'Study_Hours_Per_Week': [study_hours],
        'Attendance_Percentage': [attendance],
        'Previous_Term_Grade': [previous_grade],
        'Extracurricular_Activities': [extracurricular]
    })

    # Make Prediction
    prediction = model.predict(new_student)[0]
    
    print("\n🧑‍🎓 --- New Student Prediction ---")
    print(f"Inputs: {study_hours} hrs/week | {attendance}% attendance | {previous_grade} past grade | Extra: {'Yes' if extracurricular==1 else 'No'}")
    print(f"🎯 Predicted Final Score: {prediction:.1f} / 100")

if __name__ == "__main__":
    # Test cases
    predict_performance(study_hours=8, attendance=95, previous_grade=88, extracurricular=1) # Strong student
    predict_performance(study_hours=2, attendance=60, previous_grade=55, extracurricular=0) # Weak student