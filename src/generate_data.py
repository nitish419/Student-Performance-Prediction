import pandas as pd
import numpy as np
import os

def create_synthetic_data(num_students=1000):
    np.random.seed(42)
    
    # Generate features
    study_hours = np.random.uniform(1, 10, num_students)
    attendance = np.random.uniform(50, 100, num_students)
    previous_grades = np.random.uniform(40, 100, num_students)
    extracurricular = np.random.choice([0, 1], num_students) # 0: No, 1: Yes
    
    # Generate Target Variable (Final Score) with some realistic noise
    # Formula assumes studying, attendance, and past grades positively impact the final score
    noise = np.random.normal(0, 5, num_students)
    final_scores = (study_hours * 2.5) + (attendance * 0.3) + (previous_grades * 0.4) + (extracurricular * 3) + noise
    
    # Cap scores at 100
    final_scores = np.clip(final_scores, 0, 100)
    
    # Create DataFrame
    df = pd.DataFrame({
        'Study_Hours_Per_Week': study_hours.round(1),
        'Attendance_Percentage': attendance.round(1),
        'Previous_Term_Grade': previous_grades.round(1),
        'Extracurricular_Activities': extracurricular,
        'Final_Score': final_scores.round(1)
    })
    
    # Save to CSV
    os.makedirs('data', exist_ok=True)
    df.to_csv('data/student_data.csv', index=False)
    print("✅ Synthetic dataset created at data/student_data.csv")

if __name__ == "__main__":
    create_synthetic_data()