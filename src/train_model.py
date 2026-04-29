import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
import joblib
import os

def train_and_evaluate():
    # 1. Load Data
    df = pd.read_csv('data/student_data.csv')
    
    # 2. Split Features (X) and Target (y)
    X = df.drop('Final_Score', axis=1)
    y = df['Final_Score']
    
    # 3. Train/Test Split (80% training, 20% testing)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # 4. Initialize and Train Model
    print("Training Random Forest Model...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # 5. Evaluate Model
    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)
    
    print("\n📊 Model Evaluation Metrics:")
    print(f"Mean Absolute Error (MAE): {mae:.2f} points")
    print(f"R-Squared (R2): {r2:.2f} (Model explains {r2*100:.1f}% of the variance)")
    
    # 6. Save Model
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/rf_model.pkl')
    print("\n✅ Model saved to models/rf_model.pkl")

if __name__ == "__main__":
    train_and_evaluate()