# 🎓 Student Performance Prediction System

## 📌 Project Overview
This project is an end-to-end Machine Learning pipeline designed to predict student academic performance based on study habits, attendance, and past academic history. It simulates an industry-standard EdTech analytics workflow to identify at-risk students and allow for personalized educational interventions.

## 🚀 Technologies Used
- **Language:** Python
- **Libraries:** Pandas, NumPy, Scikit-Learn
- **Algorithm:** Random Forest Regressor

## ⚙️ Architecture
1. **Data Generation:** Synthetic data simulating real-world academic distributions.
2. **Preprocessing:** Data cleaning and train/test splitting.
3. **Modeling:** Random Forest mapping feature vectors to performance scores.
4. **Inference:** Command-line prediction tool for new student profiles.

## 🛠️ How to Run
1. Clone the repo.
2. Install dependencies: `pip install -r requirements.txt`
3. Generate data: `python src/generate_data.py`
4. Train model: `python src/train_model.py`
5. Get predictions: `python src/predict.py`

## 📊 Results
- Achieved high $R^2$ accuracy identifying key predictive features (Study Hours being the dominant factor).