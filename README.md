# 🛡️ FraudGuard AI: Real-Time Credit Card Fraud Detection System

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://fraudguard-ai-salah.streamlit.app/)
![Python](https://img.shields.io/badge/Python-3.12-blue.svg)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.6.1-orange.svg)

**FraudGuard AI** is an end-to-end machine learning web application designed to detect fraudulent credit card transactions in real time. Powered by a **Gradient Boosting Classifier** and deployed via **Streamlit**, the system evaluates incoming banking transactions and flags high-risk activities using an optimized probability threshold (`0.25`) to minimize false negatives in highly imbalanced financial data.

🔗 **Live Demo:** [Launch FraudGuard AI](https://fraudguard-ai-salah.streamlit.app/)

---

## 🚀 Key Features
- **Real-Time Transaction Scoring:** Evaluates individual or simulated live banking transactions and outputs instant fraud probability scores.
- **Imbalanced Data Optimization:** Uses a custom decision threshold (`0.25`) instead of the default `0.50` to prioritize catching fraudulent transactions (high Recall) while controlling false alarms.
- **End-to-End ML Pipeline:** Includes standardized feature scaling (`StandardScaler`), strict column alignment (`model_columns.pkl`), and serialized model inference (`joblib`).
- **Interactive Monitoring Dashboard:** Built with Streamlit for clean visualization of transaction risk status, confidence scores, and live demo simulations.

---

## 🛠️ Tech Stack
- **Language:** Python 3.12
- **Machine Learning:** Scikit-Learn (Gradient Boosting Classifier), NumPy, Pandas
- **Model Serialization:** Joblib
- **Frontend & Deployment:** Streamlit, Streamlit Community Cloud

---

## 📂 Project Structure
```text
├── app.py                                              # Streamlit dashboard & real-time inference logic
├── fraud_model.pkl                                     # Trained Gradient Boosting model
├── scaler.pkl                                          # Fitted StandardScaler for numerical features
├── model_columns.pkl                                   # Feature schema alignment list
├── live_transactions_demo.csv                          # Sample transaction stream for live simulation
├── Real_Time_Credit_Card_Fraud_Detection_System.ipynb  # EDA, preprocessing, model training & evaluation
└── requirements.txt                                    # Project dependencies


pip install -r requirements.txt

Run the Streamlit app:
streamlit run app.py

👨‍💻 Author
Salah Eldin — AI & Machine Learning Engineer

GitHub: @Salah-Eldin01



