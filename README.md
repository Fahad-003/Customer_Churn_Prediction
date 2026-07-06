# 📊 Customer Churn Prediction using XGBoost

An end-to-end Machine Learning project that predicts whether a telecom customer is likely to **churn** or **stay** based on customer demographics, subscribed services, contract information, and billing details.

The project demonstrates the complete Machine Learning workflow including data preprocessing, exploratory data analysis (EDA), feature engineering, model selection, hyperparameter tuning, evaluation, and deployment using **Streamlit**.

---

## 🚀 Project Demo

**Live Application:** *(Add your Streamlit deployment link here)*

Example:

https://customer-churn-prediction.streamlit.app

---

## 📖 Overview

Customer churn is one of the most important business challenges in the telecom industry. Identifying customers who are likely to leave enables companies to take proactive retention measures, reducing customer loss and increasing long-term revenue.

This project uses **XGBoost**, a powerful gradient boosting algorithm, to accurately predict customer churn and provides an interactive web application for real-time predictions.

---

## 📂 Dataset

**Dataset:** IBM Telco Customer Churn Dataset (7,043 customer records)

The dataset contains information about telecom customers including:

- Customer Demographics
- Customer Tenure
- Phone Services
- Internet Services
- Contract Type
- Payment Method
- Monthly Charges
- Total Charges
- Churn Status

**Target Variable**

- Churn
  - Yes
  - No

---

## 🛠️ Technologies Used

**Programming Language**
- Python

**Libraries**
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- Joblib

**Deployment**
- Streamlit

---

## 📋 Project Workflow

1. Data Cleaning
2. Exploratory Data Analysis (EDA)
3. Feature Engineering
4. Feature Encoding
5. Feature Scaling
6. Model Training
7. Hyperparameter Tuning
8. Model Evaluation
9. Model Saving
10. Model Testing
11. Streamlit Deployment

---

## 🔍 Feature Engineering

To improve predictive performance, the following features were engineered:

- **AverageCharge** – Average monthly spending calculated from TotalCharges and Tenure.
- **LongTermCustomer** – Binary feature indicating customers with tenure of at least 24 months.
- **HighBill** – Indicates customers whose monthly charges exceed the dataset median.
- **NumServices** – Total number of subscribed telecom services.

---

## 🤖 Machine Learning Models Evaluated

The following classification models were trained and compared:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Support Vector Classifier
- XGBoost Classifier ✅ (Selected)

The final model was selected based on overall classification performance.

---

## 📊 Model Performance

The XGBoost Classifier achieved the best overall performance among the evaluated models.

| Metric | Score |
|---------|-------|
| Accuracy | 0.7619 |
| Precision | 0.5358 |
| Recall | 0.7807 |
| F1-Score | 0.6355 |
| ROC-AUC | 0.8415 |

---

## 💻 Streamlit Application Features

The deployed application allows users to:

- Enter customer information
- Predict customer churn
- View churn probability
- View customer risk level
- Review prediction summary

---

## 📸 Application Preview

### Home Page

![Home Page](images/home.jpg)

---

### Prediction Result

![Prediction Result](images/prediction.jpg)

---

## 📁 Project Structure

```
Customer_Churn_Project/
│
├── app.py
├── requirements.txt
├── README.md
│
├── data/
|   └── data.txt
│   └── Telco_Customer_Churn.csv
│
├── models/
│   ├── customer_churn_xgboost_model.pkl
│   ├── model_features.pkl
│   └── model_scaler.pkl
│
├── notebooks/
│   └── churn_analysis.ipynb
│
└── images/
    ├── home.png
    └── prediction.png
```

---

## ⚙️ Installation

### Clone the repository

```bash
git clone https://github.com/Fahad-003/Customer_Churn_Project
```

### Navigate to the project folder

```bash
cd Customer_Churn_Project
```

### Install dependencies

```bash
pip install -r requirements.txt
```

### Launch the Streamlit application

```bash
py -m streamlit run app.py
```

---

## 🎯 Business Value

This solution enables telecom companies to:

- Identify customers with a high likelihood of churn.
- Support targeted customer retention campaigns.
- Improve customer satisfaction through proactive engagement.
- Reduce customer acquisition costs.
- Enhance long-term business profitability.

---


## 👨‍💻 Author

**Fahad Rizvi**

GitHub: https://github.com/Fahad-003

LinkedIn: https://linkedin.com/in/fahadrizvi1

---

If you have any feedback or suggestions, feel free to connect with me.
