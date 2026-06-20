# AI Personal Finance Advisor

An AI-powered personal finance analytics application that helps users analyse bank transaction data, categorise expenses, identify unusual spending behaviour, and generate smart savings recommendations.

This project combines Natural Language Processing (NLP), Machine Learning, Explainable AI (XAI), anomaly detection concepts, forecasting, and an interactive Streamlit dashboard to support better financial decision-making.

---

## Project Overview

Traditional expense trackers usually show past transactions but provide limited insight into spending behaviour. This project aims to go further by using AI and data analytics to classify transactions, analyse expense patterns, highlight unusual spending, and recommend potential savings opportunities.

The system is designed as a decision-support tool and does not provide certified financial advice.

---

## Key Features

- Upload bank transaction data using an Excel file
- Clean and preprocess transaction data
- Separate income, credit card repayments, and actual expenses
- Categorise transaction descriptions using NLP and machine learning
- Display prediction confidence for category classification
- Analyse expense distribution by category
- Generate savings recommendations for controllable spending areas
- Identify potential unusual spending behaviour
- Provide an interactive Streamlit user interface

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
- Naive Bayes
- Random Forest
- Streamlit
- Matplotlib
- Excel data processing

---

## Machine Learning Approach

The project uses transaction descriptions as text input and applies NLP techniques to classify transactions into spending categories.

The main steps include:

1. Cleaning transaction descriptions
2. Converting text into numerical features using TF-IDF
3. Training and comparing machine learning models
4. Evaluating model performance using accuracy and weighted F1-score
5. Using prediction confidence to identify low-confidence classifications

Although Naive Bayes achieved strong accuracy, Logistic Regression was selected as the preferred model because it provides better explainability through feature coefficients.

---

## Data Preprocessing

A key part of this project is ensuring that financial insights are based on valid expense records.

The preprocessing pipeline:

- Parses transaction dates
- Cleans text fields such as description, category, and account name
- Converts transaction amounts into numeric format
- Identifies income transactions
- Excludes credit card repayments
- Creates an expense-only dataset for spending analysis and recommendations

This prevents misleading recommendations such as suggesting users reduce income or repayment categories.

---

## Streamlit Application

The Streamlit app allows users to upload an Excel transaction file and view:

- Total number of transactions
- Number of expense transactions
- Number of categories
- Predicted transaction categories
- Prediction confidence scores
- Expense distribution chart
- Savings recommendations
- Total potential savings
- Highest saving category

---

## Project Workflow

```text
Raw Excel Transactions
        |
        v
Data Cleaning & Preprocessing
        |
        v
Income and Repayment Filtering
        |
        v
TF-IDF Text Feature Extraction
        |
        v
Machine Learning Classification
        |
        v
Expense Analysis & Visualisation
        |
        v
Savings Recommendations
