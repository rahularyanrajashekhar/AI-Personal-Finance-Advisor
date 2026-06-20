
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="AI Personal Finance Advisor", layout="wide")

st.title("AI Personal Finance Advisor")
st.write(
    "Upload a bank transaction Excel file to categorise transactions, analyse expenses, "
    "detect unusual expense behaviour and generate savings recommendations."
)

OUTPUT_DIR = Path("outputs")

@st.cache_resource
def load_model_artifacts():
    with open(OUTPUT_DIR / "expense_category_model.pkl", "rb") as f:
        model = pickle.load(f)
    with open(OUTPUT_DIR / "tfidf_vectorizer.pkl", "rb") as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

def parse_transaction_date(series):
    numeric_dates = pd.to_numeric(series, errors="coerce")
    parsed_numeric = pd.to_datetime(
        numeric_dates,
        unit="D",
        origin="1899-12-30",
        errors="coerce"
    )
    text_values = series.where(numeric_dates.isna())
    parsed_text = pd.to_datetime(text_values, errors="coerce")
    return parsed_numeric.fillna(parsed_text)

def prepare_expenses(df):
    for col in ["Description", "Transaction Type", "Category", "Account Name"]:
        df[col] = df[col].astype(str).str.strip()

    df["Description_Clean"] = df["Description"].str.lower().str.strip()
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce")
    df["Date_Parsed"] = parse_transaction_date(df["Date"])

    transaction_type_lower = df["Transaction Type"].str.lower()
    category_lower = df["Category"].str.lower()

    df["Is_Income"] = (
        transaction_type_lower.eq("credit")
        & category_lower.str.contains("paycheck|salary|income|deposit", case=False, na=False)
    )

    df["Is_Credit_Card_Payment"] = category_lower.eq("credit card payment")

    expense_df = df[
        transaction_type_lower.eq("debit")
        & ~df["Is_Income"]
        & ~df["Is_Credit_Card_Payment"]
    ].copy()

    return df, expense_df

def generate_recommendations(expense_df):
    category_spending = (
        expense_df.groupby("Category")["Amount"]
        .sum()
        .sort_values(ascending=False)
    )

    total_spending = expense_df["Amount"].sum()

    non_controllable = {
        "Paycheck",
        "Credit Card Payment",
        "Mortgage & Rent",
        "Insurance",
        "Utilities",
        "Taxes",
        "Loan Payment"
    }

    discretionary = {
        "Shopping",
        "Restaurants",
        "Fast Food",
        "Entertainment",
        "Movies & Dvds",
        "Coffee Shops",
        "Alcohol & Bars",
        "Travel"
    }

    rows = []

    for category, spending in category_spending.items():
        if category in non_controllable:
            continue

        percentage = spending / total_spending * 100 if total_spending else 0

        if category in discretionary:
            reduction_rate = 0.15
        elif percentage > 10:
            reduction_rate = 0.10
        else:
            continue

        rows.append({
            "Category": category,
            "Current Spend": round(float(spending), 2),
            "Potential Saving": round(float(spending * reduction_rate), 2),
            "Recommendation": f"Reduce {category} by {int(reduction_rate*100)}%"
        })

    return pd.DataFrame(rows)

uploaded_file = st.file_uploader("Upload transactions.xlsx", type=["xlsx"])

if uploaded_file:
    df = pd.read_excel(uploaded_file)
    df = df.dropna(axis=1, how="all")

    full_df, expense_df = prepare_expenses(df)

    st.subheader("Dataset Summary")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Transactions", len(full_df))
    col2.metric("Expense Transactions", len(expense_df))
    col3.metric("Categories", full_df["Category"].nunique())

    st.subheader("Predicted Categories")
    try:
        model, vectorizer = load_model_artifacts()
        descriptions = full_df["Description_Clean"]
        X_vec = vectorizer.transform(descriptions)
        full_df["Predicted Category"] = model.predict(X_vec)
        confidence = model.predict_proba(X_vec).max(axis=1)
        full_df["Prediction Confidence"] = (confidence * 100).round(1)
        st.dataframe(
            full_df[["Date", "Description", "Amount", "Category", "Predicted Category", "Prediction Confidence"]]
            .head(50)
        )
    except Exception as e:
        st.warning(f"Model artifacts not found or could not be loaded: {e}")

    st.subheader("Expense Distribution")
    category_spending = expense_df.groupby("Category")["Amount"].sum().sort_values(ascending=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    category_spending.plot(kind="bar", ax=ax)
    ax.set_title("Total Expense by Category")
    ax.set_ylabel("Amount")
    st.pyplot(fig)

    st.subheader("Savings Recommendations")

    recs = generate_recommendations(expense_df)

    if recs.empty:
        st.info("No major controllable overspending categories detected.")
    else:
        total_potential_saving = recs["Potential Saving"].sum()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            label="Total Potential Saving",
            value=f"${total_potential_saving:,.2f}"
        )

        col2.metric(
            label="Recommendation Categories",
            value=len(recs)
        )

        col3.metric(
            label="Highest Saving Category",
            value=recs.loc[recs["Potential Saving"].idxmax(), "Category"]
        )

        total_row = pd.DataFrame([{
            "Category": "TOTAL",
            "Current Spend": recs["Current Spend"].sum(),
            "Potential Saving": total_potential_saving,
            "Recommendation": "Total estimated potential saving"
        }])

        recs_with_total = pd.concat([recs, total_row], ignore_index=True)

        st.dataframe(recs_with_total, use_container_width=True)

else:
    st.info("Upload an Excel file to begin.")
