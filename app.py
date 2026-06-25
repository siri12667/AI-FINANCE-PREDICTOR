import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# Page Config
st.set_page_config(
    page_title="AI Finance Dashboard",
    page_icon="💰",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>

/* Background */
.stApp {
    background: linear-gradient(135deg, #021B1A, #0B3D2E, #14532D);
    color: white;
}

/* Main Title */
h1 {
    color: #A3FF12;
    font-size: 48px;
    font-weight: bold;
}

/* Subheading */
h2, h3 {
    color: #D1FAE5;
}

/* Text */
p, label {
    color: #E5E7EB;
    font-size: 18px;
}

/* Slider */
.stSlider > div > div {
    color: #84CC16;
}

/* Metric Values */
[data-testid="stMetricValue"] {
    color: #A3FF12;
    font-size: 30px;
    font-weight: bold;
}

/* Prediction Box */
.prediction-box {
    background: rgba(34, 197, 94, 0.2);
    border: 2px solid #22C55E;
    padding: 20px;
    border-radius: 15px;
    color: #BBF7D0;
    font-size: 24px;
    font-weight: bold;
}

/* Buttons */
.stButton button {
    background: #22C55E;
    color: white;
    border-radius: 10px;
    border: none;
    padding: 10px 20px;
    font-size: 18px;
}

.stButton button:hover {
    background: #16A34A;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #052E16;
}

</style>
""", unsafe_allow_html=True)

# Title
st.title("💰 AI Personal Finance Predictor Dashboard")

st.markdown("### Predict Future Expenses using AI & Machine Learning")

# Load Dataset
data = pd.read_csv("finance_data.csv")

# Sidebar
st.sidebar.title("📌 Navigation")

option = st.sidebar.selectbox(
    "Choose Option",
    ["Dashboard", "Dataset", "Prediction"]
)

# Dashboard
if option == "Dashboard":

    st.subheader("📊 Financial Overview")

    total_income = data['Income'].sum()
    total_expense = data['Expense'].sum()
    total_savings = data['Savings'].sum()

    col1, col2, col3 = st.columns(3)

    col1.metric("💵 Total Income", f"₹{total_income:,}")
    col2.metric("💸 Total Expense", f"₹{total_expense:,}")
    col3.metric("🏦 Total Savings", f"₹{total_savings:,}")

    st.subheader("📈 Expense Trend")

    fig, ax = plt.subplots(figsize=(10,5))

    ax.plot(
        data['Month'],
        data['Expense'],
        marker='o'
    )

    ax.set_xlabel("Month")
    ax.set_ylabel("Expense")

    st.pyplot(fig)

    st.subheader("🥧 Savings vs Expense")

    fig2, ax2 = plt.subplots()

    labels = ['Expense', 'Savings']

    values = [
        data['Expense'].mean(),
        data['Savings'].mean()
    ]

    ax2.pie(
        values,
        labels=labels,
        autopct='%1.1f%%'
    )

    st.pyplot(fig2)

# Dataset
elif option == "Dataset":

    st.subheader("📂 Finance Dataset")

    st.dataframe(data)

# Prediction
elif option == "Prediction":

    st.subheader("🤖 AI Expense Prediction")

    X = data[['Month']]
    y = data['Expense']

    model = LinearRegression()
    model.fit(X, y)

    future_month = st.slider(
        "Select Future Month",
        1,
        100,
        36
    )

    prediction = model.predict([[future_month]])

    st.markdown(
        f'''
        <div class="prediction-box">
        Predicted Expense for Month {future_month}: ₹{prediction[0]:,.2f}
        </div>
        ''',
        unsafe_allow_html=True
    )

    st.balloons()