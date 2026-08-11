import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# ---------------- DATA & MODEL ----------------
data = {
    "Area": [1000, 1500, 2000, 2500, 3000, 3500, 4000, 4500, 5000],
    "Price": [100000, 150000, 200000, 250000, 300000, 350000, 400000, 450000, 500000]
}

df = pd.DataFrame(data)

X = df[["Area"]]
y = df["Price"]

model = LinearRegression()
model.fit(X, y)

# ---------------- CUSTOM CSS ----------------
st.markdown("""
<style>
.block-container {
    max-width: 1150px;
    padding-top: 2rem;
}
.hero {
    background: linear-gradient(135deg, #1e3a8a, #3b82f6);
    padding: 32px;
    border-radius: 18px;
    color: white;
    margin-bottom: 25px;
}
.hero h1 {
    font-size: 42px;
    margin: 0;
}
.hero p {
    font-size: 17px;
    margin-top: 8px;
}
.result {
    background: #eff6ff;
    border: 2px solid #3b82f6;
    border-radius: 18px;
    padding: 28px;
    text-align: center;
    margin-top: 20px;
}
.price {
    font-size: 46px;
    font-weight: 800;
}
.info-card {
    background: #ffffff;
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #e5e7eb;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 🏠 House Price")
    st.caption("Machine Learning Prediction System")
    st.divider()

    st.markdown("### Model")
    st.write("Linear Regression")

    st.markdown("### Dataset")
    st.write("9 sample records")

    st.markdown("### Input")
    st.write("House Area (sq ft)")

    st.divider()
    st.success("Model Status: Ready")

# ---------------- HERO ----------------
st.markdown("""
<div class="hero">
    <h1>🏠 House Price Prediction</h1>
    <p>Estimate the predicted price of a house based on its area using Linear Regression.</p>
</div>
""", unsafe_allow_html=True)

# ---------------- METRICS ----------------
c1, c2, c3, c4 = st.columns(4)
c1.metric("Dataset Records", "9")
c2.metric("Input Features", "1")
c3.metric("Model", "Linear Regression")
c4.metric("Price Range", "1–5 Lakhs")

st.write("")

# ---------------- INPUT ----------------
st.markdown("### 🏡 Enter House Details")

area = st.number_input(
    "House Area (sq ft)",
    min_value=100,
    max_value=10000,
    value=2500,
    step=100
)

st.caption("Enter the approximate area of the house in square feet.")

if st.button("🏠 Predict House Price", use_container_width=True, type="primary"):
    prediction = model.predict([[area]])[0]

    st.markdown(f"""
    <div class="result">
        <div>Predicted House Price</div>
        <div class="price">{prediction:,.0f}</div>
        <div>for a house area of {area:,} sq ft</div>
    </div>
    """, unsafe_allow_html=True)

# ---------------- DATASET ----------------
st.write("")
with st.expander("📊 View Training Dataset"):
    st.dataframe(df, use_container_width=True)

# ---------------- MODEL INFO ----------------
st.write("")
st.markdown("### 📈 Model Information")

a, b = st.columns(2)

with a:
    st.markdown("""
    <div class="info-card">
    <b>Algorithm</b><br>
    Linear Regression<br><br>
    <b>Feature</b><br>
    Area (square feet)<br><br>
    <b>Target</b><br>
    House Price
    </div>
    """, unsafe_allow_html=True)

with b:
    st.markdown("""
    <div class="info-card">
    <b>How it works</b><br>
    The model learns the relationship between house area
    and price from the training data and estimates the
    price for the area entered by the user.
    </div>
    """, unsafe_allow_html=True)

st.divider()
st.caption("House Price Prediction System • Python • Pandas • Scikit-learn • Linear Regression")
