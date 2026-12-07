import streamlit as st
import pandas as pd
import joblib

model = joblib.load('pakistan_house_model.pkl')
model_columns = joblib.load('model_columns.pkl')

st.set_page_config(page_title="Pakistan House Price Predictor", page_icon="🏠", layout="centered")
st.title("🏠 Pakistan House Price Predictor")
st.caption("Linear Regression par mabni real-estate price estimator")
st.warning("Demo note: ye model synthetic sample data par train hua hai, is liye dikhai gayi qeematein real market prices nahi hain — sirf seekhne aur demo ke liye hain.")

# Sidebar mein Inputs
st.sidebar.header("Ghar Ki Tafseelat Chunein")
city = st.sidebar.selectbox("Shehar (City)", ['Lahore', 'Karachi', 'Islamabad'])
location = st.sidebar.selectbox("Location / Society", ['DHA', 'Bahria Town', 'Gulberg', 'Johar Town'])
area_marla = st.sidebar.slider("Area (Marla)", 3, 40, 10)
bedrooms = st.sidebar.slider("Bedrooms Ki Tadad", 1, 8, 4)
age_years = st.sidebar.slider("Ghar Kitna Purana Hai (Saal)", 0, 25, 3)

# Prediction Logic
input_data = pd.DataFrame(0, index=[0], columns=model_columns)
input_data['Area_Marla'] = area_marla
input_data['Bedrooms'] = bedrooms
input_data['Age_Years'] = age_years

if f"City_{city}" in input_data.columns:
    input_data[f"City_{city}"] = 1
if f"Location_{location}" in input_data.columns:
    input_data[f"Location_{location}"] = 1

predicted_price = model.predict(input_data)[0]
per_marla = predicted_price / area_marla

# 3 Cards mein Result dikhayein
m1, m2, m3 = st.columns(3)
m1.metric("Andazan Qeemat", f"{predicted_price:.1f} Lakh")
m2.metric("Crore Mein", f"{predicted_price/100:.2f} Cr")
m3.metric("Fi Marla Rate", f"{per_marla:.1f} Lakh")

st.info(f"💡 Market Range: **{predicted_price - 20:.0f} Lakh** se **{predicted_price + 20:.0f} Lakh** ke darmiyan")

# Price Breakdown Chart
contributions = {}
for col, coef in zip(model_columns, model.coef_):
    val = input_data[col].values[0]
    if val != 0:
        contributions[col] = round(val * coef, 1)

st.subheader("📊 Qeemat Mein Har Cheez Ka Hissa (Lakh PKR)")
chart_df = pd.DataFrame({
    'Feature': list(contributions.keys()),
    'Impact (Lakh)': list(contributions.values())
}).set_index('Feature')
st.bar_chart(chart_df)

st.divider()
st.caption("Built with Streamlit + scikit-learn (Linear Regression) • Demo project — prices are estimates from synthetic training data, not real market values.")
