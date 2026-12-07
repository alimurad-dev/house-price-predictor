# Pakistan House Price Predictor

A Streamlit web app that predicts house prices in Pakistan. Enter the city, location, area, bedrooms, and age of the house, and it shows the estimated price.

🔗 **Live demo:** https://gakkevgtltdkhvwyf2nekz.streamlit.app/

## What it shows

- Estimated price in Lakh and Crore
- Price per Marla
- Estimated price range
- A chart that shows which inputs affect the price most

## How it works

The app uses a Linear Regression model trained with scikit-learn. The model takes area, bedrooms, age, city, and location as inputs.

**Note:** the model was trained on synthetic sample data, so the prices are demo estimates, not real market prices.

## Run it locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files

- `app.py` — the Streamlit app
- `pakistan_house_model.pkl` — the trained model
- `model_columns.pkl` — the model input columns
- `requirements.txt` — Python packages needed

## Built with

Python, scikit-learn, pandas, Streamlit
