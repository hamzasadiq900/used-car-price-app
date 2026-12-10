import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Used Car Price Category", page_icon="🚗", layout="centered")

@st.cache_resource
def load_model():
    return joblib.load("used_car_price_model.joblib")

@st.cache_data
def load_meta():
    with open("options.json") as f:
        return json.load(f)

model = load_model()
meta = load_meta()
opt = meta["options"]
ICON = {"low": "🟢 Low", "medium": "🟡 Medium", "high": "🔴 High"}

st.title("🚗 Used Car Price Category Predictor")
st.caption("Muhammad Hamza | BSAI51S25R036 | University of Sargodha | Submitted to Sir Usama")
c1, c2, c3 = st.columns(3)
c1.metric("Model", "Random Forest")
c2.metric("Test accuracy", str(meta["accuracy"]) + "%")
c3.metric("Training cars", f"{meta['rows']:,}")

st.subheader("Enter the car details")
a, b = st.columns(2)
age = a.slider("Car age (years)", 0, meta["max_age"], 8)
odometer = b.number_input("Odometer (miles)", 0, 300000, 90000, step=1000)
x1, x2 = st.columns(2)
manufacturer = x1.selectbox("Brand", opt["manufacturer"], index=opt["manufacturer"].index("toyota") if "toyota" in opt["manufacturer"] else 0)
car_type = x2.selectbox("Body type", opt["type"])
y1, y2 = st.columns(2)
condition = y1.selectbox("Condition", opt["condition"])
fuel = y2.selectbox("Fuel", opt["fuel"])
z1, z2 = st.columns(2)
transmission = z1.selectbox("Transmission", opt["transmission"])
drive = z2.selectbox("Drive", opt["drive"])
state = st.selectbox("State", opt["state"])

if st.button("Predict price category", type="primary"):
    row = pd.DataFrame([{"age": age, "odometer": odometer, "manufacturer": manufacturer,
                         "condition": condition, "fuel": fuel, "transmission": transmission,
                         "drive": drive, "type": car_type, "state": state}])
    proba = model.predict_proba(row)[0]
    best = str(model.classes_[proba.argmax()])
    st.success("Predicted category: " + ICON.get(best, best))
    st.write("Typical price range: " + meta["ranges"].get(best, ""))
    st.bar_chart(pd.DataFrame({"Probability": proba}, index=[str(c) for c in model.classes_]))

st.divider()
st.caption("Trained on Craigslist asking prices (USA). The result is a category, not an exact price.")
