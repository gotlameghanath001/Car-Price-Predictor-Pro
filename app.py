from pathlib import Path
import pickle
import urllib.parse
import pandas as pd
import streamlit as st

from vehicle_api import get_models, decode_vin

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "car_price_model.pkl"
BG_PATH = BASE / "assets" / "automotive_background.png"

st.set_page_config(page_title="Car Price Predictor Pro", page_icon="🚘", layout="wide")

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

@st.cache_data(ttl=3600, show_spinner=False)
def cached_models(make, year):
    return get_models(make, year)

def apply_background():
    if BG_PATH.exists():
        import base64
        encoded = base64.b64encode(BG_PATH.read_bytes()).decode()
        st.markdown(f"""
        <style>
        .stApp {{
          background:
            linear-gradient(90deg, rgba(4,12,27,.94) 0%, rgba(4,12,27,.82) 48%, rgba(4,12,27,.48) 100%),
            url("data:image/png;base64,{encoded}") center top / cover fixed;
        }}
        </style>
        """, unsafe_allow_html=True)

apply_background()

st.markdown("""
<style>
.block-container {max-width: 1320px; padding-top: 1.5rem; padding-bottom: 3rem;}
.hero {padding: 1.7rem 1.8rem; border: 1px solid rgba(76,177,255,.35);
       border-radius: 22px; background: linear-gradient(110deg,rgba(3,13,30,.92),rgba(9,35,65,.68));
       box-shadow: 0 15px 50px rgba(0,0,0,.28); margin-bottom: 1.1rem;}
.hero h1 {font-size: clamp(2.2rem,4vw,4rem); margin:0; color:#f5f9ff; font-weight:850;}
.hero h1 span {color:#21a8ff;}
.hero p {font-size:1.05rem;color:#d5e7f7;margin:.65rem 0 0;}
.panel {padding:1.2rem 1.3rem; border:1px solid rgba(93,177,255,.32);
        border-radius:18px; background:rgba(7,19,38,.88); box-shadow:0 12px 38px rgba(0,0,0,.2);}
.small-note {color:#b6c9dc;font-size:.88rem;}
div.stButton > button[kind="primary"] {background:linear-gradient(90deg,#087ff5,#08b8ef);border:0;color:white;font-weight:750;}
div[data-testid="stMetric"] {background:rgba(8,28,49,.88);border:1px solid rgba(60,170,255,.4);padding:1rem;border-radius:14px;}
section[data-testid="stSidebar"] {background:rgba(4,15,30,.96);}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
  <h1>🚘 Car Price <span>Predictor Pro</span></h1>
  <p>Explore vehicle information, enter car condition details and estimate resale value with Machine Learning.</p>
  <p>⚡ Live vehicle catalogue where supported &nbsp; • &nbsp; 🤖 Random Forest prediction &nbsp; • &nbsp; 📊 Market comparison</p>
</div>
""", unsafe_allow_html=True)

model = load_model()
if model is None:
    st.error("Trained model not found. Run `python train_model.py` in the project folder, then restart this app.")
    st.stop()

INDIA_CATALOG = {
    "Maruti Suzuki": ["Alto", "Wagon R", "Swift", "Dzire", "Baleno", "Brezza", "Ertiga", "Fronx", "Grand Vitara"],
    "Hyundai": ["Santro", "Grand i10", "i20", "Aura", "Verna", "Venue", "Creta", "Alcazar", "Exter"],
    "Tata": ["Tiago", "Tigor", "Altroz", "Punch", "Nexon", "Harrier", "Safari", "Curvv"],
    "Mahindra": ["Bolero", "Scorpio", "Scorpio-N", "XUV300", "XUV 3XO", "XUV500", "XUV700", "Thar"],
    "Toyota": ["Etios", "Glanza", "Urban Cruiser", "Rumion", "Innova", "Innova Crysta", "Fortuner", "Hyryder"],
    "Honda": ["Brio", "Jazz", "Amaze", "City", "WR-V", "Elevate", "Civic", "Accord"],
    "Kia": ["Sonet", "Seltos", "Carens", "Carnival", "EV6"],
    "Renault": ["Kwid", "Triber", "Kiger", "Duster"],
    "Volkswagen": ["Polo", "Vento", "Taigun", "Virtus", "Tiguan"],
    "Skoda": ["Rapid", "Slavia", "Kushaq", "Octavia", "Superb", "Kodiaq"],
    "BMW": ["2 Series", "3 Series", "5 Series", "X1", "X3", "X5"],
    "Mercedes-Benz": ["A-Class", "C-Class", "E-Class", "GLA", "GLC", "GLE"],
    "Audi": ["A3", "A4", "A6", "Q3", "Q5", "Q7"],
    "MG": ["Comet EV", "Astor", "Hector", "Gloster", "ZS EV"],
    "Nissan": ["Micra", "Sunny", "Magnite", "Kicks"],
    "Jeep": ["Compass", "Meridian", "Wrangler"],
}
brands = list(INDIA_CATALOG.keys())

with st.sidebar:
    st.title("🚗 Navigation")
    page = st.radio("Go to", ["Predict price", "VIN decoder", "About & data sources"])
    st.divider()
    st.caption("Catalogue and market values depend on data-source availability.")

if page == "Predict price":
    left, right = st.columns([1.5, 1], gap="large")
    with left:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("🚙 Vehicle information")
        c1, c2 = st.columns(2)
        with c1:
            brand = st.selectbox("Car brand", brands)
            year = st.selectbox("Manufacturing year", list(range(2026, 1999, -1)), index=6)
            fuel = st.selectbox("Fuel type", ["Petrol", "Diesel", "CNG", "Electric", "Hybrid"])
            transmission = st.selectbox("Transmission", ["Manual", "Automatic"])
        with c2:
            base_models = INDIA_CATALOG[brand]
            model_options = base_models
            if st.button("↻ Refresh models from live catalogue", help="Fetch model list from NHTSA vPIC where the make is covered"):
                try:
                    live = cached_models(brand, int(year))
                    if live:
                        st.session_state[f"live_{brand}_{year}"] = live
                        st.success(f"Loaded {len(live)} models from NHTSA vPIC.")
                    else:
                        st.warning("The live catalogue returned no models for this make/year. Using the India-focused local list.")
                except Exception as e:
                    st.warning(f"Live catalogue unavailable: {e}. Using the local list.")
            live_key = f"live_{brand}_{year}"
            if live_key in st.session_state:
                model_options = sorted(set(base_models + st.session_state[live_key]))
            car_model = st.selectbox("Car model", model_options)
            seller = st.selectbox("Seller type", ["Individual", "Dealer"])
            owner = st.selectbox("Previous owners", [0, 1, 2, 3])
        st.divider()
        st.subheader("📋 Condition & price details")
        c3, c4 = st.columns(2)
        with c3:
            present_price = st.number_input("Current / original price (₹ lakhs)", min_value=0.1, max_value=500.0, value=8.0, step=0.1)
            kms = st.number_input("Kilometres driven", min_value=0, max_value=1_000_000, value=30000, step=1000)
        with c4:
            condition = st.selectbox("Overall condition", ["Excellent", "Good", "Average", "Needs work"])
            city = st.selectbox("Registration / market city", ["Vijayawada", "Kurnool", "Hyderabad", "Bengaluru", "Chennai", "Mumbai", "Delhi", "Other"])
        st.markdown('<p class="small-note">Brand/model lists include a curated India-focused catalogue. Live NHTSA results may be incomplete for Indian-market models.</p>', unsafe_allow_html=True)
        submitted = st.button("⚡ Predict car price", type="primary", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    with right:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.subheader("📡 Market comparison")
        st.write("Add prices from current comparable listings to compare the ML estimate with observed asking prices.")
        listing1 = st.number_input("Comparable listing 1 (₹ lakhs)", min_value=0.0, value=0.0, step=0.1)
        listing2 = st.number_input("Comparable listing 2 (₹ lakhs)", min_value=0.0, value=0.0, step=0.1)
        listing3 = st.number_input("Comparable listing 3 (₹ lakhs)", min_value=0.0, value=0.0, step=0.1)
        st.caption("The app does not scrape or claim live listing prices. Enter current prices you observe from a marketplace.")
        query = urllib.parse.quote(f"used {year} {brand} {car_model} {city} price")
        st.markdown(f"[Search current listings on Google](https://www.google.com/search?q={query})")
        st.markdown(f"[Search on CarDekho](https://www.cardekho.com/search?keyword={urllib.parse.quote(brand+' '+car_model)})")
        st.markdown('</div>', unsafe_allow_html=True)

    if submitted:
        # The model expects the original training features. Additional brand/model/city/condition
        # are captured in the UI but not used unless the training dataset contains them.
        input_data = pd.DataFrame([{
            "Year": int(year),
            "Present_Price": float(present_price),
            "Driven_kms": int(kms),
            "Fuel_Type": fuel if fuel in ["Petrol", "Diesel", "CNG"] else "Petrol",
            "Selling_type": seller,
            "Transmission": transmission,
            "Owner": int(owner)
        }])
        prediction = max(0.0, float(model.predict(input_data)[0]))
        st.markdown("### 🎯 Prediction result")
        r1, r2, r3 = st.columns(3)
        r1.metric("Estimated resale price", f"₹ {prediction:.2f} L")
        comparable = [v for v in [listing1, listing2, listing3] if v > 0]
        if comparable:
            median = float(pd.Series(comparable).median())
            r2.metric("Comparable listing median", f"₹ {median:.2f} L")
            r3.metric("Difference vs. listings", f"₹ {prediction-median:+.2f} L")
        else:
            r2.metric("Comparable listings", "Not entered")
            r3.metric("Market comparison", "Pending")
        st.info(
            f"Selected vehicle: {year} {brand} {car_model} • {fuel} • {transmission} • {city}. "
            "This ML model uses the features available in its training dataset. Brand, model, city and condition are displayed but are not model inputs."
        )
        if condition != "Good":
            st.caption("Note: The selected condition is not yet a model feature. Train with condition-labelled data to make it affect the prediction.")

elif page == "VIN decoder":
    st.subheader("🔎 Live VIN decoder (NHTSA vPIC)")
    st.write("Enter a 17-character Vehicle Identification Number to request manufacturer-reported details.")
    vin = st.text_input("Vehicle Identification Number (VIN)", max_chars=17, placeholder="Example: 1HGCM82633A004352")
    vin_year = st.number_input("Model year (optional)", min_value=1980, max_value=2026, value=2020)
    if st.button("Decode VIN", type="primary"):
        if len(vin.strip()) != 17:
            st.error("A VIN must contain exactly 17 characters.")
        else:
            try:
                with st.spinner("Contacting NHTSA vPIC..."):
                    details = decode_vin(vin, int(vin_year))
                fields = {
                    "Make": details.get("Make"),
                    "Model": details.get("Model"),
                    "Model year": details.get("ModelYear"),
                    "Vehicle type": details.get("VehicleType"),
                    "Body class": details.get("BodyClass"),
                    "Engine cylinders": details.get("EngineCylinders"),
                    "Displacement (L)": details.get("DisplacementL"),
                    "Fuel type": details.get("FuelTypePrimary"),
                    "Transmission": details.get("TransmissionStyle"),
                    "Drive type": details.get("DriveType"),
                }
                clean = {k: v for k, v in fields.items() if v and str(v).strip()}
                if clean:
                    st.success("Vehicle information received from NHTSA vPIC.")
                    st.json(clean)
                else:
                    st.warning("The API returned no usable vehicle fields. This VIN may not be covered by NHTSA.")
            except Exception as e:
                st.error(f"Could not retrieve VIN details: {e}")
    st.caption("NHTSA vPIC primarily covers vehicles intended for sale or import into the United States. Indian-market VINs may return limited results.")

else:
    st.subheader("ℹ️ About this project")
    st.markdown("""
    **Machine-learning model**
    - Random Forest Regression trained on the supplied CSV.
    - Input features: year, present price, kilometres driven, fuel type, seller type, transmission and owner count.
    - Output: estimated resale price in lakhs.

    **Live vehicle data**
    - Make/model lookup and VIN decoding use the public NHTSA vPIC API.
    - NHTSA says its catalogue represents vehicles intended for sale or import into the US; coverage for Indian-market vehicles can be limited.
    - The app uses a curated Indian brand/model list as a practical fallback.

    **Live market prices**
    - There is no connected, verified India-wide used-car valuation feed in this project.
    - The app provides marketplace search links and lets you enter comparable asking prices to calculate a median.
    - It does not scrape marketplace websites or label an ML estimate as a live market quote.

    **Important**
    - The included CSV is synthetic sample data for testing the workflow only.
    - Replace it with a properly licensed real used-car dataset before presenting model accuracy as real-world performance.
    """)
    st.markdown("[Official NHTSA vPIC API documentation](https://vpic.nhtsa.dot.gov/api/)")

st.divider()
st.caption("Car Price Predictor Pro • Educational ML project • Predictions are estimates, not guaranteed sale prices.")
