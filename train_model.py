from pathlib import Path
import pickle
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE = Path(__file__).resolve().parent
DATA = BASE / "car data.csv"
MODEL = BASE / "car_price_model.pkl"

NUMERIC = ["Year", "Present_Price", "Driven_kms", "Owner"]
CATEGORICAL = ["Fuel_Type", "Selling_type", "Transmission"]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "Selling_Price"

def main():
    if not DATA.exists():
        raise FileNotFoundError("Place 'car data.csv' in this project folder.")
    data = pd.read_csv(DATA)
    data.columns = data.columns.str.strip()
    required = FEATURES + [TARGET]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError("Dataset missing columns: " + ", ".join(missing))

    for col in NUMERIC + [TARGET]:
        data[col] = pd.to_numeric(data[col], errors="coerce")
    data = data.dropna(subset=[TARGET])
    if len(data) < 10:
        raise ValueError("At least 10 valid training rows are required.")

    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC),
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), CATEGORICAL)
    ])
    model = Pipeline([
        ("preprocessor", prep),
        ("regressor", RandomForestRegressor(
            n_estimators=350, min_samples_leaf=2, random_state=42
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        data[FEATURES], data[TARGET], test_size=0.2, random_state=42
    )
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    with open(MODEL, "wb") as f:
        pickle.dump(model, f)

    print(f"Rows used: {len(data)}")
    print(f"R2 score: {r2_score(y_test, pred):.3f}")
    print(f"Mean absolute error: {mean_absolute_error(y_test, pred):.2f} lakhs")
    print(f"Model saved: {MODEL.name}")
    print("\nNOTE: The included CSV is synthetic demo data. Replace it with a real dataset for meaningful evaluation.")

if __name__ == "__main__":
    main()
