"""
Superstore Profit Predictor
============================
Trains a Random Forest model to predict order profit.
Run: python train_model.py
"""

import pandas as pd
import numpy as np
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder


def load_data(path="data/superstore.csv"):
    df = pd.read_csv(path)
    print(f"✅ Loaded {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def prepare_features(df):
    features = [
        "sales", "quantity", "discount", "shipping_cost",
        "category", "sub_category", "region", "segment",
        "ship_mode", "order_priority"
    ]
    target = "profit"

    data = df[features + [target]].copy()
    data.dropna(inplace=True)

    text_cols = ["category", "sub_category", "region", "segment", "ship_mode", "order_priority"]
    le = LabelEncoder()
    for col in text_cols:
        data[col] = le.fit_transform(data[col])

    X = data[features]
    y = data[target]
    return X, y, features


def train(X_train, y_train):
    model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    print("⏳ Training model...")
    model.fit(X_train, y_train)
    print("✅ Training complete!")
    return model


def evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    print(f"\n=== Model Performance ===")
    print(f"Mean Absolute Error : ${mae:.2f}")
    print(f"R² Score            : {r2:.4f}  ({r2*100:.1f}% variance explained)")
    return mae, r2


def save_model(model, path="models/profit_predictor.pkl"):
    os.makedirs("models", exist_ok=True)
    joblib.dump(model, path)
    print(f"✅ Model saved → {path}")


if __name__ == "__main__":
    df = load_data()
    X, y, features = prepare_features(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = train(X_train, y_train)
    evaluate(model, X_test, y_test)
    save_model(model)
