import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


ADDON_SERVICE_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

NUMERIC_COLS = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "jumlah_layanan",
    "rasio_biaya",
]

ORDINAL_COLS = ["Contract"]
ORDINAL_CATEGORIES = [["Month-to-month", "One year", "Two year"]]

CATEGORICAL_COLS = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "PaperlessBilling",
    "PaymentMethod",
]

RAW_INPUT_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]


class TelcoFeatureBuilder(BaseEstimator, TransformerMixin):
    """Membersihkan tipe numerik dan menambahkan fitur turunan sederhana."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=RAW_INPUT_COLS)
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        df["tenure"] = pd.to_numeric(df["tenure"], errors="coerce")
        df["MonthlyCharges"] = pd.to_numeric(df["MonthlyCharges"], errors="coerce")
        df["SeniorCitizen"] = pd.to_numeric(df["SeniorCitizen"], errors="coerce")

        # Hitung berapa layanan tambahan yang aktif dipakai pelanggan
        df["jumlah_layanan"] = (df[ADDON_SERVICE_COLS] == "Yes").sum(axis=1).astype(float)

        # Estimasi rata-rata tagihan historis terhadap lama berlangganan (+1 agar aman saat tenure=0)
        df["rasio_biaya"] = df["TotalCharges"] / (df["tenure"] + 1.0)
        return df[NUMERIC_COLS + ORDINAL_COLS + CATEGORICAL_COLS]
