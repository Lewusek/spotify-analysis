"""
Pipeline modeli ML do przewidywania hitu na Spotify.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


AUDIO_FEATURES = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence",
    "tempo", "duration_ms",
]

HIT_THRESHOLD = 70


def create_target(df: pd.DataFrame, threshold: int = HIT_THRESHOLD) -> pd.DataFrame:
    """Tworzy kolumnę is_hit (1 = hit, 0 = nie-hit)."""
    df = df.copy()
    df["is_hit"] = (df["popularity"] >= threshold).astype(int)
    hit_pct = df["is_hit"].mean() * 100
    print(f"Hity (popularity >= {threshold}): {df['is_hit'].sum()} ({hit_pct:.1f}%)")
    return df


def prepare_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Zwraca X (cechy) i y (etykiety)."""
    available = [f for f in AUDIO_FEATURES if f in df.columns]
    missing = set(AUDIO_FEATURES) - set(available)
    if missing:
        print(f"Brakujące cechy (pominięte): {missing}")
    X = df[available].copy()
    y = df["is_hit"]
    return X, y


def split_data(X: pd.DataFrame, y: pd.Series):
    """Podział 80/20 ze stratyfikacją."""
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


def train_logistic_regression(X_train, X_test, y_train, y_test):
    """Trenuje Logistic Regression ze StandardScaler, zwraca metryki."""
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    # class_weight='balanced' kompensuje niezrównoważone klasy (hity ~5% datasetu)
    model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)

    print("\n=== Logistic Regression ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred, target_names=["nie-hit", "hit"]))

    cm = confusion_matrix(y_test, y_pred)
    return model, scaler, cm


def train_random_forest(X_train, X_test, y_train, y_test):
    """Trenuje Random Forest, zwraca model i metryki."""
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight='balanced')
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    print("\n=== Random Forest ===")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(classification_report(y_test, y_pred, target_names=["nie-hit", "hit"]))

    cm = confusion_matrix(y_test, y_pred)
    fi = dict(zip(X_train.columns, model.feature_importances_))
    return model, cm, fi


def run_pipeline(df: pd.DataFrame):
    """Pełny pipeline ML – wywołaj z notebooka."""
    df = create_target(df)
    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    print(f"Zbiór treningowy: {X_train.shape}, testowy: {X_test.shape}")

    lr_model, scaler, lr_cm = train_logistic_regression(X_train, X_test, y_train, y_test)
    rf_model, rf_cm, rf_fi = train_random_forest(X_train, X_test, y_train, y_test)

    return {
        "lr_model": lr_model,
        "scaler": scaler,
        "lr_cm": lr_cm,
        "rf_model": rf_model,
        "rf_cm": rf_cm,
        "feature_importance": rf_fi,
        "feature_names": list(X_train.columns),
        "X_test": X_test,
        "y_test": y_test,
    }
