"""
Funkcje do czyszczenia i przygotowania danych Spotify.
"""

import pandas as pd
import numpy as np


def load_data(path: str) -> pd.DataFrame:
    """Wczytuje CSV i usuwa bezimienną kolumnę indeksu, jeśli istnieje."""
    df = pd.read_csv(path)
    unnamed = [c for c in df.columns if c.startswith("Unnamed")]
    if unnamed:
        df = df.drop(columns=unnamed)
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Usuwa zduplikowane wiersze."""
    before = len(df)
    df = df.drop_duplicates()
    print(f"Usunięto duplikatów: {before - len(df)}")
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Usuwa wiersze z brakami w kolumnach krytycznych (popularity, cechy audio).
    W pozostałych kolumnach tekstowych uzupełnia 'Unknown'.
    """
    audio_features = [
        "danceability", "energy", "loudness", "speechiness",
        "acousticness", "instrumentalness", "liveness", "valence",
        "tempo", "duration_ms", "popularity",
    ]
    critical = [c for c in audio_features if c in df.columns]
    before = len(df)
    df = df.dropna(subset=critical)
    print(f"Usunięto wierszy z brakami w cechach audio: {before - len(df)}")

    text_cols = df.select_dtypes(include="object").columns
    df[text_cols] = df[text_cols].fillna("Unknown")
    return df


def fix_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Konwertuje kolumnę explicit na int (True/False -> 1/0), jeśli istnieje."""
    if "explicit" in df.columns:
        df["explicit"] = df["explicit"].map({True: 1, False: 0, "True": 1, "False": 0}).fillna(0).astype(int)
    return df


def get_genre_column(df: pd.DataFrame) -> str | None:
    """Zwraca nazwę kolumny z gatunkiem (track_genre lub genre)."""
    for name in ("track_genre", "genre"):
        if name in df.columns:
            return name
    return None


def get_artist_column(df: pd.DataFrame) -> str | None:
    """Zwraca nazwę kolumny z artystą."""
    for name in ("artists", "artist_name", "artist"):
        if name in df.columns:
            return name
    return None


def clean_pipeline(path: str, save_path: str | None = None) -> pd.DataFrame:
    """Pełny pipeline czyszczenia. Opcjonalnie zapisuje wynik do CSV."""
    df = load_data(path)
    df = remove_duplicates(df)
    df = handle_missing(df)
    df = fix_dtypes(df)
    print(f"Rozmiar po czyszczeniu: {df.shape}")
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Zapisano oczyszczone dane: {save_path}")
    return df
