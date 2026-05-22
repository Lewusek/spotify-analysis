"""
Funkcje wizualizacji dla analizy danych Spotify.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

IMAGES_DIR = os.path.join(os.path.dirname(__file__), "..", "images")
os.makedirs(IMAGES_DIR, exist_ok=True)

PALETTE = "viridis"
sns.set_theme(style="darkgrid", palette=PALETTE)


def _save(fig_name: str) -> None:
    path = os.path.join(IMAGES_DIR, fig_name)
    plt.savefig(path, bbox_inches="tight", dpi=150)
    print(f"Zapisano: {path}")


def plot_popularity_distribution(df: pd.DataFrame) -> None:
    """Rozkład popularności utworów."""
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.histplot(df["popularity"], bins=50, kde=True, color="steelblue", ax=ax)
    ax.set_title("Rozkład popularności utworów")
    ax.set_xlabel("Popularity")
    ax.set_ylabel("Liczba utworów")
    _save("popularity_distribution.png")
    plt.show()


def plot_top_genres(df: pd.DataFrame, genre_col: str, top_n: int = 10) -> None:
    """Top N gatunków według liczby utworów."""
    top = df[genre_col].value_counts().head(top_n)
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(x=top.values, y=top.index, palette=PALETTE, ax=ax)
    ax.set_title(f"Top {top_n} gatunków – liczba utworów")
    ax.set_xlabel("Liczba utworów")
    ax.set_ylabel("Gatunek")
    _save("top_genres.png")
    plt.show()


def plot_genre_popularity(df: pd.DataFrame, genre_col: str, top_n: int = 15) -> None:
    """Średnia popularność według gatunku (top N)."""
    avg = (
        df.groupby(genre_col)["popularity"]
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(x=avg.values, y=avg.index, palette=PALETTE, ax=ax)
    ax.set_title(f"Średnia popularność – top {top_n} gatunków")
    ax.set_xlabel("Średnia popularność")
    ax.set_ylabel("Gatunek")
    _save("genre_popularity.png")
    plt.show()


def plot_feature_vs_popularity(df: pd.DataFrame, feature: str) -> None:
    """Scatter plot cechy audio vs popularność z linią trendu."""
    if feature not in df.columns:
        print(f"Brak kolumny: {feature}")
        return
    sample = df.sample(min(5000, len(df)), random_state=42)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.regplot(
        data=sample, x=feature, y="popularity",
        scatter_kws={"alpha": 0.2, "s": 10}, line_kws={"color": "red"}, ax=ax
    )
    ax.set_title(f"{feature.capitalize()} vs Popularity")
    _save(f"{feature}_vs_popularity.png")
    plt.show()


def plot_correlation_matrix(df: pd.DataFrame) -> None:
    """Macierz korelacji dla cech liczbowych."""
    numeric = df.select_dtypes(include=np.number)
    corr = numeric.corr()
    fig, ax = plt.subplots(figsize=(14, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
        linewidths=0.5, ax=ax
    )
    ax.set_title("Macierz korelacji cech liczbowych")
    _save("correlation_matrix.png")
    plt.show()


def plot_top_artists(df: pd.DataFrame, artist_col: str, top_n: int = 10) -> None:
    """Top N artystów według średniej popularności."""
    avg = (
        df.groupby(artist_col)["popularity"]
        .mean()
        .sort_values(ascending=False)
        .head(top_n)
    )
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.barplot(x=avg.values, y=avg.index, palette=PALETTE, ax=ax)
    ax.set_title(f"Top {top_n} artystów – średnia popularność")
    ax.set_xlabel("Średnia popularność")
    ax.set_ylabel("Artysta")
    _save("top_artists.png")
    plt.show()


def plot_feature_importance(feature_names: list, importances: list) -> None:
    """Wykres ważności cech Random Forest."""
    fi = pd.Series(importances, index=feature_names).sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(9, 6))
    fi.plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title("Ważność cech – Random Forest")
    ax.set_xlabel("Importance")
    _save("feature_importance.png")
    plt.show()


def plot_confusion_matrix(cm, labels: list, title: str = "Confusion Matrix") -> None:
    """Heatmapa macierzy pomyłek."""
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    safe_title = title.lower().replace(" ", "_")
    _save(f"{safe_title}.png")
    plt.show()
