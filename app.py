"""
Spotify Data Analysis Dashboard – Streamlit
Uruchomienie: streamlit run app.py
"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

sys.path.append('src')

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from data_cleaning import clean_pipeline, get_genre_column, get_artist_column
from model import AUDIO_FEATURES, create_target, prepare_features, split_data

# ── Konfiguracja strony ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Spotify Dashboard",
    page_icon="🎵",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Ładowanie danych ─────────────────────────────────────────────────────────
@st.cache_data(show_spinner="Wczytywanie danych...")
def load_data() -> pd.DataFrame:
    clean_path = "data/spotify_clean.csv"
    raw_path   = "data/spotify.csv"
    path = clean_path if os.path.exists(clean_path) else raw_path
    df = pd.read_csv(path)
    unnamed = [c for c in df.columns if c.startswith("Unnamed")]
    if unnamed:
        df = df.drop(columns=unnamed)
    return df


# ── Trening modelu (cache – uruchamia się raz) ────────────────────────────────
@st.cache_resource(show_spinner="Trenuję model Random Forest...")
def get_model():
    df = load_data()
    df_ml = create_target(df.copy())
    X, y = prepare_features(df_ml)
    X_train, _, y_train, _ = split_data(X, y)
    model = RandomForestClassifier(
        n_estimators=100, random_state=42, n_jobs=-1, class_weight="balanced"
    )
    model.fit(X_train, y_train)
    return model, list(X_train.columns)


# ── Wczytaj dane i model ──────────────────────────────────────────────────────
df = load_data()
rf_model, feature_cols = get_model()

genre_col  = get_genre_column(df)
artist_col = get_artist_column(df)

# ── Nagłówek ──────────────────────────────────────────────────────────────────
st.title("🎵 Spotify Data Analysis Dashboard")
st.markdown("Analiza **~114 000 utworów Spotify** | Model ML: Hit Predictor (popularity ≥ 70)")
st.divider()

# ── Sidebar – filtry ──────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Filtry")
    if genre_col:
        genres_all = sorted(df[genre_col].dropna().unique().tolist())
        selected_genres = st.multiselect(
            "Gatunki (puste = wszystkie)", options=genres_all, default=[]
        )
        if selected_genres:
            df_view = df[df[genre_col].isin(selected_genres)].copy()
        else:
            df_view = df.copy()
    else:
        df_view = df.copy()

    pop_range = st.slider("Zakres popularności", 0, 100, (0, 100))
    df_view = df_view[df_view["popularity"].between(*pop_range)]

    st.divider()
    st.caption(f"Wyświetlane rekordy: {len(df_view):,}")

# ── Sekcja 1: Statystyki ogólne ───────────────────────────────────────────────
st.subheader("📈 Statystyki ogólne")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Liczba utworów",      f"{len(df_view):,}")
c2.metric("Średnia popularność", f"{df_view['popularity'].mean():.1f}")
c3.metric("Liczba gatunków",     str(df_view[genre_col].nunique()) if genre_col else "N/A")
c4.metric("Hity (pop ≥ 70)",    f"{(df_view['popularity'] >= 70).sum():,}")

st.divider()

# ── Sekcja 2: Top 10 gatunków ─────────────────────────────────────────────────
if genre_col:
    st.subheader("🎸 Top 10 gatunków – liczba utworów")
    top_g = df_view[genre_col].value_counts().head(10).reset_index()
    top_g.columns = ["Gatunek", "Liczba"]
    fig_g = px.bar(
        top_g, x="Liczba", y="Gatunek", orientation="h",
        color="Liczba", color_continuous_scale="viridis",
        title="Top 10 gatunków – liczba utworów",
    )
    fig_g.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False)
    st.plotly_chart(fig_g, use_container_width=True)
    st.divider()

# ── Sekcja 3: Popularność według gatunku ─────────────────────────────────────
if genre_col:
    st.subheader("📊 Popularność według gatunku (top 15)")
    gp = (
        df_view.groupby(genre_col)["popularity"]
        .mean()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )
    gp.columns = ["Gatunek", "Średnia popularność"]
    fig_gp = px.bar(
        gp, x="Gatunek", y="Średnia popularność",
        color="Średnia popularność", color_continuous_scale="plasma",
        title="Średnia popularność – top 15 gatunków",
    )
    fig_gp.update_layout(xaxis_tickangle=-40)
    st.plotly_chart(fig_gp, use_container_width=True)
    st.divider()

# ── Sekcja 4 & 5: Scatter plots ───────────────────────────────────────────────
col_left, col_right = st.columns(2)
sample_n = min(3000, len(df_view))

with col_left:
    if "energy" in df_view.columns:
        st.subheader("⚡ Energy vs Popularity")
        s = df_view.sample(sample_n, random_state=42)
        hover = ["track_name"] if "track_name" in s.columns else None
        fig_e = px.scatter(
            s, x="energy", y="popularity",
            color=genre_col, opacity=0.4,
            hover_data=hover,
            title="Energy vs Popularity",
        )
        st.plotly_chart(fig_e, use_container_width=True)

with col_right:
    if "danceability" in df_view.columns:
        st.subheader("💃 Danceability vs Popularity")
        s2 = df_view.sample(sample_n, random_state=99)
        hover2 = ["track_name"] if "track_name" in s2.columns else None
        fig_d = px.scatter(
            s2, x="danceability", y="popularity",
            color=genre_col, opacity=0.4,
            hover_data=hover2,
            title="Danceability vs Popularity",
        )
        st.plotly_chart(fig_d, use_container_width=True)

st.divider()

# ── Sekcja 6: Correlation Heatmap ────────────────────────────────────────────
st.subheader("🔥 Macierz korelacji cech numerycznych")

numeric_df = df_view.select_dtypes(include=np.number)
corr = numeric_df.corr()

fig_corr = px.imshow(
    corr,
    text_auto=".2f",
    color_continuous_scale="RdBu_r",
    zmin=-1, zmax=1,
    aspect="auto",
    title="Macierz korelacji",
)
fig_corr.update_layout(height=600)
st.plotly_chart(fig_corr, use_container_width=True)

# Top korelacje z popularity
if "popularity" in corr.columns:
    pop_corr = corr["popularity"].drop("popularity").sort_values(ascending=False)
    c_pos, c_neg = st.columns(2)
    with c_pos:
        st.markdown("**Top 5 – korelacja dodatnia z popularity**")
        st.dataframe(pop_corr.head(5).round(4).rename("korelacja").to_frame())
    with c_neg:
        st.markdown("**Top 5 – korelacja ujemna z popularity**")
        st.dataframe(pop_corr.tail(5).sort_values().round(4).rename("korelacja").to_frame())

st.divider()

# ── Sekcja 7: Hit Predictor ───────────────────────────────────────────────────
st.subheader("🎯 Hit Predictor")
st.markdown("Ustaw cechy piosenki i sprawdź, czy model przewiduje **hit** (popularity ≥ 70).")

inp_col, res_col = st.columns([1, 1])

with inp_col:
    p_dance    = st.slider("Danceability",             0.0, 1.0,   0.70, 0.01)
    p_energy   = st.slider("Energy",                   0.0, 1.0,   0.80, 0.01)
    p_loudness = st.slider("Loudness (dB)",          -60.0, 0.0,  -5.0,  0.5)
    p_tempo    = st.slider("Tempo (BPM)",              50.0, 220.0, 120.0, 1.0)
    p_valence  = st.slider("Valence (0=smutna, 1=radosna)", 0.0, 1.0, 0.50, 0.01)
    predict_btn = st.button("🎵 Predict – czy to hit?", use_container_width=True, type="primary")

# Uzupełnij brakujące cechy medianą z datasetu
defaults = {col: float(df[col].median()) for col in feature_cols if col in df.columns}
defaults.update({
    "danceability": p_dance,
    "energy":       p_energy,
    "loudness":     p_loudness,
    "tempo":        p_tempo,
    "valence":      p_valence,
})

input_df = pd.DataFrame(
    [[defaults.get(col, 0.0) for col in feature_cols]],
    columns=feature_cols,
)

with res_col:
    if predict_btn:
        proba   = rf_model.predict_proba(input_df)[0]
        pred    = rf_model.predict(input_df)[0]
        hit_pct = proba[1] * 100

        if pred == 1:
            st.success(f"🏆 **HIT!**  Prawdopodobieństwo: {hit_pct:.1f}%")
            st.balloons()
        else:
            st.warning(f"📉 **Not Hit**  Prawdopodobieństwo hitu: {hit_pct:.1f}%")

        # Pasek procentowy
        st.progress(int(hit_pct))

        st.markdown("---")
        st.markdown(f"""
**Szczegóły predykcji**

| Klasa    | Prawdopodobieństwo |
|----------|-------------------|
| Hit      | **{hit_pct:.1f}%**  |
| Nie-hit  | {100 - hit_pct:.1f}% |

*Model: Random Forest (100 drzew, class_weight=balanced)*
""")
    else:
        st.info("Ustaw suwaki i kliknij **Predict**.")

# ── Stopka ────────────────────────────────────────────────────────────────────
st.divider()
st.caption("Projekt portfolio: Spotify Data Analysis + Hit Predictor | scikit-learn + Streamlit + Plotly")
