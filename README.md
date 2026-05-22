# Spotify Data Analysis + Hit Predictor

Projekt portfolio: eksploracyjna analiza danych Spotify, modele ML przewidujące hity oraz Explainable AI z biblioteką SHAP.

---

## Technologie

| Biblioteka | Zastosowanie |
|---|---|
| `pandas` / `numpy` | wczytywanie, czyszczenie i transformacja danych |
| `matplotlib` / `seaborn` | statyczne wykresy |
| `plotly` | interaktywne wizualizacje |
| `scikit-learn` | Logistic Regression, Decision Tree, Random Forest |
| `xgboost` / `lightgbm` | gradient boosting |
| `imbalanced-learn` | SMOTE – oversampling klasy hitów |
| `shap` | Explainable AI – interpretacja predykcji |
| `streamlit` | interaktywny dashboard |
| `jupyter` | środowisko notebooka |

---

## Struktura projektu

```
spotify-analysis/
├── data/
│   ├── spotify.csv               # surowy dataset (Kaggle)
│   └── spotify_clean.csv         # oczyszczone dane (generowane)
├── notebooks/
│   └── spotify_analysis.ipynb    # główny notebook (13 sekcji)
├── src/
│   ├── data_cleaning.py          # pipeline czyszczenia danych
│   ├── visualization.py          # funkcje wykresów
│   └── model.py                  # pipeline ML
├── images/                       # automatycznie zapisywane wykresy
├── app.py                        # Streamlit dashboard
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Dataset

**Spotify Tracks Dataset** – ~114 000 utworów z cechami audio.  
Źródło: [Kaggle](https://www.kaggle.com/datasets/maharshipandya/-spotify-tracks-dataset)

Kluczowe kolumny: `popularity`, `danceability`, `energy`, `loudness`, `speechiness`,
`acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `duration_ms`, `track_genre`, `artists`.

**Definicja hitu:** `popularity >= 70` (~4.8% datasetu)

---

## Instrukcja uruchomienia

```bash
# 1. Sklonuj repozytorium
git clone <url>
cd spotify-analysis

# 2. Utwórz wirtualne środowisko
python -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows

# 3. Zainstaluj zależności
pip install -r requirements.txt

# 4a. Uruchom notebook
jupyter notebook notebooks/spotify_analysis.ipynb

# 4b. Uruchom dashboard Streamlit
streamlit run app.py
```

> **macOS + XGBoost:** wymagana biblioteka OpenMP: `brew install libomp`

---

## Plan analizy (13 sekcji)

| # | Sekcja | Zawartość |
|---|---|---|
| 1 | Import bibliotek | pandas, sklearn, shap, xgboost, lgbm |
| 2 | Wczytanie danych | CSV, podgląd |
| 3 | EDA | info, describe, braki, duplikaty |
| 4 | Czyszczenie | deduplikacja, imputacja, typy |
| 5 | Analiza danych | rozkłady, gatunki, artyści, scatter plots |
| 6 | Analiza korelacji | heatmapa, top korelacje z popularity |
| 7 | Pytania badawcze | energia, danceability, tempo vs hit |
| 8 | Feature Engineering | 5 nowych cech, porównanie |
| 9 | Machine Learning | LR, Decision Tree, RF, ROC, AUC |
| 10 | Optymalizacja | SMOTE, XGBoost, LightGBM, Threshold Tuning |
| **11** | **Explainable AI** | **SHAP Summary, Bar, Waterfall, Force Plot** |
| 12 | Podsumowanie | lista zapisanych wykresów |
| 13 | Wnioski | wyniki, rekomendacje biznesowe |

---

## Explainable AI with SHAP

Projekt wykorzystuje bibliotekę **SHAP** (SHapley Additive exPlanations) do interpretacji predykcji modelu.

SHAP odpowiada na pytanie: **dlaczego** model uznał konkretny utwór za hit?

### Wygenerowane wizualizacje

| Wykres | Plik | Co pokazuje |
|---|---|---|
| Summary Plot | `images/shap_summary.png` | Ranking cech + kierunek wpływu dla całego zbioru testowego |
| Bar Plot | `images/shap_feature_importance.png` | Ranking ważności cech wg średniego \|SHAP\| |
| Waterfall Plot | `images/shap_waterfall.png` | Wyjaśnienie predykcji dla jednego konkretnego utworu |
| Force Plot (HTML) | `images/shap_force_plot.html` | Interaktywna wizualizacja sił – otwórz w przeglądarce |
| Force Plot (PNG) | `images/shap_force_plot_static.png` | Statyczna wersja force plotu |

### Jak czytać wykresy SHAP

**Summary Plot:**
- Każdy punkt = jeden utwór z próbki testowej
- Oś X > 0 → cecha **zwiększa** P(hit) dla danego przykładu
- Oś X < 0 → cecha **zmniejsza** P(hit)
- Kolor czerwony = wysoka wartość cechy, niebieski = niska

**Waterfall Plot:**
- Startuje od wartości bazowej `E[f(x)]` (średnia P(hit) w zbiorze treningowym)
- Czerwone słupki (+) = cechy podnoszące P(hit)
- Niebieskie słupki (–) = cechy obniżające P(hit)
- Kończy na finalnej predykcji `f(x)` dla tego utworu

**Force Plot:**
- Ta sama informacja co waterfall, ale w poziomym układzie sił
- Wersja HTML jest w pełni interaktywna

---

## Wyniki modeli

| Model | F1 (hit) | Recall (hit) | AUC |
|---|---|---|---|
| Logistic Regression | ~0.14 | ~0.74 | ~0.69 |
| Decision Tree | ~0.13 | ~0.85 | – |
| **Random Forest** | **~0.68** | ~0.63 | **~0.90** |
| RF + SMOTE | ~0.49 | ~0.68 | – |
| RF + Threshold | ~0.69 | ~0.61 | – |
| XGBoost (spw=5) | ~0.34 | ~0.26 | – |
| LightGBM | ~0.23 | ~0.79 | – |

**Kluczowy wniosek:** RF z `class_weight='balanced'` daje najlepszy F1.
Głównym ograniczeniem są dostępne cechy audio (|r| < 0.15 z popularity) – nie model.

---

## Autor

Jakub Lewandowski 
