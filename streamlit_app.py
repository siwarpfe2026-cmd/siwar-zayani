
import json
import os
import pickle
import warnings
from datetime import timedelta

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sqlalchemy import create_engine, text

warnings.filterwarnings("ignore")

# ============================================================
# Configuration de la page
# ============================================================
st.set_page_config(
    page_title="Système décisionnel intelligent de prévision des ventes",
    layout="wide",
)

st.markdown("""
<style>
    [data-testid="stAppViewContainer"] { font-family: 'Segoe UI', sans-serif; }
    [data-testid="stMetricValue"] { font-size: 1.4rem; font-weight: 700; color: #2c3e50; }
    [data-testid="stSidebar"] { background-color: #f4f6f8; }
    .stButton > button {
        background-color: #2c3e50; color: white;
        border-radius: 6px; font-weight: 600;
    }
    .stButton > button:hover { background-color: #34495e; }
    h1, h2, h3 { color: #2c3e50; }
</style>
""", unsafe_allow_html=True)

st.title("Système décisionnel intelligent de prévision des ventes")
st.markdown("*Méthodologie CRISP-DM | Modèles SARIMA · Prophet · XGBoost — Maison du Web*")

MODELS_DIR = "models"

# ============================================================
# Connexion MySQL
# ============================================================
@st.cache_resource
def init_engine():
    return create_engine("mysql+mysqlconnector://root:@localhost/pfe_db")

engine = init_engine()

# ============================================================
# Utilitaire MAPE sécurisé
# ============================================================
def safe_mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if np.sum(mask) == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


# ============================================================
# Chargement des artefacts par couple (pid, cid)
# ============================================================
@st.cache_resource
def load_models_for_pair(product_id: int, country_id: int) -> dict:
    """
    Charge les fichiers modèles pour un couple (produit, pays) précis.
    Retourne None pour chaque artefact absent.
    Convention de nommage v5.0 :
      sarima_{pid}_{cid}.pkl
      prophet_{pid}_{cid}.pkl
      xgboost_model_{pid}_{cid}.pkl
      xgboost_scaler_{pid}_{cid}.pkl
      xgboost_features_{pid}_{cid}.pkl
      best_model_{pid}_{cid}.json
    """
    m = {k: None for k in
         ("sarima", "prophet", "xgb_model", "xgb_scaler", "xgb_features", "best_meta")}

    if product_id is None or country_id is None:
        return m  # mode "Tous produits" → pas de modèles par couple

    pid, cid = product_id, country_id

    try:
        path = os.path.join(MODELS_DIR, f"sarima_{pid}_{cid}.pkl")
        with open(path, "rb") as f:
            m["sarima"] = pickle.load(f)
    except Exception:
        pass

    try:
        path = os.path.join(MODELS_DIR, f"prophet_{pid}_{cid}.pkl")
        with open(path, "rb") as f:
            m["prophet"] = pickle.load(f)
    except Exception:
        pass

    try:
        m["xgb_model"]    = joblib.load(os.path.join(MODELS_DIR, f"xgboost_model_{pid}_{cid}.pkl"))
        m["xgb_scaler"]   = joblib.load(os.path.join(MODELS_DIR, f"xgboost_scaler_{pid}_{cid}.pkl"))
        m["xgb_features"] = joblib.load(os.path.join(MODELS_DIR, f"xgboost_features_{pid}_{cid}.pkl"))
    except Exception:
        pass

    try:
        path = os.path.join(MODELS_DIR, f"best_model_{pid}_{cid}.json")
        with open(path, "r") as f:
            m["best_meta"] = json.load(f)
    except Exception:
        pass

    return m


# ============================================================
# Chargement des dimensions
# ============================================================
@st.cache_data
def load_dimensions():
    with engine.connect() as conn:
        produits_df = pd.read_sql(
            text("SELECT DISTINCT ref_product AS id_produit, name AS nom FROM product"),
            conn,
        )
        pays_df = pd.read_sql(
            text("SELECT id AS id_pays, name AS nom_pays FROM country"),
            conn,
        )
    return produits_df, pays_df

produits_df, pays_df = load_dimensions()
produits_list = ["Tous produits"] + produits_df["nom"].tolist()
pays_list     = ["Tous pays"]     + pays_df["nom_pays"].tolist()

# ============================================================
# Barre latérale — Filtres
# ============================================================
with st.sidebar:
    st.header("🧭 Navigation")
    page = st.radio("Aller à", [
        "🏠 Dashboard",
        "📊 Analyse Ventes",
        "🔮 Prévisions",
        "⚖️ Comparaison Modèles",
        "⚙️ Configuration",
    ])
    st.markdown("---")
    st.subheader("🔍 Filtres")

    produit_choisi = st.selectbox("Produit", produits_list)
    if produit_choisi == "Tous produits":
        produit_id, produit_nom = None, "Tous produits"
    else:
        produit_id  = int(produits_df.loc[produits_df["nom"] == produit_choisi, "id_produit"].values[0])
        produit_nom = produit_choisi

    pays_choisi = st.selectbox("Pays", pays_list)
    if pays_choisi == "Tous pays":
        pays_id, pays_nom = None, "Tous pays"
    else:
        pays_id  = int(pays_df.loc[pays_df["nom_pays"] == pays_choisi, "id_pays"].values[0])
        pays_nom = pays_choisi

    with engine.connect() as conn:
        date_range = pd.read_sql(
            text("SELECT MIN(date_time) AS min_date, MAX(date_time) AS max_date FROM sales"),
            conn,
        )
    min_date = date_range["min_date"].iloc[0].date()
    max_date = date_range["max_date"].iloc[0].date()

    col1, col2 = st.columns(2)
    with col1:
        start_date = st.date_input("Début", min_date, min_value=min_date, max_value=max_date)
    with col2:
        end_date = st.date_input("Fin", max_date, min_value=min_date, max_value=max_date)

    st.markdown("---")
    st.caption("Données réelles — Maison du Web")

# ============================================================
# Chargement de la série temporelle
# ============================================================
@st.cache_data
def load_series(produit_id, pays_id, start_date, end_date, is_count: bool = False) -> pd.Series:
    measure = "COUNT(*)" if is_count else "SUM(s.price)"

    if produit_id is None and pays_id is None:
        query  = text(f"SELECT DATE(s.date_time) AS date, {measure} AS y FROM sales s "
                      f"WHERE DATE(s.date_time) BETWEEN :start AND :end "
                      f"GROUP BY DATE(s.date_time) ORDER BY date")
        params = {"start": start_date, "end": end_date}

    elif produit_id is None:
        query  = text(f"SELECT DATE(s.date_time) AS date, {measure} AS y FROM sales s "
                      f"JOIN depot d ON s.depot_id = d.depot_id "
                      f"WHERE d.country_id = :cid AND DATE(s.date_time) BETWEEN :start AND :end "
                      f"GROUP BY DATE(s.date_time) ORDER BY date")
        params = {"cid": pays_id, "start": start_date, "end": end_date}

    elif pays_id is None:
        query  = text(f"SELECT DATE(s.date_time) AS date, {measure} AS y FROM sales s "
                      f"WHERE s.ref_product = :pid AND DATE(s.date_time) BETWEEN :start AND :end "
                      f"GROUP BY DATE(s.date_time) ORDER BY date")
        params = {"pid": produit_id, "start": start_date, "end": end_date}

    else:
        query  = text(f"SELECT DATE(s.date_time) AS date, {measure} AS y FROM sales s "
                      f"JOIN depot d ON s.depot_id = d.depot_id "
                      f"WHERE s.ref_product = :pid AND d.country_id = :cid "
                      f"AND DATE(s.date_time) BETWEEN :start AND :end "
                      f"GROUP BY DATE(s.date_time) ORDER BY date")
        params = {"pid": produit_id, "cid": pays_id, "start": start_date, "end": end_date}

    with engine.connect() as conn:
        df = pd.read_sql(query, conn, params=params, parse_dates=["date"])

    if df.empty:
        return pd.Series(dtype=float)
    df.set_index("date", inplace=True)
    return df["y"].resample("D").sum().fillna(0)


# ============================================================
# Lecture des prévisions sauvegardées en base (table forecasts)
# ============================================================
@st.cache_data
def load_saved_forecasts(product_id: int, country_id: int) -> pd.DataFrame:
    """
    Retourne les prévisions déjà calculées par train_models.py v5.0
    pour le couple (product_id, country_id).
    Colonnes : model, date, forecast
    """
    if product_id is None or country_id is None:
        return pd.DataFrame()
    try:
        with engine.connect() as conn:
            df = pd.read_sql(
                text("""
                    SELECT model, date, forecast
                    FROM forecasts
                    WHERE ref_product = :pid AND country_id = :cid
                    ORDER BY model, date
                """),
                conn,
                params={"pid": product_id, "cid": country_id},
                parse_dates=["date"],
            )
        return df
    except Exception:
        return pd.DataFrame()


# ============================================================
# Lecture des métriques depuis la table model_metrics
# ============================================================
@st.cache_data
def load_metrics_from_db(product_id: int, country_id: int) -> pd.DataFrame:
    """
    Retourne les métriques entraînées pour le couple (product_id, country_id).
    """
    if product_id is None or country_id is None:
        return pd.DataFrame()
    try:
        with engine.connect() as conn:
            df = pd.read_sql(
                text("""
                    SELECT model, mae, rmse, mape, r2, is_best
                    FROM model_metrics
                    WHERE ref_product = :pid AND country_id = :cid
                """),
                conn,
                params={"pid": product_id, "cid": country_id},
            )
        return df
    except Exception:
        return pd.DataFrame()


# ============================================================
# Calcul des indicateurs globaux
# ============================================================
series_volume = load_series(produit_id, pays_id, start_date, end_date, is_count=True)
series_ca     = load_series(produit_id, pays_id, start_date, end_date, is_count=False)

total_ventes     = int(series_volume.sum())    if not series_volume.empty else 0
total_ca         = float(series_ca.sum())      if not series_ca.empty    else 0.0
n_days           = len(series_volume)
avg_daily_ventes = float(series_volume.mean()) if n_days > 0 else 0.0
max_daily_ventes = float(series_volume.max())  if n_days > 0 else 0.0

# Chargement des artefacts pour le couple sélectionné
_models    = load_models_for_pair(produit_id, pays_id)
best_meta  = _models["best_meta"]
xgb_model  = _models["xgb_model"]
xgb_features = _models["xgb_features"]

# ============================================================
# PAGE 1 — Dashboard
# ============================================================
if page == "🏠 Dashboard":
    st.header("🏠 Tableau de bord général")
    st.info(f"**Filtres actifs** : `{produit_nom}` | `{pays_nom}` | {start_date} → {end_date}")

    # --- Meilleur modèle du couple sélectionné ---
    if best_meta:
        st.success(
            f"🏆 **Meilleur modèle (couple sélectionné)** : {best_meta['model']} — "
            f"MAPE = {best_meta['mape']:.2f}%  |  MAE = {best_meta['mae']:.2f}  |  "
            f"RMSE = {best_meta['rmse']:.2f}  |  R² = {best_meta['r2']:.4f}"
        )
    elif produit_id is not None and pays_id is not None:
        st.warning("Aucun fichier best_model trouvé pour ce couple. Vérifiez que train_models.py a bien été exécuté.")

    # --- KPI ---
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("🛒 Total ventes",     f"{total_ventes:,}")
    col2.metric("💶 CA total",         f"{total_ca / 1e6:.2f} M€")
    col3.metric("📅 Ventes moy./jour", f"{avg_daily_ventes:.1f}")
    col4.metric("🔝 Pic ventes/jour",  f"{max_daily_ventes:.0f}")

    if series_volume.empty:
        st.warning("Aucune donnée disponible pour les filtres sélectionnés.")
    else:
        st.subheader("📈 Évolution quotidienne des ventes")
        fig = px.line(x=series_volume.index, y=series_volume.values,
                      title=f"Ventes journalières — {produit_nom} / {pays_nom}",
                      labels={"x": "Date", "y": "Nombre de ventes"})
        fig.update_layout(template="plotly_white", height=400)
        st.plotly_chart(fig, use_container_width=True)

        # --- Prévisions sauvegardées superposées ---
        if produit_id is not None and pays_id is not None:
            df_fc = load_saved_forecasts(produit_id, pays_id)
            if not df_fc.empty:
                st.subheader("📈 Historique + Prévisions sauvegardées (30 jours)")
                colors = {"SARIMA": "#3498db", "Prophet": "#2ecc71", "XGBoost": "#e67e22"}
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(
                    x=series_volume.index, y=series_volume.values,
                    mode="lines", name="Historique réel",
                    line=dict(color="#2c3e50", width=2)
                ))
                for model_name, grp in df_fc.groupby("model"):
                    fig2.add_trace(go.Scatter(
                        x=grp["date"], y=grp["forecast"],
                        mode="lines+markers", name=f"Prévision {model_name}",
                        line=dict(color=colors.get(model_name, "#888"), width=2, dash="dash")
                    ))
                fig2.update_layout(
                    title="Réel vs Prévisions (modèles pré-entraînés)",
                    xaxis_title="Date", yaxis_title="Ventes",
                    template="plotly_white", height=500, hovermode="x unified"
                )
                st.plotly_chart(fig2, use_container_width=True)

        # --- CA ---
        st.subheader("💶 Évolution du chiffre d'affaires (M€)")
        fig_ca = px.line(x=series_ca.index, y=series_ca.values / 1e6,
                         title=f"CA journalier (M€) — {produit_nom} / {pays_nom}",
                         labels={"x": "Date", "y": "CA (M€)"})
        fig_ca.update_layout(template="plotly_white", height=400)
        st.plotly_chart(fig_ca, use_container_width=True)

        # --- Ventes par jour de semaine ---
        df_week = series_volume.reset_index()
        df_week["jour"] = df_week["date"].dt.dayofweek
        avg_by_day = df_week.groupby("jour")["y"].mean()
        jours = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
        fig_bar = px.bar(x=jours, y=avg_by_day, title="Ventes moyennes par jour de semaine",
                         labels={"x": "Jour", "y": "Ventes moyennes"})
        fig_bar.update_layout(template="plotly_white")
        st.plotly_chart(fig_bar, use_container_width=True)

        # --- Top 10 produits ---
        st.subheader("🏆 Top 10 des produits")
        with engine.connect() as conn:
            top_products = pd.read_sql(text("""
                SELECT p.name AS produit, COUNT(*) AS nb_ventes
                FROM sales s
                JOIN product p ON s.ref_product = p.ref_product
                WHERE DATE(s.date_time) BETWEEN :start AND :end
                GROUP BY p.name ORDER BY nb_ventes DESC LIMIT 10
            """), conn, params={"start": start_date, "end": end_date})
        if not top_products.empty:
            fig_top = px.bar(top_products, x="nb_ventes", y="produit", orientation="h",
                             title="Top 10 produits par nombre de ventes",
                             labels={"nb_ventes": "Nombre de ventes", "produit": ""})
            fig_top.update_layout(template="plotly_white", height=400)
            st.plotly_chart(fig_top, use_container_width=True)

        # --- Répartition géographique ---
        st.subheader("🌍 Répartition géographique des ventes")
        with engine.connect() as conn:
            country_sales = pd.read_sql(text("""
                SELECT c.name AS pays, COUNT(*) AS nb_ventes
                FROM sales s
                JOIN depot d ON s.depot_id = d.depot_id
                JOIN country c ON d.country_id = c.id
                WHERE DATE(s.date_time) BETWEEN :start AND :end
                GROUP BY c.name ORDER BY nb_ventes DESC
            """), conn, params={"start": start_date, "end": end_date})
        if not country_sales.empty:
            fig_country = px.bar(country_sales, x="nb_ventes", y="pays", orientation="h",
                                 title="Nombre de ventes par pays",
                                 labels={"nb_ventes": "Nombre de ventes", "pays": ""})
            fig_country.update_layout(template="plotly_white", height=400)
            st.plotly_chart(fig_country, use_container_width=True)

        # --- Répartition par catégorie ---
        st.subheader("🗂️ Répartition par catégorie")
        with engine.connect() as conn:
            cat_sales = pd.read_sql(text("""
                SELECT cat.category_name AS categorie, COUNT(*) AS nb_ventes
                FROM sales s
                JOIN product p ON s.ref_product = p.ref_product
                JOIN category cat ON p.sub_category_id = cat.sub_category_id
                WHERE DATE(s.date_time) BETWEEN :start AND :end
                GROUP BY cat.category_name
            """), conn, params={"start": start_date, "end": end_date})
        if not cat_sales.empty:
            fig_donut = px.pie(cat_sales, values="nb_ventes", names="categorie",
                               title="Parts des ventes par catégorie", hole=0.4)
            fig_donut.update_layout(template="plotly_white", height=450)
            st.plotly_chart(fig_donut, use_container_width=True)

# ============================================================
# PAGE 2 — Analyse Ventes
# ============================================================
elif page == "📊 Analyse Ventes":
    st.header("📊 Analyse approfondie des ventes")
    st.info(f"Produit : **{produit_nom}** | Pays : **{pays_nom}**")

    if series_volume.empty:
        st.warning("Aucune donnée disponible.")
    else:
        df = series_volume.reset_index()
        df["jour"] = df["date"].dt.dayofweek

        avg_by_day = df.groupby("jour")["y"].mean()
        jours      = ["Lundi", "Mardi", "Mercredi", "Jeudi", "Vendredi", "Samedi", "Dimanche"]
        fig_week   = px.bar(x=jours, y=avg_by_day, title="Ventes moyennes par jour de semaine")
        fig_week.update_layout(template="plotly_white")
        st.plotly_chart(fig_week, use_container_width=True)

        df["mois"]   = df["date"].dt.month
        avg_by_month = df.groupby("mois")["y"].mean()
        mois_noms    = ["Jan", "Fév", "Mar", "Avr", "Mai", "Juin",
                        "Juil", "Aoû", "Sep", "Oct", "Nov", "Déc"]
        fig_month = px.bar(x=mois_noms, y=avg_by_month, title="Ventes moyennes par mois")
        fig_month.update_layout(template="plotly_white")
        st.plotly_chart(fig_month, use_container_width=True)

        df["annee"]    = df["date"].dt.year
        df["mois_nom"] = df["date"].dt.strftime("%b")
        pivot = df.pivot_table(index="mois_nom", columns="annee",
                               values="y", aggfunc="sum", fill_value=0)
        if pivot.shape[1] > 1:
            fig_heat = px.imshow(pivot, title="Total des ventes par mois et année",
                                 labels=dict(x="Année", y="Mois", color="Ventes"),
                                 color_continuous_scale="Blues")
            fig_heat.update_layout(template="plotly_white", height=500)
            st.plotly_chart(fig_heat, use_container_width=True)
        else:
            st.info("Une seule année dans la période sélectionnée — heatmap non affichée.")

# ============================================================
# PAGE 3 — Prévisions
# ============================================================
elif page == "🔮 Prévisions":
    st.header("🔮 Prévisions des ventes")

    if produit_id is None or pays_id is None:
        st.warning("Sélectionnez un **produit** et un **pays** spécifiques pour afficher les prévisions pré-calculées.")
    else:
        st.info(f"Produit : **{produit_nom}** | Pays : **{pays_nom}**")

        # ── Affichage best_model ────────────────────────────────
        if best_meta:
            st.success(
                f"🏆 Meilleur modèle pour ce couple : **{best_meta['model']}** — "
                f"MAPE={best_meta['mape']:.2f}% | MAE={best_meta['mae']:.2f} | "
                f"RMSE={best_meta['rmse']:.2f} | R²={best_meta['r2']:.4f}"
            )

        # ── Lecture des prévisions pré-calculées ───────────────
        df_fc = load_saved_forecasts(produit_id, pays_id)

        if df_fc.empty:
            st.error(
                "Aucune prévision trouvée en base pour ce couple. "
                "Vérifiez que train_models.py v5.0 a bien été exécuté pour ce produit/pays."
            )
        else:
            available_models = df_fc["model"].unique().tolist()
            col1, col2 = st.columns(2)
            with col1:
                model_choice = st.selectbox("Modèle à afficher", available_models)
            with col2:
                st.caption(f"Modèles disponibles : {', '.join(available_models)}")

            df_selected = df_fc[df_fc["model"] == model_choice].copy()
            df_selected = df_selected.sort_values("date")
            pred        = df_selected["forecast"].values
            dates_prev  = df_selected["date"].values

            # ── Graphique historique + prévision ────────────────
            st.subheader("📈 Historique + Prévision")
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=series_volume.index, y=series_volume.values,
                mode="lines", name="Historique réel",
                line=dict(color="#2c3e50", width=2)
            ))
            fig.add_trace(go.Scatter(
                x=dates_prev, y=pred,
                mode="lines+markers", name=f"Prévision {model_choice}",
                line=dict(color="#e74c3c", width=2, dash="dash")
            ))
            fig.update_layout(
                title=f"Prévision {model_choice} — {produit_nom} / {pays_nom}",
                xaxis_title="Date", yaxis_title="Nombre de ventes",
                template="plotly_white", height=500, hovermode="x unified"
            )
            st.plotly_chart(fig, use_container_width=True)

            # ── KPI prévisions ────────────────────────────────
            col_a, col_b, col_c = st.columns(3)
            col_a.metric("Total prévu",   f"{int(pred.sum()):,}")
            col_b.metric("Moyenne/jour",  f"{pred.mean():.1f}")
            col_c.metric("Maximum prévu", f"{int(pred.max()):,}")

            # ── Tableau ───────────────────────────────────────
            st.subheader("📋 Tableau des prévisions")
            df_display = df_selected[["date", "forecast"]].rename(
                columns={"date": "Date", "forecast": "Prévision"}
            )
            st.dataframe(df_display, use_container_width=True)

            # ── Export CSV ────────────────────────────────────
            csv = df_display.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Télécharger les prévisions CSV",
                data=csv,
                file_name=f"previsions_{produit_id}_{pays_id}_{model_choice}.csv",
                mime="text/csv",
                use_container_width=True,
            )

            # ── Toutes les prévisions comparées ──────────────
            if len(available_models) > 1:
                st.subheader("📊 Comparaison des prévisions sauvegardées")
                colors = {"SARIMA": "#3498db", "Prophet": "#2ecc71", "XGBoost": "#e67e22"}
                fig2 = go.Figure()
                fig2.add_trace(go.Scatter(
                    x=series_volume.index, y=series_volume.values,
                    mode="lines", name="Historique réel",
                    line=dict(color="#2c3e50", width=2)
                ))
                for m_name, grp in df_fc.groupby("model"):
                    grp = grp.sort_values("date")
                    fig2.add_trace(go.Scatter(
                        x=grp["date"], y=grp["forecast"],
                        mode="lines+markers", name=f"Prévision {m_name}",
                        line=dict(color=colors.get(m_name, "#888"), width=2, dash="dash")
                    ))
                fig2.update_layout(
                    title="Toutes les prévisions sauvegardées",
                    xaxis_title="Date", yaxis_title="Ventes",
                    template="plotly_white", height=500, hovermode="x unified"
                )
                st.plotly_chart(fig2, use_container_width=True)

# ============================================================
# PAGE 4 — Comparaison Modèles
# ============================================================
elif page == "⚖️ Comparaison Modèles":
    st.header("⚖️ Comparaison des modèles — SARIMA / Prophet / XGBoost")
    st.info(f"**Produit** : {produit_nom} | **Pays** : {pays_nom} | {start_date} → {end_date}")

    if produit_id is None or pays_id is None:
        st.warning("Sélectionnez un produit et un pays pour voir les métriques du couple.")
    else:
        # ── Métriques depuis la base (résultats de train_models.py) ──
        df_metrics_db = load_metrics_from_db(produit_id, pays_id)

        if not df_metrics_db.empty:
            st.subheader("📐 Métriques enregistrées lors de l'entraînement (DB)")
            df_display = df_metrics_db.rename(columns={
                "model": "Modèle", "mae": "MAE", "rmse": "RMSE",
                "mape": "MAPE (%)", "r2": "R²", "is_best": "🏆 Meilleur"
            })
            df_display["🏆 Meilleur"] = df_display["🏆 Meilleur"].apply(
                lambda x: "✅ Oui" if x == 1 else ""
            )

            # Coloration : vert sur le min de MAPE
            numeric_cols = ["MAE", "RMSE", "MAPE (%)"]
            valid_cols   = [c for c in numeric_cols if df_display[c].notna().any()]
            st.dataframe(
                df_display.style.highlight_min(color="#c6efce", subset=valid_cols),
                use_container_width=True,
            )

            # Graphique barres MAPE
            df_plot = df_metrics_db.dropna(subset=["mape"])
            if not df_plot.empty:
                fig_mape = px.bar(
                    df_plot, x="model", y="mape", color="model",
                    title="Erreur MAPE par modèle (%)",
                    labels={"model": "Modèle", "mape": "MAPE (%)"}
                )
                fig_mape.update_layout(template="plotly_white", showlegend=False)
                st.plotly_chart(fig_mape, use_container_width=True)

                best_row  = df_plot.loc[df_plot["mape"].idxmin()]
                st.success(
                    f"🏆 **Meilleur modèle : {best_row['model']}** "
                    f"(MAPE = {best_row['mape']:.2f}%)"
                )

            # Graphique radar MAE / RMSE / MAPE
            radar_df = df_metrics_db.dropna(subset=["mae", "rmse", "mape"])
            if len(radar_df) > 1:
                st.subheader("🕸️ Profil des erreurs (radar)")
                fig_radar = go.Figure()
                categories = ["MAE", "RMSE", "MAPE (%)"]
                for _, row in radar_df.iterrows():
                    vals = [row["mae"], row["rmse"], row["mape"]]
                    fig_radar.add_trace(go.Scatterpolar(
                        r=vals + [vals[0]], theta=categories + [categories[0]],
                        fill="toself", name=row["model"]
                    ))
                fig_radar.update_layout(
                    polar=dict(radialaxis=dict(visible=True)),
                    template="plotly_white", height=450
                )
                st.plotly_chart(fig_radar, use_container_width=True)

        else:
            st.warning(
                "Aucune métrique trouvée en base pour ce couple. "
                "Exécutez train_models.py pour ce produit/pays."
            )

        # ── Prévisions superposées depuis la DB ──────────────────
        df_fc = load_saved_forecasts(produit_id, pays_id)
        if not df_fc.empty and not series_volume.empty:
            st.subheader("📉 Comparaison visuelle des prévisions sauvegardées")
            colors = {"SARIMA": "#3498db", "Prophet": "#2ecc71", "XGBoost": "#e67e22"}
            fig_comp = go.Figure()
            fig_comp.add_trace(go.Scatter(
                x=series_volume.index[-60:], y=series_volume.values[-60:],
                mode="lines", name="Réel (60 derniers jours)",
                line=dict(color="#2c3e50", width=2)
            ))
            for m_name, grp in df_fc.groupby("model"):
                grp = grp.sort_values("date")
                fig_comp.add_trace(go.Scatter(
                    x=grp["date"], y=grp["forecast"],
                    mode="lines+markers", name=f"Prévision {m_name}",
                    line=dict(color=colors.get(m_name, "#888"), width=2, dash="dash")
                ))
            fig_comp.update_layout(
                title="Prévisions des 30 prochains jours vs historique récent",
                xaxis_title="Date", yaxis_title="Nombre de ventes",
                template="plotly_white", height=500
            )
            st.plotly_chart(fig_comp, use_container_width=True)

    # ── Vue globale : classement de tous les couples entraînés ──
    st.markdown("---")
    st.subheader("🌐 Classement global des couples entraînés")
    try:
        with engine.connect() as conn:
            df_global = pd.read_sql(text("""
                SELECT mm.ref_product, mm.country_id,
                       MAX(CASE WHEN mm.model='SARIMA'  THEN mm.mape END) AS MAPE_SARIMA,
                       MAX(CASE WHEN mm.model='Prophet' THEN mm.mape END) AS MAPE_Prophet,
                       MAX(CASE WHEN mm.model='XGBoost' THEN mm.mape END) AS MAPE_XGBoost,
                       MIN(mm.mape) AS best_MAPE,
                       MAX(CASE WHEN mm.is_best=1 THEN mm.model END) AS best_model
                FROM model_metrics mm
                GROUP BY mm.ref_product, mm.country_id
                ORDER BY best_MAPE ASC
            """), conn)

        if not df_global.empty:
            col_f1, col_f2 = st.columns(2)
            with col_f1:
                mape_max = st.slider(
                    "Filtrer par MAPE max (%)", 0, 200, 100, step=5,
                    help="N'affiche que les couples avec best_MAPE ≤ seuil"
                )
            with col_f2:
                model_filter = st.multiselect(
                    "Filtrer par meilleur modèle",
                    options=df_global["best_model"].dropna().unique().tolist(),
                    default=df_global["best_model"].dropna().unique().tolist()
                )

            df_filtered = df_global[
                (df_global["best_MAPE"] <= mape_max) &
                (df_global["best_model"].isin(model_filter))
            ]
            st.caption(f"{len(df_filtered)} couples affichés sur {len(df_global)}")

            st.dataframe(
                df_filtered.style.background_gradient(subset=["best_MAPE"], cmap="RdYlGn_r"),
                use_container_width=True,
            )

            # Distribution MAPE
            fig_dist = px.histogram(
                df_global.dropna(subset=["best_MAPE"]),
                x="best_MAPE", nbins=30,
                title="Distribution du best MAPE sur tous les couples",
                labels={"best_MAPE": "Best MAPE (%)"}
            )
            fig_dist.update_layout(template="plotly_white")
            st.plotly_chart(fig_dist, use_container_width=True)

    except Exception as e:
        st.info(f"Classement global indisponible : {e}")

# ============================================================
# Importance des variables XGBoost (affichée hors page 4 aussi)
# ============================================================
if xgb_model is not None and xgb_features is not None:
    st.markdown("---")
    st.subheader("🧠 Importance des variables — XGBoost")
    try:
        importance_df = pd.DataFrame({
            "Variable":  xgb_features,
            "Importance": xgb_model.feature_importances_
        }).sort_values("Importance", ascending=True)

        fig_imp = px.bar(
            importance_df, x="Importance", y="Variable", orientation="h",
            title="Variables les plus influentes dans les prévisions XGBoost"
        )
        fig_imp.update_layout(template="plotly_white", height=500)
        st.plotly_chart(fig_imp, use_container_width=True)
        st.info("Les variables en tête influencent davantage les prévisions XGBoost.")
    except Exception as e:
        st.warning(f"Impossible d'afficher l'importance des variables : {e}")

# ============================================================
# PAGE 5 — Configuration
# ============================================================
elif page == "⚙️ Configuration":
    st.header("⚙️ Configuration & Statistiques globales")
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Base de données")
        with engine.connect() as conn:
            total_rows     = pd.read_sql(text("SELECT COUNT(*) FROM sales"),                    conn).iloc[0, 0]
            distinct_prods = pd.read_sql(text("SELECT COUNT(DISTINCT ref_product) FROM sales"),  conn).iloc[0, 0]
            nb_forecasts   = pd.read_sql(text("SELECT COUNT(*) FROM forecasts"),                 conn).iloc[0, 0]
            nb_metrics     = pd.read_sql(text("SELECT COUNT(DISTINCT ref_product, country_id) FROM model_metrics"), conn).iloc[0, 0]
        col1.metric("Total ventes (base)",    f"{total_rows:,}")
        col1.metric("Produits distincts",     distinct_prods)
        col1.metric("Pays disponibles",       len(pays_list) - 1)
        col1.metric("Prévisions en DB",       f"{nb_forecasts:,}")
        col1.metric("Couples entraînés (DB)", nb_metrics)

    with col2:
        st.subheader("Filtres actifs")
        st.write(f"**Produit** : {produit_nom}")
        st.write(f"**Pays** : {pays_nom}")
        st.write(f"**Période** : {start_date} → {end_date}")
        st.write(f"**Jours** : {n_days}")
        st.write(f"**Ventes** : {total_ventes:,}")
        st.write(f"**CA** : {total_ca / 1e6:.2f} M€")

        st.subheader("Modèles chargés pour ce couple")
        if produit_id and pays_id:
            st.write(f"SARIMA  : {'✅ chargé' if _models['sarima']    else '❌ absent'}")
            st.write(f"Prophet : {'✅ chargé' if _models['prophet']   else '❌ absent (probablement filtré)'}")
            st.write(f"XGBoost : {'✅ chargé' if _models['xgb_model'] else '❌ absent'}")
            st.write(f"Best meta: {'✅ chargé' if best_meta           else '❌ absent'}")
        else:
            st.info("Sélectionnez un couple produit/pays pour voir les modèles chargés.")

        st.subheader("Répertoire modèles")
        st.code(os.path.abspath(MODELS_DIR))
        if os.path.isdir(MODELS_DIR):
            nb_files = len(os.listdir(MODELS_DIR))
            st.write(f"**Fichiers dans models/** : {nb_files}")
        else:
            st.warning(f"Répertoire `{MODELS_DIR}` introuvable.")

# ============================================================
st.markdown("---")
st.caption("Projet de Fin d'Études — Maison du Web | Méthodologie CRISP-DM | train_models.py v5.0")