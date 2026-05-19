

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import logging

# ============================================================
# Logger centralisé
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ============================================================
# MAPE sécurisé (ignore les valeurs nulles)
# ============================================================
def safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    MAPE robuste : ignore les observations où y_true == 0
    pour éviter la division par zéro.
    Retourne np.nan si tous les vrais sont nuls.
    """
    mask = y_true != 0
    if np.sum(mask) == 0:
        return np.nan
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


# ============================================================
# Évaluation complète d'un modèle
# ============================================================
def evaluate(y_true: np.ndarray, y_pred: np.ndarray, name: str) -> dict:
    """
    Calcule MAE, RMSE, MAPE et R² et les journalise.
    Retourne un dict prêt pour un DataFrame de comparaison.
    """
    if len(y_true) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}

    mae  = mean_absolute_error(y_true, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mape = safe_mape(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)

    logger.info(
        "%s -> MAE: %.2f  RMSE: %.2f  MAPE: %.2f%%  R²: %.4f",
        name.ljust(10), mae, rmse, mape, r2
    )
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}


# ============================================================
# Construction des features XGBoost (source unique de vérité)
# ============================================================
def build_xgb_features(series: pd.Series) -> pd.DataFrame:
    """
    Construit le DataFrame de features à partir d'une série temporelle indexée par date.

    Features produites (16 au total) :
        Lags       : lag_1, lag_2, lag_3, lag_7, lag_14
        Moyennes   : ma_3, ma_7, ma_14
        Calendrier : dayofweek, month, is_weekend, trend
        Cycliques  : dayofweek_sin, dayofweek_cos, month_sin, month_cos
    """
    df = pd.DataFrame({"y": series})

    # Lags
    for lag in [1, 2, 3, 7, 14]:
        df[f"lag_{lag}"] = df["y"].shift(lag)

    # Moyennes mobiles
    for window in [3, 7, 14]:
        df[f"ma_{window}"] = df["y"].rolling(window).mean()

    # Variables calendaires
    df["dayofweek"] = series.index.dayofweek
    df["month"]     = series.index.month
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["trend"]      = range(len(df))

    # Encodage cyclique (évite la discontinuité 6→0 pour le jour, 12→1 pour le mois)
    df["dayofweek_sin"] = np.sin(2 * np.pi * df["dayofweek"] / 7)
    df["dayofweek_cos"] = np.cos(2 * np.pi * df["dayofweek"] / 7)
    df["month_sin"]     = np.sin(2 * np.pi * df["month"] / 12)
    df["month_cos"]     = np.cos(2 * np.pi * df["month"] / 12)

    df.dropna(inplace=True)
    return df


# ============================================================
# Prévision pas-à-pas XGBoost (avec mise à jour correcte du mois)
# ============================================================
def xgb_step_forecast(
    series: pd.Series,
    model,
    scaler,
    feature_cols: list,
    horizon: int,
) -> np.ndarray:
    """
    Prédit `horizon` pas en avant de manière récursive (one-step-ahead).

    Correction critique par rapport à la version initiale :
        - `month`, `month_sin`, `month_cos` sont recalculés à chaque pas
          à partir de la date réelle suivante (indispensable sur horizon > 28 j).
        - `ma_7` et `ma_14` maintiennent un buffer glissant pour rester précis.

    Paramètres
    ----------
    series       : série historique (index DatetimeIndex)
    model        : modèle XGBoost entraîné (XGBRegressor)
    scaler       : StandardScaler ajusté sur les données d'entraînement
    feature_cols : liste ordonnée des features (retournée par build_xgb_features)
    horizon      : nombre de jours à prévoir

    Retourne
    --------
    np.ndarray de shape (horizon,) avec valeurs >= 0
    """
    df_feat = build_xgb_features(series)
    if df_feat.empty or len(df_feat) < 2:
        return np.zeros(horizon)

    # Buffer des dernières valeurs observées (pour les moyennes mobiles)
    history = list(series.values[-14:])

    last_date  = series.index[-1]
    last_trend = int(df_feat["trend"].iloc[-1])

    preds = []
    for step in range(horizon):
        next_date = last_date + pd.Timedelta(days=step + 1)
        dow   = next_date.dayofweek
        month = next_date.month

        # Lags depuis l'historique glissant
        lag_1  = history[-1]  if len(history) >= 1  else 0.0
        lag_2  = history[-2]  if len(history) >= 2  else 0.0
        lag_3  = history[-3]  if len(history) >= 3  else 0.0
        lag_7  = history[-7]  if len(history) >= 7  else 0.0
        lag_14 = history[-14] if len(history) >= 14 else 0.0

        ma_3  = float(np.mean(history[-3:]))  if len(history) >= 3  else lag_1
        ma_7  = float(np.mean(history[-7:]))  if len(history) >= 7  else ma_3
        ma_14 = float(np.mean(history[-14:])) if len(history) >= 14 else ma_7

        row = {
            "lag_1":        lag_1,
            "lag_2":        lag_2,
            "lag_3":        lag_3,
            "lag_7":        lag_7,
            "lag_14":       lag_14,
            "ma_3":         ma_3,
            "ma_7":         ma_7,
            "ma_14":        ma_14,
            "dayofweek":    dow,
            "month":        month,
            "is_weekend":   int(dow >= 5),
            "trend":        last_trend + step + 1,
            "dayofweek_sin": np.sin(2 * np.pi * dow / 7),
            "dayofweek_cos": np.cos(2 * np.pi * dow / 7),
            "month_sin":    np.sin(2 * np.pi * month / 12),
            "month_cos":    np.cos(2 * np.pi * month / 12),
        }

        X_row = pd.DataFrame([row])[feature_cols]
        X_scaled = scaler.transform(X_row)
        p = float(max(model.predict(X_scaled)[0], 0.0))
        preds.append(p)
        history.append(p)

    return np.array(preds)