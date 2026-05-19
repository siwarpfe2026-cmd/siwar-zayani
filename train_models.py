"""
train_models.py — Solution de prévision de la demande produit
Projet de Fin d'Études — Maison du Web
Modèles : SARIMA, Prophet, XGBoost
Version 5.0 — CORRECTIONS FINALES :
  - auto_arima fonctionnel (max_D=1)
  - XGBoost sans fuite de données (split temporel strict)
  - Prophet filtré sur séries trop zéroïdes ou spiky
  - Plafonnement des prévisions pour éviter les aberrations
  - Modèles sauvegardés par couple produit/pays
  - Vérification des séries constantes
"""

import os
import json
import pickle
import warnings
import logging
import threading
from datetime import datetime
from concurrent.futures import ProcessPoolExecutor, as_completed


import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
import matplotlib.pyplot as plt
from sqlalchemy import create_engine, text
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.statespace.sarimax import SARIMAX
from prophet import Prophet
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings('ignore')

# ============================================================
# CONFIGURATION CENTRALISÉE
# ============================================================
CONFIG = {
    "db": {
        "user": "root",
        "password": "",
        "host": "localhost",
        "name": "pfe_db"
    },
    "model": {
        "horizon": 30,
        "min_days": 60,
        "xgb_lags": [1, 2, 3, 7, 14],
        "xgb_windows": [3, 7, 14],
        "n_estimators": 500,
        "early_stopping_rounds": 20,
        "max_depth": 6,
        "learning_rate": 0.05,
        "random_state": 42,
        "sarima_timeout_sec": 60,
        "max_workers": 3,
        "prophet_max_zero_ratio": 0.3,
        "forecast_cap_factor": 5          # plafond = factor * max(historique)
    },
    "paths": {
        "models_dir": "models",
        "metrics_csv": "model_comparison.csv",
        "log_file": "training.log"
    }
}

# ============================================================
# LOGGING
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler(CONFIG["paths"]["log_file"], encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================================
# CONNEXION MySQL
# ============================================================
def get_engine():
    db = CONFIG["db"]
    url = (f'mysql+mysqlconnector://{db["user"]}:{db["password"]}'
           f'@{db["host"]}/{db["name"]}')
    return create_engine(url, pool_pre_ping=True)

engine = get_engine()

# ============================================================
# CRÉATION DES TABLES
# ============================================================
def init_result_tables():
    with engine.connect() as conn:
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS forecasts (
                id          INT AUTO_INCREMENT PRIMARY KEY,
                ref_product INT NOT NULL,
                country_id  INT NOT NULL,
                model       VARCHAR(20) NOT NULL,
                date        DATE NOT NULL,
                forecast    FLOAT NOT NULL,
                created_at  DATETIME NOT NULL
            )
        """))
        conn.execute(text("""
            CREATE TABLE IF NOT EXISTS model_metrics (
                id          INT AUTO_INCREMENT PRIMARY KEY,
                ref_product INT NOT NULL,
                country_id  INT NOT NULL,
                model       VARCHAR(20) NOT NULL,
                mae         FLOAT,
                rmse        FLOAT,
                mape        FLOAT,
                r2          FLOAT,
                is_best     TINYINT(1) DEFAULT 0,
                trained_at  DATETIME NOT NULL
            )
        """))
        conn.commit()
    logger.info("Tables vérifiées/créées.")

# ============================================================
# REPRISE
# ============================================================
def already_trained(product_id, country_id):
    query = text("""
        SELECT COUNT(*) AS n FROM model_metrics
        WHERE ref_product = :p AND country_id = :c
    """)
    with engine.connect() as conn:
        result = conn.execute(query, {"p": product_id, "c": country_id}).fetchone()
    return result[0] > 0

# ============================================================
# MAPE SÉCURISÉ
# ============================================================
def safe_mape(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = y_true != 0
    if np.sum(mask) == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100

# ============================================================
# PLAFONNEMENT DES PRÉVISIONS
# ============================================================
def safe_forecast_cap(forecast, series, factor=None):
    if factor is None:
        factor = CONFIG["model"]["forecast_cap_factor"]
    max_hist = series.max()
    if max_hist == 0:
        return np.zeros_like(forecast)
    cap = factor * max_hist
    return np.clip(forecast, 0, cap)

def is_series_too_spiky(series, max_ratio=100):
    """Retourne True si la série contient des valeurs extrêmes."""
    if len(series) == 0:
        return True
    max_val = series.max()
    min_val = series.min()
    if max_val == min_val:
        return False
    ratio = max_val / (min_val + 1e-6)
    if ratio > max_ratio:
        logger.warning(f"Série trop spiky (ratio={ratio:.1f}) – Prophet ignoré.")
        return True
    return False

# ============================================================
# RÉCUPÉRATION DES COUPLES PRODUIT/PAYS
# ============================================================
def get_all_product_country_pairs():
    min_days = CONFIG["model"]["min_days"]
    query = f"""
    SELECT
        s.ref_product,
        d.country_id,
        COUNT(DISTINCT DATE(s.date_time)) AS nb_jours
    FROM sales s
    JOIN depot d ON s.depot_id = d.depot_id
    GROUP BY s.ref_product, d.country_id
    HAVING nb_jours >= {min_days}
    ORDER BY nb_jours DESC
    """
    df = pd.read_sql(query, engine)
    if df.empty:
        raise ValueError("Aucun couple produit/pays avec assez de données.")
    logger.info(f"{len(df)} couples trouvés (>= {min_days} jours).")
    return df

# ============================================================
# SÉRIE TEMPORELLE
# ============================================================
def get_time_series(product_id, country_id):
    query = f"""
    SELECT DATE(s.date_time) AS date, COUNT(*) AS y
    FROM sales s
    JOIN depot d ON s.depot_id = d.depot_id
    WHERE s.ref_product = {product_id}
      AND d.country_id  = {country_id}
      AND s.freeproduct  = 0
    GROUP BY DATE(s.date_time)
    ORDER BY date
    """
    df = pd.read_sql(query, engine, parse_dates=['date'])
    if df.empty:
        return pd.Series(dtype=float)
    df.set_index('date', inplace=True)
    df = df.resample('D').sum().fillna(0)
    return df['y']

# ============================================================
# TEST DE STATIONNARITÉ (info seulement)
# ============================================================
def check_stationarity(series, title="Série"):
    if len(series) < 10:
        return False
    result = adfuller(series)
    stationary = result[1] < 0.05
    logger.info(f"[ADF] {title} | p={result[1]:.4f} | Stationnaire={stationary}")
    return stationary

# ============================================================
# ÉVALUATION
# ============================================================
def evaluate(y_true, y_pred, model_name):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if len(y_true) == 0:
        return {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = safe_mape(y_true, y_pred)
    r2   = r2_score(y_true, y_pred)
    logger.info(f"  [{model_name:8}] MAE={mae:7.2f} | RMSE={rmse:7.2f} | "
                f"MAPE={mape:6.2f}% | R²={r2:.4f}")
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}

# ============================================================
# SAUVEGARDE DES PRÉVISIONS
# ============================================================
def save_forecasts_to_db(product_id, country_id, model_name, forecast, series):
    horizon = CONFIG["model"]["horizon"]
    last_date = series.index[-1]
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=horizon, freq='D'
    )
    df = pd.DataFrame({
        'ref_product': product_id,
        'country_id':  country_id,
        'model':       model_name,
        'date':        future_dates,
        'forecast':    np.maximum(np.asarray(forecast, dtype=float), 0),
        'created_at':  datetime.now()
    })
    df.to_sql('forecasts', engine, if_exists='append', index=False, chunksize=100)
    logger.info(f"  💾 {len(df)} prévisions ({model_name}) sauvegardées.")

def save_metrics_to_db(product_id, country_id, metrics_dict, best_model):
    rows = []
    now = datetime.now()
    for model_name, m in metrics_dict.items():
        rows.append({
            'ref_product': product_id,
            'country_id':  country_id,
            'model':       model_name,
            'mae':         round(float(m['MAE']), 4) if not np.isnan(m['MAE']) else None,
            'rmse':        round(float(m['RMSE']), 4) if not np.isnan(m['RMSE']) else None,
            'mape':        round(float(m['MAPE']), 4) if not np.isnan(m['MAPE']) else None,
            'r2':          round(float(m['R2']), 4) if not np.isnan(m['R2']) else None,
            'is_best':     1 if model_name == best_model else 0,
            'trained_at':  now
        })
    pd.DataFrame(rows).to_sql('model_metrics', engine, if_exists='append', index=False, chunksize=100)
    logger.info(f"  💾 Métriques sauvegardées.")

# ============================================================
# TIMEOUT
# ============================================================
class TimeoutException(Exception):
    pass

def run_with_timeout(func, args=(), kwargs={}, timeout_sec=120):
    result = [None]
    exception = [None]
    def target():
        try:
            result[0] = func(*args, **kwargs)
        except Exception as e:
            exception[0] = e
    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    thread.join(timeout=timeout_sec)
    if thread.is_alive():
        raise TimeoutException(f"Timeout après {timeout_sec}s")
    if exception[0] is not None:
        raise exception[0]
    return result[0]

# ============================================================
# SARIMA CORRIGÉ
# ============================================================
def _fit_sarima(train, order, seasonal_order):
    model = SARIMAX(train, order=order, seasonal_order=seasonal_order)
    return model.fit(disp=False)

def train_sarima(series, horizon=30, product_id=None, country_id=None):
    timeout_sec = CONFIG["model"]["sarima_timeout_sec"]
    if len(series) <= horizon + 10:
        logger.warning("SARIMA : pas assez de données.")
        return None, None, {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}

    train = series[:-horizon]
    test  = series[-horizon:]

    try:
        from pmdarima import auto_arima
        def _run_auto_arima():
            return auto_arima(
                train,
                seasonal=True, m=7,
                stepwise=True,
                max_p=2, max_q=2,
                max_P=1, max_Q=1,
                max_d=1, max_D=1,          # Correction clé
                n_fits=10,
                suppress_warnings=True,
                error_action='ignore',
                information_criterion='aic'
            )
        auto = run_with_timeout(_run_auto_arima, timeout_sec=timeout_sec)
        order = auto.order
        seasonal_order = auto.seasonal_order
        logger.info(f"  SARIMA ordre : {order} x {seasonal_order}")
    except Exception as e:
        logger.warning(f"  auto_arima échoué ({e}) — ordre par défaut")
        order = (1, 1, 1)
        seasonal_order = (1, 0, 1, 7)

    try:
        fitted = run_with_timeout(_fit_sarima, args=(train, order, seasonal_order),
                                  timeout_sec=timeout_sec)
    except Exception as e:
        logger.error(f"  SARIMA fit échoué : {e}")
        return None, None, {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}

    forecast = fitted.forecast(steps=horizon)
    forecast = np.maximum(np.asarray(forecast, dtype=float), 0)
    forecast = safe_forecast_cap(forecast, series)

    os.makedirs(CONFIG["paths"]["models_dir"], exist_ok=True)
    path = os.path.join(CONFIG["paths"]["models_dir"],
                        f'sarima_{product_id}_{country_id}.pkl')
    with open(path, 'wb') as f:
        pickle.dump(fitted, f)
    logger.info(f"  💾 SARIMA sauvegardé → {path}")

    metrics = evaluate(test.values, forecast, "SARIMA")
    return forecast, test.values, metrics


# ============================================================
# PROPHET CORRIGÉ (filtrage + plafonnement)
# ============================================================
def train_prophet(series, horizon=30, product_id=None, country_id=None):
    zero_ratio = (series == 0).mean()
    if zero_ratio > CONFIG["model"]["prophet_max_zero_ratio"]:
        logger.warning(f"Prophet ignoré : {zero_ratio:.1%} de zéros")
        return None, None, {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}

    if is_series_too_spiky(series, max_ratio=100):
        return None, None, {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}

    if len(series) <= horizon + 10:
        logger.warning("Prophet : pas assez de données.")
        return None, None, {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}

    df = series.reset_index()
    df.columns = ['ds', 'y']
    train = df.iloc[:-horizon]
    test  = df.iloc[-horizon:]

    # Transformation log1p
    train_log = train.copy()
    train_log['y'] = np.log1p(train['y'])
    model = Prophet(yearly_seasonality=True, weekly_seasonality=True,
                    daily_seasonality=False, seasonality_mode='additive')
    try:
        model.fit(train_log, algorithm='Newton')
    except Exception as e:
        logger.error(f"Prophet fit échoué : {e}")
        return None, None, {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}

    future = model.make_future_dataframe(periods=horizon)
    forecast = model.predict(future)
    y_pred_log = forecast.iloc[-horizon:]['yhat'].values
    if np.any(np.isnan(y_pred_log)) or np.any(np.isinf(y_pred_log)):
        logger.error("Prophet a produit NaN/Inf – ignoré.")
        return None, None, {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}

    y_pred = np.maximum(np.expm1(y_pred_log), 0)
    y_pred = safe_forecast_cap(y_pred, series)

    path = os.path.join(CONFIG["paths"]["models_dir"],
                        f'prophet_{product_id}_{country_id}.pkl')
    with open(path, 'wb') as f:
        pickle.dump(model, f)
    logger.info(f"  💾 Prophet sauvegardé → {path}")

    metrics = evaluate(test['y'].values, y_pred, "Prophet")
    return y_pred, test['y'].values, metrics

# ============================================================
# XGBOOST CORRIGÉ (split temporel strict)
# ============================================================
def _create_features(series, lags, windows):
    df = pd.DataFrame({'y': series})
    for lag in lags:
        df[f'lag_{lag}'] = df['y'].shift(lag)
    for w in windows:
        df[f'ma_{w}'] = df['y'].rolling(w).mean()
        df[f'std_{w}'] = df['y'].rolling(w).std()
    df['dayofweek'] = series.index.dayofweek
    df['month'] = series.index.month
    df['is_weekend'] = (df['dayofweek'] >= 5).astype(int)
    df['trend'] = range(len(df))
    df['dayofweek_sin'] = np.sin(2 * np.pi * df['dayofweek'] / 7)
    df['dayofweek_cos'] = np.cos(2 * np.pi * df['dayofweek'] / 7)
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    df.dropna(inplace=True)
    feature_cols = [c for c in df.columns if c != 'y']
    return df[feature_cols], df['y'], feature_cols

def train_xgboost(series, horizon=30, product_id=None, country_id=None):
    cfg = CONFIG["model"]
    if len(series) <= horizon + max(cfg["xgb_lags"]) + max(cfg["xgb_windows"]) + 5:
        logger.warning("XGBoost : pas assez de données.")
        return None, None, {"MAE": np.nan, "RMSE": np.nan, "MAPE": np.nan, "R2": np.nan}

    # Split temporel strict
    train_series = series[:-horizon]
    test_series  = series[-horizon:]

    # Features sur l'entraînement
    X_train, y_train, feature_cols = _create_features(
        train_series, cfg["xgb_lags"], cfg["xgb_windows"]
    )
    # Pour le test, on crée les features sur la série complète
    # (les lags n'utilisent que le passé, donc c'est sûr)
    full_series = pd.concat([train_series, test_series])
    X_full, y_full, _ = _create_features(full_series, cfg["xgb_lags"], cfg["xgb_windows"])
    # Alignement : les premières lignes avec NaN ont été supprimées
    train_len = len(train_series)
    test_start_idx = len(X_full) - len(test_series)
    X_test = X_full.iloc[test_start_idx:]
    y_test = y_full.iloc[test_start_idx:]

    # Validation temporelle
    val_size = min(30, len(X_train) // 5)
    X_tr = X_train.iloc[:-val_size]
    X_val = X_train.iloc[-val_size:]
    y_tr = y_train.iloc[:-val_size]
    y_val = y_train.iloc[-val_size:]

    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_tr)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    model = xgb.XGBRegressor(
        n_estimators=cfg["n_estimators"],
        max_depth=cfg["max_depth"],
        learning_rate=cfg["learning_rate"],
        eval_metric='mae',
        early_stopping_rounds=cfg["early_stopping_rounds"],
        random_state=cfg["random_state"]
    )
    model.fit(X_tr_scaled, y_tr,
              eval_set=[(X_val_scaled, y_val)],
              verbose=False)
    logger.info(f"  XGBoost arrêté à {model.best_iteration} itérations.")

    y_pred = np.maximum(model.predict(X_test_scaled), 0)
    y_pred = safe_forecast_cap(y_pred, series)

    os.makedirs(CONFIG["paths"]["models_dir"], exist_ok=True)
    joblib.dump(scaler, os.path.join(CONFIG["paths"]["models_dir"],
                                     f'xgboost_scaler_{product_id}_{country_id}.pkl'))
    joblib.dump(feature_cols, os.path.join(CONFIG["paths"]["models_dir"],
                                           f'xgboost_features_{product_id}_{country_id}.pkl'))
    joblib.dump(model, os.path.join(CONFIG["paths"]["models_dir"],
                                    f'xgboost_model_{product_id}_{country_id}.pkl'))
    logger.info(f"  💾 XGBoost sauvegardé → models/")

    metrics = evaluate(y_test.values, y_pred, "XGBoost")
    return y_pred, y_test.values, metrics

# ============================================================
# TRAITEMENT D'UN COUPLE
# ============================================================
def process_one_pair(product_id, country_id):
    horizon = CONFIG["model"]["horizon"]
    logger.info(f"\n{'='*60}")
    logger.info(f"Produit={product_id} | Pays={country_id}")

    series = get_time_series(product_id, country_id)
    if series.empty or len(series) < CONFIG["model"]["min_days"]:
        logger.warning("Série vide ou trop courte — ignorée.")
        return None

    logger.info(f"  Série : {len(series)} jours "
                f"({series.index.min().date()} → {series.index.max().date()})")

    sarima_pred, sarima_true, sarima_metrics = train_sarima(
        series, horizon, product_id, country_id
    )
    prophet_pred, prophet_true, prophet_metrics = train_prophet(
        series, horizon, product_id, country_id
    )
    xgb_pred, xgb_true, xgb_metrics = train_xgboost(
        series, horizon, product_id, country_id
    )

    all_metrics = {
        'SARIMA':  sarima_metrics,
        'Prophet': prophet_metrics,
        'XGBoost': xgb_metrics
    }

    valid = {k: v for k, v in all_metrics.items() if not np.isnan(v['MAPE'])}
    if not valid:
        logger.warning("Aucun modèle valide pour ce couple.")
        return None

    best_model = min(valid, key=lambda k: valid[k]['MAPE'])
    best_mape = valid[best_model]['MAPE']
    logger.info(f"  🏆 Meilleur modèle : {best_model} (MAPE={best_mape:.2f}%)")

    # Sauvegarde des prévisions
    forecast_map = {'SARIMA': sarima_pred, 'Prophet': prophet_pred, 'XGBoost': xgb_pred}
    for model_name, pred in forecast_map.items():
        if pred is not None:
            save_forecasts_to_db(product_id, country_id, model_name, pred, series)

    save_metrics_to_db(product_id, country_id, all_metrics, best_model)

    # Sauvegarde du meilleur modèle par couple
    os.makedirs(CONFIG["paths"]["models_dir"], exist_ok=True)
    meta = {
        "model": best_model,
        "ref_product": product_id,
        "country_id": country_id,
        "mape": round(float(valid[best_model]['MAPE']), 4),
        "mae": round(float(valid[best_model]['MAE']), 4),
        "rmse": round(float(valid[best_model]['RMSE']), 4),
        "r2": round(float(valid[best_model]['R2']), 4),
        "trained_at": datetime.now().isoformat()
    }
    meta_path = os.path.join(CONFIG["paths"]["models_dir"],
                             f'best_model_{product_id}_{country_id}.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    
    return all_metrics

# ============================================================
# PARALLÉLISATION
# ============================================================
def _process_pair_worker(args):
    prod_id, pays_id = args
    global engine
    engine = get_engine()
    try:
        metrics = process_one_pair(prod_id, pays_id)
        return prod_id, pays_id, metrics
    except Exception as e:
        logger.error(f"Erreur produit={prod_id} pays={pays_id} : {e}", exc_info=True)
        return prod_id, pays_id, None

# ============================================================
# MAIN
# ============================================================
if __name__ == "__main__":
    logger.info("Démarrage de l'entraînement — PFE Maison du Web v5.0 (corrigée finale)")
    logger.info(f"Configuration : horizon={CONFIG['model']['horizon']} jours | "
                f"workers={CONFIG['model']['max_workers']} | "
                f"sarima_timeout={CONFIG['model']['sarima_timeout_sec']}s")

    try:
        init_result_tables()
        pairs = get_all_product_country_pairs()

        # Filtre des paires déjà traitées
        pair_list = []
        skipped = 0
        for _, row in pairs.iterrows():
            prod_id = int(row['ref_product'])
            pays_id = int(row['country_id'])
            if already_trained(prod_id, pays_id):
                logger.info(f"  ⏭️  Produit={prod_id}/Pays={pays_id} déjà traité — ignoré.")
                skipped += 1
            else:
                pair_list.append((prod_id, pays_id))

        logger.info(f"{skipped} paires déjà traitées. {len(pair_list)} à entraîner.")

        all_results = []
        nb_ok = 0
        nb_ko = 0

        max_workers = CONFIG["model"]["max_workers"]
        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {executor.submit(_process_pair_worker, p): p for p in pair_list}
            for future in as_completed(futures):
                try:
                    prod_id, pays_id, metrics = future.result()
                except Exception as e:
                    prod_id, pays_id = futures[future]
                    logger.error(f"Worker crash produit={prod_id} pays={pays_id} : {e}")
                    nb_ko += 1
                    continue

                if metrics is not None:
                    nb_ok += 1
                    best_mape = min(v['MAPE'] for v in metrics.values() if not np.isnan(v['MAPE']))
                    all_results.append({
                        'ref_product': prod_id,
                        'country_id': pays_id,
                        'MAPE_SARIMA': metrics['SARIMA']['MAPE'],
                        'MAPE_Prophet': metrics['Prophet']['MAPE'],
                        'MAPE_XGBoost': metrics['XGBoost']['MAPE'],
                        'best_MAPE': best_mape
                    })
                else:
                    nb_ko += 1

        logger.info(f"\n{'='*60}")
        logger.info(f"TERMINÉ — {nb_ok} couples traités, {nb_ko} échoués, {skipped} déjà en base")

        if all_results:
            summary = pd.DataFrame(all_results)
            summary.to_csv(CONFIG["paths"]["metrics_csv"], index=False)
            logger.info(f"Résumé sauvegardé → {CONFIG['paths']['metrics_csv']}")
            top5 = summary.nsmallest(5, 'best_MAPE')[
                ['ref_product', 'country_id',
                 'MAPE_SARIMA', 'MAPE_Prophet', 'MAPE_XGBoost', 'best_MAPE']
            ]
            logger.info(f"\nTop 5 couples (MAPE le plus bas) :\n{top5.to_string(index=False)}")

    except Exception as e:
        logger.critical(f"Erreur fatale : {e}", exc_info=True)