import os
import pickle
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sqlalchemy import create_engine

# ========== PRODUIT 33, PAYS 1 ==========
PRODUCT_ID = 33
COUNTRY_ID = 1
HORIZON = 30
# =========================================

engine = create_engine('mysql+mysqlconnector://root:@localhost/pfe_db')

# 1. Récupération de la série temporelle
query = f"""
    SELECT DATE(date_time) AS date, COUNT(*) AS y
    FROM sales s
    JOIN depot d ON s.depot_id = d.depot_id
    WHERE s.ref_product = {PRODUCT_ID} AND d.country_id = {COUNTRY_ID} AND s.freeproduct = 0
    GROUP BY DATE(date_time)
    ORDER BY date
"""
df = pd.read_sql(query, engine, parse_dates=['date'])
if df.empty:
    raise Exception(f"Aucune donnée pour produit {PRODUCT_ID}, pays {COUNTRY_ID}")
df.set_index('date', inplace=True)
series = df.resample('D').sum().fillna(0)['y']

train = series[:-HORIZON]
test = series[-HORIZON:]

# 2. SARIMA
sarima_path = f"models/sarima_{PRODUCT_ID}_{COUNTRY_ID}.pkl"
if os.path.exists(sarima_path):
    with open(sarima_path, 'rb') as f:
        sarima = pickle.load(f)
    pred = sarima.forecast(steps=HORIZON)
    plt.figure(figsize=(10,5))
    plt.plot(train.index, train, label='Entraînement')
    plt.plot(test.index, test, label='Réel (test)')
    plt.plot(test.index, pred, label='Prévision SARIMA', linestyle='--')
    plt.title(f'SARIMA - Produit {PRODUCT_ID} - Pays {COUNTRY_ID}')
    plt.legend()
    os.makedirs('Images', exist_ok=True)
    plt.savefig(f'Images/sarima_results_{PRODUCT_ID}_{COUNTRY_ID}.png', dpi=150)
    plt.close()
    print("SARIMA figure générée")
else:
    print(f"Modèle SARIMA introuvable : {sarima_path}")

# 3. Prophet
prophet_path = f"models/prophet_{PRODUCT_ID}_{COUNTRY_ID}.pkl"
if os.path.exists(prophet_path):
    with open(prophet_path, 'rb') as f:
        prophet_model = pickle.load(f)
    df_prophet = series.reset_index()
    df_prophet.columns = ['ds', 'y']
    train_df = df_prophet.iloc[:-HORIZON]
    test_df = df_prophet.iloc[-HORIZON:]
    future = prophet_model.make_future_dataframe(periods=HORIZON)
    forecast = prophet_model.predict(future)
    y_pred_log = forecast.iloc[-HORIZON:]['yhat'].values
    y_pred = np.maximum(np.expm1(y_pred_log), 0)
    plt.figure(figsize=(10,5))
    plt.plot(pd.to_datetime(train_df['ds']), train_df['y'], label='Entraînement')
    plt.plot(pd.to_datetime(test_df['ds']), test_df['y'], label='Réel (test)')
    plt.plot(pd.to_datetime(test_df['ds']), y_pred, label='Prévision Prophet', linestyle='--')
    plt.title(f'Prophet - Produit {PRODUCT_ID} - Pays {COUNTRY_ID}')
    plt.legend()
    plt.savefig(f'Images/prophet_results_{PRODUCT_ID}_{COUNTRY_ID}.png', dpi=150)
    plt.close()
    print("Prophet figure générée")
else:
    print(f"Modèle Prophet introuvable : {prophet_path}")

# 4. XGBoost
xgb_model_path = f"models/xgboost_model_{PRODUCT_ID}_{COUNTRY_ID}.pkl"
scaler_path = f"models/xgboost_scaler_{PRODUCT_ID}_{COUNTRY_ID}.pkl"
features_path = f"models/xgboost_features_{PRODUCT_ID}_{COUNTRY_ID}.pkl"
if os.path.exists(xgb_model_path):
    model = joblib.load(xgb_model_path)
    scaler = joblib.load(scaler_path)
    feature_cols = joblib.load(features_path)
    
    # Fonction de création des features (identique à l'entraînement)
    lags = [1,2,3,7,14]
    windows = [3,7,14]
    def create_features(series, lags, windows):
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
        # Garder uniquement les colonnes attendues (feature_cols)
        return df[feature_cols], df['y']
    
    full_series = pd.concat([train, test])
    X_full, y_full = create_features(full_series, lags, windows)
    test_start_idx = len(X_full) - len(test)
    X_test = X_full.iloc[test_start_idx:]
    X_test_scaled = scaler.transform(X_test)
    y_pred = model.predict(X_test_scaled)
    y_pred = np.maximum(y_pred, 0)
    
    plt.figure(figsize=(10,5))
    plt.plot(train.index, train, label='Entraînement')
    plt.plot(test.index, test, label='Réel (test)')
    plt.plot(test.index, y_pred, label='Prévision XGBoost', linestyle='--')
    plt.title(f'XGBoost - Produit {PRODUCT_ID} - Pays {COUNTRY_ID}')
    plt.legend()
    plt.savefig(f'Images/xgboost_results_{PRODUCT_ID}_{COUNTRY_ID}.png', dpi=150)
    plt.close()
    print("XGBoost figure générée")
else:
    print(f"Modèle XGBoost introuvable : {xgb_model_path}")

print("Terminé.")