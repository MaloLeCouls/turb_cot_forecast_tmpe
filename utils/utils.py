import json
import pandas as pd
import numpy as np
from lightgbm import LGBMRegressor
import optuna
from typing import List, Optional, Union
from pathlib import Path
from turb_cot_forecast.schemas.data_water_temp import WaterTemp
from turb_cot_forecast.schemas.data_weather import Weather
from turb_cot_forecast.schemas.data_pred import Pred
from dataclasses import asdict, dataclass
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error

import pandas as pd 
import numpy as np 

# Feature engineering
def build_features_daily(target, df_input, horizon=7, is_inference=False, df_forecast=None):
    """
    Build features from input data.
    """
    
    df = df_input.copy()
    new_features = {}

    flow_cols = [col for col in df.columns if col.startswith("flow_")]

    target_cols = []
    for h in range(1, horizon + 1):
        col = f"{target}_t+{h}"
        new_features[col] = df[target].shift(-h)
        target_cols.append(col)

    #Lags
    for col in ['precipitation_sum','surface_temperature_celsius_max','relative_humidity_percent_max','TMPE']:
        for lag in range(1,horizon+1):
            new_features[f"{col}_lag{lag}"] = df[col].shift(lag) 

    # --- ROLLING ---
    windows = [3, 7, 15, 30]
    for col in ["TURB", "COT"]:
        for w in windows:
            new_features[f"{col}_rollmean_{w}"] = df[col].rolling(w).mean()
            new_features[f"{col}_rollmax_{w}"] = df[col].rolling(w).max()
            new_features[f"{col}_rollsum_{w}"] = df[col].rolling(w).sum()

    for col in flow_cols + ["precipitation_sum"]:
        for w in windows:
            new_features[f"{col}_rollmean_{w}"] = df[col].rolling(w).mean()
            new_features[f"{col}_rollmax_{w}"] = df[col].rolling(w).max()
            new_features[f"{col}_rollsum_{w}"] = df[col].rolling(w).sum()

    # --- DYNAMICS ---
    flow_cols = [col for col in df.columns if col.startswith("flow_")]
    for h in range(1, horizon + 1):
        dh_target = df[target].diff(h)
        new_features[f"d{target}_{h}"] = dh_target
        new_features[f"acc{target}_{h}"] = dh_target.diff(h)

        for flow_col in flow_cols:
            dh_debit = df[flow_col].diff(h)
            new_features[f"dflow_{flow_col}_{h}"] = dh_debit
            new_features[f"accflow_{flow_col}_{h}"] = dh_debit.diff(h)

    # --- SEASONALITY ---
    new_features["sin_doy"] = np.sin(2 * np.pi * df.index.dayofyear / 365)
    new_features["cos_doy"] = np.cos(2 * np.pi * df.index.dayofyear / 365)

    # --- INTERACTIONS ---
    for flow_col in flow_cols:
        new_features[f"precipitation_sum_x_{flow_col}"] = df["precipitation_sum"] * df[flow_col]
    new_features[f"precipitation_sum_x_d{target}"] = df["precipitation_sum"] * df[target].diff()
    
    new_features["precipitation_sum_max3"] = df["precipitation_sum"].rolling(3).max()
    new_features["precipitation_sum_max7"] = df["precipitation_sum"].rolling(7).max()
    new_features["precipitation_sum_gradient"] = df["precipitation_sum"].diff()

    # --- API ---
    new_features['API_saturation_sol'] = df['precipitation_sum'].ewm(alpha=1 - 0.85, adjust=False).mean() * (1 / (1 - 0.85))
    
    for flow_col in flow_cols:
        delta_debit = df[flow_col].diff()
        new_features[f'choc_lessivage_{flow_col}'] = new_features['API_saturation_sol'] * delta_debit
    
    if not is_inference:
        np.random.seed(42) 
        new_features["SHADOW_RANDOM_NOISE"] = np.random.normal(0, 1, len(df))
        for h in range(1, horizon + 1):
            new_features[f"precipitation_sum_forecast_t+{h}"] = df["precipitation_sum"].shift(-h)
            new_features[f"surface_temperature_celsius_max_forecast_t+{h}"] = df["surface_temperature_celsius_max"].shift(-h)
            new_features[f"relative_humidity_percent_max_forecast_t+{h}"] = df["relative_humidity_percent_max"].shift(-h)
    else:
        for h in range(1, horizon + 1):
            new_features[f"precipitation_sum_forecast_t+{h}"] = df_forecast["precipitation_sum"].iloc[h-1]
            new_features[f"surface_temperature_celsius_max_forecast_t+{h}"] = df_forecast["surface_temperature_celsius_max"].iloc[h-1]
            new_features[f"relative_humidity_percent_max_forecast_t+{h}"] = df_forecast["relative_humidity_percent_max"].iloc[h-1]
    
    # --- 10. FINAL MERGE AND CLEANING ---
    df_new_features = pd.DataFrame(new_features, index=df.index)
    df = pd.concat([df, df_new_features], axis=1)

    if target in df.columns:
        del df[target]
    
    if not is_inference:
        return df.dropna(), target_cols
    else:
        if len(df) == 0:
            raise ValueError("No valid data after removing NaN values")
        return df.iloc[[-1]], target_cols


# Clean target data
def remove_sudden_spikes(target, data, max_rejets_consecutifs=3):
    df = data.copy()
    valeurs_brutes = df[target].values
    valeurs_propres = []
    
    historique_valides = []

    if target == 'TURB':
        seuil_pourcentage=1.0
        seuil_absolu_min=5.0
    elif target == 'COT':
        seuil_pourcentage=0.1
        seuil_absolu_min=0.1

    compteur_rejets = 0 
    
    for val_actuelle in valeurs_brutes:
        if pd.isna(val_actuelle):
            valeurs_propres.append(np.nan)
            continue
            
        if len(historique_valides) == 0:
            valeurs_propres.append(val_actuelle)
            historique_valides.append(val_actuelle)
            continue
            
        dernier_valide = historique_valides[-1]
        saut_absolu = abs(val_actuelle - dernier_valide)
        seuil_dynamique = max(seuil_absolu_min, dernier_valide * seuil_pourcentage)
        
        if saut_absolu > seuil_dynamique and compteur_rejets < max_rejets_consecutifs:
            compteur_rejets += 1
            
            mediane_remplacement = np.median(historique_valides[-3:])
            valeurs_propres.append(mediane_remplacement)
            historique_valides.append(mediane_remplacement)
            
        else:
            compteur_rejets = 0
            
            valeurs_propres.append(val_actuelle)
            historique_valides.append(val_actuelle)
            
    df[f'{target}_clean'] = valeurs_propres
    del df[target]
    df.columns = [target]
    return df

def build_features_hourly(target, df_input, horizon=24, is_inference=False, df_forecast = None):
    
    df = df_input.copy()
    df[f'{target}'] = df[f'{target}'].interpolate(method='time')

    # --- DICTIONARY TO PREVENT FRAGMENTATION ---
    new_features = {}

    # ---- Debit name
    flow_cols = [col for col in df.columns if col.startswith("flow_")]

    # --- 1. TARGETS ---
    target_cols = []
    for h in range(1, horizon + 1):
        col = f"{target}_t+{h}"
        new_features[col] = df[target].shift(-h)
        target_cols.append(col)

    windows = [2, 5, 10, 15, 24, 48]

    has_humidity = df['relative_humidity_percent_max'].notna().any()

    cols_to_lag = ['precipitation_sum', 'surface_temperature_celsius_max']
    
    if has_humidity:
        cols_to_lag.append('relative_humidity_percent_max')
    else:
        df = df.drop(columns=['relative_humidity_percent_max'])

    # Lags
    for col in cols_to_lag:
        for lag in windows:
            new_features[f"{col}_lag{lag}"] = df[col].shift(lag)

    # --- 3. ROLLING (Smoothing and accumulation) ---
    for w in windows:
        new_features[f"{target}_rollmean_{w}"] = df[target].rolling(w).mean()
        new_features[f"{target}_rollmax_{w}"] = df[target].rolling(w).max()
        new_features[f"{target}_rollsum_{w}"] = df[target].rolling(w).sum()

    for col in flow_cols + ["precipitation_sum"]:
        for w in windows:
            new_features[f"{col}_rollmean_{w}"] = df[col].rolling(w).mean()
            new_features[f"{col}_rollmax_{w}"] = df[col].rolling(w).max()
            new_features[f"{col}_rollsum_{w}"] = df[col].rolling(w).sum()

    # --- 4. DYNAMICS (Velocity and acceleration) ---
    flow_cols = [col for col in df.columns if col.startswith("flow_")]
    for h in range(1, horizon + 1):
        dh_target = df[target].diff(h)
        new_features[f"d{target}_{h}"] = dh_target
        new_features[f"acc{target}_{h}"] = dh_target.diff(h)

        for flow_col in flow_cols:
            dh_debit = df[flow_col].diff(h)
            new_features[f"dflow_{flow_col}_{h}"] = dh_debit
            new_features[f"accflow_{flow_col}_{h}"] = dh_debit.diff(h) 

    # --- 5. SEASONALITY ---
    new_features["sin_doy"] = np.sin(2 * np.pi * df.index.dayofyear / 365)
    new_features["cos_doy"] = np.cos(2 * np.pi * df.index.dayofyear / 365)

    # --- 6. INTERACTIONS ---
    for flow_col in flow_cols:
        new_features[f"precipitation_sum_x_{flow_col}"] = df["precipitation_sum"] * df[flow_col]
    new_features[f"precipitation_sum_x_d{target}"] = df["precipitation_sum"] * df[target].diff()
    
    new_features["precipitation_sum_max3"]  = df["precipitation_sum"].rolling(3).max()
    new_features["precipitation_sum_max7"]  = df["precipitation_sum"].rolling(7).max()
    new_features["precipitation_sum_max12"]  = df["precipitation_sum"].rolling(12).max()
    new_features["precipitation_sum_max24"]  = df["precipitation_sum"].rolling(24).max()
    new_features["precipitation_sum_gradient"] = df["precipitation_sum"].diff()

    # API
    new_features['API_saturation_sol'] = df['precipitation_sum'].ewm(alpha=1 - 0.85, adjust=False).mean() * (1 / (1 - 0.85))
    
    # Force du lessivage combiné sol + rivière
    for flow_col in flow_cols:
        delta_debit = df[flow_col].diff()
        new_features[f'choc_lessivage_{flow_col}'] = new_features['API_saturation_sol'] * delta_debit
    
    
    if not is_inference:
        # --- 9.5 VARIABLE FANTÔME (bruit) ---
        np.random.seed(42) 
        new_features["SHADOW_RANDOM_NOISE"] = np.random.normal(0, 1, len(df))
        for h in range(1, horizon + 1):
            # Rain
            new_features[f"precipitation_sum_forecast_t+{h}"] = df["precipitation_sum"].shift(-h)
            # Temperature
            new_features[f"surface_temperature_celsius_max_forecast_t+{h}"] = df["surface_temperature_celsius_max"].shift(-h)
            # # Humidity
            if has_humidity:
                new_features[f"relative_humidity_percent_max_forecast_t+{h}"] = df["relative_humidity_percent_max"].shift(-h)

    else:
        for h in range(1, horizon + 1):
            # Rain
            new_features[f"precipitation_sum_forecast_t+{h}"] = df_forecast["precipitation_sum"].iloc[h-1]
            # Temperature
            new_features[f"surface_temperature_celsius_max_forecast_t+{h}"] = df_forecast["surface_temperature_celsius_max"].iloc[h-1]
            # Humidity
            if has_humidity and 'relative_humidity_percent_max' in df_forecast.columns:
                new_features[f"relative_humidity_percent_max_forecast_t+{h}"] = df_forecast["relative_humidity_percent_max"].iloc[h-1]
    
    # --- 10. FINAL MERGE AND CLEANING ---
    df_new_features = pd.DataFrame(new_features, index=df.index)
    df = pd.concat([df, df_new_features], axis=1)

    del df[target]
    
    if target == 'TURB':
        del df['COT']
    elif target == 'COT':
        del df['TURB']

    if not is_inference:
        return df.dropna(), target_cols
    else:
        return df.iloc[[-1]], target_cols    
    
    
# Find hyperparameters
def objective(tscv,trial, X, y):
    params = {
        'n_estimators': trial.suggest_int('n_estimators', 100, 1000),
        'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.01, log=True),
        'num_leaves': trial.suggest_int('num_leaves', 50, 150),
        'max_depth': trial.suggest_int('max_depth', 2, 6),
        'min_child_samples': trial.suggest_int('min_child_samples', 50, 150),
        'subsample': trial.suggest_float('subsample', 0.5, 1.0),
        'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
        'reg_alpha': trial.suggest_float('reg_alpha', 0.1, 100.0, log=True),
        'reg_lambda': trial.suggest_float('reg_lambda', 0.1, 100.0, log=True),
        'verbose': -1,
        'random_state': 42
    }

    cv_scores = []
    for train_idx, val_idx in tscv.split(X):
        X_tr, X_va = X.iloc[train_idx], X.iloc[val_idx]
        y_tr, y_va = y.iloc[train_idx], y.iloc[val_idx]
        
        base_model = LGBMRegressor(objective="quantile", alpha=0.5, **params)
        
        model = MultiOutputRegressor(base_model)
        model.fit(X_tr, y_tr)
        preds = model.predict(X_va)

        cv_scores.append(mean_absolute_error(y_va, preds))

    return np.mean(cv_scores)

# Best parameters - MAE
def search_optuna(tscv,X_trainval,y_trainval):

    study = optuna.create_study(direction='minimize',sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(lambda trial: objective(tscv,trial, X_trainval, y_trainval), n_trials=20, show_progress_bar=True)
    best_params = study.best_params

    return best_params

# Features selection
def selection_features(target,horizon,tscv,X_trainval,y_trainval,best_params):
    final_features = {}

    seuils_a_tester = [
        1.0, 0.99, 0.98, 0.95, 0.90, 0.85, 0.80, 0.75,
        0.70, 0.65, 0.60, 0.55, 0.50, 0.40, 0.30, 0.20, 0.15
    ]

    for h in range(1, horizon + 1):
        target_col = f"{target}_t+{h}"
        print(f"\n--- HORIZON : {target_col} ---")

        cols_h = [c for c in X_trainval.columns if not ("_forecast_t+" in c and int(c.split("+")[-1]) > h)]
        X_h = X_trainval[cols_h]
        y_h = y_trainval[target_col]

        print(f"Features selection by Cross-Validation")
        importances_moy = np.zeros(len(cols_h))
     
        for train_idx, val_idx in tscv.split(X_h):
            m = LGBMRegressor(**best_params, verbose=-1, alpha=0.5, objective="quantile", random_state=42)
            m.fit(X_h.iloc[train_idx], y_h.iloc[train_idx])
            importances_moy += m.feature_importances_ / tscv.n_splits
    
        df_imp = pd.DataFrame({'Feature': cols_h, 'Gain': importances_moy}).sort_values(by='Gain', ascending=False).reset_index(drop=True)
        df_imp['Cumul'] = df_imp['Gain'].cumsum() / df_imp['Gain'].sum()

        row_bruit = df_imp[df_imp['Feature'] == 'SHADOW_RANDOM_NOISE']
        gain_bruit = row_bruit['Gain'].values[0]
        rang_bruit = row_bruit.index[0] + 1
        print(f"Noise : Position {rang_bruit}/{len(df_imp)} | Gain : {gain_bruit:.4f}")

        resultats_seuils = []
        for seuil in seuils_a_tester:
            if seuil == 1.0:
                feat_sel = cols_h
            else :
                feat_sel = df_imp[df_imp['Cumul'].shift(1, fill_value=0) <= seuil]['Feature'].tolist()

            if len(feat_sel) == 0:
                feat_sel = [df_imp['Feature'].iloc[0]]
            
            scores_s = []
        
            for t_idx, v_idx in tscv.split(X_h):
                m_s = LGBMRegressor(**best_params, verbose=-1, alpha=0.5, objective="quantile", random_state=42)
                m_s.fit(X_h[feat_sel].iloc[t_idx], y_h.iloc[t_idx])
                scores_s.append(mean_absolute_error(y_h.iloc[v_idx], m_s.predict(X_h[feat_sel].iloc[v_idx])))

            resultats_seuils.append({'Seuil': seuil, 'Nb_Features': len(feat_sel), 'MAE': np.mean(scores_s)})
            print(f"Threshold: {seuil:<5} | Features: {len(feat_sel):<4} | MAE: {np.mean(scores_s):.4f}")
        
        df_res = pd.DataFrame(resultats_seuils)
        tolerance = 0.015

        seuil_acceptabilite = df_res['MAE'].min() * (1 + tolerance)
        modeles_acceptables = df_res[df_res['MAE'] <= seuil_acceptabilite]
        best_row = modeles_acceptables.loc[modeles_acceptables['Nb_Features'].idxmin()]

        best_seuil = best_row['Seuil']

        if best_seuil == 1.0:
            feat_h = cols_h
        else:
            feat_h = df_imp[df_imp['Cumul'].shift(1, fill_value=0) <= best_seuil]['Feature'].tolist()
            if len(feat_h) == 0:
                feat_h = [df_imp['Feature'].iloc[0]]

        gain_map = dict(zip(df_imp['Feature'], df_imp['Gain']))
        feat_avant = len(feat_h)
        
        feat_h = [f for f in feat_h if gain_map[f] > gain_bruit and f != 'SHADOW_RANDOM_NOISE']
        
        print(f"Noise filter : {feat_avant - len(feat_h)} features not selected")
        print(f"Final list : {len(feat_h)} features selected")
        print(feat_h)
        
        final_features[target_col] = feat_h

    return final_features

# Train model
def train_models_multi_horizon(best_params, X_train, y_train, final_features, target, horizon):
    
    final_models = {}

    for h in range(1, horizon + 1):
        target_col = f"{target}_t+{h}"
        feat_h = final_features[target_col]
        
        cols_h = [c for c in feat_h if not ("_forecast_t+" in c and int(c.split("+")[-1]) > h)]
        
        print(f"Model training for horizon t+{h} with {len(cols_h)} features")
        
        m_final = LGBMRegressor(objective="quantile", alpha=0.5, **best_params, random_state=42, verbose=-1)
        m_final.fit(X_train[cols_h], y_train[target_col])
        
        final_models[h] = m_final

    return final_models

# --- WATER TEMPERATURE ---

# convert WaterTemp objects to a regular time series ('h' or 'D')
def water_temp_to_series(objects: List[WaterTemp], freq: str) -> pd.Series:
    # round timestamps to the hour ('h') or to midnight ('D')
    index = pd.DatetimeIndex([o.measure_timestamp for o in objects])
    if freq == "h":
        index = index.floor("h")
    else:
        index = index.normalize()

    # put values in a float series
    valeurs = [o.value for o in objects]
    serie = pd.Series(valeurs, index=index, dtype=float)

    # keep first value on duplicate dates and sort by date
    serie = serie[~serie.index.duplicated(keep="first")].sort_index()

    # reindex on a complete time grid
    grille = pd.date_range(serie.index.min(), serie.index.max(), freq=freq)
    return serie.reindex(grille)


# thresholds for water temperature cleaning
@dataclass(frozen=True)
class WaterTempCleaning:
    min_c: float = 0.5           # minimum physically possible temperature (°C)
    max_c: float = 50.0          # maximum physically possible temperature (°C)
    spike_guard: bool = True     # enable spike check (hourly mode)
    spike_dev_c: float = 0.5     # max gap from rolling median (°C)
    spike_jump_c: float = 0.35   # min jump from both neighbors (°C)
    spike_window: int = 7        # rolling median window size
    flatline_min_run: int = 48   # number of identical values in a row
    near_zero_c: Optional[float] = None  # retro-compatibility with legacy PrevTeau rules

# default settings for hourly and daily data
HOURLY_CLEANING = WaterTempCleaning()
DAILY_CLEANING = WaterTempCleaning(spike_guard=False, flatline_min_run=5)


# flag values outside [min_c, max_c]
def flag_out_of_range(series: pd.Series, min_c: float, max_c: float) -> pd.Series:
    # ignore NaNs and mark values outside range
    return series.notna() & ~series.between(min_c, max_c)


# flag sudden temperature spikes
def flag_spikes(series: pd.Series, dev_c: float, jump_c: float, window: int) -> pd.Series:
    # rule a: compare each point to its centered rolling median
    median = series.rolling(window, center=True, min_periods=3).median()
    hampel = (series - median).abs() > dev_c

    # rule b: point jumps away from both neighbors
    before, after = series.shift(1), series.shift(-1)
    isolated = (
        ((series - before).abs() > jump_c)
        & ((series - after).abs() > jump_c)
        & ((before - after).abs() < jump_c)
    )

    # flag if either rule is true
    return hampel | isolated


# flag stuck sensors with at least min_run identical values in a row
def flag_flatline(series: pd.Series, min_run: int) -> pd.Series:
    valid = series.notna()
    # mark start of each new sequence
    new_run = (series != series.shift(1)) | ~valid | ~valid.shift(1, fill_value=False)
    # number each sequence and count its length
    run_id = new_run.cumsum()
    run_len = run_id.map(run_id.value_counts())
    # flag valid points in sequences of length >= min_run
    return valid & (run_len >= min_run)


# run all cleaning rules in order and replace bad values with NaN
def clean_water_temp(series: pd.Series, cleaning: WaterTempCleaning, verbose: bool = True) -> pd.Series:
    unit = "h" if cleaning.spike_guard else "j"

    # step 1: remove out-of-range values
    mask_range = flag_out_of_range(series, cleaning.min_c, cleaning.max_c)
    nb_range = int(mask_range.sum())
    s1 = series.mask(mask_range)

    # step 2: remove spikes if enabled
    if cleaning.spike_guard:
        mask_spikes = flag_spikes(s1, cleaning.spike_dev_c, cleaning.spike_jump_c, cleaning.spike_window)
        nb_spikes = int(mask_spikes.sum())
        s2 = s1.mask(mask_spikes)
    else:
        nb_spikes = 0
        s2 = s1

    # step 3: remove flatlines
    mask_flat = flag_flatline(s2, cleaning.flatline_min_run)
    nb_flat = int(mask_flat.sum())
    cleaned_series = s2.mask(mask_flat)

    if verbose:
        total_cleaned = nb_range + nb_spikes + nb_flat
        print(f"  [Nettoyage TMPE] {total_cleaned:,} ligne(s) remplacée(s) par NaN :")
        print(f"    - Hors plage [{cleaning.min_c}, {cleaning.max_c}] °C : {nb_range:>6,} ligne(s)")
        if cleaning.spike_guard:
            print(f"    - Pics & sauts anormaux     : {nb_spikes:>6,} ligne(s)")
        else:
            print(f"    - Pics & sauts anormaux     : Désactivé (mode journalier)")
        print(f"    - Capteur figé (>={cleaning.flatline_min_run}{unit})     : {nb_flat:>6,} ligne(s)")

    return cleaned_series


# build the 24x12 table of average hourly offsets per month
def fit_diurnal_profile(series: pd.Series) -> np.ndarray:
    valid = series.dropna()
    if valid.empty:
        return np.zeros((24, 12), dtype=float)
    # subtract daily mean from each value
    dev = valid - valid.groupby(valid.index.normalize()).transform("mean")
    # average by (hour, month) and fill missing cells with 0.0
    table = (
        dev.groupby([valid.index.hour, valid.index.month])
        .mean()
        .unstack()
        .reindex(index=range(24), columns=range(1, 13))
        .fillna(0.0)
    )
    return table.to_numpy(dtype=float)


# get the profile offset for a list of timestamps
def diurnal_offset(profile: np.ndarray, timestamps: pd.DatetimeIndex) -> np.ndarray:
    # convert profile to numpy array
    profile_arr = np.asarray(profile, dtype=float)
    # read value for each (hour, month - 1)
    return profile_arr[timestamps.hour, timestamps.month - 1]


# predict temperature at origin + horizon hours
def hourly_forecast(
    series: pd.Series,
    profile: np.ndarray,
    origins: pd.DatetimeIndex,
    horizon: int,
) -> np.ndarray:
    origins = pd.DatetimeIndex(origins)
    # target timestamps h hours ahead
    targets = origins + pd.Timedelta(hours=horizon)
    # T(origin) - offset(origin) + offset(target)
    return (
        series.reindex(origins).to_numpy(dtype=float)
        - diurnal_offset(profile, origins)
        + diurnal_offset(profile, targets)
    )


# compute 95% bounds [low, high] from past errors
def residual_bounds(residuals, quantiles=(0.025, 0.975)) -> List[float]:
    arr = np.asarray(residuals, dtype=float)
    # drop NaN / infinite values
    valid = arr[np.isfinite(arr)]
    low, high = np.quantile(valid, quantiles)
    # return plain python floats
    return [float(low), float(high)]


# convert Weather forecast objects to a series indexed by (emission, target) date or target date
def bulletins_to_series(forecasts: List[Weather]) -> pd.Series:
    # 1. Forecasts with production timestamp (Météo-France bulletins mode)
    with_prod = [
        f
        for f in forecasts
        if f.production_timestamp is not None
        and f.surface_temperature_celsius_mean is not None
    ]
    if with_prod:
        df = pd.DataFrame(
            {
                "production": [f.production_timestamp for f in with_prod],
                "emission": [pd.Timestamp(f.production_timestamp).normalize() for f in with_prod],
                "cible": [pd.Timestamp(f.measure_timestamp).normalize() for f in with_prod],
                "temp": [float(f.surface_temperature_celsius_mean) for f in with_prod],
            }
        )
        df = df.sort_values("production")
        df = df.drop_duplicates(["emission", "cible"], keep="last")
        return df.set_index(["emission", "cible"])["temp"].astype(float)

    # 2. Observed real weather or oracle forecasts (without production timestamp)
    valid = [f for f in forecasts if f.surface_temperature_celsius_mean is not None]
    if not valid:
        return pd.Series(
            dtype=float,
            index=pd.MultiIndex.from_tuples([], names=["emission", "cible"]),
        )

    df = pd.DataFrame(
        {
            "cible": [pd.Timestamp(f.measure_timestamp).normalize() for f in valid],
            "temp": [float(f.surface_temperature_celsius_mean) for f in valid],
        }
    )
    df = df.sort_values("cible").drop_duplicates("cible", keep="last")
    return df.set_index("cible")["temp"].astype(float)


# convert hourly water temperature objects to cleaned daily mean series
def hourly_to_daily_series(
    objects: List[WaterTemp],
    cleaning: WaterTempCleaning = HOURLY_CLEANING,
    verbose: bool = False,
    min_hours: int = 18,
) -> pd.Series:
    """Process hourly water temperature measurements through the hourly cleaning pipeline
    and aggregate to daily mean series.

    A day is only valid if it contains at least min_hours valid measurements (default 18h / 75%).
    Days with fewer than min_hours valid hours are set to NaN.
    """
    series_h = water_temp_to_series(objects, freq="h")
    clean_h = clean_water_temp(series_h, cleaning, verbose=verbose)
    counts = clean_h.resample("D").count()
    means = clean_h.resample("D").mean()
    clean_d = means.where(counts >= min_hours)
    return clean_d


# build the daily feature columns for target horizon
def daily_features(
    water: pd.Series,
    bulletins: pd.Series,
    horizon: int,
    include_t0: bool = False,
) -> pd.DataFrame:
    t0 = water.index
    cible = t0 + pd.Timedelta(days=horizon)
    mois = cible.month - 1
    if isinstance(bulletins.index, pd.MultiIndex):
        air_prevu = bulletins.reindex(pd.MultiIndex.from_arrays([t0, cible])).to_numpy()
    else:
        air_prevu = bulletins.reindex(cible).to_numpy()

    data = {
        "air_prevu": air_prevu,
    }
    if include_t0:
        data["eau_t0"] = water.to_numpy()
        data["eau_t0_moins_1"] = water.shift(1).to_numpy()
    else:
        data["eau_t0_moins_1"] = water.shift(1).to_numpy()
        data["eau_t0_moins_2"] = water.shift(2).to_numpy()

    data["mois_sin"] = np.sin(2 * np.pi * mois / 12)
    data["mois_cos"] = np.cos(2 * np.pi * mois / 12)
    return pd.DataFrame(data, index=t0)


# serialize list of predictions to json string
def preds_to_json(preds: List[Pred]) -> str:
    return json.dumps([asdict(p) for p in preds], default=lambda d: d.isoformat())


# find the latest model file for a given center and resolution
def find_latest_model_path(
    models_dir: Union[str, Path], center_id: str, model_type: str = "hourly"
) -> Path:
    """Find the latest model JSON file with timestamp prefix, or fallback to unversioned name."""
    models_path = Path(models_dir)
    # Search for timestamped models: YYYYMMDD_HHMMSS_water_temp_{type}_{center}.json
    pattern_timestamped = f"*_*_water_temp_{model_type}_{center_id}.json"
    matches = sorted(list(models_path.glob(pattern_timestamped)), key=lambda p: p.name, reverse=True)
    if matches:
        return matches[0]

    # Search for any pattern matching water_temp_{type}_{center}.json
    pattern_general = f"*water_temp_{model_type}_{center_id}.json"
    all_matches = sorted(list(models_path.glob(pattern_general)), key=lambda p: p.stat().st_mtime, reverse=True)
    if all_matches:
        return all_matches[0]

    fallback = models_path / f"water_temp_{model_type}_{center_id}.json"
    if fallback.exists():
        return fallback

    raise FileNotFoundError(f"No model found for center '{center_id}' and type '{model_type}' in {models_dir}")


