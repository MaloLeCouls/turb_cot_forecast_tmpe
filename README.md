# Turbidity, COT and Water Temperature (TMPE) Forecasting Package - User Guide

## Table of Contents

- [Introduction](#introduction)
- [Architecture](#architecture)
- [Key Concepts](#key-concepts)
- [Daily Mode](#daily-mode)
- [Hourly Mode](#hourly-mode)
- [Température de l'eau (TMPE)](#température-de-leau-tmpe)

---

## Introduction

This Python package enables prediction of turbidity (TURB), total organic carbon (COT), and water temperature (TMPE) at two different time steps:

- **Daily Mode**: Predictions over 7 days (horizon = 7 days)
- **Hourly Mode**: Predictions over 24 hours (horizon = 24 hours)

## Key Features

- Machine Learning with LightGBM
- Multi-horizon: Predictions for each day/hour
- Confidence Intervals: Quantile models (95%)
- Advanced Feature Engineering (lags, rolling, dynamics, seasonality)
- Optuna Optimization (daily mode only)
- Feature Selection
- Automatic Data Cleaning (hourly data)

---

## Architecture

Package Structure

```text
turb_cot_forecast_tmpe/             # Main package for Turbidity, COT and TMPE forecasting
├── data_json/                      # Sample JSON data & runner scripts
│   └── exemple_run_json.py         # End-to-end example pipeline run from JSON
├── examples/                       # Example scripts, notebooks, and serialized models
│   ├── daily/                      # Examples for daily resolution forecasting
│   │   ├── data_for_build_models/  # Sample training datasets
│   │   ├── data_for_prediction/    # Sample datasets for inference
│   │   ├── daily.ipynb             # Jupyter notebook demonstrating the daily pipeline
│   └── hourly/                     # Examples for hourly resolution forecasting
│       ├── data_for_build_models/  # Training datasets examples
│       ├── data_for_prediction/    # Datasets examples for inference
│       └── hourly.ipynb            # Jupyter notebook demonstrating the hourly pipeline
├── figures/                        # Generated figures and evaluation plots (MAE, IC 95%)
├── labo/                           # Standalone operational & analysis scripts
│   ├── fit_and_save_all_models.py  # Train and export all 6 timestamped TMPE models
│   ├── predire_temperature_eau.py  # Direct inference demonstration using latest models
│   ├── evaluer_modeles_cv.py       # TimeSeriesSplit cross-validation evaluation
│   ├── generer_graphiques_modeles.py # Generate model evaluation figures
│   └── generer_graphique_mae_plis.py # Temporal stability analysis of MAE across CV folds
├── models/                         # Serialized JSON models
│   ├── {HORODATE}_water_temp_hourly_{centre}.json # Hourly diurnal profiles & CI bounds
│   └── {HORODATE}_water_temp_daily_{centre}.json  # Daily standardized linear regressions & CI bounds
├── schemas/                        # Data structures and validation models (Dataclasses)
│   ├── data_cot.py                 # Schema for Total Organic Carbon (COT) data
│   ├── data_flow.py                # Schema for water flow data
│   ├── data_pred.py                # Schema for prediction outputs (with is_degraded flag)
│   ├── data_turbidity.py           # Schema for turbidity data
│   ├── data_water_temp.py          # Schema for water temperature data
│   └── data_weather.py             # Schema for weather data (rain, temp, humidity)
├── services/                       # Core business logic (Data processing, modeling, inference)
│   ├── daily/                      # Core logic for daily models (build, predict, process)
│   └── hourly/                     # Core logic for hourly models (build, predict, process)
├── tests/                          # Unit and integration tests using Pytest (137 tests)
└── utils/                          # Shared helper functions
    └── utils.py                    # Common functions & find_latest_model_path()
```

## Data Models (Dataclasses)

Turbidity

```python
@dataclass
class Turbidity:
    measure_timestamp: datetime  # date of the measurement
    value: float                 # average turbidity value (NTU)
```

COT

```python
@dataclass
class COT:
    measure_timestamp: datetime  # date of the measurement
    value: float                 # average COT value (mg/L)
```
Water tempetature

```python
@dataclass
class WaterTemp:
    measure_timestamp: datetime  # date of the measurement
    value: float                 # average water temperature value (°C)
```
Flow

```python
@dataclass
class Flow:
    measure_timestamp: datetime  # date of the measurement
    value: float                 # average flow value (m³/s)
```

Weather

```python
@dataclass
class Weather:
    precipitation_sum: float               # rainfall (mm)
    surface_temperature_celsius_max: float # maximum surface temperature (°C)
    relative_humidity_percent_max: Optional[float] = None   # maximum relative humidity (%)
    measure_timestamp: datetime            # date of the measurement
```

Pred (Prediction Result)

```python
@dataclass
class Pred:
    prediction_date: datetime   # Prediction date
    predicted_date: datetime    # Predicted date
    time_horizon_in_days: int   # Horizon (0 to 6 for daily, 0 to 23 for hourly)
    pred: float                 # Predicted value
    lower_bound_95: float       # Lower bound of 95% CI
    upper_bound_95: float       # Upper bound of 95% CI
    is_degraded: bool = False   # Flag if prediction ran in degraded mode
    degraded_reason: Optional[str] = None  # Reason for degraded mode (e.g. sensor gap imputation, bulletin fallback)
```
## Key Concepts

### Prediction Horizon

- **Daily**: 7 days (t+1 to t+7)
- **Hourly**: 24 hours (t+1 to t+24)

### Feature Engineering
The package automatically creates features from raw data:

| Category | Description | Examples |
|----------|-------------|----------|
| Lags | Shifted values | `precipitation_sum_lag1`, `TURB_lag7` |
| Rolling | Moving averages | `TURB_rollmean_7`, `flow_rollmax_30` |
| Dynamics | Velocity and acceleration | `dTURB_1`, `accTURB_7` |
| Seasonality | Seasonal patterns | `sin_doy`, `cos_doy` |
| Interactions | Feature combinations | `precipitation_sum_x_flow_primary` |
| API | Soil saturation index | `API_saturation_sol` |


### Feature Selection
The package selects the most important features by:

- Computing feature importance (LightGBM)
- Testing different cumulative importance thresholds
- Filtering features less important than random noise
- Minimizing feature count while maintaining performance

## Daily Mode
### Complete Workflow

```text
Raw data
    ↓
ProcessDataDaily (cleaning, merging)
    ↓
build_features_daily (feature engineering)
    ↓
BuildModelsDaily
    ├─ optimize_hyperparameters (Optuna)
    ├─ select_features
    ├─ train_models (LightGBM)
    └─ train_quantile_models (95% CI)
    ↓
Trained models + Parameters
    ↓
PredictionDaily (inference)
    ↓
Predictions + CI
```

### 1. Training Models (Daily)

Training the models requires a **5-year history for each input variable**.<br>
The algorithm returns a **dictionary containing the model parameters and the trained models**.<br>
This dictionary must be stored (in pickle format, for example) and then loaded each time an inference is performed.<br>
These parameters and models can be updated with more recent data every 6 months or every year.

Step 1: Prepare Data

```python
from turb_cot_forecast_tmpe.schemas.data_turbidity import Turbidity
from turb_cot_forecast_tmpe.schemas.data_cot import COT
from turb_cot_forecast_tmpe.schemas.data_water_temp import WaterTemp
from turb_cot_forecast_tmpe.schemas.data_flow import Flow
from turb_cot_forecast_tmpe.schemas.data_weather import Weather
from datetime import datetime

# Create data objects
turbidity_data = [
    Turbidity(
        measure_timestamp=datetime(2025, 1, 1, 0, 0),
        value=2.5
    ),
    Turbidity(
        measure_timestamp=datetime(2025, 1, 2, 0, 0),
        value=3.1
    ),
    # ... more data
]

cot_data = [
    COT(
        measure_timestamp=datetime(2025, 1, 1, 0, 0),
        value=5.2
    ),
    # ... more data
]

water_temp_data = [
    WaterTemp(
        measure_timestamp=datetime(2025, 1, 1, 0, 0),
        value=18.1
    ),
    # ... more data
]

flow_data_1 = [
    Flow(
        measure_timestamp=datetime(2025, 1, 1, 0, 0),
        value=100.5
    ),
    # ... more data
]

weather_data = [
    Weather(
        precipitation_sum=2.5,
        surface_temperature_celsius_max=15.0,
        relative_humidity_percent_max=80.0,
        measure_timestamp=datetime(2025, 1, 1, 0, 0)
    ),
    # ... more data
]
```

Step 2: Build and Train Models

```python
from turb_cot_forecast_tmpe.services.daily.build_models_daily import BuildModelsDaily

# Initialize builder
builder = BuildModelsDaily(
    target="TURB",  # or "COT"
    turbidity_historic=turbidity_data,
    cot_historic=cot_data,
    water_temp_historic=water_temp_data,
    flow_historic_1=flow_data_1,
    flow_historic_2=None,  # Optional
    weather_historic=weather_data
)

# Execute complete pipeline
results = builder.build_pipeline()

# Retrieve models and parameters
models = results['final_models']
quantile_models = results['quantile_models']
params = {
    'params': {
        'features_selected': results['final_features'],
        'hyper_params': results['best_params']
    },
    'models': models,
    'quantile_models': quantile_models
}

# Save to Google Cloud Storage or other storage
# save_to_gcs(params, bucket_name, path)
```

### 2. Making Predictions (Daily)

Daily forecasting requires, **for each input variable** in the models, data covering the **30 days preceding the prediction date**.<br>
Example: If prediction_date = "2025-02-01", the algorithm requires data spanning from "2025-01-02" to "2025-01-31".<br>
It requires also **7 days of weather forecasts from prediction date**.<br>
Example: If prediction_date = "2025-02-01", the algorithm requires forecast data spanning from "2025-02-01" to "2025-02-07".<br>

The algorithm returns a **list of Pred objects**.

Step 1: Prepare Data for Inference

```python
from turb_cot_forecast_tmpe.services.daily.prediction_daily import PredictionDaily

# Recent historical data (last 30 days)
turbidity_recent = [...]  # Latest data
cot_recent = [...]
flow_recent = [...]
weather_recent = [...]

# Weather forecasts (7 days)
weather_forecast = [
    Weather(
        precipitation_sum=1.5,
        surface_temperature_celsius_max=16.0,
        relative_humidity_percent_max=75.0,
        measure_timestamp=datetime(2025, 12, 1, 0, 0)
    ),
    # ... 7 days of forecasts
]

# Load models from GCS
# params = load_from_gcs(bucket_name, path)

```

Step 2: Make Predictions

```python
# Initialize predictor
predictor = PredictionDaily(
    target="TURB",  # or "COT"
    params_and_models=params,
    turbidity_historic=turbidity_recent,
    cot_historic=cot_recent,
    water_temp_historic=water_temp_recent,
    flow_historic_1=flow_recent,
    weather_historic=weather_recent,
    weather_forecast=weather_forecast
)

# Execute prediction pipeline
prediction_objects = predictor.prediction_pipeline()

# prediction_objects: List of 7 Pred objects
print(pd.DataFrame(prediction_objects))
```

## Hourly Mode

### Complete Workflow

```text
Raw data (hourly)
    ↓
ProcessDataHourly (cleaning, merging, remove_sudden_spikes)
    ↓
build_features_hourly (feature engineering)
    ↓
BuildModelsHourly
    ├─ select_features
    ├─ train_models (LightGBM, fixed hyperparameters)
    └─ train_quantile_models (95% CI)
    ↓
Trained models + Parameters
    ↓
PredictionHourly (inference)
    ↓
Predictions + CI (24 hours)
```

### Differences from Daily Mode
| Aspect | Daily | Hourly |
|--------|-------|--------|
| Resolution | 1 day | 1 hour |
| Horizon | 7 days | 24 hours |
| Optimization | Optuna | Fixed hyperparameters |
| Cleaning | Interpolation | Interpolation + `remove_sudden_spikes` |
| Rolling windows | `[3, 7, 15, 30]` | `[2, 5, 10, 15, 24, 48]` |


### 1. Training Models (Hourly)
Training the models requires a **5-year history for each input variable**.<br>
The algorithm returns a **dictionary containing the model parameters and the trained models**.<br>
This dictionary must be stored (in pickle format, for example) and then loaded each time an inference is performed.<br>
These parameters and models can be updated with more recent data every 6 months or every year.

```python
from turb_cot_forecast_tmpe.services.hourly.build_models_hourly import BuildModelsHourly

# Initialize builder
builder = BuildModelsHourly(
    target="TURB",  # or "COT"
    turbidity_historic=turbidity_data_hourly,
    cot_historic=cot_data_hourly,
    flow_historic_1=flow_data_1_hourly,
    flow_historic_2=None,
    weather_historic=weather_data_hourly
)

# Execute pipeline
results = builder.build_pipeline()

# Retrieve models
params = {
    'params': {
        'features_selected': results['final_features']
    },
    'models': results['final_models'],
    'quantile_models': results['quantile_models']
}
```

### 2. Making Predictions (Hourly)

Hourly forecasting requires, **for each input variable** in the models, data covering the **48 hours preceding the prediction date**.<br>
Example: If prediction_date = "2025-02-01 08:00:00", the algorithm requires data spanning from "2025-01-31 08:00:00" to "2025-02-01 07:00:00".<br>
It requires also **24 hours of weather forecasts from prediction date**.<br>
Example: If prediction_date = "2025-02-01 08:00:00", the algorithm requires forecast data spanning from "2025-02-01 08:00:00" to "2025-02-02 07:00:00".<br>

The algorithm returns a **list of Pred objects**.

```python
from turb_cot_forecast_tmpe.services.hourly.prediction_hourly import PredictionHourly

# Initialize predictor
predictor = PredictionHourly(
    target="TURB",  # or "COT"
    params_and_models=params,
    turbidity_historic=turbidity_recent_hourly,
    cot_historic=cot_recent_hourly,
    flow_historic_1=flow_recent_hourly,
    weather_historic=weather_recent_hourly,
    weather_forecast=weather_forecast_hourly  # 24 hours
)

# Execute pipeline
prediction_objects = predictor.prediction_pipeline()

# prediction_objects: List of 24 Pred objects
print(pd.DataFrame(prediction_objects))
```

---

## Température de l'eau (TMPE)

Ce module fournit la prévision de la température de l'eau aux résolutions horaire (H+1 à H+24) et journalière (J+1 à J+7).

### Points d'entrée

- **Horaire - Entraînement** : `turb_cot_forecast_tmpe.services.hourly.build_models_hourly.BuildModelsWaterTempHourly.build_pipeline()`
- **Horaire - Prédiction** : `turb_cot_forecast_tmpe.services.hourly.prediction_hourly.PredictionWaterTempHourly.prediction_pipeline()`
- **Journalier - Entraînement** : `turb_cot_forecast_tmpe.services.daily.build_models_daily.BuildModelsWaterTempDaily.build_pipeline()`
- **Journalier - Prédiction** : `turb_cot_forecast_tmpe.services.daily.prediction_daily.PredictionWaterTempDaily.prediction_pipeline()`

### Contrat d'interface

| | Horaire | Journalier |
|---|---|---|
| **Entrées obligatoires** | `water_temp_historic` | `water_temp_historic`, `weather_forecast` |
| **Champs Weather requis** | — | `surface_temperature_celsius_mean`, `measure_timestamp` |
| **Profondeur (inférence)** | ≥ 1 valeur valide (conseillé : 48 h) | T0−1 et T0−2 + prévisions météo pour T0+1 à T0+7 |
| **Profondeur (entraînement)** | ≥ 1 an (12 mois du profil) | ≥ 1 an d'historique météo journalier |
| **Fréquence** | Toutes les heures | 1×/jour, avec le dernier bulletin météo reçu |
| **Sortie** | 24 `Pred` (sérialisables via `preds_to_json`) | 7 `Pred` (sérialisables via `preds_to_json`) |
| **Contrôle de la donnée**<br>(rejet → NaN, aucun comblement) | Hors plage [0,5 ; 50] °C, quasi-zéro (< 0,5 °C), pics (Hampel 0,5 °C sur 7 h, pic isolé 0,35 °C), capteur figé ≥ 48 h | Hors plage [0,5 ; 50] °C, quasi-zéro (< 0,5 °C), capteur figé ≥ 5 jours |
| **Paramètres** | `cleaning` (`WaterTempCleaning`), `horizon`, `train_cut` | `cleaning` (`WaterTempCleaning`), `horizon` |
| **Sauvegarde du modèle** | Modèle JSON horodaté (`models/{HORODATE}_water_temp_hourly_{centre}.json`) | Modèle JSON horodaté avec `StandardScaler` (`models/{HORODATE}_water_temp_daily_{centre}.json`) |
| **Mode dégradé**<br>(traçabilité via `is_degraded` et `degraded_reason`) | Imputation par profil diurne des trous capteur $\le 5$ h | Inertie neutre eau J-1/J-2 (en cas de doublon météo, le dernier bulletin transmis par `measure_timestamp` est retenu) |

**Tags de référence par centre** :
- **Marne (Neuilly-sur-Marne)** : Eau horaire `NEUILP124-PE-TMPE-I-H-O`, Eau journalière `NEUILPEB-PP010-TMPE-I-J-MOY-V`, Météo `ZE-ZEM-TMPA-Y-J-MOY-Y`
- **Seine (Choisy-le-Roi)** : Eau horaire `CHOISP122-PE-TMPE-I-H-O`, Eau journalière `CHOISPEB-PP010-TMPE-I-J-MOY-V`, Météo `ZE-ZES-TMPA-Y-J-MOY-Y`
- **Oise (Bassin de Ségur)** : Eau horaire `SEGURAEB-SA-TMPE-I-H-O`, Eau journalière `SEGURAEB-SA-TMPE-I-J-MOY-V`, Météo `ZE-ZEO-TMPA-Y-J-MOY-Y`

### Résolution dynamique des modèles

L'utilitaire `find_latest_model_path(models_dir, center_id, model_type)` dans `utils/utils.py` résout automatiquement le modèle le plus récent par tri chronologique de l'horodatage :

```python
from turb_cot_forecast_tmpe.utils.utils import find_latest_model_path

# Résout ex: models/20261106_153617_water_temp_hourly_marne.json
latest_model_path = find_latest_model_path("models", "marne", "hourly")
```

### Exemple de sortie JSON

Format sérialisé en mode nominal :
```json
{
  "prediction_date": "2026-11-02T11:00:00",
  "predicted_date": "2026-11-02T11:00:00",
  "time_horizon_in_days": 0,
  "pred": 11.81,
  "lower_bound_95": 11.71,
  "upper_bound_95": 11.91,
  "is_degraded": false,
  "degraded_reason": null
}
```

Format sérialisé en mode dégradé :
```json
{
  "prediction_date": "2026-10-25T00:00:00",
  "predicted_date": "2026-10-27T00:00:00",
  "time_horizon_in_days": 0,
  "pred": 13.24,
  "lower_bound_95": 12.56,
  "upper_bound_95": 13.82,
  "is_degraded": true,
  "degraded_reason": "Imputation eau T0-1 par inertie neutre"
}
```

### Scripts opérationnels (`labo/`)

- `labo/fit_and_save_all_models.py` : Entraîne et exporte les 6 modèles horodatés dans `models/`.
- `labo/predire_temperature_eau.py` : Démonstration d'inférence directe chargeant automatiquement les derniers modèles générés.
- `labo/evaluer_modeles_cv.py` : Évaluation par validation croisée temporelle (*TimeSeriesSplit* sur 4 blocs) pour les 3 centres.
- `labo/generer_graphiques_modeles.py` : Génération des graphiques de MAE, IC 95% et poids des features.
- `labo/generer_graphique_mae_plis.py` : Analyse de la stabilité temporelle de la MAE sur chaque pli de CV.
