import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import Dict, Tuple, Optional, List, Union
from dataclasses import asdict
from datetime import datetime
import pickle
from lightgbm import LGBMRegressor
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from turb_cot_forecast_tmpe.utils.utils import (
    DAILY_CLEANING,
    HOURLY_CLEANING,
    WaterTempCleaning,
    build_features_daily,
    bulletins_to_series,
    clean_water_temp,
    daily_features,
    hourly_to_daily_series,
    residual_bounds,
    search_optuna,
    selection_features,
    train_models_multi_horizon,
    water_temp_to_series,
)
from turb_cot_forecast_tmpe.services.daily.process_data_daily import ProcessDataDaily

# Import data models
from turb_cot_forecast_tmpe.schemas.data_turbidity import Turbidity
from turb_cot_forecast_tmpe.schemas.data_cot import COT
from turb_cot_forecast_tmpe.schemas.data_water_temp import WaterTemp
from turb_cot_forecast_tmpe.schemas.data_flow import Flow
from turb_cot_forecast_tmpe.schemas.data_weather import Weather

class ModelBuildingError(Exception):
    """Exception for errors during model building."""
    pass

class BuildModelsDaily:
    """Class for building and training daily models for a station."""

    # Quantile definitions
    QUANTILES = {
        "median": 0.50,
        "lower_95": 0.025,
        "upper_95": 0.975,
    }
    
    def __init__(self, 
                 target: str, 
                 turbidity_historic: List[Turbidity] = None,
                 cot_historic: List[COT] = None,
                 water_temp_historic: List[WaterTemp] = None,
                 flow_historic_1: List[Flow] = None,
                 flow_historic_2: Optional[List[Flow]] = None,
                 weather_historic: List[Weather] = None,
                 horizon: int = 7):
        """Initialize model builder with configuration and historical data.

        Args:
            target: Target variable (e.g., 'TURB')
            turbidity_historic: List of historical turbidity data objects
            cot_historic: List of historical COT data objects
            water_temp_historic: List of historical water temperature data objects
            flow_historic_1: List of historical flow data objects (primary source)
            flow_historic_2: List of historical flow data objects (optional secondary source)
            weather_historic: List of historical weather data objects
            horizon: Prediction horizon in days
        """
        self._target = target
        self._horizon = horizon
        
        # Historical data attributes
        self._turbidity_historic = turbidity_historic or []
        self._cot_historic = cot_historic or []
        self._water_temp_historic = water_temp_historic or []
        self._flow_historic_1 = flow_historic_1 or []
        self._flow_historic_2 = flow_historic_2 or []
        self._weather_historic = weather_historic or []
        
        self._data_processor = ProcessDataDaily()
        self._df_clean_features = None
        self._df_brute_features = None
        self._target_cols = None
        self._best_params = None
        self._final_features = None
        self._final_models = None
        self._quantile_models = None


    # Properties for historical data
    @property
    def turbidity_historic(self) -> List[Turbidity]:
        return self._turbidity_historic

    @turbidity_historic.setter
    def turbidity_historic(self, value: List[Turbidity]):
        self._turbidity_historic = value

    @property
    def cot_historic(self) -> List[COT]:
        return self._cot_historic

    @cot_historic.setter
    def cot_historic(self, value: List[COT]):
        self._cot_historic = value

    @property
    def water_temp_historic(self) -> List[WaterTemp]:
        return self._water_temp_historic

    @water_temp_historic.setter
    def water_temp_historic(self, value: List[WaterTemp]):
        self._water_temp_historic = value

    @property
    def flow_historic_1(self) -> List[Flow]:
        return self._flow_historic_1

    @flow_historic_1.setter
    def flow_historic_1(self, value: List[Flow]):
        self._flow_historic_1 = value

    @property
    def flow_historic_2(self) -> List[Flow]:
        return self._flow_historic_2

    @flow_historic_2.setter
    def flow_historic_2(self, value: List[Flow]):
        self._flow_historic_2 = value

    @property
    def weather_historic(self) -> List[Weather]:
        return self._weather_historic

    @weather_historic.setter
    def weather_historic(self, value: List[Weather]):
        self._weather_historic = value

    # Properties for model results
    @property
    def target(self) -> str:
        return self._target

    @property
    def best_params(self) -> Dict:
        return self._best_params

    @property
    def final_features(self) -> list:
        return self._final_features

    @property
    def final_models(self):
        return self._final_models

    @property
    def quantile_models(self):
        return self._quantile_models

    def _validate_historic_data(self) -> None:
        """Validate that all required historic data is provided.

        Raises:
            ValueError: If any required data is missing
        """
        missing_data = []
        
        if not self._turbidity_historic:
            missing_data.append("turbidity_historic")
        if not self._cot_historic:
            missing_data.append("cot_historic")
        if not self._water_temp_historic:
            missing_data.append("water_temp_historic")
        if not self._flow_historic_1:
            missing_data.append("flow_historic_1")
        if not self._weather_historic:
            missing_data.append("weather_historic")
        
        if missing_data:
            raise ValueError(f"Missing required historic data: {', '.join(missing_data)}")

    def _convert_objects_to_dataframes(self) -> Tuple[pd.DataFrame, pd.DataFrame, 
                                                       pd.DataFrame, pd.DataFrame, 
                                                       pd.DataFrame, Optional[pd.DataFrame]]:
        """Convert data objects to DataFrames.

        Returns:
            Tuple of (turb_df, cot_df, water_temp_df, flow_df_1, weather_df, flow_df_2)
            
        Raises:
            ModelBuildingError: If conversion fails
        """
        try:
            # Convert turbidity
            turb_df = pd.DataFrame([vars(t) for t in self._turbidity_historic])
            
            # Convert COT
            cot_df = pd.DataFrame([vars(c) for c in self._cot_historic])
            
            # Convert water temperature
            water_temp_df = pd.DataFrame([vars(w) for w in self._water_temp_historic])
            
            # Convert flow (primary source)
            flow_df_1 = pd.DataFrame([vars(f) for f in self._flow_historic_1])
            
            # Convert flow (secondary source - optional)
            flow_df_2 = None
            if self._flow_historic_2:
                flow_df_2 = pd.DataFrame([vars(f) for f in self._flow_historic_2])
            
            # Convert weather
            weather_df = pd.DataFrame([vars(w) for w in self._weather_historic])
            
            return turb_df, cot_df, water_temp_df, flow_df_1, weather_df, flow_df_2

        except Exception as e:
            raise ModelBuildingError(f"Error converting objects to DataFrames: {str(e)}")

    def extract_data(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Extract and process data for the station.

        Returns:
            Tuple of (X_trainval, y_trainval)
            
        Raises:
            ModelBuildingError: If data extraction fails
        """
        try:
            # Validate historic data
            self._validate_historic_data()

            # Convert objects to DataFrames
            turb_df, cot_df, water_temp_df, flow_df_1, weather_df, flow_df_2 = self._convert_objects_to_dataframes()

            # Process data using ProcessDataDaily
            df_valide, _ = self._data_processor.process_data_daily(
                turb_df=turb_df,
                cot_df=cot_df,
                water_temp_df=water_temp_df,
                flow_df_1=flow_df_1,
                flow_df_2=flow_df_2,
                weather_df=weather_df
            )

            # Build features from processed data
            df_clean_features, target_cols = build_features_daily(
                target=self._target,
                df_input=df_valide,
                horizon=self._horizon
            )

            self._df_clean_features = df_clean_features
            self._target_cols = target_cols

            X_trainval, y_trainval = df_clean_features.drop(columns=target_cols), df_clean_features[target_cols]

            return X_trainval, y_trainval

        except ValueError as e:
            raise ModelBuildingError(f"Data validation error: {str(e)}")
        except KeyError as e:
            raise ModelBuildingError(f"Missing required data field: {str(e)}")
        except AttributeError as e:
            raise ModelBuildingError(f"Invalid data structure: {str(e)}")
        except Exception as e:
            raise ModelBuildingError(f"Error during data extraction: {str(e)}")

    def optimize_hyperparameters(self, X_trainval: pd.DataFrame, 
                                y_trainval: pd.Series, n_splits: int = 4) -> Dict:
        """Optimize hyperparameters using Optuna.

        Args:
            X_trainval: Training/validation features
            y_trainval: Training/validation target
            n_splits: Number of cross-validation splits

        Returns:
            Dictionary of best parameters
            
        Raises:
            ModelBuildingError: If optimization fails
        """
        try:
            tscv = TimeSeriesSplit(n_splits=n_splits)
            best_params = search_optuna(tscv, X_trainval, y_trainval)
            self._best_params = best_params
            return best_params

        except Exception as e:
            raise ModelBuildingError(f"Error during hyperparameter optimization: {str(e)}")

    def select_features(self, X_trainval: pd.DataFrame, 
                       y_trainval: pd.Series, n_splits: int = 4) -> list:
        """Select features using Occam's razor principle.

        Args:
            X_trainval: Training/validation features
            y_trainval: Training/validation target
            n_splits: Number of cross-validation splits

        Returns:
            List of selected features
            
        Raises:
            ModelBuildingError: If feature selection fails
        """
        try:
            if self._best_params is None:
                raise ValueError("Hyperparameters not optimized. Call optimize_hyperparameters() first.")
            
            tscv = TimeSeriesSplit(n_splits=n_splits)
            final_features = selection_features(
                target=self._target,
                horizon=self._horizon,
                tscv=tscv,
                X_trainval=X_trainval,
                y_trainval=y_trainval,
                best_params=self._best_params
            )

            self._final_features = final_features
            return final_features

        except Exception as e:
            raise ModelBuildingError(f"Error during feature selection: {str(e)}")

    def train_models(self, X_trainval: pd.DataFrame, 
                    y_trainval: pd.Series) -> Dict:
        """Train final models with selected features.

        Args:
            X_trainval: Training/validation features
            y_trainval: Training/validation target
            
        Raises:
            ModelBuildingError: If training fails
        """
        try:
            if self._best_params is None or self._final_features is None:
                raise ValueError("Model parameters not optimized. Run optimization and selection first.")
            
            final_models = train_models_multi_horizon(
                best_params=self._best_params,
                X_train=X_trainval,
                y_train=y_trainval,
                final_features=self._final_features,
                target=self._target,
                horizon=self._horizon
            )

            self._final_models = final_models
            return final_models

        except Exception as e:
            raise ModelBuildingError(f"Error during model training: {str(e)}")

    def train_quantile_models(self, X_train: pd.DataFrame, 
                             y_train: pd.Series) -> Dict:
        """Train quantile models for confidence intervals.

        Args:
            X_train: Training features
            y_train: Training target
            
        Raises:
            ModelBuildingError: If training fails
        """
        try:
            if self._best_params is None or self._final_features is None:
                raise ValueError("Model parameters not optimized. Run optimization and selection first.")
            
            print("Training quantile models for confidence intervals")

            quantile_models = {}

            for h in range(1, self._horizon + 1):
                col = f"{self._target}_t+{h}"
                features = self._final_features.get(col, [])
                
                if not features:
                    print(f"No features found for horizon {h}, skipping")
                    continue

                X_train_h = X_train[features]
                y_train_h = y_train[col]

                quantile_models[h] = {}

                for q_name, alpha_val in self.QUANTILES.items():
                    params = self._best_params.copy()
                    params["alpha"] = alpha_val
                    params["objective"] = "quantile"

                    model = LGBMRegressor(**params, random_state=42)
                    model.fit(X_train_h, y_train_h)

                    quantile_models[h][q_name] = model
                    print(f"Quantile model '{q_name}' trained for horizon t+{h}")

            self._quantile_models = quantile_models
            print(f"All quantile models trained successfully")
            return quantile_models

        except Exception as e:
            raise ModelBuildingError(f"Error during quantile model training: {str(e)}")


    def build_pipeline(self, train_quantiles: bool = True) -> Dict:
        """Execute complete pipeline: extract, optimize, select, train, and save.

        Args:
            train_quantiles: Whether to train quantile models for confidence intervals

        Returns:
            Dictionary with all results
            
        Raises:
            ModelBuildingError: If any step fails
        """
        try:
            print("Starting model building pipeline")

            # Step 1: Extract data
            print("Step 1/5: Extracting data")
            X_trainval, y_trainval = self.extract_data()
            print(f"Data extracted successfully\n")

            # Step 2: Optimize hyperparameters
            print("Step 2/5: Optimizing hyperparameters")
            self.optimize_hyperparameters(X_trainval, y_trainval)
            print("Hyperparameters optimized\n")

            # Step 3: Select features
            print("Step 3/5: Selecting features")
            self.select_features(X_trainval, y_trainval)
            print("Features selected: {sum(len(v) for v in self._final_features.values())} total features\n")

            # Step 4: Train models
            print("Step 4/5: Training models")
            self.train_models(X_trainval, y_trainval)
            print("Models trained successfully\n")

            # Step 5: Train quantile models (optional)
            if train_quantiles:
                print("Step 5/5: Training quantile models")
                self.train_quantile_models(X_trainval, y_trainval)
                print("Quantile models trained successfully\n")

            print("Pipeline completed successfully!")

            return {
                'best_params': self._best_params,
                'final_features': self._final_features,
                'final_models': self._final_models,
                'quantile_models': self._quantile_models if train_quantiles else None
            }

        except Exception as e:
            raise ModelBuildingError(f"Pipeline execution failed: {str(e)}")


# model builder for daily water temperature
class BuildModelsWaterTempDaily:
    """Class for building and training daily water temperature models."""

    FEATURES = ["air_prevu", "eau_t0_moins_1", "eau_t0_moins_2", "mois_sin", "mois_cos"]
    QUANTILES = (0.025, 0.975)

    # store input data and settings
    def __init__(
        self,
        water_temp_historic: List[WaterTemp],
        weather_forecast_historic: List[Weather],
        cleaning: WaterTempCleaning = HOURLY_CLEANING,
        horizon: int = 7,
        min_hours: int = 18,
    ):
        self._water_temp_historic = water_temp_historic or []
        self._weather_forecast_historic = weather_forecast_historic or []
        self.cleaning = cleaning
        self.horizon = horizon
        self.min_hours = min_hours
        # empty attributes filled during training
        self._clean_series = None
        self._bulletins = None
        self._tables = None
        self._models = None
        self._quantile_models = None
        self._metrics = None

    @property
    def metrics(self) -> Optional[Dict]:
        """Performance metrics computed by cross-validation."""
        return self._metrics

    # build and clean daily series and feature tables
    def extract_data(self) -> Dict[int, pd.DataFrame]:
        try:
            if not self._water_temp_historic:
                raise ValueError("water_temp_historic cannot be empty")
            if not self._weather_forecast_historic:
                raise ValueError("weather_forecast_historic cannot be empty")

            # check frequency of input: hourly vs daily
            sample_diffs = pd.Series([o.measure_timestamp for o in self._water_temp_historic[:100]]).diff().dropna()
            is_hourly = len(sample_diffs) > 0 and sample_diffs.median() < pd.Timedelta(hours=12)

            if is_hourly:
                clean_series = hourly_to_daily_series(
                    self._water_temp_historic,
                    cleaning=self.cleaning if self.cleaning.spike_guard else HOURLY_CLEANING,
                    verbose=False,
                    min_hours=self.min_hours,
                )
            else:
                series = water_temp_to_series(self._water_temp_historic, freq="D")
                clean_series = clean_water_temp(series, self.cleaning, verbose=False)

            bulletins = bulletins_to_series(self._weather_forecast_historic)

            self._clean_series = clean_series
            self._bulletins = bulletins

            # prepare 5 features and target for each horizon
            tables = {}
            for h in range(1, self.horizon + 1):
                df = daily_features(clean_series, bulletins, horizon=h)
                df["y"] = clean_series.shift(-h)
                tables[h] = df.dropna()

            self._tables = tables
            return tables
        except Exception as e:
            raise ModelBuildingError(f"Error during data extraction: {str(e)}")

    def evaluate_cv(
        self,
        clean_series: pd.Series,
        bulletins: pd.Series,
        n_splits: int = 4,
        max_years: Optional[int] = 5,
    ) -> Tuple[Dict, Dict[int, List[float]]]:
        """Evaluate out-of-sample forecast performance using TimeSeriesSplit CV.

        Args:
            clean_series: Cleaned daily water temperature series.
            bulletins: Air temperature forecast bulletins series.
            n_splits: Number of time-series cross-validation splits.
            max_years: If provided and data allows, evaluates CV on the last `max_years` of data.

        Returns:
            Tuple of (metrics_dict, errors_by_horizon_dict).
        """
        try:
            clean = clean_series.dropna()
            if max_years is not None and not clean.empty:
                end = clean.last_valid_index()
                start_cv = end - pd.DateOffset(years=max_years)
                sub = clean[clean.index >= start_cv]
                if len(sub) >= (n_splits + 1) * 10:
                    clean = sub

            horizons = list(range(1, self.horizon + 1))
            erreurs_par_horizon: Dict[int, List[float]] = {h: [] for h in horizons}

            if len(clean) >= (n_splits + 1) * 10:
                tscv = TimeSeriesSplit(n_splits=n_splits)
                for train_idx, test_idx in tscv.split(clean):
                    s_train = clean.iloc[train_idx]
                    s_test = clean.iloc[test_idx]

                    for h in horizons:
                        # Train fold pipeline
                        df_train = daily_features(s_train, bulletins, horizon=h)
                        df_train["y"] = s_train.shift(-h)
                        df_train = df_train.dropna()
                        if len(df_train) < 10:
                            continue

                        pipe = Pipeline([
                            ("scaler", StandardScaler()),
                            ("regressor", LinearRegression()),
                        ])
                        pipe.fit(df_train[self.FEATURES], df_train["y"])

                        # Evaluate on test fold
                        df_test = daily_features(s_test, bulletins, horizon=h)
                        df_test["y"] = s_test.shift(-h)
                        df_test = df_test.dropna()
                        if df_test.empty:
                            continue

                        y_pred = pipe.predict(df_test[self.FEATURES])
                        residus = df_test["y"].to_numpy(dtype=float) - y_pred
                        valid = residus[np.isfinite(residus)]
                        erreurs_par_horizon[h].extend(valid.tolist())

            maes = []
            rmses = []
            q_lows = []
            q_highs = []
            for h in horizons:
                errs = np.array(erreurs_par_horizon[h], dtype=float)
                if len(errs) > 0:
                    maes.append(round(float(np.mean(np.abs(errs))), 4))
                    rmses.append(round(float(np.sqrt(np.mean(np.square(errs)))), 4))
                    q_lows.append(round(float(np.quantile(errs, self.QUANTILES[0])), 4))
                    q_highs.append(round(float(np.quantile(errs, self.QUANTILES[1])), 4))
                else:
                    maes.append(0.0)
                    rmses.append(0.0)
                    q_lows.append(0.0)
                    q_highs.append(0.0)

            metrics = {
                "cv_n_splits": n_splits,
                "horizons": horizons,
                "mae": maes,
                "rmse": rmses,
                "q_low": q_lows,
                "q_high": q_highs,
                "mean_mae": round(float(np.mean(maes)), 4) if maes else 0.0,
                "mean_rmse": round(float(np.mean(rmses)), 4) if rmses else 0.0,
            }
            self._metrics = metrics
            return metrics, erreurs_par_horizon
        except Exception as e:
            raise ModelBuildingError(f"Error during cross-validation evaluation: {str(e)}")

    # fit one linear regression per horizon with StandardScaler pipeline and extract weights
    def train_models(self, tables: Dict[int, pd.DataFrame]) -> List[Dict]:
        try:
            models = []
            for h in range(1, self.horizon + 1):
                table = tables[h]
                pipe = Pipeline([
                    ("scaler", StandardScaler()),
                    ("regressor", LinearRegression()),
                ])
                pipe.fit(table[self.FEATURES], table["y"])
                scaler = pipe.named_steps["scaler"]
                reg = pipe.named_steps["regressor"]
                models.append({
                    "coef": [float(c) for c in reg.coef_],
                    "intercept": float(reg.intercept_),
                    "scaler_mean": [float(m) for m in scaler.mean_],
                    "scaler_scale": [float(s) for s in scaler.scale_],
                })
            self._models = models
            return models
        except Exception as e:
            raise ModelBuildingError(f"Error during model training: {str(e)}")

    # compute 95% error bounds for each horizon
    def fit_bounds(
        self,
        tables: Dict[int, pd.DataFrame],
        models: List[Dict],
        cv_residuals: Optional[Dict[int, List[float]]] = None,
    ) -> List[List[float]]:
        try:
            bounds = []
            for h in range(1, self.horizon + 1):
                if cv_residuals is not None and len(cv_residuals.get(h, [])) >= 10:
                    bounds.append(residual_bounds(cv_residuals[h], self.QUANTILES))
                else:
                    table = tables[h]
                    m = models[h - 1]
                    feat = table[self.FEATURES].to_numpy(dtype=float)
                    if "scaler_mean" in m and "scaler_scale" in m:
                        feat = (feat - np.array(m["scaler_mean"], dtype=float)) / np.array(m["scaler_scale"], dtype=float)
                    y_pred = m["intercept"] + np.dot(feat, m["coef"])
                    residuals = table["y"].to_numpy(dtype=float) - y_pred
                    bounds.append(residual_bounds(residuals, self.QUANTILES))
            self._quantile_models = bounds
            return bounds
        except Exception as e:
            raise ModelBuildingError(f"Error during bounds fitting: {str(e)}")

    def save_to_json(self, output_path: Union[str, Path], model_dict: Optional[Dict] = None) -> Path:
        """Save trained models, parameters and metrics to a JSON file."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = model_dict or {
            "params": {
                "cleaning": asdict(self.cleaning),
                "horizon": self.horizon,
                "features": self.FEATURES,
                "min_hours": self.min_hours,
            },
            "models": self._models,
            "quantile_models": self._quantile_models,
            "metrics": self._metrics,
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        return path

    @staticmethod
    def load_from_json(filepath: Union[str, Path]) -> Dict:
        """Load trained models and parameters from a JSON file."""
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)

    # run complete training steps and return model dict
    def build_pipeline(
        self,
        output_path: Optional[Union[str, Path]] = None,
        evaluate_cv: bool = True,
        n_splits: int = 4,
    ) -> Dict:
        try:
            print("Starting model building pipeline")

            # step 1: extract and clean data
            print("Step 1/4: Extracting data")
            tables = self.extract_data()
            print("Data extracted successfully\n")

            # step 2: evaluate CV performance
            cv_residuals = None
            if evaluate_cv and self._clean_series is not None and self._bulletins is not None:
                print(f"Step 2/4: Cross-validation performance evaluation ({n_splits} folds)")
                metrics, cv_residuals = self.evaluate_cv(
                    self._clean_series, self._bulletins, n_splits=n_splits
                )
                print(f"CV evaluation completed (mean MAE: {metrics['mean_mae']:.3f} °C)\n")
            else:
                print("Step 2/4: Skipping cross-validation\n")

            # step 3: train daily models (final fit on full data)
            print("Step 3/4: Training daily models (final fit on full data)")
            models = self.train_models(tables)
            print("Daily models trained successfully\n")

            # step 4: fit bounds
            print("Step 4/4: Fitting confidence bounds")
            bounds = self.fit_bounds(tables, models, cv_residuals=cv_residuals)
            print("Confidence bounds fitted successfully\n")

            print("Pipeline completed successfully!")
            res = {
                "params": {
                    "cleaning": asdict(self.cleaning),
                    "horizon": self.horizon,
                    "features": self.FEATURES,
                },
                "models": models,
                "quantile_models": bounds,
                "metrics": self._metrics,
            }
            if output_path is not None:
                self.save_to_json(output_path, res)
            return res
        except Exception as e:
            raise ModelBuildingError(f"Pipeline execution failed: {str(e)}")

