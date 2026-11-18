import dataclasses
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd

from turb_cot_forecast_tmpe.utils.utils import (
    DAILY_CLEANING,
    HOURLY_CLEANING,
    WaterTempCleaning,
    build_features_daily,
    bulletins_to_series,
    clean_water_temp,
    daily_features,
    hourly_to_daily_series,
    water_temp_to_series,
)
from turb_cot_forecast_tmpe.services.daily.process_data_daily import ProcessDataDaily

# Import data models
from turb_cot_forecast_tmpe.schemas.data_turbidity import Turbidity
from turb_cot_forecast_tmpe.schemas.data_cot import COT
from turb_cot_forecast_tmpe.schemas.data_water_temp import WaterTemp
from turb_cot_forecast_tmpe.schemas.data_flow import Flow
from turb_cot_forecast_tmpe.schemas.data_weather import Weather
from turb_cot_forecast_tmpe.schemas.data_pred import Pred


class PredictionError(Exception):
    """Exception for errors during prediction."""
    pass


class PredictionDaily:
    """Class for making daily predictions using trained models passed in memory."""

    # DÉFINITION DE LA CONSTANTE HORIZON POUR LE JOURNALIER
    HORIZON = 7

    def __init__(self, 
                 target: str,
                 params_and_models: dict,
                 turbidity_historic: List[Turbidity] = None,
                 cot_historic: List[COT] = None,
                 water_temp_historic: List[WaterTemp] = None,
                 flow_historic_1: List[Flow] = None,
                 flow_historic_2: Optional[List[Flow]] = None,
                 weather_historic: List[Weather] = None,
                 weather_forecast: List[Weather] = None):
        """Initialize prediction engine with historical data.

        Args:
            target: Target variable (e.g., 'TURB')
            params_and_models: Dictionary containing 'params', 'models', and/or 'quantile_models'
            turbidity_historic: List of historical turbidity data objects
            cot_historic: List of historical COT data objects
            water_temp_historic: List of historical water temperature data objects
            flow_historic_1: List of historical flow data objects (primary source)
            flow_historic_2: List of historical flow data objects (optional secondary source)
            weather_historic: List of historical weather data objects
            weather_forecast: List of weather forecast data objects
        """
        self._target = target
        self._params_and_models = params_and_models
        
        # Extract models and params directly from the provided dictionary
        self._model_params = self._params_and_models.get('params', {})
        self._trained_models = self._params_and_models.get('models')
        self._quantile_models = self._params_and_models.get('quantile_models')

        # Historical data attributes
        self._turbidity_historic = turbidity_historic or []
        self._cot_historic = cot_historic or []
        self._water_temp_historic = water_temp_historic or []
        self._flow_historic_1 = flow_historic_1 or []
        self._flow_historic_2 = flow_historic_2 or []
        self._weather_historic = weather_historic or []
        self._weather_forecast = weather_forecast or []
        
        self._data_processor = ProcessDataDaily()
        self._df_processed = None
        self._df_weather_forecast = None
        self._df_features = None
        self._predictions = None
        self._predictions_with_ci = None


    @property
    def target(self) -> str:
        return self._target

    @property
    def predictions(self) -> pd.DataFrame:
        return self._predictions

    @property
    def predictions_with_ci(self) -> pd.DataFrame:
        return self._predictions_with_ci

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
                                                      pd.DataFrame, Optional[pd.DataFrame],
                                                      pd.DataFrame]:
        """Convert data objects to DataFrames.

        Returns:
            Tuple of (turb_df, cot_df, water_temp_df, flow_df_1, weather_df, flow_df_2, weather_forecast_df)
            
        Raises:
            PredictionError: If conversion fails
        """
        try:
            turb_df = pd.DataFrame([vars(t) for t in self._turbidity_historic])
            cot_df = pd.DataFrame([vars(c) for c in self._cot_historic])
            water_temp_df = pd.DataFrame([vars(w) for w in self._water_temp_historic])
            flow_df_1 = pd.DataFrame([vars(f) for f in self._flow_historic_1])
            
            # Secondary flow (optional)
            flow_df_2 = None
            if self._flow_historic_2:
                flow_df_2 = pd.DataFrame([vars(f) for f in self._flow_historic_2])
            
            weather_df = pd.DataFrame([vars(w) for w in self._weather_historic])
            weather_forecast_df = pd.DataFrame([vars(w) for w in self._weather_forecast])
            
            return turb_df, cot_df, water_temp_df, flow_df_1, weather_df, flow_df_2, weather_forecast_df

        except Exception as e:
            raise PredictionError(f"Error converting objects to DataFrames: {str(e)}")

    def preprocess_data(self) -> pd.DataFrame:
        """Preprocess input data for prediction.

        Returns:
            Processed DataFrame with features
            
        Raises:
            PredictionError: If preprocessing fails
        """
        try:
            print("Preprocessing data...")
            
            # Validate historic data
            self._validate_historic_data()

            # Convert objects to DataFrames
            turb_df, cot_df, water_temp_df, flow_df_1, weather_df, flow_df_2, forecast_df = self._convert_objects_to_dataframes()

            # Process data using ProcessDataDaily
            df_processed, weather_forecast = self._data_processor.process_data_daily(
                turb_df=turb_df,
                cot_df=cot_df,
                water_temp_df=water_temp_df,
                flow_df_1=flow_df_1,
                weather_df=weather_df,
                flow_df_2=flow_df_2,
                forecasts_df=forecast_df
            )

            self._df_processed = df_processed
            self._df_weather_forecast = weather_forecast
            print(f"Data preprocessed successfully")
            
            return df_processed

        except Exception as e:
            raise PredictionError(f"Error during data preprocessing: {str(e)}")

    def build_features_daily(self) -> pd.DataFrame:
        """Build features from preprocessed data.

        Returns:
            DataFrame with engineered features
            
        Raises:
            PredictionError: If feature building fails
        """
        try:
            if self._df_processed is None:
                raise ValueError("Data not preprocessed. Call preprocess_data() first.")

            print("Building features")
            
            df_features, _ = build_features_daily(
                target=self._target,
                df_input=self._df_processed,
                horizon=self.HORIZON,
                is_inference=True,
                df_forecast=self._df_weather_forecast
            )

            self._df_features = df_features
            print(f"Features built successfully")
            return df_features

        except Exception as e:
            raise PredictionError(f"Error building features: {str(e)}")

    def predict_daily(self) -> pd.DataFrame:
        """Make predictions using trained models.

        Returns:
            DataFrame with predictions
            
        Raises:
            PredictionError: If prediction fails
        """
        try:
            if self._df_features is None:
                raise ValueError("Features not built. Call build_features_daily() first.")
            
            if not self._trained_models:
                raise ValueError("Trained models are missing from params_and_models.")
            
            if not self._model_params:
                raise ValueError("Model parameters are missing from params_and_models.")

            print("Making predictions")
            
            final_features = self._model_params.get('features_selected', {})
            
            # Make predictions for each horizon using self.HORIZON
            y_pred = np.column_stack([
                self._trained_models[f"model_h{h}"].predict(
                    self._df_features[[
                        c for c in final_features.get(f"{self._target}_t+{h}", []) 
                        if not ("_forecast_t+" in c and int(c.split("+")[-1]) > h)
                    ]]
                )
                for h in range(1, self.HORIZON + 1)
            ])

            # Create predictions DataFrame
            df_prediction = pd.DataFrame(index=self._df_features.index)
            df_prediction['predicted_date'] = self._df_features.index

            for h in range(1, self.HORIZON + 1):
                df_prediction[f'pred_t+{h}'] = y_pred[:, h-1]

            self._predictions = df_prediction
            print(f"Predictions made successfully")
            
            return df_prediction

        except Exception as e:
            raise PredictionError(f"Error during prediction: {str(e)}")

    def predict_with_confidence_intervals(self) -> pd.DataFrame:
        """Make predictions with confidence intervals using quantile models.

        Returns:
            DataFrame with predictions and confidence intervals
            
        Raises:
            PredictionError: If prediction fails
        """
        try:
            if self._df_features is None:
                raise ValueError("Features not built. Call build_features_daily() first.")
            
            if not self._quantile_models:
                raise ValueError("Quantile models are missing from params_and_models.")
            
            if not self._model_params:
                raise ValueError("Model parameters are missing from params_and_models.")

            print("Making predictions with confidence intervals")
            
            final_features = self._model_params.get('features_selected', {})
            
            # Create predictions DataFrame
            df_pred_ci = pd.DataFrame(index=self._df_features.index)
            df_pred_ci['predicted_date'] = self._df_features.index

            # Make predictions for each horizon and quantile using self.HORIZON
            for h in range(1, self.HORIZON + 1):
                features_h = [
                    c for c in final_features.get(f"{self._target}_t+{h}", []) 
                    if not ("_forecast_t+" in c and int(c.split("+")[-1]) > h)
                ]
                X_h = self._df_features[features_h]

                # Median prediction
                df_pred_ci[f'pred_t+{h}'] = self._quantile_models[h]['median'].predict(X_h)
                
                # Confidence intervals
                df_pred_ci[f'lower_95_t+{h}'] = self._quantile_models[h]['lower_95'].predict(X_h)
                df_pred_ci[f'upper_95_t+{h}'] = self._quantile_models[h]['upper_95'].predict(X_h)

            self._predictions_with_ci = df_pred_ci
            print(f"Predictions with confidence intervals made successfully")
            
            return df_pred_ci

        except Exception as e:
            raise PredictionError(f"Error during prediction with CI: {str(e)}")

    def convert_to_prediction_objects(self, 
                                      use_ci: bool = True) -> List[Pred]:
        """Convert predictions to Pred objects.

        Args:
            use_ci: Whether to use confidence intervals

        Returns:
            List of Pred objects
            
        Raises:
            PredictionError: If conversion fails
        """
        try:
            print("Converting predictions to objects...")
                        
            # prediction_date (note the use of days=1 for daily model)
            prediction_date = self._df_processed.index.max() + timedelta(days=1)
            
            if use_ci and self._predictions_with_ci is None:
                raise ValueError("Predictions with CI not available. Call predict_with_confidence_intervals() first.")
            elif not use_ci and self._predictions is None:
                raise ValueError("Predictions not available. Call predict() first.")

            df_pred = self._predictions_with_ci if use_ci else self._predictions
            
            prediction_objects = []

            for idx, row in df_pred.iterrows():
                for h in range(self.HORIZON):
                    pred_value = row[f'pred_t+{h+1}']
                    
                    # predicted_date = prediction_date + h jours
                    predicted_date = prediction_date + timedelta(days=h)
                    
                    if use_ci:
                        lower_bound = row[f'lower_95_t+{h+1}']
                        upper_bound = row[f'upper_95_t+{h+1}']
                    else:
                        lower_bound = None
                        upper_bound = None

                    flow_pred = Pred(
                        prediction_date=prediction_date,
                        predicted_date=predicted_date,
                        time_horizon_in_days=h,
                        pred=float(pred_value),
                        lower_bound_95=float(lower_bound) if lower_bound is not None else None,
                        upper_bound_95=float(upper_bound) if upper_bound is not None else None
                    )
                    prediction_objects.append(flow_pred)

            print(f"{len(prediction_objects)} prediction objects created")
            
            return prediction_objects

        except Exception as e:
            raise PredictionError(f"Error converting predictions to objects: {str(e)}")

    def prediction_pipeline(self, 
                            use_ci: bool = True) -> Tuple[pd.DataFrame, List[Pred]]:
        """Execute complete prediction pipeline.

        Args:
            use_ci: Whether to use confidence intervals

        Returns:
            Tuple of (predictions_df, prediction_objects)
            
        Raises:
            PredictionError: If any step fails
        """
        try:
            print("Starting prediction pipeline")

            # Step 1: Preprocess data
            print("tep 1/4: Preprocessing data")
            self.preprocess_data()
            print("Data preprocessed\n")

            # Step 2: Build features
            print("tep 2/4: Building features")
            self.build_features_daily()
            print("Features built\n")

            # Step 3: Make predictions
            if use_ci:
                print("Step 3/4: Making predictions with CI")
                self.predict_with_confidence_intervals()
            else:
                print("Step 3/4: Making predictions")
                self.predict_daily()
            
            print(f"Predictions made\n")

            # Step 4: Convert to objects
            print("Step 4/4: Converting predictions to objects")
            prediction_objects = self.convert_to_prediction_objects(use_ci)
            print(f"Predictions converted\n")

            print("Prediction pipeline completed successfully")

            return prediction_objects

        except Exception as e:
            raise PredictionError(f"Prediction pipeline execution failed: {str(e)}")


# model predictor for daily water temperature
class PredictionWaterTempDaily:
    """Class for making daily water temperature predictions."""

    HORIZON = 7
    MAX_IMPUTE_GAP_DAYS = 1

    # store model dict and input data
    def __init__(
        self,
        params_and_models: dict,
        water_temp_historic: List[WaterTemp],
        weather_forecast: List[Weather],
        max_impute_gap_days: int = MAX_IMPUTE_GAP_DAYS,
        prediction_date: Optional[datetime] = None,
    ):
        self._params_and_models = params_and_models
        self._model_params = params_and_models.get("params", {})
        self._trained_models = params_and_models.get("models", [])
        self._quantile_models = params_and_models.get("quantile_models", [])
        self._features = self._model_params.get(
            "features", ["air_prevu", "eau_t0_moins_1", "eau_t0_moins_2", "mois_sin", "mois_cos"]
        )
        self._water_temp_historic = water_temp_historic or []
        self._weather_forecast = weather_forecast or []
        self.max_impute_gap_days = max_impute_gap_days
        self._prediction_date = prediction_date
        # empty attributes filled during prediction
        self._t0 = None
        self._series = None
        self._bulletins = None
        self._features_df = None
        self._predictions = None
        self._is_degraded: bool = False
        self._mode: str = "classique"
        self._degraded_reasons: List[str] = []

    @property
    def metrics(self) -> Optional[Dict]:
        """Performance metrics saved with the model."""
        return self._params_and_models.get("metrics")

    # build and clean the daily series and weather forecasts
    def preprocess_data(self):
        try:
            if not self._water_temp_historic:
                raise ValueError("water_temp_historic cannot be empty")
            if not self._weather_forecast:
                raise ValueError("weather_forecast cannot be empty.")

            # check frequency of input: hourly vs daily
            sample_diffs = pd.Series([o.measure_timestamp for o in self._water_temp_historic[:100]]).diff().dropna()
            is_hourly = len(sample_diffs) > 0 and sample_diffs.median() < pd.Timedelta(hours=12)

            # rebuild cleaning rules from the model dict
            cleaning_params = self._model_params.get("cleaning")
            if cleaning_params:
                valid_keys = {f.name for f in dataclasses.fields(WaterTempCleaning)}
                cleaning = WaterTempCleaning(**{k: v for k, v in cleaning_params.items() if k in valid_keys})
            else:
                cleaning = HOURLY_CLEANING if is_hourly else DAILY_CLEANING

            # convert objects to daily grid and clean values
            min_hours = self._model_params.get("min_hours", 18)
            if is_hourly:
                clean_series = hourly_to_daily_series(
                    self._water_temp_historic,
                    cleaning=cleaning,
                    verbose=False,
                    min_hours=min_hours,
                )
            else:
                series = water_temp_to_series(self._water_temp_historic, freq="D")
                clean_series = clean_water_temp(series, cleaning, verbose=False)

            # read weather bulletins (latest forecast per target date)
            bulletins = bulletins_to_series(self._weather_forecast)

            if "eau_t0" in self._features:
                if self._prediction_date is not None:
                    t0 = pd.Timestamp(self._prediction_date).normalize()
                else:
                    t0 = clean_series.last_valid_index()
                    if t0 is None:
                        raise ValueError("No valid water temperature data after cleaning")
                    last_day = clean_series.index[-1]
                    gap_days = int((last_day - t0) / pd.Timedelta(days=1))
                    if 0 < gap_days <= self.max_impute_gap_days:
                        clean_series.loc[last_day] = clean_series.loc[t0]
                        t0 = last_day
            else:
                last_valid = clean_series.dropna().last_valid_index()
                if last_valid is None:
                    raise ValueError("No valid water temperature data after cleaning")
                if self._prediction_date is not None:
                    t0 = pd.Timestamp(self._prediction_date).normalize()
                elif not bulletins.empty:
                    t0_from_max = bulletins.index.max() - pd.Timedelta(days=self.HORIZON)
                    t0_from_min = bulletins.index.min() - pd.Timedelta(days=1)
                    max_allowed_t0 = last_valid + pd.Timedelta(days=1 + self.max_impute_gap_days)
                    if last_valid <= t0_from_max <= max_allowed_t0:
                        t0 = t0_from_max
                    elif last_valid <= t0_from_min <= max_allowed_t0:
                        t0 = t0_from_min
                    else:
                        t0 = last_valid + pd.Timedelta(days=1)
                else:
                    t0 = last_valid + pd.Timedelta(days=1)

            # Ensure clean_series extends to t0
            if t0 not in clean_series.index:
                full_index = pd.date_range(clean_series.index.min(), t0, freq="D")
                clean_series = clean_series.reindex(full_index)

            # Impute t0 if model needs eau_t0 and t0 is missing
            if "eau_t0" in self._features and pd.isna(clean_series.loc[t0]):
                last_non_na = clean_series.dropna().last_valid_index()
                if last_non_na is not None and (t0 - last_non_na) <= pd.Timedelta(days=self.max_impute_gap_days):
                    clean_series.loc[t0] = clean_series.loc[last_non_na]
                    self._degraded_reasons.append("Imputation eau T0 par persistance")

            # Impute t0 - 1 if missing with neutral inertia
            t_minus_1 = t0 - pd.Timedelta(days=1)
            if t_minus_1 not in clean_series.index or pd.isna(clean_series.loc[t_minus_1]):
                valid_before = clean_series.loc[:t_minus_1].dropna()
                if not valid_before.empty and (t_minus_1 - valid_before.index[-1]) <= pd.Timedelta(days=self.max_impute_gap_days):
                    clean_series.loc[t_minus_1] = valid_before.iloc[-1]
                    self._degraded_reasons.append("Imputation eau T0-1 par inertie neutre")
                elif "eau_t0" in self._features and t0 in clean_series.index and pd.notna(clean_series.loc[t0]):
                    clean_series.loc[t_minus_1] = clean_series.loc[t0]
                    self._degraded_reasons.append("Imputation eau T0-1 depuis T0")

            # Impute t0 - 2 if missing with neutral inertia
            t_minus_2 = t0 - pd.Timedelta(days=2)
            if t_minus_2 not in clean_series.index or pd.isna(clean_series.loc[t_minus_2]):
                if t_minus_1 in clean_series.index and pd.notna(clean_series.loc[t_minus_1]):
                    clean_series.loc[t_minus_2] = clean_series.loc[t_minus_1]
                    self._degraded_reasons.append("Imputation eau T0-2 par inertie neutre")

            clean_series = clean_series.sort_index()

            self._t0 = t0
            self._series = clean_series
            self._bulletins = bulletins
            return clean_series, bulletins
        except Exception as e:
            raise PredictionError(f"Error during data preprocessing: {str(e)}")

    # extract T0 feature row for each horizon
    def build_features_daily(self) -> pd.DataFrame:
        try:
            # check that preprocessing was executed
            if self._series is None or self._bulletins is None:
                raise ValueError("Data not preprocessed. Call preprocess_data() first.")

            # reference date T0 is the forecast reference date
            t0 = self._t0 or self._series.last_valid_index()
            rows = []

            # compute features for each forecast horizon (h = 1 to 7 days)
            for h in range(1, self.HORIZON + 1):
                # compute the features table for horizon h
                df_h = daily_features(
                    self._series,
                    self._bulletins,
                    horizon=h,
                    include_t0=("eau_t0" in self._features),
                )
                if t0 not in df_h.index:
                    raise ValueError(f"T0 ({t0.strftime('%Y-%m-%d')}) not found in features index.")

                # extract the predictive features at T0
                row = df_h.loc[t0, self._features]

                # check that the weather forecast contains the target day T0 + h
                if pd.isna(row["air_prevu"]):
                    target_day = t0 + pd.Timedelta(days=h)
                    raise ValueError(
                        f"Missing weather forecast for target {target_day.strftime('%Y-%m-%d')}."
                    )

                # check that no feature value is NaN
                if row.isna().any():
                    raise ValueError(f"Missing feature values for horizon {h} at {t0.strftime('%Y-%m-%d')}")

                rows.append(row)

            # store the 7-row dataframe indexed by horizon 1..7
            self._features_df = pd.DataFrame(rows, index=range(1, self.HORIZON + 1))
            return self._features_df
        except Exception as e:
            raise PredictionError(f"Error building features: {str(e)}")

    # compute daily forecasts and 95% bounds for horizons 1..7
    def predict_with_confidence_intervals(self) -> pd.DataFrame:
        try:
            if self._features_df is None:
                raise ValueError("Features not built. Call build_features_daily() first.")

            t0 = self._t0 or self._series.last_valid_index()
            preds_rows = []
            for h in range(1, self.HORIZON + 1):
                m = self._trained_models[h - 1]
                bounds = self._quantile_models[h - 1]
                feat_row = self._features_df.loc[h, self._features].to_numpy(dtype=float)
                if "scaler_mean" in m and "scaler_scale" in m:
                    feat_row_scaled = (feat_row - np.array(m["scaler_mean"], dtype=float)) / np.array(m["scaler_scale"], dtype=float)
                else:
                    feat_row_scaled = feat_row
                pred = float(m["intercept"] + np.dot(feat_row_scaled, m["coef"]))
                preds_rows.append({
                    "horizon": h,
                    "predicted_date": t0 + pd.Timedelta(days=h),
                    "pred": pred,
                    "lower_95": pred + bounds[0],
                    "upper_95": pred + bounds[1],
                })

            self._predictions = pd.DataFrame(preds_rows)
            return self._predictions
        except Exception as e:
            raise PredictionError(f"Error during prediction: {str(e)}")

    # convert predictions dataframe to a list of 7 Pred objects
    def convert_to_prediction_objects(self) -> List[Pred]:
        try:
            if self._predictions is None:
                raise ValueError("Predictions not available. Call predict_with_confidence_intervals() first.")

            t0 = self._t0 or self._series.last_valid_index()
            if "eau_t0" in self._features:
                prediction_date = t0 + pd.Timedelta(days=1)
            else:
                prediction_date = t0
            prediction_objects = []

            is_degraded = len(self._degraded_reasons) > 0
            degraded_reason = "; ".join(self._degraded_reasons) if is_degraded else None

            for row in self._predictions.itertuples():
                pred_obj = Pred(
                    prediction_date=prediction_date.to_pydatetime(),
                    predicted_date=row.predicted_date.to_pydatetime(),
                    time_horizon_in_days=row.horizon - 1,
                    pred=float(row.pred),
                    lower_bound_95=float(row.lower_95),
                    upper_bound_95=float(row.upper_95),
                    is_degraded=is_degraded,
                    degraded_reason=degraded_reason,
                )
                prediction_objects.append(pred_obj)

            return prediction_objects
        except Exception as e:
            raise PredictionError(f"Error converting predictions to objects: {str(e)}")

    # run the full 4-step prediction workflow
    def prediction_pipeline(self) -> List[Pred]:
        try:
            print("Starting prediction pipeline")

            # step 1: preprocess data
            print("Step 1/4: Preprocessing data")
            self.preprocess_data()
            print("Data preprocessed\n")

            # step 2: build features
            print("Step 2/4: Building features")
            self.build_features_daily()
            print("Features built\n")

            # step 3: predict with bounds
            print("Step 3/4: Making predictions with CI")
            self.predict_with_confidence_intervals()
            print("Predictions made\n")

            # step 4: convert to Pred objects
            print("Step 4/4: Converting predictions to objects")
            prediction_objects = self.convert_to_prediction_objects()
            print("Predictions converted\n")

            print("Prediction pipeline completed successfully")
            return prediction_objects
        except Exception as e:
            raise PredictionError(f"Prediction pipeline execution failed: {str(e)}")

