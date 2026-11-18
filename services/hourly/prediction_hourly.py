import dataclasses
from datetime import timedelta
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import numpy as np
import pandas as pd

from turb_cot_forecast_tmpe.utils.utils import (
    WaterTempCleaning,
    build_features_hourly,
    clean_water_temp,
    hourly_forecast,
    water_temp_to_series,
)
from turb_cot_forecast_tmpe.services.hourly.process_data_hourly import ProcessDataHourly

# Import data models
from turb_cot_forecast_tmpe.schemas.data_turbidity import Turbidity
from turb_cot_forecast_tmpe.schemas.data_cot import COT
from turb_cot_forecast_tmpe.schemas.data_flow import Flow
from turb_cot_forecast_tmpe.schemas.data_weather import Weather
from turb_cot_forecast_tmpe.schemas.data_pred import Pred
from turb_cot_forecast_tmpe.schemas.data_water_temp import WaterTemp


class PredictionError(Exception):
    """Exception for errors during prediction."""
    pass


class PredictionHourly:
    """Class for making hourly predictions using trained models passed in memory."""

    # DÉFINITION DE LA CONSTANTE ICI
    HORIZON = 24

    def __init__(self,
                 target: str,
                 params_and_models: dict,
                 turbidity_historic: List[Turbidity] = None,
                 cot_historic: List[COT] = None,
                 flow_historic_1: List[Flow] = None,
                 flow_historic_2: Optional[List[Flow]] = None,
                 weather_historic: List[Weather] = None,
                 weather_forecast: List[Weather] = None):
        
        self._target = target
        self._params_and_models = params_and_models
        
        # Extract models and params directly from the provided dictionary
        self._model_params = self._params_and_models.get('params', {})
        self._trained_models = self._params_and_models.get('models')
        self._quantile_models = self._params_and_models.get('quantile_models')

        # Historical data attributes
        self._turbidity_historic = turbidity_historic or []
        self._cot_historic = cot_historic or []
        self._flow_historic_1 = flow_historic_1 or []
        self._flow_historic_2 = flow_historic_2 or []
        self._weather_historic = weather_historic or []
        self._weather_forecast = weather_forecast or []
        
        self._data_processor = ProcessDataHourly()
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
        missing_data = []
        
        if not self._turbidity_historic:
            missing_data.append("turbidity_historic")
        if not self._cot_historic:
            missing_data.append("cot_historic")
        if not self._flow_historic_1:
            missing_data.append("flow_historic_1")
        if not self._weather_historic:
            missing_data.append("weather_historic")
        
        if missing_data:
            raise ValueError(f"Missing required historic data: {', '.join(missing_data)}")

    def _convert_objects_to_dataframes(self) -> Tuple[pd.DataFrame, pd.DataFrame, 
                                                      pd.DataFrame, pd.DataFrame, 
                                                      Optional[pd.DataFrame],
                                                      pd.DataFrame]:
        try:
            turb_df = pd.DataFrame([vars(t) for t in self._turbidity_historic])
            cot_df = pd.DataFrame([vars(c) for c in self._cot_historic])
            flow_df_1 = pd.DataFrame([vars(f) for f in self._flow_historic_1])
            
            flow_df_2 = None
            if self._flow_historic_2:
                flow_df_2 = pd.DataFrame([vars(f) for f in self._flow_historic_2])
            
            weather_df = pd.DataFrame([vars(w) for w in self._weather_historic])
            weather_forecast_df = pd.DataFrame([vars(w) for w in self._weather_forecast])
            
            return turb_df, cot_df, flow_df_1, weather_df, flow_df_2, weather_forecast_df

        except Exception as e:
            raise PredictionError(f"Error converting objects to DataFrames: {str(e)}")

    def preprocess_data(self) -> pd.DataFrame:
        try:
            print("Preprocessing data...")
            
            self._validate_historic_data()
            turb_df, cot_df, flow_df_1, weather_df, flow_df_2, forecast_df = self._convert_objects_to_dataframes()

            df_processed, weather_forecast = self._data_processor.process_data(
                turb_df=turb_df,
                cot_df=cot_df,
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

    def build_features_hourly(self) -> pd.DataFrame:
        try:
            if self._df_processed is None:
                raise ValueError("Data not preprocessed. Call preprocess_data() first.")


            print("Building features")
            
            df_features, _ = build_features_hourly(
                target=self._target,
                df_input=self._df_processed,
                is_inference=True,
                df_forecast=self._df_weather_forecast
            )

            self._df_features = df_features
            print("Features built successfully")
            return df_features

        except Exception as e:
            raise PredictionError(f"Error building features: {str(e)}")

    def predict_hourly(self) -> pd.DataFrame:
        try:
            if self._df_features is None:
                raise ValueError("Features not built. Call build_features_hourly() first.")
            if not self._trained_models:
                raise ValueError("Trained models are missing from params_and_models.")
            if not self._model_params:
                raise ValueError("Model parameters are missing from params_and_models.")

            print("Making predictions")
            
            final_features = self._model_params.get('features_selected', {})
            
            # Utilisation de self.HORIZON
            y_pred = np.column_stack([
                self._trained_models[f"model_h{h}"].predict(
                    self._df_features[[
                        c for c in final_features.get(f"{self._target}_t+{h}", []) 
                        if not ("_forecast_t+" in c and int(c.split("+")[-1]) > h)
                    ]]
                )
                for h in range(1, self.HORIZON + 1)
            ])

            df_prediction = pd.DataFrame(index=self._df_features.index)
            df_prediction['predicted_date'] = self._df_features.index

            # Utilisation de self.HORIZON
            for h in range(1, self.HORIZON + 1):
                df_prediction[f'pred_t+{h}'] = y_pred[:, h-1]

            self._predictions = df_prediction
            print(f"Predictions made successfully")
            
            return df_prediction

        except Exception as e:
            raise PredictionError(f"Error during prediction: {str(e)}")

    def predict_with_confidence_intervals(self) -> pd.DataFrame:
        try:
            if self._df_features is None:
                raise ValueError("Features not built. Call build_features_hourly() first.")
            if not self._quantile_models:
                raise ValueError("Quantile models are missing from params_and_models.")
            if not self._model_params:
                raise ValueError("Model parameters are missing from params_and_models.")

            print("Making predictions with confidence intervals")
            
            final_features = self._model_params.get('features_selected', {})
            
            df_pred_ci = pd.DataFrame(index=self._df_features.index)
            df_pred_ci['predicted_date'] = self._df_features.index

            # Utilisation de self.HORIZON
            for h in range(1, self.HORIZON + 1):
                features_h = [
                    c for c in final_features.get(f"{self._target}_t+{h}", []) 
                    if not ("_forecast_t+" in c and int(c.split("+")[-1]) > h)
                ]
                X_h = self._df_features[features_h]

                df_pred_ci[f'pred_t+{h}'] = self._quantile_models[h]['median'].predict(X_h)
                df_pred_ci[f'lower_95_t+{h}'] = self._quantile_models[h]['lower_95'].predict(X_h)
                df_pred_ci[f'upper_95_t+{h}'] = self._quantile_models[h]['upper_95'].predict(X_h)

            self._predictions_with_ci = df_pred_ci
            print(f"Predictions with confidence intervals made successfully")
            
            return df_pred_ci

        except Exception as e:
            raise PredictionError(f"Error during prediction with CI: {str(e)}")

    def convert_to_prediction_objects(self, use_ci: bool = True) -> List[Pred]:
        try:
            print("Converting predictions to objects...")
                        
            prediction_date = self._df_processed.index.max() + timedelta(hours=1)
            
            if use_ci and self._predictions_with_ci is None:
                raise ValueError("Predictions with CI not available. Call predict_with_confidence_intervals() first.")
            elif not use_ci and self._predictions is None:
                raise ValueError("Predictions not available. Call predict() first.")

            df_pred = self._predictions_with_ci if use_ci else self._predictions
            
            prediction_objects = []

            for idx, row in df_pred.iterrows():
                # Utilisation de self.HORIZON
                for h in range(self.HORIZON):
                    pred_value = row[f'pred_t+{h+1}']
                    predicted_date = prediction_date + timedelta(hours=h)
                    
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

    def prediction_pipeline(self, use_ci: bool = True) -> Tuple[pd.DataFrame, List[Pred]]:
        try:
            print("Starting prediction pipeline")

            print("Step 1/4: Preprocessing data")
            self.preprocess_data()
            print("Data preprocessed\n")

            print("Step 2/4: Building features")
            self.build_features_hourly()
            print("Features built\n")

            if use_ci:
                print("Step 3/4: Making predictions with CI")
                self.predict_with_confidence_intervals()
            else:
                print("Step 3/4: Making predictions")
                self.predict_hourly()
            
            print("Predictions made\n")

            print("Step 4/4: Converting predictions to objects")
            prediction_objects = self.convert_to_prediction_objects(use_ci)
            print("Predictions converted\n")

            print("Prediction pipeline completed successfully")

            return prediction_objects

        except Exception as e:
            raise PredictionError(f"Prediction pipeline execution failed: {str(e)}")


# predictor for hourly water temperature
class PredictionWaterTempHourly:
    """Class for making hourly water temperature predictions from a trained model dict."""

    HORIZON = 24
    MAX_IMPUTE_GAP_HOURS = 5

    # store model dict and input data
    def __init__(
        self,
        params_and_models: dict,
        water_temp_historic: List[WaterTemp],
        max_impute_gap_hours: int = MAX_IMPUTE_GAP_HOURS,
    ):
        self._params_and_models = params_and_models
        self._model_params = params_and_models.get("params", {})
        self._trained_models = params_and_models.get("models", {})
        self._quantile_models = params_and_models.get("quantile_models")
        self._water_temp_historic = water_temp_historic or []
        self.max_impute_gap_hours = max_impute_gap_hours
        # empty attributes filled during prediction
        self._series = None
        self._predictions = None
        self._is_degraded: bool = False
        self._degraded_reason: Optional[str] = None

    @property
    def metrics(self) -> Optional[Dict]:
        """Performance metrics saved with the model."""
        return self._params_and_models.get("metrics")

    # build and clean the hourly series with the rules saved in the model
    def preprocess_data(self) -> pd.Series:
        try:
            if not self._water_temp_historic:
                raise ValueError("water_temp_historic cannot be empty")
            # rebuild cleaning rules from the model dict
            cleaning_params = self._model_params.get("cleaning", {})
            valid_keys = {f.name for f in dataclasses.fields(WaterTempCleaning)}
            cleaning = WaterTempCleaning(**{k: v for k, v in cleaning_params.items() if k in valid_keys})
            # convert objects to hourly grid and clean values
            series = water_temp_to_series(self._water_temp_historic, freq="h")
            series = clean_water_temp(series, cleaning)
            if series.dropna().empty:
                raise ValueError("No valid water temperature data after cleaning")
            self._series = series
            return series
        except Exception as e:
            raise PredictionError(f"Error during data preprocessing: {str(e)}")

    # compute hourly forecasts and 95% bounds for horizons 1..24
    def predict_with_confidence_intervals(self) -> pd.DataFrame:
        try:
            if self._series is None:
                raise ValueError("Data not preprocessed. Call preprocess_data() first.")

            # last valid timestamp is the forecast origin
            origin = self._series.last_valid_index()
            if origin is None:
                raise ValueError("No valid observations found in data.")

            # load profile as numpy array
            profile = np.asarray(self._trained_models["diurnal_profile"], dtype=float)

            # impute trailing gap if within max_impute_gap_hours
            last_timestamp = self._series.index[-1]
            gap_hours = int((last_timestamp - origin) / pd.Timedelta(hours=1))
            if 0 < gap_hours <= self.max_impute_gap_hours:
                self._is_degraded = True
                self._degraded_reason = f"Imputation trou capteur eau ({gap_hours}h) via profil diurne"
                missing_range = pd.date_range(origin + pd.Timedelta(hours=1), last_timestamp, freq="h")
                for target_dt in missing_range:
                    h_step = int((target_dt - origin) / pd.Timedelta(hours=1))
                    val = float(hourly_forecast(self._series, profile, pd.DatetimeIndex([origin]), h_step)[0])
                    self._series.loc[target_dt] = val
                origin = last_timestamp
            else:
                self._is_degraded = False
                self._degraded_reason = None

            origins = pd.DatetimeIndex([origin])

            rows = []
            for h in range(1, self.HORIZON + 1):
                pred = float(hourly_forecast(self._series, profile, origins, h)[0])
                bounds = self._quantile_models[h - 1]
                rows.append({
                    "horizon": h,
                    "predicted_date": origin + pd.Timedelta(hours=h),
                    "pred": pred,
                    "lower_95": pred + bounds[0],
                    "upper_95": pred + bounds[1],
                })

            self._predictions = pd.DataFrame(rows)
            return self._predictions
        except Exception as e:
            raise PredictionError(f"Error during prediction: {str(e)}")

    # convert predictions dataframe to a list of 24 Pred objects
    def convert_to_prediction_objects(self) -> List[Pred]:
        try:
            if self._predictions is None:
                raise ValueError("Predictions not available. Call predict_with_confidence_intervals() first.")

            origin = self._series.last_valid_index()
            prediction_date = origin + pd.Timedelta(hours=1)
            prediction_objects = []

            for row in self._predictions.itertuples():
                pred_obj = Pred(
                    prediction_date=prediction_date.to_pydatetime(),
                    predicted_date=row.predicted_date.to_pydatetime(),
                    time_horizon_in_days=row.horizon - 1,  # 0 to 23
                    pred=float(row.pred),
                    lower_bound_95=float(row.lower_95),
                    upper_bound_95=float(row.upper_95),
                    is_degraded=self._is_degraded,
                    degraded_reason=self._degraded_reason,
                )
                prediction_objects.append(pred_obj)

            return prediction_objects
        except Exception as e:
            raise PredictionError(f"Error converting predictions to objects: {str(e)}")

    # run the full 3-step prediction workflow
    def prediction_pipeline(self) -> List[Pred]:
        try:
            print("Starting prediction pipeline")

            # step 1: preprocess data
            print("Step 1/3: Preprocessing data")
            self.preprocess_data()
            print("Data preprocessed\n")

            # step 2: predict with bounds
            print("Step 2/3: Making predictions with CI")
            self.predict_with_confidence_intervals()
            print("Predictions made\n")

            # step 3: convert to Pred objects
            print("Step 3/3: Converting predictions to objects")
            prediction_objects = self.convert_to_prediction_objects()
            print("Predictions converted\n")

            print("Prediction pipeline completed successfully")
            return prediction_objects
        except Exception as e:
            raise PredictionError(f"Prediction pipeline execution failed: {str(e)}")


