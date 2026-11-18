import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock
from dataclasses import asdict
from turb_cot_forecast_tmpe.services.daily.prediction_daily import (
    PredictionDaily,
    PredictionWaterTempDaily,
    PredictionError,
)
from turb_cot_forecast_tmpe.schemas.data_pred import Pred
from turb_cot_forecast_tmpe.schemas.data_water_temp import WaterTemp
from turb_cot_forecast_tmpe.schemas.data_weather import Weather
from turb_cot_forecast_tmpe.utils.utils import DAILY_CLEANING, HOURLY_CLEANING


class TestPredictionDaily:
    """Test PredictionDaily class."""
    
    @pytest.fixture
    def mock_params_and_models(self):
        """Create mock parameters and models."""
        return {
            'params': {
                'features_selected': {
                    'TURB_t+1': ['feature1', 'feature2'],
                    'TURB_t+2': ['feature1', 'feature2'],
                    'TURB_t+3': ['feature1', 'feature2'],
                    'TURB_t+4': ['feature1', 'feature2'],
                    'TURB_t+5': ['feature1', 'feature2'],
                    'TURB_t+6': ['feature1', 'feature2'],
                    'TURB_t+7': ['feature1', 'feature2'],
                },
                'hyper_params': {}
            },
            'models': {
                'model_h1': MagicMock(),
                'model_h2': MagicMock(),
                'model_h3': MagicMock(),
                'model_h4': MagicMock(),
                'model_h5': MagicMock(),
                'model_h6': MagicMock(),
                'model_h7': MagicMock(),
            },
            'quantile_models': {
                1: {'median': MagicMock(), 'lower_95': MagicMock(), 'upper_95': MagicMock()},
                2: {'median': MagicMock(), 'lower_95': MagicMock(), 'upper_95': MagicMock()},
                3: {'median': MagicMock(), 'lower_95': MagicMock(), 'upper_95': MagicMock()},
                4: {'median': MagicMock(), 'lower_95': MagicMock(), 'upper_95': MagicMock()},
                5: {'median': MagicMock(), 'lower_95': MagicMock(), 'upper_95': MagicMock()},
                6: {'median': MagicMock(), 'lower_95': MagicMock(), 'upper_95': MagicMock()},
                7: {'median': MagicMock(), 'lower_95': MagicMock(), 'upper_95': MagicMock()},
            }
        }
    
    @pytest.fixture
    def predictor(
        self,
        mock_params_and_models,
        sample_turbidity_data,
        sample_cot_data,
        sample_water_temp_data,
        sample_flow_data,
        sample_weather_data,
        sample_weather_forecast
    ):
        """Create a PredictionDaily instance."""
        return PredictionDaily(
            target="TURB",
            params_and_models=mock_params_and_models,
            turbidity_historic=sample_turbidity_data,
            cot_historic=sample_cot_data,
            water_temp_historic=sample_water_temp_data,
            flow_historic_1=sample_flow_data,
            weather_historic=sample_weather_data,
            weather_forecast=sample_weather_forecast
        )
    
    def test_initialization(self, predictor):
        """Test PredictionDaily initialization."""
        assert predictor.target == "TURB"
        assert predictor.predictions is None
        assert predictor.predictions_with_ci is None
    
    def test_validate_historic_data_success(self, predictor):
        """Test successful data validation."""
        predictor._validate_historic_data()  # Should not raise
    
    def test_validate_historic_data_missing_data(self, mock_params_and_models):
        """Test validation with missing data."""
        predictor = PredictionDaily(
            target="TURB",
            params_and_models=mock_params_and_models,
            turbidity_historic=[],
            cot_historic=[],
            water_temp_historic=[],
            flow_historic_1=[],
            weather_historic=[]
        )
        
        with pytest.raises(ValueError):
            predictor._validate_historic_data()
    
    def test_convert_objects_to_dataframes(self, predictor):
        """Test converting data objects to DataFrames."""
        turb_df, cot_df, water_temp_df, flow_df_1, weather_df, flow_df_2, forecast_df = \
            predictor._convert_objects_to_dataframes()
        
        assert isinstance(turb_df, pd.DataFrame)
        assert isinstance(cot_df, pd.DataFrame)
        assert isinstance(weather_df, pd.DataFrame)
        assert isinstance(forecast_df, pd.DataFrame)
    
    @patch('turb_cot_forecast_tmpe.services.daily.prediction_daily.ProcessDataDaily')
    def test_preprocess_data(self, mock_processor, predictor):
        """Test data preprocessing."""
        mock_processor_instance = MagicMock()
        mock_processor.return_value = mock_processor_instance
        mock_processor_instance.process_data_daily.return_value = (
            pd.DataFrame(np.random.randn(20, 10)),
            pd.DataFrame(np.random.randn(7, 3))
        )
        
        result = predictor.preprocess_data()
        
        assert isinstance(result, pd.DataFrame)
    
    @patch('turb_cot_forecast_tmpe.services.daily.prediction_daily.ProcessDataDaily')
    @patch('turb_cot_forecast_tmpe.services.daily.prediction_daily.build_features_daily')
    def test_build_features_daily(self, mock_build_features, mock_processor, predictor):
        """Test feature building."""
        mock_processor_instance = MagicMock()
        mock_processor.return_value = mock_processor_instance
        mock_processor_instance.process_data_daily.return_value = (
            pd.DataFrame(np.random.randn(20, 10)),
            pd.DataFrame(np.random.randn(7, 3))
        )
        
        mock_build_features.return_value = (
            pd.DataFrame(np.random.randn(1, 15)),
            ['TURB_t+1', 'TURB_t+2', 'TURB_t+3', 'TURB_t+4', 'TURB_t+5', 'TURB_t+6', 'TURB_t+7']
        )
        
        predictor.preprocess_data()
        result = predictor.build_features_daily()
        
        assert isinstance(result, pd.DataFrame)
    
    def test_convert_to_prediction_objects(self, predictor):
        """Test converting predictions to Pred objects."""
        # Create mock predictions
        predictor._df_processed = pd.DataFrame(
            index=pd.date_range('2023-01-01', periods=1, freq='D')
        )
        
        predictor._predictions_with_ci = pd.DataFrame({
            'predicted_date': [datetime(2023, 1, 1)],
            'pred_t+1': [2.8],
            'lower_95_t+1': [2.1],
            'upper_95_t+1': [3.5],
            'pred_t+2': [2.9],
            'lower_95_t+2': [2.2],
            'upper_95_t+2': [3.6],
            'pred_t+3': [3.0],
            'lower_95_t+3': [2.3],
            'upper_95_t+3': [3.7],
            'pred_t+4': [3.1],
            'lower_95_t+4': [2.4],
            'upper_95_t+4': [3.8],
            'pred_t+5': [3.2],
            'lower_95_t+5': [2.5],
            'upper_95_t+5': [3.9],
            'pred_t+6': [3.3],
            'lower_95_t+6': [2.6],
            'upper_95_t+6': [4.0],
            'pred_t+7': [3.4],
            'lower_95_t+7': [2.7],
            'upper_95_t+7': [4.1],
        })
        
        objects = predictor.convert_to_prediction_objects(use_ci=True)
        
        assert isinstance(objects, list)
        assert len(objects) == 7
        assert all(isinstance(obj, Pred) for obj in objects)
        assert objects[0].pred == 2.8
        assert objects[0].lower_bound_95 == 2.1
        assert objects[0].upper_bound_95 == 3.5


class TestPredictionWaterTempDaily:
    """Test PredictionWaterTempDaily class."""

    def test_journalier_modele_identite(self):
        t0 = datetime(2025, 7, 14)
        # varying water temp to avoid flatline
        water = [
            WaterTemp(measure_timestamp=t0 - timedelta(days=2), value=20.0),
            WaterTemp(measure_timestamp=t0 - timedelta(days=1), value=21.0),
            WaterTemp(measure_timestamp=t0, value=22.0),
        ]
        # bulletins for targets T0+1 to T0+7
        forecasts = [
            Weather(
                precipitation_sum=0.0,
                surface_temperature_celsius_max=25.0,
                measure_timestamp=t0 + timedelta(days=h),
                surface_temperature_celsius_mean=20.0,
            )
            for h in range(1, 8)
        ]
        # mock identity model: pred = 1.0 * eau_t0
        modele = {
            "params": {
                "cleaning": asdict(DAILY_CLEANING),
                "horizon": 7,
                "features": ["air_prevu", "eau_t0", "eau_t0_moins_1", "mois_sin", "mois_cos"],
            },
            "models": [{"coef": [0.0, 1.0, 0.0, 0.0, 0.0], "intercept": 0.0} for _ in range(7)],
            "quantile_models": [[-0.5, 0.5] for _ in range(7)],
        }
        predicteur = PredictionWaterTempDaily(
            params_and_models=modele,
            water_temp_historic=water,
            weather_forecast=forecasts,
        )
        preds = predicteur.prediction_pipeline()
        assert len(preds) == 7
        assert [p.pred for p in preds] == [22.0] * 7
        assert [p.lower_bound_95 for p in preds] == [21.5] * 7
        assert [p.upper_bound_95 for p in preds] == [22.5] * 7
        assert preds[0].prediction_date == t0 + timedelta(days=1)
        assert [p.time_horizon_in_days for p in preds] == list(range(7))

    def test_journalier_mode_degrade_tminus1_manquant(self):
        t0 = datetime(2025, 7, 14)
        # T0-1 missing: only T0-2 and T0 present
        water = [
            WaterTemp(measure_timestamp=t0 - timedelta(days=2), value=20.0),
            WaterTemp(measure_timestamp=t0, value=22.0),
        ]
        forecasts = [
            Weather(
                precipitation_sum=0.0,
                surface_temperature_celsius_max=25.0,
                measure_timestamp=t0 + timedelta(days=h),
                surface_temperature_celsius_mean=20.0,
            )
            for h in range(1, 8)
        ]
        modele = {
            "params": {
                "cleaning": asdict(DAILY_CLEANING),
                "horizon": 7,
                "features": ["air_prevu", "eau_t0", "eau_t0_moins_1", "mois_sin", "mois_cos"],
            },
            "models": [{"coef": [0.0, 1.0, 0.0, 0.0, 0.0], "intercept": 0.0} for _ in range(7)],
            "quantile_models": [[-0.5, 0.5] for _ in range(7)],
        }
        predicteur = PredictionWaterTempDaily(
            params_and_models=modele,
            water_temp_historic=water,
            weather_forecast=forecasts,
        )
        preds = predicteur.prediction_pipeline()
        assert len(preds) == 7
        assert preds[0].pred == 22.0
        assert preds[0].is_degraded is True
        assert "Imputation eau T0-1" in preds[0].degraded_reason

    def test_journalier_mode_degrade_t0_manquant(self):
        t0 = datetime(2025, 7, 14)
        # last point T0 is 0.0 (near zero rejected), T0-1 is 21.0
        water = [
            WaterTemp(measure_timestamp=t0 - timedelta(days=2), value=20.0),
            WaterTemp(measure_timestamp=t0 - timedelta(days=1), value=21.0),
            WaterTemp(measure_timestamp=t0, value=0.0),
        ]
        forecasts = [
            Weather(
                precipitation_sum=0.0,
                surface_temperature_celsius_max=25.0,
                measure_timestamp=t0 + timedelta(days=h),
                surface_temperature_celsius_mean=20.0,
            )
            for h in range(1, 8)
        ]
        modele = {
            "params": {
                "cleaning": asdict(DAILY_CLEANING),
                "horizon": 7,
                "features": ["air_prevu", "eau_t0", "eau_t0_moins_1", "mois_sin", "mois_cos"],
            },
            "models": [{"coef": [0.0, 1.0, 0.0, 0.0, 0.0], "intercept": 0.0} for _ in range(7)],
            "quantile_models": [[-0.5, 0.5] for _ in range(7)],
        }
        predicteur = PredictionWaterTempDaily(
            params_and_models=modele,
            water_temp_historic=water,
            weather_forecast=forecasts,
        )
        preds = predicteur.prediction_pipeline()
        assert len(preds) == 7
        assert preds[0].pred == 21.0

    def test_journalier_bulletin_incomplet_leve_erreur(self):
        t0 = datetime(2025, 7, 14)
        water = [
            WaterTemp(measure_timestamp=t0 - timedelta(days=1), value=21.0),
            WaterTemp(measure_timestamp=t0, value=22.0),
        ]
        # Missing J+7 (only T0+1 to T0+6 provided)
        forecasts = [
            Weather(
                precipitation_sum=0.0,
                surface_temperature_celsius_max=25.0,
                measure_timestamp=t0 + timedelta(days=h),
                surface_temperature_celsius_mean=19.5,
            )
            for h in range(1, 7)
        ]
        modele = {
            "params": {
                "cleaning": asdict(DAILY_CLEANING),
                "horizon": 7,
                "features": ["air_prevu", "eau_t0", "eau_t0_moins_1", "mois_sin", "mois_cos"],
            },
            "models": [{"coef": [1.0, 0.0, 0.0, 0.0, 0.0], "intercept": 0.0} for _ in range(7)],
            "quantile_models": [[-0.5, 0.5] for _ in range(7)],
        }
        predicteur = PredictionWaterTempDaily(
            params_and_models=modele,
            water_temp_historic=water,
            weather_forecast=forecasts,
        )
        with pytest.raises(PredictionError, match="Missing weather forecast for target"):
            predicteur.prediction_pipeline()

    def test_journalier_sans_bulletin(self):
        t0 = datetime(2025, 7, 14)
        water = [
            WaterTemp(measure_timestamp=t0 - timedelta(days=1), value=21.0),
            WaterTemp(measure_timestamp=t0, value=22.0),
        ]
        modele = {
            "params": {
                "cleaning": asdict(DAILY_CLEANING),
                "horizon": 7,
                "features": ["air_prevu", "eau_t0", "eau_t0_moins_1", "mois_sin", "mois_cos"],
            },
            "models": [{"coef": [0.0, 1.0, 0.0, 0.0, 0.0], "intercept": 0.0} for _ in range(7)],
            "quantile_models": [[-0.5, 0.5] for _ in range(7)],
        }
        # missing weather forecast for T0
        predicteur = PredictionWaterTempDaily(
            params_and_models=modele,
            water_temp_historic=water,
            weather_forecast=[],
        )
        with pytest.raises(PredictionError):
            predicteur.prediction_pipeline()

    def test_journalier_modele_standard_scaled(self):
        t0 = datetime(2025, 7, 14)
        water = [
            WaterTemp(measure_timestamp=t0 - timedelta(days=2), value=20.0),
            WaterTemp(measure_timestamp=t0 - timedelta(days=1), value=21.0),
            WaterTemp(measure_timestamp=t0, value=22.0),
        ]
        forecasts = [
            Weather(
                precipitation_sum=0.0,
                surface_temperature_celsius_max=25.0,
                measure_timestamp=t0 + timedelta(days=h),
                surface_temperature_celsius_mean=20.0,
            )
            for h in range(1, 8)
        ]
        # At T0, eau_t0 = 22.0. If mean = 20.0 and scale = 2.0, (22.0 - 20.0)/2.0 = 1.0.
        # With coef = 1.5 and intercept = 10.0, pred = 10.0 + 1.5 * 1.0 = 11.5.
        modele = {
            "params": {
                "cleaning": asdict(DAILY_CLEANING),
                "horizon": 7,
                "features": ["air_prevu", "eau_t0", "eau_t0_moins_1", "mois_sin", "mois_cos"],
            },
            "models": [{
                "coef": [0.0, 1.5, 0.0, 0.0, 0.0],
                "intercept": 10.0,
                "scaler_mean": [15.0, 20.0, 20.0, 0.0, 0.0],
                "scaler_scale": [5.0, 2.0, 2.0, 1.0, 1.0],
            } for _ in range(7)],
            "quantile_models": [[-0.5, 0.5] for _ in range(7)],
        }
        predicteur = PredictionWaterTempDaily(
            params_and_models=modele,
            water_temp_historic=water,
            weather_forecast=forecasts,
        )
        preds = predicteur.prediction_pipeline()
        assert len(preds) == 7
        assert np.isclose(preds[0].pred, 11.5)

    def test_journalier_nouveau_modele_j_moins_1_2_horaire(self):
        """Test daily prediction with hourly input, running on day J without needing J0."""
        t0 = datetime(2025, 7, 14)
        # Hourly data available up to 2025-07-13 23:00 (J-1 completed)
        # J-2 has mean 20.0, J-1 has mean 21.0
        start = t0 - timedelta(days=5)
        water_h = []
        cur = start
        while cur < t0:
            val = 20.0 if cur.date() == (t0 - timedelta(days=2)).date() else (21.0 if cur.date() == (t0 - timedelta(days=1)).date() else 19.0)
            water_h.append(WaterTemp(measure_timestamp=cur, value=val + 0.05 * np.sin(cur.hour)))
            cur += timedelta(hours=1)

        # Bulletins emitted on day J (t0) at 13:00 for targets J+1 to J+7
        forecasts = [
            Weather(
                precipitation_sum=0.0,
                surface_temperature_celsius_max=25.0,
                measure_timestamp=t0 + timedelta(days=h),
                surface_temperature_celsius_mean=20.0,
            )
            for h in range(1, 8)
        ]

        # Model with new features [air_prevu, eau_t0_moins_1, eau_t0_moins_2, mois_sin, mois_cos]
        # Identity on eau_t0_moins_1 (coef on index 1 is 1.0)
        modele = {
            "params": {
                "cleaning": asdict(HOURLY_CLEANING),
                "horizon": 7,
                "features": ["air_prevu", "eau_t0_moins_1", "eau_t0_moins_2", "mois_sin", "mois_cos"],
            },
            "models": [{"coef": [0.0, 1.0, 0.0, 0.0, 0.0], "intercept": 0.0} for _ in range(7)],
            "quantile_models": [[-0.5, 0.5] for _ in range(7)],
        }
        predicteur = PredictionWaterTempDaily(
            params_and_models=modele,
            water_temp_historic=water_h,
            weather_forecast=forecasts,
        )
        preds = predicteur.prediction_pipeline()
        assert len(preds) == 7
        assert preds[0].predicted_date == t0 + timedelta(days=1)
        assert preds[0].prediction_date == t0
        assert np.isclose(preds[0].pred, 21.0, atol=0.05)

    def test_journalier_fenetre_glissante_et_doublons(self):
        """Weather forecast with past window [T0-3..T0+7] and duplicate target keeps last entry."""
        t0 = datetime(2025, 7, 14)
        water = [
            WaterTemp(measure_timestamp=t0 - timedelta(days=2), value=20.0),
            WaterTemp(measure_timestamp=t0 - timedelta(days=1), value=21.0),
        ]
        # Past window + future forecasts, with an older then newer entry for T0+1
        forecasts = [
            Weather(
                precipitation_sum=0.0,
                surface_temperature_celsius_max=25.0,
                measure_timestamp=t0 + timedelta(days=h),
                surface_temperature_celsius_mean=18.0,
            )
            for h in range(-3, 8)
        ] + [
            Weather(
                precipitation_sum=0.0,
                surface_temperature_celsius_max=25.0,
                measure_timestamp=t0 + timedelta(days=1),
                surface_temperature_celsius_mean=23.5,
            )
        ]
        modele = {
            "params": {
                "cleaning": asdict(DAILY_CLEANING),
                "horizon": 7,
                "features": ["air_prevu", "eau_t0_moins_1", "eau_t0_moins_2", "mois_sin", "mois_cos"],
            },
            "models": [{"coef": [1.0, 0.0, 0.0, 0.0, 0.0], "intercept": 0.0} for _ in range(7)],
            "quantile_models": [[-0.5, 0.5] for _ in range(7)],
        }
        predicteur = PredictionWaterTempDaily(
            params_and_models=modele,
            water_temp_historic=water,
            weather_forecast=forecasts,
        )
        preds = predicteur.prediction_pipeline()
        assert len(preds) == 7
        assert preds[0].prediction_date == t0
        assert preds[0].predicted_date == t0 + timedelta(days=1)
        assert preds[0].pred == 23.5
        assert preds[1].pred == 18.0

    def test_journalier_trou_eau_t_minus_1_sans_production_timestamp(self):
        """1-day water gap (last_valid = T0-2) still anchors t0=T0 and triggers neutral inertia."""
        t0 = datetime(2025, 7, 14)
        water = [
            WaterTemp(measure_timestamp=t0 - timedelta(days=3), value=19.5),
            WaterTemp(measure_timestamp=t0 - timedelta(days=2), value=20.0),
        ]
        forecasts = [
            Weather(
                precipitation_sum=0.0,
                surface_temperature_celsius_max=25.0,
                measure_timestamp=t0 + timedelta(days=h),
                surface_temperature_celsius_mean=21.0,
            )
            for h in range(1, 8)
        ]
        modele = {
            "params": {
                "cleaning": asdict(DAILY_CLEANING),
                "horizon": 7,
                "features": ["air_prevu", "eau_t0_moins_1", "eau_t0_moins_2", "mois_sin", "mois_cos"],
            },
            "models": [{"coef": [0.0, 1.0, 0.0, 0.0, 0.0], "intercept": 0.0} for _ in range(7)],
            "quantile_models": [[-0.5, 0.5] for _ in range(7)],
        }
        predicteur = PredictionWaterTempDaily(
            params_and_models=modele,
            water_temp_historic=water,
            weather_forecast=forecasts,
        )
        preds = predicteur.prediction_pipeline()
        assert preds[0].prediction_date == t0
        assert preds[0].predicted_date == t0 + timedelta(days=1)
        assert preds[0].pred == 20.0
        assert preds[0].is_degraded is True
        assert "Imputation eau T0-1 par inertie neutre" in preds[0].degraded_reason

    def test_journalier_prediction_date_explicite(self):
        """Explicit prediction_date anchors t0 even when weather_forecast covers >7 days."""
        t0 = datetime(2025, 7, 14)
        water = [
            WaterTemp(measure_timestamp=t0 - timedelta(days=2), value=20.0),
            WaterTemp(measure_timestamp=t0 - timedelta(days=1), value=21.0),
        ]
        # 14-day forecast
        forecasts = [
            Weather(
                precipitation_sum=0.0,
                surface_temperature_celsius_max=25.0,
                measure_timestamp=t0 + timedelta(days=h),
                surface_temperature_celsius_mean=20.0 + h,
            )
            for h in range(1, 15)
        ]
        modele = {
            "params": {
                "cleaning": asdict(DAILY_CLEANING),
                "horizon": 7,
                "features": ["air_prevu", "eau_t0_moins_1", "eau_t0_moins_2", "mois_sin", "mois_cos"],
            },
            "models": [{"coef": [1.0, 0.0, 0.0, 0.0, 0.0], "intercept": 0.0} for _ in range(7)],
            "quantile_models": [[-0.5, 0.5] for _ in range(7)],
        }
        predicteur = PredictionWaterTempDaily(
            params_and_models=modele,
            water_temp_historic=water,
            weather_forecast=forecasts,
            prediction_date=t0,
        )
        preds = predicteur.prediction_pipeline()
        assert preds[0].prediction_date == t0
        assert preds[0].predicted_date == t0 + timedelta(days=1)
        assert preds[0].pred == 21.0

