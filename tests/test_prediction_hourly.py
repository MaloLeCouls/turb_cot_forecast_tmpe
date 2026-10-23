import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock
from turb_cot_forecast.services.hourly.prediction_hourly import PredictionHourly, PredictionError
from turb_cot_forecast.schemas.data_pred import Pred


class TestPredictionHourly:
    """Test PredictionHourly class."""
    
    @pytest.fixture
    def mock_params_and_models_hourly(self):
        """Create mock parameters and models for hourly."""
        models = {}
        quantile_models = {}
        features = {}
        
        for h in range(1, 25):
            models[f'model_h{h}'] = MagicMock()
            features[f'TURB_t+{h}'] = ['feature1', 'feature2']
            quantile_models[h] = {
                'median': MagicMock(),
                'lower_95': MagicMock(),
                'upper_95': MagicMock()
            }
        
        return {
            'params': {
                'features_selected': features,
                'hyper_params': {}
            },
            'models': models,
            'quantile_models': quantile_models
        }
    
    @pytest.fixture
    def predictor_hourly(
        self,
        mock_params_and_models_hourly,
        sample_turbidity_data_hourly,
        sample_cot_data_hourly,
        sample_flow_data_hourly,
        sample_weather_data_hourly,
        sample_weather_forecast_hourly
    ):
        """Create a PredictionHourly instance."""
        return PredictionHourly(
            target="TURB",
            params_and_models=mock_params_and_models_hourly,
            turbidity_historic=sample_turbidity_data_hourly,
            cot_historic=sample_cot_data_hourly,
            flow_historic_1=sample_flow_data_hourly,
            weather_historic=sample_weather_data_hourly,
            weather_forecast=sample_weather_forecast_hourly
        )
    
    def test_initialization(self, predictor_hourly):
        """Test PredictionHourly initialization."""
        assert predictor_hourly.target == "TURB"
        assert predictor_hourly.HORIZON == 24
    
    def test_validate_historic_data_success(self, predictor_hourly):
        """Test successful data validation."""
        predictor_hourly._validate_historic_data()  # Should not raise
    
    def test_convert_objects_to_dataframes(self, predictor_hourly):
        """Test converting data objects to DataFrames."""
        turb_df, cot_df, flow_df_1, weather_df, flow_df_2, forecast_df = \
            predictor_hourly._convert_objects_to_dataframes()
        
        assert isinstance(turb_df, pd.DataFrame)
        assert isinstance(cot_df, pd.DataFrame)
        assert isinstance(weather_df, pd.DataFrame)
        assert isinstance(forecast_df, pd.DataFrame)
    
    @patch('turb_cot_forecast.services.hourly.prediction_hourly.ProcessDataHourly')
    def test_preprocess_data(self, mock_processor, predictor_hourly):
        """Test data preprocessing."""
        mock_processor_instance = MagicMock()
        mock_processor.return_value = mock_processor_instance
        mock_processor_instance.process_data.return_value = (
            pd.DataFrame(np.random.randn(100, 10)),
            pd.DataFrame(np.random.randn(24, 3))
        )
        
        result = predictor_hourly.preprocess_data()
        
        assert isinstance(result, pd.DataFrame)
    
    def test_convert_to_prediction_objects_hourly(self, predictor_hourly):
        """Test converting hourly predictions to Pred objects."""
        predictor_hourly._df_processed = pd.DataFrame(
            index=pd.date_range('2023-01-01', periods=1, freq='h')
        )
        
        # Create mock predictions for 24 hours
        pred_data = {'predicted_date': [datetime(2023, 1, 1)]}
        for h in range(1, 25):
            pred_data[f'pred_t+{h}'] = [2.8 + h * 0.01]
            pred_data[f'lower_95_t+{h}'] = [2.1 + h * 0.01]
            pred_data[f'upper_95_t+{h}'] = [3.5 + h * 0.01]
        
        predictor_hourly._predictions_with_ci = pd.DataFrame(pred_data)
        
        objects = predictor_hourly.convert_to_prediction_objects(use_ci=True)
        
        assert isinstance(objects, list)
        assert len(objects) == 24
        assert all(isinstance(obj, Pred) for obj in objects)
