import pytest
import json
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock
from turb_cot_forecast.services.daily.build_models_daily import (
    BuildModelsDaily,
    BuildModelsWaterTempDaily,
    ModelBuildingError,
)
from turb_cot_forecast.schemas.data_water_temp import WaterTemp
from turb_cot_forecast.schemas.data_weather import Weather


class TestBuildModelsDaily:
    """Test BuildModelsDaily class."""
    
    @pytest.fixture
    def builder(
        self,
        sample_turbidity_data,
        sample_cot_data,
        sample_water_temp_data,
        sample_flow_data,
        sample_weather_data
    ):
        """Create a BuildModelsDaily instance."""
        return BuildModelsDaily(
            target="TURB",
            turbidity_historic=sample_turbidity_data,
            cot_historic=sample_cot_data,
            water_temp_historic=sample_water_temp_data,
            flow_historic_1=sample_flow_data,
            weather_historic=sample_weather_data,
            horizon=7
        )
    
    @pytest.fixture
    def builder_with_more_data(
        self,
        base_date
    ):
        """Create a BuildModelsDaily instance with more data (150 days)."""
        from turb_cot_forecast.schemas.data_turbidity import Turbidity
        from turb_cot_forecast.schemas.data_cot import COT
        from turb_cot_forecast.schemas.data_weather import Weather
        from turb_cot_forecast.schemas.data_flow import Flow
        from datetime import timedelta
        
        turbidity_data = [
            Turbidity(
                measure_timestamp=base_date + timedelta(days=i),
                value=2.5 + i * 0.01 + np.random.normal(0, 0.1)
            )
            for i in range(150)
        ]
        
        cot_data = [
            COT(
                measure_timestamp=base_date + timedelta(days=i),
                value=5.2 + i * 0.005 + np.random.normal(0, 0.05)
            )
            for i in range(150)
        ]
        
        water_temp_data = [
            Turbidity(
                measure_timestamp=base_date + timedelta(days=i),
                value=12.0 + (i % 365) * 0.05 + np.random.normal(0, 0.5)
            )
            for i in range(150)
        ]
        
        flow_data = [
            Flow(
                measure_timestamp=base_date + timedelta(days=i),
                value=100.0 + i * 0.1 + np.random.normal(0, 5)
            )
            for i in range(150)
        ]
        
        weather_data = [
            Weather(
                precipitation_sum=2.5 + (i % 30) * 0.1 + np.random.normal(0, 0.5),
                surface_temperature_celsius_max=15.0 + (i % 365) * 0.05 + np.random.normal(0, 1),
                relative_humidity_percent_max=70.0 + (i % 30) * 0.5 + np.random.normal(0, 2),
                measure_timestamp=base_date + timedelta(days=i)
            )
            for i in range(150)
        ]
        
        return BuildModelsDaily(
            target="TURB",
            turbidity_historic=turbidity_data,
            cot_historic=cot_data,
            water_temp_historic=water_temp_data,
            flow_historic_1=flow_data,
            weather_historic=weather_data,
            horizon=7
        )
    
    def test_initialization(self, builder):
        """Test BuildModelsDaily initialization."""
        assert builder.target == "TURB"
        assert builder._horizon == 7
        assert len(builder.turbidity_historic) == 30
    
    def test_validate_historic_data_success(self, builder):
        """Test successful data validation."""
        # Should not raise
        builder._validate_historic_data()
    
    def test_validate_historic_data_missing_turbidity(
        self,
        sample_cot_data,
        sample_water_temp_data,
        sample_flow_data,
        sample_weather_data
    ):
        """Test validation with missing turbidity data."""
        builder = BuildModelsDaily(
            target="TURB",
            turbidity_historic=[],
            cot_historic=sample_cot_data,
            water_temp_historic=sample_water_temp_data,
            flow_historic_1=sample_flow_data,
            weather_historic=sample_weather_data
        )
        
        with pytest.raises(ValueError):
            builder._validate_historic_data()
    
    def test_validate_historic_data_missing_cot(
        self,
        sample_turbidity_data,
        sample_water_temp_data,
        sample_flow_data,
        sample_weather_data
    ):
        """Test validation with missing COT data."""
        builder = BuildModelsDaily(
            target="TURB",
            turbidity_historic=sample_turbidity_data,
            cot_historic=[],
            water_temp_historic=sample_water_temp_data,
            flow_historic_1=sample_flow_data,
            weather_historic=sample_weather_data
        )
        
        with pytest.raises(ValueError):
            builder._validate_historic_data()
    
    def test_validate_historic_data_missing_water_temp(
        self,
        sample_turbidity_data,
        sample_cot_data,
        sample_flow_data,
        sample_weather_data
    ):
        """Test validation with missing water temperature data."""
        builder = BuildModelsDaily(
            target="TURB",
            turbidity_historic=sample_turbidity_data,
            cot_historic=sample_cot_data,
            water_temp_historic=[],
            flow_historic_1=sample_flow_data,
            weather_historic=sample_weather_data
        )
        
        with pytest.raises(ValueError):
            builder._validate_historic_data()
    
    def test_validate_historic_data_missing_flow(
        self,
        sample_turbidity_data,
        sample_cot_data,
        sample_water_temp_data,
        sample_weather_data
    ):
        """Test validation with missing flow data."""
        builder = BuildModelsDaily(
            target="TURB",
            turbidity_historic=sample_turbidity_data,
            cot_historic=sample_cot_data,
            water_temp_historic=sample_water_temp_data,
            flow_historic_1=[],
            weather_historic=sample_weather_data
        )
        
        with pytest.raises(ValueError):
            builder._validate_historic_data()
    
    def test_validate_historic_data_missing_weather(
        self,
        sample_turbidity_data,
        sample_cot_data,
        sample_water_temp_data,
        sample_flow_data
    ):
        """Test validation with missing weather data."""
        builder = BuildModelsDaily(
            target="TURB",
            turbidity_historic=sample_turbidity_data,
            cot_historic=sample_cot_data,
            water_temp_historic=sample_water_temp_data,
            flow_historic_1=sample_flow_data,
            weather_historic=[]
        )
        
        with pytest.raises(ValueError):
            builder._validate_historic_data()
    
    def test_convert_objects_to_dataframes(self, builder):
        """Test converting data objects to DataFrames."""
        turb_df, cot_df, water_temp_df, flow_df_1, weather_df, flow_df_2 = \
            builder._convert_objects_to_dataframes()
        
        assert isinstance(turb_df, pd.DataFrame)
        assert isinstance(cot_df, pd.DataFrame)
        assert isinstance(weather_df, pd.DataFrame)
        assert 'measure_timestamp' in turb_df.columns
        assert 'value' in turb_df.columns
    
    def test_convert_objects_to_dataframes_with_secondary_flow(
        self,
        sample_turbidity_data,
        sample_cot_data,
        sample_water_temp_data,
        sample_flow_data,
        sample_weather_data
    ):
        """Test conversion with secondary flow data."""
        builder = BuildModelsDaily(
            target="TURB",
            turbidity_historic=sample_turbidity_data,
            cot_historic=sample_cot_data,
            water_temp_historic=sample_water_temp_data,
            flow_historic_1=sample_flow_data,
            flow_historic_2=sample_flow_data,
            weather_historic=sample_weather_data
        )
        
        turb_df, cot_df, water_temp_df, flow_df_1, weather_df, flow_df_2 = \
            builder._convert_objects_to_dataframes()
        
        assert flow_df_2 is not None
        assert isinstance(flow_df_2, pd.DataFrame)
    
    def test_convert_objects_to_dataframes_error(self, builder):
        """Test error when converting invalid objects."""
        builder.turbidity_historic = [object()]  # Invalid object
        
        with pytest.raises(ModelBuildingError):
            builder._convert_objects_to_dataframes()
    
    def test_extract_data_success(self, builder_with_more_data):
        """Test successful data extraction with sufficient data."""
        X, y = builder_with_more_data.extract_data()
        
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.DataFrame)
        assert len(X) == len(y)
        assert len(X) > 0, "X should have rows after feature engineering"
        # Check that target columns are in y
        assert all(col.startswith('TURB_t+') for col in y.columns)
    
    def test_extract_data_with_cot_target(
        self,
        base_date
    ):
        """Test data extraction with COT as target."""
        from turb_cot_forecast.schemas.data_turbidity import Turbidity
        from turb_cot_forecast.schemas.data_cot import COT
        from turb_cot_forecast.schemas.data_weather import Weather
        from turb_cot_forecast.schemas.data_flow import Flow
        from datetime import timedelta
        
        turbidity_data = [
            Turbidity(
                measure_timestamp=base_date + timedelta(days=i),
                value=2.5 + i * 0.01 + np.random.normal(0, 0.1)
            )
            for i in range(150)
        ]
        
        cot_data = [
            COT(
                measure_timestamp=base_date + timedelta(days=i),
                value=5.2 + i * 0.005 + np.random.normal(0, 0.05)
            )
            for i in range(150)
        ]
        
        water_temp_data = [
            Turbidity(
                measure_timestamp=base_date + timedelta(days=i),
                value=12.0 + (i % 365) * 0.05 + np.random.normal(0, 0.5)
            )
            for i in range(150)
        ]
        
        flow_data = [
            Flow(
                measure_timestamp=base_date + timedelta(days=i),
                value=100.0 + i * 0.1 + np.random.normal(0, 5)
            )
            for i in range(150)
        ]
        
        weather_data = [
            Weather(
                precipitation_sum=2.5 + (i % 30) * 0.1 + np.random.normal(0, 0.5),
                surface_temperature_celsius_max=15.0 + (i % 365) * 0.05 + np.random.normal(0, 1),
                relative_humidity_percent_max=70.0 + (i % 30) * 0.5 + np.random.normal(0, 2),
                measure_timestamp=base_date + timedelta(days=i)
            )
            for i in range(150)
        ]
        
        builder = BuildModelsDaily(
            target="COT",
            turbidity_historic=turbidity_data,
            cot_historic=cot_data,
            water_temp_historic=water_temp_data,
            flow_historic_1=flow_data,
            weather_historic=weather_data,
            horizon=7
        )
        
        X, y = builder.extract_data()
        
        assert isinstance(X, pd.DataFrame)
        assert isinstance(y, pd.DataFrame)
        assert all(col.startswith('COT_t+') for col in y.columns)
    
    def test_extract_data_error_missing_data(self):
        """Test error when extracting data with missing historic data."""
        builder = BuildModelsDaily(
            target="TURB"
        )
        
        with pytest.raises(ModelBuildingError):
            builder.extract_data()
    
    def test_properties(self, builder):
        """Test class properties."""
        assert builder.target == "TURB"
        assert builder.final_features is None
        assert builder.final_models is None
        assert builder.quantile_models is None
    
    def test_setters(self, builder, sample_turbidity_data):
        """Test property setters."""
        new_data = sample_turbidity_data[:10]
        builder.turbidity_historic = new_data
        
        assert builder.turbidity_historic == new_data
    
    def test_setter_cot_historic(self, builder, sample_cot_data):
        """Test COT historic setter."""
        new_data = sample_cot_data[:10]
        builder.cot_historic = new_data
        
        assert builder.cot_historic == new_data
    
    def test_setter_water_temp_historic(self, builder, sample_water_temp_data):
        """Test water temp historic setter."""
        new_data = sample_water_temp_data[:10]
        builder.water_temp_historic = new_data
        
        assert builder.water_temp_historic == new_data
    
    def test_setter_flow_historic_1(self, builder, sample_flow_data):
        """Test flow historic 1 setter."""
        new_data = sample_flow_data[:10]
        builder.flow_historic_1 = new_data
        
        assert builder.flow_historic_1 == new_data
    
    def test_setter_flow_historic_2(self, builder, sample_flow_data):
        """Test flow historic 2 setter."""
        new_data = sample_flow_data[:10]
        builder.flow_historic_2 = new_data
        
        assert builder.flow_historic_2 == new_data
    
    def test_setter_weather_historic(self, builder, sample_weather_data):
        """Test weather historic setter."""
        new_data = sample_weather_data[:10]
        builder.weather_historic = new_data
        
        assert builder.weather_historic == new_data
    
    def test_optimize_hyperparameters_success(self, builder_with_more_data, mocker):
        """Test successful hyperparameter optimization."""
        X, y = builder_with_more_data.extract_data()
        
        # Mock search_optuna to return fixed params
        mock_params = {
            'n_estimators': 100,
            'learning_rate': 0.01,
            'num_leaves': 50,
            'max_depth': 5,
            'min_child_samples': 50,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 1.0,
            'reg_lambda': 1.0,
        }
        
        mocker.patch(
            'turb_cot_forecast.services.daily.build_models_daily.search_optuna',
            return_value=mock_params
        )
        
        result = builder_with_more_data.optimize_hyperparameters(X, y, n_splits=2)
        
        assert result == mock_params
        assert builder_with_more_data.best_params == mock_params
    
    def test_optimize_hyperparameters_error(self, builder_with_more_data, mocker):
        """Test error during hyperparameter optimization."""
        X, y = builder_with_more_data.extract_data()
        
        mocker.patch(
            'turb_cot_forecast.services.daily.build_models_daily.search_optuna',
            side_effect=RuntimeError("Optimization failed")
        )
        
        with pytest.raises(ModelBuildingError):
            builder_with_more_data.optimize_hyperparameters(X, y, n_splits=2)
    
    def test_select_features_success(self, builder_with_more_data, mocker):
        """Test successful feature selection."""
        X, y = builder_with_more_data.extract_data()
        
        # Set best params first
        builder_with_more_data._best_params = {
            'n_estimators': 100,
            'learning_rate': 0.01,
            'num_leaves': 50,
            'max_depth': 5,
            'min_child_samples': 50,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 1.0,
            'reg_lambda': 1.0,
        }
        
        # Mock selection_features
        mock_features = {
            'TURB_t+1': ['feature_1', 'feature_2'],
            'TURB_t+2': ['feature_1', 'feature_2'],
            'TURB_t+3': ['feature_1', 'feature_2'],
            'TURB_t+4': ['feature_1', 'feature_2'],
            'TURB_t+5': ['feature_1', 'feature_2'],
            'TURB_t+6': ['feature_1', 'feature_2'],
            'TURB_t+7': ['feature_1', 'feature_2'],
        }
        
        mocker.patch(
            'turb_cot_forecast.services.daily.build_models_daily.selection_features',
            return_value=mock_features
        )
        
        result = builder_with_more_data.select_features(X, y, n_splits=2)
        
        assert result == mock_features
        assert builder_with_more_data.final_features == mock_features
    
    def test_select_features_error_no_best_params(self, builder_with_more_data):
        """Test error when selecting features without best params."""
        X, y = builder_with_more_data.extract_data()
        
        with pytest.raises(ModelBuildingError):
            builder_with_more_data.select_features(X, y, n_splits=2)
    
    def test_train_models_success(self, builder_with_more_data, mocker):
        """Test successful model training."""
        X, y = builder_with_more_data.extract_data()
        
        # Set best params and final features
        builder_with_more_data._best_params = {
            'n_estimators': 100,
            'learning_rate': 0.01,
            'num_leaves': 50,
            'max_depth': 5,
            'min_child_samples': 50,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 1.0,
            'reg_lambda': 1.0,
        }
        
        builder_with_more_data._final_features = {
            'TURB_t+1': list(X.columns[:5]),
            'TURB_t+2': list(X.columns[:5]),
            'TURB_t+3': list(X.columns[:5]),
            'TURB_t+4': list(X.columns[:5]),
            'TURB_t+5': list(X.columns[:5]),
            'TURB_t+6': list(X.columns[:5]),
            'TURB_t+7': list(X.columns[:5]),
        }
        
        # Mock train_models_multi_horizon
        mock_models = {
            1: MagicMock(),
            2: MagicMock(),
            3: MagicMock(),
            4: MagicMock(),
            5: MagicMock(),
            6: MagicMock(),
            7: MagicMock(),
        }
        
        mocker.patch(
            'turb_cot_forecast.services.daily.build_models_daily.train_models_multi_horizon',
            return_value=mock_models
        )
        
        result = builder_with_more_data.train_models(X, y)
        
        assert result == mock_models
        assert builder_with_more_data.final_models == mock_models
    
    def test_train_models_error_not_ready(self, builder_with_more_data):
        """Test error when training models without preparation."""
        X, y = builder_with_more_data.extract_data()
        
        with pytest.raises(ModelBuildingError):
            builder_with_more_data.train_models(X, y)
    
    def test_train_quantile_models_success(self, builder_with_more_data):
        """Test successful quantile model training."""
        X, y = builder_with_more_data.extract_data()
        
        # Set best params and final features
        builder_with_more_data._best_params = {
            'n_estimators': 20,
            'learning_rate': 0.1,
            'num_leaves': 15,
            'max_depth': 3,
            'min_child_samples': 5,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            'reg_alpha': 1.0,
            'reg_lambda': 1.0,
        }
        
        builder_with_more_data._final_features = {
            'TURB_t+1': list(X.columns[:10]),
            'TURB_t+2': list(X.columns[:10]),
            'TURB_t+3': list(X.columns[:10]),
            'TURB_t+4': list(X.columns[:10]),
            'TURB_t+5': list(X.columns[:10]),
            'TURB_t+6': list(X.columns[:10]),
            'TURB_t+7': list(X.columns[:10]),
        }
        
        result = builder_with_more_data.train_quantile_models(X, y)
        
        assert isinstance(result, dict)
        assert all(h in result for h in range(1, 8))
        assert all(isinstance(result[h], dict) for h in range(1, 8))
        assert all('median' in result[h] for h in range(1, 8))
        assert all('lower_95' in result[h] for h in range(1, 8))
        assert all('upper_95' in result[h] for h in range(1, 8))
    
    def test_train_quantile_models_error_not_ready(self, builder_with_more_data):
        """Test error when training quantile models without preparation."""
        X, y = builder_with_more_data.extract_data()
        
        with pytest.raises(ModelBuildingError):
            builder_with_more_data.train_quantile_models(X, y)


class TestBuildModelsWaterTempDaily:
    """Test BuildModelsWaterTempDaily class."""

    def test_journalier_build_json(self):
        t0 = datetime(2025, 1, 1)
        # 60 days of varying water temperature
        water = [
            WaterTemp(
                measure_timestamp=t0 + timedelta(days=i),
                value=float(10.0 + 0.1 * i + 0.3 * np.sin(i)),
            )
            for i in range(60)
        ]
        # for each day, forecasts emitted at 13:00 for the next 8 days
        forecasts = []
        for i in range(60):
            emission = t0 + timedelta(days=i, hours=13)
            for target_offset in range(1, 9):
                target_date = t0 + timedelta(days=i + target_offset)
                forecasts.append(
                    Weather(
                        precipitation_sum=0.0,
                        surface_temperature_celsius_max=15.0,
                        measure_timestamp=target_date,
                        surface_temperature_celsius_mean=float(12.0 + 0.2 * np.cos(i)),
                        production_timestamp=emission,
                    )
                )

        builder = BuildModelsWaterTempDaily(
            water_temp_historic=water,
            weather_forecast_historic=forecasts,
            horizon=7,
        )
        res = builder.build_pipeline()

        assert len(res["models"]) == 7
        assert len(res["quantile_models"]) == 7
        # check presence of StandardScaler parameters for interpretability
        for m in res["models"]:
            assert "scaler_mean" in m
            assert "scaler_scale" in m
            assert len(m["scaler_mean"]) == len(builder.FEATURES)
            assert len(m["scaler_scale"]) == len(builder.FEATURES)
            assert "coef" in m
            assert "intercept" in m

        # check JSON serialization
        json_str = json.dumps(res)
        assert isinstance(json_str, str)
        loaded = json.loads(json_str)
        assert len(loaded["models"]) == 7
        assert "scaler_mean" in loaded["models"][0]
        assert "scaler_scale" in loaded["models"][0]

    def test_journalier_save_and_load_json(self, tmp_path):
        t0 = datetime(2025, 1, 1)
        water = [
            WaterTemp(
                measure_timestamp=t0 + timedelta(days=i),
                value=float(10.0 + 0.1 * i + 0.3 * np.sin(i)),
            )
            for i in range(60)
        ]
        forecasts = []
        for i in range(60):
            emission = t0 + timedelta(days=i, hours=13)
            for target_offset in range(1, 9):
                target_date = t0 + timedelta(days=i + target_offset)
                forecasts.append(
                    Weather(
                        precipitation_sum=0.0,
                        surface_temperature_celsius_max=15.0,
                        measure_timestamp=target_date,
                        surface_temperature_celsius_mean=float(12.0 + 0.2 * np.cos(i)),
                        production_timestamp=emission,
                    )
                )

        builder = BuildModelsWaterTempDaily(
            water_temp_historic=water,
            weather_forecast_historic=forecasts,
            horizon=7,
        )
        model_file = tmp_path / "sub" / "model_daily.json"
        res = builder.build_pipeline(output_path=model_file)
        assert model_file.exists()

        loaded = BuildModelsWaterTempDaily.load_from_json(model_file)
        assert loaded["params"]["horizon"] == 7
        assert len(loaded["models"]) == 7
        assert "scaler_mean" in loaded["models"][0]
        assert "scaler_scale" in loaded["models"][0]
        assert "metrics" in loaded
        assert loaded["metrics"]["cv_n_splits"] == 4
        assert len(loaded["metrics"]["mae"]) == 7
        assert builder.metrics is not None

    def test_evaluate_cv_direct(self):
        t0 = datetime(2025, 1, 1)
        water = [
            WaterTemp(
                measure_timestamp=t0 + timedelta(days=i),
                value=float(10.0 + 0.1 * i + 0.3 * np.sin(i)),
            )
            for i in range(60)
        ]
        forecasts = []
        for i in range(60):
            emission = t0 + timedelta(days=i, hours=13)
            for target_offset in range(1, 9):
                target_date = t0 + timedelta(days=i + target_offset)
                forecasts.append(
                    Weather(
                        precipitation_sum=0.0,
                        surface_temperature_celsius_max=15.0,
                        measure_timestamp=target_date,
                        surface_temperature_celsius_mean=float(12.0 + 0.2 * np.cos(i)),
                        production_timestamp=emission,
                    )
                )

        builder = BuildModelsWaterTempDaily(
            water_temp_historic=water,
            weather_forecast_historic=forecasts,
            horizon=7,
        )
        builder.extract_data()
        metrics, errors = builder.evaluate_cv(builder._clean_series, builder._bulletins, n_splits=3)
        assert metrics["cv_n_splits"] == 3
        assert len(metrics["horizons"]) == 7
        assert len(metrics["mae"]) == 7
        assert len(metrics["rmse"]) == 7
        assert "mean_mae" in metrics

    def test_journalier_hourly_input(self):
        t0 = datetime(2025, 1, 1)
        # 60 days * 24 hours of hourly data
        water_h = [
            WaterTemp(
                measure_timestamp=t0 + timedelta(hours=i),
                value=float(10.0 + 0.005 * i + 0.5 * np.sin(i / 12)),
            )
            for i in range(60 * 24)
        ]
        forecasts = []
        for i in range(60):
            emission = t0 + timedelta(days=i, hours=13)
            for target_offset in range(1, 9):
                target_date = t0 + timedelta(days=i + target_offset)
                forecasts.append(
                    Weather(
                        precipitation_sum=0.0,
                        surface_temperature_celsius_max=15.0,
                        measure_timestamp=target_date,
                        surface_temperature_celsius_mean=float(12.0 + 0.2 * np.cos(i)),
                        production_timestamp=emission,
                    )
                )

        builder = BuildModelsWaterTempDaily(
            water_temp_historic=water_h,
            weather_forecast_historic=forecasts,
            horizon=7,
        )
        res = builder.build_pipeline()
        assert len(res["models"]) == 7
        assert res["params"]["features"] == ["air_prevu", "eau_t0_moins_1", "eau_t0_moins_2", "mois_sin", "mois_cos"]
        for m in res["models"]:
            assert len(m["scaler_mean"]) == 5
            assert len(m["coef"]) == 5

