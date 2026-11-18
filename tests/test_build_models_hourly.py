import pytest
import pandas as pd
import numpy as np
import dataclasses
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock
from turb_cot_forecast_tmpe.services.hourly.build_models_hourly import (
    BuildModelsHourly,
    BuildModelsWaterTempHourly,
    ModelBuildingError,
)
from turb_cot_forecast_tmpe.schemas.data_water_temp import WaterTemp
from turb_cot_forecast_tmpe.utils.utils import HOURLY_CLEANING


class TestBuildModelsHourly:
    """Test BuildModelsHourly class."""
    
    @pytest.fixture
    def builder(
        self,
        sample_turbidity_data_hourly,
        sample_cot_data_hourly,
        sample_flow_data_hourly,
        sample_weather_data_hourly
    ):
        """Create a BuildModelsHourly instance."""
        return BuildModelsHourly(
            target="TURB",
            turbidity_historic=sample_turbidity_data_hourly,
            cot_historic=sample_cot_data_hourly,
            flow_historic_1=sample_flow_data_hourly,
            weather_historic=sample_weather_data_hourly,
            horizon=24
        )
    
    def test_initialization(self, builder):
        """Test BuildModelsHourly initialization."""
        assert builder.target == "TURB"
        assert builder._horizon == 24
    
    def test_validate_historic_data_success(self, builder):
        """Test successful data validation."""
        builder._historic_data()  # Should not raise
    
    def test_validate_historic_data_missing_data(
        self,
        sample_cot_data_hourly,
        sample_flow_data_hourly,
        sample_weather_data_hourly
    ):
        """Test validation with missing data."""
        builder = BuildModelsHourly(
            target="TURB",
            turbidity_historic=[],
            cot_historic=sample_cot_data_hourly,
            flow_historic_1=sample_flow_data_hourly,
            weather_historic=sample_weather_data_hourly
        )
        
        with pytest.raises(ValueError):
            builder._historic_data()
    
    def test_convert_objects_to_dataframes(self, builder):
        """Test converting data objects to DataFrames."""
        turb_df, cot_df, flow_df_1, weather_df, flow_df_2 = \
            builder._convert_objects_to_dataframes()
        
        assert isinstance(turb_df, pd.DataFrame)
        assert isinstance(cot_df, pd.DataFrame)
        assert isinstance(weather_df, pd.DataFrame)
    
    def test_properties(self, builder):
        """Test class properties."""
        assert builder.target == "TURB"
        assert builder.final_features is None
        assert builder.final_models is None


class TestBuildModelsWaterTempHourly:
    """Test BuildModelsWaterTempHourly class."""

    def test_horaire_monde_constant(self):
        # 3 days of constant 12.0 degrees every hour
        t0 = datetime(2025, 1, 1, 0, 0)
        objets = [
            WaterTemp(measure_timestamp=t0 + timedelta(hours=i), value=12.0)
            for i in range(72)
        ]
        # disable flatline check
        cleaning = dataclasses.replace(HOURLY_CLEANING, flatline_min_run=10**6)
        builder = BuildModelsWaterTempHourly(objets, cleaning=cleaning)
        res = builder.build_pipeline()
        # profile and bounds are zero
        assert res["models"]["diurnal_profile"] == [[0.0] * 12 for _ in range(24)]
        assert res["quantile_models"] == [[0.0, 0.0] for _ in range(24)]

    def test_horaire_save_and_load_json(self, tmp_path):
        t0 = datetime(2025, 1, 1, 0, 0)
        objets = [
            WaterTemp(measure_timestamp=t0 + timedelta(hours=i), value=12.0)
            for i in range(72)
        ]
        cleaning = dataclasses.replace(HOURLY_CLEANING, flatline_min_run=10**6)
        builder = BuildModelsWaterTempHourly(objets, cleaning=cleaning)
        model_file = tmp_path / "model_hourly.json"
        res = builder.build_pipeline(output_path=model_file)

        assert model_file.exists()
        loaded = BuildModelsWaterTempHourly.load_from_json(model_file)
        assert loaded["params"]["horizon"] == 24
        assert "diurnal_profile" in loaded["models"]
        assert len(loaded["quantile_models"]) == 24
        assert "metrics" in loaded
        assert loaded["metrics"]["cv_n_splits"] == 4
        assert len(loaded["metrics"]["mae"]) == 24
        assert builder.metrics is not None

    def test_evaluate_cv_direct(self):
        t0 = datetime(2025, 1, 1, 0, 0)
        objets = [
            WaterTemp(measure_timestamp=t0 + timedelta(hours=i), value=12.0 + 0.5 * np.sin(i * np.pi / 12))
            for i in range(72)
        ]
        cleaning = dataclasses.replace(HOURLY_CLEANING, flatline_min_run=10**6)
        builder = BuildModelsWaterTempHourly(objets, cleaning=cleaning, horizon=24)
        series = builder.extract_data()
        metrics, errors = builder.evaluate_cv(series, n_splits=3)
        assert metrics["cv_n_splits"] == 3
        assert len(metrics["horizons"]) == 24
        assert len(metrics["mae"]) == 24
        assert len(metrics["rmse"]) == 24
        assert "mean_mae" in metrics

