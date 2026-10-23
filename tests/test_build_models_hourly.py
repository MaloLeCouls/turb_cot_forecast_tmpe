import pytest
import pandas as pd
import numpy as np
from unittest.mock import Mock, patch, MagicMock
from turb_cot_forecast.services.hourly.build_models_hourly import BuildModelsHourly, ModelBuildingError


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
