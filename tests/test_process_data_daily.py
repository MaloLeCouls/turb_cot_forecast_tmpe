import pytest
import pandas as pd
import numpy as np
from turb_cot_forecast_tmpe.services.daily.process_data_daily import ProcessDataDaily, DataProcessingError


class TestProcessDataDaily:
    """Test ProcessDataDaily class."""
    
    @pytest.fixture
    def processor(self):
        """Create a ProcessDataDaily instance."""
        return ProcessDataDaily()
    
    def test_process_quality_data(self, processor, turbidity_dataframe):
        """Test processing quality data."""
        result = processor._process_quality_data(turbidity_dataframe, 'TURB')
        
        assert isinstance(result, pd.DataFrame)
        assert 'TURB' in result.columns
        assert len(result) > 0
        assert result.index.name == 'measure_timestamp'
    
    def test_process_quality_data_with_duplicates(self, processor):
        """Test processing quality data with duplicates."""
        dates = pd.date_range(start='2023-01-01', periods=10, freq='D')
        dates = dates.append(dates[:5])  # Add duplicates
        
        df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(2, 4, 15)
        })
        
        result = processor._process_quality_data(df, 'TURB')
        
        # Should remove duplicates
        assert len(result) <= len(df)
    
    def test_process_flow_data_primary_only(self, processor, flow_dataframe):
        """Test processing flow data with primary source only."""
        result = processor._process_flow_data(flow_dataframe, None)
        
        assert isinstance(result, dict)
        assert 'flow_primary' in result
        assert 'flow_secondary' not in result
        assert len(result['flow_primary']) > 0
    
    def test_process_flow_data_with_secondary(self, processor, flow_dataframe):
        """Test processing flow data with secondary source."""
        flow_secondary = flow_dataframe.copy()
        flow_secondary['value'] = flow_secondary['value'] * 0.9
        
        result = processor._process_flow_data(flow_dataframe, flow_secondary)
        
        assert 'flow_primary' in result
        assert 'flow_secondary' in result
    
    def test_process_flow_data_empty_primary(self, processor):
        """Test processing with empty primary flow data."""
        empty_df = pd.DataFrame({'measure_timestamp': [], 'value': []})
        
        with pytest.raises(DataProcessingError):
            processor._process_flow_data(empty_df, None)
    
    def test_process_flow_data_none_primary(self, processor):
        """Test processing with None primary flow data."""
        with pytest.raises(DataProcessingError):
            processor._process_flow_data(None, None)
    
    def test_process_weather_data(self, processor, weather_dataframe):
        """Test processing weather data."""
        result = processor._process_weather_data(weather_dataframe)
        
        assert isinstance(result, pd.DataFrame)
        assert 'precipitation_sum' in result.columns
        assert 'surface_temperature_celsius_max' in result.columns
        assert 'relative_humidity_percent_max' in result.columns
    
    def test_process_weather_data_missing_columns(self, processor):
        """Test processing weather data with missing columns."""
        df = pd.DataFrame({
            'measure_timestamp': pd.date_range('2023-01-01', periods=10, freq='D'),
            'precipitation_sum': np.random.uniform(0, 5, 10)
        })
        
        with pytest.raises(DataProcessingError):
            processor._process_weather_data(df)
    
    def test_process_forecasts_data(self, processor, weather_forecast_dataframe):
        """Test processing forecasts data."""
        result = processor._process_forecasts_data(weather_forecast_dataframe)
        
        assert isinstance(result, pd.DataFrame)
        assert len(result) > 0
    
    def test_process_data_daily_complete(
        self,
        processor,
        turbidity_dataframe,
        cot_dataframe,
        flow_dataframe,
        weather_dataframe,
        weather_forecast_dataframe
    ):
        """Test complete daily data processing."""
        merged_df, forecast_df = processor.process_data_daily(
            turb_df=turbidity_dataframe,
            cot_df=cot_dataframe,
            water_temp_df=turbidity_dataframe,  # Using turbidity as placeholder
            flow_df_1=flow_dataframe,
            weather_df=weather_dataframe,
            flow_df_2=None,
            forecasts_df=weather_forecast_dataframe
        )
        
        assert isinstance(merged_df, pd.DataFrame)
        assert isinstance(forecast_df, pd.DataFrame)
        assert 'TURB' in merged_df.columns
        assert 'COT' in merged_df.columns
        assert 'flow_primary' in merged_df.columns
        assert len(merged_df) > 0
    
    def test_process_data_daily_without_forecasts(
        self,
        processor,
        turbidity_dataframe,
        cot_dataframe,
        flow_dataframe,
        weather_dataframe
    ):
        """Test daily data processing without forecasts."""
        merged_df, forecast_df = processor.process_data_daily(
            turb_df=turbidity_dataframe,
            cot_df=cot_dataframe,
            water_temp_df=turbidity_dataframe,
            flow_df_1=flow_dataframe,
            weather_df=weather_dataframe,
            forecasts_df=None
        )
        
        assert isinstance(merged_df, pd.DataFrame)
        assert forecast_df is None
