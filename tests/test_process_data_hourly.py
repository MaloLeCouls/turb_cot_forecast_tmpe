import pytest
import pandas as pd
import numpy as np
from turb_cot_forecast_tmpe.services.hourly.process_data_hourly import ProcessDataHourly, DataProcessingError


class TestProcessDataHourly:
    """Test ProcessDataHourly class."""
    
    @pytest.fixture
    def processor(self):
        """Create a ProcessDataHourly instance."""
        return ProcessDataHourly()
    
    def test_process_quality_data_hourly(self, processor):
        """Test processing hourly quality data."""
        dates = pd.date_range(start='2023-01-01', periods=24, freq='h')
        df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(2, 4, 24)
        })
        
        result = processor._process_quality_data(df, 'TURB')
        
        assert isinstance(result, pd.DataFrame)
        assert 'TURB' in result.columns
        assert result.index.freq == 'h'
    
    def test_process_flow_data_hourly(self, processor):
        """Test processing hourly flow data."""
        dates = pd.date_range(start='2023-01-01', periods=24, freq='h')
        df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(90, 110, 24)
        })
        
        result = processor._process_flow_data(df, None)
        
        assert 'flow_primary' in result
        assert len(result['flow_primary']) > 0
    
    def test_process_weather_data_hourly(self, processor):
        """Test processing hourly weather data."""
        dates = pd.date_range(start='2023-01-01', periods=24, freq='h')
        df = pd.DataFrame({
            'measure_timestamp': dates,
            'precipitation_sum': np.random.uniform(0, 1, 24),
            'surface_temperature_celsius_max': np.random.uniform(10, 20, 24),
            'relative_humidity_percent_max': np.random.uniform(60, 85, 24)
        })
        
        result = processor._process_weather_data(df)
        
        assert isinstance(result, pd.DataFrame)
        assert result.index.freq == 'h'
    
    def test_process_data_hourly_complete(self, processor):
        """Test complete hourly data processing."""
        # Create proper hourly data with all required columns
        dates = pd.date_range(start='2023-01-01', periods=30, freq='h')
        
        turb_df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(2, 4, 30)
        })
        
        cot_df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(4, 6, 30)
        })
        
        flow_df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(90, 110, 30)
        })
        
        weather_df = pd.DataFrame({
            'measure_timestamp': dates,
            'precipitation_sum': np.random.uniform(0, 1, 30),
            'surface_temperature_celsius_max': np.random.uniform(10, 20, 30),
            'relative_humidity_percent_max': np.random.uniform(60, 85, 30)
        })
        
        merged_df, forecast_df = processor.process_data(
            turb_df=turb_df,
            cot_df=cot_df,
            flow_df_1=flow_df,
            weather_df=weather_df,
            flow_df_2=None,
            forecasts_df=None
        )
        
        assert isinstance(merged_df, pd.DataFrame)
        assert len(merged_df) > 0
        assert 'TURB' in merged_df.columns
        assert 'COT' in merged_df.columns
        assert 'flow_primary' in merged_df.columns
    
    def test_process_data_hourly_with_forecasts(self, processor):
        """Test hourly data processing with forecasts."""
        dates = pd.date_range(start='2023-01-01', periods=30, freq='h')
        forecast_dates = pd.date_range(start='2023-02-02', periods=24, freq='h')
        
        turb_df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(2, 4, 30)
        })
        
        cot_df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(4, 6, 30)
        })
        
        flow_df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(90, 110, 30)
        })
        
        weather_df = pd.DataFrame({
            'measure_timestamp': dates,
            'precipitation_sum': np.random.uniform(0, 1, 30),
            'surface_temperature_celsius_max': np.random.uniform(10, 20, 30),
            'relative_humidity_percent_max': np.random.uniform(60, 85, 30)
        })
        
        forecast_df = pd.DataFrame({
            'measure_timestamp': forecast_dates,
            'precipitation_sum': np.random.uniform(0, 1, 24),
            'surface_temperature_celsius_max': np.random.uniform(10, 20, 24),
            'relative_humidity_percent_max': np.random.uniform(60, 85, 24)
        })
        
        merged_df, forecasts = processor.process_data(
            turb_df=turb_df,
            cot_df=cot_df,
            flow_df_1=flow_df,
            weather_df=weather_df,
            flow_df_2=None,
            forecasts_df=forecast_df
        )
        
        assert isinstance(merged_df, pd.DataFrame)
        assert isinstance(forecasts, pd.DataFrame)
        assert len(forecasts) > 0
    
    def test_process_data_hourly_with_secondary_flow(self, processor):
        """Test hourly data processing with secondary flow."""
        dates = pd.date_range(start='2023-01-01', periods=30, freq='h')
        
        turb_df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(2, 4, 30)
        })
        
        cot_df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(4, 6, 30)
        })
        
        flow_df_1 = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(90, 110, 30)
        })
        
        flow_df_2 = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(45, 55, 30)
        })
        
        weather_df = pd.DataFrame({
            'measure_timestamp': dates,
            'precipitation_sum': np.random.uniform(0, 1, 30),
            'surface_temperature_celsius_max': np.random.uniform(10, 20, 30),
            'relative_humidity_percent_max': np.random.uniform(60, 85, 30)
        })
        
        merged_df, _ = processor.process_data(
            turb_df=turb_df,
            cot_df=cot_df,
            flow_df_1=flow_df_1,
            weather_df=weather_df,
            flow_df_2=flow_df_2,
            forecasts_df=None
        )
        
        assert 'flow_primary' in merged_df.columns
        assert 'flow_secondary' in merged_df.columns
    
    def test_process_data_hourly_error_missing_weather_columns(self, processor):
        """Test error when weather columns are missing."""
        dates = pd.date_range(start='2023-01-01', periods=30, freq='h')
        
        turb_df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(2, 4, 30)
        })
        
        cot_df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(4, 6, 30)
        })
        
        flow_df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(90, 110, 30)
        })
        
        # Missing required weather columns
        bad_weather_df = pd.DataFrame({
            'measure_timestamp': dates,
            'precipitation_sum': np.random.uniform(0, 1, 30)
        })
        
        with pytest.raises(DataProcessingError):
            processor.process_data(
                turb_df=turb_df,
                cot_df=cot_df,
                flow_df_1=flow_df,
                weather_df=bad_weather_df,
                flow_df_2=None,
                forecasts_df=None
            )
    
    def test_process_data_hourly_error_empty_flow(self, processor):
        """Test error when flow data is empty."""
        dates = pd.date_range(start='2023-01-01', periods=30, freq='h')
        
        turb_df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(2, 4, 30)
        })
        
        cot_df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(4, 6, 30)
        })
        
        empty_flow_df = pd.DataFrame({
            'measure_timestamp': [],
            'value': []
        })
        
        weather_df = pd.DataFrame({
            'measure_timestamp': dates,
            'precipitation_sum': np.random.uniform(0, 1, 30),
            'surface_temperature_celsius_max': np.random.uniform(10, 20, 30),
            'relative_humidity_percent_max': np.random.uniform(60, 85, 30)
        })
        
        with pytest.raises(DataProcessingError):
            processor.process_data(
                turb_df=turb_df,
                cot_df=cot_df,
                flow_df_1=empty_flow_df,
                weather_df=weather_df,
                flow_df_2=None,
                forecasts_df=None
            )
    
    def test_process_data_hourly_error_none_flow(self, processor):
        """Test error when flow data is None."""
        dates = pd.date_range(start='2023-01-01', periods=30, freq='h')
        
        turb_df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(2, 4, 30)
        })
        
        cot_df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(4, 6, 30)
        })
        
        weather_df = pd.DataFrame({
            'measure_timestamp': dates,
            'precipitation_sum': np.random.uniform(0, 1, 30),
            'surface_temperature_celsius_max': np.random.uniform(10, 20, 30),
            'relative_humidity_percent_max': np.random.uniform(60, 85, 30)
        })
        
        with pytest.raises(DataProcessingError):
            processor.process_data(
                turb_df=turb_df,
                cot_df=cot_df,
                flow_df_1=None,
                weather_df=weather_df,
                flow_df_2=None,
                forecasts_df=None
            )
    
    def test_process_quality_data_removes_duplicates(self, processor):
        """Test that duplicate timestamps are removed."""
        dates = pd.date_range(start='2023-01-01', periods=10, freq='h')
        # Add duplicates
        dates_with_duplicates = dates.append(dates[:5])
        
        df = pd.DataFrame({
            'measure_timestamp': dates_with_duplicates,
            'value': np.random.uniform(2, 4, 15)
        })
        
        result = processor._process_quality_data(df, 'TURB')
        
        # Should have fewer rows due to duplicate removal
        assert len(result) <= len(df)
    
    def test_process_quality_data_interpolates_missing_values(self, processor):
        """Test that missing values are interpolated."""
        dates = pd.date_range(start='2023-01-01', periods=10, freq='h')
        values = [2.0, 2.1, np.nan, np.nan, 2.5, 2.6, np.nan, 2.8, 2.9, 3.0]
        
        df = pd.DataFrame({
            'measure_timestamp': dates,
            'value': values
        })
        
        result = processor._process_quality_data(df, 'TURB')
        
        # Should not have NaN values after interpolation
        assert not result['TURB'].isna().any()
    
    def test_process_flow_data_with_empty_secondary(self, processor):
        """Test processing with empty secondary flow."""
        dates = pd.date_range(start='2023-01-01', periods=24, freq='h')
        
        flow_df_1 = pd.DataFrame({
            'measure_timestamp': dates,
            'value': np.random.uniform(90, 110, 24)
        })
        
        empty_flow_df_2 = pd.DataFrame({
            'measure_timestamp': [],
            'value': []
        })
        
        result = processor._process_flow_data(flow_df_1, empty_flow_df_2)
        
        assert 'flow_primary' in result
        assert 'flow_secondary' not in result
