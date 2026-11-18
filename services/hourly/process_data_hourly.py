import pandas as pd
from typing import Tuple, Optional
from turb_cot_forecast_tmpe.utils.utils import remove_sudden_spikes

class DataProcessingError(Exception):
    """Custom exception for data processing errors."""
    pass

class ProcessDataHourly:
    """Class for processing and merging turbidity, COT, water temperature, flow and weather data."""

    def process_data(self, 
                    turb_df: pd.DataFrame, 
                    cot_df: pd.DataFrame,
                    flow_df_1: pd.DataFrame,
                    weather_df: pd.DataFrame,
                    flow_df_2: Optional[pd.DataFrame] = None,
                    forecasts_df: Optional[pd.DataFrame] = None) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
        """
        Process and merge all data sources.
        
        Args:
            turb_df: Turbidity data
            cot_df: COT data
            water_temp_df: Water temperature data
            flow_df_1: Primary flow data (required)
            weather_df: Weather data
            flow_df_2: Secondary flow data (optional)
            forecasts_df: Weather forecasts (optional)
            
        Returns:
            Tuple of (merged_df, forecasts_df or None)
        """
        try:
            # Log flow data sources
            print("[ProcessDataHourly] Processing data sources:")
            
            # Process turbidity data
            turb_df = self._process_quality_data(turb_df, 'TURB')
            
            # Process COT data
            cot_df = self._process_quality_data(cot_df, 'COT')
            
            # Process flow data (primary and optional secondary)
            flow_dfs = self._process_flow_data(flow_df_1, flow_df_2)
            
            # Process weather data
            weather_df = self._process_weather_data(weather_df)
            
            # Merge all dataframes
            merged_df = weather_df.copy()
            
            # Merge all flow dataframes
            for flow_name, flow_data in flow_dfs.items():
                merged_df = merged_df.join(flow_data, how="left")
            
            merged_df = merged_df.join(turb_df, how="left")
            merged_df = merged_df.join(cot_df, how="left")
            merged_df = merged_df.sort_index()
            
            print(f"Data merged successfully: {len(merged_df)} records")
            
            # Process forecasts if provided
            if forecasts_df is not None:
                forecasts_df = self._process_forecasts_data(forecasts_df)
                print(f"Weather forecasts processed: {len(forecasts_df)} records")
                return merged_df, forecasts_df
            
            return merged_df, None

        except pd.errors.MergeError as e:
            raise DataProcessingError(f"Error merging dataframes: {str(e)}")
        except pd.errors.EmptyDataError as e:
            raise DataProcessingError(f"Empty dataframe encountered: {str(e)}")
        except ValueError as e:
            raise DataProcessingError(f"Value error during data processing: {str(e)}")
        except KeyError as e:
            raise DataProcessingError(f"Missing required column: {str(e)}")
        except TypeError as e:
            raise DataProcessingError(f"Type error during data processing: {str(e)}")
        except Exception as e:
            raise DataProcessingError(f"Unexpected error during data processing: {str(e)}")

    def _process_quality_data(self, df: pd.DataFrame, column_name: str) -> pd.DataFrame:
        """Process water quality data (turbidity, COT, water temperature)."""
        df = df[['measure_timestamp', 'value']].copy()
        # df = df.where(pd.notna(df), None)
        df = df.set_index('measure_timestamp')
        df = df[~df.index.duplicated(keep='first')]
        df = df.sort_index(ascending=True)
        df = df.resample('h').asfreq()
        df['value'] = df['value'].interpolate(method='time')
        df = df.rename(columns={'value': column_name})
        df_cleaned = remove_sudden_spikes(column_name, df)
        return df_cleaned
    


    def _process_flow_data(self, 
                          flow_df_1: pd.DataFrame, 
                          flow_df_2: Optional[pd.DataFrame] = None) -> dict:
        """
        Process flow data (primary and optional secondary sources).
        
        Args:
            flow_df_1: Primary flow data (required)
            flow_df_2: Secondary flow data (optional)
            
        Returns:
            Dictionary with processed flow dataframes
        """
        flow_dfs = {}
        
        # Validate primary flow
        if flow_df_1 is None or not isinstance(flow_df_1, pd.DataFrame):
            raise DataProcessingError("flow_df_1 must be a DataFrame")
        
        if len(flow_df_1) == 0:
            raise DataProcessingError("flow_df_1 is empty")
        
        # Process primary flow
        df_1 = flow_df_1[['measure_timestamp', 'value']].copy()
        df_1 = df_1.set_index('measure_timestamp')
        df_1 = df_1[~df_1.index.duplicated(keep='first')]
        df_1 = df_1.sort_index(ascending=True)
        df_1 = df_1.resample('h').asfreq()
        df_1['value'] = df_1['value'].interpolate(method='time')
        df_1 = df_1.rename(columns={'value': 'flow_primary'})
        flow_dfs['flow_primary'] = df_1
        print("Primary flow processed")

        # Process secondary flow if provided
        if flow_df_2 is not None:
            if not isinstance(flow_df_2, pd.DataFrame):
                raise DataProcessingError("flow_df_2 must be a DataFrame or None")
            
            if len(flow_df_2) == 0:
                print("Warning: flow_df_2 is empty, skipping secondary flow")
            else:
                df_2 = flow_df_2[['measure_timestamp', 'value']].copy()
                df_2 = df_2.set_index('measure_timestamp')
                df_2 = df_2[~df_2.index.duplicated(keep='first')]
                df_2 = df_2.sort_index(ascending=True)
                df_2 = df_2.resample('h').asfreq()
                df_2['value'] = df_2['value'].interpolate(method='time')
                df_2 = df_2.rename(columns={'value': 'flow_secondary'})
                flow_dfs['flow_secondary'] = df_2
                print("Secondary flow processed")
        
        return flow_dfs

    def _process_weather_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process weather data."""
        df = df.set_index('measure_timestamp')
        df = df[~df.index.duplicated(keep='first')]
        df = df.sort_index(ascending=True)
        df = df.resample('h').asfreq()
        
        # Select required weather columns
        required_columns = [
            'precipitation_sum',
            'surface_temperature_celsius_max',
            # 'relative_humidity_percent_max'
        ]
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise DataProcessingError(f"Missing required weather columns: {missing_columns}")
        
        return df

    def _process_forecasts_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Process forecasts data."""
        df = df.set_index('measure_timestamp')
        df = df.sort_index(ascending=True)
        df = df.resample('h').asfreq()
        return df
