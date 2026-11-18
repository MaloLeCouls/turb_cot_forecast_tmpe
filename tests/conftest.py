import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from turb_cot_forecast_tmpe.schemas.data_turbidity import Turbidity
from turb_cot_forecast_tmpe.schemas.data_cot import COT
from turb_cot_forecast_tmpe.schemas.data_flow import Flow
from turb_cot_forecast_tmpe.schemas.data_weather import Weather
from turb_cot_forecast_tmpe.schemas.data_pred import Pred


@pytest.fixture
def base_date():
    """Base date for generating test data."""
    return datetime(2023, 1, 1)


@pytest.fixture
def sample_turbidity_data(base_date):
    """Generate sample turbidity data for 30 days."""
    return [
        Turbidity(
            measure_timestamp=base_date + timedelta(days=i),
            value=2.5 + i * 0.01 + np.random.normal(0, 0.1)
        )
        for i in range(30)
    ]


@pytest.fixture
def sample_cot_data(base_date):
    """Generate sample COT data for 30 days."""
    return [
        COT(
            measure_timestamp=base_date + timedelta(days=i),
            value=5.2 + i * 0.005 + np.random.normal(0, 0.05)
        )
        for i in range(30)
    ]


@pytest.fixture
def sample_water_temp_data(base_date):
    """Generate sample water temperature data for 30 days."""
    return [
        Turbidity(  # Using Turbidity as placeholder for WaterTemp
            measure_timestamp=base_date + timedelta(days=i),
            value=12.0 + (i % 365) * 0.05 + np.random.normal(0, 0.5)
        )
        for i in range(30)
    ]


@pytest.fixture
def sample_flow_data(base_date):
    """Generate sample flow data for 30 days."""
    return [
        Flow(
            measure_timestamp=base_date + timedelta(days=i),
            value=100.0 + i * 0.1 + np.random.normal(0, 5)
        )
        for i in range(30)
    ]


@pytest.fixture
def sample_weather_data(base_date):
    """Generate sample weather data for 30 days."""
    return [
        Weather(
            precipitation_sum=2.5 + (i % 30) * 0.1 + np.random.normal(0, 0.5),
            surface_temperature_celsius_max=15.0 + (i % 365) * 0.05 + np.random.normal(0, 1),
            relative_humidity_percent_max=70.0 + (i % 30) * 0.5 + np.random.normal(0, 2),
            measure_timestamp=base_date + timedelta(days=i)
        )
        for i in range(30)
    ]


@pytest.fixture
def sample_weather_forecast(base_date):
    """Generate sample weather forecast for 7 days."""
    return [
        Weather(
            precipitation_sum=1.5 + i * 0.1,
            surface_temperature_celsius_max=16.0 + i * 0.2,
            relative_humidity_percent_max=75.0 + i * 0.5,
            measure_timestamp=base_date + timedelta(days=31) + timedelta(days=i)
        )
        for i in range(7)
    ]


@pytest.fixture
def sample_weather_forecast_hourly(base_date):
    """Generate sample weather forecast for 24 hours."""
    return [
        Weather(
            precipitation_sum=0.5 + (i % 24) * 0.02,
            surface_temperature_celsius_max=15.0 + (i % 24) * 0.5,
            relative_humidity_percent_max=70.0 + (i % 24) * 1.0,
            measure_timestamp=base_date + timedelta(days=31) + timedelta(hours=i)
        )
        for i in range(24)
    ]


@pytest.fixture
def sample_turbidity_data_hourly(base_date):
    """Generate sample turbidity data for 30 days (hourly)."""
    return [
        Turbidity(
            measure_timestamp=base_date + timedelta(hours=i),
            value=2.5 + (i % 24) * 0.05 + np.random.normal(0, 0.1)
        )
        for i in range(720)  # 30 days * 24 hours
    ]


@pytest.fixture
def sample_cot_data_hourly(base_date):
    """Generate sample COT data for 30 days (hourly)."""
    return [
        COT(
            measure_timestamp=base_date + timedelta(hours=i),
            value=5.2 + (i % 24) * 0.02 + np.random.normal(0, 0.05)
        )
        for i in range(720)
    ]


@pytest.fixture
def sample_flow_data_hourly(base_date):
    """Generate sample flow data for 30 days (hourly)."""
    return [
        Flow(
            measure_timestamp=base_date + timedelta(hours=i),
            value=100.0 + (i % 24) * 0.5 + np.random.normal(0, 2)
        )
        for i in range(720)
    ]


@pytest.fixture
def sample_weather_data_hourly(base_date):
    """Generate sample weather data for 30 days (hourly)."""
    return [
        Weather(
            precipitation_sum=0.1 + (i % 24) * 0.01 + np.random.normal(0, 0.05),
            surface_temperature_celsius_max=15.0 + (i % 24) * 0.2 + np.random.normal(0, 0.5),
            relative_humidity_percent_max=70.0 + (i % 24) * 0.5 + np.random.normal(0, 1),
            measure_timestamp=base_date + timedelta(hours=i)
        )
        for i in range(720)
    ]


@pytest.fixture
def turbidity_dataframe(base_date):
    """Generate turbidity DataFrame."""
    dates = pd.date_range(start=base_date, periods=30, freq='D')
    return pd.DataFrame({
        'measure_timestamp': dates,
        'value': np.random.uniform(2, 4, 30)
    })


@pytest.fixture
def cot_dataframe(base_date):
    """Generate COT DataFrame."""
    dates = pd.date_range(start=base_date, periods=30, freq='D')
    return pd.DataFrame({
        'measure_timestamp': dates,
        'value': np.random.uniform(4, 6, 30)
    })


@pytest.fixture
def flow_dataframe(base_date):
    """Generate flow DataFrame."""
    dates = pd.date_range(start=base_date, periods=30, freq='D')
    return pd.DataFrame({
        'measure_timestamp': dates,
        'value': np.random.uniform(90, 110, 30)
    })


@pytest.fixture
def weather_dataframe(base_date):
    """Generate weather DataFrame."""
    dates = pd.date_range(start=base_date, periods=30, freq='D')
    return pd.DataFrame({
        'measure_timestamp': dates,
        'precipitation_sum': np.random.uniform(0, 5, 30),
        'surface_temperature_celsius_max': np.random.uniform(10, 20, 30),
        'relative_humidity_percent_max': np.random.uniform(60, 85, 30)
    })


@pytest.fixture
def weather_forecast_dataframe(base_date):
    """Generate weather forecast DataFrame."""
    dates = pd.date_range(start=base_date + timedelta(days=31), periods=7, freq='D')
    return pd.DataFrame({
        'measure_timestamp': dates,
        'precipitation_sum': np.random.uniform(0, 3, 7),
        'surface_temperature_celsius_max': np.random.uniform(12, 18, 7),
        'relative_humidity_percent_max': np.random.uniform(65, 80, 7)
    })
