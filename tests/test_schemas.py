import pytest
from datetime import datetime
from turb_cot_forecast.schemas.data_turbidity import Turbidity
from turb_cot_forecast.schemas.data_cot import COT
from turb_cot_forecast.schemas.data_flow import Flow
from turb_cot_forecast.schemas.data_weather import Weather
from turb_cot_forecast.schemas.data_pred import Pred


class TestTurbidity:
    """Test Turbidity dataclass."""
    
    def test_turbidity_creation(self):
        """Test creating a Turbidity object."""
        ts = datetime(2023, 1, 1)
        turb = Turbidity(measure_timestamp=ts, value=2.5)
        
        assert turb.measure_timestamp == ts
        assert turb.value == 2.5
    
    def test_turbidity_with_different_values(self):
        """Test Turbidity with various values."""
        ts = datetime(2023, 1, 1)
        
        # Test with zero
        turb = Turbidity(measure_timestamp=ts, value=0.0)
        assert turb.value == 0.0
        
        # Test with negative (should work but may not be realistic)
        turb = Turbidity(measure_timestamp=ts, value=-1.0)
        assert turb.value == -1.0
        
        # Test with large value
        turb = Turbidity(measure_timestamp=ts, value=1000.0)
        assert turb.value == 1000.0


class TestCOT:
    """Test COT dataclass."""
    
    def test_cot_creation(self):
        """Test creating a COT object."""
        ts = datetime(2023, 1, 1)
        cot = COT(measure_timestamp=ts, value=5.2)
        
        assert cot.measure_timestamp == ts
        assert cot.value == 5.2
    
    def test_cot_with_different_values(self):
        """Test COT with various values."""
        ts = datetime(2023, 1, 1)
        
        cot = COT(measure_timestamp=ts, value=0.1)
        assert cot.value == 0.1


class TestFlow:
    """Test Flow dataclass."""
    
    def test_flow_creation(self):
        """Test creating a Flow object."""
        ts = datetime(2023, 1, 1)
        flow = Flow(measure_timestamp=ts, value=100.5)
        
        assert flow.measure_timestamp == ts
        assert flow.value == 100.5


class TestWeather:
    """Test Weather dataclass."""
    
    def test_weather_creation(self):
        """Test creating a Weather object."""
        ts = datetime(2023, 1, 1)
        weather = Weather(
            precipitation_sum=2.5,
            surface_temperature_celsius_max=15.0,
            relative_humidity_percent_max=80.0,
            measure_timestamp=ts
        )
        
        assert weather.precipitation_sum == 2.5
        assert weather.surface_temperature_celsius_max == 15.0
        assert weather.relative_humidity_percent_max == 80.0
        assert weather.measure_timestamp == ts

    def test_weather_sans_bulletin(self):
        """Test creating a Weather object without bulletin info (historical weather)."""
        ts = datetime(2023, 1, 1)
        weather = Weather(
            precipitation_sum=2.5,
            surface_temperature_celsius_max=15.0,
            measure_timestamp=ts,
            relative_humidity_percent_max=80.0,
        )

        assert weather.precipitation_sum == 2.5
        assert weather.surface_temperature_celsius_max == 15.0
        assert weather.measure_timestamp == ts
        assert weather.relative_humidity_percent_max == 80.0
        assert weather.surface_temperature_celsius_mean is None
        assert weather.production_timestamp is None

    def test_weather_bulletin(self):
        """Test creating a Weather object with bulletin info (weather forecast)."""
        measure_ts = datetime(2025, 7, 15)
        prod_ts = datetime(2025, 7, 14, 13, 0)
        weather = Weather(
            precipitation_sum=0.3,
            surface_temperature_celsius_max=25.5,
            measure_timestamp=measure_ts,
            surface_temperature_celsius_mean=21.4,
            production_timestamp=prod_ts,
        )

        assert weather.precipitation_sum == 0.3
        assert weather.surface_temperature_celsius_max == 25.5
        assert weather.measure_timestamp == measure_ts
        assert weather.surface_temperature_celsius_mean == 21.4
        assert weather.production_timestamp == prod_ts


class TestPred:
    """Test Pred dataclass."""
    
    def test_flow_pred_creation(self):
        """Test creating a Pred object."""
        pred_date = datetime(2023, 1, 1)
        pred_target_date = datetime(2023, 1, 2)
        
        pred = Pred(
            prediction_date=pred_date,
            predicted_date=pred_target_date,
            time_horizon_in_days=1,
            pred=2.8,
            lower_bound_95=2.1,
            upper_bound_95=3.5
        )
        
        assert pred.prediction_date == pred_date
        assert pred.predicted_date == pred_target_date
        assert pred.time_horizon_in_days == 1
        assert pred.pred == 2.8
        assert pred.lower_bound_95 == 2.1
        assert pred.upper_bound_95 == 3.5
        assert pred.is_degraded is False
        assert pred.degraded_reason is None
    
    def test_flow_pred_with_none_bounds(self):
        """Test Pred with None confidence bounds."""
        pred_date = datetime(2023, 1, 1)
        pred_target_date = datetime(2023, 1, 2)
        
        pred = Pred(
            prediction_date=pred_date,
            predicted_date=pred_target_date,
            time_horizon_in_days=1,
            pred=2.8,
            lower_bound_95=None,
            upper_bound_95=None
        )
        
        assert pred.lower_bound_95 is None
        assert pred.upper_bound_95 is None
