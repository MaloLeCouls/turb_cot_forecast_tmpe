from dataclasses import dataclass
from datetime import datetime
from typing import Optional

# Model for weather data
@dataclass
class Weather:
    precipitation_sum: float
    surface_temperature_celsius_max: float
    measure_timestamp: datetime
    relative_humidity_percent_max: Optional[float] = None
    surface_temperature_celsius_mean: Optional[float] = None
    production_timestamp: Optional[datetime] = None


