from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

# Model for WaterTemp data
@dataclass
class WaterTemp:
    measure_timestamp: datetime
    value: float
