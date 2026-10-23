from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

# Model for Turbidity data
@dataclass
class Turbidity:
    measure_timestamp: datetime
    value: float
