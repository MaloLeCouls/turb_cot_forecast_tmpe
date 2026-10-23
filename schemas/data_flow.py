from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

# Model for flow data
@dataclass
class Flow:
    measure_timestamp: datetime
    value: float
