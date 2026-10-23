from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

# Model for COT data
@dataclass
class COT:
    measure_timestamp: datetime
    value: float
