from dataclasses import dataclass
from datetime import datetime
from typing import Optional

# Model for prediction data
@dataclass
class Pred:
    prediction_date: datetime
    predicted_date: datetime
    time_horizon_in_days: int
    pred: float
    lower_bound_95: float
    upper_bound_95: float
    is_degraded: bool = False
    degraded_reason: Optional[str] = None
