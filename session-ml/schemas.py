from typing import Optional,Any
from pydantic import BaseModel, Field

# -----------------------------
# /api/analyze
# -----------------------------

class AnalyzeRequest(BaseModel):
    session_id: int
    user_id: Optional[int] = None
    ip: Optional[str] = None
    user_agent: Optional[str] = None
    request_count: int = 0
    duration_min: float = 0.0
    current_risk_score: float = 0.0
    action_count: int = 0
    pages_visited: list[str] = Field(default_factory=list)
    model: str = "default"

# -----------------------------
# /api/train
# -----------------------------

class TrainRequest(BaseModel):
    sessions: list[dict[str,Any]]
    model: str = "default"

# -----------------------------
# /api/analyze-xgb
# -----------------------------

class AnalyzeXGBRequest(BaseModel):
    activity: dict

# -----------------------------
# /api/train-xgb
# -----------------------------

class TrainXGBRequest(BaseModel):
    samples: list[dict]

# -----------------------------
# /api/analyze-ensemble
# -----------------------------

class AnalyzeEnsembleRequest(BaseModel):
    activity: dict
    sequence: list[dict] = Field(default_factory=list)

# -----------------------------
# /api/cost-forecast/predict
# -----------------------------

class CostForecastPredictRequest(BaseModel):
    daily_records: list[dict]
    model: str = "default"

# -----------------------------
# /api/cost-forecast/train
# -----------------------------

class CostForecastTrainRequest(BaseModel):
    series: list[dict]
    model: str = "default"

# -----------------------------
# /api/feedback
# -----------------------------

class FeedbackRequest(BaseModel):
    label: str
    activity_id: Optional[str] = None
    domain: Optional[str] = None
    predicted_threat: bool = False
    user_correction: bool = False
    source: Optional[str] = None
    original_score: float = 0.0
    ensemble_score: float = 0.0
    corrected_score: float = 0.0
    notes: Optional[str] = None

# -----------------------------
# /api/retrain
# -----------------------------

class RetrainRequest(BaseModel):
    model_type: str
    samples: list[dict]
    holdout_samples: list[dict] = Field(default_factory=list)
    sessions: list[dict] = Field(default_factory=list)
    source: Optional[str] = None

# -----------------------------
# /api/rollback
# -----------------------------

class RollbackRequest(BaseModel):
    model_type: str

# -----------------------------
# /api/drift/reference
# /api/drift/current
# -----------------------------

class DriftSamplesRequest(BaseModel):
    samples: list[dict]

# -----------------------------
# /api/ensemble-calibrate
# -----------------------------

class EnsembleCalibrationRequest(BaseModel):
    samples: list[dict]