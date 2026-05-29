"""
AquaSentinel — Data Models
Pydantic schemas for sensor readings, anomaly events, and API responses.
"""

from __future__ import annotations
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, validator
import uuid


# ─────────────────────────── Enums ───────────────────────────

class SensorType(str, Enum):
    FLOW     = "flow"
    PRESSURE = "pressure"
    ACOUSTIC = "acoustic"
    HUMIDITY = "humidity"
    THERMAL  = "thermal"


class AlertSeverity(str, Enum):
    INFO     = "info"       # anomaly score 0.40–0.64
    WARNING  = "warning"    # anomaly score 0.65–0.84
    CRITICAL = "critical"   # anomaly score 0.85+


class LeakStatus(str, Enum):
    NORMAL       = "normal"
    MONITORING   = "monitoring"   # Elevated score, watching
    SUSPECTED    = "suspected"    # Multiple signals converging
    CONFIRMED    = "confirmed"    # High confidence leak
    RESOLVED     = "resolved"


# ─────────────────────────── Sensor Reading ───────────────────────────

class SensorReading(BaseModel):
    """Single timestamped reading from any sensor."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    # Location
    building_id: str
    floor: int
    zone: str                          # e.g. "zone_a", "bathroom_1"
    sensor_id: str                     # Unique hardware ID

    sensor_type: SensorType
    value: float                       # Raw sensor value in SI units
    unit: str                          # "L/min", "bar", "dB", "%RH", "°C"

    # Optional quality metadata
    signal_quality: float = 1.0        # 0–1, 1 = perfect signal
    battery_level: Optional[float] = None  # 0–100%

    class Config:
        json_encoders = {datetime: lambda v: v.isoformat()}


class SensorBatch(BaseModel):
    """Batch of readings sent together (typical MQTT payload)."""
    readings: List[SensorReading]
    received_at: datetime = Field(default_factory=datetime.utcnow)


# ─────────────────────────── Feature Vector ───────────────────────────

class FeatureVector(BaseModel):
    """Processed features fed into the ML models."""
    timestamp: datetime
    sensor_id: str
    zone: str
    floor: int

    # Statistical features (rolling 5-min window)
    flow_mean: float = 0.0
    flow_std: float = 0.0
    flow_min: float = 0.0
    flow_max: float = 0.0
    flow_velocity: float = 0.0        # Rate of change

    pressure_mean: float = 0.0
    pressure_std: float = 0.0
    pressure_drop_rate: float = 0.0   # Pressure falling = potential leak

    acoustic_energy: float = 0.0      # RMS energy in leak frequency band
    acoustic_peak_freq: float = 0.0   # Dominant frequency (Hz)

    humidity_delta: float = 0.0       # Change from baseline
    temp_delta: float = 0.0           # Temp anomaly from pipe average

    # Cross-sensor
    flow_pressure_ratio: float = 0.0  # High flow + low pressure = leak indicator
    time_of_day: float = 0.0          # 0–1 normalized hour (circular encoding)
    day_of_week: int = 0              # 0–6


# ─────────────────────────── Anomaly Score ───────────────────────────

class ModelScore(BaseModel):
    """Individual model's contribution to the final score."""
    model_name: str
    raw_score: float               # 0–1
    weight: float
    features_triggered: List[str] = []  # Which features were anomalous


class AnomalyScore(BaseModel):
    """Ensemble anomaly score for a zone at a point in time."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    building_id: str
    floor: int
    zone: str

    # Individual model scores
    model_scores: List[ModelScore] = []
    ensemble_score: float           # 0–1 weighted ensemble
    confidence: float = 0.0         # How certain we are (based on signal quality + data volume)

    # Classification
    severity: AlertSeverity
    status: LeakStatus

    # Localization (from graph analysis)
    suspected_pipe_segment: Optional[str] = None
    localization_confidence: float = 0.0

    # Estimated leak rate (L/min) if confirmed
    estimated_leak_rate: Optional[float] = None


# ─────────────────────────── Leak Event ───────────────────────────

class LeakEvent(BaseModel):
    """A full leak event lifecycle: detected → resolved."""
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    building_id: str
    floor: int
    zone: str
    pipe_segment: Optional[str] = None

    detected_at: datetime = Field(default_factory=datetime.utcnow)
    resolved_at: Optional[datetime] = None
    duration_minutes: Optional[float] = None

    peak_score: float = 0.0
    peak_severity: AlertSeverity = AlertSeverity.INFO
    status: LeakStatus = LeakStatus.MONITORING

    # Estimated water loss (liters)
    estimated_water_loss_liters: Optional[float] = None
    estimated_damage_risk_usd: Optional[float] = None   # Insurance-grade risk estimate

    # Sensor evidence summary
    evidence: Dict[str, Any] = {}
    alert_sent: bool = False
    alert_acknowledged: bool = False
    acknowledged_by: Optional[str] = None


# ─────────────────────────── API Response Models ───────────────────────────

class BuildingStatus(BaseModel):
    """Current health summary for a building."""
    building_id: str
    timestamp: datetime = Field(default_factory=datetime.utcnow)

    overall_status: LeakStatus
    active_events: int = 0
    sensors_online: int = 0
    sensors_offline: int = 0

    # Per-floor status
    floor_statuses: Dict[int, LeakStatus] = {}

    # 24h statistics
    anomalies_24h: int = 0
    water_consumed_24h_liters: float = 0.0
    water_efficiency_score: float = 100.0  # 0–100, drops with unexplained loss


class SensorHealth(BaseModel):
    """Health and metadata for a sensor device."""
    sensor_id: str
    sensor_type: SensorType
    building_id: str
    floor: int
    zone: str

    online: bool = True
    last_seen: Optional[datetime] = None
    battery_level: Optional[float] = None
    signal_quality: float = 1.0

    # Statistics
    readings_last_hour: int = 0
    anomalies_last_24h: int = 0


class AlertPayload(BaseModel):
    """Outbound alert to external systems (SMS, webhook, Slack)."""
    alert_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    severity: AlertSeverity
    message: str
    building_id: str
    floor: int
    zone: str
    pipe_segment: Optional[str] = None
    ensemble_score: float
    action_recommended: str
    dashboard_url: Optional[str] = None
