"""
AquaSentinel — Central Configuration
All tuneable parameters live here. Override via environment variables.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class MQTTConfig:
    broker_host: str = os.getenv("MQTT_HOST", "localhost")
    broker_port: int = int(os.getenv("MQTT_PORT", "1883"))
    username: str = os.getenv("MQTT_USER", "")
    password: str = os.getenv("MQTT_PASS", "")
    keepalive: int = 60
    # Topic structure: aquasentinel/{building_id}/{floor}/{sensor_type}
    base_topic: str = "aquasentinel"
    qos: int = 1


@dataclass
class SensorConfig:
    # Sampling rates (Hz)
    flow_sample_rate: float = 1.0       # 1 reading/sec
    pressure_sample_rate: float = 2.0  # 2 readings/sec
    acoustic_sample_rate: float = 10.0 # 10 readings/sec (FFT-ready)
    humidity_sample_rate: float = 0.2  # 1 reading/5sec
    thermal_sample_rate: float = 0.1   # 1 reading/10sec

    # Normal operating ranges
    flow_range: tuple = (0.0, 50.0)      # L/min
    pressure_range: tuple = (1.0, 8.0)  # bar
    acoustic_range: tuple = (20, 120)   # dB SPL
    humidity_range: tuple = (20, 80)    # %RH
    temp_range: tuple = (5.0, 85.0)     # °C


@dataclass
class MLConfig:
    # LSTM Autoencoder
    sequence_length: int = 60           # 60 timesteps input window
    lstm_hidden_dim: int = 64
    lstm_layers: int = 2
    lstm_dropout: float = 0.2
    reconstruction_threshold_sigma: float = 3.0  # Std deviations above mean

    # Isolation Forest
    isolation_contamination: float = 0.05   # Expected 5% anomaly rate
    isolation_n_estimators: int = 200

    # Ensemble weights (must sum to 1.0)
    ensemble_weights: Dict[str, float] = field(default_factory=lambda: {
        "lstm": 0.45,
        "isolation_forest": 0.35,
        "statistical": 0.20,
    })

    # Training
    training_window_hours: int = 168    # 1 week of normal data
    retrain_interval_hours: int = 24    # Retrain daily

    # Scoring
    alert_threshold_low: float = 0.40
    alert_threshold_medium: float = 0.65
    alert_threshold_high: float = 0.85


@dataclass
class BuildingConfig:
    """
    Defines the building's pipe network topology.
    In production this is loaded from a BIM/CAD import or manual survey.
    """
    floors: int = 5
    zones_per_floor: int = 4
    # Pipe sections: (from_node, to_node, diameter_mm, length_m, material)
    pipe_network: List[Dict] = field(default_factory=lambda: [
        {"id": "main_riser",    "from": "street_main",   "to": "floor_1_dist",  "diameter": 100, "length": 8,   "material": "copper"},
        {"id": "floor1_main",   "from": "floor_1_dist",  "to": "f1_zone_a",     "diameter": 50,  "length": 15,  "material": "copper"},
        {"id": "floor1_b",      "from": "floor_1_dist",  "to": "f1_zone_b",     "diameter": 50,  "length": 18,  "material": "copper"},
        {"id": "floor2_riser",  "from": "floor_1_dist",  "to": "floor_2_dist",  "diameter": 80,  "length": 4,   "material": "copper"},
        {"id": "floor2_main",   "from": "floor_2_dist",  "to": "f2_zone_a",     "diameter": 50,  "length": 20,  "material": "pvc"},
        {"id": "floor3_riser",  "from": "floor_2_dist",  "to": "floor_3_dist",  "diameter": 80,  "length": 4,   "material": "copper"},
        {"id": "floor3_main",   "from": "floor_3_dist",  "to": "f3_zone_a",     "diameter": 40,  "length": 22,  "material": "pvc"},
        {"id": "floor4_riser",  "from": "floor_3_dist",  "to": "floor_4_dist",  "diameter": 63,  "length": 4,   "material": "copper"},
        {"id": "floor4_main",   "from": "floor_4_dist",  "to": "f4_zone_a",     "diameter": 40,  "length": 25,  "material": "pvc"},
        {"id": "floor5_riser",  "from": "floor_4_dist",  "to": "floor_5_dist",  "diameter": 50,  "length": 4,   "material": "copper"},
        {"id": "floor5_main",   "from": "floor_5_dist",  "to": "f5_zone_a",     "diameter": 32,  "length": 28,  "material": "pvc"},
        {"id": "roof_tank",     "from": "floor_5_dist",  "to": "roof_storage",  "diameter": 63,  "length": 6,   "material": "copper"},
    ])


@dataclass
class AlertConfig:
    # Webhook endpoints
    webhook_url: str = os.getenv("ALERT_WEBHOOK", "")
    slack_webhook: str = os.getenv("SLACK_WEBHOOK", "")

    # Twilio (SMS)
    twilio_sid: str = os.getenv("TWILIO_SID", "")
    twilio_token: str = os.getenv("TWILIO_TOKEN", "")
    twilio_from: str = os.getenv("TWILIO_FROM", "")
    alert_phone_numbers: List[str] = field(default_factory=lambda:
        os.getenv("ALERT_PHONES", "").split(",") if os.getenv("ALERT_PHONES") else []
    )

    # Cooldown — don't spam the same alert
    alert_cooldown_seconds: int = 300  # 5 min cooldown per sensor zone


@dataclass
class AppConfig:
    mqtt: MQTTConfig = field(default_factory=MQTTConfig)
    sensor: SensorConfig = field(default_factory=SensorConfig)
    ml: MLConfig = field(default_factory=MLConfig)
    building: BuildingConfig = field(default_factory=BuildingConfig)
    alert: AlertConfig = field(default_factory=AlertConfig)

    # API
    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8000"))
    cors_origins: List[str] = field(default_factory=lambda: ["http://localhost:3000", "http://localhost:5173"])

    # Feature flags
    enable_sms_alerts: bool = os.getenv("ENABLE_SMS", "false").lower() == "true"
    enable_mqtt: bool = os.getenv("ENABLE_MQTT", "true").lower() == "true"
    enable_ml_retraining: bool = True
    debug: bool = os.getenv("DEBUG", "false").lower() == "true"


# Singleton config instance
config = AppConfig()
