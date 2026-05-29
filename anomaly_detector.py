"""
AquaSentinel — ML Detection Engine
Ensemble of LSTM Autoencoder (temporal patterns) + Isolation Forest (multivariate)
+ Statistical Z-score, combined via weighted voting into a single 0–100 anomaly score.
"""

import numpy as np
import pickle
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Tuple

from loguru import logger
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

try:
    import torch
    import torch.nn as nn
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logger.warning("PyTorch not available. LSTM model disabled, using statistical fallback.")

from settings import config
from sensor_data import (
    AlertSeverity, AnomalyScore, FeatureVector, LeakStatus, ModelScore
)


# ─────────────────────────── LSTM Autoencoder ───────────────────────────

class LSTMAutoencoder(nn.Module if TORCH_AVAILABLE else object):
    """
    Encoder–decoder LSTM that reconstructs a normal sensor sequence.
    High reconstruction error = anomaly.

    Input shape:  (batch, seq_len, n_features)
    Output shape: (batch, seq_len, n_features)
    """
    def __init__(self, n_features: int, hidden_dim: int = 64, n_layers: int = 2, dropout: float = 0.2):
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch required for LSTM model")
        super().__init__()
        self.n_features = n_features
        self.hidden_dim = hidden_dim

        self.encoder = nn.LSTM(
            input_size=n_features,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.decoder = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=n_layers,
            batch_first=True,
            dropout=dropout if n_layers > 1 else 0.0,
        )
        self.output_layer = nn.Linear(hidden_dim, n_features)

    def forward(self, x):
        # x: (batch, seq_len, n_features)
        _, (hidden, cell) = self.encoder(x)

        # Repeat the latent vector across seq_len for decoding
        seq_len = x.size(1)
        latent = hidden[-1].unsqueeze(1).repeat(1, seq_len, 1)
        decoded, _ = self.decoder(latent)
        return self.output_layer(decoded)

    def reconstruction_error(self, x_tensor) -> float:
        """Mean squared reconstruction error over the sequence."""
        with torch.no_grad():
            x_hat = self.forward(x_tensor)
            mse = nn.functional.mse_loss(x_hat, x_tensor, reduction='mean')
            return float(mse.cpu())


# ─────────────────────────── Feature Extractor ───────────────────────────

class SensorFeatureExtractor:
    """
    Maintains rolling windows of raw sensor readings per zone and
    extracts statistical + temporal features for the ML models.
    """
    WINDOW_SIZES = [30, 60, 300]  # seconds

    def __init__(self, zone_id: str):
        self.zone_id = zone_id
        self.windows: Dict[str, deque] = {
            sensor: deque(maxlen=300)
            for sensor in ["flow", "pressure", "acoustic", "humidity", "thermal"]
        }
        self.baselines: Dict[str, float] = {}  # 7-day learned baselines
        self.baseline_stds: Dict[str, float] = {}

    def ingest(self, sensor_type: str, value: float, timestamp: datetime):
        self.windows[sensor_type].append((timestamp, value))

    def set_baseline(self, sensor_type: str, mean: float, std: float):
        self.baselines[sensor_type] = mean
        self.baseline_stds[sensor_type] = max(std, 1e-6)

    def _window_stats(self, sensor: str, window_sec: int = 60) -> Dict[str, float]:
        now = time.time()
        vals = [v for ts, v in self.windows[sensor]
                if (now - ts.timestamp()) <= window_sec]
        if not vals:
            return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "delta": 0.0}
        arr = np.array(vals, dtype=np.float32)
        delta = arr[-1] - arr[0] if len(arr) > 1 else 0.0
        return {
            "mean": float(np.mean(arr)),
            "std":  float(np.std(arr)),
            "min":  float(np.min(arr)),
            "max":  float(np.max(arr)),
            "delta": float(delta),
        }

    def extract(self, timestamp: datetime) -> Optional[np.ndarray]:
        """
        Returns a 14-dimensional feature vector:
          [flow_mean, flow_std, flow_delta, flow_z,
           press_mean, press_std, press_delta, press_z,
           acou_energy, acou_z,
           humidity_delta, humidity_z,
           flow_pressure_ratio, time_sin]
        Returns None if insufficient data.
        """
        if len(self.windows["flow"]) < 10:
            return None

        f  = self._window_stats("flow")
        p  = self._window_stats("pressure")
        a  = self._window_stats("acoustic")
        h  = self._window_stats("humidity")

        def z_score(val, sensor):
            if sensor not in self.baselines:
                return 0.0
            return (val - self.baselines[sensor]) / self.baseline_stds.get(sensor, 1.0)

        hour_norm = timestamp.hour / 24.0
        time_sin = np.sin(2 * np.pi * hour_norm)

        fpr = f["mean"] / max(p["mean"], 0.01)  # Flow-to-pressure ratio

        features = np.array([
            f["mean"], f["std"], f["delta"], z_score(f["mean"], "flow"),
            p["mean"], p["std"], p["delta"], z_score(p["mean"], "pressure"),
            a["mean"], z_score(a["mean"], "acoustic"),
            h["delta"], z_score(h["mean"], "humidity"),
            fpr, time_sin,
        ], dtype=np.float32)

        return features


# ─────────────────────────── Statistical Detector ───────────────────────────

class StatisticalDetector:
    """
    Fast Z-score based detector. No training required.
    Fires immediately when a reading is N std-devs from rolling mean.
    """
    SIGMA_THRESHOLD = config.ml.reconstruction_threshold_sigma

    def __init__(self):
        self.histories: Dict[str, deque] = {}

    def score(self, zone_id: str, feature_vec: np.ndarray) -> Tuple[float, List[str]]:
        if zone_id not in self.histories:
            self.histories[zone_id] = deque(maxlen=500)

        history = self.histories[zone_id]
        if len(history) < 20:
            history.append(feature_vec)
            return 0.0, []

        history_arr = np.array(list(history))
        means = history_arr.mean(axis=0)
        stds  = history_arr.std(axis=0) + 1e-6

        z_scores = np.abs((feature_vec - means) / stds)
        history.append(feature_vec)

        # Which features are anomalous?
        FEATURE_NAMES = [
            "flow_mean","flow_std","flow_delta","flow_z",
            "press_mean","press_std","press_delta","press_z",
            "acoustic_energy","acoustic_z",
            "humidity_delta","humidity_z",
            "flow_pressure_ratio","time_sin",
        ]
        triggered = [FEATURE_NAMES[i] for i, z in enumerate(z_scores) if z > self.SIGMA_THRESHOLD]

        # Score = fraction of features exceeding threshold, weighted by z-score magnitude
        anomaly_score = float(np.clip(
            np.sum(z_scores[z_scores > self.SIGMA_THRESHOLD]) / (len(feature_vec) * self.SIGMA_THRESHOLD),
            0.0, 1.0
        ))
        return anomaly_score, triggered


# ─────────────────────────── Main Detection Engine ───────────────────────────

@dataclass
class DetectionEngine:
    """
    Orchestrates all detectors into a single ensemble score per zone.
    Maintains per-zone extractors, model state, and cooldowns.
    """
    _extractors: Dict[str, SensorFeatureExtractor] = field(default_factory=dict)
    _stat_detector: StatisticalDetector = field(default_factory=StatisticalDetector)
    _iso_forests: Dict[str, IsolationForest] = field(default_factory=dict)
    _scalers: Dict[str, StandardScaler] = field(default_factory=dict)
    _lstm_models: Dict[str, "LSTMAutoencoder"] = field(default_factory=dict)
    _lstm_buffers: Dict[str, deque] = field(default_factory=dict)
    _lstm_thresholds: Dict[str, float] = field(default_factory=dict)

    # Training data accumulation
    _training_data: Dict[str, List[np.ndarray]] = field(default_factory=dict)
    _models_trained: Dict[str, bool] = field(default_factory=dict)
    _last_retrain: Dict[str, float] = field(default_factory=dict)

    # Score smoothing (EMA per zone)
    _ema_scores: Dict[str, float] = field(default_factory=dict)
    EMA_ALPHA = 0.3

    def __post_init__(self):
        self.weights = config.ml.ensemble_weights
        self.seq_len = config.ml.sequence_length

    def _get_extractor(self, zone_id: str) -> SensorFeatureExtractor:
        if zone_id not in self._extractors:
            self._extractors[zone_id] = SensorFeatureExtractor(zone_id)
            self._training_data[zone_id] = []
            self._models_trained[zone_id] = False
            self._lstm_buffers[zone_id] = deque(maxlen=self.seq_len)
        return self._extractors[zone_id]

    def ingest_reading(self, zone_id: str, sensor_type: str,
                       value: float, timestamp: datetime):
        """Feed a raw sensor reading into the engine."""
        ext = self._get_extractor(zone_id)
        ext.ingest(sensor_type, value, timestamp)

    def _train_isolation_forest(self, zone_id: str, data: np.ndarray):
        """Train/retrain the Isolation Forest for a zone on normal data."""
        scaler = StandardScaler()
        scaled = scaler.fit_transform(data)
        iso = IsolationForest(
            n_estimators=config.ml.isolation_n_estimators,
            contamination=config.ml.isolation_contamination,
            random_state=42,
            n_jobs=-1,
        )
        iso.fit(scaled)
        self._iso_forests[zone_id] = iso
        self._scalers[zone_id] = scaler
        logger.info(f"[{zone_id}] Isolation Forest trained on {len(data)} samples")

    def _train_lstm(self, zone_id: str, sequences: np.ndarray):
        """Train LSTM Autoencoder on normal sequences."""
        if not TORCH_AVAILABLE:
            return
        n_features = sequences.shape[2]
        model = LSTMAutoencoder(
            n_features=n_features,
            hidden_dim=config.ml.lstm_hidden_dim,
            n_layers=config.ml.lstm_layers,
            dropout=config.ml.lstm_dropout,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()

        tensor = torch.FloatTensor(sequences)
        best_loss = float('inf')
        patience_count = 0

        for epoch in range(80):
            model.train()
            optimizer.zero_grad()
            recon = model(tensor)
            loss = criterion(recon, tensor)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if loss.item() < best_loss:
                best_loss = loss.item()
                patience_count = 0
            else:
                patience_count += 1
                if patience_count > 15:
                    break

        # Calibrate threshold on training data
        model.eval()
        errors = []
        for i in range(len(sequences)):
            x = torch.FloatTensor(sequences[i:i+1])
            errors.append(model.reconstruction_error(x))
        threshold = np.mean(errors) + config.ml.reconstruction_threshold_sigma * np.std(errors)

        self._lstm_models[zone_id] = model
        self._lstm_thresholds[zone_id] = threshold
        logger.info(f"[{zone_id}] LSTM trained — threshold: {threshold:.4f}")

    def _iso_score(self, zone_id: str, features: np.ndarray) -> float:
        if zone_id not in self._iso_forests:
            return 0.0
        scaler = self._scalers[zone_id]
        iso = self._iso_forests[zone_id]
        scaled = scaler.transform(features.reshape(1, -1))
        # decision_function returns negative values for anomalies
        raw = iso.decision_function(scaled)[0]
        # Convert to 0–1 score (more negative = more anomalous)
        score = float(np.clip((-raw + 0.1) / 0.6, 0.0, 1.0))
        return score

    def _lstm_score(self, zone_id: str, features: np.ndarray) -> float:
        if not TORCH_AVAILABLE or zone_id not in self._lstm_models:
            return 0.0
        buf = self._lstm_buffers[zone_id]
        buf.append(features)
        if len(buf) < self.seq_len:
            return 0.0
        seq = np.array(list(buf), dtype=np.float32)
        model = self._lstm_models[zone_id]
        threshold = self._lstm_thresholds.get(zone_id, 0.1)
        x = torch.FloatTensor(seq).unsqueeze(0)
        error = model.reconstruction_error(x)
        score = float(np.clip(error / threshold, 0.0, 1.0))
        return score

    def process(self, zone_id: str, floor: int, building_id: str,
                timestamp: datetime) -> Optional[AnomalyScore]:
        """
        Extract features and compute ensemble score.
        Returns AnomalyScore or None if insufficient data.
        """
        ext = self._get_extractor(zone_id)
        features = ext.extract(timestamp)
        if features is None:
            return None

        # Accumulate training data
        td = self._training_data[zone_id]
        td.append(features.copy())

        # Trigger training once we have enough normal data
        min_train = 200
        retrain_interval = config.ml.retrain_interval_hours * 3600
        should_train = (
            len(td) >= min_train and
            not self._models_trained.get(zone_id, False)
        )
        should_retrain = (
            self._models_trained.get(zone_id, False) and
            (time.time() - self._last_retrain.get(zone_id, 0)) > retrain_interval and
            len(td) >= min_train
        )

        if should_train or should_retrain:
            data_arr = np.array(td[-min_train:])
            self._train_isolation_forest(zone_id, data_arr)
            # Build sequences for LSTM
            if TORCH_AVAILABLE and len(data_arr) >= self.seq_len:
                seqs = np.array([
                    data_arr[i:i+self.seq_len]
                    for i in range(len(data_arr) - self.seq_len)
                ])
                self._train_lstm(zone_id, seqs)
            self._models_trained[zone_id] = True
            self._last_retrain[zone_id] = time.time()

        # ── Compute individual model scores ──
        stat_score, triggered = self._stat_detector.score(zone_id, features)
        iso_score  = self._iso_score(zone_id, features)
        lstm_score = self._lstm_score(zone_id, features)

        w = self.weights
        ensemble = (
            w["lstm"]              * lstm_score +
            w["isolation_forest"]  * iso_score  +
            w["statistical"]       * stat_score
        )

        # Smooth with EMA to reduce noise spikes
        prev_ema = self._ema_scores.get(zone_id, 0.0)
        ema = self.EMA_ALPHA * ensemble + (1 - self.EMA_ALPHA) * prev_ema
        self._ema_scores[zone_id] = ema

        # Clamp to [0, 1]
        final_score = float(np.clip(ema, 0.0, 1.0))

        # ── Classify severity ──
        ml_cfg = config.ml
        if final_score >= ml_cfg.alert_threshold_high:
            severity = AlertSeverity.CRITICAL
            status   = LeakStatus.CONFIRMED
        elif final_score >= ml_cfg.alert_threshold_medium:
            severity = AlertSeverity.WARNING
            status   = LeakStatus.SUSPECTED
        elif final_score >= ml_cfg.alert_threshold_low:
            severity = AlertSeverity.INFO
            status   = LeakStatus.MONITORING
        else:
            severity = AlertSeverity.INFO
            status   = LeakStatus.NORMAL

        # ── Model scores for transparency ──
        model_scores = [
            ModelScore(model_name="lstm",             raw_score=lstm_score, weight=w["lstm"]),
            ModelScore(model_name="isolation_forest",  raw_score=iso_score,  weight=w["isolation_forest"]),
            ModelScore(model_name="statistical",       raw_score=stat_score, weight=w["statistical"], features_triggered=triggered),
        ]

        confidence = min(1.0, len(td) / 500.0)  # Grows as more data is seen

        return AnomalyScore(
            building_id=building_id,
            floor=floor,
            zone=zone_id,
            model_scores=model_scores,
            ensemble_score=final_score,
            confidence=confidence,
            severity=severity,
            status=status,
        )

    def save_models(self, path: str):
        """Persist trained models to disk."""
        state = {
            "iso_forests": self._iso_forests,
            "scalers": self._scalers,
            "lstm_thresholds": self._lstm_thresholds,
            "ema_scores": self._ema_scores,
        }
        with open(path, "wb") as f:
            pickle.dump(state, f)
        logger.info(f"Models saved to {path}")

    def load_models(self, path: str):
        """Restore persisted models."""
        with open(path, "rb") as f:
            state = pickle.load(f)
        self._iso_forests = state.get("iso_forests", {})
        self._scalers = state.get("scalers", {})
        self._lstm_thresholds = state.get("lstm_thresholds", {})
        self._ema_scores = state.get("ema_scores", {})
        logger.info(f"Models loaded from {path}")
