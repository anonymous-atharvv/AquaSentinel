"""
AquaSentinel — FastAPI Application
REST API + WebSocket real-time stream + simulation control endpoints.
"""

import asyncio
import json
from datetime import datetime
from typing import Any, Dict, List, Optional
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger
from pydantic import BaseModel

from settings import config
from anomaly_detector import DetectionEngine
from sensor_data import (
    AlertSeverity, AnomalyScore, BuildingStatus, LeakEvent, LeakStatus,
    SensorReading, SensorType,
)
from simulator import BuildingSimulator


# ─────────────────────────── State ───────────────────────────

detection_engine = DetectionEngine()
active_events: Dict[str, LeakEvent] = {}         # zone_id → active event
score_history: Dict[str, List[dict]] = {}         # zone_id → last 200 scores
connected_ws: List[WebSocket] = []                # Active WebSocket clients
simulator: Optional[BuildingSimulator] = None


# ─────────────────────────── Lifespan ───────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Start simulation and background tasks on startup."""
    global simulator

    def on_reading(reading: SensorReading):
        """Handle each sensor reading: feed into detection engine."""
        zone_id = f"F{reading.floor}_{reading.zone}"
        detection_engine.ingest_reading(
            zone_id=zone_id,
            sensor_type=reading.sensor_type.value,
            value=reading.value,
            timestamp=reading.timestamp,
        )

    simulator = BuildingSimulator(
        building_id="AQUA-DEMO-001",
        floors=5,
        zones_per_floor=2,
        on_reading=on_reading,
    )

    # Start simulation loop
    asyncio.create_task(simulator.run(tick_interval_sec=1.0))

    # Start detection + broadcast loop
    asyncio.create_task(detection_loop())

    logger.info("AquaSentinel API started")
    yield
    if simulator:
        simulator.stop()
    logger.info("AquaSentinel API stopped")


# ─────────────────────────── App ───────────────────────────

app = FastAPI(
    title="AquaSentinel API",
    description="AI-powered water leak detection and prediction",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.cors_origins + ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─────────────────────────── Detection Loop ───────────────────────────

async def detection_loop():
    """
    Every second: run detection on all zones, update events,
    and broadcast scores to all connected WebSocket clients.
    """
    while True:
        await asyncio.sleep(2.0)
        try:
            now = datetime.utcnow()
            zone_scores = {}

            if simulator is None:
                continue

            for zone_key, zone_sim in simulator._zones.items():
                score = detection_engine.process(
                    zone_id=zone_key,
                    floor=zone_sim.floor,
                    building_id=zone_sim.building_id,
                    timestamp=now,
                )
                if score is None:
                    continue

                zone_scores[zone_key] = score
                _update_event(zone_key, score)
                _record_history(zone_key, score, now)

            # Broadcast to all connected WebSocket clients
            if zone_scores and connected_ws:
                payload = {
                    "type": "scores",
                    "timestamp": now.isoformat(),
                    "zones": {
                        k: {
                            "score": round(v.ensemble_score, 3),
                            "severity": v.severity.value,
                            "status": v.status.value,
                            "floor": v.floor,
                            "zone": v.zone,
                            "model_scores": {
                                ms.model_name: round(ms.raw_score, 3)
                                for ms in v.model_scores
                            },
                        }
                        for k, v in zone_scores.items()
                    },
                    "active_events": len(active_events),
                }
                await broadcast(payload)

        except Exception as e:
            logger.error(f"Detection loop error: {e}")


def _update_event(zone_id: str, score: AnomalyScore):
    """Maintain active leak event lifecycle."""
    if score.status in (LeakStatus.SUSPECTED, LeakStatus.CONFIRMED):
        if zone_id not in active_events:
            event = LeakEvent(
                building_id=score.building_id,
                floor=score.floor,
                zone=score.zone,
                peak_score=score.ensemble_score,
                peak_severity=score.severity,
                status=score.status,
            )
            active_events[zone_id] = event
            logger.warning(f"New leak event: {zone_id} score={score.ensemble_score:.2f}")
        else:
            ev = active_events[zone_id]
            ev.peak_score = max(ev.peak_score, score.ensemble_score)
            ev.status = score.status

    elif score.status == LeakStatus.NORMAL and zone_id in active_events:
        ev = active_events.pop(zone_id)
        ev.status = LeakStatus.RESOLVED
        ev.resolved_at = datetime.utcnow()
        if ev.detected_at:
            delta = (ev.resolved_at - ev.detected_at).total_seconds()
            ev.duration_minutes = delta / 60
        logger.info(f"Event resolved: {zone_id}")


def _record_history(zone_id: str, score: AnomalyScore, ts: datetime):
    if zone_id not in score_history:
        score_history[zone_id] = []
    score_history[zone_id].append({
        "ts": ts.isoformat(),
        "score": round(score.ensemble_score, 3),
        "severity": score.severity.value,
    })
    if len(score_history[zone_id]) > 200:
        score_history[zone_id] = score_history[zone_id][-200:]


async def broadcast(payload: dict):
    dead = []
    for ws in connected_ws:
        try:
            await ws.send_text(json.dumps(payload))
        except Exception:
            dead.append(ws)
    for ws in dead:
        connected_ws.remove(ws)


# ─────────────────────────── REST Endpoints ───────────────────────────

@app.get("/health")
def health():
    return {"status": "ok", "version": "1.0.0", "timestamp": datetime.utcnow().isoformat()}


@app.get("/api/building/{building_id}/status", response_model=BuildingStatus)
def get_building_status(building_id: str):
    """Overall building health summary."""
    floors: Dict[int, LeakStatus] = {}
    if simulator:
        for f in range(1, 6):
            floors[f] = LeakStatus.NORMAL

    overall = LeakStatus.CONFIRMED if any(
        e.status == LeakStatus.CONFIRMED for e in active_events.values()
    ) else LeakStatus.SUSPECTED if any(
        e.status == LeakStatus.SUSPECTED for e in active_events.values()
    ) else LeakStatus.NORMAL

    total_sensors = len(simulator._zones) * 5 if simulator else 0

    return BuildingStatus(
        building_id=building_id,
        overall_status=overall,
        active_events=len(active_events),
        sensors_online=total_sensors,
        floor_statuses=floors,
        anomalies_24h=len(score_history),
    )


@app.get("/api/building/{building_id}/zones")
def get_zones(building_id: str):
    """All zones with latest score."""
    if simulator is None:
        return {"zones": []}
    result = []
    for zone_key, zone_sim in simulator._zones.items():
        history = score_history.get(zone_key, [])
        latest_score = history[-1]["score"] if history else 0.0
        result.append({
            "zone_id": zone_key,
            "floor": zone_sim.floor,
            "zone": zone_sim.zone,
            "latest_score": latest_score,
            "has_active_leak": zone_key in active_events,
            "history_count": len(history),
        })
    return {"zones": result}


@app.get("/api/zone/{zone_id}/history")
def get_zone_history(zone_id: str, limit: int = 100):
    """Score history for a zone."""
    history = score_history.get(zone_id, [])
    return {"zone_id": zone_id, "history": history[-limit:]}


@app.get("/api/events")
def get_active_events():
    """All active leak events."""
    return {
        "events": [ev.dict() for ev in active_events.values()],
        "total": len(active_events),
    }


# ─────────────────────────── Simulation Control ───────────────────────────

class LeakInjectRequest(BaseModel):
    floor: int
    zone: str = "zone_A"
    leak_type: str = "slow_seep"
    peak_severity: float = 0.85
    growth_period_sec: float = 30.0


@app.post("/api/sim/inject-leak")
def inject_leak(req: LeakInjectRequest):
    """Inject a simulated leak for demo/testing."""
    if simulator is None:
        raise HTTPException(status_code=503, detail="Simulator not running")
    simulator.inject_leak(
        floor=req.floor,
        zone=req.zone,
        start_offset_sec=0,
        peak_severity=req.peak_severity,
        growth_period_sec=req.growth_period_sec,
        leak_type=req.leak_type,
    )
    return {"status": "injected", "floor": req.floor, "zone": req.zone, "type": req.leak_type}


@app.post("/api/sim/clear-leak")
def clear_leak(floor: int, zone: str = "zone_A"):
    """Clear a simulated leak."""
    if simulator is None:
        raise HTTPException(status_code=503, detail="Simulator not running")
    simulator.clear_leak(floor=floor, zone=zone)
    return {"status": "cleared", "floor": floor, "zone": zone}


@app.get("/api/sim/status")
def sim_status():
    """Current simulation state per zone."""
    if simulator is None:
        return {"running": False}
    return {"running": True, "zones": simulator.get_zone_status()}


# ─────────────────────────── WebSocket ───────────────────────────

@app.websocket("/ws/live")
async def websocket_live(ws: WebSocket):
    """
    Real-time stream of anomaly scores.
    Send initial state on connect, then push updates every tick.
    """
    await ws.accept()
    connected_ws.append(ws)
    logger.info(f"WebSocket connected — {len(connected_ws)} total clients")

    try:
        # Send current state immediately on connect
        initial = {
            "type": "init",
            "zones": [
                {
                    "zone_id": k,
                    "floor": v.floor,
                    "zone": v.zone,
                    "history": score_history.get(k, [])[-50:],
                }
                for k, v in (simulator._zones.items() if simulator else {}.items())
            ],
            "active_events": [ev.dict() for ev in active_events.values()],
        }
        await ws.send_text(json.dumps(initial, default=str))

        # Keep alive
        while True:
            await ws.receive_text()

    except WebSocketDisconnect:
        connected_ws.remove(ws)
        logger.info(f"WebSocket disconnected — {len(connected_ws)} remaining")


# ─────────────────────────── Entry ───────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=config.api_host,
        port=config.api_port,
        reload=config.debug,
        log_level="info",
    )
