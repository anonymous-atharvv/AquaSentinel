"""
AquaSentinel — Building Sensor Simulator
Generates realistic multi-sensor data with configurable leak scenarios.
Includes time-of-day patterns, noise, and gradual pre-failure signatures.
"""

import asyncio
import math
import random
import time
from datetime import datetime, timedelta
from typing import Callable, Dict, List, Optional

import numpy as np
from loguru import logger

from sensor_data import SensorReading, SensorType


# ─────────────────────────── Usage Patterns ───────────────────────────

def building_flow_profile(hour: float, day: int) -> float:
    """
    Realistic commercial building flow multiplier by hour and day.
    Peaks: morning (8–9AM), lunch (12–1PM), afternoon (3–5PM).
    Weekend dip.
    """
    weekend_factor = 0.35 if day in (5, 6) else 1.0
    if 0 <= hour < 6:
        base = 0.05  # Night: minimal
    elif 6 <= hour < 9:
        base = 0.3 + 0.7 * (hour - 6) / 3  # Morning ramp-up
    elif 9 <= hour < 11:
        base = 1.0  # Peak morning
    elif 11 <= hour < 13:
        base = 0.85  # Midday
    elif 13 <= hour < 14:
        base = 1.0  # Lunch peak
    elif 14 <= hour < 17:
        base = 0.9  # Afternoon
    elif 17 <= hour < 19:
        base = 0.5  # Evening taper
    else:
        base = 0.1  # Night
    return base * weekend_factor


# ─────────────────────────── Leak Scenario ───────────────────────────

class LeakScenario:
    """
    Defines a leak event: location, start, severity, and the physical
    signature it produces across sensors over time.
    """
    def __init__(
        self,
        zone_id: str,
        floor: int,
        start_offset_sec: float,      # Seconds from sim start until leak begins
        peak_severity: float = 1.0,   # 0–1, 1 = major burst
        growth_period_sec: float = 120.0,  # How fast the leak develops
        leak_type: str = "slow_seep",  # slow_seep | joint_crack | burst
    ):
        self.zone_id = zone_id
        self.floor = floor
        self.start = start_offset_sec
        self.peak = peak_severity
        self.growth = growth_period_sec
        self.type = leak_type
        self._started_at: Optional[float] = None

    def severity_at(self, sim_elapsed_sec: float) -> float:
        """Returns 0–1 severity at a given simulation elapsed time."""
        if sim_elapsed_sec < self.start:
            return 0.0
        elapsed_since_start = sim_elapsed_sec - self.start
        if self._started_at is None:
            self._started_at = sim_elapsed_sec

        if self.type == "burst":
            # Sudden jump to full severity
            return min(elapsed_since_start / 5.0, 1.0) * self.peak
        elif self.type == "joint_crack":
            # Sigmoid growth: gradual then accelerates
            t = elapsed_since_start / self.growth
            return (1 / (1 + math.exp(-8 * (t - 0.5)))) * self.peak
        else:  # slow_seep
            # Linear ramp over growth_period
            return min(elapsed_since_start / self.growth, 1.0) * self.peak

    def acoustic_freq_signature(self, severity: float) -> float:
        """
        Leak frequency signature in Hz.
        Small slow seeps: 300–500 Hz range.
        Major bursts: 800–2000 Hz.
        """
        if self.type == "burst":
            return 900 + 1100 * severity + random.gauss(0, 80)
        elif self.type == "joint_crack":
            return 350 + 500 * severity + random.gauss(0, 40)
        else:
            return 320 + 180 * severity + random.gauss(0, 25)


# ─────────────────────────── Single Zone Simulator ───────────────────────────

class ZoneSimulator:
    """Simulates one zone of a building with all sensor types."""

    def __init__(
        self,
        building_id: str,
        floor: int,
        zone: str,
        base_flow: float = 14.0,      # L/min at normal load
        base_pressure: float = 5.5,   # bar
        base_humidity: float = 45.0,  # %RH
        base_temp: float = 18.0,      # °C
    ):
        self.building_id = building_id
        self.floor = floor
        self.zone = zone
        self.base_flow = base_flow
        self.base_pressure = base_pressure
        self.base_humidity = base_humidity
        self.base_temp = base_temp

        self._active_leak: Optional[LeakScenario] = None
        self._sim_start = time.time()

        # Unique noise seed per zone
        random.seed(hash(f"{building_id}-{floor}-{zone}"))
        self._noise_phase = random.uniform(0, 2 * math.pi)

    def inject_leak(self, scenario: LeakScenario):
        self._active_leak = scenario
        logger.warning(f"[SIM] Leak injected — zone {self.zone} floor {self.floor} | type: {scenario.type}")

    def clear_leak(self):
        self._active_leak = None

    def _elapsed(self) -> float:
        return time.time() - self._sim_start

    def _leak_severity(self) -> float:
        if self._active_leak is None:
            return 0.0
        return self._active_leak.severity_at(self._elapsed())

    def generate_flow(self, now: datetime) -> SensorReading:
        profile = building_flow_profile(now.hour + now.minute / 60.0, now.weekday())
        sev = self._leak_severity()

        # Leak increases flow (water escaping)
        leak_flow_boost = sev * self.base_flow * 0.8
        noise = random.gauss(0, 0.4)
        value = self.base_flow * profile + leak_flow_boost + noise
        value = max(0.0, value)

        return SensorReading(
            building_id=self.building_id, floor=self.floor, zone=self.zone,
            sensor_id=f"{self.building_id}-F{self.floor}-{self.zone}-FLOW",
            sensor_type=SensorType.FLOW, value=round(value, 2), unit="L/min",
            timestamp=now,
        )

    def generate_pressure(self, now: datetime) -> SensorReading:
        sev = self._leak_severity()
        # Leak causes pressure drop
        leak_drop = sev * 2.8
        noise = random.gauss(0, 0.05)
        value = self.base_pressure - leak_drop + noise

        # Pre-failure: micro-fluctuations before visible drop
        pre_failure_noise = 0.0
        if sev > 0.05:
            pre_failure_noise = math.sin(self._elapsed() * 2.3) * 0.08 * sev

        value = max(0.2, value + pre_failure_noise)

        return SensorReading(
            building_id=self.building_id, floor=self.floor, zone=self.zone,
            sensor_id=f"{self.building_id}-F{self.floor}-{self.zone}-PRESS",
            sensor_type=SensorType.PRESSURE, value=round(value, 3), unit="bar",
            timestamp=now,
        )

    def generate_acoustic(self, now: datetime) -> SensorReading:
        sev = self._leak_severity()
        base_db = 35.0 + random.gauss(0, 2.0)

        if sev > 0 and self._active_leak is not None:
            # Leak frequency energy in the pipe
            freq_boost = sev * 55.0
            value = base_db + freq_boost
        else:
            # Normal pipe hum
            value = base_db + math.sin(self._elapsed() * 0.1 + self._noise_phase) * 3

        value = max(20.0, min(130.0, value + random.gauss(0, 1.5)))

        return SensorReading(
            building_id=self.building_id, floor=self.floor, zone=self.zone,
            sensor_id=f"{self.building_id}-F{self.floor}-{self.zone}-ACOU",
            sensor_type=SensorType.ACOUSTIC, value=round(value, 1), unit="dB",
            timestamp=now,
        )

    def generate_humidity(self, now: datetime) -> SensorReading:
        sev = self._leak_severity()
        # Humidity rises slowly as water escapes into the space
        # Slower sensor — lags real events by minutes
        lag_sev = sev * 0.4  # Slow response
        value = self.base_humidity + lag_sev * 35.0 + random.gauss(0, 0.8)
        value = max(15.0, min(99.0, value))

        return SensorReading(
            building_id=self.building_id, floor=self.floor, zone=self.zone,
            sensor_id=f"{self.building_id}-F{self.floor}-{self.zone}-HUM",
            sensor_type=SensorType.HUMIDITY, value=round(value, 1), unit="%RH",
            timestamp=now,
        )

    def generate_thermal(self, now: datetime) -> SensorReading:
        sev = self._leak_severity()
        # Cold water leak cools the pipe
        temp_drop = sev * 8.0 if sev > 0.1 else 0.0
        hour = now.hour
        # Pipe temp tracks ambient with lag
        ambient = 18.0 + 4.0 * math.sin(2 * math.pi * (hour - 6) / 24)
        value = self.base_temp + (ambient - self.base_temp) * 0.3 - temp_drop + random.gauss(0, 0.2)

        return SensorReading(
            building_id=self.building_id, floor=self.floor, zone=self.zone,
            sensor_id=f"{self.building_id}-F{self.floor}-{self.zone}-TEMP",
            sensor_type=SensorType.THERMAL, value=round(value, 2), unit="°C",
            timestamp=now,
        )

    def generate_all(self) -> List[SensorReading]:
        now = datetime.utcnow()
        return [
            self.generate_flow(now),
            self.generate_pressure(now),
            self.generate_acoustic(now),
            self.generate_humidity(now),
            self.generate_thermal(now),
        ]


# ─────────────────────────── Building Simulator ───────────────────────────

class BuildingSimulator:
    """
    Simulates an entire building with multiple zones.
    Feeds readings to a callback (e.g. the detection engine or MQTT).
    """

    def __init__(
        self,
        building_id: str,
        floors: int = 5,
        zones_per_floor: int = 2,
        on_reading: Optional[Callable[[SensorReading], None]] = None,
    ):
        self.building_id = building_id
        self.on_reading = on_reading
        self._running = False
        self._zones: Dict[str, ZoneSimulator] = {}

        for floor in range(1, floors + 1):
            for z_idx in range(zones_per_floor):
                zone = f"zone_{chr(65 + z_idx)}"  # zone_A, zone_B, ...
                key = f"F{floor}_{zone}"
                self._zones[key] = ZoneSimulator(
                    building_id=building_id,
                    floor=floor,
                    zone=zone,
                    base_flow=12.0 + random.uniform(-2, 4),
                    base_pressure=5.0 + random.uniform(-0.5, 1.0),
                )

        logger.info(f"[SIM] BuildingSimulator ready — {len(self._zones)} zones across {floors} floors")

    def inject_leak(self, floor: int, zone: str, **kwargs):
        key = f"F{floor}_{zone}"
        if key not in self._zones:
            logger.error(f"[SIM] Zone {key} not found")
            return
        scenario = LeakScenario(zone_id=zone, floor=floor, **kwargs)
        self._zones[key].inject_leak(scenario)

    def clear_leak(self, floor: int, zone: str):
        key = f"F{floor}_{zone}"
        if key in self._zones:
            self._zones[key].clear_leak()

    async def run(self, tick_interval_sec: float = 1.0):
        """
        Main simulation loop. Generates readings at tick_interval_sec intervals.
        Calls on_reading callback for each SensorReading produced.
        """
        self._running = True
        logger.info(f"[SIM] Starting simulation loop — {tick_interval_sec}s tick")

        while self._running:
            tick_start = time.monotonic()

            for zone_sim in self._zones.values():
                readings = zone_sim.generate_all()
                for r in readings:
                    if self.on_reading:
                        self.on_reading(r)

            elapsed = time.monotonic() - tick_start
            sleep_time = max(0.0, tick_interval_sec - elapsed)
            await asyncio.sleep(sleep_time)

    def stop(self):
        self._running = False
        logger.info("[SIM] Simulation stopped")

    def get_zone_status(self) -> Dict[str, dict]:
        """Summary of leak severity per zone — useful for dashboard."""
        return {
            key: {
                "floor": sim.floor,
                "zone": sim.zone,
                "leak_severity": sim._leak_severity(),
                "has_active_leak": sim._active_leak is not None,
            }
            for key, sim in self._zones.items()
        }


# ─────────────────────────── CLI Demo ───────────────────────────

if __name__ == "__main__":
    import sys
    from rich.console import Console
    from rich.table import Table
    from rich.live import Live

    console = Console()

    readings_buf: List[SensorReading] = []
    def collect(r: SensorReading):
        readings_buf.append(r)

    sim = BuildingSimulator("DEMO-001", floors=3, zones_per_floor=2, on_reading=collect)

    async def main():
        # Start sim in background
        sim_task = asyncio.create_task(sim.run(tick_interval_sec=1.0))

        # Inject a slow seep on floor 2, zone B after 10 seconds
        await asyncio.sleep(10)
        console.print("\n[bold yellow]⚠ Injecting slow seep — Floor 2, Zone B[/]")
        sim.inject_leak(floor=2, zone="zone_B",
                        start_offset_sec=0,
                        peak_severity=0.9,
                        growth_period_sec=30.0,
                        leak_type="slow_seep")

        await asyncio.sleep(60)
        sim.stop()

    asyncio.run(main())
