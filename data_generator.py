"""Generate a reproducible synthetic industrial sensor dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def generate_sensor_data(
    rows: int = 10_000, machine_count: int = 100, random_state: int = 42
) -> pd.DataFrame:
    """Return sensor readings for a fleet, with failures concentrated in risky readings."""
    if rows < 1 or machine_count < 1:
        raise ValueError("rows and machine_count must both be positive")

    rng = np.random.default_rng(random_state)
    machine_indices = np.arange(rows) % machine_count
    readings_per_machine = np.bincount(machine_indices, minlength=machine_count)
    timestamps = np.empty(rows, dtype="datetime64[ns]")
    operating_hours = np.empty(rows)
    machine_effects = rng.normal(0, 1, size=(machine_count, 3))

    for machine_index, count in enumerate(readings_per_machine):
        indices = np.flatnonzero(machine_indices == machine_index)
        timestamps[indices] = (
            np.datetime64("2025-01-01")
            + np.arange(count).astype("timedelta64[h]")
        )
        operating_hours[indices] = np.linspace(300, 12_000, count) + rng.normal(
            0, 180, count
        )

    age = np.clip(operating_hours / 12_000, 0, 1)
    temperature = (
        64
        + 9 * age
        + machine_effects[machine_indices, 0]
        + rng.normal(0, 5, rows)
    )
    vibration = (
        3.1
        + 1.25 * age
        + machine_effects[machine_indices, 1] * 0.35
        + rng.normal(0, 0.85, rows)
    )
    pressure = (
        7.8
        - 0.9 * age
        + machine_effects[machine_indices, 2] * 0.2
        + rng.normal(0, 0.55, rows)
    )
    rotational_speed = np.clip(rng.normal(1_500, 140, rows), 900, 2_100)

    risk_score = (
        (temperature - 70) / 8
        + (vibration - 3.5) / 1.3
        + (6.8 - pressure) / 0.8
        + (operating_hours - 8_000) / 3_500
        + rng.normal(0, 0.9, rows)
    )
    failure_count = max(1, round(rows * 0.065)) if rows >= 20 else 0
    failure = np.zeros(rows, dtype=np.int8)
    if failure_count:
        failure[np.argpartition(risk_score, -failure_count)[-failure_count:]] = 1

    return pd.DataFrame(
        {
            "machine_id": [f"M-{index + 1:03d}" for index in machine_indices],
            "timestamp": pd.to_datetime(timestamps),
            "temperature_C": temperature,
            "vibration_mms": vibration,
            "pressure_bar": pressure,
            "rotational_speed_rpm": rotational_speed,
            "operating_hours": np.clip(operating_hours, 0, None),
            "failure": failure,
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=10_000)
    parser.add_argument("--output", type=Path, default=Path("sensor_data.csv"))
    args = parser.parse_args()

    data = generate_sensor_data(rows=args.rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False)
    print(f"Generated {len(data):,} readings in {args.output}")
    print(f"Failure rate: {data['failure'].mean():.1%}")


if __name__ == "__main__":
    main()
