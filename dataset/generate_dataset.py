from __future__ import annotations

import csv
from pathlib import Path
from random import Random

from environment.plant import generate_random_plant


DATASET_COLUMNS = ["color", "humidity", "size", "Diagnosis"]


def generate_dataset(
    output_path: str | Path = "dataset/dataset_plants.csv",
    amount: int = 100,
    seed: int | None = 42,
) -> Path:
    if amount <= 0:
        raise ValueError("Dataset amount must be greater than zero.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    rng = Random(seed)

    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=DATASET_COLUMNS)
        writer.writeheader()

        for _ in range(amount):
            plant = generate_random_plant(rng)

            writer.writerow(
                {
                    "color": plant.color,
                    "humidity": plant.humidity,
                    "size": plant.size,
                    "Diagnosis": plant.Diagnosis,
                }
            )

    return output_path
