from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Literal

from domain.actions import AgentAction


LeafColor = Literal["Green", "Yellow", "Stained"]
SoilHumidity = Literal["low", "medium", "high"]
PlantSize = Literal["small", "medium", "large"]
Diagnosis = Literal["Healthy", "Thirsty", "Sick"]

LEAF_COLORS: list[LeafColor] = ["Green", "Yellow", "Stained"]
SOIL_HUMIDITY: list[SoilHumidity] = ["low", "medium", "high"]
PLANT_SIZE: list[PlantSize] = ["small", "medium", "large"]
DIAGNOSIS: list[Diagnosis] = ["Healthy", "Thirsty", "Sick"]


@dataclass(slots=True)
class Plant:
    color: LeafColor
    humidity: SoilHumidity
    size: PlantSize
    Diagnosis: Diagnosis

    was_treated: bool = False
    received_action: AgentAction | None = None

    def sensors(self) -> dict[str, str]:
        return {
            "color": self.color,
            "humidity": self.humidity,
            "size": self.size,
        }

    def record_action(self, action: AgentAction) -> None:
        self.was_treated = True
        self.received_action = action


def generate_random_plant(rng: Random | None = None) -> Plant:
    rng = rng or Random()

    real_diagnosis: Diagnosis = rng.choice(DIAGNOSIS)

    match real_diagnosis:
        case "Healthy":
            color = rng.choices(
                LEAF_COLORS,
                weights=[0.80, 0.15, 0.05],
                k=1,
            )[0]
            humidity = rng.choices(
                SOIL_HUMIDITY,
                weights=[0.10, 0.45, 0.45],
                k=1,
            )[0]
            size = rng.choices(
                PLANT_SIZE,
                weights=[0.10, 0.45, 0.45],
                k=1,
            )[0]

        case "Thirsty":
            color = rng.choices(
                LEAF_COLORS,
                weights=[0.20, 0.70, 0.10],
                k=1,
            )[0]
            humidity = rng.choices(
                SOIL_HUMIDITY,
                weights=[0.85, 0.10, 0.05],
                k=1,
            )[0]
            size = rng.choices(
                PLANT_SIZE,
                weights=[0.45, 0.40, 0.15],
                k=1,
            )[0]

        case "Sick":
            color = rng.choices(
                LEAF_COLORS,
                weights=[0.10, 0.20, 0.70],
                k=1,
            )[0]
            humidity = rng.choices(
                SOIL_HUMIDITY,
                weights=[0.25, 0.45, 0.30],
                k=1,
            )[0]
            size = rng.choices(
                PLANT_SIZE,
                weights=[0.55, 0.35, 0.10],
                k=1,
            )[0]

    return Plant(
        color=color,
        humidity=humidity,
        size=size,
        Diagnosis=real_diagnosis,
    )