from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

from domain.actions import AgentAction
from environment.greenhouse import Greenhouse, Position
from environment.plant import Diagnosis, Plant


class PlantDiagnosisModel(Protocol):
    def predict(self, sensors: dict[str, str]) -> Diagnosis:
        ...


@dataclass(slots=True)
class AgentResources:
    water: int
    pesticide: int
    battery: int


@dataclass(slots=True)
class AgentLog:
    position: Position
    sensors: dict[str, str]
    real_diagnosis: Diagnosis
    predicted_diagnosis: Diagnosis
    chosen_action: AgentAction
    executed_action: AgentAction
    remaining_water: int
    remaining_pesticide: int
    remaining_battery: int


@dataclass(slots=True)
class FarmerAgent:
    model: PlantDiagnosisModel
    resources: AgentResources
    logs: list[AgentLog] = field(default_factory=list)

    def run(self, greenhouse: Greenhouse) -> None:
        for position, plant in greenhouse.iter_plants():
            if self.resources.battery <= 0:
                print("Agent stopped: battery depleted.")
                break

            sensors = plant.sensors()

            predicted_diagnosis = self.model.predict(sensors)

            chosen_action = self.decide_action(predicted_diagnosis)
            executed_action = self.execute_action(plant, chosen_action)

            self.resources.battery -= 1

            self.logs.append(
                AgentLog(
                    position=position,
                    sensors=sensors,
                    real_diagnosis=plant.Diagnosis,
                    predicted_diagnosis=predicted_diagnosis,
                    chosen_action=chosen_action,
                    executed_action=executed_action,
                    remaining_water=self.resources.water,
                    remaining_pesticide=self.resources.pesticide,
                    remaining_battery=self.resources.battery,
                )
            )

    def decide_action(self, Diagnosis: Diagnosis) -> AgentAction:
        match Diagnosis:
            case "Healthy":
                return AgentAction.IGNORE
            case "Thirsty":
                return AgentAction.WATER
            case "Sick":
                return AgentAction.APPLY_PESTICIDE

    def execute_action(self, plant: Plant, action: AgentAction) -> AgentAction:
        match action:
            case AgentAction.IGNORE:
                plant.record_action(AgentAction.IGNORE)
                return AgentAction.IGNORE

            case AgentAction.WATER:
                if self.resources.water <= 0:
                    plant.record_action(AgentAction.NO_RESOURCE)
                    return AgentAction.NO_RESOURCE

                self.resources.water -= 1
                plant.record_action(AgentAction.WATER)
                return AgentAction.WATER

            case AgentAction.APPLY_PESTICIDE:
                if self.resources.pesticide <= 0:
                    plant.record_action(AgentAction.NO_RESOURCE)
                    return AgentAction.NO_RESOURCE

                self.resources.pesticide -= 1
                plant.record_action(AgentAction.APPLY_PESTICIDE)
                return AgentAction.APPLY_PESTICIDE

            case _:
                plant.record_action(AgentAction.STOP)
                return AgentAction.STOP

    def prediction_accuracy(self) -> float:
        if not self.logs:
            return 0.0

        correct_predictions = sum(
            log.real_diagnosis == log.predicted_diagnosis
            for log in self.logs
        )

        return correct_predictions / len(self.logs)

    def count_actions(self) -> dict[str, int]:
        result: dict[str, int] = {}

        for log in self.logs:
            action = str(log.executed_action)
            result[action] = result.get(action, 0) + 1

        return result

    def misclassified_cases(self) -> list[AgentLog]:
        return [
            log
            for log in self.logs
            if log.real_diagnosis != log.predicted_diagnosis
        ]