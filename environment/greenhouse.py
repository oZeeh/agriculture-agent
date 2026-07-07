from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Iterator

from environment.plant import Plant, generate_random_plant


@dataclass(frozen=True, slots=True)
class Position:
    line: int
    row: int


class Greenhouse:
    def __init__(
        self,
        lines: int = 5,
        rows: int = 5,
        seed: int | None = None,
    ) -> None:
        if lines <= 0:
            raise ValueError("Lines must be greater than zero.")

        if rows <= 0:
            raise ValueError("Rows must be greater than zero.")

        self.lines = lines
        self.rows = rows
        self._rng = Random(seed)
        self._matrix: list[list[Plant]] = self._generate_matrix()

    def _generate_matrix(self) -> list[list[Plant]]:
        return [
            [generate_random_plant(self._rng) for _ in range(self.rows)]
            for _ in range(self.lines)
        ]

    def get_plant(self, position: Position) -> Plant:
        self._validate_position(position)
        return self._matrix[position.line][position.row]

    def iter_plants(self) -> Iterator[tuple[Position, Plant]]:
        for line in range(self.lines):
            for row in range(self.rows):
                position = Position(line=line, row=row)
                yield position, self.get_plant(position)

    def summary(self) -> dict[str, int]:
        result = {
            "Healthy": 0,
            "Thirsty": 0,
            "Sick": 0,
        }

        for _, plant in self.iter_plants():
            result[plant.Diagnosis] += 1

        return result

    def print_map(self) -> None:
        symbols = {
            "Healthy": "H",
            "Thirsty": "T",
            "Sick": "S",
        }

        for line in self._matrix:
            values = [symbols[plant.Diagnosis] for plant in line]
            print(" ".join(values))

    def _validate_position(self, position: Position) -> None:
        invalid_line = position.line < 0 or position.line >= self.lines
        invalid_row = position.row < 0 or position.row >= self.rows

        if invalid_line or invalid_row:
            raise IndexError(
                f"Invalid position: line={position.line}, row={position.row}"
            )
