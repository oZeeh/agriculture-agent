from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

from environment.plant import (
    DIAGNOSIS,
    LEAF_COLORS,
    PLANT_SIZE,
    SOIL_HUMIDITY,
    Diagnosis,
)

FEATURE_COLUMNS = ["color", "humidity", "size"]
TARGET_COLUMN = "Diagnosis"

@dataclass(slots=True)
class ModelEvaluation:
    accuracy: float
    report: str


class NaiveBayesPlantModel:
    def __init__(self) -> None:
        self.feature_encoder = OrdinalEncoder(
            categories=[
                LEAF_COLORS,
                SOIL_HUMIDITY,
                PLANT_SIZE,
            ]
        )
        self.label_encoder = LabelEncoder()
        self.classifier = CategoricalNB(alpha=1.0)
        self._is_trained = False

    def train(
        self,
        dataset_path: str | Path,
        test_size: float = 0.2,
        seed: int = 42,
    ) -> ModelEvaluation:
        dataset_path = Path(dataset_path)

        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

        data = pd.read_csv(dataset_path)

        self._validate_dataset(data)

        x = data[FEATURE_COLUMNS]
        y = data[TARGET_COLUMN]

        x_train, x_test, y_train, y_test = train_test_split(
            x,
            y,
            test_size=test_size,
            random_state=seed,
            stratify=y,
        )

        x_train_encoded = self.feature_encoder.fit_transform(x_train)
        x_test_encoded = self.feature_encoder.transform(x_test)

        y_train_encoded = self.label_encoder.fit_transform(y_train)

        self.classifier.fit(x_train_encoded, y_train_encoded)
        self._is_trained = True

        predicted_encoded = self.classifier.predict(x_test_encoded)
        predicted_labels = self.label_encoder.inverse_transform(predicted_encoded)

        accuracy = accuracy_score(y_test, predicted_labels)

        report = classification_report(
            y_test,
            predicted_labels,
            zero_division=0,
        )

        return ModelEvaluation(
            accuracy=accuracy,
            report=report,
        )

    def predict(self, sensors: dict[str, str]) -> Diagnosis:
        self._ensure_trained()

        sample = pd.DataFrame(
            [
                {
                    "color": sensors["color"],
                    "humidity": sensors["humidity"],
                    "size": sensors["size"],
                }
            ]
        )

        encoded_sample = self.feature_encoder.transform(sample[FEATURE_COLUMNS])
        prediction_encoded = self.classifier.predict(encoded_sample)

        prediction = self.label_encoder.inverse_transform(prediction_encoded)[0]

        return cast(Diagnosis, prediction)

    def predict_probabilities(self, sensors: dict[str, str]) -> dict[Diagnosis, float]:
        self._ensure_trained()

        sample = pd.DataFrame(
            [
                {
                    "color": sensors["color"],
                    "humidity": sensors["humidity"],
                    "size": sensors["size"],
                }
            ]
        )

        encoded_sample = self.feature_encoder.transform(sample[FEATURE_COLUMNS])
        probabilities = self.classifier.predict_proba(encoded_sample)[0]

        classes = self.label_encoder.inverse_transform(self.classifier.classes_)

        return {
            cast(Diagnosis, Diagnosis): float(probability)
            for Diagnosis, probability in zip(classes, probabilities)
        }

    def save(self, output_path: str | Path) -> Path:
        self._ensure_trained()

        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            {
                "feature_encoder": self.feature_encoder,
                "label_encoder": self.label_encoder,
                "classifier": self.classifier,
                "is_trained": self._is_trained,
            },
            output_path,
        )

        return output_path

    @classmethod
    def load(cls, model_path: str | Path) -> NaiveBayesPlantModel:
        model_path = Path(model_path)

        if not model_path.exists():
            raise FileNotFoundError(f"Model not found: {model_path}")

        payload = joblib.load(model_path)

        instance = cls()
        instance.feature_encoder = payload["feature_encoder"]
        instance.label_encoder = payload["label_encoder"]
        instance.classifier = payload["classifier"]
        instance._is_trained = payload["is_trained"]

        return instance

    def _validate_dataset(self, data: pd.DataFrame) -> None:
        missing_columns = set(FEATURE_COLUMNS + [TARGET_COLUMN]) - set(data.columns)

        if missing_columns:
            raise ValueError(f"Dataset is missing columns: {missing_columns}")

        invalid_diagnoses = set(data[TARGET_COLUMN]) - set(DIAGNOSIS)

        if invalid_diagnoses:
            raise ValueError(f"Invalid diagnoses found: {invalid_diagnoses}")

    def _ensure_trained(self) -> None:
        if not self._is_trained:
            raise RuntimeError("Naive Bayes model must be trained before prediction.")
