from pathlib import Path

from agents.agricultor import AgentResources, FarmerAgent
from dataset.generate_dataset import generate_dataset
from environment.greenhouse import Greenhouse
from models.naive_bayes_model import NaiveBayesPlantModel


DATASET_PATH = Path("dataset/dataset_plants.csv")
MODEL_PATH = Path("models/naive_bayes_model.pkl")


def main() -> None:
    print("Generating dataset...")
    dataset_path = generate_dataset(
        output_path=DATASET_PATH,
        amount=120,
        seed=42,
    )

    print(f"Dataset generated at: {dataset_path}")

    print()
    print("Training Naive Bayes model...")

    model = NaiveBayesPlantModel()
    evaluation = model.train(dataset_path)

    print(f"Model accuracy: {evaluation.accuracy:.2%}")
    print()
    print("Classification report:")
    print(evaluation.report)

    saved_model_path = model.save(MODEL_PATH)
    print(f"Model saved at: {saved_model_path}")

    print()
    print("Creating greenhouse...")

    greenhouse = Greenhouse(
        lines=5,
        rows=5,
        seed=7,
    )

    print("Greenhouse map using real diagnoses:")
    greenhouse.print_map()

    print()
    print("Greenhouse real summary:")
    print(greenhouse.summary())

    print()
    print("Running autonomous farmer agent...")

    agent = FarmerAgent(
        model=model,
        resources=AgentResources(
            water=8,
            pesticide=6,
            battery=25,
        ),
    )

    agent.run(greenhouse)

    print()
    print("Agent execution logs:")

    for log in agent.logs:
        print(
            f"Position=({log.position.line}, {log.position.row}) | "
            f"Sensors={log.sensors} | "
            f"Real={log.real_diagnosis} | "
            f"Predicted={log.predicted_diagnosis} | "
            f"Chosen={log.chosen_action} | "
            f"Executed={log.executed_action} | "
            f"Water={log.remaining_water} | "
            f"Pesticide={log.remaining_pesticide} | "
            f"Battery={log.remaining_battery}"
        )

    print()
    print("Agent summary:")
    print(f"Greenhouse prediction accuracy: {agent.prediction_accuracy():.2%}")
    print(f"Executed actions: {agent.count_actions()}")

    print()
    print("Final resources:")
    print(f"Water: {agent.resources.water}")
    print(f"Pesticide: {agent.resources.pesticide}")
    print(f"Battery: {agent.resources.battery}")

    print()
    print("Misclassified cases:")

    misclassified = agent.misclassified_cases()

    if not misclassified:
        print("No misclassified cases found in this greenhouse.")
    else:
        for log in misclassified:
            print(
                f"Position=({log.position.line}, {log.position.row}) | "
                f"Sensors={log.sensors} | "
                f"Real={log.real_diagnosis} | "
                f"Predicted={log.predicted_diagnosis} | "
                f"Executed={log.executed_action}"
            )


if __name__ == "__main__":
    main()