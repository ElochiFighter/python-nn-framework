"""Train the framework to estimate exam scores from study hours."""

import math
import random

import matplotlib.pyplot as plt

from nnframework import core


# Illustrative study-hour and exam-score observations.
DATA = [
    (0.5, 28),
    (1.0, 35),
    (1.5, 41),
    (2.0, 44),
    (2.5, 51),
    (3.0, 56),
    (3.5, 59),
    (4.0, 63),
    (4.5, 68),
    (5.0, 70),
    (5.5, 73),
    (6.0, 78),
    (6.5, 80),
    (7.0, 83),
    (7.5, 87),
    (8.0, 89),
    (8.5, 92),
    (9.0, 94),
    (9.5, 96),
    (10.0, 98),
]

RANDOM_SEED = 42
TRAIN_RATIO = 0.8
EPOCHS = 5000
LEARNING_RATE = 0.01


def build_network() -> core.NeuralNetwork:
    random.seed(RANDOM_SEED)

    hidden_layer = core.Layer(
        [
            core.Neuron([random.gauss(0, math.sqrt(2.0))], 0.0)
            for _ in range(8)
        ],
        function="ReLU",
    )
    output_layer = core.Layer(
        [core.Neuron([random.gauss(0, math.sqrt(2.0 / 8)) for _ in range(8)], 0.0)],
        function="Sigmoid",
    )
    return core.NeuralNetwork(
        inputs=[0.0],
        layers=[hidden_layer, output_layer],
        loss_function="mean_squared_error",
    )


def main() -> None:
    hours = [study_hours for study_hours, _ in DATA]
    scores = [score for _, score in DATA]
    hours_mean = sum(hours) / len(hours)
    hours_std = math.sqrt(
        sum((value - hours_mean) ** 2 for value in hours) / len(hours)
    )

    def normalize_hours(value: float) -> list[float]:
        return [(value - hours_mean) / hours_std]

    indices = list(range(len(DATA)))
    random.Random(RANDOM_SEED).shuffle(indices)
    split_index = int(len(indices) * TRAIN_RATIO)
    train_indices = indices[:split_index]
    test_indices = indices[split_index:]

    network = build_network()
    training_data = [
        (normalize_hours(hours[i]), [scores[i] / 100])
        for i in train_indices
    ]

    for epoch in range(EPOCHS):
        random.shuffle(training_data)
        for inputs, target in training_data:
            network.inputs = inputs
            network.train_step(target, LEARNING_RATE)

        if epoch == 0 or (epoch + 1) % 1000 == 0:
            mse = sum(
                (network.predict(inputs)[0] - target[0]) ** 2
                for inputs, target in training_data
            ) / len(training_data)
            print(f"Epoch {epoch + 1:4d} | training MSE: {mse:.5f}")

    def predict_score(study_hours: float) -> float:
        return network.predict(normalize_hours(study_hours))[0] * 100

    test_predictions = [predict_score(hours[i]) for i in test_indices]
    test_actual = [scores[i] for i in test_indices]
    mae = sum(
        abs(prediction - actual)
        for prediction, actual in zip(test_predictions, test_actual)
    ) / len(test_actual)
    print(f"\nHeld-out MAE: {mae:.2f} points")
    print(f"Estimated score after 6 hours of study: {predict_score(6):.1f}/100")

    plot_hours = [step / 10 for step in range(0, 101)]
    plot_scores = [predict_score(value) for value in plot_hours]
    train_hours = [hours[i] for i in train_indices]
    train_scores = [scores[i] for i in train_indices]
    test_hours = [hours[i] for i in test_indices]

    plt.figure(figsize=(9, 6))
    plt.scatter(train_hours, train_scores, label="Training data", color="steelblue")
    plt.scatter(
        test_hours,
        test_actual,
        label="Held-out data",
        color="darkorange",
        marker="x",
        s=65,
    )
    plt.plot(
        plot_hours,
        plot_scores,
        label="Neural-network prediction",
        color="seagreen",
    )
    plt.scatter(
        [6],
        [predict_score(6)],
        label="6-hour estimate",
        color="crimson",
        zorder=3,
    )
    plt.xlabel("Study hours")
    plt.ylabel("Exam score (out of 100)")
    plt.title("Exam-score estimate from study hours")
    plt.xlim(0, 10)
    plt.ylim(0, 100)
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
