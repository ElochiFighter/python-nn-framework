"""Train the framework to estimate reported transistor process-node sizes."""

import argparse
import math
import random

import matplotlib.pyplot as plt

from nnframework import core


# Approximate reported process-node sizes in nanometers. These are marketing
# node labels, not measurements of individual transistor gate lengths.
DATA = [
    (1971, 10000),
    (1974, 6000),
    (1978, 3000),
    (1982, 1500),
    (1985, 1000),
    (1989, 800),
    (1993, 600),
    (1997, 350),
    (1999, 250),
    (2001, 180),
    (2003, 130),
    (2005, 90),
    (2007, 65),
    (2009, 45),
    (2011, 32),
    (2014, 22),
    (2016, 14),
    (2018, 10),
    (2020, 7),
    (2022, 5),
    (2024, 3),
]

RANDOM_SEED = 42
TRAIN_RATIO = 0.8
EPOCHS = 10000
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
        function=None,
    )
    return core.NeuralNetwork(
        inputs=[0.0],
        layers=[hidden_layer, output_layer],
        loss_function="mean_squared_error",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--year",
        type=int,
        default=2025,
        help="year to estimate (default: 2025)",
    )
    args = parser.parse_args()

    years = [year for year, _ in DATA]
    sizes_nm = [size for _, size in DATA]
    log_sizes = [math.log(size) for size in sizes_nm]

    year_mean = sum(years) / len(years)
    year_std = math.sqrt(sum((year - year_mean) ** 2 for year in years) / len(years))
    log_size_mean = sum(log_sizes) / len(log_sizes)
    log_size_std = math.sqrt(
        sum((size - log_size_mean) ** 2 for size in log_sizes) / len(log_sizes)
    )

    # Fit log(size) against year so the comparison curve is exponential.
    year_center = sum(years) / len(years)
    log_size_center = sum(log_sizes) / len(log_sizes)
    exponential_slope = sum(
        (year - year_center) * (log_size - log_size_center)
        for year, log_size in zip(years, log_sizes)
    ) / sum((year - year_center) ** 2 for year in years)
    exponential_intercept = log_size_center - exponential_slope * year_center

    def exponential_trend(year: float) -> float:
        return math.exp(exponential_intercept + exponential_slope * year)

    def normalize_year(year: float) -> list[float]:
        return [(year - year_mean) / year_std]

    def normalize_log_size(size: float) -> float:
        return (math.log(size) - log_size_mean) / log_size_std

    def denormalize_log_size(value: float) -> float:
        return math.exp(value * log_size_std + log_size_mean)

    indices = list(range(len(DATA)))
    random.Random(RANDOM_SEED).shuffle(indices)
    split_index = int(len(indices) * TRAIN_RATIO)
    train_indices = indices[:split_index]
    test_indices = indices[split_index:]

    network = build_network()
    training_data = [
        (normalize_year(years[i]), [normalize_log_size(sizes_nm[i])])
        for i in train_indices
    ]

    for epoch in range(EPOCHS):
        random.shuffle(training_data)
        for inputs, target in training_data:
            network.inputs = inputs
            network.train_step(target, LEARNING_RATE)

        if epoch == 0 or (epoch + 1) % 500 == 0:
            squared_error = sum(
                (network.predict(inputs)[0] - target[0]) ** 2
                for inputs, target in training_data
            ) / len(training_data)
            print(f"Epoch {epoch + 1:4d} | training MSE: {squared_error:.4f}")

    def predict_size(year: float) -> float:
        normalized_prediction = network.predict(normalize_year(year))[0]
        return denormalize_log_size(normalized_prediction)

    test_predictions = [predict_size(years[i]) for i in test_indices]
    test_actual = [sizes_nm[i] for i in test_indices]
    mae = sum(
        abs(prediction - actual)
        for prediction, actual in zip(test_predictions, test_actual)
    ) / len(test_actual)
    print(f"\nHeld-out MAE: {mae:.2f} nm")
    print(f"Estimated process node in {args.year}: {predict_size(args.year):.2f} nm")
    half_life = math.log(2) / -exponential_slope
    print(f"Historical exponential trend: size halves about every {half_life:.1f} years")
    print("Predictions are illustrative estimates from a small historical dataset.")

    plot_years = list(range(min(min(years), args.year), max(max(years), args.year) + 1))
    plot_sizes = [predict_size(year) for year in plot_years]
    trend_sizes = [exponential_trend(year) for year in plot_years]

    train_years = [years[i] for i in train_indices]
    train_sizes = [sizes_nm[i] for i in train_indices]
    test_years = [years[i] for i in test_indices]

    plt.figure(figsize=(10, 6))
    plt.scatter(train_years, train_sizes, label="Training data", color="steelblue")
    plt.scatter(
        test_years,
        test_actual,
        label="Held-out data",
        color="darkorange",
        marker="x",
        s=65,
    )
    plt.plot(plot_years, plot_sizes, label="Neural-network prediction", color="seagreen")
    plt.plot(
        plot_years,
        trend_sizes,
        label=f"Moore's-law-style exponential trend (~{half_life:.1f}-year halving)",
        color="mediumpurple",
        linestyle="--",
    )
    if args.year < min(years) or args.year > max(years):
        boundary_year = min(years) if args.year < min(years) else max(years)
        plt.axvline(
            boundary_year,
            color="gray",
            linestyle=":",
            label="Extrapolation begins",
        )
    plt.scatter(
        [args.year],
        [predict_size(args.year)],
        color="crimson",
        label=f"{args.year} estimate",
        zorder=3,
    )

    plt.xlabel("Year")
    plt.ylabel("Reported process-node size (nm)")
    plt.title("Transistor process-node size over time (linear scale)")
    plt.grid(True, linestyle=":", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
