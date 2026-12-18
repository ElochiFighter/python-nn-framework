"""Plot reported aggravated-assault offenses and forecast from the supplied CSV."""

import csv
import math
import random
from datetime import date
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from nnframework import core


DATA_PATH = (
    Path(__file__).parent
    / "data"
    / "Aggravated Assault Reported in the United States_12-18-2026.csv"
)
MIN_COVERAGE_PERCENT = 85.0
FORECAST_MONTHS = 12
HOLDOUT_MONTHS = 12
EPOCHS = 3000
LEARNING_RATE = 0.005
RANDOM_SEED = 42


def load_data():
    with DATA_PATH.open(encoding="utf-8-sig", newline="") as csv_file:
        rows = list(csv.DictReader(csv_file))

    offenses_row = next(
        row for row in rows if row["Series"] == "United States Offenses"
    )
    coverage_row = next(
        row
        for row in rows
        if row["Series"] == "United States Percent of Population Coverage"
    )

    observations = []
    for column, offense_value in offenses_row.items():
        if column == "Series":
            continue
        month, year = (int(part) for part in column.split("-"))
        observations.append(
            {
                "date": date(year, month, 1),
                "offenses": float(offense_value),
                "coverage": float(coverage_row[column]),
            }
        )
    return observations


def next_month(month: date) -> date:
    if month.month == 12:
        return date(month.year + 1, 1, 1)
    return date(month.year, month.month + 1, 1)


def build_network() -> core.NeuralNetwork:
    random.seed(RANDOM_SEED)
    hidden_layer = core.Layer(
        [
            core.Neuron(
                [random.gauss(0, math.sqrt(2.0 / 3)) for _ in range(3)],
                0.0,
            )
            for _ in range(12)
        ],
        function="ReLU",
    )
    output_layer = core.Layer(
        [core.Neuron([random.gauss(0, math.sqrt(2.0 / 12)) for _ in range(12)], 0.0)],
        function=None,
    )
    return core.NeuralNetwork(
        inputs=[0.0, 0.0, 0.0],
        layers=[hidden_layer, output_layer],
        loss_function="mean_squared_error",
    )


def make_features(month: date, time_mean: float, time_std: float) -> list[float]:
    month_angle = 2 * math.pi * (month.month - 1) / 12
    month_index = month.year * 12 + month.month - 1
    return [
        (month_index - time_mean) / time_std,
        math.sin(month_angle),
        math.cos(month_angle),
    ]


def fit_model(observations):
    month_indices = [
        item["date"].year * 12 + item["date"].month - 1 for item in observations
    ]
    offense_values = [item["offenses"] for item in observations]
    time_mean = sum(month_indices) / len(month_indices)
    time_std = math.sqrt(
        sum((value - time_mean) ** 2 for value in month_indices) / len(month_indices)
    )
    offense_mean = sum(offense_values) / len(offense_values)
    offense_std = math.sqrt(
        sum((value - offense_mean) ** 2 for value in offense_values)
        / len(offense_values)
    )

    def normalize_target(value: float) -> float:
        return (value - offense_mean) / offense_std

    def predict(month: date) -> float:
        network_input = make_features(month, time_mean, time_std)
        normalized = network.predict(network_input)[0]
        return max(0.0, normalized * offense_std + offense_mean)

    network = build_network()
    training_data = [
        (
            make_features(item["date"], time_mean, time_std),
            [normalize_target(item["offenses"])],
        )
        for item in observations
    ]

    for _ in range(EPOCHS):
        random.shuffle(training_data)
        for network_input, target in training_data:
            network.inputs = network_input
            network.train_step(target, LEARNING_RATE)

    return predict


def main() -> None:
    observations = load_data()
    high_coverage = [
        item for item in observations if item["coverage"] >= MIN_COVERAGE_PERCENT
    ]
    low_coverage = [
        item for item in observations if item["coverage"] < MIN_COVERAGE_PERCENT
    ]
    if len(high_coverage) <= HOLDOUT_MONTHS:
        raise ValueError(
            f"Need more than {HOLDOUT_MONTHS} months with at least "
            f"{MIN_COVERAGE_PERCENT:.0f}% population coverage to train and evaluate."
        )

    split_index = len(high_coverage) - HOLDOUT_MONTHS
    training_observations = high_coverage[:split_index]
    test_observations = high_coverage[split_index:]
    validation_model = fit_model(training_observations)
    test_predictions = [
        validation_model(item["date"]) for item in test_observations
    ]
    test_mae = sum(
        abs(prediction - item["offenses"])
        for prediction, item in zip(test_predictions, test_observations)
    ) / len(test_observations)

    model = fit_model(high_coverage)
    last_training_month = high_coverage[-1]["date"]
    last_csv_month = observations[-1]["date"]
    forecast_dates = []
    forecast_month = next_month(last_csv_month)
    for _ in range(FORECAST_MONTHS):
        forecast_dates.append(forecast_month)
        forecast_month = next_month(forecast_month)
    forecast_counts = [model(month) for month in forecast_dates]
    model_dates = []
    model_month = next_month(last_training_month)
    while model_month <= forecast_dates[-1]:
        model_dates.append(model_month)
        model_month = next_month(model_month)
    model_counts = [model(month) for month in model_dates]

    print(f"CSV observations: {len(observations)} months")
    print(
        f"Training data: {len(high_coverage)} months with at least "
        f"{MIN_COVERAGE_PERCENT:.0f}% population coverage "
        f"(through {last_training_month:%b %Y})"
    )
    print(f"Chronological {HOLDOUT_MONTHS}-month test MAE: {test_mae:,.0f} offenses")
    print("Forecast is for reported monthly offenses, not the true national total.")
    print(
        f"Forecast months after the last CSV month ({last_csv_month:%b %Y}) "
        "(illustrative; reporting coverage may change):"
    )
    for month, count in zip(forecast_dates, forecast_counts):
        print(f"  {month:%b %Y}: {count:,.0f}")

    fig, (offense_axis, coverage_axis) = plt.subplots(
        2,
        1,
        figsize=(11, 8),
        sharex=True,
        gridspec_kw={"height_ratios": [3, 1]},
    )
    reliable_dates = [item["date"] for item in high_coverage]
    reliable_counts = [item["offenses"] for item in high_coverage]
    offense_axis.plot(
        reliable_dates,
        reliable_counts,
        marker=".",
        markersize=4,
        label=f"Reported offenses ({MIN_COVERAGE_PERCENT:.0f}%+ coverage)",
        color="steelblue",
    )
    if low_coverage:
        offense_axis.scatter(
            [item["date"] for item in low_coverage],
            [item["offenses"] for item in low_coverage],
            marker="x",
            color="darkorange",
            label="Lower-coverage reports (not used for training)",
            zorder=3,
        )
    offense_axis.plot(
        model_dates,
        model_counts,
        linestyle="--",
        color="crimson",
        label="Model estimate (trained on high-coverage months)",
    )
    offense_axis.axvline(
        last_training_month,
        color="gray",
        linestyle=":",
        label="End of high-coverage training data",
    )
    offense_axis.axvline(
        last_csv_month,
        color="black",
        linestyle="-.",
        label="End of CSV data",
    )
    offense_axis.set_ylabel("Reported offenses per month")
    offense_axis.set_title("U.S. aggravated assault: reported offenses and forecast")
    offense_axis.grid(True, linestyle=":", alpha=0.5)
    offense_axis.legend()

    coverage_axis.plot(
        [item["date"] for item in observations],
        [item["coverage"] for item in observations],
        color="darkorange",
        marker=".",
        markersize=4,
        label="Population coverage",
    )
    coverage_axis.axhline(
        MIN_COVERAGE_PERCENT,
        color="gray",
        linestyle=":",
        label=f"{MIN_COVERAGE_PERCENT:.0f}% training cutoff",
    )
    coverage_axis.set_ylabel("Coverage (%)")
    coverage_axis.set_xlabel("Month")
    coverage_axis.set_ylim(0, 100)
    coverage_axis.grid(True, linestyle=":", alpha=0.5)
    coverage_axis.legend()
    coverage_axis.xaxis.set_major_locator(mdates.YearLocator())
    coverage_axis.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
