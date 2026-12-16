import time

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from .experiment_runner import (
    EXPERIMENT_PLAN,
    ExperimentPlan,
    _stratified_training_subset,
)
from .experiment_support import (
    PRIMARY_METRIC,
    load_training_reviews,
    rank_configurations,
    save_table,
    summarize,
    tuning_partitions,
)
from .features import REFERENCE_FEATURES, build_vectorizer
from .models.random_forest import SELECTED_PARAMS, build_classifier

BASE_PARAMS = {"max_depth": 40, "min_samples_leaf": 2}
TUNING_CONFIGURATIONS = (
    BASE_PARAMS,
    {**BASE_PARAMS, "max_depth": 20},
    {**BASE_PARAMS, "max_depth": 60},
    {**BASE_PARAMS, "min_samples_leaf": 1},
    {**BASE_PARAMS, "min_samples_leaf": 5},
    {**BASE_PARAMS, "max_depth": 30},
    {**BASE_PARAMS, "max_depth": 80},
    {**BASE_PARAMS, "min_samples_leaf": 3},
    {**BASE_PARAMS, "min_samples_leaf": 10},
)


def run_tuning(
    training_data: pd.DataFrame, plan: ExperimentPlan = EXPERIMENT_PLAN
) -> pd.DataFrame:
    rows = []
    for fold, training, validation in tuning_partitions(training_data, plan):
        training = training.reset_index(drop=True)

        vectorizer = build_vectorizer(REFERENCE_FEATURES)
        train_matrix = vectorizer.fit_transform(training["text"])
        validation_matrix = vectorizer.transform(validation["text"])
        validation_labels = validation["label"].to_numpy()

        for seed in plan.repeat_seeds:
            training_subset = _stratified_training_subset(training, 1.0, seed)
            seed_matrix = train_matrix[training_subset.index.to_numpy()].tocsc()
            train_labels = training_subset["label"].to_numpy()
            for configuration, params in enumerate(TUNING_CONFIGURATIONS, start=1):
                forest = build_classifier(seed, **params)
                started = time.perf_counter()
                forest.fit(seed_matrix, train_labels)
                fit_seconds = time.perf_counter() - started
                predictions = forest.predict(validation_matrix)
                accuracy = accuracy_score(validation_labels, predictions)
                rows.append(
                    {
                        "configuration": configuration,
                        **params,
                        "fold": fold,
                        "seed": seed,
                        "evaluation_set": "validation",
                        "split_seed": plan.split_seed,
                        "validation_fraction": len(validation) / len(training_data),
                        "training_rows": len(training),
                        "validation_rows": len(validation),
                        "input_features": train_matrix.shape[1],
                        "fit_seconds": round(fit_seconds, 2),
                        "accuracy": accuracy,
                        "f1_macro": f1_score(validation_labels, predictions, average="macro"),
                    }
                )
                print(
                    f"configuration {configuration}/{len(TUNING_CONFIGURATIONS)} "
                    f"{params} fold {fold} seed {seed}: accuracy {accuracy:.4f}, {fit_seconds:.1f}s",
                    flush=True,
                )
    return pd.DataFrame(rows)


def summarize_tuning(results: pd.DataFrame) -> pd.DataFrame:
    summary = summarize(
        results,
        ["configuration", *BASE_PARAMS],
        [PRIMARY_METRIC, "f1_macro", "fit_seconds"],
    )
    return rank_configurations(summary)


def selected_configuration(summary: pd.DataFrame) -> dict[str, int]:
    best = summary.loc[summary["selected"]].iloc[0]
    return dict(TUNING_CONFIGURATIONS[int(best["configuration"]) - 1])


def main() -> None:
    results = run_tuning(load_training_reviews())
    summary = summarize_tuning(results)
    results_path = save_table(results, "random-forest-tuning-results.csv")
    summary_path = save_table(summary, "random-forest-tuning-summary.csv")

    print()
    print(
        summary[
            ["rank", *BASE_PARAMS, "accuracy_mean", "accuracy_std", "fit_seconds_mean"]
        ].to_string(index=False)
    )
    best = selected_configuration(summary)
    print(f"\nBest configuration on validation data: {best}")
    if best != SELECTED_PARAMS:
        print(
            "This differs from models.random_forest.SELECTED_PARAMS. "
            "The main experiment continues to use SELECTED_PARAMS."
        )
    print(f"Saved per-run results to {results_path}")
    print(f"Saved the ranked summary to {summary_path}")


if __name__ == "__main__":
    main()
