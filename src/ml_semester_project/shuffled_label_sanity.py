"""Score models on the validation holdout after permuting their fitting labels."""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score

from .experiment_runner import EXPERIMENT_PLAN, MODEL_RUNNERS, _split_training_data
from .experiment_support import load_training_reviews, save_table


def main() -> None:
    fitting, validation = _split_training_data(load_training_reviews(), EXPERIMENT_PLAN)
    runs = {
        "mlp": EXPERIMENT_PLAN.repeat_seeds,
        "logistic_regression": EXPERIMENT_PLAN.repeat_seeds,
        "naive_bayes": range(EXPERIMENT_PLAN.repeat_seeds[0], EXPERIMENT_PLAN.repeat_seeds[0] + 20),
    }
    rows = []
    for model, seeds in runs.items():
        for seed in seeds:
            labels = np.random.default_rng(seed).permutation(fitting["label"])
            predictions = MODEL_RUNNERS[model](fitting.assign(label=labels), validation, seed)
            rows.append({
                "model_name": model,
                "seed": seed,
                "validation_accuracy": accuracy_score(validation["label"], predictions),
            })
    print(save_table(pd.DataFrame(rows), "shuffled-label-sanity.csv"))


if __name__ == "__main__":
    main()
