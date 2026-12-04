import contextlib
from dataclasses import replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pandas as pd

import ml_semester_project
from ml_semester_project import experiment_support, random_forest_tuning
from ml_semester_project.experiment_runner import EXPERIMENT_PLAN
from ml_semester_project.models import random_forest

from synthetic import make_reviews


class MainRandomForestTest(unittest.TestCase):
    def test_main_uses_the_current_tuning_winner_for_validation_and_test(self):
        plan = replace(
            EXPERIMENT_PLAN,
            model_names=("random_forest",),
            training_fractions=(0.5, 1.0),
            repeat_seeds=(420, 421),
        )
        starting_params = dict(random_forest.SELECTED_PARAMS)
        candidate = {**starting_params, "max_depth": starting_params["max_depth"] + 1}

        with TemporaryDirectory() as directory:
            data_dir = Path(directory) / "data"
            output_dir = Path(directory) / "output"
            data_dir.mkdir()
            for split, rows, seed in (("train", 120, 1), ("test", 40, 2)):
                make_reviews(rows, seed).drop(columns="review_id").to_parquet(
                    data_dir / f"{split}-00000-of-00001.parquet", index=False
                )

            with (
                patch.object(ml_semester_project, "EXPERIMENT_PLAN", plan),
                patch.object(experiment_support, "DATA_DIR", data_dir),
                patch.object(experiment_support, "OUTPUT_DIR", output_dir),
                patch.object(random_forest_tuning, "TUNING_CONFIGURATIONS", (candidate,)),
                patch.object(
                    random_forest, "build_classifier", wraps=random_forest.build_classifier
                ) as build,
                contextlib.redirect_stdout(io.StringIO()),
            ):
                ml_semester_project.main()

            runs = pd.read_csv(output_dir / "random-forest-tuning-results.csv")
            self.assertEqual(runs["seed"].tolist(), list(plan.repeat_seeds))
            self.assertEqual(runs["training_rows"].tolist(), [108, 108])
            self.assertEqual(runs["validation_rows"].tolist(), [12, 12])

            validation = pd.read_csv(output_dir / "validation-results.csv")
            self.assertEqual(validation["training_rows"].tolist(), [54, 54, 108, 108])
            test = pd.read_csv(output_dir / "test-results.csv")
            self.assertEqual(test["training_rows"].tolist(), [120, 120])
            self.assertEqual(test["status"].tolist(), ["completed", "completed"])
            self.assertEqual(build.call_count, len(validation) + len(test))
            for call in build.call_args_list:
                self.assertEqual(call.kwargs, candidate)

            manifest = json.loads((output_dir / "run-manifest.json").read_text())
            self.assertEqual(
                manifest["model_settings"]["random_forest"],
                {**random_forest.TRAINING_SETTINGS, **candidate},
            )
            self.assertEqual(random_forest.SELECTED_PARAMS, starting_params)
