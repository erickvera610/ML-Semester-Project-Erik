"""Generate ACL table rows and plot coordinates from saved result CSVs."""

import json
from pathlib import Path

import pandas as pd

from ml_semester_project.experiment_support import load_reviews, load_training_reviews
from ml_semester_project.features import WORD_RE, normalize_text
from ml_semester_project.vocabulary_stress import word_document_frequencies

PAPER = Path(__file__).resolve().parent
OUTPUT = PAPER.parent / "src/ml_semester_project/output"
GENERATED = PAPER / "generated"
MODELS = {
    "control": "Majority class",
    "nearest_centroid": "Nearest centroid",
    "logistic_regression": "Logistic regression",
    "naive_bayes": "Naive Bayes",
    "mlp": "MLP",
    "random_forest": "Random forest",
}
TEXT_MODELS = tuple(model for model in MODELS if model != "control")


def read(name):
    return pd.read_csv(OUTPUT / f"{name}.csv")


def rows(name, table_rows):
    (GENERATED / f"{name}.tex").write_text(
        "".join(" & ".join(map(str, row)) + r" \\" + "\n" for row in table_rows) + r"\bottomrule" + "\n"
    )


def percent(value):
    return f"{value * 100:.2f}"


def mean_sd(mean, sd):
    return rf"${percent(mean)}\pm{percent(sd)}$"


def with_change(value, reference):
    return f"{percent(value)} (${(value - reference) * 100:+.2f}$)"


def plots(name, frame, x, y, sd=None, scale=1):
    for model in TEXT_MODELS:
        series = frame.loc[frame.model_name.eq(model)].sort_values(x)
        lines = ["x y sd"]
        for row in series.itertuples():
            spread = 100 * getattr(row, sd) if sd else 0
            lines.append(f"{getattr(row, x) * scale:.0f} {100 * getattr(row, y):.8f} {spread:.8f}")
        (GENERATED / f"{name}-{model}.dat").write_text("\n".join(lines) + "\n")



def main():
    GENERATED.mkdir(exist_ok=True)
    sizes = read("training-size-summary")
    validation = sizes.query("evaluation_set == 'validation'")
    test = sizes.query("evaluation_set == 'test'")
    stress = read("vocabulary-stress-summary").query("evaluation_set == 'test'")
    ablation = read("ngram-ablation-summary").query("evaluation_set == 'test'")
    test_runs = read("test-results")
    gains = read("ngram-ablation-paired-differences").set_index("model_name")
    groups = read("error-analysis-groups").query("evaluation_set == 'test' and category == 'mixed_polarity'")
    plots("validation", validation, "train_fraction", "accuracy_mean", "accuracy_std", scale=100)
    plots("vocabulary", stress, "min_document_frequency", "accuracy_mean", "accuracy_std")
    plots("test-mean", test, "train_fraction", "accuracy_mean", scale=100)
    plots("test-sd", test, "train_fraction", "accuracy_std", scale=100)
    restricted = stress.query("min_document_frequency > 1")
    plots("vocabulary-delta", restricted, "min_document_frequency", "accuracy_change_from_reference")
    plots("vocabulary-labels", restricted, "min_document_frequency", "prediction_change_rate_mean")

    tuning = []
    for model in ("logistic_regression", "naive_bayes", "mlp", "random_forest"):
        summary = read(model.replace("_", "-") + "-tuning-summary")
        winner = summary.loc[summary["rank"].eq(1)].iloc[0]
        tuning.append((MODELS[model], len(summary), mean_sd(winner.accuracy_mean, winner.accuracy_std)))
    rows("tuning", tuning)

    test_conditions, classes, gain_rows = [], [], []
    full = test.query("train_fraction == 1").set_index("model_name")
    reduced = test.query("train_fraction == 0.1").set_index("model_name")
    cutoff = stress.query("min_document_frequency == 1000").set_index("model_name")
    bigram = ablation.loc[ablation.features.ne("unigram")].set_index("model_name")
    for model, label in MODELS.items():
        ref, pairs = full.loc[model], bigram.loc[model]
        test_conditions.append((
            label, mean_sd(ref.accuracy_mean, ref.accuracy_std),
            with_change(reduced.loc[model, "accuracy_mean"], ref.accuracy_mean),
            with_change(cutoff.loc[model, "accuracy_mean"], ref.accuracy_mean),
            f"{mean_sd(pairs.accuracy_mean, pairs.accuracy_std)} "
            f"(${100 * (pairs.accuracy_mean - ref.accuracy_mean):+.2f}$)",
        ))
        runs = test_runs.loc[test_runs.model_name.eq(model)]
        matrices = [json.loads(matrix) for matrix in runs.confusion_matrix]
        neg = sum(m[0][0] / sum(m[0]) for m in matrices) / len(matrices)
        pos = sum(m[1][1] / sum(m[1]) for m in matrices) / len(matrices)
        classes.append((label, percent(neg), percent(pos), percent(runs.f1_macro.mean())))
        if model != "control":
            gain = gains.loc[model]
            direction = 1 if gain.b == "unigram" else -1
            low, high = sorted((direction * gain.ci_low, direction * gain.ci_high))
            gain_rows.append((label, f"{100 * direction * gain.difference:+.2f}", f"[{percent(low)}, {percent(high)}]"))
    rows("test-conditions", test_conditions)
    rows("class", classes)
    rows("gain", gain_rows)

    vocabulary = word_document_frequencies(load_training_reviews().text)
    total_tokens = covered_tokens = 0
    for review in load_reviews("test").text:
        tokens = WORD_RE.findall(normalize_text(review))
        total_tokens += len(tokens)
        covered_tokens += sum(token in vocabulary for token in tokens)

    lexical = []
    for k in (1, 100, 1000, 3000):
        result = stress.loc[stress.min_document_frequency.eq(k)].iloc[0]
        coverage = covered_tokens / total_tokens if k == 1 else 1 - result.evaluation_words_removed_share
        lexical.append((f"{k:,}", f"{result.shared_feature_count:,}", percent(coverage) + r"\%"))
    rows("lexical", lexical)

    pivot = groups.pivot(index=["model_name", "group", "reviews"], columns="condition", values="error_rate_mean")
    rows("mixed", [
        (group, f"{reviews:,}", percent(row.reference), percent(row["unigram+bigram"]))
        for (model, group, reviews), row in pivot.iterrows() if model == "mlp"
    ])
    rows("mixed-all", [
        (MODELS[model], percent(pivot.loc[(model, "Q4 (highest)", 6170), "reference"]),
         percent(pivot.loc[(model, "Q4 (highest)", 6170), "unigram+bigram"]))
        for model in ("mlp", "logistic_regression", "random_forest", "naive_bayes", "nearest_centroid")
    ])


if __name__ == "__main__":
    main()
