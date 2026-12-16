"""Rebuild the report's downstream analyses from saved experiment runs."""

import pandas as pd
import pyarrow.parquet as pq

from ml_semester_project import error_analysis, training_size_summary, visualize_analysis
from ml_semester_project.experiment_support import OUTPUT_DIR, save_table
from ml_semester_project.uncertainty_report import build_report


def main():
    training_size_summary.main()
    error_analysis.main()
    reports = [
        ("test", "test", "test", "model_name", []),
        ("validation", "validation", "validation", "model_name", ["train_fraction"]),
        ("vocabulary-stress", "vocabulary-stress", "test", "model_name", ["min_document_frequency"]),
        ("ngram-ablation", "ngram-ablation", "test", "features", ["model_name"]),
        ("bigram-model", "ngram-ablation", "test", "model_name", []),
    ]
    for name, source, split, compare, groups in reports:
        path = OUTPUT_DIR / f"{source}-predictions.parquet"
        columns = [column for column in pq.ParquetFile(path).schema.names if column != "text"]
        predictions = pd.read_parquet(path, columns=columns)
        if name == "bigram-model":
            predictions = predictions.loc[predictions["features"].ne("unigram")]
        intervals, differences = build_report(predictions, split, compare, groups)
        save_table(intervals, f"{name}-accuracy-intervals.csv")
        save_table(differences, f"{name}-paired-differences.csv")
    visualize_analysis.main()


if __name__ == "__main__":
    main()
