"""Refit the chosen models and compare each prediction with the saved results."""

import pandas as pd
from sklearn.metrics import f1_score

from src.modeling import pipeline, verify_cached_outputs
from src.project_data import (
    ENROLLMENT_FEATURES, FIRST_SEMESTER_FEATURES, PROJECT_ROOT, load_data, split_data,
)


def main():
    results = verify_cached_outputs()
    train, test = split_data(load_data())
    path = PROJECT_ROOT / "outputs/modeling/holdout_predictions.csv"
    saved = pd.read_csv(path, index_col="source_row_index").loc[test.index]

    features = {
        "A": ENROLLMENT_FEATURES,
        "B": ENROLLMENT_FEATURES + FIRST_SEMESTER_FEATURES,
    }
    # Keep each model's settings fixed when adding semester results.
    for name, settings in results["selected_parameters"].items():
        for label, fields in features.items():
            model = pipeline(name, fields, settings)
            model.fit(train[fields], train["target"])
            predicted = model.predict(test[fields])

            score = f1_score(test["target"], predicted, average="macro")
            column = f"{name} | {label}"
            differences = (predicted != saved[column]).sum()
            print(f"{column}: macro-F1 {score:.3f}, {differences} changed predictions")
            if differences:
                raise ValueError(f"Predictions differ for {column}")


if __name__ == "__main__":
    main()
