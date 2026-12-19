"""Explore classification errors and review capacity after the main experiment."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .project_data import (
    ENROLLMENT_CATEGORICAL, ENROLLMENT_NUMERIC, FIRST_SEMESTER_FEATURES,
    PROJECT_ROOT, RANDOM_STATE, load_data, semester_pass_rate, split_data,
    validation_folds,
)

OUTPUT = PROJECT_ROOT / "outputs" / "dropout_analysis"
CAPACITIES = (0.10, 0.20, 0.30, 0.50)
BANDS = ["0–25%", ">25–50%", ">50–75%", ">75–100%"]


def pass_bands(frame):
    bands = pd.cut(semester_pass_rate(frame), [0, .25, .50, .75, 1],
                   labels=BANDS, include_lowest=True)
    return bands.cat.add_categories("No units").fillna("No units")


def audit_predictions(test):
    path = PROJECT_ROOT / "outputs/modeling/holdout_predictions.csv"
    predictions = pd.read_csv(path, index_col="source_row_index").loc[test.index]
    truth = test.target
    if not predictions.actual.equals(truth):
        raise ValueError("Prediction rows do not match the test labels.")

    changes = {}
    for model in ("Logistic regression", "Random forest"):
        before = predictions[f"{model} | A"].eq(truth)
        after = predictions[f"{model} | B"].eq(truth)
        changes[model] = pd.DataFrame({
            "corrected": ~before & after, "lost": before & ~after,
            "both_wrong": ~before & ~after, "both_correct": before & after,
        }).groupby(truth).sum()
    pd.concat(changes, names=["model", "outcome"]).to_csv(OUTPUT / "changes.csv")

    dropout = truth.eq("Dropout")
    missed = predictions[["Logistic regression | B", "Random forest | B"]].ne("Dropout")
    counts = pd.DataFrame({
        "students": 1, "dropouts": dropout, "shared_misses": dropout & missed.all(axis=1),
    }).groupby(pass_bands(test), observed=True).sum()
    counts.to_csv(OUTPUT / "shared_misses.csv", index_label="pass_rate")


def describe_students(dev):
    bands = pass_bands(dev)
    dropout = dev.target.eq("Dropout")
    courses = dropout.groupby([dev.course, bands], observed=True).agg(["sum", "size", "mean"])
    courses.to_csv(OUTPUT / "courses.csv", index_label=["course", "pass_rate"])
    group = dev.loc[semester_pass_rate(dev) > .75].copy()
    group["age_25_or_older"] = group.age_at_enrollment.ge(25)
    fields = ["age_25_or_older", "tuition_fees_up_to_date", "debtor",
              "scholarship_holder", "daytime_evening_attendance"]
    profiles = {field: pd.crosstab(group[field], group.target) for field in fields}
    pd.concat(profiles, names=["field", "value"]).to_csv(OUTPUT / "profiles.csv")
    return group


def rank_students(group, folds):
    """Fit each preprocessing step on training rows only."""
    scores = pd.DataFrame(index=group.index)
    for k in sorted(folds.unique()):
        train, test = group.loc[folds != k], group.loc[folds == k]
        for name, extra in [("Entry", []), ("Semester", FIRST_SEMESTER_FEATURES)]:
            prep = ColumnTransformer([
                ("categories", OneHotEncoder(handle_unknown="ignore"), ENROLLMENT_CATEGORICAL),
                ("numeric", StandardScaler(), ENROLLMENT_NUMERIC + extra),
            ])
            model = make_pipeline(prep, LogisticRegression(C=.1, max_iter=3000))
            model.fit(train, train.target.eq("Dropout"))
            scores.loc[test.index, name] = model.predict_proba(test)[:, 1]
    return scores


def selection_weights(scores, fraction):
    """Split the remaining places evenly among tied records at the cutoff."""
    count = int(len(scores) * fraction)
    if count == 0:
        return scores * 0.0
    cutoff = scores.nlargest(count).min()
    above, tied = scores.gt(cutoff), scores.eq(cutoff)
    return above.astype(float) + tied * ((count - above.sum()) / tied.sum())


def review_lists(group, saved):
    target = group.target.eq("Dropout")
    rate = semester_pass_rate(group)
    perfect = rate.eq(1)
    records = []
    for seed in range(RANDOM_STATE, RANDOM_STATE + 21):
        folds = saved.copy()
        if seed != RANDOM_STATE:
            split = StratifiedKFold(5, shuffle=True, random_state=seed)
            for k, (_, val) in enumerate(split.split(group, target)):
                folds.iloc[val] = k
        scores = rank_students(group, folds)
        if seed == RANDOM_STATE:
            scores["Lowest pass rate"] = -rate
            scores["Random"] = 0.0
        for fraction in CAPACITIES:
            for model in scores:
                grouped = scores[model].groupby(folds)
                if model in ("Entry", "Semester"):
                    rank = grouped.rank(method="first", ascending=False)
                    weights = rank <= np.floor(fraction * grouped.transform("size"))
                else:
                    weights = grouped.transform(selection_weights, fraction)
                records.append((seed, fraction, model, weights.sum(), weights[target].sum(),
                                weights[perfect & target].sum(), weights[perfect].sum()))
    return pd.DataFrame(records, columns=[
        "seed", "capacity", "model", "places", "found", "perfect_found", "perfect_places"
    ]).round(6)


def plot_changes(results):
    fig, ax = plt.subplots(figsize=(8, 3.8), layout="constrained")
    for field, label, offset, color in [
        ("found", "All eligible students", -.06, "#20597a"),
        ("perfect_found", "Passed every unit", .06, "#a1441a"),
    ]:
        table = results.pivot(index=["capacity", "seed"], columns="model", values=field)
        changes = (table.Semester - table.Entry).unstack()
        repeated = changes.drop(columns=RANDOM_STATE)
        x = np.arange(len(changes)) + offset
        ax.vlines(x, repeated.min(axis=1), repeated.max(axis=1), color=color, lw=3)
        ax.scatter(x, changes[RANDOM_STATE], color=color, label=label, s=48)
    ax.axhline(0, color="grey", ls="--")
    ax.set(xticks=range(len(CAPACITIES)), xticklabels=[f"{v:.0%}" for v in CAPACITIES],
           xlabel="Review capacity", ylabel="Change in dropout cases identified")
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(frameon=False, loc="upper center", ncol=2)
    ax.set_ylim(-17, 49)
    fig.savefig(OUTPUT / "review_capacity.png", dpi=150)
    plt.close(fig)


def main():
    OUTPUT.mkdir(exist_ok=True, parents=True)
    dev, test = split_data(load_data())
    audit_predictions(test)
    group = describe_students(dev)
    folds = validation_folds(dev).set_index("source_row_index").validation_fold
    results = review_lists(group, folds.loc[group.index])
    results.to_csv(OUTPUT / "review_lists.csv", index=False)
    plot_changes(results)


if __name__ == "__main__":
    main()
