"""Run the prespecified comparison or verify its preserved primary outputs.

Presentation tables and figures can be regenerated from a verified run without
training models or overwriting the original experiment record.
"""

import argparse
from datetime import datetime, timezone
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    ParameterGrid,
    PredefinedSplit,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .project_data import (
    ENROLLMENT_CATEGORICAL,
    ENROLLMENT_FEATURES,
    FIRST_SEMESTER_FEATURES,
    PROJECT_ROOT,
    TARGET_ORDER,
    load_data,
    split_data,
    validation_folds,
)


OUT = PROJECT_ROOT / "outputs" / "modeling"
RANDOM_STATE = 2026
BOOTSTRAP_REPLICATES = 1000
SETS = {
    "A": ENROLLMENT_FEATURES,
    "B": ENROLLMENT_FEATURES + FIRST_SEMESTER_FEATURES,
}
GRIDS = {
    "Logistic regression": {
        "C": [0.1, 1, 10],
        "class_weight": [None, "balanced"],
    },
    "Random forest": {
        "max_depth": [8, 16, None],
        "min_samples_leaf": [1, 3, 5],
        "class_weight": [None, "balanced"],
    },
}
SOURCE_FILES = ("src/modeling.py", "src/project_data.py")
INPUT_FILES = (
    "data/raw/data.csv",
    "data/splits/split_manifest.json",
    "data/splits/development_cv_folds.csv",
)
# These eight files constitute the experiment record. Notebook-generated
# summaries and figures are deliberately separate, regenerable presentations.
PRIMARY_ARTIFACTS = (
    "results.json",
    "frozen_protocol.json",
    "parameter_search.json",
    "development_validation.json",
    "validation_permutation_importance.csv",
    "holdout_metrics.csv",
    "paired_comparisons.csv",
    "holdout_predictions.csv",
)
RUNTIME_PACKAGES = (
    "numpy", "pandas", "scipy", "scikit-learn", "joblib", "threadpoolctl",
)
MANIFEST_NAME = "run_manifest.json"


class CacheIntegrityError(ValueError):
    """The recorded experiment cannot safely be reused."""


def _integrity_error(message):
    return CacheIntegrityError(
        f"Recorded-run verification failed: {message} "
        "Restore the original primary files or review the protocol and run "
        "`python -m src.modeling --rerun` explicitly. A rerun uses the same "
        "holdout and is not a new independent evaluation."
    )


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file_hashes(root, paths):
    return {name: _sha256(root / name) for name in paths}


def runtime_versions():
    """Versions relevant to fitting and independent metric verification."""
    return {
        "python": platform.python_version(),
        **{package: metadata.version(package) for package in RUNTIME_PACKAGES},
    }


def _compatible_runtime(recorded, current):
    """Accept Python patch updates within 3.12; pin all modeling packages exactly."""
    if set(recorded) != set(current):
        return False
    python_matches = recorded["python"].split(".")[:2] == current["python"].split(".")[:2]
    packages_match = all(recorded[name] == current[name] for name in RUNTIME_PACKAGES)
    return python_matches and packages_match


def protocol_specification():
    """Scientific choices, kept separate from source-code provenance."""
    return {
        "information_sets": SETS,
        "categorical_fields": ENROLLMENT_CATEGORICAL,
        "class_order": TARGET_ORDER,
        "parameter_grids": GRIDS,
        "random_state": RANDOM_STATE,
        "validation": "five shuffled stratified folds; stored source-row IDs",
        "selection": "A only; mean macro-F1 descending, SD then grid order ascending",
        "preprocessing": "fold-local one-hot; unknown ignored; logistic numeric standardization",
        "logistic_regression": {"solver": "lbfgs", "max_iter": 2000},
        "random_forest": {"n_estimators": 300, "n_jobs": 1},
        "permutation_importance": {"scoring": "f1_macro", "n_repeats": 3},
        "bootstrap": {
            "replicates": BOOTSTRAP_REPLICATES,
            "sampling": "paired rows within observed true-class strata",
            "interval": "percentile 2.5 and 97.5; fixed fitted models",
        },
    }


def fingerprint():
    """Fingerprint a new run, including scientific choices and runtime versions.

    Preserved pre-refactor results retain their original fingerprint. Their
    manifest separately records which implementation verified those results.
    """
    payload = {
        "protocol": protocol_specification(),
        "sources": _file_hashes(PROJECT_ROOT, SOURCE_FILES),
        "inputs": _file_hashes(PROJECT_ROOT, INPUT_FILES),
        "environment": runtime_versions(),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def pipeline(algorithm, fields, params):
    """Build an unfitted pipeline using the unchanged, prespecified settings."""
    if algorithm not in GRIDS:
        raise ValueError(f"Unknown algorithm {algorithm!r}; choose one of {list(GRIDS)}.")
    categories = [field for field in fields if field in ENROLLMENT_CATEGORICAL]
    numeric = [field for field in fields if field not in categories]
    numeric_transformer = StandardScaler() if algorithm == "Logistic regression" else "passthrough"
    preprocessing = ColumnTransformer([
        ("categories", OneHotEncoder(handle_unknown="ignore"), categories),
        ("numeric", numeric_transformer, numeric),
    ])
    if algorithm == "Logistic regression":
        estimator = LogisticRegression(
            solver="lbfgs", max_iter=2000, random_state=RANDOM_STATE, **params
        )
    else:
        estimator = RandomForestClassifier(
            n_estimators=300, random_state=RANDOM_STATE, n_jobs=1, **params
        )
    return Pipeline([("prepare", preprocessing), ("model", estimator)])


def macro(truth, predictions):
    return f1_score(
        truth, predictions, labels=TARGET_ORDER, average="macro", zero_division=0
    )


def _stored_cv(development):
    assignments = validation_folds(development).set_index("source_row_index")
    labels = assignments.loc[development.index, "validation_fold"].to_numpy() - 1
    expected = np.empty(len(development), dtype=int)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for fold, (_, positions) in enumerate(splitter.split(development, development.target)):
        expected[positions] = fold
    if not np.array_equal(labels, expected):
        raise _integrity_error("stored validation folds differ from the prespecified assignments.")
    return PredefinedSplit(labels)


def _development_analysis(development, cv):
    """Select on A, then evaluate A/B with identical selected hyperparameters."""
    searches, selected, validation, importances = [], {}, [], []
    truth = development.target
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        for algorithm, grid in GRIDS.items():
            candidates = []
            parameter_options = list(ParameterGrid(grid))
            for order, params in enumerate(parameter_options):
                scores = cross_val_score(
                    pipeline(algorithm, SETS["A"], params),
                    development[SETS["A"]], truth, cv=cv,
                    scoring="f1_macro", n_jobs=1, error_score="raise",
                )
                row = {
                    "algorithm": algorithm, "grid_order": order, "params": params,
                    "mean_macro_f1": float(scores.mean()),
                    "sd_macro_f1": float(scores.std()), "fold_scores": scores.tolist(),
                }
                candidates.append(row)
                searches.append(row)
                print(
                    f"{algorithm}: configuration {order + 1}/{len(parameter_options)}; "
                    f"development macro-F1 {scores.mean():.4f}", flush=True,
                )
            winner = sorted(
                candidates,
                key=lambda row: (-row["mean_macro_f1"], row["sd_macro_f1"], row["grid_order"]),
            )[0]
            selected[algorithm] = winner["params"]
            for information_set, fields in SETS.items():
                model = pipeline(algorithm, fields, winner["params"])
                scores = cross_val_score(
                    model, development[fields], truth, cv=cv,
                    scoring="f1_macro", n_jobs=1, error_score="raise",
                )
                validation.append({
                    "algorithm": algorithm, "information_set": information_set,
                    "mean_macro_f1": float(scores.mean()),
                    "sd_macro_f1": float(scores.std()), "fold_scores": scores.tolist(),
                })
                for fold, (train_positions, validation_positions) in enumerate(cv.split(), start=1):
                    training = development.iloc[train_positions]
                    held_out_fold = development.iloc[validation_positions]
                    fitted = clone(model).fit(training[fields], training.target)
                    importance = permutation_importance(
                        fitted, held_out_fold[fields], held_out_fold.target,
                        scoring="f1_macro", n_repeats=3,
                        random_state=RANDOM_STATE, n_jobs=1,
                    )
                    importances.extend({
                        "algorithm": algorithm, "information_set": information_set,
                        "fold": fold, "feature": field, "mean_f1_decrease": float(value),
                    } for field, value in zip(fields, importance.importances_mean))
    return searches, selected, validation, importances


def _metric_record(algorithm, information_set, truth, predictions):
    return {
        "algorithm": algorithm, "information_set": information_set,
        "macro_f1": float(macro(truth, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(truth, predictions)),
        "accuracy": float(accuracy_score(truth, predictions)),
    }


def _paired_comparisons(truth, predictions, metrics, replicates=BOOTSTRAP_REPLICATES):
    """Use the original paired, true-class-stratified bootstrap unchanged."""
    generator = np.random.default_rng(RANDOM_STATE)
    groups = [np.flatnonzero(truth == label) for label in TARGET_ORDER]
    bootstrap_scores = {algorithm: [] for algorithm in GRIDS}
    for _ in range(replicates):
        rows = np.concatenate([
            generator.choice(group, len(group), replace=True) for group in groups
        ])
        for algorithm in GRIDS:
            difference = (
                macro(truth[rows], predictions[algorithm + " | B"][rows])
                - macro(truth[rows], predictions[algorithm + " | A"][rows])
            )
            bootstrap_scores[algorithm].append(difference)
    scores = {
        (row["algorithm"], row["information_set"]): row["macro_f1"] for row in metrics
    }
    return [{
        "algorithm": algorithm,
        "macro_f1_gain_B_minus_A": scores[algorithm, "B"] - scores[algorithm, "A"],
        "bootstrap_95_lower": float(np.quantile(values, 0.025)),
        "bootstrap_95_upper": float(np.quantile(values, 0.975)),
    } for algorithm, values in bootstrap_scores.items()]


def _holdout_analysis(development, holdout, selected):
    truth = development.target
    dummy = DummyClassifier(strategy="most_frequent").fit(development[SETS["A"]], truth)
    specifications = [("Majority baseline", "A", dummy)]
    for algorithm, params in selected.items():
        for information_set, fields in SETS.items():
            fitted = pipeline(algorithm, fields, params).fit(development[fields], truth)
            specifications.append((algorithm, information_set, fitted))

    metrics, reports, matrices, predictions = [], {}, {}, {}
    prediction_table = pd.DataFrame({
        "source_row_index": holdout.index, "actual": holdout.target.to_numpy(),
    })
    for algorithm, information_set, model in specifications:
        key = algorithm + " | " + information_set
        predicted = model.predict(holdout[SETS[information_set]])
        predictions[key] = predicted
        prediction_table[key] = predicted
        metrics.append(_metric_record(algorithm, information_set, holdout.target, predicted))
        reports[key] = classification_report(
            holdout.target, predicted, labels=TARGET_ORDER, output_dict=True, zero_division=0,
        )
        matrices[key] = confusion_matrix(holdout.target, predicted, labels=TARGET_ORDER).tolist()
    comparisons = _paired_comparisons(holdout.target.to_numpy(), predictions, metrics)
    return metrics, reports, matrices, comparisons, prediction_table


def _require_close(actual, expected, description):
    if not np.allclose(actual, expected, rtol=0, atol=1e-12):
        raise _integrity_error(f"{description} differs from the saved predictions.")


def _check_development_records(selected):
    """Verify grid coverage and winner selection from the 24 stored CV records."""
    searches = json.loads((OUT / "parameter_search.json").read_text())
    validation = json.loads((OUT / "development_validation.json").read_text())
    if len(searches) != sum(len(list(ParameterGrid(grid))) for grid in GRIDS.values()):
        raise _integrity_error("the parameter search does not contain all 24 configurations.")
    if {row["algorithm"] for row in searches} != set(GRIDS):
        raise _integrity_error("the search contains unexpected algorithms.")
    if len(validation) != len(GRIDS) * len(SETS):
        raise _integrity_error("the development comparison does not contain all four model/set rows.")
    if {(row["algorithm"], row["information_set"]) for row in validation} != {
        (algorithm, name) for algorithm in GRIDS for name in SETS
    }:
        raise _integrity_error("the development comparison contains duplicate or unexpected rows.")

    def check_scores(row):
        scores = np.asarray(row["fold_scores"], dtype=float)
        if scores.shape != (5,) or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
            raise _integrity_error("a development record has invalid fold scores.")
        # pandas' historical JSON export retained ten decimal places.
        if not np.allclose([row["mean_macro_f1"], row["sd_macro_f1"]],
                           [scores.mean(), scores.std()], rtol=0, atol=1e-9):
            raise _integrity_error("a development mean/SD differs from its fold scores.")

    for algorithm, grid in GRIDS.items():
        candidates = sorted((row for row in searches if row["algorithm"] == algorithm),
                            key=lambda row: row["grid_order"])
        options = list(ParameterGrid(grid))
        if len(candidates) != len(options):
            raise _integrity_error(f"{algorithm} search coverage is incomplete.")
        for order, (row, parameters) in enumerate(zip(candidates, options)):
            if row["grid_order"] != order or row["params"] != parameters:
                raise _integrity_error(f"{algorithm} search differs from the prespecified grid/order.")
            check_scores(row)
        winner = sorted(candidates, key=lambda row: (
            -row["mean_macro_f1"], row["sd_macro_f1"], row["grid_order"],
        ))[0]
        if selected[algorithm] != winner["params"]:
            raise _integrity_error(f"{algorithm} selected parameters differ from the recorded CV winner.")
        for row in (item for item in validation if item["algorithm"] == algorithm):
            check_scores(row)
            if row["information_set"] == "A" and row["fold_scores"] != winner["fold_scores"]:
                raise _integrity_error(f"{algorithm} set-A validation differs from the selected search record.")

    importance = pd.read_csv(OUT / "validation_permutation_importance.csv")
    keys = ["algorithm", "information_set", "fold", "feature"]
    expected = {
        (algorithm, name, fold, field)
        for algorithm in GRIDS for name, fields in SETS.items()
        for fold in range(1, 6) for field in fields
    }
    if importance.duplicated(keys).any() or set(importance[keys].itertuples(index=False, name=None)) != expected:
        raise _integrity_error("validation permutation importance has missing or unexpected feature/fold rows.")
    decreases = importance.mean_f1_decrease.to_numpy()
    if not np.isfinite(decreases).all() or ((decreases < -1) | (decreases > 1)).any():
        raise _integrity_error("validation permutation importance contains invalid decreases.")


def _check_record_consistency(results, *, verify_bootstrap=False):
    """Check persisted numbers against their raw rows without fitting a model."""
    frame = load_data()
    development, holdout = split_data(frame)
    _stored_cv(development)
    _check_development_records(results["selected_parameters"])
    if results["class_order"] != TARGET_ORDER:
        raise _integrity_error("class order differs from the protocol.")
    if (results["development_rows"], results["holdout_rows"]) != (len(development), len(holdout)):
        raise _integrity_error("saved sample sizes differ from the stored split.")
    if results["bootstrap_replicates"] != BOOTSTRAP_REPLICATES:
        raise _integrity_error("the bootstrap replicate count differs from the protocol.")

    table = pd.read_csv(OUT / "holdout_predictions.csv")
    specifications = [("Majority baseline", "A")] + [
        (algorithm, information_set) for algorithm in GRIDS for information_set in SETS
    ]
    prediction_names = [algorithm + " | " + name for algorithm, name in specifications]
    if table.columns.tolist() != ["source_row_index", "actual"] + prediction_names:
        raise _integrity_error("prediction columns differ from the expected five models.")
    if not np.array_equal(table.source_row_index.to_numpy(), holdout.index.to_numpy()):
        raise _integrity_error("prediction rows differ from the stored holdout split.")
    truth = holdout.target.to_numpy()
    if not np.array_equal(table.actual.to_numpy(), truth):
        raise _integrity_error("saved holdout labels differ from the raw source rows.")

    computed_metrics = []
    for algorithm, name in specifications:
        key = algorithm + " | " + name
        predicted = table[key].to_numpy()
        if not set(predicted).issubset(TARGET_ORDER):
            raise _integrity_error(f"{key} contains an unknown predicted class.")
        computed_metrics.append(_metric_record(algorithm, name, truth, predicted))
        expected_matrix = confusion_matrix(truth, predicted, labels=TARGET_ORDER).tolist()
        if results["confusion_matrices"][key] != expected_matrix:
            raise _integrity_error(f"{key} confusion matrix differs from its predictions.")
        expected_report = classification_report(
            truth, predicted, labels=TARGET_ORDER, output_dict=True, zero_division=0,
        )
        if results["classification_reports"][key] != expected_report:
            raise _integrity_error(f"{key} classification report differs from its predictions.")

    def compare_table(actual, expected, keys, description):
        actual_frame = pd.DataFrame(actual).set_index(keys).sort_index()
        expected_frame = pd.DataFrame(expected).set_index(keys).sort_index()
        if not actual_frame.index.equals(expected_frame.index):
            raise _integrity_error(f"{description} has missing, duplicate or unexpected model rows.")
        if set(actual_frame.columns) != set(expected_frame.columns):
            raise _integrity_error(f"{description} has unexpected metric columns.")
        _require_close(
            actual_frame[expected_frame.columns].to_numpy(), expected_frame.to_numpy(), description,
        )

    compare_table(results["holdout_metrics"], computed_metrics,
                  ["algorithm", "information_set"], "results.json metrics")
    compare_table(pd.read_csv(OUT / "holdout_metrics.csv"), computed_metrics,
                  ["algorithm", "information_set"], "holdout_metrics.csv")
    compare_table(pd.read_csv(OUT / "paired_comparisons.csv"), results["paired_comparisons"],
                  ["algorithm"], "paired_comparisons.csv")
    for row in results["paired_comparisons"]:
        algorithm = row["algorithm"]
        metric_map = {(item["algorithm"], item["information_set"]): item["macro_f1"]
                      for item in computed_metrics}
        _require_close(row["macro_f1_gain_B_minus_A"],
                       metric_map[algorithm, "B"] - metric_map[algorithm, "A"],
                       f"{algorithm} paired point estimate")

    freeze = json.loads((OUT / "frozen_protocol.json").read_text())
    if freeze["selected_parameters"] != results["selected_parameters"]:
        raise _integrity_error("frozen and completed selected parameters differ.")
    if freeze["fingerprint"] != results["fingerprint"]:
        raise _integrity_error("frozen and completed run fingerprints differ.")
    if freeze.get("holdout_evaluated_at_freeze", freeze.get("holdout_evaluated")) is not False:
        raise _integrity_error("the frozen record does not identify the pre-evaluation stage.")
    if datetime.fromisoformat(freeze["frozen_at_utc"]) > datetime.fromisoformat(results["completed_at_utc"]):
        raise _integrity_error("the recorded freeze is later than completion.")
    if verify_bootstrap:
        predictions = {name: table[name].to_numpy() for name in prediction_names}
        recomputed = _paired_comparisons(truth, predictions, computed_metrics)
        compare_table(results["paired_comparisons"], recomputed,
                      ["algorithm"], "paired bootstrap intervals")
    return freeze


def write_verified_manifest(provenance, *, verify_bootstrap=True):
    """Attest existing primary files without replacing their original bytes.

    For a preserved historical run, the caller must supply the source and
    artifact hashes captured before the refactor. This is a separate attestation,
    not a claim that the reviewed implementation originally produced the run.
    """
    provenance = dict(provenance)
    separate_reproduction = provenance.pop("additional_review_verification", None)
    results = json.loads((OUT / "results.json").read_text())
    artifact_hashes = _file_hashes(OUT, PRIMARY_ARTIFACTS)
    if provenance.get("record_kind") == "preserved_pre_refactor_run":
        if artifact_hashes != provenance["original_artifact_sha256"]:
            raise _integrity_error("a preserved primary artifact changed before attestation.")
        if results["fingerprint"] != provenance["recorded_fingerprint"]:
            raise _integrity_error("the preserved result fingerprint changed before attestation.")
    freeze = _check_record_consistency(results, verify_bootstrap=verify_bootstrap)
    manifest = {
        "schema_version": 1,
        "recorded_run": provenance,
        "run_status": {
            "holdout_evaluated": True,
            "completed_at_utc": results["completed_at_utc"],
            "original_freeze_at_utc": freeze["frozen_at_utc"],
            "freeze_status_meaning": (
                "Any holdout_evaluated=false in frozen_protocol.json describes the "
                "moment before evaluation; it is preserved as historical evidence."
            ),
        },
        "verification": {
            "verified_at_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "primary hashes; source rows; metrics; reports; matrices; folds; search grid and selected winners",
            "bootstrap_recomputed": verify_bootstrap,
            "model_training_during_numerical_checks": False,
            "separate_frozen_pipeline_reproduction": separate_reproduction,
            "implementation_sha256": _file_hashes(PROJECT_ROOT, SOURCE_FILES),
            "environment": runtime_versions(),
            "environment_compatibility": "Python major.minor must match; all recorded modeling package versions must match exactly.",
        },
        "protocol": protocol_specification(),
        "input_sha256": _file_hashes(PROJECT_ROOT, INPUT_FILES),
        "primary_artifact_sha256": artifact_hashes,
        "presentation_artifacts": {
            "included_in_primary_hashes": False,
            "regeneration": "Execute notebook 02 after primary verification; no model fitting is required.",
            "paths": ["per_class_metrics.csv", "mean_validation_importance.csv", "figures/"],
        },
    }
    (OUT / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def verify_cached_outputs(*, verify_bootstrap=False):
    """Reject incomplete, modified, or unreviewed caches before returning results."""
    try:
        manifest = json.loads((OUT / MANIFEST_NAME).read_text())
        if manifest["schema_version"] != 1:
            raise _integrity_error("unsupported manifest schema.")
        expected_artifacts = manifest["primary_artifact_sha256"]
        if set(expected_artifacts) != set(PRIMARY_ARTIFACTS):
            raise _integrity_error("the manifest does not cover all eight primary artifacts.")
        for name, expected in expected_artifacts.items():
            if not (OUT / name).is_file():
                raise _integrity_error(f"missing primary artifact {name}.")
            if _sha256(OUT / name) != expected:
                raise _integrity_error(f"primary artifact {name} has changed.")
        if manifest["input_sha256"] != _file_hashes(PROJECT_ROOT, INPUT_FILES):
            raise _integrity_error("raw data or stored split/fold assignments have changed.")
        if manifest["protocol"] != protocol_specification():
            raise _integrity_error("the scientific protocol has changed.")
        verification = manifest["verification"]
        if verification["implementation_sha256"] != _file_hashes(PROJECT_ROOT, SOURCE_FILES):
            raise _integrity_error("current source differs from the implementation used to verify the run.")
        if not _compatible_runtime(verification["environment"], runtime_versions()):
            raise _integrity_error("the modeling runtime differs from the recorded verification environment.")
        results = json.loads((OUT / "results.json").read_text())
        if manifest["recorded_run"]["recorded_fingerprint"] != results["fingerprint"]:
            raise _integrity_error("the manifest identifies a different completed run.")
        if not manifest["run_status"]["holdout_evaluated"]:
            raise _integrity_error("the run is not marked complete.")
        _check_record_consistency(results, verify_bootstrap=verify_bootstrap)
    except CacheIntegrityError:
        raise
    except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
        raise _integrity_error(f"incomplete or unreadable primary record ({error}).") from error
    return results


def run_experiment(rerun=False):
    """Reuse only a verified complete run; retrain only on an explicit rerun."""
    OUT.mkdir(parents=True, exist_ok=True)
    if not rerun and any((OUT / name).exists() for name in (*PRIMARY_ARTIFACTS, MANIFEST_NAME)):
        return verify_cached_outputs()

    frame = load_data()
    development, holdout = split_data(frame)
    cv = _stored_cv(development)
    if set(development.index) & set(holdout.index):
        raise ValueError("Development and holdout rows overlap.")
    signature = fingerprint()
    searches, selected, validation, importances = _development_analysis(development, cv)
    freeze = {
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "selected_on": "development set A only", "selected_parameters": selected,
        "fingerprint": signature, "holdout_evaluated_at_freeze": False,
    }
    (OUT / "frozen_protocol.json").write_text(json.dumps(freeze, indent=2) + "\n")
    pd.DataFrame(searches).to_json(OUT / "parameter_search.json", orient="records", indent=2)
    pd.DataFrame(validation).to_json(OUT / "development_validation.json", orient="records", indent=2)
    pd.DataFrame(importances).to_csv(OUT / "validation_permutation_importance.csv", index=False)
    metrics, reports, matrices, comparisons, predictions = _holdout_analysis(development, holdout, selected)
    results = {
        "fingerprint": signature, "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "environment": runtime_versions(),
        "development_rows": len(development), "holdout_rows": len(holdout),
        "selected_parameters": selected, "holdout_metrics": metrics,
        "classification_reports": reports, "confusion_matrices": matrices,
        "class_order": TARGET_ORDER, "paired_comparisons": comparisons,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
    }
    pd.DataFrame(metrics).to_csv(OUT / "holdout_metrics.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "paired_comparisons.csv", index=False)
    predictions.to_csv(OUT / "holdout_predictions.csv", index=False)
    (OUT / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    write_verified_manifest({
        "record_kind": "run_by_current_implementation", "recorded_fingerprint": signature,
        "recorded_source_sha256": _file_hashes(PROJECT_ROOT, SOURCE_FILES),
        "recorded_environment": runtime_versions(),
    }, verify_bootstrap=False)
    print(json.dumps({"holdout_metrics": metrics, "paired_comparisons": comparisons}), flush=True)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--rerun", action="store_true", help="Explicitly retrain the same prespecified experiment.")
    action.add_argument("--verify", action="store_true", help="Verify primary files and recompute bootstrap; do not train.")
    arguments = parser.parse_args()
    if arguments.verify:
        results = verify_cached_outputs(verify_bootstrap=True)
        print(f"Verified primary outputs and bootstrap for the run completed {results['completed_at_utc']}; no models retrained.")
    else:
        run_experiment(rerun=arguments.rerun)


if __name__ == "__main__":
    main()
