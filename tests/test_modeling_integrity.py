"""Exercise real cache failures using temporary copies of the recorded run.

Run from the project root with ``python -m unittest discover -s tests -v``.
The suite never trains models or mutates the delivered experiment files.
"""

from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import modeling, project_data


def use_project(root):
    stack = ExitStack()
    stack.enter_context(patch.multiple(
        modeling, PROJECT_ROOT=root, OUT=root / "outputs" / "modeling",
    ))
    stack.enter_context(patch.multiple(
        project_data, PROJECT_ROOT=root, RAW_PATH=root / "data" / "raw" / "data.csv",
    ))
    return stack


class RecordedRunIntegrityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fixture_directory = tempfile.TemporaryDirectory()
        cls.fixture = Path(cls.fixture_directory.name) / "fixture"
        original_root = modeling.PROJECT_ROOT
        relative_paths = list(modeling.SOURCE_FILES) + list(modeling.INPUT_FILES)
        relative_paths += ["outputs/modeling/" + name for name in modeling.PRIMARY_ARTIFACTS]
        for relative in relative_paths:
            destination = cls.fixture / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original_root / relative, destination)
        with use_project(cls.fixture):
            result = json.loads((modeling.OUT / "results.json").read_text())
            modeling.write_verified_manifest({
                "record_kind": "temporary_test_fixture",
                "recorded_fingerprint": result["fingerprint"],
            }, verify_bootstrap=False)

    @classmethod
    def tearDownClass(cls):
        cls.fixture_directory.cleanup()

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name) / "project"
        shutil.copytree(self.fixture, self.root)
        self.context = use_project(self.root)
        self.context.__enter__()
        self.addCleanup(self.context.close)
        self.addCleanup(self.directory.cleanup)

    def manifest(self):
        return json.loads((modeling.OUT / modeling.MANIFEST_NAME).read_text())

    def save_manifest(self, manifest):
        (modeling.OUT / modeling.MANIFEST_NAME).write_text(json.dumps(manifest))

    def refresh_artifact_hash(self, name):
        manifest = self.manifest()
        manifest["primary_artifact_sha256"][name] = hashlib.sha256(
            (modeling.OUT / name).read_bytes()
        ).hexdigest()
        self.save_manifest(manifest)

    def test_valid_cache_returns_original_run_without_training(self):
        original_bytes = {
            name: (modeling.OUT / name).read_bytes() for name in modeling.PRIMARY_ARTIFACTS
        }
        with patch.object(modeling, "_development_analysis", side_effect=AssertionError("trained")):
            result = modeling.run_experiment()
        self.assertEqual(result["holdout_rows"], 885)
        self.assertEqual(result["development_rows"], 3539)
        self.assertEqual(original_bytes, {
            name: (modeling.OUT / name).read_bytes() for name in modeling.PRIMARY_ARTIFACTS
        })

    def test_every_missing_primary_artifact_is_rejected_without_training(self):
        for name in modeling.PRIMARY_ARTIFACTS:
            with self.subTest(artifact=name):
                path = modeling.OUT / name
                original = path.read_bytes()
                path.unlink()
                try:
                    with patch.object(modeling, "_development_analysis", side_effect=AssertionError("trained")):
                        with self.assertRaisesRegex(modeling.CacheIntegrityError, "missing primary artifact"):
                            modeling.run_experiment()
                finally:
                    path.write_bytes(original)

    def test_every_corrupt_primary_artifact_is_rejected(self):
        for name in modeling.PRIMARY_ARTIFACTS:
            with self.subTest(artifact=name):
                path = modeling.OUT / name
                original = path.read_bytes()
                path.write_bytes(original + b"\ncorruption")
                try:
                    with self.assertRaisesRegex(modeling.CacheIntegrityError, "has changed"):
                        modeling.verify_cached_outputs()
                finally:
                    path.write_bytes(original)

    def test_missing_manifest_is_rejected(self):
        (modeling.OUT / modeling.MANIFEST_NAME).unlink()
        with self.assertRaises(modeling.CacheIntegrityError):
            modeling.run_experiment()

    def test_corrupt_manifest_is_rejected(self):
        (modeling.OUT / modeling.MANIFEST_NAME).write_text("{broken json")
        with self.assertRaises(modeling.CacheIntegrityError):
            modeling.verify_cached_outputs()

    def test_incomplete_manifest_is_rejected(self):
        manifest = self.manifest()
        del manifest["primary_artifact_sha256"]["parameter_search.json"]
        self.save_manifest(manifest)
        with self.assertRaisesRegex(modeling.CacheIntegrityError, "all eight"):
            modeling.verify_cached_outputs()

    def test_input_changes_are_rejected(self):
        for name in modeling.INPUT_FILES:
            with self.subTest(input=name):
                path = self.root / name
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                try:
                    with self.assertRaisesRegex(modeling.CacheIntegrityError, "raw data or stored"):
                        modeling.verify_cached_outputs()
                finally:
                    path.write_bytes(original)

    def test_source_changes_require_review(self):
        source = self.root / "src" / "modeling.py"
        source.write_bytes(source.read_bytes() + b"\n# changed\n")
        with self.assertRaisesRegex(modeling.CacheIntegrityError, "current source differs"):
            modeling.verify_cached_outputs()

    def test_runtime_changes_are_rejected(self):
        versions = modeling.runtime_versions()
        versions["scipy"] = "different"
        with patch.object(modeling, "runtime_versions", return_value=versions):
            with self.assertRaisesRegex(modeling.CacheIntegrityError, "runtime differs"):
                modeling.verify_cached_outputs()

    def test_python_patch_update_is_accepted(self):
        versions = modeling.runtime_versions()
        versions["python"] = ".".join(versions["python"].split(".")[:2] + ["999"])
        with patch.object(modeling, "runtime_versions", return_value=versions):
            modeling.verify_cached_outputs()

    def test_python_minor_change_is_rejected(self):
        versions = modeling.runtime_versions()
        major, minor, *_ = versions["python"].split(".")
        versions["python"] = f"{major}.{int(minor) + 1}.0"
        with patch.object(modeling, "runtime_versions", return_value=versions):
            with self.assertRaisesRegex(modeling.CacheIntegrityError, "runtime differs"):
                modeling.verify_cached_outputs()

    def test_changed_protocol_is_rejected(self):
        with patch.object(modeling, "BOOTSTRAP_REPLICATES", 999):
            with self.assertRaisesRegex(modeling.CacheIntegrityError, "scientific protocol"):
                modeling.verify_cached_outputs()

    def test_numerical_check_rejects_incorrect_metric_even_with_updated_hash(self):
        path = modeling.OUT / "results.json"
        result = json.loads(path.read_text())
        result["holdout_metrics"][0]["macro_f1"] += 0.1
        path.write_text(json.dumps(result))
        self.refresh_artifact_hash("results.json")
        with self.assertRaisesRegex(modeling.CacheIntegrityError, "results.json metrics differs"):
            modeling.verify_cached_outputs()

    def test_source_row_check_rejects_altered_truth_even_with_updated_hash(self):
        path = modeling.OUT / "holdout_predictions.csv"
        table = pd.read_csv(path)
        table.loc[0, "actual"] = "Graduate" if table.loc[0, "actual"] != "Graduate" else "Dropout"
        table.to_csv(path, index=False)
        self.refresh_artifact_hash("holdout_predictions.csv")
        with self.assertRaisesRegex(modeling.CacheIntegrityError, "labels differ"):
            modeling.verify_cached_outputs()

    def test_recorded_cv_winner_is_checked_even_with_updated_hashes(self):
        for name in ("results.json", "frozen_protocol.json"):
            path = modeling.OUT / name
            record = json.loads(path.read_text())
            record["selected_parameters"]["Logistic regression"]["C"] = 10
            path.write_text(json.dumps(record))
            self.refresh_artifact_hash(name)
        with self.assertRaisesRegex(modeling.CacheIntegrityError, "recorded CV winner"):
            modeling.verify_cached_outputs()

    def test_bootstrap_matches_independent_confusion_count_calculation(self):
        # Calculate F1 directly from counts, independently of sklearn's scorer.
        table = pd.read_csv(modeling.OUT / "holdout_predictions.csv")
        result = json.loads((modeling.OUT / "results.json").read_text())
        codes = {label: index for index, label in enumerate(modeling.TARGET_ORDER)}
        truth = table.actual.map(codes).to_numpy()
        predictions = {name: table[name].map(codes).to_numpy()
                       for name in table if " | " in name}
        generator = np.random.default_rng(2026)
        groups = [np.flatnonzero(truth == value) for value in range(3)]
        differences = {algorithm: [] for algorithm in modeling.GRIDS}

        def f1_from_counts(rows, predicted):
            counts = np.bincount(truth[rows] * 3 + predicted[rows], minlength=9).reshape(3, 3)
            denominator = counts.sum(axis=0) + counts.sum(axis=1)
            return np.divide(2 * counts.diagonal(), denominator,
                             out=np.zeros(3), where=denominator != 0).mean()

        for _ in range(1000):
            rows = np.concatenate([generator.choice(group, len(group), replace=True) for group in groups])
            for algorithm in differences:
                differences[algorithm].append(
                    f1_from_counts(rows, predictions[algorithm + " | B"])
                    - f1_from_counts(rows, predictions[algorithm + " | A"])
                )
        for row in result["paired_comparisons"]:
            interval = np.quantile(differences[row["algorithm"]], [0.025, 0.975])
            np.testing.assert_allclose(interval,
                                       [row["bootstrap_95_lower"], row["bootstrap_95_upper"]],
                                       rtol=0, atol=1e-12)

    def test_derived_presentations_can_be_missing_and_regenerated(self):
        # They are not copied into the fixture: primary verification must still pass.
        self.assertFalse((modeling.OUT / "per_class_metrics.csv").exists())
        self.assertFalse((modeling.OUT / "figures").exists())
        modeling.verify_cached_outputs()

    def test_unknown_algorithm_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown algorithm"):
            modeling.pipeline("Random forst", modeling.SETS["A"], {})

    def test_prespecified_pipeline_settings_are_preserved(self):
        result = json.loads((modeling.OUT / "results.json").read_text())
        for algorithm in modeling.GRIDS:
            fitted_pipeline = modeling.pipeline(
                algorithm, modeling.SETS["A"], result["selected_parameters"][algorithm]
            )
            estimator = fitted_pipeline.named_steps["model"]
            self.assertEqual(estimator.random_state, 2026)
            self.assertEqual(estimator.class_weight, "balanced")
            if algorithm == "Logistic regression":
                self.assertEqual(estimator.C, 0.1)
                self.assertEqual(estimator.solver, "lbfgs")
            else:
                self.assertEqual(estimator.max_depth, 8)
                self.assertEqual(estimator.min_samples_leaf, 1)
                self.assertEqual(estimator.n_estimators, 300)


if __name__ == "__main__":
    unittest.main()
