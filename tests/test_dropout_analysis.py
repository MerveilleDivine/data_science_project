import unittest

import pandas as pd

from src.dropout_analysis import OUTPUT, pass_bands, selection_weights


class DropoutAnalysisTests(unittest.TestCase):
    def test_band_boundaries(self):
        frame = pd.DataFrame({
            "curricular_units_1st_sem_enrolled": [0, 4, 4, 4],
            "curricular_units_1st_sem_approved": [0, 0, 3, 4],
        })
        self.assertEqual(pass_bands(frame).tolist(),
                         ["No units", "0–25%", ">50–75%", ">75–100%"])

    def test_tied_benchmark(self):
        weights = selection_weights(pd.Series([4, 3, 3, 2]), .5)
        self.assertEqual(weights.tolist(), [1, .5, .5, 0])

    def test_equal_capacity(self):
        rows = pd.read_csv(OUTPUT / "review_lists.csv")
        groups = rows.groupby(["seed", "capacity"])
        self.assertEqual(len(groups), 84)
        self.assertTrue(groups.places.nunique().eq(1).all())
        self.assertTrue((rows.perfect_found <= rows.found).all())
        self.assertTrue((rows.found <= rows.places).all())
