"""Small numerical and chronology checks using synthetic inputs."""

import unittest

import numpy as np
import pandas as pd

from example import records
from msae import forecast


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.positions, cls.observations = records()
        cls.result = forecast(cls.positions, cls.observations, start_year=2021)

    def test_sequence(self):
        r = self.result
        self.assertEqual(len(r), 302)
        self.assertEqual(r.observed.isna().sum(), 2)
        self.assertFalse(r.duplicated(["station", "origin"]).any())
        self.assertTrue((r.target - r.origin == pd.Timedelta(days=1)).all())
        self.assertTrue(r.forecast.notna().all())
        self.assertTrue(r.analogue_weight.between(0, 1).all())
        self.assertTrue(r.reliability_scale.between(0, 1).all())
        self.assertTrue((r.analogue_weight > 0).any())

    def test_reconstruct_forecast(self):
        r = self.result
        blend = r.reference + r.analogue_weight * (r.analogue - r.reference)
        np.testing.assert_allclose(blend + r.local_mm, r.baseline, atol=1e-10, rtol=0)
        total = r.baseline + r.persistent_mm + r.reversal_mm + r.disagreement_mm
        np.testing.assert_allclose(total, r.forecast, atol=1e-10, rtol=0)

    def test_warmup(self):
        for _, r in self.result.groupby("station"):
            self.assertTrue(r.iloc[:14].analogue_weight.eq(0).all())
            channels = r[["persistent_mm", "reversal_mm", "disagreement_mm"]]
            self.assertTrue(channels.iloc[:24].eq(0).all().all())

    def test_forecast_at_cutoff(self):
        # Withhold later positions and replace observations on the issue date.
        # The last forecast must be unchanged and its target unobserved.
        cutoff = pd.Timestamp("2021-04-15")
        obs = self.observations.loc[:cutoff].copy()
        obs.loc[cutoff, :] = 1000.0
        prefix = forecast(self.positions.loc[:cutoff], obs, start_year=2021)
        self.assertTrue(prefix.loc[prefix.origin == cutoff, "observed"].isna().all())
        full = self.result.loc[self.result.origin <= cutoff].reset_index(drop=True)
        pd.testing.assert_frame_equal(
            prefix.drop(columns="observed"),
            full.drop(columns="observed"),
            atol=1e-8,
            rtol=0,
        )

    def test_invalid_calendar(self):
        with self.assertRaisesRegex(ValueError, "calendar day"):
            forecast(
                self.positions.drop(self.positions.index[20]),
                self.observations,
                start_year=2021,
            )

    def test_ambiguous_driver(self):
        with self.assertRaisesRegex(ValueError, "one driver family"):
            forecast(self.positions, self.observations.assign(swe=5.0), start_year=2021)


if __name__ == "__main__":
    unittest.main()
