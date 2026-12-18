"""Run with python -m unittest -v from the dashboard folder."""
from datetime import date, time
import unittest
import road_metrics as rm


class DashboardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data, cls.rows, cls.tests, cls.grid, cls.polygons = rm.load()

    def test_snapshot(self):
        self.assertEqual((len(self.rows), self.rows.fh.sum()), (132880, 7486))
        year = self.rows[self.rows.year == 2025]
        self.assertEqual((len(year), year.fh.sum()), (27919, 1459))
        self.assertEqual(rm.quality(year).Rows.iloc[0], 224)
        self.assertEqual(rm.quality(self.rows).Rows.tolist(), [522, 16, 2151, 98015, 8348, 61350, 61350])

    def test_cutoffs(self):
        self.assertEqual(rm.confusion(self.tests, self.data["threshold"]), (475, 2261, 984, 24199))
        self.assertEqual(rm.confusion(self.tests, 0), (1459, 26460, 0, 0))
        self.assertEqual(rm.confusion(self.tests, 1), (0, 0, 1459, 26460))

    def test_grid(self):
        self.assertEqual((len(self.grid), len(self.polygons)), (4966, 100))
        self.assertTrue(self.grid["Annual mean"].is_monotonic_decreasing)
        self.assertEqual(self.grid["Annual mean"].iloc[0], 270)
        for ring in self.polygons.values():
            self.assertEqual(ring[0], ring[-1])

    def test_model_routes(self):
        row = self.grid.iloc[0]
        for clock, expected in [(None, .030690740048222195), (time(16), .027920497074464003)]:
            actual = rm.score(self.data["models"], date(2025, 6, 20), clock, row.Latitude, row.Longitude)
            self.assertAlmostEqual(actual, expected, places=10)
