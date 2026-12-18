"""Snapshot checks and Streamlit interaction tests for the bundled release."""
from pathlib import Path
import unittest
import numpy as np
from streamlit.testing.v1 import AppTest
import lab

APP = str(Path(__file__).resolve().with_name("app.py"))


class EvidenceTests(unittest.TestCase):
    def test_explanations(self):
        e = lab.data("explanations")
        self.assertEqual(len(e), 96)
        self.assertTrue(e.loc[e.Time.eq("Unknown"), "Time of day"].isna().all())
        parts = e[["Place and history", "Time of day", "Weekday", "Season"]]
        np.testing.assert_allclose(parts.sum(axis=1) + e.Reference, e.Score, rtol=0, atol=1e-10)

    def test_saved_results(self):
        curve = lab.data("review_curve").set_index("Reviewed")
        self.assertTrue(curve.index.is_unique)
        self.assertTrue((curve.diff().dropna() >= 0).all().all())
        self.assertEqual(int(curve.at[2736, "Selected"]), 493)
        self.assertEqual(int(curve.at[2736, "Saved 06"]), 475)
        totals = lab.data("subgroups").set_index("Group")
        self.assertEqual(totals.loc["Intersection","Net"], -3)
        self.assertEqual(totals.loc["All","Net"], 18)

    def test_views(self):
        app = AppTest.from_file(APP, default_timeout=25).run()
        for name in app.sidebar.radio[0].options:
            app.sidebar.radio[0].set_value(name).run()
            self.assertFalse(app.exception, name)

    def test_controls(self):
        app = AppTest.from_file(APP, default_timeout=25).run()
        app.sidebar.radio[0].set_value("Model comparison").run()
        self.assertEqual([m.value for m in app.metric[:3]], ["475","493","+18"])
        app.select_slider[0].set_value(500).run()
        self.assertEqual(app.metric[2].value, "+21")
        app.sidebar.radio[0].set_value("Explain a prediction").run()
        app.selectbox[0].select("Unknown").run()
        app.selectbox[1].select("Missed").run()
        self.assertEqual([m.value for m in app.metric][-2:], ["Yes","No"])
        app.sidebar.radio[0].set_value("Hotspot backtest").run()
        self.assertEqual(app.metric[2].value, "-169")
        app.select_slider[0].set_value(50).run()
        self.assertEqual(app.metric[2].value, "-69")
        for status,count in [("Poisson only",20),("Both",80),("Mean only",20)]:
            app.main.radio[0].set_value(status).run()
            self.assertEqual(len(app.dataframe[0].value),count)
        self.assertFalse(app.exception)
