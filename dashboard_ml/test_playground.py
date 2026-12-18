"""Parity checks and a browser-independent walkthrough of the live scenario controls."""
from datetime import date, time
import unittest
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from inference import Engine, RF, GB, HERE, RADIUS, history_features, features
import road_metrics


class PlaygroundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data, _, _, grid, _ = road_metrics.load()
        cls.engine = Engine(data)
        cls.xy = (grid.iloc[0].Latitude,grid.iloc[0].Longitude)
        cls.day = date(2025,6,20)

    def test_features_and_reference_cases(self):
        folder = HERE.parent/"data"/"processed"
        if not (folder/"severity_lab"/"severity_backtest_2025.parquet").exists():
            for name,expected in [(RF,0.031779432213400995),(GB,0.027920497074464003)]:
                r = self.engine.run(name,self.day,960,*self.xy)
                self.assertAlmostEqual(r["score"],expected,places=10)
                self.assertAlmostEqual(r["reference"]+sum(r["parts"].values()),expected,places=10)
            return
        scored = pd.read_parquet(folder/"severity_lab"/"severity_backtest_2025.parquet")
        clean = pd.read_parquet(folder/"wa_crashes_clean_2026-12-18.parquet",
                                columns=["ACC_ID","LATITUDE","LONGITUDE","CRASH_DATE","CRASH_TIME"]).set_index("ACC_ID")
        for known in (True,False):
            for row in scored[scored.HAS_TIME.eq(known)].sample(8,random_state=42).itertuples():
                raw = clean.loc[row.ACC_ID]
                t = time.fromisoformat(raw.CRASH_TIME) if known else None
                mins = t.hour*60+t.minute if known else None
                for model,target in [(RF,row.SELECTED_SCORE),(GB,row.SAVED_SCORE)]:
                    r = self.engine.run(model,raw.CRASH_DATE.date(),mins,raw.LATITUDE,raw.LONGITUDE)
                    self.assertAlmostEqual(r["score"],target,places=10)
                    self.assertAlmostEqual(r["reference"]+sum(r["parts"].values()),target,places=10)
                    self.assertEqual("Time of day" in r["parts"],known)

    def test_local_search(self):
        points = np.array([[d/RADIUS,0,j] for d,j in [(35,1),(150,0),(600,0),(1200,1)]])
        near,distance,small,large = history_features(points,0,0)
        self.assertEqual((near,small,large),(1,2,3))
        self.assertAlmostEqual(distance,35)
        self.assertEqual(history_features(points,-31,115),[0,2000.,0,0])

    def test_clock_and_missing_time(self):
        for model in (RF,GB):
            for day in [self.day,date(2026,12,31)]:
                result = self.engine.run(model,day,0,*self.xy)
                self.assertEqual(len(result["hours"]),24)
                self.assertAlmostEqual(result["score"],result["hours"][0])
                fallback = self.engine.run(model,day,None,*self.xy)
                self.assertNotIn("Time of day",fallback["parts"])
                self.assertNotAlmostEqual(fallback["score"],result["score"])
                self.assertEqual(fallback["hours"],result["hours"])
                self.assertIn("Place and history" if model==RF else "Place",result["parts"])
        self.assertEqual(len(features(self.day,0,*self.xy,[])),11)

    def test_reject_invalid_inputs(self):
        for day,minute,lat,lon in [(date(2027,1,1),720,*self.xy),(self.day,1440,*self.xy),
                                   (self.day,10,0,115),(self.day,None,-31,float("nan"))]:
            with self.assertRaises(ValueError):
                self.engine.run(RF,day,minute,lat,lon)

    def test_live_controls(self):
        app = AppTest.from_file(str(HERE/"app.py"),default_timeout=15).run()
        self.assertEqual(app.sidebar.radio[0].value,"ML Playground")
        self.assertEqual(len(app.get("plotly_chart")),3)
        app.button[0].click().run()
        app.time_input[0].set_value(time(3)).run()
        cards = " ".join(m.value for m in app.markdown)
        self.assertIn("+5.31 pp",cards)
        self.assertIn("+4.63 pp",cards)
        app.button[1].click().run()
        self.assertNotIn("pg_saved",app.session_state)
        app.main.radio[0].set_value(RF).run()
        app.checkbox[0].check().run()
        self.assertTrue(app.time_input[0].disabled)
        app.date_input[0].set_value(date(2026,1,1)).run()
        self.assertTrue(any("2026" in m.value for m in app.warning))
        app.selectbox[0].set_value(2).run()
        self.assertAlmostEqual(app.number_input[0].value,-31.95182,places=4)
        app.number_input[0].set_value(-32.).run()
        self.assertEqual(app.selectbox[0].value,0)
        app.main.radio[0].set_value(GB).run()
        self.assertEqual(len(app.get("plotly_chart")),2)
        self.assertFalse(app.exception)
