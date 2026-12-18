"""Read the dashboard snapshot and calculate metrics independently of the UI."""
import calendar
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
GEO = HERE / "wa_hotspots_top100_2027.geojson"


def load():
    data = json.loads((HERE / "dashboard_data.json").read_text(encoding="utf-8"))
    rows = pd.DataFrame(data["rows"], columns=["month", "weekday", "hour", "location", "severity", "flags"])
    rows["year"] = 2021 + rows.month // 12
    rows["fh"] = rows.severity < 2
    tests = pd.DataFrame(data["tests"], columns=["score", "fh", "junction", "known"])
    grid = pd.DataFrame(data["grid"], columns=[
        "GX", "GY", "Road", "2024", "2025", "Longitude", "Latitude", "Road records"])
    grid.insert(0, "Rank", np.arange(1, len(grid) + 1))
    grid.insert(2, "Annual mean", (grid["2024"] + grid["2025"]) / 2)
    polygons = {}
    for obj in json.loads(GEO.read_text(encoding="utf-8"))["features"]:
        p = obj["properties"]
        row = grid.iloc[p["RANK"] - 1]
        assert (row.GX, row.GY) == (p["GX"], p["GY"])
        polygons[p["RANK"]] = obj["geometry"]["coordinates"][0]
    assert set(polygons) == set(range(1, 101))
    return data, rows, tests, grid, polygons


def ratio(n, d):
    return f"{n / d:.2%}" if d else "—"


def confusion(frame, threshold):
    actual = frame.fh.astype(bool)
    flagged = frame.score >= threshold
    return tuple(int(mask.sum()) for mask in (
        flagged & actual, flagged & ~actual, ~flagged & actual, ~flagged & ~actual))


def quality(frame):
    labels = ["Intersection mismatch", "Truck count review", "Blank event type",
              "Blank event nature", "Blank intersection ID", "Blank intersection description"]
    counts = {"Unknown time": int(frame.hour.eq(24).sum())}
    for bit, label in enumerate(labels):
        counts[label] = int((frame["flags"] & (1 << bit)).ne(0).sum())
    return pd.DataFrame({"Check": list(counts), "Rows": list(counts.values()),
                         "Share": [ratio(n, len(frame)) for n in counts.values()]})


def cycle(value, period, harmonic=1):
    angle = 2 * np.pi * harmonic * value / period
    return np.sin(angle), np.cos(angle)


def score(models, day, clock, latitude, longitude):
    """Reproduce Notebook 05 features, then traverse Notebook 06 trees."""
    w = day.weekday()
    x = [*cycle(w, 7), int(w >= 5), *cycle(day.timetuple().tm_yday - 1,
         365 + int(calendar.isleap(day.year))), latitude, longitude]
    if clock is not None:
        minute = clock.hour * 60 + clock.minute
        x.extend([*cycle(minute, 1440), *cycle(minute, 1440, 2)])
    z, trees = models[int(clock is not None)]
    for tree in trees:
        node = tree[0]
        while len(node) > 1:
            feature, limit, left, right = node
            node = tree[left if x[feature] <= limit else right]
        z += node[0]
    return 1 / (1 + math.exp(-z))
