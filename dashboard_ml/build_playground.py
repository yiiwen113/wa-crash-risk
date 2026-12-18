"""Run with the modelling environment after Notebook 11 to rebuild the numeric archive."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from inference import HERE, RF, GB, Engine, compile_trees, history_features

folder = HERE.parent / "data" / "processed"
lab = folder/"severity_lab"
spec = json.loads((lab/"selection.json").read_text())
assert spec["winner"]=="RF-30"
dev = pd.read_parquet(folder/"wa_crash_enriched_2022_2024.parquet").sort_values(["CRASH_DATE","ACC_ID"])
old = pd.read_parquet(folder/"wa_crash_features_2026-12-18.parquet", filters=[("SPLIT","=","train")])
clean = pd.read_parquet(folder/"wa_crashes_clean_2026-12-18.parquet")
test = pd.read_parquet(lab/"severity_backtest_2025.parquet")
out = {"cutoff":spec["threshold"]}
for yr in (2024,2025):
    frame = clean[(clean.CRASH_DATE.dt.year==yr)&(clean.CRASH_DATE.dt.month<=9)]
    junction = frame.ACCIDENT_TYPE.eq("Intersection") & ~frame.INTERSECTION_REVIEW
    out[f"points_{yr}"]=np.column_stack((np.radians(frame.LATITUDE),np.radians(frame.LONGITUDE),
                                        junction.to_numpy(float)))
for k in (0,1):
    train = dev[dev.HAS_TIME] if k else dev
    other = old[old.HAS_TIME] if k else old
    cols = spec["base"] + (spec["clock"] if k else [])
    out[f"{GB}_{k}"]=other.sample(64,random_state=42)[cols].to_numpy(float)
    cols += spec["spatial"]
    out[f"{RF}_{k}"]=train.sample(64,random_state=42)[cols].to_numpy(float)
    rf = RandomForestClassifier(n_estimators=120,min_samples_leaf=30,n_jobs=2,random_state=42)
    rf.fit(train[cols],train.Y_FH)
    def tree(est):
        t = est.tree_
        y = t.value[:,0,:]
        return t.feature,t.threshold,t.children_left,t.children_right,y[:,1]/y.sum(axis=1)
    for i,array in enumerate(compile_trees(map(tree,rf.estimators_))):
        out[f"tree_{k}_{i}"]=array
    print(f"Exported 120 trees for route {k}.",flush=True)

path=HERE/"playground_candidate.npz"
np.savez_compressed(path,**out)
engine = Engine(json.loads((HERE/"dashboard_data.json").read_text()),path)
prior = np.array([history_features(engine.points[2024],lat,lon) for lat,lon in
                  test[["X_LATITUDE","X_LONGITUDE"]].itertuples(index=False,name=None)])
np.testing.assert_allclose(prior,test[spec["spatial"]],atol=1e-7,rtol=0)
print("Verified all 2025 location features.",flush=True)
test[spec["spatial"]] = prior
for model, col in [(RF,"SELECTED_SCORE"),(GB,"SAVED_SCORE")]:
    for k in (0,1):
        rows = test[test.HAS_TIME.eq(bool(k))]
        cols = spec["base"] + (spec["clock"] if k else []) + (spec["spatial"] if model==RF else [])
        x = rows[cols].to_numpy(float)
        scores = np.concatenate([engine.predictor(model,k)(x[i:i+768]) for i in range(0,len(x),768)])
        np.testing.assert_allclose(scores,rows[col],rtol=0,atol=1e-10)
        print(f"{model} | time route {k} | verified {len(scores):,} scores",flush=True)
path.replace(HERE/"playground.npz")
