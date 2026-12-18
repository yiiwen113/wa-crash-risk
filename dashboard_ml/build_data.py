"""Rebuild the local dashboard dataset from Notebooks 03, 05, 06 and 09."""
import json
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser()
parser.add_argument("processed", type=Path, help="Folder containing the exported Parquet files")
args = parser.parse_args()
def load(name):
    return pd.read_parquet(args.processed / (name + ".parquet"))

c = load("wa_crashes_clean_2026-12-18")
f = load("wa_crash_features_2026-12-18")
p = load("wa_crash_predictions_2025")
w = load("wa_hotspot_ranking_2027").sort_values("RANK")
assert c.ACC_ID.is_unique and f.ACC_ID.is_unique and p.ACC_ID.is_unique
assert set(c.ACC_ID) == set(f.ACC_ID)
assert len(c) == 132880 and len(p)==27919 and len(w)==4966
severity = ["Fatal", "Hospital", "Medical", "PDO Major", "PDO Minor"]
locations = ["Intersection", "Midblock", "Roads Open To Public Access"]
dt=c.CRASH_DATE.dt
q=(c.INTERSECTION_REVIEW.astype(int)+2*c.TRUCK_COUNT_REVIEW.astype(int)
   +4*c.EVENT_TYPE.isna().astype(int)+8*c.EVENT_NATURE.isna().astype(int)
   +16*c.INTERSECTION_NO.isna().astype(int)+32*c.INTERSECTION_DESC.isna().astype(int))
rows = np.column_stack([(dt.year-2021)*12+dt.month-1,dt.day_of_week,c.CRASH_HOUR.fillna(24),
                        pd.Categorical(c.ACCIDENT_TYPE,locations).codes,pd.Categorical(c.SEVERITY,severity).codes,q]).astype(int)
assert (rows>=0).all()
# Model scoring is local. Store only feature indices, numeric cutoffs and leaf contributions.
shared=["X_WEEK_SIN","X_WEEK_COS","X_WEEKEND","X_SEASON_SIN","X_SEASON_COS","X_LATITUDE","X_LONGITUDE"]
clock=["X_CLOCK_SIN","X_CLOCK_COS","X_CLOCK_2_SIN","X_CLOCK_2_COS"]
def export_model(model):
    trees=[]
    for predictors in model._predictors:
        nodes=predictors[0].nodes
        trees.append([[float(n["value"])] if n["is_leaf"] else
            [int(n["feature_idx"]),float(n["num_threshold"]),int(n["left"]),int(n["right"])] for n in nodes])
    return [float(model._baseline_prediction[0,0]),trees]

def predict(model, matrix):
    z=np.full(len(matrix),model[0])
    def visit(nodes,indices,i):
        node=nodes[i]
        if len(node)==1:
            z[indices]+=node[0]
        else:
            feature,limit,left,right=node
            mask=matrix[indices,feature]<=limit
            visit(nodes,indices[mask],left)
            visit(nodes,indices[~mask],right)
    for tree in model[1]:
        visit(tree,np.arange(len(matrix)),0)
    return 1/(1+np.exp(-z))

models=[]
test=f.loc[f.SPLIT.eq("test")].set_index("ACC_ID").loc[p.ACC_ID]
assert np.array_equal(test.Y_FH,p.Y_FH)
with threadpool_limits(limits=2):
    for known in [False,True]:
        train=f.loc[f.SPLIT.eq("train") & (f.HAS_TIME if known else True)]
        cols=shared+clock if known else shared
        est=HistGradientBoostingClassifier(max_iter=100,learning_rate=.07,max_leaf_nodes=15,min_samples_leaf=50,
                           l2_regularization=1.0,early_stopping=False,random_state=42)
        est.fit(train[cols],train.Y_FH)
        model=export_model(est)
        mask=test.HAS_TIME.eq(known).to_numpy()
        np.testing.assert_allclose(predict(model,test.loc[mask,cols].to_numpy(float)),p.loc[mask,"SCORE"],atol=1e-11,rtol=1e-10)
        models.append(model)
where=c.set_index("ACC_ID").loc[p.ACC_ID,"ACCIDENT_TYPE"].reset_index(drop=True)
eval_rows=list(zip(p.SCORE.astype(float).tolist(),p.Y_FH.tolist(),where.eq("Intersection").astype(int).tolist(),p.HAS_TIME.astype(int).tolist()))
grid=w[["GX","GY","MOST_RECORDED_ROAD","CRASHES_2024","CRASHES_2025","LONGITUDE","LATITUDE","ROAD_RECORDS"]].to_numpy().tolist()
data=dict(rows=rows.tolist(),severity=severity,locations=locations,models=models,grid=grid,tests=eval_rows,
          threshold=float(p.THRESHOLD.iloc[0]),snapshot="18 Dec 2026")
(HERE/"dashboard_data.json").write_text(json.dumps(data,separators=(",",":"),allow_nan=False),encoding="utf-8")
print("Both scoring routes match all 27,919 saved predictions.")
