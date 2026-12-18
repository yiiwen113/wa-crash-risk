"""Numerical inference for WA Road. Inputs and fitted arrays stay on this machine."""
from pathlib import Path
from math import comb
from datetime import date
import numpy as np

HERE = Path(__file__).resolve().parent
RADIUS = 6_371_008.8
RF, GB = "Random forest", "Gradient boosting"


def compile_trees(trees):
    """Flatten numeric trees. Leaves point to themselves during traversal."""
    roots, chunks, offset = [], [], 0
    for feature, threshold, left, right, value in trees:
        roots.append(offset)
        leaf = np.asarray(left) < 0
        idx = np.arange(len(left))
        chunks.append((np.where(leaf, 0, feature), threshold,
                       np.where(leaf, idx, left)+offset, np.where(leaf, idx, right)+offset, value))
        offset += len(idx)
    arrays = [np.asarray(roots, dtype=np.int32)]
    arrays.extend(np.concatenate(col).astype(typ) for col,typ in zip(zip(*chunks),
                  [np.int16,np.float64,np.int32,np.int32,np.float64]))
    return arrays


def boosting(raw):
    bias, trees = raw
    def unpack(tree):
        t = np.asarray([p+[0.] if len(p)==4 else [0,0,-1,-1,p[0]] for p in tree])
        return t.T
    return bias, compile_trees(map(unpack, trees))


def evaluate(forest, x, bias=None):
    """Match float32 inputs for sklearn forests and float64 for histogram boosting."""
    roots, feat, threshold, left, right, leaf = forest
    x = np.asarray(x, dtype=np.float32 if bias is None else np.float64)
    if not np.isfinite(x).all():
        raise ValueError("All routed features must be finite.")
    row = np.arange(len(x))[:,None]
    idx = np.broadcast_to(roots, (len(x),len(roots)))
    for _ in range(100):
        nxt = np.where(x[row,feat[idx]] <= threshold[idx],left[idx],right[idx])
        if np.array_equal(nxt,idx):
            break
        idx = nxt
    else:
        raise ValueError("The stored tree structure is invalid.")
    values = leaf[idx]
    if bias is None:
        return values.mean(axis=1)
    return 1/(1+np.exp(-(bias+values.sum(axis=1))))


def history_features(points, lat, lon):
    """Haversine distance to prior reports, with a conservative bounding box."""
    rad_lat, rad_lon = np.radians([lat,lon])
    window = 2050/RADIUS
    near = points[(np.abs(points[:,0]-rad_lat) < window) &
                  (np.abs(points[:,1]-rad_lon) < window*1.4)]
    a = np.sin((near[:,0]-rad_lat)/2)**2
    a += np.cos(rad_lat)*np.cos(near[:,0])*np.sin((near[:,1]-rad_lon)/2)**2
    distances = 2*RADIUS*np.arcsin(np.sqrt(a))
    closest = distances[near[:,2]==1].min(initial=2000.)
    return [int(closest<=50),float(closest),int((distances<=250).sum()),int((distances<=1000).sum())]


def cycle(x,n,h=1):
    angle = 2*np.pi*h*x/n
    return [np.sin(angle),np.cos(angle)]


def features(day, minute, lat, lon, history):
    start = date(day.year,1,1)
    n_days = (date(day.year+1,1,1)-start).days
    w = day.weekday()
    vals = [*cycle(w,7), int(w>=5), *cycle((day-start).days,n_days),lat,lon]
    if minute is not None:
        vals += cycle(minute,1440) + cycle(minute,1440,2)
    return np.array(vals+history,float)


def contributions(predict, row, background, known):
    """Exact group Shapley values over a fixed empirical sample of 64 training rows."""
    start = 11 if known else 7
    location = "Place and history" if len(row) > start else "Place"
    groups = {location: [5,6]+list(range(start,len(row))),
              "Weekday":[0,1,2], "Season":[3,4]}
    if known:
        groups["Time of day"] = [7,8,9,10]
    m = len(groups)
    masks = np.zeros((2**m,len(row)),bool)
    for j,idx in enumerate(groups.values()):
        masks[:,idx] = ((np.arange(2**m) >> j) & 1)[:,None]
    batch = np.where(masks[:,None,:],row[None,None,:],background[None,:,:])
    values = predict(batch.reshape(-1,len(row))).reshape(2**m,-1).mean(axis=1)
    changes = {}
    for j,name in enumerate(groups):
        changes[name] = float(sum((values[s | (1<<j)]-values[s])/(m*comb(m-1,s.bit_count()))
                                  for s in range(1<<m) if not s & (1<<j)))
    if abs(values[0]+sum(changes.values())-values[-1])>1e-10:
        raise ArithmeticError("The explanation did not reproduce the model score.")
    return float(values[0]),changes,float(values[-1])


class Engine:
    def __init__(self, data, path=HERE/"playground.npz"):
        self.gb = [boosting(model) for model in data["models"]]
        with np.load(path,allow_pickle=False) as file:
            self.rf = [[file[f"tree_{k}_{i}"] for i in range(6)] for k in range(2)]
            self.background = {(model,k): file[f"{model}_{k}"] for model in (RF,GB) for k in range(2)}
            self.points = {yr:file[f"points_{yr}"] for yr in (2024,2025)}
            self.cutoff = {RF:float(file["cutoff"]),GB:data["threshold"]}

    def predictor(self, model, known):
        if model == RF:
            return lambda x:evaluate(self.rf[int(known)],x)
        bias,forest = self.gb[int(known)]
        return lambda x:evaluate(forest,x,bias)

    def run(self, model, day, minute, lat, lon):
        if model not in (RF,GB):
            raise ValueError("Choose a supported model.")
        if day.year not in (2025,2026) or not -35.1<=lat<=-10.4 or not 105.6<=lon<=129.1:
            raise ValueError("Use a supported date and coordinates within the study bounds.")
        if minute is not None and not 0<=minute<1440:
            raise ValueError("The time must be within the selected day.")
        hist = history_features(self.points[day.year-1],lat,lon) if model==RF else []
        known = minute is not None
        x = features(day,minute,lat,lon,hist)
        ref, parts, score = contributions(self.predictor(model,known),x,self.background[model,known],known)
        hours = self.predictor(model,True)([features(day,h*60,lat,lon,hist) for h in range(24)])
        return dict(model=model,score=score,reference=ref,parts=parts,history=hist,
                    cutoff=self.cutoff[model],hours=hours.tolist())
