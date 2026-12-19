"""Round 2 evaluators. Each answers a different question about an embedding method.
E1 analyst  : universal ML steganalysis on ~99 local/shape/context features (LR, GB; leave-one-world-out)
E2 player   : unsupervised count of things a person notices while mining (no training)
E3 x-ray    : per-blob classifier: does a changed blob look unlike natural blobs of the same kind?
E4 statist. : ML on absolute frequencies only (coal density, blob counts, Y profile)
E5 cost     : capacity, feasibility, changed blocks per bit, exposed changes, run time
"""
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
import detect

META = {"world", "size", "z", "x", "method", "payload", "ms", "infeasible", "bits_done", "acts", "changed",
        "exposed", "dcoal", "invariant"}

def cols_E1(df):
    return [c for c in df.columns if c not in META and not c.startswith(("g_", "art_"))]

def cols_E4(df):
    return [c for c in df.columns if c.startswith("g_")]

ART = ["art_hole_rock", "art_hole_later", "art_tiny_blobs", "art_spikes", "art_coal_in_rock"]

def _pair(df, meth, pay):
    st = df[(df.method == meth) & (df.payload == pay) & (df.infeasible == False)]  # noqa: E712
    cov = df[df.method == "cover"].merge(st[["world", "z", "x"]], on=["world", "z", "x"])
    return cov, st

def ml_auc(df, meth, pay, cols, model):
    cov, st = _pair(df, meth, pay)
    if len(st) < 10:
        return dict(n=len(st), auc=np.nan, lo=np.nan, hi=np.nan)
    d = pd.concat([cov.assign(y=0), st.assign(y=1)], ignore_index=True)
    X = d[cols].fillna(0).to_numpy(float); y = d.y.to_numpy(); g = d.world.to_numpy()
    s = detect.oof_scores(X, y, g, detect.models()[model])
    unit = (d.world + ":" + d.z.astype(str) + ":" + d.x.astype(str)).to_numpy()
    lo, hi = detect.boot_auc(y, s, unit)
    return dict(n=len(st), auc=roc_auc_score(y, s), lo=lo, hi=hi)

def player_score(df):
    """Robust z of each artefact count against natural regions of the other worlds; score = sum of z>0."""
    cov = df[df.method == "cover"]
    out = np.zeros(len(df))
    for w in df.world.unique():
        ref = cov[cov.world != w]
        m = (df.world == w).to_numpy()
        sc = np.zeros(m.sum())
        for a in ART:
            med = ref[a].median(); iqr = max(ref[a].quantile(0.75) - ref[a].quantile(0.25), 1.0)
            sc += np.clip((df.loc[m, a].to_numpy() - med) / iqr, 0, None)
        out[m] = sc
    return out

def player_auc(df, meth, pay):
    cov, st = _pair(df, meth, pay)
    if len(st) < 10:
        return dict(n=len(st), auc=np.nan, lo=np.nan, hi=np.nan)
    d = pd.concat([cov.assign(y=0), st.assign(y=1)], ignore_index=True)
    y = d.y.to_numpy(); s = d.player.to_numpy()
    unit = (d.world + ":" + d.z.astype(str) + ":" + d.x.astype(str)).to_numpy()
    lo, hi = detect.boot_auc(y, s, unit)
    return dict(n=len(st), auc=roc_auc_score(y, s), lo=lo, hi=hi)

BLOB_COLS = ["size", "e0", "e1", "e2", "fill", "surf", "ycen", "kin0", "kin1", "kin2", "kin3", "kin4", "kin5",
             "kin6", "ev_ratio1", "ev_ratio0", "ctx_dist", "ctx_count", "sh_stone", "sh_rock", "sh_open",
             "sh_later", "sh_deep"]

def xray_auc(bl, meth, pay, filt, model="GB"):
    if filt is None:
        return dict(n=0, auc=np.nan, lo=np.nan, hi=np.nan)
    pos = bl[(bl.method == meth) & (bl.payload == pay)]
    neg = bl[(bl.method == "natural") & (bl[filt] == True)]  # noqa: E712
    neg = neg.merge(pos[["world", "z", "x"]].drop_duplicates(), on=["world", "z", "x"])
    if len(pos) < 20 or len(neg) < 20:
        return dict(n=len(pos), auc=np.nan, lo=np.nan, hi=np.nan)
    d = pd.concat([neg.assign(y=0), pos.assign(y=1)], ignore_index=True)
    X = d[BLOB_COLS].fillna(0).to_numpy(float); y = d.y.to_numpy(); g = d.world.to_numpy()
    s = detect.oof_scores(X, y, g, detect.models()[model])
    unit = (d.world + ":" + d.z.astype(str) + ":" + d.x.astype(str)).to_numpy()
    lo, hi = detect.boot_auc(y, s, unit, n=200)
    return dict(n=len(pos), auc=roc_auc_score(y, s), lo=lo, hi=hi)
