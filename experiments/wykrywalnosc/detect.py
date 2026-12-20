"""Method-agnostic steganalysis of variant tables produced by run_variants.py."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

META = {"world", "size", "z", "x", "variant", "payload", "changed", "dcoal", "acts", "infeasible"}

def groups(cols):
    g = {"local": [c for c in cols if c.startswith(("cdeg", "sdeg", "p2_", "line_"))],
         "shape": [c for c in cols if c.startswith(("blobs_", "size_", "sizebin", "elong", "ext", "surface",
                                                     "nn_", "gap1", "buried_"))],
         "context": [c for c in cols if c.startswith(("coal_near", "stone_"))],
         "global": [c for c in cols if c.startswith(("yprof", "chunkY"))]}
    g["all"] = sorted(set(sum(g.values(), [])))
    return g

def models():
    return {"LR": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)),
            "GB": lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05,
                                                         l2_regularization=1.0, random_state=0)}

def oof_scores(X, y, g, make):
    s = np.zeros(len(y))
    for w in np.unique(g):
        te = g == w; tr = ~te
        m = make(); m.fit(X[tr], y[tr]); s[te] = m.predict_proba(X[te])[:, 1]
    return s

def boot_auc(y, s, unit, n=500, seed=0):
    rng = np.random.default_rng(seed); u = np.unique(unit); vals = []
    idx = {k: np.flatnonzero(unit == k) for k in u}
    for _ in range(n):
        pick = np.concatenate([idx[k] for k in rng.choice(u, len(u))])
        if len(np.unique(y[pick])) == 2:
            vals.append(roc_auc_score(y[pick], s[pick]))
    return np.percentile(vals, [2.5, 97.5])

def evaluate(df, variant, payload, feat_group="all", model="GB"):
    cov = df[df.variant == "cover"]
    st = df[(df.variant == variant) & (df.payload == payload)]
    if "infeasible" in st:
        st = st[st.infeasible != True]  # noqa: E712
    if variant != "C0":
        key = ["world", "z", "x"]
        cov = cov.merge(st[key], on=key)
    cols = groups([c for c in df.columns if c not in META])[feat_group]
    d = pd.concat([cov.assign(y=0), st.assign(y=1)], ignore_index=True)
    X = d[cols].fillna(0).to_numpy(float); y = d.y.to_numpy(); g = d.world.to_numpy()
    s = oof_scores(X, y, g, models()[model])
    unit = (d.world + ":" + d.z.astype(str) + ":" + d.x.astype(str)).to_numpy()
    auc = roc_auc_score(y, s)
    lo, hi = boot_auc(y, s, unit)
    return dict(variant=variant, payload=payload, features=feat_group, model=model, n=len(st),
                auc=auc, lo=lo, hi=hi)

def single_feature_auc(df, variant, payload):
    cov = df[df.variant == "cover"]; st = df[(df.variant == variant) & (df.payload == payload)]
    key = ["world", "z", "x"]; cov = cov.merge(st[key], on=key)
    cols = groups([c for c in df.columns if c not in META])["all"]
    out = []
    for c in cols:
        y = np.r_[np.zeros(len(cov)), np.ones(len(st))]
        s = np.r_[cov[c].fillna(0), st[c].fillna(0)]
        if np.std(s) == 0:
            continue
        a = roc_auc_score(y, s); out.append((c, max(a, 1 - a)))
    return sorted(out, key=lambda t: -t[1])[:5]
