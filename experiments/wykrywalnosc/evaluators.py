"""Column groups and the unsupervised player score (E2) used by ``summarize.py``.

E1 analyst  : ML on local, shape and context features of a region (LR, GB; leave-one-world-out)
E2 player   : unsupervised count of things a person notices while mining (no training)
E3 x-ray    : per-blob classifier: does a moved blob look unlike the method's natural carriers?
E4 statist. : ML on absolute frequencies only (coal density, blob counts, Y profile)
E5 cost     : capacity, changed blocks per bit, exposed changes, run time
"""
import numpy as np


META = {"world", "size", "z", "x", "method", "payload", "ms", "infeasible", "bits_done", "acts", "changed",
        "exposed", "dcoal", "invariant"}


def cols_E1(df):
    return [c for c in df.columns if c not in META and not c.startswith(("g_", "art_"))]


def cols_E4(df):
    return [c for c in df.columns if c.startswith("g_")]


ART = ["art_hole_rock", "art_hole_later", "art_tiny_blobs", "art_spikes", "art_coal_in_rock"]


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


BLOB_COLS = ["size", "e0", "e1", "e2", "fill", "surf", "ycen", "kin0", "kin1", "kin2", "kin3", "kin4", "kin5",
             "kin6", "ev_ratio1", "ev_ratio0", "ctx_dist", "ctx_count", "sh_stone", "sh_rock", "sh_open",
             "sh_later", "sh_deep"]
