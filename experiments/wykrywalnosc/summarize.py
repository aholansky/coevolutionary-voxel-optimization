"""Summaries of run.py: coder statistics (cost measures) and the four evaluators E1-E4.

Regions of one size overlap (grid stride 64), so the 95% intervals are bootstrapped over
whole worlds (cluster bootstrap), not over regions. Detectors are trained leave-one-world-out.

usage: python summarize.py PREFIX   (reads PREFIX_coder.csv, PREFIX_regions.csv, PREFIX_blobs.csv)
"""
import os, sys, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); warnings.filterwarnings("ignore")
import detect, evaluators as e2  # noqa: E402


def _auc(y, s, unit):
    lo, hi = detect.boot_auc(y, s, unit, n=500)
    return dict(auc=roc_auc_score(y, s), lo=lo, hi=hi)


def ml(R, pay, cols, model):
    st = R[(R.method == "stego") & (R.payload == pay) & (R.infeasible == False)]  # noqa: E712
    cov = R[R.method == "cover"].merge(st[["world", "z", "x"]], on=["world", "z", "x"])
    d = pd.concat([cov.assign(y=0), st.assign(y=1)], ignore_index=True)
    X = d[cols].fillna(0).to_numpy(float); y = d.y.to_numpy()
    s = detect.oof_scores(X, y, d.world.to_numpy(), detect.models()[model])
    return _auc(y, s, d.world.to_numpy())


def player(R, pay):
    R = R.copy(); R["player"] = e2.player_score(R)
    st = R[(R.method == "stego") & (R.payload == pay) & (R.infeasible == False)]  # noqa: E712
    cov = R[R.method == "cover"].merge(st[["world", "z", "x"]], on=["world", "z", "x"])
    d = pd.concat([cov.assign(y=0), st.assign(y=1)], ignore_index=True)
    return _auc(d.y.to_numpy(), d.player.to_numpy(), d.world.to_numpy())


def xray(B, pay, negatives="carrier"):
    """negatives="carrier": the method's own natural carriers (fair); "b5": all buried blobs >= 5."""
    pos = B[(B.method == "stego") & (B.payload == pay)]
    if negatives == "carrier":
        neg = B[B.method == "carrier"]
    else:
        neg = B[(B.method == "natural") & (B.b5 == True)]  # noqa: E712
    neg = neg.merge(pos[["world", "z", "x"]].drop_duplicates(), on=["world", "z", "x"])
    d = pd.concat([neg.assign(y=0), pos.assign(y=1)], ignore_index=True)
    X = d[e2.BLOB_COLS].fillna(0).to_numpy(float); y = d.y.to_numpy()
    s = detect.oof_scores(X, y, d.world.to_numpy(), detect.models()["GB"])
    return dict(n_blobs=len(pos), **_auc(y, s, d.world.to_numpy()))


def detection(R, B, sizes=None):
    """AUC of E1-E4 per region size. ``sizes``: the sizes the run must contain (MCSTEGO_SIZES)."""
    found = sorted(R["size"].unique())
    sizes = sizes or found
    missing = [s for s in sizes if s not in found]
    if missing:
        raise SystemExit(f"no region rows for size(s) {missing}; sizes in the data: {found}")
    out = []
    for size in sizes:
        r, b = R[R["size"] == size], B[B["rsize"] == size]
        for pay in (8, 0):
            ok = r[(r.method == "stego") & (r.payload == pay)]
            row = dict(size=size, payload="8 B" if pay else "MAXFIT", regions=len(ok),
                       stego=int((ok.infeasible == False).sum()))  # noqa: E712
            if row["stego"] < 20:
                out.append(row); continue
            c1, c4 = e2.cols_E1(r), e2.cols_E4(r)
            for tag, fn in [("E1_LR", lambda: ml(r, pay, c1, "LR")), ("E1_GB", lambda: ml(r, pay, c1, "GB")),
                            ("E2", lambda: player(r, pay)), ("E3", lambda: xray(b, pay)),
                            ("E3_b5", lambda: xray(b, pay, "b5")),
                            ("E4_LR", lambda: ml(r, pay, c4, "LR")), ("E4_GB", lambda: ml(r, pay, c4, "GB"))]:
                v = fn()
                row[tag], row[tag + "_lo"], row[tag + "_hi"] = v["auc"], v["lo"], v["hi"]
                if "n_blobs" in v:
                    row[tag + "_blobs"] = v["n_blobs"]
            st = ok[ok.infeasible == False]  # noqa: E712
            cov = r[r.method == "cover"].set_index(["world", "z", "x"])
            for a in e2.ART:
                row["d_" + a] = float((st[a].to_numpy() - cov.loc[list(zip(st.world, st.z, st.x)), a].to_numpy()).mean())
            print(size, row["payload"], {k: round(v, 3) for k, v in row.items() if k[:2] in ("E1", "E2", "E3", "E4") and not k.endswith(("_lo", "_hi", "_blobs"))}, flush=True)
            out.append(row)
    return pd.DataFrame(out)


def coder(C):
    C = C.copy(); C["payload"] = C.payload.astype(str)
    g = C.groupby(["size", "payload"])
    f = C[C.fits == True]  # noqa: E712
    gf = f.groupby(["size", "payload"])
    t = pd.DataFrame({
        "embeds_tried": g.size(),
        "fits_pct": 100 * g.fits.mean(),
        "decoded_pct": 100 * gf.decoded.mean(),
        "wrong_key_rejected_pct": 100 * gf.wrong_key_rejected.mean(),
        "carriers_invariant_pct": 100 * gf.carriers_invariant.mean(),
        "only_coal_stone_pct": 100 * gf.only_coal_stone.mean(),
        "exposed_changes_total": gf.exposed.sum(),
        "carriers_median": g.carriers.median(),
        "bytes_mean": gf["bytes"].mean(),
        "bytes_median": gf["bytes"].median(),
        "changed_mean": gf.changed.mean(),
        "changed_per_msg_bit": gf.apply(lambda d: (d.changed / (8 * d["bytes"]).clip(lower=1)).mean()),
        "moved_blobs_mean": gf.moved.mean(),
        "t_embed_s_mean": gf.t_embed.mean(),
        "t_extract_s_mean": gf.t_extract.mean(),
    }).reset_index()
    return t


def capacity(C):
    """Distribution of MAXFIT (key k1) per size, including regions where nothing fits."""
    regions = C.drop_duplicates(["world", "size", "z", "x"])[["world", "size", "z", "x", "carriers"]]
    k1 = C[(C.key == "k1") & (C.payload.astype(str) == "MAXFIT") & (C.fits == True)][["world", "size", "z", "x", "bytes"]]  # noqa: E712
    m = regions.merge(k1, on=["world", "size", "z", "x"], how="left").fillna({"bytes": 0})
    q = m.groupby("size")["bytes"].describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    q["zero_pct"] = m.groupby("size")["bytes"].apply(lambda s: 100 * (s == 0).mean())
    q["bits_mean"] = 8 * q["mean"]
    w = m.groupby(["size", "world"])["bytes"].mean().unstack(0)
    return q.reset_index(), w.reset_index(), m


if __name__ == "__main__":
    p = sys.argv[1]
    C = pd.read_csv(p + "_coder.csv"); R = pd.read_csv(p + "_regions.csv"); B = pd.read_csv(p + "_blobs.csv")
    coder(C).to_csv(p + "_coder_summary.csv", index=False)
    q, w, m = capacity(C)
    q.to_csv(p + "_capacity.csv", index=False); w.to_csv(p + "_capacity_by_world.csv", index=False)
    m.to_csv(p + "_capacity_regions.csv", index=False)
    expected = os.environ.get("MCSTEGO_SIZES", "").split() or None
    detection(R, B, expected).to_csv(p + "_detection.csv", index=False)
