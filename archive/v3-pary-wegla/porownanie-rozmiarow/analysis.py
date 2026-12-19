#!/usr/bin/env python3
# Komórki analizy porównania obszarów 64³ i 128×64×128, w kolejności wykonania.
# Uruchamiać od góry do dołu w jednym interpreterze.

# ── cell 1 · run_h8dgazs1ecdqgtx89cnzpfxv6y · succeeded ─────────────────────────────────────────────
import sys, time, os, numpy as np
SRC="/mnt/user-data/uploads/coevolutionary-voxel-optimization/src"
sys.path.insert(0, SRC)
from mcstego import coal_v3 as v3
CACHE="/mnt/user-data/uploads/coevolutionary-voxel-optimization/runs/v3-size-compare/cache"
W={}
for f in sorted(os.listdir(CACHE)):
    d=np.load(os.path.join(CACHE,f)); W[f[:-4]]=(d["codes"], tuple(int(v) for v in d["origin"]))
print({k:v[0].shape for k,v in W.items()}, os.cpu_count())
a,o=W["train-001"]
KEY="mcstego-dev-key-1"
for sz in [(64,64),(128,128)]:
    t=time.perf_counter(); c=a[:, :sz[0], :sz[1]]; p=v3.candidate_pairs(c,(0,o[1],o[2]),KEY); print(sz,len(p),time.perf_counter()-t)

# ── cell 2 · run_xj9pp9z2q1f688s63xxe9hgza6 · failed — left out: it did not succeed, so a re-run skips it ──

# ── cell 3 · run_jf18dp7pzpr971tqyty5d2r6pz · succeeded ─────────────────────────────────────────────
src = r'''
"""Compare v3.1 coal channel on 64^3 cubes vs 128x64x128 regions, 16 bits each.
In memory only; reads cached code arrays dumped from the worlds (Y=0..63)."""
import sys, os, time, hashlib
import numpy as np
SRC = "/mnt/user-data/uploads/coevolutionary-voxel-optimization/src"
sys.path.insert(0, SRC)
from mcstego import coal_v3 as v3

CACHE = "/mnt/user-data/uploads/coevolutionary-voxel-optimization/runs/v3-size-compare/cache"
KEY = "mcstego-dev-key-1"
BITS = 16
N_MSG = 3
W = v3.Weights()
SIZES = {"S64": (64, 64), "L128": (128, 128)}  # (Z, X) extent; Y = 0..63 always

def phase_keys():
    out = {}; i = 0
    while len(out) < 2:
        k = f"attacker-probe-{i}"; out.setdefault(v3._phase(k), k); i += 1
    return out
PK = phase_keys()

def seed_of(*parts):
    return int.from_bytes(hashlib.sha256(repr(parts).encode()).digest()[:8], "big")

def coal_mask(a): return (a == v3.COAL) | (a == v3.DEEP_COAL)

def degree_hist(a):
    c = coal_mask(a); inner = c[1:-1, 1:-1, 1:-1]
    k = np.zeros(inner.shape, np.int8)
    for dy, dz, dx in v3.FACES:
        k += c[1+dy:c.shape[0]-1+dy, 1+dz:c.shape[1]-1+dz, 1+dx:c.shape[2]-1+dx]
    return np.bincount(k[inner], minlength=7)

def pair_features(a, P):
    """Attacker features on the key-free candidate set P (union of both phases)."""
    if not len(P): return np.nan, np.nan
    cells = v3._pair_cells(P)
    c = coal_mask(a)
    ore_first = a[tuple(cells[:, 0].T)] == v3.COAL
    ore = np.where(ore_first[:, None], cells[:, 0], cells[:, 1])
    deg = np.zeros(len(P))
    for dy, dz, dx in v3.FACES:
        deg += c[ore[:, 0]+dy, ore[:, 1]+dz, ore[:, 2]+dx]
    return float(deg.mean()), float(ore_first.mean())

def features(a, P):
    con = v3.axis_contacts(a); h = degree_hist(a); n = int(coal_mask(a).sum())
    deg, low = pair_features(a, P)
    return {"n_coal": n, "c_y": int(con[0]), "c_z": int(con[1]), "c_x": int(con[2]),
            "contacts_per_ore": float(con.sum() / max(n, 1)),
            "x_share": float(con[2] / max(con[1] + con[2], 1)),
            "lonely_frac": float(h[0] / max(h.sum(), 1)),
            "deg1_frac": float(h[1] / max(h.sum(), 1)),
            "mean_deg": float((h * np.arange(7)).sum() / max(h.sum(), 1)),
            "pair_ore_deg": deg, "pair_low_share": low}

def safe_decode(a, origin, length, bits):
    try:
        got = v3.decode(a, origin, KEY, length)
        return float((got != bits).mean())
    except v3.CapacityError:
        return float("nan")

def perturb(a, kind, rng):
    b = a.copy()
    if kind.startswith("mine"):
        k = int(kind[4:])
        idx = np.argwhere(coal_mask(b))
        if len(idx):
            sel = idx[rng.choice(len(idx), size=min(k, len(idx)), replace=False)]
            b[tuple(sel.T)] = v3.AIR_CODE
    elif kind == "tunnel":
        y = int(rng.integers(1, b.shape[0] - 2))
        if rng.integers(2):
            z = int(rng.integers(0, b.shape[1])); b[y:y+2, z, :] = v3.AIR_CODE
        else:
            x = int(rng.integers(0, b.shape[2])); b[y:y+2, :, x] = v3.AIR_CODE
    return b

PERTURB = ["mine1", "mine5", "mine20", "tunnel"]
N_PERT = 4

def run_unit(args):
    world, size, z0, x0 = args
    d = np.load(os.path.join(CACHE, world + ".npz"))
    full = d["codes"]; oy, oz, ox = (int(v) for v in d["origin"])
    dz, dx = SIZES[size]
    cube = np.ascontiguousarray(full[:, z0:z0+dz, x0:x0+dx])
    origin = (oy, oz + z0, ox + x0)
    t = time.perf_counter(); pairs = v3.candidate_pairs(cube, origin, KEY); t_pairs = time.perf_counter() - t
    t = time.perf_counter(); v3.ordered_pairs(cube, origin, KEY); t_order = time.perf_counter() - t
    P = np.vstack([v3.candidate_pairs(cube, origin, PK[0]), v3.candidate_pairs(cube, origin, PK[1])])
    row = {"world": world, "split": world.split("-")[0], "size": size, "z": origin[1], "x": origin[2],
           "voxels": int(cube.size), "pairs": len(pairs), "groups": len(pairs) // v3.GROUP,
           "attacker_pairs": len(P), "t_pairs": t_pairs, "t_order": t_order}
    row.update({"cover_" + k: v for k, v in features(cube, P).items()})
    eps = []
    if row["groups"] >= BITS:
        for m in range(N_MSG):
            s = seed_of("size-compare", world, size, origin, m)
            bits = np.random.default_rng(s).integers(0, 2, size=BITS)
            task = v3.make_task(cube, origin, KEY, bits)
            pol = {}
            t = time.perf_counter(); pol["random"] = v3.random_path(task, s + 1); tr = time.perf_counter() - t
            t = time.perf_counter(); pol["greedy"] = v3.greedy(task, W); tg = time.perf_counter() - t
            t = time.perf_counter(); ex = v3.exact(task, W); te = time.perf_counter() - t
            if ex is not None: pol["exact"] = ex
            times = {"random": tr, "greedy": tg, "exact": te}
            for name, path in pol.items():
                sw = v3.chosen(task, path)
                stego = v3.apply_swaps(cube, sw)
                t = time.perf_counter(); got = v3.decode(stego, origin, KEY, BITS); t_dec = time.perf_counter() - t
                dl = v3.delta(cube, sw)
                e = {"world": world, "split": row["split"], "size": size, "z": origin[1], "x": origin[2],
                     "msg": m, "policy": name, "m_flips": len(task.options),
                     "bit_errors": int((got != bits).sum()),
                     "invariants_ok": bool(v3.same_invariants(cube, stego, origin)),
                     "changed": int((stego != cube).sum()), "J": dl.cost(W), "d8": dl.d8,
                     "hist_l1": int(sum(map(abs, dl.hist))), "dc_y": dl.contacts[0], "dc_z": dl.contacts[1],
                     "dc_x": dl.contacts[2], "t_policy": times[name], "t_decode": t_dec,
                     "t_embed_total": t_pairs + t_order + times[name]}
                e.update({"stego_" + k: v for k, v in features(stego, P).items()})
                if name == "greedy":
                    rng = np.random.default_rng(s + 7)
                    for kind in PERTURB:
                        bers = [safe_decode(perturb(stego, kind, rng), origin, BITS, bits) for _ in range(N_PERT)]
                        arr = np.array(bers, float)
                        e["ber_" + kind] = float(np.where(np.isnan(arr), 0.5, arr).mean())
                        e["ok_" + kind] = float(np.mean(arr == 0))
                        e["lost_" + kind] = float(np.mean(np.isnan(arr)))
                eps.append(e)
    return row, eps

def units(worlds):
    out = []
    for w in worlds:
        for size, (dz, dx) in SIZES.items():
            for z in range(0, 512 - dz + 1, dz):
                for x in range(0, 512 - dx + 1, dx):
                    out.append((w, size, z, x))
    return out
'''
open("size_compare.py", "w").write(src)
import importlib, sys, time
sys.path.insert(0, ".")
import size_compare as sc; importlib.reload(sc)
for u in [("train-001","S64",0,0),("train-001","L128",0,0),("train-008","L128",128,256)]:
    t=time.perf_counter(); r,e=sc.run_unit(u); print(u, r["pairs"], r["groups"], len(e), round(time.perf_counter()-t,1), [ (x["policy"],x["bit_errors"],x["invariants_ok"],round(x["J"],1),round(x["t_policy"],2)) for x in e][:6])

# ── cell 4 · run_axprpt1088wsxnj963k13tyh8a · succeeded ─────────────────────────────────────────────
import sys, os, time, pandas as pd
sys.path.insert(0, os.getcwd())
import size_compare as sc
from multiprocessing import Pool
worlds = [f"train-{i:03d}" for i in range(1, 9)] + ["validation-001", "validation-002"]
U = sc.units(worlds)
U.sort(key=lambda u: u[1] != "L128")  # big first for load balance
t0 = time.perf_counter()
rows, eps = [], []
with Pool(4) as p:
    for i, (r, e) in enumerate(p.imap_unordered(sc.run_unit, U, chunksize=2)):
        rows.append(r); eps += e
        if i % 100 == 0: print(i, len(U), round(time.perf_counter() - t0), flush=True)
os.makedirs("results", exist_ok=True)
pd.DataFrame(rows).to_csv("results/units.csv", index=False)
pd.DataFrame(eps).to_csv("results/episodes.csv", index=False)
print("done", len(rows), len(eps), round(time.perf_counter() - t0))

# ── cell 5 · run_e3wrd70f8d1xwas9x3bptaz9sz · succeeded ─────────────────────────────────────────────
import pandas as pd, numpy as np
u = pd.read_csv("results/units.csv"); e = pd.read_csv("results/episodes.csv")
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 40)
# 1. capacity
cap = u.groupby(["split","size"]).agg(n=("pairs","size"), usable=("groups", lambda g:(g>=16).sum()),
      pairs_med=("pairs","median"), groups_med=("groups","median"), groups_p10=("groups", lambda g: g.quantile(.1)),
      groups_min=("groups","min"), coal_med=("cover_n_coal","median"))
cap["usable_pct"] = 100*cap.usable/cap.n
print(cap)
# per world usable
print(u.assign(ok=u.groups>=16).groupby(["size","world"]).ok.mean().unstack(0).round(3))
# paired: L region vs its 4 S cubes
u["Lz"]=(u.z+256)//128; u["Lx"]=(u.x+256)//128
S=u[u["size"]=="S64"]; L=u[u["size"]=="L128"]
agg=S.groupby(["world","Lz","Lx"]).agg(s_any=("groups",lambda g:(g>=16).any()), s_all=("groups",lambda g:(g>=16).all()),
     s_cnt=("groups",lambda g:(g>=16).sum()), s_pairs=("pairs","sum"))
m=L.set_index(["world","Lz","Lx"]).join(agg)
m["l_ok"]=m.groups>=16
print(pd.crosstab(m.l_ok, m.s_cnt)); print("L pairs / sum S pairs:", (m.pairs/m.s_pairs).describe().round(3).to_dict())
# 2. decode correctness
print(e.groupby(["size","policy"]).agg(eps=("bit_errors","size"), bit_err=("bit_errors","sum"), inv_ok=("invariants_ok","mean"),
      units=("x", "size")))
print(e.groupby(["split","size"]).apply(lambda d: d.drop_duplicates(["world","z","x"]).shape[0]))

# ── cell 6 · run_4yy7f2x9yy81nhhne97e70xa7d · succeeded ─────────────────────────────────────────────
e["dc_tot"]=e.dc_y+e.dc_z+e.dc_x
e=e.merge(u[["world","size","z","x","pairs","groups","cover_n_coal","cover_c_y","cover_c_z","cover_c_x","voxels"]+[c for c in u.columns if c.startswith("cover_") and c not in("cover_n_coal","cover_c_y","cover_c_z","cover_c_x")]],on=["world","size","z","x"])
e["rel_dc"]=e.dc_tot/(e.cover_c_y+e.cover_c_z+e.cover_c_x)
e["used_frac"]=64/e.pairs
print(e.groupby(["size","policy"]).agg(m=("m_flips","mean"),changed=("changed","mean"),J=("J","mean"),d8=("d8","mean"),hist_l1=("hist_l1","mean"),
  dc_y=("dc_y","mean"),dc_z=("dc_z","mean"),dc_x=("dc_x","mean"),dc_tot=("dc_tot","mean"),dc_neg=("dc_tot",lambda s:(s<0).mean()),
  rel_dc_pct=("rel_dc",lambda s:100*s.mean()), used_frac=("used_frac","mean")).round(3))
# exact coverage
print(e[e.policy=="greedy"].groupby("size").m_flips.describe())
# paired policy comparison on common episodes (where exact exists)
k=["world","size","z","x","msg"]
pv=e.pivot_table(index=k,columns="policy",values="J").dropna()
print(pv.groupby(level="size").mean().round(2), pv.groupby(level="size").apply(lambda d:(d.greedy>d.exact+1e-9).mean()).round(3))

# ── cell 7 · run_g67xmd52mkh0dcwabgpn78cyfb · succeeded ─────────────────────────────────────────────
from scipy.stats import mannwhitneyu
feats=["contacts_per_ore","x_share","mean_deg","deg1_frac","lonely_frac","pair_ore_deg","pair_low_share"]
rng=np.random.default_rng(0)
def auc(a,b):  # P(stego score < cover score) oriented so >0.5 = detectable in direction of mean shift
    U=mannwhitneyu(a,b).statistic/(len(a)*len(b)); return max(U,1-U)
out=[]
for size in ["S64","L128"]:
    for pol in ["random","greedy","exact"]:
        d=e[(e["size"]==size)&(e.policy==pol)&(e.split=="train")]
        d0=d[d.msg==0]
        for f in feats:
            delta=d["stego_"+f]-d["cover_"+f]
            # natural spread among usable cover units of this size (train)
            nat=u[(u["size"]==size)&(u.split=="train")&(u.groups>=16)]["cover_"+f]
            dz=delta.mean()/nat.std()
            # bootstrap CI over units for d
            g=d.assign(delta=delta).groupby(["world","z","x"]).delta.mean().values
            bs=[rng.choice(g,len(g)).mean()/nat.std() for _ in range(1000)]
            out.append(dict(size=size,policy=pol,feature=f,mean_delta=delta.mean(),nat_sd=nat.std(),d=dz,
                            d_lo=np.percentile(bs,2.5),d_hi=np.percentile(bs,97.5),
                            sign_neg=(delta<0).mean(),sign_pos=(delta>0).mean(),
                            auc_unpaired=auc(d0["stego_"+f].values,d0["cover_"+f].values)))
det=pd.DataFrame(out)
print(det[det.policy!="random"].round(4).to_string())
print(det[det.policy=="random"].round(4).to_string())

# ── cell 8 · run_445msc94fzczgvg167epxy8mf8 · succeeded ─────────────────────────────────────────────
tr=e[e.split=="train"]
# AUC CI for the strongest attacker feature, msg 0
for size in ["S64","L128"]:
    for pol in ["greedy","exact","random"]:
        d0=tr[(tr["size"]==size)&(tr.policy==pol)&(tr.msg==0)]
        a,b=d0.stego_pair_ore_deg.values,d0.cover_pair_ore_deg.values
        bs=[]
        for _ in range(1000):
            i=rng.integers(0,len(a),len(a)); bs.append(auc(a[i],b[i]))
        print(size,pol,len(a),round(auc(a,b),3),np.percentile(bs,[2.5,97.5]).round(3))
# timing
uu=u[u.split=="train"]
print(uu.groupby("size")[["t_pairs","t_order"]].agg(["median","max"]).round(3))
print(tr.groupby(["size","policy"])[["t_policy","t_decode","t_embed_total"]].agg(["median","mean","max"]).round(3))
# robustness (greedy stego, all splits)
g=e[e.policy=="greedy"]
cols=[c for c in g.columns if c.startswith(("ber_","ok_","lost_"))]
print(g.groupby("size")[cols].mean().round(3).T)

# ── cell 9 · run_0bj3byq7sdm1ks9x6gvgj0q39w · succeeded ─────────────────────────────────────────────
src2 = r'''
import numpy as np, os
import size_compare as sc
from size_compare import v3
PLAN = {"S64": [("mine", 1), ("mine", 5), ("mine", 20), ("tunnel", 1)],
        "L128": [("mine", 4), ("mine", 20), ("mine", 80), ("tunnel", 2)]}
NDRAW = 8
def tunnels(a, n, rng):
    b = a
    for _ in range(n): b = sc.perturb(b, "tunnel", rng)
    return b
def run(args):
    world, size, z0, x0 = args
    d = np.load(os.path.join(sc.CACHE, world + ".npz")); full = d["codes"]; oy, oz, ox = (int(v) for v in d["origin"])
    dz, dx = sc.SIZES[size]; cube = np.ascontiguousarray(full[:, z0:z0+dz, x0:x0+dx]); origin = (oy, oz+z0, ox+x0)
    if v3.capacity(cube, origin, sc.KEY) < sc.BITS: return []
    s = sc.seed_of("size-compare", world, size, origin, 0)
    bits = np.random.default_rng(s).integers(0, 2, size=sc.BITS)
    task = v3.make_task(cube, origin, sc.KEY, bits)
    stego = v3.apply_swaps(cube, v3.chosen(task, v3.greedy(task, sc.W)))
    rng = np.random.default_rng(s + 99); out = []
    for kind, k in PLAN[size]:
        for r in range(NDRAW):
            b = sc.perturb(stego, f"mine{k}", rng) if kind == "mine" else tunnels(stego, k, rng)
            ber = sc.safe_decode(b, origin, sc.BITS, bits)
            out.append(dict(world=world, size=size, z=origin[1], x=origin[2], kind=kind, k=k, draw=r, ber=ber))
    return out
'''
open("robust_density.py","w").write(src2)
import importlib, robust_density as rd; importlib.reload(rd)
from multiprocessing import Pool
worlds=[f"train-{i:03d}" for i in range(1,9)]+["validation-001","validation-002"]
U=sc.units(worlds) if 'sc' in dir() else None

# ── cell 10 · run_f5fgxes6v6y8fhd2tnqyfme5qb · succeeded ────────────────────────────────────────────
import sys, os, time, pandas as pd
sys.path.insert(0, os.getcwd())
import size_compare as sc, robust_density as rd
from multiprocessing import Pool
worlds=[f"train-{i:03d}" for i in range(1,9)]+["validation-001","validation-002"]
U=sc.units(worlds); U.sort(key=lambda u: u[1]!="L128")
t0=time.perf_counter(); rows=[]
with Pool(4) as p:
    for r in p.imap_unordered(rd.run, U, chunksize=2): rows+=r
df=pd.DataFrame(rows); df.to_csv("results/robustness_density.csv", index=False)
df["lost"]=df.ber.isna(); df["ok"]=df.ber==0; df["ber05"]=df.ber.fillna(0.5)
print(df.groupby(["size","kind","k"]).agg(n=("ber","size"),ok=("ok","mean"),ber=("ber05","mean"),lost=("lost","mean")).round(3), round(time.perf_counter()-t0))

# ── cell 11 · run_rdbtfhmb5hq2zm4dy2s56jevsk · succeeded ────────────────────────────────────────────
va=e[e.split=="validation"]
for size in ["S64","L128"]:
    for pol in ["greedy","exact"]:
        d=va[(va["size"]==size)&(va.policy==pol)]
        nat=u[(u["size"]==size)&(u.split=="train")&(u.groups>=16)]
        for f in ["pair_ore_deg","contacts_per_ore"]:
            print(size,pol,f,len(d), round(((d["stego_"+f]-d["cover_"+f]).mean()/nat["cover_"+f].std()),3))
print(va.groupby(["size","policy"]).bit_errors.agg(["size","sum"]))
print(e.groupby("size").apply(lambda d: d.drop_duplicates(["world","z","x"]).pairs.pipe(lambda p:(64/p).describe())).round(3))

