import os, sys, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings('ignore')
import pandas as pd, numpy as np
import eval2 as e2, methods2 as m2

def evaluate_all(R, B):
    R = R.copy(); R['player'] = e2.player_score(R)
    c1, c4 = e2.cols_E1(R), e2.cols_E4(R)
    cov = R[R.method == 'cover'].set_index(['world', 'z', 'x'])
    out = []
    for (meth, pay), g in R[R.method != 'cover'].groupby(['method', 'payload']):
        row = dict(method=meth, payload=pay, n=len(g), infeasible=int(g.infeasible.sum()))
        ok = g[g.infeasible == False]
        if len(ok):
            row.update(bits=ok.bits_done.mean(), changed=ok.changed.mean(), exposed=ok.exposed.mean(),
                       dcoal=ok.dcoal.mean(), ms=ok.ms.mean(),
                       inv=(ok.invariant.mean() if ok.invariant.notna().any() else np.nan))
            for a in e2.ART:
                row['d_' + a] = (ok[a].to_numpy() - cov.loc[list(zip(ok.world, ok.z, ok.x)), a].to_numpy()).mean()
        for tag, fn in [('E1_LR', lambda: e2.ml_auc(R, meth, pay, c1, 'LR')), ('E1_GB', lambda: e2.ml_auc(R, meth, pay, c1, 'GB')),
                        ('E2', lambda: e2.player_auc(R, meth, pay)),
                        ('E3', lambda: e2.xray_auc(B, meth, pay, m2.E3_FILTER.get(meth))),
                        ('E4_LR', lambda: e2.ml_auc(R, meth, pay, c4, 'LR')), ('E4_GB', lambda: e2.ml_auc(R, meth, pay, c4, 'GB'))]:
            r = fn(); row[tag] = r['auc']; row[tag + '_lo'] = r['lo']; row[tag + '_hi'] = r['hi']
        print(meth, pay, {k: round(v, 3) for k, v in row.items() if k.startswith('E') and '_' not in k[3:] and isinstance(v, float)}, flush=True)
        out.append(row)
    return pd.DataFrame(out)

if __name__ == '__main__':
    tag = sys.argv[1]
    R = pd.read_csv(f'results/m2/{tag}_regions.csv'); B = pd.read_csv(f'results/m2/{tag}_blobs.csv')
    evaluate_all(R, B).to_csv(f'results/m2/eval_{tag}.csv', index=False)
