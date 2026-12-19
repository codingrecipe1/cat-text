import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from g_rev2_run import setup
from g_rev5_fixed import run
W = os.path.expanduser("~/gwork"); rng = np.random.default_rng(11); B = 2000
def boot(d): return dict(mean=float(d.mean()), ci=[float(x) for x in np.percentile([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)], [2.5, 97.5])])
out = {}
for D in ("e2", "e1"):
    S = setup(D, None); te = S["te"][: (4000 if D == "e2" else len(S["te"]))]; n = len(te); K = S["K"]
    P = np.load(f"{W}/e2_pred_ml_s0.npz" if D == "e2" else f"{W}/pred_ml_s0_all.npz"); mt, st = P["mu"][:n], np.maximum(P["sd"][:n], 0.3)
    th = S["th"][S["tr"]]; pops = {"population": (np.zeros(n), np.ones(n)), "empirical": (np.full(n, th.mean()), np.full(n, th.std()))}
    sc = {L: run(S, te, mt, st, "fixed", L)[1] for L in range(K)}
    o = out[D] = {}
    for pn, (m0, s0) in pops.items():
        pc = {L: run(S, te, m0, s0, "fixed", L)[1] for L in range(K)}
        for L in range(K):
            o[f"text_L{L}_minus_{pn}_L{L}"] = boot(sc[L] - pc[L])
            if L + 1 < K: o[f"text_L{L}_minus_{pn}_L{L+1}"] = boot(sc[L] - pc[L + 1])
        o[f"text_L2_minus_{pn}_L{K-1}"] = boot(sc[2] - pc[K - 1])
json.dump(out, open(os.path.join(HERE, "results", "g_rev5_fixed_ci.json"), "w"), indent=1)
for D in out: print(D, {k: (round(v["mean"], 3), [round(x, 3) for x in v["ci"]]) for k, v in out[D].items()})
