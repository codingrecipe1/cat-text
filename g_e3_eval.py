import os, sys, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import importlib.util
spec = importlib.util.spec_from_file_location("g3", os.path.join(HERE, "g_e3_run.py")); os.environ.setdefault("STAGE", "none")
g3 = importlib.util.module_from_spec(spec); spec.loader.exec_module(g3)
from cat_engine import ItemBank, CATSession
W = os.path.expanduser("~/gwork"); K = 8; SEMS = [0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3]
def priors(S, name):
    n = len(S["T"])
    if name == "population": return np.zeros(n), np.ones(n)
    if name == "empirical":
        m, s = np.zeros(n), np.zeros(n)
        for f in range(5):
            tr, ca, te = g3.split(S["fold"], f); m[te], s[te] = S["th"][tr].mean(), S["th"][tr].std()
        return m, s
    P = np.load(f"{W}/e3_pred_{name}.npz"); return P["mu"], np.maximum(P["sd"], 0.3)
def run(S, m0, s0, mode, val):
    X, a, b, G, lp, par = S["X"], S["a"], S["b"], S["G"], S["lp"], S["par"]; n = len(X)
    items = np.zeros((K, n)); score = np.zeros((K, n))
    for h in range(K):
        keep = [j for j in range(K) if j != h]; sub = ItemBank([par["item_ids"][j] for j in keep], a[keep], b[keep])
        for k in range(n):
            if mode == "fixed" and val == 0: used = []
            else:
                kw = dict(min_items=val, max_items=val, sem_threshold=0.0) if mode == "fixed" else dict(min_items=1, sem_threshold=val)
                s = CATSession(sub, prior_mean=float(m0[k]), prior_sd=float(s0[k]), exposure_topk=1, **kw)
                while not s.should_stop():
                    iid = s.next_item(); s.update(iid, int(X[k, keep[sub.index_of(iid)]] - 1))
                used = list(s.used_items)
            lpost = -0.5 * ((G - m0[k]) / s0[k]) ** 2
            for iid in used: j = keep[sub.index_of(iid)]; lpost = lpost + lp[j][:, X[k, j] - 1]
            q = np.exp(lpost - lpost.max()); q /= q.sum()
            items[h, k] = len(used); score[h, k] = np.log(q @ np.exp(lp[h][:, X[k, h] - 1]))
    return items.mean(0), score.mean(0)
if __name__ == "__main__":
    S = g3.setup(); name = os.environ["PRIOR"]; m0, s0 = priors(S, name)
    fx = np.array([run(S, m0, s0, "fixed", L)[1] for L in range(K)])
    cur = [run(S, m0, s0, "sem", v) for v in SEMS]
    np.savez(f"{W}/e3eval/{name}.npz", fixed=fx, curve_items=np.array([c[0] for c in cur]), curve_score=np.array([c[1] for c in cur]))
    print(name, "fixed", np.round(fx.mean(1), 3), "items", np.round([c[0].mean() for c in cur], 2), "score", np.round([c[1].mean() for c in cur], 3))
