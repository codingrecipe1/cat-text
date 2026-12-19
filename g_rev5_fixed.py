import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from g_rev2_run import setup
from cat_engine import ItemBank, CATSession
W = os.path.expanduser("~/gwork")
SEEDS = {"e2": [0, 1, 2, 3], "e1": [0, 1, 2, 3, 4]}
SEMS = [0.6, 0.55, 0.5, 0.45, 0.4, 0.35, 0.3]
def run(S, te, m0, s0, mode, val):
    K, X, a, b, G, lp, par = S["K"], S["X"], S["a"], S["b"], S["G"], S["lp"], S["par"]
    items = np.zeros((K, len(te))); score = np.zeros((K, len(te)))
    for h in range(K):
        keep = [j for j in range(K) if j != h]; sub = ItemBank([par["item_ids"][j] for j in keep], a[keep], b[keep])
        for i, k in enumerate(te):
            kw = dict(min_items=val, max_items=val, sem_threshold=0.0) if mode == "fixed" else dict(min_items=1, sem_threshold=val)
            if mode == "fixed" and val == 0: used = []
            else:
                s = CATSession(sub, prior_mean=float(m0[i]), prior_sd=float(s0[i]), exposure_topk=1, **kw)
                while not s.should_stop():
                    iid = s.next_item(); s.update(iid, int(X[k, keep[sub.index_of(iid)]] - 1))
                used = list(s.used_items)
            lpost = -0.5 * ((G - m0[i]) / s0[i]) ** 2
            for iid in used: j = keep[sub.index_of(iid)]; lpost = lpost + lp[j][:, X[k, j] - 1]
            q = np.exp(lpost - lpost.max()); q /= q.sum()
            items[h, i] = len(used); score[h, i] = np.log(q @ np.exp(lp[h][:, X[k, h] - 1]))
    return items.mean(0), score.mean(0)
if __name__ == "__main__":
    out = {}
    for D in ("e2", "e1"):
        S = setup(D, None); te = S["te"][: (4000 if D == "e2" else len(S["te"]))]; n = len(te); K = S["K"]
        th_tr = S["th"][S["tr"]]
        priors = {"population": (np.zeros(n), np.ones(n)), "empirical": (np.full(n, th_tr.mean()), np.full(n, th_tr.std()))}
        for s in SEEDS[D]:
            P = np.load(f"{W}/e2_pred_ml_s{s}.npz" if D == "e2" else f"{W}/pred_ml_s{s}_all.npz")
            priors[f"ml_s{s}"] = (P["mu"][:n], np.maximum(P["sd"][:n], 0.3))
        o = out[D] = {"fixed": {}, "curve": {}, "share_one_item_se0.5": {}}
        for name, (m0, s0) in priors.items():
            o["fixed"][name] = {str(L): float(run(S, te, m0, s0, "fixed", L)[1].mean()) for L in range(K)}
            cur = {}
            for sem in SEMS:
                it, sc = run(S, te, m0, s0, "sem", sem); cur[str(sem)] = dict(items=float(it.mean()), score=float(sc.mean()))
                if sem == 0.5: o["share_one_item_se0.5"][name] = float(np.mean(np.round(it) == 1))
            o["curve"][name] = cur
        pop = o["fixed"]["population"]; Ls = np.arange(K); ps = np.array([pop[str(L)] for L in Ls])
        eq = {}
        for name in priors:
            if name in ("population",): continue
            eq[name] = {str(L): float(np.interp(o["fixed"][name][str(L)], ps, Ls, right=np.nan)) for L in range(K)}
        o["fixed_item_equivalent"] = eq
    json.dump(out, open(os.path.join(HERE, "results", "g_rev5_fixed.json"), "w"), indent=1); print("saved")
