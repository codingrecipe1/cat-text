import os, sys, glob
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("CAT_ENGINE_DIR", os.path.join(HERE, "..", "cat_engine_release")))
from cat_engine import ItemBank, CATSession
from cat_engine.calibration import calibrate_domain
from cat_text import text_prior_session
DATA, ENC, PRIOR = os.environ.get("DATA", "e2"), os.environ.get("ENC", "ft"), os.environ.get("PRIOR", "text")
FLOOR, LO, HI = float(os.environ.get("FLOOR", 0.3)), int(os.environ.get("LO", 0)), int(os.environ.get("HI", 10 ** 9))
W = os.path.expanduser("~/gwork")

def setup(data, enc):
    if data == "e2":
        K = 5; D = pd.read_pickle(f"{W}/e2.pkl"); X = D[[f"x{j}" for j in range(1, K + 1)]].values; XA = X; texts = D.text.values
        par = calibrate_domain(pd.DataFrame(X, columns=[f"q{j}" for j in range(1, K + 1)]))
        idx = np.random.default_rng(0).permutation(len(D)); n = len(idx)
        tr, ca, te = idx[: int(.6 * n)], idx[int(.6 * n): int(.8 * n)], idx[int(.8 * n):]
        P = np.load(f"{W}/e2_pred_{enc}.npz") if enc else None
    else:
        K = 4; R = pd.read_pickle(f"{W}/e1_resp.pkl"); XA = R[[f"x{j}" for j in range(1, K + 1)]].values
        D = R[R.has_text].reset_index(drop=True); X = D[[f"x{j}" for j in range(1, K + 1)]].values; texts = D.text.values
        par = calibrate_domain(pd.DataFrame(XA, columns=[f"q{j}" for j in range(1, K + 1)]))
        idx = np.random.default_rng(0).permutation(len(D)); n = len(idx)
        tr, ca, te = idx[: int(.6 * n)], idx[int(.6 * n): int(.8 * n)], idx[int(.8 * n):]
        P = np.load(f"{W}/pred_{enc}_all.npz") if enc else None
    a, b = np.array(par["discrimination"]), np.array(par["thresholds"])
    full = ItemBank(par["item_ids"], a, b); G = full.theta_grid; lp = np.log(np.clip(full.probs, 1e-300, 1))
    Lk = sum(lp[j][:, X[:, j] - 1].T for j in range(K)) - 0.5 * G ** 2
    w = np.exp(Lk - Lk.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    th = w @ G; se = np.sqrt(np.maximum(w @ G ** 2 - th ** 2, 0))
    mu, sd = (P["mu"], P["sd"]) if P is not None else (None, None)
    return dict(K=K, X=X, XA=XA, texts=texts, par=par, a=a, b=b, G=G, lp=lp, th=th, se=se, tr=tr, ca=ca, te=te, mu=mu, sd=sd, info=full.info)

if __name__ == "__main__":
    S = setup(DATA, ENC); K, X, a, b, G, lp, te, par = S["K"], S["X"], S["a"], S["b"], S["G"], S["lp"], S["te"], S["par"]
    NT = len(te) if DATA == "e1" else 4000
    te = te[:NT]; hi = min(HI, NT)
    if PRIOR == "empirical":
        m_e, s_e = float(S["th"][S["tr"]].mean()), float(S["th"][S["tr"]].std())
    items = np.zeros((2, K, hi - LO), int); score = np.zeros((2, K, hi - LO))
    for si, sem in enumerate((0.5, 0.35)):
        for h in range(K):
            keep = [j for j in range(K) if j != h]; sub = ItemBank([par["item_ids"][j] for j in keep], a[keep], b[keep])
            for ii, i in enumerate(range(LO, hi)):
                k = te[i]
                if PRIOR == "population": m0, s0 = 0.0, 1.0
                elif PRIOR == "empirical": m0, s0 = m_e, s_e
                else: m0, s0 = float(S["mu"][i]), max(float(S["sd"][i]), FLOOR)
                s = CATSession(sub, prior_mean=m0, prior_sd=s0, exposure_topk=1, min_items=1, sem_threshold=sem)
                while not s.should_stop():
                    iid = s.next_item(); s.update(iid, int(X[k, keep[sub.index_of(iid)]] - 1))
                lpost = -0.5 * ((G - m0) / s0) ** 2
                for iid in s.used_items: j = keep[sub.index_of(iid)]; lpost = lpost + lp[j][:, X[k, j] - 1]
                q = np.exp(lpost - lpost.max()); q /= q.sum()
                items[si, h, ii] = len(s.used_items); score[si, h, ii] = np.log(q @ np.exp(lp[h][:, X[k, h] - 1]))
    tag = f"{DATA}_{ENC}_{PRIOR}" + (f"_f{FLOOR}" if PRIOR == "text" else "") + f"_{LO}"
    np.savez(f"{W}/rev/{tag}.npz", items=items, score=score, lo=LO, hi=hi)
    print(tag, "done", hi - LO, "respondents", float(items.mean()), float(score.mean()))
