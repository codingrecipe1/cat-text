import os, sys, glob, json, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("CAT_ENGINE_DIR", os.path.join(HERE, "..", "cat_engine_release")))
from cat_engine import ItemBank, CATSession
from cat_engine.calibration import calibrate_domain
from cat_text import CharNgramEncoder, TextTraitModel, text_prior_session, discordance, items_equivalent
from sklearn.metrics import roc_auc_score
ENC, MODE, SEED, K = os.environ.get("ENC", "char"), os.environ.get("MODE", "main"), 0, 5
W = os.path.expanduser("~/gwork"); D = pd.read_pickle(f"{W}/e2.pkl")
X = D[[f"x{j}" for j in range(1, K + 1)]].values; T = D.text.values
par = calibrate_domain(pd.DataFrame(X, columns=[f"q{j}" for j in range(1, K + 1)]))
bank = ItemBank(par["item_ids"], np.array(par["discrimination"]), np.array(par["thresholds"]))
G = bank.theta_grid; lp = np.log(np.clip(bank.probs, 1e-300, 1)); prior0 = np.exp(-0.5 * G ** 2) / np.exp(-0.5 * G ** 2).sum()
Lk = sum(lp[j][:, X[:, j] - 1].T for j in range(K)) - 0.5 * G ** 2
w = np.exp(Lk - Lk.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
y = w @ G; se_all = np.sqrt(np.maximum(w @ G ** 2 - y ** 2, 0))
info_mean = float((bank.info.sum(0) / K) @ prior0)
idx = np.random.default_rng(SEED).permutation(len(D)); n = len(idx)
tr, ca, te = idx[: int(.6 * n)], idx[int(.6 * n): int(.8 * n)], idx[int(.8 * n):]

class Pre:
    name = "e5-frozen"; fitted = True
    def __init__(self): self.E = np.load(f"{W}/e2_emb_256.npy")
    def fit(self, t): return self
    def encode(self, t): return self.E[np.asarray(t, int)]

def model(kind, rows_tr, rows_ca):
    if kind == "char":
        return TextTraitModel(CharNgramEncoder()).fit(T[rows_tr], y[rows_tr], T[rows_ca], y[rows_ca]), lambda r: T[r]
    if kind == "e5":
        return TextTraitModel(Pre()).fit(rows_tr, y[rows_tr], rows_ca, y[rows_ca]), lambda r: r
    from cat_text.finetune import FineTunedTraitModel
    ntr = int(os.environ.get("NTRAIN", 3000))
    m = FineTunedTraitModel(os.path.join(HERE, "models", "multilingual-e5-small"), epochs=int(os.environ.get("EPOCHS", 3)),
                            batch_size=int(os.environ.get("BS", 8)), max_len=int(os.environ.get("MAXLEN", 256)), threads=4, freeze_layers=6, budget_seconds=float(os.environ.get("BUDGET", 110)),
                            checkpoint=f"{W}/ckpt_e2_ft_{ntr}.pt")
    m.fit(T[rows_tr[:ntr]], y[rows_tr[:ntr]], T[rows_ca], y[rows_ca]); return m, lambda r: T[r]

def heldout(mu, sd, L):
    sc = []
    for i, k in enumerate(te):
        m0, s0 = (0.0, 1.0) if mu is None else (mu[i], max(sd[i], 0.3))
        lpost = -0.5 * ((G - m0) / s0) ** 2; used = []
        for _ in range(L):
            q = np.exp(lpost - lpost.max()); q /= q.sum()
            j = max([j for j in range(K) if j not in used], key=lambda j: q @ bank.info[j]); used.append(j); lpost = lpost + lp[j][:, X[k, j] - 1]
        q = np.exp(lpost - lpost.max()); q /= q.sum()
        sc.append(np.mean([np.log(q @ np.exp(lp[j][:, X[k, j] - 1])) for j in range(K) if j not in used]))
    return float(np.mean(sc))

def adaptive(mu, sd, sem):
    n_it, est = [], []
    for i, k in enumerate(te):
        s = CATSession(bank, exposure_topk=1, min_items=1, sem_threshold=sem) if mu is None else \
            text_prior_session(bank, mu[i], sd[i], exposure_topk=1, min_items=1, sem_threshold=sem)
        while not s.should_stop():
            iid = s.next_item(); s.update(iid, int(X[k, bank.index_of(iid)] - 1))
        n_it.append(len(s.used_items)); est.append(s.theta_hat)
    return dict(items=float(np.mean(n_it)), rmse=float(np.sqrt(np.mean((np.array(est) - y[te]) ** 2))))

if MODE == "curve":
    fp = os.path.join(HERE, "results", "g_e2_curve.json")
    out = json.load(open(fp)) if os.path.exists(fp) else {}
    for size in [int(v) for v in os.environ.get("SIZES", f"100,300,1000,3000,{len(tr)}").split(",")]:
        reps = 5 if size < len(tr) else 1; res = {"char": [], "e5": []}
        for rep in range(reps):
            sub = np.random.default_rng(rep).choice(tr, size, replace=False)
            for kind in res:
                m, f = model(kind, sub, ca); mu, sd = m.predict(f(te))
                res[kind].append([np.corrcoef(mu, y[te])[0, 1], heldout(mu, sd, 0)])
        out[str(size)] = {k: dict(r=float(np.mean([v[0] for v in vs])), heldout_L0=float(np.mean([v[1] for v in vs]))) for k, vs in res.items()}
        json.dump(out, open(fp, "w"), indent=1)
    print(json.dumps(out)); sys.exit()

t0 = time.perf_counter(); m, f = model(ENC, tr, ca); fit_s = time.perf_counter() - t0
if not getattr(m, "done", True): print(json.dumps(dict(partial=True, history=m.history))); sys.exit()
t0 = time.perf_counter()
if ENC == "ft":
    out = m.predict_resumable(f(te), f"{W}/ckpt_e2_ft_{os.environ.get('NTRAIN', 3000)}.pt.test.npz")
    if out is None: print(json.dumps(dict(partial=True, stage="test prediction"))); sys.exit()
    mu, sd = out; pred_ms = float(os.environ.get("PRED_MS", "nan"))
else:
    mu, sd = m.predict(f(te)); pred_ms = (time.perf_counter() - t0) / len(te) * 1e3
yt = y[te]; r_ = yt - mu
res = dict(enc=ENC, n=n, n_train=len(tr) if ENC != "ft" else int(os.environ.get("NTRAIN", 3000)), n_cal=len(ca), n_test=len(te),
           grm_a=[round(a, 3) for a in par["discrimination"]], mean_item_info=info_mean, theta_sd=float(y.std()),
           r=float(np.corrcoef(mu, yt)[0, 1]), r2=float(1 - np.mean(r_ ** 2) / np.var(yt)), rmse=float(np.sqrt(np.mean(r_ ** 2))),
           rmse_mean_only=float(np.sqrt(np.mean((yt - y[tr].mean()) ** 2))),
           cover90=float(np.mean(np.abs(r_) <= 1.645 * sd)), cover95=float(np.mean(np.abs(r_) <= 1.96 * sd)),
           cover90_conformal=float(np.mean(np.abs(r_) <= m.q90 * sd)), z2=float(np.mean((r_ / sd) ** 2)),
           sigma_mean=float(sd.mean()), calib_factor=float(m.c), items_equiv_mean=float(items_equivalent(sd, 1.0, info_mean).mean()),
           fit_seconds=fit_s, predict_ms_per_text=pred_ms, history=getattr(m, "history", None))
res["heldout_logscore"] = {f"{p}_L{L}": heldout(None if p == "population" else mu, sd, L) for L in range(4) for p in ("population", "text")}
res["adaptive"] = {f"{p}_se{sem}": adaptive(None if p == "population" else mu, sd, sem) for sem in (0.5, 0.35) for p in ("population", "text")}
d_ = discordance(yt, se_all[te], mu, sd); res["discord_flag_rate"] = float(np.mean(np.abs(d_) > 1.96))
aucs = []
for rep in range(20):
    g = np.random.default_rng(100 + rep); perm = g.permutation(len(te)); cand = np.where(np.abs(yt - yt[perm]) > 1.0)[0]
    sw = np.zeros(len(te), bool); sw[g.choice(cand, min(len(cand), len(te) // 20), replace=False)] = True
    mu2, sd2 = mu.copy(), sd.copy(); mu2[sw], sd2[sw] = mu[perm[sw]], sd[perm[sw]]
    aucs.append(roc_auc_score(sw, np.abs(discordance(yt, se_all[te], mu2, sd2))))
res["swap_auc"], res["swap_auc_sd"] = float(np.mean(aucs)), float(np.std(aucs))
np.savez(f"{W}/e2_pred_{ENC}.npz", mu=mu, sd=sd)
json.dump(res, open(os.path.join(HERE, "results", f"g_e2_{ENC}.json"), "w"), indent=1); print(json.dumps(res))
