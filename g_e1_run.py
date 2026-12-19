import os, sys, glob, json, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("CAT_ENGINE_DIR", os.path.join(HERE, "..", "cat_engine_release")))
from cat_engine import ItemBank, CATSession
from cat_engine.calibration import calibrate_domain
from cat_text import CharNgramEncoder, SentenceEncoder, TextTraitModel, text_prior_session, discordance, items_equivalent
from sklearn.metrics import roc_auc_score
ENC, SET = os.environ.get("ENC", "char"), os.environ.get("SET", "all"); SEED = 0
R = pd.read_pickle(os.path.expanduser("~/gwork/e1_resp.pkl"))
X = R[[f"x{j}" for j in range(1, 5)]].values
par = calibrate_domain(pd.DataFrame(X, columns=["q1", "q2", "q3", "q4"]))
bank = ItemBank(par["item_ids"], np.array(par["discrimination"]), np.array(par["thresholds"]))
G = bank.theta_grid; lp = np.log(np.clip(bank.probs, 1e-300, 1))
L = sum(lp[j][:, X[:, j] - 1].T for j in range(4)) - 0.5 * G ** 2
w = np.exp(L - L.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
th = w @ G; se = np.sqrt(np.maximum(w @ G ** 2 - th ** 2, 0)); R["theta"], R["se"] = th, se
info_mean = float((bank.info.sum(0) / 4) @ np.exp(-0.5 * G ** 2) / np.exp(-0.5 * G ** 2).sum())
sel = R[R.has_text if SET == "all" else R.substantive].reset_index(drop=True)
rng = np.random.default_rng(SEED); idx = rng.permutation(len(sel)); n = len(idx)
tr, ca, te = idx[: int(.6 * n)], idx[int(.6 * n): int(.8 * n)], idx[int(.8 * n):]
T = sel.text.values; y = sel.theta.values
if ENC.startswith("ft:"):
    from cat_text.finetune import FineTunedTraitModel
    m = FineTunedTraitModel(os.path.join(HERE, "models", ENC[3:]), epochs=int(os.environ.get("EPOCHS", 4)), threads=4,
                            freeze_layers=int(os.environ.get("FREEZE", 6)), budget_seconds=float(os.environ.get("BUDGET", 120)),
                            checkpoint=os.path.expanduser(f"~/gwork/ckpt_{ENC[3:]}_{SET}_f{os.environ.get('FREEZE', 6)}.pt")); enc = m
else:
    enc = CharNgramEncoder() if ENC == "char" else SentenceEncoder(os.path.join(HERE, "models", ENC))
    m = TextTraitModel(enc)
t0 = time.perf_counter()
m.fit(T[tr], y[tr], T[ca], y[ca])
if not getattr(m, "done", True):
    print(json.dumps(dict(partial=True, history=m.history))); sys.exit(0)
fit_s = time.perf_counter() - t0
t0 = time.perf_counter(); mu, sd = m.predict(T[te]); pred_ms = (time.perf_counter() - t0) / len(te) * 1e3
yt, set_ = y[te], sel.se.values[te]
res = dict(enc=enc.name, set=SET, n_text=int(n), n_train=len(tr), n_cal=len(ca), n_test=len(te),
           grm=dict(a=[round(a, 3) for a in par["discrimination"]]), mean_item_info=info_mean,
           theta_sd_texted=float(y.std()), theta_sd_all=float(th.std()),
           r=float(np.corrcoef(mu, yt)[0, 1]), r2=float(1 - np.mean((yt - mu) ** 2) / np.var(yt)),
           rmse=float(np.sqrt(np.mean((yt - mu) ** 2))), rmse_mean_only=float(np.sqrt(np.mean((yt - y[tr].mean()) ** 2))),
           cover90=float(np.mean(np.abs(yt - mu) <= 1.645 * sd)), cover95=float(np.mean(np.abs(yt - mu) <= 1.96 * sd)),
           cover90_conformal=float(np.mean(np.abs(yt - mu) <= m.q90 * sd / m.c * m.c)) if m.q90 else None,
           z2=float(np.mean(((yt - mu) / sd) ** 2)), sigma_mean=float(sd.mean()), calib_factor=m.c,
           items_equiv_mean=float(items_equivalent(sd, 1.0, info_mean).mean()),
           fit_seconds=fit_s, predict_ms_per_text=pred_ms, history=getattr(m, 'history', None))
Xs = sel[[f"x{j}" for j in range(1, 5)]].values
out = {}
for name in ["population", "text"]:
    n_it, est = [], []
    for i, k in enumerate(te):
        s = CATSession(bank, exposure_topk=1, min_items=1, sem_threshold=0.35) if name == "population" else \
            text_prior_session(bank, mu[i], sd[i], exposure_topk=1, min_items=1, sem_threshold=0.35)
        while not s.should_stop():
            iid = s.next_item(); s.update(iid, int(Xs[k, bank.index_of(iid)] - 1))
        n_it.append(len(s.used_items)); est.append(s.theta_hat)
    est = np.array(est)
    out[name] = dict(items=float(np.mean(n_it)), rmse=float(np.sqrt(np.mean((est - yt) ** 2))), r=float(np.corrcoef(est, yt)[0, 1]),
                     share_1item=float(np.mean(np.array(n_it) == 1)))
res["fusion"] = out
fixed = {}
for L in (1, 2):
    for name in ["population", "text"]:
        est = []
        for i, k in enumerate(te):
            s = CATSession(bank, exposure_topk=1, min_items=L, max_items=L, sem_threshold=0.0) if name == "population" else \
                text_prior_session(bank, mu[i], sd[i], exposure_topk=1, min_items=L, max_items=L, sem_threshold=0.0)
            while not s.should_stop():
                iid = s.next_item(); s.update(iid, int(Xs[k, bank.index_of(iid)] - 1))
            est.append(s.theta_hat)
        fixed[f"{name}_L{L}"] = float(np.sqrt(np.mean((np.array(est) - yt) ** 2)))
res["fixed_length_rmse"] = fixed
hold = {}
for L in (0, 1, 2):
    for name in ["population", "text"]:
        sc, sc_nc = [], []
        for i, k in enumerate(te):
            m0, s0 = (0.0, 1.0) if name == "population" else (mu[i], max(sd[i], 0.3))
            lpost = -0.5 * ((G - m0) / s0) ** 2; used = []
            for _ in range(L):
                w_ = np.exp(lpost - lpost.max()); w_ /= w_.sum()
                cand = [j for j in range(4) if j not in used]
                j = max(cand, key=lambda j: w_ @ bank.info[j]); used.append(j); lpost = lpost + lp[j][:, Xs[k, j] - 1]
            w_ = np.exp(lpost - lpost.max()); w_ /= w_.sum()
            v = np.mean([np.log(w_ @ np.exp(lp[j][:, Xs[k, j] - 1])) for j in range(4) if j not in used])
            sc.append(v)
            if not (Xs[k] == 5).all(): sc_nc.append(v)
        hold[f"{name}_L{L}"] = float(np.mean(sc)); hold[f"{name}_L{L}_not_all5"] = float(np.mean(sc_nc))
res["heldout_logscore"] = hold
np.savez(os.path.expanduser(f"~/gwork/pred_{enc.name}_{SET}.npz"), mu=mu, sd=sd, yt=yt, se=set_)
d = discordance(yt, set_, mu, sd); res["discord_flag_rate"] = float(np.mean(np.abs(d) > 1.96))
straight5 = (Xs[te] == 5).all(1); res["flag_rate_all5"] = float(np.mean(np.abs(d[straight5]) > 1.96)); res["share_all5_test"] = float(straight5.mean())
aucs = []
for rep in range(20):
    r2 = np.random.default_rng(100 + rep); perm = r2.permutation(len(te)); far = np.abs(yt - yt[perm]) > 1.0
    sw = np.zeros(len(te), bool); cand = np.where(far)[0]; pick = r2.choice(cand, min(len(cand), max(1, len(te) // 20)), replace=False); sw[pick] = True
    mu2, sd2 = mu.copy(), sd.copy(); mu2[sw], sd2[sw] = mu[perm[sw]], sd[perm[sw]]
    aucs.append(roc_auc_score(sw, np.abs(discordance(yt, set_, mu2, sd2))))
res["swap_auc"] = float(np.mean(aucs)); res["swap_auc_sd"] = float(np.std(aucs))
json.dump(res, open(os.path.join(HERE, "results", f"g_e1_{enc.name}_{SET}.json"), "w"), indent=1, ensure_ascii=False)
print(json.dumps(res, indent=1, ensure_ascii=False))
