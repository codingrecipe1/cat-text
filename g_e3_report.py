import os, sys, json
import numpy as np
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from g_e3_eval import g3, priors, SEMS, K, W
from cat_text.finetune_ml import MarginalLikelihoodTraitModel as M
from cat_text import items_equivalent
rng = np.random.default_rng(7); B = 2000
def ci(x): return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
def boot(d): return dict(mean=float(d.mean()), ci=ci([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]))
S = g3.setup(); X, lp, G, th, se, LL = S["X"], S["lp"], S["G"], S["th"], S["se"], S["LL"]; n = len(X)
bank = S["bank"]; info_mean = float((bank.info.sum(0) / K) @ np.exp(-0.5 * G ** 2) / np.exp(-0.5 * G ** 2).sum())
SEEDS = ["ml_s0", "ml_s1", "ml_s2"]; NAMES = ["population", "empirical", "char", "e5"] + SEEDS
E = {k: np.load(f"{W}/e3eval/{k}.npz") for k in NAMES}
o = dict(n=n, median_words=float(np.median([len(t.split()) for t in S["T"]])), discrimination=S["a"].tolist(),
         item_corr_range=[float(np.corrcoef(X.T)[np.triu_indices(K, 1)].min()), float(np.corrcoef(X.T)[np.triu_indices(K, 1)].max())],
         share_all_identical=float(np.mean((X == X[:, [0]]).all(1))), theta_sd=float(th.std()), mean_item_info=info_mean, sem_grid=SEMS)
o["models"] = {}
for k in ["char", "e5"] + SEEDS:
    P = np.load(f"{W}/e3_pred_{k}.npz"); mu, sd = P["mu"], P["sd"]
    d = dict(r=float(np.corrcoef(mu, th)[0, 1]), marginal_ll=float(M._ml_np(mu, sd, LL, G).mean()), calib_factor=float(P["c"].mean()),
             item_equivalent=float(items_equivalent(sd, 1.0, info_mean).mean()), r2_text=float(max(0, 1 - np.mean(sd ** 2))))
    if k in ("char", "e5"): d["cover90"] = float(np.mean(np.abs(th - mu) <= 1.645 * sd)); d["calib_factor_bias_removed"] = d["calib_factor"] / 1.887
    o["models"][k] = d
o["population_marginal_ll"] = float(M._ml_np(np.zeros(n), np.ones(n), LL, G).mean())
agg = lambda vals: dict(mean=float(np.mean(vals)), sd=float(np.std(vals, ddof=1)))
o["ml_mean_sd"] = {m: agg([o["models"][s][m] for s in SEEDS]) for m in ("r", "marginal_ll", "calib_factor", "item_equivalent", "r2_text")}
o["curve"] = {k: dict(items=E[k]["curve_items"].mean(1).tolist(), score=E[k]["curve_score"].mean(1).tolist(),
                      share_one_item_se05=float(np.mean(np.round(E[k]["curve_items"][SEMS.index(0.5)]) == 1))) for k in NAMES}
o["fixed"] = {k: E[k]["fixed"].mean(1).tolist() for k in NAMES}
o["curve_ml_mean_sd"] = dict(items=[agg([E[s]["curve_items"][i].mean() for s in SEEDS]) for i in range(len(SEMS))],
                             score=[agg([E[s]["curve_score"][i].mean() for s in SEEDS]) for i in range(len(SEMS))])
o["fixed_ml_mean_sd"] = [agg([E[s]["fixed"][L].mean() for s in SEEDS]) for L in range(K)]
A = E["ml_s0"]; o["ml_s0_vs"] = {}
for base in ("population", "empirical", "e5"):
    Bb = E[base]; d = {}
    for i, v in enumerate(SEMS):
        if v in (0.5, 0.45, 0.35):
            d[f"se{v}"] = dict(d_items=boot(A["curve_items"][i] - Bb["curve_items"][i]), d_score=boot(A["curve_score"][i] - Bb["curve_score"][i]))
    d["fixed_same_L"] = [boot(A["fixed"][L] - Bb["fixed"][L]) for L in range(K)]
    d["fixed_L_vs_base_L_plus_1"] = [boot(A["fixed"][L] - Bb["fixed"][L + 1]) for L in range(K - 1)]
    o["ml_s0_vs"][base] = d
P = np.load(f"{W}/e3_pred_ml_s0.npz"); mu, sd = P["mu"], P["sd"]
cum = np.cumsum(np.exp(lp), axis=2)
def pred_moments(m_, s_, R=300, seed=11):
    g = np.random.default_rng(seed); Em, Sd = np.zeros(len(m_)), np.zeros(len(m_))
    for i in range(len(m_)):
        t = m_[i] + s_[i] * g.standard_normal(R); gi = np.clip(np.searchsorted(G, t), 0, len(G) - 1); u = g.random((R, K))
        Xs = np.stack([(u[:, j][:, None] > cum[j][gi]).sum(1) for j in range(K)], 1).clip(0, 4)
        Lm = sum(lp[j][:, Xs[:, j]].T for j in range(K)) - 0.5 * G ** 2; w = np.exp(Lm - Lm.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        tt = w @ G; Em[i], Sd[i] = tt.mean(), tt.std()
    return Em, np.maximum(Sd, 1e-6)
Em, Sdm = pred_moments(mu, sd); z0 = (th - Em) / Sdm
disc = {"flag_rate_unswapped": float(np.mean(np.abs(z0) > 1.96))}
for dist in (0.5, 1.0, 1.5):
    aucs, det = [], []
    for rep in range(100):
        g = np.random.default_rng(3000 + rep); ix = g.integers(0, n, n); yy = th[ix]; EE, SS = Em[ix], Sdm[ix]
        perm = g.permutation(n); cand = np.where(np.abs(yy - yy[perm]) > dist)[0]
        sw = np.zeros(n, bool); sw[g.choice(cand, min(len(cand), n // 20), replace=False)] = True
        E2_, S2_ = EE.copy(), SS.copy(); E2_[sw], S2_[sw] = EE[perm[sw]], SS[perm[sw]]
        zz = np.abs((yy - E2_) / S2_); aucs.append(roc_auc_score(sw, zz)); det.append((zz > 1.96)[sw].mean())
    disc[f"swap_gt{dist}"] = dict(auc=float(np.mean(aucs)), auc_ci=ci(aucs), detection=float(np.mean(det)))
o["discordance_ml_s0"] = disc
def resid_corr(Xr, mu_):
    cs = []
    for j in range(K):
        keep = [k for k in range(K) if k != j]
        Lm = sum(lp[k][:, Xr[:, k] - 1].T for k in keep) - 0.5 * G ** 2; w = np.exp(Lm - Lm.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        tj = w @ G; ex = w @ (np.exp(lp[j]) @ np.arange(1, 6)); cs.append(float(np.corrcoef(mu_ - tj, Xr[:, j] - ex)[0, 1]))
    return cs
obs = resid_corr(X, mu); ref = []
for rep in range(20):
    g = np.random.default_rng(500 + rep); tsim = mu + sd * g.standard_normal(n); gi = np.clip(np.searchsorted(G, tsim), 0, len(G) - 1); u = g.random((n, K))
    ref.append(resid_corr(np.stack([(u[:, j][:, None] > cum[j][gi]).sum(1) + 1 for j in range(K)], 1).clip(1, 5), mu))
ref = np.array(ref)
o["resid_corr"] = dict(observed=obs, reference_mean=ref.mean(0).tolist(), reference_2p5=np.percentile(ref, 2.5, 0).tolist(), reference_97p5=np.percentile(ref, 97.5, 0).tolist())
json.dump(o, open(os.path.join(HERE, "results", "g_e3.json"), "w"), indent=1)
print(json.dumps({k: o[k] for k in ("n", "median_words", "item_corr_range", "share_all_identical", "ml_mean_sd")}, indent=0))
for k, v in o["models"].items(): print(k, {a: round(b, 3) for a, b in v.items()})
print("pop LL", round(o["population_marginal_ll"], 3))
for k in NAMES: print(k, "curve", np.round(o["curve"][k]["items"], 2), "share1", round(o["curve"][k]["share_one_item_se05"], 3))
for b_, d in o["ml_s0_vs"].items():
    print(b_, {s: (round(v["d_items"]["mean"], 3), [round(x, 3) for x in v["d_items"]["ci"]], round(v["d_score"]["mean"], 4), [round(x, 4) for x in v["d_score"]["ci"]]) for s, v in d.items() if s.startswith("se")})
    print("  sameL", [(round(x["mean"], 4), [round(c, 4) for c in x["ci"]]) for x in d["fixed_same_L"]])
    print("  L vs L+1", [(round(x["mean"], 4), [round(c, 4) for c in x["ci"]]) for x in d["fixed_L_vs_base_L_plus_1"]])
print("disc", disc); print("resid", np.round(obs, 3), np.round(ref.mean(0), 3), np.round(np.percentile(ref, 97.5, 0), 3))
