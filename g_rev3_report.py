import os, sys, json, itertools
import numpy as np
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from g_rev2_run import setup
from cat_text.finetune_ml import MarginalLikelihoodTraitModel as M
W = os.path.expanduser("~/gwork"); REV = f"{W}/rev"; rng = np.random.default_rng(7); B = 2000
def ci(x): return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
def boot(d): return dict(mean=float(d.mean()), ci=ci([d[rng.integers(0, len(d), len(d))].mean() for _ in range(B)]))
SEEDS = {"e2": [0, 1, 2, 3], "e1": [0, 1, 2, 3, 4]}; EAP = {"e2": "ft", "e1": "ft-multilingual-e5-small"}
def predf(D, enc): return f"{W}/e2_pred_{enc}.npz" if D == "e2" else f"{W}/pred_{enc}_all.npz"
def wh(D, enc, prior, fl=0.3):
    z = np.load(f"{REV}/{D}_{enc}_{prior}" + (f"_f{fl}" if prior == "text" else "") + "_0.npz")
    return z["items"], z["score"]
out = {}
for D in ("e2", "e1"):
    S = setup(D, None); X, lp, G, K, te = S["X"], S["lp"], S["G"], S["K"], S["te"]; th = S["th"]
    LLte = sum(lp[j][:, X[te, j] - 1].T for j in range(K)); o = out[D] = {}
    pop_i, pop_s = wh(D, EAP[D], "population"); emp_i, emp_s = wh(D, EAP[D], "empirical"); n = pop_s.shape[2]
    def summ(enc):
        P = np.load(predf(D, enc)); mu, sd = P["mu"], P["sd"]; it, sc = wh(D, enc, "text")
        r = dict(r=float(np.corrcoef(mu, th[te])[0, 1]), marginal_ll=float(M._ml_np(mu, sd, LLte, G).mean()), sigma_mean=float(sd.mean()))
        for si, sem in enumerate((0.5, 0.35)):
            r[f"se{sem}"] = dict(items=float(it[si].mean()), score=float(sc[si].mean()))
        return r, mu, sd, it, sc
    o["eap_model"], mu_e, sd_e, it_e, sc_e = summ(EAP[D])
    seeds = {}
    for s in SEEDS[D]:
        seeds[s], *_ = summ(f"ml_s{s}")
        seeds[s]["calib_factor"] = json.load(open(os.path.join(HERE, "results", f"g_rev3_ml_{D}_s{s}.json")))["calib_factor"]
    o["ml_seeds"] = seeds
    agg = lambda f: dict(mean=float(np.mean([f(v) for v in seeds.values()])), sd=float(np.std([f(v) for v in seeds.values()], ddof=1)))
    o["ml_mean_sd"] = dict(r=agg(lambda v: v["r"]), marginal_ll=agg(lambda v: v["marginal_ll"]), calib_factor=agg(lambda v: v["calib_factor"]),
                           **{f"se{sem}_{k}": agg(lambda v, sem=sem, k=k: v[f"se{sem}"][k]) for sem in (0.5, 0.35) for k in ("items", "score")})
    o["population"] = {f"se{sem}": dict(items=float(pop_i[si].mean()), score=float(pop_s[si].mean())) for si, sem in enumerate((0.5, 0.35))}
    o["empirical"] = {f"se{sem}": dict(items=float(emp_i[si].mean()), score=float(emp_s[si].mean())) for si, sem in enumerate((0.5, 0.35))}
    P = np.load(predf(D, "ml_s0")); mu, sd = P["mu"], P["sd"]; it, sc = wh(D, "ml_s0", "text")
    o["ml_s0_vs"] = {}
    for si, sem in enumerate((0.5, 0.35)):
        a_s, a_i = sc[si].mean(0), it[si].mean(0)
        o["ml_s0_vs"][f"se{sem}"] = dict(d_score_pop=boot(a_s - pop_s[si].mean(0)), d_items_pop=boot(a_i - pop_i[si].mean(0)),
                                         d_score_emp=boot(a_s - emp_s[si].mean(0)), d_items_emp=boot(a_i - emp_i[si].mean(0)),
                                         d_score_eap=boot(a_s - sc_e[si].mean(0)), d_items_eap=boot(a_i - it_e[si].mean(0)),
                                         items_hist={str(k): float(np.mean(np.round(a_i) == k)) for k in range(1, K)},
                                         d_score_pop_by_withheld_item=[float((sc[si][h] - pop_s[si][h]).mean()) for h in range(K)])
    o["ml_s0_vs"]["d_marginal_ll_eap"] = boot(M._ml_np(mu, sd, LLte, G) - M._ml_np(mu_e, sd_e, LLte, G))
    o["ml_s0_vs"]["d_marginal_ll_pop"] = boot(M._ml_np(mu, sd, LLte, G) - M._ml_np(np.zeros(n), np.ones(n), LLte, G))
    o["floor_sensitivity_ml_s0"] = {str(fl): {f"se{sem}": dict(items=float(wh(D, "ml_s0", "text", fl)[0][si].mean()), score=float(wh(D, "ml_s0", "text", fl)[1][si].mean()))
                                              for si, sem in enumerate((0.5, 0.35))} for fl in (0.3, 0.5, 0.7)}
    o["share_sd_below_0.5_ml_s0"] = float(np.mean(sd < 0.5)); o["share_sd_below_0.3_ml_s0"] = float(np.mean(sd < 0.3))
    pats = np.array(list(itertools.product(range(5), repeat=K)))
    Lp = sum(lp[j][:, pats[:, j]].T for j in range(K))
    wp = np.exp(Lp - 0.5 * G ** 2 - (Lp - 0.5 * G ** 2).max(1, keepdims=True)); wp /= wp.sum(1, keepdims=True); thp = wp @ G
    def pred_moments(m_, s_):
        lw = -0.5 * (G[None] - m_[:, None]) ** 2 / s_[:, None] ** 2; w = np.exp(lw - lw.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
        pp = w @ np.exp(Lp).T
        e = pp @ thp; v = pp @ thp ** 2 - e ** 2; return e, np.sqrt(np.maximum(v, 1e-9))
    y, se_ = th[te], S["se"][te]; E, SD = pred_moments(mu, sd)
    idx = {"predictive_z": lambda yy, mm, ss, ee: (yy - pred_moments(mm, ss)[0]) / pred_moments(mm, ss)[1],
           "sigma_only": lambda yy, mm, ss, ee: (yy - mm) / ss,
           "se2_plus_sigma2": lambda yy, mm, ss, ee: (yy - mm) / np.sqrt(ee ** 2 + ss ** 2)}
    o["discordance_ml_s0"] = {}
    for name, f in idx.items():
        z0 = f(y, mu, sd, se_); d = {"flag_rate_unswapped": float(np.mean(np.abs(z0) > 1.96))}
        for dist in (0.5, 1.0, 1.5):
            aucs, det, prec = [], [], []
            for rep in range(100):
                g = np.random.default_rng(3000 + rep); ix = g.integers(0, n, n); yy, ee, mm, ss = y[ix], se_[ix], mu[ix], sd[ix]
                perm = g.permutation(n); cand = np.where(np.abs(yy - yy[perm]) > dist)[0]
                sw = np.zeros(n, bool); sw[g.choice(cand, min(len(cand), n // 20), replace=False)] = True
                m2, s2 = mm.copy(), ss.copy(); m2[sw], s2[sw] = mm[perm[sw]], ss[perm[sw]]
                zz = np.abs(f(yy, m2, s2, ee)); aucs.append(roc_auc_score(sw, zz)); fl = zz > 1.96
                det.append(fl[sw].mean()); prec.append(fl[sw].sum() / max(fl.sum(), 1))
            d[f"swap_gt{dist}"] = dict(auc=float(np.mean(aucs)), auc_ci=ci(aucs), detection=float(np.mean(det)), precision=float(np.mean(prec)))
        o["discordance_ml_s0"][name] = d
    if D == "e2": o["flagged_unswapped_predictive_z_positions"] = [int(k) for k in np.where(np.abs((y - E) / SD) > 1.96)[0]]
    def resid_corr(Xr, mu_):
        cs = []
        for j in range(K):
            keep = [k for k in range(K) if k != j]
            Lm = sum(lp[k][:, Xr[:, k] - 1].T for k in keep) - 0.5 * G ** 2; w = np.exp(Lm - Lm.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
            tj = w @ G; ex = w @ (np.exp(lp[j]) @ np.arange(1, 6))
            cs.append(float(np.corrcoef(mu_ - tj, Xr[:, j] - ex)[0, 1]))
        return cs
    obs = resid_corr(X[te], mu); ref = []
    cum = np.cumsum(np.exp(lp), axis=2)
    for rep in range(20):
        g = np.random.default_rng(500 + rep); tsim = mu + sd * g.standard_normal(n)
        gi = np.clip(np.searchsorted(G, tsim), 0, len(G) - 1); u = g.random((n, K))
        Xs = np.stack([(u[:, j][:, None] > cum[j][gi]).sum(1) + 1 for j in range(K)], 1).clip(1, 5)
        ref.append(resid_corr(Xs, mu))
    ref = np.array(ref)
    o["M5b_resid_corr"] = dict(observed=obs, reference_mean=ref.mean(0).tolist(), reference_2p5=np.percentile(ref, 2.5, 0).tolist(), reference_97p5=np.percentile(ref, 97.5, 0).tolist())
json.dump(out, open(os.path.join(HERE, "results", "g_rev3_step3.json"), "w"), indent=1); print("saved")
