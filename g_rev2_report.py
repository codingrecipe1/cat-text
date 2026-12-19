import os, sys, json
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from g_rev2_run import setup
W = os.path.expanduser("~/gwork"); REV = f"{W}/rev"; B = 2000; rng = np.random.default_rng(2026)
BIAS = float(np.exp(-0.5 * -1.2704))
R = json.load(open(os.path.join(HERE, "results", "g_e2_ft.json")))
out = {"bias_factor_sd": BIAS}
ENCS = {"e2": ["ft", "e5", "char"], "e1": ["ft-multilingual-e5-small", "multilingual-e5-small", "char-ngram"]}
RES = {"e2": {"ft": "g_e2_ft.json", "e5": "g_e2_e5.json", "char": "g_e2_char.json"},
       "e1": {"ft-multilingual-e5-small": "g_e1_ft-multilingual-e5-small_all.json", "multilingual-e5-small": "g_e1_multilingual-e5-small_all.json", "char-ngram": "g_e1_char-ngram_all.json"}}
def ci(x): return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]
def boot_mean(d):
    n = len(d); bs = [d[rng.integers(0, n, n)].mean() for _ in range(B)]; return dict(mean=float(d.mean()), ci=ci(bs))
for DATA in ("e2", "e1"):
    o = out[DATA] = {}
    S = setup(DATA, ENCS[DATA][0]); te = S["te"]; y = S["th"][te]; se = S["se"][te]
    lens = np.array([len(str(t)) for t in S["texts"][te]])
    preds = {}
    for enc in ENCS[DATA]:
        P = np.load(f"{W}/e2_pred_{enc}.npz") if DATA == "e2" else np.load(f"{W}/pred_{enc}_all.npz")
        mu, sd = P["mu"], P["sd"]; preds[enc] = (mu, sd); r = y - mu
        res = json.load(open(os.path.join(HERE, "results", RES[DATA][enc])))
        c = float(res.get("calib_factor")); d = o.setdefault("models", {}).setdefault(enc, {})
        d["calib_factor_reported"] = c
        if not enc.startswith("ft"): d["calib_factor_bias_corrected"] = c / BIAS
        cov = np.abs(r) <= 1.645 * sd
        def by(v, q):
            cuts = np.quantile(v, np.linspace(0, 1, q + 1)[1:-1]); g = np.digitize(v, cuts)
            return [float(cov[g == k].mean()) for k in range(q)]
        d["cover90_gauss"] = float(cov.mean())
        d["cover90_by_sigma_decile"] = by(sd, 10); d["cover90_by_length_tercile"] = by(lens, 3); d["cover90_by_theta_quintile"] = by(y, 5)
        d["spearman_sigma_absresid"] = float(spearmanr(sd, np.abs(r)).correlation)
        d["gauss_nll"] = float(np.mean(0.5 * np.log(2 * np.pi * sd ** 2) + 0.5 * (r / sd) ** 2))
        d["r"] = float(np.corrcoef(mu, y)[0, 1]); d["share_sd_below_floor"] = float(np.mean(sd < 0.3))
    ft = ENCS[DATA][0]; n = len(y)
    for enc in ENCS[DATA][1:]:
        dr = []
        for _ in range(B):
            ix = rng.integers(0, n, n); dr.append(np.corrcoef(preds[ft][0][ix], y[ix])[0, 1] - np.corrcoef(preds[enc][0][ix], y[ix])[0, 1])
        o[f"delta_r_{ft}_minus_{enc}"] = dict(mean=float(np.mean(dr)), ci=ci(dr))
    def load(enc, prior, floor=None):
        tag = f"{DATA}_{enc}_{prior}" + (f"_f{floor}" if prior == "text" else "") + "_0"
        z = np.load(f"{REV}/{tag}.npz"); return z["items"].mean(1), z["score"].mean(1)
    pop = load(ft, "population"); emp = load(ft, "empirical")
    for si, sem in enumerate((0.5, 0.35)):
        v = o.setdefault("withheld", {}).setdefault(f"se{sem}", {})
        v["population"] = dict(items=float(pop[0][si].mean()), score=float(pop[1][si].mean()))
        v["empirical"] = dict(items=float(emp[0][si].mean()), score=float(emp[1][si].mean()))
        for enc in ENCS[DATA]:
            for fl in ((0.3, 0.5, 0.7) if enc == ft else (0.3,)):
                t = load(enc, "text", fl); key = f"text_{enc}_f{fl}"
                v[key] = dict(items=float(t[0][si].mean()), score=float(t[1][si].mean()),
                              items_hist={str(k): float(np.mean(np.round(t[0][si]) == k)) for k in range(1, S["K"])},
                              d_score_vs_population=boot_mean(t[1][si] - pop[1][si]), d_items_vs_population=boot_mean(t[0][si] - pop[0][si]),
                              d_score_vs_empirical=boot_mean(t[1][si] - emp[1][si]), d_items_vs_empirical=boot_mean(t[0][si] - emp[0][si]))
        v["empirical"]["d_score_vs_population"] = boot_mean(emp[1][si] - pop[1][si])
    mu, sd = preds[ft]
    for name, den in (("se2_plus_sigma2", lambda s_, e_: np.sqrt(e_ ** 2 + s_ ** 2)), ("sigma_only", lambda s_, e_: s_)):
        z0 = (y - mu) / den(sd, se); dd = o.setdefault("discordance", {}).setdefault(name, {"flag_rate_unswapped": float(np.mean(np.abs(z0) > 1.96))})
        for dist in (0.5, 1.0, 1.5):
            aucs, det, prec = [], [], []
            for rep in range(200):
                g = np.random.default_rng(1000 + rep); ix = g.integers(0, n, n); yy, ss, mm, sdd = y[ix], se[ix], mu[ix], sd[ix]
                perm = g.permutation(n); cand = np.where(np.abs(yy - yy[perm]) > dist)[0]
                sw = np.zeros(n, bool); sw[g.choice(cand, min(len(cand), n // 20), replace=False)] = True
                m2, s2 = mm.copy(), sdd.copy(); m2[sw], s2[sw] = mm[perm[sw]], sdd[perm[sw]]
                zz = np.abs((yy - m2) / den(s2, ss)); aucs.append(roc_auc_score(sw, zz))
                fl = zz > 1.96; det.append(fl[sw].mean()); prec.append(fl[sw].sum() / max(fl.sum(), 1))
            dd[f"swap_gt{dist}"] = dict(auc=float(np.mean(aucs)), auc_ci=ci(aucs), detection=float(np.mean(det)), precision=float(np.mean(prec)))
    if DATA == "e2":
        o["flagged_unswapped_sigma_only_test_positions"] = [int(k) for k in np.where(np.abs((y - mu) / sd) > 1.96)[0]]
S = setup("e2", "ft"); tr, ca, te, y_all = S["tr"], S["ca"], S["te"], S["th"]
from cat_text import CharNgramEncoder, TextTraitModel, items_equivalent
class Pre:
    name = "e5-frozen"; fitted = True
    def __init__(self): self.E = np.load(f"{W}/e2_emb_256.npy")
    def fit(self, t): return self
    def encode(self, t): return self.E[np.asarray(t, int)]
info_mean = float(R["mean_item_info"]); w4 = out["e2_same3000"] = {}
for kind in ("char", "e5"):
    sub = tr[:3000]
    m = TextTraitModel(CharNgramEncoder()).fit(S["texts"][sub], y_all[sub], S["texts"][ca], y_all[ca]) if kind == "char" else \
        TextTraitModel(Pre()).fit(sub, y_all[sub], ca, y_all[ca])
    mu, sd = m.predict(S["texts"][te] if kind == "char" else te); r = y_all[te] - mu
    w4[kind] = dict(r=float(np.corrcoef(mu, y_all[te])[0, 1]), calib_factor=m.c, calib_factor_bias_corrected=m.c / BIAS,
                    cover90=float(np.mean(np.abs(r) <= 1.645 * sd)), items_equiv=float(items_equivalent(sd, 1.0, info_mean).mean()))
json.dump(out, open(os.path.join(HERE, "results", "g_rev2_step2.json"), "w"), indent=1)
print("saved")
