import os, sys, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from g_rev2_run import setup
from cat_text import CharNgramEncoder, TextTraitModel, items_equivalent
from cat_text.finetune_ml import MarginalLikelihoodTraitModel as M
sys.path.insert(0, os.environ.get("CAT_ENGINE_DIR", os.path.join(HERE, "..", "cat_engine_release")))
from cat_engine.calibration import calibrate_domain
W = os.path.expanduser("~/gwork"); BIAS = float(np.exp(0.5 * 1.2704))
R2 = json.load(open(os.path.join(HERE, "results", "g_rev2_step2.json"))); R3 = json.load(open(os.path.join(HERE, "results", "g_rev3_step3.json")))
out = {"bias_factor_sd": BIAS}
class Pre:
    name = "e5-frozen"; fitted = True
    def __init__(self): self.E = np.load(f"{W}/e2_emb_256.npy")
    def fit(self, t): return self
    def encode(self, t): return self.E[np.asarray(t, int)]
for D in ("e2", "e1"):
    S = setup(D, None); X, lp, G, K, te, tr, ca, T = S["X"], S["lp"], S["G"], S["K"], S["te"], S["tr"], S["ca"], S["texts"]
    th = S["th"]; y = th[te]; LL = sum(lp[j][:, X[te, j] - 1].T for j in range(K))
    Ibar = float((S["info"].sum(0) / K) @ (np.exp(-0.5 * G ** 2) / np.exp(-0.5 * G ** 2).sum()))
    o = out[D] = {"item_info_mean": Ibar, "n_test": int(len(te)), "population_marginal_ll": float(M._ml_np(np.zeros(len(te)), np.ones(len(te)), LL, G).mean())}
    def row(mu, sd, c=None, corrected=False, theta_target=True):
        r_ = y - mu; d = dict(r=float(np.corrcoef(mu, y)[0, 1]), R2=float(1 - np.mean(r_ ** 2) / np.var(y)),
                             item_equiv=float(items_equivalent(sd, 1.0, Ibar).mean()), marginal_ll=float(M._ml_np(mu, sd, LL, G).mean()))
        if theta_target: d["cover90"] = float(np.mean(np.abs(r_) <= 1.645 * sd))
        if c is not None: d["c"] = float(c / BIAS) if corrected else float(c)
        return d
    rows = o["table2"] = {}
    names = {"e2": [("char", "char_12000"), ("e5", "e5_12000")], "e1": [("char-ngram", "char_2113"), ("multilingual-e5-small", "e5_2113")]}
    for enc, key in names[D]:
        P = np.load(f"{W}/e2_pred_{enc}.npz" if D == "e2" else f"{W}/pred_{enc}_all.npz")
        rows[key] = row(P["mu"], P["sd"], R2[D]["models"][enc]["calib_factor_reported"], corrected=True)
    if D == "e2":
        for kind in ("char", "e5"):
            sub = tr[:3000]
            m = TextTraitModel(CharNgramEncoder()).fit(T[sub], th[sub], T[ca], th[ca]) if kind == "char" else TextTraitModel(Pre()).fit(sub, th[sub], ca, th[ca])
            mu, sd = m.predict(T[te] if kind == "char" else te); rows[f"{kind}_3000"] = row(mu, sd, m.c, corrected=True)
    eap = "ft" if D == "e2" else "ft-multilingual-e5-small"
    P = np.load(f"{W}/e2_pred_{eap}.npz" if D == "e2" else f"{W}/pred_{eap}_all.npz")
    rows["ft_eap_target"] = row(P["mu"], P["sd"], R2[D]["models"][eap]["calib_factor_reported"])
    seeds = {"e2": [0, 1, 2, 3], "e1": [0, 1, 2, 3, 4]}[D]; ml = []
    for s in seeds:
        P = np.load(f"{W}/e2_pred_ml_s{s}.npz" if D == "e2" else f"{W}/pred_ml_s{s}_all.npz")
        c = json.load(open(os.path.join(HERE, "results", f"g_rev3_ml_{D}_s{s}.json")))["calib_factor"]
        ml.append(row(P["mu"], P["sd"], c, theta_target=False))
    rows["ft_ml_mean_sd"] = {k: dict(mean=float(np.mean([m_[k] for m_ in ml])), sd=float(np.std([m_[k] for m_ in ml], ddof=1))) for k in ml[0]}
    rows["ft_ml_seed0"] = ml[0]
    XA = S["XA"] if D == "e1" else X
    if D == "e2": tr_rows = tr
    else:
        R = pd.read_pickle(f"{W}/e1_resp.pkl"); has = np.where(R.has_text.values)[0]; text_te = set(has[te]); tr_rows = np.array([i for i in range(len(XA)) if i not in text_te])
    p2 = calibrate_domain(pd.DataFrame(XA[tr_rows], columns=[f"q{j}" for j in range(1, K + 1)]))
    a2, b2 = np.array(p2["discrimination"]), np.array(p2["thresholds"])
    o["grm_train_only_max_abs_diff"] = dict(a=float(np.max(np.abs(a2 - S["a"]))), b=float(np.nanmax(np.abs(b2 - S["b"]))), a_full=[round(v, 3) for v in S["a"]], a_train=[round(v, 3) for v in a2])
json.dump(out, open(os.path.join(HERE, "results", "g_rev4_tables.json"), "w"), indent=1)
print(json.dumps(out, indent=0)[:3500])
