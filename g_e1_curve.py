import os, sys, glob, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("CAT_ENGINE_DIR", os.path.join(HERE, "..", "cat_engine_release")))
from cat_engine.calibration import calibrate_domain
from cat_engine import ItemBank
from cat_text import CharNgramEncoder, SentenceEncoder, TextTraitModel
R = pd.read_pickle(os.path.expanduser("~/gwork/e1_resp.pkl")); X = R[[f"x{j}" for j in range(1, 5)]].values
par = calibrate_domain(pd.DataFrame(X, columns=["q1", "q2", "q3", "q4"]))
bank = ItemBank(par["item_ids"], np.array(par["discrimination"]), np.array(par["thresholds"]))
G = bank.theta_grid; lp = np.log(np.clip(bank.probs, 1e-300, 1))
L = sum(lp[j][:, X[:, j] - 1].T for j in range(4)) - 0.5 * G ** 2
w = np.exp(L - L.max(1, keepdims=True)); w /= w.sum(1, keepdims=True); R["theta"] = w @ G
S = R[R.has_text].reset_index(drop=True); T = S.text.values; y = S.theta.values; wave = S.wave.values
cache = os.path.expanduser("~/gwork/emb_e5_all.npy")
if not os.path.exists(cache):
    np.save(cache, SentenceEncoder(os.path.join(HERE, "models", "multilingual-e5-small")).encode(list(T)))
E = np.load(cache)
class Pre:
    name = "e5-frozen"; fitted = True
    def fit(self, t): return self
    def encode(self, t): return E[np.asarray(t, int)]
def evaluate(enc_kind, tr, ca, te):
    if enc_kind == "char":
        m = TextTraitModel(CharNgramEncoder()).fit(T[tr], y[tr], T[ca], y[ca]); mu, sd = m.predict(T[te])
    else:
        m = TextTraitModel(Pre()).fit(tr, y[tr], ca, y[ca]); mu, sd = m.predict(te)
    return dict(r=float(np.corrcoef(mu, y[te])[0, 1]), r2=float(1 - np.mean((y[te] - mu) ** 2) / np.var(y[te])),
                cover90=float(np.mean(np.abs(y[te] - mu) <= 1.645 * sd)))
rng = np.random.default_rng(0); idx = rng.permutation(len(S)); n = len(idx)
pool, ca, te = idx[: int(.6 * n)], idx[int(.6 * n): int(.8 * n)], idx[int(.8 * n):]
curve = {}
for size in (100, 250, 500, 1000, len(pool)):
    rs = {"char": [], "e5": []}
    for rep in range(5 if size < len(pool) else 1):
        tr = np.random.default_rng(rep).choice(pool, size, replace=False)
        for k in rs: rs[k].append(evaluate(k, tr, ca, te))
    curve[size] = {k: {m: float(np.mean([d[m] for d in v])) for m in v[0]} for k, v in rs.items()}
last = max(set(wave)); old = np.where(wave != last)[0]; new = np.where(wave == last)[0]
r2 = np.random.default_rng(1); old = r2.permutation(old); cut = int(.8 * len(old))
shift = {k: evaluate(k, old[:cut], old[cut:], new) for k in ("char", "e5")}
shift["n_train"], shift["n_test_latest_wave"] = int(cut), int(len(new))
out = dict(curve=curve, wave_shift=shift)
json.dump(out, open(os.path.join(HERE, "results", "g_e1_curve.json"), "w"), indent=1)
print(json.dumps(out))
