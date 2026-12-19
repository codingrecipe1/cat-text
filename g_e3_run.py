import os, sys, glob, json, time
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("CAT_ENGINE_DIR", os.path.join(HERE, "..", "cat_engine_release")))
from cat_engine import ItemBank
from cat_engine.calibration import calibrate_domain
W = os.path.expanduser("~/gwork"); STAGE = os.environ.get("STAGE", "prep"); K = 8
ITEMS = ["Q28_1", "Q28_8", "Q28_2", "Q28_3", "Q28_4", "Q28_5", "Q28_6", "Q28_7"]
BINS = [-1, 4, 6, 7, 8, 10]

def prep():
    f = os.path.join(HERE, "data", "e3", "Job satisfaction data wave 1.csv")
    d = pd.read_csv(f, encoding="latin-1", dtype=str, usecols=["Finished"] + ITEMS + ["Q34"]).iloc[2:]
    d = d[(d.Finished == "True")].dropna(subset=ITEMS + ["Q34"])
    d = d[d.Q34.str.strip().str.len() >= 20]
    X = np.column_stack([pd.cut(d[c].astype(int), BINS, labels=False).values + 1 for c in ITEMS]).astype(int)
    out = pd.DataFrame(X, columns=[f"x{j}" for j in range(1, K + 1)]); out["text"] = d.Q34.str.strip().values
    out.to_pickle(f"{W}/e3.pkl"); print("n", len(out), "median words", float(out.text.str.split().str.len().median()))

def setup():
    D = pd.read_pickle(f"{W}/e3.pkl"); X = D[[f"x{j}" for j in range(1, K + 1)]].values; T = D.text.values
    par = calibrate_domain(pd.DataFrame(X, columns=[f"q{j}" for j in range(1, K + 1)]))
    a, b = np.array(par["discrimination"]), np.array(par["thresholds"])
    bank = ItemBank(par["item_ids"], a, b); G = bank.theta_grid; lp = np.log(np.clip(bank.probs, 1e-300, 1))
    LL = sum(lp[j][:, X[:, j] - 1].T for j in range(K))
    Lk = LL - 0.5 * G ** 2; w = np.exp(Lk - Lk.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    th = w @ G; se = np.sqrt(np.maximum(w @ G ** 2 - th ** 2, 0))
    fold = np.empty(len(D), int); fold[np.random.default_rng(0).permutation(len(D))] = np.arange(len(D)) % 5
    return dict(X=X, T=T, par=par, a=a, b=b, bank=bank, G=G, lp=lp, LL=LL, th=th, se=se, fold=fold)

def split(fold, f):
    return np.where((fold != f) & (fold != (f + 1) % 5))[0], np.where(fold == (f + 1) % 5)[0], np.where(fold == f)[0]

if STAGE == "prep":
    prep()
elif STAGE == "base":
    from cat_text import CharNgramEncoder, SentenceEncoder, TextTraitModel
    S = setup(); ENC = os.environ["ENC"]; mu = np.zeros(len(S["T"])); sd = np.zeros(len(S["T"])); cs = []
    enc = CharNgramEncoder() if ENC == "char" else SentenceEncoder(os.path.join(HERE, "models", "multilingual-e5-small"))
    for f in range(5):
        tr, ca, te = split(S["fold"], f)
        m = TextTraitModel(enc).fit(S["T"][tr], S["th"][tr], S["T"][ca], S["th"][ca]); mu[te], sd[te] = m.predict(S["T"][te]); cs.append(m.c)
    np.savez(f"{W}/e3_pred_{ENC}.npz", mu=mu, sd=sd, c=np.array(cs)); print(ENC, "r", np.corrcoef(mu, S["th"])[0, 1], "c", cs)
elif STAGE == "ml":
    from cat_text.finetune_ml import MarginalLikelihoodTraitModel
    S = setup(); SEED, F = int(os.environ.get("SEED", 0)), int(os.environ["FOLD"]); tr, ca, te = split(S["fold"], F)
    out = f"{W}/e3_ml_s{SEED}_f{F}.npz"
    if os.path.exists(out): print("done already", out); sys.exit()
    tag = f"e3_ml_s{SEED}_f{F}"
    m = MarginalLikelihoodTraitModel(os.path.join(HERE, "models", "multilingual-e5-small"), S["G"], epochs=2, threads=4, freeze_layers=6,
                                     seed=SEED, batch_size=16, max_len=128, budget_seconds=float(os.environ.get("BUDGET", 150)),
                                     checkpoint=f"{W}/ckpt_{tag}.pt")
    m.fit(S["T"][tr], S["LL"][tr], S["T"][ca], S["LL"][ca])
    if not m.done: print("partial", tag, m.history); sys.exit()
    r = m.predict_resumable(S["T"][te], f"{W}/ckpt_{tag}.pt.test.npz")
    if r is None: print("partial: test prediction", tag); sys.exit()
    np.savez(out, idx=te, mu=r[0], sd=r[1], c=m.c, history=json.dumps(m.history)); print("saved", out, "c", m.c)
elif STAGE == "collect":
    S = setup(); SEED = int(os.environ.get("SEED", 0)); n = len(S["T"]); mu = np.full(n, np.nan); sd = np.full(n, np.nan); cs = []
    for f in range(5):
        P = np.load(f"{W}/e3_ml_s{SEED}_f{f}.npz"); mu[P["idx"]] = P["mu"]; sd[P["idx"]] = P["sd"]; cs.append(float(P["c"]))
    assert not np.isnan(mu).any()
    np.savez(f"{W}/e3_pred_ml_s{SEED}.npz", mu=mu, sd=sd, c=np.array(cs)); print("seed", SEED, "r", np.corrcoef(mu, S["th"])[0, 1], "c", cs)
elif STAGE == "foldcheck":
    S = setup(); da, db = [], []
    for f in range(5):
        p = calibrate_domain(pd.DataFrame(S["X"][S["fold"] != f], columns=[f"q{j}" for j in range(1, K + 1)]))
        da.append(float(np.max(np.abs(np.array(p["discrimination"]) - S["a"])))); db.append(float(np.max(np.abs(np.array(p["thresholds"]) - S["b"]))))
    json.dump(dict(max_abs_d_discrimination=da, max_abs_d_threshold=db), open(os.path.join(HERE, "results", "g_e3_grm_foldcheck.json"), "w"), indent=1)
