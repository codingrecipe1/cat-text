import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from g_rev2_run import setup
from cat_text.finetune_ml import MarginalLikelihoodTraitModel
DATA, SEED = os.environ.get("DATA", "e2"), int(os.environ.get("SEED", 0)); W = os.path.expanduser("~/gwork")
S = setup(DATA, None); X, lp, G, K = S["X"], S["lp"], S["G"], S["K"]
LL = sum(lp[j][:, X[:, j] - 1].T for j in range(K))
tr, ca, te, T = S["tr"], S["ca"], S["te"], S["texts"]
ntr = 3000 if DATA == "e2" else len(tr)
sub = tr[:ntr] if (SEED == 0 or DATA == "e1") else np.random.default_rng(SEED).choice(tr, ntr, replace=False)
tag = f"{DATA}_ml_s{SEED}"
cfg = dict(epochs=2, threads=4, freeze_layers=6, seed=SEED, budget_seconds=float(os.environ.get("BUDGET", 150)), checkpoint=f"{W}/ckpt_{tag}.pt")
cfg.update(dict(batch_size=8, max_len=256) if DATA == "e2" else {})
m = MarginalLikelihoodTraitModel(os.path.join(HERE, "models", "multilingual-e5-small"), G, **cfg)
m.fit(T[sub], LL[sub], T[ca], LL[ca])
if not m.done: print("partial", m.history); sys.exit()
out = m.predict_resumable(T[te], f"{W}/ckpt_{tag}.pt.test.npz")
if out is None: print("partial: test prediction"); sys.exit()
mu, sd = out
np.savez(f"{W}/{'e2_pred_' if DATA == 'e2' else 'pred_'}ml_s{SEED}{'' if DATA == 'e2' else '_all'}.npz", mu=mu, sd=sd)
res = dict(data=DATA, seed=SEED, n_train=int(ntr), calib_factor=m.c, history=m.history,
           test_marginal_ll=float(m._ml_np(mu, sd, LL[te], G).mean()), r_vs_eap=float(np.corrcoef(mu, S["th"][te])[0, 1]),
           sigma_mean=float(sd.mean()), share_sd_below_floor=float(np.mean(sd < 0.3)))
json.dump(res, open(os.path.join(HERE, "results", f"g_rev3_ml_{DATA}_s{SEED}.json"), "w"), indent=1); print(json.dumps(res))
