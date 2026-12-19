import os, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
d = pd.read_pickle(os.path.join(HERE, "data", "e2", "data.pkl"))
A = ["cleanliness", "value", "location", "rooms", "sleep_quality"]
ok = d[A + ["overall"]].isin([1, 2, 3, 4, 5]).all(1)
s = d[ok].sample(20000, random_state=0).reset_index(drop=True)
out = pd.DataFrame({"text": s["review"].astype(str), "overall": s["overall"].astype(int)})
for j, a in enumerate(A, 1): out[f"x{j}"] = s[a].astype(int)
os.makedirs(os.path.expanduser("~/gwork"), exist_ok=True); out.to_pickle(os.path.expanduser("~/gwork/e2.pkl"))
X = out[[f"x{j}" for j in range(1, 6)]].values
info = dict(n_total=int(len(d)), n_valid=int(ok.sum()), n_sample=len(out), items=A,
            item_means=[round(float(v), 3) for v in X.mean(0)], share_all_same=float((X == X[:, :1]).all(1).mean()),
            share_all5=float((X == 5).all(1).mean()), text_chars_median=float(out.text.str.len().median()),
            text_words_median=float(out.text.str.split().str.len().median()),
            item_corr_min=float(np.corrcoef(X.T)[np.triu_indices(5, 1)].min()), item_corr_max=float(np.corrcoef(X.T)[np.triu_indices(5, 1)].max()),
            overall_mean=float(out.overall.mean()))
json.dump(info, open(os.path.join(HERE, "results", "g_e2_prep.json"), "w"), indent=1); print(json.dumps(info))
