import os, sys, time, glob
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("CAT_ENGINE_DIR", os.path.join(HERE, "..", "cat_engine_release")))
from cat_text import SentenceEncoder
W = os.path.expanduser("~/gwork"); T = pd.read_pickle(f"{W}/e2.pkl").text.tolist()
CH, MAXLEN, BUDGET = 250, int(os.environ.get("MAXLEN", 256)), float(os.environ.get("BUDGET", 140))
enc = SentenceEncoder(os.path.join(HERE, "models", "multilingual-e5-small")); enc.model.max_seq_length = MAXLEN
t0 = time.perf_counter(); done = 0; times = []
for c in range(0, len(T), CH):
    f = f"{W}/e2_emb_{MAXLEN}_{c:05d}.npy"
    if os.path.exists(f): done += 1; continue
    if times and time.perf_counter() - t0 + np.mean(times) > BUDGET: break
    t1 = time.perf_counter(); np.save(f, enc.encode(T[c:c + CH])); times.append(time.perf_counter() - t1); done += 1
n = len(glob.glob(f"{W}/e2_emb_{MAXLEN}_*.npy"))
print(f"chunks {n}/{-(-len(T) // CH)}  ms/text {1000 * np.mean(times) / CH if times else float('nan'):.1f}")
if n == -(-len(T) // CH):
    E = np.concatenate([np.load(f"{W}/e2_emb_{MAXLEN}_{c:05d}.npy") for c in range(0, len(T), CH)]); np.save(f"{W}/e2_emb_{MAXLEN}.npy", E); print("saved", E.shape)
