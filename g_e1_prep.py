import os, glob, re, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); W = os.path.expanduser("~/gwork"); os.makedirs(W, exist_ok=True)
f = glob.glob(os.path.join(HERE, "data", "e1", "*.csv"))[0]
df = pd.read_csv(f, encoding="utf-8", dtype={"주관식_값": str}, usecols=["설문_아이디", "순번", "질문_아이디", "응답_값", "주관식_값", "입력일자"])
rec = []; cur = None
for s, q, v, t, d, w in zip(df["순번"].values, df["질문_아이디"].values, df["응답_값"].values, df["주관식_값"].values, df["입력일자"].values, df["설문_아이디"].values):
    if s == 1:
        if cur is not None and len(cur["x"]) == 4 and cur["q5"]: rec.append(cur)
        cur = dict(wave=int(w), date=d, x=[int(v)], q5=False, text=None)
    elif cur is not None:
        if s <= 4 and q % 10 == s: cur["x"].append(int(v))
        elif s == 5 and q % 10 == 5: cur["q5"] = True; cur["text"] = t if isinstance(t, str) else None
if cur is not None and len(cur["x"]) == 4 and cur["q5"]: rec.append(cur)
R = pd.DataFrame({"wave": [r["wave"] for r in rec], "date": [r["date"] for r in rec], "text": [r["text"] for r in rec]})
X = np.array([r["x"] for r in rec]); 
for j in range(4): R[f"x{j+1}"] = X[:, j]
PLACE = re.compile(r"^[\s\.\-·~!?,xXㅇ0]*$|^(없|없음|없습니다|없어요|없슴|무|특이\s*사항\s*없|해당\s*(사항)?\s*없|딱히|별로\s*없|감사|수고)")
tx = R["text"].fillna("").str.strip()
R["text"] = tx; R["has_text"] = tx.str.len() > 0
R["substantive"] = R["has_text"] & (tx.str.len() >= 5) & ~tx.str.match(PLACE)
R.to_pickle(os.path.join(W, "e1_resp.pkl"))
out = dict(n_resp=len(R), n_text=int(R.has_text.sum()), n_sub=int(R.substantive.sum()),
           by_wave=R.groupby("wave").agg(n=("x1", "size"), sub=("substantive", "sum")).astype(int).to_dict(),
           straight=float((X.std(1) == 0).mean()), mean_items=X.mean(0).round(3).tolist(),
           len_sub_median=float(tx[R.substantive].str.len().median()))
json.dump(out, open(os.path.join(HERE, "results", "g_e1_prep.json"), "w"), ensure_ascii=False, indent=1); print(json.dumps(out, ensure_ascii=False))
