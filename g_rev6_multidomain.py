import os, sys, json, glob
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.environ.get("CAT_ENGINE_DIR", os.path.join(HERE, "..", "cat_engine_release")))
from cat_engine import ItemBank, CATSession
W = os.path.expanduser("~/gwork"); OUT = os.path.join(W, "rev6")
NAG, NR, SES, FLOOR = 20, 1000, (0.5, 0.35), 0.3
DOMS = ["leadership", "goal", "agile", "attitude", "employee", "foundations"]
KS = {"e2": (0, 2, 6, "6h", "6q"), "e1": (0, 6), "e3": (0, 2, 6)}
WEAK = {"6h": 1.0, "6q": 3.0}
PK = os.path.join(HERE, "data", "fevs2024_grm_20units.jsonl")

def units():
    by = {}
    for l in open(PK):
        r = json.loads(l); by.setdefault(r["tenant"] + "|" + r["period"], {})[r["domain"]] = r
    u = list(dict.fromkeys(json.loads(l)["tenant"] + "|" + json.loads(l)["period"] for l in open(PK)))
    pick = np.arange(NAG)
    return by, u, pick

def pairs(pat):
    mu, sd = [], []
    for f in sorted(glob.glob(pat)): P = np.load(f); mu.append(P["mu"]); sd.append(P["sd"])
    mu, sd = np.concatenate(mu), np.concatenate(sd); r2 = max(0.0, 1 - float(np.mean(sd ** 2)))
    sd = np.full_like(sd, np.sqrt(np.mean(sd ** 2))) if os.environ.get("HETERO") != "1" else sd
    return (mu - mu.mean()) * np.sqrt(r2 / mu.var()), sd

def grm_draw(a, b, theta, u):
    ps = 1 / (1 + np.exp(-a[None, :, None] * (theta[:, None, None] - b[None, :, :])))
    return (u[:, :, None] < ps).sum(2)

def run_unit(ui):
    by, u, pick = units(); pk = by[u[pick[ui]]]
    SRC = {"e2": pairs(f"{W}/e2_pred_ml_s[0-3].npz"), "e1": pairs(f"{W}/pred_ml_s[0-4]_all.npz"), "e3": pairs(f"{W}/e3_pred_ml_s[0-2].npz")}
    res = {}
    for src, ks in KS.items():
        M, S = SRC[src]
        acc = {(k, se): dict(items=np.zeros(NR), sq=[], cov=[]) for k in ks for se in SES}
        for di, d in enumerate(DOMS):
            it = pk[d]["items"]; ids = [x["key"] for x in it]
            a = np.exp([x["loga"] for x in it]); b = np.array([x["b"] for x in it], float)
            bank = ItemBank(ids, a, b)
            g = np.random.default_rng(10007 * ui + 101 * di + {"e2": 0, "e1": 7, "e3": 13}[src])
            j = g.integers(0, len(M), NR); mu, sd = M[j], S[j]
            theta = mu + sd * g.standard_normal(NR)
            X = grm_draw(a, b, theta, g.random((NR, len(ids))))
            m0, V0 = float(M.mean()), float(M.var()); eta = g.standard_normal(NR)
            for k in ks:
                if k == "0e":
                    pm = np.full(NR, m0); ps = np.full(NR, np.sqrt(V0 + float(np.mean(S ** 2)))); text = True
                elif isinstance(k, str):
                    r = WEAK[k]; pm = m0 + (mu + np.sqrt(r * V0) * eta - m0) / (1 + r); ps = np.sqrt(sd ** 2 + V0 * r / (1 + r)); text = True
                else:
                    pm, ps, text = mu, sd, di < k
                for se in SES:
                    A = acc[(k, se)]
                    for i in range(NR):
                        s = CATSession(bank, prior_mean=float(pm[i]) if text else 0.0, prior_sd=float(max(ps[i], FLOOR)) if text else 1.0,
                                       exposure_topk=1, min_items=1, sem_threshold=se)
                        while not s.should_stop():
                            iid = s.next_item()
                            if iid is None: break
                            s.update(iid, int(X[i, ids.index(iid)]))
                        A["items"][i] += len(s.used_items); A["sq"].append((s.theta_hat - theta[i]) ** 2)
                        A["cov"].append(abs(s.theta_hat - theta[i]) <= 1.645 * s.sem)
        for (k, se), A in acc.items():
            res[f"{src}|{k}|{se}"] = dict(items=float(A["items"].mean()), mse=float(np.mean(A["sq"])), cov=float(np.mean(A["cov"])),
                                          items_per_resp=None)
    json.dump(res, open(f"{OUT}/unit_{ui:02d}.json", "w"))
    print("unit", ui, {k: round(v["items"], 2) for k, v in res.items()})

def agg():
    fs = sorted(glob.glob(f"{OUT}/unit_*.json")); R = [json.load(open(f)) for f in fs]
    out = dict(n_units=len(R), n_resp_per_unit=NR, full_items=68, floor=FLOOR, scenarios={})
    for src, ks in KS.items():
        for se in SES:
            base = np.array([r[f"{src}|0|{se}"]["items"] for r in R])
            for k in ks:
                key = f"{src}|{k}|{se}"; it = np.array([r[key]["items"] for r in R])
                d = dict(items_mean=float(it.mean()), items_min_unit=float(it.min()), items_max_unit=float(it.max()),
                         reduction_vs_full=float(1 - it.mean() / 68), rmse=float(np.sqrt(np.mean([r[key]["mse"] for r in R]))),
                         cover90=float(np.mean([r[key]["cov"] for r in R])))
                if k != 0:
                    diff = base - it; rng = np.random.default_rng(1)
                    bs = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(2000)]
                    d.update(saving_vs_no_text=float(diff.mean()), saving_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                             saving_share_of_adaptive=float(diff.mean() / base.mean()))
                out["scenarios"][key] = d
    for src, pat in (("e2", f"{W}/e2_pred_ml_s[0-3].npz"), ("e1", f"{W}/pred_ml_s[0-4]_all.npz"), ("e3", f"{W}/e3_pred_ml_s[0-2].npz")):
        M, S = pairs(pat); out[f"r2_{src}"] = float(M.var())
    out["r2_weak"] = {"6h": "R² × 1/2", "6q": "R² × 1/4"}
    json.dump(out, open(os.path.join(HERE, "results", "g_rev6_multidomain.json"), "w"), indent=1); print("R2", out["r2_e2"], out["r2_e1"], out["r2_e3"])
    for k, v in out["scenarios"].items():
        print(k, round(v["items_mean"], 2), f"{v['reduction_vs_full']:.1%}", round(v["rmse"], 3), round(v["cover90"], 3),
              round(v.get("saving_vs_no_text", 0), 2), [round(x, 2) for x in v.get("saving_ci", [])])

if __name__ == "__main__":
    if os.environ.get("AGG"): agg()
    else: run_unit(int(os.environ["UNIT"]))
