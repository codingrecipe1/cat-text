import json, os, numpy as np
J = lambda f: json.load(open(os.path.join("results", f)))
F, CI, MD = J("g_rev5_fixed.json"), J("g_rev5_fixed_ci.json"), J("g_rev6_multidomain.json")
out = {"fixed": {}, "curve": {}, "share_one_item": {}, "item_equiv": {}}
for D in ("e2", "e1"):
    runs = sorted(k for k in F[D]["fixed"] if k.startswith("ml_s")); Ls = sorted(F[D]["fixed"]["population"], key=int)
    out["fixed"][D] = {"population": [F[D]["fixed"]["population"][L] for L in Ls], "empirical": [F[D]["fixed"]["empirical"][L] for L in Ls],
                       "ml_mean": [float(np.mean([F[D]["fixed"][r][L] for r in runs])) for L in Ls],
                       "ml_sd": [float(np.std([F[D]["fixed"][r][L] for r in runs], ddof=1)) for L in Ls], "n_runs": len(runs)}
    ses = list(F[D]["curve"]["population"])
    out["curve"][D] = {"se": [float(s) for s in ses], "population": [F[D]["curve"]["population"][s]["items"] for s in ses],
                       "empirical": [F[D]["curve"]["empirical"][s]["items"] for s in ses],
                       "ml_mean": [float(np.mean([F[D]["curve"][r][s]["items"] for r in runs])) for s in ses],
                       "ml_sd": [float(np.std([F[D]["curve"][r][s]["items"] for r in runs], ddof=1)) for s in ses]}
    sh = F[D]["share_one_item_se0.5"]
    out["share_one_item"][D] = {"population": sh["population"], "empirical": sh["empirical"],
                                "ml_mean": float(np.mean([sh[r] for r in runs])), "ml_min": min(sh[r] for r in runs), "ml_max": max(sh[r] for r in runs)}
    eq = F[D]["fixed_item_equivalent"]
    out["item_equiv"][D] = {"L0_range": [min(eq[r]["0"] for r in runs), max(eq[r]["0"] for r in runs)],
                            "L1_range": [min(eq[r]["1"] for r in runs), max(eq[r]["1"] for r in runs)]}
out["ci"] = CI; out["multidomain"] = MD
json.dump(out, open("results/g_rev6_tables.json", "w"), indent=1)
for D in ("e2", "e1"):
    f = out["fixed"][D]; print(D, "pop", [round(x, 3) for x in f["population"]], "emp", [round(x, 3) for x in f["empirical"]])
    print("  ml", [f"{m:.3f}±{s:.3f}" for m, s in zip(f["ml_mean"], f["ml_sd"])])
    c = out["curve"][D]; print("  curve", c["se"], [round(x, 2) for x in c["population"]], [f"{m:.2f}±{s:.2f}" for m, s in zip(c["ml_mean"], c["ml_sd"])])
    print("  share", out["share_one_item"][D], out["item_equiv"][D])
