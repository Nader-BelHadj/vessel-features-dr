# Paper 2, Experiment 5, step A: does the number of vessel loops rise from grade 3 to grade 4? Rule fixed in the study plan (version 5) before any difference between grades was seen.
import os, glob, json, warnings
import numpy as np, pandas as pd
from joblib import Parallel, delayed
warnings.filterwarnings("ignore"); IN, OUT = os.environ.get("E4_IN", "/kaggle/input"), os.environ.get("E4_OUT", "/kaggle/working"); B = int(os.environ.get("BOOT", "2000"))
R = pd.read_csv(glob.glob(f"{IN}/**/e4_features.csv", recursive=True)[0], dtype={"key": str, "id": str, "patient": str}); R["pt"] = R.source + "_" + R.patient; R["g4"] = (R.y == 4).astype(int)
def logit(X, y):
    X = np.c_[np.ones(len(X)), X]; w = np.zeros(X.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30))); H = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(X.shape[1]); d = np.linalg.solve(H, X.T @ (y - p) - 1e-6 * w); w += d
        if abs(d).max() < 1e-8: break
    return w[1]                                                                                 # first column after the constant: loops
def data(area, adj, H=None):
    r = R[R.disc_found > 0] if area == "near" else R; r = r if H is None else r[r.source == H]; z = lambda v: (v - v.mean()) / (v.std() + 1e-9); X = [z(np.log1p(r[f"T01_{area}_grow_H1_count"]))]
    X += [z(r[f"D01_{area}_{c}"]) for c in ("area", "length", "branches", "thin")] if adj else []; X += [(r.source == s).astype(float) for s in sorted(r.source.unique())[1:]] + ([(r.disc_found == 0).astype(float)] if area == "rest" else [])
    return np.c_[tuple(X)].astype(float), r.g4.values.astype(float), pd.factorize(r.pt)[0]
def run(area, adj, H=None, seed=5):
    X, y, g = data(area, adj, H); o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng(seed); v = [logit(X, y)]
    for _ in range(B): i = np.concatenate([o[k] for k in r.integers(len(o), size=len(o))]); v.append(logit(X[i], y[i]))
    v = np.array(v); b = v[1:]; return dict(n=len(y), OR=float(np.exp(v[0])), lo=float(np.exp(np.percentile(b, 2.5))), hi=float(np.exp(np.percentile(b, 97.5))), p=float(min(1, 2 * (1 + min((b <= 0).sum(), (b >= 0).sum())) / (B + 1))))
print("images", R.groupby(["source", "y"]).size().to_dict(), "| no disc", R.groupby("y").disc_found.apply(lambda v: int((v == 0).sum())).to_dict()); A = ("near", "rest"); name = {"near": "near the disc", "rest": "rest of retina"}
K = {(a, d): r for (a, d), r in zip([(a, d) for a in A for d in (0, 1)], Parallel(n_jobs=os.cpu_count())(delayed(run)(a, d) for a in A for d in (0, 1)))}
for d in (0, 1):
    o = sorted(A, key=lambda a: K[a, d]["p"]); m = 0
    for i, a in enumerate(o): m = max(m, min(1, K[a, d]["p"] * (2 - i))); K[a, d]["holm"] = m
print("\nMedian number of loops (images with a disc):"); print(R[R.disc_found > 0].groupby(["source", "y"])[["T01_near_grow_H1_count", "T01_rest_grow_H1_count", "D01_near_area", "D01_rest_area"]].median().round(3).to_string())
print("\nOdds ratio for grade 4 per standard deviation of loop count")
for d in (0, 1):
    for a in A: r = K[a, d]; print(f"  {'density added ' if d else 'loops alone   '} {name[a]:15s} n={r['n']}  OR {r['OR']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]  Holm p = {r['holm']:.4f}  {'RISES' if r['OR'] > 1 and r['holm'] < .05 else 'FALLS' if r['OR'] < 1 and r['holm'] < .05 else 'not shown'}")
print("\nEach hospital, loops alone (description only):"); HS = {}
for (a, s), r in zip([(a, s) for a in A for s in sorted(R.source.unique())], Parallel(n_jobs=os.cpu_count())(delayed(run)(a, 0, s) for a in A for s in sorted(R.source.unique()))): HS[f"{a}|{s}"] = r; print(f"  {name[a]:15s} {s:11s} OR {r['OR']:.2f} [{r['lo']:.2f}, {r['hi']:.2f}]")
v = {f"{a}{'_density' if d else ''}": bool(r["OR"] > 1 and r["holm"] < .05) for (a, d), r in K.items()}; print("=" * 60); print("STEP A:", v); json.dump(dict(main={f"{a}_{d}": r for (a, d), r in K.items()}, hospitals=HS, verdict=v), open(f"{OUT}/results_e5a.json", "w"), indent=1)
