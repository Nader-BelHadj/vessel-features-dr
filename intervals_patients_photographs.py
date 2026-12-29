# Paper 2, Experiment 19 (study plan, version 19): are intervals computed over photographs too narrow? EyePACS, the only dataset with patients. Description only.
src = open("e11.py").read(); exec(src[:src.index("J = [(S, n, d)")])
import sys, platform, importlib.metadata as im
S = "EyePACS"; N = ("none", "topology", "vessels", "quality", "quality + vessels"); P = {n: fit(S, n, False)[MAIN] for n in N}; h = R.index[R.source == S]; yy = y[h].values; pt = pd.factorize(R.patient[h])[0]
fast = lambda yb, s: (lambda r, n: (r[yb == 1].sum() - n * (n + 1) / 2) / (n * (len(yb) - n)))(pd.Series(s).rank().values, yb.sum())
c = np.bincount(pt); print("photographs", len(h), "patients", len(c), "| patients with one, two photographs:", int((c == 1).sum()), int((c == 2).sum()), "| pairs with the same grade:", int(sum(len(set(yy[pt == k])) == 1 for k in np.where(c == 2)[0])))
def boot(g, seed):
    o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng(seed); D = np.empty((B, len(N)))
    for b in range(B): i = np.concatenate([o[k] for k in r.integers(len(o), size=len(o))]); D[b] = [fast(yy[i], P[n][i]) for n in N]
    return dict(zip(N, D.T))
A, C = Parallel(n_jobs=os.cpu_count())(delayed(boot)(g, 19) for g in (pt, np.arange(len(h)))); est = {n: fast(yy, P[n]) for n in N}
for t, f in (("network alone", lambda d: d["none"]), ("vessels added", lambda d: d["vessels"] - d["none"]), ("vessels added to quality", lambda d: d["quality + vessels"] - d["quality"]), ("topology added", lambda d: d["topology"] - d["none"])):
    a, c2 = [np.percentile(f(d), [2.5, 97.5]) for d in (A, C)]; print(f"{t}: {f(est):+.4f} | patients [{a[0]:+.4f}, {a[1]:+.4f}] | photographs [{c2[0]:+.4f}, {c2[1]:+.4f}] | width photographs / patients {(c2[1] - c2[0]) / (a[1] - a[0]):.3f} | SE ratio {f(C).std() / f(A).std():.3f}")
print("python", platform.python_version())
for p in ("torch", "torchvision", "timm", "scikit-learn", "numpy", "scipy", "pandas", "opencv-python", "opencv-python-headless", "scikit-image", "gudhi", "ripser", "onnxruntime", "torch-geometric", "retinalysis-fundusprep", "pillow", "faiss-cpu"):
    try: print(p, im.version(p))
    except Exception: print(p, "not in the image")
import subprocess
for p in ("gudhi", "ripser", "onnxruntime", "torch-geometric", "retinalysis-fundusprep", "timm", "faiss-cpu"):
    q = subprocess.run([sys.executable, "-m", "pip", "index", "versions", p], capture_output=True, text=True).stdout.split("\n")[0]; print("newest today:", q)
print("E19 DONE")
