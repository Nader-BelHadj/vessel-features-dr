# Paper 2, Experiment 7: local loop clusters, each eye as its own control. Rule in the study plan, version 6 (exploration on the four hospitals; a claim needs confirmation on EyePACS).
import os, glob, json, zipfile, time, warnings
import numpy as np, pandas as pd, cv2
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from joblib import Parallel, delayed
warnings.filterwarnings("ignore"); T0 = time.time(); IN, OUT = os.environ.get("E4_IN", "/kaggle/input"), os.environ.get("E4_OUT", "/kaggle/working"); B = int(os.environ.get("BOOT", "2000"))
H, WN, ST, NSIM = 512, 64, 16, 200; YY, XX = np.mgrid[:H, :H]; RET = (YY - 255.5) ** 2 + (XX - 255.5) ** 2 <= 256 ** 2; POS = [(a, b) for a in range(0, H - WN + 1, ST) for b in range(0, H - WN + 1, ST) if RET[a:a + WN, b:b + WN].mean() >= .8]; PA = np.array(POS)
box = lambda M: (lambda C: C[PA[:, 0] + WN, PA[:, 1] + WN] - C[PA[:, 0], PA[:, 1] + WN] - C[PA[:, 0] + WN, PA[:, 1]] + C[PA[:, 0], PA[:, 1]])(np.pad(M.astype(np.float64).cumsum(0).cumsum(1), ((1, 0), (1, 0))))
def load(z, key):
    """Loop centres and vessel centre line of one eye, on a 512-pixel retina."""
    with zipfile.ZipFile(z) as Z: v = cv2.imdecode(np.frombuffer(Z.read(f"{key}_v.png"), np.uint8), 0)
    m = (v.reshape(H, 2, H, 2).max((1, 3)) > 25.5) & RET; sk = skeletonize(m); L, n = ndi.label(~m); P = []
    for i, s in enumerate(ndi.find_objects(L), 1):
        h, w = s[0].stop - s[0].start, s[1].stop - s[1].start
        if 3 <= max(h, w) <= WN and min(h, w) >= 2: q = L[s] == i; cy, cx = np.argwhere(q).mean(0); a, b = s[0].start + cy, s[1].start + cx; RET[int(a), int(b)] and P.append((int(a), int(b)))
    return np.array(P, int).reshape(-1, 2), sk, float(m.sum() / RET.sum())
def windows(z, key):
    P, sk, area = load(z, key); M = np.zeros((H, H)); np.add.at(M, (P[:, 0], P[:, 1]), 1); return P, box(M), box(sk), sk, area
def top3(x):
    """Mean of the three largest values in windows that do not overlap."""
    o = []; x = x.copy()
    for _ in range(3): k = int(x.argmax()); o.append(x[k]); x[(abs(PA - PA[k]) < WN).all(1)] = -np.inf
    return float(np.mean(o))
def score(z, key, g, seed):
    """Cluster score of an eye: excess of loops in its hot spots against random placement of the same loops along its vessels."""
    P, n, l, sk, area = windows(z, key); N = len(P); r = np.random.default_rng(seed); lm = l.mean() + 1e-9; hot = top3((l - l.mean()) / (l.std() + 1e-9))
    if N < 5 or sk.sum() < 100: return [np.nan, hot, N, area]
    D = ndi.uniform_filter(sk.astype(float), WN, mode="constant"); W = np.where(RET, np.maximum(D, 0) ** g, 0); W = (W / W.sum()).ravel(); E = box(W.reshape(H, H)) * N; f = lambda c: top3((c - E) / np.sqrt(E + .5)); c = np.cumsum(W); S = []
    for _ in range(NSIM): q = np.minimum(np.searchsorted(c, r.random(N)), H * H - 1); S.append(f(box(np.bincount(q, minlength=H * H).reshape(H, H))))
    return [(f(n) - np.mean(S)) / (np.std(S) + 1e-9), hot, N, area]
def slope(z, key):
    _, n, l, _, _ = windows(z, key); k = l > 0; return np.c_[n[k][::7] / max(n.sum(), 1), l[k][::7] / l.sum()] if n.sum() else np.zeros((0, 2))
def power(X):
    """Power g in: share of loops ~ (share of vessel length) ** g; weighted fit on binned windows."""
    q = pd.qcut(X[:, 1], 20, duplicates="drop"); t = pd.DataFrame(X, columns=["n", "l"]).groupby(q).mean(); t = t[(t.n > 0)]; return float(np.clip(np.polyfit(np.log(t.l), np.log(t.n), 1)[0], .5, 4))
def logit(X, y):
    X = np.c_[np.ones(len(X)), X]; w = np.zeros(X.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-np.clip(X @ w, -30, 30))); A = (X * (p * (1 - p))[:, None]).T @ X + 1e-6 * np.eye(X.shape[1]); d = np.linalg.solve(A, X.T @ (y - p) - 1e-6 * w); w += d
        if abs(d).max() < 1e-8: break
    return w[1:3]
def run(R, a, b=None, seed=7):
    z = lambda v: ((v - v.mean()) / (v.std() + 1e-9)).clip(-5, 5); X = [z(R[a]), z(R[b]) if b else 0 * R[a], z(np.log1p(R.loops)), z(R.area), R.nodisc] + [(R.source == s).astype(float) for s in sorted(R.source.unique())[1:]]; X = np.c_[tuple(X)].astype(float); y = R.g4.values.astype(float); G = list(R.groupby("pt").indices.values()); r = np.random.default_rng(seed); v = [logit(X, y)[0]]
    for _ in range(B): i = np.concatenate([G[k] for k in r.integers(len(G), size=len(G))]); v.append(logit(X[i], y[i])[0])
    v = np.array(v); c = v[1:]; return dict(n=len(y), OR=float(np.exp(v[0])), lo=float(np.exp(np.percentile(c, 2.5))), hi=float(np.exp(np.percentile(c, 97.5))), p=float(min(1, 2 * (1 + min((c <= 0).sum(), (c >= 0).sum())) / (B + 1))))
if __name__ == "__main__":
    M = pd.concat([pd.read_csv(f, dtype={"key": str, "id": str, "patient": str}).assign(zip=f.replace(".csv", ".zip")) for f in sorted(glob.glob(f"{IN}/**/maps_part*.csv", recursive=True))], ignore_index=True); M["pt"] = M.source + "_" + M.patient; M["g4"] = (M.y == 4).astype(int); M["nodisc"] = (M.disc_r <= 0).astype(float); J = Parallel(n_jobs=os.cpu_count())
    s3 = M[M.y == 3]; X = dict(zip(s3.index, J(delayed(slope)(t.zip, t.key) for t in s3.itertuples()))); g = {s: power(np.concatenate([X[i] for i in s3.index[s3.source != s]])) for s in M.source.unique()}; print("images", len(M), "| windows", len(PA), "| relation learned without each hospital:", {k: round(v, 2) for k, v in g.items()}, f"| {(time.time() - T0) / 60:.1f} min", flush=True)
    M[["cluster", "hot", "loops", "area"]] = J(delayed(score)(t.zip, t.key, g[t.source], 7000 + i) for i, t in enumerate(M.itertuples())); M.drop(columns="zip").to_csv(f"{OUT}/e7_scores.csv", index=False); print("eyes with too few loops, left out:", M[M.cluster.isna()].groupby("y").size().to_dict(), f"| {(time.time() - T0) / 60:.1f} min", flush=True); R = M[M.cluster.notna()].reset_index(drop=True)
    print("\nMedian by hospital and grade"); print(R.groupby(["source", "y"])[["cluster", "hot", "loops"]].median().round(2).to_string()); K = {"cluster score": run(R, "cluster"), "length hot spot (control)": run(R, "hot"), "cluster score, control in the model": run(R, "cluster", "hot")}
    print("\nOdds ratio for grade 4 per standard deviation"); [print(f"  {k:38s} n={v['n']} OR {v['OR']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]  p = {v['p']:.4f}") for k, v in K.items()]; print("\nEach hospital (description only)")
    for s, q in R.groupby("source"): v = run(q.reset_index(drop=True), "cluster", "hot"); K[s] = v; print(f"  {s:11s} OR {v['OR']:.2f} [{v['lo']:.2f}, {v['hi']:.2f}]")
    m = K["cluster score, control in the model"]; ok = m["OR"] > 1 and m["p"] < .05; print("=" * 60); print("EXPLORATION:", "PASS, needs EyePACS" if ok else "DOES NOT PASS"); json.dump(dict(results=K, power=g, ok=bool(ok)), open(f"{OUT}/results_e7.json", "w"), indent=1); print(f"{(time.time() - T0) / 60:.1f} min")
