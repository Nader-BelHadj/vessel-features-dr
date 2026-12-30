# Paper 2, FDR26, step 2: is a photograph of FDR26 also in the five other datasets, or repeated inside FDR26? Same search as overlap_training_photographs.py (Experiment 18). Grades are used only by the rule on repeated photographs. No score is read.
import os, sys, glob, json, zipfile, subprocess, time
if not os.environ.get('E4_LOCAL'): print('pip', subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'faiss-cpu'], capture_output=True).returncode)
import numpy as np, pandas as pd, cv2, faiss; faiss.omp_set_num_threads(1)
from joblib import Parallel, delayed
IN, OUT, LOC = os.environ.get("E4_IN", "/kaggle/input"), os.environ.get("E4_OUT", "/kaggle/working"), os.environ.get("E4_LOCAL"); D = os.environ.get("E18_DATA", "/tmp/tr"); T0 = time.time(); cv2.setNumThreads(1); NJ = int(os.environ.get("NJ", os.cpu_count())); CUT, INL, SIDE = .8, 25, 768
def crop(im):
    """Square crop around the bright disc of the retina, 768 pixels."""
    g = im.max(2); s = max(1, max(g.shape) // 512); m = cv2.medianBlur(g[::s, ::s].copy(), 5) > 18; r, c = np.where(m.mean(1) > .05)[0], np.where(m.mean(0) > .05)[0]
    if len(r) < 20 or len(c) < 20: r, c = np.arange(m.shape[0]), np.arange(m.shape[1])
    y0, y1, x0, x1 = r[0] * s, min((r[-1] + 1) * s, g.shape[0]), c[0] * s, min((c[-1] + 1) * s, g.shape[1]); a = im[y0:y1, x0:x1]; h, w = a.shape[:2]; k = max(h, w); t, l = (k - h) // 2, (k - w) // 2
    return cv2.resize(cv2.copyMakeBorder(a, t, k - h - t, l, k - w - l, cv2.BORDER_CONSTANT), (SIDE, SIDE), interpolation=cv2.INTER_AREA)
MASK = np.hypot(*(np.mgrid[:192, :192] - 95.5)) < 88
def norm(g): g = cv2.GaussianBlur(cv2.resize(g, (192, 192), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 1); h = g - cv2.GaussianBlur(g, (0, 0), 8); v = h[MASK]; return (v - v.mean()) / (v.std() + 1e-6)
Q = 96; WIN = np.clip((46 - np.hypot(*(np.mgrid[:Q, :Q] - 47.5))) / 4, 0, 1).astype(np.float32); SC = (.88, .94, 1., 1.06, 1.12)
def small(g, s=1.):
    """96-pixel version for a search over shifts; s enlarges the photograph around its centre."""
    h = cv2.warpAffine(cv2.resize(g, (Q, Q), interpolation=cv2.INTER_AREA).astype(np.float32), np.float32([[s, 0, 47.5 * (1 - s)], [0, s, 47.5 * (1 - s)]]), (Q, Q), flags=cv2.INTER_LINEAR); h = (h - cv2.GaussianBlur(h, (0, 0), 4)) * WIN; h = np.clip(h, -3 * h.std(), 3 * h.std()); return np.fft.rfft2(h / (np.linalg.norm(h) + 1e-6)).astype(np.complex64)
def sift(g):
    g = cv2.createCLAHE(3., (8, 8)).apply(g); m = np.zeros_like(g); cv2.circle(m, (SIDE // 2,) * 2, int(SIDE * .46), 255, -1); k, d = cv2.SIFT_create(1500, contrastThreshold=.02).detectAndCompute(g, m)
    return (np.float32([q.pt for q in k]), d) if d is not None else (np.zeros((0, 2), np.float32), None)
def root(d): d = np.sqrt(d / (d.sum(1, keepdims=True) + 1e-6)).astype(np.float32); return d
def agree(a, b):
    """Number of local details that agree under one rotation, scale and shift."""
    if a[1] is None or b[1] is None or min(len(a[0]), len(b[0])) < 8: return 0
    M = [p[0] for p in cv2.BFMatcher().knnMatch(a[1], b[1], k=2) if len(p) == 2 and p[0].distance < .8 * p[1].distance]
    if len(M) < 6: return 0
    A, i = cv2.estimateAffinePartial2D(a[0][[m.queryIdx for m in M]], b[0][[m.trainIdx for m in M]], ransacReprojThreshold=6, maxIters=5000)
    if A is None: return 0
    s = np.hypot(A[0, 0], A[1, 0]); return int(i.sum()) if .5 < s < 2 else 0
Z, SRC = {}, {}
for f in sorted(glob.glob(f"{IN}/**/maps_part[1-48].csv", recursive=True)): q = pd.read_csv(f, dtype={"key": str}); Z.update({k: f.replace(".csv", ".zip") for k in q.key}); SRC.update(dict(zip(q.key, q.source if "source" in q else ["EyePACS"] * len(q))))
KEY = sorted(Z)
def ours(k):
    with zipfile.ZipFile(Z[k]) as z: return cv2.imdecode(np.frombuffer(z.read(f"{k}_i.jpg"), np.uint8), 1)
def one(k): g = crop(ours(k))[..., 1]; S = sift(g); return norm(g), small(g), S[0], (S[1].astype(np.uint8) if S[1] is not None else np.zeros((0, 128), np.uint8))
GR = {}
for f in glob.glob(f"{IN}/**/maps_part8.csv", recursive=True): q = pd.read_csv(f, dtype={"key": str, "patient": str}); GR = {a.key: (a.y, a.patient, a.id) for a in q.itertuples()}
NEW = sorted(GR); print("photographs", pd.Series(SRC).value_counts().to_dict(), flush=True); assert LOC or len(KEY) == 3435 + len(NEW)
Y = Parallel(NJ, backend="multiprocessing")(delayed(one)(k) for k in KEY); O = np.array([a[0] for a in Y], np.float32); OF = np.array([a[1] for a in Y], np.complex64); PT = np.concatenate([a[2] for a in Y]); DS = np.concatenate([a[3] for a in Y]); EN = np.cumsum([0] + [len(a[2]) for a in Y]); del Y; US = np.concatenate([np.arange(a, min(b, a + 400)) for a, b in zip(EN[:-1], EN[1:])]); DE = root(DS[US].astype(np.float32)); WHO = np.repeat(np.arange(len(KEY)), np.minimum(np.diff(EN), 400))
faiss.omp_set_num_threads(NJ); NL = min(1024, max(1, len(DE) // 200)); IX = faiss.IndexIVFFlat(faiss.IndexFlatL2(128), 128, NL); IX.train(DE[np.random.default_rng(0).permutation(len(DE))[:200000]]); IX.add(DE); IX.nprobe = min(24, NL); del DE; faiss.write_index(IX, "/tmp/ix.faiss");  del IX; print("ours read", round(time.time() - T0), "s", flush=True)
def votes(d):
    """Our photographs that hold the nearest local details, by number of votes (searched over all photographs)."""
    if d is None: return []
    global IX2
    if "IX2" not in globals(): faiss.omp_set_num_threads(1); IX2 = faiss.read_index("/tmp/ix.faiss", faiss.IO_FLAG_MMAP); IX2.nprobe = min(24, IX2.nlist)
    D2, I = IX2.search(root(d[:700]), 5); w = np.zeros(len(KEY)); r = np.arange(len(I)); q = np.exp(-(D2 - D2[:, :1]) / .05); np.add.at(w, WHO[I].ravel(), (q * np.exp(-D2[:, :1] / .3)).ravel()); return list(np.argsort(-w)[:12])
def cand(g):
    """Best five of our photographs for one training photograph, plain and mirrored: correlation and agreeing details."""
    out = []
    for fl in (0, 1):
        h = np.ascontiguousarray(g[:, ::-1]) if fl else g; c = O @ norm(h) / O.shape[1]; S = sift(h); w = np.full(len(KEY), -1.)
        for s in SC:
            H = np.conj(small(h, s))
            for j in range(0, len(KEY), 256): m = np.fft.irfft2(OF[j:j + 256] * H, s=(Q, Q)); w[j:j + 256] = np.maximum(w[j:j + 256], np.maximum(np.maximum(m[:, :13, :13].max((1, 2)), m[:, -12:, :13].max((1, 2))), np.maximum(m[:, :13, -12:].max((1, 2)), m[:, -12:, -12:].max((1, 2)))))
        out += [(KEY[i], fl, float(c[i]), agree(S, (PT[EN[i]:EN[i + 1]], DS[EN[i]:EN[i + 1]].astype(np.float32)))) for i in dict.fromkeys([*np.argsort(-w)[:5], *np.argsort(-c)[:2], *votes(S[1])])]
    return out
def job(n): return [dict(new=n, key=k, ours=SRC[k], mirrored=fl, corr=round(c, 3), details=d) for k, fl, c, d in cand(crop(ours(n))[..., 1]) if k != n]
# does the check work? 100 altered copies of our own photographs
def altered(k):
    r = np.random.default_rng(int.from_bytes(k.encode()[-4:], "little")); g = ours(k); a = int(SIDE * .05); x, y = r.integers(0, 2 * a, 2); h = g[y:g.shape[0] - (2 * a - y), x:g.shape[1] - (2 * a - x)]; h = cv2.resize(h, (512, 512), interpolation=cv2.INTER_AREA); h = np.clip(h * 1.15 + 8, 0, 255).astype(np.uint8); h = cv2.imdecode(cv2.imencode(".jpg", h, [1, 70])[1], 1); q = [c for c in cand(crop(h)[..., 1]) if c[0] == k]; return max([c[2] for c in q], default=0), max([c[3] for c in q], default=0)
P = list(np.random.default_rng(18).choice(KEY, min(100, len(KEY)), replace=False)); W = np.array(Parallel(NJ, backend="multiprocessing")(delayed(altered)(k) for k in P)); print(f"altered copies found: {int(((W[:, 0] > CUT) | (W[:, 1] >= INL)).sum())} of {len(P)} | by correlation {int((W[:, 0] > CUT).sum())}, by details {int((W[:, 1] >= INL).sum())} | among the candidates {int(((W[:, 0] != 0) | (W[:, 1] > 0)).sum())}", flush=True)
R = pd.DataFrame(sum(Parallel(NJ, backend="multiprocessing")(delayed(job)(n) for n in NEW), [])); R["suspect"] = (R["corr"] > CUT) | (R.details >= INL); R.to_csv(f"{OUT}/fdr26_pairs.csv", index=False); print("compared", round(time.time() - T0), "s")
A = R[(R.ours != "FDR26") & R.suspect].sort_values(["details", "corr"], ascending=False); print("suspect pairs with the five datasets:", len(A), A.ours.value_counts().to_dict(), "| photographs", A.new.nunique(), "| highest correlation outside suspects", R[(R.ours != "FDR26") & ~R.suspect]["corr"].max(), "| most details outside suspects", int(R[(R.ours != "FDR26") & ~R.suspect].details.max())); print(A.head(15).to_string(index=False))
W2 = R[(R.ours == "FDR26")]; I = W2[(W2["corr"] > CUT)]; print("inside FDR26: pairs of repeated photographs (correlation > 0.8)", len({tuple(sorted(p)) for p in zip(I.new, I.key)}), "| pairs with agreeing details", len({tuple(sorted(p)) for p in zip(W2[W2.details >= INL].new, W2[W2.details >= INL].key)}))
par = {k: k for k in NEW}
def root_(k):
    while par[k] != k: k = par[k]
    return k
for a, b in zip(I.new, I.key): par[root_(a)] = root_(b)
G = pd.Series({k: root_(k) for k in NEW}); out = []
for g, m in G.groupby(G):
    m = sorted(m.index)
    if len(m) > 1: out += [(k, "repeated, grades differ") for k in m] if len({GR[k][0] for k in m}) > 1 else [(k, "repeated, grades agree") for k in m[1:]]
print("groups of repeated photographs", int((G.value_counts() > 1).sum()), "| same patient in all pairs", bool(all(GR[a][1] == GR[b][1] for a, b in zip(I.new, I.key))), "| to exclude", pd.Series([o[1] for o in out], dtype=object).value_counts().to_dict()); pd.DataFrame(out, columns=["key", "reason"]).to_csv(f"{OUT}/fdr26_repeated.csv", index=False)
def sheet(q, fn):
    rows = []
    for _, r in q.head(24).iterrows(): a = crop(ours(r.new)); a = a[:, ::-1] if r.mirrored else a; p = np.hstack([cv2.resize(a, (300, 300)), cv2.resize(crop(ours(r.key)), (300, 300))]); cv2.putText(p, f"{r['corr']} / {r.details} {r.new} {r.ours}", (5, 15), 0, .45, (255, 255, 255), 1); rows.append(p)
    if rows: rows += [np.zeros_like(rows[0])] * (-len(rows) % 3); cv2.imwrite(f"{OUT}/{fn}.jpg", np.vstack([np.hstack(rows[i:i + 3]) for i in range(0, len(rows), 3)]))
sheet(A if len(A) else R[R.ours != "FDR26"].sort_values(["details", "corr"], ascending=False), "pairs_five_datasets"); sheet(I[I.new < I.key].sort_values("corr"), "pairs_inside"); print("OVERLAP DONE", round(time.time() - T0), "s")
