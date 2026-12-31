# Paper 2, Paraguay, step 2: is a photograph also in the six other datasets, or repeated inside Paraguay? Same search and limits as fdr26_overlap.py. Grades are only shown beside repeated photographs. No score is read.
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
for f in sorted(glob.glob(f"{IN}/**/maps_part[1-478].csv", recursive=True)): q = pd.read_csv(f, dtype={"key": str}); Z.update({k: f.replace(".csv", ".zip") for k in q.key}); SRC.update(dict(zip(q.key, q.source if "source" in q else ["EyePACS"] * len(q))))
KEY = sorted(Z)
def ours(k):
    with zipfile.ZipFile(Z[k]) as z: return cv2.imdecode(np.frombuffer(z.read(f"{k}_i.jpg"), np.uint8), 1)
def one(k): g = crop(ours(k))[..., 1]; S = sift(g); return norm(g), small(g), S[0], (S[1].astype(np.uint8) if S[1] is not None else np.zeros((0, 128), np.uint8))
GR = {}
for f in glob.glob(f"{IN}/**/maps_part7.csv", recursive=True): q = pd.read_csv(f, dtype={"key": str, "patient": str}); GR.update({a.key: (a.y, a.patient, a.id) for a in q.itertuples()})
NEW = sorted(GR); print("photographs", pd.Series(SRC).value_counts().to_dict(), flush=True); assert LOC or (len(KEY) == 3435 + 1211 + len(NEW) and len(NEW) == 610)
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
R = pd.DataFrame(sum(Parallel(NJ, backend="multiprocessing")(delayed(job)(n) for n in NEW), [])); R["suspect"] = (R["corr"] > CUT) | (R.details >= INL); R.to_csv(f"{OUT}/paraguay_pairs.csv", index=False); print("compared", round(time.time() - T0), "s")
A = R[(R.ours != "Paraguay") & R.suspect].sort_values(["details", "corr"], ascending=False); print("suspect pairs with the six datasets:", len(A), A.ours.value_counts().to_dict(), "| photographs", A.new.nunique(), "| highest correlation outside suspects", R[(R.ours != "Paraguay") & ~R.suspect]["corr"].max(), "| most details outside suspects", int(R[(R.ours != "Paraguay") & ~R.suspect].details.max())); print(A.head(15).to_string(index=False))
I = R[R.ours == "Paraguay"].copy(); I["a"], I["b"] = I[["new", "key"]].min(axis=1), I[["new", "key"]].max(axis=1); I = I.groupby(["a", "b"]).agg(corr=("corr", "max"), details=("details", "max"), mirrored=("mirrored", "min")).reset_index(); I["same_grade"] = [GR[a][0] == GR[b][0] for a, b in zip(I.a, I.b)]; I["id_a"], I["id_b"] = [GR[a][2] for a in I.a], [GR[b][2] for b in I.b]; S = I[(I["corr"] > CUT) | (I.details >= INL)].sort_values(["corr"], ascending=False); S.to_csv(f"{OUT}/paraguay_inside.csv", index=False)
r1, r2 = S[(S["corr"] > CUT) & (S.details >= INL)], S[(S["corr"] > CUT) & (S.details < INL)]; print("inside: pairs above both limits", len(r1), "same grade", int(r1.same_grade.sum()), "| only correlation, to be looked at", len(r2), "| only details (same eye)", len(S) - len(r1) - len(r2), "same grade", int(S[S["corr"] <= CUT].same_grade.sum())); print(S[S["corr"] > CUT].to_string())
def sheet(q, fn):
    rows = []
    for _, r in q.head(40).iterrows(): a = crop(ours(r.a)); a = a[:, ::-1] if r.mirrored else a; p = np.hstack([cv2.resize(a, (220, 220)), cv2.resize(crop(ours(r.b)), (220, 220)), np.zeros((220, 6, 3), np.uint8)]).copy(); cv2.putText(p, f"{r['corr']} / {r.details} {r.a} {r.b}", (4, 14), 0, .42, (255, 255, 255), 1); rows.append(p)
    if rows: rows += [np.zeros_like(rows[0])] * (-len(rows) % 4); cv2.imwrite(f"{OUT}/{fn}.jpg", np.vstack([np.hstack(rows[i:i + 4]) for i in range(0, len(rows), 4)]))
sheet(A.rename(columns={"new": "a", "key": "b"}).drop_duplicates(["a", "b"]), "suspects_six"); sheet(r2.sort_values(["details", "corr"], ascending=False), "only_correlation"); sheet(r1.sort_values("details"), "both_limits"); sheet(S[S["corr"] <= CUT].sort_values("details"), "only_details"); print("OVERLAP DONE", round(time.time() - T0), "s")
