# Paper 2, Experiment 12: which IDRiD photos of this study were in RETA (the 81 photos of the IDRiD segmentation part, used to train the vessel model)? Results again without those photos. Description only.
import os, sys, glob, json, zipfile, subprocess
LOC = bool(os.environ.get("E4_LOCAL"))
if not LOC: print("pip", subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--ignore-requires-python", "retinalysis-fundusprep"], capture_output=True).returncode)
import numpy as np, pandas as pd, cv2; from PIL import Image
src = open("e11.py").read(); a = src.index("J = [(S, n, d)"); front = src[:a].replace('~(drop & (R.source == "IDRiD"))', '~(drop & R.index.isin(BAD))'); assert front != src[:a]; exec(front)
print("patients per dataset:", {S: (int((R.source == S).sum()), int(R.patient[R.source == S].nunique())) for S in ALLH})
Z = {}; [Z.update({k: f.replace(".csv", ".zip") for k in pd.read_csv(f, dtype={"key": str}).key}) for f in glob.glob(f"{IN}/**/maps_part[1-4].csv", recursive=True)]; ID = R.index[R.source == "IDRiD"]
def norm(g): g = cv2.GaussianBlur(cv2.resize(g, (192, 192), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 1); m = np.hypot(*(np.mgrid[:192, :192] - 95.5)) < 88; h = g - cv2.GaussianBlur(g, (0, 0), 8); v = h[m]; return (v - v.mean()) / (v.std() + 1e-6)
def ours(k):
    with zipfile.ZipFile(Z[k]) as z: return norm(cv2.imdecode(np.frombuffer(z.read(f"{k}_i.jpg"), np.uint8), 1)[..., 1])
if LOC: SEG = {f"s{i}": ours(k) + np.random.default_rng(i).normal(0, .1, len(ours(k))) for i, k in enumerate(ID[:20])}
else:
    from rtnls_fundusprep.mask_extraction import get_cfi_bounds
    print("download", subprocess.run("mkdir -p /tmp/idrid && curl -sSL -o /tmp/idrid.zip https://www.kaggle.com/api/v1/datasets/download/aaryapatel98/indian-diabetic-retinopathy-image-dataset && ls -l /tmp/idrid.zip && unzip -q -o /tmp/idrid.zip -d /tmp/idrid", shell=True, capture_output=True, text=True)); FS = sorted(f for f in glob.glob("/tmp/idrid/**/*.jpg", recursive=True) if "egmentation" in f and "riginal" in f); print("segmentation photos", len(FS), FS[:1]); assert len(FS) == 81
    def theirs(f): rgb = np.asarray(Image.open(f).convert("RGB")); M, b = get_cfi_bounds(rgb).crop(1024); return norm(cv2.resize(M.warp(rgb, (1024, 1024))[..., 1], (768, 768), interpolation=cv2.INTER_AREA))
    SEG = dict(zip([os.path.basename(f) for f in FS], Parallel(n_jobs=os.cpu_count())(delayed(theirs)(f) for f in FS)))
O = np.array(Parallel(n_jobs=os.cpu_count())(delayed(ours)(k) for k in ID)); T = np.array(list(SEG.values())); CC = O @ T.T / O.shape[1]; best = CC.max(1); print("best match of each of our photos, sorted:", np.round(np.sort(best)[::-1], 2).tolist()); CUT = .8; BAD = list(ID[best > CUT]); near = int(((best > .5) & (best <= CUT)).sum())
print(f"same photo (correlation above {CUT}): {len(BAD)} of {len(ID)} | grades {y[BAD].map({0: 3, 1: 4}).value_counts().to_dict()} | unclear (0.5 to {CUT}): {near} | each segmentation photo used once: {len(set(CC.argmax(1)[best > CUT])) == len(BAD)}"); pd.DataFrame(dict(key=ID, id=R.id[ID].values, best=best, seg=[list(SEG)[i] for i in CC.argmax(1)])).to_csv(f"{OUT}/idrid_match.csv", index=False)
W4 = ["none", "topology", "vessels"] + [f"shuffle{k}" for k in range(NS)]; J = [(S, n, d) for d in (False, True) for S in FOUR for n in W4] + [("EyePACS", n, d) for d in (False, True) for n in ("none", "topology", "vessels", "quality", "quality + vessels")]
P = dict(zip(J, Parallel(n_jobs=os.cpu_count())(delayed(fit)(*j) for j in J))); fast = lambda yb, s: (lambda r, n: (r[yb == 1].sum() - n * (n + 1) / 2) / (n * (len(yb) - n)))(pd.Series(s).rank().values, yb.sum())
def boot(S, drop, clean):
    h = R.index[R.source == S]; m = ~h.isin(BAD) if clean else np.ones(len(h), bool); yy = y[h].values[m]; g = pd.factorize(R.patient[h][m])[0]; o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng([4, ALLH.index(S) if S != "EyePACS" else 0]); N = [n for (a, n, d) in P if a == S and d == drop]; D = {n: np.empty(B + 1) for n in N}
    for b in range(B + 1):
        i = np.arange(len(yy)) if b == 0 else np.concatenate([o[k] for k in r.integers(len(o), size=len(o))])
        if yy[i].min() == yy[i].max(): i = np.arange(len(yy))
        for n in N: D[n][b] = fast(yy[i], P[S, n, drop][MAIN][m][i])
    sh = [n for n in N if n.startswith("shuffle")]
    if sh: D["other eyes"] = np.mean([D.pop(n) for n in sh], 0)
    return D
KK = [(S, d, c) for S in ALLH for d in (False, True) for c in ((False, True) if S == "IDRiD" else (False,))]; BT = dict(zip(KK, Parallel(n_jobs=os.cpu_count())(delayed(boot)(*k) for k in KK))); q = lambda v: f"{v[0]:+.4f} [{np.percentile(v[1:], 2.5):+.4f}, {np.percentile(v[1:], 97.5):+.4f}]"
g = lambda S, d, c: BT[S, d, c and S == "IDRiD"]; CMP = (("topology", "none"), ("vessels", "none"), ("topology", "vessels"), ("topology", "other eyes")); n1 = int((~ID.isin(BAD)).sum())
for t, d, c in (("all photos (check)", False, False), ("shared photos not used for testing", False, True), ("shared photos not used at all", True, True)):
    print(f"\n{t}"); print(f"  IDRiD, {n1 if c else len(ID)} photos: network alone {q(g('IDRiD', d, c)['none'])}"); [print(f"  IDRiD: {a} minus {b} {q(g('IDRiD', d, c)[a] - g('IDRiD', d, c)[b])}") for a, b in CMP[:2]]; [print(f"  four datasets: {a} minus {b} {q(np.mean([g(S, d, c)[a] - g(S, d, c)[b] for S in FOUR], 0))}") for a, b in CMP]; [print(f"  four datasets, level: {n} {q(np.mean([g(S, d, c)[n] for S in FOUR], 0))}") for n in ("none", "topology", "vessels", "other eyes")]
if BAD:
    h = R.index[R.source == "IDRiD"]; m = h.isin(BAD); print("\nonly the shared photos:", {n: round(float(fast(y[h].values[m], P["IDRiD", n, False][MAIN][m])), 3) for n in ("none", "topology", "vessels")})
[print(f"  EyePACS, shared photos left out of joining: {a} minus {b} {q(BT['EyePACS', True, False][a] - BT['EyePACS', True, False][b])}") for a, b in (("vessels", "none"), ("quality + vessels", "quality"), ("topology", "none"))]; print("E12 DONE")
