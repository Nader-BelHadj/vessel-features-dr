# Paper 2, Experiment 9: topology of the vessel skeleton and of the branch points, on CPU, with the B4 scores of Experiment 4. Rules in the study plan, version 10. Needs feat.py beside it.
import os, sys, glob, json, time, warnings, subprocess, zipfile
if not os.environ.get("E4_LOCAL"): print("pip gudhi", subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gudhi"], capture_output=True).returncode); os.environ["E4_LOCAL"] = "1"
import cv2, gudhi, feat
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, roc_curve
from joblib import Parallel, delayed
warnings.filterwarnings("ignore"); IN, OUT = os.environ.get("E4_IN", "/kaggle/input"), os.environ.get("E4_OUT", "/kaggle/working"); B = int(os.environ.get("BOOT", "2000")); NS = 20; GATE = .02
R = pd.read_csv(glob.glob(f"{IN}/**/e4_features.csv", recursive=True)[0], dtype={"key": str, "id": str, "patient": str}).set_index("key"); y = (R.y == 4).astype(int); HOLD = ["Messidor-2", "IDRiD", "DDR", "APTOS"]
F = {os.path.basename(f): dict(np.load(f)) for f in glob.glob(f"{IN}/**/e4b4_*.npz", recursive=True)}; print("\nRange of the B4 scores (log-odds) before any change"); [print(f"  {k[5:-4]:13s} training hospitals {z['va_s'].min():+.3g} to {z['va_s'].max():+.3g}, beyond 10: {int((abs(z['va_s']) > 10).sum())} | unseen {z['te_s'].min():+.3g} to {z['te_s'].max():+.3g}, beyond 10: {int((abs(z['te_s']) > 10).sum())}") for k, z in sorted(F.items())]
CLIP = float(os.environ.get("CLIP", "10"))                                    # correction: each network's log-odds are limited to -10..10 (probability 0.00005 to 0.99995), so that a few extreme values cannot dominate the scaling
for z in F.values(): z["va_s"], z["te_s"] = z["va_s"].clip(-CLIP, CLIP), z["te_s"].clip(-CLIP, CLIP)
HOLD = [S for S in HOLD if all(f"e4b4_{S}_{k}.npz" in F for k in range(3))]; print("images", len(R), "| networks", len(F), "| held-out hospitals complete:", HOLD, "| no disc found:", R.groupby(["source", "y"]).disc_found.apply(lambda v: int((v == 0).sum())).to_dict())
T1, T5 = [c for c in R if c.startswith("T01_")], [c for c in R if c.startswith("T05_")]; DD = [c for c in R if c.startswith("D0")]; assert (len(T1), len(T5), len(DD)) == (48, 48, 32)
X = R[T1 + T5 + DD].copy()
for c in X:
    if c.endswith(("_count", "_total")): X[c] = np.log1p(X[c])
SN = [f"{k}_{a}_{h}_{n}" for k in ("SK", "BP") for a in ("near", "rest") for h in ("H0", "H1") for n in feat.six_n]; SK, BP = SN[:24], SN[24:]; SIX = [f"D01_{a}_{n}" for a in ("near", "rest") for n in ("length", "branches", "ends")]
def cloud(P):
    """H0 and H1 of a cloud of points (alpha complex), distances in pixels of a 512-pixel retina."""
    if len(P) < 2: return [0.0] * 12
    st = gudhi.AlphaComplex(points=P).create_simplex_tree(); st.persistence(homology_coeff_field=2, min_persistence=-1); d = lambda k: 2 * np.sqrt(np.maximum(np.array(st.persistence_intervals_in_dimension(k)).reshape(-1, 2), 0)); D0 = d(0); D0 = D0[np.isfinite(D0[:, 1])]; return feat.six(D0, 512.0, 1.0) + feat.six(d(1), 512.0, 1.0)
def new(z, key, x, y, r):
    with zipfile.ZipFile(z) as Z: v = cv2.imdecode(np.frombuffer(Z.read(f"{key}_v.png"), np.uint8), 0)
    m = (v > 25.5) & feat.RET; near = ((feat.YY - y) ** 2 + (feat.XX - x) ** 2 <= (3 * r) ** 2) & feat.RET if r > 0 else np.zeros_like(feat.RET); A = [near, feat.RET & ~near]; sk = skeletonize(m.reshape(512, 2, 512, 2).max((1, 3))); f = skeletonize(m); nb = ndi.convolve(f.astype(np.uint8), feat.K8.astype(np.uint8), mode="constant"); L, n = ndi.label(f & (nb >= 3), np.ones((3, 3))); P = np.array(ndi.center_of_mass(L > 0, L, range(1, n + 1))).reshape(-1, 2) if n else np.zeros((0, 2)); a, b = [], []
    for k, q in enumerate(A):
        if k == 0 and r <= 0: a += [np.nan] * 12; b += [np.nan] * 12; continue
        h = q[::2, ::2]; g = sk & h; a += feat.ph(ndi.distance_transform_edt(~g), h, 512.0, 1.0) if g.any() else [0.0] * 12; i = P.astype(int); b += cloud(P[q[i[:, 0], i[:, 1]]] / 2)
    return a + b
T0 = time.time(); MP = pd.concat([pd.read_csv(f, dtype={"key": str}).assign(zip=f.replace(".csv", ".zip")) for f in sorted(glob.glob(f"{IN}/**/maps_part*.csv", recursive=True))]).set_index("key").loc[R.index]
N = pd.DataFrame(Parallel(n_jobs=os.cpu_count())(delayed(new)(t.zip, t.Index, t.disc_x, t.disc_y, t.disc_r) for t in MP.itertuples()), index=R.index, columns=SN); N.to_csv(f"{OUT}/e9_features.csv"); print(f"new topology numbers: {N.shape}, missing outside images without a disc: {int(N[R.disc_found > 0].isna().sum().sum())}, {(time.time() - T0) / 60:.1f} min", flush=True)
for c in SN:
    if c.endswith(("_count", "_total")): N[c] = np.log1p(N[c])
def shuffled(seed, cols):
    """Topology of another image of the same hospital."""
    r = np.random.default_rng(seed); Z = N[cols].copy()
    for s in R.source.unique(): i = np.where(R.source == s)[0]; Z.iloc[i] = N[cols].values[r.permutation(i)]
    return Z
def fit(S, b4, extra):
    """Logistic regression on the training hospitals (out-of-fold B4 scores); returns scores for the held-out hospital and a cut-off chosen on the training hospitals."""
    s, h = R.index[R.source != S], R.index[R.source == S]; A = pd.DataFrame({"none": (R.disc_found == 0).astype(float)}); 
    if b4: A["b4"] = pd.concat([pd.concat([pd.Series(F[f"e4b4_{S}_{k}.npz"]["va_s"], F[f"e4b4_{S}_{k}.npz"]["va"]) for k in range(3)]), pd.Series(np.mean([F[f"e4b4_{S}_{k}.npz"]["te_s"] for k in range(3)], 0), F[f"e4b4_{S}_0.npz"]["te"])]).reindex(R.index)
    if extra is not None: A = pd.concat([A, extra], axis=1)
    m = A.loc[s].mean(); A = A.fillna(m); d = A.loc[s].std() + 1e-9; A = ((A - m) / d).clip(-6, 6); C = LogisticRegressionCV(Cs=[.001, .003, .01, .03, .1, .3, 1], cv=list(GroupKFold(5).split(s, groups=R.patient[s])), scoring="neg_log_loss", max_iter=3000).fit(A.loc[s].values, y[s])
    b4 and extra is None and print(f"  without {S}: weight of the B4 score {C.coef_[0][1]:+.3f}", flush=True); p = C.decision_function(A.loc[s].values); f, t, c = roc_curve(y[s], p); return pd.Series(C.decision_function(A.loc[h].values) - c[np.argmax(t - f)], h)
V = {"B4": (1, None), "B4 + skeleton topology": (1, N[SK]), "B4 + branch point topology": (1, N[BP]), "B4 + six simple numbers": (1, X[SIX]), "Skeleton topology alone": (0, N[SK]), "Branch point topology alone": (0, N[BP]), "Six simple numbers alone": (0, X[SIX])}
J = [(S, n, v) for S in HOLD for n, v in V.items()] + [(S, f"shuffle{k}{t}", (1, shuffled(1000 + k, c))) for S in HOLD for k in range(NS) for t, c in (("SK", SK), ("BP", BP))]; P = {(S, n): p for (S, n, _), p in zip(J, Parallel(n_jobs=os.cpu_count())(delayed(fit)(S, *v) for S, n, v in J))}
def fast(yb, s):                                                              # AUROC by ranks, ties shared
    r = pd.Series(s).rank().values; n = yb.sum(); return (r[yb == 1].sum() - n * (n + 1) / 2) / (n * (len(yb) - n))
def boot(S):
    h = P[S, "B4"].index; yy = y[h].values; g = pd.factorize(R.patient[h])[0]; o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng([4, HOLD.index(S)]); M = {n: P[S, n][h].values for n in list(V) + [f"shuffle{k}{t}" for k in range(NS) for t in ("SK", "BP")]}; Q = {n: np.empty(B + 1) for n in M}
    for b in range(B + 1):
        i = np.arange(len(h)) if b == 0 else np.concatenate([o[k] for k in r.integers(len(o), size=len(o))]); yb = yy[i]
        if yb.min() == yb.max(): i = np.arange(len(h)); yb = yy
        for n in M: Q[n][b] = fast(yb, M[n][i])
    Q["B4 + shuffled skeleton topology"] = np.mean([Q.pop(f"shuffle{k}SK") for k in range(NS)], 0); Q["B4 + shuffled branch point topology"] = np.mean([Q.pop(f"shuffle{k}BP") for k in range(NS)], 0); return Q
BT = dict(zip(HOLD, Parallel(n_jobs=os.cpu_count())(delayed(boot)(S) for S in HOLD))); ALL = list(V)[:4] + ["B4 + shuffled skeleton topology", "B4 + shuffled branch point topology"] + list(V)[4:]
avg = lambda n, H: np.mean([BT[S][n] for S in H], 0); ci = lambda v: [round(float(v[0]), 4)] + [round(float(q), 4) for q in np.percentile(v[1:], [2.5, 97.5])]
print("\nAUROC, severe against proliferative, hospital never seen in training"); T = pd.DataFrame([[n] + [round(float(BT[S][n][0]), 3) for S in HOLD] + ci(avg(n, HOLD)) for n in ALL], columns=["version"] + HOLD + ["MEAN", "low", "high"]); print(T.round(3).to_string(index=False))
def con(a, b, H): v = avg(a, H) - avg(b, H); d = v[1:]; return dict(d=ci(v), p=float(min(1, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))), lo90=float(np.percentile(d, 5)), hi90=float(np.percentile(d, 95)))
K = {(k, b): con(f"B4 + {k} topology", b, HOLD) for k in ("skeleton", "branch point") for b in ("B4", "B4 + six simple numbers", f"B4 + shuffled {k} topology")}; o = sorted(K, key=lambda k: K[k]["p"]); run = 0
for i, k in enumerate(o): run = max(run, min(1, K[k]["p"] * (6 - i))); K[k]["holm"] = run
print("\nPlanned comparisons (Holm over six)"); [print(f"  {k:12s} topology minus {b:38s} {v['d'][0]:+.3f} [{v['d'][1]:+.3f}, {v['d'][2]:+.3f}]  Holm p = {v['holm']:.3f}  {'PASS' if v['d'][0] >= GATE and v['holm'] < .05 else 'not passed'}") for (k, b), v in K.items()]
ok = {k: bool(len(HOLD) == 4 and all(v["d"][0] >= GATE and v["holm"] < .05 for (a, _), v in K.items() if a == k)) for k in ("skeleton", "branch point")}; print("=" * 70); print("VERDICT, Experiment 9:", {k: "HELPS (to confirm on EyePACS)" if v else "DOES NOT PASS" for k, v in ok.items()}); json.dump(dict(ok=ok, table=T.to_dict("records"), main={f"{a} | {b}": v for (a, b), v in K.items()}), open(f"{OUT}/results_e9.json", "w"), indent=1); T.to_csv(f"{OUT}/auroc_e9.csv", index=False)
