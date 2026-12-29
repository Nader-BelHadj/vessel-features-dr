# Paper 2, Experiment 8, part B (confirmation, run once on EyePACS): do vessel measurements help B4 separate severe from proliferative disease, and is it more than photo quality? Rules in the study plan, version 9.
import os, glob, json, time, warnings
import numpy as np, pandas as pd, cv2, zipfile
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, roc_curve
from joblib import Parallel, delayed
warnings.filterwarnings("ignore"); IN, OUT = os.environ.get("E4_IN", "/kaggle/input"), os.environ.get("E4_OUT", "/kaggle/working"); B = int(os.environ.get("BOOT", "2000")); NS = 20; GATE = .01
R = pd.concat([pd.read_csv(f, dtype={"key": str, "id": str, "patient": str}) for f in sorted(glob.glob(f"{IN}/**/e4_features.csv", recursive=True))], ignore_index=True).set_index("key"); y = (R.y == 4).astype(int); HOLD = ["EyePACS"]; assert R.index.is_unique and (R.source != "EyePACS").sum() == int(os.environ.get("NFOUR", "1854")); R["patient"] = R.source + "_" + R.patient.astype(str)
F = {os.path.basename(f): dict(np.load(f)) for f in glob.glob(f"{IN}/**/e4b4_*.npz", recursive=True)}; print("\nRange of the B4 scores (log-odds) before any change"); [print(f"  {k[5:-4]:13s} training hospitals {z['va_s'].min():+.3g} to {z['va_s'].max():+.3g}, beyond 10: {int((abs(z['va_s']) > 10).sum())} | unseen {z['te_s'].min():+.3g} to {z['te_s'].max():+.3g}, beyond 10: {int((abs(z['te_s']) > 10).sum())}") for k, z in sorted(F.items())]
CLIP = float(os.environ.get("CLIP", "10"))                                    # correction: each network's log-odds are limited to -10..10 (probability 0.00005 to 0.99995), so that a few extreme values cannot dominate the scaling
for z in F.values(): z["va_s"], z["te_s"] = z["va_s"].clip(-CLIP, CLIP), z["te_s"].clip(-CLIP, CLIP)
HOLD = [S for S in HOLD if all(f"e4b4_{S}_{k}.npz" in F for k in range(3))]; print("images", len(R), "| networks", len(F), "| held-out hospitals complete:", HOLD, "| no disc found:", R.groupby(["source", "y"]).disc_found.apply(lambda v: int((v == 0).sum())).to_dict())
T1, T5 = [c for c in R if c.startswith("T01_")], [c for c in R if c.startswith("T05_")]; DD = [c for c in R if c.startswith("D0")]; assert (len(T1), len(T5), len(DD)) == (48, 48, 32)
X = R[T1 + T5 + DD].copy()
for c in X:
    if c.endswith(("_count", "_total")): X[c] = np.log1p(X[c])
EYEQ = json.load(open(os.environ.get("EYEQ", "eyeq.json")))
QN = ["red", "green", "blue", "contrast", "sharp", "uneven", "dark", "bright"]
def quality(z, key):
    """Eight simple quality values of the 768-pixel retina crop."""
    with zipfile.ZipFile(z) as Z: im = cv2.imdecode(np.frombuffer(Z.read(f"{key}_i.jpg"), np.uint8), 1).astype(np.float32)
    h, w = im.shape[:2]; yy, xx = np.mgrid[:h, :w]; m = (yy - (h - 1) / 2) ** 2 + (xx - (w - 1) / 2) ** 2 <= (.47 * h) ** 2; b, g, r = im[..., 0], im[..., 1], im[..., 2]; f = m.astype(np.float32); lo = cv2.GaussianBlur(g * f, (0, 0), 50) / (cv2.GaussianBlur(f, (0, 0), 50) + 1e-3); e = cv2.Laplacian(cv2.GaussianBlur(g, (0, 0), 1), cv2.CV_32F)
    return [r[m].mean(), g[m].mean(), b[m].mean(), (g - lo)[m].std(), np.log(e[m].std() + 1e-3), lo[m].std() / (lo[m].mean() + 1), (r[m] < 60).mean(), (r[m] > 250).mean()]
MP = pd.concat([pd.read_csv(f, dtype={"key": str})[["key"]].assign(zip=f.replace(".csv", ".zip")) for f in sorted(glob.glob(f"{IN}/**/maps_part[1-4].csv", recursive=True))]).set_index("key").zip; assert MP.index.is_unique
QU = pd.DataFrame(Parallel(n_jobs=os.cpu_count())(delayed(quality)(MP[k], k) for k in R.index), index=R.index, columns=QN); QU.to_csv(f"{OUT}/quality.csv"); assert QU.notna().all().all(); print("quality values computed:", len(QU), flush=True)
def shuffled(seed):
    """Vessel measurements of another image of the same hospital."""
    r = np.random.default_rng(seed); Z = X[DD].copy()
    for s in R.source.unique(): i = np.where(R.source == s)[0]; Z.iloc[i] = X[DD].values[r.permutation(i)]
    return Z
def fit(S, b4, extra):
    """Logistic regression on the training hospitals (out-of-fold B4 scores); returns scores for the held-out hospital and a cut-off chosen on the training hospitals."""
    s, h = R.index[R.source != S], R.index[R.source == S]; A = pd.DataFrame({"none": (R.disc_found == 0).astype(float)}); 
    if b4: A["b4"] = pd.concat([pd.concat([pd.Series(F[f"e4b4_{S}_{k}.npz"]["va_s"], F[f"e4b4_{S}_{k}.npz"]["va"]) for k in range(3)]), pd.Series(np.mean([F[f"e4b4_{S}_{k}.npz"]["te_s"] for k in range(3)], 0), F[f"e4b4_{S}_0.npz"]["te"])]).reindex(R.index)
    if extra is not None: A = pd.concat([A, extra], axis=1)
    m = A.loc[s].mean(); A = A.fillna(m); d = A.loc[s].std() + 1e-9; A = ((A - m) / d).clip(-6, 6); C = LogisticRegressionCV(Cs=[.001, .003, .01, .03, .1, .3, 1], cv=list(GroupKFold(5).split(s, groups=R.patient[s])), scoring="neg_log_loss", max_iter=3000).fit(A.loc[s].values, y[s])
    b4 and extra is None and print(f"  without {S}: weight of the B4 score {C.coef_[0][1]:+.3f}", flush=True); p = C.decision_function(A.loc[s].values); f, t, c = roc_curve(y[s], p); return pd.Series(C.decision_function(A.loc[h].values) - c[np.argmax(t - f)], h)
V = {"B4": (1, None), "B4 + quality": (1, QU), "B4 + vessels": (1, X[DD]), "B4 + quality + vessels": (1, pd.concat([QU, X[DD]], axis=1)), "B4 + topology": (1, X[T1]), "Quality alone": (0, QU), "Vessels alone": (0, X[DD]), "Topology alone": (0, X[T1])}
J = [(S, n, v) for S in HOLD for n, v in V.items()] + [(S, f"shuffle{k}", (1, pd.concat([QU, shuffled(1000 + k)], axis=1))) for S in HOLD for k in range(NS)]; P = {(S, n): p for (S, n, _), p in zip(J, Parallel(n_jobs=os.cpu_count())(delayed(fit)(S, *v) for S, n, v in J))}
def fast(yb, s):                                                              # AUROC by ranks, ties shared
    r = pd.Series(s).rank().values; n = yb.sum(); return (r[yb == 1].sum() - n * (n + 1) / 2) / (n * (len(yb) - n))
def boot(S):
    h = P[S, "B4"].index; yy = y[h].values; g = pd.factorize(R.patient[h])[0]; o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng([4, HOLD.index(S)]); M = {n: P[S, n][h].values for n in list(V) + [f"shuffle{k}" for k in range(NS)]}; Q = {n: np.empty(B + 1) for n in M}
    for b in range(B + 1):
        i = np.arange(len(h)) if b == 0 else np.concatenate([o[k] for k in r.integers(len(o), size=len(o))]); yb = yy[i]
        if yb.min() == yb.max(): i = np.arange(len(h)); yb = yy
        for n in M: Q[n][b] = fast(yb, M[n][i])
    Q["B4 + quality + shuffled vessels"] = np.mean([Q.pop(f"shuffle{k}") for k in range(NS)], 0); return Q
BT = dict(zip(HOLD, Parallel(n_jobs=os.cpu_count())(delayed(boot)(S) for S in HOLD))); ALL = ["B4", "B4 + quality", "B4 + vessels", "B4 + quality + vessels", "B4 + quality + shuffled vessels", "B4 + topology", "Quality alone", "Vessels alone", "Topology alone"]
avg = lambda n, H: np.mean([BT[S][n] for S in H], 0); ci = lambda v: [round(float(v[0]), 4)] + [round(float(q), 4) for q in np.percentile(v[1:], [2.5, 97.5])]
print("\nAUROC, severe against proliferative, EyePACS"); T = pd.DataFrame([[n] + [round(float(BT[S][n][0]), 3) for S in HOLD] + ci(avg(n, HOLD)) for n in ALL], columns=["version"] + HOLD + ["MEAN", "low", "high"]); print(T.round(3).to_string(index=False))
def con(a, b, H): v = avg(a, H) - avg(b, H); d = v[1:]; return dict(d=ci(v), p=float(min(1, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))), lo90=float(np.percentile(d, 5)), hi90=float(np.percentile(d, 95)))
MAIN = [("B4 + vessels", "B4"), ("B4 + quality + vessels", "B4 + quality")]; K = {f"{a} minus {b}": con(a, b, HOLD) for a, b in MAIN}; o = sorted(K, key=lambda k: K[k]["p"]); run = 0
for i, k in enumerate(o): run = max(run, min(1, K[k]["p"] * (2 - i))); K[k]["holm"] = run
print("\nPLANNED COMPARISONS (gain of at least 0.01 and Holm p < 0.05, both needed)"); [print(f"  {k:42s} {v['d'][0]:+.4f} [{v['d'][1]:+.4f}, {v['d'][2]:+.4f}]  Holm p = {v['holm']:.4f}  {'PASS' if v['d'][0] >= GATE and v['holm'] < .05 else 'not passed'}") for k, v in K.items()]
ok = all(v["d"][0] >= GATE and v["holm"] < .05 for v in K.values()); C = {}
print("\nOther comparisons (description only)")
for a, b in (("B4 + quality", "B4"), ("B4 + quality + vessels", "B4"), ("B4 + quality + vessels", "B4 + quality + shuffled vessels"), ("B4 + topology", "B4"), ("B4 + vessels", "B4 + topology"), ("Vessels alone", "Quality alone")): v = con(a, b, HOLD); C[f"{a} minus {b}"] = v; print(f"  {a} minus {b}: {v['d'][0]:+.4f} [{v['d'][1]:+.4f}, {v['d'][2]:+.4f}]  p = {v['p']:.3f}")
bal = {n: round(float(np.mean([((P["EyePACS", n] >= 0).values == g)[(y[P["EyePACS", n].index] == g).values].mean() for g in (0, 1)])), 3) for n in V}; print("\nBalanced accuracy at the cut-off of the four hospitals:", bal)
Q3 = {i: int(k) for k, v in EYEQ.items() for i in v.split()}; e = R[R.source == "EyePACS"]; q = e.id.map(Q3); SUB = {"good": q == 0, "usable": q == 1, "reject": q == 2, "good or usable": q.isin([0, 1]), "no label": q.isna(), "disc found": e.disc_found > 0}; BQ = {}; print("\nBy published quality class (description only)")
for n, m in SUB.items():
    k = e.index[m]; g = pd.factorize(e.patient[k])[0]; yy = y[k].values
    if len(k) < 40 or yy.min() == yy.max(): print(f"  {n:15s} n={len(k)} too few"); continue
    z = {v: P["EyePACS", v][k].values for v in ("B4", "B4 + vessels", "B4 + quality", "B4 + quality + vessels")}; oo = [np.where(g == j)[0] for j in range(g.max() + 1)]; r = np.random.default_rng(8); D = []
    for b in range(501):
        i = np.arange(len(k)) if b == 0 else np.concatenate([oo[j] for j in r.integers(len(oo), size=len(oo))]); D.append([fast(yy[i], z[v][i]) for v in z] if 0 < yy[i].sum() < len(i) else [np.nan] * 4)
    D = np.array(D); d1, d2 = D[:, 1] - D[:, 0], D[:, 3] - D[:, 2]; BQ[n] = dict(n=len(k), g4=int(yy.sum()), b4=D[0, 0], d1=[d1[0], *np.nanpercentile(d1[1:], [2.5, 97.5])], d2=[d2[0], *np.nanpercentile(d2[1:], [2.5, 97.5])]); print(f"  {n:15s} n={len(k)} (grade 4: {int(yy.sum())})  B4 {D[0, 0]:.3f}  + vessels {d1[0]:+.3f} [{BQ[n]['d1'][1]:+.3f}, {BQ[n]['d1'][2]:+.3f}]  with quality known {d2[0]:+.3f} [{BQ[n]['d2'][1]:+.3f}, {BQ[n]['d2'][2]:+.3f}]")
print("=" * 70); print("VERDICT, Experiment 8, EyePACS: vessel measurements", "CONFIRMED" if ok else "NOT CONFIRMED"); print("=" * 70); json.dump(dict(ok=bool(ok), table=T.to_dict("records"), main=K, other=C, balanced=bal, by_quality=BQ), open(f"{OUT}/results_e8b.json", "w"), indent=1, default=float)
