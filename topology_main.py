# Paper 2, Experiment 4, step 4: does vessel topology help B4 to separate severe from proliferative disease at an unseen hospital? Rule and measures fixed in the study plan before training.
import os, glob, json, time, warnings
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
def shuffled(seed):
    """Topology of another image of the same hospital."""
    r = np.random.default_rng(seed); Z = X[T1].copy()
    for s in R.source.unique(): i = np.where(R.source == s)[0]; Z.iloc[i] = X[T1].values[r.permutation(i)]
    return Z
def fit(S, b4, extra):
    """Logistic regression on the training hospitals (out-of-fold B4 scores); returns scores for the held-out hospital and a cut-off chosen on the training hospitals."""
    s, h = R.index[R.source != S], R.index[R.source == S]; A = pd.DataFrame({"none": (R.disc_found == 0).astype(float)}); 
    if b4: A["b4"] = pd.concat([pd.concat([pd.Series(F[f"e4b4_{S}_{k}.npz"]["va_s"], F[f"e4b4_{S}_{k}.npz"]["va"]) for k in range(3)]), pd.Series(np.mean([F[f"e4b4_{S}_{k}.npz"]["te_s"] for k in range(3)], 0), F[f"e4b4_{S}_0.npz"]["te"])]).reindex(R.index)
    if extra is not None: A = pd.concat([A, extra], axis=1)
    m = A.loc[s].mean(); A = A.fillna(m); d = A.loc[s].std() + 1e-9; A = ((A - m) / d).clip(-6, 6); C = LogisticRegressionCV(Cs=[.001, .003, .01, .03, .1, .3, 1], cv=list(GroupKFold(5).split(s, groups=R.patient[s])), scoring="neg_log_loss", max_iter=3000).fit(A.loc[s].values, y[s])
    b4 and extra is None and print(f"  without {S}: weight of the B4 score {C.coef_[0][1]:+.3f}", flush=True); p = C.decision_function(A.loc[s].values); f, t, c = roc_curve(y[s], p); return pd.Series(C.decision_function(A.loc[h].values) - c[np.argmax(t - f)], h)
V = {"B4": (1, None), "B4 + topology": (1, X[T1]), "B4 + density": (1, X[DD]), "B4 + topology (cut-off 0.5)": (1, X[T5]), "B4 + density + topology": (1, X[DD + T1]), "Topology alone": (0, X[T1]), "Density alone": (0, X[DD])}
J = [(S, n, v) for S in HOLD for n, v in V.items()] + [(S, f"shuffle{k}", (1, shuffled(1000 + k))) for S in HOLD for k in range(NS)]; P = {(S, n): p for (S, n, _), p in zip(J, Parallel(n_jobs=os.cpu_count())(delayed(fit)(S, *v) for S, n, v in J))}
def fast(yb, s):                                                              # AUROC by ranks, ties shared
    r = pd.Series(s).rank().values; n = yb.sum(); return (r[yb == 1].sum() - n * (n + 1) / 2) / (n * (len(yb) - n))
def boot(S):
    h = P[S, "B4"].index; yy = y[h].values; g = pd.factorize(R.patient[h])[0]; o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng([4, HOLD.index(S)]); M = {n: P[S, n][h].values for n in list(V) + [f"shuffle{k}" for k in range(NS)]}; Q = {n: np.empty(B + 1) for n in M}
    for b in range(B + 1):
        i = np.arange(len(h)) if b == 0 else np.concatenate([o[k] for k in r.integers(len(o), size=len(o))]); yb = yy[i]
        if yb.min() == yb.max(): i = np.arange(len(h)); yb = yy
        for n in M: Q[n][b] = fast(yb, M[n][i])
    Q["B4 + shuffled topology"] = np.mean([Q.pop(f"shuffle{k}") for k in range(NS)], 0); return Q
BT = dict(zip(HOLD, Parallel(n_jobs=os.cpu_count())(delayed(boot)(S) for S in HOLD))); ALL = ["B4", "B4 + topology", "B4 + density", "B4 + shuffled topology", "B4 + topology (cut-off 0.5)", "B4 + density + topology", "Topology alone", "Density alone"]
avg = lambda n, H: np.mean([BT[S][n] for S in H], 0); ci = lambda v: [round(float(v[0]), 4)] + [round(float(q), 4) for q in np.percentile(v[1:], [2.5, 97.5])]
print("\nAUROC, severe against proliferative, hospital never seen in training"); T = pd.DataFrame([[n] + [round(float(BT[S][n][0]), 3) for S in HOLD] + ci(avg(n, HOLD)) for n in ALL], columns=["version"] + HOLD + ["MEAN", "low", "high"]); print(T.round(3).to_string(index=False))
def con(a, b, H): v = avg(a, H) - avg(b, H); d = v[1:]; return dict(d=ci(v), p=float(min(1, 2 * (1 + min((d <= 0).sum(), (d >= 0).sum())) / (len(d) + 1))), lo90=float(np.percentile(d, 5)), hi90=float(np.percentile(d, 95)))
RV = ["B4", "B4 + density", "B4 + shuffled topology"]; K = {b: con("B4 + topology", b, HOLD) for b in RV}; o = sorted(RV, key=lambda b: K[b]["p"]); run = 0
for i, b in enumerate(o): run = max(run, min(1, K[b]["p"] * (3 - i))); K[b]["holm"] = run
print("\nMain test: B4 + topology minus"); [print(f"  {b:24s} {v['d'][0]:+.3f} [{v['d'][1]:+.3f}, {v['d'][2]:+.3f}]  Holm p = {v['holm']:.3f}  {'PASS' if v['d'][0] >= GATE and v['holm'] < .05 else 'no useful effect' if v['lo90'] > -GATE and v['hi90'] < GATE else 'inconclusive'}") for b, v in K.items()]
ok = len(HOLD) == 4 and all(v["d"][0] >= GATE and v["holm"] < .05 for v in K.values()); SEC = {}
for nm, H in (("without IDRiD", [S for S in HOLD if S != "IDRiD"]), ("without the 512-pixel copies (DDR, Messidor-2)", [S for S in HOLD if S in ("APTOS", "IDRiD")])):
    if H: SEC[nm] = {b: con("B4 + topology", b, H) for b in RV}; print(f"\n{nm}:", {b: v["d"] for b, v in SEC[nm].items()})
for a, b in (("B4 + topology (cut-off 0.5)", "B4"), ("B4 + density", "B4"), ("B4 + density + topology", "B4 + density"), ("Topology alone", "Density alone")): SEC[f"{a} - {b}"] = con(a, b, HOLD); print(f"  {a} - {b}: {SEC[f'{a} - {b}']['d']}")
bal = {n: {S: round(float(np.mean([(P[S, n][y[P[S, n].index] == g] >= 0).mean() if g else (P[S, n][y[P[S, n].index] == g] < 0).mean() for g in (0, 1)])), 3) for S in HOLD} for n in V}; print("\nBalanced accuracy at the cut-off of the training hospitals:"); [print(f"  {n:28s} {v}  mean {np.mean(list(v.values())):.3f}") for n, v in bal.items()]
print("=" * 70); print("VERDICT, Experiment 4: topology", "HELPS" if ok else "DOES NOT PASS"); print("=" * 70); json.dump(dict(ok=bool(ok), table=T.to_dict("records"), main=K, secondary=SEC, balanced=bal), open(f"{OUT}/results_e4.json", "w"), indent=1); T.to_csv(f"{OUT}/auroc_e4.csv", index=False)
