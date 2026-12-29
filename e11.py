# Paper 2, Experiment 11: robustness of finished results (description only, no new claim). Asked by an outside review: (1) results without IDRiD, whose photos helped to train the vessel model; (2) spread between the trained networks; (3) intervals for each dataset.
import os, glob, json, itertools, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.model_selection import GroupKFold
from joblib import Parallel, delayed
warnings.filterwarnings("ignore"); IN, OUT = os.environ.get("E4_IN", "/kaggle/input"), os.environ.get("E4_OUT", "/kaggle/working"); B = int(os.environ.get("BOOT", "2000")); NS = int(os.environ.get("NS", "20")); FOUR = ["Messidor-2", "IDRiD", "DDR", "APTOS"]; ALLH = FOUR + ["EyePACS"]
R = pd.concat([pd.read_csv(f, dtype={"key": str, "id": str, "patient": str}) for f in sorted(glob.glob(f"{IN}/**/e4_features.csv", recursive=True))], ignore_index=True).set_index("key"); assert R.index.is_unique; y = (R.y == 4).astype(int); R["patient"] = R.source + "_" + R.patient.astype(str); print("images", R.groupby(["source", "y"]).size().to_dict())
F = {os.path.basename(f): dict(np.load(f)) for f in glob.glob(f"{IN}/**/e4b4_*.npz", recursive=True)}
for z in F.values(): z["va_s"], z["te_s"] = z["va_s"].clip(-10, 10), z["te_s"].clip(-10, 10)
Q = pd.read_csv(glob.glob(f"{IN}/**/quality.csv", recursive=True)[0], dtype={"key": str}, index_col=0); Q.index = Q.index.astype(str); Q = Q.reindex(R.index); assert Q.notna().all().all()
T1 = [c for c in R if c.startswith("T01_")]; DD = [c for c in R if c.startswith("D0")]; assert (len(T1), len(DD)) == (48, 32); X = R[T1 + DD].copy()
for c in X:
    if c.endswith(("_count", "_total")): X[c] = np.log1p(X[c])
def shuffled(seed):
    r = np.random.default_rng(seed); Z = X[T1].copy(); f = R.index[R.source.isin(FOUR)]; s4 = R.source[f].values; v = X.loc[f, T1].values
    for s in dict.fromkeys(s4): i = np.where(s4 == s)[0]; Z.loc[f[i]] = v[r.permutation(i)]
    return Z
SHF = [shuffled(1000 + k) for k in range(NS)]; EX = {"none": None, "topology": X[T1], "vessels": X[DD], "quality": Q, "quality + vessels": pd.concat([Q, X[DD]], axis=1), **{f"shuffle{k}": z for k, z in enumerate(SHF)}}
MIX = [c for c in itertools.combinations_with_replacement(range(3), 3)]; WT = np.array([6 / np.prod([[1, 1, 2, 6][c.count(k)] for k in range(3)]) for c in MIX]) / 27; ONE = [(k,) * 3 for k in range(3)]; MAIN = MIX.index((0, 1, 2))      # the 10 ways to draw three networks out of three, with their chances
def fit(S, n, drop):
    """Joining as in the finished analyses; scores of the held-out dataset for each of the 10 draws of networks. drop: IDRiD is also left out of the fit."""
    s, h = R.index[R.source.isin(FOUR) & (R.source != S) & ~(drop & (R.source == "IDRiD"))], R.index[R.source == S]; f = [F[f"e4b4_{S}_{k}.npz"] for k in range(3)]; va = pd.concat([pd.Series(z["va_s"], z["va"].astype(str)) for z in f]); te = [pd.Series(z["te_s"], z["te"].astype(str)).reindex(h).values for z in f]
    A = pd.DataFrame({"none": (R.disc_found == 0).astype(float), "b4": va.reindex(R.index)}); A = A if EX[n] is None else pd.concat([A, EX[n]], axis=1); A = A.loc[s.append(h)]; m = A.loc[s].mean(); d = None; W = []; C = None
    for c in MIX:
        Z = A.copy(); Z.loc[h, "b4"] = np.mean([te[k] for k in c], 0); Z = Z.fillna(m); d = Z.loc[s].std() + 1e-9 if d is None else d; Z = ((Z - m) / d).clip(-6, 6)
        if C is None: C = LogisticRegressionCV(Cs=[.001, .003, .01, .03, .1, .3, 1], cv=list(GroupKFold(5).split(s, groups=R.patient[s])), scoring="neg_log_loss", max_iter=3000).fit(Z.loc[s].values, y[s])
        W.append(C.decision_function(Z.loc[h].values))
    return np.array(W)
J = [(S, n, d) for d in (False, True) for S in ALLH if not (d and S == "IDRiD") for n in EX if not (n.startswith("shuffle") and S == "EyePACS") and not (n.startswith("quality") and S != "EyePACS")]; P = dict(zip(J, Parallel(n_jobs=os.cpu_count())(delayed(fit)(*j) for j in J))); print("fits", len(J), flush=True)
def fast(yb, s): r = pd.Series(s).rank().values; n = yb.sum(); return (r[yb == 1].sum() - n * (n + 1) / 2) / (n * (len(yb) - n))
def boot(S, drop):
    h = R.index[R.source == S]; yy = y[h].values; g = pd.factorize(R.patient[h])[0]; o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng([4, ALLH.index(S) if S != "EyePACS" else 0]); r2 = np.random.default_rng([11, ALLH.index(S)]); N = [n for (a, n, d) in P if a == S and d == drop]; D = {n: np.empty((B + 1, 2)) for n in N}
    for b in range(B + 1):
        i = np.arange(len(h)) if b == 0 else np.concatenate([o[k] for k in r.integers(len(o), size=len(o))]); 
        if yy[i].min() == yy[i].max(): i = np.arange(len(h))
        c = MAIN if b == 0 else r2.choice(len(MIX), p=WT)
        for n in N: D[n][b] = fast(yy[i], P[S, n, drop][MAIN][i]), fast(yy[i], P[S, n, drop][c][i])
    one = {n: [fast(yy, P[S, n, drop][MIX.index(k)]) for k in ONE] for n in N}; sh = [n for n in N if n.startswith("shuffle")]
    if sh: D["other eyes"] = np.mean([D.pop(n) for n in sh], 0); one["other eyes"] = list(np.mean([one.pop(n) for n in sh], 0))
    return D, one
K = sorted({(S, d) for S, _, d in P}); BT = dict(zip(K, Parallel(n_jobs=os.cpu_count())(delayed(boot)(*k) for k in K))); q = lambda v, j: f"{v[0, 0]:+.4f} [{np.percentile(v[1:, j], 2.5):+.4f}, {np.percentile(v[1:, j], 97.5):+.4f}]"; out = {}
def line(t, v): out[t] = [float(v[0, 0]), *map(float, np.percentile(v[1:, 0], [2.5, 97.5])), *map(float, np.percentile(v[1:, 1], [2.5, 97.5]))]; print(f"  {t:72s} patients {q(v, 0)} | patients and networks {q(v, 1)}")
NO = [S for S in FOUR if S != "IDRiD"]; dif = lambda H, a, b, d: np.mean([BT[S, d][0][a] - BT[S, d][0][b] for S in H], 0); lev = lambda H, a, d: np.mean([BT[S, d][0][a] for S in H], 0)
print("\nA. Check: same estimates as the finished analyses"); [line(f"four datasets, {n}", lev(FOUR, n, False)) for n in ("none", "topology", "vessels", "other eyes")]; [line(f"EyePACS, {n}", lev(["EyePACS"], n, False)) for n in ("none", "topology", "vessels", "quality", "quality + vessels")]
print("\nB. Each dataset: change against the network alone"); [line(f"{S}, {n}", dif([S], n, "none", False)) for S in FOUR for n in ("topology", "vessels", "other eyes")]
CMP = (("topology", "none"), ("topology", "vessels"), ("topology", "other eyes"), ("vessels", "none"))
print("\nC. Mean of the datasets"); [line(f"four datasets: {a} minus {b}", dif(FOUR, a, b, False)) for a, b in CMP]; [line(f"three datasets without IDRiD: {a} minus {b}", dif(NO, a, b, False)) for a, b in CMP]; [line(f"IDRiD left out everywhere: {a} minus {b}", dif(NO, a, b, True)) for a, b in CMP]; [line(f"without {L}: vessels minus none", dif([S for S in FOUR if S != L], "vessels", "none", False)) for L in FOUR]; [line(f"without {L}: topology minus none", dif([S for S in FOUR if S != L], "topology", "none", False)) for L in FOUR]
CE = (("vessels", "none"), ("quality + vessels", "quality"), ("topology", "none"))
print("\nD. EyePACS"); [line(f"EyePACS{', joining fitted without IDRiD' if d else ''}: {a} minus {b}", dif(["EyePACS"], a, b, d)) for d in (False, True) for a, b in CE]
print("\nE. One network at a time (three folds)"); [print(f"  {S:10s} none {np.round(BT[S, False][1]['none'], 3)} | change with topology {np.round(np.subtract(BT[S, False][1]['topology'], BT[S, False][1]['none']), 3)} | with vessels {np.round(np.subtract(BT[S, False][1]['vessels'], BT[S, False][1]['none']), 3)}") for S in ALLH]
json.dump(out, open(f"{OUT}/results_e11.json", "w"), indent=1); print("JSON", json.dumps({k: [round(x, 4) for x in v] for k, v in out.items()})); print("E11 DONE")
