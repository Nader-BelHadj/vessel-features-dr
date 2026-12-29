# Paper 2, Experiment 20: does the choice of folds inside the training datasets matter? APTOS, Messidor-2, IDRiD and DDR do not identify patients in the copies used, so the two eyes of a patient could lie in different folds. Description only, every version is printed.
# Rules written before any result: (A) as in the article: regularisation by 5 folds of photographs (EyePACS is never in the training side); (B) regularisation chosen by leaving out one whole training dataset at a time, so that no patient can be on both sides; (C) each of the seven values of the regularisation, fixed; (D) EyePACS only: B, and the fusion step is fitted on scores that networks gave to datasets absent from their training, so that no eye of a scored patient was in the training of the network.
import os
src = open("e11.py").read(); src = src[:src.index("def fit(S, n, drop)")]
for o, n in (('ignore_index=True).set_index("key")', 'ignore_index=True).drop_duplicates("key").set_index("key")'), ('Q = pd.read_csv(glob.glob(f"{IN}/**/quality.csv", recursive=True)[0], dtype={"key": str}, index_col=0)', 'Q = max((pd.read_csv(f, dtype={"key": str}, index_col=0) for f in sorted(glob.glob(f"{IN}/**/quality.csv", recursive=True))), key=len)')): assert src.count(o) == 1, o; src = src.replace(o, n)
exec(src); same = {}
for f in glob.glob(f"{IN}/**/e4b4_*.npz", recursive=True): same.setdefault(os.path.basename(f), []).append(dict(np.load(f)))
print("network files", {k: len(v) for k, v in same.items()}); assert all((v[0]["te_s"] == w["te_s"]).all() and (v[0]["va_s"] == w["va_s"]).all() for v in same.values() for w in v)
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.linear_model import LogisticRegression
CS = [.001, .003, .01, .03, .1, .3, 1]
print("photographs, groups, largest group:", {S: (int((R.source == S).sum()), int(R.patient[R.source == S].nunique()), int(R.patient[R.source == S].value_counts().max())) for S in ALLH}); print("examples of identifiers:", {S: R.id[R.source == S].head(6).tolist() for S in ALLH})
own = pd.concat([pd.Series(np.mean([F[f"e4b4_{s}_{k}.npz"]["te_s"] for k in range(3)], 0), F[f"e4b4_{s}_0.npz"]["te"].astype(str)) for s in FOUR])
for s in FOUR: assert all((F[f"e4b4_{s}_{k}.npz"]["te"] == F[f"e4b4_{s}_0.npz"]["te"]).all() for k in range(3))
def fit(S, n, how):
    s, h = R.index[R.source.isin(FOUR) & (R.source != S)], R.index[R.source == S]; f = [F[f"e4b4_{S}_{k}.npz"] for k in range(3)]; va = own if how == "D" else pd.concat([pd.Series(z["va_s"], z["va"].astype(str)) for z in f]); te = np.mean([pd.Series(z["te_s"], z["te"].astype(str)).reindex(h).values for z in f], 0)
    A = pd.DataFrame({"none": (R.disc_found == 0).astype(float), "b4": va.reindex(R.index)}); A = A if EX[n] is None else pd.concat([A, EX[n]], axis=1); A = A.loc[s.append(h)]; assert A.loc[s, "b4"].notna().all(); m = A.loc[s].mean(); A.loc[h, "b4"] = te; A = A.fillna(m); d = A.loc[s].std() + 1e-9; A = ((A - m) / d).clip(-6, 6); a, b = A.loc[s].values, A.loc[h].values
    if how in ("A", "B", "D"): cv = list(GroupKFold(5).split(s, groups=R.patient[s])) if how == "A" else list(LeaveOneGroupOut().split(s, groups=R.source[s])); C = LogisticRegressionCV(Cs=CS, cv=cv, scoring="neg_log_loss", max_iter=3000).fit(a, y[s]); return C.decision_function(b), float(C.C_[0])
    return LogisticRegression(C=float(how), max_iter=3000).fit(a, y[s]).decision_function(b), float(how)
SH = [f"shuffle{k}" for k in range(NS)]; J = [(S, n, w) for S in FOUR for n in ["none", "topology", "vessels"] + SH for w in ["A", "B"] + CS] + [("EyePACS", n, w) for n in ("none", "topology", "vessels", "quality", "quality + vessels") for w in ["A", "B", "D"] + CS]
Z = dict(zip(J, Parallel(n_jobs=os.cpu_count())(delayed(fit)(*j) for j in J))); P = {k: v[0] for k, v in Z.items()}; print("fits", len(J), flush=True)
print("chosen C:"); [print(f"  {S:11s} {n:18s}", {w: Z[S, n, w][1] for w in ("A", "B", "D") if (S, n, w) in Z}) for S in ALLH for n in ("none", "topology", "vessels", "quality", "quality + vessels") if (S, n, "A") in Z]
fast = lambda yb, s: (lambda r, n: (r[yb == 1].sum() - n * (n + 1) / 2) / (n * (len(yb) - n)))(pd.Series(s).rank().values, yb.sum())
def boot(S):
    h = R.index[R.source == S]; yy = y[h].values; g = pd.factorize(R.patient[h])[0]; o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng([4, ALLH.index(S) if S != "EyePACS" else 0]); N = [(n, w) for (a, n, w) in P if a == S]; D = {n: np.empty(B + 1) for n in N}
    for b in range(B + 1):
        i = np.arange(len(h)) if b == 0 else np.concatenate([o[k] for k in r.integers(len(o), size=len(o))])
        if yy[i].min() == yy[i].max(): i = np.arange(len(h))
        for n in N: D[n][b] = fast(yy[i], P[S, n[0], n[1]][i])
    if S != "EyePACS":
        for w in ["A", "B"] + CS: D["other eyes", w] = np.mean([D.pop((k, w)) for k in SH], 0)
    return D
BT = dict(zip(ALLH, Parallel(n_jobs=os.cpu_count())(delayed(boot)(S) for S in ALLH))); q = lambda v: f"{v[0]:+.4f} [{np.percentile(v[1:], 2.5):+.4f}, {np.percentile(v[1:], 97.5):+.4f}] p={min(1, 2 * (1 + min((v[1:] <= 0).sum(), (v[1:] >= 0).sum())) / len(v)):.4f}"
for w in ["A", "B"] + CS:
    print(f"\nFour datasets, version {w}"); M = {n: np.mean([BT[S][n, w] for S in FOUR], 0) for n in ("none", "vessels", "topology", "other eyes")}; print("  AUROC", {n: round(float(v[0]), 4) for n, v in M.items()}); [print(f"  {a} minus {b}: {q(M[a] - M[b])}") for a, b in (("vessels", "none"), ("topology", "none"), ("topology", "vessels"), ("topology", "other eyes"))]; print("  vessels minus none by dataset", {S: round(float(BT[S]["vessels", w][0] - BT[S]["none", w][0]), 4) for S in FOUR})
for w in ["A", "B", "D"] + CS:
    print(f"\nEyePACS, version {w}"); M = {n: BT["EyePACS"][n, w] for n in ("none", "vessels", "topology", "quality", "quality + vessels")}; print("  AUROC", {n: round(float(v[0]), 4) for n, v in M.items()}); [print(f"  {a} minus {b}: {q(M[a] - M[b])}") for a, b in (("vessels", "none"), ("quality + vessels", "quality"), ("topology", "none"))]
print("E20 DONE")
