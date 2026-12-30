# Exploration for a NEXT article (not paper 2), Experiment 22: do vessel measurements make the probabilities of the network more reliable on held-out datasets? Suggested by a finished table (Brier score), so exploratory: it can only give a hypothesis, to be confirmed on photographs never used. Written before any result; every number is printed.
# Versions: network alone; + vessel measurements; + vessel measurements of OTHER eyes of the same dataset (20 shuffles: keeps what they say of the dataset, loses the eye); + topology; network with a constant shift that gives every dataset the mean probability of the training data (no labels needed).
# Read on each held-out dataset: Brier score; log-loss; error of the mean probability; Brier score after recalibration on the test labels themselves (what is left is the ordering of the eyes). A real gain must be better than the network alone AND than other eyes, with intervals below zero, on the mean of the four datasets and on EyePACS.
import os
src = open("e11.py").read(); src = src[:src.index("def fit(S, n, drop)")]
for o, n in (('ignore_index=True).set_index("key")', 'ignore_index=True).drop_duplicates("key").set_index("key")'), ('Q = pd.read_csv(glob.glob(f"{IN}/**/quality.csv", recursive=True)[0], dtype={"key": str}, index_col=0)', 'Q = max((pd.read_csv(f, dtype={"key": str}, index_col=0) for f in sorted(glob.glob(f"{IN}/**/quality.csv", recursive=True))), key=len)')): assert src.count(o) == 1, o; src = src.replace(o, n)
exec(src)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneGroupOut
CS = [.001, .003, .01, .03, .1, .3, 1]; sg = lambda t: 1 / (1 + np.exp(-t))
def other(k):
    r = np.random.default_rng([22, k]); Z = X[DD].copy()
    for s in ALLH: i = np.where((R.source == s).values)[0]; Z.iloc[i] = X[DD].values[r.permutation(i)]
    return Z
EXB = {"network": None, "vessels": X[DD], "topology": X[T1], **{f"o{k}": other(k) for k in range(NS)}}
def held(S, n, cvk):
    s, h = R.index[R.source.isin(FOUR) & (R.source != S)], R.index[R.source == S]; f = [F[f"e4b4_{S}_{k}.npz"] for k in range(3)]; va = pd.concat([pd.Series(z["va_s"], z["va"].astype(str)) for z in f]); te = np.mean([pd.Series(z["te_s"], z["te"].astype(str)).reindex(h).values for z in f], 0); E = EXB[n]
    A = pd.DataFrame({"none": (R.disc_found == 0).astype(float), "b4": va.reindex(R.index)}); A = A if E is None else pd.concat([A, E], axis=1); A = A.loc[s.append(h)]; m = A.loc[s].mean(); A.loc[h, "b4"] = te; A = A.fillna(m); d = A.loc[s].std() + 1e-9; A = ((A - m) / d).clip(-6, 6); cv = list(GroupKFold(5).split(s, groups=R.patient[s])) if cvk == "photographs" else list(LeaveOneGroupOut().split(s, groups=R.source[s]))
    return LogisticRegressionCV(Cs=CS, cv=cv, scoring="neg_log_loss", max_iter=3000).fit(A.loc[s].values, y[s]).decision_function(A.loc[h].values)
J = [(S, n, c) for c in ("photographs", "datasets") for S in ALLH for n in EXB]; P = dict(zip(J, Parallel(n_jobs=os.cpu_count())(delayed(held)(*j) for j in J))); print("fits", len(J), flush=True)
def shift(t, target):
    a, b = -20., 20.
    for _ in range(60): c = (a + b) / 2; a, b = (c, b) if sg(t + c).mean() < target else (a, c)
    return t + (a + b) / 2
def recal(t, yb): return LogisticRegression(C=1e6, max_iter=1000).fit(t[:, None], yb).predict_proba(t[:, None])[:, 1]
def boot(S, c):
    h = R.index[R.source == S]; yy = y[h].values; g = pd.factorize(R.patient[h])[0]; o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng([23, ALLH.index(S)]); pi = y[R.source.isin(FOUR) & (R.source != S)].mean(); T = {n: P[S, n, c] for n in EXB}; T["network, shifted mean"] = shift(T["network"], pi); N = list(T); pr = {n: sg(T[n]) for n in N}; rc = {n: recal(T[n], yy) for n in N}; D = {}
    I = [np.arange(len(h))] + [np.concatenate([o[k] for k in r.integers(len(o), size=len(o))]) for _ in range(B)]
    for n in N:
        e = (pr[n] - yy) ** 2; l = -np.log(np.clip(np.where(yy == 1, pr[n], 1 - pr[n]), 1e-6, 1)); e2 = (rc[n] - yy) ** 2; D[n] = np.array([[e[i].mean(), l[i].mean(), abs(pr[n][i].mean() - yy[i].mean()), e2[i].mean()] for i in I])
    D["other eyes"] = np.mean([D.pop(f"o{k}") for k in range(NS)], 0); return D
K = [(S, c) for c in ("photographs", "datasets") for S in ALLH]; BT = dict(zip(K, Parallel(n_jobs=os.cpu_count())(delayed(boot)(*k) for k in K))); q = lambda v: f"{v[0]:+.4f} [{np.percentile(v[1:], 2.5):+.4f}, {np.percentile(v[1:], 97.5):+.4f}]"; ME = ["Brier", "log-loss", "error of the mean", "Brier after recalibration"]
for c in ("photographs", "datasets"):
    for t, H in [(S, [S]) for S in FOUR] + [("Mean of four", FOUR), ("EyePACS", ["EyePACS"])]:
        M = {n: np.mean([BT[S, c][n] for S in H], 0) for n in BT[H[0], c]}; print(f"\n{t}, folds by {c}")
        for k, m in enumerate(ME): print(f"  {m:26s}", {n: round(float(v[0, k]), 4) for n, v in M.items()}, "| vessels - network", q(M["vessels"][:, k] - M["network"][:, k]), "| vessels - other eyes", q(M["vessels"][:, k] - M["other eyes"][:, k]), "| other eyes - network", q(M["other eyes"][:, k] - M["network"][:, k]))
print("E22 DONE")
