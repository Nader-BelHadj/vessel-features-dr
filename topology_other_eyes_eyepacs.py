# Paper 2, Experiment 15 (description only, no rule changes): fills one empty cell of the main table. Topology of other eyes on EyePACS: 20 shuffles inside each dataset, EyePACS included; joining and bootstrap as in Experiment 11.
import os
src = open("e11.py").read(); exec(src[:src.index("SHF = [")])
def sh(seed):
    r = np.random.default_rng(seed); Z = X[T1].copy(); s5 = R.source.values; v = X[T1].values
    for s in dict.fromkeys(s5): i = np.where(s5 == s)[0]; Z.iloc[i] = v[r.permutation(i)]
    return Z
S = "EyePACS"; s, h = R.index[R.source.isin(FOUR)], R.index[R.source == S]; f = [F[f"e4b4_{S}_{k}.npz"] for k in range(3)]; b4 = pd.concat([pd.Series(z["va_s"], z["va"].astype(str)) for z in f]).reindex(R.index); b4.loc[h] = np.mean([pd.Series(z["te_s"], z["te"].astype(str)).reindex(h).values for z in f], 0)
def fit(E):
    A = pd.DataFrame({"none": (R.disc_found == 0).astype(float), "b4": b4}); A = A if E is None else pd.concat([A, E], axis=1); A = A.loc[s.append(h)]; m = A.loc[s].mean(); A = A.fillna(m); d = A.loc[s].std() + 1e-9; A = ((A - m) / d).clip(-6, 6)
    return LogisticRegressionCV(Cs=[.001, .003, .01, .03, .1, .3, 1], cv=list(GroupKFold(5).split(s, groups=R.patient[s])), scoring="neg_log_loss", max_iter=3000).fit(A.loc[s].values, y[s]).decision_function(A.loc[h].values)
P = Parallel(n_jobs=os.cpu_count())(delayed(fit)(E) for E in [None, X[T1], X[DD]] + [sh(1000 + k) for k in range(NS)]); yy = y[h].values; g = pd.factorize(R.patient[h])[0]; o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng([4, 0])
def fast(yb, t): q = pd.Series(t).rank().values; n = yb.sum(); return (q[yb == 1].sum() - n * (n + 1) / 2) / (n * (len(yb) - n))
M = []
for b in range(B + 1): i = np.arange(len(h)) if b == 0 else np.concatenate([o[k] for k in r.integers(len(o), size=len(o))]); M.append([fast(yy[i], p[i]) for p in P])
M = np.array(M); W = np.c_[M[:, :3], M[:, 3:].mean(1)]; ci = lambda v: f"{v[0]:.4f} [{np.percentile(v[1:], 2.5):.4f}, {np.percentile(v[1:], 97.5):.4f}]"
for k, n in enumerate(("network", "+ topology", "+ vessel measurements", "+ topology of other eyes")): print(f"  EyePACS {n:26s} {ci(W[:, k])}")
print("  topology minus other eyes", ci(W[:, 1] - W[:, 3])); print("  other eyes minus network", ci(W[:, 3] - W[:, 0])); print("  topology minus network", ci(W[:, 1] - W[:, 0])); print("E15 DONE")
