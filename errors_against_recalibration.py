# Experiment 23, development step before the test on FDR26: which usual ways to make probabilities reliable, without labels from the new dataset, compete with vessel measurements? Only the five known datasets are used. FDR26 has not been opened. Every number is printed.
# Network alone is already the mean of three networks followed by logistic (Platt) scaling on out-of-fold scores. Added here: temperature scaling and isotonic regression on the same scores; correction for a change of grade mix by expectation-maximisation on the unlabelled photographs of the new dataset (Saerens 2002), on the network and on the network with vessels; photo quality (8 features) in place of vessel measurements; vessel measurements without the network; measurements of other eyes.
import os
src = open("e11.py").read(); src = src[:src.index("def fit(S, n, drop)")]
for o, n in (('ignore_index=True).set_index("key")', 'ignore_index=True).drop_duplicates("key").set_index("key")'), ('Q = pd.read_csv(glob.glob(f"{IN}/**/quality.csv", recursive=True)[0], dtype={"key": str}, index_col=0)', 'Q = max((pd.read_csv(f, dtype={"key": str}, index_col=0) for f in sorted(glob.glob(f"{IN}/**/quality.csv", recursive=True))), key=len)')): assert src.count(o) == 1, o; src = src.replace(o, n)
exec(src)
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression
from scipy.optimize import minimize_scalar
CS = [.001, .003, .01, .03, .1, .3, 1]; sg = lambda t: 1 / (1 + np.exp(-np.clip(t, -30, 30))); print("quality rows", len(Q), "missing", int(Q.reindex(R.index).isna().any(axis=1).sum()))
def other(k):
    r = np.random.default_rng([22, k]); Z = X[DD].copy()
    for s in ALLH: i = np.where((R.source == s).values)[0]; Z.iloc[i] = X[DD].values[r.permutation(i)]
    return Z
def em(p, pi):
    """New grade mix from unlabelled photographs, then corrected probabilities."""
    a = pi
    for _ in range(1000):
        q = p * a / pi; q = q / (q + (1 - p) * (1 - a) / (1 - pi)); b = float(np.clip(q.mean(), 1e-3, 1 - 1e-3))
        if abs(b - a) < 1e-8: break
        a = b
    return q
def run(S):
    s, h = R.index[R.source.isin(FOUR) & (R.source != S)], R.index[R.source == S]; f = [F[f"e4b4_{S}_{k}.npz"] for k in range(3)]; va = pd.concat([pd.Series(z["va_s"], z["va"].astype(str)) for z in f]).reindex(s).values; te = np.mean([pd.Series(z["te_s"], z["te"].astype(str)).reindex(h).values for z in f], 0); ys = y[s].values; pi = ys.mean()
    def lr(E, net=True):
        A = pd.DataFrame({"none": (R.disc_found == 0).astype(float)}); A["b4"] = 0.0; A.loc[s, "b4"] = va; A.loc[h, "b4"] = te; A = A if net else A[["none"]]; A = A if E is None else pd.concat([A, E], axis=1); A = A.loc[s.append(h)]; m = A.loc[s].mean(); A = A.fillna(m); d = A.loc[s].std() + 1e-9; A = ((A - m) / d).clip(-6, 6)
        return sg(LogisticRegressionCV(Cs=CS, cv=list(GroupKFold(5).split(s, groups=R.patient[s])), scoring="neg_log_loss", max_iter=3000).fit(A.loc[s].values, ys).decision_function(A.loc[h].values))
    P = {"network": lr(None), "vessels": lr(X[DD]), "quality": lr(Q.reindex(R.index)), "quality + vessels": lr(pd.concat([Q.reindex(R.index), X[DD]], axis=1)), "vessels without network": lr(X[DD], False), "topology": lr(X[T1])}
    T = minimize_scalar(lambda t: np.mean(np.logaddexp(0, -np.where(ys == 1, 1, -1) * va / np.exp(t))), bounds=(-3, 3), method="bounded").x; P["temperature"] = sg(te / np.exp(T)); P["isotonic"] = np.clip(IsotonicRegression(out_of_bounds="clip").fit(va, ys).predict(te), .01, .99); P["network, grade mix corrected"] = em(P["network"], pi); P["vessels, grade mix corrected"] = em(P["vessels"], pi)
    for k in range(NS): P[f"o{k}"] = lr(other(k))
    return P
PR = dict(zip(ALLH, Parallel(n_jobs=os.cpu_count())(delayed(run)(S) for S in ALLH))); fast = lambda yb, s: (lambda r, n: (r[yb == 1].sum() - n * (n + 1) / 2) / (n * (len(yb) - n)))(pd.Series(s).rank().values, yb.sum())
def boot(S):
    h = R.index[R.source == S]; yy = y[h].values; g = pd.factorize(R.patient[h])[0]; o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng([24, ALLH.index(S)]); I = [np.arange(len(h))] + [np.concatenate([o[k] for k in r.integers(len(o), size=len(o))]) for _ in range(B)]; D = {}
    for n, p in PR[S].items(): e = (p - yy) ** 2; l = -np.log(np.clip(np.where(yy == 1, p, 1 - p), 1e-6, 1)); D[n] = np.array([[e[i].mean(), l[i].mean(), fast(yy[i], p[i]) if n[0] != "o" or not n[1:].isdigit() else 0] for i in I])
    D["other eyes"] = np.mean([D.pop(f"o{k}") for k in range(NS)], 0); return D
BT = dict(zip(ALLH, Parallel(n_jobs=os.cpu_count())(delayed(boot)(S) for S in ALLH))); q = lambda v: f"{v[0]:+.4f} [{np.percentile(v[1:], 2.5):+.4f}, {np.percentile(v[1:], 97.5):+.4f}]"
for t, H in [(S, [S]) for S in FOUR] + [("Mean of four", FOUR), ("EyePACS", ["EyePACS"])]:
    M = {n: np.mean([BT[S][n] for S in H], 0) for n in BT[H[0]]}; print(f"\n{t}")
    for n, v in M.items(): print(f"  {n:30s} Brier {v[0, 0]:.4f} log-loss {v[0, 1]:.4f} AUROC {v[0, 2]:.4f} | vessels minus this: Brier {q(M['vessels'][:, 0] - v[:, 0])} log-loss {q(M['vessels'][:, 1] - v[:, 1])}")
print("E23 DONE")
