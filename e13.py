# Paper 2, Experiment 13: checks that readers may ask for (description only, no new claim, no rule changes). A other ways of joining; B topology next to vessel measurements; C sensitivity, specificity, precision, calibration; D smallest gain the test could see; E how much of the network score the vessel numbers explain; F photos with a disc only.
import os
src = open("e11.py").read(); exec(src[:src.index("MIX = [")])
from sklearn.linear_model import RidgeCV, LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import average_precision_score
EX["topology + vessels"] = X[T1 + DD]; SH = [f"shuffle{k}" for k in range(NS)]; NSH = min(5, NS)
def data(S, n, net=True):
    s, h = R.index[R.source.isin(FOUR) & (R.source != S)], R.index[R.source == S]; f = [F[f"e4b4_{S}_{k}.npz"] for k in range(3)]; b = pd.concat([pd.Series(z["va_s"], z["va"].astype(str)) for z in f]).reindex(R.index)
    b.loc[h] = np.mean([pd.Series(z["te_s"], z["te"].astype(str)).reindex(h).values for z in f], 0); A = pd.DataFrame({"none": (R.disc_found == 0).astype(float), "b4": b}); A = A if net else A[["none"]]; A = A if EX[n] is None else pd.concat([A, EX[n]], axis=1); A = A.loc[s.append(h)]; m = A.loc[s].mean(); A = A.fillna(m); d = A.loc[s].std() + 1e-9; A = ((A - m) / d).clip(-6, 6)
    return s, h, A.loc[s].values, y[s].values, A.loc[h].values, R.patient[s].values
def logit(Xs, ys, g): return LogisticRegressionCV(Cs=[.001, .003, .01, .03, .1, .3, 1], cv=list(GroupKFold(5).split(Xs, groups=g)), scoring="neg_log_loss", max_iter=3000).fit(Xs, ys)
def fit(S, n, how):
    s, h, Xs, ys, Xh, g = data(S, n); tr = None
    if how == "logistic": C = logit(Xs, ys, g); t = C.decision_function(Xh); L = LogisticRegression(C=C.C_[0], max_iter=3000); tr = cross_val_predict(L, Xs, ys, cv=list(GroupKFold(5).split(Xs, groups=g)), method="decision_function")
    elif how == "forest": t = np.mean([RandomForestClassifier(500, min_samples_leaf=10, max_features="sqrt", random_state=k, n_jobs=1).fit(Xs, ys).predict_proba(Xh)[:, 1] for k in range(2)], 0)
    elif how == "boosting": t = np.mean([HistGradientBoostingClassifier(learning_rate=.05, max_iter=150, max_leaf_nodes=8, min_samples_leaf=20, l2_regularization=1., max_features=.3, random_state=k).fit(Xs, ys).decision_function(Xh) for k in range(5)], 0)
    else:                                                                                              # averaging: one model for the network score, one for the numbers, mean of the two log-odds
        a = logit(*data(S, "none")[2:4], g).decision_function(data(S, "none")[4]); t = a
        if EX[n] is not None: u = data(S, n, net=False); t = (a + logit(u[2], u[3], g).decision_function(u[4])) / 2
    return t, tr
HOW = ("logistic", "forest", "boosting", "averaging"); J = [(S, n, w) for S in ALLH for w in HOW for n in ["none", "topology", "vessels"] + ([] if S == "EyePACS" else SH if w == "logistic" else SH[:NSH])] + [(S, n, "logistic") for S in ALLH for n in ("topology + vessels",)]
P = dict(zip(J, Parallel(n_jobs=os.cpu_count())(delayed(fit)(*j) for j in J))); print("fits", len(J), flush=True)
def fast(yb, s): r = pd.Series(s).rank().values; n = yb.sum(); return (r[yb == 1].sum() - n * (n + 1) / 2) / (n * (len(yb) - n))
CUT = {}
for S in ALLH:
    for n in ("none", "topology", "vessels"): tr = P[S, n, "logistic"][1]; ys = data(S, n)[3]; CUT[S, n] = np.quantile(tr[ys == 1], .10)                            # cut-off that keeps 90 % of grade 4 in the training datasets
def boot(S):
    h = R.index[R.source == S]; yy = y[h].values; disc = R.disc_found[h].values == 1; g = pd.factorize(R.patient[h])[0]; o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng([4, ALLH.index(S) if S != "EyePACS" else 0]); D = {}
    for b in range(B + 1):
        i = np.arange(len(h)) if b == 0 else np.concatenate([o[k] for k in r.integers(len(o), size=len(o))])
        if yy[i].min() == yy[i].max(): i = np.arange(len(h))
        for (a, n, w), (t, _) in P.items():
            if a != S: continue
            D.setdefault((n, w), []).append(fast(yy[i], t[i]))
            if w == "logistic" and n in ("none", "topology", "vessels"):
                q = 1 / (1 + np.exp(-t[i])); c = t[i] >= CUT[S, n]; k = i[disc[i]]
                for m, v in (("sens", c[yy[i] == 1].mean()), ("spec", 1 - c[yy[i] == 0].mean()), ("ap", average_precision_score(yy[i], t[i])), ("brier", ((q - yy[i]) ** 2).mean()), ("disc", fast(yy[k], t[k]))): D.setdefault((n, m), []).append(v)
    D = {k: np.array(v) for k, v in D.items()}
    for w in HOW:
        z = [k for k in D if k[1] == w and k[0].startswith("shuffle")]
        if z: D["other eyes", w] = np.mean([D.pop(k) for k in z], 0)
    return D
BT = dict(zip(ALLH, Parallel(n_jobs=os.cpu_count())(delayed(boot)(S) for S in ALLH))); q = lambda v: f"{v[0]:+.4f} [{np.percentile(v[1:], 2.5):+.4f}, {np.percentile(v[1:], 97.5):+.4f}]"; M = lambda H, k: np.mean([BT[S][k] for S in H], 0); GR = (("four datasets", FOUR), ("three without IDRiD", [S for S in FOUR if S != "IDRiD"]), ("EyePACS", ["EyePACS"]))
print("\nA. Other ways of joining")
for t, H in GR:
    for w in HOW: print(f"  {t}, {w:9s}: network {q(M(H, ('none', w)))} | topology minus network {q(M(H, ('topology', w)) - M(H, ('none', w)))} | vessels minus network {q(M(H, ('vessels', w)) - M(H, ('none', w)))}" + ("" if H == ["EyePACS"] else f" | topology minus other eyes {q(M(H, ('topology', w)) - M(H, ('other eyes', w)))}"))
print("\nB. Topology next to vessel measurements"); L = "logistic"
for t, H in GR: print(f"  {t}: network + both {q(M(H, ('topology + vessels', L)))} | both minus vessels {q(M(H, ('topology + vessels', L)) - M(H, ('vessels', L)))} | both minus network {q(M(H, ('topology + vessels', L)) - M(H, ('none', L)))}")
print("\nC. Cut-off that keeps 90 % of grade 4 in the training datasets")
for S in ALLH:
    for n in ("none", "topology", "vessels"): print(f"  {S:10s} {n:8s} " + " | ".join(f"{m} {q(BT[S][n, m])}" for m in ("sens", "spec", "ap", "brier")))
for t, H in GR:
    for n in ("topology", "vessels"): print(f"  {t}: {n} minus network " + " | ".join(f"{m} {q(M(H, (n, m)) - M(H, ('none', m)))}" for m in ("sens", "spec", "ap", "brier")))
for S in ALLH:
    for n in ("none", "vessels"):
        t = P[S, n, L][0]; yy = y[R.index[R.source == S]].values; a = LogisticRegression(C=1e6).fit(t[:, None], yy); print(f"  calibration {S:10s} {n:8s} slope {a.coef_[0, 0]:.2f} | mean predicted {np.mean(1 / (1 + np.exp(-t))):.3f}, observed {yy.mean():.3f}")
print("\nD. Smallest true gain seen in 80 % of studies of this size (2.8 standard errors, no correction)")
for t, H in GR: print(f"  {t}: topology {2.8 * np.std((M(H, ('topology', L)) - M(H, ('none', L)))[1:]):.4f} | vessels {2.8 * np.std((M(H, ('vessels', L)) - M(H, ('none', L)))[1:]):.4f}")
print("\nE. Share of the spread of the network score explained by the numbers (5 folds inside each dataset)")
for S in ALLH:
    s, h, _, _, Xh, _ = data(S, "none"); t = Xh[:, 1]; Z = X.loc[h].fillna(X.loc[h].mean()); o = []
    for c in (DD, T1): W = Z[c].values; W = ((W - W.mean(0)) / (W.std(0) + 1e-9)).clip(-6, 6); p = cross_val_predict(RidgeCV(np.logspace(0, 4, 9)), W, t, cv=KFold(5, shuffle=True, random_state=0)); o.append(1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum())
    print(f"  {S:10s} vessel measurements {o[0]:.3f} | topology {o[1]:.3f}")
print("\nF. Photos in which a disc was found")
for t, H in GR: print(f"  {t}: network {q(M(H, ('none', 'disc')))} | topology minus network {q(M(H, ('topology', 'disc')) - M(H, ('none', 'disc')))} | vessels minus network {q(M(H, ('vessels', 'disc')) - M(H, ('none', 'disc')))}")
print("E13 DONE")
