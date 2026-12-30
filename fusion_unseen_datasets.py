# Paper 2, Experiment 24 (exploratory, 30 December 2026, after the test on FDR26): a fusion that learns how far to trust the network where the network has failed.
# Usual fusion: weights learned on out-of-fold scores, inside datasets that the networks know. Here: weights learned on scores of WHOLE datasets that the networks had not seen. No network is trained.
# All variants below are written before any result. FDR26 is no longer a confirmation dataset: a choice made here must be confirmed elsewhere.
src = open("fdr26_test_v3.py").read(); exec(src[:src.index("va = pd.concat([pd.Series(c10(F")].rsplit("\n", 1)[0]); sg = lambda t: 1 / (1 + np.exp(-np.clip(t, -30, 30)))
def auc(yb, p): r = pd.Series(p).rank().values; n = yb.sum(); return (r[yb == 1].sum() - n * (n + 1) / 2) / (n * (len(yb) - n))
pv = lambda v: min(1, 2 * (1 + min((v[1:] <= 0).sum(), (v[1:] >= 0).sum())) / len(v)); ci = lambda v: f"{v[0]:+.4f} [{np.percentile(v[1:], 2.5):+.4f}, {np.percentile(v[1:], 97.5):+.4f}]"
m3 = lambda S: np.mean([pd.Series(c10(F[f"e4b4_{S}_{k}.npz"]["te_s"]), F[f"e4b4_{S}_{k}.npz"]["te"].astype(str)).reindex(R.index[R.source == S]).values for k in range(3)], 0)
ALL = FOUR + ["EyePACS", "FDR26"]; H = pd.Series(np.nan, R.index)                  # score of each photograph by networks that never saw its dataset
for S in ALL: H[R.index[R.source == S]] = m3(S)
assert np.isfinite(H).all(); s4 = R.index[R.source.isin(FOUR)]; V = pd.concat([pd.Series(c10(F[f"e4b4_EyePACS_{k}.npz"]["va_s"]), F[f"e4b4_EyePACS_{k}.npz"]["va"].astype(str)) for k in range(3)]).reindex(s4)
def fit(tr, xtr, h, xh, E, w=None, folds=None):
    """Ridge logistic regression of grade 4 on network score (or none) and features E; standardised on the training rows."""
    A = pd.DataFrame({"none": (R.disc_found == 0).astype(float)}); A["b4"] = 0.0
    if xtr is not None: A.loc[tr, "b4"] = np.asarray(xtr); A.loc[h, "b4"] = np.asarray(xh)
    A = A if E is None else pd.concat([A, E], axis=1); A = A.loc[tr.append(h)]; m = A.loc[tr].mean(); A = A.fillna(m); d = A.loc[tr].std() + 1e-9; A = ((A - m) / d).clip(-6, 6); g = R.source[tr].values if folds == "dataset" else R.patient[tr].values; nf = min(5, len(np.unique(g)))
    cv = list(GroupKFold(nf).split(tr, groups=g)); w = np.ones(len(tr)) if w is None else w
    best = min(CS, key=lambda c: np.mean([np.average(-np.log(np.clip(np.where(y[tr[b]] == 1, q, 1 - q), 1e-6, 1)), weights=w[b]) for a, b in cv for q in [LogisticRegression(C=c, max_iter=3000).fit(A.loc[tr[a]].values, y[tr[a]].values, sample_weight=w[a]).predict_proba(A.loc[tr[b]].values)[:, 1]]]))
    M = LogisticRegression(C=best, max_iter=3000).fit(A.loc[tr].values, y[tr].values, sample_weight=w); return M.predict_proba(A.loc[h].values)[:, 1], best, M.coef_[0][1]
from sklearn.linear_model import LogisticRegression
def eq(tr): n = R.source[tr].map(R.source[tr].value_counts()); w = (1 / n).values; return w / w.mean()
OUTP = {}
for S in ALL:
    h = R.index[R.source == S]; yy = y[h].values; clean = S in ("EyePACS", "FDR26"); P, inf = {}, {}
    base = s4 if S in ("EyePACS", "FDR26") else R.index[R.source.isin(FOUR) & (R.source != S)]; xin = V[base] if clean else pd.concat([pd.Series(c10(F[f"e4b4_{S}_{k}.npz"]["va_s"]), F[f"e4b4_{S}_{k}.npz"]["va"].astype(str)) for k in range(3)]).reindex(base)
    pool = {"four": base}
    if S != "EyePACS": pool["five"] = base.append(R.index[R.source == "EyePACS"])
    for n, E in (("network", None), ("vessels", X[DD]), ("topology", X[T1]), ("vessels+topology", X[DD + T1])):
        P["usual, " + n], *inf["usual, " + n] = fit(base, xin, h, H[h], E)
        for q, tr in pool.items():
            P[f"unseen {q}, {n}"], *inf[f"unseen {q}, {n}"] = fit(tr, H[tr], h, H[h], E, eq(tr), "dataset")
    for q, tr in pool.items():
        P[f"no network {q}, vessels"], *inf[f"no network {q}, vessels"] = fit(tr, None, h, None, X[DD], eq(tr), "dataset"); P[f"no network {q}, vessels+topology"], *inf[f"no network {q}, vessels+topology"] = fit(tr, None, h, None, X[DD + T1], eq(tr), "dataset")
    g = pd.factorize(R.patient[h])[0]; o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng([24, ALL.index(S)]); I = [np.arange(len(h))] + [np.concatenate([o[k] for k in r.integers(len(o), size=len(o))]) for _ in range(1000)]
    q0 = yy.mean(); print(f"\n{S}: {len(h)} photographs, constant prediction {q0 * (1 - q0):.4f}" + ("" if clean else "  (not clean: networks that scored the training datasets had seen this one)"))
    D = {n: np.array([[((p[i] - yy[i]) ** 2).mean(), auc(yy[i], p[i])] for i in I]) for n, p in P.items()}; OUTP[S] = {n: v[0] for n, v in D.items()}
    for n, v in D.items(): d = v - D["usual, network"]; print(f"  {n:38s} Brier {v[0, 0]:.4f} AUROC {v[0, 1]:.4f} | minus usual network: Brier {ci(d[:, 0])} AUROC {ci(d[:, 1])} | C {inf[n][0]} weight of network {inf[n][1]:+.2f}")
print("\nmeans over six datasets"); K = set.intersection(*[set(v) for v in OUTP.values()])
for n in OUTP["EyePACS"]:
    if n in K: a = np.mean([OUTP[S][n] for S in ALL], 0); print(f"  {n:38s} Brier {a[0]:.4f} AUROC {a[1]:.4f}")
print("E24 DONE")
