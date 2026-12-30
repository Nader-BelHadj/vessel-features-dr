# Paper 2: single test on the Paraguay dataset. Rules in paraguay_protocol.md, public before the archive was opened. No network is trained, and nothing is fitted on Paraguay.
# Usual fusion: weights learned on out-of-fold scores, inside datasets that the networks know. New fusion: weights learned on scores of whole datasets that the networks had never seen (six datasets, equal weight).
src = open("fdr26_test_v3.py").read(); exec(src[:src.index("va = pd.concat([pd.Series(c10(F")].rsplit("\n", 1)[0])
from sklearn.linear_model import LogisticRegression
NS = int(os.environ.get("NS", "20")); B = int(os.environ.get("BOOT", "2000")); N = "Paraguay"; K = pd.read_csv(glob.glob(f"{IN}/**/paraguay_groups.csv", recursive=True)[0], dtype=str).set_index("key"); drop = set(K.index[K.excluded == "1"]); R = R[~R.index.isin(drop)]; X = X[X.index.isin(R.index)]; h = R.index[R.source == N]; R.loc[h, "patient"] = K.group[h].values; y = (R.y == 4).astype(int); print("Paraguay: excluded", len(drop), "| tested", len(h), y[h].value_counts().to_dict(), "| groups", R.patient[h].nunique())
def auc(yb, p): r = pd.Series(p).rank().values; n = yb.sum(); return (r[yb == 1].sum() - n * (n + 1) / 2) / (n * (len(yb) - n))
pv = lambda v: min(1, 2 * (1 + min((v[1:] <= 0).sum(), (v[1:] >= 0).sum())) / len(v)); ci = lambda v: f"{v[0]:+.4f} [{np.percentile(v[1:], 2.5):+.4f}, {np.percentile(v[1:], 97.5):+.4f}] p={pv(v):.4f}"
def m3(S):
    z = {}
    for f in glob.glob(f"{IN}/**/e4b4_{S}_*.npz", recursive=True): k = f[-5]; d = np.load(f); z.setdefault(k, {}).update(dict(zip(d["te"].astype(str), d["te_s"])))
    if S == "EyePACS": z = {str(k): dict(zip(F[f"e4b4_EyePACS_{k}.npz"]["te"].astype(str), F[f"e4b4_EyePACS_{k}.npz"]["te_s"])) for k in range(3)}
    assert len(z) == 3; return np.mean([c10(pd.Series(z[k]).reindex(R.index[R.source == S]).values) for k in sorted(z)], 0)
SIX = FOUR + ["EyePACS", "FDR26"]; H = pd.Series(np.nan, R.index)
for S in SIX + [N]: H[R.index[R.source == S]] = m3(S)
assert np.isfinite(H).all(); s4 = R.index[R.source.isin(FOUR)]; s6 = R.index[R.source.isin(SIX)]; V = pd.concat([pd.Series(c10(F[f"e4b4_EyePACS_{k}.npz"]["va_s"]), F[f"e4b4_EyePACS_{k}.npz"]["va"].astype(str)) for k in range(3)]).reindex(s4)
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

P, inf = {}, {}; yy = y[h].values
for n, E in (("network", None), ("vessels", X[DD])): P["usual, " + n], *inf["usual, " + n] = fit(s4, V, h, H[h], E); P["new, " + n], *inf["new, " + n] = fit(s6, H[s6], h, H[h], E, eq(s6), "dataset")
for k in range(NS):
    r = np.random.default_rng([25, k]); Z = X[DD].copy()
    for a in SIX + [N]: i = np.where((R.source == a).values)[0]; Z.iloc[i] = X[DD].values[r.permutation(i)]
    P[f"o{k}"] = fit(s6, H[s6], h, H[h], Z, eq(s6), "dataset")[0]
P["new, topology"], *inf["new, topology"] = fit(s6, H[s6], h, H[h], X[T1], eq(s6), "dataset"); P["vessels without network"], *inf["vessels without network"] = fit(s6, None, h, None, X[DD], eq(s6), "dataset")
g = pd.factorize(R.patient[h])[0]; o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng([26, 2]); I = [np.arange(len(h))] + [np.concatenate([o[k] for k in r.integers(len(o), size=len(o))]) for _ in range(B)]; D = {}
for n, p in P.items(): e = (p - yy) ** 2; l = -np.log(np.clip(np.where(yy == 1, p, 1 - p), 1e-6, 1)); D[n] = np.array([[e[i].mean(), l[i].mean(), auc(yy[i], p[i]), p[i].mean() - yy[i].mean()] for i in I])
D["new, vessels of other eyes"] = np.mean([D.pop(f"o{k}") for k in range(NS)], 0); D["constant prediction"] = np.array([[yy[i].mean() * (1 - yy[i].mean()), 0, .5, 0] for i in I])
for n, v in D.items(): print(f"  {n:28s} Brier {v[0, 0]:.4f} log-loss {v[0, 1]:.4f} AUROC {v[0, 2]:.4f} mean probability minus observed {v[0, 3]:+.3f}" + (f" | C {inf[n][0]} weight of network {inf[n][1]:+.2f}" if n in inf else ""))
d = {n: D["new, vessels"] - v for n, v in D.items() if n != "new, vessels"}
for n, v in d.items(): print(f"  new fusion with vessels minus {n:28s} Brier {ci(v[:, 0])} | AUROC {ci(v[:, 2])}")
ok = lambda n, m=0: d[n][0, 0] <= -m and d[n][0, 0] < 0 and pv(d[n][:, 0]) < .05
A1 = ok("usual, network", .005) and ok("constant prediction"); A2 = ok("usual, vessels"); A3 = ok("new, network") and ok("new, vessels of other eyes"); a = d["usual, network"][:, 2]; A4 = a[0] >= .01 and pv(a) < .05
print(f"  RULES, in this order: H1 less error than the usual network and than a constant prediction {'MET' if A1 else 'NOT MET'} | H2 less error than the usual fusion with vessels {'MET' if A1 and A2 else 'NOT MET'} | H3 the vessels of the eye contribute {'MET' if A1 and A2 and A3 else 'NOT MET'} | secondary, AUROC {'MET' if A4 else 'NOT MET'}"); print("PARAGUAY TEST DONE")
