# Paper 2, Experiment 21: does the test work? Asked by a mock reviewer. Post hoc, description only: no result of the article is replaced. No network is trained. Every number is printed, whatever its direction.
# Written before any result.
# Part A, usual evaluation. The four datasets are mixed and cut into random folds, as in many published studies. Network scores: out-of-fold scores of the three networks trained on all four datasets together. Fusion: 5 random folds, 5 repeats. Read: pooled AUROC and the mean of the AUROC inside each dataset. Question: would topology, vessel measurements, or topology of OTHER eyes (no information on the eye) have looked useful?
# Part B, planted signal. The 48 topology features of other eyes (no information on the eye) receive one made-up feature that differs by D standard deviations between grades 3 and 4 (D = 0, 0.2, 0.4, 0.6, 0.8, 1). Everything else is the test of the article, with its rules: Q2, at least +0.02 over each of three controls with corrected p < 0.05 (four datasets); Q1, at least +0.01 with p < 0.05 (EyePACS, without the second comparison with photo quality). 20 repeats. Read: share of repeats that pass. D = 0 gives false alarms, D > 0 gives the power.
import os
src = open("e11.py").read(); src = src[:src.index("def fit(S, n, drop)")]
for o, n in (('ignore_index=True).set_index("key")', 'ignore_index=True).drop_duplicates("key").set_index("key")'), ('Q = pd.read_csv(glob.glob(f"{IN}/**/quality.csv", recursive=True)[0], dtype={"key": str}, index_col=0)', 'Q = max((pd.read_csv(f, dtype={"key": str}, index_col=0) for f in sorted(glob.glob(f"{IN}/**/quality.csv", recursive=True))), key=len)')): assert src.count(o) == 1, o; src = src.replace(o, n)
exec(src)
from sklearn.model_selection import StratifiedGroupKFold
from scipy.stats import rankdata
CS = [.001, .003, .01, .03, .1, .3, 1]; NB = int(os.environ.get("BOOT2", "1000"))
def auc(yb, M): r = rankdata(M, axis=0); n = yb.sum(); return (r[yb == 1].sum(0) - n * (n + 1) / 2) / (n * (len(yb) - n))
ci = lambda v: f"{v[0]:+.4f} [{np.percentile(v[1:], 2.5):+.4f}, {np.percentile(v[1:], 97.5):+.4f}]"
def lr(a, t, g): return LogisticRegressionCV(Cs=CS, cv=list(GroupKFold(5).split(a, groups=g)), scoring="neg_log_loss", max_iter=3000).fit(a, t)
# Part A
f4 = R.index[R.source.isin(FOUR)]; oof = pd.concat([pd.Series(z["va_s"], z["va"].astype(str)) for z in (F[f"e4b4_EyePACS_{k}.npz"] for k in range(3))]).reindex(f4); assert oof.notna().all(); y4, g4, s4 = y[f4].values, R.patient[f4].values, R.source[f4].values
SH = [f"shuffle{k}" for k in range(NS)]; EXA = {n: EX[n] for n in ["none", "topology", "vessels"] + SH}; EXA["name of the dataset"] = pd.get_dummies(R.source).astype(float)[FOUR]
def mixed(n, rep):
    A = pd.DataFrame({"none": (R.disc_found[f4] == 0).astype(float), "b4": oof}); A = A if EXA[n] is None else pd.concat([A, EXA[n].loc[f4]], axis=1); o = np.empty(len(f4))
    for a, b in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(f4, [f"{s}{t}" for s, t in zip(s4, y4)], g4):
        m = A.iloc[a].mean(); Z = A.fillna(m); d = Z.iloc[a].std() + 1e-9; Z = ((Z - m) / d).clip(-6, 6).values; o[b] = lr(Z[a], y4[a], g4[a]).decision_function(Z[b])
    return rankdata(o) / len(o)
J = [(n, r) for n in EXA for r in range(5)]; O = Parallel(n_jobs=os.cpu_count())(delayed(mixed)(*j) for j in J); PA = {n: np.mean([o for o, j in zip(O, J) if j[0] == n], 0) for n in EXA}; N = list(EXA); M = np.column_stack([PA[n] for n in N]); r = np.random.default_rng(21); G = [[np.where(g4 == g)[0] for g in dict.fromkeys(g4[s4 == s])] for s in FOUR]; PO, WI = [], []
for b in range(B + 1):
    i = [np.concatenate(G[k]) if b == 0 else np.concatenate([G[k][j] for j in r.integers(len(G[k]), size=len(G[k]))]) for k in range(4)]; PO.append(auc(y4[np.concatenate(i)], M[np.concatenate(i)])); WI.append(np.mean([auc(y4[k], M[k]) for k in i], 0))
print("\nPart A. Four datasets mixed, random folds")
for t, V in (("pooled AUROC", np.array(PO)), ("mean of the AUROC inside each dataset", np.array(WI))):
    V = {n: V[:, k] for k, n in enumerate(N)}; V["other eyes"] = np.mean([V.pop(n) for n in SH], 0); print(" ", t, {n: round(float(v[0]), 4) for n, v in V.items()}); [print(f"    {a} minus {b}: {ci(V[a] - V[b])}") for a, b in (("vessels", "none"), ("topology", "none"), ("other eyes", "none"), ("name of the dataset", "none"), ("topology", "other eyes"), ("topology", "vessels"))]
print(flush=True)
# Part B
DS = [0, .2, .4, .6, .8, 1.0]
def planted(D, rep):
    r = np.random.default_rng([21, rep]); Z = X[T1].copy(); W = Z.copy()
    for s in ALLH:
        i = np.where((R.source == s).values)[0]; Z.iloc[i] = X[T1].values[r.permutation(i)]
    Z.iloc[:, 0] = r.normal(size=len(R)) + D * y.values
    for s in ALLH: i = np.where((R.source == s).values)[0]; W.iloc[i] = Z.values[r.permutation(i)]
    return Z, W
def held(S, E):
    s, h = R.index[R.source.isin(FOUR) & (R.source != S)], R.index[R.source == S]; f = [F[f"e4b4_{S}_{k}.npz"] for k in range(3)]; va = pd.concat([pd.Series(z["va_s"], z["va"].astype(str)) for z in f]); te = np.mean([pd.Series(z["te_s"], z["te"].astype(str)).reindex(h).values for z in f], 0)
    A = pd.DataFrame({"none": (R.disc_found == 0).astype(float), "b4": va.reindex(R.index)}); A = A if E is None else pd.concat([A, E], axis=1); A = A.loc[s.append(h)]; m = A.loc[s].mean(); A.loc[h, "b4"] = te; A = A.fillna(m); d = A.loc[s].std() + 1e-9; A = ((A - m) / d).clip(-6, 6); return lr(A.loc[s].values, y[s].values, R.patient[s].values).decision_function(A.loc[h].values)
def one(S, D, rep): Z, W = planted(D, rep); return held(S, Z), (held(S, W) if S != "EyePACS" else None)
JB = [(S, D, k) for S in ALLH for D in DS for k in range(NS)]; PB = dict(zip(JB, Parallel(n_jobs=os.cpu_count())(delayed(one)(*j) for j in JB))); print("fits of part B", len(JB), flush=True)
def bootb(S):
    h = R.index[R.source == S]; yy = y[h].values; g = pd.factorize(R.patient[h])[0]; o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng([22, ALLH.index(S)]); c = [held(S, None), held(S, X[DD])] + [PB[S, D, k][0] for D in DS for k in range(NS)] + ([PB[S, D, k][1] for D in DS for k in range(NS)] if S != "EyePACS" else []); M = np.column_stack(c)
    return np.array([auc(yy[i], M[i]) for i in [np.arange(len(h))] + [np.concatenate([o[k] for k in r.integers(len(o), size=len(o))]) for _ in range(NB)]])
V = dict(zip(ALLH, Parallel(n_jobs=os.cpu_count())(delayed(bootb)(S) for S in ALLH))); V4 = np.mean([V[S] for S in FOUR], 0); VE = V["EyePACS"]; L = len(DS) * NS; pv = lambda v: min(1, 2 * (1 + min((v[1:] <= 0).sum(), (v[1:] >= 0).sum())) / len(v))
def holm(p): o = np.argsort(p); a = np.empty(len(p)); a[o] = np.minimum(1, np.maximum.accumulate((len(p) - np.arange(len(p))) * np.array(p)[o])); return a
print("\nPart B. Planted signal; check: network alone, vessels", V4[0, :2].round(4), VE[0, :2].round(4))
for a, D in enumerate(DS):
    r4, rE, nE = [], [], []
    for k in range(NS):
        j = 2 + a * NS + k; C = [V4[:, j] - V4[:, 0], V4[:, j] - V4[:, 1], V4[:, j] - V4[:, j + L]]; p = holm([pv(c) for c in C]); e = VE[:, j] - VE[:, 0]; r4.append([c[0] for c in C] + [all(c[0] >= .02 for c in C) and (p < .05).all(), C[0][0] > 0 and pv(C[0]) < .05]); rE.append([e[0], e[0] >= .01 and pv(e) < .05, e[0] > 0 and pv(e) < .05])
    r4, rE = np.array(r4, float), np.array(rE, float); one_ = np.mean([auc(y.values, planted(D, k)[0].iloc[:, [0]].values)[0] for k in range(NS)]); print(f"  D={D}: AUROC of the planted feature alone {one_:.3f} | four datasets: gain {r4[:, 0].mean():+.4f} (over vessels {r4[:, 1].mean():+.4f}, over other eyes {r4[:, 2].mean():+.4f}), rule Q2 passed {r4[:, 3].mean():.2f}, gain over the network alone above zero {r4[:, 4].mean():.2f} | EyePACS: gain {rE[:, 0].mean():+.4f}, rule Q1 passed {rE[:, 1].mean():.2f}, above zero {rE[:, 2].mean():.2f}")
print("E21 DONE")
