# Paper 2: single test on FDR26. Rules in fdr26_protocol.md, fdr26_amendment.md and fdr26_amendment_2.md, all public before any score of FDR26 was compared with a grade. The model is the one already applied to EyePACS: three networks and one fusion step trained on APTOS 2019, Messidor-2, IDRiD and DDR. Nothing is fitted on FDR26.
import os, glob, warnings
os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold
from scipy.optimize import minimize_scalar
warnings.filterwarnings("ignore"); IN = os.environ.get("E4_IN", "/kaggle/input"); B = int(os.environ.get("BOOT", "2000")); NS = int(os.environ.get("NS", "20")); FOUR = ["Messidor-2", "IDRiD", "DDR", "APTOS"]; TEST = ["EyePACS", "FDR26"]; CS = [.001, .003, .01, .03, .1, .3, 1]
R = pd.concat([pd.read_csv(f, dtype={"key": str, "id": str, "patient": str}) for f in sorted(glob.glob(f"{IN}/**/e4_features.csv", recursive=True))], ignore_index=True).drop_duplicates("key").set_index("key"); X_ = [f for f in glob.glob(f"{IN}/**/fdr26_excluded.csv", recursive=True)]; assert len(X_) == 1; ex = set(pd.read_csv(X_[0], dtype=str).key); print("FDR26 photographs excluded by the rules on duplicates:", len(ex)); R = R[~R.index.isin(ex)]
W = pd.read_csv(glob.glob(f"{IN}/**/fdr26_persons.csv", recursive=True)[0], dtype=str).set_index("key").person; h = R.index[R.source == "FDR26"]; assert h.isin(W.index).all(); R.loc[h, "patient"] = W[h].values          # amendment 2: patient identifiers that share an eye are resampled together
y = (R.y == 4).astype(int); R["patient"] = R.source + "_" + R.patient.astype(str); print("photographs", R.groupby(["source", "y"]).size().to_dict(), "| patients of FDR26", R.patient[R.source == "FDR26"].nunique())
F = {os.path.basename(f): dict(np.load(f)) for f in glob.glob(f"{IN}/**/e4b4*.npz", recursive=True)}; c10 = lambda v: np.clip(v, -10, 10)
for k in range(3): F[f"e4b4_EyePACS_{k}.npz"] = F[f"e4b4r_EyePACS_{k}.npz"]          # amendment: scores of the saved networks, as for FDR26
T1 = [c for c in R if c.startswith("T01_")]; DD = [c for c in R if c.startswith("D0")]; assert (len(T1), len(DD)) == (48, 32); X = R[T1 + DD].copy()
for c in X:
    if c.endswith(("_count", "_total")): X[c] = np.log1p(X[c])
sg = lambda t: 1 / (1 + np.exp(-np.clip(t, -30, 30))); s = R.index[R.source.isin(FOUR)]; ys = y[s].values; pi = ys.mean(); va = pd.concat([pd.Series(c10(F[f"e4b4_EyePACS_{k}.npz"]["va_s"]), F[f"e4b4_EyePACS_{k}.npz"]["va"].astype(str)) for k in range(3)]).reindex(s).values; assert np.isfinite(va).all()
def lr(E, h, te):
    A = pd.DataFrame({"none": (R.disc_found == 0).astype(float)}); A["b4"] = 0.0; A.loc[s, "b4"] = va; A.loc[h, "b4"] = te; A = A if E is None else pd.concat([A, E], axis=1); A = A.loc[s.append(h)]; m = A.loc[s].mean(); A = A.fillna(m); d = A.loc[s].std() + 1e-9; A = ((A - m) / d).clip(-6, 6)
    return sg(LogisticRegressionCV(Cs=CS, cv=list(GroupKFold(5).split(s, groups=R.patient[s])), scoring="neg_log_loss", max_iter=3000).fit(A.loc[s].values, ys).decision_function(A.loc[h].values))
def em(p):
    a = pi
    for _ in range(1000):
        q = p * a / pi; q = q / (q + (1 - p) * (1 - a) / (1 - pi)); b = float(np.clip(q.mean(), 1e-3, 1 - 1e-3))
        if abs(b - a) < 1e-8: break
        a = b
    return q
def auc(yb, p): r = pd.Series(p).rank().values; n = yb.sum(); return (r[yb == 1].sum() - n * (n + 1) / 2) / (n * (len(yb) - n))
pv = lambda v: min(1, 2 * (1 + min((v[1:] <= 0).sum(), (v[1:] >= 0).sum())) / len(v)); ci = lambda v: f"{v[0]:+.4f} [{np.percentile(v[1:], 2.5):+.4f}, {np.percentile(v[1:], 97.5):+.4f}] p={pv(v):.4f}"
for S in TEST:
    h = R.index[R.source == S]; te = np.mean([pd.Series(c10(F[f"e4b4_{S}_{k}.npz"]["te_s"]), F[f"e4b4_{S}_{k}.npz"]["te"].astype(str)).reindex(h).values for k in range(3)], 0); assert np.isfinite(te).all(); P = {"network": lr(None, h, te), "vessels": lr(X[DD], h, te)}
    T = minimize_scalar(lambda t: np.mean(np.logaddexp(0, -np.where(ys == 1, 1, -1) * va / np.exp(t))), bounds=(-3, 3), method="bounded").x; P["temperature scaling"] = sg(te / np.exp(T))
    for k in range(NS):
        r = np.random.default_rng([22, k]); Z = X[DD].copy()
        for a in FOUR + [S]: i = np.where((R.source == a).values)[0]; Z.iloc[i] = X[DD].values[r.permutation(i)]
        P[f"o{k}"] = lr(Z, h, te)
    P["topology"] = lr(X[T1], h, te); P["isotonic regression"] = np.clip(IsotonicRegression(out_of_bounds="clip").fit(va, ys).predict(te), .01, .99); P["grade mix corrected"] = em(P["network"])
    yy = y[h].values; g = pd.factorize(R.patient[h])[0]; o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng([26, 1]); I = [np.arange(len(h))] + [np.concatenate([o[k] for k in r.integers(len(o), size=len(o))]) for _ in range(B)]; D = {}
    for n, p in P.items(): e = (p - yy) ** 2; l = -np.log(np.clip(np.where(yy == 1, p, 1 - p), 1e-6, 1)); D[n] = np.array([[e[i].mean(), l[i].mean(), auc(yy[i], p[i]), p[i].mean() - yy[i].mean()] for i in I])
    D["other eyes"] = np.mean([D.pop(f"o{k}") for k in range(NS)], 0); print(f"\n{S}: {len(h)} photographs, {len(o)} patients, {yy.sum()} of grade 4" + (" (check: network 0.8100 and 0.2315, vessels 0.8153 and 0.2095 expected)" if S == "EyePACS" else ""))
    for n, v in D.items(): print(f"  {n:22s} AUROC {v[0, 2]:.4f} Brier {v[0, 0]:.4f} log-loss {v[0, 1]:.4f} mean probability minus observed {v[0, 3]:+.3f}")
    d = {n: D["vessels"] - v for n, v in D.items()}
    for n in D:
        if n != "vessels": print(f"  vessels minus {n:22s} Brier {ci(d[n][:, 0])} | log-loss {ci(d[n][:, 1])} | AUROC {ci(d[n][:, 2])}")
    a, b, c = (d[n][:, 0] for n in ("network", "temperature scaling", "other eyes")); H1 = a[0] <= -.005 and pv(a) < .05 and b[0] < 0 and pv(b) < .05 and c[0] < 0 and pv(c) < .05; u = d["network"][:, 2]; H2 = u[0] >= .01 and pv(u) < .05
    print(f"  {'RULE' if S == 'FDR26' else 'the same rule here, for information'}: H1 (Brier) {'MET' if H1 else 'NOT MET'} | H2 (AUROC) {'MET' if H2 else 'NOT MET'}")
    if S == "EyePACS" and not os.environ.get("MADE_UP"): assert all(abs(D[n][0, 2] - u) <= .005 and abs(D[n][0, 0] - v) <= .005 for n, u, v in (("network", .8100, .2315), ("vessels", .8153, .2095))), "EyePACS results do not come back: stop before FDR26"
print("FDR26 TEST DONE")
