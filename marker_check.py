# Paper 2: role of the marker "optic disc not found", which the network alone also receives. After all tests: description only.
import os; os.environ["NS"] = "1"
src = open("paraguay_test.py").read(); old = '"none": (R.disc_found == 0).astype(float)'; assert src.count(old) == 1; exec(src.replace(old, '"none": (R.disc_found == 0).astype(float) * MK["m"]').replace("P, inf = {}, {};", "MK = {'m': 1.0}; P, inf = {}, {};"))
from scipy.optimize import minimize_scalar
sg = lambda x: 1 / (1 + np.exp(-x)); va = np.asarray(V, float); ys = y[s4].values
T = minimize_scalar(lambda t: np.mean(np.logaddexp(0, -np.where(ys == 1, 1, -1) * va / np.exp(t))), bounds=(-3, 3), method="bounded").x
print("\nMARKER disc not found, share of photographs, grade 3 and grade 4"); q = (R.disc_found == 0).groupby([R.source, R.y]).mean().unstack(); q["n"] = (R.disc_found == 0).groupby(R.source).sum(); print(q.round(3).to_string())
for S in ("EyePACS", "FDR26", N):
    t = R.index[R.source == S]; tr = R.index[R.source.isin([a for a in SIX if a != S])]; w = eq(tr); yt = y[t].values; g = pd.factorize(R.patient[t])[0]; o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng([28, 1]); J = [np.arange(len(t))] + [np.concatenate([o[k] for k in r.integers(len(o), size=len(o))]) for _ in range(1000)]
    boot = lambda p: np.array([[((p - yt) ** 2)[i].mean(), auc(yt[i], p[i]), p[i].mean() - yt[i].mean()] for i in J]); W = {"temperature": boot(sg(H[t].values / np.exp(T)))}
    for m in (1.0, 0.0):
        MK["m"] = m; l = "with marker" if m else "no marker"
        for n, E in (("network", None), ("vessels", X[DD])): W[f"usual {n} {l}"] = boot(fit(s4, V, t, H[t], E)[0]); W[f"new {n} {l}"] = boot(fit(tr, H[tr], t, H[t], E, w, "dataset")[0])
    print(f"\nMARKER {S} constant {yt.mean() * (1 - yt.mean()):.4f}")
    for n, v in W.items(): print(f"  {n:28s} Brier {v[0, 0]:.4f} AUROC {v[0, 1]:.4f} bias {v[0, 2]:+.3f}")
    for a, b in (("usual vessels no marker", "usual network no marker"), ("usual vessels no marker", "temperature"), ("usual vessels with marker", "temperature"), ("new vessels no marker", "new network no marker"), ("new vessels no marker", "temperature"), ("new vessels with marker", "temperature")): d = W[a] - W[b]; print(f"  {a} minus {b}: Brier {ci(d[:, 0])} | AUROC {ci(d[:, 1])}")
print("MARKER DONE")
