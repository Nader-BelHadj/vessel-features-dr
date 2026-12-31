# Paper 2: description after the Paraguay test. NOT planned before it: nothing here can confirm anything.
src = open("paraguay_test.py").read(); exec(src)
def boot(p, yy, I): e = (p - yy) ** 2; return np.array([[e[i].mean(), 0, auc(yy[i], p[i]), p[i].mean() - yy[i].mean()] for i in I])
O = []
for k in range(NS):
    r = np.random.default_rng([25, k]); Z = X[DD].copy()
    for a in SIX + [N]: i = np.where((R.source == a).values)[0]; Z.iloc[i] = X[DD].values[r.permutation(i)]
    O.append(boot(fit(s4, V, h, H[h], Z)[0], yy, I))
O = np.mean(O, 0); U = D["usual, vessels"]
print("\nAFTER THE TEST, Paraguay, usual fusion (the method of the article)")
for n, v in (("usual network", D["usual, network"]), ("usual, vessels of other eyes", O)): print(f"  usual fusion with vessels minus {n:30s} Brier {ci(U[:, 0] - v[:, 0])} | AUROC {ci(U[:, 2] - v[:, 2])}")
print(f"  usual, other eyes Brier {O[0, 0]:.4f} AUROC {O[0, 2]:.4f}")
def em(p, pi0, it=500):
    """Share of grade 4 at the new hospital estimated from its photographs without any grade (Saerens et al. 2002)."""
    pi = pi0
    for _ in range(it): a = p * pi / pi0; b = (1 - p) * (1 - pi) / (1 - pi0); q = a / (a + b); pi = q.mean()
    return q, pi
print("AFTER THE TEST, share of grade 4 estimated without grades")
for S in ("EyePACS", "FDR26", N):
    t = R.index[R.source == S]; tr = R.index[R.source.isin([a for a in SIX if a != S])]; w = eq(tr); yt = y[t].values; g = pd.factorize(R.patient[t])[0]; o = [np.where(g == k)[0] for k in range(g.max() + 1)]; r = np.random.default_rng([27, 1]); J = [np.arange(len(t))] + [np.concatenate([o[k] for k in r.integers(len(o), size=len(o))]) for _ in range(500)]
    for n, E in (("network", None), ("vessels", X[DD])):
        p = fit(tr, H[tr], t, H[t], E, w, "dataset")[0]; q, pi = em(p, np.average(y[tr], weights=w)); a, b = boot(p, yt, J), boot(q, yt, J)
        print(f"  {S:9s} new, {n:8s} before {a[0, 0]:.4f} after {b[0, 0]:.4f} difference {ci(b[:, 0] - a[:, 0])} | share estimated {pi:.2f} true {yt.mean():.2f} constant {yt.mean() * (1 - yt.mean()):.4f}")
print("AFTER DONE")
