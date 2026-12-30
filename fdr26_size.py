# Paper 2, FDR26, after the test, description only: result inside each image format, since the format is linked to the grade
src = open("fdr26_test_v3.py").read(); exec(src[:src.index("for S in TEST:")]); S = "FDR26"; h = R.index[R.source == S]; te = np.mean([pd.Series(c10(F[f"e4b4_{S}_{k}.npz"]["te_s"]), F[f"e4b4_{S}_{k}.npz"]["te"].astype(str)).reindex(h).values for k in range(3)], 0); yy = y[h].values; M = pd.read_csv(glob.glob(f"{IN}/**/maps_part8.csv", recursive=True)[0], dtype={"key": str}).set_index("key").loc[h]
P = {"network": lr(None, h, te), "vessels": lr(X[DD], h, te), "vessels alone": None}; A = X[DD]; O = []
for k in range(NS):
    r = np.random.default_rng([22, k]); Z = A.copy()
    for a in FOUR + [S]: i = np.where((R.source == a).values)[0]; Z.iloc[i] = A.values[r.permutation(i)]
    O.append(lr(Z, h, te))
te0 = np.zeros(len(h)); va0 = va.copy(); va = va * 0; P["vessels alone"] = lr(A, h, te0); va = va0; sz = np.array([f"{a}x{b}" for a, b in zip(M.h, M.w)]); g = pd.factorize(R.patient[h])[0]
def boot(m, f, n=2000):
    u = np.unique(g[m]); o = {k: np.where((g == k) & m)[0] for k in u}; r = np.random.default_rng(27); v = [f(np.where(m)[0])]
    for _ in range(n): v.append(f(np.concatenate([o[k] for k in r.choice(u, len(u))])))
    return ci(np.array(v))
bs = lambda p: (p - yy) ** 2
for n in ["all", "1958x1960", "1958x2576", "2910x3600"]:
    m = np.ones(len(h), bool) if n == "all" else sz == n; q = yy[m].mean(); print(f"{n}: {m.sum()} photographs, share of grade 4 {q:.3f}, Brier of a constant {q * (1 - q):.4f}")
    for a, p in P.items(): print(f"   {a:14s} Brier {bs(p)[m].mean():.4f} AUROC {auc(yy[m], p[m]):.3f} mean probability {p[m].mean():.3f}")
    d, e = bs(P["vessels"]) - bs(P["network"]), bs(P["vessels"]) - np.mean([bs(p) for p in O], 0); print("   vessels minus network, Brier", boot(m, lambda i: d[i].mean())); print("   vessels minus other eyes, Brier", boot(m, lambda i: e[i].mean())); print("   vessels minus network, AUROC", boot(m, lambda i: auc(yy[i], P["vessels"][i]) - auc(yy[i], P["network"][i])))
print("SIZE DONE")
