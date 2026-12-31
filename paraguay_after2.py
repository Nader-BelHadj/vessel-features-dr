# Paper 2: missing cells of the tables on Paraguay, method of the article (weights learned on the four datasets). After the test: description only.
import os; os.environ["NS"] = "1"
src = open("paraguay_test.py").read(); exec(src)
from scipy.optimize import minimize_scalar
sg = lambda x: 1 / (1 + np.exp(-x)); va = np.asarray(V, float); ys = y[s4].values
T = minimize_scalar(lambda t: np.mean(np.logaddexp(0, -np.where(ys == 1, 1, -1) * va / np.exp(t))), bounds=(-3, 3), method="bounded").x
Q = {"network": P["usual, network"], "temperature scaling": sg(H[h].values / np.exp(T)), "topology": fit(s4, V, h, H[h], X[T1])[0], "vessels alone": fit(s4, None, h, None, X[DD])[0], "vessels": P["usual, vessels"]}
def boot(p): e = (p - yy) ** 2; return np.array([[e[i].mean(), auc(yy[i], p[i]), p[i].mean() - yy[i].mean()] for i in I])
W = {n: boot(p) for n, p in Q.items()}; print("\nAFTER2 usual fusion on Paraguay")
for n, v in W.items(): print(f"  {n:20s} Brier {v[0, 0]:.4f} AUROC {v[0, 1]:.4f} mean minus observed {v[0, 2]:+.3f} | vessels minus this: Brier {ci(W['vessels'][:, 0] - v[:, 0])} | AUROC {ci(W['vessels'][:, 1] - v[:, 1])}")
print("AFTER2 DONE")
