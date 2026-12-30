# Paper 2, FDR26, step 2c: list of excluded photographs, and photographs that show the same eye under different patient identifiers. No score is read.
import glob, zipfile, numpy as np, pandas as pd, cv2
IN = "/kaggle/input"; one = lambda n: glob.glob(f"{IN}/**/{n}", recursive=True)[0]
A = pd.read_csv(one("fdr26_pairs.csv"), dtype={"new": str, "key": str}); M = pd.read_csv(one("maps_part8.csv"), dtype={"key": str, "patient": str, "id": str}).set_index("key"); I = A[A.ours == "FDR26"]
def groups(E, start=None):
    p = {k: k for k in M.index}
    def r(k):
        while p[k] != k: k = p[k]
        return k
    for a, b in E: a, b = sorted((r(a), r(b))); p[b] = a
    return pd.Series({k: r(k) for k in M.index})
# repeated photographs: correlation above 0.8, and 25 agreeing details or confirmed by eye (all 48 other pairs were looked at)
SEEN = [("F00223", "F00299"), ("F00929", "F00930")]; q = I[(I["corr"] > .8) & (I.details >= 25)]; G = groups([*zip(q.new, q.key), *SEEN]); out = []
for g, m in G.groupby(G):
    m = sorted(m.index)
    if len(m) > 1: out += [(k, "repeated, grades differ") for k in m] if M.y[m].nunique() > 1 else [(k, "repeated, grades agree") for k in m[1:]]
X = pd.DataFrame(out, columns=["key", "reason"]); X.to_csv("/kaggle/working/fdr26_excluded.csv", index=False); L = M[~M.index.isin(X.key)]
print("groups of repeated photographs", int((G.value_counts() > 1).sum()), "| excluded", X.reason.value_counts().to_dict(), "| left", len(L), L.y.value_counts().to_dict())
# persons: identifiers joined when they share an eye (25 agreeing details or more)
q = I[I.details >= 25]; first = M.reset_index().groupby("patient").key.transform("first").values; H = groups([*zip(M.index, first), *zip(q.new, q.key), *SEEN]); H.rename("person").rename_axis("key").reset_index().to_csv("/kaggle/working/fdr26_persons.csv", index=False)
n = H[L.index].value_counts(); print("identifiers", L.patient.nunique(), "| persons after joining", len(n), "| photographs per person: largest", n.head(8).tolist(), "| identifiers per person: largest", L.patient.groupby(H[L.index]).nunique().sort_values(ascending=False).head(8).tolist())
# all suspect pairs with the five datasets, to be looked at
Z = {}
for f in glob.glob(f"{IN}/**/maps_part[1-48].csv", recursive=True): Z.update({k: f.replace(".csv", ".zip") for k in pd.read_csv(f, dtype={"key": str}).key})
im = lambda k: cv2.resize(cv2.imdecode(np.frombuffer(zipfile.ZipFile(Z[k]).read(f"{k}_i.jpg"), np.uint8), 1), (180, 180), interpolation=cv2.INTER_AREA); R = []
for r in A[(A.ours != "FDR26") & A.suspect].sort_values(["details", "corr"], ascending=False).itertuples(): a = im(r.new); a = a[:, ::-1] if r.mirrored else a; p = np.hstack([a, im(r.key), np.zeros((180, 6, 3), np.uint8)]).copy(); cv2.putText(p, f"{r.corr:.2f}/{r.details}", (4, 14), 0, .45, (255, 255, 255), 1); R.append(p)
R += [np.zeros_like(R[0])] * (-len(R) % 5); cv2.imwrite("/kaggle/working/suspects_five.jpg", np.vstack([np.hstack(R[i:i + 5]) for i in range(0, len(R), 5)]))
big = n.index[0]; k = list(L.index[H[L.index] == big])[:20]; R = [im(i) for i in k] + [np.zeros((180, 180, 3), np.uint8)] * (-len(k) % 5); cv2.imwrite("/kaggle/working/largest_person.jpg", np.vstack([np.hstack(R[i:i + 5]) for i in range(0, len(R), 5)])); print("EXCLUDE DONE")
