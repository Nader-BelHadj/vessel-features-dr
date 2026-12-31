# Paper 2, Paraguay, step 2b: excluded photographs and groups of photographs that share an eye. Rules of paraguay_protocol.md. No score is read.
import glob, zipfile, numpy as np, pandas as pd, cv2
IN = "/kaggle/input"; one = lambda n: glob.glob(f"{IN}/**/{n}", recursive=True)[0]; M = pd.concat([pd.read_csv(f, dtype={"key": str}).assign(zip=f.replace(".csv", ".zip")) for f in glob.glob(f"{IN}/**/maps_part7.csv", recursive=True)]).set_index("key").sort_index(); assert len(M) == 610 and M.index.is_unique; I = pd.read_csv(one("paraguay_inside.csv"), dtype={"a": str, "b": str})
def join(E):
    p = {k: k for k in M.index}
    def r(k):
        while p[k] != k: k = p[k]
        return k
    for a, b in E: a, b = sorted((r(a), r(b))); p[b] = a
    return pd.Series({k: r(k) for k in M.index})
g = lambda *n: [f"G{i:05d}" for i in n]; SEEN = [g(114, 115), g(305, 306), g(501, 502), g(523, 524), g(542, 543), g(543, 544)]          # same photograph field, confirmed by looking
DARK = [g(194, k) for k in (195, 196, 197, 198, 203)]                         # six very dark photographs that may show one eye: kept, but resampled together
q = I[(I["corr"] > .8) & (I.details >= 25)]; G = join([*zip(q.a, q.b), *SEEN]); ex = {}
for _, m in G.groupby(G):
    m = sorted(m.index)
    if len(m) > 1: ex.update({k: "grades differ" for k in m} if M.y[m].nunique() > 1 else {k: "grades agree" for k in m[1:]})
q = I[I.details >= 25]; H = join([*zip(q.a, q.b), *SEEN, *DARK]); D = pd.DataFrame({"key": M.index, "group": H.values, "excluded": [int(k in ex) for k in M.index], "reason": [ex.get(k, "") for k in M.index]}); D.to_csv("/kaggle/working/paraguay_groups.csv", index=False); L = D[D.excluded == 0]; n = L.group.value_counts()
print("groups of repeated photographs", int((G.value_counts() > 1).sum()), "| excluded", pd.Series(ex).value_counts().to_dict(), "| left", len(L), M.y[L.key].value_counts().to_dict(), "| groups", len(n), "largest", n.head(8).tolist(), "| groups with both grades", int((M.y[L.key].groupby(L.group.values).nunique() > 1).sum()))
im = lambda k: cv2.resize(cv2.imdecode(np.frombuffer(zipfile.ZipFile(M.zip[k]).read(f"{k}_i.jpg"), np.uint8), 1), (200, 200), interpolation=cv2.INTER_AREA); bright = lambda a: np.clip(a * min(4, 110 / (a[a > 12].mean() + 1)), 0, 255).astype(np.uint8)
def sheet(q, fn):
    R = []
    for r in q.itertuples(): a = im(r.a); a = a[:, ::-1] if r.mirrored else a; p = np.hstack([bright(a), bright(im(r.b)), np.zeros((200, 6, 3), np.uint8)]).copy(); cv2.putText(p, f"{r.corr:.2f}/{r.details} {r.a[2:]} {r.b[2:]}", (4, 14), 0, .42, (255, 255, 255), 1); R.append(p)
    R += [np.zeros_like(R[0])] * (-len(R) % 4); cv2.imwrite(f"/kaggle/working/{fn}.jpg", np.vstack([np.hstack(R[i:i + 4]) for i in range(0, len(R), 4)]))
q = I[(I["corr"] > .8) & (I.details < 25)].sort_values(["details", "corr"], ascending=False); sheet(q.iloc[:32], "low_1"); sheet(q.iloc[32:68], "low_2"); sheet(q.iloc[68:], "low_3"); k = D[D.group == n.index[0]].key[:28]; sheet(pd.DataFrame({"a": k, "b": k, "corr": 1., "details": 0, "mirrored": 0}), "largest"); print("GROUPS DONE")
