# Paper 2, FDR26, step 2b: which of the pairs found inside FDR26 are real repeats? Blurred photographs taken with one camera correlate because of the edge and the notch of the frame. No score is read.
import glob, zipfile, numpy as np, pandas as pd, cv2
IN = "/kaggle/input"; P = pd.read_csv(glob.glob(f"{IN}/**/fdr26_pairs.csv", recursive=True)[0], dtype={"new": str, "key": str}); M = pd.read_csv(glob.glob(f"{IN}/**/maps_part8.csv", recursive=True)[0], dtype={"key": str, "patient": str, "id": str}).set_index("key"); Z = zipfile.ZipFile(glob.glob(f"{IN}/**/maps_part8.zip", recursive=True)[0])
P = P[P.ours == "FDR26"].copy(); P["a"], P["b"] = P[["new", "key"]].min(axis=1), P[["new", "key"]].max(axis=1); P = P.groupby(["a", "b"]).agg(corr=("corr", "max"), details=("details", "max"), mirrored=("mirrored", "min")).reset_index(); P["same_patient"] = M.patient.loc[P.a].values == M.patient.loc[P.b].values; P["same_grade"] = M.y.loc[P.a].values == M.y.loc[P.b].values
S = P[P["corr"] > .8].sort_values(["details", "corr"], ascending=False).reset_index(drop=True); print("pairs with correlation above 0.8:", len(S), "| with 25 details or more:", int((S.details >= 25).sum())); print(S.to_string()); D = P[P.details >= 25]; print("pairs with 25 details or more:", len(D), "| same patient", int(D.same_patient.sum()), "| other patient identifier, same grade", int((~D.same_patient & D.same_grade).sum()), ", other grade", int((~D.same_patient & ~D.same_grade).sum()), "| same patient, other grade", int((D.same_patient & ~D.same_grade).sum())); S.to_csv("/kaggle/working/fdr26_pairs_inside.csv", index=False)
print(D[~D.same_patient].sort_values("details", ascending=False).head(40).to_string())
im = lambda k: cv2.resize(cv2.imdecode(np.frombuffer(Z.read(f"{k}_i.jpg"), np.uint8), 1), (220, 220), interpolation=cv2.INTER_AREA)
def sheet(q, fn):
    R = []
    for i, r in q.iterrows(): a = im(r.a); a = a[:, ::-1] if r.mirrored else a; p = np.hstack([a, im(r.b), np.zeros((220, 6, 3), np.uint8)]).copy(); cv2.putText(p, f"{i}: {r['corr']:.2f} / {r.details}", (4, 14), 0, .45, (255, 255, 255), 1); R.append(p)
    R += [np.zeros_like(R[0])] * (-len(R) % 4); cv2.imwrite(f"/kaggle/working/{fn}.jpg", np.vstack([np.hstack(R[i:i + 4]) for i in range(0, len(R), 4)]))
q = S[S.details < 25]
for j in range(0, len(q), 16): sheet(q.iloc[j:j + 16], f"few_details_{j // 16}")
q = S[S.details >= 25].sort_values("details")
for j in range(0, min(len(q), 32), 16): sheet(q.iloc[j:j + 16], f"many_details_{j // 16}")
print("CHECK DONE")
