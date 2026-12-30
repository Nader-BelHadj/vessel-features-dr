# Paper 2, FDR26, after the test, description only: why does the network fail on FDR26? Nothing here changes the test.
import glob, os, zipfile, warnings, numpy as np, pandas as pd, cv2
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore"); IN = "/kaggle/input"; one = lambda n: glob.glob(f"{IN}/**/{n}", recursive=True)[0]
x = one("metadata_classification_DR.xlsx"); E = pd.read_excel(x, sheet_name=None); print("sheets", {k: v.shape for k, v in E.items()})
for k, v in E.items():
    if k != "Toutes": print(k, "\n", v.head(8).to_string()[:900])
t = E["Toutes"].astype({"image_id": str}); print(t.head(5).to_string()); print(pd.crosstab(t.classe, t.grade_DR).to_string())
M = pd.read_csv(one("maps_part8.csv"), dtype={"key": str, "patient": str, "id": str}).set_index("key"); t = t.set_index("image_id"); print("grades agree with the table:", int((t.classe.loc[M.id].values == M.y.values).sum()), "of", len(M))
f = [g for g in glob.glob(f"{IN}/**/e4_features.csv", recursive=True) if "FDR26" in open(g).read(200000)][0]; R = pd.read_csv(f, dtype={"key": str}).set_index("key"); W = pd.read_csv(one("fdr26_persons.csv"), dtype=str).set_index("key").person; X = set(pd.read_csv(one("fdr26_excluded.csv"), dtype=str).key)
N = [dict(np.load(one(f"e4b4_FDR26_{k}.npz"))) for k in range(3)]; s = pd.concat([pd.Series(z["te_s"], z["te"].astype(str)) for z in N], axis=1).clip(-10, 10); s["mean"] = s.mean(axis=1); s = s.loc[M.index]; K = [k for k in M.index if k not in X]; y = (M.y[K] == 4).astype(int).values; g = W[K].values
sz = M.h[K].astype(str) + "x" + M.w[K].astype(str); print(pd.crosstab(sz, y).to_string()); print("AUROC of the four scores:", [round(roc_auc_score(y, s.loc[K].iloc[:, i]), 3) for i in range(4)], "| by size", {a: round(roc_auc_score(y[(sz == a).values], s["mean"][K][(sz == a).values]), 3) for a in sz.unique()}); print("score by grade", s["mean"][K].groupby(y).describe().round(2).to_string())
D = [c for c in R if c.startswith("D0")]; T = [c for c in R if c.startswith("T01_")]; Q = pd.DataFrame({"width": M.w[K], "radius": M.radius[K], "disc": M.disc_p[K]}); age = t.loc[M.id[K]]; Q2 = pd.DataFrame({c: pd.factorize(age[c])[0] if age[c].dtype == object else age[c].values for c in ["sexe", "age", "type_diabete"] if c in age}, index=K)
cv = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(np.zeros(len(K)), y, g))
def inside(n, A):
    for m, c in (("logistic", make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(C=.03, max_iter=3000))), ("forest", make_pipeline(SimpleImputer(), RandomForestClassifier(400, min_samples_leaf=5, n_jobs=-1, random_state=0)))): print(f"  trained inside FDR26 on {n}, {m}: AUROC {roc_auc_score(y, cross_val_predict(c, np.asarray(A, float), y, cv=cv, method='predict_proba')[:, 1]):.3f}")
inside("network scores", s.loc[K].values); inside("vessel measurements", R.loc[K, D]); inside("topology", R.loc[K, T]); inside("size and disc", Q); inside("age, sex, type of diabetes", Q2)
# simple network features of the photographs, trained inside FDR26
import torch, timm; torch.set_num_threads(4)
Z = zipfile.ZipFile(one("maps_part8.zip")); w = torch.load(one("e4b4_EyePACS_0.pt"), map_location="cpu"); m = timm.create_model("efficientnet_b4.ra2_in1k", pretrained=False, num_classes=1); m.load_state_dict({n: v.float() if v.is_floating_point() else v for n, v in w.items()}); m.eval(); mu, sd = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1); F = []
with torch.inference_mode():
    for i in range(0, len(K), 16): b = np.stack([cv2.resize(cv2.imdecode(np.frombuffer(Z.read(f"{k}_i.jpg"), np.uint8), 1), (384, 384), interpolation=cv2.INTER_AREA)[..., ::-1] for k in K[i:i + 16]]); F.append(m.forward_features((torch.from_numpy(b.copy()).permute(0, 3, 1, 2).float() / 255 - mu) / sd).mean((2, 3)).numpy())
inside("1,792 features of our network", np.concatenate(F))
im = lambda k: cv2.resize(cv2.imdecode(np.frombuffer(Z.read(f"{k}_i.jpg"), np.uint8), 1), (260, 260), interpolation=cv2.INTER_AREA); r = np.random.default_rng(5)
for v in (3, 4): k = list(r.choice([a for a in K if M.y[a] == v], 24, replace=False)); cv2.imwrite(f"/kaggle/working/grade{v}.jpg", np.vstack([np.hstack([im(a) for a in k[i:i + 6]]) for i in range(0, 24, 6)]))
print("LOOK DONE")
