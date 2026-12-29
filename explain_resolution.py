# Paper 2, Experiment 6: what does low resolution hide? The same photos at full size and with the retina reduced to 768 and 498 pixels. Rules in the study plan, version 5. Needs feat.py and vx.py (the checked vessel model code) beside it.
import os, sys, glob, json, time, zipfile, subprocess
T0 = time.time(); IN, OUT = os.environ.get("E4_IN", "/kaggle/input"), os.environ.get("E4_OUT", "/kaggle/working"); TEST = bool(os.environ.get("E4_LOCAL")); N = int(os.environ.get("NIMG", "150")); B = int(os.environ.get("BOOT", "2000"))
if not TEST:
    for a in (["gudhi"], ["onnx"], ["onnxruntime"], ["--no-deps", "--ignore-requires-python", "retinalysis-fundusprep"]): print("pip", a[-1], subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], capture_output=True).returncode)
    os.environ["E4_LOCAL"] = "1"
import numpy as np, pandas as pd, cv2, feat
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from joblib import Parallel, delayed
SIZES = (768, 498); M = pd.concat([pd.read_csv(f, dtype={"key": str, "id": str, "patient": str}).assign(zip=f.replace(".csv", ".zip")) for f in sorted(glob.glob(f"{IN}/**/maps_part*.csv", recursive=True))], ignore_index=True)
P = pd.read_csv(glob.glob(f"{IN}/**/table_all.csv", recursive=True)[0], dtype={"key": str})[["key", "path"]]; M = M.merge(P, on="key"); M = M[M.source.isin(["APTOS", "IDRiD"]) & (M.disc_r > 0) & (M.radius >= 500)]; print("candidates", M.groupby(["source", "y"]).size().to_dict())
W = pd.concat([g.sample(min(N, len(g)), random_state=6) for _, g in M.groupby("y")]).sample(frac=1, random_state=6).reset_index(drop=True); print("chosen", W.groupby(["source", "y"]).size().to_dict(), "| files present", int(W.path.map(os.path.exists).sum()), flush=True); assert W.path.map(os.path.exists).all()
if not TEST:
    from huggingface_hub import hf_hub_download
    exec(open("vx.py").read()); VES = Vascx(hf_hub_download("Eyened/vascx", "vessels/vessels_may26.onnx")); assert VES.tta and not VES.ce
else: from test_model import VES
Z = zipfile.ZipFile(f"{OUT}/res_maps.zip", "w", zipfile.ZIP_STORED); DONE = []
for k, t in enumerate(W.itertuples()):
    if (time.time() - T0) / 3600 > 9.5: print("time limit after", k); break
    rgb = np.asarray(Image.open(t.path).convert("RGB"))
    for s in SIZES:
        f = s / (2 * t.radius); im = cv2.resize(rgb, None, fx=f, fy=f, interpolation=cv2.INTER_AREA); p = VES(im)[2]; Z.writestr(f"{t.key}_{s}.png", cv2.imencode(".png", np.round(p * 255).astype(np.uint8))[1].tobytes())
    DONE.append(k)
    if k in (0, 4) or k % 50 == 49: print(f"  {k + 1}/{len(W)}  {(time.time() - T0) / 3600:.2f} h", flush=True)
Z.close(); W = W.iloc[DONE]
def one(t):
    rd = lambda z, n: cv2.imdecode(np.frombuffer(zipfile.ZipFile(z).read(n), np.uint8), 0).astype(np.float32) / 255; V = {0: rd(t.zip, f"{t.key}_v.png"), **{s: rd(f"{OUT}/res_maps.zip", f"{t.key}_{s}.png") for s in SIZES}}
    near = ((feat.YY - t.disc_y) ** 2 + (feat.XX - t.disc_x) ** 2 <= (3 * t.disc_r) ** 2) & feat.RET; A = [near, feat.RET & ~near]; m0 = (V[0] > .1) & feat.RET; sk = skeletonize(m0); w = 2 * ndi.distance_transform_edt(m0); r = dict(key=t.key, source=t.source, y=t.y, patient=f"{t.source}_{t.patient}")
    for s, v in V.items():
        q = feat.topo(v, A, .1); r[f"near_{s}"], r[f"rest_{s}"] = q[18], q[42]; m = (v > .1) & feat.RET                # loops, growing view
        if s: d = ndi.distance_transform_edt(~m) <= 3; r[f"found_{s}"] = d[sk].mean(); r[f"thin_{s}"] = d[sk & (w <= 6)].mean(); ss = skeletonize(m); r[f"extra_{s}"] = 1 - (ndi.distance_transform_edt(~m0) <= 3)[ss].mean()
    return r
E = pd.DataFrame(Parallel(n_jobs=os.cpu_count())(delayed(one)(t) for t in W.itertuples())); E.to_csv(f"{OUT}/res_table.csv", index=False)
def auc(e, c):
    """Grade 4 against grade 3, pairs inside the same hospital only."""
    u = n = 0
    for _, g in e.groupby("source"):
        a, b = g[c].values[g.y == 4], g[c].values[g.y == 3]
        if len(a) and len(b): u += (a[:, None] > b).sum() + .5 * (a[:, None] == b).sum(); n += len(a) * len(b)
    return u / n
G = list(E.groupby("patient").indices.values()); r = np.random.default_rng(6); BI = [np.concatenate([G[k] for k in r.integers(len(G), size=len(G))]) for _ in range(B)]; ST = {}
def st(nm, f): v = f(E); b = [f(E.iloc[i]) for i in BI]; ST[nm] = [float(v), *map(float, np.nanpercentile(b, [2.5, 97.5]))]; print(f"  {nm:58s} {ST[nm][0]:.3f} [{ST[nm][1]:.3f}, {ST[nm][2]:.3f}]", flush=True)
print("\nimages", len(E)); 
for s in SIZES:
    print(f"\nRetina {s} pixels wide, compared with the full-size photo"); st(f"{s}: vessel line still found", lambda e: e[f"found_{s}"].mean()); st(f"{s}: thin vessel line still found", lambda e: e[f"thin_{s}"].mean()); st(f"{s}: vessel line not in the full-size map", lambda e: e[f"extra_{s}"].mean())
    for a in ("near", "rest"): st(f"{s}: loops, {a}, ratio to full size", lambda e: e[f"{a}_{s}"].sum() / e[f"{a}_0"].sum()); st(f"{s}: loops, {a}, rank agreement", lambda e: e[f"{a}_{s}"].corr(e[f"{a}_0"], method="spearman"))
print("\nAUROC of the loop count, grade 4 against 3")
for a in ("near", "rest"):
    for s in (0, *SIZES): st(f"{a}, {'full size' if not s else s}", lambda e: auc(e, f"{a}_{s}"))
    st(f"{a}, full size minus 498", lambda e: auc(e, f"{a}_0") - auc(e, f"{a}_498"))
json.dump(ST, open(f"{OUT}/results_e6.json", "w"), indent=1)
from skimage.io import imsave; T = []
for t in list(W.itertuples())[:6]: z = zipfile.ZipFile(f"{OUT}/res_maps.zip"); g = lambda b: cv2.resize(cv2.imdecode(np.frombuffer(b, np.uint8), 0), (420, 420), interpolation=cv2.INTER_AREA); T.append(np.hstack([g(zipfile.ZipFile(t.zip).read(f"{t.key}_v.png"))] + [g(z.read(f"{t.key}_{s}.png")) for s in SIZES]))
imsave(f"{OUT}/res_examples.png", np.vstack(T)); print("RES DONE", round((time.time() - T0) / 3600, 2), "h")
