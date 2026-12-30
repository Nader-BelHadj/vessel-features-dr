# Paper 2, FDR26, step 1: crops, vessel and disc maps, network scores. Same steps and settings as for EyePACS (01b, 01c, train_eyepacs.py). Nothing is fitted, and no score is compared with a grade here. Grades are read only to select the photographs of grades 3 and 4 and are copied to the table.
import os, sys, glob, time, zipfile, subprocess
T0 = time.time(); IN, OUT = os.environ.get("E4_IN", "/kaggle/input"), os.environ.get("E4_OUT", "/kaggle/working"); LIM = int(os.environ.get("LIM", "0"))
for a in (["onnx"], ["onnxruntime-gpu"], ["openpyxl"], ["--no-deps", "--ignore-requires-python", "retinalysis-fundusprep"]): print("pip", a[-1], subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], capture_output=True).returncode)
import torch, numpy as np, pandas as pd, cv2, timm, onnxruntime as ort
if hasattr(ort, "preload_dlls"): ort.preload_dlls()
print("onnxruntime", ort.__version__, ort.get_available_providers(), "GPUs", torch.cuda.device_count(), flush=True)
from PIL import Image
from scipy import ndimage as ndi
from huggingface_hub import hf_hub_download
cv2.setNumThreads(1); SZ = 1024
def disc_of(p):
    """Centre, radius and mean probability of the largest region of the optic disc map; zeros if nothing plausible is found."""
    l, n = ndi.label(p > .5)
    if not n: return [0.0, 0.0, 0.0, 0.0]
    a = np.bincount(l.ravel())[1:]; k = a.argmax() + 1; r = float(np.sqrt(a.max() / np.pi)); y, x = ndi.center_of_mass(l == k); return [float(x), float(y), r, float(p[l == k].mean())] if 25 <= r <= 170 else [0.0, 0.0, 0.0, 0.0]
exec(open("vx.py").read()); VES, DIS = Vascx(hf_hub_download("Eyened/vascx", "vessels/vessels_may26.onnx")), Vascx(hf_hub_download("Eyened/vascx", "disc/disc_may26.onnx")); assert VES.tta and not VES.ce; DIS.tta = False; print("running on", VES.s.get_providers(), flush=True)
MU, SD = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1).cuda(), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1).cuda(); NET = []
for k in range(3):
    f = glob.glob(f"{IN}/**/e4b4_EyePACS_{k}.pt", recursive=True); assert len(f) == 1, f; w = torch.load(f[0], map_location="cpu"); m = timm.create_model("efficientnet_b4.ra2_in1k", pretrained=False, num_classes=1, drop_rate=.3); m.load_state_dict({n: v.float() if v.is_floating_point() else v for n, v in w.items()}); NET.append(m.cuda().eval())
def score(B):
    """Scores of the three networks for a list of 768-pixel JPEG crops, mean of four flips."""
    x = np.stack([cv2.imdecode(np.frombuffer(b, np.uint8), 1)[..., ::-1] for b in B]); assert x.shape[1:3] == (768, 768)
    with torch.inference_mode(): x = (torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).cuda().float() / 255 - MU) / SD; return np.stack([(sum(m(v).float()[:, 0] for v in (x, x.flip(3), x.flip(2), x.flip(2, 3))) / 4).cpu().numpy() for m in NET])
png = lambda a: cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, 6])[1].tobytes()
def maps(path):
    rgb = np.asarray(Image.open(path).convert("RGB")); b = get_cfi_bounds(rgb); _, im, p = VES(rgb); _, _, q = DIS(rgb); return rgb.shape, float(b.radius), disc_of(q), p, cv2.imencode(".jpg", cv2.resize(im[..., ::-1], (768, 768), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
# check on EyePACS: the saved maps, discs and scores must come back
Z = glob.glob(f"{IN}/**/maps_part*.zip", recursive=True); D = glob.glob(f"{IN}/**/resized_train/resized_train", recursive=True)[0]; done = 0; dv, dm, ds, dd, FRESH = [], [], [], [], []
SC = [dict(np.load(glob.glob(f"{IN}/**/e4b4_EyePACS_{k}.npz", recursive=True)[0])) for k in range(3)]; SC = [dict(zip(z["te"].astype(str), z["te_s"])) for z in SC]
for zf in Z:
    t = pd.read_csv(zf.replace(".zip", ".csv"), dtype={"key": str, "id": str})
    if t.source.iloc[0] != "EyePACS" or done or "part9" in zf: continue
    for a in t.head(8).itertuples():
        s, r, d, p, j = maps(f"{D}/{a.id}.jpeg"); old = cv2.imdecode(np.frombuffer(zipfile.ZipFile(zf).read(f"{a.key}_v.png"), np.uint8), 0) / 255.; dv.append(np.abs(old - p).max()); dm.append(abs((p > .1).mean() - a.area_01)); dd.append(np.abs(np.array(d[:3]) - [a.disc_x, a.disc_y, a.disc_r]).max()); FRESH.append((a.key, score([j])[:, 0])); ds.append(np.abs(FRESH[-1][1] - [z[a.key] for z in SC]).max()); done += 1
print(f"check on {done} EyePACS photographs: largest difference of vessel probability {max(dv):.4f}, of vessel area {max(dm):.5f}, of disc position or radius {max(dd):.3f} px, of network score {max(ds):.4f}", flush=True); assert done == 8 and np.median(dv) < .05 and max(dm) < .002 and max(dd) < 2, "the earlier maps do not come back"
# The weights were saved in half precision, so the saved networks do not give exactly the scores computed just after training (see fdr26_amendment.md). All scores of the test therefore come from the same saved files: held-out folds of the four datasets, EyePACS and FDR26. Written before any photograph of FDR26 was read.
from sklearn.metrics import roc_auc_score
HOME, YY = {}, {}
for zf in Z:
    t = pd.read_csv(zf.replace(".zip", ".csv"), dtype={"key": str})
    if t.source.iloc[0] == "EyePACS" and "part9" not in zf: continue
    a = zipfile.ZipFile(zf); HOME.update({k: a for k in t.key}); YY.update(dict(zip(t.key, t.y == 4)))
def again(K, nets):
    o = []
    for i in range(0, len(K), 16):
        x = np.stack([cv2.imdecode(np.frombuffer(HOME[k].read(f"{k}_i.jpg"), np.uint8), 1)[..., ::-1] for k in K[i:i + 16]]); assert x.shape[1:3] == (768, 768)
        with torch.inference_mode(): x = (torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).cuda().float() / 255 - MU) / SD; o.append(np.stack([(sum(NET[n](v).float()[:, 0] for v in (x, x.flip(3), x.flip(2), x.flip(2, 3))) / 4).cpu().numpy() for n in nets]))
    return np.concatenate(o, 1)
for a, f in FRESH: assert np.abs(f - again([a], range(3))[:, 0]).max() < .1, "a photograph prepared again does not get the score of its saved crop"
print("photographs prepared again get the score of their saved crop", flush=True); c10 = lambda v: np.clip(v, -10, 10); RAW = [dict(np.load(glob.glob(f"{IN}/**/e4b4_EyePACS_{k}.npz", recursive=True)[0])) for k in range(3)]; te = RAW[0]["te"].astype(str); assert all((z["te"].astype(str) == te).all() for z in RAW); TE = again(te, range(3))
def compare(n, a, b, K): g = np.array([YY[k] for k in K]); print(f"  {n}: {len(K)} photographs, correlation {np.corrcoef(a, b)[0, 1]:.5f}, AUROC {roc_auc_score(g, a):.4f} then, {roc_auc_score(g, b):.4f} now, mean change {(b - a).mean():+.4f}", flush=True)
for k, z in enumerate(RAW): K = z["va"].astype(str); VA = again(K, [k])[0]; compare(f"network {k}, its held-out fold of the four datasets", c10(z["va_s"]), c10(VA), K); compare(f"network {k}, EyePACS", c10(z["te_s"]), c10(TE[k]), te); np.savez(f"{OUT}/e4b4r_EyePACS_{k}.npz", va=z["va"], va_s=VA, te=z["te"], te_s=TE[k])
compare("mean of the three, EyePACS", np.mean([c10(z["te_s"]) for z in RAW], 0), c10(TE).mean(0), te)
exec(open("fdr26_table.py").read())                                    # makes T: path, y, id, patient
T = T[T.y.isin([3, 4])].sort_values("id").reset_index(drop=True); T["source"] = "FDR26"; T["key"] = [f"F{i:05d}" for i in range(len(T))]; print("grades 3 and 4:", len(T), T.y.value_counts().to_dict(), "| patients", T.patient.nunique(), "| files missing", int((~T.path.map(os.path.exists)).sum()), flush=True); W = T.head(LIM) if LIM else T
ROWS, KEY, S, BAD, SHOW, buf = [], [], [], [], [], []
with zipfile.ZipFile(f"{OUT}/maps_part8.zip", "w", zipfile.ZIP_STORED) as z:
    for k, t in enumerate(W.sample(frac=1, random_state=8).itertuples()):
        try:
            sh, r, d, p, j = maps(t.path); v = np.round(p * 255).astype(np.uint8); z.writestr(f"{t.key}_v.png", png(v)); z.writestr(f"{t.key}_i.jpg", j); ROWS.append([t.key, t.source, int(t.y), t.id, t.patient, sh[0], sh[1], round(r, 1), *np.round(d, 3), float((p > .1).mean()), float((p > .5).mean())]); buf.append(j); KEY.append(t.key)
            if len(SHOW) < 12: SHOW.append(np.hstack([cv2.resize(cv2.imdecode(np.frombuffer(j, np.uint8), 1), (300, 300)), cv2.cvtColor(cv2.resize(v, (300, 300)), cv2.COLOR_GRAY2BGR)]))
        except Exception as e: BAD.append([t.key, repr(e)[:120]])
        if len(buf) == 8 or (k == len(W) - 1 and buf): S.append(score(buf)); buf = []
        if k in (0, 9) or k % 200 == 199: print(f"  {k + 1}/{len(W)}  {(time.time() - T0) / 60:.1f} min  failed {len(BAD)}", flush=True)
S = np.concatenate(S, 1); assert S.shape[1] == len(KEY) and np.isfinite(S).all()
for k in range(3): np.savez(f"{OUT}/e4b4_FDR26_{k}.npz", te=np.array(KEY, dtype="U8"), te_s=S[k])
M = pd.DataFrame(ROWS, columns=["key", "source", "y", "id", "patient", "h", "w", "radius", "disc_x", "disc_y", "disc_r", "disc_p", "area_01", "area_05"]); M.to_csv(f"{OUT}/maps_part8.csv", index=False); cv2.imwrite(f"{OUT}/examples_fdr26.jpg", np.vstack([np.hstack(SHOW[i:i + 3]) for i in range(0, len(SHOW) // 3 * 3, 3)]))
print("saved:", len(M), "| failed:", BAD[:10], f"| discs found {(M.disc_r > 0).mean():.3f} | sizes", M.groupby(["h", "w"]).size().sort_values(ascending=False).head(6).to_dict(), "| vessel area, median", round(M.area_01.median(), 3)); print("FDR26 MAPS DONE", round((time.time() - T0) / 60, 1), "min")
