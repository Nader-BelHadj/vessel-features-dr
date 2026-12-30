# Paper 2, Paraguay, step 1: crops, vessel and disc maps, network scores, on a processor, in parts. Same steps as fdr26_prepare.py and the same saved networks. Nothing is fitted, and no score is compared with a grade here.
import os, sys, glob, time, zipfile, subprocess
T0 = time.time(); IN, OUT = os.environ.get("E4_IN", "/kaggle/input"), os.environ.get("E4_OUT", "/kaggle/working"); PART, NP = int(os.environ.get("PART", "0")), int(os.environ.get("NP", "1"))
for a in (["onnx"], ["onnxruntime"], ["--no-deps", "--ignore-requires-python", "retinalysis-fundusprep"]): print("pip", a[-1], subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], capture_output=True).returncode)
import torch, numpy as np, pandas as pd, cv2, timm, onnxruntime as ort
torch.set_num_threads(os.cpu_count())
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
MU, SD = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1); NET = []
for k in range(3):
    f = glob.glob(f"{IN}/**/e4b4_EyePACS_{k}.pt", recursive=True); assert len(f) == 1, f; w = torch.load(f[0], map_location="cpu"); m = timm.create_model("efficientnet_b4.ra2_in1k", pretrained=False, num_classes=1, drop_rate=.3); m.load_state_dict({n: v.float() if v.is_floating_point() else v for n, v in w.items()}); NET.append(m.eval())
def score(B):
    """Scores of the three networks for a list of 768-pixel JPEG crops, mean of four flips."""
    x = np.stack([cv2.imdecode(np.frombuffer(b, np.uint8), 1)[..., ::-1] for b in B]); assert x.shape[1:3] == (768, 768)
    with torch.inference_mode(): x = (torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).float() / 255 - MU) / SD; return np.stack([(sum(m(v).float()[:, 0] for v in (x, x.flip(3), x.flip(2), x.flip(2, 3))) / 4).cpu().numpy() for m in NET])
png = lambda a: cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, 6])[1].tobytes()
def maps(path):
    rgb = np.asarray(Image.open(path).convert("RGB")); b = get_cfi_bounds(rgb); _, im, p = VES(rgb); _, _, q = DIS(rgb); return rgb.shape, float(b.radius), disc_of(q), p, cv2.imencode(".jpg", cv2.resize(im[..., ::-1], (768, 768), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
# check on EyePACS: the saved maps, discs and scores must come back
Z = glob.glob(f"{IN}/**/maps_part*.zip", recursive=True); D = glob.glob(f"{IN}/**/resized_train/resized_train", recursive=True)[0]; done = 0; dv, dm, ds, dd, FRESH = [], [], [], [], []
SC = [dict(np.load(glob.glob(f"{IN}/**/e4b4_EyePACS_{k}.npz", recursive=True)[0])) for k in range(3)]; SC = [dict(zip(z["te"].astype(str), z["te_s"])) for z in SC]
for zf in Z:
    t = pd.read_csv(zf.replace(".zip", ".csv"), dtype={"key": str, "id": str})
    if t.source.iloc[0] != "EyePACS" or done or "part9" in zf: continue
    for a in t.head(3).itertuples():
        s, r, d, p, j = maps(f"{D}/{a.id}.jpeg"); old = cv2.imdecode(np.frombuffer(zipfile.ZipFile(zf).read(f"{a.key}_v.png"), np.uint8), 0) / 255.; dv.append(np.abs(old - p).max()); dm.append(abs((p > .1).mean() - a.area_01)); dd.append(np.abs(np.array(d[:3]) - [a.disc_x, a.disc_y, a.disc_r]).max()); FRESH.append((a.key, score([j])[:, 0])); ds.append(np.abs(FRESH[-1][1] - [z[a.key] for z in SC]).max()); done += 1
print(f"check on {done} EyePACS photographs: largest difference of vessel probability {max(dv):.4f}, of vessel area {max(dm):.5f}, of disc position or radius {max(dd):.3f} px, of network score {max(ds):.4f}", flush=True); assert done == 3 and np.median(dv) < .05 and max(dm) < .002 and max(dd) < 2, "the earlier maps do not come back"
RAW = [dict(np.load(glob.glob(f"{IN}/**/e4b4r_EyePACS_{k}.npz", recursive=True)[0])) for k in range(3)]; RAW = [dict(zip(z["te"].astype(str), z["te_s"])) for z in RAW]
for a, f in FRESH: assert np.abs(f - [z[a] for z in RAW]).max() < .1, "the scores of the saved networks do not come back"
print("the scores of the saved networks come back", flush=True)
exec(open("paraguay_table.py").read())                                 # makes T: path, y, id, class7
T = T.sort_values("id").reset_index(drop=True); T["source"] = "Paraguay"; T["key"] = [f"G{i:05d}" for i in range(len(T))]; T["patient"] = T.key; print("grades 3 and 4:", len(T), T.y.value_counts().to_dict(), "| patients", T.patient.nunique(), "| files missing", int((~T.path.map(os.path.exists)).sum()), flush=True); W = T.sample(frac=1, random_state=8).iloc[PART::NP]; T.to_csv(f"{OUT}/paraguay_table.csv", index=False)
ROWS, KEY, S, BAD, SHOW, buf = [], [], [], [], [], []
with zipfile.ZipFile(f"{OUT}/maps_part7.zip", "w", zipfile.ZIP_STORED) as z:
    for k, t in enumerate(W.itertuples()):
        try:
            sh, r, d, p, j = maps(t.path); v = np.round(p * 255).astype(np.uint8); z.writestr(f"{t.key}_v.png", png(v)); z.writestr(f"{t.key}_i.jpg", j); ROWS.append([t.key, t.source, int(t.y), t.id, t.patient, sh[0], sh[1], round(r, 1), *np.round(d, 3), float((p > .1).mean()), float((p > .5).mean())]); buf.append(j); KEY.append(t.key)
            if len(SHOW) < 12: SHOW.append(np.hstack([cv2.resize(cv2.imdecode(np.frombuffer(j, np.uint8), 1), (300, 300)), cv2.cvtColor(cv2.resize(v, (300, 300)), cv2.COLOR_GRAY2BGR)]))
        except Exception as e: BAD.append([t.key, repr(e)[:120]])
        if len(buf) == 8 or (k == len(W) - 1 and buf): S.append(score(buf)); buf = []
        if k in (0, 9) or k % 50 == 49: print(f"  {k + 1}/{len(W)}  {(time.time() - T0) / 60:.1f} min  failed {len(BAD)}", flush=True)
S = np.concatenate(S, 1); assert S.shape[1] == len(KEY) and np.isfinite(S).all()
for k in range(3): np.savez(f"{OUT}/e4b4_Paraguay_{k}.npz", te=np.array(KEY, dtype="U8"), te_s=S[k])
M = pd.DataFrame(ROWS, columns=["key", "source", "y", "id", "patient", "h", "w", "radius", "disc_x", "disc_y", "disc_r", "disc_p", "area_01", "area_05"]); M.to_csv(f"{OUT}/maps_part7.csv", index=False); cv2.imwrite(f"{OUT}/examples_paraguay.jpg", np.vstack([np.hstack(SHOW[i:i + 3]) for i in range(0, len(SHOW) // 3 * 3, 3)]))
print("saved:", len(M), "| failed:", BAD[:10], f"| discs found {(M.disc_r > 0).mean():.3f} | sizes", M.groupby(["h", "w"]).size().sort_values(ascending=False).head(6).to_dict(), "| vessel area, median", round(M.area_01.median(), 3)); print("PARAGUAY MAPS DONE", round((time.time() - T0) / 60, 1), "min")
