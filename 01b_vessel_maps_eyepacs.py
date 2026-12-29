# Paper 2, Experiment 8, part B, step 1: vessel maps of all grade 3 and 4 photos of the labelled EyePACS training set. Same model and settings as for the four hospitals (Experiment 4, step 1). No result about grading is computed or shown. Needs vx.py beside it.
import os, sys, glob, time, zipfile, subprocess
T0 = time.time(); hours = lambda: (time.time() - T0) / 3600; IN, OUT = os.environ.get("E4_IN", "/kaggle/input"), os.environ.get("E4_OUT", "/kaggle/working"); PART, NPART, TEST = int(sys.argv[1]), 4, bool(os.environ.get("E4_LOCAL"))
if not TEST:
    for a in (["onnx"], ["onnxruntime"], ["--no-deps", "--ignore-requires-python", "retinalysis-fundusprep"]): print("pip", a[-1], subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], capture_output=True).returncode)
import numpy as np, pandas as pd, cv2
from PIL import Image
from scipy import ndimage as ndi
cv2.setNumThreads(1); SZ = 1024
def disc_of(p):
    """Centre, radius and mean probability of the largest region of the optic disc map; zeros if nothing plausible is found."""
    l, n = ndi.label(p > .5)
    if not n: return [0.0, 0.0, 0.0, 0.0]
    a = np.bincount(l.ravel())[1:]; k = a.argmax() + 1; r = float(np.sqrt(a.max() / np.pi)); y, x = ndi.center_of_mass(l == k); return [float(x), float(y), r, float(p[l == k].mean())] if 25 <= r <= 170 else [0.0, 0.0, 0.0, 0.0]
L = pd.read_csv(glob.glob(f"{IN}/**/trainLabels.csv", recursive=True)[0]); L.columns = ["id", "y"]; D = glob.glob(f"{IN}/**/resized_train/resized_train", recursive=True)[0]; T = L[L.y >= 3].sort_values("id").reset_index(drop=True); T["path"] = [f"{D}/{i}.jpeg" for i in T.id]; have = T.path.map(os.path.exists); print("labels:", len(L), L.y.value_counts().sort_index().to_dict(), "| grade 3 and 4:", len(T), "| files missing:", int((~have).sum()))
T = T[have].reset_index(drop=True); T["source"] = "EyePACS"; T["patient"] = T.id.str.split("_").str[0]; T["key"] = [f"E{i:05d}" for i in range(len(T))]; T.to_csv(f"{OUT}/table_all.csv", index=False)
W = T.iloc[np.sort(np.random.default_rng(8).permutation(len(T))[PART - 1::NPART])].sample(frac=1, random_state=8); print(f"part {PART} of {NPART}:", len(W), "images", flush=True)
if not TEST:
    from huggingface_hub import hf_hub_download
    exec(open("vx.py").read()); VES, DIS = Vascx(hf_hub_download("Eyened/vascx", "vessels/vessels_may26.onnx")), Vascx(hf_hub_download("Eyened/vascx", "disc/disc_may26.onnx")); assert VES.tta and not VES.ce, "vessel settings differ from the checked ones"; DIS.tta = False
else: from test_eye import VES, DIS, get_cfi_bounds
png = lambda a: cv2.imencode(".png", a, [cv2.IMWRITE_PNG_COMPRESSION, 6])[1].tobytes(); ROWS, SHOW, BAD = [], [], []
with zipfile.ZipFile(f"{OUT}/maps_part{PART}.zip", "w", zipfile.ZIP_STORED) as Z:
    for k, t in enumerate(W.itertuples()):
        if hours() > 11.2: print("time limit; images left:", len(W) - k); break
        try:
            rgb = np.asarray(Image.open(t.path).convert("RGB")); b = get_cfi_bounds(rgb); _, im, p = VES(rgb); _, _, q = DIS(rgb); d = disc_of(q); v = np.round(p * 255).astype(np.uint8)
            Z.writestr(f"{t.key}_v.png", png(v)); Z.writestr(f"{t.key}_i.jpg", cv2.imencode(".jpg", cv2.resize(im[..., ::-1], (768, 768), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
            ROWS.append([t.key, t.source, int(t.y), t.id, t.patient, rgb.shape[0], rgb.shape[1], round(float(b.radius), 1), *np.round(d, 3), float((p > .1).mean()), float((p > .5).mean())])
            if len(SHOW) < 12: g = cv2.resize(im, (400, 400)); m = cv2.resize(v, (400, 400)); x, y, r = [int(round(a * 400 / SZ)) for a in d[:3]]; r and cv2.circle(g, (x, y), r, (0, 255, 0), 2); SHOW.append(np.hstack([g, np.dstack([m] * 3)]))
        except Exception as e: BAD.append([t.key, repr(e)[:120]])
        if k in (0, 4) or k % 50 == 49: print(f"  {k + 1}/{len(W)}  {hours():.2f} h  discs found {sum(r[10] > 0 for r in ROWS)}/{len(ROWS)}  failed {len(BAD)}", flush=True)
M = pd.DataFrame(ROWS, columns=["key", "source", "y", "id", "patient", "h", "w", "radius", "disc_x", "disc_y", "disc_r", "disc_p", "area_01", "area_05"]); M.to_csv(f"{OUT}/maps_part{PART}.csv", index=False)
print("saved:", len(M), "| failed:", BAD[:10]); print(f"discs found {(M.disc_r > 0).mean():.3f} | retina radius, median {M.radius.median():.0f} | vessel area, median {M.area_01.median():.3f}")      # not by grade, on purpose
cv2.imwrite(f"{OUT}/examples_part{PART}.png", np.vstack([np.hstack(SHOW[i:i + 3]) for i in range(0, len(SHOW) // 3 * 3, 3)])[..., ::-1]); print("EYE MAPS DONE part", PART, round(hours(), 2), "h")
