# Paper 2, Experiment 8, part B: square retina crops of all grade 3 and 4 EyePACS photos, made exactly as in the vessel-map step (eye.py): same keys, same crop at 1024, 768-pixel JPEG copies.
import os, sys, glob, time, zipfile, subprocess
T0 = time.time(); IN, OUT = os.environ.get("E4_IN", "/kaggle/input"), os.environ.get("E4_EXTRA", "/kaggle/working/eye"); os.makedirs(OUT, exist_ok=True)
if not os.environ.get("E4_LOCAL"): print("pip", subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "--ignore-requires-python", "retinalysis-fundusprep"], capture_output=True).returncode)
import numpy as np, pandas as pd, cv2
from PIL import Image
from joblib import Parallel, delayed
from rtnls_fundusprep.mask_extraction import get_cfi_bounds
cv2.setNumThreads(1); SZ = 1024
L = pd.read_csv(glob.glob(f"{IN}/**/trainLabels.csv", recursive=True)[0]); L.columns = ["id", "y"]; D = glob.glob(f"{IN}/**/resized_train/resized_train", recursive=True)[0]; T = L[L.y >= 3].sort_values("id").reset_index(drop=True); T["path"] = [f"{D}/{i}.jpeg" for i in T.id]
T = T[T.path.map(os.path.exists)].reset_index(drop=True); T["source"] = "EyePACS"; T["patient"] = T.id.str.split("_").str[0]; T["key"] = [f"E{i:05d}" for i in range(len(T))]
def crop(p):
    try: rgb = np.asarray(Image.open(p).convert("RGB")); M, b = get_cfi_bounds(rgb).crop(SZ); im = M.warp(rgb, (SZ, SZ)); return cv2.imencode(".jpg", cv2.resize(im[..., ::-1], (768, 768), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
    except Exception as e: return repr(e)[:120]
R = Parallel(n_jobs=os.cpu_count())(delayed(crop)(p) for p in T.path); ok = np.array([isinstance(r, bytes) for r in R])
with zipfile.ZipFile(f"{OUT}/maps_part9.zip", "w", zipfile.ZIP_STORED) as Z:
    for k, r, o in zip(T.key, R, ok): o and Z.writestr(f"{k}_i.jpg", r)
T[ok][["key", "source", "y", "id", "patient"]].to_csv(f"{OUT}/maps_part9.csv", index=False); print("EyePACS photos", len(T), "| cropped", int(ok.sum()), "| failed", [(k, r) for k, r, o in zip(T.key, R, ok) if not o][:5], f"| {(time.time() - T0) / 60:.1f} min", flush=True)
