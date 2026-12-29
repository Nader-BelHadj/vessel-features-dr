# Paper 2, Experiment 17: do the vessel maps show the abnormal vessels that experts drew? Refined IDRiD (Zenodo 17615903) and MAPLES-DR (figshare 24328660). Rules in the study plan, version 17. Description only. Needs vx.py beside it.
import os, sys, glob, io, time, tarfile, zipfile, subprocess, collections; T0 = time.time(); LIM = float(os.environ.get("LIM", "3.0")); OUT = "/kaggle/working"; TH = .1
for a in (["onnx"], ["onnxruntime"], ["xlrd"], ["--no-deps", "--ignore-requires-python", "retinalysis-fundusprep"]): print("pip", a[-1], subprocess.run([sys.executable, "-m", "pip", "install", "-q", *a], capture_output=True).returncode)
import numpy as np, pandas as pd, cv2; from PIL import Image; from scipy import ndimage as ndi; from skimage.morphology import skeletonize; from huggingface_hub import hf_hub_download
exec(open("vx.py").read()); VES = Vascx(hf_hub_download("Eyened/vascx", "vessels/vessels_may26.onnx")); assert VES.tta and not VES.ce
os.makedirs("/tmp/m", exist_ok=True); get = lambda p, u: subprocess.run(["curl", "-sL", "-o", p, u]); get("/tmp/m/i.tar", "https://zenodo.org/api/records/17615903/files/Train.tar/content"); get("/tmp/m/a.zip", "https://ndownloader.figshare.com/files/45795384"); get("/tmp/m/d.zip", "https://ndownloader.figshare.com/files/45795381")
def warp(M, m): return np.asarray(M.warp(np.dstack([m.astype(np.uint8) * 255] * 3), (SZ, SZ)))[..., 0] > 127
def dice(a, b): return 2 * (a & b).sum() / max(1, a.sum() + b.sum())
def shift(m, dx, dy, s): return cv2.warpAffine(m.astype(np.uint8), np.float32([[s, 0, dx + (1 - s) * SZ / 2], [0, s, dy + (1 - s) * SZ / 2]]), (SZ, SZ), flags=cv2.INTER_NEAREST) > 0
def align(v, o):
    """Small shift and scale that best lays the drawn ordinary vessels on our map."""
    best = (dice(v, o), 0, 0, 1.)
    for st, r in ((8, 4), (3, 3), (1, 3)):
        b0 = best
        for s in ([.97, .98, .99, 1., 1.01, 1.02, 1.03] if st == 8 else [b0[3]]):
            for dx in range(-r, r + 1):
                for dy in range(-r, r + 1): c = (b0[1] + dx * st, b0[2] + dy * st, s); d = dice(v, shift(o, *c)); best = max(best, (d, *c))
    return best
ROW, COMP, SHOW = [], [], []
def study(name, src, im, v, o, a, grade):
    V = v > TH; d, dx, dy, s = align(V, o); o, a = shift(o, dx, dy, s), shift(a, dx, dy, s); o &= ~a; N = ndi.distance_transform_edt(~V) <= 3; sk = skeletonize(o); D3 = ndi.distance_transform_edt(~o) <= 3; vs = skeletonize(V & ~a)
    ring = (ndi.distance_transform_edt(~a) <= 40) & ~a if a.any() else a; r = dict(photo=name, set=src, grade=grade, dice0=round(dice(V, o | a), 3), dice=round(d, 3), ordinary_area=(V & o).sum() / max(1, o.sum()), ordinary_line=(N & sk).sum() / max(1, sk.sum()), extra_line=1 - (vs & D3).sum() / max(1, vs.sum()), abnormal_px=int(a.sum()), abnormal_area=(V & a).sum() / a.sum() if a.any() else np.nan, map_inside=V[a].mean() if a.any() else np.nan, map_around=V[ring].mean() if a.any() else np.nan); ROW.append(r)
    if a.any():
        l, n = ndi.label(a, np.ones((3, 3)))
        for k in range(1, n + 1):
            q = l == k
            if q.sum() >= 30: COMP.append(dict(photo=name, set=src, px=int(q.sum()), covered=(V & q).sum() / q.sum()))
        g = im.copy(); c, _ = cv2.findContours(a.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(g, c, -1, (0, 255, 255), 2); m = np.dstack([np.where(V, 0, 255).astype(np.uint8)] * 3); cv2.drawContours(m, c, -1, (200, 60, 0), 2); cv2.imwrite(f"{OUT}/{src}_{name}.jpg", np.hstack([im, g, m])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
    return r
T = tarfile.open("/tmp/m/i.tar"); F = {m.name: m for m in T.getmembers() if m.isfile()}; LB = {}
for n, m in F.items():
    if "Labels" in n: LB[os.path.basename(n).replace("_vessel.png", "")] = cv2.imdecode(np.frombuffer(T.extractfile(m).read(), np.uint8), 0)
IM = {os.path.splitext(os.path.basename(n))[0].strip().replace("_vessel", ""): n for n in F if "Images" in n}; W = [k for k, b in LB.items() if (b == 96).any() or (b == 166).any()]; print("drawn but photo not found:", [k for k in W if k not in IM], sorted(set(IM) - set(LB))); W = [k for k in W if k in IM]; tot = collections.Counter(); keep = {}
for k in W: rgb = np.asarray(Image.open(io.BytesIO(T.extractfile(F[IM[k]]).read())).convert("RGB")); M, im, v = VES(rgb); keep[k] = (M, im, v); [tot.update({c: dice(v > TH, warp(M, LB[k] == c))}) for c in (8, 16, 24, 32, 63, 127, 191, 255)]
vc = max(tot, key=tot.get); print("IDRiD: label that is the vessels (highest overlap with the maps):", vc, {c: round(x / len(W), 3) for c, x in tot.items()})
for k in W: M, im, v = keep[k]; b = LB[k]; print("  ", study(k, "IDRiD", im, v, warp(M, b == vc), warp(M, (b == 96) | (b == 166)), "NV" if (b == 166).any() else "IRMA"), flush=True)
A, Dz = zipfile.ZipFile("/tmp/m/a.zip"), zipfile.ZipFile("/tmp/m/d.zip"); G = pd.concat([pd.read_csv(Dz.open(f"{s}/diagnosis.csv")) for s in ("train", "test")]).set_index("name").DR.astype(str); PA = {}
for f in glob.glob("/kaggle/input/**/*_PP.*", recursive=True): PA.setdefault(os.path.basename(f).rsplit(".", 1)[0], f)
rd = lambda c, n: cv2.imdecode(np.frombuffer(A.read(f"annotations/{c}/{n}.png"), np.uint8), 0) > 0; NVP = [n for n in G.index if rd("Neovascularization", n).any()]; print("MAPLES-DR: photos", len(G), "| files here", sum(n in PA for n in G.index), "| grades", G.value_counts().to_dict(), "| with abnormal vessels", len(NVP), [n in PA for n in NVP])
rest = [n for n in G.index if n not in NVP]; r = np.random.default_rng(17); rest = [rest[i] for i in r.permutation(len(rest))]; rest.sort(key=lambda n: not G[n].startswith(("R3", "R4"))); fail = []
for j, n in enumerate(NVP + rest):
    if (time.time() - T0) / 3600 > LIM: print("time limit after", j); break
    if n not in PA: continue
    try:
        rgb = np.asarray(Image.open(PA[n]).convert("RGB")); M, im, v = VES(rgb); fit = lambda m: cv2.resize(m.astype(np.uint8), (SZ, SZ), interpolation=cv2.INTER_AREA if m.sum() > 1e6 else cv2.INTER_NEAREST) > 0; res = study(n, "MAPLES-DR", im, v, fit(rd("Vessels", n)), fit(rd("Neovascularization", n)), G[n])
        if n in NVP or j < 9: print("  ", rgb.shape, res, flush=True)
    except Exception as e: fail.append((n, repr(e)[:90]))
    if j % 40 == 39: print(j + 1, round((time.time() - T0) / 60, 1), "min", flush=True)
D = pd.DataFrame(ROW); D.to_csv(f"{OUT}/e17_photos.csv", index=False); K = pd.DataFrame(COMP); K.to_csv(f"{OUT}/e17_lesions.csv", index=False); print("failed", fail[:5], "| left out, overlap below 0.5:", D[D.dice < .5][["photo", "set", "dice"]].values.tolist()); D = D[D.dice >= .5]; K = K[K.photo.isin(D.photo)]; q = np.random.default_rng(0)
def ci(x): x = np.asarray(x, float); b = [x[q.integers(len(x), size=len(x))].mean() for _ in range(2000)]; return f"{x.mean():.3f} [{np.percentile(b, 2.5):.3f}, {np.percentile(b, 97.5):.3f}]"
N = D[D.abnormal_px >= 30]
for t, x in (("both sets", N), ("IDRiD", N[N.set == "IDRiD"]), ("MAPLES-DR", N[N.set == "MAPLES-DR"])):
    if len(x): k = K[K.photo.isin(x.photo)]; print(f"\n{t}: {len(x)} photos | abnormal vessels covered {ci(x.abnormal_area)} | ordinary vessels covered {ci(x.ordinary_area)} | difference {ci(x.abnormal_area - x.ordinary_area)}\n   map inside the drawing {ci(x.map_inside)}, around it {ci(x.map_around)} | lesions {len(k)}: found {(k.covered >= .5).sum()}, partly {((k.covered >= .1) & (k.covered < .5)).sum()}, missed {(k.covered < .1).sum()}")
print("\nOrdinary vessels, MAPLES-DR, by grade of its retinologists"); Mz = D[D.set == "MAPLES-DR"]; Mz = Mz.assign(g=Mz.grade.str[:2])
for g, x in Mz.groupby("g"): print(f"  {g}: {len(x)} photos | line found {ci(x.ordinary_line)} | area covered {ci(x.ordinary_area)} | map line outside the drawing {ci(x.extra_line)} | Dice {ci(x.dice)}")
print("E17 DONE", round((time.time() - T0) / 60, 1), "min")
