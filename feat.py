# Paper 2, Experiment 4, step 2: topology and vessel density numbers from the vessel maps. Measures fixed in the study plan before any map or score was seen; grades are not used here.
import os, sys, glob, json, time, zipfile, subprocess
if not os.environ.get("E4_LOCAL"): print(subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gudhi"], capture_output=True, text=True).stderr[-200:])
import numpy as np, pandas as pd, cv2, gudhi
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from joblib import Parallel, delayed
IN, OUT = os.environ.get("E4_IN", "/kaggle/input"), os.environ.get("E4_OUT", "/kaggle/working"); T0 = time.time(); S = 1024; H = 512
YY, XX = np.mgrid[:S, :S]; RET = (YY - 511.5) ** 2 + (XX - 511.5) ** 2 <= 512 ** 2; K8 = np.ones((3, 3)); K8[1, 1] = 0
def six(D, end, tol):
    """Count, total, maximum and mean persistence, persistence entropy and mean birth; features that never end stop at 'end'."""
    if not len(D): return [0.0] * 6
    D = np.minimum(np.asarray(D, float), end); p = D[:, 1] - D[:, 0]; k = p > tol; D, p = D[k], p[k]
    if not len(p): return [0.0] * 6
    q = p / p.sum(); return [len(p), p.sum(), p.max(), p.mean(), float(-(q * np.log(q)).sum()), D[:, 0].mean()]
def ph(F, area, end, tol):
    """H0 and H1 of the sublevel sets of F inside an area; outside is never entered."""
    F = np.where(area, F, 1e6); r = np.where(area.any(1))[0]; c = np.where(area.any(0))[0]; F = F[r[0]:r[-1] + 1, c[0]:c[-1] + 1]
    C = gudhi.CubicalComplex(top_dimensional_cells=F); C.compute_persistence(); D1 = C.persistence_intervals_in_dimension(1); D1 = D1[D1[:, 1] < 1e5] if len(D1) else D1; return six(C.persistence_intervals_in_dimension(0), end, tol) + six(D1, end, tol)      # loops that only close around the edge or the disc area are not loops of vessels
def topo(p, areas, cut):
    """24 numbers per area: view 1 follows vessel probability from high to low, view 2 grows the vessels drawn at the cut-off (size of loops, in pixels of a 512-pixel retina)."""
    q = p.reshape(H, 2, H, 2).max((1, 3)); a = 1 - q; m = q > cut; out = []
    for A in areas:
        A = A[::2, ::2]; g = m & A; out += ph(a, A, 1.0, .02); out += ph(ndi.distance_transform_edt(~g), A, float(H), 1.0) if g.any() else [0.0] * 12
    return out
def dens(p, areas, cut):
    """8 numbers per area: vessel area, centre-line length, branch points, end points, mean width, spread of width, share of thin vessels, mean probability."""
    m = (p > cut) & RET; sk = skeletonize(m); w = 2 * ndi.distance_transform_edt(m); nb = ndi.convolve(sk.astype(np.uint8), K8.astype(np.uint8), mode="constant"); br = sk & (nb >= 3); en = sk & (nb == 1); out = []
    for A in areas:
        n = A.sum() / 1e4; s = sk & A; ws = w[s]; out += [(m & A).mean() * m.size / A.sum(), s.sum() / n, ndi.label(br & A, np.ones((3, 3)))[1] / n, (en & A).sum() / n] + ([ws.mean(), ws.std(), (ws <= 6).mean()] if len(ws) else [0.0] * 3) + [p[A].mean()]
    return out
def one(zf, key, x, y, r):
    with zipfile.ZipFile(zf) as Z: v = cv2.imdecode(np.frombuffer(Z.read(f"{key}_v.png"), np.uint8), 0)
    p = v.astype(np.float32) / 255; near = ((YY - y) ** 2 + (XX - x) ** 2 <= (3 * r) ** 2) & RET if r > 0 else np.zeros_like(RET); rest = RET & ~near; areas = [near, rest] if r > 0 else [rest]
    f = [topo(p, areas, .1), topo(p, areas, .5), dens(p, areas, .1), dens(p, areas, .5)]
    if r <= 0: f = [[np.nan] * len(a) + a for a in f]                                          # no disc: near values filled later with the training average
    return [key, float(r > 0)] + sum(f, [])
six_n = ["count", "total", "max", "mean", "entropy", "birth"]; den_n = ["area", "length", "branches", "ends", "width", "width_sd", "thin", "prob"]
TN = lambda c: [f"T{c}_{a}_{v}_{h}_{s}" for a in ("near", "rest") for v in ("prob", "grow") for h in ("H0", "H1") for s in six_n]; DN = lambda c: [f"D{c}_{a}_{s}" for a in ("near", "rest") for s in den_n]
COLS = ["key", "disc_found"] + TN("01") + TN("05") + DN("01") + DN("05")
def main():
    Z = {int(os.path.basename(f)[9]): f for f in glob.glob(f"{IN}/**/maps_part*.zip", recursive=True)}; M = {int(os.path.basename(f)[9]): f for f in glob.glob(f"{IN}/**/maps_part*.csv", recursive=True)}; print("parts:", sorted(Z), sorted(M)); J = []; TB = []
    for k in sorted(M): t = pd.read_csv(M[k], dtype={"key": str, "id": str, "patient": str}); TB.append(t); J += [(Z[k], a.key, a.disc_x, a.disc_y, a.disc_r) for a in t.itertuples()]
    TB = pd.concat(TB, ignore_index=True); print("images:", len(TB), "| repeated keys:", int(TB.key.duplicated().sum()), "| without disc:", int((TB.disc_r <= 0).sum()), flush=True); t = time.time(); one(*J[0]); print("one image:", round(time.time() - t, 2), "s", flush=True)
    R = pd.DataFrame(Parallel(n_jobs=os.cpu_count())(delayed(one)(*j) for j in J), columns=COLS); R = TB.merge(R, on="key"); R.to_csv(f"{OUT}/e4_features.csv", index=False)
    v = R[COLS[2:]]; print("table:", R.shape, "| missing outside no-disc images:", int(v[R.disc_found > 0].isna().sum().sum()), "| constant columns:", [c for c in v if v[c].std() < 1e-9]); print(R.groupby("source")[["T01_near_grow_H1_count", "T01_near_grow_H1_max", "T01_rest_grow_H1_count", "D01_near_area", "D01_rest_thin"]].median().round(3).to_string()); print("FEATURES DONE", round((time.time() - T0) / 60, 1), "min")
if __name__ == "__main__": main()
