# Paper 2, Experiment 10: the authors' earlier published method (frozen EfficientNet-B3 + skeleton persistent homology + GraphSAGE), its own public code, on grade 3 against 4.
# Test 1: inside each hospital, 5 folds as published. Test 2: hospital never used for training. Control: topology taken from other eyes. Rules fixed before any score was seen.
import os, sys, glob, json, time, zipfile, subprocess, warnings, logging; warnings.filterwarnings("ignore"); logging.disable(logging.INFO)
IN, OUT, LOC, T0 = os.environ.get("E4_IN", "/kaggle/input"), os.environ.get("E4_OUT", "/kaggle/working"), bool(os.environ.get("E4_LOCAL")), time.time(); SRC = os.environ.get("PLO", "/kaggle/working/plosene"); HASH = "09bff4819756c0409945ab95be377ab5fc86481a"
if not LOC:
    print(subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gudhi", "torch-geometric", "ripser"], capture_output=True, text=True).stderr[-200:]); subprocess.run(["git", "clone", "-q", "https://github.com/Nader-BelHadj/plosene", SRC], check=True); subprocess.run(["git", "-C", SRC, "checkout", "-q", HASH], check=True)
sys.path.insert(0, SRC + "/src"); import numpy as np, pandas as pd, cv2, torch; hasattr(torch.jit, "script") or (setattr(torch.jit, "script", lambda f, *a, **k: f), open(SRC + "/src/sitecustomize.py", "w").write("import torch\nhasattr(torch.jit, 'script') or setattr(torch.jit, 'script', lambda f, *a, **k: f)\n")); from joblib import Parallel, delayed; from sklearn.metrics import roc_auc_score; from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
import skimage.morphology as sm, inspect; os.environ["PYTHONPATH"] = SRC + "/src:" + os.environ.get("PYTHONPATH", "")
if "max_size" not in inspect.signature(sm.remove_small_objects).parameters: f = SRC + "/src/skeletonisation.py"; t = open(f).read(); assert t.count("max_size=min_size - 1") == 1; open(f, "w").write(t.replace("max_size=min_size - 1", "min_size=min_size"))      # same rule under the older name of this argument
from preprocessing import preprocess_fundus; from skeletonisation import extract_skeleton, get_branch_points; from tda_features import extract_tda_features; from cnn_features import extract_cnn_features; import similarity_graph; similarity_graph.print = lambda *a, **k: None; from similarity_graph import build_population_graph, to_edge_index; import graphsage_model as gm; from graphsage_model import build_model; from train import train_one_fold, compute_class_weights
open(SRC + "/src/dense_layer.py", "w").write('''import torch
from torch_geometric.nn.dense.linear import Linear
class Dense(torch.nn.Module):
    """The published layer (SAGEConv, mean of the neighbours), computed with a full matrix: the published graph can link almost every pair, which does not fit in memory as a list of links."""
    def __init__(s, i, o, aggr="mean"): super().__init__(); assert aggr == "mean"; s.lin_l = Linear(i, o, bias=True); s.lin_r = Linear(i, o, bias=False)
    def forward(s, x, A): return s.lin_l(A @ x) + s.lin_r(x)
'''); from dense_layer import Dense
open(SRC + "/src/rips2d.cpp", "w").write('''// Exact Vietoris-Rips persistence (H0, H1; coefficients mod 2) of distinct integer points in the plane, small memory.
// Cohomology reduction as in Ripser. Triangles of one diameter are ordered by their number of longest edges: an edge whose open lune holds a point
// is then always in a zero-length apparent pair, so only the few other edges are columns.
#include <vector>
#include <queue>
#include <algorithm>
#include <unordered_map>
#include <cstdint>
#include <cmath>
#include <numeric>
using namespace std; typedef int64_t L; typedef int32_t I;
struct S { int n, W, H, T2; vector<int> x, y, id; };
struct Tri { int d; L k; bool operator>(const Tri& o) const { return d != o.d ? d > o.d : k > o.k; } bool operator==(const Tri& o) const { return d == o.d && k == o.k; } };
struct Ed { int d, a, b; };                                   // a < b; order: (d, a, b)
static inline bool lt(const Ed& p, const Ed& q) { return p.d != q.d ? p.d < q.d : p.a != q.a ? p.a < q.a : p.b < q.b; }
static inline int D(const S& s, int a, int b) { int u = s.x[a] - s.x[b], v = s.y[a] - s.y[b]; return u * u + v * v; }
static inline L key(const S& s, int a, int b, int c) { if (a > b) swap(a, b); if (b > c) swap(b, c); if (a > b) swap(a, b); return ((L)a * s.n + b) * s.n + c; }
template <class F> static void cof(const S& s, const Ed& e, int R2, F f) {        // cofacets with diameter^2 <= R2
    int r = (int)floor(sqrt((double)R2)); while ((L)(r + 1) * (r + 1) <= R2) r++; while ((L)r * r > R2) r--;
    int x0 = max({0, s.x[e.a] - r, s.x[e.b] - r}), x1 = min({s.W - 1, s.x[e.a] + r, s.x[e.b] + r}), y0 = max({0, s.y[e.a] - r, s.y[e.b] - r}), y1 = min({s.H - 1, s.y[e.a] + r, s.y[e.b] + r});
    for (int yy = y0; yy <= y1; yy++) { int p = yy - s.y[e.a], q = yy - s.y[e.b]; p *= p; q *= q; const int* row = &s.id[(size_t)yy * s.W];
        for (int xx = x0; xx <= x1; xx++) { int w = row[xx]; if (w < 0 || w == e.a || w == e.b) continue; int u = xx - s.x[e.a], v = xx - s.x[e.b]; int g = p + u * u, h = q + v * v, d = max({g, h, e.d}); if (d <= R2) f(Tri{d, key(s, e.a, e.b, w) + ((g == d) + (h == d) + (e.d == d)) * ((L)s.n * s.n * s.n)}); } }
}
static Tri first(const S& s, const Ed& e) { Tri t{INT32_MAX, 0}; cof(s, e, e.d, [&](Tri q) { if (t > q) t = q; }); return t; }   // first cofacet if it has the diameter of the edge
static Ed last(const S& s, const Tri& t) { L k = t.k % ((L)s.n * s.n * s.n); int c = k % s.n, b = (k / s.n) % s.n, a = k / s.n / s.n; Ed e[3] = {{D(s, a, b), a, b}, {D(s, a, c), a, c}, {D(s, b, c), b, c}}; return *max_element(e, e + 3, lt); }
static bool apparent(const S& s, const Ed& e, const Tri& f) { if (f.d == INT32_MAX) return false; Ed l = last(s, f); return l.a == e.a && l.b == e.b; }
extern "C" int rips2d(const I* P, int n, double thr, int full, float* h0, int* n0, float* h1, int cap, L* info) {
    S s; s.n = n; s.x.resize(n); s.y.resize(n); int mx = INT32_MAX, my = INT32_MAX, Mx = 0, My = 0; for (int i = 0; i < n; i++) { mx = min(mx, P[2 * i]); my = min(my, P[2 * i + 1]); }
    for (int i = 0; i < n; i++) { s.x[i] = P[2 * i] - mx; s.y[i] = P[2 * i + 1] - my; Mx = max(Mx, s.x[i]); My = max(My, s.y[i]); } s.W = Mx + 1; s.H = My + 1; s.id.assign((size_t)s.W * s.H, -1);
    for (int i = 0; i < n; i++) { int& c = s.id[(size_t)s.y[i] * s.W + s.x[i]]; if (c >= 0) return -2; c = i; }  int T2 = (int)floor(thr * thr + 1e-9); s.T2 = T2;
    int W2 = 2 * Mx + 1, H2 = 2 * My + 1; vector<int> col((size_t)W2 * s.H), dt((size_t)W2 * H2); const int BIG = 1 << 14;    // squared distance from every half pixel to the nearest point (units of half pixels)
    { vector<int> g((size_t)s.W * H2, BIG); for (int xx = 0; xx < s.W; xx++) for (int v = 0; v < H2; v++) for (int k = 0;; k++) { int a = v / 2 - k, b = (v + 1) / 2 + k; bool in = false; int best = BIG; if (a >= 0) { in = true; if (s.id[(size_t)a * s.W + xx] >= 0) best = v - 2 * a; } if (b < s.H) { in = true; if (s.id[(size_t)b * s.W + xx] >= 0) best = min(best, 2 * b - v); } if (best < BIG || !in) { g[(size_t)v * s.W + xx] = best; break; } }
      for (int v = 0; v < H2; v++) for (int u = 0; u < W2; u++) { int best = INT32_MAX; for (int k = 0;; k++) { int a = u / 2 - k, b = (u + 1) / 2 + k; int da = u - 2 * a; if ((L)da * da >= best || (a < 0 && b >= s.W)) break; if (a >= 0) { int q = g[(size_t)v * s.W + a]; if (q < BIG) best = min(best, q * q + da * da); } if (b < s.W) { int q = g[(size_t)v * s.W + b], db = 2 * b - u; if (q < BIG) best = min(best, q * q + db * db); } } dt[(size_t)v * W2 + u] = best; } }
    vector<Ed> C; for (int a = 0; a < n; a++) for (int b = a + 1; b < n; b++) { int d = D(s, a, b); if (d > T2) continue; if (dt[(size_t)(s.y[a] + s.y[b]) * W2 + s.x[a] + s.x[b]] < d) continue; Ed e{d, a, b}; if (!apparent(s, e, first(s, e))) C.push_back(e); }
    sort(C.begin(), C.end(), lt); info[0] = C.size(); vector<int> p(n); iota(p.begin(), p.end(), 0); auto fnd = [&](int a) { while (p[a] != a) a = p[a] = p[p[a]]; return a; };
    vector<Ed> Q; *n0 = 0; for (auto& e : C) { int a = fnd(e.a), b = fnd(e.b); if (a != b) { p[a] = b; h0[(*n0)++] = sqrtf((float)e.d); } else Q.push_back(e); }
    unordered_map<L, int> piv; vector<vector<Ed>> V; int m = 0; L adds = 0; const L N3 = (L)n * n * n; auto ek = [&](const Ed& e) { return (L)e.a * n + e.b; };
    vector<int> sq(T2 + 1); for (int i = 0, r = 0; i <= T2; i++) { while ((r + 1) * (r + 1) <= i) r++; sq[i] = r; }
    vector<Tri> h; auto push = [&](const Tri& t) { h.push_back(t); push_heap(h.begin(), h.end(), greater<Tri>()); }; auto pop = [&]() { pop_heap(h.begin(), h.end(), greater<Tri>()); h.pop_back(); };
    auto shell = [&](const Ed& e, int lo, int hi, const Tri& mn) {                             // cofacets with lo < diameter^2 <= hi, not before mn
        int ax = s.x[e.a], ay = s.y[e.a], bx = s.x[e.b], by = s.y[e.b]; bool all = e.d > lo; int r = sq[hi];
        for (int yy = max({0, ay - r, by - r}); yy <= min({s.H - 1, ay + r, by + r}); yy++) { int p = (yy - ay) * (yy - ay), q = (yy - by) * (yy - by), x0 = max({0, ax - sq[hi - p], bx - sq[hi - q]}), x1 = min({s.W - 1, ax + sq[hi - p], bx + sq[hi - q]}); if (x0 > x1) continue;
            int c0 = 1, c1 = 0; if (!all && p <= lo && q <= lo) { c0 = max(ax - sq[lo - p], bx - sq[lo - q]); c1 = min(ax + sq[lo - p], bx + sq[lo - q]); } const int* row = &s.id[(size_t)yy * s.W];
            for (int xx = x0; xx <= x1; xx++) { if (c0 <= c1 && xx == max(c0, x0)) { xx = c1; continue; } int w = row[xx]; if (w < 0 || w == e.a || w == e.b) continue; int g = p + (xx - ax) * (xx - ax), k = q + (xx - bx) * (xx - bx), d = max({g, k, e.d}); Tri t{d, key(s, e.a, e.b, w) + ((g == d) + (k == d) + (e.d == d)) * N3}; if (!(mn > t)) push(t); } } };
    auto odd = [&](vector<Ed>& v) { sort(v.begin(), v.end(), [&](const Ed& a, const Ed& b) { return ek(a) < ek(b); }); size_t o = 0; for (size_t j = 0; j < v.size();) { size_t k = j; while (k < v.size() && ek(v[k]) == ek(v[j])) k++; if ((k - j) & 1) v[o++] = v[j]; j = k; } v.resize(o); };
    for (int i = (int)Q.size() - 1; i >= 0; i--) { Ed e0 = Q[i]; h.clear(); vector<Ed> v{e0}; adds++; int lev = min(T2, max(e0.d + 8, (int)(e0.d * 1.2))); Tri t{0, 0}; shell(e0, e0.d - 1, lev, t); bool done = false;
        for (;;) { bool ok = false; while (!h.empty()) { t = h.front(); pop(); if (!h.empty() && h.front() == t) { pop(); continue; } ok = true; break; }
            if (!ok) { if (lev >= T2) break; int nl = min(T2, max(lev + 8, (int)(lev * 1.12))); odd(v); Tri z{0, 0}; for (auto& e : v) shell(e, lev, nl, z); lev = nl; continue; }
            // what is added has nothing left before t: only its cofacets from t on are read, up to the present level
            auto it = piv.find(t.k); if (it != piv.end()) { push(t); for (auto& e : V[it->second]) { v.push_back(e); adds++; shell(e, t.d - 1, lev, t); } continue; }
            Ed l = last(s, t); if (l.d == t.d && !(l.a == e0.a && l.b == e0.b) && first(s, l) == t) { push(t); v.push_back(l); adds++; shell(l, t.d - 1, lev, t); continue; }
            done = true; break; }
        if (done) { odd(v); piv[t.k] = V.size(); V.push_back(v); if (t.d > e0.d) { if (m >= cap) return -1; h1[2 * m] = sqrtf((float)e0.d); h1[2 * m + 1] = sqrtf((float)t.d); m++; } } }
    info[1] = adds; info[2] = Q.size(); return m;
}
'''); subprocess.run(["g++", "-O3", "-march=native", "-shared", "-fPIC", "-o", SRC + "/src/rips2d.so", SRC + "/src/rips2d.cpp"], check=True)
open(SRC + "/src/ph_exact.py", "w").write('''import numpy as np, ctypes, os
from tda_features import _descriptors
def bars(points, me=100.0):
    P = np.asarray(points); Q = np.ascontiguousarray(np.rint(P), np.int32); assert (Q == P).all(); n = len(Q); c = ctypes; p = lambda x, t: x.ctypes.data_as(c.POINTER(t)); L = c.CDLL(os.path.dirname(os.path.abspath(__file__)) + "/rips2d.so")
    a = np.zeros(n, np.float32); b = np.zeros((8 * n + 10, 2), np.float32); i = np.zeros(3, np.int64); k = c.c_int(); m = L.rips2d(p(Q, c.c_int32), n, c.c_double(me), 0, p(a, c.c_float), c.byref(k), p(b, c.c_float), len(b), p(i, c.c_int64)); assert m >= 0, m
    return a[:k.value], b[:m, 1] - b[:m, 0]
def old(points, me=100.0):
    from ripser import ripser
    return [(b[:, 1] - b[:, 0])[np.isfinite(b[:, 1])] for b in ripser(np.asarray(points, np.float32), maxdim=1, thresh=me)["dgms"][:2]]
def extract(points, th=0.05, me=100.0, f=bars):
    """The six published numbers, from the same Vietoris-Rips persistence computed with little memory: the published way, then Ripser, ran out of memory on real photos."""
    return np.zeros(6, np.float32) if len(points) < 3 else np.concatenate([_descriptors(np.sort(b).astype(np.float32), threshold=th) for b in f(points, me=me)]).astype(np.float32)
'''); from ph_exact import extract, old; published = extract_tda_features; extract_tda_features = extract
def same_ph(): r = np.random.default_rng(1); return max(float(np.abs(published(p) - extract(p)).max()) for p in [np.unique(np.rint(r.normal(150, 45, (n, 2))), axis=0).astype(np.float32) for n in (40, 100, 200, 300, 400)])
print("largest difference between the two ways to compute the topology:", same_ph(), flush=True)
PYG = gm.SAGEConv; gm.SAGEConv = Dense
def mat(A): A = torch.tensor(A.toarray()).float(); return A / A.sum(1, keepdim=True).clamp(min=1)
def same():
    r = np.random.default_rng(0); a = np.triu(r.random((60, 60)) < .2, 1); a = a | a.T; import scipy.sparse as sp; A = sp.csr_matrix(a.astype(np.float32)); x = torch.tensor(r.normal(size=(60, 1542))).float(); d = Dense(1542, 256, aggr="mean"); p = PYG(1542, 256, aggr="mean"); p.load_state_dict(d.state_dict()); return float((d(x, mat(A)) - p(x, torch.tensor(to_edge_index(A)))).abs().max())
print("largest difference between the two ways to compute the layer:", same())
SEEDS = int(os.environ.get("E10_SEEDS", 5)); B = int(os.environ.get("E10_B", 2000)); GATE = .02; HOSP = ["Messidor-2", "IDRiD", "DDR", "APTOS"]
Z = {os.path.basename(f)[:-4]: f for f in glob.glob(f"{IN}/**/maps_part*.zip", recursive=True)}; R = pd.concat([pd.read_csv(f, dtype={"key": str, "id": str, "patient": str}).assign(zip=Z[os.path.basename(f)[:-4]]) for f in sorted(glob.glob(f"{IN}/**/maps_part*.csv", recursive=True))], ignore_index=True); R = R[R.source.isin(HOSP)].reset_index(drop=True); R["patient"] = R.source + "_" + R.patient.fillna(R.key); y = R.y.values.astype(np.int64); print("images", len(R), R.groupby(["source", "y"]).size().to_dict(), flush=True)
def one(zf, k):
    cv2.setNumThreads(1)
    with zipfile.ZipFile(zf) as z: im = cv2.imdecode(np.frombuffer(z.read(f"{k}_i.jpg"), np.uint8), 1)
    p = preprocess_fundus(im); b = get_branch_points(extract_skeleton(p)); return p, len(b), extract_tda_features(b)
t = time.time(); print("one image", one(R.zip[0], R.key[0])[1:], round(time.time() - t, 1), "s", flush=True)
def pts(zf, k):
    cv2.setNumThreads(1)
    with zipfile.ZipFile(zf) as z: im = cv2.imdecode(np.frombuffer(z.read(f"{k}_i.jpg"), np.uint8), 1)
    p = preprocess_fundus(im); return p, get_branch_points(extract_skeleton(p))
F = Parallel(n_jobs=os.cpu_count(), batch_size=8)(delayed(pts)(a, b) for a, b in zip(R.zip, R.key)); P = [f[0] for f in F]; BP = [f[1] for f in F]; NP = np.array([len(b) for b in BP]); print("points per image", np.percentile(NP, [0, 5, 25, 50, 75, 95, 99, 100]), "| over 6000, 12000, 16000:", *[int((NP > n).sum()) for n in (6000, 12000, 16000)], f"| {(time.time() - T0) / 60:.1f} min", flush=True)
ck = np.random.default_rng(2).permutation(np.where((NP > 2) & (NP < 2500))[0])[:200]; o = np.array(Parallel(n_jobs=2)(delayed(extract)(BP[i], f=old) for i in ck)); n = np.array([extract(BP[i]) for i in ck]); print(f"real photos checked against Ripser: {len(ck)}, largest relative difference {float((np.abs(o - n) / np.maximum(1, np.abs(o))).max()):.2e}", flush=True); assert np.allclose(o, n, rtol=1e-3, atol=1.5)
T = np.zeros((len(R), 6), np.float32)
for ix in np.array_split(np.argsort(NP, kind="stable"), 10): T[ix] = Parallel(n_jobs=os.cpu_count(), batch_size=1)(delayed(extract)(BP[i]) for i in ix); np.savez_compressed(f"{OUT}/e10_topology.npz", key=R.key.values.astype("U12"), T=T, n=NP); print(f"topology of photos up to {NP[ix].max()} points done | {(time.time() - T0) / 60:.1f} min", flush=True)
print("topology zero rows", int((T == 0).all(1).sum()), flush=True)
torch.manual_seed(0); C = extract_cnn_features(P, y.tolist(), pretrained=not LOC, num_workers=2, device="cpu"); np.savez_compressed(f"{OUT}/e10_feat.npz", key=R.key.values.astype("U12"), C=C, T=T); print("network numbers", C.shape, f"| {(time.time() - T0) / 60:.1f} min", flush=True)
def shuf(ix, seed): r = np.random.default_rng(seed); Q = T.copy(); [Q.__setitem__(i, T[r.permutation(i)]) for i in [np.where((R.source.values == h) & np.isin(np.arange(len(R)), ix))[0] for h in HOSP] if len(i)]; return Q
VAR = {"CNN only": (0, 0, 0), "CNN + topology": (1, 0, 0), "CNN + graph": (0, 1, 0), "Full published method": (1, 1, 0), "Full method, topology of other eyes": (1, 1, 1)}
def fit(ix, tr, te, v, seed):
    """Settings of the public code; the graph holds the unlabelled test photos too, as published. ix: all photos of the graph; tr, te: positions in ix."""
    gm.SAGEConv = Dense; torch.set_num_threads(1); top, gr, sh = VAR[v]; X, Q = C[ix], (shuf(ix, 100 + seed) if sh else T)[ix]; torch.manual_seed(seed); N = np.concatenate([X, Q], 1) if top else X; A = build_population_graph(X, Q)[0] if gr else None; E = mat(A) if gr else torch.zeros(1)
    r = np.random.default_rng(seed); g = R.patient.values[ix][tr]; u = r.permutation(np.unique(g)); va = np.isin(g, u[:max(1, int(.125 * len(u)))]); yy = y[ix]; m = build_model(use_tda=bool(top), use_graph=bool(gr)); m, _ = train_one_fold(m, torch.tensor(N).float(), E, torch.tensor(yy), tr[~va], tr[va], compute_class_weights(yy[tr[~va]])); m.eval()
    with torch.no_grad(): p = torch.softmax(m(torch.tensor(N).float(), E), 1).numpy()[te]
    return p[:, 4] / (p[:, 3] + p[:, 4] + 1e-12), (A.nnz / len(ix) / (len(ix) - 1) if gr else np.nan)
J = []; al = np.arange(len(R)); S = R.source.values
for h in HOSP:
    ix = np.where(S == h)[0]
    for s in range(SEEDS):
        for v in VAR:
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=42 + s).split(ix, y[ix]): J.append(("inside", h, v, s, ix, tr, te))
            J.append(("unseen", h, v, s, al, np.where(S != h)[0], ix))
t = time.time(); fit(*J[5][4:7], "CNN only", 0); print("fits", len(J), "| one", round(time.time() - t, 1), "s", flush=True)
O = Parallel(n_jobs=os.cpu_count())(delayed(fit)(a, tr, te, v, 42 + s) for _, _, v, s, a, tr, te in J); D = {}; G = {}
for (m, h, v, s, a, tr, te), (p, d) in zip(J, O): D.setdefault((m, v), np.zeros((SEEDS, len(R))))[s, a[te]] = p; G.setdefault((m, v), []).append(d)
print("share of possible links in the graph:", {f"{k[0]}, {k[1]}": round(float(np.mean(x)), 3) for k, x in G.items() if np.isfinite(x).all()}, f"| {(time.time() - T0) / 60:.1f} min")
def auc(yy, s): return roc_auc_score(yy == 4, s)
IX = {h: np.where(S == h)[0] for h in HOSP}; GR = {h: list(pd.Series(range(len(i))).groupby(R.patient.values[i]).apply(np.array)) for h, i in IX.items()}; rg = np.random.default_rng(10); BT = {h: [np.concatenate([GR[h][k] for k in rg.integers(len(GR[h]), size=len(GR[h]))]) for _ in range(B)] for h in HOSP}; Q = {}
from scipy.stats import rankdata
def fa(yy, s): n = (yy == 4).sum(); k = len(yy) - n; return (rankdata(s)[yy == 4].sum() - n * (n + 1) / 2) / (n * k) if n * k else np.nan
def bt(k, h):
    i = IX[h]; Y = y[i]; W = D[k][:, i]; return np.array([np.mean([fa(Y[b], w[b]) for w in W]) for b in [np.arange(len(i))] + BT[h]])                                                          # mean AUROC of the seeds; first value = estimate
K = [(k, h) for k in D for h in HOSP]; q = dict(zip(K, Parallel(n_jobs=os.cpu_count())(delayed(bt)(*a) for a in K))); Q = {k: np.nanmean([q[k, h] for h in HOSP], 0) for k in D}; ci = lambda a: f"{a[0]:.3f} [{np.nanpercentile(a[1:], 2.5):.3f}, {np.nanpercentile(a[1:], 97.5):.3f}]"; res = []
for m in ("inside", "unseen"):
    print(f"\nTest hospital {'also used for training (5 folds)' if m == 'inside' else 'never used for training'}: mean AUROC | " + " ".join(HOSP))
    for v in VAR: print(f"  {v:38s} {ci(Q[m, v])} | " + " ".join(f"{q[(m, v), h][0]:.3f}" for h in HOSP)); res.append(dict(test=m, version=v, auroc=Q[m, v][0], lo=np.nanpercentile(Q[m, v][1:], 2.5), hi=np.nanpercentile(Q[m, v][1:], 97.5), **{h: q[(m, v), h][0] for h in HOSP}))
f = "Full published method"; H = []
for m in ("unseen", "inside"):
    for b in ("CNN only", "Full method, topology of other eyes"): d = Q[m, f] - Q[m, b]; H.append((m, b, d, min(1, 2 * (1 + min((d[1:] <= 0).sum(), (d[1:] >= 0).sum())) / (B + 1))))
print("\nPlanned comparisons, full published method minus:")
for m in ("unseen", "inside"):
    h = sorted([x for x in H if x[0] == m], key=lambda x: x[3]); run = 0
    for i, (_, b, d, p) in enumerate(h): run = max(run, min(1, p * (2 - i))); print(f"  {m}: {b:38s} {ci(d)}  Holm p = {run:.3f}  {'PASS' if d[0] >= GATE and run < .05 else 'not passed'}"); res.append(dict(test=m, version="full minus " + b, auroc=d[0], lo=np.nanpercentile(d[1:], 2.5), hi=np.nanpercentile(d[1:], 97.5), holm=run))
for m in ("unseen", "inside"): print(f"  described, {m}: CNN + topology minus CNN only {ci(Q[m, 'CNN + topology'] - Q[m, 'CNN only'])} | CNN + graph minus CNN only {ci(Q[m, 'CNN + graph'] - Q[m, 'CNN only'])}")
pd.DataFrame(res).to_csv(f"{OUT}/e10_table.csv", index=False); np.savez_compressed(f"{OUT}/e10_scores.npz", key=R.key.values.astype("U12"), **{f"{a}|{b}": v for (a, b), v in D.items()}); print("E10 DONE", round((time.time() - T0) / 60, 1), "min")
