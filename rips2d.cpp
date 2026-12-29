// Exact Vietoris-Rips persistence (H0, H1; coefficients mod 2) of distinct integer points in the plane, small memory.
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
