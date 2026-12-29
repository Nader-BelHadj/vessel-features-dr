# Paper 2, Experiment 10, added check (description only, planned after the result of Experiment 10): the published code gives the six topology numbers to the classifier without rescaling (values of up to several thousand next to image features).
# Here they are standardised with the training photographs; nothing else changes. The graph is the published one. Same folds, seeds and bootstrap as Experiment 10; "CNN only" and the published versions are read from its saved scores.
import os, glob
IN = os.environ.get("E4_IN", "/kaggle/input"); one = lambda n: glob.glob(f"{IN}/**/{n}", recursive=True)[0]; src = open(one("e10.py")).read(); exec(src[:src.index("def one(zf, k):")])
Z0 = np.load([f for f in glob.glob(f"{IN}/**/e10_feat.npz", recursive=True)][0], allow_pickle=True); assert (Z0["key"].astype(str) == R.key.values.astype(str)).all(); C, T = Z0["C"], Z0["T"]; old = np.load([f for f in glob.glob(f"{IN}/**/e10_scores.npz", recursive=True)][0], allow_pickle=True); assert (old["key"].astype(str) == R.key.values.astype(str)).all()
part = src[src.index("def shuf(ix, seed):"):src.index("J = []; al =")]; a = "N = np.concatenate([X, Q], 1) if top else X"; assert part.count(a) == 1
exec(part.replace(a, "md, sd = Q[tr].mean(0), Q[tr].std(0) + 1e-9; N = np.concatenate([X, ((Q - md) / sd).clip(-6, 6).astype(np.float32)], 1) if top else X"))
VAR = {"CNN + topology": (1, 0, 0), "Full published method": (1, 1, 0), "Full method, topology of other eyes": (1, 1, 1)}; J = []; al = np.arange(len(R)); S = R.source.values
for h in HOSP:
    ix = np.where(S == h)[0]
    for s in range(SEEDS):
        for v in VAR:
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=42 + s).split(ix, y[ix]): J.append(("inside", h, v, s, ix, tr, te))
            J.append(("unseen", h, v, s, al, np.where(S != h)[0], ix))
print("fits", len(J), flush=True); O = Parallel(n_jobs=os.cpu_count())(delayed(fit)(a, tr, te, v, 42 + s) for _, _, v, s, a, tr, te in J); D = {(m, k): old[f"{m}|{k}"] for m in ("inside", "unseen") for k in ("CNN only", "CNN + topology", "CNN + graph", "Full published method", "Full method, topology of other eyes")}
for (m, h, v, s, a, tr, te), (p, _) in zip(J, O): D.setdefault((m, v + ", rescaled"), np.zeros((SEEDS, len(R))))[s, a[te]] = p
exec(src[src.index("def auc(yy, s):"):src.index('for m in ("inside", "unseen"):')]); f = "Full published method"; o = "Full method, topology of other eyes"; t = "CNN + topology"; r_ = ", rescaled"
for m in ("unseen", "inside"):
    print("\n" + m, "| " + " ".join(HOSP)); [print(f"  {k[1]:48s} {ci(Q[k])} | " + " ".join(f"{q[k, h][0]:.3f}" for h in HOSP)) for k in D if k[0] == m]
    for x, z in ((f + r_, "CNN only"), (f + r_, o + r_), (f + r_, "CNN + graph"), (f + r_, f), (t + r_, "CNN only"), (t + r_, t)): print(f"    {x} minus {z}: {ci(Q[m, x] - Q[m, z])}")
print("size of the inputs: image features SD", np.round(C.std(), 3), "| topology SD", np.round(T.std(0), 1).tolist()); np.savez_compressed(f"{OUT}/e16_scores.npz", key=np.array(R.key.tolist()), **{f"{a}|{b}": v for (a, b), v in D.items()}); print("E16 DONE", round((time.time() - T0) / 60, 1), "min")
