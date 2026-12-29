# Paper 2, Experiment 8, part B, step 2: three EfficientNet-B4 networks, severe (0) against proliferative (1), trained on all four hospitals with the settings of Experiment 4, then applied once to EyePACS. Nothing is tuned.
import os, sys, glob, json, time, zipfile, subprocess, math
import numpy as np, pandas as pd
IN, OUT = os.environ.get("E4_IN", "/kaggle/input"), os.environ.get("E4_OUT", "/kaggle/working"); LIM = float(os.environ.get("LIMIT_H", "1.8")); TINY = bool(int(os.environ.get("TINY", "0")))
CF = dict(net="efficientnet_b4.ra2_in1k", px=768, bs=8, epochs=12, lr=1e-4, wd=1e-2, warm=.08); HOLD = ["EyePACS"]; NF = 3
if TINY: CF.update(net="resnet10t", px=96, epochs=2)
def table():
    T = [pd.read_csv(f, dtype={"key": str, "id": str, "patient": str}).assign(zip=f.replace(".csv", ".zip")) for f in sorted(glob.glob(f"{IN}/**/maps_part*.csv", recursive=True) + glob.glob(os.environ.get("E4_EXTRA", "/kaggle/working/eye") + "/maps_part9.csv"))]
    return pd.concat(T, ignore_index=True).sort_values("key").reset_index(drop=True)
def folds(t, S):
    """Source images of a held-out hospital and their fold; grouped by patient, balanced over hospital and grade."""
    from sklearn.model_selection import StratifiedGroupKFold
    s = np.where(t.source != S)[0]; y = t.y.values[s] + 10 * pd.factorize(t.source.values[s])[0]; f = np.zeros(len(s), int)
    for k, (_, b) in enumerate(StratifiedGroupKFold(NF, shuffle=True, random_state=44).split(s, y, t.patient.values[s])): f[b] = k
    return s, f
def worker(gpu, njobs):
    import cv2, torch, timm, torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
    cv2.setNumThreads(0); T0 = float(os.environ["T0"]); dev = f"cuda:{gpu}" if torch.cuda.is_available() else "cpu"; t = table(); y = (t.y.values == 4).astype(np.float32); MU, SD = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1).to(dev), torch.tensor([.229, .224, .225]).view(1, 3, 1, 1).to(dev)
    class DS(Dataset):
        def __init__(s, idx, aug): s.i, s.a, s.z = idx, aug, {}
        def __len__(s): return len(s.i)
        def __getitem__(s, j):
            k = s.i[j]; f = t.zip[k]; z = s.z.setdefault(f, None) or zipfile.ZipFile(f); s.z[f] = z; im = cv2.imdecode(np.frombuffer(z.read(f"{t.key[k]}_i.jpg"), np.uint8), 1)[..., ::-1]; p = CF["px"]
            if s.a:
                r = np.random.default_rng(torch.randint(0, 2 ** 31, (1,)).item()); M = cv2.getRotationMatrix2D((im.shape[1] / 2, im.shape[0] / 2), r.uniform(0, 360), p / im.shape[0] * r.uniform(1, 1.12)); M[:, 2] += p / 2 - im.shape[0] / 2; im = cv2.warpAffine(im, M, (p, p), flags=cv2.INTER_LINEAR)
                if r.random() < .5: im = im[:, ::-1]
                g = im.astype(np.float32) * r.uniform(.8, 1.2) * r.uniform(.93, 1.07, 3); m = g.mean(); im = np.clip((g - m) * r.uniform(.8, 1.2) + m, 0, 255).astype(np.uint8)
            elif im.shape[0] != p: im = cv2.resize(im, (p, p), interpolation=cv2.INTER_AREA)
            return torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1), y[k]
    nz = lambda x: (x.to(dev, non_blocking=True).float() / 255 - MU) / SD; AC = lambda: torch.autocast(dev.split(":")[0], dtype=torch.float16 if dev != "cpu" else torch.bfloat16)
    def predict(m, idx):
        m.eval(); o = []
        with torch.inference_mode():
            for x, _ in DataLoader(DS(idx, False), CF["bs"] * 2, num_workers=2):
                x = nz(x)
                l = sum(m(v).float()[:, 0] for v in (x, x.flip(3), x.flip(2), x.flip(2, 3))) / 4                                        # full precision: half precision gave invalid scores in the first run
                o.append(l.cpu().numpy())
        return np.concatenate(o)
    J = [(S, k) for S in HOLD for k in range(NF)][gpu::njobs]; last = 0
    for S, k in J:
        fn = f"{OUT}/e4b4_{S}_{k}.npz"
        if os.path.exists(fn): continue
        if (time.time() - T0) / 3600 + 1.15 * last > LIM: print(f"gpu {gpu}: time limit before {S} fold {k}", flush=True); break
        t1 = time.time(); s, f = folds(t, S); tr, va, te = s[f != k], s[f == k], np.where(t.source == S)[0]; torch.manual_seed(440 + k); torch.backends.cudnn.benchmark = True
        g = t.y.values[tr] + 10 * pd.factorize(t.source.values[tr])[0]; w = 1 / np.sqrt(np.unique(g, return_counts=True)[1])[np.unique(g, return_inverse=True)[1]]                           # square-root balancing over hospital and grade
        L = DataLoader(DS(tr, True), CF["bs"], sampler=WeightedRandomSampler(torch.as_tensor(w), len(tr), replacement=True), num_workers=2, drop_last=True, pin_memory=dev != "cpu", persistent_workers=True)
        m = timm.create_model(CF["net"], pretrained=not TINY, num_classes=1, drop_rate=.3).to(dev).to(memory_format=torch.channels_last); N = CF["epochs"] * len(L); opt = torch.optim.AdamW(m.parameters(), lr=CF["lr"], weight_decay=CF["wd"])
        sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1, (i + 1) / (CF["warm"] * N)) * .5 * (1 + math.cos(math.pi * i / N))); sc = torch.amp.GradScaler(enabled=dev != "cpu"); bf = [b for b in m.buffers() if b.is_floating_point()]; keep = [b.clone() for b in bf]; bad = 0
        for ep in range(CF["epochs"]):
            m.train(); a = []
            for x, b in L:
                with AC(): l = F.binary_cross_entropy_with_logits(m(nz(x).to(memory_format=torch.channels_last)).float()[:, 0], b.to(dev))
                if TINY and ep == 0 and len(a) == 3 and not bad: l = l * float("nan"); bf[0].fill_(float("nan"))
                if not torch.isfinite(l): torch._foreach_copy_(bf, keep); opt.zero_grad(set_to_none=True); sch.step(); bad += 1; continue      # a batch that overflows is skipped and its running averages are undone
                torch._foreach_copy_(keep, bf)
                opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.unscale_(opt); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); sc.step(opt); sc.update(); sch.step(); a.append(l.item())
            if ep == 0: assert np.isfinite(predict(m, va[:16])).all(), "invalid scores after the first epoch"
            if ep in (0, 5, CF["epochs"] - 1): print(f"[{(time.time() - T0) / 60:6.1f} min] gpu {gpu} without {S} fold {k} epoch {ep} loss {np.mean(a):.3f} skipped batches {bad}", flush=True)
        v, h = predict(m, va), predict(m, te); assert np.isfinite(v).all() and np.isfinite(h).all(), "invalid scores"; np.savez(fn, va=np.array(list(t.key.iloc[va]), dtype="U8"), va_s=v, te=np.array(list(t.key.iloc[te]), dtype="U8"), te_s=h); torch.save({n: w.half().cpu() if w.is_floating_point() else w.cpu() for n, w in m.state_dict().items()}, fn.replace(".npz", ".pt")); last = (time.time() - t1) / 3600
        from sklearn.metrics import roc_auc_score; print(f"[{(time.time() - T0) / 60:6.1f} min] saved: without {S} fold {k}; training hospitals, held-out fold AUROC {roc_auc_score(y[va], v):.3f}; {last * 60:.0f} min", flush=True)      # the score on the unseen hospital is not printed here
        del m, opt, L
if __name__ == "__main__":
    if len(sys.argv) > 1: worker(int(sys.argv[1]), int(sys.argv[2])); sys.exit()
    import torch; n = max(1, torch.cuda.device_count()); t = table(); print("GPUs", n, "| images", len(t), t.groupby(["source", "y"]).size().to_dict(), flush=True); assert t.key.is_unique and (TINY or ((t.source != "EyePACS").sum() == 1854 and (t.source == "EyePACS").sum() >= 1500 and n == 2))
    e = dict(os.environ, T0=str(time.time())); P = [subprocess.Popen([sys.executable, "-u", __file__, str(g), str(n)], env=e) for g in range(n)]; print("exit codes", [p.wait() for p in P]); print("networks saved:", len(glob.glob(f"{OUT}/e4b4_*.npz")), "of", len(HOLD) * NF)
