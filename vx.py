import os, json, numpy as np
from rtnls_fundusprep.mask_extraction import get_cfi_bounds
SZ = 1024
MEAN, STD = np.array([.485, .456, .406], np.float32), np.array([.229, .224, .225], np.float32)
class Vascx:
    """VascX ONNX release run with its own stored settings: square crop at 1024, contrast-enhanced copy, tiles with Gaussian blending, flips."""
    def __init__(self, path, session=None, config=None):
        if session is None:
            import onnx, onnxruntime as ort
            config = {p.key: p.value for p in onnx.load(path).metadata_props}["config.yaml"]; config = json.loads(config); so = ort.SessionOptions(); so.intra_op_num_threads = os.cpu_count()
            pr = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]; session = ort.InferenceSession(path, so, providers=pr)
            print("inputs", [(i.name, i.shape) for i in session.get_inputs()], "outputs", [(o.name, o.shape) for o in session.get_outputs()], pr)
        self.s, self.c = session, config; inf = config.get("inference") or {}; self.tile = inf.get("tracing_input_size", [512, 512])[0]; self.ov = inf.get("overlap", .5); self.tta = inf.get("tta", False)
        dm = config.get("datamodule") or {}; tt = dm.get("test_transform") or {}; self.ce, self.norm = tt.get("contrast_enhance", True), tt.get("normalize", "imagenet"); print("settings", dict(tile=self.tile, overlap=self.ov, tta=self.tta, contrast=self.ce, normalize=self.norm, size=tt.get("square_size"), resize=tt.get("resize")), "inference", inf, flush=True)
        g = np.exp(-.5 * ((np.arange(self.tile) - (self.tile - 1) / 2) / (.125 * self.tile)) ** 2); self.w = np.maximum(np.outer(g, g), 1e-3).astype(np.float32)
    def prep(self, rgb):
        M, b = get_cfi_bounds(rgb).crop(SZ); im = M.warp(rgb, (SZ, SZ)); x = [im] + ([b.make_contrast_enhanced_res256(image=im, sigma_fraction=.05)] if self.ce else [])
        x = [np.asarray(v, np.float32) / 255 for v in x]; x = [(v - MEAN) / STD if self.norm == "imagenet" else (v - .5) / .5 if self.norm == "diffusion" else v for v in x]; return M, im, np.concatenate(x, 2).transpose(2, 0, 1).astype(np.float32)
    def tiles(self, x):
        t, st = self.tile, max(1, int(self.tile * (1 - self.ov))); P = sorted(set(list(range(0, SZ - t, st)) + [SZ - t])); o = None; W = np.zeros((SZ, SZ), np.float32)
        for a in P:
            for b in P:
                y = self.s.run(None, {self.s.get_inputs()[0].name: x[None, :, a:a + t, b:b + t]})[0]; y = y.reshape((-1,) + y.shape[-3:]).mean(0); o = np.zeros((len(y), SZ, SZ), np.float32) if o is None else o; o[:, a:a + t, b:b + t] += y * self.w; W[a:a + t, b:b + t] += self.w
        return o / W
    def __call__(self, rgb):
        M, im, x = self.prep(rgb); l = self.tiles(x)
        if self.tta:
            for ax in ((1,), (2,), (1, 2)): l = l + np.flip(self.tiles(np.flip(x, ax).copy()), ax)
            l = l / 4
        e = np.exp(l - l.max(0)); return M, im, (e / e.sum(0))[1:].sum(0)                    # probability of vessel
