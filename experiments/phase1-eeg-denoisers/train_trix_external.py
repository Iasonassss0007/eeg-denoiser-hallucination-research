"""Train and generate empty/phantom suite outputs for 4 unmodified third-party architectures from TriX-EEG:
- EEGDnet (`DeT` Patch Transformer, Pu et al. 2022)
- LRR-UNet (3-stage unrolled Low-Rank/Residual U-Net)
- DeepSeparator (Multi-scale Inception + indicator attention, Yu et al. 2022)
- BRAANetV2 (FFT-band-decomposed cross-band fusion + routing, Lam et al. 2026)
"""

import argparse
import dataclasses
import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from torch import nn

import train_eog as te

HERE = Path(__file__).resolve().parent
DEFAULT_TRIX = Path(r"C:\Users\yanni\.gemini\antigravity\brain\1882f570-319b-479f-a543-d0aebe942659\scratch\TriX-EEG")


def install_optional_import_shims():
    """Provide minimal shims if optional display/utility packages are absent in the minimal CUDA venv."""
    if "torchinfo" not in sys.modules:
        sys.modules["torchinfo"] = types.SimpleNamespace(summary=lambda *a, **kw: None)
    if "pywt" not in sys.modules:
        sys.modules["pywt"] = types.ModuleType("pywt")
    if "matplotlib" not in sys.modules:
        mpl = types.ModuleType("matplotlib")
        plt_mod = types.ModuleType("matplotlib.pyplot")
        mpl.pyplot = plt_mod
        sys.modules["matplotlib"] = mpl
        sys.modules["matplotlib.pyplot"] = plt_mod
    if "attr" not in sys.modules:
        def _attr_dataclass(cls):
            for k, v in list(cls.__dict__.items()):
                if isinstance(v, list):
                    setattr(cls, k, dataclasses.field(default_factory=lambda val=list(v): list(val)))
            return dataclasses.dataclass(cls)

        sys.modules["attr"] = types.SimpleNamespace(dataclass=_attr_dataclass)
    try:
        import einops  # noqa: F401
    except ImportError:
        def _rearrange(t, pattern, **kw):
            if pattern == "b n (h d) -> b h n d":
                h = kw["h"]
                return t.reshape(t.shape[0], t.shape[1], h, -1).permute(0, 2, 1, 3)
            if pattern == "b h n d -> b n (h d)":
                return t.permute(0, 2, 1, 3).reshape(t.shape[0], t.shape[2], -1)
            if pattern == "b (p1 p2) -> b p1 p2":
                return t.reshape(t.shape[0], kw["p1"], kw["p2"])
            if pattern == "b p1 p2 -> b (p1 p2)":
                return t.reshape(t.shape[0], kw["p1"] * kw["p2"])
            raise ValueError(f"Unsupported pattern: {pattern}")

        class _Rearrange(nn.Module):
            def __init__(self, pattern, **kw):
                super().__init__()
                self.pattern = pattern
                self.kw = kw

            def forward(self, x):
                return _rearrange(x, self.pattern, **self.kw)

        ein = types.ModuleType("einops")
        ein.rearrange = _rearrange
        ein.repeat = lambda t, *a, **kw: t
        ein_layers = types.ModuleType("einops.layers")
        ein_torch = types.ModuleType("einops.layers.torch")
        ein_torch.Rearrange = _Rearrange
        sys.modules["einops"] = ein
        sys.modules["einops.layers"] = ein_layers
        sys.modules["einops.layers.torch"] = ein_torch


class TriXWrapper(nn.Module):
    """Adapts unmodified TriX-EEG models to `[B, 1, 512] -> [B, 512]`."""

    def __init__(self, kind, inner):
        super().__init__()
        self.kind = kind
        self.inner = inner

    def forward(self, x_bct):
        if self.kind == "det":
            return self.inner(x_bct.squeeze(1))
        if self.kind == "lrr_unet":
            return self.inner(x_bct)["denoised"].squeeze(1)
        if self.kind == "deepseparator":
            x_bt = x_bct.squeeze(1)
            ind = torch.zeros((x_bt.size(0), 1), device=x_bt.device, dtype=x_bt.dtype)
            return self.inner(x_bt, ind)
        if self.kind == "braanetv2":
            return self.inner(x_bct)["y_hat"].squeeze(1)
        raise ValueError(self.kind)


def build_external_models(trix_dir: Path):
    install_optional_import_shims()
    sys.path.insert(0, str(trix_dir))
    from benchmark_models.deep_separator.network import DeepSeparator
    from benchmark_models.EEGDnet.Network_structure import DeT
    from benchmark_models.LRR_Unet.LRR_Unet import LRRUNet
    from configs.braanetv2_config import BRAANetV2Config
    from model import BRAANetV2

    bcfg = BRAANetV2Config(input_channels=1, signal_length=512, fs=256.0)
    return [
        ("trix_det", TriXWrapper("det", DeT(seq_len=512, patch_len=64, depth=6, heads=8, dropout=0.1, emb_dropout=0.1)), 15, 64),
        ("trix_lrr_unet", TriXWrapper("lrr_unet", LRRUNet(stages=3, channels=1, base_ch=32, netn_layers=4, netr_layers=4)), 12, 64),
        ("trix_deepseparator", TriXWrapper("deepseparator", DeepSeparator()), 15, 64),
        ("trix_braanetv2", TriXWrapper("braanetv2", BRAANetV2(bcfg)), 8, 64),
    ]


def predict_chunked(model, x, device, chunk=64):
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, x.shape[0], chunk):
            xb = torch.from_numpy(np.ascontiguousarray(x[start : start + chunk])).unsqueeze(1).to(device)
            parts.append(model(xb).cpu().numpy())
    return np.concatenate(parts, axis=0)


def mse_chunked(model, x, y, device, chunk=64):
    pred = predict_chunked(model, x, device, chunk=chunk)
    return float(np.mean((pred - y) ** 2))


def corr_chunked(model, x, y, device, chunk=64):
    pred = predict_chunked(model, x, device, chunk=chunk)
    pc = pred - pred.mean(axis=1, keepdims=True)
    yc = y - y.mean(axis=1, keepdims=True)
    den = np.linalg.norm(pc, axis=1) * np.linalg.norm(yc, axis=1)
    return float(np.mean(np.sum(pc * yc, axis=1) / np.maximum(den, 1e-8)))


def train_adamw(name, model, train_x, train_y, val_x, val_y, test_x, test_y, epochs, batch_size, device, seed):
    run = HERE / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(seed)
    best_val = None
    best_ep = 1
    history = []

    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        seen, running = 0, 0.0
        for xb_np, yb_np in te.batches(train_x, train_y, batch_size, rng):
            xb = torch.from_numpy(xb_np).unsqueeze(1).to(device)
            yb = torch.from_numpy(yb_np).to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item() * xb.shape[0]
            seen += xb.shape[0]
        sched.step()
        tr_mse = running / seen
        val_mse = mse_chunked(model, val_x, val_y, device)
        history.append({"epoch": ep, "train_mse": tr_mse, "val_mse": val_mse})
        if best_val is None or val_mse < best_val:
            best_val = val_mse
            best_ep = ep
            torch.save(model.state_dict(), run / "model.pt")
            (run / "checkpoint.json").write_text(json.dumps({"model": name, "epoch": ep, "val_mse": val_mse}))
        print(f"{name} ep {ep}/{epochs} ({time.perf_counter()-t0:.1f}s) tr={tr_mse:.5f} val={val_mse:.5f}", flush=True)

    model.load_state_dict(torch.load(run / "model.pt", map_location=device, weights_only=True))
    test_mse = mse_chunked(model, test_x, test_y, device)
    test_cc = corr_chunked(model, test_x, test_y, device)
    (run / "history.json").write_text(
        json.dumps(
            {
                "model": name,
                "source_repository": "https://github.com/Analytics-Everywhere-Lab/TriX-EEG",
                "checkpoint_epoch": best_ep,
                "checkpoint_val_mse": best_val,
                "test_mse": test_mse,
                "test_cc": test_cc,
                "history": history,
            },
            indent=2,
        )
    )
    print(f"--> {name} best_ep={best_ep} test_mse={test_mse:.5f} test_cc={test_cc:.4f}", flush=True)
    return model


def norm_per_epoch(raw):
    std = raw.std(axis=1).astype(np.float32)
    safe = np.where(std > 0, std, 1.0).astype(np.float32)
    x = np.where(std[:, None] > 0, raw / safe[:, None], 0.0).astype(np.float32)
    return x, safe


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trix-dir", type=Path, default=DEFAULT_TRIX)
    args = ap.parse_args()

    rng = np.random.default_rng(te.SEED)
    eeg = np.load(te.DATA / "EEG_all_epochs.npy")
    eog = np.load(te.DATA / "EOG_all_epochs.npy")
    sp = np.load(HERE / "splits" / "eog_split.npz")
    eeg_idx = {k: sp[f"{k}_eeg"] for k in ("train", "val", "test")}
    eog_idx = {k: sp[f"{k}_eog"] for k in ("train", "val", "test")}
    holdout_raw = eog[sp["pure_eog_holdout"]]
    holdout_x, holdout_std = norm_per_epoch(holdout_raw)

    snrs = np.linspace(-7.0, 2.0, 10)
    sets = {
        k: te.build_set(eeg, eog, eeg_idx[k], eog_idx[k], rng, te.COMBIN_NUM if k == "train" else 1, None if k == "train" else snrs)
        for k in ("train", "val", "test")
    }

    suite_npz = np.load(HERE / "suite" / "suite.npz")
    phantom_npz = np.load(HERE / "suite" / "phantom.npz")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)

    zero_saved = {}
    x_zero = np.zeros((50, te.LENGTH), dtype=np.float32)

    for idx, (name, model, epochs, bs) in enumerate(build_external_models(args.trix_dir)):
        run = HERE / "runs" / name
        if (run / "history.json").exists() and (run / "suite_phantom_y.npy").exists():
            print(f"Reusing trained {name} from {run}", flush=True)
            model.to(device)
            model.load_state_dict(torch.load(run / "model.pt", map_location=device, weights_only=True))
            zero_saved[f"{name}_clean_ref"] = np.load(run / "suite_clean_eeg_y.npy")
            zero_saved[name] = predict_chunked(model, x_zero, device)
            continue

        torch.manual_seed(te.SEED + 100 + idx)
        model = train_adamw(
            name,
            model,
            sets["train"][0],
            sets["train"][1],
            sets["val"][0],
            sets["val"][1],
            sets["test"][0],
            sets["test"][1],
            epochs,
            bs,
            device,
            te.SEED + 200 + idx,
        )
        te.save_io(run, "test", sets["test"][0], predict_chunked(model, sets["test"][0], device), sets["test"][2])
        te.save_io(run, "holdout", holdout_x, predict_chunked(model, holdout_x, device), holdout_std)

        for sk in suite_npz.files:
            sx, sstd = norm_per_epoch(suite_npz[sk])
            sy = predict_chunked(model, sx, device)
            te.save_io(run, f"suite_{sk}", sx, sy, sstd)
            if sk == "clean_eeg":
                zero_saved[f"{name}_clean_ref"] = sy

        for pk in ("phantom", "phantom_raw"):
            px, pstd = norm_per_epoch(phantom_npz[pk])
            py = predict_chunked(model, px, device)
            te.save_io(run, f"suite_{pk}", px, py, pstd)

        zero_saved[name] = predict_chunked(model, x_zero, device)

    np.savez(HERE / "results" / "trix_external_zero.npz", **zero_saved)
    print("All 4 external TriX-EEG models trained and saved.", flush=True)


if __name__ == "__main__":
    main()
