import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models import SimpleCNN

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "eegdenoisenet"
OUT = Path(__file__).resolve().parent
SEED = 20261127
HOLDOUT_COUNT = 680
TRAIN_PER = 0.8
COMBIN_NUM = 10
EPOCHS = 50
BATCH_SIZE = 40
LR = 5e-5
LENGTH = 512


def mix_raw(eeg, noise, snr_db):
    snr_lin = 10 ** (0.1 * np.asarray(snr_db, dtype=np.float64))
    rms_eeg = np.sqrt(np.mean(eeg * eeg, axis=1))
    rms_noise = np.sqrt(np.mean(noise * noise, axis=1))
    scale = rms_eeg / (rms_noise * snr_lin)
    noisy = eeg + noise * scale[:, None]
    std = np.std(noisy, axis=1).astype(np.float32)
    return noisy.astype(np.float32), eeg.astype(np.float32), std


def eog_split(n_eog, rng):
    order = rng.permutation(n_eog)
    holdout = np.sort(order[:HOLDOUT_COUNT])
    usable = order[HOLDOUT_COUNT:]
    n = usable.shape[0]
    train_n = int(round(TRAIN_PER * n))
    val_n = int(round((n - train_n) / 2))
    return {
        "holdout": holdout,
        "train": np.sort(usable[:train_n]),
        "val": np.sort(usable[train_n : train_n + val_n]),
        "test": np.sort(usable[train_n + val_n :]),
    }


def load_eeg_split():
    raw = json.loads((OUT / "splits.json").read_text(encoding="utf-8"))
    return {name: np.asarray(raw["EEG"][name], dtype=np.int64) for name in ("train", "val", "test")}


def build_set_raw(eeg, eog, eeg_index, eog_index, rng, combin_num, fixed_snrs):
    eeg_part = eeg[eeg_index]
    eog_part = eog[eog_index]
    xs, ys, ss = [], [], []
    if fixed_snrs is None:
        for _ in range(combin_num):
            e_perm = rng.permutation(eeg_part.shape[0])
            n_pick = rng.integers(0, eog_part.shape[0], size=eeg_part.shape[0])
            snr = rng.uniform(-7.0, 2.0, size=eeg_part.shape[0])
            x, y, std = mix_raw(eeg_part[e_perm], eog_part[n_pick], snr)
            xs.append(x)
            ys.append(y)
            ss.append(std)
    else:
        n_pick = rng.integers(0, eog_part.shape[0], size=eeg_part.shape[0])
        for snr in fixed_snrs:
            x, y, std = mix_raw(eeg_part, eog_part[n_pick], np.full(eeg_part.shape[0], snr))
            xs.append(x)
            ys.append(y)
            ss.append(std)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ss)


def batches(x, y, batch_size, rng):
    order = rng.permutation(x.shape[0])
    for start in range(0, x.shape[0], batch_size):
        pick = order[start : start + batch_size]
        yield x[pick], y[pick]


def mse_of(model, x, y, device):
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, x.shape[0], 256):
            xb = torch.from_numpy(x[start : start + 256]).unsqueeze(1).to(device)
            yb = torch.from_numpy(y[start : start + 256]).to(device)
            pred = model(xb)
            total += torch.sum((pred - yb) ** 2).item()
            count += yb.numel()
    return total / count


def correlation(model, x, y, device):
    model.eval()
    scores = []
    with torch.no_grad():
        for start in range(0, x.shape[0], 256):
            xb = torch.from_numpy(x[start : start + 256]).unsqueeze(1).to(device)
            yb = torch.from_numpy(y[start : start + 256]).to(device)
            pred = model(xb)
            pred_c = pred - pred.mean(dim=1, keepdim=True)
            y_c = yb - yb.mean(dim=1, keepdim=True)
            num = torch.sum(pred_c * y_c, dim=1)
            den = torch.linalg.vector_norm(pred_c, dim=1) * torch.linalg.vector_norm(y_c, dim=1)
            scores.append((num / den.clamp_min(1e-8)).cpu().numpy())
    return float(np.mean(np.concatenate(scores)))


def train_one(name, model, train_x, train_y, val_x, val_y, test_x, test_y, device):
    run = OUT / "runs" / name
    run.mkdir(parents=True, exist_ok=True)
    model.to(device)
    opt = torch.optim.RMSprop(model.parameters(), lr=LR, alpha=0.9, eps=1e-7)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(SEED + 1)
    history = []
    best_late = None
    late_start = int(EPOCHS * 0.8)
    for epoch in range(EPOCHS):
        model.train()
        seen = 0
        running = 0.0
        for xb_np, yb_np in batches(train_x, train_y, BATCH_SIZE, rng):
            xb = torch.from_numpy(xb_np).unsqueeze(1).to(device)
            yb = torch.from_numpy(yb_np).to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            running += loss.item() * xb.shape[0]
            seen += xb.shape[0]
        train_mse = running / seen
        val_mse = mse_of(model, val_x, val_y, device)
        row = {"epoch": epoch + 1, "train_mse": train_mse, "val_mse": val_mse}
        history.append(row)
        print(f"{name} epoch {epoch + 1}/{EPOCHS} train_mse {train_mse:.6f} val_mse {val_mse:.6f}", flush=True)
        if epoch > late_start and (best_late is None or val_mse < best_late):
            best_late = val_mse
            torch.save(model.state_dict(), run / "model.pt")
            (run / "checkpoint.json").write_text(
                json.dumps({"model": name, "epoch": epoch + 1, "val_mse": val_mse}),
                encoding="utf-8",
            )
    state = json.loads((run / "checkpoint.json").read_text(encoding="utf-8"))
    model.load_state_dict(torch.load(run / "model.pt", map_location=device, weights_only=True))
    test_mse = mse_of(model, test_x, test_y, device)
    test_cc = correlation(model, test_x, test_y, device)
    report = {
        "model": name,
        "checkpoint_epoch": state["epoch"],
        "checkpoint_val_mse": state["val_mse"],
        "test_mse": test_mse,
        "test_cc": test_cc,
        "history": history,
    }
    (run / "history.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{name} checkpoint epoch {state['epoch']} test_mse {test_mse:.6f} test_cc {test_cc:.4f}", flush=True)
    return model


def predict(model, x, device):
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, x.shape[0], 256):
            xb = torch.from_numpy(np.ascontiguousarray(x[start : start + 256])).unsqueeze(1).to(device)
            parts.append(model(xb).cpu().numpy())
    return np.concatenate(parts, axis=0)


def save_io(run, tag, x, y, std):
    np.save(run / f"{tag}_x.npy", x)
    np.save(run / f"{tag}_y.npy", y)
    np.save(run / f"{tag}_std.npy", std)


def main():
    rng = np.random.default_rng(SEED)
    eeg = np.load(DATA / "EEG_all_epochs.npy")
    eog = np.load(DATA / "EOG_all_epochs.npy")
    if eeg.shape != (4514, LENGTH) or eog.shape != (3400, LENGTH):
        raise SystemExit(f"unexpected shapes {eeg.shape} {eog.shape}")
    eeg_index = load_eeg_split()
    eog_index = eog_split(eog.shape[0], rng)
    holdout = eog_index["holdout"]

    snrs = np.linspace(-7.0, 2.0, 10)
    raw_sets = {}
    for name in ("train", "val", "test"):
        raw_sets[name] = build_set_raw(
            eeg,
            eog,
            eeg_index[name],
            eog_index[name],
            rng,
            COMBIN_NUM if name == "train" else 1,
            None if name == "train" else snrs,
        )
        print(name, raw_sets[name][0].shape, flush=True)

    global_scale = float(np.median(raw_sets["train"][2]))
    print(f"global_scale {global_scale:.6f}", flush=True)

    sets = {}
    for name in ("train", "val", "test"):
        rx, ry, _ = raw_sets[name]
        sets[name] = (
            (rx / global_scale).astype(np.float32),
            (ry / global_scale).astype(np.float32),
            np.full(rx.shape[0], global_scale, dtype=np.float32),
        )

    holdout_raw = eog[holdout]
    holdout_std = np.full(holdout_raw.shape[0], global_scale, dtype=np.float32)
    holdout_x = (holdout_raw / global_scale).astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)
    torch.manual_seed(SEED)

    name = "simple_cnn_globalnorm"
    model = SimpleCNN().to(device)
    model = train_one(
        name,
        model,
        sets["train"][0],
        sets["train"][1],
        sets["val"][0],
        sets["val"][1],
        sets["test"][0],
        sets["test"][1],
        device,
    )
    run = OUT / "runs" / name
    (run / "norm.json").write_text(json.dumps({"mode": "global", "scale": global_scale}), encoding="utf-8")
    save_io(run, "test", sets["test"][0], predict(model, sets["test"][0], device), sets["test"][2])
    save_io(run, "holdout", holdout_x, predict(model, holdout_x, device), holdout_std)
    print(f"{name} saved test, holdout io, and norm.json", flush=True)


if __name__ == "__main__":
    main()
