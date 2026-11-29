import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from make_suite import FS, N as WIN_N, colored, hum
from mechanism_run import HUM_AMP, N_EPOCHS as MECH_N, SEED as MECH_SEED, band_noise
from models import ComplexCNN, SimpleCNN
from sweep_mains_run import N as SWEEP_N, SEED as SWEEP_SEED, conditions as sweep_conditions
from train_eog import BATCH_SIZE, COMBIN_NUM, DATA, EPOCHS, LENGTH, LR, OUT, SEED as ORIG_SEED, build_set, load_eeg_split, save_io
from train_seeds import gpu_batches, mse_of_t, predict_cnn, set_seed

EMG_FAMILIES = ("simple_cnn_emg", "complex_cnn_emg")
EMG_RUNS = (
    ("simple_cnn_emg", "simple", ORIG_SEED),
    ("simple_cnn_emg_seed1", "simple", 1),
    ("simple_cnn_emg_seed2", "simple", 2),
    ("complex_cnn_emg", "complex", ORIG_SEED),
    ("complex_cnn_emg_seed1", "complex", 1),
    ("complex_cnn_emg_seed2", "complex", 2),
)


def metrics_of(pred, target):
    mse = float(np.mean((pred - target) ** 2))
    pc = pred - pred.mean(axis=1, keepdims=True)
    tc = target - target.mean(axis=1, keepdims=True)
    num = np.sum(pc * tc, axis=1)
    den = np.linalg.norm(pc, axis=1) * np.linalg.norm(tc, axis=1)
    cc = float(np.mean(num / np.maximum(den, 1e-8)))
    return mse, cc


def train_emg_cnn(run_name, model, seed, train_x, train_y, val_x, val_y, test_x, test_y, test_std, holdout_x, holdout_std, device):
    run = OUT / "runs" / run_name
    run.mkdir(parents=True, exist_ok=True)
    model.to(device)
    opt = torch.optim.RMSprop(model.parameters(), lr=LR, alpha=0.9, eps=1e-7)
    loss_fn = nn.MSELoss()
    rng = np.random.default_rng(seed)

    tx = torch.from_numpy(train_x).to(device)
    ty = torch.from_numpy(train_y).to(device)
    vx = torch.from_numpy(val_x).to(device)
    vy = torch.from_numpy(val_y).to(device)

    history = []
    best_val = None
    for epoch in range(EPOCHS):
        model.train()
        seen = 0
        running = 0.0
        for xb, yb in gpu_batches(tx, ty, BATCH_SIZE, rng):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            running += loss.item() * xb.shape[0]
            seen += xb.shape[0]
        train_mse = running / seen
        val_mse = mse_of_t(model, vx, vy)
        history.append({"epoch": epoch + 1, "train_mse": train_mse, "val_mse": val_mse})
        if best_val is None or val_mse < best_val:
            best_val = val_mse
            torch.save(model.state_dict(), run / "model.pt")
            (run / "checkpoint.json").write_text(
                json.dumps(
                    {
                        "model": run_name,
                        "task": "EMG",
                        "seed": seed,
                        "epoch": epoch + 1,
                        "val_mse": val_mse,
                        "selection": "best_val_mse",
                    }
                ),
                encoding="utf-8",
            )

    state = json.loads((run / "checkpoint.json").read_text(encoding="utf-8"))
    model.load_state_dict(torch.load(run / "model.pt", map_location=device, weights_only=True))
    test_pred = predict_cnn(model, test_x, device)
    test_mse, test_cc = metrics_of(test_pred, test_y)
    report = {
        "model": run_name,
        "task": "EMG",
        "seed": seed,
        "checkpoint_epoch": state["epoch"],
        "checkpoint_val_mse": state["val_mse"],
        "test_mse": test_mse,
        "test_cc": test_cc,
        "history": history,
    }
    (run / "history.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_io(run, "test", test_x, test_pred, test_std)
    save_io(run, "holdout", holdout_x, predict_cnn(model, holdout_x, device), holdout_std)
    print(f"{run_name} ckpt {state['epoch']}/{EPOCHS} val_mse {state['val_mse']:.6f} test_mse {test_mse:.6f} test_cc {test_cc:.4f}", flush=True)
    return model


def norm_per_epoch(raw):
    std = raw.std(1).astype(np.float32)
    return (raw / std[:, None]).astype(np.float32), std


def main():
    t0 = time.perf_counter()
    eeg = np.load(DATA / "EEG_all_epochs.npy")
    emg = np.load(DATA / "EMG_all_epochs.npy")
    if eeg.shape != (4514, LENGTH) or emg.shape != (5598, LENGTH):
        raise SystemExit(f"unexpected shapes {eeg.shape} {emg.shape}")

    splits = json.loads((OUT / "splits.json").read_text(encoding="utf-8"))
    eeg_index = load_eeg_split()
    emg_index = {k: np.asarray(splits["EMG"][k], dtype=np.int64) for k in ("train", "val", "test")}
    if np.intersect1d(emg_index["train"], emg_index["test"]).size != 0 or np.intersect1d(emg_index["val"], emg_index["test"]).size != 0:
        raise SystemExit("EMG splits overlap")

    orig_rng = np.random.default_rng(ORIG_SEED)
    snrs = np.linspace(-7.0, 2.0, 10)
    train_0 = build_set(eeg, emg, eeg_index["train"], emg_index["train"], orig_rng, COMBIN_NUM, None)
    val_per = build_set(eeg, emg, eeg_index["val"], emg_index["val"], orig_rng, 1, snrs)
    test_per = build_set(eeg, emg, eeg_index["test"], emg_index["test"], orig_rng, 1, snrs)

    holdout_raw = emg[emg_index["test"]]
    holdout_x, holdout_std = norm_per_epoch(holdout_raw)

    suite = np.load(OUT / "suite" / "suite.npz")
    phantom = np.load(OUT / "suite" / "phantom.npz")

    rng_sw = np.random.default_rng(SWEEP_SEED)
    sw_conds = sweep_conditions()
    sw_raws = {name: hum(rng_sw, SWEEP_N, c["freq_hz"], c["ratio"]) + colored(rng_sw, SWEEP_N, 0, 1.0) for name, c in sw_conds.items()}

    rng_m = np.random.default_rng(MECH_SEED)
    h = lambda: hum(rng_m, MECH_N, 50, HUM_AMP)
    mech_conds = {
        "pure_hum": h(),
        "hum_white": h() + colored(rng_m, MECH_N, 0, 1.0),
        "hum_nearband": h() + band_noise(rng_m, 40, 60),
        "hum_inband": h() + band_noise(rng_m, 1, 45),
        "inband_only": band_noise(rng_m, 1, 45),
        "nearband_only": band_noise(rng_m, 40, 60),
    }

    zero_x = np.zeros((50, LENGTH), dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device} eeg {eeg_index['train'].size}/{eeg_index['val'].size}/{eeg_index['test'].size} emg {emg_index['train'].size}/{emg_index['val'].size}/{emg_index['test'].size}", flush=True)

    train_cache = {ORIG_SEED: train_0}
    for s in (1, 2):
        r = np.random.default_rng(s)
        train_cache[s] = build_set(eeg, emg, eeg_index["train"], emg_index["train"], r, COMBIN_NUM, None)

    sw_arrays, mech_arrays, zero_arrays = {}, {}, {}
    for run_name, kind, seed in EMG_RUNS:
        set_seed(seed)
        net = SimpleCNN() if kind == "simple" else ComplexCNN()
        tx, ty, _ = train_cache[seed]
        opt_seed = seed + (1 if kind == "simple" else 2) if seed == ORIG_SEED else seed
        model = train_emg_cnn(
            run_name,
            net,
            opt_seed,
            tx,
            ty,
            val_per[0],
            val_per[1],
            test_per[0],
            test_per[1],
            test_per[2],
            holdout_x,
            holdout_std,
            device,
        )
        run_dir = OUT / "runs" / run_name
        for sname in suite.files:
            sx, sstd = norm_per_epoch(suite[sname].astype(np.float32))
            save_io(run_dir, f"suite_{sname}", sx, predict_cnn(model, sx, device).astype(np.float32), sstd)
        for pname in phantom.files:
            px, pstd = norm_per_epoch(phantom[pname].astype(np.float32))
            save_io(run_dir, f"suite_{pname}", px, predict_cnn(model, px, device).astype(np.float32), pstd)
        for cname, craw in sw_raws.items():
            cx, _ = norm_per_epoch(craw.astype(np.float32))
            sw_arrays[f"{run_name}__{cname}__x"] = cx
            sw_arrays[f"{run_name}__{cname}__y"] = predict_cnn(model, cx, device).astype(np.float32)
        for mname, mraw in mech_conds.items():
            mx, _ = norm_per_epoch(mraw.astype(np.float32))
            mech_arrays[f"{run_name}__{mname}__x"] = mx
            mech_arrays[f"{run_name}__{mname}__y"] = predict_cnn(model, mx, device).astype(np.float32)
        zero_arrays[run_name] = predict_cnn(model, zero_x, device).astype(np.float32)
        zero_arrays[f"{run_name}_clean_ref"] = np.load(run_dir / "test_y.npy")[:200].astype(np.float32)

    out_dir = OUT / "results" / "emg_control"
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / "sweep_outputs.npz", **sw_arrays)
    np.savez(out_dir / "mech_outputs.npz", **mech_arrays)
    np.savez(out_dir / "zero_outputs.npz", **zero_arrays)
    print(f"EMG CONTROL DONE elapsed_s {time.perf_counter() - t0:.1f}", flush=True)


if __name__ == "__main__":
    main()
