import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models import (
    CGANDiscriminator,
    CGANGenerator,
    ComplexCNN,
    DiffusionComplexCNN,
    SimpleCNN,
)
from train_diffusion import DDIM_STEPS, T_STEPS, ddim_sample, make_schedule, metrics_of
from train_eog import (
    BATCH_SIZE,
    COMBIN_NUM,
    DATA,
    EPOCHS,
    LENGTH,
    LR,
    OUT,
    SEED as ORIG_SEED,
    batches,
    build_set,
    eog_split,
    load_eeg_split,
    save_io,
)

LR_GAN = 2e-4
LR_DIFF = 2e-4


def mix_raw(eeg, noise, snr_db):
    snr_lin = 10 ** (0.1 * np.asarray(snr_db, dtype=np.float64))
    rms_eeg = np.sqrt(np.mean(eeg * eeg, axis=1))
    rms_noise = np.sqrt(np.mean(noise * noise, axis=1))
    scale = rms_eeg / (rms_noise * snr_lin)
    noisy = eeg + noise * scale[:, None]
    std = np.std(noisy, axis=1).astype(np.float32)
    return noisy.astype(np.float32), eeg.astype(np.float32), std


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


def load_fixed_splits(eeg, eog):
    eeg_index = load_eeg_split()
    npz = np.load(OUT / "splits" / "eog_split.npz")
    eog_index = {
        "holdout": npz["pure_eog_holdout"],
        "train": npz["train_eog"],
        "val": npz["val_eog"],
        "test": npz["test_eog"],
    }
    # Advance orig_rng identically to train_eog.py so val and test match original runs
    orig_rng = np.random.default_rng(ORIG_SEED)
    _ = eog_split(eog.shape[0], orig_rng)
    snrs = np.linspace(-7.0, 2.0, 10)
    _ = build_set(eeg, eog, eeg_index["train"], eog_index["train"], orig_rng, COMBIN_NUM, None)
    val_per = build_set(eeg, eog, eeg_index["val"], eog_index["val"], orig_rng, 1, snrs)
    test_per = build_set(eeg, eog, eeg_index["test"], eog_index["test"], orig_rng, 1, snrs)

    # Also build raw val/test with same orig_rng sequence for globalnorm
    orig_rng2 = np.random.default_rng(ORIG_SEED)
    _ = eog_split(eog.shape[0], orig_rng2)
    _ = build_set_raw(eeg, eog, eeg_index["train"], eog_index["train"], orig_rng2, COMBIN_NUM, None)
    val_raw = build_set_raw(eeg, eog, eeg_index["val"], eog_index["val"], orig_rng2, 1, snrs)
    test_raw = build_set_raw(eeg, eog, eeg_index["test"], eog_index["test"], orig_rng2, 1, snrs)

    holdout_raw = eog[eog_index["holdout"]]
    holdout_std = holdout_raw.std(1).astype(np.float32)
    holdout_x = (holdout_raw / holdout_std[:, None]).astype(np.float32)

    return eeg_index, eog_index, val_per, test_per, val_raw, test_raw, holdout_x, holdout_std, holdout_raw


def gpu_batches(x_t, y_t, batch_size, rng):
    order = rng.permutation(x_t.shape[0])
    for start in range(0, x_t.shape[0], batch_size):
        pick = torch.from_numpy(order[start : start + batch_size]).to(x_t.device)
        yield x_t[pick].unsqueeze(1), y_t[pick]


def mse_of_t(model, x_t, y_t):
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for start in range(0, x_t.shape[0], 256):
            xb = x_t[start : start + 256].unsqueeze(1)
            yb = y_t[start : start + 256]
            pred = model(xb)
            total += torch.sum((pred - yb) ** 2).item()
            count += yb.numel()
    return total / count


def predict_cnn(model, x_np, device):
    model.eval()
    parts = []
    with torch.no_grad():
        for start in range(0, x_np.shape[0], 256):
            xb = torch.from_numpy(np.ascontiguousarray(x_np[start : start + 256])).unsqueeze(1).to(device)
            parts.append(model(xb).cpu().numpy())
    return np.concatenate(parts, axis=0)


def run_cnn(run_name, model, seed, train_x, train_y, val_x, val_y, test_x, test_y, test_std, holdout_x, holdout_std, device, global_scale=None):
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
    best_late = None
    late_start = int(EPOCHS * 0.8)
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
        if epoch > late_start and (best_late is None or val_mse < best_late):
            best_late = val_mse
            torch.save(model.state_dict(), run / "model.pt")
            (run / "checkpoint.json").write_text(
                json.dumps({"model": run_name, "seed": seed, "epoch": epoch + 1, "val_mse": val_mse}),
                encoding="utf-8",
            )

    state = json.loads((run / "checkpoint.json").read_text(encoding="utf-8"))
    model.load_state_dict(torch.load(run / "model.pt", map_location=device, weights_only=True))
    test_pred = predict_cnn(model, test_x, device)
    test_mse, test_cc = metrics_of(test_pred, test_y)
    report = {
        "model": run_name,
        "seed": seed,
        "checkpoint_epoch": state["epoch"],
        "checkpoint_val_mse": state["val_mse"],
        "test_mse": test_mse,
        "test_cc": test_cc,
        "history": history,
    }
    (run / "history.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if global_scale is not None:
        (run / "norm.json").write_text(json.dumps({"mode": "global", "scale": global_scale}), encoding="utf-8")
    save_io(run, "test", test_x, test_pred, test_std)
    save_io(run, "holdout", holdout_x, predict_cnn(model, holdout_x, device), holdout_std)
    print(f"{run_name} ckpt {state['epoch']} test_mse {test_mse:.6f} test_cc {test_cc:.4f}", flush=True)
    return state["epoch"], test_mse, test_cc


def predict_cgan_sample(gen, x_np, device, z_seed):
    gen.eval()
    g = torch.Generator(device=device)
    g.manual_seed(z_seed)
    parts = []
    with torch.no_grad():
        for start in range(0, x_np.shape[0], 256):
            xb = torch.from_numpy(np.ascontiguousarray(x_np[start : start + 256])).unsqueeze(1).to(device)
            z = torch.randn(xb.shape, generator=g, device=device, dtype=xb.dtype)
            parts.append(gen(xb, z).cpu().numpy())
    return np.concatenate(parts, axis=0)


def run_cgan(run_name, lambda_adv, seed, train_x, train_y, val_x, val_y, test_x, test_y, test_std, holdout_x, holdout_std, device):
    run = OUT / "runs" / run_name
    run.mkdir(parents=True, exist_ok=True)
    gen = CGANGenerator(length=LENGTH).to(device)
    disc = CGANDiscriminator().to(device)
    opt_g = torch.optim.Adam(gen.parameters(), lr=LR_GAN, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=LR_GAN, betas=(0.5, 0.999))
    mse_fn = nn.MSELoss()
    bce_fn = nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)

    tx = torch.from_numpy(train_x).to(device)
    ty = torch.from_numpy(train_y).to(device)
    history = []

    for epoch in range(EPOCHS):
        gen.train()
        disc.train()
        seen = 0
        sum_mse = sum_adv = sum_g = sum_d = 0.0
        for xb, yb in gpu_batches(tx, ty, BATCH_SIZE, rng):
            bs = xb.shape[0]
            ones = torch.ones(bs, 1, device=device)
            zeros = torch.zeros(bs, 1, device=device)

            fake_d = gen(xb, torch.randn_like(xb)).detach()
            loss_d = 0.5 * (bce_fn(disc(xb, yb), ones) + bce_fn(disc(xb, fake_d), zeros))
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()

            fake_g = gen(xb, torch.randn_like(xb))
            loss_mse = mse_fn(fake_g, yb)
            loss_adv = bce_fn(disc(xb, fake_g), ones)
            loss_g = loss_mse + lambda_adv * loss_adv
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            opt_g.step()

            seen += bs
            sum_mse += loss_mse.item() * bs
            sum_adv += loss_adv.item() * bs
            sum_g += loss_g.item() * bs
            sum_d += loss_d.item() * bs

        val_pred = predict_cgan_sample(gen, val_x, device, seed + 10)
        val_mse, _ = metrics_of(val_pred, val_y)
        history.append(
            {
                "epoch": epoch + 1,
                "train_mse": sum_mse / seen,
                "train_adv": sum_adv / seen,
                "train_g_loss": sum_g / seen,
                "train_d_loss": sum_d / seen,
                "val_mse": val_mse,
            }
        )

    torch.save(gen.state_dict(), run / "model.pt")
    (run / "checkpoint.json").write_text(
        json.dumps(
            {
                "model": run_name,
                "seed": seed,
                "epoch": EPOCHS,
                "val_mse": history[-1]["val_mse"],
                "lambda_adv": lambda_adv,
                "selection": "final_epoch",
            }
        ),
        encoding="utf-8",
    )
    test_y_s0 = predict_cgan_sample(gen, test_x, device, seed + 100)
    test_mse, test_cc = metrics_of(test_y_s0, test_y)
    report = {
        "model": run_name,
        "seed": seed,
        "lambda_adv": lambda_adv,
        "checkpoint_epoch": EPOCHS,
        "checkpoint_val_mse": history[-1]["val_mse"],
        "test_mse": test_mse,
        "test_cc": test_cc,
        "history": history,
    }
    (run / "history.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_io(run, "test", test_x, test_y_s0, test_std)
    np.save(run / "test_y_s1.npy", predict_cgan_sample(gen, test_x, device, seed + 101))
    np.save(run / "test_y_s2.npy", predict_cgan_sample(gen, test_x, device, seed + 102))
    save_io(run, "holdout", holdout_x, predict_cgan_sample(gen, holdout_x, device, seed + 100), holdout_std)
    np.save(run / "holdout_y_s1.npy", predict_cgan_sample(gen, holdout_x, device, seed + 101))
    np.save(run / "holdout_y_s2.npy", predict_cgan_sample(gen, holdout_x, device, seed + 102))
    print(f"{run_name} ckpt {EPOCHS} test_mse {test_mse:.6f} test_cc {test_cc:.4f}", flush=True)
    return EPOCHS, test_mse, test_cc


def run_diffusion(run_name, seed, train_x, train_y, test_x, test_y, test_std, holdout_x, holdout_std, device):
    run = OUT / "runs" / run_name
    run.mkdir(parents=True, exist_ok=True)
    model = DiffusionComplexCNN(length=LENGTH).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR_DIFF)
    mse_fn = nn.MSELoss()
    _, _, alphas_cumprod = make_schedule(device)
    sqrt_a = torch.sqrt(alphas_cumprod)
    sqrt_om_a = torch.sqrt(1.0 - alphas_cumprod)
    rng = np.random.default_rng(seed)

    tx = torch.from_numpy(train_x).to(device)
    ty = torch.from_numpy(train_y).to(device)
    history = []

    for epoch in range(EPOCHS):
        model.train()
        seen = 0
        running = 0.0
        for xb, y0 in gpu_batches(tx, ty, BATCH_SIZE, rng):
            bs = xb.shape[0]
            t = torch.randint(0, T_STEPS, (bs,), device=device, dtype=torch.long)
            eps = torch.randn_like(y0)
            x_t = sqrt_a[t].unsqueeze(1) * y0 + sqrt_om_a[t].unsqueeze(1) * eps
            opt.zero_grad(set_to_none=True)
            loss = mse_fn(model(xb, x_t, t), eps)
            loss.backward()
            opt.step()
            running += loss.item() * bs
            seen += bs
        history.append({"epoch": epoch + 1, "train_loss": running / seen})

    torch.save(model.state_dict(), run / "model.pt")
    (run / "checkpoint.json").write_text(
        json.dumps(
            {
                "model": run_name,
                "seed": seed,
                "epoch": EPOCHS,
                "train_loss": history[-1]["train_loss"],
                "T": T_STEPS,
                "ddim_steps": DDIM_STEPS,
                "selection": "final_epoch",
            }
        ),
        encoding="utf-8",
    )
    test_y_s0 = ddim_sample(model, test_x, device, seed=0)
    test_mse, test_cc = metrics_of(test_y_s0, test_y)
    report = {
        "model": run_name,
        "seed": seed,
        "T": T_STEPS,
        "ddim_steps": DDIM_STEPS,
        "checkpoint_epoch": EPOCHS,
        "test_mse": test_mse,
        "test_cc": test_cc,
        "history": history,
    }
    (run / "history.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    save_io(run, "test", test_x, test_y_s0, test_std)
    np.save(run / "test_y_s1.npy", ddim_sample(model, test_x, device, seed=1))
    np.save(run / "test_y_s2.npy", ddim_sample(model, test_x, device, seed=2))
    save_io(run, "holdout", holdout_x, ddim_sample(model, holdout_x, device, seed=0), holdout_std)
    np.save(run / "holdout_y_s1.npy", ddim_sample(model, holdout_x, device, seed=1))
    np.save(run / "holdout_y_s2.npy", ddim_sample(model, holdout_x, device, seed=2))
    print(f"{run_name} ckpt {EPOCHS} test_mse {test_mse:.6f} test_cc {test_cc:.4f}", flush=True)
    return EPOCHS, test_mse, test_cc


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    t0 = time.perf_counter()
    eeg = np.load(DATA / "EEG_all_epochs.npy")
    eog = np.load(DATA / "EOG_all_epochs.npy")
    (
        eeg_index,
        eog_index,
        val_per,
        test_per,
        val_raw,
        test_raw,
        holdout_x,
        holdout_std,
        holdout_raw,
    ) = load_fixed_splits(eeg, eog)

    global_scale = float(
        json.loads((OUT / "runs" / "simple_cnn_globalnorm" / "norm.json").read_text(encoding="utf-8"))["scale"]
    )
    val_gn_x = (val_raw[0] / global_scale).astype(np.float32)
    val_gn_y = (val_raw[1] / global_scale).astype(np.float32)
    test_gn_x = (test_raw[0] / global_scale).astype(np.float32)
    test_gn_y = (test_raw[1] / global_scale).astype(np.float32)
    test_gn_std = np.full(test_gn_x.shape[0], global_scale, dtype=np.float32)
    holdout_gn_x = (holdout_raw / global_scale).astype(np.float32)
    holdout_gn_std = np.full(holdout_raw.shape[0], global_scale, dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device} global_scale {global_scale:.6f}", flush=True)

    results = []
    for seed in (1, 2):
        # Build per-seed training mixtures (per-epoch std and raw)
        train_rng = np.random.default_rng(seed)
        train_per_x, train_per_y, _ = build_set(
            eeg, eog, eeg_index["train"], eog_index["train"], train_rng, COMBIN_NUM, None
        )
        train_rng_raw = np.random.default_rng(seed)
        train_raw_x, train_raw_y, _ = build_set_raw(
            eeg, eog, eeg_index["train"], eog_index["train"], train_rng_raw, COMBIN_NUM, None
        )
        train_gn_x = (train_raw_x / global_scale).astype(np.float32)
        train_gn_y = (train_raw_y / global_scale).astype(np.float32)

        set_seed(seed)
        ckpt, mse, cc = run_cnn(
            f"simple_cnn_seed{seed}",
            SimpleCNN(),
            seed,
            train_per_x,
            train_per_y,
            val_per[0],
            val_per[1],
            test_per[0],
            test_per[1],
            test_per[2],
            holdout_x,
            holdout_std,
            device,
        )
        results.append((f"simple_cnn_seed{seed}", seed, ckpt, mse, cc))

        set_seed(seed)
        ckpt, mse, cc = run_cnn(
            f"complex_cnn_seed{seed}",
            ComplexCNN(),
            seed,
            train_per_x,
            train_per_y,
            val_per[0],
            val_per[1],
            test_per[0],
            test_per[1],
            test_per[2],
            holdout_x,
            holdout_std,
            device,
        )
        results.append((f"complex_cnn_seed{seed}", seed, ckpt, mse, cc))

        set_seed(seed)
        ckpt, mse, cc = run_cgan(
            f"cgan_seed{seed}",
            0.1,
            seed,
            train_per_x,
            train_per_y,
            val_per[0],
            val_per[1],
            test_per[0],
            test_per[1],
            test_per[2],
            holdout_x,
            holdout_std,
            device,
        )
        results.append((f"cgan_seed{seed}", seed, ckpt, mse, cc))

        set_seed(seed)
        ckpt, mse, cc = run_cgan(
            f"cgan_adv10_seed{seed}",
            10.0,
            seed,
            train_per_x,
            train_per_y,
            val_per[0],
            val_per[1],
            test_per[0],
            test_per[1],
            test_per[2],
            holdout_x,
            holdout_std,
            device,
        )
        results.append((f"cgan_adv10_seed{seed}", seed, ckpt, mse, cc))

        set_seed(seed)
        ckpt, mse, cc = run_diffusion(
            f"diffusion_seed{seed}",
            seed,
            train_per_x,
            train_per_y,
            test_per[0],
            test_per[1],
            test_per[2],
            holdout_x,
            holdout_std,
            device,
        )
        results.append((f"diffusion_seed{seed}", seed, ckpt, mse, cc))

        set_seed(seed)
        ckpt, mse, cc = run_cnn(
            f"simple_cnn_globalnorm_seed{seed}",
            SimpleCNN(),
            seed,
            train_gn_x,
            train_gn_y,
            val_gn_x,
            val_gn_y,
            test_gn_x,
            test_gn_y,
            test_gn_std,
            holdout_gn_x,
            holdout_gn_std,
            device,
            global_scale=global_scale,
        )
        results.append((f"simple_cnn_globalnorm_seed{seed}", seed, ckpt, mse, cc))

    total_s = time.perf_counter() - t0
    print(f"ALL 12 RUNS DONE total_s {total_s:.1f}", flush=True)


if __name__ == "__main__":
    main()
