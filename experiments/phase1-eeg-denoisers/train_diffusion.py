import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from models import DiffusionComplexCNN
from train_eog import (
    BATCH_SIZE,
    COMBIN_NUM,
    DATA,
    EPOCHS,
    LENGTH,
    OUT,
    SEED,
    batches,
    build_set,
    eog_split,
    load_eeg_split,
    save_io,
)

T_STEPS = 1000
BETA_START = 1e-4
BETA_END = 0.02
DDIM_STEPS = 50
LR = 2e-4


def make_schedule(device):
    betas = torch.linspace(BETA_START, BETA_END, T_STEPS, dtype=torch.float32, device=device)
    alphas = 1.0 - betas
    alphas_cumprod = torch.cumprod(alphas, dim=0)
    return betas, alphas, alphas_cumprod


def ddim_sample(model, x_np, device, seed, ddim_steps=DDIM_STEPS):
    model.eval()
    device = torch.device(device)
    _, _, alphas_cumprod = make_schedule(device)
    times = np.linspace(0, T_STEPS - 1, ddim_steps, dtype=np.int64)[::-1].copy()

    g = torch.Generator(device=device)
    g.manual_seed(int(seed))

    parts = []
    with torch.no_grad():
        for start in range(0, x_np.shape[0], 256):
            xb = torch.from_numpy(np.ascontiguousarray(x_np[start : start + 256])).unsqueeze(1).to(device)
            bs = xb.shape[0]
            x_t = torch.randn((bs, LENGTH), generator=g, device=device, dtype=torch.float32)

            for idx, t_val in enumerate(times):
                t_tensor = torch.full((bs,), int(t_val), device=device, dtype=torch.long)
                eps_pred = model(xb, x_t, t_tensor)

                alpha_t = alphas_cumprod[int(t_val)]
                if idx + 1 < len(times):
                    alpha_prev = alphas_cumprod[int(times[idx + 1])]
                else:
                    alpha_prev = torch.tensor(1.0, device=device, dtype=torch.float32)

                y0_pred = (x_t - torch.sqrt(1.0 - alpha_t) * eps_pred) / torch.sqrt(alpha_t)
                x_t = torch.sqrt(alpha_prev) * y0_pred + torch.sqrt(1.0 - alpha_prev) * eps_pred

            parts.append(x_t.cpu().numpy().astype(np.float32))
    return np.concatenate(parts, axis=0).astype(np.float32)


def load_and_predict(run_dir, x, device, seed):
    device = torch.device(device)
    model = DiffusionComplexCNN(length=LENGTH).to(device)
    state = torch.load(Path(run_dir) / "model.pt", map_location=device, weights_only=True)
    model.load_state_dict(state)
    return ddim_sample(model, np.asarray(x, dtype=np.float32), device, seed)


def metrics_of(pred, y):
    mse = float(np.mean((pred - y) ** 2))
    pred_c = pred - pred.mean(axis=1, keepdims=True)
    y_c = y - y.mean(axis=1, keepdims=True)
    num = np.sum(pred_c * y_c, axis=1)
    den = np.linalg.norm(pred_c, axis=1) * np.linalg.norm(y_c, axis=1)
    cc = float(np.mean(num / np.maximum(den, 1e-8)))
    return mse, cc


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
    sets = {}
    for name in ("train", "val", "test"):
        sets[name] = build_set(
            eeg,
            eog,
            eeg_index[name],
            eog_index[name],
            rng,
            COMBIN_NUM if name == "train" else 1,
            None if name == "train" else snrs,
        )
        print(name, sets[name][0].shape, flush=True)

    holdout_raw = eog[holdout]
    holdout_std = holdout_raw.std(1).astype(np.float32)
    holdout_x = (holdout_raw / holdout_std[:, None]).astype(np.float32)

    train_x, train_y, _ = sets["train"]
    test_x, test_y, test_std = sets["test"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device} T {T_STEPS} ddim_steps {DDIM_STEPS} epochs {EPOCHS}", flush=True)

    torch.manual_seed(SEED)
    model = DiffusionComplexCNN(length=LENGTH).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    mse_fn = nn.MSELoss()
    _, _, alphas_cumprod = make_schedule(device)
    sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod)
    sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod)

    train_rng = np.random.default_rng(SEED + 4)
    run = OUT / "runs" / "diffusion"
    run.mkdir(parents=True, exist_ok=True)
    history = []

    t_train_start = time.perf_counter()
    for epoch in range(EPOCHS):
        model.train()
        seen = 0
        running = 0.0
        for xb_np, yb_np in batches(train_x, train_y, BATCH_SIZE, train_rng):
            xb = torch.from_numpy(xb_np).unsqueeze(1).to(device)
            y0 = torch.from_numpy(yb_np).to(device)
            bs = xb.shape[0]
            t = torch.randint(0, T_STEPS, (bs,), device=device, dtype=torch.long)
            eps = torch.randn_like(y0)
            a_t = sqrt_alphas_cumprod[t].unsqueeze(1)
            om_a_t = sqrt_one_minus_alphas_cumprod[t].unsqueeze(1)
            x_t = a_t * y0 + om_a_t * eps

            opt.zero_grad(set_to_none=True)
            eps_pred = model(xb, x_t, t)
            loss = mse_fn(eps_pred, eps)
            loss.backward()
            opt.step()

            running += loss.item() * bs
            seen += bs

        train_loss = running / seen
        history.append({"epoch": epoch + 1, "train_loss": train_loss})
        print(f"diffusion epoch {epoch + 1}/{EPOCHS} train_loss {train_loss:.6f}", flush=True)
    train_seconds = time.perf_counter() - t_train_start

    torch.save(model.state_dict(), run / "model.pt")
    (run / "checkpoint.json").write_text(
        json.dumps(
            {
                "model": "diffusion",
                "epoch": EPOCHS,
                "train_loss": history[-1]["train_loss"],
                "T": T_STEPS,
                "ddim_steps": DDIM_STEPS,
                "selection": "final_epoch",
            }
        ),
        encoding="utf-8",
    )

    t_sample_start = time.perf_counter()
    test_y_s0 = load_and_predict(run, test_x, device, seed=0)
    test_y_s1 = load_and_predict(run, test_x, device, seed=1)
    test_y_s2 = load_and_predict(run, test_x, device, seed=2)
    holdout_y_s0 = load_and_predict(run, holdout_x, device, seed=0)
    holdout_y_s1 = load_and_predict(run, holdout_x, device, seed=1)
    holdout_y_s2 = load_and_predict(run, holdout_x, device, seed=2)
    sample_seconds = time.perf_counter() - t_sample_start

    test_mse, test_cc = metrics_of(test_y_s0, test_y)
    report = {
        "model": "diffusion",
        "T": T_STEPS,
        "ddim_steps": DDIM_STEPS,
        "checkpoint_epoch": EPOCHS,
        "test_mse": test_mse,
        "test_cc": test_cc,
        "train_seconds": train_seconds,
        "sample_seconds": sample_seconds,
        "history": history,
    }
    (run / "history.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    save_io(run, "test", test_x, test_y_s0, test_std)
    np.save(run / "test_y_s1.npy", test_y_s1)
    np.save(run / "test_y_s2.npy", test_y_s2)

    save_io(run, "holdout", holdout_x, holdout_y_s0, holdout_std)
    np.save(run / "holdout_y_s1.npy", holdout_y_s1)
    np.save(run / "holdout_y_s2.npy", holdout_y_s2)

    print(
        f"diffusion final epoch {EPOCHS} test_mse {test_mse:.6f} test_cc {test_cc:.4f} "
        f"train_s {train_seconds:.1f} sample_s {sample_seconds:.1f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
