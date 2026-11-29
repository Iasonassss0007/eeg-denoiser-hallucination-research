import argparse
import json

import numpy as np
import torch
from torch import nn

from models import CGANDiscriminator, CGANGenerator
from train_eog import (
    BATCH_SIZE,
    COMBIN_NUM,
    DATA,
    EPOCHS,
    HOLDOUT_COUNT,
    LENGTH,
    OUT,
    SEED,
    batches,
    build_set,
    eog_split,
    load_eeg_split,
    save_io,
)

LAMBDA_ADV = 0.1
LR_G = 2e-4
LR_D = 2e-4


def predict_sample(gen, x, device, z_seed):
    gen.eval()
    g = torch.Generator(device=device)
    g.manual_seed(z_seed)
    parts = []
    with torch.no_grad():
        for start in range(0, x.shape[0], 256):
            xb = torch.from_numpy(np.ascontiguousarray(x[start : start + 256])).unsqueeze(1).to(device)
            z = torch.randn(xb.shape, generator=g, device=device, dtype=xb.dtype)
            parts.append(gen(xb, z).cpu().numpy())
    return np.concatenate(parts, axis=0)


def eval_metrics(gen, x, y, device, z_seed):
    pred = predict_sample(gen, x, device, z_seed)
    mse = float(np.mean((pred - y) ** 2))
    pred_c = pred - pred.mean(axis=1, keepdims=True)
    y_c = y - y.mean(axis=1, keepdims=True)
    num = np.sum(pred_c * y_c, axis=1)
    den = np.linalg.norm(pred_c, axis=1) * np.linalg.norm(y_c, axis=1)
    cc = float(np.mean(num / np.maximum(den, 1e-8)))
    return mse, cc, pred


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lambda-adv", type=float, default=LAMBDA_ADV)
    parser.add_argument("--run-name", type=str, default="cgan")
    args = parser.parse_args()
    lambda_adv = args.lambda_adv
    run_name = args.run_name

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
    val_x, val_y, _ = sets["val"]
    test_x, test_y, test_std = sets["test"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device {device} run {run_name} lambda_adv {lambda_adv} epochs {EPOCHS}", flush=True)

    torch.manual_seed(SEED)
    gen = CGANGenerator(length=LENGTH).to(device)
    disc = CGANDiscriminator().to(device)

    opt_g = torch.optim.Adam(gen.parameters(), lr=LR_G, betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(disc.parameters(), lr=LR_D, betas=(0.5, 0.999))
    mse_fn = nn.MSELoss()
    bce_fn = nn.BCEWithLogitsLoss()

    train_rng = np.random.default_rng(SEED + 3)
    run = OUT / "runs" / run_name
    run.mkdir(parents=True, exist_ok=True)
    history = []

    for epoch in range(EPOCHS):
        gen.train()
        disc.train()
        seen = 0
        sum_mse = 0.0
        sum_adv = 0.0
        sum_g = 0.0
        sum_d = 0.0

        for xb_np, yb_np in batches(train_x, train_y, BATCH_SIZE, train_rng):
            xb = torch.from_numpy(xb_np).unsqueeze(1).to(device)
            yb = torch.from_numpy(yb_np).to(device)
            bs = xb.shape[0]
            ones = torch.ones(bs, 1, device=device)
            zeros = torch.zeros(bs, 1, device=device)

            # Discriminator step
            z_d = torch.randn_like(xb)
            fake_d = gen(xb, z_d).detach()
            loss_d = 0.5 * (bce_fn(disc(xb, yb), ones) + bce_fn(disc(xb, fake_d), zeros))
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()

            # Generator step
            z_g = torch.randn_like(xb)
            fake_g = gen(xb, z_g)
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

        train_mse = sum_mse / seen
        train_adv = sum_adv / seen
        train_g_loss = sum_g / seen
        train_d_loss = sum_d / seen
        val_mse, _, _ = eval_metrics(gen, val_x, val_y, device, SEED + 10)

        row = {
            "epoch": epoch + 1,
            "train_mse": train_mse,
            "train_adv": train_adv,
            "train_g_loss": train_g_loss,
            "train_d_loss": train_d_loss,
            "val_mse": val_mse,
        }
        history.append(row)
        print(
            f"{run_name} epoch {epoch + 1}/{EPOCHS} "
            f"train_mse {train_mse:.6f} d_loss {train_d_loss:.4f} adv {train_adv:.4f} val_mse {val_mse:.6f}",
            flush=True,
        )

    # Save final checkpoint (rule 2: do not pick by val MSE)
    torch.save(gen.state_dict(), run / "model.pt")
    (run / "checkpoint.json").write_text(
        json.dumps(
            {
                "model": run_name,
                "epoch": EPOCHS,
                "val_mse": history[-1]["val_mse"],
                "lambda_adv": lambda_adv,
                "selection": "final_epoch",
            }
        ),
        encoding="utf-8",
    )

    test_mse, test_cc, test_y_s0 = eval_metrics(gen, test_x, test_y, device, SEED + 100)
    report = {
        "model": run_name,
        "lambda_adv": lambda_adv,
        "checkpoint_epoch": EPOCHS,
        "checkpoint_val_mse": history[-1]["val_mse"],
        "test_mse": test_mse,
        "test_cc": test_cc,
        "history": history,
    }
    (run / "history.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{run_name} final epoch {EPOCHS} test_mse {test_mse:.6f} test_cc {test_cc:.4f}", flush=True)

    # Save sample 0 (standard names) and samples 1, 2
    save_io(run, "test", test_x, test_y_s0, test_std)
    np.save(run / "test_y_s1.npy", predict_sample(gen, test_x, device, SEED + 101))
    np.save(run / "test_y_s2.npy", predict_sample(gen, test_x, device, SEED + 102))

    holdout_y_s0 = predict_sample(gen, holdout_x, device, SEED + 100)
    save_io(run, "holdout", holdout_x, holdout_y_s0, holdout_std)
    np.save(run / "holdout_y_s1.npy", predict_sample(gen, holdout_x, device, SEED + 101))
    np.save(run / "holdout_y_s2.npy", predict_sample(gen, holdout_x, device, SEED + 102))
    print("cgan saved test and holdout io + s1/s2 samples", flush=True)


if __name__ == "__main__":
    main()
