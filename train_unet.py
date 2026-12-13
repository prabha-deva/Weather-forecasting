"""Small U-Net that learns a correction to damped anomaly persistence.

Forecast = climatology(valid time) + rho * anomaly(now) + U-Net correction.
Trains a small seed ensemble, then reports RMSE, ACC, fair CRPS and spread next to
the baselines from data_and_baselines.py, on the same chronological test set.

    python train_unet.py --source synthetic --lead-steps 4 --epochs 5      # dry run
    python train_unet.py --source file --path PATH --var 2m_temperature \
        --lat-range 5 38 --lon-range 65 100 --start 2000-01-01 --end 2022-12-31 \
        --lead-steps 4 --epochs 15 --members 3 --mlflow
"""
import argparse
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from data_and_baselines import (acc, add_data_args, baseline_forecasts, chrono_split,
                                clim_lookup, climatology, crps_fair, ens_spread, fit_rho,
                                lat_weights, load_data, rmse)


def seed_everything(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.GELU(),
                         nn.Conv2d(o, o, 3, padding=1), nn.GELU())


class SmallUNet(nn.Module):
    """Two down/up levels. Needs H and W divisible by 4 (the loader crops for this)."""

    def __init__(self, in_ch, out_ch=1, base=32):
        super().__init__()
        self.e1, self.e2, self.mid = block(in_ch, base), block(base, 2 * base), block(2 * base, 4 * base)
        self.pool = nn.MaxPool2d(2)
        self.up2, self.d2 = nn.ConvTranspose2d(4 * base, 2 * base, 2, stride=2), block(4 * base, 2 * base)
        self.up1, self.d1 = nn.ConvTranspose2d(2 * base, base, 2, stride=2), block(2 * base, base)
        self.out = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(self.pool(e1))
        m = self.mid(self.pool(e2))
        d2 = self.d2(torch.cat([self.up2(m), e2], 1))
        d1 = self.d1(torch.cat([self.up1(d2), e1], 1))
        return self.out(d1)


class FcstDS(Dataset):
    """Sample t: inputs = anomaly(t), anomaly(t-1), sin/cos day-of-year and hour.
    Target = anomaly(t+lead) - rho * anomaly(t)  (the correction to damped persistence)."""

    def __init__(self, anom, times, lead, rho, std):
        self.a = torch.from_numpy(np.asarray(anom / std, dtype=np.float32))
        ti = pd.DatetimeIndex(times)
        doy, hr = ti.dayofyear.values, ti.hour.values
        enc = np.stack([np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
                        np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)], 1)
        self.enc = torch.from_numpy(enc.astype(np.float32))
        self.lead, self.rho = lead, rho
        self.idx = np.arange(1, len(anom) - lead)

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, i):
        t = int(self.idx[i])
        H, W = self.a.shape[1:]
        te = self.enc[t][:, None, None].expand(4, H, W)
        x = torch.cat([self.a[t][None], self.a[t - 1][None], te], 0)
        base = self.rho * self.a[t][None]
        y = self.a[t + self.lead][None] - base
        return x, y, base


@torch.no_grad()
def predict(model, ds, device, bs=64):
    model.eval()
    out = []
    for x, _, base in DataLoader(ds, batch_size=bs):
        out.append((model(x.to(device)).cpu() + base)[:, 0])
    return torch.cat(out).numpy()  # normalised anomaly forecast, (N, H, W)


@torch.no_grad()
def val_loss(model, ds, w, device):
    model.eval()
    tot, n = 0.0, 0
    for x, y, _ in DataLoader(ds, batch_size=64):
        x, y = x.to(device), y.to(device)
        tot += (w * (model(x) - y) ** 2).mean().item() * len(x)
        n += len(x)
    return tot / n


def train_member(seed, ds_tr, ds_va, in_ch, lat_w, args, device):
    seed_everything(seed)
    model = SmallUNet(in_ch, base=args.base).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    dl = DataLoader(ds_tr, batch_size=args.bs, shuffle=True,
                    generator=torch.Generator().manual_seed(seed))
    w = torch.tensor(lat_w, dtype=torch.float32, device=device)[None, None, :, None]
    best, best_state = float("inf"), None
    for ep in range(args.epochs):
        model.train()
        for x, y, _ in dl:
            x, y = x.to(device), y.to(device)
            loss = (w * (model(x) - y) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        v = val_loss(model, ds_va, w, device)
        print(f"  seed {seed} epoch {ep + 1}/{args.epochs} val loss {v:.4f}")
        if v < best:
            best, best_state = v, {k: t.detach().clone() for k, t in model.state_dict().items()}
    model.load_state_dict(best_state)  # keep the best epoch on the VALIDATION set
    return model


def main():
    p = argparse.ArgumentParser()
    add_data_args(p)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--members", type=int, default=3)
    p.add_argument("--base", type=int, default=32)
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--mlflow", action="store_true")
    args = p.parse_args()
    lead = args.lead_steps[0]  # one lead per run; run again for other leads
    device = "cuda" if torch.cuda.is_available() else "cpu"

    da = load_data(args)
    train, val, test = chrono_split(da)
    n_tr, n_va = len(train.time), len(val.time)
    clim = climatology(train)  # train only
    lat_w = lat_weights(da.lat.values)
    rho = fit_rho(train, clim, lead)

    times, values = da.time.values, da.values
    anom = values - clim_lookup(clim, times)
    std = float(anom[:n_tr].std())
    sl = {"tr": slice(0, n_tr), "va": slice(n_tr, n_tr + n_va), "te": slice(n_tr + n_va, None)}
    ds = {k: FcstDS(anom[s], times[s], lead, rho, std) for k, s in sl.items()}
    in_ch = 6

    members = []
    for m in range(args.members):
        print(f"training member {m + 1}/{args.members}")
        members.append(train_member(m, ds["tr"], ds["va"], in_ch, lat_w, args, device))

    t_te, v_te = times[sl["te"]], values[sl["te"]]
    idx = ds["te"].idx
    truth = v_te[idx + lead]
    c_valid = clim_lookup(clim, t_te[idx + lead])
    ens = np.stack([predict(m, ds["te"], device) * std + c_valid for m in members])  # (M, N, H, W)
    mean_fc = ens.mean(0)

    res = {"lead_hours": lead * args.step_hours, "rho": rho, "members": args.members,
           "unet_ensemble_mean": {"rmse": rmse(mean_fc, truth, lat_w),
                                  "acc": acc(mean_fc, truth, c_valid, lat_w)},
           "unet_single_member_rmse": float(np.mean([rmse(e, truth, lat_w) for e in ens])),
           "unet_crps_fair": crps_fair(ens, truth, lat_w) if args.members > 1 else None,
           "unet_spread": ens_spread(ens, lat_w) if args.members > 1 else None}
    for name, pr in baseline_forecasts(v_te, t_te, clim, lead, rho, idx).items():
        res[name] = {"rmse": rmse(pr, truth, lat_w), "acc": acc(pr, truth, c_valid, lat_w)}

    print(json.dumps(res, indent=2))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, f"unet_lead{lead * args.step_hours}h.json"), "w") as f:
        json.dump(res, f, indent=2)

    if args.mlflow:
        import mlflow
        with mlflow.start_run(run_name=f"unet_lead{lead * args.step_hours}h"):
            mlflow.log_params({k: v for k, v in vars(args).items() if v is not None})
            mlflow.log_metric("rmse_unet_ens_mean", res["unet_ensemble_mean"]["rmse"])
            mlflow.log_metric("acc_unet_ens_mean", res["unet_ensemble_mean"]["acc"])
            mlflow.log_metric("rmse_damped_persistence", res["damped_anomaly_persistence"]["rmse"])
            if res["unet_crps_fair"] is not None:
                mlflow.log_metric("crps_fair", res["unet_crps_fair"])
            mlflow.log_artifact(os.path.join(args.out, f"unet_lead{lead * args.step_hours}h.json"))


if __name__ == "__main__":
    main()
