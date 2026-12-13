"""Data loading, baselines and metrics for a mini weather-forecasting project.

Runs on synthetic data (no downloads) or on a real gridded dataset (Zarr / NetCDF).
Everything here is numpy + xarray only. The PyTorch model lives in train_unet.py.

Quick check (no data needed):
    python data_and_baselines.py --source synthetic --lead-steps 1 2 4 8
Real data:
    python data_and_baselines.py --source file --path PATH_OR_URL --var 2m_temperature \
        --lat-range 5 38 --lon-range 65 100 --start 2000-01-01 --end 2022-12-31
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import xarray as xr


# ------------------------------------------------------------------ data
def make_synthetic(n_days=1460, step_hours=6, nlat=32, nlon=64, seed=0):
    """Fake 2 m temperature (K): latitude gradient + seasonal + diurnal + AR(1) weather."""
    rng = np.random.default_rng(seed)
    nt = n_days * 24 // step_hours
    time = np.datetime64("2010-01-01T00:00") + np.arange(nt) * np.timedelta64(step_hours, "h")
    lat = np.linspace(37, 6, nlat)
    lon = np.linspace(68, 98, nlon)
    ti = pd.DatetimeIndex(time)
    doy = ti.dayofyear.values[:, None, None]
    hour = ti.hour.values[:, None, None]
    base = 305 - 0.5 * (lat[None, :, None] - 6) + 0 * lon[None, None, :]
    seasonal = 8 * np.sin(2 * np.pi * (doy - 110) / 365) * (lat[None, :, None] / 37)
    local_hour = (hour + lon[None, None, :] / 15) % 24
    diurnal = 3 * np.sin(2 * np.pi * (local_hour - 9) / 24)
    coarse = np.zeros((nt, nlat // 4, nlon // 4))
    eps = rng.standard_normal(coarse.shape)
    for t in range(1, nt):
        coarse[t] = 0.9 * coarse[t - 1] + np.sqrt(1 - 0.9 ** 2) * eps[t]
    weather = 2.5 * np.repeat(np.repeat(coarse, 4, axis=1), 4, axis=2)
    for _ in range(2):  # light smoothing along longitude
        weather = (weather + np.roll(weather, 1, axis=2) + np.roll(weather, -1, axis=2)) / 3
    field = (base + seasonal + diurnal + weather).astype("float32")
    return xr.DataArray(field, coords={"time": time, "lat": lat, "lon": lon},
                        dims=("time", "lat", "lon"), name="t2m")


def load_real(path, var, lat_range=None, lon_range=None, start=None, end=None, step_hours=6):
    """Open a Zarr store or NetCDF file and return a (time, lat, lon) float32 DataArray."""
    if path.endswith(".zarr") or path.startswith(("gs://", "s3://")):
        opts = {"token": "anon"} if path.startswith("gs://") else None
        ds = xr.open_zarr(path, storage_options=opts)
    else:
        ds = xr.open_dataset(path)
    da = ds[var]
    ren = {k: v for k, v in {"latitude": "lat", "longitude": "lon", "valid_time": "time"}.items()
           if k in da.dims}
    da = da.rename(ren)
    if start or end:
        da = da.sel(time=slice(start, end))
    if lat_range:
        lo, hi = sorted(lat_range)
        da = da.sel(lat=slice(lo, hi)) if float(da.lat[0]) < float(da.lat[-1]) else da.sel(lat=slice(hi, lo))
    if lon_range:
        da = da.sel(lon=slice(*sorted(lon_range)))
    dt_h = int((da.time.values[1] - da.time.values[0]) / np.timedelta64(1, "h"))
    if dt_h < step_hours:
        da = da.isel(time=slice(None, None, step_hours // dt_h))
    return da.transpose("time", "lat", "lon").astype("float32").load()


def crop_to_multiple_of_4(da):
    return da.isel(lat=slice(0, da.sizes["lat"] // 4 * 4), lon=slice(0, da.sizes["lon"] // 4 * 4))


def add_data_args(p):
    p.add_argument("--source", choices=["synthetic", "file"], default="synthetic")
    p.add_argument("--path", help="Zarr store (local or gs://) or NetCDF file")
    p.add_argument("--var", default="2m_temperature")
    p.add_argument("--lat-range", type=float, nargs=2)
    p.add_argument("--lon-range", type=float, nargs=2)
    p.add_argument("--start")
    p.add_argument("--end")
    p.add_argument("--step-hours", type=int, default=6)
    p.add_argument("--lead-steps", type=int, nargs="+", default=[1, 2, 4, 8],
                   help="forecast lead in steps (4 steps = 24 h with 6-hourly data)")
    p.add_argument("--out", default="results")


def load_data(args):
    if args.source == "synthetic":
        da = make_synthetic(step_hours=args.step_hours)
    else:
        da = load_real(args.path, args.var, args.lat_range, args.lon_range,
                       args.start, args.end, args.step_hours)
    return crop_to_multiple_of_4(da)


def chrono_split(da, frac=(0.7, 0.15, 0.15)):
    """Chronological split. Never shuffle time series across the split (leakage)."""
    n = da.sizes["time"]
    a, b = int(n * frac[0]), int(n * (frac[0] + frac[1]))
    return da.isel(time=slice(0, a)), da.isel(time=slice(a, b)), da.isel(time=slice(b, None))


def lat_weights(lat):
    w = np.cos(np.deg2rad(np.asarray(lat, dtype="float64")))
    return w / w.mean()


# ------------------------------------------------------- climatology + baselines
class HarmonicClimatology:
    """Smooth climatology: per hour-of-day, mean + 3 annual harmonics per grid point.

    Fitted on TRAIN data only. Far less noisy than a raw day-of-year average when
    you only have a few years of data, and it works for any date.
    """

    def __init__(self, n_harm=3):
        self.n_harm, self.coef, self.shape = n_harm, {}, None

    def _design(self, times):
        ti = pd.DatetimeIndex(times)
        ph = 2 * np.pi * ti.dayofyear.values / 365.25
        cols = [np.ones(len(ti))]
        for k in range(1, self.n_harm + 1):
            cols += [np.cos(k * ph), np.sin(k * ph)]
        return np.stack(cols, 1), ti.hour.values

    def fit(self, da):
        X, hr = self._design(da.time.values)
        y = da.values.reshape(len(hr), -1).astype("float64")
        for h in np.unique(hr):
            m = hr == h
            self.coef[h] = np.linalg.lstsq(X[m], y[m], rcond=None)[0]
        self.shape = da.shape[1:]
        return self

    def __call__(self, times):
        X, hr = self._design(times)
        out = np.empty((len(hr), int(np.prod(self.shape))), dtype="float32")
        for h in np.unique(hr):
            m = hr == h
            out[m] = X[m] @ self.coef[h]
        return out.reshape((len(hr),) + tuple(self.shape))


def climatology(train):
    return HarmonicClimatology().fit(train)


def clim_lookup(clim, times):
    return clim(times)


def fit_rho(train, clim, lead):
    """Damping factor for anomaly persistence, fitted on train only."""
    a = train.values - clim_lookup(clim, train.time.values)
    return float((a[:-lead] * a[lead:]).sum() / (a[:-lead] ** 2).sum())


def baseline_forecasts(values, times, clim, lead, rho, idx):
    c_init = clim_lookup(clim, times[idx])
    c_valid = clim_lookup(clim, times[idx + lead])
    x0 = values[idx]
    return {
        "persistence": x0,
        "climatology": c_valid,
        "damped_anomaly_persistence": c_valid + rho * (x0 - c_init),
    }


# ----------------------------------------------------------------- metrics
# Arrays are (N, H, W); w is the latitude weight vector of length H (mean 1).
def rmse(pred, truth, w):
    return float(np.sqrt((((pred - truth) ** 2).mean(axis=(0, 2)) * w).mean()))


def acc(pred, truth, clim, w):
    """Anomaly correlation coefficient, the standard NWP skill score."""
    fa, ta, ww = pred - clim, truth - clim, w[None, :, None]
    den = np.sqrt((ww * fa ** 2).sum() * (ww * ta ** 2).sum())
    return float((ww * fa * ta).sum() / den) if den > 0 else float("nan")


def crps_fair(ens, truth, w):
    """Fair ensemble CRPS. ens is (M, N, H, W), truth is (N, H, W)."""
    M = ens.shape[0]
    t1 = np.abs(ens - truth[None]).mean(axis=0)
    t2 = np.zeros_like(t1)
    for i in range(M):
        for j in range(M):
            if i != j:
                t2 += np.abs(ens[i] - ens[j])
    t2 /= 2 * M * (M - 1)
    return float(((t1 - t2).mean(axis=(0, 2)) * w).mean())


def ens_spread(ens, w):
    return float(np.sqrt((ens.var(axis=0, ddof=1).mean(axis=(0, 2)) * w).mean()))


# -------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    add_data_args(p)
    args = p.parse_args()
    da = load_data(args)
    train, val, test = chrono_split(da)
    clim = climatology(train)
    w = lat_weights(da.lat.values)
    times, values = test.time.values, test.values
    os.makedirs(args.out, exist_ok=True)
    print(f"grid {da.sizes['lat']}x{da.sizes['lon']}, steps: train {len(train.time)}, "
          f"val {len(val.time)}, test {len(test.time)}")
    print("\n| lead (h) | method | RMSE (K) | ACC |\n|---|---|---|---|")
    results = {}
    for lead in args.lead_steps:
        rho = fit_rho(train, clim, lead)
        idx = np.arange(1, len(times) - lead)
        truth = values[idx + lead]
        c_valid = clim_lookup(clim, times[idx + lead])
        preds = baseline_forecasts(values, times, clim, lead, rho, idx)
        results[lead] = {"rho": rho}
        for name, pr in preds.items():
            r, a = rmse(pr, truth, w), acc(pr, truth, c_valid, w)
            results[lead][name] = {"rmse": r, "acc": a}
            print(f"| {lead * args.step_hours} | {name} | {r:.3f} | {"n/a" if np.isnan(a) else f"{a:.3f}"} |")
    with open(os.path.join(args.out, "baselines.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
