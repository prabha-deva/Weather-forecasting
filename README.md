# Mini weather-forecasting project (South Asia, 2 m temperature)

Purpose: show, with real code on GitHub, that you can build a **reproducible
spatiotemporal ML workflow with proper baselines and uncertainty** — the exact
skills the MBZUAI AI-for-Weather-Forecasting Research Engineer post asks for.
It is not meant to beat a state-of-the-art model.

| What the job asks for | Where it is in this project |
|---|---|
| ML on weather / spatial data, Python + PyTorch | `train_unet.py` (U-Net on a lat/lon grid) |
| Weather datasets (reanalysis), xarray / NetCDF / Zarr | `load_real()` in `data_and_baselines.py` |
| Establish appropriate baselines | persistence, climatology, damped anomaly persistence |
| Forecast evaluation | latitude-weighted RMSE, ACC, per-lead results |
| Probabilistic forecasting / uncertainty | seed ensemble, fair CRPS, ensemble spread |
| Reproducible workflows, Git, containers | fixed seeds, chronological split, JSON results, optional MLflow |

## Testing status (be honest about this in your repo)

- `data_and_baselines.py`: run end-to-end on the built-in synthetic data, and the
  CRPS / spread / RMSE functions were sanity-checked on toy ensembles.
- `train_unet.py`: passes a syntax check only. PyTorch could not be installed in
  the environment this was written in, so **run the synthetic dry run first and
  fix anything that breaks before using real data.**
- Real-data loading was not tested here (no access to the data servers). The
  dataset paths and variable names depend on the source you pick.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas xarray zarr netcdf4 dask torch mlflow
pip install gcsfs        # only if you read a gs:// Zarr store
```

## Step 1: dry run (no data, ~minutes)

```bash
python data_and_baselines.py --source synthetic --lead-steps 1 2 4 8
python train_unet.py --source synthetic --lead-steps 4 --epochs 3 --members 2
```

## Step 2: get real data (choose one)

**Option A, WeatherBench 2 (easiest, no account).** Search "WeatherBench 2 data
guide" and pick a coarse 6-hourly ERA5 Zarr (about 1.5 degrees or coarser). Check
the guide for the current path and variable names; do not trust any path from memory.

```bash
python data_and_baselines.py --source file --path <ZARR_PATH> --var 2m_temperature \
  --lat-range 5 38 --lon-range 65 100 --start 2000-01-01 --end 2022-12-31
```

**Option B, ERA5 from the Copernicus Climate Data Store (free account).** Request
"ERA5 hourly data on single levels", variable 2m temperature, area roughly
38N / 65E / 5N / 100E, 6-hourly times (00, 06, 12, 18), a coarse grid (1 degree)
and 15-20 years. Save as NetCDF, then pass `--path file.nc --var t2m`. Coordinate
names `latitude` / `longitude` / `valid_time` are renamed automatically.

Keep the grid small. 1 degree over South Asia is about 33 x 35 points, which trains
on a laptop CPU.

## Step 3: run for several leads and tabulate

```bash
for L in 1 2 4 8; do
  python train_unet.py --source file --path <PATH> --var <VAR> \
    --lat-range 5 38 --lon-range 65 100 --start 2000-01-01 --end 2022-12-31 \
    --lead-steps $L --epochs 15 --members 3 --mlflow
done
```
With 6-hourly data, leads 1, 2, 4, 8 = 6 h, 12 h, 24 h, 48 h. Results land in
`results/unet_lead*.json`. Make one table: lead vs RMSE / ACC for each baseline
and the U-Net, plus CRPS and spread for the ensemble.

## Suggested schedule (one focused week)

| Day | Task |
|---|---|
| 1 | Synthetic dry run. Fix any bugs. Make the GitHub repo and push. |
| 2 | Get real data. Open it with xarray, plot a map and a time series. Learn the NetCDF / Zarr structure. |
| 3 | Baselines on real data. Check that climatology and persistence behave sensibly. |
| 4 | Train the U-Net for 24 h lead. Compare with the baselines. |
| 5 | Other leads, ensemble, CRPS. Write down what worked and what did not. |
| 6 | Write the README with results table, 2-3 plots, limitations. Link it from your CV. |
| 7 | Apply, using the project in your cover letter and research statement. |

## What to report (and how to describe it honestly)

- Beat the baselines? Say by how much. **Did not beat them? Say so and why.** A
  clear failure analysis is a better research-engineer signal than a hidden one.
- Always state: grid size, years, train/val/test split, one variable only.
- Known simplifications: coarse grid, one variable, small model, 3-member ensemble.

CV bullet (fill in the real numbers; do not submit with the brackets):
> Built a reproducible ERA5 2 m temperature forecasting pipeline for South Asia
> (xarray, PyTorch): baselines, U-Net correction model and a 3-member ensemble;
> [X]% lower RMSE than damped persistence at [24] h lead, evaluated with
> latitude-weighted RMSE, ACC and CRPS.

Cover-letter line:
> I do not yet have a weather-forecasting publication, so I built a small ERA5
> forecasting pipeline to learn the workflow in practice: [GitHub link].

## Things to learn while you do it (short list)

- xarray: `open_zarr`, `sel`, `groupby`, lazy loading with dask
- Why splits must be chronological, and why climatology is fitted on train only
- Why persistence is a hard baseline at short leads and climatology wins at long ones
- ACC (anomaly correlation) and CRPS (probabilistic skill): one paragraph each
- Latitude weighting: grid cells shrink toward the poles

## Limits of this starter

Single variable, coarse grid, deterministic seed ensemble (not a calibrated
ensemble system), no data assimilation. These are fine for a portfolio project
but say so in your write-up.
