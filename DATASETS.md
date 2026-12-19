# Essential datasets — Fireline

Mandatory per the problem statement: use the organiser's provided core
simulation datasets, with supplementary data where relevant. Everything
below is **supplementary** — real-world data to calibrate the synthetic
generator, pretrain the predictive model, and sanity-check spread behaviour.

| Dataset | What it gives you | Where |
|---|---|---|
| **Next Day Wildfire Spread** | Curated 2D raster samples (elevation, veg, drought, wind, temp, humidity, prior fire -> next-day fire) | kaggle.com/datasets/fantineh/next-day-wildfire-spread |
| **WildfireSpreadTS** | 607 wildfire events (2018–2021), ~13,600 daily multi-channel images, 23 channels | HuggingFace / GitHub (arXiv:2502.12003) |
| **SRTM 30m DEM** | Elevation -> slope & aspect resampled to 100 m | opentopography.org / earthexplorer.usgs.gov |
| **LANDFIRE** | US fuel model layers (FBFM40), canopy cover/height | landfire.gov |
| **ERA5 / NOAA** | Historical wind speed/direction, temperature, humidity, precipitation | cds.climate.copernicus.eu / noaa.gov |
| **NASA FIRMS** | Active fire detections for ignition realism | firms.modaps.eosdis.nasa.gov |
| **MODIS Burned Area (MCD64A1)** | Historical burned-area growth sanity check | NASA Earthdata / GEE |

## Organiser-provided data

1. **Core simulation datasets** — drop in `data/01_raw/` and register an adapter in `src/fireline/data/loaders.py`.
2. **Hour-12 surprise dataset ("the fog descends")** — drop in `data/05_hour12_dropzone/` and run `scripts/hour12_adapt.py`.

## Synthetic data (always available offline)

`src/fireline/data/synthetic.py` generates realistic terrain, fuel patches (per `config/fuel_models.yaml`), moisture gradients, and wind fields with zero network access.
