# Manual Downloads Checklist (Supplementary Datasets)

These datasets require a free login/API key and are **optional** supplements.
The core Prometheus platform runs fully offline without them using `FireSim`
synthetic generation and `data/reference/scott_burgan_40.csv`.

1. **Next Day Wildfire Spread (Kaggle)** — `fantineh/next-day-wildfire-spread`
   - Place `~/.kaggle/kaggle.json` and download into `data/external/ndws/`.
2. **US Fire Occurrence Database (FPA FOD)** — Kaggle SQLite copy
   - Download into `data/external/fpa_fod/`.
3. **NASA FIRMS Active Fire Detections** — requires free `FIRMS_MAP_KEY`
   - Set `FIRMS_MAP_KEY` in local `.env` (never commit `.env`).
   - Download Tamil Nadu & Kerala detections into `data/external/firms/`.
4. **WildfireSpreadTS (Zenodo)** — NeurIPS 2023 Datasets Track
   - Download into `data/external/wildfirespreadts/`.
5. **Copernicus GLO-30 / SRTM 30 m DEM (Nilgiris tile)**
   - Download a 6.4 km × 6.4 km tile over Ooty into `data/external/dem/`.
