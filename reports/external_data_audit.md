# External Real-World Datasets Audit (`data/external/`)

All 8 uploaded zip archives were extracted into `data/external/` (keeping `data/01_raw/` reserved strictly for the organiser Blackout datasets).

## Inventory & Deduplication

| Archive | File | SHA-256 (12) | Rows | Cols | Role in Prometheus |
|---|---|---|---:|---:|---|
| `algerian_forest_fires` | `Algerian_forest_fires_dataset_UPDATE.csv` | `3be9ea1575c0` | 247 | 1* | Same dataset with banner header (see `archive_4`) |
| `archive_4` | `Algerian_forest_fires_dataset.csv` | `8b7a56c6cbd1` | 243 clean | 14 | **Real ignition classification** (`fire` / `not fire` from weather + FWI) |
| `forest_fires` | `forestfires.csv` | `0d6586a1fa52` | 517 | 13 | **Real Portugal burned-area & weather** (`area > 0` check) |
| `archive_3` | `forestfires.csv` | `0d6586a1fa52` | 517 | 13 | Duplicate of `forest_fires/forestfires.csv` (deduplicated) |
| `archive_5` | `forestfires.csv` | `0d6586a1fa52` | 517 | 13 | Duplicate of `forest_fires/forestfires.csv` (deduplicated) |
| `covertype` | `covtype.data.gz` | — | 581,012 | 55 | **Real terrain → fuel/cover class** (`elevation`, `slope`, `aspect`, `dist_to_fire_points` → 7 classes) |
| `archive_2` | `amazon.csv` | `04a70a832e3a` | 6,454 | 5 | Regional historical context (Brazil fire counts 1998–2017) |
| `archive_6` | `datafile.csv` | `c986d80b50fd` | 35 | 4 | Regional historical context (India States/UTs fire counts 2008–2011) |

## Scope & Integrity Guarantees
- Zero overlap with `data/01_raw/`, `CAL01`, `BLIND01`, or `BLIND02`.
- All metrics labelled `is_synthetic: false` and include SHA-256 data hashes.
- **Note on web downloads:** The execution shell blocks outbound PyPI/internet (`os error 10013`), so training uses strictly these 8 uploaded real-world archives completely offline.
