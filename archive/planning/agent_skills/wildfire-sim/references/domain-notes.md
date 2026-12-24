# Prometheus Domain Notes

Authoritative reference for units, tensor schema, cell states, cellular-automata
spread equations, and evaluation parameters.

## 1. Fixed operational contract

| Parameter | Value |
|---|---|
| Grid shape | `64 × 64` cells (`H × W`) |
| Cell size | `100.0 m × 100.0 m` (`1.0 ha` per cell) |
| Time step | `10.0 min` |
| Area conversion | `1 cell = 10,000 m² = 1.0 ha = 0.01 km²` |

## 2. Internal tensor schema (`DatasetAdapter` output)

Every `DatasetAdapter` produces a dictionary with float32 arrays of shape `(H, W)`:

| Channel index | Name | Units / range | Notes |
|---|---|---|---|
| 0 | `elevation_m` | metres (m) | Typically 800–2500 m (hill/ridge proxy) |
| 1 | `slope_deg` | degrees `[0, 90)` | Derived via `arctan(|∇z|)` if not supplied |
| 2 | `fuel_density` | dimensionless `[0, 1]` | `0` = non-burnable |
| 3 | `fuel_moisture` | fraction `[0, 1]` | Dry ≈ 0.05–0.12, wet ≈ 0.30+ |
| 4 | `wind_u_mps` | m/s (+east / +col) | Met wind converted to "blowing toward" vector |
| 5 | `wind_v_mps` | m/s (+north / −row) | Note: row index increases southward |
| 6 | `prior_fire_mask` | `{0, 1}` float | Active burning cells at step `t` |
| 7 | `ignition_risk` | probability `[0, 1]` | Prior static or predicted risk map |

## 3. Cell fire states (`uint8`)

| Code | Name | Meaning |
|---|---|---|
| `0` | `UNBURNED` | Eligible to ignite if `fuel_density > 0` |
| `1` | `BURNING` | Actively burning; spreads to 8-connected neighbours |
| `2` | `BURNED` | Fuel exhausted; no longer spreads |
| `3` | `CONTAINED` | Actively suppressed / prometheus constructed |

## 4. Cellular-automata spread model (`simulation/physics.py`)

For each unburned burnable neighbour `j` adjacent to burning cell `i` along unit
direction vector `d_ij` (8-neighbourhood; diagonals scaled by `1/√2`):

1. **Base fuel rate:** `R_fuel = base_spread_rate(fuel_type[j]) * (0.4 + 0.6 * fuel_density[j])`
2. **Moisture damping (extinction factor):**
   `M_factor = max(0, 1 - (moisture[j] / moisture_extinction[j])^2)`
3. **Wind alignment (exponential Rothermel-inspired directional factor):**
   Let `w` be the cell's wind vector `(wind_u, -wind_v)` in `(col, row)` coordinates,
   speed `s = ||w||`, and `cos_theta = dot(d_ij, w) / max(s, eps)`.
   `W_factor = exp(c_w * s * max(cos_theta, -0.5))` clamped to avoid numerical blowup.
4. **Slope factor (upslope accelerates, downslope slows):**
   `slope_ij = (elevation[j] - elevation[i]) / distance_ij_m`
   `S_factor = exp(c_s * clamp(slope_ij, -0.6, 0.8))`
5. **Combined single-neighbour ignition probability per 10-min step:**
   `p_ij = clip(p_0 * R_fuel * M_factor * W_factor * S_factor * diag_weight * intensity[i], 0, 0.98)`
6. **Aggregation over all burning neighbours:**
   `P_ignite[j] = 1 - prod_i (1 - p_ij)`
7. **Deterministic seeding:** uses `np.random.Generator` seeded from scenario config.

## 5. Evaluation Parameters (official, qualitative — weighting TBD)

`src/prometheus/evaluation/metrics.py` records every category without assuming
unpublished weights:

1. Data quality & preprocessing effectiveness
2. Predictive model performance & validation
3. Accuracy/consistency of simulation logic
4. Resource allocation & coordination efficiency
5. Total burned area & containment time
6. Resource consumption & unit travel distance
7. Adaptability to changing environmental conditions
8. Functional implementation & technical understanding
