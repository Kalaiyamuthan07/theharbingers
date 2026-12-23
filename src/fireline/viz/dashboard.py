"""Offline Streamlit dashboard — baseline vs. optimised split-screen replay.

Renders strictly from local NumPy arrays and Plotly figures (zero tiled web
basemaps, zero network calls).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from fireline.agents.coordinator import GreedyCoordinator
from fireline.config import DEFAULT_SCENARIO_CONFIG, load_scenario
from fireline.data.synthetic import generate_scenario
from fireline.evaluation.metrics import evaluate_comparison
from fireline.predictive.infer import predict_spread_with_uncertainty
from fireline.simulation.grid import run_simulation

st.set_page_config(page_title="Fireline — Wildfire Command", layout="wide")


def _make_fire_figure(
    grid_step: np.ndarray,
    elevation: np.ndarray,
    title: str,
    unit_trails: dict[str, list[tuple[int, int]]] | None = None,
    step_idx: int = 0,
) -> go.Figure:
    """Render a 64x64 grid state overlaid on local elevation contours."""
    colorscale = [
        [0.0, "#1e3a2f"],  # 0 unburned
        [0.33, "#f97316"],  # 1 burning
        [0.66, "#374151"],  # 2 burned
        [1.0, "#38bdf8"],  # 3 contained
    ]
    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            z=grid_step,
            zmin=0,
            zmax=3,
            colorscale=colorscale,
            showscale=False,
            hovertemplate="row=%{y}, col=%{x}, state=%{z}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Contour(
            z=elevation,
            showscale=False,
            contours=dict(coloring="lines", showlabels=False),
            line=dict(color="rgba(255,255,255,0.18)", width=1),
            hoverinfo="skip",
        )
    )
    if unit_trails:
        for uid, trail in unit_trails.items():
            sub = trail[: step_idx + 1] if step_idx + 1 < len(trail) else trail
            if not sub:
                continue
            ys = [p[0] for p in sub]
            xs = [p[1] for p in sub]
            fig.add_trace(
                go.Scatter(
                    x=xs,
                    y=ys,
                    mode="lines+markers",
                    name=uid,
                    marker=dict(size=6, line=dict(color="white", width=1)),
                    line=dict(width=2),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[xs[-1]],
                    y=[ys[-1]],
                    mode="markers+text",
                    text=[uid],
                    textposition="top center",
                    textfont=dict(color="white", size=10),
                    marker=dict(size=10, color="#facc15", line=dict(color="black", width=1)),
                    showlegend=False,
                )
            )
    fig.update_layout(
        title=title,
        height=460,
        margin=dict(l=10, r=10, t=38, b=10),
        yaxis=dict(autorange="reversed", scaleanchor="x", title="Row"),
        xaxis=dict(title="Col"),
    )
    return fig


@st.cache_data(show_spinner=False)
def _run_cached(seed: int, steps: int):
    cfg = load_scenario(DEFAULT_SCENARIO_CONFIG)
    landscape = generate_scenario(cfg, seed=seed)
    base_res = run_simulation(landscape, cfg, strategy="baseline", steps=steps, seed=seed)
    opt_res = run_simulation(
        landscape,
        cfg,
        strategy="greedy_optimised",
        coordinator=GreedyCoordinator(),
        steps=steps,
        seed=seed,
    )
    scorecard = evaluate_comparison(base_res, opt_res)
    return landscape, base_res, opt_res, scorecard


def main() -> None:
    st.title("🔥 Fireline — Autonomous Wildfire Simulation & Containment")
    st.caption("Offline 64×64 · 100 m/cell · 10-min step · PyTorch + NumPy + Hungarian allocation")

    with st.sidebar:
        st.header("Scenario Controls")
        seed = st.number_input("Seed", min_value=0, max_value=9999, value=42, step=1)
        steps = st.slider(
            "Simulation Steps (10 min each)", min_value=20, max_value=72, value=60, step=4
        )
        show_risk = st.checkbox("Show PyTorch Risk & Uncertainty Panel", value=True)
        run_btn = st.button("Re-run", type="primary")
        if run_btn:
            st.cache_data.clear()

    landscape, base_res, opt_res, scorecard = _run_cached(int(seed), int(steps))
    max_t = max(len(base_res.grid_history), len(opt_res.grid_history)) - 1
    t = st.slider(
        "Replay Step (10-min intervals)", min_value=0, max_value=max_t, value=min(24, max_t)
    )
    t_b = min(t, len(base_res.grid_history) - 1)
    t_o = min(t, len(opt_res.grid_history) - 1)

    # Top KPI delta banner
    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Baseline Burned (ha)",
        f"{scorecard['baseline']['total_burned_area_ha']}",
    )
    c2.metric(
        "Optimised Burned (ha)",
        f"{scorecard['optimised']['total_burned_area_ha']}",
        delta=f"-{scorecard['deltas']['burned_area_reduction_pct']}%",
        delta_color="inverse",
    )
    c3.metric(
        "Containment Time (min)",
        str(scorecard["optimised"]["containment_time_min"]),
        help="Time until 0 active burning cells for the containment patience window.",
    )
    c4.metric(
        "Water / Travel (km)",
        (
            f"{scorecard['optimised']['total_water_consumed']} / "
            f"{scorecard['optimised']['total_unit_distance_km']}"
        ),
    )

    # Split-screen replay
    left, right = st.columns(2)
    with left:
        st.plotly_chart(
            _make_fire_figure(
                base_res.grid_history[t_b],
                landscape.elevation_m,
                f"Baseline (No Intervention) — t={t_b * 10} min",
            ),
            use_container_width=True,
        )
    with right:
        st.plotly_chart(
            _make_fire_figure(
                opt_res.grid_history[t_o],
                landscape.elevation_m,
                f"Optimised (Multi-Agent Hungarian) — t={t_o * 10} min",
                unit_trails=opt_res.unit_trails,
                step_idx=t_o,
            ),
            use_container_width=True,
        )

    # Burned area progression chart
    curve_fig = go.Figure()
    curve_fig.add_trace(
        go.Scatter(
            y=base_res.cumulative_burned_curve,
            name="Baseline (ha)",
            line=dict(color="#ef4444", width=2.5),
        )
    )
    curve_fig.add_trace(
        go.Scatter(
            y=opt_res.cumulative_burned_curve,
            name="Optimised (ha)",
            line=dict(color="#22c55e", width=2.5),
        )
    )
    curve_fig.update_layout(
        title="Cumulative Burned Area Progression (ha)",
        xaxis_title="Step (10 min)",
        yaxis_title="Area (ha)",
        height=300,
    )
    st.plotly_chart(curve_fig, use_container_width=True)

    # Optional PyTorch MC-dropout risk + uncertainty
    if show_risk:
        ckpt = Path("data/04_predictions/fire_unet.pt")
        st.subheader("PyTorch FireUNet — Spread Probability & Uncertainty (MC-Dropout)")
        if ckpt.exists():
            mean_p, std_p = predict_spread_with_uncertainty(
                landscape.as_tensor_dict(), checkpoint_path=ckpt, mc_samples=6
            )
            r1, r2 = st.columns(2)
            with r1:
                st.plotly_chart(
                    go.Figure(go.Heatmap(z=mean_p, colorscale="Hot")).update_layout(
                        title="Predicted Ignition Probability",
                        height=320,
                        yaxis=dict(autorange="reversed"),
                    ),
                    use_container_width=True,
                )
            with r2:
                st.plotly_chart(
                    go.Figure(go.Heatmap(z=std_p, colorscale="Viridis")).update_layout(
                        title="Epistemic Uncertainty (σ)",
                        height=320,
                        yaxis=dict(autorange="reversed"),
                    ),
                    use_container_width=True,
                )
        else:
            st.info(
                "No trained checkpoint found at `data/04_predictions/fire_unet.pt`. "
                "Run `fireline train` to populate."
            )

    # Mission log + scorecard JSON
    col_log, col_sc = st.columns(2)
    with col_log:
        st.subheader("Mission Log (Offline Templates)")
        st.text_area("Events", "\n".join(opt_res.mission_log[-30:]), height=240)
    with col_sc:
        st.subheader("Official Evaluation Scorecard")
        st.json(scorecard["evaluation_parameters"])


if __name__ == "__main__":
    main()
