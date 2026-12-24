"""Determinism tests: identical seed must yield byte-identical FireSim outputs."""

import torch

from prometheus.simulation.engine import FireSim, load_sim_config


def test_same_seed_gives_identical_output():
    cfg = load_sim_config("configs/sim.yaml")
    sim = FireSim(cfg, device="cpu")

    def run_once(seed: int) -> torch.Tensor:
        batch = sim.random_batch(2, seed=seed)
        gen = torch.Generator(device="cpu").manual_seed(seed)
        cur = batch
        for _ in range(12):
            cur, _ = sim.step(cur, gen)
        return cur.state

    out_a = run_once(1234)
    out_b = run_once(1234)
    out_c = run_once(5678)

    assert torch.equal(out_a, out_b)
    assert not torch.equal(out_a, out_c)
