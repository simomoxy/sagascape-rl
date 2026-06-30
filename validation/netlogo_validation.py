"""Tick-1 aggregate-stock validation of the JAX environment against NetLogo SAGAscape.

Reproduces the deterministic tick-1 comparison reported in the paper supplement:
security factor fixed at 1.5, bad harvests disabled, and community populations
scaled so the active total population matches NetLogo's 12,492 inhabitants (the
agents are the communities; population is an attribute summed across them). Run
it after placing the original SAGAscape data under ``Sagascape/data/`` (see
``data/README.md``):

    python validation/netlogo_validation.py

Population, clay, and wood agree with NetLogo to within measurement precision;
food diverges (the two implementations draw independent per-community population
samples, so per-community workday budgets and patch-selection sequences differ).
"""
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.data import build_params_from_gis
from env.sagascape_env_jax import SAGAscapeEnvJax
from policies.baseline import greedy_policy

# NetLogo SAGAscape tick-1 aggregate stocks (deterministic mode), from the paper.
NETLOGO_REFERENCE = {
    "population": 12492.0,   # total inhabitants summed across communities (the agents)
    "clay": 127.54,     # tonnes
    "wood": -9599.0,    # m^3 (negative: tick-1 demand exceeds standing stock)
    "food": 3435.0,     # tonnes
}


def run_tick1_validation(data_root=None, seed=42):
    """Run tick-1 deterministic on the Iron Age Archaic landscape with the
    population scaled to NetLogo's total. Returns a dict of JAX aggregates."""
    # First pass at scale 1.0 to measure the active (Iron Age) population total.
    p0, _, _ = build_params_from_gis(
        period="iron_age_archaic", initial_tick=0, use_fire=False,
        population_scale=1.0, data_root=data_root,
    )
    active0 = np.asarray(p0.start_tick) <= 0
    active_pop = float(np.asarray(p0.population)[active0].sum())
    scale = NETLOGO_REFERENCE["population"] / active_pop

    params, _, _ = build_params_from_gis(
        period="iron_age_archaic", initial_tick=0, use_fire=False,
        population_scale=scale, data_root=data_root,
    )
    key = jax.random.PRNGKey(seed)
    sk1, key = jax.random.split(key)
    agent, state, _ = SAGAscapeEnvJax.reset(params, sk1)

    action = greedy_policy(agent, state, params, key)
    action["deterministic_mode"] = True  # security factor 1.5, bad harvests off
    agent, _, params, _ = SAGAscapeEnvJax.step(
        agent, state, params, key, jnp.int32(0), action=action,
    )

    m = np.asarray(agent.active, dtype=bool)
    return {
        "population": float(np.asarray(params.population)[m].sum()),
        "clay": float(np.asarray(agent.clay_stock)[m].sum()),
        "wood": float(np.asarray(agent.wood_stock)[m].sum()),
        "food": float(np.asarray(agent.food_stock)[m].sum()),
    }


def main():
    jax_vals = run_tick1_validation()
    print("\nTick-1 aggregate stocks: JAX vs NetLogo SAGAscape\n")
    print(f"{'Metric':<12}{'JAX':>12}{'NetLogo':>12}{'Rel. error':>12}")
    print("-" * 48)
    for k in ("population", "clay", "wood", "food"):
        jx, nl = jax_vals[k], NETLOGO_REFERENCE[k]
        rel = abs(jx - nl) / abs(nl) if nl else float("nan")
        print(f"{k:<12}{jx:>12.2f}{nl:>12.2f}{rel:>11.1%}")


if __name__ == "__main__":
    main()
