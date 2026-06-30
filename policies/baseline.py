"""Baseline policies for the Stationary setting (greedy, random, and fixed-weight MOO).

Stationary action space per community: food_harvest_weight, wood_harvest_weight, and
aggressiveness in [0, 1]; clay gets remaining workdays after food and wood.
"""

import jax
import jax.numpy as jnp

import sys, os
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from env.sagascape_env_jax import AgentState, WorldState, SAGAParams


def greedy_policy(agent: AgentState, state: WorldState,
                  params: SAGAParams, key: jax.Array) -> dict:
    """Full-effort greedy policy (food, wood, aggressiveness all 1.0)."""
    N = params.food_req.shape[0]
    return {
        "food_harvest_weight": jnp.ones(N, dtype=jnp.float32),
        "wood_harvest_weight": jnp.ones(N, dtype=jnp.float32),
        "aggressiveness":      jnp.ones(N, dtype=jnp.float32),
    }


def random_policy(agent: AgentState, state: WorldState,
                  params: SAGAParams, key: jax.Array) -> dict:
    """Random effort policy: uniform draw per community per dimension."""
    N = params.food_req.shape[0]
    sk1, sk2, sk3 = jax.random.split(key, 3)
    return {
        "food_harvest_weight": jax.random.uniform(sk1, (N,)),
        "wood_harvest_weight": jax.random.uniform(sk2, (N,)),
        "aggressiveness":      jax.random.uniform(sk3, (N,)),
    }


def moo_policy(weights: jax.Array):
    """Factory returning a policy with a fixed resource-weight vector.

    weights: (3,) array [food_w, wood_w, clay_w] summing to 1. Used to sweep weight
    vectors across the resource simplex; aggressiveness is held fixed at 1.0.
    """
    def policy(agent, state, params, key):
        N = params.food_req.shape[0]
        food_w, wood_w = weights[0], weights[1]
        return {
            "food_harvest_weight": jnp.full((N,), food_w, dtype=jnp.float32),
            "wood_harvest_weight": jnp.full((N,), wood_w, dtype=jnp.float32),
            "aggressiveness":      jnp.ones(N, dtype=jnp.float32),
        }
    return policy


# Canonical MOO weight vectors (resource simplex corners, edges, and centre).
MOO_WEIGHTS = {
    "equal":      jnp.array([1/3, 1/3, 1/3]),
    "food_only":  jnp.array([1.0, 0.0, 0.0]),
    "wood_only":  jnp.array([0.0, 1.0, 0.0]),
    "clay_only":  jnp.array([0.0, 0.0, 1.0]),
    "food_wood":  jnp.array([0.5, 0.5, 0.0]),
    "food_clay":  jnp.array([0.5, 0.0, 0.5]),
    "wood_clay":  jnp.array([0.0, 0.5, 0.5]),
}
