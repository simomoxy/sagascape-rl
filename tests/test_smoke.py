"""Smoke tests: a few MAPPO training steps on synthetic data for both action spaces."""
import math
import os
import sys

import jax
import jax.numpy as jnp
from flax import linen

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from run_stationary import _make_synthetic_params
from policies.ppo import run, PPOParams, ACParams


def _train(action_dim, mobile_reward_params=None):
    key = jax.random.PRNGKey(0)
    params = _make_synthetic_params(N=5, H=20, W=20, seed=0)
    ppo = PPOParams(
        gamma=0.999, gae_lambda=0.99, clip_coeff=0.2, critic_coeff=0.5,
        entropy_coeff=0.01, max_grad_norm=0.5, adam_eps=1e-5,
        episode_length=10, n_minibatches=1, n_epochs=2, n_episodes=2,
    )
    ac = ACParams(
        learning_rate=1e-4, obs_dim=12, action_dim=action_dim,
        layer_width=16, n_layers=2, activation=linen.tanh,
    )
    return run(
        key, ppo, ac, params,
        reward_weights=jnp.array([1 / 3, 1 / 3, 1 / 3], dtype=jnp.float32),
        output_dir=None,
        mobile_reward_params=mobile_reward_params,
    )


def test_stationary_smoke():
    _train(action_dim=4)


def test_mobile_smoke():
    _train(
        action_dim=7,
        mobile_reward_params={
            "period": "iron_age_archaic",
            "target_period": "achaemenid_hellenistic",
            "data_root": None,
        },
    )
