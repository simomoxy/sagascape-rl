"""Episode runner for the fixed-policy baseline; CSV output matches ppo.run() for comparison."""

import csv
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from env.sagascape_env_jax import SAGAscapeEnvJax
from policies.baseline import greedy_policy, random_policy
from policies.ppo import _LOG_FIELDS



def run_baseline(
    key,
    saga_params,
    n_episodes: int,
    episode_length: int,
    reward_weights=None,
    policy_fn=None,
    output_dir: str = None,
    start_tick: int = 0,
    save_eval_data: bool = False,
):
    """Run a fixed policy for n_episodes and log viability stats.

    policy_fn: callable(agent, state, params, key) -> action_dict, defaulting to
    greedy_policy. CSV columns match ppo.run(); loss columns are NaN for baselines.
    """
    if reward_weights is None:
        reward_weights = jnp.array([1.0 / 3, 1.0 / 3, 1.0 / 3])
    if policy_fn is None:
        policy_fn = greedy_policy

    # Plain scan body; the outer run_episode @jax.jit caches the compiled program.
    def _step(carry, x):
        agent, state, key, tick, reward_sum, viab_sum = carry
        sk1, sk2 = jax.random.split(key)

        action = policy_fn(agent, state, saga_params, sk1)
        new_agent, new_state, new_params, new_key = SAGAscapeEnvJax.step(agent, state, saga_params, sk2, tick, action=action)

        reward    = SAGAscapeEnvJax.reward(new_agent, new_params, weights=reward_weights)
        viability = SAGAscapeEnvJax.viability(new_agent, new_params)

        new_reward_sum = reward_sum + reward.sum()
        new_viab_sum   = viab_sum + viability.sum(axis=0)

        return (new_agent, new_state, new_key, tick + jnp.int32(1), new_reward_sum, new_viab_sum), ()

    # Compile the full scan once; only episode 0 pays the compilation cost.
    @jax.jit
    def run_episode(init_carry):
        carry, _ = jax.lax.scan(_step, init_carry, xs=None, length=episode_length)
        return carry

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        log_path = os.path.join(output_dir, "training_log.csv")
    else:
        log_path = None

    all_stats = []
    csv_file  = open(log_path, "w", newline="") if log_path else None
    writer    = None
    if csv_file is not None:
        writer = csv.DictWriter(csv_file, fieldnames=_LOG_FIELDS)
        writer.writeheader()
        csv_file.flush()  # ensure header is visible before any episode completes

    t_run_start = time.time()

    try:
        for episode in range(n_episodes):
            t_ep_start = time.time()
            print(
                f"[{time.strftime('%H:%M:%S')}] Episode {episode:4d}/{n_episodes} starting "
                f"(elapsed {(t_ep_start - t_run_start)/60:.1f} min) ...",
                flush=True,
            )
            if episode == 0:
                print("  [Note: first episode triggers JAX JIT compilation — may take several minutes]",
                      flush=True)

            sk1, sk2, key = jax.random.split(key, 3)
            agent, state, _ = SAGAscapeEnvJax.reset(saga_params, sk1)

            N = saga_params.food_req.shape[0]
            init_carry = (
                agent,
                state,
                sk2,
                jnp.int32(start_tick),
                jnp.float32(0.0),
                jnp.zeros(3, dtype=jnp.float32),
            )
            carry = run_episode(init_carry)
            agent, state, key, tick, final_reward_sum, final_viab_sum = carry

            # Save per-community viability snapshot (end-of-episode)
            if save_eval_data and output_dir is not None:
                v = np.array(SAGAscapeEnvJax.viability(agent, saga_params))  # (N, 3)
                v_dir = os.path.join(output_dir, "community_viability")
                os.makedirs(v_dir, exist_ok=True)
                np.save(os.path.join(v_dir, f"ep_{episode:05d}.npy"), v)

            # Convert accumulated sums to means (fast - just scalar division)
            n_ticks = episode_length * N
            mean_reward = float(final_reward_sum / n_ticks)
            food_viability = float(final_viab_sum[0] / n_ticks)
            wood_viability = float(final_viab_sum[1] / n_ticks)
            clay_viability = float(final_viab_sum[2] / n_ticks)

            t_ep_end = time.time()
            row = {
                "episode":        episode,
                "mean_reward":    mean_reward,
                "food_viability": food_viability,
                "wood_viability": wood_viability,
                "clay_viability": clay_viability,
                "total_loss":    float("nan"),
                "policy_loss":   float("nan"),
                "value_loss":    float("nan"),
                "entropy_loss":  float("nan"),
                "kl_divergence": float("nan"),
            }
            all_stats.append(row)

            print(
                f"[{time.strftime('%H:%M:%S')}] Episode {episode:4d} done "
                f"({t_ep_end - t_ep_start:.1f}s) | "
                f"reward={row['mean_reward']:.3f} "
                f"(F={row['food_viability']:.2f} "
                f"W={row['wood_viability']:.2f} "
                f"C={row['clay_viability']:.2f})",
                flush=True,
            )

            if writer is not None:
                writer.writerow(row)
                csv_file.flush()

    finally:
        if csv_file is not None:
            csv_file.close()

    return all_stats
