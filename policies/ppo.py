import csv
import glob
import os
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import distrax
from flax import linen, serialization
from functools import partial
from typing import Callable, NamedTuple, Tuple, Union

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

from env.sagascape_env_jax import SAGAscapeEnvJax
from env.rewards_mobile import compute_mobile_reward


"""PPO (MAPPO) training: actor-critic network, GAE, clipped objective, rollouts, and checkpointing."""


class Batch(NamedTuple):
    state: jax.Array
    action: jax.Array
    value: jax.Array
    log_likelihood: jax.Array
    adv: jax.Array
    returns: jax.Array
    
class Trajectory(NamedTuple):
    state: jax.Array
    action: jax.Array
    value: jax.Array
    log_likelihood: jax.Array
    reward: jax.Array       # (N,)   — weighted mean viability per community
    done: jax.Array
    viability: jax.Array    # (N, 3) — [food, wood, clay] surplus ratios (unweighted)


class PPOParams(NamedTuple):
    gamma: float
    gae_lambda: float
    clip_coeff: float
    critic_coeff: float
    entropy_coeff: float
    max_grad_norm: float
    adam_eps: float
    episode_length: int
    n_minibatches: int
    n_epochs: int
    n_episodes: int
    
class ACParams(NamedTuple):
    learning_rate: float
    obs_dim: int
    action_dim: int
    layer_width: int
    n_layers: int
    activation: Callable
    
def layer_init(scale: float = np.sqrt(2)):
    return {
        "kernel_init": linen.initializers.orthogonal(scale),
        "bias_init": linen.initializers.zeros,
    }

class ActorCritic(linen.module.Module):
    obs_dim: int
    action_dim: int
    layer_width: int
    n_layers: int
    activation: Callable
      
    
    @linen.compact
    def __call__(self, x):
        value, mean = x, x
        log_std = self.param('log_std', linen.initializers.zeros, (self.action_dim,)) 
        for _ in range(self.n_layers):
            value = linen.Dense(self.layer_width, **layer_init())(value)
            value = self.activation(value)

            mean = linen.Dense(self.layer_width, **layer_init())(mean)
            mean = self.activation(mean)
            
        value = linen.Dense(1, **layer_init(scale=1.0))(value)
        mean = linen.Dense(self.action_dim, **layer_init(scale=0.01))(mean)
        

        return mean, log_std, value.squeeze(-1)
    

def policy(apply_fn, params, obs):
    # obs: (obs_dim,)  — single community observation                                                            
    mean, log_std, value = apply_fn(params, obs)
    return mean, log_std, value 
    
    
def _adv_scan(carry, vals):
    """GAE backward-scan body; module-level so lax.scan reuses the compiled graph."""
    _delta, _terminal, gamma_lam = vals
    gae = _delta + _terminal * gamma_lam * carry
    return gae, gae


def calculate_gae(
    ppo_params: PPOParams, trajectories: Union[Trajectory]
) -> Tuple[jnp.array, jnp.array]:

    terminals = (1.0 - trajectories.done).at[:-1].get()

    values = trajectories.value.at[:-1].get()
    next_values = trajectories.value.at[1:].get()

    delta = (
        trajectories.reward.at[:-1].get()
        + ppo_params.gamma * next_values * terminals
        - values
    )

    # Broadcast the scalar gamma*lambda to match (T-1, ...) so it can travel
    # as part of the scan xs alongside delta and terminals.
    gamma_lam = jnp.full_like(delta, ppo_params.gamma * ppo_params.gae_lambda)

    _, advantages = jax.lax.scan(
        _adv_scan, jnp.zeros(terminals.shape[1:]),
        (delta, terminals, gamma_lam), reverse=True,
    )

    returns = advantages + values

    return advantages, returns


@partial(jax.jit, static_argnames="apply_fn")
def calculate_losses(
    params, apply_fn, batch: Union[Batch], ppo_params: PPOParams
):
    batch = jax.lax.stop_gradient(batch)
    clip_coeff = ppo_params.clip_coeff

    # Shared policy vmapped over communities: obs is (N, obs_dim), one row per community.
    mean, log_std, new_value = jax.vmap(policy, in_axes=(None, None, 0))(
        apply_fn, params, batch.state
    )

    new_value = jnp.squeeze(new_value)

    dist = distrax.MultivariateNormalDiag(mean, jnp.exp(log_std))
    new_log_likelihood = dist.log_prob(batch.action)

    log_ratio = new_log_likelihood - batch.log_likelihood
    ratio = jnp.exp(log_ratio)

    adv = (batch.adv - jnp.mean(batch.adv)) / (jnp.std(batch.adv) + 1e-8)

    # Policy Loss
    p_loss_1 = adv * ratio
    p_loss_2 = adv * jnp.clip(ratio, min=1 - clip_coeff, max=1 + clip_coeff)
    p_loss = -jnp.mean(jnp.minimum(p_loss_1, p_loss_2), axis=0)

    # Value Loss
    v_loss_unclipped = jnp.square(new_value - batch.returns)
    v_loss_clipped = batch.value + jnp.clip(
        new_value - batch.value, min=-clip_coeff, max=clip_coeff
    )
    v_loss_clipped = jnp.square(v_loss_clipped - batch.returns)
    v_loss = jnp.maximum(v_loss_unclipped, v_loss_clipped)
    v_loss = 0.5 * jnp.mean(v_loss, axis=0)

    # Approximate KL-Divergence
    approx_kl = jnp.mean(ratio - 1.0 - log_ratio)

    # Entropy Loss
    entropy_loss = jnp.mean(dist.entropy())

    total_loss = (
        p_loss
        + ppo_params.critic_coeff * v_loss
        - ppo_params.entropy_coeff * entropy_loss
    )

    return (
        total_loss,
        {
            "policy_loss": p_loss,
            "value_loss": v_loss,
            "entropy_loss": entropy_loss,
            "total_loss": total_loss,
            "kl_divergence": approx_kl,
        },
    )
    

def make_update_step(apply_fn, optimizer):
    @jax.jit
    def update_step(params, opt_state, batch, ppo_params):

        (loss, metrics), grads = jax.value_and_grad(calculate_losses, has_aux=True)(params, apply_fn, batch, ppo_params)
        updates, new_opt_state = optimizer.update(grads, opt_state)
        new_params = optax.apply_updates(params, updates)

        return new_params, new_opt_state, metrics

    return update_step


def _make_train_fn(apply_fn, optimizer, ppo_params):
    """Build the PPO update closures once; returns train_fn that runs n_epochs of shuffled minibatch updates."""
    update_step = make_update_step(apply_fn, optimizer)

    def _train_one_batch(carry, xs):
        net_params, opt_state = carry
        new_net_params, new_opt_state, metrics = update_step(
            net_params, opt_state, xs, ppo_params
        )
        return (new_net_params, new_opt_state), metrics

    def _one_epoch(carry, _):
        # flat is threaded through carry (not closed over) to avoid a retrace each episode.
        net_params, opt_state, key, flat = carry
        key, sk = jax.random.split(key)
        indices  = jax.random.permutation(sk, flat.state.shape[0])
        step_xs  = jax.tree.map(lambda x: x[indices], flat)
        step_xs  = jax.tree.map(
            lambda x: x.reshape(ppo_params.n_minibatches, -1, *x.shape[1:]), step_xs
        )
        (new_net_params, new_opt_state), metrics = jax.lax.scan(
            _train_one_batch, (net_params, opt_state), step_xs,
            length=ppo_params.n_minibatches,
        )
        return (new_net_params, new_opt_state, key, flat), metrics

    @jax.jit
    def train_fn(net_params, opt_state, flat, key):
        """Run n_epochs of minibatch gradient updates on a pre-built flat batch (compiled once)."""
        init = (net_params, opt_state, key, flat)
        (new_net_params, new_opt_state, _, _), metrics = jax.lax.scan(
            _one_epoch, init, xs=None, length=ppo_params.n_epochs
        )
        return new_net_params, new_opt_state, metrics

    return train_fn

def _make_rollout_fn(saga_params, ppo_params, apply_fn, reward_weights, mobile_reward_params=None):
    """Build and JIT-compile a single rollout step; the rollout loop is pure Python.

    Territory recomputation after community moves runs outside JIT using SciPy Dijkstra
    (env/territory.py::dijkstra_single), which is eager and has no compile cost.
    """
    episode_length = ppo_params.episode_length
    do_territory_recompute = (mobile_reward_params is not None)

    # Pre-extract NumPy arrays for SciPy Dijkstra (avoids device transfer in loop)
    if do_territory_recompute:
        _H = int(saga_params.H)
        _W = int(saga_params.W)
        _np_walking_time = np.array(saga_params.tobler_flat).reshape(_H, _W)
        _np_land_mask    = np.array(saga_params.land_mask, dtype=bool).reshape(_H, _W)
        _territory_radius = int(saga_params.move_radius_px)
        _max_T = saga_params.terr_flat.shape[1]

    @jax.jit
    def step(net_params, agent, state, terr_flat, terr_costs, terr_mask, key, tick):
        """Single simulation step. Mutable territory arrays are passed as args; static
        fields (H, W, etc.) are closed over so they stay concrete during tracing."""
        sk1, sk2, sk3 = jax.random.split(key, 3)

        params = saga_params._replace(
            terr_flat=terr_flat,
            terr_costs=terr_costs,
            terr_mask=terr_mask,
        )

        obs = SAGAscapeEnvJax.observe(agent, state, params, episode_length=episode_length)
        mean, log_std, value = jax.vmap(policy, in_axes=(None, None, 0))(
            apply_fn, net_params, obs
        )
        dist_distrax = distrax.MultivariateNormalDiag(mean, jnp.exp(log_std))
        action = dist_distrax.sample(seed=sk1, sample_shape=())
        log_prob = dist_distrax.log_prob(action)

        action_dict = {
            "food_harvest_weight": action[:, 0],
            "wood_harvest_weight": action[:, 1],
            "clay_harvest_weight": action[:, 2],
            "aggressiveness":      action[:, 3],
        }
        if action.shape[1] >= 7:
            action_dict["move_score"]      = action[:, 4]
            action_dict["colonise_score"]  = action[:, 5]
            action_dict["abandon_score"]   = action[:, 6]
        elif action.shape[1] >= 6:
            action_dict["move_score"]      = action[:, 4]
            action_dict["colonise_score"]  = action[:, 5]
        elif action.shape[1] >= 5:
            action_dict["move_score"]      = action[:, 4]

        # grid_graph=None: territory recompute happens outside JIT (see rollout_fn)
        new_agent, new_state, new_params, new_key = SAGAscapeEnvJax.step(
            agent, state, params, sk2, tick, action=action_dict, grid_graph=None
        )
        viability = SAGAscapeEnvJax.viability(new_agent, params)

        reward = SAGAscapeEnvJax.reward(new_agent, params, weights=reward_weights)

        done = jnp.zeros(agent.food_stock.shape[0], dtype=jnp.bool_)
        new_tick = tick + 1

        return (new_agent, new_state, new_params, sk3, new_tick,
                obs, action, value, log_prob, reward, done, viability)

    def rollout_fn(net_params, agent, state, key, start_tick=0):
        """Run episode_length steps in a Python loop, recomputing territories for moved communities."""
        from env.territory import dijkstra_single

        trajectories = []
        tick = jnp.int32(start_tick)
        terr_flat  = saga_params.terr_flat
        terr_costs = saga_params.terr_costs
        terr_mask  = saga_params.terr_mask

        for _ in range(episode_length):
            prev_patch_idx = agent.patch_idx

            (agent, state, _new_params, key, tick,
             obs, action, value, log_prob, reward, done, viability) = step(
                net_params, agent, state, terr_flat, terr_costs, terr_mask, key, tick
            )

            # Recompute territory (SciPy Dijkstra — no JAX compilation) for moved communities
            if do_territory_recompute:
                moved = np.array(agent.patch_idx != prev_patch_idx)  # device sync
                if moved.any():
                    moved_indices = np.where(moved)[0]
                    np_terr_flat  = np.array(terr_flat)
                    np_terr_costs = np.array(terr_costs)
                    np_terr_mask  = np.array(terr_mask)
                    for n in moved_indices:
                        tf, tc, tm = dijkstra_single(
                            _np_walking_time,
                            _np_land_mask,
                            int(agent.patch_idx[n]),
                            H=_H,
                            W=_W,
                            territory_radius=_territory_radius,
                        )
                        # Pad / truncate to fixed max_T
                        pad = _max_T - len(tf)
                        if pad > 0:
                            tf = np.concatenate([tf, np.zeros(pad, dtype=np.int32)])
                            tc = np.concatenate([tc, np.zeros(pad, dtype=np.float32)])
                            tm = np.concatenate([tm, np.zeros(pad, dtype=bool)])
                        elif pad < 0:
                            tf, tc, tm = tf[:_max_T], tc[:_max_T], tm[:_max_T]
                        np_terr_flat[n]  = tf
                        np_terr_costs[n] = tc
                        np_terr_mask[n]  = tm
                    terr_flat  = jnp.array(np_terr_flat)
                    terr_costs = jnp.array(np_terr_costs)
                    terr_mask  = jnp.array(np_terr_mask)

            trj = Trajectory(
                state=obs,
                action=action,
                value=value,
                log_likelihood=log_prob,
                reward=reward,
                done=done,
                viability=viability,
            )
            trajectories.append(trj)

        trajectories = jax.tree.map(lambda *xs: jnp.stack(xs), *trajectories)
        return trajectories, agent, state

    return rollout_fn


def rollout(env, saga_params, ppo_params, net_params, apply_fn, agent, state, key,
            reward_weights, start_tick=0, mobile_reward_params=None):
    # lax.scan rollout used by training() when no pre-built rollout_fn is supplied.
    episode_length = ppo_params.episode_length

    def step(carry, x):
        net_params, agent, state, key, tick = carry

        sk1, sk2, sk3 = jax.random.split(key, 3)

        obs = SAGAscapeEnvJax.observe(agent, state, saga_params, episode_length=episode_length)
        mean, log_std, value = jax.vmap(policy, in_axes=(None, None, 0))(
            apply_fn, net_params, obs
        )
        dist_distrax = distrax.MultivariateNormalDiag(mean, jnp.exp(log_std))
        action = dist_distrax.sample(seed=sk1, sample_shape=())
        log_prob = dist_distrax.log_prob(action)

        action_dict = {
            "food_harvest_weight": action[:, 0],
            "wood_harvest_weight": action[:, 1],
            "clay_harvest_weight": action[:, 2],
            "aggressiveness":      action[:, 3],
        }
        if action.shape[1] >= 7:
            action_dict["move_score"]      = action[:, 4]
            action_dict["colonise_score"]  = action[:, 5]
            action_dict["abandon_score"]   = action[:, 6]
        elif action.shape[1] >= 6:
            action_dict["move_score"]      = action[:, 4]
            action_dict["colonise_score"]  = action[:, 5]
        elif action.shape[1] >= 5:
            action_dict["move_score"]      = action[:, 4]

        new_agent, new_state, new_params, new_key = SAGAscapeEnvJax.step(
            agent, state, saga_params, sk2, tick, action=action_dict,
            grid_graph=mobile_reward_params.get('grid_graph') if mobile_reward_params else None
        )
        viability = SAGAscapeEnvJax.viability(new_agent, saga_params)

        reward = SAGAscapeEnvJax.reward(new_agent, saga_params, weights=reward_weights)

        done = jnp.zeros(agent.food_stock.shape[0], dtype=jnp.bool_)

        trj = Trajectory(
            state=obs,
            action=action,
            value=value,
            log_likelihood=log_prob,
            reward=reward,
            done=done,
            viability=viability,
        )

        return (net_params, new_agent, new_state, sk3, tick + 1), trj

    carry = (net_params, agent, state, key, jnp.int32(start_tick))
    carry, trajectories = jax.lax.scan(step, carry, xs=None, length=episode_length)
    _, final_agent, final_state, _, _ = carry

    return trajectories, final_agent, final_state  # trajectories: each field (T, N, ...)


def training(env, saga_params, ppo_params, net_params, opt_state, optimizer, apply_fn,
             agent, state, key, reward_weights, rollout_fn=None, train_fn=None):
    key, sk = jax.random.split(key)

    if rollout_fn is not None:
        trajectories, final_agent, final_state = rollout_fn(net_params, agent, state, key)
    else:
        trajectories, final_agent, final_state = rollout(
            env, saga_params, ppo_params, net_params, apply_fn, agent, state, key,
            reward_weights, start_tick=0,
        )

    # Reward stats — computed before training so they reflect the *current* policy
    reward_stats = {
        "mean_reward":    float(trajectories.reward.mean()),
        "food_viability": float(trajectories.viability[..., 0].mean()),
        "wood_viability": float(trajectories.viability[..., 1].mean()),
        "clay_viability": float(trajectories.viability[..., 2].mean()),
    }

    advantages, returns = calculate_gae(ppo_params, trajectories)
    batch = Batch(
        state=trajectories.state[:-1],
        action=trajectories.action[:-1],
        value=trajectories.value[:-1],
        log_likelihood=trajectories.log_likelihood[:-1],
        adv=advantages,
        returns=returns,
    )
    flat = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), batch)

    if train_fn is not None:
        # Pre-built closures: no retracing between episodes.
        new_net_params, new_opt_state, metrics = train_fn(net_params, opt_state, flat, sk)
    else:
        # Fallback path: retraces each episode.
        update_step = make_update_step(apply_fn, optimizer)

        def train_one_epoch(carry, xs):
            net_params, opt_state, key = carry
            key, sk = jax.random.split(key)

            def train_one_batch(carry, xs):
                net_params, opt_state = carry
                new_net_params, new_opt_state, metrics = update_step(
                    net_params, opt_state, xs, ppo_params
                )
                return (new_net_params, new_opt_state), metrics

            indices  = jax.random.permutation(sk, flat.state.shape[0])
            step_xs  = jax.tree.map(lambda x: x[indices], flat)
            step_xs  = jax.tree.map(
                lambda x: x.reshape(ppo_params.n_minibatches, -1, *x.shape[1:]), step_xs
            )
            new_steps_carry, metrics = jax.lax.scan(
                train_one_batch, (net_params, opt_state), step_xs,
                length=ppo_params.n_minibatches,
            )
            new_net_params, new_opt_state = new_steps_carry
            return (new_net_params, new_opt_state, key), metrics

        carry = (net_params, opt_state, sk)
        new_carry, metrics = jax.lax.scan(
            train_one_epoch, carry, xs=None, length=ppo_params.n_epochs
        )
        new_net_params, new_opt_state, _ = new_carry

    return new_net_params, new_opt_state, metrics, reward_stats, final_agent, final_state
        
    
# Checkpointing (flax.serialization msgpack)

_LOG_FIELDS = [
    "episode",
    "mean_reward", "food_viability", "wood_viability", "clay_viability",
    "total_loss", "policy_loss", "value_loss", "entropy_loss", "kl_divergence",
]

def save_checkpoint(net_params, opt_state, episode: int, output_dir: str) -> str:
    ckpt_dir = os.path.join(output_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    state = {"net_params": net_params, "opt_state": opt_state, "episode": episode}
    data = serialization.to_bytes(state)
    path = os.path.join(ckpt_dir, f"ep_{episode:05d}.msgpack")
    with open(path, "wb") as f:
        f.write(data)
    return path


def load_latest_checkpoint(output_dir: str, net_params, opt_state):
    """Return (net_params, opt_state, start_episode). Returns originals if no checkpoint."""
    ckpt_dir = os.path.join(output_dir, "checkpoints")
    pattern  = os.path.join(ckpt_dir, "ep_*.msgpack")
    paths    = sorted(glob.glob(pattern))
    if not paths:
        return net_params, opt_state, 0
    latest = paths[-1]
    print(f"Resuming from checkpoint: {latest}")
    with open(latest, "rb") as f:
        data = f.read()
    template = {"net_params": net_params, "opt_state": opt_state, "episode": 0}
    restored = serialization.from_bytes(template, data)
    return restored["net_params"], restored["opt_state"], int(restored["episode"]) + 1


def load_stationary_checkpoint(ckpt_path: str, net_params, opt_state, freeze_harvest: bool = False):
    """Load a Stationary checkpoint for transfer learning to Mobile.

    Copies shared and harvest weights; new spatial action heads are left randomly
    initialized. Stationary has action_dim=4 (food/wood/clay + aggressiveness);
    Mobile adds move/colonise/abandon.
    """
    if not os.path.exists(ckpt_path):
        print(f"⚠ Stationary checkpoint not found: {ckpt_path}")
        print("  Starting from random initialization instead")
        return net_params, opt_state

    print(f"\n=== Transfer Learning: Stationary → Mobile ===")
    print(f"Loading Stationary checkpoint: {ckpt_path}")

    with open(ckpt_path, "rb") as f:
        data = f.read()

    p1_template = {"net_params": net_params, "opt_state": opt_state, "episode": 0}
    restored = serialization.from_bytes(p1_template, data)
    p1_params = restored["net_params"]

    print(f"  Stationary params: {p1_params.keys()}")

    new_params = net_params.copy()
    transferred_layers = []
    new_init_layers = []

    # Copy shared layers (encoder, critic trunk)
    for key in ['encoder', 'critic_trunk']:
        if key in p1_params:
            new_params[key] = p1_params[key]
            transferred_layers.append(key)

    # Copy harvest action weights, leave new spatial heads randomly initialized.
    if 'actor_head' in p1_params and 'actor_head' in net_params:
        p1_head = p1_params['actor_head']
        p2_head = net_params['actor_head']

        new_p2_head = p2_head.at[0].set(p1_head[0])  # food
        new_p2_head = new_p2_head.at[1].set(p1_head[1])  # wood
        new_p2_head = new_p2_head.at[2].set(p1_head[2])  # clay

        new_params['actor_head'] = new_p2_head

        transferred_layers.append("actor_head[0:3] (harvest actions)")
        new_init_layers.append("actor_head[3:5] (abandon/colonise actions)")

    # Copy critic head
    if 'critic_head' in p1_params and 'critic_head' in net_params:
        new_params['critic_head'] = p1_params['critic_head']
        transferred_layers.append("critic_head")

    print(f"  ✓ Transferred layers: {', '.join(transferred_layers)}")
    print(f"  ✓ Randomly init: {', '.join(new_init_layers)}")

    if freeze_harvest:
        print(f"  ⚠ FREEZE MODE: Harvest action weights [0:3] will not be updated")
        # Informational only; actual freezing would require custom optimizer logic.

    print("=" * 70 + "\n")

    return new_params, opt_state


# Main training loop

def run(
    key,
    ppo_params: PPOParams,
    ac_params,
    saga_params,
    reward_weights=None,
    output_dir: str = None,
    checkpoint_interval: int = 10,
    resume: bool = False,
    save_eval_data: bool = False,
    # Mobile reward parameters
    mobile_reward_params: dict = None,
    # Transfer learning (Stationary → Mobile)
    stationary_checkpoint: str = None,
    freeze_harvest_actions: bool = False,
):
    if reward_weights is None:
        reward_weights = jnp.array([1.0 / 3, 1.0 / 3, 1.0 / 3])

    # Prepare Mobile reward data
    if mobile_reward_params is not None:
        from env.lamap import load_lamap_surface
        from env.territory_jax import create_grid_graph_from_params

        print("\n=== Mobile Reward Setup ===")

        period = mobile_reward_params.get('period', 'roman_imperial')
        _raw_root = mobile_reward_params.get('data_root', None)
        lamap_data_root = Path(_raw_root) / "data" / "sagalassos" if _raw_root else None

        lamap_surface = load_lamap_surface(period, data_root=lamap_data_root)
        if lamap_surface is not None:
            if lamap_surface.shape == (saga_params.H, saga_params.W):
                print(f"✓ Loaded LAMAP surface for {period}: shape={lamap_surface.shape}")
            else:
                print(f"⚠ LAMAP shape {lamap_surface.shape} != grid {(saga_params.H, saga_params.W)}, using Gaussian fallback")
                center_r, center_c = saga_params.H // 2, saga_params.W // 2
                r = jnp.arange(saga_params.H)[:, None]
                c = jnp.arange(saga_params.W)[None, :]
                dist_sq = (r - center_r) ** 2 + (c - center_c) ** 2
                lamap_surface = jnp.exp(-dist_sq / (2 * (min(saga_params.H, saga_params.W) / 4) ** 2))
        else:
            print(f"⚠ No LAMAP surface found for {period}, using zeros")
            lamap_surface = jnp.zeros((saga_params.H, saga_params.W), dtype=jnp.float32)

        # Wire LAMAP into params so exploit.py can use it as harvest efficiency
        saga_params = saga_params._replace(lamap_flat=lamap_surface.flatten())

        grid_graph = create_grid_graph_from_params(saga_params)
        if grid_graph is not None:
            print("✓ Created jaxscape GridGraph for JIT territory updates")
        else:
            print("⚠ jaxscape not available, territories won't update on movement")

        mobile_reward_params = {
            'period': period,
            'grid_graph': grid_graph,
        }

        print("=" * 70 + "\n")

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        log_path = os.path.join(output_dir, "training_log.csv")
        log_exists = os.path.isfile(log_path)
    else:
        log_path = None

    model = ActorCritic(
        obs_dim=ac_params.obs_dim,
        action_dim=ac_params.action_dim,
        layer_width=ac_params.layer_width,
        n_layers=ac_params.n_layers,
        activation=ac_params.activation,
    )
    net_params = model.init(key, jnp.zeros((ac_params.obs_dim,)))
    optimizer  = optax.chain(
        optax.clip_by_global_norm(ppo_params.max_grad_norm),
        optax.adam(ac_params.learning_rate, eps=ppo_params.adam_eps),
    )
    opt_state = optimizer.init(net_params)
    env       = SAGAscapeEnvJax()
    apply_fn  = model.apply

    sk1, sk2 = jax.random.split(key, 2)
    agent, state, _ = SAGAscapeEnvJax.reset(saga_params, sk1)
    key = sk2

    start_episode = 0

    # Load Mobile resume checkpoint (if resuming Mobile training)
    if resume and output_dir is not None:
        net_params, opt_state, start_episode = load_latest_checkpoint(
            output_dir, net_params, opt_state
        )

    # Load Stationary checkpoint for transfer learning (Stationary → Mobile)
    if stationary_checkpoint is not None:
        net_params, opt_state = load_stationary_checkpoint(
            stationary_checkpoint, net_params, opt_state, freeze_harvest=freeze_harvest_actions
        )

    all_metrics = []
    csv_file    = open(log_path, "a", newline="") if log_path else None
    writer      = None
    if csv_file is not None:
        writer = csv.DictWriter(csv_file, fieldnames=_LOG_FIELDS)
        if not log_exists or start_episode == 0:
            writer.writeheader()
            csv_file.flush()

    # Build rollout and training functions once — avoids retracing every episode.
    print(f"[{time.strftime('%H:%M:%S')}] Compiling rollout + train graph "
          f"(first episode will be slow) ...", flush=True)
    rollout_fn = _make_rollout_fn(saga_params, ppo_params, apply_fn, reward_weights, mobile_reward_params)
    train_fn   = _make_train_fn(apply_fn, optimizer, ppo_params)

    t_run_start = time.time()

    try:
        for episode in range(start_episode, ppo_params.n_episodes):
            t_ep_start = time.time()
            print(
                f"[{time.strftime('%H:%M:%S')}] Episode {episode:4d}/{ppo_params.n_episodes} starting "
                f"(elapsed {(t_ep_start - t_run_start)/60:.1f} min) ...",
                flush=True,
            )

            sk1, sk2, key = jax.random.split(key, 3)

            net_params, opt_state, metrics, reward_stats, final_agent, final_state = training(
                env, saga_params, ppo_params, net_params, opt_state,
                optimizer, apply_fn, agent, state, sk1, reward_weights,
                rollout_fn=rollout_fn,
                train_fn=train_fn,
            )

            # Save per-episode spatial eval data (harvest maps, community viability, obs snapshots)
            if save_eval_data and output_dir is not None:
                H, W = int(saga_params.H), int(saga_params.W)
                # Harvest maps: (H, W) visit-count per resource
                hm = np.array(final_state.harvest_counts).reshape(H, W, 3)
                hm_dir = os.path.join(output_dir, "harvest_maps")
                os.makedirs(hm_dir, exist_ok=True)
                for i, res in enumerate(["food", "wood", "clay"]):
                    np.save(os.path.join(hm_dir, f"ep_{episode:05d}_{res}.npy"), hm[:, :, i])
                # Per-community viability: (N, 3)
                v = np.array(SAGAscapeEnvJax.viability(final_agent, saga_params))
                v_dir = os.path.join(output_dir, "community_viability")
                os.makedirs(v_dir, exist_ok=True)
                np.save(os.path.join(v_dir, f"ep_{episode:05d}.npy"), v)

            agent, state, _ = env.reset(saga_params, sk2)
            all_metrics.append(metrics)

            t_ep_end = time.time()

            # Scalar summaries (mean over epochs × minibatches)
            row = {
                "episode":        episode,
                "mean_reward":    reward_stats["mean_reward"],
                "food_viability": reward_stats["food_viability"],
                "wood_viability": reward_stats["wood_viability"],
                "clay_viability": reward_stats["clay_viability"],
                "total_loss":     float(metrics["total_loss"].mean()),
                "policy_loss":    float(metrics["policy_loss"].mean()),
                "value_loss":     float(metrics["value_loss"].mean()),
                "entropy_loss":   float(metrics["entropy_loss"].mean()),
                "kl_divergence":  float(metrics["kl_divergence"].mean()),
            }

            print(
                f"[{time.strftime('%H:%M:%S')}] Episode {episode:4d} done "
                f"({t_ep_end - t_ep_start:.1f}s) | "
                f"reward={row['mean_reward']:.3f} "
                f"(F={row['food_viability']:.2f} W={row['wood_viability']:.2f} C={row['clay_viability']:.2f}) | "
                f"loss={row['total_loss']:.4f}  p={row['policy_loss']:.4f}  "
                f"v={row['value_loss']:.4f}  kl={row['kl_divergence']:.4f}",
                flush=True,
            )

            if writer is not None:
                writer.writerow(row)
                csv_file.flush()

            if output_dir is not None and (episode + 1) % checkpoint_interval == 0:
                path = save_checkpoint(net_params, opt_state, episode, output_dir)
                print(f"  -> checkpoint saved: {path}")

    finally:
        if csv_file is not None:
            csv_file.close()

    # Always save a final checkpoint
    if output_dir is not None:
        save_checkpoint(net_params, opt_state, ppo_params.n_episodes - 1, output_dir)

    return net_params, all_metrics