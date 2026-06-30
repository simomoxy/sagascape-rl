"""Stationary training entry point: MAPPO over the harvest-allocation action space.

Examples:
    python run_stationary.py --smoke
    python run_stationary.py --output_dir results/stationary --seed 42
    python run_stationary.py --reward_weights 1.0 0.0 0.0 --seed 42   # food-only vertex
    python run_stationary.py --output_dir results/stationary --resume
"""

import argparse
import json
import os
import sys

import jax
import jax.numpy as jnp
from flax import linen

_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _ROOT)

from policies.ppo import ACParams, PPOParams, run
from policies.rule_based import run_baseline
from policies.baseline import greedy_policy, random_policy


_DEFAULT_PPO = dict(
    gamma=0.999,
    gae_lambda=0.99,
    clip_coeff=0.2,
    critic_coeff=0.5,
    entropy_coeff=0.01,
    max_grad_norm=0.5,
    adam_eps=1e-5,
    episode_length=801,
    n_minibatches=4,
    n_epochs=4,
    n_episodes=200,
)

_DEFAULT_AC = dict(
    learning_rate=3e-4,
    obs_dim=12,
    action_dim=4,  # food, wood, clay workday weights + aggressiveness
    layer_width=64,
    n_layers=2,
    activation=linen.tanh,
)

_SMOKE_PPO = {
    **_DEFAULT_PPO,
    "episode_length": 10,
    "n_minibatches": 1,
    "n_epochs": 2,
    "n_episodes": 5,
}

_SMOKE_AC = {
    **_DEFAULT_AC,
    "layer_width": 16,
}


def parse_args():
    p = argparse.ArgumentParser(description="SAGAscape-RL stationary MAPPO training")

    p.add_argument("--mode", default="ppo",
                   choices=["ppo", "rule_based", "random"],
                   help="ppo: learned policy (default); rule_based: greedy SAGAscape baseline; random: random policy")
    p.add_argument("--smoke", action="store_true",
                   help="Quick smoke test on synthetic data (no GIS data needed)")
    p.add_argument("--resume", action="store_true",
                   help="Resume from the latest checkpoint in --output_dir")

    p.add_argument("--output_dir",        default="results/stationary",   help="Directory for logs and checkpoints")
    p.add_argument("--checkpoint_interval", type=int, default=10,     help="Save checkpoint every N episodes")
    p.add_argument("--seed",              type=int,   default=42)

    p.add_argument("--data_dir",          default=None,
                   help="Root directory for GIS data (default: repo root)")
    p.add_argument("--period",            default="iron_age_archaic",  help="SAGAscape period key (training period)")
    p.add_argument("--initial_tick",      type=int,   default=0, help="Starting tick of the period schedule")
    p.add_argument("--use_fire",          action="store_true",         help="Enable fire spread (slow)")
    p.add_argument("--use_lamap",         action="store_true",
                   help="LAMAP-control ablation: load LAMAP as the harvest-efficiency multiplier "
                        "(default off = raw landscape)")

    # Reward weights [food, wood, clay], summing to 1
    p.add_argument("--reward_weights",    type=float, nargs=3,
                   default=[1/3, 1/3, 1/3], metavar=("W_FOOD", "W_WOOD", "W_CLAY"))

    p.add_argument("--n_episodes",        type=int,   default=None,
                   help="Training episodes (default 200)")
    p.add_argument("--n_baseline_episodes", type=int, default=50,
                   help="Replicates for rule_based/random modes")
    p.add_argument("--episode_length",    type=int,   default=None)
    p.add_argument("--n_epochs",          type=int,   default=None)
    p.add_argument("--n_minibatches",     type=int,   default=None)
    p.add_argument("--gamma",             type=float, default=None)
    p.add_argument("--gae_lambda",        type=float, default=None)
    p.add_argument("--clip_coeff",        type=float, default=None)
    p.add_argument("--entropy_coeff",     type=float, default=None)
    p.add_argument("--learning_rate",     type=float, default=None)

    p.add_argument("--layer_width",       type=int,   default=None)
    p.add_argument("--n_layers",          type=int,   default=None)

    p.add_argument("--save_eval_data", action="store_true",
                   help="Save per-episode harvest maps and per-community viability to output_dir/")

    return p.parse_args()


def _merge(defaults: dict, args, keys):
    """Override defaults with any non-None CLI args."""
    out = dict(defaults)
    for k in keys:
        v = getattr(args, k, None)
        if v is not None:
            out[k] = v
    return out


def _make_synthetic_params(N=5, H=20, W=20, seed=42):
    """Build SAGAParams from random arrays, for smoke tests only."""
    import numpy as np
    rng = np.random.default_rng(seed)
    HW = H * W

    land_mask = jnp.array(rng.random(HW) > 0.2, dtype=bool)
    fertility = jnp.array(rng.uniform(0.5, 3.5, HW) * land_mask, dtype=jnp.float32)
    forest_A   = jnp.array(rng.uniform(1.0, 50.0, HW),   dtype=jnp.float32) * land_mask
    forest_B   = jnp.array(rng.uniform(0.01, 0.1, HW),   dtype=jnp.float32) * land_mask
    forest_max = jnp.array(rng.uniform(50.0, 200.0, HW), dtype=jnp.float32) * land_mask
    clay_raw_grid = jnp.array(rng.uniform(0.0, 10.0, HW), dtype=jnp.float32) * land_mask

    population = jnp.ones(N, dtype=jnp.float32) * 5.0
    food_req = jnp.array(population * 365 * 1.15 / 1000,  dtype=jnp.float32)
    wood_req = jnp.array(population * 365 * 2.35 / 695,   dtype=jnp.float32)
    clay_req = jnp.array(population * 6.0  / 1000,         dtype=jnp.float32)
    clay_raw = jnp.array(rng.uniform(0.0, 10.0, N), dtype=jnp.float32)
    active_percentage = jnp.ones((N,), dtype=jnp.float32) * 25.0
    workdays_base      = population * active_percentage / 100.0 * 365.0
    food_workdays_base = population * active_percentage / 100.0 * 250.0

    N_max = 2 * N

    population = jnp.concatenate([population, jnp.zeros(N_max - N, dtype=jnp.float32)])
    food_req = jnp.concatenate([food_req, jnp.zeros(N_max - N, dtype=jnp.float32)])
    wood_req = jnp.concatenate([wood_req, jnp.zeros(N_max - N, dtype=jnp.float32)])
    clay_req = jnp.concatenate([clay_req, jnp.zeros(N_max - N, dtype=jnp.float32)])
    clay_raw = jnp.concatenate([clay_raw, jnp.zeros(N_max - N, dtype=jnp.float32)])
    active_percentage = jnp.concatenate([active_percentage, jnp.zeros(N_max - N, dtype=jnp.float32)])
    workdays_base = jnp.concatenate([workdays_base, jnp.zeros(N_max - N, dtype=jnp.float32)])
    food_workdays_base = jnp.concatenate([food_workdays_base, jnp.zeros(N_max - N, dtype=jnp.float32)])

    max_T = 30
    terr_flat  = jnp.array(rng.integers(0, HW, (N_max, max_T)), dtype=jnp.int32)
    terr_costs = jnp.array(rng.uniform(0.5, 20.0, (N_max, max_T)), dtype=jnp.float32)
    terr_mask  = jnp.ones((N_max, max_T), dtype=bool)

    reserve = 0.1
    base = 99.0 * np.array(fertility) / reserve - 99.0
    valid = (np.array(fertility) > reserve) & (base > 0)
    gr = np.zeros(HW, dtype=np.float32)
    gr[valid] = base[valid] ** (-1.0 / 2.0)
    growth_rates = jnp.array(gr)

    start_patch_idx = jnp.array(rng.integers(0, HW, N_max), dtype=jnp.int32)
    move_radius = 5
    n_move_candidates = 2 * move_radius + 1
    n_move_candidates = n_move_candidates * n_move_candidates
    move_offsets = jnp.zeros((n_move_candidates, 2), dtype=jnp.int32)
    tobler_flat = jnp.ones(H * W, dtype=jnp.float32)

    from env.sagascape_env_jax import SAGAParams
    return SAGAParams(
        H=H, W=W,
        terr_flat=terr_flat, terr_costs=terr_costs, terr_mask=terr_mask,
        food_req=food_req, wood_req=wood_req, clay_req=clay_req,
        clay_raw=clay_raw, original_fertility=fertility, land_mask=land_mask,
        forest_max=forest_max, forest_A=forest_A, forest_B=forest_B,
        workdays_base=workdays_base, food_workdays_base=food_workdays_base,
        gpg_factor=jnp.float32(4.0 / 3.0),
        bad_harvest_interval=jnp.float32(5.0),
        clay_threshold=jnp.float32(0.5),
        regeneration_time=jnp.float32(2.0),
        regeneration_reserve=jnp.float32(0.1),
        growth_rates=growth_rates,
        agriculture_days=jnp.float32(5),
        population=population,
        forest_regrowth_lag=jnp.ones((H*W,)) * jnp.float32(6.0),
        active_percentage=active_percentage,
        use_fire=True,
        fire_return_rate=jnp.array(rng.uniform(10.0, 100.0, H*W), dtype=jnp.float32),
        min_wood_for_fire=0.72,
        kgs_wood_per_kg_clay=0.29,
        start_tick=jnp.zeros(N_max, dtype=jnp.int32),
        start_patch_idx=start_patch_idx,
        N_max=N_max,
        move_offsets=move_offsets,
        tobler_flat=tobler_flat,
        lamap_flat=jnp.ones(H * W, dtype=jnp.float32),
        move_radius_px=jnp.int32(move_radius),
        colonise_threshold=jnp.float32(0.8),
        abandon_threshold=jnp.float32(0.8),
        colonise_cooldown_ticks=jnp.int32(10),
        abandon_deficit_streak=jnp.int32(3),
    )


def main():
    args = parse_args()
    key  = jax.random.PRNGKey(args.seed)

    print("JAX devices:", jax.devices())

    if args.smoke:
        print("\n=== SMOKE TEST (Stationary) (synthetic data) ===")
        saga_params = _make_synthetic_params(N=5, H=20, W=20, seed=args.seed)
        ppo_kwargs = _SMOKE_PPO
        ac_kwargs = _SMOKE_AC
        output_dir = None
    else:
        print(f"\n=== Stationary training | period={args.period} | seed={args.seed} ===")
        from env.data import build_params_from_gis
        saga_params, _, community_info = build_params_from_gis(
            period=args.period,
            initial_tick=args.initial_tick,
            use_fire=args.use_fire,
            data_root=args.data_dir,
            use_lamap=args.use_lamap,
        )
        print(f"Grid: {saga_params.H}×{saga_params.W}  N={saga_params.food_req.shape[0]}")
        ppo_kwargs = _DEFAULT_PPO
        ac_kwargs = _DEFAULT_AC
        output_dir = args.output_dir

    ppo_kwargs = _merge(ppo_kwargs, args,
        ["n_episodes", "episode_length", "n_epochs", "n_minibatches",
         "gamma", "gae_lambda", "clip_coeff", "entropy_coeff"])
    ac_kwargs  = _merge(ac_kwargs, args, ["learning_rate", "layer_width", "n_layers"])

    ppo_params = PPOParams(**ppo_kwargs)
    ac_params  = ACParams(**ac_kwargs)
    reward_weights = jnp.array(args.reward_weights, dtype=jnp.float32)

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        config = {
            "seed": args.seed,
            "period": args.period,
            "use_lamap": args.use_lamap,
            "reward_weights": args.reward_weights,
            "ppo": ppo_kwargs,
            "ac": {k: v for k, v in ac_kwargs.items() if k != "activation"},
        }
        with open(os.path.join(output_dir, "config.json"), "w") as f:
            json.dump(config, f, indent=2)
        print(f"Config saved to {output_dir}/config.json")

    if args.mode == "ppo":
        run(
            key, ppo_params, ac_params, saga_params,
            reward_weights=reward_weights,
            output_dir=output_dir,
            checkpoint_interval=args.checkpoint_interval,
            resume=args.resume,
            save_eval_data=args.save_eval_data,
        )
    else:
        policy_fn = greedy_policy if args.mode == "rule_based" else random_policy
        baseline_n = args.n_baseline_episodes if args.n_episodes is None else args.n_episodes
        run_baseline(
            key, saga_params,
            n_episodes=baseline_n,
            episode_length=ppo_kwargs["episode_length"],
            reward_weights=reward_weights,
            policy_fn=policy_fn,
            output_dir=output_dir,
            save_eval_data=args.save_eval_data,
        )

    print("\nDone.")
    if output_dir:
        print(f"Results in: {output_dir}")


if __name__ == "__main__":
    main()
