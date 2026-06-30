"""Mobile training entry point: MAPPO over the harvest-allocation plus spatial action space.

Mobile extends the stationary action space with move, colonise, and abandon actions.

Examples:
    python run_mobile.py --smoke
    python run_mobile.py --period iron_age_archaic --target_period achaemenid_hellenistic --seed 42
    python run_mobile.py --stationary_checkpoint <ckpt.msgpack> --freeze_harvest_actions
    python run_mobile.py --output_dir results/mobile --resume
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


_DEFAULT_PPO_MOBILE = dict(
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

_DEFAULT_AC_MOBILE = dict(
    learning_rate=1e-4,
    obs_dim=12,
    action_dim=7,  # food, wood, clay weights, aggressiveness, move, colonise, abandon
    layer_width=64,
    n_layers=2,
    activation=linen.tanh,
)

_SMOKE_PPO_MOBILE = {
    **_DEFAULT_PPO_MOBILE,
    "episode_length": 10,
    "n_minibatches": 1,
    "n_epochs": 2,
    "n_episodes": 3,
}

_SMOKE_AC_MOBILE = {
    **_DEFAULT_AC_MOBILE,
    "layer_width": 16,
}


def parse_args():
    p = argparse.ArgumentParser(
        description="SAGAscape-RL mobile spatial MAPPO training (move + colonise + abandon)"
    )

    p.add_argument("--mode", default="ppo",
                   choices=["ppo", "rule_based", "random"],
                   help="ppo: learned spatial policy (default); rule_based: greedy baseline; random: random baseline")
    p.add_argument("--smoke", action="store_true",
                   help="Quick smoke test on synthetic data")
    p.add_argument("--resume", action="store_true",
                   help="Resume from the latest checkpoint in --output_dir")

    p.add_argument("--output_dir", default="results/mobile",
                   help="Directory for logs and checkpoints")
    p.add_argument("--checkpoint_interval", type=int, default=10,
                   help="Save checkpoint every N episodes")
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--period", default="iron_age_archaic",
                   help="Source period (where communities start)")
    p.add_argument("--target_period", default="achaemenid_hellenistic",
                   help="Held-out target period (evaluated spatial distribution)")

    p.add_argument("--data_dir", default=None,
                   help="Root directory for GIS data (default: repo root)")
    p.add_argument("--use_fire", action="store_true",
                   help="Enable fire spread (slow)")

    # Transfer learning from a stationary checkpoint
    p.add_argument("--stationary_checkpoint", default=None,
                   help="Path to a stationary checkpoint .msgpack to warm-start from")
    p.add_argument("--freeze_harvest_actions", action="store_true",
                   help="Freeze the harvest (food/wood/clay) action dims during transfer, "
                        "learning only the spatial actions")

    # Viability weights [food, wood, clay]; LAMAP enters via harvest efficiency, not the reward
    p.add_argument("--reward_weights", type=float, nargs=3, default=[1/3, 1/3, 1/3],
                   help="Viability weights [food wood clay] (default: equal)")
    p.add_argument("--save_eval_data", action="store_true",
                   help="Save evaluation data (final-episode maps, trajectories)")

    p.add_argument("--n_episodes", type=int, default=None)
    p.add_argument("--n_baseline_episodes", type=int, default=50,
                   help="Replicates for rule_based/random modes")
    p.add_argument("--episode_length", type=int, default=None)
    p.add_argument("--n_epochs", type=int, default=None)
    p.add_argument("--n_minibatches", type=int, default=None)
    p.add_argument("--learning_rate", type=float, default=None)
    p.add_argument("--layer_width", type=int, default=None)
    p.add_argument("--n_layers", type=int, default=None)

    return p.parse_args()


def _merge(defaults: dict, args, keys):
    """Override defaults with any non-None CLI args."""
    out = dict(defaults)
    for k in keys:
        v = getattr(args, k, None)
        if v is not None:
            out[k] = v
    return out


def main():
    args = parse_args()
    key = jax.random.PRNGKey(args.seed)

    print("JAX devices:", jax.devices())

    if args.smoke:
        print("\n=== SMOKE TEST (Mobile, synthetic data) ===")
        from run_stationary import _make_synthetic_params
        saga_params = _make_synthetic_params(N=5, H=20, W=20, seed=args.seed)
        ppo_kwargs = _SMOKE_PPO_MOBILE
        ac_kwargs = _SMOKE_AC_MOBILE
        output_dir = None
    else:
        print(f"\n=== Mobile training | {args.period} → {args.target_period} | seed={args.seed} ===")
        from env.data import build_params_from_gis
        saga_params, _, community_info = build_params_from_gis(
            period=args.period,
            initial_tick=800,
            use_fire=args.use_fire,
            data_root=args.data_dir,
            use_lamap=True,
        )
        print(f"Grid: {saga_params.H}×{saga_params.W}  N={saga_params.food_req.shape[0]}")
        ppo_kwargs = _DEFAULT_PPO_MOBILE
        ac_kwargs = _DEFAULT_AC_MOBILE
        output_dir = args.output_dir

    ppo_kwargs = _merge(ppo_kwargs, args,
        ["n_episodes", "episode_length", "n_epochs", "n_minibatches",
         "gamma", "gae_lambda", "clip_coeff", "entropy_coeff"])
    ac_kwargs = _merge(ac_kwargs, args, ["learning_rate", "layer_width", "n_layers"])

    ppo_params = PPOParams(**ppo_kwargs)
    ac_params = ACParams(**ac_kwargs)

    reward_weights = jnp.array(args.reward_weights, dtype=jnp.float32)

    mobile_reward_params = {
        'period': args.period,
        'target_period': args.target_period,
        'data_root': args.data_dir,
    }

    if output_dir is not None:
        os.makedirs(output_dir, exist_ok=True)
        config = {
            "seed": args.seed,
            "period": args.period,
            "target_period": args.target_period,
            "reward_weights": [float(w) for w in args.reward_weights],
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
            mobile_reward_params=mobile_reward_params,
            save_eval_data=args.save_eval_data,
            stationary_checkpoint=args.stationary_checkpoint,
            freeze_harvest_actions=args.freeze_harvest_actions,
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
        )

    print("\nDone.")
    if output_dir:
        print(f"Results in: {output_dir}")


if __name__ == "__main__":
    main()
