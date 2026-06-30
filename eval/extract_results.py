#!/usr/bin/env python3
"""Extract key metrics from training logs into a JSON summary table."""

import pandas as pd
import numpy as np
import json
from pathlib import Path
import glob

def load_training_log(log_path):
    """Load a training-log CSV, tolerating a duplicated header row."""
    try:
        df = pd.read_csv(log_path)
        # A non-numeric mean_reward column signals a duplicated header row.
        if not pd.api.types.is_numeric_dtype(df['mean_reward']):
            df = pd.read_csv(log_path, skiprows=[1])
        return df
    except Exception as e:
        return pd.read_csv(log_path, skiprows=[1])

def get_final_metrics(log_df):
    """Get final-episode metrics (mean of last 10 episodes)."""
    log_df = log_df.dropna(axis=1, how='all')

    final = log_df.tail(10).mean(numeric_only=True)
    initial = log_df.head(10).mean(numeric_only=True)

    # Handle missing mean_reward (some logs might not have it)
    if 'mean_reward' in final.index:
        final_reward = final['mean_reward']
        initial_reward = initial['mean_reward']
        improvement = final_reward - initial_reward
    else:
        # Compute from viability components
        final_reward = final.get('food_viability', 0) + final.get('wood_viability', 0) + final.get('clay_viability', 0)
        final_reward = final_reward / 3  # Average
        initial_reward = initial.get('food_viability', 0) + initial.get('wood_viability', 0) + initial.get('clay_viability', 0)
        initial_reward = initial_reward / 3
        improvement = final_reward - initial_reward

    return {
        'final_mean_reward': final_reward,
        'final_food_viability': final.get('food_viability', np.nan),
        'final_wood_viability': final.get('wood_viability', np.nan),
        'final_clay_viability': final.get('clay_viability', np.nan),
        'initial_mean_reward': initial_reward,
        'improvement': improvement
    }

def analyze_experiment(exp_dir, exp_name, mobile_mode=False):
    """Analyze all seeds in an experiment directory"""
    results = {}

    if mobile_mode:
        # Mobile: seed directories are just "seed42", "seed43", etc.
        seed_dirs = sorted([d for d in Path(exp_dir).iterdir() if d.is_dir() and d.name.startswith('seed')])
    else:
        # Stationary: directories are like "E1_seed42", "E2_seed43", etc.
        seed_dirs = sorted(Path(exp_dir).glob(f"{exp_name}_seed*"))

    for seed_dir in seed_dirs:
        if mobile_mode:
            seed = seed_dir.name.replace('seed', '')
        else:
            seed = seed_dir.name.split('_')[-1]
        log_path = seed_dir / 'training_log.csv'

        if log_path.exists():
            try:
                log_df = load_training_log(log_path)
                metrics = get_final_metrics(log_df)
                results[seed] = metrics
            except Exception as e:
                print(f"  Warning: failed to load {log_path}: {e}")
                continue

    # Aggregate across seeds
    if results:
        df = pd.DataFrame(results).T
        summary = {
            'n_seeds': len(results),
            'mean_final_reward': df['final_mean_reward'].mean(),
            'std_final_reward': df['final_mean_reward'].std(),
            'mean_food_viability': df['final_food_viability'].mean(),
            'mean_wood_viability': df['final_wood_viability'].mean(),
            'mean_clay_viability': df['final_clay_viability'].mean(),
            'mean_improvement': df['improvement'].mean()
        }
        return summary, df
    return None, None

def main():
    base_dir = Path('results')

    print("=" * 80)
    print("STATIONARY RESULTS")
    print("=" * 80)

    print("\n## E1: Rule-Based Baseline (5 seeds)")
    summary, df = analyze_experiment(base_dir / 'stationary', 'E1')
    if summary:
        print(f"Final viability: {summary['mean_final_reward']:.4f} ± {summary['mean_final_reward']:.4f}")
        print(f"  Food:  {summary['mean_food_viability']:.4f}")
        print(f"  Wood:  {summary['mean_wood_viability']:.4f}")
        print(f"  Clay:  {summary['mean_clay_viability']:.4f}")

    print("\n## E2: PPO Equal-Weight (5 seeds)")
    summary, df = analyze_experiment(base_dir / 'stationary', 'E2')
    if summary:
        print(f"Final viability: {summary['mean_final_reward']:.4f} ± {summary['std_final_reward']:.4f}")
        print(f"  Food:  {summary['mean_food_viability']:.4f}")
        print(f"  Wood:  {summary['mean_wood_viability']:.4f}")
        print(f"  Clay:  {summary['mean_clay_viability']:.4f}")
        print(f"Improvement over training: {summary['mean_improvement']:.4f}")

    print("\n## E9: Resource Pareto Sweep")
    e9_base = base_dir / 'stationary'
    weight_configs = ['food_only', 'wood_only', 'clay_only', 'food_wood', 'food_clay', 'wood_clay', 'equal']

    e9_results = {}
    for config in weight_configs:
        # Each config has seed42/ subdirectory
        config_dir = e9_base / config / 'seed42'
        log_path = config_dir / 'training_log.csv'
        if log_path.exists():
            log_df = load_training_log(log_path)
            metrics = get_final_metrics(log_df)
            e9_results[config] = metrics
            print(f"{config:15s}: reward={metrics['final_mean_reward']:.4f}, "
                  f"F={metrics['final_food_viability']:.4f}, "
                  f"W={metrics['final_wood_viability']:.4f}, "
                  f"C={metrics['final_clay_viability']:.4f}")

    print("\n" + "=" * 80)
    print("MOBILE RESULTS (E7: Pareto Sweep over α/β/γ)")
    print("=" * 80)

    # Mobile configs
    e7_dir = base_dir / 'mobile'
    mobile_configs = sorted([d.name for d in e7_dir.iterdir() if d.is_dir()])

    mobile_results = {}
    for config in mobile_configs:
        summary, _ = analyze_experiment(e7_dir / config, config, mobile_mode=True)
        if summary:
            mobile_results[config] = summary
            print(f"\n{config}:")
            print(f"  Final reward: {summary['mean_final_reward']:.4f} ± {summary['std_final_reward']:.4f}")
            print(f"  Viability components:")
            print(f"    Food:  {summary['mean_food_viability']:.4f}")
            print(f"    Wood:  {summary['mean_wood_viability']:.4f}")
            print(f"    Clay:  {summary['mean_clay_viability']:.4f}")

    # Save summary to JSON
    output = {
        'stationary': {
            'e1_rule_based': analyze_experiment(base_dir / 'stationary', 'E1')[0],
            'e2_ppo_equal': analyze_experiment(base_dir / 'stationary', 'E2')[0],
            'e9_pareto': e9_results
        },
        'mobile': {
            'e7_pareto': mobile_results
        }
    }

    out_path = base_dir / 'analysis_summary.json'
    with open(out_path, 'w') as f:
        json.dump(output, f, indent=2, default=str)

    print(f"\nSaved analysis to {out_path}")

if __name__ == '__main__':
    main()
