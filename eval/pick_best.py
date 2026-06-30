"""Find the result directory whose checkpoint has the highest mean reward.

Prints the path to the best directory (for use in shell scripts).
"""

import argparse
import glob
import os
import pandas as pd


def best_checkpoint(result_dir: str) -> tuple[str, float]:
    """Return (checkpoint_path, best_mean_reward) for a result directory."""
    log = os.path.join(result_dir, "training_log.csv")
    if not os.path.isfile(log):
        return None, float("-inf")

    df = pd.read_csv(log)
    if df.empty:
        return None, float("-inf")

    best_ep = int(df.loc[df["mean_reward"].idxmax(), "episode"])
    best_reward = float(df["mean_reward"].max())

    # Find matching checkpoint file
    ckpt_pattern = os.path.join(result_dir, "checkpoints", f"ep_{best_ep:05d}.msgpack")
    if not os.path.isfile(ckpt_pattern):
        # Fall back to latest checkpoint
        ckpts = sorted(glob.glob(os.path.join(result_dir, "checkpoints", "ep_*.msgpack")))
        ckpt_pattern = ckpts[-1] if ckpts else None

    return ckpt_pattern, best_reward


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dirs", nargs="+", required=True)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    dirs = []
    for pattern in args.dirs:
        dirs.extend(sorted(glob.glob(pattern)))

    best_path, best_reward, best_dir = None, float("-inf"), None
    for d in dirs:
        path, reward = best_checkpoint(d)
        if args.verbose:
            print(f"{os.path.basename(d)}: reward={reward:.4f}  ckpt={path}", flush=True)
        if reward > best_reward:
            best_reward, best_path, best_dir = reward, path, d

    # Print just the result dir (for shell capture).
    print(best_dir)


if __name__ == "__main__":
    main()
