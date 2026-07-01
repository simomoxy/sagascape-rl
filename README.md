# SAGAscape-RL

A JAX, multi-agent, multi-objective common-pool-resource environment for
archaeological settlement modelling, with a multi-agent PPO (MAPPO) trainer
that sweeps a resource-preference simplex to trace a behavioural Pareto front.

This is the code accompanying the work-in-progress paper *Multi-Objective
Inverse Preference Inference for Archaeological Equifinality: A Forward Pareto
Sweep on a Settlement Agent-Based Model* (MODeM workshop, IJCAI-ECAI 2026).

## What this is

Different subsistence priorities can produce indistinguishable spatial
settlement patterns (*equifinality*). We re-pose this as multi-objective
inverse preference inference and deliver its forward half: communities
optimise a vector-valued viability reward over three resources (food, wood,
clay); sweeping the preference weight `w` over the simplex and training one
policy per `w` traces a Pareto front whose fit to held-out site records is a
likelihood surface over preferences.

The environment re-implements the landscape of the original **SAGAscape**
model (Boogers & Daems, 2022,
DOI [10.5334/jcaa.90](https://journal.caa-international.org/articles/10.5334/jcaa.90))
as a JAX-accelerated grid world, and replaces its hand-coded resource
priorities with a parameter-shared learned policy.

Two action spaces are provided:

- **Stationary** — communities are fixed; the policy allocates the annual
  workday budget across the three resources (`run_stationary.py`).
- **Mobile** — adds spatial actions (move, colonise, abandon) and the LAMAP
  harvest-efficiency multiplier (`run_mobile.py`).

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Requires Python 3.10+. Training is CPU-capable for smoke tests; full runs
benefit from a GPU (the paper used a single NVIDIA A100).

## Quickstart (no data needed)

Both entry points run on synthetic data with `--smoke`:

```bash
python run_stationary.py --smoke
python run_mobile.py --smoke
```

## Running on the real landscape

The repository ships no GIS data. Obtain the original SAGAscape landscape and
place it under `Sagascape/data/` as described in
[`data/README.md`](data/README.md), then:

```bash
# Stationary sweep: one policy per preference vector w = (food, wood, clay)
python run_stationary.py --reward_weights 0.33 0.33 0.33 --seed 42 \
    --output_dir results/stationary/equal
python run_stationary.py --reward_weights 1.0 0.0 0.0 --seed 42 \
    --output_dir results/stationary/food_only

# Rule-based / random baselines
python run_stationary.py --mode rule_based --output_dir results/baseline

# Mobile (spatial action space)
python run_mobile.py --period iron_age_archaic \
    --target_period achaemenid_hellenistic --seed 42 \
    --output_dir results/mobile/equal
```

Each Pareto-sweep point trains five seeds (42–46) under a different `w`. The
paper studies the Iron Age Archaic to Achaemenid–Hellenistic transition.
Reproducing the exact held-out numbers requires the site/LAMAP data, which is
not redistributed (see [`data/README.md`](data/README.md)).

## Repository layout

```
env/         JAX environment (state, harvest/exploit, fire, territory, LAMAP, reward)
policies/    MAPPO trainer (ppo.py), rule-based and random baselines
run_stationary.py   stationary training entry point
run_mobile.py       mobile (spatial) training entry point
eval/        scripts that turn training logs into the paper's figures and tables
validation/  tick-1 aggregate comparison against the original NetLogo SAGAscape
tests/       smoke tests, and a NetLogo-validation test (skipped without data)
data/        documented stub; no data is bundled
```

## Tests

```bash
python -m pytest tests/
```

The smoke tests run on synthetic data. The NetLogo-validation test is skipped
automatically unless the SAGAscape data is present under `Sagascape/data/`.

## Validation against NetLogo

The JAX environment is a re-implementation of the original NetLogo SAGAscape
model, so we check that it reproduces NetLogo's behaviour. `validation/` runs
the deterministic tick-1 aggregate-stock comparison from the paper (security
factor 1.5, bad harvests off, community populations scaled so the active total
population matches NetLogo's 12,492 inhabitants — the agents are the
communities, population is summed across them):

```bash
python validation/netlogo_validation.py    # requires Sagascape/data/
```

| Metric | JAX | NetLogo | Rel. error |
|---|---:|---:|---:|
| population | 12492.00 | 12492.00 | 0.0% |
| clay (t) | 127.54 | 127.54 | 0.0% |
| wood (m³) | −9615.24 | −9599.00 | 0.2% |
| food (t) | 2578.97 | 3435.00 | 24.9% |

Population, clay, and wood agree to within measurement precision. Food diverges
because the two implementations draw independent per-community population
samples, so per-community workday budgets and patch-selection sequences differ;
this is expected and discussed in the paper supplement.

## Citing

If you use this code, please cite the accompanying paper and the original
SAGAscape model:

```bibtex
@inproceedings{jaxy2026sagascaperl,
  title     = {Multi-Objective Inverse Preference Inference for Archaeological
               Equifinality: A Forward Pareto Sweep on a Settlement
               Agent-Based Model},
  author    = {Jaxy, Simon and Vincke, Luca and Silue, Bram and
               Daems, Dries and Vandam, Ralf and Libin, Pieter},
  booktitle = {Multi-Objective Decision Making Workshop (MODeM) at IJCAI-ECAI},
  year      = {2026},
}

@article{boogers2022sagascape,
  title     = {SAGAscape: Simulating resource exploitation strategies in
               Iron Age to Hellenistic communities in Southwest Anatolia},
  author    = {Boogers, Stef and Daems, Dries},
  journal   = {Journal of Computer Applications in Archaeology},
  volume    = {5},
  number    = {1},
  year      = {2022},
  doi       = {10.5334/jcaa.90},
}
```

## License

Licensed under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/)
— see [LICENSE](LICENSE).
