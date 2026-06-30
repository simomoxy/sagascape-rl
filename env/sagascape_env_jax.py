"""JAX SAGAscape environment: state types, step dynamics, and RL interface."""

import jax
import jax.numpy as jnp
from functools import partial

from .data import _load_rasters, _compute_growth_rates_jax
from .exploit import _run_exploit
from .fire import _run_fire
from typing import NamedTuple, Optional

class WorldState(NamedTuple):
    food_fertility: jax.Array   # flat(H*W)
    wood_stock:     jax.Array   # flat(H*W)
    wood_age:       jax.Array   # flat(H*W)
    food_regen:     jax.Array   # flat(H*W)
    wood_regen:     jax.Array   # flat(H*W)
    abandon_time:   jax.Array   # flat(H*W)
    clay_qty:       jax.Array   # flat(H*W)
    clay_source:    jax.Array   # flat(H*W) 
    growth_rates:   jax.Array   # flat(H*W)
    bad_harvest_modifier: jax.Array
    time_since_fire: jax.Array   # (H*W,) — reset to 0 when burned
    harvest_counts: jax.Array    # (H*W, 3) — food/wood/clay patch visit counts; reset each episode

class AgentState(NamedTuple):
    food_stock:          jax.Array   # (N_max,)
    wood_stock:          jax.Array   # (N_max,)
    clay_stock:          jax.Array   # (N_max,)
    work_days:           jax.Array   # (N_max,)
    food_work_days:      jax.Array   # (N_max,)
    deficit_food:        jax.Array   # (N_max,)
    deficit_wood:        jax.Array   # (N_max,)
    wood_for_clay:       jax.Array   # (N_max,)
    active:              jax.Array   # (N_max,) bool — True once start_tick reached
    deficit_food_streak: jax.Array   # (N_max,) consecutive ticks with food deficit
    deficit_wood_streak: jax.Array   # (N_max,) consecutive ticks with wood deficit

    # Mobile: movement + colonisation
    patch_idx:           jax.Array   # (N_max,) int32 — home patch flat index (H*W)
    colonise_cooldown:   jax.Array   # (N_max,) int32 — ticks before can colonise again

    
class SAGAParams(NamedTuple):
    H: int          # grid height (static)
    W: int          # grid width  (static)
    population: jax.Array # (N_max,)
    growth_rates: jax.Array     # flat(H*W) — precomputed once, not in reset
    bad_harvest_interval: float
    terr_flat: jax.Array # (N_max, max_T) — resized from N to N_max
    terr_costs: jax.Array # (N_max, max_T)
    terr_mask: jax.Array # (N_max, max_T)
    food_req: jax.Array # (N_max,)
    wood_req: jax.Array # (N_max,)
    clay_req:  jax.Array # (N_max,)
    clay_raw: jax.Array # (H*W,) spatial clay quantity raster
    original_fertility: jax.Array # flat(H*W)
    land_mask:  jax.Array # flat(H*W,)
    forest_max: jax.Array # flat(H*W)
    forest_A: jax.Array # flat(H*W,)
    forest_B: jax.Array # flat(H*W,)
    workdays_base: jax.Array # (N_max,) per-community workday budget
    food_workdays_base: jax.Array # (N_max,) per-community food workday budget
    gpg_factor: float
    clay_threshold: float
    regeneration_time: jax.Array
    regeneration_reserve: jax.Array
    agriculture_days: int
    forest_regrowth_lag: int
    active_percentage: float
    use_fire: bool
    fire_return_rate: jax.Array   # flat(H*W) — loaded from raster, never updated
    min_wood_for_fire: float      # wood threshold for ignition/spread (0.72)
    kgs_wood_per_kg_clay: float
    start_tick: jax.Array  # (N_max,) int32 — tick when community becomes active
    start_patch_idx: jax.Array  # (N_max,) int32 — initial home patch (flat index)

    # Mobile: movement + colonisation parameters (non-default fields first)
    N_max:              int              # max communities (starting N × expansion_factor)
    move_offsets: jax.Array   # (max_C, 2) int16 — (dr, dc) offsets within move_radius_px
    tobler_flat:  jax.Array   # (H*W,) float32 — walking time raster (for candidate costs)
    lamap_flat:   jax.Array   # (H*W,) float32 — LAMAP suitability in [0,1]; ones = no effect (Stationary)

    # Mobile: movement + colonisation parameters with defaults
    expansion_factor:   float = 2.0     # N_max = N_start × expansion_factor
    move_radius_px:     int = 20        # move radius in pixels (default 2 km at 100m/px)
    move_work_cost:     float = 0.15    # fraction of work_days consumed by moving
    colonise_work_cost: float = 0.30    # fraction of parent work_days consumed by founding
    daughter_fraction:  float = 0.30    # parent stocks transferred to daughter

    # Mobile: action thresholds
    abandon_threshold: float = 0.8          # confidence threshold for abandon action
    abandon_deficit_streak: int = 3        # consecutive deficit years before abandon allowed
    colonise_threshold: float = 0.7         # confidence threshold for colonise action
    colonise_surplus_mult: float = 1.5     # food surplus required (mult of food_req)
    colonise_cooldown_ticks: int = 50      # ticks before can colonise again
    colonise_extended_range_mult: float = 2.0  # territory multiplier for candidate search

    # Per-resource target security multipliers. 1.0 = harvest-to-requirement (no
    # headroom); >1.0 lets wood/clay be over-stocked so a w-conditioned policy can
    # specialise. Overridden per-community when the action dict carries
    # wood_aggressiveness / clay_aggressiveness (learnable mode).
    wood_security_factor: float = 1.0
    clay_security_factor: float = 1.0

    
class SAGAscapeEnvJax():
    def __init__(self, *args, n_workers: Optional[int] = None, **kwargs):
        pass
    
    @staticmethod
    def reset(params, key, initial_tick: int = 0):
        N_max = params.N_max
        H, W = params.H, params.W
        forest_A = params.forest_A
        forest_B = params.forest_B
        forest_max = params.forest_max
        land = params.land_mask
        food_fert = params.original_fertility
        workdays_base = params.workdays_base
        food_workdays_base = params.food_workdays_base
        clay_threshold = params.clay_threshold
        clay_raw = params.clay_raw
        original_fertility = params.original_fertility
        regeneration_time = params.regeneration_time
        regeneration_reserve = params.regeneration_reserve


        food_fert = jnp.where(land, food_fert, 0.0)
        # Wood: Verhulst initialisation (age=200, as in Sagascape setup_resources)
        age_init = jnp.float32(200)
        wood_stock = forest_A * jnp.exp(forest_B * age_init)
        wood_stock = jnp.clip(wood_stock, 0.0, forest_max)
        wood_stock = jnp.where(land, wood_stock, 0.0)
        wood_age = jnp.zeros((H * W,)) + age_init
        wood_age = jnp.where(land, wood_age, 0.0)
        food_regen = jnp.zeros(((H * W),), dtype=jnp.float32)
        wood_regen = land
        abandon_time = jnp.zeros(((H * W),), dtype=jnp.float32)

        clay_qty = clay_raw
        # clay_raw is in tonnes/ha → source threshold = clay_threshold * 10000 * 2
        clay_source = (clay_qty > clay_threshold * 10000 * 2)
        growth_rates = _compute_growth_rates_jax(
            original_fertility,
            regeneration_time,
            regeneration_reserve,
        )

        state = WorldState(
            food_fertility = food_fert,
            wood_stock = wood_stock,
            wood_age= wood_age,
            food_regen = food_regen,
            wood_regen = wood_regen,
            abandon_time = abandon_time,
            clay_qty = clay_qty,
            clay_source = clay_source,
            growth_rates = growth_rates,
            bad_harvest_modifier = jnp.float32(1.0),
            time_since_fire = jnp.zeros(H * W, dtype=jnp.float32),
            harvest_counts = jnp.zeros((H * W, 3), dtype=jnp.float32),
        )

        # Spinup: clear 60% of land (weighted by population share), accounting
        # for prior-period forest loss and agricultural fields. Each active
        # community clears its closest wooded patches.
        active_mask = (params.start_tick <= initial_tick)
        total_land = jnp.sum(land).astype(jnp.float32)
        total_active_population = jnp.sum(params.population[active_mask]).astype(jnp.float32)

        N = params.food_req.shape[0]

        for i in range(N):
            is_active = active_mask[i].item()
            pop_i = params.population[i].item()
            if is_active and pop_i > 0:
                pop_fraction = pop_i / total_active_population
                n_to_clear = jnp.int32(jnp.floor(0.60 * total_land * pop_fraction))

                n_to_clear_int = int(n_to_clear)
                if n_to_clear_int > 0:
                    comm_patch = params.start_patch_idx[i]
                    comm_y = comm_patch // W
                    comm_x = comm_patch % W

                    # Squared distance from every patch to this community
                    patch_coords_y = jnp.arange(H)[:, None] * jnp.ones((1, W), dtype=jnp.int32)
                    patch_coords_x = jnp.ones((H, 1), dtype=jnp.int32) * jnp.arange(W)[None, :]
                    dist_sq = (patch_coords_y - comm_y) ** 2 + (patch_coords_x - comm_x) ** 2

                    has_wood_2d = (wood_stock.reshape(H, W) > 0) & land.reshape(H, W)
                    dist_sq_masked = jnp.where(has_wood_2d, dist_sq, jnp.inf)

                    wood_indices = jnp.where(has_wood_2d.flatten())[0]
                    n_wood_indices = len(wood_indices)
                    if n_wood_indices > 0:
                        wood_distances = dist_sq_masked.flatten()[wood_indices]
                        sorted_by_dist = jnp.argsort(wood_distances)
                        n_clear = min(n_to_clear_int, n_wood_indices)

                        # Clear the closest n_clear wooded patches
                        to_clear = wood_indices[sorted_by_dist[:n_clear]]
                        wood_stock = wood_stock.at[to_clear].set(0.0)
                        wood_age = wood_age.at[to_clear].set(0.0)

                        state = state._replace(wood_stock=wood_stock, wood_age=wood_age)


        agent = AgentState(
            food_stock = jnp.zeros(N_max, dtype=jnp.float32),
            wood_stock = jnp.zeros(N_max, dtype=jnp.float32),
            clay_stock = jnp.zeros(N_max, dtype=jnp.float32),
            work_days = workdays_base,
            food_work_days =  food_workdays_base,
            deficit_food = jnp.zeros(N_max, dtype=jnp.float32),
            deficit_wood = jnp.zeros(N_max, dtype=jnp.float32),
            wood_for_clay = jnp.zeros(N_max, dtype=jnp.float32),
            active = (params.start_tick <= initial_tick),
            deficit_food_streak = jnp.zeros(N_max, dtype=jnp.float32),
            deficit_wood_streak = jnp.zeros(N_max, dtype=jnp.float32),
            # Mobile: initialised from params (filled in data.py)
            patch_idx = params.start_patch_idx,  # (N_max,) int32
            colonise_cooldown = jnp.zeros(N_max, dtype=jnp.int32),
        )

        return agent, state, key
    
    @staticmethod
    def _burn(agent: AgentState, params: SAGAParams) -> AgentState:
        """Deduct annual consumption from each community's stocks."""
        food_stock = agent.food_stock
        wood_stock = agent.wood_stock
        clay_stock = agent.clay_stock
        wood_for_clay = agent.wood_for_clay
        food_req = params.food_req
        wood_req = params.wood_req
        clay_req = params.clay_req
        gpg_factor = params.gpg_factor
        
        act = agent.active
        # Divide by gpg_factor to set aside seed grain (1/6) before consumption
        new_food_stock = jnp.where(act, food_stock / gpg_factor - food_req, food_stock)
        new_wood_stock = jnp.where(act, wood_stock - wood_req - wood_for_clay, wood_stock)
        new_clay_stock = jnp.where(act, clay_stock - clay_req, clay_stock)

        new_deficit_food = jnp.where(act, jnp.minimum(new_food_stock, 0.0), 0.0)
        new_deficit_wood = jnp.where(act, jnp.minimum(new_wood_stock, 0.0), 0.0)

        # Increment streak when in deficit, reset when surplus
        new_streak_food = jnp.where(
            act & (new_deficit_food < 0),
            agent.deficit_food_streak + 1.0,
            jnp.zeros_like(agent.deficit_food_streak),
        )
        new_streak_wood = jnp.where(
            act & (new_deficit_wood < 0),
            agent.deficit_wood_streak + 1.0,
            jnp.zeros_like(agent.deficit_wood_streak),
        )

        new_agent = agent._replace(
            food_stock = new_food_stock,
            wood_stock = new_wood_stock,
            clay_stock = new_clay_stock,
            deficit_food = new_deficit_food,
            deficit_wood = new_deficit_wood,
            deficit_food_streak = new_streak_food,
            deficit_wood_streak = new_streak_wood,
        )
        
        return new_agent
    
    @staticmethod
    def _regenerate(agent, state, params):
        # agent
        workdays = agent.work_days
        food_workdays = agent.food_work_days
        
        # state
        wood_stock = state.wood_stock
        food_regen = state.food_regen
        wood_regen = state.wood_regen
        food_fertility = state.food_fertility
        growth_rates = state.growth_rates
        wood_age = state.wood_age
        bad_harvest_modifier = state.bad_harvest_modifier
        
        # params
        population = params.population
        regeneration_reserve = params.regeneration_reserve
        lag = params.forest_regrowth_lag
        land = params.land_mask
        original_fertility = params.original_fertility
        forest_max = params.forest_max
        forest_A = params.forest_A
        forest_B = params.forest_B
        active_percentage = params.active_percentage
        agriculture_days = params.agriculture_days
        
        # Verhulst: Food regeneration
        food_only = food_regen.astype(bool) & ~wood_regen & land
        abandon_time = state.abandon_time
        new_abandon_time = jnp.where(food_only, abandon_time + 1, abandon_time)  
        needs_regen = (food_fertility < original_fertility) & (original_fertility > 0)
        denom = (1.0 / original_fertility) + (growth_rates / (food_fertility * (1.0 - growth_rates)))
        delta = jnp.where(denom != 0, (1.0 - food_fertility / original_fertility) / denom, 0.0)
        new_food_fertility = jnp.where(food_only & needs_regen & (food_fertility > 0),               
                   jnp.minimum(food_fertility + delta, original_fertility),  
                   jnp.where(food_only & needs_regen & (food_fertility <= 0),
                             regeneration_reserve, food_fertility)
                   )
        # Wood regeneration
        growing = wood_regen & land & (wood_stock < forest_max)
        new_wood_stock = forest_A * jnp.exp(forest_B * wood_age)
        wood_stock = jnp.where(
            growing,                                                                             
            jnp.clip(new_wood_stock, wood_stock, forest_max),
            wood_stock                                                                     
        )
        new_wood_age     = jnp.where(growing,   wood_age + 1.0, wood_age)   
        can_regrow = land & (abandon_time > lag)
        new_wood_regen   = jnp.where(can_regrow, True, wood_regen)
        
        
        # Workday reset (active communities only): work_days carry negative debt
        # forward; food_work_days always reset to base (no debt carry).
        act_pct = active_percentage
        debt_work = jnp.minimum(workdays, 0.0)
        reset_work = population * act_pct / 100.0 * 365.0 + debt_work
        reset_food = population * act_pct / 100.0 * agriculture_days  # no debt carry
        new_work_days      = jnp.where(agent.active, reset_work, workdays)
        new_food_workdays  = jnp.where(agent.active, reset_food, food_workdays)

        # Reset bad harvest modifier (applied next exploit)
        new_bad_harvest_modifier = jnp.float32(1.0)
        
        # new agent
        new_agent = agent._replace(
            work_days = new_work_days,
            food_work_days = new_food_workdays,
        )
        
        # new state
        new_state = state._replace(
            wood_stock = wood_stock,
            food_fertility = new_food_fertility,
            wood_regen = new_wood_regen,
            abandon_time = new_abandon_time,
            wood_age = new_wood_age,
            bad_harvest_modifier = new_bad_harvest_modifier,
            
        )
    
        return new_agent, new_state
    
    @staticmethod
    def _disaster(state, params, key, is_deterministic=False):
        """
        Run the disaster phase (bad harvests, fire).

        is_deterministic: if True, disable bad harvests (modifier always 1.0).
        """
        sk1, sk2 = jax.random.split(key, 2)
        bad_harvest_interval = params.bad_harvest_interval

        # Bad harvest: Poisson process with rate 1/(1+interval)
        n = jax.random.poisson(sk1, lam=1.0 / (1.0 + bad_harvest_interval))
        stochastic_modifier = jnp.where(n > 0, jnp.float32(0.5), jnp.float32(1.0))
        bad_harvest_modifier = jnp.where(is_deterministic, jnp.float32(1.0), stochastic_modifier)

        state = jax.lax.cond(
          params.use_fire,
          lambda s: _run_fire(s, params, sk2),
          lambda s: s,
          state
        )

        state = state._replace(
            bad_harvest_modifier=bad_harvest_modifier
        )

        return state
    
    @staticmethod
    def _exploit(agent, state, params, key, action=None, grid_graph=None):
        new_agent, new_state, new_params = _run_exploit(
            agent, state, params, key, action, grid_graph=grid_graph
        )
        return new_agent, new_state, new_params

    @staticmethod
    @jax.jit
    def step(agent, state, params, key, tick: jax.Array, action=None, grid_graph=None):
        """
        One simulation tick: exploit → burn → regenerate → disaster.

        action: dict with keys food_harvest_weight, wood_harvest_weight,
                aggressiveness, each (N,) float32 in [0, 1]. None → greedy all-ones.
        grid_graph: optional jaxscape GridGraph for territory recomputation on moves.

        Returns (agent, state, params, key); params may change if movements occurred.
        """
        key, sk1, sk2 = jax.random.split(key, 3)
        agent = agent._replace(active = agent.active | (tick >= params.start_tick))

        agent, state, params = SAGAscapeEnvJax._exploit(
            agent, state, params, sk1, action, grid_graph=grid_graph
        )
        agent = SAGAscapeEnvJax._burn(agent, params)
        agent, state = SAGAscapeEnvJax._regenerate(agent, state, params)

        is_deterministic = action is not None and action.get("deterministic_mode", False)
        state = SAGAscapeEnvJax._disaster(state, params, sk2, is_deterministic)

        return agent, state, params, key

    # RL interface

    @staticmethod
    def observe(agent: AgentState, state: WorldState,
                params: SAGAParams,
                episode_length: int = 200) -> jax.Array:
        """
        Per-community observation vector — 12D for both Stationary and Mobile.

        Stationary uses dims 0-9 (viability focus, ignores dims 10-11).
        Mobile uses all 12 dims (adds colonise_score, lamap_score for spatial RL).

        Dim  Feature
        0    food_stock / food_req              (surplus ratio; <0 = deficit)
        1    wood_stock / wood_req
        2    clay_stock / clay_req
        3    mean(food_fertility[terr] / cost)  / food_req   (territory food richness)
        4    mean(wood_stock[terr] / cost)      / wood_req   (territory wood richness)
        5    mean(clay_qty[terr]   / cost)      / clay_req   (territory clay richness)
        6    valid_patches / max_T              (territory fullness, proxy for crowding)
        7    n_active / N                       (community density, coarse crowding proxy)
        8    deficit_food_streak / episode_length
        9    population / max_population
        10   best_colonise_cell_score           [Mobile, Stationary ignores]
        11   lamap_score_here                   [Mobile, Stationary ignores]

        Returns (N, 12). Stationary uses first 10 dims, Mobile uses all 12.
        """
        N     = params.food_req.shape[0]
        max_T = params.terr_flat.shape[1]

        safe_food = jnp.where(params.food_req > 0, params.food_req, 1.0)
        safe_wood = jnp.where(params.wood_req > 0, params.wood_req, 1.0)
        safe_clay = jnp.where(params.clay_req > 0, params.clay_req, 1.0)

        # dims 0-2: stock surplus ratios
        d0 = agent.food_stock / safe_food
        d1 = agent.wood_stock / safe_wood
        d2 = agent.clay_stock / safe_clay

        # dims 3-5: territory resource richness — mean(resource/cost) over valid patches
        #   terr_flat (N, max_T), terr_costs (N, max_T), terr_mask (N, max_T)
        food_t = state.food_fertility[params.terr_flat]          # (N, max_T)
        wood_t = state.wood_stock[params.terr_flat]              # (N, max_T)
        clay_t = state.clay_qty[params.terr_flat]                # (N, max_T)
        safe_c = jnp.where(params.terr_costs > 0, params.terr_costs, 1.0)
        mask   = params.terr_mask.astype(jnp.float32)            # (N, max_T)
        n_valid = jnp.maximum(mask.sum(axis=1), 1.0)             # (N,)

        d3 = (food_t / safe_c * mask).sum(axis=1) / n_valid / safe_food
        d4 = (wood_t / safe_c * mask).sum(axis=1) / n_valid / safe_wood
        d5 = (clay_t / safe_c * mask).sum(axis=1) / n_valid / safe_clay

        # dim 6: territory fullness (valid patches / max_T)
        d6 = n_valid / float(max_T)

        # dim 7: fraction of communities currently active (coarse crowding)
        d7 = jnp.full(N, agent.active.astype(jnp.float32).mean())

        # dim 8: normalised food deficit streak
        d8 = agent.deficit_food_streak / float(episode_length)

        # dim 9: population fraction
        max_pop = jnp.maximum(params.population.max(), 1.0)
        d9 = params.population / max_pop

        # dim 10 (Mobile): best colonise-cell score over the territory.
        # Score = (food*0.5 + wood*0.3 + clay*0.2) / cost
        terr_indices = params.terr_flat  # (N_max, max_T)
        costs = params.terr_costs         # (N_max, max_T)
        masks = params.terr_mask          # (N_max, max_T)

        food_at_terr = state.food_fertility[terr_indices]  # (N_max, max_T)
        wood_at_terr = state.wood_stock[terr_indices]      # (N_max, max_T)
        clay_at_terr = state.clay_qty[terr_indices]        # (N_max, max_T)

        safe_costs = jnp.where(costs > 0, costs, 1.0)
        resource_score = (food_at_terr * 0.5 + wood_at_terr * 0.3 + clay_at_terr * 0.2)
        score_per_cost = resource_score / safe_costs * masks.astype(jnp.float32)

        d10 = jnp.max(score_per_cost, axis=1)  # (N_max,), 0 for inactive communities

        # dim 11: lamap_score_here — suitability at home patch (0 for Stationary)
        d11 = params.lamap_flat[agent.patch_idx[:N]]

        return jnp.stack([d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11], axis=-1)  # (N, 12)

    @staticmethod
    def viability(agent: AgentState, params: SAGAParams) -> jax.Array:
        """
        Per-community viability vector (N, 3) — [food, wood, clay] surplus ratios.

        surplus_i = (stock_i - req_i) / req_i  clipped to [-3, 1]
          +1  : stock = 2 * req  (well-supplied)
           0  : stock = req exactly  (break-even)
          -1  : stock = 0  (depleted)
          -3  : stock = -2 * req  (deep debt; gradient saturates here)

        The clip floor prevents vanishing gradients for communities in deep deficit.
        Inactive communities return (0, 0, 0).
        """
        safe_food = jnp.where(params.food_req > 0, params.food_req, 1.0)
        safe_wood = jnp.where(params.wood_req > 0, params.wood_req, 1.0)
        safe_clay = jnp.where(params.clay_req > 0, params.clay_req, 1.0)

        v_food = jnp.clip((agent.food_stock - params.food_req) / safe_food, -3.0, 3.0)
        v_wood = jnp.clip((agent.wood_stock - params.wood_req) / safe_wood, -3.0, 3.0)
        v_clay = jnp.clip((agent.clay_stock - params.clay_req) / safe_clay, -3.0, 3.0)

        v = jnp.stack([v_food, v_wood, v_clay], axis=-1)   # (N, 3)
        return jnp.where(agent.active[:, None], v, 0.0)

    @staticmethod
    def reward(agent: AgentState, params: SAGAParams,
               weights: jax.Array = None) -> jax.Array:
        """
        Per-community reward r_t in [-3, 3], shape (N,).

        r_i = mean(weights * viability_i)  — weighted mean over 3 resources.

        weights: (3,) resource weights [food_w, wood_w, clay_w], default (1/3, 1/3, 1/3).
        Equal weights reproduce the canonical viability = (food + wood + clay) / 3.

        Returns (N,) — communities are NOT averaged here so each receives its own
        advantage estimate during PPO training. For logging, call .mean() on the result.
        Inactive communities return 0.0 (via viability()).
        """
        if weights is None:
            weights = jnp.array([1.0 / 3, 1.0 / 3, 1.0 / 3])

        v = SAGAscapeEnvJax.viability(agent, params)   # (N, 3)
        return (v * weights).sum(axis=-1)               # (N,)
        
    
    
        
        