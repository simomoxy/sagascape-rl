"""Wildfire ignition and spread sub-step (replicates Sagascape disaster() fire logic)."""

import jax
import jax.numpy as jnp

# Static compile-time bounds (JAX requires fixed array sizes); both conservative.
MAX_FIRES  = 50   # upper bound on simultaneous ignition starts
MAX_SPREAD = 30   # upper bound on spread steps per fire (mean size ≈ 1.7 ha)


def _compute_peripheral(burned_mask, wood_stock, H, W, min_wood):
    """4-connected neighbours of burned set that have wood and aren't burned."""
    # Index arithmetic (JIT-compatible without static H/W)
    HW = burned_mask.shape[0]
    idx = jnp.arange(HW)

    left = idx - 1
    left_valid = (idx % W) > 0

    right = idx + 1
    right_valid = (idx % W) < (W - 1)

    up = idx - W
    up_valid = idx >= W

    down = idx + W
    down_valid = idx < (HW - W)

    adj = jnp.zeros(HW, dtype=bool)
    adj = jnp.where(left_valid, adj.at[left].get() | burned_mask, adj)
    adj = jnp.where(right_valid, adj.at[right].get() | burned_mask, adj)
    adj = jnp.where(up_valid, adj.at[up].get() | burned_mask, adj)
    adj = jnp.where(down_valid, adj.at[down].get() | burned_mask, adj)

    return adj & ~burned_mask & (wood_stock > min_wood)


def _ignition(state, params, key):
    """Vectorised ignition: compute ignited mask and zero those patches."""
    wood_stock = state.wood_stock
    wood_age   = state.wood_age
    tsf        = state.time_since_fire
    frr        = params.fire_return_rate
    min_wood   = params.min_wood_for_fire

    key, sk_drought, sk_ign = jax.random.split(key, 3)

    drought = jax.random.uniform(sk_drought)

    p_base  = jnp.where(frr > 0, 1.0 / (frr * 4.0), 0.0)
    denom   = jnp.where(1.0 - p_base > 0, 1.0 - p_base, jnp.float32(1e-10))
    odds    = p_base / denom * drought
    p_ign   = jnp.where(p_base < 1.0, odds / (1.0 + odds), drought)
    ignited = (wood_stock > min_wood) & (jax.random.uniform(sk_ign, wood_stock.shape) < p_ign)

    wood_stock = jnp.where(ignited, 0.0, wood_stock)
    wood_age   = jnp.where(ignited, 0.0, wood_age)
    tsf        = jnp.where(ignited, 0.0, tsf)

    return wood_stock, wood_age, tsf, ignited, key


def _spread_one_fire(H, W, start_idx, max_size, wood_stock, wood_age, tsf, key, min_wood):
    """
    Spread a single fire via fori_loop (vmap-compatible).

    Each step: 10% chance to stop spontaneously; stop when no wooded peripheral
    patches remain or n >= max_size; otherwise burn a random peripheral patch.
    """
    HW = wood_stock.shape[0]
    burned_mask = jnp.zeros(HW, dtype=bool).at[start_idx].set(True)

    def step(_, carry):
        burned_mask, ws, wa, tsf, key, stop = carry
        key, sk_stop, sk_pick = jax.random.split(key, 3)
        peripheral = _compute_peripheral(burned_mask, ws, H, W, min_wood)
        stop       = ~jnp.any(peripheral) | (jax.random.uniform(sk_stop) < 0.1)
        scores     = jnp.where(peripheral & ~stop, jax.random.uniform(sk_pick, (HW,)), jnp.float32(-1.0))
        new_patch  = jnp.argmax(scores)

        burned_mask = jnp.where(~stop, burned_mask.at[new_patch].set(True), burned_mask)
        ws          = jnp.where(~stop, ws.at[new_patch].set(0.0),           ws)
        wa          = jnp.where(~stop, wa.at[new_patch].set(0.0),           wa)
        tsf         = jnp.where(~stop, tsf.at[new_patch].set(0.0),          tsf)

        return (burned_mask, ws, wa, tsf, key, stop)

    init = (burned_mask, wood_stock, wood_age, tsf, key, jnp.bool_(False))
    _, wood_stock, wood_age, tsf, _, _ = jax.lax.fori_loop(0, MAX_SPREAD, step, init)
    return wood_stock, wood_age, tsf


def _run_fire(state, params, key):
    """Run the fire sub-step: probabilistic ignition then per-fire spread."""
    H = params.H
    W = params.W

    key, sk_ign, sk_sizes, sk_spread = jax.random.split(key, 4)

    # 1. Ignition (vectorised over all patches)
    wood_stock, wood_age, tsf, ignited, _ = _ignition(state, params, sk_ign)

    # Ignited patch indices, padded to MAX_FIRES with -1
    (fire_starts,) = jnp.nonzero(ignited, size=MAX_FIRES, fill_value=-1)

    # 2. Per-fire max spread sizes; u ~ Uniform(0,1), max_size = -4*log10(1-u) (mean ≈ 1.7 ha)
    u         = jnp.maximum(
        jax.random.uniform(sk_sizes, (MAX_FIRES,), dtype=jnp.float32),
        jnp.float32(1e-10),
    )
    max_sizes = (-4.0 * jnp.log10(1.0 - u)).astype(jnp.int32)

    # One independent key per fire
    spread_keys = jax.random.split(sk_spread, MAX_FIRES)

    # 3. Sequential spread (later fires see the already-burned landscape)
    def process_one(i, carry):
        wood_stock, wood_age, tsf = carry

        idx      = fire_starts[i]
        max_size = max_sizes[i]
        sk       = spread_keys[i]

        # Skip padding entries (idx == -1) and tiny fires (max_size <= 1)
        is_real = (idx >= 0) & (max_size > jnp.int32(1))

        ws_new, wa_new, tsf_new = _spread_one_fire(
            H, W, idx, max_size, wood_stock, wood_age, tsf, sk, params.min_wood_for_fire
        )

        wood_stock = jnp.where(is_real, ws_new,  wood_stock)
        wood_age   = jnp.where(is_real, wa_new,  wood_age)
        tsf        = jnp.where(is_real, tsf_new, tsf)

        return (wood_stock, wood_age, tsf)

    init = (wood_stock, wood_age, tsf)
    wood_stock, wood_age, tsf = jax.lax.fori_loop(0, MAX_FIRES, process_one, init)

    return state._replace(
        wood_stock      = wood_stock,
        wood_age        = wood_age,
        time_since_fire = tsf,
    )
