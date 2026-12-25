from functools import partial
from numbers import Integral
from typing import NamedTuple, Tuple

import jax
import jax.numpy as jnp
from jax import lax

from .basic_function import (
    basic_partial,
    get_zeta_l,
    refine_gradient,
)
from .error_estimator import error_sum
from .solution import (
    _match_initial,
    add_points,
    find_create_points,
    get_buried_error,
    get_poly_coff,
    get_real_roots,
)
from .utils import (
    _packed_indices,
    Error_State,
    Iterative_State,
    MagnificationInfo,
    warn_length_not_enough,
)


jax.config.update("jax_enable_x64", True)


class _ContourState(NamedTuple):
    """Private adaptive state, including node-aligned (D, dz/dtheta, D') arrays.

    The partials belong to these roots and theta at fixed rho, s, q. They must
    follow every insertion, image permutation, expansion and rollback. They are
    rebuilt for each contour solve and are not part of the public diagnostics.
    """

    trajectory_l: jax.Array
    rho: jax.Array
    s: jax.Array
    q: jax.Array
    roots: Iterative_State
    error: Error_State
    node_partials: tuple[jax.Array, jax.Array, jax.Array]
    crossing_e4_peak: jax.Array


@partial(jax.jit, static_argnames=("arraylength",))
def _expand_contour_state(state, arraylength):
    """Expand roots and their cached partials together, including saved states."""
    roots = state.roots
    pad_fun = lambda x, value: jnp.pad(
        x, ((0, arraylength), (0, 0)), constant_values=value
    )
    return state._replace(
        roots=roots._replace(
            theta=pad_fun(roots.theta, jnp.nan),
            roots=pad_fun(roots.roots, jnp.nan),
            parity=pad_fun(roots.parity, jnp.nan),
            ghost_roots_distant=pad_fun(roots.ghost_roots_distant, jnp.nan),
            sort_flag=pad_fun(roots.sort_flag, True),
        ),
        error=state.error._replace(error_hist=pad_fun(state.error.error_hist, 0.0)),
        node_partials=jax.tree.map(lambda x: pad_fun(x, jnp.nan), state.node_partials),
    )


def build_add_theta(theta, idx, add_number, max_add, max_total_num):
    """Build packed theta values for all selected intervals at once."""
    add_number = add_number.reshape(-1)
    valid_idx = idx >= 0
    safe_idx = jnp.where(valid_idx, idx, 1)
    local_index = jnp.arange(1, max_add + 1)[None, :]

    theta_left = theta[safe_idx - 1, 0][:, None]
    theta_right = theta[safe_idx, 0][:, None]
    candidate_theta = theta_left + local_index * (theta_right - theta_left) / (
        add_number[:, None] + 1
    )
    valid = valid_idx[:, None] & (local_index <= add_number[:, None])
    selected = _packed_indices(valid, max_total_num)
    safe_selected = jnp.where(selected >= 0, selected, 0)

    add_theta = candidate_theta.reshape(-1)[safe_selected]
    add_theta = jnp.where(selected >= 0, add_theta, jnp.nan)[:, None]

    candidate_idx = jnp.broadcast_to(idx[:, None], candidate_theta.shape)
    add_idx = candidate_idx.reshape(-1)[safe_selected]
    add_idx = jnp.where(selected >= 0, add_idx, -1)
    return add_theta, add_idx


def _integral_on_mesh(geometry, roots_state, *, astrometry=False):
    """Evaluate the area and optional first moment on the selected mesh."""
    x, y, rho, s, q = geometry
    roots = roots_state.roots
    mask = ~jnp.isnan(roots)
    # Use finite placeholders before differentiating through the padded contour.
    roots = jnp.where(mask, roots, 100.0)
    parity = jnp.where(mask, roots_state.parity, 0.0)
    # Keep one angle per source node until we need to broadcast over images.
    theta = jnp.where(jnp.isnan(roots_state.theta), 0.0, roots_state.theta)
    zeta_l = get_zeta_l(rho, x + 1j * y, theta)
    roots = refine_gradient(zeta_l, q, s, roots)

    mask_diff = mask[1:] & mask[:-1]
    mesh = roots_state._replace(theta=theta, roots=roots, parity=parity)
    mag_ndarray = (
        (roots.imag[0:-1] + roots.imag[1:])
        * (roots.real[0:-1] - roots.real[1:])
        * parity[0:-1]
    )
    mag = 1 / 2 * jnp.sum(jnp.where(mask_diff, mag_ndarray, 0.0).sum(axis=1))

    # Recompute partials here: the adaptive cache has stopped gradients,
    # whereas this replay must retain the physical parameters' dependence.
    origin = x + 1j * y if astrometry else None
    _, magc, parab, _, moment = error_sum(mesh, rho, q, s, mask, origin=origin)
    mag = ((mag + magc + parab) / (jnp.pi * rho**2))[0]
    return (mag, moment) if astrometry else mag


@jax.custom_jvp
def _final_magnification(geometry, roots_state, mag):
    """Reuse the adaptive integral's value and differentiate on its final mesh."""
    return mag


@_final_magnification.defjvp
def _final_magnification_jvp(primals, tangents):
    geometry, roots_state, _ = primals
    # Replay before padding the public diagnostics, at the selected layer's size.
    partials = jax.grad(_integral_on_mesh)(geometry, roots_state)
    # Calling the primal keeps its derivative when differentiating this rule again.
    return _final_magnification(*primals), jnp.vdot(partials, tangents[0])


def _validate_contour_capacities(capacities):
    """Check static buffer sizes before tracing the contour loops."""
    if not isinstance(capacities, tuple) or not capacities:
        raise ValueError("contour_capacities must be a nonempty tuple of integers")
    if any(not isinstance(c, Integral) or isinstance(c, bool) for c in capacities):
        raise TypeError("contour_capacities must contain only integers")
    # Three spare slots and a closed polygon with at least three distinct nodes.
    if capacities[0] < 7:
        raise ValueError("contour_capacities must start with at least 7 slots")
    if any(a >= b for a, b in zip(capacities, capacities[1:])):
        raise ValueError("contour_capacities must be strictly increasing")
    return tuple(map(int, capacities))


@partial(jax.jit, static_argnames=["contour_capacities"])
def contour_integral(
    trajectory_l,
    tol,
    retol,
    rho,
    s,
    q,
    *,
    contour_capacities: tuple[int, ...] = (60, 140, 290),
) -> Tuple[jnp.ndarray, MagnificationInfo]:
    """Integrate one uniform source in the low-mass lens frame.

    Each capacity after initialization adds a separately compiled refinement
    loop. More stages can reduce work on short contours but increase compilation
    time. The last capacity sets the length of the diagnostic arrays.

    Forward and reverse derivatives use the final mesh and the implicit
    lens equation. They hold the refinement decisions fixed.
    Check convergence separately for gradients near a caustic.

    Args:
        trajectory_l (complex): Source position in the low-mass lens frame.
            Convert center-of-mass coordinates with `to_lowmass`.
        tol (float): Absolute magnification tolerance.
        retol (float): Relative magnification tolerance.
        rho (float): Angular source radius in Einstein-radius units.
        s (float): Projected lens separation in Einstein-radius units.
        q (float): Mass ratio in the low-mass frame, with `0 < q <= 1`. This
            low-level function does not exchange mass labels. Prefer
            [`microlux.extended_light_curve`][] for arbitrary positive input ratios.
            An existing internal position with `q > 1` transforms as
            `(trajectory_l, q) -> (s - trajectory_l, 1/q)`.
        contour_capacities (tuple): Strictly increasing integer buffer sizes.
            The first size must be at least 7. The initial mesh uses three
            fewer samples than this size, including the closing endpoint.
            For example, `(30, 60, 120, 480)` starts with 27 samples and
            refines at capacities 60, 120 and 480. A single size disables
            expansion.

    Returns:
        tuple: Magnification and [`MagnificationInfo`][microlux.MagnificationInfo]
            for one epoch. If `info.error_state.exceed_flag` is true, the
            last available mesh may miss the requested tolerance. Increase
            the capacity and recompute.
    """

    contour_capacities = _validate_contour_capacities(contour_capacities)
    return _contour_integral(trajectory_l, tol, retol, rho, s, q, contour_capacities)


def _contour_integral(
    trajectory_l, tol, retol, rho, s, q, contour_capacities, *, astrometry=False
):
    initial_capacity = contour_capacities[0]
    total_capacity = contour_capacities[-1]
    init_args = lax.stop_gradient((rho, s, q, trajectory_l, tol, retol))
    initial = contour_init(
        *init_args, inite=initial_capacity - 3, n_ite=initial_capacity
    )
    geometry = jnp.stack(
        jnp.broadcast_arrays(jnp.real(trajectory_l), jnp.imag(trajectory_l), rho, s, q)
    ).astype(initial.error.mag.dtype)

    def finish(state):
        if astrometry:
            # Only the final mesh needs a moment. Differentiate that same mesh
            # through the lens equation, with the adaptive decisions held fixed.
            result = _integral_on_mesh(geometry, state.roots, astrometry=True)
            mag = result[0]
        else:
            result = mag = _final_magnification(
                geometry, state.roots, state.error.mag[0]
            )
        # All branches must return the same public shapes, even on early exit.
        padding = total_capacity - state.roots.theta.shape[0]
        if padding:
            state = _expand_contour_state(state, padding)
        # The squared-gap slope is private to refinement.
        roots = state.roots._replace(
            ghost_roots_distant=state.roots.ghost_roots_distant[:, :1]
        )
        error = state.error._replace(mag=mag[None])
        return result, MagnificationInfo(trajectory_l, rho, s, q, roots, error)

    last = len(contour_capacities) - 1

    def solve_layer(state, layer):
        capacity = contour_capacities[layer]
        if layer:
            state = _expand_contour_state(state, capacity - len(state.roots.theta))

        def needs_refinement(carry):
            current, requested = carry
            return (requested < capacity - 2) & cond_fun(current)

        # A rejected insertion leaves the mesh and cached partials untouched.
        # Only the requested count needs to survive for expansion or a warning.
        current, requested = lax.while_loop(
            needs_refinement,
            lambda carry: while_body_fun(carry[0]),
            (state, state.roots.sample_num),
        )
        full = requested >= capacity - 2
        if layer < last:
            return lax.cond(
                full, lambda: solve_layer(current, layer + 1), lambda: finish(current)
            )
        lax.cond(
            full,
            lambda: jax.debug.callback(warn_length_not_enough, requested, capacity),
            lambda: None,
        )
        return finish(current._replace(error=current.error._replace(exceed_flag=full)))

    # Initial sampling normally leaves no space for the first insertion.
    # The loop test handles an already-converged mesh without tracing a
    # separate copy of the final integral and its derivatives.
    return solve_layer(initial, min(1, last))


@partial(jax.jit, static_argnames=("inite", "n_ite"))
def contour_init(
    rho, s, q, trajectory_l, epsilon, epsilon_rel=1e-3, inite=30, n_ite=60
):
    """
    Perform initial contour integration with a fixed array length.

    Args:
        rho (float): The source radius in units of the Einstein radius.
        s (float): The separation between the two lens components.
        q (float): The mass ratio of the two lens components.
        trajectory_l (array): The source position in the low-mass lens coordinate system.
        epsilon (float): The integration precision.
        epsilon_rel (float, optional): The relative integration precision. Defaults to 1e-3.
        inite (int, optional): The number of initial integration points. Defaults to 30.
        n_ite (int, optional): The total number of integration points. Defaults to 60.

    Returns:
        result (tuple): A tuple containing the integration result and other intermediate variables.
    """
    m1 = 1 / (1 + q)
    m2 = q / (1 + q)
    theta = jnp.where(
        jnp.arange(n_ite) < inite - 1,
        jnp.resize(jnp.linspace(0, 2 * jnp.pi, inite), n_ite),
        jnp.nan,
    )[:, None]
    zeta_l = get_zeta_l(rho, trajectory_l, theta)
    coff = get_poly_coff(zeta_l, s, q / (1 + q))
    roots, parity, ghost_roots_dis, outloop, coff, zeta_l, theta, _ = get_real_roots(
        coff, zeta_l, theta, s, m1, m2, jnp.arange(n_ite)
    )

    # Close the contour before matching, using the first surviving angle.
    # Independent endpoint solves can leave gaps that bias the first moment.
    sample_n = inite - outloop
    last = sample_n - 1
    theta = theta.at[last].set(theta[0] + 2 * jnp.pi)
    roots = roots.at[last].set(roots[0])
    parity = parity.at[last].set(parity[0])
    ghost_roots_dis = ghost_roots_dis.at[last].set(ghost_roots_dis[0])

    buried_error = get_buried_error(ghost_roots_dis, sample_n, theta, rho)

    roots, parity = _match_initial(roots, parity, sample_n)
    sort_flag = jnp.ones((n_ite, 1), dtype=bool)

    Is_create = find_create_points(roots, parity, sample_n)
    roots_State = Iterative_State(
        sample_n, theta, roots, parity, ghost_roots_dis, sort_flag, Is_create
    )

    #####计算第一次的误差，放大率
    mag_no_diff_num = 0
    mag = (
        1
        / 2
        * jnp.nansum(
            jnp.nansum(
                (roots.imag[0:-1] + roots.imag[1:])
                * (roots.real[0:-1] - roots.real[1:])
                * parity[0:-1],
                axis=0,
            )
        )
    )
    node_partials = basic_partial(roots, theta, rho, q, s)
    error_hist, magc, parab, crossing_e4_peak, _ = error_sum(
        roots_State, rho, q, s, partials=node_partials
    )
    mag = (mag + magc + parab) / (jnp.pi * rho**2)
    error_hist += buried_error
    mag_State = Error_State(
        mag, mag_no_diff_num, outloop, error_hist, epsilon, epsilon_rel
    )

    return _ContourState(
        trajectory_l, rho, s, q, roots_State, mag_State, node_partials, crossing_e4_peak
    )


def cond_fun(carry):
    roots_State, mag_State = carry.roots, carry.error
    theta = roots_State.theta
    sample_n = roots_State.sample_num
    error_hist = mag_State.error_hist
    epsilon = mag_State.epsilon
    epsilon_rel = mag_State.epsilon_rel
    mag = mag_State.mag
    outloop = mag_State.outloop
    K = 2
    mini_interval = jnp.nanmin(jnp.abs(jnp.diff(theta, axis=0)))
    abs_mag_cond = jnp.nansum(error_hist) > epsilon

    local_rel = epsilon_rel / jnp.sqrt(sample_n / K)
    rel_mag_cond = (error_hist / jnp.abs(mag) > local_rel).any()
    # At crossings, a small total error can hide a poorly resolved gradient.
    # Give ordinary e4 the same local budget used for inserting points.
    refine_e4 = carry.crossing_e4_peak > jnp.abs(mag[0]) * local_rel

    loop = (
        rel_mag_cond
        & (mini_interval > 1e-14)
        & (outloop <= 2)
        & (abs_mag_cond | refine_e4)
    )
    return loop


def while_body_fun(state):
    """Return the last valid mesh and the count requested before deletion."""
    trajectory_l, rho, s, q = state.trajectory_l, state.rho, state.s, state.q
    roots_State, mag_State = state.roots, state.error
    theta = roots_State.theta
    sample_n = roots_State.sample_num
    error_hist = mag_State.error_hist
    capacity = len(theta)
    max_add = 4
    k = capacity // 5
    budget = capacity // 2
    relative = error_hist / jnp.abs(mag_State.mag)
    local_rel = mag_State.epsilon_rel / jnp.sqrt(sample_n / 2)
    wanted = relative > local_rel

    def prioritize():
        # Break ties by index, then restore angular order.
        score = jnp.where(wanted[:, 0], error_hist[:, 0], -jnp.inf)
        return jnp.sort(lax.top_k(score, k)[1]).astype(jnp.int_)

    idx = lax.cond(
        jnp.sum(wanted) > k,
        prioritize,
        lambda: _packed_indices(wanted, k),
    )
    ratio = relative[idx] / mag_State.epsilon_rel * jnp.sqrt(sample_n / 2)
    add_number = jnp.minimum(jnp.ceil(ratio**0.2).astype(int), max_add)
    add_number = jnp.where((idx == -1)[:, None], 0, add_number)
    # With k <= budget, scaling down cannot round every request to zero.
    scale = budget / jnp.maximum(budget, add_number.sum())
    add_number = (add_number * scale).astype(int)

    def update_carry(carrylast):
        add_theta, idx_all = build_add_theta(
            theta,
            idx,
            add_number,
            max_add=max_add,
            max_total_num=budget,
        )
        add_zeta_l = get_zeta_l(rho, trajectory_l, add_theta)
        roots_State_new, node_partials, buried_error, add_outloop = add_points(
            idx_all,
            add_zeta_l,
            add_theta,
            roots_State,
            carrylast.node_partials,
            rho,
            s,
            q,
        )
        mag_State_new, crossing_e4_peak = update_mag(
            roots_State_new,
            mag_State,
            rho,
            q,
            s,
            buried_error,
            add_outloop,
            node_partials,
        )
        return carrylast._replace(
            roots=roots_State_new,
            error=mag_State_new,
            node_partials=node_partials,
            crossing_e4_peak=crossing_e4_peak,
        )

    requested = sample_n + add_number.sum()
    updated = lax.cond(requested < capacity - 2, update_carry, lambda x: x, state)
    return updated, requested


def update_mag(
    roots_State, mag_State_last, rho, q, s, buried_error, add_outloop, node_partials
):
    maglast = mag_State_last.mag
    epsilon = mag_State_last.epsilon
    epsilon_rel = mag_State_last.epsilon_rel

    mag = (
        1
        / 2
        * jnp.nansum(
            jnp.nansum(
                (roots_State.roots.imag[0:-1] + roots_State.roots.imag[1:])
                * (roots_State.roots.real[0:-1] - roots_State.roots.real[1:])
                * roots_State.parity[0:-1],
                axis=0,
            )
        )
    )
    error_hist, magc, parab, crossing_e4_peak, _ = error_sum(
        roots_State, rho, q, s, partials=node_partials
    )
    mag = (mag + magc + parab) / (jnp.pi * rho**2)
    add_mag_no_diff_num = (jnp.abs(mag - maglast) < 1 / 2 * epsilon).sum()

    # Small magnification changes can mask large gradient errors near a caustic.
    # Keep the count for diagnostics only.
    mag_no_diff = jnp.where(add_mag_no_diff_num > 0, mag_State_last.mag_no_diff + 1, 0)

    error_hist += buried_error
    mag_State = Error_State(
        mag,
        mag_no_diff,
        add_outloop + mag_State_last.outloop,
        error_hist,
        epsilon,
        epsilon_rel,
    )
    return mag_State, crossing_e4_peak
