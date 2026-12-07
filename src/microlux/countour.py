from functools import partial
from itertools import accumulate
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
    add_points,
    find_create_points,
    get_buried_error,
    get_poly_coff,
    get_real_roots,
    get_sorted_roots,
)
from .utils import (
    Error_State,
    Iterative_State,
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
    selected = jnp.where(valid.reshape(-1), size=max_total_num, fill_value=-1)[0]
    safe_selected = jnp.where(selected >= 0, selected, 0)

    add_theta = candidate_theta.reshape(-1)[safe_selected]
    add_theta = jnp.where(selected >= 0, add_theta, jnp.nan)[:, None]

    candidate_idx = jnp.broadcast_to(idx[:, None], candidate_theta.shape)
    add_idx = candidate_idx.reshape(-1)[safe_selected]
    add_idx = jnp.where(selected >= 0, add_idx, -1)
    return add_theta, add_idx


def _magnification_on_mesh(geometry, roots_state, capacity):
    """Evaluate the differentiable contour area on the selected sampling mesh."""
    x, y, rho, s, q = geometry
    roots = roots_state.roots[:capacity]
    mask = ~jnp.isnan(roots)
    # Use finite placeholders before differentiating through the padded contour.
    roots = jnp.where(mask, roots, 100.0)
    parity = jnp.where(mask, roots_state.parity[:capacity], 0.0)
    theta = jnp.where(mask, roots_state.theta[:capacity], 0.0)
    zeta_l = get_zeta_l(rho, x + 1j * y, theta)
    roots = refine_gradient(zeta_l, q, s, roots)

    mask_diff = mask[1:] & mask[:-1]
    mesh = roots_state._replace(
        theta=theta,
        roots=roots,
        parity=parity,
        ghost_roots_distant=roots_state.ghost_roots_distant[:capacity],
        sort_flag=roots_state.sort_flag[:capacity],
    )
    mag_ndarray = (
        (roots.imag[0:-1] + roots.imag[1:])
        * (roots.real[0:-1] - roots.real[1:])
        * parity[0:-1]
    )
    mag = 1 / 2 * jnp.sum(jnp.where(mask_diff, mag_ndarray, 0.0).sum(axis=1))

    # Recompute partials here: the adaptive cache may have stopped gradients,
    # whereas this replay must retain the physical parameters' dependence.
    _, magc, parab = error_sum(mesh, rho, q, s, mask)
    return ((mag + magc + parab) / (jnp.pi * rho**2))[0]


@partial(jax.custom_jvp, nondiff_argnums=(4,))
def _final_magnification(geometry, roots_state, mag, active_capacity, capacities):
    """Reuse the adaptive integral's value and differentiate on its final mesh."""
    return mag


@_final_magnification.defjvp
def _final_magnification_jvp(capacities, primals, tangents):
    geometry, roots_state, _, active_capacity = primals
    # Later layers only padded this mesh. Replay the area at its original capacity.
    layer = jnp.sum(active_capacity > jnp.asarray(capacities[:-1]))
    # Only the five local partials need to be saved for the reverse pass over epochs.
    grad_on_mesh = jax.grad(_magnification_on_mesh)
    partials = lax.switch(
        layer,
        [partial(grad_on_mesh, capacity=n) for n in capacities],
        geometry,
        roots_state,
    )
    # Calling the primal keeps its derivative when differentiating this rule again.
    return _final_magnification(*primals, capacities), jnp.vdot(partials, tangents[0])


@partial(jax.jit, static_argnames=["default_strategy", "analytic"])
def contour_integral(
    trajectory_l, tol, retol, rho, s, q, default_strategy=(60, 80, 150), analytic=True
) -> Tuple[jnp.ndarray, Tuple]:
    """
    Perform adaptive contour integration with pre-define shaped array.
    This function is used to reduce the memory usage and improve the performance of the contour integration. The reason is that the optimal fixed array length
    is hard to determine before the code runs which the basic requirement for JIT compilation. If the array length is too small, the adaptive contour integration will stop
    early and the error will be larger than the tolerance. If the array length is too large, it will cause the waste of memory and time. This waste is linear with the array length.
    So we use this pre-define shaped array to solve this problem.

    Args:
        trajectory_l: Source position in the low-mass lens coordinate system.
            For `0 < q <= 1`, convert center-of-mass coordinates with `to_lowmass`.
        q (float): Mass ratio in the low-mass frame, with `0 < q <= 1`. This
            low-level function does not exchange mass labels. Prefer
            [`microlux.extended_light_curve`][] for arbitrary positive input ratios.
            An existing internal position with `q > 1` transforms as
            `(trajectory_l, q) -> (s - trajectory_l, 1/q)`.
        default_strategy: The default strategy for the contour integration. The array length will be added gradually according to this strategy.
            For example, if the default_strategy is (60, 80, 150), the array length in each layer will be 60, 140, 290, respectively.
        analytic: Use implicit root derivatives on the final sampling mesh to support
            forward- and reverse-mode differentiation. Defaults to True.
            If False, differentiate through the adaptive iterations in forward mode.

    For other parameters: please see at [`microlux.binary_mag`][]

    Returns:
        result: A tuple `(magnification, info)`, where
            `info = (trajectory_l, rho, s, q, roots_state, error_state)`.

    If the contour capacity is exhausted, `error_state.exceed_flag` is True and the requested
    tolerance may be unmet. Increase `default_strategy` and recompute to allow further refinement.
    """

    # JIT compile operation needs shape of the array to be determined.
    # But for optimial sampling, It is hard to know the array length before the code runs so we need to assign large enough array length
    # which will cause the waste of memory and time.
    # To solve this problem, here we use heriachical array length adding method to add array length gradually,
    # the problem is we should fine tuen the array length added in different layers to get the optimal performance which depends on the tolerance and parameter.
    # current is 60 + 80 + 150 = 290
    def secondary_contour(carry):
        """
        Perform secondary contour integration with a longer array length.

        Args:
            carry: The carry variable.

        Returns:
            The result of the secondary contour integration.
        """
        result, resultlast, add_length, Max_array_length = carry

        resultnew, resultlast = lax.while_loop(
            cond_fun, while_body_fun, (resultlast, resultlast)
        )

        Max_array_length += add_length
        return resultnew, resultlast, Max_array_length

    init_args = (rho, s, q, trajectory_l, tol, retol)
    if analytic:
        init_args = lax.stop_gradient(init_args)
    carry = contour_init(
        *init_args, inite=default_strategy[0] - 3, n_ite=default_strategy[0]
    )
    result, resultlast = lax.while_loop(cond_fun, while_body_fun, (carry, carry))

    Max_array_length = default_strategy[0]
    for i in range(len(default_strategy) - 1):
        add_length = default_strategy[i + 1]

        resultlast = _expand_contour_state(resultlast, add_length)
        result = _expand_contour_state(result, add_length)

        result, resultlast, Max_array_length = lax.cond(
            (result.roots.sample_num < Max_array_length - 2),
            lambda x: (x[0], x[1], x[-1]),
            secondary_contour,
            (result, resultlast, add_length, Max_array_length),
        )

    condition = result.roots.sample_num < Max_array_length - 2

    def update_result_fun(carry):
        # update the exceed flag to True in the mag_State
        result_last = carry[1]
        mag_State = result_last.error
        jax.debug.callback(
            warn_length_not_enough, carry[0].roots.sample_num, Max_array_length
        )
        mag_State_new = mag_State._replace(exceed_flag=True)
        return result_last._replace(error=mag_State_new)

    result = lax.cond(
        condition, lambda x: x[0], update_result_fun, (result, resultlast)
    )
    roots_state, mag_state = result.roots, result.error
    if analytic:
        geometry = jnp.stack(
            jnp.broadcast_arrays(
                jnp.real(trajectory_l), jnp.imag(trajectory_l), rho, s, q
            )
        ).astype(mag_state.mag.dtype)
        mag = _final_magnification(
            geometry,
            roots_state,
            mag_state.mag[0],
            Max_array_length,
            tuple(accumulate(default_strategy)),
        )
        mag_state = mag_state._replace(mag=mag[None])
    # Keep the public information tuple independent of the private cache.
    info = (trajectory_l, rho, s, q, roots_state, mag_state)
    return mag_state.mag[0], info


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
    sample_n = inite
    theta = jnp.where(
        jnp.arange(n_ite) < inite,
        jnp.resize(jnp.linspace(0, 2 * jnp.pi, inite), n_ite),
        jnp.nan,
    )[:, None]
    error_hist = jnp.ones(n_ite)
    zeta_l = get_zeta_l(rho, trajectory_l, theta)
    coff = get_poly_coff(zeta_l, s, q / (1 + q))
    roots, parity, ghost_roots_dis, outloop, coff, zeta_l, theta, _ = get_real_roots(
        coff, zeta_l, theta, s, m1, m2, jnp.arange(n_ite)
    )

    buried_error = get_buried_error(ghost_roots_dis, sample_n) / jnp.pi / rho**2

    sort_flag = jnp.where(jnp.arange(n_ite) < inite, False, True)[
        :, None
    ]  # 是否需要排序
    sort_flag = sort_flag.at[0].set(True)  ### no need to sort first idx

    indices_update, sort_flag = get_sorted_roots(roots, parity, sort_flag, n_ite)
    roots = roots[jnp.arange(n_ite)[:, None], indices_update]
    parity = parity[jnp.arange(n_ite)[:, None], indices_update]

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
    error_hist, magc, parab = error_sum(roots_State, rho, q, s, partials=node_partials)
    mag = (mag + magc + parab) / (jnp.pi * rho**2)
    error_hist += buried_error
    mag_State = Error_State(
        mag, mag_no_diff_num, outloop, error_hist, epsilon, epsilon_rel
    )

    return _ContourState(trajectory_l, rho, s, q, roots_State, mag_State, node_partials)


def cond_fun(carry):
    carry, carrylast = carry
    ## function to judge whether to continue the loop use relative error
    roots_State, mag_State = carry.roots, carry.error
    theta = roots_State.theta
    sample_n = roots_State.sample_num
    error_hist = mag_State.error_hist
    epsilon = mag_State.epsilon
    epsilon_rel = mag_State.epsilon_rel
    mag = mag_State.mag
    mag_no_diff_num = mag_State.mag_no_diff
    outloop = mag_State.outloop
    K = 2
    Max_array_length = jnp.shape(theta)[0]
    mini_interval = jnp.nanmin(jnp.abs(jnp.diff(theta, axis=0)))
    abs_mag_cond = jnp.nansum(error_hist) > epsilon

    # abs_mag_cond2=(error_hist>epsilon/jnp.sqrt(sample_n/2)).any()
    rel_mag_cond = (
        (error_hist / jnp.abs(mag)) > (epsilon_rel / jnp.sqrt(sample_n / K))
    ).any()  # this factor 1/2 is a tunable parameter to adjust the stopping condition, the larger the value, the more strict the stopping condition

    # rel_mag_cond=(jnp.nansum(error_hist)>epsilon_rel*mag)[0]
    # relmag_diff_cond=(jnp.abs((mag-maglast)/maglast)>1/2*epsilon_rel)[0]
    # mag_diff_cond=(jnp.abs(mag-maglast)>1/2*epsilon)[0]

    ## switch the different stopping condition: absolute error or relative error
    ## to modify the stopping condition, you will also need to modify the add points method in the while_body_fun
    # outloop is the number of loop whose add points have ambiguous parity or roots, in this situation we will delete this points and add outloop by 1,
    # if outloop is larger than the threshold we stop the while loop

    loop = (
        rel_mag_cond
        & (mini_interval > 1e-14)
        & (outloop <= 2)
        & abs_mag_cond
        & (mag_no_diff_num < 4)
        & (sample_n < Max_array_length - 2)
    )
    # jax.debug.print('{}',mag)
    # jax.debug.print('sample n {}',sample_n)
    # jax.debug.print('error sum {}',jnp.nansum(error_hist))
    # jax.debug.print('abs mag cond {}',abs_mag_cond)
    # jax.debug.print('rel mag cond {}',rel_mag_cond)
    # jax.debug.print('mini interval {}',mini_interval)
    # jax.debug.print('outloop {}',outloop)
    # jax.debug.print('mag no diff num {}',mag_no_diff_num)
    # jax.debug.print('Max array length {}',Max_array_length)
    # jax.debug.print('loop continue? {}',loop)
    # jax.debug.print('---------------------------------')
    # jax.debug.breakpoint()
    # loop= ((rel_mag_cond ) & (mini_interval>1e-14)& (~outloop)& abs_mag_cond  & (sample_n<Max_array_length-5)[0])
    # loop= (abs_mag_cond2&(mini_interval>1e-14)& (~outloop)& abs_mag_cond & (mag_diff_cond|(sample_n<Max_array_length/2)[0]) & (sample_n<Max_array_length-5)[0])
    return loop


def while_body_fun(carry):
    carry, carrylast = carry
    carrylast = carry
    ## function to add points, calculate the error and mag
    trajectory_l, rho, s, q = carry.trajectory_l, carry.rho, carry.s, carry.q
    roots_State, mag_State = carry.roots, carry.error
    theta = roots_State.theta
    epsilon_rel = mag_State.epsilon_rel
    error_hist = mag_State.error_hist
    mag = mag_State.mag
    sample_n = roots_State.sample_num

    Max_add = 4
    Max_array_length = jnp.shape(theta)[0]
    Max_index_length = Max_array_length // 5
    Max_total_num = Max_array_length // 2
    K = 2
    # 一次多个区间加点:

    ### absolute error adding mode

    # idx=jnp.where(error_hist>epsilon_rel/jnp.sqrt(sample_n),size=int(Max_array_length/5),fill_value=0)[0]
    # add_number=jnp.ceil((error_hist[idx]/epsilon_rel*jnp.sqrt(sample_n))**0.2).astype(int)#至少要插入一个点，不包括相同的第一个

    # relative error adding mode
    # error_hist_sorted = jnp.sort(error_hist,axis=0)[::-1]
    # sort_idx = jnp.argsort(error_hist,axis=0)[::-1]

    # idx=jnp.where(error_hist_sorted/jnp.abs(mag)>epsilon_rel/jnp.sqrt(sample_n),size=int(Max_array_length),fill_value=-1)[0]
    # #print('idx', idx_2)

    # idx = sort_idx[idx].reshape(-1)
    # idx = jnp.sort(idx)
    # zerot_counts = jnp.sum(idx==0)
    # idx = jnp.roll(idx,-zerot_counts)

    idx = jnp.where(
        (error_hist / jnp.abs(mag)) > (epsilon_rel / jnp.sqrt(sample_n / K)),
        size=Max_index_length,
        fill_value=-1,
    )[0]

    add_number = jnp.ceil(
        (error_hist[idx] / jnp.abs(mag) / epsilon_rel * jnp.sqrt(sample_n / K)) ** 0.2
    ).astype(int)  # 至少要插入一个点，不包括相同的第一个

    add_number = jnp.where((idx == -1)[:, None], 0, add_number)
    add_number = jnp.where(add_number > Max_add, Max_add, add_number)
    add_number = jax.lax.cond(
        add_number.sum() > Max_total_num,
        lambda x: (x * (Max_total_num / x.sum())).astype(int),
        lambda x: x,
        add_number,
    )
    # jax.debug.print('add_number {}/{}  idx length {}/{}  sample_n: {}',add_number.sum(),Max_total_num,(idx!=0).sum(),Max_index_length,sample_n[0])

    def update_carry(carrylast):
        add_theta, idx_all = build_add_theta(
            theta,
            idx,
            add_number,
            max_add=Max_add,
            max_total_num=Max_total_num,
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
        buried_error = buried_error / jnp.pi / rho**2
        mag_State_new = update_mag(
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
            roots=roots_State_new, error=mag_State_new, node_partials=node_partials
        )

    def no_update_carry(carrylast):
        # Only record the capacity request. Roots and partials remain paired;
        # the caller resumes or returns the saved state if this layer is full.
        roots_State_new = carrylast.roots._replace(
            sample_num=(sample_n + add_number.sum())
        )
        return carrylast._replace(roots=roots_State_new)

    carry = lax.cond(
        (sample_n + add_number.sum()) < (Max_array_length - 2),
        update_carry,
        no_update_carry,
        carrylast,
    )
    return (carry, carrylast)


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
    error_hist, magc, parab = error_sum(roots_State, rho, q, s, partials=node_partials)
    mag = (mag + magc + parab) / (jnp.pi * rho**2)
    add_mag_no_diff_num = (jnp.abs(mag - maglast) < 1 / 2 * epsilon).sum()

    # if the consecutive mag is not changed, we add the mag_no_diff by 1, otherwise we reset the mag_no_diff,
    # if the mag_no_diff is larger than 3, we stop the loop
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
    return mag_State
