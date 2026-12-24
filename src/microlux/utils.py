import warnings
from typing import NamedTuple, Union

import jax
import jax.numpy as jnp
from jax import lax


MAX_CAUSTIC_INTERSECT_NUM = 15


class Iterative_State(NamedTuple):
    """
    A NamedTuple representing the state of an iterative process in the microlux module.

    Attributes:
        sample_num (int): The number of samples.
        theta (jax.Array): The sampling angles.
        roots (jax.Array): The roots array.
        parity (jax.Array): The parity array.
        ghost_roots_distant (jax.Array): The ghost roots distant array, used to detect the buried images (hidden cusps)
        sort_flag (Union[bool, jax.Array]): A boolean flag indicating whether the roots are sorted and matched.
        Is_create (jax.Array): The Is_create array. A boolean flag indicating whether the image is created or destroyed.
    """

    sample_num: int
    theta: jax.Array
    roots: jax.Array
    parity: jax.Array
    ghost_roots_distant: jax.Array
    sort_flag: Union[bool, jax.Array]
    Is_create: jax.Array = jnp.zeros((4, MAX_CAUSTIC_INTERSECT_NUM), dtype=int)


class LimbDarkeningInfo(NamedTuple):
    """Radial quadrature diagnostics for adaptive linear limb darkening.

    Point-source epochs have zero evaluations, zero error and target, and
    `converged=True`. A static zero coefficient takes the uniform-source path
    and has no radial diagnostics. A fitted coefficient traced through zero
    retains the radial mesh for differentiation.

    Attributes:
        n_evaluations (int): Number of uniform disks, including the outer disk.
        error (float): Radial stopping score in magnification units. The score
            uses at least `0.4` for the absolute Gamma weight, even at zero.
        target (float): Relative tolerance times the absolute full-disk
            magnification, or the absolute tolerance when `retol=0`.
        converged (bool): Whether the radial estimate reached its target.
        contour_exceeded (bool): Whether any disk ran out of contour capacity.
    """

    n_evaluations: int
    error: float
    target: float
    converged: bool
    contour_exceeded: bool


class Error_State(NamedTuple):
    """
    Error diagnostics for the contour and optional radial integral.

    The eighth field, `limb_darkening`, defaults to `None` for compatibility
    with seven-argument construction. Use named attributes when reading this
    tuple. Seven-value unpacking no longer works. Fixed annuli and uniform
    sources return `None` for this field. For adaptive disks, check both
    `limb_darkening.converged` and `limb_darkening.contour_exceeded` when
    `exceed_flag` is set.

    Attributes:
        mag (jax.Array): Current magnification values.
        mag_no_diff (int): Consecutive refinement steps with absolute magnification
            changes below `epsilon / 2`. This count is diagnostic only.
        outloop (int): A integer flag indicating whether the iteration should be terminated.
        error_hist (jax.Array): The current error estimated in each sampling interval.
        epsilon (float): The absolute tolerance value.
        epsilon_rel (float): The relative tolerance value.
        exceed_flag (bool): Whether any contour or the radial integral ran out of capacity.
        limb_darkening (LimbDarkeningInfo | None): Radial diagnostics for adaptive
            linear limb darkening. Point-source epochs use zero evaluations.
    """

    mag: jax.Array
    mag_no_diff: int
    outloop: int
    error_hist: jax.Array
    epsilon: float
    epsilon_rel: float
    exceed_flag: bool = False
    limb_darkening: LimbDarkeningInfo | None = None


class MagnificationInfo(NamedTuple):
    """Diagnostics returned alongside magnification.

    `contour_integral` returns diagnostics for one epoch. `binary_mag` and
    `extended_light_curve` stack all scalar and array values, including nested
    state values, along a leading epoch axis. For a light curve with `N` epochs,
    `info.roots_state.sample_num` and `info.error_state.exceed_flag` have shape
    `(N,)`.
    Use the separately returned magnification for the light curve:
    `error_state.mag` contains a placeholder for point-source epochs and the
    outermost uniform-source result for limb-darkened epochs.

    Attributes:
        trajectory_l (jax.Array): Complex source position in the internal
            low-mass lens frame. For input `q > 1`, this is the exchanged frame
            described in [`microlux.extended_light_curve`][].
        rho (jax.Array): Source radius in Einstein-radius units.
        s (jax.Array): Binary lens separation in Einstein-radius units.
        q (jax.Array): Internal mass ratio. `binary_mag` and
            `extended_light_curve` map input ratios greater than one to `1/q`;
            `contour_integral` requires `0 < q <= 1` and returns the supplied ratio.
        roots_state (Iterative_State): Contour mesh and image roots in the
            internal low-mass frame. Point-source epochs contain placeholders
            with `sample_num == 0`. Limb-darkened epochs retain the outermost
            radius's mesh.
        error_state (Error_State): Contour integration diagnostics. With limb
            darkening, these describe the outermost radius except
            `exceed_flag`, which is true if any disk or the radial integral
            exceeds capacity, and `limb_darkening`, which reports adaptive
            radial quadrature diagnostics. Fixed annuli have no radial estimate.
    """

    trajectory_l: jax.Array
    rho: jax.Array
    s: jax.Array
    q: jax.Array
    roots_state: Iterative_State
    error_state: Error_State


def get_default_state(total_length: int) -> tuple[Iterative_State, Error_State]:
    """
    used to get the default state of Iterative_State and Error_State. This acts as the placeholder for point source approximation when user wants to return the state in light curve.
    """

    pad_value = [jnp.nan, 0.0, jnp.nan + 1j * jnp.nan, jnp.nan, jnp.nan, 0.0, True]
    shape = [1, 1, 5, 5, 1, 1, 1]
    init_fun = lambda x, y: jnp.full((total_length, y), x)
    theta, error_hist, roots, parity, ghost_roots_dis, buried_error, sort_flag = (
        jax.tree.map(init_fun, pad_value, shape)
    )
    sample_n = 0
    roots_state = Iterative_State(
        sample_n, theta, roots, parity, ghost_roots_dis, sort_flag
    )
    error_state = Error_State(jnp.array([0.0]), 0, 0, error_hist, 1e-3, 1e-3)

    return roots_state, error_state


def insert_body(carry, k):
    array, add_array, idx, add_number = carry
    ite = jnp.arange(array.shape[0])
    mask = ite < idx[k]
    array = jnp.where(mask[:, None], array, jnp.roll(array, add_number[k], axis=0))
    mask2 = (ite >= idx[k]) & (ite < idx[k] + add_number[k])
    add_array = jnp.roll(add_array, idx[k], axis=0)
    array = jnp.where(mask2[:, None], add_array, array)
    add_array = jnp.roll(add_array, -1 * add_number[k] - idx[k], axis=0)
    idx += add_number[k]
    return (array, add_array, idx, add_number), k


def custom_insert(array, idx, add_array):
    """
    custom defined insert function to insert the elements in the array without changing the shape of the array
    """
    final_array = jnp.insert(array, idx, add_array, axis=0)
    final_array = final_array[: array.shape[0]]
    return final_array


def get_insert_source_indices(array_length, add_idx):
    """Build source indices for inserting a packed array in one gather."""
    add_idx = jnp.asarray(add_idx)
    valid = add_idx >= 0
    safe_idx = jnp.where(valid, add_idx, 0)
    insert_count = jnp.zeros(array_length, dtype=add_idx.dtype)
    insert_count = insert_count.at[safe_idx].add(valid.astype(add_idx.dtype))

    old_position = jnp.arange(array_length) + jnp.cumsum(insert_count)
    add_rank = jnp.cumsum(valid.astype(add_idx.dtype)) - 1
    add_position = jnp.where(valid, add_idx + add_rank, array_length)

    padding_index = array_length + add_idx.shape[0]
    source_indices = jnp.full(array_length, padding_index, dtype=add_idx.dtype)
    source_indices = source_indices.at[old_position].set(
        jnp.arange(array_length), mode="drop"
    )
    source_indices = source_indices.at[add_position].set(
        array_length + jnp.arange(add_idx.shape[0]), mode="drop"
    )
    return source_indices


def apply_insert(array, add_array, source_indices):
    """Apply precomputed insertion indices to one padded array."""
    combined = jnp.concatenate([array, add_array, array[-1:]], axis=0)
    return combined[source_indices]


def delete_body(carry, k):
    array, ite2, delidx = carry
    mask = ite2 < delidx[k]
    array = jnp.where(mask[:, None], array, jnp.roll(array, -1, axis=0))
    delidx -= (~mask).any()
    return (array, ite2, delidx), k


def custom_delete(array, delidx):
    """
    custom defined delete function to delete the elements in the array without changing the shape of the array
    """
    fill_value = array[-1]
    ite = jnp.arange(array.shape[0])
    carry, _ = lax.scan(delete_body, (array, ite, delidx), jnp.arange(delidx.shape[0]))
    array, _, _ = carry
    array = jnp.where(
        (ite < ite.size - (delidx < array.shape[0]).sum())[:, None], array, fill_value
    )
    return array


def get_delete_source_indices(array_length, delidx):
    """Build source indices for deleting packed rows in one gather."""
    delidx = jnp.asarray(delidx)
    valid = (delidx >= 0) & (delidx < array_length)
    safe_idx = jnp.where(valid, delidx, 0)
    delete_count = jnp.zeros(array_length, dtype=delidx.dtype)
    delete_count = delete_count.at[safe_idx].add(valid.astype(delidx.dtype))
    return jnp.where(delete_count == 0, size=array_length, fill_value=array_length)[0]


def compact_delete(array, source_indices):
    """Apply precomputed deletion indices to one padded array."""
    padded = jnp.concatenate([array, array[-1:]], axis=0)
    return padded[source_indices]


def stop_grad_wrapper(func):
    def wrapper(*args, **kwargs):
        # args = jax.lax.stop_gradient(args)
        # kwargs = jax.lax.stop_gradient(kwargs)
        return jax.lax.stop_gradient(func(*args, **kwargs))

    return wrapper


def warn_length_not_enough(required_length, Max_length):
    # A batched cond can run this callback on lanes that still have space.
    if required_length < Max_length - 2:
        return
    warnings.warn(
        "No enough space to insert new samplings, which may cause the error larger than the tolerance. Current length vs max length: {} vs {}. Consider incresing default_strategy parameters.".format(
            required_length, Max_length - 2
        )
    )
