from functools import partial
from typing import Tuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax

from .basic_function import (
    point_image_weights,
    Quadrupole_test,
    refine_gradient,
    to_lowmass,
    verify,
)
from .countour import _contour_integral, contour_integral
from .limb_darkening import AbstractLimbDarkening, LinearLimbDarkening
from .polynomial_solver import get_point_roots
from .solution import get_poly_coff
from .trajectory import TrajectoryModel, TrajectoryParameters
from .utils import (
    get_default_state,
    MagnificationInfo,
)


jax.config.update("jax_enable_x64", True)


def point_light_curve(trajectory, s, q, rho, tol, return_num: bool = False):
    """
    Calculate the point source light curve.

    !!! note
        The trajectory parameter should be in the center-of-mass coordinate system
        (consistent with MulensModel). The function internally transforms to
        low-mass coordinates for the calculation.

    Args:
        trajectory: The trajectory of the lensing event in center-of-mass coordinates.
        s: Binary lens separation, scalar or shape `(N,)` matching trajectory.
        q (float): Positive secondary-to-primary mass ratio. Values greater than
            one are supported by exchanging mass labels internally; see
            [`microlux.extended_light_curve`][] for the coordinate convention.
        rho: The source radius in units of the Einstein radius.
        tol: The absolute tolerance for the point-source validity checks.
        return_num: Whether to return the number of physical images. Defaults to False.

    Returns:
        magnification: The magnification array.
        cond: A boolean array. `True` means the point-source approximation passes the validity checks.
        image_count: The number of physical images at each epoch, included only when `return_num=True`.

    A tuple `(magnification, cond)`, or `(magnification, cond, image_count)` if `return_num=True`.
    """
    s, q, zeta_l, z_l, mask = _point_images(trajectory, s, q)
    cond, mag = Quadrupole_test(rho, s, q, zeta_l, z_l, mask, tol)
    if return_num:
        return mag, cond, mask.sum(axis=1)
    return mag, cond


def _point_images(trajectory, s, q):
    """Solve in the low-mass frame and identify the physical image roots."""
    # Exchange mass labels via a pi rotation of the complete COM trajectory.
    swap = q > 1.0
    trajectory = jnp.where(swap, -trajectory, trajectory)
    q = jnp.where(swap, 1.0 / q, q)

    # Transform from center-of-mass to low-mass coordinate system
    trajectory_l = to_lowmass(s, q, trajectory)

    m1 = 1 / (1 + q)
    m2 = q / (1 + q)
    zeta_l = trajectory_l[:, None]
    # The image axis needs a singleton dimension for per-epoch separation.
    s = jnp.broadcast_to(jnp.asarray(s), trajectory.shape)[:, None]
    coff = get_poly_coff(zeta_l, s, m2)
    z_l = get_point_roots(coff)
    error = verify(zeta_l, z_l, s, m1, m2)

    iterator = jnp.arange(
        zeta_l.shape[0]
    )  # criterion to select the roots, same as the VBBL
    dlmin = 1.0e-4
    sort_idx = jnp.argsort(error, axis=1)
    third_error = error[iterator, sort_idx[:, 2]]
    forth_error = error[iterator, sort_idx[:, 3]]
    three_roots_cond = (forth_error * dlmin) > (
        third_error + 1e-12
    )  # three roots criterion
    # bad_roots_cond = (~three_roots_cond) & ((forth_error*dlmax) > (third_error+1e-12)) # bad roots criterion
    mask = jnp.ones_like(z_l, dtype=bool)
    full_value = jnp.where(three_roots_cond, False, True)
    mask = mask.at[iterator[:, None], sort_idx[:, 3:]].set(full_value[:, None])

    return s, q, zeta_l, z_l, mask


@jax.jit
def point_astrometry(trajectory, s, q):
    """Compute point-source magnification and unresolved image centroid shift.

    Args:
        trajectory (jax.Array): Complex source positions of shape `(N,)` in the
            instantaneous binary-axis frame, relative to the lens center of mass.
        s (float | jax.Array): Projected binary separation in Einstein radii,
            scalar or shape `(N,)`.
        q (float): Positive secondary-to-primary mass ratio, including `q > 1`.

    Returns:
        magnification (jax.Array): Total unsigned magnification, shape `(N,)`.
        shift (jax.Array): Flux-weighted image centroid minus the unlensed
            source position, in Einstein radii. The complex array has the
            same shape and orientation as `trajectory`.

    Notes:
        The shift excludes light from the lenses and unrelated blends.
        For sky offsets, multiply by the angular Einstein radius and the
        rotation from [`TrajectoryModel.astrometric_geometry`][microlux.trajectory.TrajectoryModel.astrometric_geometry].

        Point-source magnification diverges at caustics, where derivatives
        can be singular. The root solver can miss images for consecutive
        positions exactly on the binary axis or fail at a lens position.
    """
    s, q_l, zeta_l, z_l, mask = _point_images(trajectory, s, q)
    mag, moment = _point_flux_moment(s, q_l, zeta_l, z_l, mask)
    shift = jnp.where(q > 1.0, 1.0, -1.0) * jnp.conj(moment / mag)
    return mag, shift


def _point_flux_moment(s, q, source, roots, mask):
    # Differentiate only the accepted images. An unused point approximation
    # can be singular at the center of a perfectly regular extended source.
    roots = jnp.where(mask, lax.stop_gradient(roots), 2j)
    roots = refine_gradient(source, q, s, roots)
    weights = point_image_weights(s, q, roots, mask)
    return weights.sum(axis=1), jnp.sum(weights * (roots - source), axis=1)


@partial(
    jax.jit,
    static_argnames=[
        "default_strategy",
        "return_info",
        "limb_darkening_coeff",
    ],
)
def binary_mag(
    t_0,
    u_0,
    t_E,
    rho,
    q,
    s,
    alpha_deg,
    times: jnp.ndarray,
    tol=1e-2,
    retol=0.001,
    default_strategy: Tuple[int] = (30, 30, 60, 120, 240),
    *,
    return_info: bool = False,
    limb_darkening_coeff: float | None = None,
):
    # write the docstring with same format as the point_light_curve
    """
    Compute the light curve of a binary lens system with finite source effects.
    This function will dynamically choose full contour integration or point source approximation based on the point-source validity checks.

    Magnification supports forward- and reverse-mode autodiff. Its value and
    gradient accuracy depend on the integration tolerances and contour capacity.
    See [`microlux.contour_integral`][] for finite-source derivative behavior.

    !!! note
        The coordinate system is consistent with the MulensModel(Center of mass).

    !!! warning
        Currently, to deal with limb-darkening effect, we only use 10 annuli which are uniformly distributed in terms of the area,
        which is **not** in an adaptive scheme. So the tolerance of the limb darkening effect is not guaranteed.

    Args:
        t_0: The time of closest approach to the center of mass.
        u_0: The impact parameter of the source trajectory.
        t_E: The Einstein crossing time.
        rho: The source radius normalized to the Einstein radius.
        q (float): Positive secondary-to-primary mass ratio, including values
            greater than one. Mass labels are exchanged internally as described
            in [`microlux.extended_light_curve`][].
        s: The projected separation of the binary lens system normalized to the Einstein radius.
        alpha_deg: The angle between the source trajectory and the binary axis in degrees.
        times: The times at which to compute the model.
        tol: The tolerance for the adaptive contour integration. Defaults to 1e-2.
        retol: The relative tolerance for the adaptive contour integration. Defaults to 0.001.
        default_strategy: The default strategy for the contour integration. Defaults to (30, 30, 60, 120, 240). more details can be found in the [`microlux.contour_integral`][].
        return_info (bool): Whether to return diagnostics alongside magnification.
            Defaults to False. When True, returns `(magnification, info)`, where
            `info` is a [`MagnificationInfo`][microlux.MagnificationInfo].
        limb_darkening_coeff: The limb darkening coefficient for the source star. Defaults to None for a uniformly bright source. Currently only supports linear limb darkening.

    Returns:
        magnification: The magnification of the source at the given times.
        info (MagnificationInfo): Diagnostics returned when `return_info=True`,
            with a leading epoch axis on all leaf values. See
            [`microlux.MagnificationInfo`][] for fields and diagnostic semantics.
    """
    # Here the parameterization is consistent with Mulensmodel and VBBinaryLensing
    ### initialize parameters
    alpha_rad = alpha_deg * 2 * jnp.pi / 360
    traj_model = TrajectoryModel(times=times, delta_s=None)
    traj_params = TrajectoryParameters(
        t0=t_0,
        u0=u_0,
        tE=t_E,
        rho=rho,
        alpha_rad=alpha_rad,
        s=s,
        q=q,
    )
    trajectory, separation = traj_model.calculate_trajectory(traj_params)

    limb_darkening_instance = (
        LinearLimbDarkening(limb_darkening_coeff)
        if limb_darkening_coeff is not None
        else None
    )
    mag = extended_light_curve(
        trajectory,
        separation,
        q,
        rho,
        tol,
        retol,
        default_strategy=default_strategy,
        return_info=return_info,
        limb_darkening=limb_darkening_instance,
    )
    return mag


@partial(
    jax.jit,
    static_argnames=[
        "default_strategy",
        "return_info",
        "limb_darkening",
        "n_annuli",
    ],
)
def extended_light_curve(
    trajectory,
    s,
    q,
    rho,
    tol=1e-2,
    retol=0.001,
    default_strategy: Tuple[int] = (30, 30, 60, 120, 240),
    *,
    return_info: bool = False,
    limb_darkening: AbstractLimbDarkening | None = None,
    n_annuli: int = 10,
):
    """
    Compute the light curve of a binary lens system with finite source effects.

    Magnification supports forward- and reverse-mode autodiff. See
    [`microlux.contour_integral`][] for finite-source derivative behavior.

    !!! note
        The trajectory parameter should be in the center-of-mass coordinate system
        (consistent with MulensModel). The function internally transforms to
        low-mass coordinates for the calculation.

    Args:
        trajectory (jax.Array): Complex source positions in the center-of-mass,
            instantaneous binary-axis frame, including any parallax displacement.
        s: Binary lens separation, scalar or shape `(N,)` matching trajectory.
        q (float): Positive secondary-to-primary mass ratio. Values greater than
            one are normalized by exchanging mass labels after trajectory construction.
        limb_darkening: An `AbstractLimbDarkening` instance providing `profile` and `cumulative_profile`,
            or None for a uniformly bright source. Defaults to None.
        n_annuli: The number of equal-area annuli for the limb darkening calculation. Defaults to 10.
            Increase this value to check convergence.

    For the definition of the other parameters, please see [`microlux.binary_mag`][].

    Notes:
        The input lens positions are `-s*q/(1+q)` and `s/(1+q)`, with mass fractions
        `1/(1+q)` and `q/(1+q)`, respectively. For `q > 1`, the complete trajectory
        is rotated by pi (`trajectory -> -trajectory`) and `q` becomes `1/q`.
        Separation, source radius, and scalar magnification are unchanged by this
        relabeling. Both point-source checks and contour integration use this frame.

        This transformation also applies to trajectories with parallax or orbital
        motion. It rotates the binary-axis coordinates, not the North/East sky
        basis: `pi_E_N`, `pi_E_E`, observer displacements, and the parallax reference
        epoch stay unchanged. See
        [`TrajectoryModel.calculate_trajectory`][microlux.trajectory.TrajectoryModel.calculate_trajectory]
        for exchanging trajectory parameters, including magnification-center offsets.

    Returns:
        magnification: The magnification of the source at the given trajectory points.
        info (MagnificationInfo): Diagnostics returned when `return_info=True`,
            with a leading epoch axis on all leaf values. See
            [`microlux.MagnificationInfo`][] for fields and diagnostic semantics.
    """

    s = jnp.broadcast_to(jnp.asarray(s), trajectory.shape)

    # Exchange mass labels via a pi rotation of the complete COM trajectory.
    swap = q > 1.0
    trajectory = jnp.where(swap, -trajectory, trajectory)
    q = jnp.where(swap, 1.0 / q, q)

    # Transform from center-of-mass to low-mass coordinate system
    trajectory_l = to_lowmass(s, q, trajectory)

    mag, cond = point_light_curve(trajectory, s, q, rho, tol)

    annuli = _annuli(rho, limb_darkening, n_annuli)

    def mag_contour(geometry):
        return _source_integral(*geometry, q, rho, tol, retol, default_strategy, annuli)

    if annuli is not None:
        mag_contour = jax.jit(mag_contour)

    if return_info:
        default_roots_state, default_error_state = get_default_state(
            np.sum(default_strategy)
        )

        def evaluate_epoch(epoch):
            use_point_source, point_mag, source_position, separation = epoch

            def point_source_result(geometry):
                position, separation = geometry
                info = MagnificationInfo(
                    position,
                    rho,
                    separation,
                    q,
                    default_roots_state,
                    default_error_state,
                )
                return point_mag, info

            return lax.cond(
                use_point_source,
                point_source_result,
                jax.jit(mag_contour),
                (source_position, separation),
            )

        result = lax.map(
            evaluate_epoch,
            (cond, mag, trajectory_l, s),
        )
        return result

    else:
        mag_contour_return_mag = lambda x: mag_contour(x)[0]
        mag_final = lax.map(
            lambda x: lax.cond(
                x[0], lambda _: x[1], jax.jit(mag_contour_return_mag), (x[2], x[3])
            ),
            [cond, mag, trajectory_l, s],
        )

        return mag_final


def _annuli(rho, limb_darkening, n_annuli):
    """Prepare radii and surface brightness once for the whole trajectory."""
    if limb_darkening is None:
        return None
    radius = jnp.sqrt(jnp.arange(1, n_annuli + 1) / n_annuli)
    area = radius**2
    cumulative = limb_darkening.cumulative_profile(radius)
    brightness = jnp.diff(cumulative, prepend=0) / jnp.diff(area, prepend=0)
    return rho * radius, area, brightness


def _source_integral(
    position,
    s,
    q,
    rho,
    tol,
    retol,
    default_strategy,
    annuli,
    *,
    astrometry=False,
):
    """Integrate a disk or combine concentric disks by their surface brightness."""

    def disk(radius):
        if astrometry:
            return _contour_integral(
                position, tol, retol, radius, s, q, default_strategy, astrometry=True
            )
        return contour_integral(position, tol, retol, radius, s, q, default_strategy)

    if annuli is None:
        return disk(rho)

    radii, area, brightness = annuli
    disks, info = lax.map(disk, radii)

    def combine(values):
        return jnp.sum(jnp.diff(values * area, prepend=0) * brightness)

    # Combine fluxes and first moments separately before taking their ratio.
    result = jax.tree.map(combine, disks)
    outer = jax.tree.map(lambda x: x[-1], info)
    outer = outer._replace(
        error_state=outer.error_state._replace(
            exceed_flag=jnp.any(info.error_state.exceed_flag)
        )
    )
    return result, outer


@partial(
    jax.jit,
    static_argnames=("default_strategy", "return_info", "limb_darkening", "n_annuli"),
)
def extended_astrometry(
    trajectory,
    s,
    q,
    rho,
    tol=2e-4,
    retol=2e-4,
    default_strategy=(60, 180, 460, 1300),
    *,
    point_source_tol=1e-4,
    return_info=False,
    limb_darkening=None,
    n_annuli=10,
):
    """Compute magnification and centroid shift for a source of finite radius.

    Args:
        trajectory (jax.Array): Complex source centers of shape `(N,)` in the
            instantaneous binary-axis frame relative to the lens center of mass.
        s (float | jax.Array): Positive projected separation in Einstein radii,
            scalar or shape `(N,)`.
        q (float): Positive secondary-to-primary mass ratio, including `q > 1`.
        rho (float): Positive source radius in Einstein radii.
        tol (float): Absolute magnification tolerance.
        retol (float): Relative magnification tolerance.
        default_strategy (tuple): Successive contour capacity increments.
        point_source_tol (float | None): Target absolute centroid error in
            Einstein radii for the point-source approximation only. Set to
            `None` to integrate every disk. Defaults to `1e-4`.
        return_info (bool): Include per-epoch contour diagnostics.
        limb_darkening (AbstractLimbDarkening | None): Radial brightness model.
            The default is a uniform disk.
        n_annuli (int): Number of equal-area annuli for limb darkening.

    Returns:
        magnification (jax.Array): Total unsigned magnification, shape `(N,)`.
        shift (jax.Array): Complex image centroid minus the unlensed source
            center in Einstein radii, in the input frame, shape `(N,)`.
        info (MagnificationInfo): Only returned with `return_info=True`.
            `info.roots_state.sample_num == 0` identifies point-source epochs.
            Disk diagnostics describe the outer contour. Check
            `info.error_state.exceed_flag` for overflow in any annulus.

    Notes:
        Both outputs use the same approximation at each epoch. The switch
        uses `min(tol, point_source_tol / (50 * rho))`, an empirical threshold
        based on [Bozza et al. (2021), Eq. 31](https://arxiv.org/abs/2011.04780).
        Only the magnification criteria drive contour refinement. None of
        these tolerances bounds the error in the shift or its derivatives.

        Autodiff holds the branch and mesh fixed. Point-source epochs have
        zero derivative with respect to `rho`. To check gradients, set
        `point_source_tol=None`, tighten `tol` and `retol`, and check
        `exceed_flag`. Increase `default_strategy` if capacity is exhausted.
        For limb darkening, also check convergence with `n_annuli`.
        Derivatives may be singular at caustic contact.

        As in [`microlux.point_astrometry`][], the shift excludes lens and
        blend light. Automatic switching solves for images at the source
        center before selecting a branch, so the same root solver limitations
        apply. A contour sample exactly at a lens can also give invalid results.
    """
    swap = q > 1.0
    if limb_darkening is not None:
        # Annular radii are float64. Match the point and disk diagnostics in cond.
        rho = jnp.asarray(rho, dtype=jnp.float64)

    annuli = _annuli(rho, limb_darkening, n_annuli)

    def disk(position, separation):
        (mag, moment), info = _source_integral(
            position,
            separation,
            q_l,
            rho,
            tol,
            retol,
            default_strategy,
            annuli,
            astrometry=True,
        )
        return (mag, moment, info) if return_info else (mag, moment)

    if point_source_tol is None:
        q_l = jnp.where(swap, 1.0 / q, q)
        separations = jnp.broadcast_to(jnp.asarray(s), trajectory.shape)
        positions = to_lowmass(
            separations, q_l, jnp.where(swap, -trajectory, trajectory)
        )
        result = lax.map(lambda row: disk(*row), (positions, separations))
    else:
        sep, q_l, source, roots, mask = _point_images(trajectory, s, q)
        threshold = jnp.minimum(tol, point_source_tol / (50 * rho))
        use_point, _ = Quadrupole_test(rho, sep, q_l, source, roots, mask, threshold)
        mag, moment = _point_flux_moment(
            sep, q_l, source, roots, mask & use_point[:, None]
        )
        if return_info:
            empty = get_default_state(sum(default_strategy))

        def evaluate_epoch(row):
            use, a, m, position, separation = row

            def point():
                if return_info:
                    info = MagnificationInfo(position, rho, separation, q_l, *empty)
                    return a, m, info
                return a, m

            return lax.cond(use, point, lambda: disk(position, separation))

        result = lax.map(
            evaluate_epoch, (use_point, mag, moment, source[:, 0], sep[:, 0])
        )

    mag, moment = result[:2]
    shift = jnp.where(swap, 1.0, -1.0) * jnp.conj(moment / mag)
    return (mag, shift, result[2]) if return_info else (mag, shift)
