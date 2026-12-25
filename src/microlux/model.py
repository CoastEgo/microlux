from functools import partial, wraps
from numbers import Real

import jax
import jax.numpy as jnp
from jax import lax

from .basic_function import (
    point_image_weights,
    Quadrupole_test,
    refine_gradient,
    to_lowmass,
    verify,
)
from .countour import _contour_integral, _validate_contour_capacities, contour_integral
from .limb_darkening import (
    _adaptive_disks,
    _caustic_radii,
    AbstractLimbDarkening,
    LinearLimbDarkening,
)
from .polynomial_solver import get_point_roots
from .solution import get_poly_coff
from .trajectory import TrajectoryModel, TrajectoryParameters
from .utils import (
    get_default_state,
    LimbDarkeningInfo,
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
        "contour_capacities",
        "return_info",
        "limb_darkening_coeff",
        "n_annuli",
        "max_ld_evaluations",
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
    *,
    contour_capacities: tuple[int, ...] = (30, 60, 120, 600),
    return_info: bool = False,
    limb_darkening_coeff: float | None = None,
    n_annuli: int | None = None,
    max_ld_evaluations: int = 32,
):
    """
    Compute the light curve of a binary lens system with finite source effects.
    This function will dynamically choose full contour integration or point source approximation based on the point-source validity checks.

    Magnification supports forward- and reverse-mode autodiff. Its value and
    gradient accuracy depend on the integration tolerances and contour capacity.
    See [`microlux.contour_integral`][] for finite-source derivative behavior.

    !!! note
        The coordinate system is consistent with the MulensModel(Center of mass).

    Linear limb darkening uses adaptive concentric disks by default. See
    [`microlux.extended_light_curve`][] for the radial stopping criterion,
    accuracy limits and fixed-annulus option.

    Args:
        t_0 (float): The time of closest approach to the center of mass.
        u_0 (float): The impact parameter of the source trajectory.
        t_E (float): The Einstein crossing time.
        rho (float): The source radius normalized to the Einstein radius.
        q (float): Positive secondary-to-primary mass ratio, including values
            greater than one. Mass labels are exchanged internally as described
            in [`microlux.extended_light_curve`][].
        s (float): Projected binary separation in Einstein radii.
        alpha_deg (float): Angle between the trajectory and binary axis in degrees.
        times (jax.Array): The times at which to compute the model.
        tol (float): Absolute tolerance for point-source checks and contour
            integration. Defaults to `1e-2`.
        retol (float): Relative tolerance for contour and radial integration.
            Defaults to `1e-3`.
        contour_capacities (tuple): Strictly increasing integer buffer sizes.
            The first size must be at least 7. The default starts with 30
            slots and refines at 60, 120 and 600.
            Each additional stage compiles a separate loop. If
            `info.error_state.exceed_flag` is set, increase the capacity
            and recompute before using gradients.
            See [`microlux.contour_integral`][].
        return_info (bool): Whether to return diagnostics alongside magnification.
            Defaults to False. When True, returns `(magnification, info)`, where
            `info` is a [`MagnificationInfo`][microlux.MagnificationInfo].
        limb_darkening_coeff (float | None): Static linear intensity coefficient
            `a` as defined by [`microlux.LinearLimbDarkening`][]. The default
            `None` and a static zero give a uniformly bright source. To fit
            `a`, construct the profile inside the differentiated function and
            call [`microlux.extended_light_curve`][].
        n_annuli (int | None): Set a positive integer to use fixed equal-area
            annuli. Pass `10` to reproduce the previous default.
        max_ld_evaluations (int): Maximum number of uniform disks per adaptive
            epoch, including the full disk. Defaults to 32 and must be at least 4.

    Returns:
        magnification (jax.Array): The magnification of the source at the given times.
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
        contour_capacities=contour_capacities,
        return_info=return_info,
        limb_darkening=limb_darkening_instance,
        n_annuli=n_annuli,
        max_ld_evaluations=max_ld_evaluations,
    )
    return mag


def _jit_extended(function):
    """Keep custom profiles static without storing traced coefficients in JIT keys."""
    compiled = jax.jit(
        function,
        static_argnames=(
            "contour_capacities",
            "return_info",
            "limb_darkening",
            "n_annuli",
            "max_ld_evaluations",
        ),
    )

    @wraps(function)
    def call(*args, **kwargs):
        profile = kwargs.get("limb_darkening")
        # The enclosing JAX transformation already traces the function.
        if type(profile) is LinearLimbDarkening and isinstance(
            profile.a, jax.core.Tracer
        ):
            return function(*args, **kwargs)
        return compiled(*args, **kwargs)

    for name in ("lower", "trace", "eval_shape", "clear_cache"):
        if hasattr(compiled, name):
            setattr(call, name, getattr(compiled, name))
    return call


@_jit_extended
def extended_light_curve(
    trajectory,
    s,
    q,
    rho,
    tol=1e-2,
    retol=0.001,
    *,
    contour_capacities: tuple[int, ...] = (30, 60, 120, 600),
    return_info: bool = False,
    limb_darkening: AbstractLimbDarkening | None = None,
    n_annuli: int | None = None,
    max_ld_evaluations: int = 32,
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
        s (float | jax.Array): Binary lens separation, scalar or shape `(N,)`
            matching the trajectory.
        q (float): Positive secondary-to-primary mass ratio. Values greater than
            one are normalized by exchanging mass labels after trajectory construction.
        rho (float): Source radius in Einstein radii.
        tol (float): Absolute tolerance for point-source checks and contour
            integration. Defaults to `1e-2`.
        retol (float): Relative tolerance for contour and radial integration.
            Defaults to `1e-3`.
        contour_capacities (tuple): Strictly increasing integer buffer sizes.
            The first size must be at least 7. The default starts with 30
            slots and refines at 60, 120 and 600.
            Each additional stage compiles a separate loop. If
            `info.error_state.exceed_flag` is set, increase the capacity
            and recompute before using gradients.
        return_info (bool): Return diagnostics alongside magnification.
        limb_darkening (AbstractLimbDarkening | None): Radial brightness model.
            The default `None` gives a uniform disk. Use
            [`microlux.LinearLimbDarkening`][] for adaptive integration.
        n_annuli (int | None): A positive integer selects fixed equal-area
            annuli, with no radial error estimate. With the default `None`,
            linear profiles use adaptive disks and custom profiles retain
            ten fixed annuli.
        max_ld_evaluations (int): Static cap on uniform disks per adaptive
            epoch, including the full disk. Defaults to 32 and must be at least 4.

    Notes:
        The adaptive method integrates uniform disks using
        [Wang (2026), Eq. 7](https://arxiv.org/html/2607.12483v1).
        It stops when the radial quadrature score reaches
        `retol * abs(A_full)`, or `tol` if `retol` is zero. Here `A_full` is
        the uniform full-disk magnification. To resolve the coefficient
        derivative even near zero, the score and inner contour tolerances use
        `max(abs(Gamma), 0.4)`. Flux and first moment use the actual `Gamma`.
        The full disk keeps the specified contour tolerances. Inner disks can
        use up to eight times these tolerances according to their radial weight.

        With `return_info=True`, inspect `info.error_state.limb_darkening`
        for [`microlux.LimbDarkeningInfo`][]. This field is `None` for fixed
        annuli or uniform sources, including a static zero coefficient. A
        traced coefficient still uses adaptive disks at zero.
        If `converged` is false, increase
        `max_ld_evaluations`. If `contour_exceeded` is true, increase
        the last value in `contour_capacities`. In either case the returned
        magnification uses the last available mesh. The radial estimate
        excludes contour error.
        It gives no guarantee on total error or derivatives. Autodiff holds
        the selected radii and contour meshes fixed. Check gradients with
        tighter tolerances, especially close to caustics.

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
        magnification (jax.Array): Magnification at the given trajectory points.
        info (MagnificationInfo): Diagnostics returned when `return_info=True`,
            with a leading epoch axis on all leaf values. See
            [`microlux.MagnificationInfo`][] for fields and diagnostic semantics.
    """

    contour_capacities = _validate_contour_capacities(contour_capacities)
    s = jnp.broadcast_to(jnp.asarray(s), trajectory.shape)

    # Exchange mass labels via a pi rotation of the complete COM trajectory.
    swap = q > 1.0
    trajectory = jnp.where(swap, -trajectory, trajectory)
    q = jnp.where(swap, 1.0 / q, q)

    # Transform from center-of-mass to low-mass coordinate system
    trajectory_l = to_lowmass(s, q, trajectory)

    mag, cond = point_light_curve(trajectory, s, q, rho, tol)

    if limb_darkening is not None:
        rho = jnp.asarray(rho, dtype=jnp.float64)
    profile = _radial_profile(rho, limb_darkening, n_annuli)
    if return_info:
        empty = _empty_state(contour_capacities[-1], profile)

    def evaluate_epoch(epoch):
        use_point, point_mag, position, separation = epoch

        def point():
            if return_info:
                return point_mag, MagnificationInfo(
                    position, rho, separation, q, *empty
                )
            return point_mag

        def disk():
            a, info = _source_integral(
                position,
                separation,
                q,
                rho,
                tol,
                retol,
                contour_capacities,
                profile,
                point_mag=point_mag,
                max_ld_evaluations=max_ld_evaluations,
                return_info=return_info,
            )
            return (a, info) if return_info else a

        return lax.cond(use_point, point, disk)

    return lax.map(evaluate_epoch, (cond, mag, trajectory_l, s))


def _empty_state(capacity, profile):
    roots, error = get_default_state(capacity)
    if isinstance(profile, LinearLimbDarkening):
        error = error._replace(
            limb_darkening=LimbDarkeningInfo(0, 0.0, 0.0, True, False)
        )
    return roots, error


def _radial_profile(rho, limb_darkening, n_annuli):
    """Choose adaptive disks or prepare fixed annuli for the whole trajectory."""
    if limb_darkening is None:
        return None
    if n_annuli is None:
        if type(limb_darkening) is LinearLimbDarkening:
            # A traced coefficient must stay in the differentiable flux sum.
            if isinstance(limb_darkening.a, Real) and limb_darkening.a == 0:
                return None
            return limb_darkening
        n_annuli = 10
    if n_annuli < 1:
        raise ValueError("n_annuli must be positive")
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
    contour_capacities,
    profile,
    *,
    point_mag,
    max_ld_evaluations,
    return_info,
    astrometry=False,
):
    """Integrate a disk or combine concentric disks by their surface brightness."""

    def disk(radius, scale=1.0):
        absolute, relative = tol * scale, retol * scale
        if astrometry:
            return _contour_integral(
                position,
                absolute,
                relative,
                radius,
                s,
                q,
                contour_capacities,
                astrometry=True,
            )
        return contour_integral(
            position,
            absolute,
            relative,
            radius,
            s,
            q,
            contour_capacities=contour_capacities,
        )

    if profile is None:
        return disk(rho)
    if isinstance(profile, LinearLimbDarkening):
        outer = None
        if return_info:
            outer = MagnificationInfo(
                position, rho, s, q, *get_default_state(contour_capacities[-1])
            )
        return _adaptive_disks(
            disk,
            2 * profile.a / (3 - profile.a),
            rho,
            lax.stop_gradient(point_mag),
            _caustic_radii(position, rho, s, q),
            tol,
            retol,
            max_ld_evaluations,
            outer,
            astrometry=astrometry,
        )

    radii, area, brightness = profile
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


@_jit_extended
def extended_astrometry(
    trajectory,
    s,
    q,
    rho,
    tol=2e-4,
    retol=2e-4,
    *,
    contour_capacities: tuple[int, ...] = (60, 240, 700, 2000),
    point_source_tol=1e-4,
    return_info=False,
    limb_darkening=None,
    n_annuli=None,
    max_ld_evaluations=32,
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
        contour_capacities (tuple): Strictly increasing integer buffer sizes.
            The first size must be at least 7. The last size sets the length
            of the contour diagnostics.
        point_source_tol (float | None): Target absolute centroid error in
            Einstein radii for the point-source approximation only. Set to
            `None` to integrate every disk. Defaults to `1e-4`.
        return_info (bool): Include per-epoch contour diagnostics.
        limb_darkening (AbstractLimbDarkening | None): Radial brightness model.
            The default is a uniform disk.
        n_annuli (int | None): A positive integer selects fixed equal-area
            annuli. By default linear profiles use adaptive disks and custom
            profiles use ten fixed annuli.
        max_ld_evaluations (int): Maximum number of uniform disks per adaptive
            epoch, including the full disk. Defaults to 32 and must be at least 4.

    Returns:
        magnification (jax.Array): Total unsigned magnification, shape `(N,)`.
        shift (jax.Array): Complex image centroid minus the unlensed source
            center in Einstein radii, in the input frame, shape `(N,)`.
        info (MagnificationInfo): Only returned with `return_info=True`.
            `info.roots_state.sample_num == 0` identifies point-source epochs.
            Disk diagnostics describe the outer contour. Check
            `info.error_state.exceed_flag` for contour or radial capacity issues.

    Notes:
        Both outputs use the same approximation at each epoch. The switch
        uses `min(tol, point_source_tol / (50 * rho))`, an empirical threshold
        based on [Bozza et al. (2021), Eq. 31](https://arxiv.org/abs/2011.04780).
        Only the magnification criteria drive contour refinement. None of
        these tolerances bounds the error in the shift or its derivatives.

        Autodiff holds the branch and mesh fixed. Point-source epochs have
        zero derivative with respect to `rho`. To check gradients, set
        `point_source_tol=None`, tighten `tol` and `retol`, and check
        `exceed_flag`. Increase the last value in `contour_capacities` for
        contour overflow or `max_ld_evaluations` for radial nonconvergence.
        Limb darkening uses the same radial weights for flux and first moment
        before forming their ratio. See [`microlux.extended_light_curve`][]
        for the radial error estimate and capacity controls. For fixed annuli,
        check convergence by increasing `n_annuli`.
        Derivatives may be singular at caustic contact.

        As in [`microlux.point_astrometry`][], the shift excludes lens and
        blend light. Automatic switching solves for images at the source
        center before selecting a branch, so the same root solver limitations
        apply. A contour sample exactly at a lens can also give invalid results.
    """
    contour_capacities = _validate_contour_capacities(contour_capacities)
    swap = q > 1.0
    if limb_darkening is not None:
        # Annular radii are float64. Match the point and disk diagnostics in cond.
        rho = jnp.asarray(rho, dtype=jnp.float64)

    profile = _radial_profile(rho, limb_darkening, n_annuli)

    def disk(position, separation, point_mag=jnp.inf):
        (mag, moment), info = _source_integral(
            position,
            separation,
            q_l,
            rho,
            tol,
            retol,
            contour_capacities,
            profile,
            point_mag=point_mag,
            max_ld_evaluations=max_ld_evaluations,
            return_info=return_info,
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
        use_point, point_mag = Quadrupole_test(
            rho, sep, q_l, source, roots, mask, threshold
        )
        mag, moment = _point_flux_moment(
            sep, q_l, source, roots, mask & use_point[:, None]
        )
        if return_info:
            empty = _empty_state(contour_capacities[-1], profile)

        def evaluate_epoch(row):
            use, a, m, position, separation, center_mag = row

            def point():
                if return_info:
                    info = MagnificationInfo(position, rho, separation, q_l, *empty)
                    return a, m, info
                return a, m

            return lax.cond(use, point, lambda: disk(position, separation, center_mag))

        result = lax.map(
            evaluate_epoch, (use_point, mag, moment, source[:, 0], sep[:, 0], point_mag)
        )

    mag, moment = result[:2]
    shift = jnp.where(swap, 1.0, -1.0) * jnp.conj(moment / mag)
    return (mag, shift, result[2]) if return_info else (mag, shift)
