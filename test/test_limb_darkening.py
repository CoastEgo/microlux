import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import VBMicrolensing
from microlux import (
    binary_mag,
    contour_integral,
    extended_astrometry,
    extended_light_curve,
    MagnificationInfo,
)
from microlux.basic_function import to_centroid, to_lowmass
from microlux.limb_darkening import LinearLimbDarkening
from scipy.integrate import quad_vec


@pytest.mark.fast
def test_limb_darkening_reports_inner_annulus_overflow():
    # An inner annulus exhausts its contour capacity while the outermost fits.
    trajectory = jnp.array([-0.007066376784505021 - 0.00021974509502707267j])
    s, q, rho = 1.0, 0.01, 0.001
    capacities = (30, 60, 120, 240, 480)
    radius = rho * jnp.sqrt(jnp.arange(1, 11) / 10)
    flags = []
    with pytest.warns(UserWarning, match="No enough space"):
        for r in radius:
            _, state = contour_integral(
                to_lowmass(s, q, trajectory[0]),
                0.01,
                0.001,
                r,
                s,
                q,
                contour_capacities=capacities,
            )
            flags.append(bool(state.error_state.exceed_flag))
    assert any(flags[:-1]) and not flags[-1]
    for model in (extended_light_curve, extended_astrometry):
        with pytest.warns(UserWarning, match="No enough space"):
            result = model(
                trajectory,
                s,
                q,
                rho,
                tol=0.01,
                retol=0.001,
                contour_capacities=capacities,
                limb_darkening=LinearLimbDarkening(0.5),
                n_annuli=10,
                return_info=True,
            )
            info = jax.block_until_ready(result)[-1]
        assert bool(info.error_state.exceed_flag[0])
        assert info.error_state.limb_darkening is None
        # Other diagnostics retain the outermost radius and its contour mesh.
        np.testing.assert_array_equal(info.rho, np.array([rho]))
        np.testing.assert_array_equal(
            info.roots_state.sample_num, np.array([state.roots_state.sample_num])
        )


@pytest.mark.fast
def test_limb_darkening_info_survives_autodiff():
    # One finite-source epoch and two annuli exercise the AD/diagnostics path;
    # this checks integration of the API, not annulus discretization accuracy.
    s, q = 0.9, 0.2
    trajectory = to_centroid(s, q, jnp.array([0.7145553 + 0.2613920j]))

    def evaluate(rho):
        mag, info = extended_light_curve(
            trajectory,
            s,
            q,
            rho,
            tol=1e-3,
            retol=1e-3,
            limb_darkening=LinearLimbDarkening(0.5),
            n_annuli=2,
            return_info=True,
        )
        return mag, (mag, info)

    gradient, (mag, info) = jax.jit(jax.jacfwd(evaluate, has_aux=True))(0.01)
    assert isinstance(info, MagnificationInfo)
    assert np.isfinite(mag).all() and np.isfinite(gradient).all()
    assert info.roots_state.sample_num[0] > 0
    assert not np.asarray(info.error_state.exceed_flag).any()


def _fold_reference(rho, a):
    """Independent quadrature in mu using VBM uniform-disk flux and centroid."""
    vbm = VBMicrolensing.VBMicrolensing()
    vbm.astrometry = True
    vbm.Tol = vbm.RelTol = 1e-8
    z = 0.036 + 0.262j

    def disk(r):
        mag = vbm.BinaryMag(0.9, 0.2, z.real, z.imag, rho * r, 1e-8)
        shift = vbm.astrox1 + 1j * vbm.astrox2 - z
        return np.array([mag, mag * shift])

    def integrand(mu):
        area = 1 - mu**2
        return 1.5 * area * disk(np.sqrt(area))

    full = disk(1.0)
    weighted, _ = quad_vec(integrand, 0.0, 1.0, epsrel=1e-7)
    mag, moment = full + 2 * a / (3 - a) * (weighted - full)
    return mag.real, moment / mag.real


@pytest.mark.fast
def test_adaptive_photometry_and_centroid():
    # A point epoch, a smooth finite source and a fold. Exchange lens labels.
    z = jnp.array([1.0 + 0.9j, 0.041 + 0.244j, 0.036 + 0.262j])
    s = jnp.array([0.95, 0.9, 0.9])
    options = dict(
        contour_capacities=(60, 560),
        limb_darkening=LinearLimbDarkening(0.5),
        return_info=True,
    )
    loose, info = extended_light_curve(-z, s, 5.0, 0.01, 0.01, 0.001, **options)
    counts = info.error_state.limb_darkening.n_evaluations
    assert counts[0] == 0 and 0 < counts[1] < counts[2]
    assert not info.error_state.exceed_flag.any()

    mag, info = extended_light_curve(-z, s, 5.0, 0.01, 1e-3, 1e-4, **options)
    radial = info.error_state.limb_darkening
    assert radial.n_evaluations[-1] > counts[-1]
    assert radial.converged.all() and (radial.error <= radial.target).all()
    np.testing.assert_allclose(radial.target, 1e-4 * info.error_state.mag[:, 0])
    np.testing.assert_allclose(info.rho, 0.01)
    assert not info.error_state.exceed_flag.any()

    # With relative control disabled, only the finite source has a radial target.
    _, absolute = extended_light_curve(-z[:2], s[:2], 5.0, 0.01, 0.01, 0.0, **options)
    assert not absolute.error_state.exceed_flag.any()
    np.testing.assert_allclose(absolute.error_state.limb_darkening.target, [0.0, 0.01])

    flux, shift, astro = extended_astrometry(-z, s, 5.0, 0.01, 1e-3, 1e-4, **options)
    assert not astro.error_state.exceed_flag.any()
    np.testing.assert_allclose(flux, mag, rtol=1e-10)
    expected, delta = _fold_reference(0.01, 0.5)
    assert abs(mag[-1] - expected) < abs(loose[-1] - expected)
    np.testing.assert_allclose(mag[-1], expected, rtol=1e-4)
    np.testing.assert_allclose(shift[-1], -delta, atol=1e-5)


@pytest.mark.fast
def test_adaptive_limb_darkening_gradients():
    def fold(p):
        rho, a = p
        mag, info = extended_light_curve(
            jnp.array([0.036 + 0.262j]),
            0.9,
            0.2,
            rho,
            1e-3,
            1e-4,
            contour_capacities=(60, 560),
            limb_darkening=LinearLimbDarkening(a),
            return_info=True,
        )
        return mag[0], info.error_state.exceed_flag[0]

    p = np.array([0.01, 0.5])
    forward, overflow = jax.jit(jax.jacfwd(fold, has_aux=True))(p)
    reverse, _ = jax.jit(jax.jacrev(fold, has_aux=True))(p)
    assert not overflow
    np.testing.assert_allclose(forward, reverse, rtol=1e-9)
    for i, h in enumerate((1e-5, 1e-3)):
        step = np.eye(2)[i] * h
        plus = _fold_reference(*(p + step))[0]
        minus = _fold_reference(*(p - step))[0]
        np.testing.assert_allclose(forward[i], (plus - minus) / (2 * h), rtol=5e-3)


@pytest.mark.fast
def test_weak_limb_darkening_coefficient_gradients():
    # At a=0 the flux is uniform, but its derivative still needs the inner disks.
    args = (jnp.array([0.036 + 0.262j]), 0.9, 0.2, 0.01)
    options = dict(contour_capacities=(60, 560), return_info=True)

    def photometry(a, rt):
        mag, info = extended_light_curve(
            *args, 10 * rt, rt, limb_darkening=LinearLimbDarkening(a), **options
        )
        return mag[0], info.error_state.exceed_flag[0]

    def astrometry(a, rt):
        mag, shift, info = extended_astrometry(
            *args,
            10 * rt,
            rt,
            point_source_tol=None,
            limb_darkening=LinearLimbDarkening(a),
            **options,
        )
        return jnp.array(
            [mag[0], shift[0].real, shift[0].imag]
        ), info.error_state.exceed_flag[0]

    def reference(a):
        mag, shift = _fold_reference(0.01, a)
        return np.array([mag, shift.real, shift.imag])

    forward = jax.jit(jax.jacfwd(photometry, has_aux=True))
    reverse = jax.jit(jax.jacrev(astrometry, has_aux=True))
    for a in (0.0, 0.05, 0.15):
        # The normalized law extends smoothly through zero for this difference.
        h = 1e-4
        expected = (reference(a + h) - reference(a - h)) / (2 * h)
        for rt, bound in ((1e-3, 0.03), (1e-4, 0.005)):
            dm, over = forward(a, rt)
            grad, astro_over = reverse(a, rt)
            assert not over and not astro_over
            np.testing.assert_allclose([dm, grad[0]], expected[0], rtol=bound)
            delta = np.linalg.norm(grad[1:] - expected[1:])
            assert delta < bound * np.linalg.norm(expected[1:])


@pytest.mark.fast
def test_radial_limit_and_uniform_source():
    args = (0.0, 0.262, 1.0, 0.01, 0.2, 0.9, 0.0, jnp.array([0.036]))
    options = dict(tol=1e-3, retol=1e-4, contour_capacities=(60, 560), return_info=True)
    with pytest.warns(UserWarning, match="max_ld_evaluations"):
        result = binary_mag(
            *args, limb_darkening_coeff=0.5, max_ld_evaluations=4, **options
        )
        mag, info = jax.block_until_ready(result)
    radial = info.error_state.limb_darkening
    assert np.isfinite(mag).all() and info.error_state.exceed_flag[0]
    assert radial.n_evaluations[0] == 4 and not radial.converged[0]
    assert radial.error[0] > radial.target[0] and not radial.contour_exceeded[0]

    uniform, uniform_info = binary_mag(*args, limb_darkening_coeff=0.0, **options)
    assert uniform_info.error_state.limb_darkening is None
    np.testing.assert_allclose(uniform, info.error_state.mag[:, 0], rtol=1e-12)


@pytest.mark.fast
def test_enclosed_caustic_and_inner_disk_overflow():
    # The small central caustic of a planetary lens fits inside both sources.
    # Only the first runs out of space while resolving an inner disk.
    z = jnp.array(
        [
            -0.00047780748959334846 - 0.0008715285931172473j,
            -0.0010466280357836395 - 0.0011800767443921033j,
        ]
    )
    s, q, rho = 1.29, 3e-5, 0.005
    capacities = (30, 60, 120, 240, 480)
    _, outer = contour_integral(
        to_lowmass(s, q, z[0]), 0.01, 0.001, rho, s, q, contour_capacities=capacities
    )
    assert not outer.error_state.exceed_flag
    with pytest.warns(UserWarning, match="No enough space"):
        result = extended_light_curve(
            z,
            s,
            q,
            rho,
            contour_capacities=capacities,
            limb_darkening=LinearLimbDarkening(0.5),
            return_info=True,
        )
        mag, info = jax.block_until_ready(result)
    np.testing.assert_array_equal(info.error_state.exceed_flag, [True, False])
    assert info.error_state.limb_darkening.contour_exceeded[0]
    assert info.roots_state.sample_num[0] == outer.roots_state.sample_num
    assert not info.roots_state.Is_create[1, 3].any()
    vbm = VBMicrolensing.VBMicrolensing()
    vbm.Tol = vbm.RelTol = 1e-6
    vbm.a1 = 0.5
    u = complex(z[1])
    expected = vbm.BinaryMagDark(s, q, u.real, u.imag, rho, 1e-6)
    np.testing.assert_allclose(mag[1], expected, rtol=1e-3)


@pytest.mark.fast
def test_custom_profile_retains_fixed_annuli():
    # A subclass may override the radial law and must use cumulative_profile.
    class Quadratic(LinearLimbDarkening):
        def cumulative_profile(self, r):
            return 2 * r**2 - r**4

    args = (jnp.array([0.036 + 0.262j]), 0.9, 0.2, 0.01)
    kw = dict(limb_darkening=Quadratic(0.5), contour_capacities=(60, 560))
    implicit, info = extended_light_curve(*args, **kw, return_info=True)
    explicit = extended_light_curve(*args, **kw, n_annuli=10)
    assert info.error_state.limb_darkening is None
    np.testing.assert_allclose(implicit, explicit, rtol=1e-12)


@pytest.mark.fast
def test_fitted_coefficient_stays_out_of_static_cache():
    def curve(a):
        return extended_light_curve(
            jnp.array([0.036 + 0.262j]),
            0.9,
            0.2,
            0.01,
            limb_darkening=LinearLimbDarkening(a),
            contour_capacities=(30,),
        )

    with jax.checking_leaks():
        jax.eval_shape(curve, 0.5)


@pytest.mark.fast
def test_batched_disks_do_not_warn_when_they_fit():
    profile = LinearLimbDarkening(0.5)

    def curve(trajectory):
        mag, info = extended_light_curve(
            trajectory,
            0.9,
            0.2,
            0.01,
            contour_capacities=(60, 560),
            limb_darkening=profile,
            max_ld_evaluations=16,
            return_info=True,
        )
        return mag, info.error_state.exceed_flag

    z = jnp.array([0.041 + 0.244j, 0.036 + 0.262j])
    with warnings.catch_warnings(record=True) as emitted:
        warnings.simplefilter("always")
        mag, flags = jax.block_until_ready(jax.vmap(curve)(jnp.stack([z, z.conj()])))
    assert not flags.any()
    assert not any(
        "No enough space" in str(w.message) or "max_ld_evaluations" in str(w.message)
        for w in emitted
    )
    np.testing.assert_allclose(mag[0], mag[1], rtol=1e-8)


@pytest.mark.fast
def test_invalid_radial_budgets():
    args = (jnp.array([0.036 + 0.262j]), 0.9, 0.2, 0.01)
    profile = LinearLimbDarkening(0.5)
    with pytest.raises(ValueError, match="max_ld_evaluations"):
        extended_light_curve(*args, limb_darkening=profile, max_ld_evaluations=3)
    with pytest.raises(ValueError, match="n_annuli"):
        extended_light_curve(*args, limb_darkening=profile, n_annuli=0)
