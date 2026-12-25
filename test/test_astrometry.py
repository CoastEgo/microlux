"""Image centroids and the instantaneous binary-to-sky frame."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import VBMicrolensing
from microlux import (
    extended_astrometry,
    point_astrometry,
    point_light_curve,
    TrajectoryModel,
    TrajectoryParameters,
)
from microlux.limb_darkening import LinearLimbDarkening


def disk_reference(u, s, q, rho):
    vbm = VBMicrolensing.VBMicrolensing()
    vbm.astrometry = True
    mag = vbm.BinaryMag(s, q, u.real, u.imag, rho, 1e-8)
    return mag, vbm.astrox1 + 1j * vbm.astrox2 - u


@pytest.mark.fast
def test_extended_astrometry():
    u = jnp.array([0.13 + 0.2j, 0.036 + 0.262j, 0.06 - 0.08j])
    s = jnp.array([0.9, 0.9, 1.2])
    q, rho = 0.2, 0.01
    expected = [
        disk_reference(z, d, q, rho) for z, d in zip(np.asarray(u), np.asarray(s))
    ]
    mag, shift, info = extended_astrometry(
        u, s, q, rho, contour_capacities=(60, 560), return_info=True
    )
    assert not info.error_state.exceed_flag.any()
    assert np.count_nonzero(info.roots_state.Is_create[1, 3]) == 2
    np.testing.assert_allclose(mag, np.array(expected)[:, 0].real, rtol=2e-5)
    np.testing.assert_allclose(shift, np.array(expected)[:, 1], rtol=0, atol=1e-5)


@pytest.mark.fast
def test_automatic_point_source_and_forced_disk():
    u = jnp.array([1.0 + 0.9j, 0.036 + 0.262j, 2.0 + 0.4j])
    s = jnp.array([0.9, 0.9, 1.1])
    q, rho = 0.2, 0.01
    options = dict(contour_capacities=(60, 560), return_info=True)
    a, d, info = extended_astrometry(u, s, q, rho, **options)
    point = info.roots_state.sample_num == 0
    np.testing.assert_array_equal(point, [True, False, True])
    assert not info.error_state.exceed_flag.any()
    # Exchanging the masses must reverse the shift on both branches.
    swapped_mag, swapped_shift, _ = extended_astrometry(-u, s, 1 / q, rho, **options)
    np.testing.assert_allclose(swapped_mag, a, rtol=1e-10)
    np.testing.assert_allclose(swapped_shift, -d, rtol=0, atol=1e-10)

    ap, dp = point_astrometry(u, s, q)
    af, df, forced = extended_astrometry(u, s, q, rho, point_source_tol=None, **options)
    assert (forced.roots_state.sample_num > 0).all()
    np.testing.assert_allclose(a, jnp.where(point, ap, af), rtol=1e-10)
    np.testing.assert_allclose(d, jnp.where(point, dp, df), rtol=0, atol=1e-10)
    np.testing.assert_allclose(d, df, rtol=0, atol=1e-4)

    _, _, tight = extended_astrometry(u, s, q, rho, point_source_tol=1e-5, **options)
    np.testing.assert_array_equal(tight.roots_state.sample_num[:2] > 0, [True, True])
    # The switch tolerance has no effect on an already selected contour.
    np.testing.assert_array_equal(tight.roots_state.theta[1], info.roots_state.theta[1])


@pytest.mark.fast
def test_astrometric_contour_rollback():
    u = jnp.array([0.036 + 0.262j])
    args = (u, 0.9, 0.2, 0.01)
    options = dict(contour_capacities=(60,), point_source_tol=None, return_info=True)
    with pytest.warns(UserWarning, match="No enough space"):
        short = jax.block_until_ready(
            extended_astrometry(*args, tol=2e-4, retol=2e-4, **options)
        )
    assert short[2].error_state.exceed_flag[0]
    initial = extended_astrometry(*args, tol=1.0, retol=1.0, **options)
    assert not initial[2].error_state.exceed_flag[0]
    np.testing.assert_allclose(short[:2], initial[:2], rtol=0, atol=1e-12)


@pytest.mark.fast
def test_mixed_astrometry_gradients():
    def observables(p):
        x, y, rho, s, q = p
        u = jnp.array([1.0 + 0.9j, 0.036 + 0.262j]) + x + 1j * y
        a, d = extended_astrometry(u, s, q, rho, contour_capacities=(60, 560))
        return jnp.stack((a, d.real, d.imag), axis=1)

    p = jnp.array([0.0, 0.0, 0.01, 0.9, 0.2])
    forward = jax.jit(jax.jacfwd(observables))(p)
    reverse = jax.jit(jax.jacrev(observables))(p)
    assert np.isfinite(reverse).all()
    np.testing.assert_allclose(forward, reverse, rtol=1e-8, atol=1e-8)
    np.testing.assert_array_equal(forward[0, :, 2], 0.0)
    assert np.linalg.norm(forward[1, 1:, 2]) > 0


@pytest.mark.fast
def test_extended_astrometry_gradients():
    def observables(p):
        x, y, rho, s, q = p
        mag, shift = extended_astrometry(
            jnp.array([x + 1j * y]),
            s,
            q,
            rho,
            tol=1e-5,
            retol=1e-5,
            point_source_tol=None,
            contour_capacities=(60, 560),
        )
        return jnp.array([mag[0], shift[0].real, shift[0].imag])

    def reference(p):
        x, y, rho, s, q = p
        mag, shift = disk_reference(x + 1j * y, s, q, rho)
        return np.array([mag, shift.real, shift.imag])

    # A fold intersects the source. Compare all five physical derivatives.
    p = np.array([0.036, 0.262, 0.01, 0.9, 0.2])
    forward = jax.jit(jax.jacfwd(observables))(p)
    reverse = jax.jit(jax.jacrev(observables))(p)
    np.testing.assert_allclose(forward, reverse, rtol=1e-8, atol=1e-8)
    for h in (5e-6, 2.5e-6):
        fd = [(reference(p + d) - reference(p - d)) / (2 * h) for d in h * np.eye(5)]
        np.testing.assert_allclose(forward, np.array(fd).T, rtol=5e-4, atol=1e-4)


@pytest.mark.fast
def test_limb_darkened_first_moment():
    u, s, q, rho = 0.036 + 0.262j, 0.9, 0.2, 0.01
    ld = LinearLimbDarkening(0.7)
    mag, shift, info = extended_astrometry(
        jnp.array([u]),
        s,
        q,
        rho,
        contour_capacities=(60, 560),
        limb_darkening=ld,
        n_annuli=4,
        return_info=True,
    )
    assert not info.error_state.exceed_flag.any()
    area = np.arange(1, 5) / 4
    disks = [disk_reference(u, s, q, rho * r) for r in np.sqrt(area)]
    a, delta = np.asarray(disks).T
    # Write the annular sum as a weighted sum of overlapping uniform disks.
    brightness = 4 * np.diff(ld.cumulative_profile(np.sqrt(area)), prepend=0)
    flux = -np.diff(brightness, append=0) * area * a.real
    np.testing.assert_allclose(mag, flux.sum(), rtol=2e-5)
    np.testing.assert_allclose(shift, np.average(delta, weights=flux), atol=1e-5)


@pytest.mark.fast
@pytest.mark.parametrize("n_annuli", [2, None])
def test_mixed_limb_darkening_gradients_and_info(n_annuli):
    u = jnp.array([1.0 + 0.9j, 0.036 + 0.262j])
    ld = LinearLimbDarkening(0.7)

    def evaluate(q):
        a, d, info = extended_astrometry(
            -u,
            0.9,
            q,
            jnp.float32(0.01),
            contour_capacities=(60, 560),
            limb_darkening=ld,
            n_annuli=n_annuli,
            return_info=True,
        )
        return jnp.stack([a, d.real, d.imag], axis=1), info

    forward, info = jax.jit(jax.jacfwd(evaluate, has_aux=True))(5.0)
    reverse, _ = jax.jit(jax.jacrev(evaluate, has_aux=True))(5.0)
    np.testing.assert_array_equal(info.roots_state.sample_num == 0, [True, False])
    np.testing.assert_array_equal(info.rho, jnp.full(2, jnp.float32(0.01)))
    assert not info.error_state.exceed_flag.any()
    assert np.isfinite(forward).all()
    np.testing.assert_allclose(forward, reverse, rtol=1e-8, atol=1e-8)


@pytest.mark.fast
def test_faint_images_close_at_large_distance():
    # For this tiny disk the true displacement differs from the point limit
    # by < 1e-9. Independent roots at 0 and 2*pi leave a spurious open edge.
    u = jnp.array([-2.2 + 8.56j, 16.0 + 12j, 8.0 + 4j])
    _, shift = extended_astrometry(
        u, 3.5, 0.6, 0.0016, point_source_tol=None, contour_capacities=(60,)
    )
    _, point_shift = point_astrometry(u, 3.5, 0.6)
    np.testing.assert_allclose(shift, point_shift, rtol=0, atol=1e-9)


@pytest.mark.fast
def test_point_astrometry():
    # The track samples both three- and five-image regions.
    u = jnp.array([-0.8 - 0.35j, -0.08 + 0.03j, 0.06 - 0.08j, 0.67 + 0.15j])
    s = jnp.array([1.0, 1.13, 1.2, 1.33])
    q = 0.3
    vbm = VBMicrolensing.VBMicrolensing()
    vbm.astrometry = True
    expected = []
    for z, d in zip(np.asarray(u), np.asarray(s)):
        mag = vbm.BinaryMag0(d, q, z.real, z.imag)
        expected.append((mag, vbm.astrox1 + 1j * vbm.astrox2 - z))

    mag, shift = jax.jit(point_astrometry)(u, s, q)
    np.testing.assert_allclose(
        [mag, shift], np.asarray(expected).T, atol=1e-11, rtol=1e-11
    )
    phot, _, count = point_light_curve(u, s, q, 0.0, 0.01, return_num=True)
    np.testing.assert_array_equal(count, [3, 5, 5, 3])
    np.testing.assert_allclose(mag, phot, rtol=1e-12)
    swapped_mag, swapped_shift = point_astrometry(-u, s, 1 / q)
    np.testing.assert_allclose(swapped_mag, mag, rtol=1e-12)
    np.testing.assert_allclose(swapped_shift, -shift, atol=1e-12)


@pytest.mark.fast
def test_point_astrometry_gradients():
    vbm = VBMicrolensing.VBMicrolensing()
    vbm.astrometry = True

    def reference(p):
        x, y, s, q = p
        mag = vbm.BinaryMag0(s, q, x, y)
        return np.array([mag, vbm.astrox1 - x, vbm.astrox2 - y])

    def observables(p):
        x, y, s, q = p
        mag, shift = point_astrometry(jnp.array([x + 1j * y]), s, q)
        return jnp.array([mag[0], shift[0].real, shift[0].imag])

    p = np.array([0.06, -0.08, 1.2, 0.3])
    forward = jax.jit(jax.jacfwd(observables))(p)
    reverse = jax.jit(jax.jacrev(observables))(p)
    np.testing.assert_allclose(forward, reverse, rtol=1e-10, atol=1e-10)
    for h in (1e-5, 5e-6):
        fd = [(reference(p + d) - reference(p - d)) / (2 * h) for d in h * np.eye(4)]
        np.testing.assert_allclose(forward, np.array(fd).T, rtol=1e-6, atol=1e-7)


@pytest.mark.fast
@pytest.mark.parametrize("orbit", [None, "circular"])
def test_sky_geometry_with_parallax(orbit):
    times = jnp.array([-12, 0, 14])
    delta = jnp.array([[0.02, 0.03], [0.0, 0.0], [-0.03, 0.01]])
    model = TrajectoryModel(times, delta, photo_center=True, orbital_motion=orbit)
    p = TrajectoryParameters(
        0.0, 0.23, 32.0, 0.01, 0.7, 1.4, 0.3, 0.12, -0.16, 0.001, -0.003, 0.002
    )
    u, s, rotation = jax.jit(model.astrometric_geometry)(p)
    np.testing.assert_allclose((u, s), model.calculate_trajectory(p), atol=1e-12)
    np.testing.assert_allclose(abs(rotation), 1.0, atol=1e-12, rtol=0)

    # In sky coordinates, changing the instantaneous binary axis cancels out.
    offset = p.q / (1 + p.q) * (p.s - 1 / p.s)
    tau = (times - p.t0) / p.tE - offset * np.cos(p.alpha_rad)
    beta = p.u0 + offset * np.sin(p.alpha_rad)
    north = -0.6 * tau - 0.8 * beta - 0.2 * delta[:, 0]
    east = 0.8 * tau - 0.6 * beta - 0.2 * delta[:, 1]
    np.testing.assert_allclose(rotation * u, north + 1j * east, rtol=0, atol=1e-12)


@pytest.mark.fast
def test_sky_geometry_without_parallax():
    times = jnp.array([-2.0, 0.0, 2.0])
    model = TrajectoryModel(times, None, orbital_motion="circular")
    p = jnp.array([0.0, 0.0, 3.0, 0.01, 0.4, 1.2, 0.2, 0.0, 0.02, 0.0])
    with pytest.raises(ValueError, match="mu_rel_pa_rad"):
        model.astrometric_geometry(p)
    u, _, rotation = model.astrometric_geometry(p, mu_rel_pa_rad=jnp.pi / 2)
    # Eastward lens motion gives westward source motion, even at u = 0.
    np.testing.assert_allclose(rotation * u, -1j * times / p[2], atol=1e-12)
    np.testing.assert_allclose(rotation, -1j * jnp.exp(-1j * (p[4] + p[8] * times)))

    def sky(angle):
        u, _, rot = model.astrometric_geometry(p, mu_rel_pa_rad=angle)
        return jnp.stack([(rot * u).real, (rot * u).imag])

    expected = jnp.stack([times / p[2], jnp.zeros_like(times)])
    for derivative in (jax.jacfwd, jax.jacrev):
        np.testing.assert_allclose(derivative(sky)(jnp.pi / 2), expected, atol=1e-12)


@pytest.mark.fast
def test_zero_parallax_direction():
    model = TrajectoryModel(jnp.arange(3.0), jnp.zeros((3, 2)))
    p = TrajectoryParameters(0.0, 0.1, 4.0, 0.01, 0.0, 1.2, 0.2)
    _, _, rotation = model.astrometric_geometry(p)
    assert jnp.isnan(rotation).all()
    _, _, rotation = model.astrometric_geometry(p, mu_rel_pa_rad=0.0)
    np.testing.assert_allclose(rotation, -1.0)


@pytest.mark.fast
def test_sky_shift_gradients_and_mass_exchange():
    times = jnp.array([-13.0, 2.0, 15.0])
    delta = jnp.array([[0.02, 0.03], [0.0, 0.0], [-0.03, 0.01]])
    model = TrajectoryModel(times, delta, orbital_motion="circular")
    p = jnp.array([0.7, 0.3, 0.12, -0.16, 0.001, -0.003, 0.002])

    def sky_shift(x):
        alpha, q, *motion = x
        params = TrajectoryParameters(0.0, 0.41, 32.0, 0.01, alpha, 1.4, q, *motion)
        u, s, rotation = model.astrometric_geometry(params)
        _, shift = point_astrometry(u, s, q)
        sky = rotation * shift
        return jnp.stack([sky.real, sky.imag], axis=1)

    other = p.at[0].add(jnp.pi).at[1].set(1 / p[1])
    np.testing.assert_allclose(sky_shift(p), sky_shift(other), atol=1e-12)
    jac = jax.jit(jax.jacfwd(sky_shift))(p)
    np.testing.assert_allclose(jac, jax.jit(jax.jacrev(sky_shift))(p), atol=1e-10)
    steps = np.array([1e-5, 1e-5, 1e-5, 1e-5, 1e-7, 1e-7, 1e-7])
    for d, h, col in zip(np.diag(steps), steps, np.moveaxis(jac, -1, 0)):
        fd = (sky_shift(p + d) - sky_shift(p - d)) / (2 * h)
        np.testing.assert_allclose(col, fd, rtol=1e-5, atol=1e-7)


@pytest.mark.fast
def test_centroid_gradient_near_axial_cusp():
    # Reflection makes the horizontal shift even in y. The source limb
    # misses the cusp by 1e-4 source radii.
    def horizontal(y):
        _, shift, info = extended_astrometry(
            jnp.array([0.37338797978027 + 1j * y]),
            0.9,
            0.2,
            0.01,
            contour_capacities=(60, 240, 700),
            return_info=True,
        )
        return shift.real[0], (
            info.roots_state.sample_num[0],
            info.error_state.exceed_flag[0],
        )

    grad, (nodes, exceeded) = jax.grad(horizontal, has_aux=True)(0.0)
    assert nodes > 0 and not exceeded
    np.testing.assert_allclose(grad, 0.0, atol=1e-4)
