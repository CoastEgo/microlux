import jax
import jax.numpy as jnp
import numpy as np
import pytest
import VBMicrolensing
from microlux import (
    binary_mag,
    extended_light_curve,
    MagnificationInfo,
    point_light_curve,
)
from microlux.basic_function import to_lowmass
from microlux.coordinates import Coordinates
from microlux.trajectory import (
    get_trajectory_model,
    TrajectoryModel,
    TrajectoryParameters,
)


@pytest.mark.fast
def test_large_mass_ratio_uses_low_mass_origin():
    # Off-axis source near the central caustic: the original q=1e6 polynomial
    # loses the small-mass roots. Include a point-source epoch in the same call.
    trajectory = jnp.array([-5.198269027559512e-5 + 1.401172106855251e-4j, 2.0 + 0.5j])
    s, q, rho = 1.8, 1e6, 5e-5
    point, valid, count = point_light_curve(
        trajectory, s, q, rho, 0.01, return_num=True
    )
    expected_point, expected_valid, expected_count = point_light_curve(
        -trajectory, s, 1 / q, rho, 0.01, return_num=True
    )
    np.testing.assert_array_equal(point, expected_point)
    np.testing.assert_array_equal(valid, expected_valid)
    np.testing.assert_array_equal(count, expected_count)
    assert not valid[0] and valid[1]

    mag, info = extended_light_curve(trajectory, s, q, rho, return_info=True)
    expected = extended_light_curve(-trajectory, s, 1 / q, rho)
    np.testing.assert_array_equal(mag, expected)
    assert np.isfinite(mag).all()
    assert isinstance(info, MagnificationInfo)
    # Preserve the public six-field unpacking order and per-epoch diagnostics.
    source_position, source_radius, separation, mass_ratio, roots, error = info
    np.testing.assert_array_equal(source_position, to_lowmass(s, 1 / q, -trajectory))
    np.testing.assert_array_equal(source_radius, np.full(2, rho))
    np.testing.assert_array_equal(separation, np.full(2, s))
    np.testing.assert_array_equal(mass_ratio, np.full(2, 1 / q))
    assert roots is info.roots_state and error is info.error_state
    assert roots.sample_num.shape == error.exceed_flag.shape == (2,)
    assert roots.sample_num[0] > 0 and roots.sample_num[1] == 0
    assert not np.asarray(error.exceed_flag).any()

    vbm = VBMicrolensing.VBMicrolensing()
    vbm.Tol, vbm.RelTol = 1e-5, 1e-6
    reference = np.array(
        [
            vbm.BinaryMag2(s, 1 / q, -z.real, -z.imag, rho)
            for z in np.asarray(trajectory)
        ]
    )
    assert np.all(abs(mag - reference) <= np.maximum(0.01, 0.001 * reference))


@pytest.mark.fast
def test_binary_mag_mass_exchange():
    times = jnp.array([-1.5, 0.4, 2.4])
    actual = binary_mag(0.3, 0.21, 4.0, 0.02, 100.0, 1.8, 37.0, times)
    expected = binary_mag(0.3, 0.21, 4.0, 0.02, 0.01, 1.8, 217.0, times)
    np.testing.assert_allclose(actual, expected, rtol=1e-9, atol=1e-9)


@pytest.mark.fast
@pytest.mark.parametrize("s", [0.7, 1.8])
@pytest.mark.parametrize("photo_center", [False, True])
@pytest.mark.parametrize("orbital_motion", [None, "circular"])
def test_mass_exchange_preserves_annual_parallax_geometry(
    s, photo_center, orbital_motion
):
    times = jnp.linspace(9980.0, 10020.0, 9)
    model = get_trajectory_model(
        times,
        Coordinates(ra="17:59:02.3", dec="-29:04:15.2"),
        t0_par=9983.0,
        photo_center=photo_center,
        orbital_motion=orbital_motion,
    )
    p = TrajectoryParameters(
        10000.0, 0.17, 40.0, 0.02, 0.71, s, 4.0, 0.18, -0.13, 0.001, 0.002, 0.003
    )
    d = s - 1 / s if photo_center and s > 1 else 0.0
    exchanged = p._replace(
        t0=p.t0 + p.tE * d * np.cos(p.alpha_rad),
        u0=p.u0 + d * np.sin(p.alpha_rad),
        alpha_rad=p.alpha_rad + np.pi,
        q=1 / p.q,
    )
    # Use the same observer displacement, NE parallax vector and reference epoch.
    trajectory, separation = model.calculate_trajectory(p)
    rotated, swapped_separation = model.calculate_trajectory(exchanged)
    np.testing.assert_allclose(rotated, -trajectory, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(swapped_separation, separation, rtol=1e-12, atol=1e-12)


@pytest.mark.fast
def test_mass_exchange_with_parallax_and_circular_orbit():
    # One wide, magnification-center case exercises the full light-curve path;
    # the geometry matrix above covers all origin and orbital combinations.
    times = jnp.linspace(9980.0, 10020.0, 9)
    model = get_trajectory_model(
        times,
        Coordinates(ra="17:59:02.3", dec="-29:04:15.2"),
        t0_par=9983.0,
        photo_center=True,
        orbital_motion="circular",
    )
    p = TrajectoryParameters(
        10000.0, 0.17, 40.0, 0.02, 0.71, 1.8, 4.0, 0.18, -0.13, 0.001, 0.002, 0.003
    )
    trajectory, separation = model.calculate_trajectory(p)
    mag = extended_light_curve(trajectory, separation, p.q, p.rho)
    expected = extended_light_curve(-trajectory, separation, 1 / p.q, p.rho)
    assert np.isfinite(mag).all()
    np.testing.assert_allclose(mag, expected, rtol=1e-7, atol=1e-8)


@pytest.mark.fast
@pytest.mark.parametrize("photo_center", [False, True])
def test_parallax_mass_exchange_derivatives(photo_center):
    times = jnp.array([-1.0, 1.0, 2.0])
    displacement = jnp.array([[0.03, -0.02], [0.01, 0.04], [-0.02, 0.06]])
    model = TrajectoryModel(times, displacement, photo_center=photo_center)

    def light_curve(p):
        params = TrajectoryParameters(*p[:6], 10.0 ** p[6], *p[7:])
        trajectory, separation = model.calculate_trajectory(params)
        return extended_light_curve(trajectory, separation, params.q, params.rho)

    def exchange(p):
        d = jnp.where(photo_center & (p[5] > 1), p[5] - 1 / p[5], 0.0)
        return (
            p.at[0]
            .add(p[2] * d * jnp.cos(p[4]))
            .at[1]
            .add(d * jnp.sin(p[4]))
            .at[4]
            .add(jnp.pi)
            .at[6]
            .set(-p[6])
        )

    p = jnp.array([0.3, 0.17, 3.0, 0.02, 0.71, 1.8, np.log10(4.0), 0.18, -0.13])
    forward = jax.jit(jax.jacfwd(light_curve))
    reverse = jax.jit(jax.jacrev(light_curve))
    jacobian = forward(p)
    assert np.isfinite(jacobian).all()
    np.testing.assert_allclose(jacobian, reverse(p), rtol=1e-9, atol=1e-9)
    np.testing.assert_allclose(
        jacobian, forward(exchange(p)) @ jax.jacfwd(exchange)(p), rtol=1e-7, atol=1e-8
    )

    # The normalization must not introduce a derivative sign flip at q=1.
    below, above = p.at[6].set(-1e-10), p.at[6].set(1e-10)
    np.testing.assert_allclose(
        light_curve(below), light_curve(above), rtol=1e-7, atol=1e-8
    )
    np.testing.assert_allclose(forward(below), forward(above), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(forward(above), reverse(above), rtol=1e-9, atol=1e-9)
