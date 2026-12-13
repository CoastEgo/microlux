import jax
import jax.numpy as jnp
import numpy as np
import pytest
from microlux import contour_integral
from microlux.basic_function import basic_partial
from microlux.countour import cond_fun, contour_init
from microlux.error_estimator import error_critial
from microlux.solution import _ghost_pair, get_buried_error


@pytest.mark.fast
def test_ghost_slope_near_axial_cusp():
    # The two roots approach z=2, where direct evaluation of 1-Ja*conj(Jb)
    # loses the determinant (~5.38e-22). With S_n = sum(m_i/(2-z_i)^n),
    # the axial limit at theta = pi/2 is -4*S_3/(S_4 - S_3**2).
    a, b = 2.0 + 5e-11 + 0j, 2.0 - 5e-11 + 0j
    pair = jax.jit(_ghost_pair)(a, b, jnp.pi / 2, 1.2, 4 / 7, 3 / 7)
    np.testing.assert_allclose(pair[1], -58688 / 675, rtol=1e-10)


@pytest.mark.fast
def test_ghost_refinement_is_local_and_bounded():
    # Equal endpoint gaps can hide a dip. A vanishing gap saturates only the
    # adjacent intervals, and a five-image endpoint has no ghost pair.
    ghost = jnp.array(
        [[1, -2], [1, 2], [1, 0], [1e-12, 0], [0, jnp.nan], [jnp.nan, jnp.nan]]
    )
    theta = jnp.arange(len(ghost))[:, None]
    score = get_buried_error(ghost, len(ghost), theta, rho=1.0)
    np.testing.assert_array_equal(score[:, 0], [0, 0.125, 0, 1, 1, 0])


@pytest.mark.fast
def test_hidden_caustic_crossing_between_three_image_nodes():
    # Both crossings (theta ≈ 2.8261 and 2.8292) lie in one initial interval.
    mag, info = contour_integral(
        0.6377684602282292 - 0.0009262377497531735j,
        tol=0.01,
        retol=1e-4,
        rho=0.003,
        s=1.57,
        q=4e-6,
        default_strategy=(30, 30, 60, 120),
    )
    assert np.count_nonzero(info.roots_state.Is_create[3]) == 2
    assert not info.error_state.exceed_flag
    assert info.roots_state.ghost_roots_distant.shape == info.roots_state.theta.shape
    # VBMicrolensing agrees at absolute tolerances 1e-6 and 1e-7.
    np.testing.assert_allclose(mag, 2.019982, rtol=1e-4)


@pytest.mark.fast
@pytest.mark.parametrize("create", [-1, 1])
def test_critical_error_uses_two_independent_parabolic_estimates(create):
    # With theta_wave=2 the corrections are -2*create and create.
    # Thus ce1=1.5, ce2=0, ce3=0.2 and ce4=ce1/theta_wave=0.75.
    error, parabola, trapezoid = error_critial(
        0,
        1,
        0,
        create,
        jnp.array([[-create, create]]),
        jnp.array([[6.0, 0.0]]),
        jnp.array([[0.0j, 2.0 + 0.0j]]),
        jnp.array([[-create + 0.0j, create + 3.0j]]),
    )
    np.testing.assert_allclose(error, 2.45, rtol=1e-14)
    np.testing.assert_allclose(parabola, -create / 2, rtol=1e-14)
    assert trapezoid == 0


@pytest.mark.fast
@pytest.mark.parametrize("gap", [0.0, 1e-120])
def test_critical_error_at_vanishing_width(gap):
    # theta_wave = gap. The cubic area underflows before the quadratic ce4.
    error, parabola, _ = error_critial(
        0,
        1,
        0,
        1,
        jnp.array([[-1, 1]]),
        jnp.array([[24.0, 0.0]]),
        jnp.array([[0j, gap + 0j]]),
        jnp.array([[-1.0 + 0j, 1.0 + 0j]]),
    )
    np.testing.assert_allclose(error, 0.5 * gap**2, rtol=1e-14, atol=0)
    assert parabola == 0


@pytest.mark.fast
@pytest.mark.parametrize(
    "zeta, retol, refine",
    [
        (0.7145553 + 0.261392j, 1e-3, True),  # Crossing, peak e4 at 2.72 times budget.
        (0.7145553 + 0.261392j, 4e-3, False),  # Same crossing, now below budget.
        (0.694 + 0.232j, 1e-3, False),  # No crossing, despite e4 at 5.23 times budget.
    ],
)
def test_e4_can_override_absolute_tolerance_only_at_crossings(zeta, retol, refine):
    # A loose absolute tolerance isolates the stopping decision on the first mesh.
    state = contour_init(0.01, 0.9, 0.2, zeta, 1.0, retol, inite=27, n_ite=30)
    errors = state.error.error_hist
    assert np.sum(errors) < state.error.epsilon
    assert np.max(errors) > abs(state.error.mag[0]) * retol / np.sqrt(27 / 2)
    assert bool(cond_fun((state, state))) == refine


@pytest.mark.fast
def test_wedge_theta_derivative_includes_jacobian_denominator():
    z = jnp.array([0.3 + 0.2j, 1.4 + 0.5j, -0.7 + 0.3j])
    theta = jnp.array([0.2, 1.3, 2.8])
    rho, q, s = 0.05, 0.03, 1.2
    _, velocity, derivative = basic_partial(z, theta, rho, q, s)
    # Independent chain rule along the implicit image velocity dz/dtheta.
    _, expected = jax.jvp(
        lambda roots, angles: basic_partial(roots, angles, rho, q, s)[0],
        (z, theta),
        (velocity, jnp.ones_like(theta)),
    )
    np.testing.assert_allclose(derivative, expected, rtol=1e-12, atol=1e-14)
