import jax
import jax.numpy as jnp
import numpy as np
import pytest
from microlux.basic_function import basic_partial
from microlux.error_estimator import error_critial


@pytest.mark.fast
@pytest.mark.parametrize("create", [-1, 1])
def test_critical_error_uses_two_independent_parabolic_estimates(create):
    # Unit separation and opposite unit velocities give theta_wave=1 and ce2=0.
    # The two parabolic estimates are -create and 0, so ce1=1/2, ce3=1/20.
    error, parabola, trapezoid = error_critial(
        0,
        1,
        0,
        create,
        jnp.array([[-create, create]]),
        jnp.array([[24.0, 0.0]]),
        jnp.array([[0.0j, 1.0 + 0.0j]]),
        jnp.array([[-create + 0.0j, create + 0.0j]]),
    )
    np.testing.assert_allclose(error, 0.55, rtol=1e-14)
    np.testing.assert_allclose(parabola, -create / 2, rtol=1e-14)
    assert trapezoid == 0


@pytest.mark.fast
def test_wedge_theta_derivative_includes_jacobian_denominator():
    z = jnp.array([0.3 + 0.2j, 1.4 + 0.5j, -0.7 + 0.3j])
    theta = jnp.array([0.2, 1.3, 2.8])
    rho, q, s = 0.05, 0.03, 1.2
    _, velocity, derivative = basic_partial(z, theta, rho, q, s, True)
    # Independent chain rule along the implicit image velocity dz/dtheta.
    _, expected = jax.jvp(
        lambda roots, angles: basic_partial(roots, angles, rho, q, s, True)[0],
        (z, theta),
        (velocity, jnp.ones_like(theta)),
    )
    np.testing.assert_allclose(derivative, expected, rtol=1e-12, atol=1e-14)
