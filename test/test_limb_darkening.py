import jax
import jax.numpy as jnp
import numpy as np
import pytest
from microlux import (
    contour_integral,
    extended_astrometry,
    extended_light_curve,
    MagnificationInfo,
)
from microlux.basic_function import to_centroid, to_lowmass
from microlux.limb_darkening import LinearLimbDarkening


@pytest.mark.fast
def test_limb_darkening_reports_inner_annulus_overflow():
    # An inner annulus exhausts its contour capacity while the outermost fits.
    trajectory = jnp.array([-0.007066376784505021 - 0.00021974509502707267j])
    s, q, rho = 1.0, 0.01, 0.001
    strategy = (30, 30, 60, 120, 240)
    radius = rho * jnp.sqrt(jnp.arange(1, 11) / 10)
    flags = []
    for r in radius:
        _, state = contour_integral(
            to_lowmass(s, q, trajectory[0]), 0.01, 0.001, r, s, q, strategy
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
                default_strategy=strategy,
                limb_darkening=LinearLimbDarkening(0.5),
                return_info=True,
            )
            info = jax.block_until_ready(result)[-1]
        assert bool(info.error_state.exceed_flag[0])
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
