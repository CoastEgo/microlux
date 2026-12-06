import jax.numpy as jnp
import numpy as np
import pytest
from microlux import contour_integral, extended_light_curve
from microlux.basic_function import to_lowmass
from microlux.limb_darkening import LinearLimbDarkening


@pytest.mark.fast
def test_limb_darkening_reports_inner_annulus_overflow():
    # An inner annulus exhausts its contour capacity while the outermost fits.
    trajectory = jnp.array([-0.007066376784505021 - 0.00021974509502707267j])
    s, q, rho = 1.0, 0.01, 0.001
    strategy = (30, 30, 60, 120, 240, 480)
    radius = rho * jnp.sqrt(jnp.arange(1, 11) / 10)
    flags = []
    for r in radius:
        _, state = contour_integral(
            to_lowmass(s, q, trajectory[0]), 0.01, 0.001, r, s, q, strategy
        )
        flags.append(bool(state[-1].exceed_flag))
    assert any(flags[:-1]) and not flags[-1]
    limb_darkening = LinearLimbDarkening(0.5)
    _, info = extended_light_curve(
        trajectory,
        s,
        q,
        rho,
        default_strategy=strategy,
        limb_darkening=limb_darkening,
        return_info=True,
    )
    assert bool(info[-1].exceed_flag[0])
    # Other diagnostics retain the outermost radius and its contour mesh.
    np.testing.assert_array_equal(info[1], np.array([rho]))
    np.testing.assert_array_equal(info[-2].sample_num, np.array([state[-2].sample_num]))
