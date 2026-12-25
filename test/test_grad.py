import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import pytest
import VBMicrolensing
from matplotlib import gridspec
from microlux import binary_mag, contour_integral, MagnificationInfo, to_lowmass
from microlux.basic_function import get_poly_coff, get_zeta_l, refine_gradient
from microlux.solution import get_real_roots
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.optimize import approx_fprime
from test_util import VBM_light_curve


@pytest.mark.fast
def test_implicit_image_derivative_at_zero_shear():
    # At q = 1, s = 2, the image 1 + i*y maps to 1 + i*v on the symmetry axis.
    # Inverting v = y - y/(1 + y**2) at y = 1 gives
    # y = 1 + h - h**2/4 + 3*h**3/8 + O(h**4), with h = v - 1/2.
    def image_y(v):
        return refine_gradient(1 + 1j * v, 1.0, 2.0, 1.0 + 1j).imag

    third = jax.grad(jax.grad(jax.grad(image_y)))
    assert third(0.5) == pytest.approx(2.25, abs=1e-12)


@pytest.mark.fast
def test_contour_source_curvature():
    def magnification(x):
        # Loose tolerances keep the contour mesh fixed across the difference step.
        mag, _ = contour_integral(
            x + 0.2j,
            tol=1.0,
            retol=1.0,
            rho=0.01,
            s=0.9,
            q=0.2,
            contour_capacities=(60,),
        )
        return jnp.stack((mag, jnp.log(mag)))

    x = 0.62
    step = 1e-5
    first = jax.jit(jax.jacfwd(magnification))
    second = jax.jit(jax.jacfwd(jax.jacfwd(magnification)))
    expected = (first(x + step) - first(x - step)) / (2 * step)
    actual = second(x)
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    np.testing.assert_allclose(actual, expected, rtol=1e-5)


@pytest.mark.fast
@pytest.mark.parametrize(
    "zeta, tol, capacities, counts, exceeded",
    [
        pytest.param(0.62 + 0.2j, 1.0, (30, 60, 120), (27,), False, id="initial"),
        # A crossing that keeps the middle-layer mesh fixed under both FD steps.
        pytest.param(
            0.714 + 0.262j, 1e-3, (30, 60, 120), range(31, 58), False, id="grow"
        ),
        pytest.param(0.7145553 + 0.2613920j, 1e-3, (30,), (27,), True, id="rollback"),
    ],
)
def test_gradient_uses_selected_contour(zeta, tol, capacities, counts, exceeded):
    params = jnp.array([zeta.real, zeta.imag, 0.01, 0.9, 0.2])

    @jax.jit
    def evaluate(params):
        x, y, rho, s, q = params
        mag, info = contour_integral(
            x + 1j * y, tol, tol, rho, s, q, contour_capacities=capacities
        )
        return mag, (
            info.roots_state.sample_num,
            info.error_state.exceed_flag,
            info.error_state.mag[0],
            info.roots_state.theta,
        )

    (mag, (count, flag, info_mag, theta)), reverse = jax.value_and_grad(
        evaluate, has_aux=True
    )(params)
    forward, _ = jax.jacfwd(evaluate, has_aux=True)(params)
    assert np.isfinite(mag) and np.isfinite(info_mag)
    assert np.isfinite(forward).all() and np.isfinite(reverse).all()
    assert bool(flag) == exceeded
    assert int(count) in counts
    assert theta.shape == (capacities[-1], 1)
    assert np.isfinite(theta[:count]).all()
    assert np.isnan(theta[count:]).all()
    np.testing.assert_allclose(mag, info_mag, rtol=1e-12)
    np.testing.assert_allclose(forward, reverse, rtol=1e-7, atol=1e-7)

    # Differentiate actual magnification values independently of the custom JVP.
    # Confirm that both difference steps retain the selected mesh, including
    # the coarse mesh returned after a capacity rollback.
    references = []
    for step in (2.5e-7, 1.25e-7):
        columns = []
        for delta in np.eye(len(params)) * step:
            values = []
            for shifted in (params + delta, params - delta):
                value, (shift_count, shift_flag, _, shift_theta) = evaluate(shifted)
                assert shift_count == count
                assert bool(shift_flag) == exceeded
                np.testing.assert_array_equal(shift_theta, theta)
                values.append(float(value))
            columns.append((values[0] - values[1]) / (2 * step))
        references.append(np.asarray(columns))
    assert np.isfinite(references).all()
    np.testing.assert_allclose(references[0], references[1], rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(reverse, references[1], rtol=1e-4, atol=1e-5)


@pytest.mark.fast
def test_contour_gradient_after_magnification_plateau():
    # Four small changes in magnification used to leave the gradient with
    # the wrong sign near this pair of closely spaced caustic crossings.
    rho = 0.002

    def magnification(x):
        mag, info = contour_integral(
            x - 0.0036660215275389667j,
            tol=0.01,
            retol=1e-4,
            rho=rho,
            s=1.03,
            q=0.22,
            contour_capacities=(30, 60, 120, 240),
        )
        return mag, info.error_state

    grad, error = jax.grad(magnification, has_aux=True)(0.9759608081924669)
    # VBMicrolensing central differences with steps of 1e-5 and 3e-6 in x/rho.
    np.testing.assert_allclose(rho * grad, -47.0516, rtol=1e-2)
    assert error.mag_no_diff > 4
    assert not error.exceed_flag


@pytest.mark.fast
def test_newton_reverse_gradient_with_ghost_images():
    # A near-critical image triggers polishing on a batch with three-image rows.
    theta = jnp.linspace(0.0, 2 * jnp.pi, 27)[:, None]

    def root_sum(params):
        x, y, rho, s, q = params
        zeta = get_zeta_l(rho, to_lowmass(s, q, x + 1j * y), theta)
        m1, m2 = 1 / (1 + q), q / (1 + q)
        coeff = get_poly_coff(zeta, s, m2)
        roots = get_real_roots(
            coeff, zeta, theta, s, m1, m2, jnp.arange(theta.shape[0])
        )[0]
        return jnp.nansum(roots.real), jnp.isfinite(roots).sum(axis=1)

    params = jnp.array([0.37338797978027, 0.0, 0.01, 0.9, 0.2])
    grad, counts = jax.jit(jax.grad(root_sum, has_aux=True))(params)
    assert np.any(counts == 3) and np.any(counts == 5)
    assert np.isfinite(grad).all()


@pytest.mark.fast
def test_transverse_gradient_near_axial_cusp():
    # The limb misses the axial cusp by 1e-4 source radii. Reflection
    # symmetry makes magnification even in y despite the nearby folds.
    s, q = 0.9, 0.2

    def magnification(y):
        source = 0.37338797978027 + 1j * y
        mag, info = contour_integral(
            to_lowmass(s, q, source),
            tol=0.01,
            retol=0.001,
            rho=0.01,
            s=s,
            q=q,
            contour_capacities=(30, 60, 120, 240, 480),
        )
        return mag, info.error_state.exceed_flag

    grad, exceeded = jax.grad(magnification, has_aux=True)(0.0)
    assert not exceeded
    np.testing.assert_allclose(grad, 0.0, atol=1e-4)


@pytest.mark.fast
def test_separation_gradient_at_critical_connection():
    # KB230598, epoch 6452. Hold the source fixed in the center-of-mass
    # frame when varying the separation across s=1.
    source = 0.06386235435811816 + 0.024265819422147165j
    q = 10**-2.6

    def magnification(log_s):
        s = 10**log_s
        mag, info = contour_integral(
            to_lowmass(s, q, source),
            tol=0.01,
            retol=1e-4,
            rho=10**-3.4,
            s=s,
            q=q,
            contour_capacities=(30, 60, 120, 240),
        )
        return mag, info.error_state.exceed_flag

    grad, exceeded = jax.grad(magnification, has_aux=True)(0.0)
    assert not exceeded
    # VBMicrolensing central differences at steps 3e-7 and 1e-7 in log10(s).
    # The absolute tolerance alone stops while peak ordinary e4 is still too large.
    np.testing.assert_allclose(grad, 40723.381, rtol=1e-4)


@pytest.mark.fast
def test_gradients_near_caustic_without_crossing():
    # These source boundaries have no image creation/destruction. Gating e4 on
    # crossing nevertheless left t0 and alpha derivatives with the wrong sign.
    params = np.array([8280.0, 0.1, 40.0, 0.01, 0.2, 0.9, 60.0])
    times = params[0] + np.array([-2.32, -2.314])

    def evaluate(p):
        mag, info = binary_mag(*p, times, tol=1e-3, retol=1e-3, return_info=True)
        return mag, (mag, info)

    vbm = VBMicrolensing.VBMicrolensing()
    vbm.Tol, vbm.RelTol = 1e-10, 1e-12

    def reference(p):
        t0, u0, te, rho, q, s, alpha_deg = p
        values = [
            np.log(s),
            np.log(q),
            u0,
            np.pi + np.deg2rad(alpha_deg),
            np.log(rho),
            np.log(te),
            t0,
        ]
        return np.asarray(vbm.BinaryLightCurve(values, times.tolist())[0])

    # Check finite-difference convergence independently of the AD result.
    steps = np.array([1e-3, 2.5e-5, 1e-3, 2.5e-6, 5e-5, 5e-5, 2.5e-3]) / 32
    references = []
    for scale in (1.0, 0.5):
        columns = []
        for delta in np.diag(steps * scale):
            step = delta.sum()
            columns.append(
                (reference(params + delta) - reference(params - delta)) / (2 * step)
            )
        references.append(np.column_stack(columns))
    assert np.isfinite(references).all()
    np.testing.assert_allclose(references[0], references[1], rtol=1e-4, atol=1e-7)
    reference_mag = reference(params)
    assert np.isfinite(reference_mag).all()

    # Both AD modes share the same independent finite-difference reference.
    for differentiate in (jax.jacfwd, jax.jacrev):
        gradient, (mag, info) = jax.jit(differentiate(evaluate, has_aux=True))(
            jnp.asarray(params)
        )
        assert isinstance(info, MagnificationInfo)
        assert np.isfinite(mag).all() and np.isfinite(gradient).all()
        count = info.roots_state.sample_num
        creates = info.roots_state.Is_create
        exceeded = info.error_state.exceed_flag
        assert np.all(np.asarray(count) > 0)  # Exercise contour integration.
        assert not np.asarray(creates)[:, 3, :].any()
        assert not np.asarray(exceeded).any()
        np.testing.assert_allclose(mag, reference_mag, rtol=1e-3, atol=1e-3)
        np.testing.assert_allclose(gradient, references[1], rtol=2e-2, atol=2e-4)


def grad_test(t_0, u_0, t_E, rho, q, s, alpha_deg, times, retol, tol):
    vbbl_fun = lambda x: VBM_light_curve(
        x[0], x[1], x[2], x[3], x[4], x[5], x[6], times, retol, tol
    )
    grad_scipy = approx_fprime(
        [t_0, u_0, t_E, rho, q, s, alpha_deg],
        vbbl_fun,
    )

    grad_fun = jax.jacfwd(binary_mag, argnums=(0, 1, 2, 3, 4, 5, 6))
    jacobian = jnp.array(
        grad_fun(t_0, u_0, t_E, rho, q, s, alpha_deg, times, tol, retol)
    )
    name = ["t_0", "u_0", "t_E", r"\rho", "q", "s", r"\alpha"]

    # grad_caustic = jax.jit(jax.jacfwd(caustic_fun,argnums=0))
    # jacobian_caustic = jnp.array(grad_caustic([t_0,u_0,t_E,rho,q,s,alpha_deg],times))

    gc = gridspec.GridSpec(8, 1, height_ratios=[3, 1, 1, 1, 1, 1, 1, 1])
    plt.figure(figsize=(10, 8))
    # fig = plt.figure(figsize=(8,6))
    # gc = gridspec.GridSpec(2, 1,height_ratios=[1,1])
    mag = binary_mag(t_0, u_0, t_E, rho, q, s, alpha_deg, times, retol, retol)
    mag_vbl = np.array(
        VBM_light_curve(t_0, u_0, t_E, rho, q, s, alpha_deg, times, retol)
    )
    # mag_caustic = caustic_fun([t_0,u_0,t_E,rho,q,s,alpha_deg],times)

    ax = plt.subplot(gc[0])
    ax_traj = inset_axes(
        ax,
        width="20%",
        height="50%",
        loc="upper left",
        bbox_to_anchor=(0.1, 0, 1, 1),
        bbox_transform=ax.transAxes,
    )

    from test_util import get_caustics

    caustic_x, caustic_y = get_caustics(q, s)
    ax_traj.scatter(caustic_x, caustic_y, s=0.5, c="black")
    ax_traj.axis("equal")
    trajectory = (times - t_0) / t_E * np.exp(1j * alpha) + 1j * u_0 * np.exp(
        1j * alpha
    )
    ax_traj.plot(trajectory.real, trajectory.imag, c="black")

    ax.plot(mag_vbl, label="finite diff")
    ax.plot(mag, label="auto diff")
    # ax.plot(mag_caustic,label='caustic')

    ax.set_ylabel("A(t)", rotation=0, labelpad=10)
    ax.legend()
    # ax.set_yscale('symlog')
    print("max error microlux=", np.max(np.abs(mag - mag_vbl)))
    # print('max error caustic=',np.max(np.abs(mag_vbl-mag_caustic)))

    def format_func(value, tick_number):
        if np.abs(value) > 1e-2:
            # 只在10的偶数次方显示刻度标签
            if int(np.log10(np.abs(value))) % 2 == 0:
                if value > 0:
                    sign = ""
                else:
                    sign = "-"
                return f"${sign}10^{{{int(np.log10(np.abs(value)))}}}$"
        else:
            return ""

    for i in range(jacobian.shape[0]):
        ax_i = plt.subplot(gc[i + 1], sharex=ax)
        ax_i.plot(grad_scipy[:, i])
        ax_i.plot(jacobian[i, :])
        # ax_i.plot(jacobian_caustic[i,:])
        # ax_i.plot(grad_scipy[:,i]-jacobian[i,:])
        ax_i.set_ylabel(
            rf"$ \frac{{\partial A(t) }} {{\partial {name[i]}}} $",
            rotation=0,
            labelpad=10,
        )
        # res = np.sqrt(np.sum((grad_scipy[:,i]-jacobian[i,:])**2))
        # print(f'{name[i]} erro jax and vbblr={res}')

        # res_caustic = np.sqrt(np.sum((grad_scipy[:,i]-jacobian_caustic[i,:])**2))
        # print(f'{name[i]} error caustic and vbbl={res_caustic}')

        # res_caustic = np.sqrt(np.sum((jacobian[i,:]-jacobian_caustic[i,:])**2))
        # print(f'{name[i]} error caustic and microlux={res_caustic}')
        ax_i.set_yscale("symlog", base=10)
    plt.savefig("test_grad.png")


if __name__ == "__main__":
    b = 0.1
    t_0 = 8280.0
    t_E = 40.0
    alphadeg = 60.0
    q = 0.2
    s = 0.9
    rho = 10 ** (-2)
    tol = 1e-3
    retol = 1e-3
    trajectory_n = 2000
    alpha = alphadeg * 2 * jnp.pi / 360
    # times=jnp.linspace(t_0-1.*t_E,t_0+1*t_E,trajectory_n)
    times = jnp.linspace(8260, 8320, trajectory_n)[250:1000]

    grad_fun = jax.jacfwd(binary_mag, argnums=(0, 1, 2, 3, 4, 5, 6))
    grad_fun = jax.jit(grad_fun)

    grad_test(t_0, b, t_E, rho, q, s, alphadeg, times, retol, tol)
