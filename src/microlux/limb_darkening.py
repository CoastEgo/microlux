import abc
import warnings
from typing import NamedTuple

import jax
from jax import lax, numpy as jnp

from .utils import LimbDarkeningInfo


class AbstractLimbDarkening:
    """

    Abstract class for limb darkening model. The limb darkening model should have two methods:
    - profile: the limb darkening profile at a given radius. This should be normalized with the average intensity = 1
    - cumulative_profile: the cumulative limb darkening profile at a given radius integrated from the center to the r
    """

    @abc.abstractmethod
    def profile(self, r: jnp.ndarray) -> jnp.ndarray:
        pass

    @abc.abstractmethod
    def cumulative_profile(self, r: jnp.ndarray) -> jnp.ndarray:
        pass


class LinearLimbDarkening(AbstractLimbDarkening):
    """Linear surface brightness normalized to unit mean intensity.

    At fractional radius `r`, let `mu = sqrt(1 - r**2)`. The intensity is
    `(1 - a * (1 - mu)) / (1 - a / 3)`. The equivalent microlensing
    coefficient is `Gamma = 2 * a / (3 - a)`.

    Args:
        a (float): Linear coefficient in the intensity law, typically between
            zero (uniform) and one (zero intensity at the limb).

    Reuse the same profile object across calls to
    [`microlux.extended_light_curve`][] or [`microlux.extended_astrometry`][].
    The profile is a static JIT argument.
    """

    a: float

    def __init__(self, a: float):
        self.a = a

    def profile(self, r: jnp.ndarray) -> jnp.ndarray:
        """Return the normalized intensity at fractional radius `r`."""
        return 1 / (1 - self.a / 3) * (1 - self.a * (1 - jnp.sqrt(1 - r**2)))

    def cumulative_profile(self, r: jnp.ndarray) -> jnp.ndarray:
        """Return the fraction of unlensed flux within fractional radius `r`."""
        mu = jnp.sqrt(1 - r**2)

        res = (self.a * (mu**2 - 2 / 3 * mu**3) - mu**2) / (1 - self.a / 3) + 1
        return res


def _caustic_radii(position, rho, s, q):
    """Radii of Wang (2026) reference points, in the low-mass frame."""
    position, rho, s, q = lax.stop_gradient((position, rho, s, q))
    # Critical curve at phase pi, with the secondary at zero (Eqs. 21-23).
    m = q / (1 + q)
    z = jnp.roots(
        jnp.array([1.0, -2 * s, 1 + s * s, -2 * m * s, m * s * s]), strip_zeros=False
    )
    caustics = z - jnp.conj(m / z + (1 - m) / (z - s))
    return jnp.abs(caustics - position) / rho


def _spline_rule(x, mag, crossings, caustics):
    """Integrate the clamped cubic spline and score intervals for bisection."""
    h = jnp.diff(x)
    r = jnp.where(x == 1, 0.0, jnp.cos(jnp.pi / 2 * x))
    weight = r**3
    # Subtracting the uniform level keeps the estimator zero for a flat A(r).
    inv_h = 1 / jnp.where(h > 0, h, 1.0)
    slope = jnp.diff(weight * (mag - mag[0])) * inv_h
    left = jnp.pad(h, (1, 0))
    right = jnp.pad(h, (0, 1))
    diagonal = jnp.where(left + right > 0, 2 * (left + right), 1.0)
    # Half the second derivatives of the spline. Both endpoint slopes vanish.
    # Solve the same symmetric system for the integral weights so even the
    # moment and all derivatives use the same frozen linear combination.
    rhs = jnp.stack(
        [3 * jnp.diff(slope, prepend=0.0, append=0.0), (left**3 + right**3) / 4], axis=1
    )
    curvature, adjoint = lax.linalg.tridiagonal_solve(left, diagonal, right, rhs).T
    correction = jnp.diff(adjoint) * inv_h
    coeff = weight * (
        (left + right) * 0.5 - jnp.diff(correction, prepend=0.0, append=0.0)
    )
    coeff = coeff / coeff.sum()

    # Use the change in curvature on smooth intervals. At a change of image
    # topology add the trapezoidal error scale h^3 rms(f'')/12 of the spline.
    c0, c1 = curvature[:-1], curvature[1:]
    jump = crossings[1:] != crossings[:-1]
    rms = jnp.hypot(c0, c1) / jnp.sqrt(2.0)
    scale = jnp.abs(c1 - c0) / 24 + jnp.where(jump, rms / 6, 0.0)
    error = (3 * jnp.pi / 4) * h**3 * scale

    # A caustic can fit entirely between two non-crossing contours. Bound
    # this interval using monotonicity of the image area in mu, not angle.
    hidden = (
        (crossings[:-1] == 0)
        & (crossings[1:] == 0)
        & jnp.any((caustics >= r[1:, None]) & (caustics < r[:-1, None]), axis=1)
    )
    bound = 1.5 * jnp.abs(jnp.diff(mag * r**2)) * jnp.diff(jnp.sin(jnp.pi / 2 * x))
    return coeff, error + jnp.where(hidden, bound, 0.0)


class _Mesh(NamedTuple):
    x: jax.Array
    mag: jax.Array
    crossings: jax.Array
    order: jax.Array


def _warn_radial_capacity(converged):
    # Under vmap, both branches of a conditional can run.
    if not converged:
        warnings.warn(
            "Adaptive limb darkening exhausted its radial budget. Increase max_ld_evaluations."
        )


def _adaptive_disks(
    disk, gamma, rho, point_mag, caustics, tol, retol, limit, outer, *, astrometry
):
    """Wang (2026), Eq. 7, with mu = sin(pi*x/2), r/rho = cos(pi*x/2).

    The resulting integrand is (3*pi/4)*cos(pi*x/2)**3 times the disk
    magnification. The center endpoint is zero and needs no contour solve.
    A bounded scan keeps a single disk call site and supports reverse mode.
    """
    if limit < 4:
        raise ValueError("max_ld_evaluations must be at least 4")
    size = limit + 1
    mesh = _Mesh(
        jnp.ones(size),
        jnp.zeros(size),
        jnp.zeros(size, int),
        jnp.zeros(size, int),
    )
    rows = jnp.arange(size)
    start = LimbDarkeningInfo(0, jnp.inf, 0.0, False, False)
    first_weights = jnp.zeros(size).at[:2].set(jnp.array([0.6, 0.4]))
    # dA/da still needs the disk contrast when Gamma vanishes. Resolve at
    # least the mesh for a=0.5 (Gamma=0.4), including the inner contours.
    # Only the controller uses this floor. The flux and moment use true Gamma.
    strength = lax.stop_gradient(jnp.maximum(jnp.abs(gamma), 0.4))

    def evaluate(state):
        mesh, index, _, diag, outer = state
        n = diag.n_evaluations + 1
        x = jnp.where(n == 1, 0.0, (mesh.x[index - 1] + mesh.x[index]) * 0.5)
        fraction = jnp.cos(jnp.pi / 2 * x)
        # The full disk keeps the caller's tolerances. Inner disks contribute
        # through gamma*r^3, so relax their tolerances by at most a factor of 8.
        scale = 1.0 / jnp.clip(strength * fraction**3, 0.125, 1.0)
        result, info = disk(rho * fraction, jnp.where(n == 1, 1.0, scale))
        a = result[0] if astrometry else result
        cross = jnp.count_nonzero(info.roots_state.Is_create[3])
        overflow = diag.contour_exceeded | info.error_state.exceed_flag
        if outer is not None:
            outer = lax.cond(n == 1, lambda: info, lambda: outer)

        def insert(previous, value):
            return jnp.where(rows == index, value, previous[rows - (rows > index)])

        # Keep differentiable results in evaluation order. Only the stopped
        # controller needs sorted samples, so reverse mode avoids replaying
        # each insertion and saving a full permutation for every disk.
        sample = _Mesh(x, lax.stop_gradient(a), cross, n - 1)
        mesh = jax.tree.map(insert, mesh, sample)
        mag = mesh.mag

        def initial():
            # A two-disk rule exact for A linear in squared radius. The center
            # point is used only to check the curvature, never in the flux.
            second = jnp.abs(mag[0] - 2 * mag[1] + point_mag)
            estimate = 0.2 * jnp.maximum(second, jnp.abs(mag[0] - point_mag) / 3)
            safe = (
                (n == 2)
                & ~jnp.any(mesh.crossings)
                & ~jnp.any(caustics <= 1)
                & jnp.isfinite(estimate)
            )
            return (
                jnp.where(n == 3, 3, 1),
                first_weights,
                jnp.where(safe, estimate, jnp.inf),
            )

        def refine():
            weights, errors = _spline_rule(mesh.x, mag, mesh.crossings, caustics)
            return jnp.argmax(errors) + 1, weights, jnp.sum(errors)

        index, weights, error = lax.cond(n < 4, initial, refine)
        error = jnp.where(jnp.isfinite(error), strength * error, jnp.inf)
        target = jnp.where(retol > 0, retol * jnp.abs(mag[0]), tol)
        diag = LimbDarkeningInfo(n, error, target, error <= target, overflow)
        return (mesh, index, weights, diag, outer), result

    def step(state, _):
        zero = (0.0, 0.0j) if astrometry else 0.0
        return lax.cond(state[3].converged, lambda x: (x, zero), evaluate, state)

    state = (mesh, 0, first_weights, start, outer)
    (mesh, _, weights, diag, outer), disks = lax.scan(step, state, None, length=limit)
    lax.cond(
        ~diag.converged,
        lambda: jax.debug.callback(_warn_radial_capacity, diag.converged),
        lambda: None,
    )
    if outer is not None:
        error = outer.error_state._replace(
            exceed_flag=diag.contour_exceeded | ~diag.converged, limb_darkening=diag
        )
        outer = outer._replace(error_state=error)

    def combine(values):
        return values[0] + gamma * jnp.dot(weights, values[mesh.order] - values[0])

    return jax.tree.map(combine, disks), outer


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    r = jnp.linspace(0, 1, 100)
    ld = LinearLimbDarkening(1)
    plt.plot(r, ld.profile(r) / ld.cumulative_profile(1), label="limb fun")
    plt.plot(r, ld.cumulative_profile(r), label="cumulative limb fun")
    plt.legend()
    plt.show()
