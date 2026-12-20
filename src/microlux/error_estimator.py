import jax
import jax.numpy as jnp
import numpy as np

from .basic_function import basic_partial, dot_product


def error_ordinary(deXProde2X, de_z, delta_theta, z, parity, de_deXPro_de2X):
    dAp_1 = 1 / 24 * (deXProde2X[0:-1] + deXProde2X[1:]) * delta_theta
    delta_theta_wave = jnp.abs(z[0:-1] - z[1:]) ** 2 / jnp.abs(
        dot_product(de_z[0:-1], de_z[1:])
    )

    dAp_v1 = (
        dAp_1 * delta_theta**2 * parity[0:-1]
    )  # old version of parabolic correction term
    dAp_v2 = (
        1
        / 12
        * (
            (z.real[1:] - z.real[0:-1]) * (de_z.imag[1:] - de_z.imag[0:-1])
            - (z.imag[1:] - z.imag[0:-1]) * (de_z.real[1:] - de_z.real[0:-1])
        )
        * delta_theta
        * parity[0:-1]
    )  # new version of parabolic correction term
    dAp = 0.5 * (dAp_v1 + dAp_v2)
    # dAp = dAp_v1

    # e1=jnp.abs(1/48*jnp.abs(jnp.abs(deXProde2X[0:-1]-jnp.abs(deXProde2X[1:])))*delta_theta**3) # old version
    e1 = jnp.abs(dAp_v1 - dAp_v2) * 0.5
    e2 = 3 / 2 * jnp.abs(dAp_1 * (delta_theta_wave - delta_theta**2))
    e3 = 1 / 10 * jnp.abs(dAp) * delta_theta**2

    de_dAp = (
        1
        / 24
        * (de_deXPro_de2X[0:-1] - de_deXPro_de2X[1:])
        * delta_theta**3
        * parity[0:-1]
    )  # the gradient of the parabolic correction term
    e4 = (
        1 / 10 * jnp.abs(de_dAp)
    )  ## e4 is the error item to estimate the gradient error of the parabolic correction term
    # jax.debug.print('{}',jnp.nansum(e4)))
    e_tot = e1 + e2 + e3 + e4
    return e_tot, dAp, e4


def error_critial(pos_idx, neg_idx, i, create, parity, deXProde2X, z, de_z):
    z_pos, z_neg = z[i, pos_idx], z[i, neg_idx]
    v_pos, v_neg = de_z[i, pos_idx], de_z[i, neg_idx]
    delta_z = z_pos - z_neg
    v_sum = v_pos + v_neg
    speed = jnp.sqrt(jnp.abs(dot_product(v_pos, v_neg)))
    theta_wave = jnp.abs(delta_z) / speed

    # Factor out the common angular width to evaluate ce4 = ce1 / theta_wave
    # even at zero width. See notes/critical-image-refinement.md.
    sign = parity[i, pos_idx]
    delta_D = deXProde2X[i, pos_idx] - deXProde2X[i, neg_idx]
    p1_per_angle = sign * delta_D * theta_wave**2 / 24
    p2_per_angle = sign * (delta_z.real * v_sum.imag - delta_z.imag * v_sum.real) / 12
    dAcP = 0.5 * (p1_per_angle + p2_per_angle) * theta_wave

    ce4 = 0.5 * jnp.abs(p1_per_angle - p2_per_angle)
    ce1 = ce4 * theta_wave
    ce2 = (
        3
        / 2
        * jnp.abs(
            dot_product(delta_z, v_pos - v_neg) - create * 2 * jnp.abs(delta_z) * speed
        )
        * theta_wave
    )
    ce3 = 1 / 10 * jnp.abs(dAcP) * theta_wave**2
    ce_tot = ce1 + ce2 + ce3 + ce4

    trapezoid = 0.5 * (z_pos.imag + z_neg.imag) * delta_z.real
    return ce_tot, jnp.sum(dAcP), trapezoid


def error_sum(Roots_State, rho, q, s, mask=None, *, partials=None, origin=None):
    Is_create = Roots_State.Is_create
    z = Roots_State.roots
    parity = Roots_State.parity
    theta = Roots_State.theta
    if mask is None:
        mask = ~jnp.isnan(z)
    caustic_crossing = (Is_create[3, :] != 0).any()
    if partials is None:
        partials = basic_partial(z, theta, rho, q, s)
    deXProde2X, de_z, de_deXPro_de2X = partials
    deXProde2X = jnp.where(mask, deXProde2X, 0.0)
    de_z = jnp.where(mask, de_z, 0.0)
    de_deXPro_de2X = jnp.where(mask, de_deXPro_de2X, 0.0)

    error_hist = jnp.zeros_like(theta)
    delta_theta = jnp.diff(theta, axis=0)

    mag = jnp.array([0.0])
    e_ord, parab, e4 = error_ordinary(
        deXProde2X, de_z, delta_theta, z, parity, de_deXPro_de2X
    )

    diff_mask = mask[1:] & mask[:-1]
    e_ord = jnp.where(diff_mask, e_ord, 0.0)
    parab = jnp.where(diff_mask, parab, 0.0)

    def edge_moment(a, b, sign, correction):
        # Triangle centroid relative to the source, plus the parabolic cap
        # placed at the midpoint of its chord.
        a, b = a - origin, b - origin
        chord = b - a
        triangle = sign * (a.real * chord.imag - a.imag * chord.real) / 2
        return (a + b) * (triangle / 3 + correction / 2)

    moment = None
    if origin is not None:
        ordinary = edge_moment(z[:-1], z[1:], parity[:-1], parab)
        moment = jnp.sum(jnp.where(diff_mask, ordinary, 0.0))

    e_ord = jnp.sum(e_ord, axis=1)
    parab = jnp.sum(parab)

    error_hist = error_hist.at[1:].set(e_ord[:, None])

    de_z = jnp.where(
        mask, de_z, 10.0
    )  # avoid the nan value in the theta_wave calculation

    def crossing_terms():
        critial_row_idx, critial_pos_idx, critial_neg_idx, create_array = Is_create
        total_num = (create_array != 0).sum()
        result_row_idx = critial_row_idx
        critical_error, dApc, magc = jax.vmap(
            error_critial, in_axes=(0, 0, 0, 0, None, None, None, None)
        )(
            critial_pos_idx,
            critial_neg_idx,
            result_row_idx,
            create_array,
            parity,
            deXProde2X,
            z,
            de_z,
        )
        critical_error = jnp.where(
            jnp.arange(len(critical_error)) < total_num, critical_error, 0.0
        )
        magc = jnp.where(jnp.arange(len(magc)) < total_num, magc, 0.0)
        dApc = jnp.where(jnp.arange(len(dApc)) < total_num, dApc, 0.0)
        critical_hist = (
            jnp.zeros_like(theta)
            .at[(result_row_idx - (create_array - 1) // 2), 0]
            .add(critical_error)
        )
        critical_moment = None
        if origin is not None:
            # Critical connections already follow the traversal direction.
            a = z[result_row_idx, critial_pos_idx]
            b = z[result_row_idx, critial_neg_idx]
            m = edge_moment(a, b, 1, dApc)
            critical_moment = jnp.sum(jnp.where(create_array != 0, m, 0.0))
        # Sum ordinary images per interval before taking the peak. A newly
        # created or destroyed pair has no ordinary segment across the gap.
        e4_peak = jnp.max(jnp.sum(jnp.where(diff_mask, e4, 0.0), axis=1))
        return jnp.sum(magc), jnp.sum(dApc), critical_hist, e4_peak, critical_moment

    mag_c, parab_c, error_hist_c, crossing_e4_peak, critical_moment = jax.lax.cond(
        caustic_crossing,
        crossing_terms,
        lambda: (0.0, 0.0, jnp.zeros_like(theta), 0.0, None if origin is None else 0j),
    )
    mag += mag_c
    parab += parab_c
    error_hist += error_hist_c

    source_area = np.pi * rho**2
    if origin is not None:
        moment = (moment + critical_moment) / source_area
    return error_hist / source_area, mag, parab, crossing_e4_peak / source_area, moment
