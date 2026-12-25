import jax
import jax.numpy as jnp
import numpy as np
import pytest
from microlux import contour_integral, countour, MagnificationInfo, solution
from microlux.basic_function import basic_partial, get_zeta_l
from microlux.countour import (
    _expand_contour_state,
    cond_fun,
    contour_init,
    while_body_fun,
)


def assert_cached_partials(state):
    expected = jax.jit(basic_partial)(
        state.roots.roots, state.roots.theta, state.rho, state.q, state.s
    )
    for cached, fresh in zip(state.node_partials, expected):
        np.testing.assert_array_equal(np.isfinite(cached), np.isfinite(fresh))
        np.testing.assert_allclose(
            cached, fresh, rtol=1e-10, atol=1e-12, equal_nan=True
        )


def force_deleted_angle(monkeypatch, index):
    # Exercise the actual compaction helper deterministically without relying
    # on a rare platform-dependent root/parity failure.
    original = solution._compact_rows

    def compact(remove, ambiguous, *rows):
        return original(
            remove.at[index].set(True), ambiguous.at[index].set(True), *rows
        )

    monkeypatch.setattr(solution, "_compact_rows", compact)


@pytest.mark.fast
@pytest.mark.parametrize("drop_first", [False, True])
def test_initial_contour_reuses_first_images(monkeypatch, drop_first):
    if drop_first:
        force_deleted_angle(monkeypatch, 0)

    # Trace locally so a patched solver cannot affect other cached calls.
    @jax.jit
    def initialize(zeta):
        return contour_init.__wrapped__(0.01, 0.9, 0.2, zeta, 0.01, inite=9, n_ite=20)

    state = initialize(2.0 + 0.5j)
    mesh = state.roots
    last = 7 if drop_first else 8
    assert int(mesh.sample_num) == last + 1
    assert int(state.error.outloop) == int(drop_first)
    assert mesh.theta[0, 0] == (jnp.pi / 4 if drop_first else 0.0)
    assert mesh.theta[last, 0] == mesh.theta[0, 0] + 2 * jnp.pi
    assert np.isnan(mesh.theta[last + 1 :]).all()
    # Image matching may permute the columns over one full turn.
    start, end = np.argsort(np.asarray(mesh.roots)[[0, last]], axis=1)
    for field in (mesh.roots, mesh.parity):
        np.testing.assert_array_equal(field[0, start], field[last, end])
    np.testing.assert_array_equal(
        mesh.ghost_roots_distant[0], mesh.ghost_roots_distant[last]
    )
    assert_cached_partials(state)


@pytest.mark.fast
@pytest.mark.parametrize(
    "scores",
    [
        [2, 8, 3, 6, 4, 9, 5, 7],
        # Four ties at the cutoff must not displace the last, largest error.
        [2, 5, 3, 5, 4, 5, 5, 9],
    ],
)
def test_refinement_prioritizes_largest_errors_in_angular_order(scores):
    state = contour_init(0.01, 0.9, 0.2, 2.0 + 0.5j, 0.01, inite=9, n_ite=20)
    # All eight intervals exceed the threshold, but this layer can select four.
    budget = state.error.mag[0] * state.error.epsilon_rel / jnp.sqrt(9 / 2)
    errors = jnp.array(scores) * budget
    hist = jnp.zeros_like(state.error.error_hist).at[1:9, 0].set(errors)
    state = state._replace(error=state.error._replace(error_hist=hist))

    step = jax.jit(while_body_fun)
    refined, _ = step(state)
    angles = np.asarray(refined.roots.theta[: refined.roots.sample_num, 0])
    assert np.all(np.diff(angles) > 0)
    original = np.searchsorted(angles, state.roots.theta[:9, 0])
    np.testing.assert_array_equal(np.diff(original) > 1, [False, True] * 4)
    assert_cached_partials(refined)


@pytest.mark.fast
@pytest.mark.parametrize(
    "capacities, error, message",
    [
        ((), ValueError, "nonempty"),
        ((6,), ValueError, "at least 7"),
        ((30, 60, 60), ValueError, "strictly increasing"),
        ((30, 60, 48), ValueError, "strictly increasing"),
        ((30, 60.5), TypeError, "integers"),
    ],
)
def test_invalid_contour_capacities(capacities, error, message):
    with pytest.raises(error, match=f"contour_capacities.*{message}"):
        contour_integral(
            0.7 + 0.2j, 0.01, 0.001, 0.01, 0.9, 0.2, contour_capacities=capacities
        )


@pytest.mark.fast
def test_custom_capacities_trace_each_refinement_layer(monkeypatch):
    capacities = []

    def record_step(state):
        capacities.append(len(state.roots.theta))
        return while_body_fun(state)

    monkeypatch.setattr(countour, "while_body_fun", record_step)
    # Trace the patched loop even if this schedule is already in the JIT cache.
    jax.eval_shape(
        lambda z: contour_integral.__wrapped__(
            z, 0.01, 0.001, 0.01, 0.9, 0.2, contour_capacities=(30, 48, 80, 140, 240)
        ),
        0.7 + 0.2j,
    )
    assert capacities == [48, 80, 140, 240]


@pytest.mark.fast
def test_node_cache_follows_growth_and_capacity_rollback():
    rho, s, q, zeta = 0.01, 0.9, 0.2, 0.7145553 + 0.2613920j
    initial = contour_init(rho, s, q, zeta, 1e-3, 1e-3, inite=27, n_ite=30)
    assert_cached_partials(initial)
    step = jax.jit(while_body_fun)
    saved, requested = step(initial)
    assert requested >= 28  # This layer cannot fit the new nodes.
    for original, rollback in zip(jax.tree.leaves(initial), jax.tree.leaves(saved)):
        np.testing.assert_array_equal(original, rollback)
    assert_cached_partials(saved)

    current = _expand_contour_state(saved, 90)
    assert_cached_partials(current)
    steps = 0
    while bool(cond_fun(current)):
        current, _ = step(current)
        assert_cached_partials(current)
        steps += 1
        assert steps < 20
    assert 27 < current.roots.sample_num < 118

    # The public result rolls back as a whole and never exposes the cache.
    with pytest.warns(UserWarning, match=rf"{int(requested)} vs 28"):
        mag, info = jax.block_until_ready(
            contour_integral(zeta, 1e-3, 1e-3, rho, s, q, contour_capacities=(30,))
        )
    assert isinstance(info, MagnificationInfo)
    assert len(info) == 6
    assert bool(info.error_state.exceed_flag)
    np.testing.assert_array_equal(info.roots_state.roots, initial.roots.roots)
    np.testing.assert_allclose(mag, initial.error.mag[0], rtol=1e-12)


@pytest.mark.fast
@pytest.mark.parametrize("delete_new_point", [False, True])
def test_node_cache_follows_insert_delete_and_image_permutations(
    monkeypatch, delete_new_point
):
    rho, s, q, zeta = 0.01, 0.9, 0.2, 0.7145553 + 0.2613920j
    state = contour_init(rho, s, q, zeta, 0.01, inite=27, n_ite=120)
    idx = jnp.array([2, 7, 18] + [-1] * 57)
    theta = state.roots.theta
    new_theta = jnp.where(idx[:, None] >= 0, (theta[idx - 1] + theta[idx]) / 2, jnp.nan)
    original_sort = solution.get_sorted_roots

    def permute_images(*args):
        indices, flags = original_sort(*args)
        # Change old as well as inserted image columns. Cached derivatives must
        # still agree with an independent evaluation on the resulting roots.
        order = jnp.where(
            jnp.arange(len(indices))[:, None] % 2 == 0,
            jnp.array([2, 4, 0, 3, 1]),
            jnp.array([1, 0, 3, 4, 2]),
        )
        return jnp.take_along_axis(indices, order, axis=1), flags

    if delete_new_point:
        force_deleted_angle(monkeypatch, 1)
    monkeypatch.setattr(solution, "get_sorted_roots", permute_images)

    @jax.jit
    def insert(*args):
        return solution.add_points(*args)

    roots, partials, _, outloop = insert(
        idx,
        get_zeta_l(rho, zeta, new_theta),
        new_theta,
        state.roots,
        state.node_partials,
        rho,
        s,
        q,
    )
    assert int(roots.sample_num) == 27 + 3 - int(delete_new_point)
    assert int(outloop) == int(delete_new_point)
    assert_cached_partials(state._replace(roots=roots, node_partials=partials))


@pytest.mark.fast
def test_tiled_image_solver_preserves_sequential_warm_starts():
    s, q, rho = 0.9, 0.2, 0.01
    # Restarting the solver at a block boundary changes image order here.
    center = 0.65 + 0.15j
    idx = jnp.arange(25)
    angles = jnp.linspace(0.1, 6.0, len(idx))[:, None]
    sequential = jax.jit(solution.get_real_roots)
    solve = jax.jit(solution._solve_new_points)
    # End on a block boundary, in a partial block, or at the last buffer row.
    for n in (8, 17, 25):
        theta = jnp.where(idx[:, None] < n, angles, jnp.nan)
        zeta = get_zeta_l(rho, center, theta)
        coeff = solution.get_poly_coff(zeta, s, q / (1 + q))
        roots, parity, ghost, removed, *_ = sequential(
            coeff, zeta, theta, s, 1 / (1 + q), q / (1 + q), idx
        )
        images, cache, _, _, dropped = solve(idx, zeta, theta, rho, s, q)
        assert dropped == removed == 0
        expected = basic_partial(roots, theta, rho, q, s)
        for a, b in zip((*images, *cache), (roots, parity, ghost, *expected)):
            np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-11, equal_nan=True)


@pytest.mark.fast
def test_full_batch_compacts_all_failed_rows_on_one_ambiguity():
    # Only the last failure is ambiguous. Both rows must be removed.
    n = 16
    row = jnp.arange(n)
    remove = (row == 6) | (row == 15)
    ambiguous = row == 15
    theta = row[:, None].astype(float)
    images = (theta + 1j, theta + 2, theta + 3)
    partials = (theta + 4, theta + 5j, theta + 6)
    roots, cache, angles, idx, dropped = jax.jit(solution._compact_rows)(
        remove, ambiguous, images, partials, theta, row
    )
    assert dropped == 2
    np.testing.assert_array_equal(idx[:-2], row[~remove])
    np.testing.assert_array_equal(idx[-2:], [-1, -1])
    for actual, original in zip((*roots, *cache, angles), (*images, *partials, theta)):
        np.testing.assert_array_equal(actual[:-2], original[~remove])
        assert np.isnan(actual[-2:]).all()
