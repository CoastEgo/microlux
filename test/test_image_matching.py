import jax
import jax.numpy as jnp
import numpy as np
import pytest
from microlux.basic_function import get_parity, get_poly_coff
from microlux.linear_sum_assignment import find_nearest
from microlux.solution import _match_initial, get_real_roots, get_sorted_roots
from scipy.optimize import linear_sum_assignment


@pytest.mark.fast
@pytest.mark.parametrize("old_count,new_count", [(3, 3), (3, 5), (5, 3), (5, 5)])
def test_image_matching_minimizes_total_cost(old_count, new_count):
    rng = np.random.default_rng(42)
    old = rng.normal(size=(32, 5)) + 1j * rng.normal(size=(32, 5))
    new = rng.normal(size=(32, 5)) + 1j * rng.normal(size=(32, 5))
    old_parity = np.full((32, 5), np.nan)
    new_parity = np.full((32, 5), np.nan)
    for roots, parity, count in (
        (old, old_parity, old_count),
        (new, new_parity, new_count),
    ):
        roots[:, count:] = np.nan
        parity[:, :count] = [1] * ((count - 1) // 2) + [-1] * ((count + 1) // 2)
        # Put missing images in arbitrary slots, including before real images.
        for i in range(len(roots)):
            order = rng.permutation(5)
            roots[i] = roots[i, order]
            parity[i] = parity[i, order]

    result = np.asarray(
        jax.jit(jax.vmap(find_nearest))(old, old_parity, new, new_parity)
    )
    cost = np.abs(new[:, None, :] - old[:, :, None]) + 5 * np.abs(
        new_parity[:, None, :] - old_parity[:, :, None]
    )
    cost = np.where(np.isnan(cost), 100, cost)
    for matrix, columns in zip(cost, result):
        rows, expected = linear_sum_assignment(matrix)
        np.testing.assert_array_equal(np.sort(columns), np.arange(5))
        # Dummy-image ties can change labels without changing the optimum.
        np.testing.assert_allclose(
            matrix[np.arange(5), columns].sum(),
            matrix[rows, expected].sum(),
            rtol=0,
            atol=1e-12,
        )


@pytest.mark.fast
def test_image_matching_resolves_small_gap_with_nan_padding():
    # The swap saves 2**-49 in physical-image cost. Adding the two dummy costs
    # of 100 before comparing permutations rounds that gap away in float64.
    old = jnp.array([10, 0, 2**-50, jnp.nan, jnp.nan], dtype=complex)
    new = jnp.array([10.01, 1, -1, jnp.nan, jnp.nan], dtype=complex)
    parity = jnp.array([1, -1, -1, jnp.nan, jnp.nan])
    columns = np.asarray(jax.jit(find_nearest)(old, parity, new, parity))
    np.testing.assert_array_equal(columns[:3], [0, 2, 1])
    np.testing.assert_array_equal(np.sort(columns), np.arange(5))


@pytest.mark.fast
def test_parity_repair_preserves_last_row_of_full_batch(monkeypatch):
    # Only the three-image row needs repair. The last row has five real images.
    s, m1, m2 = 0.9, 5 / 6, 1 / 6
    zeta = jnp.array([[1.5 + 0.2j], [0.75 + 0.05j]])
    theta = jnp.array([[0.0], [jnp.pi]])

    def flip_first_row(*args):
        return get_parity(*args).at[0].multiply(-1)

    monkeypatch.setattr("microlux.solution.get_parity", flip_first_row)
    roots, parity, *_ = get_real_roots(
        get_poly_coff(zeta, s, m2), zeta, theta, s, m1, m2, jnp.array([1, 2])
    )
    np.testing.assert_array_equal(parity, get_parity(roots, s, m1, m2))


@pytest.mark.fast
def test_image_sorting_composes_multiple_boundaries():
    roots = np.tile(np.array([20, 30, 0, 4, 10], dtype=complex), (12, 1))
    phase = np.exp(1j * np.arange(1, 4) * np.pi / 4)
    # Three inserted points resolve each half-turn of a pair of negative images.
    # The two swaps share a column, so their composition order matters.
    roots[1:4, 2] = 2 - 2 * phase
    roots[1:4, 3] = 2 + 2 * phase
    roots[6:9, 3] = 7 - 3 * phase
    roots[6:9, 4] = 7 + 3 * phase
    parity = np.tile([1.0, 1.0, -1.0, -1.0, -1.0], (12, 1))
    roots[-1] = np.nan
    parity[-1] = np.nan
    flags = np.ones((12, 1), dtype=bool)
    flags[1:4] = False
    flags[6:9] = False

    columns, sorted_flags = get_sorted_roots(roots, parity, flags, 8)
    expected = np.tile(np.arange(5), (11, 1))
    expected[4:9] = [0, 1, 3, 2, 4]
    expected[9:] = [0, 1, 4, 2, 3]
    # The trailing padding row has no physical image labels.
    np.testing.assert_array_equal(columns[:-1], expected)
    np.testing.assert_array_equal(sorted_flags, np.ones_like(flags))


@pytest.mark.fast
def test_image_sorting_fills_both_index_arrays():
    # Two isolated insertions fill both the new-row and boundary lists exactly.
    expected = np.tile(np.array([0, 1, 2, 3, 4], dtype=complex), (5, 1))
    roots = expected.copy()
    roots[1, [0, 1]] = roots[1, [1, 0]]
    roots[3, [2, 3]] = roots[3, [3, 2]]
    roots[4, [3, 4]] = roots[4, [4, 3]]
    parity = np.tile([1.0, 1.0, -1.0, -1.0, -1.0], (5, 1))
    flags = np.array([True, False, True, False, True])[:, None]

    columns, sorted_flags = get_sorted_roots(roots, parity, flags, max_unsorted_num=2)
    np.testing.assert_array_equal(np.take_along_axis(roots, columns, axis=1), expected)
    np.testing.assert_array_equal(sorted_flags, np.ones_like(flags))


@pytest.mark.fast
def test_image_sorting_without_new_points():
    roots = jnp.tile(jnp.array([0, 2, 4, jnp.nan, jnp.nan], dtype=complex), (3, 1))
    parity = jnp.tile(jnp.array([1, -1, -1, jnp.nan, jnp.nan]), (3, 1))
    flags = jnp.ones((3, 1), dtype=bool)
    columns, sorted_flags = get_sorted_roots(roots, parity, flags, 3)
    np.testing.assert_array_equal(columns[:, :3], np.tile(np.arange(3), (3, 1)))
    np.testing.assert_array_equal(sorted_flags, flags)


@pytest.mark.fast
@pytest.mark.parametrize("rotate", [False, True])
def test_initial_matching_agrees_with_sequential_matching(rotate):
    images = np.tile([5j, 1, -1, np.nan, np.nan], (5, 1))
    parity = np.tile([1.0, -1.0, -1.0, np.nan, np.nan], (5, 1))
    if rotate:
        # A half-turn exchanges the two negative images at the duplicate endpoint.
        phase = np.exp(1j * np.arange(1, 3) * np.pi / 3)
        images[1:3, 1:3] *= phase[:, None]
        # Also exchange opposite parities at an interior node.
        for field in (images, parity):
            field[1, [0, 1]] = field[1, [1, 0]]
    images[-1] = parity[-1] = np.nan
    roots, signs = jnp.asarray(images), jnp.asarray(parity)
    flags = jnp.array([[True], [False], [False], [False], [True]])
    order, _ = get_sorted_roots(roots, signs, flags, len(roots))
    actual = jax.jit(_match_initial)(roots, signs, 4)
    for field, matched in zip((roots, signs), actual):
        np.testing.assert_array_equal(matched, np.take_along_axis(field, order, axis=1))
