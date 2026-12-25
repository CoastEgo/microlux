from functools import partial

import jax
import jax.numpy as jnp
from jax import lax

from .basic_function import (
    _unit_circle,
    basic_partial,
    get_parity,
    get_parity_error,
    get_poly_coff,
    verify,
)
from .linear_sum_assignment import _matching_cost, find_nearest
from .polynomial_solver import AE_roots0, get_roots, loop_body as solve_root
from .utils import (
    _packed_indices,
    apply_insert,
    get_insert_source_indices,
    Iterative_State,
    MAX_CAUSTIC_INTERSECT_NUM,
)


jax.config.update("jax_enable_x64", True)


def add_points(add_idx, add_zeta, add_theta, roots_State, node_partials, rho, s, q):
    """Insert new samples and keep cached derivatives aligned with the images."""
    sample_n, theta, roots, parity, ghost_roots_dis, sort_flag, Is_create = roots_State
    (
        (add_roots, add_parity, add_ghost_roots),
        new_partials,
        add_theta,
        add_idx,
        outloop,
    ) = _solve_new_points(add_idx, add_zeta, add_theta, rho, s, q)
    sample_n += (add_idx != -1).sum()

    ## insert the new samplings
    source_indices = get_insert_source_indices(theta.shape[0], add_idx)
    insert_fun = lambda x, y: apply_insert(x, y, source_indices)
    original_list = [theta, roots, parity, ghost_roots_dis, sort_flag]
    add_list = [
        add_theta,
        add_roots,
        add_parity,
        add_ghost_roots,
        jnp.full([add_roots.shape[0], 1], False),
    ]
    theta, unsorted_roots, unsorted_parity, ghost_roots_dis, sort_flag = jax.tree.map(
        insert_fun, original_list, add_list
    )

    buried_error = get_buried_error(ghost_roots_dis, sample_n, theta, rho)

    # reorder the whole roots and parity
    indices_update, sort_flag = get_sorted_roots(
        unsorted_roots, unsorted_parity, sort_flag, add_theta.shape[0]
    )

    roots = unsorted_roots[jnp.arange(unsorted_roots.shape[0])[:, None], indices_update]
    parity = unsorted_parity[
        jnp.arange(unsorted_parity.shape[0])[:, None], indices_update
    ]

    # Fuse insertion and matching for the cached partials in one gather.
    node_partials = jax.tree.map(
        lambda x, y: jnp.concatenate((x, y))[source_indices[:, None], indices_update],
        node_partials,
        new_partials,
    )
    Is_create = find_create_points(roots, parity, sample_n)
    return (
        Iterative_State(
            sample_n, theta, roots, parity, ghost_roots_dis, sort_flag, Is_create
        ),
        node_partials,
        buried_error,
        outloop,
    )


# See notes/ghost-image-refinement.md for the slope and interval score derivations.
def _ghost_pair(a, b, theta, s, m1, m2):
    """Return the ghost separation G and d(G²)/dθ divided by the source radius."""
    a1, b1 = 1 / (a - s), 1 / (b - s)
    a2, b2 = 1 / a, 1 / b
    p1, p2 = a1 * b1, a2 * b2
    k = m1 * p1 + m2 * p2

    # Subtracting the paired lens equations gives conj(d) = k*d, |k| = 1.
    # Project onto this direction before using a nearly cancelled difference.
    gap = a - b
    d = (gap + (gap * k).conj()) / 2
    scale = d * k.conj()
    # With J(z) = m1/(z-s)² + m2/z², A = J(a)/k = 1-x and B = J(b)/k = 1+y.
    x = scale * (m1 * p1 * a1 + m2 * p2 * a2)
    y = scale * (m1 * p1 * b1 + m2 * p2 * b2)

    # Evaluate 1 - A*conj(B) without subtracting nearly equal numbers at a
    # cusp. The binary lens gives A*B - 1 = m1*m2*(s*p1*p2*d/k)².
    product_excess = m1 * m2 * (s * p1 * p2 * scale) ** 2
    det = (2 * x.imag * y.imag - product_excess.real) + 1j * (x + y + x * y.conj()).imag

    # Combine both root derivatives before dividing. The numerator of
    # 2 Re[conj(d) (a' - b') / rho] inside Re is (1+A)t - conj((1+B)t).
    t = d.conj() * (1j * _unit_circle(theta))
    numerator = 4j * t.imag - x * t - (y * t).conj()
    singular = det == 0
    slope = 2 * (numerator / jnp.where(singular, 1, det)).real
    return jnp.stack((jnp.abs(gap), jnp.where(singular, jnp.nan, slope)), axis=-1)


def get_buried_error(ghost, sample_n, theta, rho):
    """Return a dimensionless refinement score per interval, indexed by its right end."""
    gap, slope = ghost.T
    low = jnp.minimum(gap[:-1], gap[1:]) ** 2
    valid = (jnp.arange(len(low)) < sample_n - 1) & jnp.isfinite(low)

    # For a quadratic H = G² dipping inside the interval, the midpoint lies
    # h*(H'_R - H'_L)/8 below the chord, even when both gaps are equal.
    turns = (slope[:-1] < 0) & (slope[1:] > 0)
    dip = jnp.diff(theta[:, 0]) * rho * jnp.diff(slope) / 8
    change = jnp.maximum(jnp.diff(gap) ** 2, jnp.where(turns, dip, 0.0))

    # A gap ratio above 1.5 or a comparable dip triggers refinement. A merged
    # pair or undefined slope warrants the maximum score on a valid interval.
    finite = jnp.isfinite(slope)
    saturated = (change >= 4 * low) | ~(finite[:-1] & finite[1:])
    weight = change / jnp.where(saturated, 1.0, 4 * low)
    score = jnp.where(saturated, 1.0, jnp.where(change > low / 4, weight, 0.0))
    return jnp.pad(jnp.where(valid, score, 0.0)[:, None], ((1, 0), (0, 0)))


def _match_initial(roots, parity, sample_n):
    """Align a fresh contour, including its duplicated endpoint."""
    size = len(roots)
    order = jnp.tile(jnp.arange(5), (size, 1))
    cost = _matching_cost(roots[:-1], parity[:-1], roots[1:], parity[1:])
    diagonal = jnp.diagonal(cost, axis1=1, axis2=2)
    # Consecutive solves share an initial guess. Check the entire chain for
    # optimal identity assignments before propagating any permutations.
    # A diagonal of row minima achieves the global lower bound. Identity
    # also wins ties because it is the first enumerated permutation.
    change = jnp.any(cost < diagonal[:, :, None], axis=(1, 2))
    needs_matching = jnp.any(change & (jnp.arange(size - 1) < sample_n - 1))

    def align(i, indices):
        left = indices[i - 1]
        columns = find_nearest(
            roots[i - 1, left], parity[i - 1, left], roots[i], parity[i]
        )
        return indices.at[i].set(columns)

    order = lax.cond(
        needs_matching, lambda: lax.fori_loop(1, sample_n, align, order), lambda: order
    )
    rows = jnp.arange(size)[:, None]
    return roots[rows, order], parity[rows, order]


@partial(jax.jit, static_argnames=("max_unsorted_num",))
def get_sorted_roots(roots, parity, sort_flag, max_unsorted_num):
    """Match new rows to their predecessors, then align each following old block."""
    identity = jnp.arange(roots.shape[1])
    indices = jnp.tile(identity, (roots.shape[0], 1))
    rows = _packed_indices(~sort_flag, max_unsorted_num)

    def match_row(pos, indices):
        k = rows[pos]
        left = indices[k - 1]
        order = find_nearest(
            roots[k - 1, left], parity[k - 1, left], roots[k], parity[k]
        )
        return indices.at[k].set(order)

    indices = lax.fori_loop(0, (rows >= 0).sum(), match_row, indices)

    # Previous boundaries permute both sides of the next match. Preserve their
    # order when breaking ties, including those between missing images.
    boundary = ((~sort_flag[:-1]) & sort_flag[1:]).reshape(-1)
    ends = _packed_indices(boundary, max_unsorted_num)
    permutations = jnp.tile(identity, (max_unsorted_num + 1, 1))

    def match_boundary(pos, permutations):
        i = ends[pos]
        perm = permutations[pos]
        left, right = indices[i, perm], indices[i + 1, perm]
        order = find_nearest(
            roots[i, left], parity[i, left], roots[i + 1, right], parity[i + 1, right]
        )
        return permutations.at[pos + 1].set(perm[order])

    permutations = lax.fori_loop(0, (ends >= 0).sum(), match_boundary, permutations)
    # The permutation after boundary i first applies to row i+1.
    boundary_count = jnp.concatenate(
        (jnp.zeros(1, dtype=jnp.int64), jnp.cumsum(boundary, dtype=jnp.int64))
    )
    indices = jnp.take_along_axis(indices, permutations[boundary_count], axis=1)
    return indices, sort_flag.at[:].set(True)


def _compact_rows(remove, ambiguous, images, partials, theta, add_idx):
    """Apply the parity failure rule once, across the entire batch."""

    def compact(rows):
        # A full batch has no spare row to use as padding after a deletion.
        idx = jnp.where(~remove, size=len(remove), fill_value=len(remove))[0]

        def take(x):
            fill = -1 if jnp.issubdtype(x.dtype, jnp.integer) else jnp.nan
            return jnp.take(x, idx, axis=0, mode="fill", fill_value=fill)

        return (*jax.tree.map(take, rows), remove.sum())

    return lax.cond(
        (remove & ambiguous).any(),
        compact,
        lambda rows: (*rows, 0),
        (images, partials, theta, add_idx),
    )


def get_real_roots(coff, zeta_l, theta, s, m1, m2, add_idx):
    """Solve the initial batch and compact unresolved image rows."""
    n = len(theta)
    count = (~jnp.isnan(zeta_l)).any(axis=1).sum()
    valid = jnp.arange(n) < count
    roots = get_roots(n, jnp.where(valid[:, None], coff, 0.0))
    images, remove, ambiguous = _classify_images(roots, zeta_l, theta, valid, s, m1, m2)
    images, _, theta, add_idx, removed = _compact_rows(
        remove, ambiguous, images, (), theta, add_idx
    )
    return (*images, removed, coff, zeta_l, theta, add_idx)


def _solve_new_points(add_idx, zeta, theta, rho, s, q):
    """Solve and differentiate only occupied blocks of the insertion buffer."""
    # Most insertions fit in eight rows. Larger batches share the same scan.
    width = 8
    n = len(theta)
    size = ((n + width - 1) // width) * width
    count = (~jnp.isnan(zeta)).any(axis=1).sum()
    m1, m2 = 1 / (1 + q), q / (1 + q)

    # Form the coefficients on the original rows. Zero coefficients preserve
    # the previous seed inside the last, possibly incomplete, block.
    coeff = get_poly_coff(zeta, s, m2)
    coeff = jnp.where((jnp.arange(n) < count)[:, None], coeff, 0.0)
    padding = ((0, size - n), (0, 0))
    coeff = jnp.pad(coeff, padding)
    source = jnp.pad(zeta, padding, constant_values=jnp.nan)
    angles = jnp.pad(theta, padding, constant_values=jnp.nan)

    real = jnp.full((size, 5), jnp.nan)
    complex_rows = jnp.full((size, 5), jnp.nan, dtype=complex)
    images = (complex_rows, real, jnp.full((size, 2), jnp.nan))
    partials = (real, complex_rows, real)
    flags = jnp.zeros(size, dtype=bool)
    buffers = (images, partials, flags, flags)

    def solve_block(i, carry):
        previous, buffers = carry
        start = i * width

        def read(x):
            return lax.dynamic_slice_in_dim(x, start, width)

        def write(x, values):
            return lax.dynamic_update_slice_in_dim(x, values, start, axis=0)

        # Keep the original sequential Aberth warm start across blocks.
        previous, roots = lax.scan(solve_root, previous, read(coeff))
        valid = start + jnp.arange(width) < count
        t = read(angles)
        images, remove, ambiguous = _classify_images(
            roots, read(source), t, valid, s, m1, m2
        )
        partials = basic_partial(images[0], t, rho, q, s)
        block = (images, partials, remove, ambiguous)
        return previous, jax.tree.map(write, buffers, block)

    _, buffers = lax.fori_loop(
        0, (count + width - 1) // width, solve_block, (AE_roots0(coeff[0]), buffers)
    )
    images, partials, remove, ambiguous = jax.tree.map(lambda x: x[:n], buffers)
    return _compact_rows(remove, ambiguous, images, partials, theta, add_idx)


@jax.jit
def _classify_images(roots, zeta_l, theta, mask, s, m1, m2):
    """Select physical roots, repair parity and flag ambiguous rows."""
    n_ite = len(theta)
    roots = jnp.where(mask[:, None], roots, jnp.nan)
    parity = get_parity(roots, s, m1, m2)
    error = verify(zeta_l, roots, s, m1, m2)

    iterator = jnp.arange(n_ite)  # new criterion to select the roots, same as the VBBL
    dlmin = 1.0e-4
    dlmax = 1.0e-3
    sort_idx = jnp.argsort(error, axis=1)
    third_error = error[iterator, sort_idx[:, 2]]
    forth_error = error[iterator, sort_idx[:, 3]]
    three_roots_cond = (forth_error * dlmin) > (
        third_error + 1e-12
    )  # three roots criterion
    bad_roots_cond = (~three_roots_cond) & (
        (forth_error * dlmax) > (third_error + 1e-12)
    )  # bad roots criterion
    cond = jnp.zeros_like(roots, dtype=bool)
    full_value = jnp.where(three_roots_cond, True, False)
    cond = cond.at[iterator[:, None], sort_idx[:, 3:]].set(full_value[:, None])

    # Keep the slope beside the gap through insertion, deletion and expansion.
    pair = roots[iterator[:, None], sort_idx[:, 3:]]
    a, b = jnp.where(three_roots_cond[:, None], pair, 1j).T
    ghost = _ghost_pair(a, b, theta[:, 0], s, m1, m2)
    ghost_roots_dis = jnp.where(three_roots_cond[:, None], ghost, jnp.nan)

    # find the wrong parity and fix it
    nan_num = cond.sum(axis=1)  ##对于没有采样到的位置也是0
    real_roots = jnp.where(cond, jnp.nan + jnp.nan * 1j, roots)
    real_parity = jnp.where(cond, jnp.nan, parity)
    parity_sum = jnp.nansum(real_parity, axis=1)
    idx_parity_wrong = _packed_indices((parity_sum != -1) & mask, n_ite)
    real_parity = update_parity(
        zeta_l, real_roots, nan_num, idx_parity_wrong, cond, s, m1, m2, real_parity
    )
    parity_sum = jnp.nansum(real_parity, axis=1)
    remove = (parity_sum != -1) & mask

    # Near a critical curve a small quintic residual can still leave large
    # errors in the lens Jacobian. Polish only the selected physical images.
    critical = (~cond) & (get_parity_error(roots, s, m1, m2) < 1e-3)

    def polish(w):
        # Mask before division: a rejected NaN can still poison the reverse pass.
        z = jnp.where(critical, w, 2j)
        source = jnp.where(critical, zeta_l, 0.0)
        c = jnp.conj(z)
        k = m1 / (c - s) ** 2 + m2 / c**2
        det = 1 - jnp.abs(k) ** 2
        active = critical & (det != 0)
        residual = z - m1 / (c - s) - m2 / c - source
        step = (residual - k * jnp.conj(residual)) / jnp.where(active, det, 1.0)
        candidate = z - step
        better = verify(source, candidate, s, m1, m2) < error
        same_parity = get_parity(candidate, s, m1, m2) == real_parity
        return jnp.where(active & better & same_parity, candidate, w)

    real_roots = lax.cond(critical.any(), polish, lambda w: w, real_roots)

    return (real_roots, real_parity, ghost_roots_dis), remove, bad_roots_cond


def update_parity(
    zeta_l, real_roots, nan_num, idx_parity_wrong, cond, s, m1, m2, real_parity
):
    def fix_parity(pos, parity):
        i = idx_parity_wrong[pos]
        return lax.cond(
            nan_num[i] == 0,
            parity_5_roots_fun,
            parity_3_roots_fun,
            (real_roots[i], zeta_l, parity, i, cond, nan_num, s, m1, m2),
        )

    # A full batch has no spare last row for the -1 padding indices.
    return lax.fori_loop(0, (idx_parity_wrong >= 0).sum(), fix_parity, real_parity)


def parity_5_roots_fun(carry):  ##对于5个根怎么判断其parity更加合理
    """

    Determine the parity of the roots for ambiguous cases with 5 roots
    We first select principal and fifth roots, whose parity are 1 and -1, respectively.
    The the rest three roots are sorted by their real parts (x-axis) and the middle one is assigned parity 1, the other two are assigned parity -1.
    """
    ##对于parity计算错误的点，分为fifth principal left center right，其中left center right 的parity为-1，1，-1
    temp, zeta_l, real_parity, i, cond, nan_num, s, m1, m2 = carry
    prin_idx = jnp.where(
        jnp.sign(temp.imag) == jnp.sign(zeta_l.imag[i]), size=1, fill_value=0
    )[0]  # 主图像的索引
    prin_root = temp[prin_idx][jnp.newaxis][0]
    prin_root = jnp.concatenate(
        [prin_root, temp[jnp.argmax(get_parity_error(temp, s, m1, m2))][jnp.newaxis]]
    )
    other = jnp.setdiff1d(temp, prin_root, size=3)
    x_sort = jnp.argsort(other.real)
    real_parity = real_parity.at[
        i,
        jnp.where((temp == other[x_sort[0]]) | (temp == other[x_sort[-1]]), size=2)[0],
    ].set(-1)
    real_parity = real_parity.at[
        i, jnp.where((temp == other[x_sort[1]]), size=1)[0]
    ].set(1)
    return real_parity


def parity_3_roots_fun(carry):  ##对于3个根怎么判断其parity更加合理
    """

    Determine the parity of the roots for ambiguous cases with 3 roots:
    The principal image is set to positive parity, and the other two images are set to negative parity.
    This will only work for the case where the source is not very close to the x-axis where the criterion for judging the principal image is not valid.
    """
    temp, zeta_l, real_parity, i, cond, nan_num, s, m1, m2 = carry

    def parity_true_fun(carry):  ##通过主图像判断，与zeta位于y轴同一侧的为1
        real_parity = carry
        real_parity = real_parity.at[i, jnp.where(~cond[i], size=3)].set(-1)
        real_parity = real_parity.at[
            i, jnp.where(jnp.sign(temp.imag) == jnp.sign(zeta_l.imag[i]), size=1)[0]
        ].set(1)
        return real_parity

    real_parity = lax.cond(
        (nan_num[i] != 0) & ((jnp.abs(zeta_l.imag[i]) > 1e-5)[0]),
        parity_true_fun,
        lambda x: x,
        real_parity,
    )
    return real_parity


def find_create_points(roots, parity, sample_n):
    """
    find the image are created or destroyed and return the index of the created or destroyed points,
    this index is used to determine the order for trapzoidal integration:
        for image creation, the integration should be  (z.imag_- + z.imag_+)*(z.real_-  - z.real_+)
        for image destruction, the integration should be (z.imag_- + z.imag_+)*(z.real_+  - z.real_-)
    the create represents the flag for image creation or destruction :
        if create=1, it means image creation, if create=-1, it means image destruction
        and for image creation, the error should be added to the previous row, for image destruction, the error should be added to the next row

    Args:
        roots (jnp.ndarray): the roots of the polynomial
        parity (jnp.ndarray): the parity of the roots
        sample_n (int): the number of the sample points

    Returns:
        Is_create (jnp.ndarray): the row and column index of the created or destroyed points
    """
    cond = jnp.isnan(roots)
    # Packing in row-major order keeps the two image slots of each
    # creation or destruction adjacent. Exclude the edge into padding.
    changes = jnp.diff(cond, axis=0)
    live = jnp.arange(roots.shape[0] - 1) < sample_n - 1
    entries = _packed_indices(changes & live[:, None], MAX_CAUSTIC_INTERSECT_NUM * 2)
    row, column = divmod(entries, roots.shape[1])
    # Keep the original sentinel negative even after the creation shift.
    idx_x = jnp.where(entries < 0, -2, row)
    idx_y = jnp.where(entries < 0, -2, column)
    shift = jnp.where(cond[idx_x, idx_y], 1, 0)
    idx_x_create = idx_x + shift
    Create_Destory = jnp.where(cond[idx_x, idx_y], 1, -1)
    Create_Destory = jnp.where(idx_x < 0, 0, Create_Destory)
    critical_idx = idx_x_create[0::2]
    critical_idy1 = idx_y[0::2]
    critical_idy2 = idx_y[1::2]

    critical_idx = jnp.where(critical_idx < 0, 0, critical_idx)
    critical_idy1 = jnp.where(critical_idy1 < 0, 0, critical_idy1)
    critical_idy2 = jnp.where(critical_idy2 < 0, 0, critical_idy2)

    critical_pos_idy = jnp.where(
        Create_Destory[0::2] == -1 * parity[critical_idx, critical_idy1],
        critical_idy1,
        critical_idy2,
    )
    critical_neg_idy = jnp.where(
        Create_Destory[0::2] == 1 * parity[critical_idx, critical_idy1],
        critical_idy1,
        critical_idy2,
    )

    return jnp.stack(
        [critical_idx, critical_pos_idy, critical_neg_idy, Create_Destory[0::2]], axis=0
    )
