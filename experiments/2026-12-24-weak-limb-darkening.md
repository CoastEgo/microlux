# Resolving the linear coefficient near zero

**Decision, 2026-12-24.** Set a minimum sampling weight of 0.4 for the
[adaptive disk rule](2026-12-24-adaptive-limb-darkening.md). We compared
the change with the original rule in `95b74e4`.
This improves the coefficient derivative near zero at the cost of more
disk solves for weak profiles. For `0.5 ≤ a ≤ 1` sampling is unchanged.

## Why this design

- **Protect the coefficient derivative.** Write the magnification as
  `A = U + Γ(B − U)`, where `U` is the uniform-disk magnification and `B` is the
  [weighted disk integral](../notes/limb-darkening.md#resolving-weak-limb-darkening).
  As `a` approaches zero, errors in `B` contribute less and less to the
  flux, yet the derivative at zero still equals `2(B − U)/3`. Weighting
  the error by `|Γ|` alone accepted the first finite estimate at zero,
  however tight the tolerance.
- **Apply the floor only to sampling.** With `Γ = 2a/(3 − a)`, we use
  `max(|Γ|, 0.4)` to decide when to stop and how much to relax the inner
  contour tolerances. Flux and first moment use the true `Γ`.
- **Choose 0.4 as an empirical compromise.** It gives weaker profiles the
  resolution already tested at `a=0.5` while preserving that benchmark.
  Larger floors can improve some slopes but also increase work at
  ordinary coefficients. The experiments do not establish an optimum.
- **Keep one integration path.** Switching rules only during autodiff
  could change the magnification when requesting a gradient. Fixed and
  fitted coefficients in `0 < a < 0.5` therefore use the same sampling rule.
  A traced zero still samples the inner disks. A fixed Python scalar zero
  can skip them because its coefficient derivative is unused.

### Development evidence

We varied `a` from 0 to 1 on eight development geometries. At fixed
geometry, changing `a` in the original sampling rule lets us preview a
candidate floor. The relative error in the coefficient derivative depends
on how accurately that mesh resolves `B − U`, since the same coefficient
factor multiplies both the estimated and reference slopes.

On one fold, the relative slope error at zero fell from 8.07% to 2.17%
with the chosen floor. A floor of 1 would reach 0.10% there but raise
mean work across the six validation lenses from 4.62 to 5.90 disks.

## Validation

We compared forward AD with central differences of an independent VBM
uniform-disk integral on 1,536 contour epochs across six lenses. We used
JAX 0.11.0 on CPU with float64, `tol=0.01`, `retol=0.001` and contour
capacity 2,560. To avoid dividing by tiny slopes, we normalized absolute
derivative errors by reference magnification.
Each pair shows results before and after the change.

| a | Mean disks | P95 (ppm per unit a) | Epochs above 1,000 ppm per unit a |
|---|---:|---:|---:|
| 0 (fitted) | 2.92 → 4.62 | 3,230 → 380 | 326 → 2 |
| 0.15 | 3.32 → 4.62 | 1,703 → 423 | 217 → 3 |
| 0.5 | 4.62 → 4.62 | 554 → 554 | 9 → 9 |

No microlux capacity flags occurred. We kept epochs with reference
quadrature warnings. At zero the two reference slopes agreed within 0.98 ppm per
unit a. At `a=0.15`, magnification P95 fell from 248 to 78 ppm.

**Why keep 0.4?** In a follow-up scan on the same epochs at `a=0.15`,
lowering the floor to 0.3 saved 7.5% of disk solves but raised the P95
coefficient derivative error from 423 to 562 ppm per unit a.

### Two event replays

**Actual coefficients.** Photometry and astrometry were unchanged at
`a=0.6284585` for KB171105 and `a=0.601` for KB180095.

**Weak-coefficient stress test.** At fixed geometry we set `a=0` to compare
the coefficient derivative against 80 annuli and `a=0.15` to measure the
extra work. We timed full light curves without derivatives or
fitting, using three processes per version and five synchronized calls
after warmup. Median compilation times changed by less than 2%.

| Event | Relative L2 slope difference at zero | Warm at actual a | Warm at a = 0.15 |
|---|---:|---:|---:|
| KB171105 (189 contour epochs) | 3.91% → 0.48% | 146 → 154 ms | 134 → 156 ms |
| KB180095 (264 contour epochs) | 5.70% → 0.41% | 290 → 285 ms | 233 → 272 ms |

At the actual coefficients, the ranges of warm times across the three
processes overlapped for each event. These runs cannot establish whether
the small differences in medians are repeatable.

On the four largest previous discrepancies per event, the worst relative
slope error at zero fell from 15.34% to 1.38% against finite differences.
The 256- and 512-node Gauss–Legendre references shared the microlux
contour solver and agreed within 0.010%. These selected points cannot
establish parameter bias across a full fit.

## Limitations and trade-offs

- **Individual slopes can regress.** On the development fold at `a=0.15`,
  relative slope error rose from 0.62% to 2.17%. Tightening both tolerances
  tenfold reduced it to 0.14%. Another weak signal still had 6.17% relative
  slope error at tighter settings despite only 6.5 ppm per unit a.
- **Fixed weak coefficients also cost more.** At `a=0.15`, warm calls took
  about 16–17% longer on both events even without derivatives. This matters
  when the coefficient is fixed and only magnification is needed.

## Reproduction

The [weak-coefficient regression](../test/test_limb_darkening.py) checks
photometry and astrometry on a fold. Run it with
`pytest -q -m fast test/test_limb_darkening.py -k weak`.
The event scripts in `.experiments/weak_ld/` require the local Gaia snapshot.
