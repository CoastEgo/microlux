# Adaptive disks for linear limb darkening

**Decision, 2026-12-24.** Adopt adaptive disks for the built-in linear law
(`e54264e`). On the tested CPU workload the prototype roughly halved warm
runtime. At a fixed budget of ten solves it also reduced the 95th percentile
(P95) of relative magnification error. Pass `n_annuli=10` to reproduce the
equal-area rule from `e770dd8`. Custom profiles still default to ten annuli.

**Follow-up.** The [weak-profile study](2026-12-24-weak-limb-darkening.md)
changed how we sample profiles with `0 ≤ a < 0.5`. The results below use
the original sampling rule.

## Why this design

The old rule always solved ten disks and had no radial stopping test.
We wanted to halve warm runtime or improve accuracy at the same disk
count, support forward and reverse autodiff, and keep cold compilation
within about 1.5× of the fixed rule.

- **Reuse uniform-disk solves.** Wang's [reformulation](../notes/limb-darkening.md)
  moves the derivative onto the known brightness law. Each new radius
  needs just one call to the existing contour solver. We can therefore
  refine the interval with the largest estimated error and reuse every
  earlier solve.
- **Give smooth cases a cheap stopping test.** The full and half-area
  disks integrate a magnification linear in area exactly with weights
  3/5 and 2/5. The center point helps test for curvature without entering
  the flux sum. Signs of a caustic crossing rule out this early exit.
- **Use a clamped cubic spline.** The angular substitution gives known
  zero endpoint slopes for smooth profiles. A spline accepts one new
  midpoint at a time on a nonuniform grid. Its curvature guides refinement,
  and integrating the same spline supplies weights for both flux and first
  moment. Subtracting the full-disk value avoids refining a constant
  signal. Crossing counts and caustic references help catch features
  that curvature alone can miss.
- **Keep one contour call inside a bounded JAX scan.** An earlier Simpson
  implementation (`a9811c8`) failed reverse differentiation through its
  dynamic loop. On 256 epochs it compiled in 43.13 s versus 15.48 s for
  its fixed rule. A bounded scan supports reverse mode while keeping one
  copy of the solver in the loop body. The earlier kernel and tolerances
  also differed, so the timings cannot isolate the cost of Simpson's rule.

### Development evidence

**Choice of coordinate.** On 720 development epochs, switching Simpson's
rule from uniform μ to the angular coordinate reduced eight-disk P95 from
1,083 to 624 ppm. At two disks it rose from 14,614 to 25,262 ppm. This
made it important to test the cheap two-disk rule separately.

**Choice of interpolant.** When each method chose its own nodes, a local
slope approximation and the spline gave P95 errors of 335 and 245 ppm
at eight disks. At ten disks they nearly tied (178 and 179 ppm). This
comparison mixes the effect of node selection with that of integration.

**Later check of the spline integral.** We compared normalized trapezoidal
and spline integration on the same nodes and disk values, with early
stopping and inner tolerance scaling disabled. Both gave 1,634 ppm at
four disks because the spline corrections cancel on the initial uniform
grid with equal endpoint slopes. At ten disks the P95 errors were 1,116
and 179 ppm, respectively. This isolates the integration step on the
spline's chosen nodes. We retained all 720 cases, including three with a
flag somewhere on the cached 64-disk grid.

## Validation

### Performance

We timed `extended_light_curve` at `a=0.5`, `tol=0.01`, `retol=0.001` on
an EPYC 7763 CPU with JAX 0.7.2 and float64. All 2,565 epochs required
contours, including 1,536 from six held-out lenses (seed 78803), 984 caustic
tests and 45 KB-2019-0371 epochs. Three fresh processes per method gave
nine synchronized warm totals. We report medians. Cold time includes
lowering and compilation for 256 epochs. Timings compare the selected
prototype with the baseline. The scalar path in `e54264e` reproduced
the prototype magnifications.

| Measurement | Ten annuli | Adaptive |
|---|---:|---:|
| Cold, capacity 480 | 11.07 s | 11.46 s |
| Warm, capacity 480 | 32.15 s | 15.93 s |
| Warm, capacity 2,560 | 33.27 s | 16.14 s |

The **2.02×** default speedup includes 22 fixed and 12 adaptive contour
overflows on held-out lenses. At capacity 2,560 neither method overflowed.
These timings cover magnification alone.

### Accuracy and disk budget

We measured relative errors on the 1,536 held-out epochs at capacity 2,560
against VBMicrolensing 5.5 uniform disks with SciPy quadrature. Two reference
integrals using the same disk solver agreed within 0.57 ppm. We retained
all epochs, including those with quadrature warnings.

| Rule | Mean disks | P95 (ppm) | Maximum (ppm) | Radial target missed |
|---|---:|---:|---:|---:|
| Fixed annuli | 10 | 532.5 | 6,128.7 | No estimator |
| Forced ten, same contour tolerances | 10 | 159.8 | 826.5 | Test disabled |
| Adaptive, limit 10 | 4.58 | 246.5 | 919.1 | 39 |
| Adaptive, limit 32 (default) | 4.62 | 231.2 | 919.1 | 0 |

**Ten solves versus a cap of ten.** Forcing ten solves and disabling inner
tolerance scaling reduced P95 by a factor of **3.33**. Setting
`max_ld_evaluations=10` allows early stopping and averaged 4.58 solves.
Equal disk counts can still require different amounts of contour work.

## Limitations and trade-offs

- **Weak profiles.** At `a=0.15` P95 rose from 142 ppm for fixed annuli to
  248 ppm for the original adaptive rule. This is the baseline for the
  [follow-up study](2026-12-24-weak-limb-darkening.md).
- **Tighter tolerances.** Tightening both tolerances tenfold at `a=0.5`
  reduced adaptive P95 to 23.4 ppm but left only a 1.05× warm speedup
  in a single-process comparison.
- **Gradient accuracy.** The radial score excludes contour error and cannot
  certify gradients or centroids. Across eight cases at `a=0.5`, switching
  from ten fixed annuli to adaptive disks raised the worst relative L2
  error in the physical gradient `(x, y, s, q, rho)` from 4.66% to 6.64%
  at default tolerances. With both tolerances ten times tighter, the same
  switch reduced it from 2.49% to 0.0904%. A later replay on `95b74e4`
  confirmed the adaptive results against the saved finite differences.

## Reproduction

Run `pytest -q -m fast test/test_limb_darkening.py` for regression coverage.
The local benchmark uses `confirm_cases.py` and `bench_ld.py` in
`.experiments/limb_darkening_20261224/`.
