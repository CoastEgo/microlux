# Adaptive disks for linear limb darkening

**Decision, 2026-12-24.** Adopt adaptive disks for the built-in linear law
in `e54264e`. Keep `n_annuli=10` to reproduce the fixed equal-area rule from
`e770dd8`. Custom profiles still default to ten annuli. The adaptive method
roughly halved CPU time for the tested extended-source epochs and improved
the upper tail of the magnification errors at a fixed ten-disk budget.
The default settings still need convergence checks for gradient fitting.

## Why this design

The old rule always solved ten disks and had no radial stopping test. We
wanted fewer solves in smooth regions, better accuracy near caustics, both
directions of autodiff and cold compilation within about 1.5 times baseline.

- **Reuse disk solves.** Wang's change from annuli to uniform disks moves the
  derivative onto the known brightness law. As in adaptive annulus refinement,
  spend the next solve on the interval with the largest estimated error.
  See the [derivation and references](../notes/limb-darkening.md).
- **Separate the cheap first test from refinement.** The full and half-area
  disks integrate a magnification linear in area exactly. The center point
  helps decide when to stop. Its flux never enters the disk sum.
- **Use a clamped cubic spline.** The angular substitution gives known zero
  endpoint slopes in smooth regions. Subtracting the full-disk value prevents
  the radial weight alone from triggering refinement for constant magnification.
  A nonuniform spline accepts one new midpoint per step, supplies curvature for
  choosing the next interval, and yields integration weights shared by flux
  and first moment. Crossing counts and caustic references help detect features
  that curvature alone can miss.
- **Share one contour call inside a bounded scan.** A 256-epoch probe of the
  older local Simpson branch (`a9811c8`) took 43.13 s to compile versus 15.48 s for
  its fixed rule. Reverse differentiation through its dynamic loop failed.
  Its contour kernel and tolerances also differed. This motivated a different
  JAX implementation and leaves the relative cost of the quadrature rules open.

### Development evidence

On 720 development epochs, switching fixed eight-disk Simpson quadrature
from uniform μ to the angular coordinate reduced the 95th percentile (P95)
relative error from 1,083 to 624 ppm. At two disks it increased from 14,614
to 25,262 ppm. The adopted two-disk rule uses different weights. In an early
adaptive comparison (`raw 5 2`), a local slope approximation and the spline
reached 335 and 245 ppm at eight disks, but 178 and 179 ppm at ten. Each
selected its own nodes.

**Later check.** Holding the spline controller's nodes and disk values fixed,
normalized trapezoidal and spline integration both gave 1,634 ppm at four
disks and respectively 1,116 and 179 ppm at ten. On the initial uniform
grid, the spline corrections cancel because the endpoint slopes agree.
This replay disabled early stopping and inner tolerance scaling. All 720
cases were retained, including three with flags somewhere in the cached
64-disk grid. It isolates integration on those nodes, not the quality of
independently selected meshes.

## Confirmation against the fixed rule

We timed `extended_light_curve` with `a=0.5`, `tol=0.01`, `retol=0.001`,
float64, JAX/jaxlib 0.7.2 and Python 3.12.2 on an AMD EPYC 7763 CPU with
eight logical CPUs per process. Each method used three fresh processes with
persistent compilation caching disabled. Cold time includes lowering and
compilation for the first 256-element input. After one warm-up, we synchronized
each call and summed eight calls per repetition before taking the median
of nine totals.

The calls covered six held-out lenses (256 epochs each, seed 78803), 984
caustic-test epochs and 45 of 10,287 filtered KB-2019-0371 epochs. All 2,565
entered contour integration. These times cover magnification only. Whole-event
fits, GPU performance and speed at matched achieved accuracy remain unmeasured.

| Measurement | Fixed | Adaptive |
| --- | ---: | ---: |
| Cold time, default contour capacity 480 | 11.07 s | 11.46 s |
| Warm total, capacity 480 | 32.15 s | 15.93 s |
| Warm total, capacity 2,560 | 33.27 s | 16.14 s |
| Held-out epochs with contour overflow, capacity 480 | 22 | 12 |

Timings include overflows. At capacity 2,560 neither method flagged any of
the three groups at these tolerances. The measured speed ratios were 2.02
and 2.06 respectively. The adaptive timings and eight-case gradient
comparison below come from the selected prototype (`p20`). After JIT
compatibility edits, the scalar-coefficient path in `e54264e` reproduced the
saved magnifications at both capacities and the expanded-capacity diagnostics
at both tested tolerance pairs. The eight-case gradient comparison was not
repeated on that revision.

### Accuracy and trade-offs

For the 1,536 held-out epochs at capacity 2,560, we computed
`abs(A / A_ref - 1)` against VBMicrolensing 5.5 uniform disks with SciPy
quadrature. A tighter integral in a different coordinate differed by at most
0.57 ppm. Both references share the disk solver. We retained all cases,
including those with quadrature warnings.

| Radial rule | Mean disks | P95 (ppm) | Maximum (ppm) | Radial target unconfirmed |
| --- | ---: | ---: | ---: | ---: |
| Fixed annuli | 10 | 532.5 | 6,128.7 | No estimator |
| Forced ten disks, same contour tolerances | 10 | 159.8 | 826.5 | Test disabled |
| Adaptive, limit 10 | 4.58 | 246.5 | 919.1 | 39 |
| Adaptive, limit 32 (default) | 4.62 | 231.2 | 919.1 | 0 |

Forcing ten solves and disabling inner tolerance scaling reduced P95 error
by 3.33 times. Setting `max_ld_evaluations=10` permits early stopping.
Equal disk counts can still require different amounts of angular work.

- With weaker darkening (`a=0.15`), P95 was 142.4 ppm for fixed annuli
  and 247.7 ppm for adaptive disks.
- At `tol=0.001`, `retol=0.0001` and `a=0.5`, adaptive P95 was 23.4 ppm
  versus 539.3 ppm fixed. One accepted case reached 187.9 ppm. The radial
  score excludes angular errors. Warm speedup on this subset was only 1.05
  in a single process per method.
- Across eight selected epochs, the worst relative L2 error in the unscaled
  physical gradient `(x, y, s, q, rho)` rose from 4.66% to 6.64% at default
  tolerances. At the tighter settings it fell from 2.49% to 0.0904%.
  The reference used central differences checked at three step sizes and
  two integration tolerances. Revisit stopping rules before relying on them
  for gradient, centroid or nonlinear brightness accuracy.

## Evidence and reproduction

The original local run directory was `.experiments/limb_darkening_20261224/`.
The separate archive `limb-darkening-benchmark.zip` contains the inputs,
references, paired measurements, scripts and `run-index.csv` with commands
and source hashes. The archive and full logs are outside Git. No remote
backup has been verified. The archive retains the historical branch probe
outputs in `checks/wang_fixed.txt` and `checks/wang_adaptive.txt`.

To recompute the tables from saved observations, run the following in the
directory containing the archive. Use a fresh extraction directory because
the scripts regenerate the CSV files in `metrics/`.

```bash
set -e
echo 'bfc6a85e10c6f2e3db10f52338330217f82168329c147446782660a59f323759  limb-darkening-benchmark.zip' | sha256sum --check
run_dir=$(mktemp -d)
unzip -q limb-darkening-benchmark.zip -d "$run_dir"
cd "$run_dir"
sha256sum --check --quiet SHA256SUMS
python aggregate_ld.py
python verify_ld.py
```

For a fresh measurement, follow the archive's `README.md` and `bench_ld.py`.
Use `confirm_cases.py` for the six lens configurations and sampling protocol
and `ablate.py` only on a scratch copy for the forced ten-disk control.
The development comparisons are in `design/inspect.txt` and `design/npA.txt`.
Run `python design/check_paired.py` in the extracted archive to check the
later spline replay with NumPy 2.5.0 and SciPy 1.16.3.
