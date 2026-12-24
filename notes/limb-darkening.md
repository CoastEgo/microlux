# Adaptive linear limb darkening

See the [experiment record](../experiments/2026-12-24-adaptive-limb-darkening.md)
for the choice of quadrature, benchmark results and observed failure cases.

For a linear intensity coefficient $a$, let $\Gamma=2a/(3-a)$.
Write $A(r)$ for the magnification of a uniformly bright source of
radius $\rho r$. From [Wang (2026), Eqs. 6–7](https://arxiv.org/html/2607.12483v1),
the observed magnification is

$$
A_\Gamma=(1-\Gamma)A(1)+\frac{3\Gamma}{2}
\int_0^1 (1-\mu^2) A(\sqrt{1-\mu^2})\,d\mu .
$$

This representation needs only uniform-disk solves. The same operation
on the unnormalized first moment gives the numerator of the centroid.
Divide by the integrated flux once, after combining the disks.

## Resolving weak limb darkening

Write $B$ for the integral including the factor $3/2$. The coefficient
derivative at fixed geometry is

$$
\frac{\partial A_\Gamma}{\partial a}
=\frac{6}{(3-a)^2}\,[B-A(1)].
$$

At $a=0$ the flux is exactly $A(1)$, but its slope still depends on $B$.
Weighting the error only by $|\Gamma|$ would accept the first finite
estimate at zero, however tight the tolerance. For sampling decisions use
$S=\max(|\Gamma|,0.4)$. This empirical floor reuses the resolution of
$a=0.5$ for weaker profiles, including a fitted coefficient crossing zero.
The same rule applies to fixed and fitted nonzero coefficients. A static
zero can skip the integral entirely. See the
[weak-profile comparison](../experiments/2026-12-24-weak-limb-darkening.md).

## Sampling the radius

[The implementation](../src/microlux/limb_darkening.py) uses
$\mu=\sin(\pi x/2)$ and $r=\cos(\pi x/2)$. The integral contribution
becomes $\Gamma K\int_0^1 r^3 A(r)\,dx$ with $K=3\pi/4$.
At $x=1$ the weighted integrand vanishes, so this endpoint takes no
contour solve. The factor $dr/dx$ vanishes at the outer boundary.
For a smooth profile both endpoint slopes of the integrand are zero.

The first two disks are at $x=0,1/2$. The weights $3/5,2/5$ integrate
both a constant and $r^2$ exactly under the normalized measure $K r^3 dx$.
The second moment of $r$ is $4/5$. To decide whether two disks suffice,
estimate the error from the second difference in $r^2$ and the variation
between center and limb. With $A_f=A(1)$, $A_m=A(1/\sqrt2)$ and the
existing point-source magnification $A_p$, the score is

$$
\frac{S}{5}\max\left\{
|A_f-2 A_m+A_p|,\frac{|A_f-A_p|}{3}\right\}.
$$

The point value never contributes flux. This shortcut requires a finite
score, no contour crossings and no caustic reference within the source.
Forced finite-source astrometry skips the point solve and goes directly
to the four-disk rule. Adding $x=1/4,3/4$ completes the initial spline.
Each subsequent step bisects one interval and reuses every earlier solve.

## Spline weights and refinement

Let $f_i=r_i^3[A(r_i)-A_f]$, $h_i=x_{i+1}-x_i$ and
$d_i=(f_{i+1}-f_i)/h_i$. Missing intervals and endpoint slopes are zero.
The clamped cubic spline has half-second derivatives $c_i$ satisfying

$$
(Tc)_i = h_{i-1} c_{i-1}+2(h_{i-1}+h_i)c_i+h_i c_{i+1}
       =3(d_i-d_{i-1}).
$$

Its integral is the trapezoidal sum minus
$\sum_i h_i^3(c_i+c_{i+1})/12$. To recover weights for any observable
on the same mesh, solve a second right-hand side
$(Tb)_i=(h_{i-1}^3+h_i^3)/4$ alongside the first. By symmetry of $T$
the subtracted term is $\sum_i b_i(d_i-d_{i-1})$. With
$u_i=(b_{i+1}-b_i)/h_i$, this gives the disk weights

$$
w_i=r_i^3\left[\frac{h_{i-1}+h_i}{2}-(u_i-u_{i-1})\right].
$$

Normalize $w$ to sum to one. For flux or first moment $V$, return
$V(1)+\Gamma\sum_i w_i[V(r_i)-V(1)]$. This preserves a constant signal
exactly. Only the sorted controller needs intermediate mesh updates.
The final weights gather the differentiable disk results in evaluation
order, so reverse mode does not retain a permutation at each insertion.

The smooth-interval score uses $K h_i^3 |c_{i+1}-c_i|/24$.
A change in the number of contour crossings adds
$K h_i^3\operatorname{rms}(c_i,c_{i+1})/6$, the scale of the
trapezoid correction for that curvature. For a caustic contained between
two non-crossing contours, use the four phase-$\pi$ critical-curve
references of [Wang (2026), Eqs. 21–23](https://arxiv.org/html/2607.12483v1).
If a reference lies in the interval, add
$\tfrac32|\Delta(r^2 A)|\Delta\mu$, using monotonicity of the enclosed
image area. Split the interval with the largest combined score.
This prioritization also follows the local refinement principle of
[Bozza et al. (2018)](https://academic.oup.com/mnras/article/479/4/5157/5050380).

## What the tolerance measures

Multiply the sum of scores by $S$. The radial target is the
relative tolerance times $|A_f|$, falling back to the absolute tolerance
when the relative tolerance is zero. The full disk keeps its original
contour tolerances. A smaller contribution can use a larger tolerance
on the inner contour. The multiplier for both angular tolerances is
$1/\operatorname{clip}(Sr^3,1/8,1)$, capped to limit errors at
small radii. This weighting, spline scoring and two-disk stopping rule
are numerical heuristics specific to microlux.

The radial score excludes individual contour errors and cannot certify
the total flux, centroid or gradient. A finite scan bounds work and
allows differentiation through the chosen disks. Autodiff treats
sampling decisions as fixed. A contour overflow and a radial budget
limit can occur independently. Check both diagnostic flags and repeat
with tighter tolerances and sufficient capacity near a caustic.
