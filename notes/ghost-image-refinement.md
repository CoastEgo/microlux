# Local refinement for hidden caustic crossings

A source boundary can enter and leave a caustic between two consecutive
three-image samples. Both endpoints then miss the extra pair of physical
images. At each endpoint the binary-lens quintic also supplies two nonphysical
roots, called *ghosts*. Their separation tends to zero as they merge at a fold.

[Bozza (2010), §3.3, equations 37–38](https://arxiv.org/pdf/1004.2796#page=12)
uses a change in separation on one interval to flag its neighbor. With several
intervals refined at once, that change can persist even as the flagged interval
shrinks. We use the separation and its squared-distance slope at the two ends
of the interval being scored. Opposite slopes can reveal a dip even when the
endpoint separations agree.

## Ghost pair and angular derivative

In the coordinates of [`solution.py`](../src/microlux/solution.py), the lenses
are at $z_1=s$ and $z_2=0$ with masses $m_1=1/(1+q)$ and $m_2=q/(1+q)$.
Write the source boundary and lens equation as

$$
\zeta=\zeta_0+\rho e^{i\theta},\qquad v=\frac{1}{\rho}\frac{d\zeta}{d\theta}=i e^{i\theta},
\qquad \zeta=z+f(\bar z),\qquad f(z)=-\sum_i\frac{m_i}{z-z_i}.
$$

Let $J(z)=df/dz$ denote the complex derivative, distinct from the real
Jacobian determinant. Primes below denote angular derivatives at fixed
$\zeta_0,\rho,s,q$ with $\rho>0$.

Eliminating $\bar z$ gives $\zeta=z+f(\bar\zeta-f(z))$. For a ghost root
$a$, define $\bar b=\bar\zeta-f(a)$. Conjugating this definition gives the
second of the paired equations

$$
a+f(\bar b)=\zeta,\qquad b+f(\bar a)=\zeta.
$$

Thus $b$ is the other ghost root. Differentiate the first equation and the
conjugate of the second to obtain $a'+\overline{J(b)}\,\overline{b'}=\rho v$
and $\overline{b'}+J(a)a'=\rho\bar v$. For a nonsingular pair, solving the
system and exchanging the labels gives

$$
\Delta=1-J(a)\overline{J(b)},\qquad
\frac{a'}{\rho}=\frac{v-\overline{J(b)v}}{\Delta},\qquad
\frac{b'}{\rho}=\frac{v-\overline{J(a)v}}{\bar\Delta}.
$$

This is the ghost response of
[Bozza et al. (2018), §5.2, equations 40–43](https://arxiv.org/pdf/1805.05653#page=7)
evaluated along the source boundary. For $d=a-b$, $G=|d|$ and $H=G^2$,
`_ghost_pair` returns $G$ and

$$
\frac{H'}{\rho}=2\operatorname{Re}\left[\bar d\,\frac{a'-b'}{\rho}\right].
$$

Both quantities are invariant under exchanging $a$ and $b$, so no matching
of ghost labels between nodes is required.

## Evaluation near a merging pair

Direct evaluation can lose $\Delta$ when $J(a)\overline{J(b)}$ rounds to
unity. We first express the small terms through the root difference. Define

$$
a_i=\frac{1}{a-z_i},\qquad b_i=\frac{1}{b-z_i},\qquad
p_i=a_i b_i,\qquad k=\sum_i m_i p_i.
$$

Subtracting the paired equations and using $f(a)-f(b)=kd$ gives
$\bar d=kd$. For distinct roots $|k|=1$, so $1/k=\bar k$. The map
$d\mapsto\overline{kd}$ is a reflection fixing the direction of the pair.
For the slope calculation we average the computed gap with its reflection,
$(d+\overline{kd})/2$, to suppress transverse roundoff. The returned $G$
uses the original gap.

Since $b_i-a_i=d p_i$, subtracting $J(a)$ from $k$ and $k$ from $J(b)$ gives

$$
A=\frac{J(a)}{k}=1-x,\qquad B=\frac{J(b)}{k}=1+y,\qquad
x=\frac{d}{k}\sum_i m_i p_i a_i,\qquad
y=\frac{d}{k}\sum_i m_i p_i b_i.
$$

Expanding the two mass sums cancels the diagonal terms in
$J(a)J(b)-k^2$, leaving $m_1m_2(a_1b_2-a_2b_1)^2$. Since
$a_1b_2-a_2b_1=-s p_1p_2 d$, we can compute the small difference directly as

$$
E=AB-1=m_1m_2\left(s p_1p_2\,d/k\right)^2.
$$

Now $\Delta=1-A\bar B$. Using
$\operatorname{Re}(A\bar B)=\operatorname{Re}(AB)+2\operatorname{Im}(A)\operatorname{Im}(B)$
for the real part and expanding $(1-x)(1+\bar y)$ for the imaginary part gives

$$
\operatorname{Re}\Delta=2\operatorname{Im}(x)\operatorname{Im}(y)-\operatorname{Re}E,
\qquad
\operatorname{Im}\Delta=\operatorname{Im}(x+y+x\bar y).
$$

We also combine the two derivatives before division. Inside the real part
we may conjugate the term containing $b'$ to give both terms the denominator
$\Delta$. With $t=\bar d v$ and $d\,J(a)=\bar d A$, the combined numerator is

$$
\bar d\,(v-\overline{J(b)v})-d\,(\bar v-J(a)v)
=(1+A)t-\overline{(1+B)t}.
$$

Substituting $A=1-x$ and $B=1+y$ gives the slope used in `_ghost_pair`

$$
\frac{H'}{\rho}
=2\operatorname{Re}\left[\frac{4i\operatorname{Im}(t)-xt-\overline{yt}}{\Delta}\right].
$$

If the computed $\Delta$ is exactly zero, the code avoids division by zero
and marks the slope as undefined. This rearrangement assumes the solver has
resolved the ghost pair. It cannot recover a separation lost in root finding.

### Axial cusp check

For a real pair approaching $z_c$ on the lens axis, put
$S_n=\sum_i m_i/(z_c-z_i)^n$. At the axial cusp $S_2=1$ and $k=1$ along
the pair. At $\theta=\pi/2$, $t=-d$ so the numerator is $d(x+y)$.
As $d\to0$, $x/d,y/d\to S_3$. The same two-mass identity gives
$E/d^2\to S_2 S_4-S_3^2$, and $\Delta=-E$ on the axis. Hence

$$
\lim_{d\to0}\frac{H'}{\rho}=-\frac{4S_3}{S_4-S_3^2}.
$$

For $s=6/5$, $(m_1,m_2)=(4/7,3/7)$ and $z_c=2$, this gives $-58688/675$,
the reference in [`test_ghost_slope_near_axial_cusp`](../test/test_error_estimator.py).

## Local interval score

For consecutive three-image nodes $L,R$, let $h=\theta_R-\theta_L$,
$m=\min(H_L,H_R)$ and $D=(G_R-G_L)^2$. The cubic Hermite interpolant
$P$ of $H$ has midpoint value

$$
P(\theta_L+h/2)=\frac{H_L+H_R}{2}+\frac{h}{8}(H'_L-H'_R).
$$

We use its dip below the chord only when the endpoint slopes point toward
an interior minimum. Multiply each stored slope by $\rho$ to recover $H'$.

$$
Q=\begin{cases}
h(H'_R-H'_L)/8 & H'_L<0<H'_R,\\
0 & \text{otherwise},
\end{cases}
\qquad C=\max(D,Q).
$$

For $m>0$ and finite slopes, `get_buried_error` assigns the interval ending
at $R$ the dimensionless score

$$
w=\begin{cases}
0 & C\le m/4,\\
C/(4m) & m/4<C<4m,\\
1 & C\ge 4m.
\end{cases}
$$

The thresholds are empirical. The term $D$ alone gives a positive score
when the larger gap exceeds $1.5$ times the smaller one. A zero gap or an
undefined slope on a valid interval gives the maximum score. Saturated
intervals bypass division by $4m$. A five-image endpoint or padding gives
zero. [`countour.py`](../src/microlux/countour.py) adds the score directly
to the normalized interval errors without dividing by $\pi\rho^2$ again.

Where $G$ is smooth and bounded away from zero, both $D$ and $Q$ are
$O(h^2)$, so the score eventually switches off under subdivision. Near a
crossing, $m$ can shrink and the ghosts can become physical images inside
the interval. The interpolant then serves only as a sampling heuristic.
The score guarantees neither detection of every crossing nor an upper
bound on magnification or gradient error.
