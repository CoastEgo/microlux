# Gradient refinement at a critical image connection

When a source boundary crosses a fold, two images appear or disappear
together. The contour closes the gap between them at a single sampled
angle on the five-image side. Both branches and the effective width of
this connection change as the sample moves toward the crossing.

The ordinary gradient indicator in
[Ren & Zhu (2025), §3.5, equation 18](https://arxiv.org/pdf/2501.07268#page=6)
compares angular derivatives at consecutive samples of a continuing image.
For a critical connection we instead use the angular variation of the
*disagreement* between two estimates of its parabolic area correction.
The fold expansion below explains why this leads to a simple refinement
score, `ce4`.

## Two estimates of the same area

Use $p,n$ for the branches at `pos_idx` and `neg_idx` in
[`error_critial`](../src/microlux/error_estimator.py). Their order depends
on whether the pair appears or disappears. Let $\sigma$ be the parity of
branch $p$. A prime denotes differentiation with respect to the source
boundary angle $\theta$ at fixed center, radius and lens parameters.
Treat the complex positions as two-dimensional vectors, with
$x\times y=x_1y_2-x_2y_1$. Define

$$
v_j=z_j',\qquad a_j=z_j'',\qquad D_j=v_j\times a_j,\qquad
R=z_p-z_n,\qquad V=v_p+v_n.
$$

Following [Bozza (2010), §2.5, equations 25–29](https://arxiv.org/pdf/1004.2796#page=9),
use the effective angular width $L$ (`theta_wave`) in place of the unknown
angular distance along the connection. With $B=v_p\cdot v_n$, the two
signed corrections in microlux are

$$
L=\frac{|R|}{\sqrt{|B|}},\qquad
P_1=\frac{\sigma}{24}(D_p-D_n)L^3,\qquad
P_2=\frac{\sigma}{12}(R\times V)L.
$$

Their mean $P=(P_1+P_2)/2$ corrects the trapezoidal area. Half their
absolute difference, $c_1=|P_1-P_2|/2$, is the existing `ce1` score.

## Which derivative should drive refinement?

For a resolved pair with $R\ne0$ and $B\ne0$, write $U=v_p-v_n=R'$.
Logarithmic differentiation of the width gives

$$
\lambda=\frac{L'}{L}
=\frac{R\cdot U}{|R|^2}-\frac{a_p\cdot v_n+v_p\cdot a_n}{2B}.
$$

Using $D_j'=v_j\times z_j'''$ and the product rule gives

$$
\begin{aligned}
P_1' &= \frac{\sigma}{24}(D_p'-D_n')L^3+3\lambda P_1,\\
P_2' &= \frac{\sigma L}{12}
  \left[U\times V+R\times(a_p+a_n)\right]+\lambda P_2.
\end{aligned}
$$

To compare the mean and the difference, let $d=|\theta-\theta_c|$ be
the distance to a transverse fold crossing on the five-image side and
$\eta=d'=\pm1$. Assume the two branches are smooth in $\sqrt d$ and
interchange when its sign reverses. For fixed vectors $u,w,b$ with
$u\ne0$, the local expansion is

$$
z_{p,n}=z_c\pm u\sqrt d+w d\pm b d^{3/2}+O(d^2).
$$

Differentiating along the two branches gives

$$
\begin{aligned}
R &= 2u\sqrt d+O(d^{3/2}), & V &= 2\eta w+O(d),\\
B &= -\frac{|u|^2}{4d}+O(1), & L &= 4d+O(d^2),\\
D_p-D_n &= \frac{\eta (u\times w)}{2d^{3/2}}+O(d^{-1/2}).
\end{aligned}
$$

The two estimates share the leading term

$$
P_j=\frac{4}{3}\sigma\eta(u\times w)d^{3/2}+O(d^{5/2}),\qquad j=1,2.
$$

The derivative of the mean therefore contains an $O(d^{1/2})$ contribution
from the area we intend to retain. Taking the difference cancels that term,
leaving $P_1'-P_2'=O(d^{3/2})$. This lets refinement focus on where the two
approximations disagree.

## From the derivative to `ce4`

Adopt the empirical weight $0.1$ used for the ordinary gradient indicator.
If $c_1=C d^{5/2}+O(d^{7/2})$ with $C>0$, its leading derivative has
magnitude $(5/2)C d^{3/2}$. Away from a zero of the difference this gives

$$
0.1\,\frac{|P_1'-P_2'|}{2}
=0.1\,|c_1'|
\sim \frac{c_1}{4d}
\sim \frac{c_1}{L}.
$$

The factor $1/4$ comes from $0.1\times 5/2$. The code uses the last
expression as its score, so it needs no additional node derivatives.
To avoid dividing by a vanishing width or first forming a tiny cubic area,
factor out $L$ algebraically. Define

$$
F_1=\frac{\sigma}{24}(D_p-D_n)L^2,\qquad
F_2=\frac{\sigma}{12}(R\times V).
$$

The implementation uses `p1_per_angle` and `p2_per_angle` for these factors.
For positive $L$ the exact identities are

$$
P=\frac{L}{2}(F_1+F_2),\qquad
c_4=\frac{|F_1-F_2|}{2},\qquad c_1=L c_4.
$$

For coincident positions with finite derivatives and nonzero $B$, both
factors vanish and the expression stays finite. A zero velocity dot product
still makes the original width undefined. The factorization cannot recover
unresolved roots or prevent all cancellation between the two estimates.

`error_critial` adds `ce4` to the other three critical scores before
`error_sum` divides by $\pi\rho^2$. The score contributes only to
refinement. The area still uses the mean correction.

This local fold argument gives no bound on physical
parameter derivatives and need not apply near cusps, tangencies, coarse
samples or a vanishing leading coefficient. Only detected pairs contribute.
For crossings hidden between two three-image samples, see
[ghost-image refinement](ghost-image-refinement.md).
