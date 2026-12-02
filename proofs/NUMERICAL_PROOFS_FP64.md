# Numerical bounds for binary64 first-passage queries

## 1. Inputs, execution rules and failure of an auxiliary bound

For EWMA and its two-moment Z-score, take a window of \(1\le T\le32768\) stored nonnegative binary64 samples, \(0\le x_t\le R\le2^{500}\). Gains are stored numbers \(0<g<1\) on a strictly increasing grid. EWMA thresholds are finite. For Z-score we state the result for stored \(0<\kappa\le16\), stored finite \(s_f=\sigma_0^2>0\), and finite native intermediates, including \(\mathrm{RN}(\kappa^{(2)}v)\). The floor may be the least positive subnormal; a supplied zero floor is outside this domain. The admissible \(R\) keeps the squared input below \(2^{1000}\) or equal to it and the exact warm-up sum of squares at most \(2^{1015}\). A wide interval used for pruning can still yield a non-finite bound.

Let \(u=2^{-53}\), \(\varepsilon=2^{-52}\), \(q=2^{-1074}\) and \(\eta=\eta_{64}=q/2\) in reals. Native rounding is nearest with ties to even, with gradual underflow and without reassociation, implicit contraction or flush-to-zero. RN, RD and RU denote nearest, downward and upward rounding. Under this finite native contract,
\[
 \mathrm{RN}(v)=v(1+\theta)+\xi,\qquad |\theta|\le u,\quad |\xi|\le\eta.
\]
CUDA kernels use explicit IEEE-754 binary64 intrinsics (`__fma_rn`, `__fma_ru`, `__fma_rd`, `__dadd_ru`, `__dadd_rd`, `__dmul_ru`, `__dmul_rd`, `__dsub_ru`, `__dsub_rd`, `__ddiv_ru`, `__ddiv_rd`) compiled with `--fmad=false` so rounding boundaries and directed enclosures are preserved exactly. [NVIDIA double arithmetic instructions](https://docs.nvidia.com/cuda/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__DOUBLE.html)

Negation reverses the order of representable numbers and is exact, so \(\mathrm{RD}(z)=-\mathrm{RU}(-z)\). In particular,
\[
\begin{aligned}
 \mathrm{RD}(a+b)&=-\mathrm{RU}((-a)+(-b)),&
 \mathrm{RD}(a-b)&=-\mathrm{RU}(b-a),\\
 \mathrm{RD}(ab)&=-\mathrm{RU}((-a)b),&
 \mathrm{RU}(|a-b|)&=\mathrm{RU}(\max(a,b)-\min(a,b)).
\end{aligned}
\]
The multiplication negates exactly one factor before the product. For the absolute difference the scalar code orders the two **original** operands with one comparison and subtracts them in RU; a NaN in either operand remains an operand of the subtraction. On finite inputs the identities give numerical bounds through zero, including signed zero and the \(q\)-spaced subnormal range. For \((a,b)=(-0,+0)\) the ordered subtract can return \(-0\), numerically the same bound as \(+0\). For instance, the exact product \(2^{-538}2^{-538}=q/4\) has RD equal to zero and RU equal to \(q\). The half unit \(\eta\) is used only in real inequalities.

`ewma_cpu_2x2.cpp` instead forms a scalar bound by stepping from an RN result \(v\) to its neighbor `nextafter(v, ±infinity)` in the outward direction. If the RN result is finite, its two neighbors enclose the exact elementary result, since the entire rounding cell lies between them. This remains true when a tiny real rounds to zero (neighbors \(-q,+q\)) and when the operation was exact (the enclosure can widen by one representable value). A non-finite intermediate or outward neighbor cannot authorize an interval decision. The left-gain margin is rounded outward and the two endpoint gaps downward. [Microsoft C runtime nextafter functions](https://learn.microsoft.com/en-us/cpp/c-runtime-library/reference/nextafter-functions?view=msvc-170)

Write \(\bar a=\mathrm{RN}(1-g)\). The FMA rule is \(U_g(m,s)=\mathrm{fma}(g,s,\mathrm{RN}(\bar a m))\). The Sep rule is \(\mathrm{RN}(\mathrm{RN}(gs)+\mathrm{RN}(\bar a m))\). A hit is the first **strict** predicate among the monitored frames; an empty monitored suffix returns \(T\). A Z-score hit has stored code \(3t+1\), a miss has code \(3T\). Integer division of either code by three returns the reference frame, including the no-crossing value \(T\). The internal interval answer \(-1\) requests subdivision or native evaluation and is never an output frame.

### Non-finite intermediate bounds

A valid interval decision requires finite operands and intermediate bounds, including subexpressions feeding a minimum, maximum, absolute value, branch, clamp, power or FMA. Grouped finiteness checks or ordered comparisons must preserve this property at the point of use. Treat an invalid observation as sticky until the entire affected decision has been discarded. An implementation may substitute a harmless finite register value after latching the flag to finish a warp instruction. A skip, emission, early stop or reuse requires finite values in all the contributing lanes, entries, blocks and comparisons; warp or block reductions propagate any failed check. No finite number obtained by a later clamp clears a flag. An independently evaluated child starts a fresh calculation, and unresolved leaves use their designated native update. Native overflow falls outside the theorem.

| Path | Quantities crossing the finite check | Action upon failure |
|---|---|---|
| Analytic Z filter | \(1-g_L,Q_{\rm ub}\), both squares of \(\kappa\), their difference from \(Q_{\rm ub}\) where used, \(1+R,(1+R)^2,E\), both positive factors, each product and the final comparison operands | An invalid filter returns an unresolved interval or queues the query for exact per-gain sequential evaluation. A finite inconclusive filter may proceed to another bound |
| Z midpoint passes | Seed and division, \(c,w,c+w,\lambda,s=x,\mathrm{RN}(x^2)\), both native products and FMA states, differences, local budgets and radii, all scanned powers, seam differences, upward sums, products and shuffled prefix values | A common invalid moment invalidates the dependent bin for each remaining threshold |
| Z chunk skip | `max_d_eloc, min_m2_eloc, max_absmu_eloc, infl`, entry radii and their scaled values, `big_ub, big2_ub, mu_ub`, its square, both subtractions forming the unfloored variance, `vl_lb, rhs_lb` | An invalid lower bound, including \(+\infty\), leaves the bin unresolved; an empty or unmonitored lane uses the scan identity |
| Centered comparator and BoxIA | All four moment endpoints, \(d_l,d_h\), both absolute endpoints, \(d_l^2,d_h^2\), both absolute mean endpoints and their squares, both raw variance differences, both floored variances, \(\kappa_{\mathrm{lo}}^{(2)},\kappa_{\mathrm{hi}}^{(2)}\) and both RHS bounds | The result is unresolved. At an ordinary finite overlap the earliest possible frame is remembered; a subsequent definite hit cannot override it |
| ZE256 time-block index | Raw input/square extrema before min/max, valid block endpoints, true-base power brackets and their complements, horizon and pads, residual and variance bounds throughout the block, exit coefficients and products, both sides of a local score test | Keep the query for exact sequential per-gain evaluation (`ZE256`). Earlier discarded prefixes require a valid exclusion |
| EWMA shared tree | \(g,H,1+R,\delta\), their products, local state/peak, powers and affine merges, `chunk_ub`, the padded upper bound, both endpoint gaps and endpoint validity | The shared probe marks the interval unresolved for tree subdivision / leaf evaluation. The horizon may return \(T\) directly for \(g\le2^{-15}\), avoiding an unused reciprocal |

**Soundness of failure handling.** Induct on the dependency graph of a particular shortcut. A valid leaf is a finite input or identity. At a valid internal node the induction hypotheses hold for all dependencies, and directed rounding encloses the real operation or the specified machine rounding between its representable bounds. Invalid nodes propagate an invalid flag. A comparison is authorized only at a valid root. Hence a NaN hidden by `fmax` or \(+\infty\) in a lower bound cannot produce a silent skip. This reasoning also covers overflow of an auxiliary calculation when the native answer remains finite. For example, CUDA RD may return the largest *finite* binary64 below an exact out-of-range positive value; this remains a lower bound. A returned \(+\infty\) is always rejected. Host `nextafter` may reject additional cases while preserving the same final answer.

## 2. Initialization, analytic Z exclusion and the strict score

EWMA starts at \(y_{-1}=0\) and processes frame 0. For cold Z initialization, use \((x_0,\mathrm{RN}(x_0^2))\) and still update frame 0. A delayed monitor may omit comparisons until a specified frame. For sample warm-up \(1\le W_0\le T\), accumulate \(S\leftarrow\mathrm{RN}(S+x_t)\) and \(S_2\leftarrow\mathrm{fma}(x_t,x_t,S_2)\) over the first \(W_0\) samples, starting at zero. Divide each by \(W_0\) in RN and start monitored updates at \(W_0\). \(W_0=T\) has an empty suffix. An explicitly warm invocation with a zero divisor is inadmissible.

For each monitored update evaluate \(\mu'=U_g(\mu,x)\), \(m_2'=U_g(m_2,\mathrm{RN}(x^2))\), then
\[
 d=\mathrm{RN}(x-\mu'),\quad L=\mathrm{RN}(d^2),\quad
 v=\max(s_f,\mathrm{RN}(m_2'-\mathrm{RN}((\mu')^2))),\quad
 A=\mathrm{RN}(\mathrm{RN}(\kappa^2)v).
\]
The hit is \(L>A\). The raw variance can be negative. On the 256-sample constant warm-up \(x=1-64\varepsilon,\ g=1/2\), the warm and first monitored means are \(1-32\varepsilon\) and \(1-48\varepsilon\), and the raw variances are \(-2^{-46}\) and \(-2^{-47}\).

For the **real shadow** initialize with the exact sample mean and mean square, or with \(x_0,x_0^2\) for a cold start. Its variance is nonnegative. Writing \(a=1-g\), expansion gives \(V'=aV+ga(x-\mu)^2\) and \(x-\mu'=a(x-\mu)\). Hence the real squared residual is at most \(Q V'\) with \(Q=(1-g_L)/g_L\). To transfer this inequality, let \(F=1+R,\ H_n=\min(n,1/g)\). For \(p=1,2\) the warm seed error is at most \((2W_0+4)u(1+R^p)+4\eta\): each nonnegative summand sees at most \(W_0+1\) relative roundings including the division, with product error bounded by \((W_0+1)u/(1-(W_0+1)u)\). Additive rounding errors accumulated before division grow by a factor below 1.01 and are divided by \(W_0\); the final division adds at most \(\eta\). The cold second seed has error at most \(uR^2+\eta\); its first seed is exact.

After \(n\) updates the moment error is at most \(a^n e_{\rm seed}+6uH_n(1+R^p)+6n\eta\le10u(T+1)F^p\). Indeed, the local coefficient on \(a|m|\) has at most three relative factors and that on \(g|s|\) at most two; the second-moment input adds \(g(uR^2+\eta)\). The absolute terms contribute less than \(6\eta\). Summing with weights \(a^j\) proves the bound, and closes \(|m|\le1.01(1+R^p)\) by induction from the real bound \(R^p\). The difference-of-squares identity bounds the error in \(L\) by \([2.03\cdot10(T+1)+6]uF^2\); the error in the raw variance is at most \([(10+2.03\cdot10)(T+1)+6]uF^2\), including the native square and subtraction roundings. Both fit \(E=128\varepsilon(T+1)F^2\). Consequently \(L\le Q_{\rm ub}v+(1+Q_{\rm ub})E\) even when the floor selects a subnormal value. Form \(Q_{\rm ub}=\mathrm{RU}(\mathrm{RU}(1-g_L)/g_L),\ \kappa_{\mathrm{lo}}^{(2)}=\mathrm{RD}(\kappa^2),\ \kappa_{\mathrm{hi}}^{(2)}=\mathrm{RU}(\kappa^2)\), and compute \(E_{\rm ub}\) upwards at each operation. The sufficient condition is \(\kappa_{\mathrm{lo}}^{(2)}>Q_{\rm ub}\) and
\[
 \mathrm{RD}(\mathrm{RD}(\kappa_{\mathrm{lo}}^{(2)}-Q_{\rm ub})s_f)>
 \mathrm{RU}\big(E_{\rm ub}\,\mathrm{RU}(\mathrm{RU}(2+Q_{\rm ub})+\kappa_{\mathrm{hi}}^{(2)})\big).
\]
Then \(\kappa^{(2)}v>L\) as reals. As \(L\) is representable, \(\mathrm{RN}(\kappa^{(2)}v)\ge L\), which excludes the strict hit. All premises of this filter include their finite checks.

## 3. Centered moment bounds, segmented transport and block skipping

For a stored sample \(s=x\) or \(\mathrm{RN}(x^2)\), write \(U_g(n,s)=a_g n+gs+e_g\) with \(a_g=1-g\) in reals. For either stated affine rule,
\[
 |e_g|\le4u(a_g|n|+g|s|)+4\eta .
\]
The coefficient rounding, product rounding and final rounding on the first term contribute at most \((1+u)^3-1<4u\); the second term has at most two relative factors. At most \([2(1+u)+1]\eta<4\eta\) arises from the two products and addition. The rounded base has a relative rounding alone because \(1-g\ge2^{-53}\) for representable \(0<g<1\).

Take \(c=\mathrm{RN}(0.5\,\mathrm{RN}(g_L+g_R))\) and \(w=\max(\mathrm{RU}(c-g_L),\mathrm{RU}(g_R-c))\). Given \(|n-m|\le e\) for the native and nominal incoming states, subtract the two updates to obtain \(a_g(n-m)+(g-c)(s-m)+e_g-e_c\). The bound on \(|n|\) is \(|m|+e\). Thus the absolute difference is at most
\[
 a_g(1+4u)e+w|s-m|+8u\bigl(|m|+(c+w)|s|\bigr)+8\eta .
\]
The implementation computes \(\lambda=\mathrm{RU}((1+8\varepsilon)\mathrm{RU}(1-g_L))\), \(\Delta=\mathrm{RU}(\max(s,m)-\min(s,m))\), and
\[
 p=\mathrm{fma}_{\uparrow}(16\varepsilon,\mathrm{RU}(|m|+\mathrm{RU}(\mathrm{RU}(c+w)|s|)),8q),\quad
 e'=\mathrm{RU}(\mathrm{fma}_{\uparrow}(\lambda,e,\mathrm{RU}(w\Delta))+p).
\]
The \(8q\) term is representable as `0x1p-1071`. The multiplier absorbs uncertainty in the incoming native value. The common **rounded** seed gives initial radius zero for this local comparison. The ideal sample seed in §2 serves a different comparison.

The absolute floor matters even when the nominal value and input are both zero. With \(T=1024,\ x_0=2^{-536}\), all remaining inputs zero, cold initialization and gain interval \([1/4,3/4]\), the sequential second moment at \(g=1/4\) remains \(2q\) since RN rounds \(1.5q\) to \(2q\). The midpoint reaches zero. The previous bound at the entry of segment 2 (zero-based) was \(q\); the revised radius is \(34q\). This input demonstrates loss of enclosure; at \(s_f=\kappa=1\) both versions return the same final frame.

Pass 1 stores the nominal entry \(m_i\) of each segment using an RN affine prefix. Pass 2 replays from \(m_i\) to \(z_i\) with zero local radius. Its terminal radius \(D_i\) dominates the sum of the per-step contributions with geometric multiplier \(\lambda\). The seam contributes \(J_i=\mathrm{RU}(\max(z_i,m_{i+1})-\min(z_i,m_{i+1}))\), zero without a successor. For the true entry error \(e_i\),
\[
 e_{i+1}\le\lambda^{L_i}e_i+D_i+J_i.
\]
Use \(A_i=\mathrm{pow}_{\uparrow}(\lambda,L_i)\), \(B_i=\mathrm{RU}(D_i+J_i)\). The ordered prefix composes \((\mathrm{RU}(A_RA_L),\mathrm{fma}_\uparrow(A_R,B_L,B_R))\). All coefficients and radii are nonnegative. Each finite merge dominates the exact pair coefficientwise, so the register tree yields an upper bound for every entry with its own actual parenthesization. An empty segment contributes identity. Inside segment \(i\), a local radius \(D_{ij}\) and the incoming error give the bound \(D_{ij}+\lambda^j e_i\). Pass 2 inflates each entry contribution by \(\max(1,A_i)\) before using block extrema. This includes \(\lambda>1\) at extremely small gains. Pass 3 replays from \(m_i\) with the resulting full entry radius.

For either independent BoxIA moment intervals or these centered intervals, let \([\mu_l,\mu_h]\) and \([v_l,v_h]\) enclose the native first and second moments before comparison. Use \(d_l=\mathrm{RD}(x-\mu_h), d_h=\mathrm{RU}(x-\mu_l)\), then
\[
 |d|\in[\max(0,d_l,-d_h),\ \max(-d_l,d_h)].
\]
Square outwards. Build the two bounds on \(|\mu|\) the same way; subtract their squared endpoints in the opposite order from the second-moment endpoints, outward, and clamp both to \(s_f\). Multiply by the respective bounds on \(\kappa^2\), outward. If \(D_h^2<A_l\), exclude this frame; if \(D_l^2>A_h\), it is a definite hit; otherwise it is unresolved. The earliest possible frame must also be a definite hit to resolve a common timestamp. RD/RU bounds also enclose RN because their endpoints are representable. Taking the absolute value of an RU negative difference alone can round **inwards**. With \(x=2^{-54},\mu=1\), its magnitude gives `0x1.fffffffffffffp-1` whereas the native magnitude is 1.

At \(T=16448,W_0=64,g=1/8,\kappa=2,s_f=q\), set \(x_0=1,\ x_{16447}=6\cdot2^{-537}\), and all other samples to zero. The native last comparison is \(28q>28q\), false. The older last interval had lower residual square \(27q\) and upper threshold \(24q\). The revised exact-dyadic simulation of the directed bounds gives \(27q\) versus \(300q\) on those two sides and returns **unresolved (\(-1\))**. The GPU root likewise emits an unresolved entry. After native leaf evaluation the complete GPU and CPU operators return **frame 16448** (code 49344).

**Time-block index (`ZE256`).** For \(n\) frames, bound the exit of a true affine segment by \(a^n m+(1-a^n)s\) evaluated at interval extremes for the entry and for all samples in the block. The lower power uses RD from \(\mathrm{RD}(1-g)\), the upper uses RU from \(\mathrm{RU}(1-g)\); bound the complement in the opposite direction. For any prefix the shadow lies between the minimum and maximum of the actual incoming state and block samples. Relative to the shadow started at the **actual** native entry, the scalar drift over every such prefix is at most \(4uH_n(1+S)+4n\eta\), where \(S=R\) or \(\mathrm{RU}(R^2)\). The native moment scale remains below \(1.01(1+S)\) by §2. Apply \(p_B=\mathrm{RU}(8\varepsilon H_n(1+S))\), rounding each positive operation upwards, to both within-block extrema and exit bounds. A single local pad without the horizon can miss an event on a constant input. Use the signed difference interval above for local refinement. A valid block exclusion precedes every skipped block. Remaining candidates are evaluated sequentially under the native binary64 FMA recurrence of §2.

### Serial BoxIA and directed BoxIA-TP32

In the two-moment `BoxIA` and `CornerIA` controls (`src/cuda/zscore_baselines.cu` and `src/cuda/zscore_batched.cu`), the chosen interval operator runs at both the coarse root level and every child subdivision level. An all-level guarantee requires valid entries at every level: each child uses its own gain endpoints, the same stored seed, and the same monitoring rule.

For either moment take \(s=x_t\) or \(s=\mathrm{RN}(x_t^2)\). Set \(a_-=\mathrm{RD}(1-g_R)\), \(a_+=\mathrm{RU}(1-g_L)\). If \(0\le l\le m\le h\), then \(0\le a_-\le\bar a(g)\le a_+\) for each representable \(g\in[g_L,g_R]\). A serial step computes
\[
 l'=\mathrm{RD}\big(\mathrm{RD}(a_-l)+\mathrm{RD}(g_Ls)\big),\qquad
 h'=\mathrm{RU}\big(\mathrm{RU}(a_+h)+\mathrm{RU}(g_Rs)\big).
\]
The first pair of directed products brackets the **rounded carry** \(\mathrm{RN}(\bar a(g)m)\); the forcing products bracket \(gs\). Monotonicity of addition and rounding puts the native FMA result in \([l',h']\). Induction from the shared seed proves enclosure frame by frame, including subnormals. Applying this argument within each child gives the all-level serial result.

For a nonnegative affine pair, the directed prefix merge is
\[
 (A_R,B_R)\circ_d(A_L,B_L)=
 \big(d(A_RA_L),\mathrm{fma}_{d}(A_R,B_L,B_R)\big),\quad d\in\{\mathrm{RD},\mathrm{RU}\}.
\]
All factors and biases in the bare BoxIA scan are nonnegative. Each RD node therefore bounds the exact lower **real-affine** composition from below, and each RU node bounds the upper composition from above, under any tree parenthesization. Zero-entry biases and coefficient powers use the same outward directions. This proves enclosure of every real shadow with the common stored seed. There is a further obligation for **native binary64**: each skipped prefix must cover rounding at the intermediate native steps. Directed rounding at the merge instructions alone does not imply this.

For a counterexample let \(W_0=64,\ T=160\), warm with 64 copies of \(2q\), then supply 96 zeros, and take \([g_L,g_R]=[1/4,1/2]\). Each of the 32 segments has length 3. At \(g=1/4\) the native first moment remains \(2q\): \(\mathrm{RN}((3/4)2q)=2q\). The serial upper endpoint is also \(2q\) after the first segment. The next zero-entry segment has exact pair \((27/64,0)\); the RU merge returns \(\mathrm{RU}((27/64)2q)=q\) at the entry of segment 2. Thus the bare scan loses enclosure even on a nondegenerate interval.

The same loss can occur in the normal range. Start at \(m_0=1+2\varepsilon\) (one warm sample), then use \(s=1,\ g=1/4\) for 96 updates. Every native step ties at \(1+1.5\varepsilon\) and rounds to \(1+2\varepsilon\). The three-frame zero-entry upper pair is exactly \((27/64,37/64)\). Merging it with the preceding upper entry \(1+2\varepsilon\) returns \(1+\varepsilon\).

One zero-replay sufficient condition follows directly from §4. After \(n\) updates from the common stored seed, let \(S\) bound that seed and all stored samples for the moment. The native-to-real error is at most \(e_n=4u(1+S)H_n(g_L)+4n\eta\), with \(e_0=0\). A directed real-prefix pair yielding \([l_n,h_n]\) therefore gives a native entry interval \([\max(0,\mathrm{RD}(l_n-\bar e_n)),\mathrm{RU}(h_n+\bar e_n)]\) for any finite upward bound \(\bar e_n\ge e_n\). From these entries the serial step above encloses all local frames. This is a condition on the bounds used in the time scan, independent of the refinement level.

**A subnormal detail for widened slopes.** Consider a first pass with \(\alpha_-\le (1-4\varepsilon)a_-\), \(\beta_-\le(1-2\varepsilon)g_L\), clipped nonnegative, and upper coefficients rounded above \((1+4\varepsilon)a_+,(1+2\varepsilon)g_R\). Expanding the two native instructions gives at most three relative factors on \((1-g)m\), one on \(gs\), and an absolute remainder at most \((2+u)\eta<8q\). Thus a true step is bounded below by \(\alpha_-m+\beta_-s-8q\) and above by \(\alpha_+m+\beta_+s+8q\). A positive upper affine scan that includes \(8q\) per frame composes directly. If the first pass instead clips each *zero-entry lower bias* to zero after subtracting \(8q\), its stored bias bounds the unpadded lower map from below but can lose that subtraction on a nonzero entrance. Because \(0\le\alpha_-\le1\), the accumulated deficit from the unpadded lower real map is at most \(8q\sum_{j<n}\alpha_-^j\le8nq\). Consequently \(\max(0,\mathrm{RD}(l_n-\mathrm{RU}(8nq)))\) is a sufficient lower entry for **this widened-slope variant**. Here \(n\) counts all updates since the common seed. This smaller allowance has not been inferred for the bare scan.

To see why the \(\mathrm{RU}(8nq)\) lower-entry subtraction is necessary when local lower biases are clipped at zero, let \(T=2048\), use a cold zero seed, start monitoring at frame 128, and set \(x_{63}=800\,2^{-537}\), \(x_{128}=24.5\,2^{-537}\), and all other samples to zero. Take \(\kappa=1,\ s_f=10q\) and the two gains \(\operatorname{pred}(2^{-10}),2^{-10}\). At the latter gain the first pulse deposits \(625q\) in the second moment, and the next 64 zero frames leave \(561q\). Without the \(\mathrm{RU}(8nq)\) entry subtraction, a locally clipped bias produces lower entry \(578q\), putting the residual-square upper bound \(564q\) below the threshold lower bound \(576q\) at frame 128 whereas the native comparison \(564q>560q\) triggers. The same phenomenon occurs under standard sample warm-up (\(T=1088,W_0=64\), \(x_0=840\,2^{-537},x_{704}=8.25\,2^{-537}\), remaining samples zero, \(\kappa=1,s_f=10q\), gains \(\operatorname{pred}(2^{-7}),2^{-7}\), which triggers at frame 704). Both the single-stream and batched `BoxIA-TP32` kernels (`src/cuda/zscore_baselines.cu` and `src/cuda/zscore_batched.cu`) therefore subtract \(\mathrm{RU}(8nq)\) in RD from each scanned lower entry before clipping at zero (with \(n=t_{\rm lo}-t_{\rm upd}\)), keeping both intervals unresolved until exact sequential leaf evaluation.

### Serial corner propagation and its dependence on the entering state

The [two-candidate CUDA update](../src/cuda/selected_corner.cuh) is used by the one-state controls of §3.2 and by the two serial moment updates in Table 7(b). The segment-entry term in the centered time-parallel plan belongs to the preceding centered-moment derivation.

The one-sided controls in Table 3(a) use the following bounds with a single state and input \(s=x_t\). The same real affine update occurs for each of the two moments in the chart.

The exact affine expression \((1-g)m+gs\) is bi-affine in \(g,m\), but the native base is \(\bar a(g)=\mathrm{RN}(1-g)\). At \(g=1/4+2^{-54}\), \(\bar a+g=1+2^{-54}\) as a real sum, while both endpoints \(1/4,1/2\) sum to one. A one-step output example uses the same interval, \(l=h=s=5/4\), and \(g=1/4+5\,2^{-54}\). Both endpoint updates give `0x1.4000000000000p+0` exactly, even using separate directed products. The interior native FMA gives `0x1.4000000000001p+0`. The exact-real four corners miss one ULP.

For a chosen endpoint gain \(e\) use
\[
 \tilde a_-(e)=\max(0,\mathrm{RD}((1-\varepsilon)\mathrm{RD}(1-e))),\qquad
 \tilde a_+(e)=\mathrm{RU}((1+\varepsilon)\mathrm{RU}(1-e)).
\]
For the lower bound take \(m=l\) and \(e=g_L\) when \(s\ge m\), \(g_R\) otherwise. For the upper take \(m=h\) and \(e=g_R\) when \(s>m\), \(g_L\) otherwise. Evaluate \(\tilde a_\pm(e)m+es\) outward, clipping the lower endpoint at zero. Taking the minimum of both lower candidates and the maximum of both upper candidates also works.

To prove the choices, use monotonicity of the native update in the incoming state at fixed \(g\). For \(m>0\), \(1-g\) is normal and \((1-u)(1-g)\le\bar a(g)\le(1+u)(1-g)\). The two real bounding functions \((1\pm u)(1-g)m+gs\) have slopes \(s-(1\pm u)m\). Distinct stored \(s,m\) differ by at least \(um\) on either side of \(m\), including at binade boundaries and in the subnormal range. Hence the stated choices attain the respective extrema; at equality both choices above take \(g_L\). Since \(\varepsilon=2u>u\), the deflated/inflated corner values **strictly** bracket \(v=\bar a(g)m+gs\) on the required side before the final outward rounding.

The inner native multiplication still needs justification. Put \(p=\bar a(g)m\). For any finite representable upper bound \(U>v\), \(0\le p\le v<U\), hence a positive error in \(\mathrm{RN}(p)\) is at most half the upward spacing at \(U\). The argument to the final RN is strictly below the midpoint to the successor of \(U\), so the native answer is at most \(U\). At the largest finite \(U\) the finite-native domain suffices. For a positive representable lower bound \(L<v\), either \(\mathrm{RN}(p)\ge L\), or \(p<L\) and a negative carry error is at most half the downward spacing at \(L\). In both cases the native answer is at least \(L\). These arguments use the spacing \(q\) directly in the subnormal range. At \(m=0\) the update is simply \(\mathrm{RN}(gs)\). Induction gives a serial enclosure at every frame of every child.

If an implementation chooses the other endpoint on the tie \(s=m>0\), the bound still holds. The absolute base error is at most \(u/2\) since \(0<1-g<1\), and \(\bar a m\le m\). The exact argument to the final RN therefore differs from \(m\) by at most \(um/2+\tfrac12\operatorname{gap}_{-}(m)\le\operatorname{gap}_{-}(m)\), where \(\operatorname{gap}_{-}\) is predecessor spacing. The native value lies between the neighbors of \(m\); either compensated endpoint evaluated outward encloses its respective neighbor.

In the four-candidate one-sided kernel, the carried coefficients use \(1\pm2\varepsilon\), the input gains use \(1\pm\varepsilon\), and each candidate is shifted outward by \(8q\). It evaluates both gains for each state endpoint. These are sufficient as well: the exact carry term in the native FMA expansion has at most three relative factors, the input term has one, and the absolute remainder is at most \((2+u)\eta\). The stated factors dominate those products in the required directions, and \(8q\) covers the remainder. Taking the extrema of the resulting two affine functions of \(g\) uses only their endpoint gains; clamping the lower bound at zero is valid for nonnegative moments. This proves the serial specialization for each finite child and distinguishes its wider arithmetic from the sufficient \(1\pm\varepsilon\) carried-base rule above.

Corner selection depends on the sign of \(s-m\) at the **evolving** lower and upper endpoints. A step thus has different affine pieces on either side of \(m=s\); a single input-only pair \((A,B)\) cannot generally encode it. The ordinary fixed-pair time scan applies to BoxIA's fixed coefficients subject to the rounding condition above, and to the centered method's fixed-\(c\) nominal scan followed by its fixed-\(\lambda\) radius scan with known local forcing. Of the centered and corner methods, only the former supplies these two fixed-coefficient passes for TP32 refinement. Function composition remains associative. The restriction concerns closure in a single state-independent affine pair, without a claim about other representations.


## 4. Sequential and time-parallel EWMA

**Theorem (binary64 prefix evaluation).** Let \(1\le T\le 32768\), \(0<g<1\) be a stored binary64 value, \(0\le x_t\le R\le2^{500}\), \(F=1+R\), \(a=1-g\) in reals, \(u=2^{-53}\), and \(\eta=2^{-1075}\) in reals. Assume round-to-nearest-even with gradual underflow, an explicit FMA, a separately rounded product \(\mathrm{RN}(\mathrm{RN}(1-g)y)\), and finite intermediate values. Define \(S_n=\sum_{j=0}^{n-1}a^j\) and \(H_n=\min(n,1/g)\). A GPU prefix with at most \(d\) layers of binary affine merges, \(d\in\{5,7\}\), followed by local evaluation within the output segment has absolute state error less than \((5+7d)u F H_n\) relative to the real zero-seeded recurrence after \(n=t+1\) updates.

**Proof.** 1. Write each nearest result as \(z(1+\theta)+\xi\) with \(|\theta|\le u,\ |\xi|\le\eta\). The stored base \(\bar a=\mathrm{RN}(1-g)\) has a relative error alone, since \(1-g\ge2^{-53}\) for the largest allowed machine \(g<1\). For one scalar update from an incoming approximate state \(y\), the relative factors on \(a y\) are the base rounding, the product rounding, and the final rounding. The term \(g x_t\) sees one rounding in the FMA and at most two under separate multiplication and addition. The absolute terms from both products and the addition contribute at most \([2(1+u)+1]\eta\). With \(|y|\le1.01F\), the weighted relative contribution is bounded by \(4uF\), since \(\max((1+u)^3-1,(1+u)^2-1)\,1.01F<4uF\) and \(a+g=1\). Relative to the real map applied to that same \(y\), the local error is thus at most \(4uF+4\eta\). Propagating the errors by the **real** factor \(a\) bounds the scalar trajectory error by \(4uF S_n+4n\eta\). As the real trajectory lies in \([0,R]\), this estimate implies \(|y|\le1.01F\) at the next step.

2. Unfold a computed length-\(r\) coefficient into its effective multiplication tree. An exponentiation-by-squaring subtree used twice contributes twice in this expansion. There are \(r\) rounded bases and at most \(r-1\) nonidentity roundings of products. Suppress the additive \(\xi\)'s while retaining all relative factors actually chosen; the resulting shadow differs from \(a^r\) by at most \(a^r\{(1+u)^{2r-1}-1\}\le3ur a^r\), using \(r\le32768\). To reinsert an additive perturbation, use \(XY-X'Y'=X(Y-Y')+Y'(X-X')\). The computed sibling is at most one in magnitude; a shadow sibling with \(j\) leaves is at most \((1+u)^{2j}\). Siblings on a path have disjoint leaves and the path has at most \(r\) further relative factors, so each additive perturbation has final weight at most \((1+u)^{3r}<2\). This proves \(|\hat A-a^r|\le3ur a^r+2r\eta\), including when the computed product is zero.

3. A true interval summary is \((a^\ell,B_L)\) or \((a^r,B_R)\). For the merge that follows \(L\) with \(R\), define signed errors by \(e=\widehat{\cdot}-(\cdot)\). The coefficient obeys \(e_A=a^r e_{A,L}+a^\ell e_{A,R}+e_{A,L}e_{A,R}+\rho_A\), already included in step 2. The bias instruction is \(\mathrm{FMA}(\hat A_R,\hat B_L,\hat B_R)\); subtracting the exact merge gives
\[
 e_B=a^r e_{B,L}+e_{B,R}+e_{A,R}\hat B_L+\rho_B,\quad
 |\rho_B|\le u|\hat A_R\hat B_L+\hat B_R|+\eta.
\]
Given the child bounds \(|\hat B_L|,|\hat B_R|\le1.01F\), the new contribution is at most \(3.03uF r a^r+2.02uF+(2.02rF+1)\eta\). This explicitly includes \(e_{A,R}e_{B,L}\) through \(\hat B_L\).

4. Unfold the tree of the single output at zero-based frame \(t\), discarding exact empty identities. At one merge level let \(r\) be a node's right-segment length and \(s\) the number of subsequent frames before the output. The inherited terms in step 3 propagate that node's new error with weight \(a^s\), \(a=1-g\). Summing over this level, the node endpoints are distinct and the right-segment ranges \([s,s+r)\) are disjoint subsets of \([0,t+1)\). The two inequalities to use at the output are
\[
\begin{aligned}
\sum_{\rm level} a^s &\le \sum_{j=0}^{t}a^j=S_{t+1}\le H_{t+1}(g),\\
\sum_{\rm level} r\,a^{s+r} &\le \sum_{\rm level}\sum_{j=s}^{s+r-1}a^j\le S_{t+1}\le H_{t+1}(g).
\end{aligned}
\]
The second line uses \(a^{s+r}\le a^j\) throughout each right segment. Also \(\sum r\le t+1\). Substitution into step 3 bounds the new error from one level by \(7uF S_{t+1}+4(t+1)\eta F\), separately for every output prefix.

5. The prefix reaches the entry of the requested segment; within that segment the algorithm replays individual native updates. The zero-entry bias from that segment's first pass is absent from its own entry computation. Consequently the preceding full segments and the current partial segment contribute one scalar rounding budget per original frame, whose weighted total is \(4uF S_n+4n\eta F\). Summing the \(d\) merge levels gives \((4+7d)uF S_n+4(d+1)n\eta F<(5+7d)uF H_n\) for \(n\ge1\); at \(n=0\) the error is zero. Here \(4(d+1)n\eta\le2^{-1055}\). Applying the same estimate to any child first, and then to each partial replay, proves the size hypothesis used in steps 1 and 3 by induction, since the estimate is less than \(0.01F\).

6. The same endpoint budget applies **one-sidedly** to a skipped chunk's preceding peak. After \(i\) prior updates let \(e^*=y^*_{i-1}\) be the real entry, \(\hat e\ge0\) the stored entry, and \(\hat z_j\) the zero-entry sequential state after \(j\) local updates. The global frame is \(t=i+j-1\). The stored \(U\ge\hat e+\max_j\hat z_j\) obeys
\[
 y^*_{i+j-1}-U\le a^j(e^*-\hat e)+(z_j^*-\hat z_j)-(1-a^j)\hat e
 \le a^j|e^*-\hat e|+|z_j^*-\hat z_j|,
\]
The two terms carry \(S_i\) and \(S_j\), with \(a^j S_i+S_j=S_{i+j}\). Step 5 and the sequential bound therefore give the same \(20\varepsilon F H_{t+1}(g)\) or \(27\varepsilon F H_{t+1}(g)\) limit on peak *underestimation* as on pointwise endpoint drift. A deliberately loose upper peak needs no two-sided approximation claim. Shared probes use the finite left-margin gap tests in §5. The unshared capacity-sweep time scan (`sweep_capped_tp32_fp64` in `src/cuda/ewma_capped.cu`) keeps its own prefix output and reports any frame differences against sequential FMA. Ordinary sequential leaves remain part of the shared trees. \(\square\)

## 5. Subdivision and output size

For one stream, let \(U_\ell\) count unresolved threshold--interval pairs at level \(\ell\). Probing the initial groups and at most \(b\) children per unresolved pair requires at most \(KM_0+b\sum_{\ell<L}U_\ell\) interval tests. At the last level the direct point evaluations equal the sum of the owned half-open widths of the surviving cells.

For one threshold and sequential endpoints, let \(J\) be the number of adjacent gain pairs with different answers. A tested group owns indices \([i,j)\) and probes through \(\min(j,N-1)\). Its closing edge belongs to that group's closed probe only. Distinct same-level closed probes have disjoint edge sets. Each nonconstant probe can therefore be charged to a distinct change at that level. If all constant closed probes pass, the bound becomes \(M_0+bLJ\); otherwise the constant unresolved cells also contribute to \(U_\ell\). Each new endpoint may still require up to \(T\) frame updates. For \(Q\) output runs across all stream--threshold groups, the host run table takes \(12Q+4(BK+1)\) bytes.
